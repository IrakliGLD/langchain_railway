"""Dense retrieval with optional lexical fusion and deterministic re-ranking."""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING, Optional

log = logging.getLogger("Enai")

from config import ANALYZER_TOPIC_MIN_SCORE
from contracts.question_analysis import QuestionAnalysis
from contracts.vector_knowledge import (
    ChunkReference,
    HybridRetrievalDiagnostics,
    HybridRetrievalMode,
    RetrievalStrategy,
    RetrievalStrategyVersion,
    VectorChunkRecord,
    VectorKnowledgeBundle,
    VectorKnowledgeMode,
    VectorRetrievalFailure,
    VectorRetrievalFailureStage,
    VectorRetrievalFilters,
    VectorRetrievalOutcome,
    VectorRetrievalTier,
)
from knowledge.legal_list_cases import LIST_CASES_HEADING, paragraphs_with_items, parse_list_cases
from knowledge.legal_terms import parse_definitions, terms_used
from knowledge.library_documents import document_label
from knowledge.vector_reference_parser import (
    PARAGRAPH_START_RE,
    canonical_paragraph_number,
    cited_document,
    own_article_paragraphs,
)
from utils.provider_attempts import extract_failure_reason

if TYPE_CHECKING:
    from knowledge.vector_embeddings import EmbeddingProvider
    from knowledge.vector_store import KnowledgeVectorStore


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _safe_failure_reason(error: BaseException) -> str:
    """Return a bounded, content-free diagnostic token for retrieval failures."""

    reason = extract_failure_reason(error) or type(error).__name__
    normalized = re.sub(r"[^A-Za-z0-9_/-]", "_", reason)
    return normalized[:128].rstrip("/-") or "UnknownError"


def _failure_cause_chain(error: BaseException, *, limit: int = 4) -> str:
    """Return the chained exception type names, outermost first.

    A bare class name cannot separate "the provider rejected us" from "we never
    asked". Type names carry no request content, so the chain is safe to log and
    is usually the whole diagnosis.
    """

    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and len(names) < limit:
        if id(current) in seen:
            break
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return "<-".join(names) or "Unknown"


def _failure_provider_context(error: BaseException) -> str:
    """Return content-free provider attribution when the error carries it.

    ``ProviderExecutionError`` knows the provider, stage and delivery
    disposition that decided the outcome. Dropping them is what made a
    per-request attempt collision indistinguishable from an API outage.
    """

    parts: list[str] = []
    for field in ("provider", "stage", "disposition"):
        value = getattr(error, field, None)
        if value is None:
            continue
        # Enum-valued fields log their value, not their repr.
        parts.append(f"{field}={getattr(value, 'value', value)}")
    return " ".join(parts) or "unattributed"


_ADJACENCY_MODE_VALUES = frozenset({"off", "shadow", "on"})


def get_hybrid_retrieval_mode() -> HybridRetrievalMode:
    """Return the fail-closed dense + lexical rollout mode."""

    raw = str(
        os.getenv("VECTOR_HYBRID_RETRIEVAL_MODE", "off")
    ).strip().lower()
    try:
        return HybridRetrievalMode(raw)
    except ValueError:
        return HybridRetrievalMode.off


def get_adjacency_mode() -> str:
    """Return the adjacency-expansion mode: 'off' (default), 'shadow', 'on'.

    Defaults to ``off`` so Phase A.2 is dark in production until the operator
    opts in. Unknown values fall back to ``off`` to avoid silent rollouts on
    typos. Exposed as public so trace emitters (pipeline.py) can include the
    mode in observability events without re-reading the env directly.
    """
    raw = str(os.getenv("VECTOR_ADJACENCY_MODE", "off")).strip().lower()
    return raw if raw in _ADJACENCY_MODE_VALUES else "off"


# Internal alias retained for the few call sites inside this module — keeping
# them consistent with the public name avoids drift if the policy changes.
_adjacency_mode = get_adjacency_mode


_REFERENCE_EXPANSION_MODE_VALUES = frozenset({"off", "shadow", "on"})


def get_reference_expansion_mode() -> str:
    """Return the reference-expansion mode: 'off' (default), 'shadow', 'on'.

    Defaults to ``off`` so Phase B.3 is dark in production until the
    operator opts in.  Unknown values fall back to ``off`` to prevent
    silent rollouts on typos.  Independent of ``VECTOR_ADJACENCY_MODE``
    — the two expansion strategies can be flipped separately.
    """
    raw = str(os.getenv("VECTOR_REFERENCE_EXPANSION_MODE", "off")).strip().lower()
    return raw if raw in _REFERENCE_EXPANSION_MODE_VALUES else "off"


_GENERIC_BOOST_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "electricity",
    "explain",
    "explanation",
    "formation",
    "formed",
    "how",
    "in",
    "is",
    "market",
    "of",
    "on",
    "process",
    "required",
    "the",
    "what",
    "when",
    "where",
    "who",
    "why",
}


def _normalized_text(value: str) -> str:
    normalized = str(value or "").strip().lower()
    normalized = re.sub(r"[_/\-]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized)


def _combined_query_text(
    query_text: str,
    question_analysis: Optional[QuestionAnalysis],
) -> str:
    combined: list[str] = []
    for part in [
        str(query_text or "").strip(),
        (question_analysis.raw_query.strip() if question_analysis else ""),
        (question_analysis.canonical_query_en.strip() if question_analysis else ""),
    ]:
        if part and part not in combined:
            combined.append(part)
    return " ".join(combined)


@dataclass(frozen=True)
class PackedVectorPrompt:
    prompt: str
    headers: list[str]
    truncated: bool
    # ``truncated`` is set by three different events -- a primary match
    # that did not fit, a cited reference that did not, an adjacent
    # sibling that did not -- and only the first discards a top-ranked
    # semantic match. Counting them apart separates real knowledge loss
    # from the context bleed the packer deprioritises on purpose.
    dropped_primary_count: int = 0
    # The positions of the passages that did not fit, by the key of the document and the article.
    dropped: dict[str, list[int]] = dataclass_field(default_factory=dict)
    dropped_expansion_count: int = 0
    # The terms whose definitions follow the passages.
    defined_terms: tuple[str, ...] = ()
    # ``3: 4.1`` for point 4.1 of Article 3, whose letters are explained.
    list_cases: tuple[str, ...] = ()


def _extract_bridge_topics(
    query_text: str,
    question_analysis: Optional[QuestionAnalysis],
) -> list[str]:
    normalized = _normalized_text(_combined_query_text(query_text, question_analysis))
    bridge_topics: list[str] = []

    def _add(topic: str) -> None:
        topic = str(topic or "").strip()
        if topic and topic not in bridge_topics:
            bridge_topics.append(topic)

    def _has_any(*phrases: str) -> bool:
        return any(_normalized_text(phrase) in normalized for phrase in phrases)

    if _has_any("export", "exports", "electricity export", "cross border", "cross-border", "interconnection", "interconnector"):
        _add("electricity_export")
        _add("cross_border_trade")
        _add("electricity_import")

    if _has_any("import", "imports", "electricity import"):
        _add("electricity_import")
        _add("cross_border_trade")

    if _has_any("direct contract", "direct contracts", "bilateral contract", "contractual application", "contract registration"):
        _add("direct_contracts")
        _add("wholesale_market_participants")
        if _has_any("import", "export", "cross border", "cross-border"):
            _add("cross_border_trade")

    if _has_any("transitory", "transitional", "transition model", "transition"):
        # Always add concept-level topic
        _add("electricity_market_transitory_model")
        _add("market_transition")

        # Rules-specific topic only when query signals rules/operational intent
        if _has_any("rule", "rules", "settlement", "dispatch", "scheduling",
                    "penalty", "penalties", "metering", "billing",
                    "market operator", "transmission system operator"):
            _add("electricity_balancing_transitory_model")

        # Reinforce concept/design topics for concept-oriented queries
        if _has_any("who", "what is", "concept", "design", "eligible",
                    "model", "structure", "architecture", "period"):
            _add("market_design")

    if _has_any("capacity market", "guaranteed capacity", "capacity"):
        _add("capacity_market")

    if _has_any("buyer", "buyers", "purchaser", "consumer", "customer"):
        _add("balancing_energy_buyers")
        _add("balancing_electricity_buyers")

    if _has_any("seller", "sellers", "supplier", "suppliers"):
        _add("balancing_electricity_sellers")

    # Compound: "exchange" + "registration" → specific exchange registration topics.
    # Must fire before the individual "registration" and "exchange" checks so that
    # exchange-specific topics appear first in the priority list.
    if _has_any("exchange") and _has_any("registration", "register"):
        _add("participant_registration")
        _add("exchange_registration")
        _add("exchange_participation")
        _add("exchange_transition")
        _add("exchange_rules")

    if _has_any(
        "eligible",
        "eligibility",
        "who can trade",
        "who may trade",
        "who is eligible to trade",
        "participant",
        "participants",
        "registration",
        "register",
        "trade on the exchange",
    ):
        _add("eligible_participants")
        _add("exchange_participation")
        _add("wholesale_market_participants")
        # Preserve compatibility with previously ingested typoed tags.
        _add("whoesale_market_participants")

    if _has_any("exchange", "electricity exchange"):
        _add("exchange_transition")
        _add("exchange_rules")
        _add("exchange_participation")

    if _has_any("day ahead", "day-ahead"):
        _add("exchange_transition")
        _add("day_ahead_market")

    if _has_any("intraday", "intra day", "intra-day"):
        _add("exchange_transition")
        _add("intraday_market")

    if _has_any("deregulation", "deregulate", "liberalization", "liberalisation"):
        _add("deregulation_plan")
        _add("market_transition")
        _add("market_design")

    if _has_any("market model", "market concept", "market design", "market architecture"):
        _add("market_design")
        _add("electricity_market_transitory_model")
        _add("electricity_market_target_model")
        _add("market_transition")

    if _has_any("target model", "target market"):
        _add("electricity_market_target_model")
        _add("market_design")

    if _has_any("balancing market", "balancing energy"):
        _add("balancing_market")
        _add("balancing_electricity")

    return bridge_topics[:12]


def _extract_boost_terms(
    query_text: str,
    question_analysis: Optional[QuestionAnalysis],
) -> list[str]:
    normalized = _normalized_text(_combined_query_text(query_text, question_analysis))
    boost_terms: list[str] = []

    def _add(term: str) -> None:
        normalized_term = _normalized_text(term)
        if (
            not normalized_term
            or normalized_term in _GENERIC_BOOST_STOPWORDS
            or normalized_term in boost_terms
        ):
            return
        boost_terms.append(normalized_term)

    # Compound: "exchange" + "registration" → specific boost terms that match
    # the Day-Ahead/Intraday exchange document's topic_text and content.
    if (
        any(_normalized_text(t) in normalized for t in ("exchange",))
        and any(_normalized_text(t) in normalized for t in ("registration", "register"))
    ):
        for term in ["exchange registration", "participant registration", "exchange participation"]:
            _add(term)

    phrase_rules = [
        (
            ("direct contract", "direct contracts", "bilateral contract", "contractual application", "contract registration"),
            ["direct contract", "bilateral contract", "contract registration", "direct_contracts", "contractual application"],
        ),
        (
            ("capacity market", "capacity", "guaranteed capacity"),
            ["capacity market", "capacity", "guaranteed capacity"],
        ),
        (
            ("export", "exports", "import", "imports", "cross-border", "cross border", "interconnection", "interconnector"),
            ["export", "import", "cross border", "interconnection", "cross_border_trade", "electricity_export", "electricity_import"],
        ),
        (
            ("balancing", "balancing electricity"),
            ["balancing", "balancing electricity"],
        ),
        (
            ("buyer", "buyers", "purchaser", "consumer", "customers"),
            ["buyer", "buyers", "consumer", "customer"],
        ),
        (
            ("participant", "participants", "registration", "register", "candidate", "eligible", "eligibility"),
            ["participant", "participants", "registration", "register", "eligible", "eligibility"],
        ),
        (
            ("day-ahead", "day ahead", "intraday"),
            ["day-ahead", "intraday", "exchange transition", "exchange_transition"],
        ),
        (
            ("transitory", "transition", "transitional", "transition model"),
            ["transitory", "transition", "transitional", "market transition", "electricity market transitory model"],
        ),
        (
            ("deregulation", "deregulate", "liberalization", "liberalisation"),
            ["deregulation", "deregulation plan", "market transition"],
        ),
        (
            ("market model", "market concept", "market design", "market architecture"),
            ["market model", "market concept", "market design", "transitory model", "target model"],
        ),
    ]
    for triggers, terms in phrase_rules:
        if any(_normalized_text(trigger) in normalized for trigger in triggers):
            for term in terms:
                _add(term)

    for token in re.findall(r"[\w\u10A0-\u10FF-]+", normalized):
        if len(token) < 4:
            continue
        _add(token)

    return boost_terms[:12]


def _lexical_query_text(
    query_text: str,
    filters: VectorRetrievalFilters,
) -> str:
    """Build a forgiving OR query for PostgreSQL ``websearch_to_tsquery``."""

    if not filters.boost_terms:
        return _normalized_text(str(query_text or "").replace('"', " "))
    terms = filters.boost_terms
    safe_terms: list[str] = []
    for term in terms:
        normalized = _normalized_text(str(term or "").replace('"', " "))
        if normalized and normalized not in safe_terms:
            safe_terms.append(normalized)
    return " OR ".join(f'"{term}"' for term in safe_terms)


def _reciprocal_rank_fusion(
    dense_chunks: list[VectorChunkRecord],
    lexical_chunks: list[VectorChunkRecord],
    *,
    top_k: int,
    rrf_k: int,
) -> list[VectorChunkRecord]:
    """Fuse independent ranked lists and preserve the dense record on overlap."""

    if not lexical_chunks:
        return dense_chunks[:top_k]

    dense_rank: dict[str, int] = {}
    lexical_rank: dict[str, int] = {}
    records: dict[str, VectorChunkRecord] = {}
    scores: dict[str, float] = {}
    denominator_offset = max(1, int(rrf_k))

    for rank, chunk in enumerate(dense_chunks, start=1):
        if chunk.id in dense_rank:
            continue
        dense_rank[chunk.id] = rank
        records[chunk.id] = chunk
        scores[chunk.id] = scores.get(chunk.id, 0.0) + (
            1.0 / (denominator_offset + rank)
        )
    for rank, chunk in enumerate(lexical_chunks, start=1):
        if chunk.id in lexical_rank:
            continue
        lexical_rank[chunk.id] = rank
        records.setdefault(chunk.id, chunk)
        scores[chunk.id] = scores.get(chunk.id, 0.0) + (
            1.0 / (denominator_offset + rank)
        )

    missing_rank = len(records) + 1
    ordered = [
        records[chunk_id]
        for chunk_id in sorted(
            records,
            key=lambda chunk_id: (
                -scores[chunk_id],
                dense_rank.get(chunk_id, missing_rank),
                lexical_rank.get(chunk_id, missing_rank),
                chunk_id,
            ),
        )
    ]
    from knowledge.vector_store import _section_key

    # The dense arm has had its limits per document and article, by similarity,
    # so they do not hold here again. Words alone find many chunks of an article
    # that repeats them: those beyond the first wait.
    picked: list[VectorChunkRecord] = []
    waiting: list[VectorChunkRecord] = []
    sections: set[str] = set()
    for chunk in ordered:
        section = _section_key(chunk)
        if chunk.id not in dense_rank and section in sections:
            waiting.append(chunk)
            continue
        picked.append(chunk)
        sections.add(section)
    return [*picked, *waiting][:top_k]


def build_vector_filters(
    question_analysis: Optional[QuestionAnalysis],
    *,
    query_text: str = "",
) -> VectorRetrievalFilters:
    """Convert question-analyzer output into retrieval filters."""

    if question_analysis is None:
        return VectorRetrievalFilters(
            preferred_topics=_extract_bridge_topics(query_text, None),
            boost_terms=_extract_boost_terms(query_text, None),
        )

    analyzer_topics = [
        candidate.name.value
        for candidate in sorted(
            question_analysis.knowledge.candidate_topics,
            key=lambda candidate: candidate.score,
            reverse=True,
        )
        if candidate.score >= ANALYZER_TOPIC_MIN_SCORE
    ][:4]
    bridge_topics = _extract_bridge_topics(query_text, question_analysis)
    topics: list[str] = []
    languages: list[str] = []

    def _add_topic(value: str) -> None:
        topic = str(value or "").strip()
        if topic and topic not in topics:
            topics.append(topic)

    def _add_language(value: object) -> None:
        code = getattr(value, "value", value)
        normalized = str(code or "").strip().lower()
        if not normalized or normalized == "other" or normalized in languages:
            return
        languages.append(normalized)

    for topic in bridge_topics:
        _add_topic(topic)
    for topic in analyzer_topics:
        if topic != "general_definitions":
            _add_topic(topic)
    for topic in analyzer_topics:
        if topic == "general_definitions":
            _add_topic(topic)

    _add_language(question_analysis.language.answer_language)
    _add_language(question_analysis.language.input_language)
    if question_analysis.canonical_query_en.strip():
        _add_language("en")

    return VectorRetrievalFilters(
        preferred_topics=topics,
        languages=languages,
        boost_terms=_extract_boost_terms(query_text, question_analysis),
    )


def _sparse_corpus_relaxed_similarity(
    store: "KnowledgeVectorStore",
    *,
    current_min_similarity: float,
) -> float | None:
    count_documents = getattr(store, "count_active_documents", None)
    if not callable(count_documents):
        return None
    try:
        active_documents = int(count_documents())
    except Exception:
        return None
    sparse_doc_limit = _int_env("VECTOR_KNOWLEDGE_SPARSE_CORPUS_MAX_DOCS", 2)
    if active_documents > sparse_doc_limit:
        return None
    relaxed = _float_env("VECTOR_KNOWLEDGE_SPARSE_MIN_SIMILARITY", 0.12)
    if relaxed >= current_min_similarity:
        return None
    return max(0.0, relaxed)


_LIGHT_TIER_TOP_K = 2


# Query-embedding memo: repeated questions skip the embedding API round trip.
# Keyed by provider class + model so a config change never serves stale
# vectors. Applied only to factory-built providers — explicitly injected
# providers (tests, ingestion) always embed directly. Size <= 0 disables.
_QUERY_EMBEDDING_CACHE: "OrderedDict[tuple[str, str, int, str, str, str, str], list[float]]" = OrderedDict()
_QUERY_EMBEDDING_CACHE_LOCK = threading.Lock()


def _embed_query_cached(provider, query_text: str) -> list[float]:
    max_size = _int_env("VECTOR_QUERY_EMBEDDING_CACHE_SIZE", 256)
    if max_size <= 0:
        return provider.embed_query(query_text)
    from knowledge.vector_embeddings import embedding_cache_identity

    key = (*embedding_cache_identity(provider), query_text)
    with _QUERY_EMBEDDING_CACHE_LOCK:
        cached = _QUERY_EMBEDDING_CACHE.get(key)
        if cached is not None:
            _QUERY_EMBEDDING_CACHE.move_to_end(key)
            return list(cached)
    embedding = provider.embed_query(query_text)
    with _QUERY_EMBEDDING_CACHE_LOCK:
        _QUERY_EMBEDDING_CACHE[key] = list(embedding)
        while len(_QUERY_EMBEDDING_CACHE) > max_size:
            _QUERY_EMBEDDING_CACHE.popitem(last=False)
    return embedding


def reset_query_embedding_cache() -> None:
    """Clear memoized query vectors after configuration or corpus changes."""
    with _QUERY_EMBEDDING_CACHE_LOCK:
        _QUERY_EMBEDDING_CACHE.clear()


def retrieve_vector_knowledge(
    query_text: str,
    *,
    retrieval_mode: VectorKnowledgeMode,
    question_analysis: Optional[QuestionAnalysis] = None,
    store: "KnowledgeVectorStore" | None = None,
    embedding_provider: "EmbeddingProvider" | None = None,
    tier: VectorRetrievalTier = VectorRetrievalTier.FULL,
) -> VectorKnowledgeBundle:
    """Fetch top vector chunks for a user query.

    ``tier`` (Phase D) lets callers shrink or skip the search for query
    shapes that won't consume the retrieved passages:

    * ``FULL`` — default top-K + over-fetch multiplier (~top_k * 3).
    * ``LIGHT`` — ``top_k=2`` and a tighter candidate pool (boost_terms
      no longer expand the candidate_k to ``top_k * 6``).  Skips the
      sparse-corpus similarity relaxation too — narrative data answers
      only sprinkle in context, so pulling noisy low-similarity chunks
      costs more prompt budget than it buys.
    * ``SKIP`` — returns an empty bundle immediately without touching
      the store or the embedder.
    """

    filters = build_vector_filters(question_analysis, query_text=query_text)

    if tier == VectorRetrievalTier.SKIP:
        return VectorKnowledgeBundle(
            query=query_text,
            retrieval_mode=retrieval_mode,
            strategy=RetrievalStrategy.not_run,
            strategy_version=RetrievalStrategyVersion.not_run_v1,
            top_k=0,
            chunk_count=0,
            chunks=[],
            filters=filters,
            outcome=VectorRetrievalOutcome.not_run,
        )

    if tier == VectorRetrievalTier.LIGHT:
        top_k = _LIGHT_TIER_TOP_K
        candidate_k = top_k * _int_env("VECTOR_KNOWLEDGE_SEARCH_MULTIPLIER", 3)
        # Intentionally do NOT expand candidate_k on boost_terms at LIGHT —
        # narrative data answers need a small, on-topic slice, not a noisy
        # deep pull.
    else:
        top_k = _int_env("VECTOR_KNOWLEDGE_TOP_K", 6)
        candidate_k = top_k * _int_env("VECTOR_KNOWLEDGE_SEARCH_MULTIPLIER", 3)
        if filters.boost_terms:
            candidate_k = max(candidate_k, top_k * 6)
    min_similarity = _float_env("VECTOR_KNOWLEDGE_MIN_SIMILARITY", 0.2)
    hybrid_mode = get_hybrid_retrieval_mode()
    failure_stage = VectorRetrievalFailureStage.store_initialization
    try:
        if store is None:
            from knowledge.vector_store import KnowledgeVectorStore

            store = KnowledgeVectorStore()
        failure_stage = VectorRetrievalFailureStage.provider_initialization
        if embedding_provider is None:
            from knowledge.vector_embeddings import get_embedding_provider

            embedding_provider = get_embedding_provider()
            failure_stage = VectorRetrievalFailureStage.query_embedding
            query_embedding = _embed_query_cached(embedding_provider, query_text)
        else:
            failure_stage = VectorRetrievalFailureStage.query_embedding
            query_embedding = embedding_provider.embed_query(query_text)
        from knowledge.vector_embeddings import embedding_index_identity

        current_embedding_identity = embedding_index_identity(
            embedding_provider
        )
        failure_stage = VectorRetrievalFailureStage.vector_search
        chunks = store.search_chunks(
            query_embedding=query_embedding,
            filters=filters,
            top_k=top_k,
            candidate_k=candidate_k,
            min_similarity=min_similarity,
            embedding_identity=current_embedding_identity,
        )
        if not chunks and filters.languages:
            relaxed_filters = filters.model_copy(update={"languages": []})
            chunks = store.search_chunks(
                query_embedding=query_embedding,
                filters=relaxed_filters,
                top_k=top_k,
                candidate_k=candidate_k,
                min_similarity=min_similarity,
                embedding_identity=current_embedding_identity,
            )
            filters = relaxed_filters
        if not chunks and filters.preferred_topics:
            log.info(
                "vector_retrieval: topic relaxation – clearing preferred_topics=%s",
                filters.preferred_topics,
            )
            relaxed_filters = filters.model_copy(update={"preferred_topics": []})
            chunks = store.search_chunks(
                query_embedding=query_embedding,
                filters=relaxed_filters,
                top_k=top_k,
                candidate_k=candidate_k,
                min_similarity=min_similarity,
                embedding_identity=current_embedding_identity,
            )
            filters = relaxed_filters
        # Sparse-corpus similarity relaxation: only at FULL tier. LIGHT skips
        # the fallback — a narrative data answer would rather have no extra
        # context than low-similarity noise in its summarizer prompt.
        if not chunks and tier == VectorRetrievalTier.FULL:
            relaxed_similarity = _sparse_corpus_relaxed_similarity(
                store,
                current_min_similarity=min_similarity,
            )
            if relaxed_similarity is not None:
                chunks = store.search_chunks(
                    query_embedding=query_embedding,
                    filters=filters,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    min_similarity=relaxed_similarity,
                    embedding_identity=current_embedding_identity,
                )
        dense_chunks = list(chunks)
        strategy = RetrievalStrategy.dense_with_deterministic_rerank
        strategy_version = (
            RetrievalStrategyVersion.dense_cosine_rerank_v2
        )
        hybrid_diagnostics = None
        if hybrid_mode is not HybridRetrievalMode.off:
            try:
                lexical_chunks = store.search_lexical_chunks(
                    query_text=_lexical_query_text(query_text, filters),
                    filters=filters,
                    candidate_k=candidate_k,
                    embedding_identity=current_embedding_identity,
                )
                fused_chunks = _reciprocal_rank_fusion(
                    dense_chunks,
                    lexical_chunks,
                    top_k=top_k,
                    rrf_k=_int_env("VECTOR_HYBRID_RRF_K", 60),
                )
                cutover_applied = hybrid_mode is HybridRetrievalMode.on
                hybrid_diagnostics = HybridRetrievalDiagnostics(
                    mode=hybrid_mode,
                    dense_chunk_ids=[
                        chunk.id for chunk in dense_chunks
                    ],
                    lexical_chunk_ids=[
                        chunk.id for chunk in lexical_chunks
                    ],
                    fused_chunks=fused_chunks,
                    cutover_applied=cutover_applied,
                )
                if cutover_applied:
                    chunks = fused_chunks
                    strategy = RetrievalStrategy.hybrid
                    strategy_version = (
                        RetrievalStrategyVersion.postgres_fts_rrf_v2
                    )
            except Exception as exc:
                safe_reason = _safe_failure_reason(exc)
                log.warning(
                    "Hybrid lexical retrieval unavailable reason=%s; "
                    "falling back to dense results",
                    safe_reason,
                )
                hybrid_diagnostics = HybridRetrievalDiagnostics(
                    mode=hybrid_mode,
                    dense_chunk_ids=[
                        chunk.id for chunk in dense_chunks
                    ],
                    lexical_failure=VectorRetrievalFailure(
                        stage=VectorRetrievalFailureStage.lexical_search,
                        reason=safe_reason,
                    ),
                )
        bundle = VectorKnowledgeBundle(
            query=query_text,
            retrieval_mode=retrieval_mode,
            strategy=strategy,
            strategy_version=strategy_version,
            top_k=top_k,
            chunk_count=len(chunks),
            chunks=chunks,
            filters=filters,
            hybrid_diagnostics=hybrid_diagnostics,
            outcome=(
                VectorRetrievalOutcome.matches
                if chunks
                else VectorRetrievalOutcome.no_matches
            ),
        )
        # Phase A.2: adjacency expansion. When mode != "off", fetch preceding
        # and following section chunks and stash them on ``bundle.adjacent_chunks``.
        # The pack function ignores this field until A.3 cutover, so behaviour
        # in shadow mode is byte-identical to today's prompt content.
        if _adjacency_mode() != "off" and bundle.chunks:
            around = _ChunksAround(bundle.chunks, store)
            bundle.adjacent_chunks = resolve_adjacent_chunks(bundle, store=around)
            bundle.paragraph_chunks = resolve_paragraph_chunks(bundle, store=around)
        # Phase B.3: reference expansion.  Same shadow/on/off pattern as
        # adjacency, independent env flag so the two expansion strategies
        # can be rolled out separately.  Pack function ignores
        # ``reference_chunks`` until B.4 cutover.
        if get_reference_expansion_mode() != "off" and bundle.chunks:
            bundle.reference_chunks = resolve_reference_chunks(bundle, store=store)
            bundle.definition_chunks = resolve_definition_chunks(bundle, store=store)
        if _adjacency_mode() != "off" and bundle.chunks:
            articles = _ArticlesOnce(store)
            bundle.article_chunks = resolve_article_chunks(bundle, store=articles)
            bundle.list_point_chunks = resolve_list_point_chunks(bundle, store=articles)
        return bundle
    except Exception as exc:
        safe_reason = _safe_failure_reason(exc)
        safe_error = f"{failure_stage.value}:{safe_reason}"
        log.warning(
            "Vector retrieval unavailable at stage=%s reason=%s "
            "cause_chain=%s provider_context=%s",
            failure_stage.value,
            safe_reason,
            _failure_cause_chain(exc),
            _failure_provider_context(exc),
        )
        return VectorKnowledgeBundle(
            query=query_text,
            retrieval_mode=retrieval_mode,
            strategy=RetrievalStrategy.dense_with_deterministic_rerank,
            strategy_version=(
                RetrievalStrategyVersion.dense_cosine_rerank_v2
            ),
            top_k=top_k,
            chunk_count=0,
            chunks=[],
            filters=filters,
            outcome=VectorRetrievalOutcome.unavailable,
            failure=VectorRetrievalFailure(
                stage=failure_stage,
                reason=safe_reason,
            ),
            error=safe_error,
        )


def resolve_adjacent_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list:
    """Return chunks immediately before and after each chunk in ``bundle``.

    Phase A.1 of the cross-reference plan: a pure adjacency lookup that does
    not yet feed packing. ``resolve_adjacent_chunks`` is called separately
    from the main retrieve path so the existing top-K result remains
    byte-identical until the env flag flips in A.2/A.3.

    Behaviour contract:
    - For each chunk in ``bundle``, fetch ``(document_id, chunk_index - 1)``
      and ``(document_id, chunk_index + 1)``.
    - ``chunk_index <= 0`` skips the preceding neighbour.
    - Chunks already in ``bundle`` are NOT returned (no self-shadow).
    - Duplicates across the input set are collapsed.
    - Returns an empty list if ``bundle`` is None / empty / errored.
    - Cross-document leakage is impossible — adjacency is keyed on
      ``(document_id, chunk_index)`` and the store query is exact-match.
    """

    if bundle is None or not bundle.chunks:
        return []
    if bundle.unavailable:
        # When the underlying retrieval errored we already returned an empty
        # bundle; adjacency is meaningless. Stay silent.
        return []

    seen_chunks: set[tuple[str, int]] = set()
    pairs: list[tuple[str, int]] = []
    for chunk in bundle.chunks:
        doc_id = str(chunk.document_id or "").strip()
        if not doc_id:
            continue
        idx = int(chunk.chunk_index or 0)
        seen_chunks.add((doc_id, idx))

    for chunk in bundle.chunks:
        doc_id = str(chunk.document_id or "").strip()
        if not doc_id:
            continue
        idx = int(chunk.chunk_index or 0)
        for neighbour in (idx - 1, idx + 1):
            if neighbour < 0:
                continue
            key = (doc_id, neighbour)
            if key in seen_chunks:
                continue
            seen_chunks.add(key)
            pairs.append(key)

    if not pairs:
        return []

    if store is None:
        from knowledge.vector_store import KnowledgeVectorStore

        store = KnowledgeVectorStore()
    try:
        return store.fetch_chunks_by_index(pairs)
    except Exception as exc:
        log.warning(
            "Adjacency expansion failed; continuing without it: %s", exc
        )
        return []


# Budgets for reference expansion.  Conservative defaults — sensible
# regulatory chunks rarely have more than a few outbound refs; chunks
# with dozens (long enumeration sections) would otherwise create
# expansion avalanches that bust the pack budget.  Tune in Phase B.5
# once production data is in.
REFERENCE_EXPANSION_PER_CHUNK_BUDGET = 3
REFERENCE_EXPANSION_TOTAL_BUDGET = 10
# Six primary chunks leave room for about three more in the prompt. A longer
# article gives no more than that: the packer tries every chunk it is given, so
# the rest would get in for being short, not for being cited.
REFERENCE_EXPANSION_PER_ARTICLE_LIMIT = 3

# The most chunks that one paragraph brings to be complete. More than 99 in 100
# paragraphs of the legal texts fit; the others are lists of definitions.
WHOLE_PARAGRAPH_LIMIT = 6

# An article of up to this length comes whole when a part of it was found or
# cited: the part alone does not show what the next point adds or excepts.
WHOLE_ARTICLE_MAX_CHARS = 8_000

# The space for the definitions of terms, besides that of the passages: within it
# they pushed out a paragraph that an answer needed. Four real questions used 40 to
# 53 defined names, 11,000 to 14,000 characters; those of a name that is like
# another one take about 5,000.
DEFINITIONS_MAX_CHARS = 5_000

# The space for what the letters in LIST_CASES mean, also besides the passages. The
# question about registration documents takes 3,400 characters.
LIST_CASES_MAX_CHARS = 6_000


def _cited_part_first(
    chunks: list[VectorChunkRecord], paragraphs: list[str]
) -> tuple[list[VectorChunkRecord], list[VectorChunkRecord]]:
    """Order the chunks of one article, given all of them in reading order.

    First where each cited paragraph starts, then the rest of those paragraphs.
    Second, apart from these, the article from its beginning.
    """
    starting: list[list[str]] = []  # paragraphs that start in each chunk
    continuing: list[str | None] = []  # the one it carries on from the chunk before
    last_paragraph = None
    text_before = ""
    for chunk in chunks:
        text = chunk.text_content
        starts = list(PARAGRAPH_START_RE.finditer(text))
        opening = (text[: starts[0].start()] if starts else text).strip()
        # A chunk repeats the end of the one before it. That is not more of the paragraph.
        continuing.append(None if text_before.endswith(opening) else last_paragraph)
        starting.append([canonical_paragraph_number(start.group(1)) for start in starts])
        if starts:
            last_paragraph = starting[-1][-1]
        text_before = text

    first: list[int] = []
    rest: list[int] = []
    for paragraph in map(canonical_paragraph_number, paragraphs):
        holding = [index for index, found in enumerate(starting) if paragraph in found]
        if not holding:
            continue
        # When the start is repeated, the later chunk has more of the paragraph.
        index = holding[-1]
        first.append(index)
        while index + 1 < len(chunks) and continuing[index + 1] == paragraph:
            index += 1
            rest.append(index)
    cited = list(dict.fromkeys([*first, *rest]))
    return (
        [chunks[index] for index in cited],
        [chunk for index, chunk in enumerate(chunks) if index not in cited],
    )


def _opening(chunk: VectorChunkRecord) -> str:
    """The text of a chunk before the first paragraph that starts in it."""
    start = PARAGRAPH_START_RE.search(chunk.text_content)
    return (chunk.text_content[: start.start()] if start else chunk.text_content).strip()


def _paragraph_starts(chunk: VectorChunkRecord) -> list[str]:
    return [canonical_paragraph_number(start.group(1)) for start in PARAGRAPH_START_RE.finditer(chunk.text_content)]


def _rest_of_paragraphs(found: VectorChunkRecord, article: dict[int, VectorChunkRecord]) -> list[VectorChunkRecord]:
    """Return what ``found`` lacks of the paragraphs that it begins and ends with.

    ``article`` has the chunks around it by ``chunk_index``. A paragraph of more
    than ``WHOLE_PARAGRAPH_LIMIT`` chunks gives nothing.
    """

    def adds(chunk: VectorChunkRecord, before: VectorChunkRecord) -> bool:
        # A chunk repeats the end of the one before it. That is nothing new.
        opening = _opening(chunk)
        return bool(opening) and not before.text_content.strip().endswith(opening)

    earlier: list[VectorChunkRecord] = []
    chunk = found
    while len(earlier) < WHOLE_PARAGRAPH_LIMIT:
        before = article.get(chunk.chunk_index - 1)
        # Also when it is only the last item of a list: the rest is further up.
        if before is None or not _opening(chunk):
            break
        earlier.insert(0, before)
        chunk = before
        if _paragraph_starts(before):
            break

    later: list[VectorChunkRecord] = []
    chunk = found
    paragraph = (_paragraph_starts(found) or [None])[-1]
    while len(later) < WHOLE_PARAGRAPH_LIMIT:
        after = article.get(chunk.chunk_index + 1)
        if after is None:
            break
        starts = _paragraph_starts(after)
        repeats_the_start = paragraph is not None and starts[:1] == [paragraph]
        if not repeats_the_start and not adds(after, chunk):
            break
        later.append(after)
        chunk = after
        if any(start != paragraph for start in starts):
            break

    if not _paragraph_starts(found):  # both are parts of the same paragraph
        whole = [*earlier, *later]
        return whole if len(whole) < WHOLE_PARAGRAPH_LIMIT else []
    return [chunk for part in (earlier, later) if len(part) < WHOLE_PARAGRAPH_LIMIT for chunk in part]


def _places_around(chunks: list[VectorChunkRecord], distance: int) -> list[tuple[str, int]]:
    return list(
        dict.fromkeys(
            (chunk.document_id, index)
            for chunk in chunks
            for index in range(max(0, chunk.chunk_index - distance), chunk.chunk_index + distance + 1)
            if index != chunk.chunk_index
        )
    )


class _ChunksAround:
    """Answers the lookups of both expansions by position from one database read."""

    def __init__(self, found: list[VectorChunkRecord], store: "KnowledgeVectorStore") -> None:
        self._found = found
        self._store = store
        self._chunks: list[VectorChunkRecord] | None = None

    def fetch_chunks_by_index(self, pairs: list[tuple[str, int]]) -> list[VectorChunkRecord]:
        if self._chunks is None:
            in_articles = [chunk for chunk in self._found if chunk.article_number]
            places = _places_around(self._found, 1) + _places_around(in_articles, WHOLE_PARAGRAPH_LIMIT)
            self._chunks = self._store.fetch_chunks_by_index(list(dict.fromkeys(places)))
        wanted = set(pairs)
        return [chunk for chunk in self._chunks if (chunk.document_id, chunk.chunk_index) in wanted]


def resolve_paragraph_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list[VectorChunkRecord]:
    """Return the rest of each paragraph that the chunks in ``bundle`` have only a part of.

    A list of documents or of persons is often one paragraph in several chunks,
    and only the first says what is listed. In the order of ``bundle.chunks``,
    each in reading order.
    """
    if bundle is None or bundle.unavailable:
        return []
    found = [chunk for chunk in bundle.chunks if chunk.article_number]
    if not found:
        return []
    if store is None:
        from knowledge.vector_store import KnowledgeVectorStore

        store = KnowledgeVectorStore()
    try:
        fetched = store.fetch_chunks_by_index(_places_around(found, WHOLE_PARAGRAPH_LIMIT))
    except Exception as exc:
        log.warning("Paragraph expansion failed; continuing without it: %s", exc)
        return []

    articles: dict[tuple[str, str], dict[int, VectorChunkRecord]] = defaultdict(dict)
    for chunk in [*fetched, *found]:
        articles[(chunk.document_id, chunk.article_number)][chunk.chunk_index] = chunk
    seen = {chunk.id for chunk in bundle.chunks}
    rest: list[VectorChunkRecord] = []
    for chunk in found:
        for part in _rest_of_paragraphs(chunk, articles[(chunk.document_id, chunk.article_number)]):
            if part.id not in seen:
                seen.add(part.id)
                rest.append(part)
    return rest


def _article_spellings(document: str, number: str) -> list[str]:
    """The article that was inserted after the 17th is ``17(4)`` in its own
    document, and may be ``17.4`` in one that cites it."""
    inserted = re.fullmatch(r"(\d+)\.(\d+)", number)
    if document and inserted:
        return [number, f"{inserted.group(1)}({inserted.group(2)})"]
    return [number]


def _cited_documents(chunk: VectorChunkRecord, ref: ChunkReference) -> list[str]:
    """The documents in which ``chunk`` cites this article: ``""`` for its own,
    the ``source_key`` of another. Without those that the library does not have."""
    places = re.finditer(rf"(?<!\w){re.escape(ref.raw_text)}", chunk.text_content) if ref.raw_text else ()
    named = [cited_document(chunk.text_content, place.start()) for place in places] or [""]
    return list(dict.fromkeys("" if name == chunk.source_key else name for name in named if name is not None))


def resolve_reference_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list:
    """Resolve each top-K chunk's ``outgoing_refs`` to actual chunks.

    Phase B.3 of the cross-reference plan: one-hop expansion via the
    canonical ``(document, article_number)`` lookup, in the document
    that the text names just before the reference, or in the citing one
    when it names none.  Of its own article a chunk brings the paragraphs that
    it cites and nothing else.  Chapter refs are deferred to B.5 — the store
    method for ``(document_id, chapter_number)`` lookup isn't built
    yet, and chapter cross-references account for only 13 of the 506
    refs across the live corpus.

    Behaviour contract:
    - Iterate ``bundle.chunks`` and collect article-kind outgoing
      references, applying a per-chunk budget so a single chunk with
      many refs can't blow the pack alone. The chunk's own article costs
      nothing: there is one for each chunk, in the same database read.
    - Apply a total request budget across all top-K chunks combined.
    - Drop pairs whose resolved chunk is already present in
      ``bundle.chunks`` (no self-shadow), or in ``bundle.paragraph_chunks``
      when those are packed.
    - Skip a reference into a law that the library does not have: the
      same number in the citing document is an unrelated article.
    - Deduplicate ``(document, article_number)`` pairs across the
      input set so multiple primaries that cite the same article only
      trigger one DB hit.
    - Return the articles in the order they were cited, each with its
      cited paragraphs first: up to ``WHOLE_PARAGRAPH_LIMIT`` chunks of
      these, or ``REFERENCE_EXPANSION_PER_ARTICLE_LIMIT`` chunks with
      the rest of the article if they are fewer.
    - Swallow store errors with a warning so the main retrieval path
      stays usable even if the expander breaks.
    """

    if bundle is None or not bundle.chunks or bundle.unavailable:
        return []

    # Build the set of already-known chunks so we never echo them back.
    seen_chunks: set[tuple[str, int]] = set()
    for chunk in bundle.chunks:
        doc_id = str(chunk.document_id or "").strip()
        if not doc_id:
            continue
        seen_chunks.add((doc_id, int(chunk.chunk_index or 0)))

    # The prompt has the rest of the found paragraphs before any reference.
    expanded = {
        (chunk.document_id, chunk.chunk_index)
        for chunk in (bundle.paragraph_chunks if get_adjacency_mode() == "on" else ())
    }
    seen_chunks |= expanded

    # Each cited article, with the paragraphs that the references to it name.
    # Its document is given by id if it is the citing one, otherwise by name.
    cited: dict[tuple[str, str], list[str]] = {}
    spellings: dict[tuple[str, str], list[str]] = {}
    # Those cited from outside, which may bring more than the cited paragraphs.
    followed: set[tuple[str, str]] = set()
    # Walk chunks in their retrieval order so per-chunk budgets apply
    # to the highest-scoring chunks first.
    for chunk in bundle.chunks:
        doc_id = str(chunk.document_id or "").strip()
        if not doc_id:
            continue
        for paragraph in own_article_paragraphs(chunk.text_content) if chunk.article_number else ():
            own = (doc_id, chunk.article_number)
            spellings[own] = [chunk.article_number]
            cited.setdefault(own, []).append(paragraph)
        per_chunk_count = 0
        # A reference that names a paragraph is more precise than one of a list
        # of articles, so it gets a lookup first.
        for ref in sorted(chunk.outgoing_refs or [], key=lambda ref: not ref.sub_number):
            # Skip self-article — would loop the chunk back to itself.
            # Skip chapter for now — handled separately in Phase B.5
            # once the chapter-resolver SQL lands.
            kind_value = getattr(ref.kind, "value", str(ref.kind or ""))
            if kind_value != "article":
                continue
            number = str(ref.number or "").strip()
            if not number:
                continue
            for named in _cited_documents(chunk, ref):
                key = (named or doc_id, number)
                if key not in followed:
                    # Only a new article costs a lookup.
                    if (
                        per_chunk_count >= REFERENCE_EXPANSION_PER_CHUNK_BUDGET
                        or len(followed) >= REFERENCE_EXPANSION_TOTAL_BUDGET
                    ):
                        continue
                    followed.add(key)
                    cited.setdefault(key, [])
                    spellings[key] = _article_spellings(named, number)
                    per_chunk_count += 1
                if ref.sub_number:
                    cited[key].append(ref.sub_number)

    if not cited:
        return []

    if store is None:
        from knowledge.vector_store import KnowledgeVectorStore

        store = KnowledgeVectorStore()
    try:
        resolved = store.fetch_chunks_by_article(
            [(key[0], number) for key in cited for number in spellings[key]]
        )
    except Exception as exc:
        log.warning(
            "Reference expansion failed; continuing without it: %s", exc
        )
        return []

    articles: dict[tuple[str, str], list[VectorChunkRecord]] = defaultdict(list)
    # The database returns the rows in any order.
    for chunk in sorted(resolved, key=lambda chunk: int(chunk.chunk_index or 0)):
        article = str(chunk.article_number or "").strip()
        for document in {str(chunk.document_id or "").strip(), chunk.source_key}:
            articles[(document, article)].append(chunk)

    # Drop chunks that are already in the primary bundle — adjacency
    # and reference expansion can legitimately collide with the top-K
    # set when the same article was directly matched and also cited.
    # They go after the ordering, which needs the whole article.
    references: list[VectorChunkRecord] = []
    for key, paragraphs in cited.items():
        article = next((articles[(key[0], number)] for number in spellings[key] if (key[0], number) in articles), [])
        cited_part, rest = _cited_part_first(article, paragraphs)
        brought = [chunk for chunk in cited_part if (chunk.document_id, chunk.chunk_index) not in seen_chunks]
        brought = brought[:WHOLE_PARAGRAPH_LIMIT]
        if key in followed:
            in_prompt = sum((chunk.document_id, chunk.chunk_index) in expanded for chunk in cited_part)
            rest = [chunk for chunk in rest if (chunk.document_id, chunk.chunk_index) not in seen_chunks]
            brought += rest[: max(0, REFERENCE_EXPANSION_PER_ARTICLE_LIMIT - len(brought) - in_prompt)]
        seen_chunks.update((chunk.document_id, int(chunk.chunk_index or 0)) for chunk in brought)
        references.extend(brought)
    return references


class _ArticlesOnce:
    """Answers both lookups of whole articles from one database read."""

    def __init__(self, store: "KnowledgeVectorStore") -> None:
        self._store = store
        self._read: dict[tuple[tuple[str, str], ...], list[VectorChunkRecord]] = {}

    def fetch_chunks_by_article(self, pairs: list[tuple[str, str]]) -> list[VectorChunkRecord]:
        key = tuple(pairs)
        if key not in self._read:
            self._read[key] = self._store.fetch_chunks_by_article(pairs)
        return self._read[key]


def _found_and_cited_articles(
    bundle: Optional[VectorKnowledgeBundle], store: "KnowledgeVectorStore" | None
) -> dict[tuple[str, str], list[VectorChunkRecord]]:
    """Return every chunk of the articles that were found, then of those cited, each in reading order."""
    if bundle is None or bundle.unavailable:
        return {}
    wanted = list(
        dict.fromkeys(
            (chunk.document_id, chunk.article_number)
            for chunk in [*bundle.chunks, *bundle.reference_chunks]
            if chunk.document_id and chunk.article_number
        )
    )
    if not wanted:
        return {}
    if store is None:
        from knowledge.vector_store import KnowledgeVectorStore

        store = KnowledgeVectorStore()
    try:
        fetched = store.fetch_chunks_by_article(wanted)
    except Exception as exc:
        log.warning("Article expansion failed; continuing without it: %s", exc)
        return {}

    articles: dict[tuple[str, str], list[VectorChunkRecord]] = {key: [] for key in wanted}
    for chunk in sorted(fetched, key=lambda chunk: int(chunk.chunk_index or 0)):
        articles.setdefault((chunk.document_id, chunk.article_number), []).append(chunk)
    return articles


def _comes_whole(article: list[VectorChunkRecord]) -> bool:
    return sum(len(part.text_content) for part in article) <= WHOLE_ARTICLE_MAX_CHARS


def resolve_article_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list[VectorChunkRecord]:
    """Return the rest of each short article that was found or cited.

    Found articles first, then cited ones, each in reading order. An article of
    more than ``WHOLE_ARTICLE_MAX_CHARS`` gives nothing.
    """
    articles = _found_and_cited_articles(bundle, store)
    if not articles:
        return []
    seen = {chunk.id for chunk in (*bundle.chunks, *bundle.paragraph_chunks, *bundle.reference_chunks)}
    return [
        chunk for article in articles.values() if _comes_whole(article) for chunk in article if chunk.id not in seen
    ]


def _paragraph(article: list[VectorChunkRecord], number: str) -> list[VectorChunkRecord]:
    """Return the chunks of one paragraph, or none if it has more than ``WHOLE_PARAGRAPH_LIMIT``."""
    chunks, _rest = _cited_part_first(article, [number])
    return chunks if len(chunks) <= WHOLE_PARAGRAPH_LIMIT else []


def resolve_list_point_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list[VectorChunkRecord]:
    """Return the points of long found articles that apply some items of a list in the passages.

    A list alone is a wrong answer for whoever a later point asks for less, or for
    something else. After the points come the other lists that they cite. In the
    laws of 2026-12-27 one article gives at most eight chunks, 7,000 characters.
    """
    articles = _found_and_cited_articles(bundle, store)
    if not articles:
        return []
    known = {chunk.id for chunk in (*bundle.chunks, *bundle.paragraph_chunks, *bundle.reference_chunks)}
    brought: dict[str, VectorChunkRecord] = {}
    for key in dict.fromkeys((chunk.document_id, chunk.article_number) for chunk in bundle.chunks):
        article = articles.get(key, [])
        if _comes_whole(article):
            continue
        lists = paragraphs_with_items(article, known)
        cases = [case for case in parse_list_cases(article) if any(paragraph in lists for paragraph, _ in case.uses)]
        points = [_paragraph(article, case.point.partition(" ")[0]) or [case.chunk] for case in cases]
        cited = [_paragraph(article, paragraph) for case in cases for paragraph, _ in case.uses]
        brought.update((chunk.id, chunk) for part in (*points, *cited) for chunk in part if chunk.id not in known)
    return list(brought.values())


def resolve_definition_chunks(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    store: "KnowledgeVectorStore" | None = None,
) -> list[VectorChunkRecord]:
    """Return the articles in which the laws define their terms."""
    if bundle is None or bundle.unavailable or not bundle.chunks:
        return []
    if store is None:
        from knowledge.vector_store import KnowledgeVectorStore

        store = KnowledgeVectorStore()
    try:
        return list(store.fetch_definition_chunks())
    except Exception as exc:
        log.warning("Definitions could not be read; continuing without them: %s", exc)
        return []


def _format_definitions(
    passages: str, definition_chunks: list[VectorChunkRecord], *, max_chars: int
) -> tuple[str, list[str]]:
    """Return the definitions of the terms that ``passages`` use, and the terms.

    The terms easiest to mix up come first; what does not fit in ``max_chars`` is left
    out, and so is a definition that is among the passages already.
    """
    heading = "LEGAL_DEFINITIONS (terms of the passages above, as the laws define them):"
    size = len(heading)
    entries: dict[str, list[str]] = defaultdict(list)
    names: list[str] = []
    found = _normalized_text(passages)
    for item in terms_used(passages, parse_definitions(definition_chunks)):
        if _normalized_text(item.definition) in found:
            continue
        source = f"{document_label(item.chunk)} | section: {item.chunk.section_title}"
        entry = f"- {item.term} − {item.definition}"
        cost = len(entry) + 1 + (0 if source in entries else len(source) + 1)
        if size + cost > max_chars:
            continue
        size += cost
        entries[source].append(entry)
        names.append(item.term)
    if not names:
        return "", []
    return "\n".join([heading, *(line for source, lines in entries.items() for line in (source, *lines))]), names


def _format_list_cases(chunks: list[VectorChunkRecord], *, max_chars: int) -> tuple[str, list[str]]:
    """Return what the points that cite a list by letter mean, and their places."""
    lines = [
        f"{LIST_CASES_HEADING} (points of the passages above that apply some items of a list in their article; "
        "each letter is followed by its item):"
    ]
    size = len(lines[0])
    source = ""
    names: list[str] = []
    for case in parse_list_cases(chunks):
        uses = (
            f"პუნქტი {paragraph}: " + ", ".join(f"„{letter}“ {text}".rstrip() for letter, text in items)
            for paragraph, items in case.uses
        )
        header = f"{document_label(case.chunk)} | section: {case.chunk.section_title}"
        new = [*([] if header == source else [header]), f"- პუნქტი {case.point} | {' | '.join(uses)}"]
        cost = sum(len(line) + 1 for line in new)
        if size + cost > max_chars:
            continue
        size += cost
        source = header
        lines.extend(new)
        names.append(f"{case.chunk.article_number}: {case.point}")
    return ("\n".join(lines), names) if names else ("", [])


def _format_chunk_header(
    chunk,
    *,
    index: int,
    tag: str = "",
) -> str:
    """Build the ``[N] doc | type: … | section: …`` header used by the
    packer.  ``tag`` (when non-empty) is appended as ``| {tag}`` so
    expansion chunks can flag context-vs-match for the LLM
    (``adjacent`` for Phase A.3, ``referenced`` for Phase B.4).
    """
    header = f"[{index}] {document_label(chunk)}"
    if chunk.document_type:
        header += f" | type: {chunk.document_type}"
    section_label = chunk.section_title or chunk.section_path
    if section_label:
        header += f" | section: {section_label}"
    if (
        chunk.section_path
        and _normalized_text(chunk.section_path) != _normalized_text(section_label)
    ):
        header += f" | locator: {chunk.section_path}"
    if chunk.page_start is not None:
        header += f" | page: {chunk.page_start}"
    if tag:
        header += f" | {tag}"
    return header


def _sort_adjacent_by_parent_score(
    primary_chunks: list,
    adjacent_chunks: list,
) -> list:
    """Order adjacency chunks by the similarity score of the primary chunk
    they neighbour, descending. When budget is tight the highest-priority
    adjacency packs first.

    A chunk in ``adjacent_chunks`` is considered the neighbour of any
    primary chunk in the same document with ``chunk_index`` differing by 1.
    A chunk that neighbours multiple primaries takes the highest score.
    """
    if not adjacent_chunks:
        return []
    scored = []
    for adj in adjacent_chunks:
        best_score = 0.0
        for primary in primary_chunks:
            if primary.document_id != adj.document_id:
                continue
            if abs(int(primary.chunk_index or 0) - int(adj.chunk_index or 0)) != 1:
                continue
            score = float(primary.similarity_score or 0.0)
            if score > best_score:
                best_score = score
        scored.append((best_score, adj))
    # Stable sort: ties keep original order, which matches DB return order
    # — irrelevant for correctness, helpful for trace reproducibility.
    scored.sort(key=lambda item: item[0], reverse=True)
    return [adj for _, adj in scored]


def _cites_article(chunk: VectorChunkRecord, document_id: str, source_key: str, article: str) -> bool:
    if (chunk.document_id, chunk.article_number) == (document_id, article) and own_article_paragraphs(chunk.text_content):
        return True
    for ref in chunk.outgoing_refs or []:
        if getattr(ref.kind, "value", str(ref.kind or "")) != "article":
            continue
        for named in _cited_documents(chunk, ref):
            same_document = named == source_key if named else chunk.document_id == document_id
            if same_document and article in _article_spellings(named, str(ref.number or "").strip()):
                return True
    return False


def _sort_references_by_parent_score(
    primary_chunks: list,
    reference_chunks: list,
) -> list:
    """Let the cited articles take turns, each time in descending order of the
    similarity score of the primary chunk that cited them.

    The resolver puts the cited part of an article first.  Taking turns packs
    that part of every article before the rest of any, so that when the pack
    budget is tight one article does not use it all.

    The article of a primary that cites its own paragraphs starts with
    ``REFERENCE_EXPANSION_PER_ARTICLE_LIMIT`` chunks before the others take a
    turn: what was found cannot be understood without them, and half a
    paragraph may lack the very item that is cited.

    A reference chunk is considered the target of any primary chunk whose
    ``outgoing_refs`` cite its article in its document.  A reference cited
    by multiple primaries takes the highest score.
    """
    if not reference_chunks:
        return []
    scored = []
    turns: Counter[tuple[str, str]] = Counter(
        {
            (primary.document_id, primary.article_number): -REFERENCE_EXPANSION_PER_ARTICLE_LIMIT
            for primary in primary_chunks
            if primary.article_number and own_article_paragraphs(primary.text_content)
        }
    )
    for ref_chunk in reference_chunks:
        best_score = 0.0
        ref_article = str(ref_chunk.article_number or "").strip()
        for primary in primary_chunks:
            score = float(primary.similarity_score or 0.0)
            if score > best_score and _cites_article(primary, ref_chunk.document_id, ref_chunk.source_key, ref_article):
                best_score = score
        article = (ref_chunk.document_id, ref_article)
        scored.append((turns[article], -best_score, ref_chunk))
        turns[article] += 1
    scored.sort(key=lambda item: item[:2])
    return [ref for _, _, ref in scored]


def _without_repeat(chunk: VectorChunkRecord, before: VectorChunkRecord) -> str:
    """The text of ``chunk`` without the lines at its start that end ``before``."""
    text, said = chunk.text_content.strip(), before.text_content.strip()
    new_from = 0
    for line_break in re.finditer(r"\n+", text):
        if said.endswith(text[: line_break.start()].rstrip()):
            new_from = line_break.end()
    return text[new_from:]


def pack_vector_knowledge_for_prompt(
    bundle: Optional[VectorKnowledgeBundle],
    *,
    max_chars: int | None = None,
) -> PackedVectorPrompt:
    """Pack retrieved chunks as prompt-safe context and expose included headers.

    Pack order (Phase B.4):

    1. **Primary** (``bundle.chunks``) — direct semantic matches. Always
       packs first; never displaced by expansion chunks. One that does not
       fit is left out and sets ``truncated=True``; the others still go in.
    2. **The rest of found paragraphs** (``bundle.paragraph_chunks``) —
       what a primary has only a part of, such as the items of a list.
       Packed when ``VECTOR_ADJACENCY_MODE == "on"``, tagged ``| adjacent``.
    3. **The points that change a list** (``bundle.list_point_chunks``) in the
       passages above. Packed when ``VECTOR_ADJACENCY_MODE == "on"``,
       tagged ``| adjacent``.
    4. **References** (``bundle.reference_chunks``) — chunks the
       primary cited explicitly via ``outgoing_refs``. Packed under the
       remaining budget when ``VECTOR_REFERENCE_EXPANSION_MODE == "on"``.
       Higher signal than adjacency because the citing chunk
       *deliberately* referred to them. Tagged ``| referenced``.
    5. **The rest of short articles** (``bundle.article_chunks``) that were
       found or cited. Packed when ``VECTOR_ADJACENCY_MODE == "on"``, tagged
       ``| adjacent``.
    6. **Adjacency** (``bundle.adjacent_chunks``) — siblings by
       ``chunk_index``. Packed last because they're "context bleed"
       rather than an intentional cross-reference. Packed under the
       remaining budget when ``VECTOR_ADJACENCY_MODE == "on"``. Tagged
       ``| adjacent``.

    After the passages come, when ``VECTOR_REFERENCE_EXPANSION_MODE == "on"``,
    the points that cite a list by letter with what the letters mean, up to
    ``LIST_CASES_MAX_CHARS``, and the definitions (``bundle.definition_chunks``)
    that the laws give to the terms used, up to ``DEFINITIONS_MAX_CHARS``. Both
    take their space besides ``max_chars``.

    Either expansion list is independently env-gated; either can be
    "off" while the other is "on". Both gated off → byte-identical to
    the pre-A.3/B.4 packer. A chunk in more than one list is packed once.

    Chunks repeat the end of the one before them, more than a fifth of the
    legal texts. When that one is in the prompt already, an expansion chunk
    leaves the repeat out and says which passage it continues.
    """

    if bundle is None or bundle.unavailable or not bundle.chunks:
        return PackedVectorPrompt(prompt="", headers=[], truncated=False)
    max_chars = max_chars or _int_env("VECTOR_KNOWLEDGE_MAX_CHARS", 9000)
    parts = ["EXTERNAL_SOURCE_PASSAGES:"]
    total_chars = len(parts[0])
    headers: list[str] = []
    packed_ids: set[str] = set()
    packed_places: dict[tuple[str, int], tuple[int, VectorChunkRecord]] = {}
    truncated = False
    dropped_primary = 0
    dropped_expansion = 0
    not_packed: dict[str, VectorChunkRecord] = {}
    next_index = 1
    for chunk in bundle.chunks:
        header = _format_chunk_header(chunk, index=next_index)
        body = chunk.text_content.strip()
        entry = f"{header}\n{body}"
        if total_chars + len(entry) + 2 > max_chars:
            truncated = True
            dropped_primary += 1
            not_packed[chunk.id] = chunk
            continue
        packed_ids.add(chunk.id)
        packed_places[(chunk.document_id, chunk.chunk_index)] = (next_index, chunk)
        parts.append(entry)
        headers.append(header)
        total_chars += len(entry) + 2
        next_index += 1

    def _try_pack_expansion(chunks_to_pack, *, tag: str) -> None:
        """Pack each expansion chunk under remaining budget. Individual
        entries that don't fit are skipped (``continue``, not ``break``)
        so smaller later entries still get a chance to fit. Mutates the
        outer ``parts``, ``headers``, ``total_chars``, ``next_index``,
        ``truncated`` via nonlocal."""
        nonlocal total_chars, next_index, truncated, dropped_expansion
        for chunk in chunks_to_pack:
            if chunk.id in packed_ids:
                continue
            header = _format_chunk_header(chunk, index=next_index, tag=tag)
            body = chunk.text_content.strip()
            before = packed_places.get((chunk.document_id, chunk.chunk_index - 1))
            if before is not None:
                new_text = _without_repeat(chunk, before[1])
                if new_text != body:
                    header += f" | continues [{before[0]}]"
                    body = new_text
            entry = f"{header}\n{body}"
            if total_chars + len(entry) + 2 > max_chars:
                truncated = True
                dropped_expansion += 1
                not_packed[chunk.id] = chunk
                continue
            packed_ids.add(chunk.id)
            packed_places[(chunk.document_id, chunk.chunk_index)] = (next_index, chunk)
            parts.append(entry)
            headers.append(header)
            total_chars += len(entry) + 2
            next_index += 1

    # The rest of what was found matters more than what it cites.
    if get_adjacency_mode() == "on":
        _try_pack_expansion(bundle.paragraph_chunks, tag="adjacent")
        _try_pack_expansion(bundle.list_point_chunks, tag="adjacent")

    # Phase B.4 cutover: pack reference chunks before adjacency. References
    # carry higher signal — the citing chunk explicitly cited them — so
    # they earn the remaining budget first when both expansion lists are on.
    if get_reference_expansion_mode() == "on" and bundle.reference_chunks:
        ordered_refs = _sort_references_by_parent_score(
            list(bundle.chunks), list(bundle.reference_chunks)
        )
        _try_pack_expansion(ordered_refs, tag="referenced")

    if get_adjacency_mode() == "on":
        _try_pack_expansion(bundle.article_chunks, tag="adjacent")

    # Phase A.3 cutover: pack adjacency chunks last under remaining budget.
    if get_adjacency_mode() == "on" and bundle.adjacent_chunks:
        ordered_adj = _sort_adjacent_by_parent_score(
            list(bundle.chunks), list(bundle.adjacent_chunks)
        )
        _try_pack_expansion(ordered_adj, tag="adjacent")

    list_cases, case_names = "", []
    if get_reference_expansion_mode() == "on":
        list_cases, case_names = _format_list_cases(
            [chunk for _index, chunk in packed_places.values()], max_chars=LIST_CASES_MAX_CHARS
        )
    definitions, defined_terms = "", []
    if get_reference_expansion_mode() == "on" and bundle.definition_chunks:
        definitions, defined_terms = _format_definitions(
            "\n".join(parts[1:]), list(bundle.definition_chunks), max_chars=DEFINITIONS_MAX_CHARS
        )

    dropped: dict[str, list[int]] = defaultdict(list)
    for chunk in not_packed.values():
        if chunk.id not in packed_ids:
            dropped[f"{chunk.source_key or document_label(chunk)} {chunk.article_number or ''}".strip()].append(chunk.chunk_index)

    return PackedVectorPrompt(
        prompt="\n\n".join([*parts, *(section for section in (list_cases, definitions) if section)]),
        headers=headers,
        truncated=truncated,
        dropped_primary_count=dropped_primary,
        dropped=dropped,
        dropped_expansion_count=dropped_expansion,
        defined_terms=tuple(defined_terms),
        list_cases=tuple(case_names),
    )


def format_vector_knowledge_for_prompt(bundle: Optional[VectorKnowledgeBundle], *, max_chars: int | None = None) -> str:
    """Format retrieved chunks as prompt-safe context."""

    return pack_vector_knowledge_for_prompt(bundle, max_chars=max_chars).prompt
