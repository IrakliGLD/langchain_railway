import os
import re

import pytest

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from contracts.question_analysis import (
    AnalysisMode,
    ClassificationInfo,
    KnowledgeInfo,
    KnowledgeTopicName,
    LanguageCode,
    LanguageInfo,
    PreferredPath,
    QueryType,
    QuestionAnalysis,
    RoutingInfo,
    SqlHints,
    ToolingInfo,
    TopicCandidate,
    VisualizationInfo,
)
from contracts.vector_knowledge import (
    HybridRetrievalMode,
    RetrievalStrategy,
    RetrievalStrategyVersion,
    VectorChunkRecord,
    VectorKnowledgeBundle,
    VectorKnowledgeMode,
    VectorRetrievalFailureStage,
    VectorRetrievalFilters,
    VectorRetrievalOutcome,
    VectorRetrievalTier,
)
from knowledge.vector_retrieval import (
    _lexical_query_text,
    _reciprocal_rank_fusion,
    build_vector_filters,
    format_vector_knowledge_for_prompt,
    get_hybrid_retrieval_mode,
    pack_vector_knowledge_for_prompt,
    resolve_adjacent_chunks,
    resolve_paragraph_chunks,
    resolve_reference_chunks,
    retrieve_vector_knowledge,
)


class FakeEmbeddingProvider:
    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeStore:
    def search_chunks(self, **kwargs):
        return [
            VectorChunkRecord(
                id="chunk-1",
                document_id="doc-1",
                document_title="Electricity Market Rules",
                source_key="rules-1",
                section_title="Settlement",
                text_content="Specific balancing settlement rule.",
                topics=["balancing_price"],
                similarity_score=0.91,
            )
        ]


def _hybrid_chunk(
    chunk_id: str,
    document_id: str,
    *,
    similarity: float | None,
) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=chunk_id,
        document_id=document_id,
        document_title=f"Document {document_id}",
        source_key=document_id,
        section_title=f"Section {chunk_id}",
        section_path=f"Section {chunk_id}",
        text_content=f"Evidence {chunk_id}.",
        similarity_score=similarity,
    )


def _analysis():
    return QuestionAnalysis(
        version="question_analysis_v1",
        raw_query="Why did balancing electricity price change?",
        canonical_query_en="Why did balancing electricity price change?",
        language=LanguageInfo(input_language=LanguageCode.EN, answer_language=LanguageCode.EN),
        classification=ClassificationInfo(
            query_type=QueryType.DATA_EXPLANATION,
            analysis_mode=AnalysisMode.ANALYST,
            intent="balancing_price_why",
            needs_clarification=False,
            confidence=0.95,
        ),
        routing=RoutingInfo(
            preferred_path=PreferredPath.SQL,
            needs_sql=True,
            needs_knowledge=True,
            prefer_tool=False,
        ),
        knowledge=KnowledgeInfo(
            candidate_topics=[TopicCandidate(name=KnowledgeTopicName.BALANCING_PRICE, score=0.9)]
        ),
        tooling=ToolingInfo(),
        sql_hints=SqlHints(),
        visualization=VisualizationInfo(
            chart_requested_by_user=False,
            chart_recommended=False,
            chart_confidence=0.0,
        ),
        analysis_requirements={"needs_driver_analysis": False, "derived_metrics": []},
    )


def test_build_vector_filters_uses_candidate_topics():
    filters = build_vector_filters(_analysis(), query_text="Why did balancing electricity price change?")
    assert filters.preferred_topics == ["balancing_price"]
    assert filters.languages == ["en"]
    assert "balancing" in filters.boost_terms


def test_lexical_query_uses_raw_terms_when_no_boost_terms_exist():
    assert _lexical_query_text(
        "CfD EU",
        VectorRetrievalFilters(),
    ) == "cfd eu"


def test_build_vector_filters_adds_english_fallback_for_translated_queries():
    analysis = _analysis().model_copy(
        update={
            "language": LanguageInfo(
                input_language=LanguageCode.KA,
                answer_language=LanguageCode.KA,
            ),
            "canonical_query_en": "Why did balancing electricity price change?",
        }
    )
    filters = build_vector_filters(
        analysis,
        query_text="რატომ შეიცვალა საბალანსო ელექტროენერგიის ფასი?",
    )
    assert filters.languages == ["ka", "en"]
    assert "balancing" in filters.boost_terms


def test_build_vector_filters_extracts_specific_boost_terms():
    analysis = _analysis().model_copy(
        update={
            "raw_query": "What regulations and procedures are required for electricity export?",
            "canonical_query_en": "What regulations and procedures are required for electricity export?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9)]
            ),
        }
    )
    filters = build_vector_filters(
        analysis,
        query_text="What regulations and procedures are required for electricity export?",
    )

    assert "electricity_export" in filters.preferred_topics
    assert "cross_border_trade" in filters.preferred_topics
    assert "market_structure" in filters.preferred_topics
    assert "export" in filters.boost_terms
    assert "registration" not in filters.boost_terms


def test_build_vector_filters_bridges_transitory_trade_eligibility_topics():
    analysis = _analysis().model_copy(
        update={
            "raw_query": "Who is eligible to trade on the electricity exchange during the electricity market transitory model?",
            "canonical_query_en": "Who is eligible to trade on the electricity exchange during the electricity market transitory model?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.95)]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.CONCEPTUAL_DEFINITION,
                analysis_mode=AnalysisMode.LIGHT,
                intent="transitory_exchange_eligibility",
                needs_clarification=False,
                confidence=1.0,
            ),
            "routing": RoutingInfo(
                preferred_path=PreferredPath.KNOWLEDGE,
                needs_sql=False,
                needs_knowledge=True,
                prefer_tool=False,
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="Who is eligible to trade on the electricity exchange during the electricity market transitory model?",
    )

    assert "electricity_market_transitory_model" in filters.preferred_topics
    assert "eligible_participants" in filters.preferred_topics
    assert "exchange_participation" in filters.preferred_topics
    assert "whoesale_market_participants" in filters.preferred_topics


def test_retrieve_vector_knowledge_returns_bundle():
    bundle = retrieve_vector_knowledge(
        "Why did balancing electricity price change?",
        retrieval_mode=VectorKnowledgeMode.shadow,
        question_analysis=_analysis(),
        store=FakeStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )
    assert bundle.chunk_count == 1
    assert bundle.chunks[0].document_title == "Electricity Market Rules"
    assert bundle.outcome is VectorRetrievalOutcome.matches
    assert (
        bundle.strategy
        is RetrievalStrategy.dense_with_deterministic_rerank
    )


@pytest.mark.parametrize(
    ("raw_mode", "expected"),
    [
        ("off", HybridRetrievalMode.off),
        ("shadow", HybridRetrievalMode.shadow),
        ("ON", HybridRetrievalMode.on),
        ("invalid", HybridRetrievalMode.off),
    ],
)
def test_get_hybrid_retrieval_mode_is_fail_closed(
    monkeypatch,
    raw_mode,
    expected,
):
    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", raw_mode)

    assert get_hybrid_retrieval_mode() is expected


def test_reciprocal_rank_fusion_is_deterministic_and_deduplicated():
    dense_a = _hybrid_chunk("chunk-a", "doc-a", similarity=0.90)
    dense_b = _hybrid_chunk("chunk-b", "doc-b", similarity=0.80)
    lexical_b = _hybrid_chunk("chunk-b", "doc-b", similarity=None)
    lexical_c = _hybrid_chunk("chunk-c", "doc-c", similarity=None)

    fused = _reciprocal_rank_fusion(
        [dense_a, dense_b],
        [lexical_b, lexical_c],
        top_k=3,
        rrf_k=60,
    )

    assert [chunk.id for chunk in fused] == [
        "chunk-b",
        "chunk-a",
        "chunk-c",
    ]
    assert fused[0].similarity_score == 0.80


def test_fusion_does_not_drop_a_better_ranked_chunk_for_one_of_another_document():
    """Both arms are ranked already. The limit per document compares similarity
    scores; on the far smaller fusion scores it applied to every chunk, so the
    first match by words gave way to the last ones of other documents."""
    dense = [_hybrid_chunk(f"{doc}{n}", doc, similarity=0.9) for n in range(3) for doc in ("a", "b", "c")]
    best_by_words = _hybrid_chunk("a9", "a", similarity=None)

    fused = _reciprocal_rank_fusion(dense, [best_by_words, *dense[:3]], top_k=9, rrf_k=60)

    assert "a9" in [chunk.id for chunk in fused]
    assert "c2" not in [chunk.id for chunk in fused]


def _of_article(chunk_id: str, article: str) -> VectorChunkRecord:
    return _hybrid_chunk(chunk_id, "a", similarity=0.9).model_copy(update={"section_path": article})


def test_fusion_keeps_the_best_match_by_meaning_when_its_article_is_there_already():
    """``list`` starts the paragraph that answers the question. ``other`` is a
    weaker passage of the same long article, but both arms found it."""
    others = [_of_article(f"a{number}", f"Article {number}") for number in range(7)]
    best, weaker = _of_article("list", "Article 3"), _of_article("other", "Article 3")

    fused = _reciprocal_rank_fusion([best, *others, weaker], [weaker, *others], top_k=9, rrf_k=60)

    assert {"list", "other"} <= {chunk.id for chunk in fused}


def test_fusion_adds_one_chunk_of_an_article_by_words_before_a_second():
    by_meaning = [_of_article("a1", "Article 1")]
    by_words = [_of_article("a2", "Article 1"), _of_article("b1", "Article 2"), _of_article("b2", "Article 2")]

    assert [chunk.id for chunk in _reciprocal_rank_fusion(by_meaning, by_words, top_k=2, rrf_k=60)] == ["a1", "b1"]
    assert [chunk.id for chunk in _reciprocal_rank_fusion(by_meaning, by_words, top_k=4, rrf_k=60)] == [
        "a1", "b1", "a2", "b2",
    ]


def test_hybrid_off_does_not_call_lexical_search(monkeypatch):
    class OffStore(FakeStore):
        def search_lexical_chunks(self, **kwargs):
            raise AssertionError("off mode must not run lexical retrieval")

    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", "off")

    bundle = retrieve_vector_knowledge(
        "Why did balancing electricity price change?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=_analysis(),
        store=OffStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.hybrid_diagnostics is None
    assert (
        bundle.strategy
        is RetrievalStrategy.dense_with_deterministic_rerank
    )


def test_hybrid_shadow_preserves_dense_chunks_and_records_fused_result(
    monkeypatch,
):
    dense = [
        _hybrid_chunk("chunk-a", "doc-a", similarity=0.90),
        _hybrid_chunk("chunk-b", "doc-b", similarity=0.80),
    ]
    lexical = [
        _hybrid_chunk("chunk-b", "doc-b", similarity=None),
        _hybrid_chunk("chunk-c", "doc-c", similarity=None),
    ]

    class ShadowStore:
        def search_chunks(self, **kwargs):
            return dense

        def search_lexical_chunks(self, **kwargs):
            return lexical

    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", "shadow")

    bundle = retrieve_vector_knowledge(
        "capacity market obligations",
        retrieval_mode=VectorKnowledgeMode.active,
        store=ShadowStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert [chunk.id for chunk in bundle.chunks] == [
        "chunk-a",
        "chunk-b",
    ]
    assert (
        bundle.strategy
        is RetrievalStrategy.dense_with_deterministic_rerank
    )
    assert bundle.hybrid_diagnostics is not None
    assert bundle.hybrid_diagnostics.mode is HybridRetrievalMode.shadow
    assert bundle.hybrid_diagnostics.cutover_applied is False
    assert [
        chunk.id
        for chunk in bundle.hybrid_diagnostics.fused_chunks
    ] == ["chunk-b", "chunk-a", "chunk-c"]


def test_hybrid_on_returns_fused_chunks(monkeypatch):
    dense = [
        _hybrid_chunk("chunk-a", "doc-a", similarity=0.90),
        _hybrid_chunk("chunk-b", "doc-b", similarity=0.80),
    ]
    lexical = [
        _hybrid_chunk("chunk-b", "doc-b", similarity=None),
        _hybrid_chunk("chunk-c", "doc-c", similarity=None),
    ]

    class OnStore:
        def search_chunks(self, **kwargs):
            return dense

        def search_lexical_chunks(self, **kwargs):
            return lexical

    class CountingEmbeddingProvider(FakeEmbeddingProvider):
        def __init__(self):
            self.calls = 0

        def embed_query(self, text):
            self.calls += 1
            return super().embed_query(text)

    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", "on")
    provider = CountingEmbeddingProvider()

    bundle = retrieve_vector_knowledge(
        "capacity market obligations",
        retrieval_mode=VectorKnowledgeMode.active,
        store=OnStore(),
        embedding_provider=provider,
    )

    assert [chunk.id for chunk in bundle.chunks] == [
        "chunk-b",
        "chunk-a",
        "chunk-c",
    ]
    assert bundle.strategy is RetrievalStrategy.hybrid
    assert (
        bundle.strategy_version
        is RetrievalStrategyVersion.postgres_fts_rrf_v2
    )
    assert bundle.hybrid_diagnostics is not None
    assert bundle.hybrid_diagnostics.cutover_applied is True
    assert provider.calls == 1


def test_hybrid_on_can_return_lexical_only_matches(monkeypatch):
    lexical = [
        _hybrid_chunk("chunk-lexical", "doc-lexical", similarity=None),
    ]

    class LexicalOnlyStore:
        def search_chunks(self, **kwargs):
            return []

        def search_lexical_chunks(self, **kwargs):
            return lexical

        def count_active_documents(self):
            return 3

    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", "on")

    bundle = retrieve_vector_knowledge(
        "rare exact regulatory phrase",
        retrieval_mode=VectorKnowledgeMode.active,
        store=LexicalOnlyStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.matches
    assert [chunk.id for chunk in bundle.chunks] == ["chunk-lexical"]
    assert bundle.strategy is RetrievalStrategy.hybrid
    assert (
        bundle.strategy_version
        is RetrievalStrategyVersion.postgres_fts_rrf_v2
    )


def test_hybrid_lexical_failure_falls_back_to_dense(monkeypatch):
    dense = [
        _hybrid_chunk("chunk-dense", "doc-dense", similarity=0.90),
    ]

    class FailingLexicalStore:
        def search_chunks(self, **kwargs):
            return dense

        def search_lexical_chunks(self, **kwargs):
            raise ConnectionError(
                "database host and credential must stay private"
            )

    monkeypatch.setenv("VECTOR_HYBRID_RETRIEVAL_MODE", "on")

    bundle = retrieve_vector_knowledge(
        "capacity market obligations",
        retrieval_mode=VectorKnowledgeMode.active,
        store=FailingLexicalStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.matches
    assert [chunk.id for chunk in bundle.chunks] == ["chunk-dense"]
    assert (
        bundle.strategy
        is RetrievalStrategy.dense_with_deterministic_rerank
    )
    assert bundle.failure is None
    assert bundle.error == ""
    assert bundle.hybrid_diagnostics is not None
    assert bundle.hybrid_diagnostics.lexical_failure is not None
    assert (
        bundle.hybrid_diagnostics.lexical_failure.stage
        is VectorRetrievalFailureStage.lexical_search
    )
    assert (
        bundle.hybrid_diagnostics.lexical_failure.reason
        == "ConnectionError"
    )


def test_retrieve_vector_knowledge_filters_by_embedding_index_identity():
    captured = {}

    class ProfiledEmbeddingProvider(FakeEmbeddingProvider):
        _provider_name = "gemini"
        _model = "gemini-embedding-001"
        _expected_dimension = 3
        _normalization_version = "v1"
        _corpus_version = "corpus-v2"
        _task_profile = "retrieval_document_query_v1"

    class CaptureStore(FakeStore):
        def search_chunks(self, **kwargs):
            captured.update(kwargs)
            return super().search_chunks(**kwargs)

    retrieve_vector_knowledge(
        "Why did balancing electricity price change?",
        retrieval_mode=VectorKnowledgeMode.shadow,
        question_analysis=_analysis(),
        store=CaptureStore(),
        embedding_provider=ProfiledEmbeddingProvider(),
    )

    assert captured["embedding_identity"] != "legacy"


def test_format_vector_knowledge_for_prompt_includes_source_headers():
    bundle = retrieve_vector_knowledge(
        "Why did balancing electricity price change?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=_analysis(),
        store=FakeStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )
    prompt = format_vector_knowledge_for_prompt(bundle, max_chars=1000)
    assert "EXTERNAL_SOURCE_PASSAGES:" in prompt
    assert "Electricity Market Rules" in prompt
    assert "Specific balancing settlement rule." in prompt


def test_format_vector_knowledge_for_prompt_includes_section_locator_when_available():
    bundle = VectorKnowledgeBundle(
        query="What does Article 14 say?",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=1,
        chunk_count=1,
        chunks=[
            VectorChunkRecord(
                id="chunk-1",
                document_id="doc-1",
                document_title="Electricity (Capacity) Market Rules",
                source_key="capacity-rules",
                section_title="Price formation",
                section_path="Article 14 > Price formation",
                text_content="Balancing price is formed under the stated conditions.",
            )
        ],
    )

    prompt = format_vector_knowledge_for_prompt(bundle, max_chars=1000)

    assert "section: Price formation" in prompt
    assert "locator: Article 14 > Price formation" in prompt


def test_retrieve_vector_knowledge_captures_provider_init_errors(monkeypatch):
    import knowledge.vector_retrieval as retrieval_module

    monkeypatch.setattr(
        retrieval_module,
        "_int_env",
        lambda name, default: default,
    )

    class FakeStore:
        def search_chunks(self, **kwargs):
            raise AssertionError("search_chunks should not be reached when provider init fails")

    def fail_provider():
        raise RuntimeError("gemini sdk missing; token=do-not-leak")

    monkeypatch.setattr("knowledge.vector_embeddings.get_embedding_provider", fail_provider)

    bundle = retrieve_vector_knowledge(
        "What is GENEX?",
        retrieval_mode=VectorKnowledgeMode.shadow,
        question_analysis=_analysis(),
        store=FakeStore(),
        embedding_provider=None,
    )

    assert bundle.chunk_count == 0
    assert bundle.outcome is VectorRetrievalOutcome.unavailable
    assert bundle.failure is not None
    assert (
        bundle.failure.stage
        is VectorRetrievalFailureStage.provider_initialization
    )
    assert bundle.failure.reason == "RuntimeError"
    assert "do-not-leak" not in bundle.error
    assert (
        bundle.strategy
        is RetrievalStrategy.dense_with_deterministic_rerank
    )


def test_retrieve_vector_knowledge_reports_no_matches_without_failure():
    class EmptyStore:
        def search_chunks(self, **kwargs):
            return []

        def count_active_documents(self):
            return 3

    bundle = retrieve_vector_knowledge(
        "Unrepresented subject",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=None,
        store=EmptyStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.no_matches
    assert bundle.failure is None
    assert bundle.error == ""


def test_retrieve_vector_knowledge_skip_is_typed_and_does_not_call_dependencies():
    class FailIfUsed:
        def __getattr__(self, name):
            raise AssertionError(f"{name} must not be accessed for SKIP")

    bundle = retrieve_vector_knowledge(
        "No retrieval needed",
        retrieval_mode=VectorKnowledgeMode.shadow,
        store=FailIfUsed(),
        embedding_provider=FailIfUsed(),
        tier=VectorRetrievalTier.SKIP,
    )

    assert bundle.outcome is VectorRetrievalOutcome.not_run
    assert bundle.strategy is RetrievalStrategy.not_run
    assert (
        bundle.strategy_version
        is RetrievalStrategyVersion.not_run_v1
    )
    assert bundle.top_k == 0


def test_retrieve_vector_knowledge_types_vector_search_failure():
    class FailingStore:
        def search_chunks(self, **kwargs):
            raise ConnectionError("database host and credential must stay private")

    bundle = retrieve_vector_knowledge(
        "What is GENEX?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=None,
        store=FailingStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.unavailable
    assert bundle.failure is not None
    assert bundle.failure.stage is VectorRetrievalFailureStage.vector_search
    assert bundle.failure.reason == "ConnectionError"
    assert "credential" not in bundle.error


def test_retrieve_vector_knowledge_types_401_query_embedding_failure():
    class AccessTokenError(RuntimeError):
        status_code = 401
        details = {
            "error": {
                "details": [
                    {"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"},
                ]
            }
        }

    class FailingEmbeddingProvider:
        def embed_query(self, text):
            raise AccessTokenError(
                "raw provider message; api_key=must-not-leak"
            )

    class FailIfSearched:
        def search_chunks(self, **kwargs):
            raise AssertionError("search must not run after embedding failure")

    bundle = retrieve_vector_knowledge(
        "What is GENEX?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=None,
        store=FailIfSearched(),
        embedding_provider=FailingEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.unavailable
    assert bundle.failure is not None
    assert (
        bundle.failure.stage
        is VectorRetrievalFailureStage.query_embedding
    )
    assert (
        bundle.failure.reason
        == "401/ACCESS_TOKEN_TYPE_UNSUPPORTED"
    )
    assert "must-not-leak" not in bundle.error


def test_retrieve_vector_knowledge_bounds_structured_failure_reason():
    class VerboseStructuredError(RuntimeError):
        details = {
            "error": {
                "details": [
                    {"reason": f"SAFE_PROVIDER_REASON_{index:02d}_ABCDEFGHIJKLMN"}
                    for index in range(8)
                ]
            }
        }

    class FailingEmbeddingProvider:
        def embed_query(self, text):
            raise VerboseStructuredError("raw message must remain private")

    bundle = retrieve_vector_knowledge(
        "What is GENEX?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=None,
        store=object(),
        embedding_provider=FailingEmbeddingProvider(),
    )

    assert bundle.outcome is VectorRetrievalOutcome.unavailable
    assert bundle.failure is not None
    assert 1 <= len(bundle.failure.reason) <= 128
    assert "raw message" not in bundle.error


def test_retrieve_vector_knowledge_retries_without_language_filter_when_empty():
    calls = []

    class RetryStore:
        def search_chunks(self, **kwargs):
            calls.append(kwargs["filters"].model_dump())
            if kwargs["filters"].languages:
                return []
            return [
                VectorChunkRecord(
                    id="chunk-ka-1",
                    document_id="doc-ka-1",
                    document_title="Electricity Day-Ahead and Intraday Market Rules",
                    source_key="exchange-rules-ka",
                    section_title="Participant registration",
                    text_content="Registration on the exchange is governed by the exchange operator rules.",
                    topics=["market_structure"],
                    language="ka",
                    similarity_score=0.88,
                )
            ]

    analysis = _analysis().model_copy(
        update={
            "raw_query": "What is the process for registering on the electricity exchange?",
            "canonical_query_en": "What is the process for registering on the electricity exchange?",
            "language": LanguageInfo(
                input_language=LanguageCode.EN,
                answer_language=LanguageCode.EN,
            ),
            "knowledge": KnowledgeInfo(
                candidate_topics=[TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9)]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.CONCEPTUAL_DEFINITION,
                analysis_mode=AnalysisMode.LIGHT,
                intent="exchange_registration",
                needs_clarification=False,
                confidence=0.9,
            ),
            "routing": RoutingInfo(
                preferred_path=PreferredPath.KNOWLEDGE,
                needs_sql=False,
                needs_knowledge=True,
                prefer_tool=False,
            ),
        }
    )

    bundle = retrieve_vector_knowledge(
        "What is the process for registering on the electricity exchange?",
        retrieval_mode=VectorKnowledgeMode.shadow,
        question_analysis=analysis,
        store=RetryStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.chunk_count == 1
    assert bundle.chunks[0].language == "ka"
    assert len(calls) == 2
    assert calls[0]["languages"] == ["en"]
    assert calls[1]["languages"] == []


def test_retrieve_vector_knowledge_expands_candidate_window_when_boost_terms_exist():
    captured = {}

    class CaptureStore:
        def search_chunks(self, **kwargs):
            captured.setdefault("candidate_k", []).append(kwargs["candidate_k"])
            return []

    analysis = _analysis().model_copy(
        update={
            "raw_query": "What regulations and procedures are required for electricity export?",
            "canonical_query_en": "What regulations and procedures are required for electricity export?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9)]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.CONCEPTUAL_DEFINITION,
                analysis_mode=AnalysisMode.LIGHT,
                intent="export_rules",
                needs_clarification=False,
                confidence=1.0,
            ),
            "routing": RoutingInfo(
                preferred_path=PreferredPath.KNOWLEDGE,
                needs_sql=False,
                needs_knowledge=True,
                prefer_tool=False,
            ),
        }
    )

    bundle = retrieve_vector_knowledge(
        "What regulations and procedures are required for electricity export?",
        retrieval_mode=VectorKnowledgeMode.shadow,
        question_analysis=analysis,
        store=CaptureStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.chunk_count == 0
    assert captured["candidate_k"] == [36, 36, 36]


def test_retrieve_vector_knowledge_relaxes_similarity_for_sparse_corpus():
    calls = []

    class SparseCorpusStore:
        def count_active_documents(self):
            return 1

        def search_chunks(self, **kwargs):
            calls.append(kwargs["min_similarity"])
            if kwargs["min_similarity"] >= 0.2:
                return []
            return [
                VectorChunkRecord(
                    id="chunk-export-1",
                    document_id="doc-export-1",
                    document_title="Electricity (Capacity) Market Rules",
                    source_key="transitory-capacity-rules",
                    section_title="Import and export conditions",
                    text_content="Import and export transactions are governed by the market rules.",
                    topics=["electricity_export", "cross_border_trade"],
                    language="ka",
                    similarity_score=0.14,
                )
            ]

    analysis = _analysis().model_copy(
        update={
            "raw_query": "What regulations and procedures are required for electricity export?",
            "canonical_query_en": "What regulations and procedures are required for electricity export?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[TopicCandidate(name=KnowledgeTopicName.GENERAL_DEFINITIONS, score=0.95)]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.CONCEPTUAL_DEFINITION,
                analysis_mode=AnalysisMode.LIGHT,
                intent="export_rules",
                needs_clarification=False,
                confidence=1.0,
            ),
            "routing": RoutingInfo(
                preferred_path=PreferredPath.KNOWLEDGE,
                needs_sql=False,
                needs_knowledge=True,
                prefer_tool=False,
            ),
            "language": LanguageInfo(
                input_language=LanguageCode.KA,
                answer_language=LanguageCode.KA,
            ),
        }
    )

    bundle = retrieve_vector_knowledge(
        "What regulations and procedures are required for electricity export?",
        retrieval_mode=VectorKnowledgeMode.active,
        question_analysis=analysis,
        store=SparseCorpusStore(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.chunk_count == 1
    # After topic relaxation fires (call 3), preferred_topics is cleared;
    # similarity relaxation (call 4) finds the chunk with the relaxed threshold.
    assert bundle.filters.preferred_topics == []
    assert calls == [0.2, 0.2, 0.2, 0.12]


def test_build_vector_filters_bridges_deregulation_topics():
    analysis = _analysis().model_copy(
        update={
            "raw_query": "What is the deregulation plan for electricity power plants?",
            "canonical_query_en": "What is the deregulation plan for electricity power plants?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[
                    TopicCandidate(name=KnowledgeTopicName.GENERAL_DEFINITIONS, score=0.8),
                    TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.7),
                ]
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="What is the deregulation plan for electricity power plants?",
    )

    assert "deregulation_plan" in filters.preferred_topics
    assert "market_design" in filters.preferred_topics
    assert "market_transition" in filters.preferred_topics


def test_build_vector_filters_bridges_market_concept_topics():
    analysis = _analysis().model_copy(
        update={
            "raw_query": "What is the electricity market model concept?",
            "canonical_query_en": "What is the electricity market model concept?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[
                    TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9),
                ]
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="What is the electricity market model concept?",
    )

    assert "market_design" in filters.preferred_topics
    assert "electricity_market_transitory_model" in filters.preferred_topics
    assert "electricity_market_target_model" in filters.preferred_topics


def test_build_vector_filters_preserves_raw_query_market_concept_hint():
    analysis = _analysis().model_copy(
        update={
            "raw_query": "Who can trade on the exchange in the market concept?",
            "canonical_query_en": "Who is eligible to trade on the exchange in the transitory market model?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[
                    TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9),
                ]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.REGULATORY_PROCEDURE,
                analysis_mode=AnalysisMode.LIGHT,
                intent="transitory_exchange_eligibility",
                needs_clarification=False,
                confidence=1.0,
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="Who is eligible to trade on the exchange in the transitory market model?",
    )

    assert "market_design" in filters.preferred_topics


def test_topic_overlap_boost_in_scoring():
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _topic_overlap_boost

    chunk_with_match = VectorChunkRecord(
        id="c1",
        document_id="d1",
        document_title="Doc",
        source_key="src",
        section_title="Sec",
        text_content="Text",
        topics=["deregulation_plan", "market_design"],
        language="ka",
        similarity_score=0.5,
    )
    chunk_without_match = VectorChunkRecord(
        id="c2",
        document_id="d2",
        document_title="Doc2",
        source_key="src2",
        section_title="Sec2",
        text_content="Text2",
        topics=["unrelated_topic"],
        language="ka",
        similarity_score=0.5,
    )

    preferred = ["deregulation_plan", "market_design", "market_transition"]

    boost_match = _topic_overlap_boost(chunk_with_match, preferred)
    boost_no_match = _topic_overlap_boost(chunk_without_match, preferred)

    assert boost_match > 0.0
    assert boost_no_match == 0.0
    assert boost_match >= 0.15  # 2 topic matches → at least 0.20


# ---------------------------------------------------------------------------
# Fix #3 (2026-05-16) — topic-affinity mismatch penalty.
#
# Q4 production trace 4cda8fdd: query about wholesale guaranteed-source
# generators retrieved chunks from a net-metering RETAIL document because
# embedding similarity matched superficial words ("generator", "surplus",
# "forecast") and the existing positive-only boost left zero-overlap
# chunks untouched. The new symmetric penalty breaks ties in favor of
# on-topic chunks.
# ---------------------------------------------------------------------------


def test_topic_mismatch_penalty_fires_on_zero_overlap():
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _topic_mismatch_penalty

    off_topic_chunk = VectorChunkRecord(
        id="c1",
        document_id="d1",
        document_title="Net Metering Rules",
        source_key="retail",
        section_title="Sec",
        text_content="micro generator surplus",
        topics=["net_metering", "micro_generator"],
        language="ka",
        similarity_score=0.6,
    )
    preferred = ["market_structure", "cfd_ppa", "tariffs"]

    penalty = _topic_mismatch_penalty(off_topic_chunk, preferred)
    assert penalty < 0.0, "expected a negative penalty for zero-overlap chunk"


def test_topic_mismatch_penalty_silent_when_overlap_present():
    """When there's any overlap, the boost handles scoring; penalty must be 0."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _topic_mismatch_penalty

    on_topic_chunk = VectorChunkRecord(
        id="c1",
        document_id="d1",
        document_title="Doc",
        source_key="src",
        section_title="Sec",
        text_content="text",
        topics=["market_structure", "cfd_ppa"],
        language="ka",
        similarity_score=0.6,
    )
    preferred = ["market_structure", "tariffs"]

    assert _topic_mismatch_penalty(on_topic_chunk, preferred) == 0.0


def test_topic_mismatch_penalty_silent_when_either_side_empty():
    """Insufficient information — no penalty when we can't compare topic sets."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _topic_mismatch_penalty

    untagged_chunk = VectorChunkRecord(
        id="c1",
        document_id="d1",
        document_title="Doc",
        source_key="src",
        section_title="Sec",
        text_content="text",
        topics=[],
        language="ka",
        similarity_score=0.6,
    )
    tagged_chunk = VectorChunkRecord(
        id="c2",
        document_id="d2",
        document_title="Doc",
        source_key="src",
        section_title="Sec",
        text_content="text",
        topics=["tariffs"],
        language="ka",
        similarity_score=0.6,
    )
    assert _topic_mismatch_penalty(untagged_chunk, ["market_structure"]) == 0.0
    assert _topic_mismatch_penalty(tagged_chunk, []) == 0.0


def test_candidate_retrieval_score_penalises_off_topic_chunks():
    """End-to-end: an off-topic chunk with raw-similarity advantage can be
    overtaken by an on-topic chunk after boost+penalty are applied. This
    is the Q4 scoring scenario reduced to its tie-break shape."""
    from contracts.vector_knowledge import VectorChunkRecord, VectorRetrievalFilters
    from knowledge.vector_store import _candidate_retrieval_score

    # The off-topic chunk has slightly higher raw similarity but its
    # topic set has zero overlap with preferred_topics.
    off_topic = VectorChunkRecord(
        id="c_off",
        document_id="d_retail",
        document_title="Net Metering Extract",
        source_key="retail_market_rules",
        section_title="Article 7",
        text_content="micro generator surplus forecast",
        topics=["net_metering", "micro_generator"],
        language="ka",
        similarity_score=0.55,
    )
    # The on-topic chunk has slightly lower raw similarity but matches one
    # of the analyzer's preferred topics.
    on_topic = VectorChunkRecord(
        id="c_on",
        document_id="d_wholesale",
        document_title="Transitory Market Rules",
        source_key="transitory_market_rules",
        section_title="Article 14",
        text_content="balancing settlement",
        topics=["market_structure"],
        language="ka",
        similarity_score=0.53,
    )
    filters = VectorRetrievalFilters(
        preferred_topics=["market_structure", "cfd_ppa", "tariffs"],
    )

    score_off = _candidate_retrieval_score(off_topic, filters=filters)
    score_on = _candidate_retrieval_score(on_topic, filters=filters)

    # The on-topic chunk should now win the tie thanks to boost + penalty.
    assert score_on > score_off, (
        f"on-topic chunk should rank higher after Fix #3; "
        f"got on={score_on:.4f}, off={score_off:.4f}"
    )


def test_topic_mismatch_penalty_disabled_when_env_zero(monkeypatch):
    """The operator can disable the penalty by setting the env var to 0."""
    import importlib

    import knowledge.vector_store as vs

    monkeypatch.setenv("VECTOR_TOPIC_AFFINITY_MISMATCH_PENALTY", "0")
    reloaded = importlib.reload(vs)
    try:
        from contracts.vector_knowledge import VectorChunkRecord

        chunk = VectorChunkRecord(
            id="c1",
            document_id="d1",
            document_title="Doc",
            source_key="src",
            section_title="Sec",
            text_content="text",
            topics=["net_metering"],
            language="ka",
            similarity_score=0.6,
        )
        assert reloaded._topic_mismatch_penalty(chunk, ["market_structure"]) == 0.0
    finally:
        # Restore the module state for any subsequent test using the default.
        monkeypatch.delenv("VECTOR_TOPIC_AFFINITY_MISMATCH_PENALTY", raising=False)
        importlib.reload(vs)


# ---------------------------------------------------------------------------
# Fix B (2026-05-16) — document-level domain mismatch penalty.
#
# Q4 production retest (after Fix #3) still pulled net-metering RETAIL
# chunks for the wholesale guaranteed-source query because net-metering
# chunks happen to be tagged with ``"tariffs"`` (overlapping with the
# analyzer's preferred_topics) — so the zero-overlap penalty never fired.
# Fix B adds a document-level penalty that doesn't depend on topic-tag
# overlap at all.
# ---------------------------------------------------------------------------


def test_document_domain_penalty_fires_on_retail_doc_for_wholesale_query():
    """Q4 scenario: chunk's document_title contains 'net metering' and
    the analyzer's preferred_topics include wholesale-domain markers."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _document_domain_mismatch_penalty

    retail_chunk = VectorChunkRecord(
        id="c1",
        document_id="d_retail",
        document_title="Extract about net metering and net billing from the 'Electricity Retail Market Rules'",
        source_key="retail_market_rules_net_metering",
        section_title="Article 45(1)",
        text_content="micro generator surplus",
        topics=["tariffs", "net_metering"],  # has overlap with preferred — boost would normally fire
        language="ka",
        similarity_score=0.6,
    )
    preferred = ["market_structure", "cfd_ppa", "tariffs"]

    penalty = _document_domain_mismatch_penalty(retail_chunk, preferred)
    assert penalty < 0.0, "expected a document-domain penalty for retail doc in wholesale query"


def test_document_domain_penalty_silent_when_no_wholesale_intent():
    """When the query is NOT clearly wholesale (no balancing/cfd_ppa/etc.),
    the document-domain penalty does not fire."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _document_domain_mismatch_penalty

    chunk = VectorChunkRecord(
        id="c1",
        document_id="d_retail",
        document_title="Net metering extract",
        source_key="retail",
        section_title="Sec",
        text_content="text",
        topics=["net_metering"],
        language="ka",
        similarity_score=0.6,
    )
    # preferred_topics are conceptual / general — not wholesale-specific
    assert _document_domain_mismatch_penalty(chunk, ["general_definitions"]) == 0.0


def test_document_domain_penalty_silent_on_wholesale_document():
    """A Transitory Market Rules chunk does not get penalised by the
    document-domain check."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _document_domain_mismatch_penalty

    chunk = VectorChunkRecord(
        id="c1",
        document_id="d_wholesale",
        document_title="Transitory Electricity Market Rules",
        source_key="transitory_market_rules",
        section_title="Article 14",
        text_content="balancing settlement",
        topics=["balancing_price", "market_structure"],
        language="ka",
        similarity_score=0.6,
    )
    assert _document_domain_mismatch_penalty(chunk, ["market_structure", "cfd_ppa"]) == 0.0


def test_document_domain_penalty_recognises_georgian_markers():
    """Georgian-titled documents with retail markers must also fire the penalty."""
    from contracts.vector_knowledge import VectorChunkRecord
    from knowledge.vector_store import _document_domain_mismatch_penalty

    georgian_retail = VectorChunkRecord(
        id="c1",
        document_id="d_retail_ka",
        document_title="ნეტო აღრიცხვის წესები",
        source_key="net_metering_ka",
        section_title="მუხლი 45(1)",
        text_content="text",
        topics=["tariffs"],
        language="ka",
        similarity_score=0.6,
    )
    assert _document_domain_mismatch_penalty(
        georgian_retail, ["market_structure", "cfd_ppa"]
    ) < 0.0


def test_q4_scenario_retail_chunk_loses_to_wholesale_chunk():
    """End-to-end Fix B: even when the retail chunk has topic overlap on
    ``tariffs`` AND a small embedding advantage, the document-domain
    penalty pushes it below a legitimate wholesale chunk."""
    from contracts.vector_knowledge import VectorChunkRecord, VectorRetrievalFilters
    from knowledge.vector_store import _candidate_retrieval_score

    # Retail chunk: has overlap on 'tariffs' (would normally get +0.15 boost)
    # AND slightly higher embedding similarity (0.60 vs 0.55).
    retail = VectorChunkRecord(
        id="c_retail",
        document_id="d_retail",
        document_title="Extract about net metering and net billing from the 'Electricity Retail Market Rules'",
        source_key="net_metering_extract",
        section_title="Article 45(1)",
        text_content="micro generator surplus forecast",
        topics=["tariffs", "net_metering"],
        language="ka",
        similarity_score=0.60,
    )
    # Wholesale chunk: lower embedding similarity but on-domain.
    wholesale = VectorChunkRecord(
        id="c_wholesale",
        document_id="d_wholesale",
        document_title="Transitory Electricity Market Rules",
        source_key="transitory_market_rules",
        section_title="Article 21",
        text_content="guaranteed capacity source obligations",
        topics=["market_structure"],
        language="ka",
        similarity_score=0.55,
    )
    filters = VectorRetrievalFilters(
        preferred_topics=["market_structure", "cfd_ppa", "tariffs"],
    )

    score_retail = _candidate_retrieval_score(retail, filters=filters)
    score_wholesale = _candidate_retrieval_score(wholesale, filters=filters)

    assert score_wholesale > score_retail, (
        f"Fix B should let the wholesale chunk win over the retail chunk; "
        f"got wholesale={score_wholesale:.4f}, retail={score_retail:.4f}"
    )


def test_document_domain_penalty_disabled_when_env_zero(monkeypatch):
    """Operator can disable the document-domain penalty independently."""
    import importlib

    import knowledge.vector_store as vs

    monkeypatch.setenv("VECTOR_DOCUMENT_DOMAIN_PENALTY", "0")
    reloaded = importlib.reload(vs)
    try:
        from contracts.vector_knowledge import VectorChunkRecord

        chunk = VectorChunkRecord(
            id="c1",
            document_id="d_retail",
            document_title="Net metering extract",
            source_key="retail",
            section_title="Sec",
            text_content="text",
            topics=["net_metering"],
            language="ka",
            similarity_score=0.6,
        )
        assert reloaded._document_domain_mismatch_penalty(
            chunk, ["market_structure", "cfd_ppa"]
        ) == 0.0
    finally:
        monkeypatch.delenv("VECTOR_DOCUMENT_DOMAIN_PENALTY", raising=False)
        importlib.reload(vs)


def test_pack_vector_knowledge_for_prompt_reports_packed_headers():
    bundle = VectorKnowledgeBundle(
        query="Who is eligible to trade?",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=2,
        chunk_count=2,
        chunks=[
            VectorChunkRecord(
                id="chunk-1",
                document_id="doc-1",
                document_title="Electricity (Capacity) Market Rules",
                source_key="capacity-rules",
                section_title="Participant registration",
                text_content="Short registration rule.",
            ),
            VectorChunkRecord(
                id="chunk-2",
                document_id="doc-2",
                document_title="Electricity Market Model Concept",
                source_key="market-concept",
                section_title="Wholesale market subjects",
                text_content="X" * 300,
            ),
        ],
    )

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=140)

    assert packed.headers == [
        "[1] Electricity (Capacity) Market Rules | section: Participant registration"
    ]
    assert packed.truncated is True
    assert "Electricity (Capacity) Market Rules" in packed.prompt


def test_build_vector_filters_compound_exchange_registration():
    """When both 'exchange' and 'registration' appear, specific exchange
    registration topics must be generated — not just the broad individual ones."""
    analysis = _analysis().model_copy(
        update={
            "raw_query": "What is the registration process for the power exchange?",
            "canonical_query_en": "What is the registration process for the power exchange?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[
                    TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9),
                ]
            ),
            "classification": ClassificationInfo(
                query_type=QueryType.CONCEPTUAL_DEFINITION,
                analysis_mode=AnalysisMode.LIGHT,
                intent="exchange_registration_process",
                needs_clarification=False,
                confidence=1.0,
            ),
            "routing": RoutingInfo(
                preferred_path=PreferredPath.KNOWLEDGE,
                needs_sql=False,
                needs_knowledge=True,
                prefer_tool=False,
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="What is the registration process for the power exchange?",
    )

    # Compound topics must appear (specific to exchange registration)
    assert "participant_registration" in filters.preferred_topics
    assert "exchange_registration" in filters.preferred_topics
    # Broad topics still present but ranked lower
    assert "eligible_participants" in filters.preferred_topics
    assert "exchange_rules" in filters.preferred_topics
    # Compound boost terms
    assert "exchange registration" in filters.boost_terms
    assert "participant registration" in filters.boost_terms


def test_build_vector_filters_plain_registration_no_compound_topics():
    """When only 'registration' appears without 'exchange', compound
    exchange topics should NOT be generated."""
    analysis = _analysis().model_copy(
        update={
            "raw_query": "What is the wholesale registration process?",
            "canonical_query_en": "What is the wholesale registration process?",
            "knowledge": KnowledgeInfo(
                candidate_topics=[
                    TopicCandidate(name=KnowledgeTopicName.MARKET_STRUCTURE, score=0.9),
                ]
            ),
        }
    )

    filters = build_vector_filters(
        analysis,
        query_text="What is the wholesale registration process?",
    )

    # No compound exchange topics
    assert "participant_registration" not in filters.preferred_topics
    assert "exchange_registration" not in filters.preferred_topics
    # Broad registration topics present
    assert "eligible_participants" in filters.preferred_topics
    assert "wholesale_market_participants" in filters.preferred_topics


# ---------------------------------------------------------------------------
# Phase A.1 — adjacency helper
# ---------------------------------------------------------------------------


def _make_chunk(
    *,
    chunk_id: str,
    document_id: str = "doc-A",
    chunk_index: int = 0,
    section_title: str = "",
    text_content: str = "filler",
    similarity: float | None = None,
) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        section_title=section_title or f"section-{chunk_index}",
        text_content=text_content,
        similarity_score=similarity,
    )


class FakeAdjacencyStore:
    """Captures `fetch_chunks_by_index` calls and returns canned chunks."""

    def __init__(self, response: list[VectorChunkRecord] | None = None):
        self.calls: list[list[tuple[str, int]]] = []
        self.response = response or []

    def fetch_chunks_by_index(self, pairs):
        # Normalise to plain tuples so dedup assertions are clean.
        self.calls.append([(str(d), int(i)) for d, i in pairs])
        # Echo back whichever pairs match the canned response.
        wanted = {(c.document_id, c.chunk_index) for c in self.response}
        called = {(str(d), int(i)) for d, i in pairs}
        return [c for c in self.response if (c.document_id, c.chunk_index) in wanted & called]


def _bundle(chunks: list[VectorChunkRecord], *, error: str = "") -> VectorKnowledgeBundle:
    return VectorKnowledgeBundle(
        query="test",
        retrieval_mode=VectorKnowledgeMode.shadow,
        strategy=RetrievalStrategy.hybrid,
        top_k=len(chunks),
        chunk_count=len(chunks),
        chunks=chunks,
        error=error,
    )


def test_resolve_adjacent_chunks_returns_empty_for_empty_bundle():
    store = FakeAdjacencyStore()
    assert resolve_adjacent_chunks(None, store=store) == []
    assert resolve_adjacent_chunks(_bundle([]), store=store) == []
    assert store.calls == []


def test_resolve_adjacent_chunks_returns_empty_when_bundle_errored():
    """A failed retrieval should not trigger adjacency calls."""
    store = FakeAdjacencyStore()
    bundle = _bundle([], error="transient")
    assert resolve_adjacent_chunks(bundle, store=store) == []
    assert store.calls == []


def test_resolve_adjacent_chunks_requests_prev_and_next():
    """Single chunk at index 5 → requests (doc, 4) and (doc, 6)."""
    expected_prev = _make_chunk(chunk_id="prev", chunk_index=4)
    expected_next = _make_chunk(chunk_id="next", chunk_index=6)
    store = FakeAdjacencyStore(response=[expected_prev, expected_next])
    bundle = _bundle([_make_chunk(chunk_id="c-1", chunk_index=5)])

    out = resolve_adjacent_chunks(bundle, store=store)

    assert len(store.calls) == 1
    assert sorted(store.calls[0]) == [("doc-A", 4), ("doc-A", 6)]
    assert {c.id for c in out} == {"prev", "next"}


def test_resolve_adjacent_chunks_skips_negative_index_for_first_chunk():
    """chunk_index == 0 must NOT request index -1."""
    expected_next = _make_chunk(chunk_id="next", chunk_index=1)
    store = FakeAdjacencyStore(response=[expected_next])
    bundle = _bundle([_make_chunk(chunk_id="c-0", chunk_index=0)])

    out = resolve_adjacent_chunks(bundle, store=store)

    assert store.calls == [[("doc-A", 1)]]
    assert [c.id for c in out] == ["next"]


def test_resolve_adjacent_chunks_does_not_return_chunks_already_in_bundle():
    """If the bundle already contains both neighbours, no expansion."""
    chunks = [
        _make_chunk(chunk_id="c-3", chunk_index=3),
        _make_chunk(chunk_id="c-4", chunk_index=4),
        _make_chunk(chunk_id="c-5", chunk_index=5),
    ]
    store = FakeAdjacencyStore()
    bundle = _bundle(chunks)

    out = resolve_adjacent_chunks(bundle, store=store)

    # c-3's neighbours (2 and 4) → 4 already in bundle, only 2 requested.
    # c-4's neighbours (3 and 5) → both already in bundle, skip.
    # c-5's neighbours (4 and 6) → 4 already in bundle, only 6 requested.
    assert len(store.calls) == 1
    assert sorted(store.calls[0]) == [("doc-A", 2), ("doc-A", 6)]
    # Store responded with nothing, so result is empty.
    assert out == []


def test_resolve_adjacent_chunks_deduplicates_overlapping_neighbours():
    """Chunks at index 3 and 5 both want index 4 — should only ask once."""
    expected_mid = _make_chunk(chunk_id="mid", chunk_index=4)
    store = FakeAdjacencyStore(response=[expected_mid])
    bundle = _bundle([
        _make_chunk(chunk_id="c-3", chunk_index=3),
        _make_chunk(chunk_id="c-5", chunk_index=5),
    ])

    out = resolve_adjacent_chunks(bundle, store=store)

    # Pairs requested: (doc, 2), (doc, 4), (doc, 6). Index 4 appears once.
    flat = store.calls[0]
    assert flat.count(("doc-A", 4)) == 1
    assert sorted(flat) == [("doc-A", 2), ("doc-A", 4), ("doc-A", 6)]
    assert [c.id for c in out] == ["mid"]


def test_resolve_adjacent_chunks_does_not_leak_across_documents():
    """Adjacency is keyed on (document_id, chunk_index) — never crosses
    document boundaries."""
    store = FakeAdjacencyStore()
    bundle = _bundle([
        _make_chunk(chunk_id="a-5", document_id="doc-A", chunk_index=5),
        _make_chunk(chunk_id="b-2", document_id="doc-B", chunk_index=2),
    ])

    resolve_adjacent_chunks(bundle, store=store)

    pairs = store.calls[0]
    # Every pair retains its document_id; no (doc-A, 1) or (doc-B, 4) etc.
    a_pairs = sorted(p for p in pairs if p[0] == "doc-A")
    b_pairs = sorted(p for p in pairs if p[0] == "doc-B")
    assert a_pairs == [("doc-A", 4), ("doc-A", 6)]
    assert b_pairs == [("doc-B", 1), ("doc-B", 3)]


def test_resolve_adjacent_chunks_swallows_store_errors():
    """Store failures must not surface — adjacency is best-effort. The
    main retrieval path stays usable even if expansion errors out."""

    class _ExplodingStore:
        def fetch_chunks_by_index(self, pairs):
            raise RuntimeError("db down")

    bundle = _bundle([_make_chunk(chunk_id="c-1", chunk_index=5)])
    assert resolve_adjacent_chunks(bundle, store=_ExplodingStore()) == []


# ---------------------------------------------------------------------------
# Phase A.2 — env-gated adjacency wiring inside retrieve_vector_knowledge
# ---------------------------------------------------------------------------


class _AdjacencyAwareFakeStore:
    """Like FakeStore, but also implements fetch_chunks_by_index so adjacency
    wiring can be exercised end-to-end through retrieve_vector_knowledge."""

    def __init__(self, primary, adjacent):
        self._primary = primary
        self._adjacent = adjacent
        self.adjacency_calls: list[list[tuple[str, int]]] = []

    def search_chunks(self, **kwargs):
        return list(self._primary)

    def fetch_chunks_by_index(self, pairs):
        self.adjacency_calls.append([(str(d), int(i)) for d, i in pairs])
        wanted = {(c.document_id, c.chunk_index) for c in self._adjacent}
        called = {(str(d), int(i)) for d, i in pairs}
        return [c for c in self._adjacent if (c.document_id, c.chunk_index) in wanted & called]


def _primary_chunk(idx: int) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=f"primary-{idx}",
        document_id="doc-A",
        chunk_index=idx,
        section_title=f"მუხლი {idx}",
        text_content="primary text",
        similarity_score=0.9,
    )


def _adj_chunk(idx: int) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=f"adj-{idx}",
        document_id="doc-A",
        chunk_index=idx,
        section_title=f"მუხლი {idx}",
        text_content="adjacent text",
    )


def test_adjacency_mode_off_keeps_bundle_byte_identical(monkeypatch):
    """Default mode "off" — adjacency MUST NOT fetch and MUST NOT populate
    bundle.adjacent_chunks. Critical: this is what guarantees A.2 deploys
    safely with no behaviour change until the operator opts in."""
    monkeypatch.delenv("VECTOR_ADJACENCY_MODE", raising=False)

    store = _AdjacencyAwareFakeStore(
        primary=[_primary_chunk(5)],
        adjacent=[_adj_chunk(4), _adj_chunk(6)],
    )
    bundle = retrieve_vector_knowledge(
        "balancing prices",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.adjacent_chunks == []
    assert store.adjacency_calls == []


def test_adjacency_mode_shadow_populates_field_but_pack_ignores_it(monkeypatch):
    """Shadow mode — adjacency fetched and exposed on bundle.adjacent_chunks
    so traces/operators can see it, but pack_vector_knowledge_for_prompt
    must produce byte-identical output to off mode (A.3 owns the cutover)."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "shadow")

    store = _AdjacencyAwareFakeStore(
        primary=[_primary_chunk(5)],
        adjacent=[_adj_chunk(4), _adj_chunk(6)],
    )
    bundle = retrieve_vector_knowledge(
        "balancing prices",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    # Adjacency fetched.
    assert len(bundle.adjacent_chunks) == 2
    assert {c.id for c in bundle.adjacent_chunks} == {"adj-4", "adj-6"}
    assert len(store.adjacency_calls) == 1

    # Pack output must NOT include the adjacency chunks (A.3 owns that).
    packed = pack_vector_knowledge_for_prompt(bundle)
    assert len(packed.headers) == 1  # only the primary chunk
    # No adjacent body text leaks into the prompt.
    assert "adjacent text" not in packed.prompt


def test_adjacency_mode_unknown_value_treated_as_off(monkeypatch):
    """Typos / unknown values must NOT silently enable adjacency. Defensive
    against operator error like ``VECTOR_ADJACENCY_MODE=true``."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "true")  # not a valid mode

    store = _AdjacencyAwareFakeStore(
        primary=[_primary_chunk(5)],
        adjacent=[_adj_chunk(4), _adj_chunk(6)],
    )
    bundle = retrieve_vector_knowledge(
        "balancing prices",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.adjacent_chunks == []
    assert store.adjacency_calls == []


def test_adjacency_skipped_when_primary_retrieval_returned_no_chunks(monkeypatch):
    """If the primary search returned nothing, adjacency is a no-op even in
    shadow/on mode. No phantom store calls."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "shadow")

    store = _AdjacencyAwareFakeStore(primary=[], adjacent=[_adj_chunk(4)])
    bundle = retrieve_vector_knowledge(
        "no match query",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.chunks == []
    assert bundle.adjacent_chunks == []
    assert store.adjacency_calls == []


# ---------------------------------------------------------------------------
# Phase A.3 — adjacency packing cutover
# ---------------------------------------------------------------------------


def _bundle_with_adjacency(
    primary: list[VectorChunkRecord],
    adjacent: list[VectorChunkRecord],
) -> VectorKnowledgeBundle:
    return VectorKnowledgeBundle(
        query="test",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=len(primary),
        chunk_count=len(primary),
        chunks=primary,
        adjacent_chunks=adjacent,
    )


def test_pack_a3_on_appends_adjacency_after_primary(monkeypatch):
    """Under ``VECTOR_ADJACENCY_MODE=on`` the adjacency chunks pack AFTER
    the primary chunks, with an `| adjacent` flag in the header so the LLM
    can tell context from match."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")

    bundle = _bundle_with_adjacency(
        primary=[VectorChunkRecord(
            id="p-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=5, section_title="მუხლი 14",
            text_content="Article 14 body.", similarity_score=0.9,
        )],
        adjacent=[VectorChunkRecord(
            id="a-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=6, section_title="მუხლი 15",
            text_content="Article 15 body.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    # Both headers present, in order.
    assert len(packed.headers) == 2
    assert packed.headers[0].startswith("[1] Market Rules")
    assert "adjacent" not in packed.headers[0]
    assert packed.headers[1].startswith("[2] Market Rules")
    assert packed.headers[1].endswith("| adjacent")
    # Both bodies in the packed prompt.
    assert "Article 14 body." in packed.prompt
    assert "Article 15 body." in packed.prompt


def test_pack_a3_off_keeps_byte_identical_output(monkeypatch):
    """Default ``off`` mode MUST produce byte-identical pack output to the
    pre-A.3 behaviour even when the bundle carries adjacency chunks. This
    is the safe-rollback invariant for the cutover."""
    monkeypatch.delenv("VECTOR_ADJACENCY_MODE", raising=False)

    bundle = _bundle_with_adjacency(
        primary=[VectorChunkRecord(
            id="p-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=5, section_title="მუხლი 14",
            text_content="Article 14 body.", similarity_score=0.9,
        )],
        adjacent=[VectorChunkRecord(
            id="a-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=6, section_title="მუხლი 15",
            text_content="Article 15 body.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    assert len(packed.headers) == 1
    assert "Article 15 body." not in packed.prompt
    assert "| adjacent" not in packed.prompt


def test_pack_a3_shadow_does_not_pack_adjacency(monkeypatch):
    """Shadow mode populates ``bundle.adjacent_chunks`` for observability
    but pack output must NOT include them. Critical invariant: shadow ≡ off
    at the packing layer."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "shadow")

    bundle = _bundle_with_adjacency(
        primary=[VectorChunkRecord(
            id="p-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=5, section_title="მუხლი 14",
            text_content="Article 14 body.", similarity_score=0.9,
        )],
        adjacent=[VectorChunkRecord(
            id="a-1", document_id="doc-A", document_title="Market Rules",
            chunk_index=6, section_title="მუხლი 15",
            text_content="Article 15 body.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    assert len(packed.headers) == 1
    assert "Article 15 body." not in packed.prompt


def test_pack_a3_on_budget_drops_adjacency_before_truncating_primary(monkeypatch):
    """Budget pressure must drop adjacency entries before truncating any
    primary chunk that already packed. Adjacency is a 'fill the gap'
    consumer; the primary K-results stay sacred."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")

    # Two primaries that together fit the budget, plus an adjacency chunk
    # large enough to push past it.
    primary_a = VectorChunkRecord(
        id="p-1", document_id="doc-A", document_title="Doc",
        chunk_index=5, section_title="A14",
        text_content="A" * 200, similarity_score=0.95,
    )
    primary_b = VectorChunkRecord(
        id="p-2", document_id="doc-A", document_title="Doc",
        chunk_index=10, section_title="A30",
        text_content="B" * 200, similarity_score=0.85,
    )
    big_adj = VectorChunkRecord(
        id="a-1", document_id="doc-A", document_title="Doc",
        chunk_index=6, section_title="A15",
        text_content="C" * 800,
    )
    bundle = _bundle_with_adjacency(
        primary=[primary_a, primary_b], adjacent=[big_adj]
    )

    # Budget large enough for both primaries (~250 each) but not the adj (~880).
    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=700)

    # Both primaries packed.
    assert sum(1 for h in packed.headers if "adjacent" not in h) == 2
    # Adjacency dropped.
    assert sum(1 for h in packed.headers if "| adjacent" in h) == 0
    # Truncated flag set so callers can see budget pressure hit.
    assert packed.truncated is True


def test_pack_a3_on_orders_adjacency_by_parent_score(monkeypatch):
    """When multiple adjacency chunks compete for the same remaining
    budget, the one neighbouring the highest-scoring primary packs first."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")

    # Two primaries, one high-score (0.95), one low (0.55).
    high_primary = VectorChunkRecord(
        id="p-high", document_id="doc-A", document_title="Doc",
        chunk_index=5, section_title="HighArticle",
        text_content="primary high", similarity_score=0.95,
    )
    low_primary = VectorChunkRecord(
        id="p-low", document_id="doc-A", document_title="Doc",
        chunk_index=10, section_title="LowArticle",
        text_content="primary low", similarity_score=0.55,
    )
    adj_high = VectorChunkRecord(
        id="a-high", document_id="doc-A", document_title="Doc",
        chunk_index=6, section_title="NextToHigh",
        text_content="adjacent next to HighArticle",
    )
    adj_low = VectorChunkRecord(
        id="a-low", document_id="doc-A", document_title="Doc",
        chunk_index=9, section_title="NextToLow",
        text_content="adjacent next to LowArticle",
    )
    bundle = _bundle_with_adjacency(
        primary=[high_primary, low_primary],
        # Deliberately pass them in low-first order so the sort visibly fires.
        adjacent=[adj_low, adj_high],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    # After the two primaries, the high-parent adjacency packs before the
    # low-parent one — the headers list reflects pack order.
    adjacent_headers = [h for h in packed.headers if "| adjacent" in h]
    assert len(adjacent_headers) == 2
    assert "NextToHigh" in adjacent_headers[0]
    assert "NextToLow" in adjacent_headers[1]


# ---------------------------------------------------------------------------
# Phase B.3 — reference-expansion resolver + env wiring
# ---------------------------------------------------------------------------


from contracts.vector_knowledge import ChunkReference, ChunkReferenceKind  # noqa: E402


def _primary_with_refs(
    *,
    chunk_id: str,
    document_id: str = "doc-A",
    chunk_index: int = 0,
    refs: list[ChunkReference] | None = None,
    similarity: float = 0.9,
) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        section_title=f"section-{chunk_index}",
        text_content="primary body",
        similarity_score=similarity,
        outgoing_refs=refs or [],
    )


def _target_chunk(
    *,
    chunk_id: str,
    document_id: str,
    article_number: str,
    chunk_index: int = 100,
) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        section_title=f"მუხლი {article_number}",
        article_number=article_number,
        section_kind="article",
        text_content=f"body of article {article_number}",
    )


class _ReferenceAwareFakeStore:
    """Captures ``fetch_chunks_by_article`` calls and returns canned chunks."""

    def __init__(self, response):
        self._response = response
        self.calls: list[list[tuple[str, str]]] = []

    def fetch_chunks_by_article(self, pairs):
        self.calls.append([(str(d), str(a)) for d, a in pairs])
        wanted = {(c.document_id, c.article_number) for c in self._response}
        called = {(str(d), str(a)) for d, a in pairs}
        return [c for c in self._response if (c.document_id, c.article_number) in (wanted & called)]


def test_resolve_reference_chunks_returns_empty_when_no_refs():
    store = _ReferenceAwareFakeStore(response=[])
    bundle = _bundle([_make_chunk(chunk_id="c-1", chunk_index=5)])
    out = resolve_reference_chunks(bundle, store=store)
    assert out == []
    assert store.calls == []


def test_resolve_reference_chunks_follows_article_ref():
    """``outgoing_refs=[article 14]`` on a primary chunk → resolver fetches
    article 14 from the same document."""
    target = _target_chunk(chunk_id="t-14", document_id="doc-A", article_number="14")
    store = _ReferenceAwareFakeStore(response=[target])
    primary = _primary_with_refs(
        chunk_id="p-1",
        chunk_index=5,
        refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    bundle = _bundle([primary])

    out = resolve_reference_chunks(bundle, store=store)

    assert store.calls == [[("doc-A", "14")]]
    assert [c.id for c in out] == ["t-14"]


def test_resolve_reference_chunks_skips_self_article_refs():
    """``self_article`` refs resolve to the citing chunk itself —
    the resolver MUST skip them or it would loop the chunk back."""
    store = _ReferenceAwareFakeStore(response=[])
    primary = _primary_with_refs(
        chunk_id="p-1",
        chunk_index=5,
        refs=[
            ChunkReference(kind=ChunkReferenceKind.self_article, number="self", raw_text="ამ მუხლის"),
        ],
    )
    bundle = _bundle([primary])

    resolve_reference_chunks(bundle, store=store)

    # No store call — self-article was filtered out before pair collection.
    assert store.calls == []


def test_resolve_reference_chunks_skips_chapter_refs_for_now():
    """B.3 doesn't yet resolve chapter refs (deferred to B.5). The
    resolver must skip them silently rather than crash."""
    store = _ReferenceAwareFakeStore(response=[])
    primary = _primary_with_refs(
        chunk_id="p-1",
        chunk_index=5,
        refs=[
            ChunkReference(kind=ChunkReferenceKind.chapter, number="IV", raw_text="თავი IV"),
        ],
    )
    bundle = _bundle([primary])

    resolve_reference_chunks(bundle, store=store)

    assert store.calls == []


def test_resolve_reference_chunks_dedupes_pairs_across_primaries():
    """Two primary chunks that both cite article 14 → only one DB hit."""
    target = _target_chunk(chunk_id="t-14", document_id="doc-A", article_number="14")
    store = _ReferenceAwareFakeStore(response=[target])
    p1 = _primary_with_refs(
        chunk_id="p-1", chunk_index=5,
        refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    p2 = _primary_with_refs(
        chunk_id="p-2", chunk_index=20,
        refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="14-ე მუხლი")],
    )
    bundle = _bundle([p1, p2])

    out = resolve_reference_chunks(bundle, store=store)

    # The (doc-A, "14") pair appears once in the call.
    flat = store.calls[0]
    assert flat.count(("doc-A", "14")) == 1
    # And we get the single target back.
    assert [c.id for c in out] == ["t-14"]


def test_resolve_reference_chunks_drops_targets_already_in_bundle():
    """If a referenced article happens to also be in the top-K set,
    resolver must NOT echo it back — that would duplicate the same
    chunk in the pack."""
    primary_article = VectorChunkRecord(
        id="p-1", document_id="doc-A", chunk_index=14,
        section_title="მუხლი 14", article_number="14", section_kind="article",
        text_content="article 14 body", similarity_score=0.85,
    )
    citing = _primary_with_refs(
        chunk_id="p-2", chunk_index=20,
        refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    # Store would happily return the article-14 chunk if asked, but it's
    # already in the bundle (under primary's chunk_index 14).
    target_dup = VectorChunkRecord(
        id="p-1", document_id="doc-A", chunk_index=14,
        section_title="მუხლი 14", article_number="14", section_kind="article",
        text_content="article 14 body",
    )
    store = _ReferenceAwareFakeStore(response=[target_dup])
    bundle = _bundle([primary_article, citing])

    out = resolve_reference_chunks(bundle, store=store)

    # The store was called (the pair was requested) but the result was
    # filtered out as a duplicate of the primary.
    assert out == []


def test_resolve_reference_chunks_enforces_per_chunk_budget():
    """A single primary with many refs cannot pull all of them — the
    per-chunk budget caps the expansion so no one chunk can monopolise
    the pack budget."""
    from knowledge.vector_retrieval import REFERENCE_EXPANSION_PER_CHUNK_BUDGET

    many_refs = [
        ChunkReference(kind=ChunkReferenceKind.article, number=str(n), raw_text=f"{n}-ე მუხლი")
        for n in range(1, REFERENCE_EXPANSION_PER_CHUNK_BUDGET + 5)
    ]
    primary = _primary_with_refs(chunk_id="p-1", chunk_index=5, refs=many_refs)
    store = _ReferenceAwareFakeStore(response=[])
    bundle = _bundle([primary])

    resolve_reference_chunks(bundle, store=store)

    pairs = store.calls[0] if store.calls else []
    assert len(pairs) == REFERENCE_EXPANSION_PER_CHUNK_BUDGET


def test_resolve_reference_chunks_swallows_store_errors():
    class _ExplodingStore:
        def fetch_chunks_by_article(self, pairs):
            raise RuntimeError("db down")

    primary = _primary_with_refs(
        chunk_id="p-1", chunk_index=5,
        refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    bundle = _bundle([primary])
    assert resolve_reference_chunks(bundle, store=_ExplodingStore()) == []


def _article(number: str, *texts: str, first_index: int = 100) -> list[VectorChunkRecord]:
    """The chunks of one article in reading order, with ids ``14/0``, ``14/1``, ..."""
    return [
        VectorChunkRecord(
            id=f"{number}/{position}",
            document_id="doc-A",
            document_title="Doc",
            chunk_index=first_index + position,
            section_title=f"მუხლი {number}",
            article_number=number,
            section_kind="article",
            text_content=text,
        )
        for position, text in enumerate(texts)
    ]


def _cites(article: str, paragraph: str | None = None) -> ChunkReference:
    return ChunkReference(
        kind=ChunkReferenceKind.article,
        number=article,
        sub_kind="paragraph" if paragraph else None,
        sub_number=paragraph,
    )


def _resolved_ids(primaries: list[VectorChunkRecord], stored: list[VectorChunkRecord]) -> list[str]:
    store = _ReferenceAwareFakeStore(response=stored)
    return [chunk.id for chunk in resolve_reference_chunks(_bundle(primaries), store=store)]


_FIVE_PARAGRAPHS = [f"**პუნქტი {number}.** წესი {number}." for number in range(1, 6)]


def test_reference_chunks_of_an_article_come_in_reading_order():
    """The database returns rows in any order."""
    stored = _article("14", *_FIVE_PARAGRAPHS[:3])

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14")])], stored[::-1])

    assert ids == ["14/0", "14/1", "14/2"]


def test_the_cited_paragraph_comes_before_the_rest_of_its_article():
    stored = _article("14", *_FIVE_PARAGRAPHS)

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", "4")])], stored)

    assert ids == ["14/3", "14/0", "14/1"]


@pytest.mark.parametrize("inserted", ["7.1", "7(1)", "7^1", "7¹"])
@pytest.mark.parametrize("cited, first", [("7", "14/1"), ("7(1)", "14/2"), ("71", "14/3")])
def test_an_inserted_paragraph_is_not_taken_for_its_neighbour(inserted, cited, first):
    """The documents write the paragraph inserted after the 7th in four ways."""
    stored = _article(
        "14", "**პუნქტი 1.** ა.", "**პუნქტი 7.** ბ.", f"**პუნქტი {inserted}.** გ.", "**პუნქტი 71.** დ."
    )

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", cited)])], stored)

    assert ids[0] == first


def test_the_rest_of_a_long_cited_paragraph_follows_its_start():
    stored = _article(
        "14",
        "**პუნქტი 1.** წესი.",
        "**პუნქტი 2.** ჩამონათვალი:\n\nა) პირველი;",
        "ბ) მეორე;",
        "გ) მესამე.\n\n**პუნქტი 3.** წესი.",
        "**პუნქტი 4.** წესი.",
    )

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", "2")])], stored)

    assert ids == ["14/1", "14/2", "14/3"]


def test_text_repeated_from_the_chunk_before_does_not_count_as_the_cited_paragraph():
    """A chunk repeats the end of the one before it. Here ``14/2`` has all of
    paragraph 2 that ``14/1`` has and more, and ``14/3`` has nothing new of it."""
    stored = _article(
        "14",
        "**პუნქტი 1.** წესი.",
        "დანართი.\n\n**პუნქტი 2.** ჩამონათვალი:",
        "**პუნქტი 2.** ჩამონათვალი:\n\nა) პირველი;\n\nბ) მეორე.",
        "ბ) მეორე.\n\n**პუნქტი 3.** წესი.",
    )

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", "2")])], stored)

    assert ids == ["14/2", "14/0", "14/1"]


def test_the_rest_of_a_cited_paragraph_comes_first_when_its_start_was_matched_directly():
    stored = _article(
        "14", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** ჩამონათვალი:", "ა) პირველი.", "**პუნქტი 3.** წესი."
    )
    citing = _primary_with_refs(chunk_id="p", refs=[_cites("14", "2")])

    ids = _resolved_ids([citing, stored[1]], stored)

    assert ids == ["14/2", "14/0", "14/3"]


def test_every_reference_to_an_article_counts_for_its_order():
    """A reference to an article that is already collected costs no lookup, so
    the budget must not hide the paragraph it names."""
    from knowledge.vector_retrieval import REFERENCE_EXPANSION_PER_CHUNK_BUDGET

    others = [_cites(str(number)) for number in range(20, 20 + REFERENCE_EXPANSION_PER_CHUNK_BUDGET)]
    first = _primary_with_refs(chunk_id="p-1", chunk_index=1, refs=[_cites("14"), *others, _cites("14", "4")])
    second = _primary_with_refs(chunk_id="p-2", chunk_index=2, refs=[_cites("14", "3")])

    ids = _resolved_ids([first, second], _article("14", *_FIVE_PARAGRAPHS))

    assert ids == ["14/3", "14/2", "14/0"]


def test_a_list_of_articles_does_not_use_up_the_lookups_of_a_cited_paragraph():
    from knowledge.vector_retrieval import REFERENCE_EXPANSION_PER_CHUNK_BUDGET

    listed = [_cites(str(number)) for number in range(20, 20 + REFERENCE_EXPANSION_PER_CHUNK_BUDGET)]
    citing = _primary_with_refs(chunk_id="p", refs=[*listed, _cites("14", "4")])

    assert _resolved_ids([citing], _article("14", *_FIVE_PARAGRAPHS))[:1] == ["14/3"]


def test_each_cited_paragraph_starts_before_any_of_them_continues():
    stored = _article(
        "14", "**პუნქტი 1.** ჩამონათვალი:", "ა) პირველი;", "ბ) მეორე.", "**პუნქტი 2.** წესი."
    )
    citing = _primary_with_refs(chunk_id="p", refs=[_cites("14", "1"), _cites("14", "2")])

    assert _resolved_ids([citing], stored) == ["14/0", "14/3", "14/1", "14/2"]


def test_an_article_without_the_cited_paragraph_is_read_from_its_start():
    stored = _article("14", *_FIVE_PARAGRAPHS)

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", "99")])], stored)

    assert ids == ["14/0", "14/1", "14/2"]


def test_a_long_article_does_not_reduce_what_another_article_gives():
    long_article = _article("3", *(f"**პუნქტი {number}.** წესი." for number in range(1, 63)))
    short_article = _article("14", *_FIVE_PARAGRAPHS[:2], first_index=200)
    citing = _primary_with_refs(chunk_id="p", refs=[_cites("3", "50"), _cites("14")])

    ids = _resolved_ids([citing], long_article + short_article)

    assert ids == ["3/49", "3/0", "3/1", "14/0", "14/1"]


_SHORT_PACKAGE = (
    "**პუნქტი 4.1.** ამ მუხლის მე-2 პუნქტის „გ“ და „დ“ ქვეპუნქტით გათვალისწინებულ შემთხვევაში "
    "მაძიებელმა უნდა წარადგინოს განაცხადი."
)


def test_a_paragraph_of_the_same_article_is_followed():
    """Point 4.1 says whom it is for only by citing point 2 of its article. Without
    it a real answer named producers and small plants, not the licensees (2026-12-25).
    """
    stored = _article(
        "3",
        "**პუნქტი 1.** წესი.",
        "**პუნქტი 2.** მონაწილეები არიან:\n\nა) ოპერატორი;",
        "გ) დისპეტჩერიზაციის ლიცენზიატი;\nდ) განაწილების ლიცენზიატი.",
        "**პუნქტი 3.** წესი.",
        _SHORT_PACKAGE,
        "**პუნქტი 5.** წესი.",
    )

    # Only what is cited, not the rest of the article.
    assert _resolved_ids([stored[4]], stored) == ["3/1", "3/2"]


def test_the_same_article_without_a_paragraph_brings_nothing():
    stored = _article("3", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** ამ მუხლის მოთხოვნები სავალდებულოა.")

    assert _resolved_ids([stored[1]], stored) == []


def test_a_paragraph_that_the_same_article_does_not_have_brings_nothing():
    stored = _article("3", "**პუნქტი 1.** წესი.", _SHORT_PACKAGE)

    assert _resolved_ids([stored[1]], stored) == []


def test_a_paragraph_of_the_same_article_does_not_use_up_the_lookups_of_others():
    citing, own = _article("3", _SHORT_PACKAGE, "**პუნქტი 2.** მონაწილეები.")
    citing = citing.model_copy(update={"outgoing_refs": [_cites("11"), _cites("12"), _cites("13")]})
    others = [_article(number, "**პუნქტი 1.** წესი.", first_index=int(number) * 10)[0] for number in ("11", "12", "13")]

    assert _resolved_ids([citing], [own, *others]) == ["3/1", "11/0", "12/0", "13/0"]


def test_the_rest_of_an_article_comes_when_another_one_cites_it_too():
    stored = _article("3", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** მონაწილეები.", _SHORT_PACKAGE)
    other = _primary_with_refs(chunk_id="p", refs=[_cites("3")])

    assert _resolved_ids([stored[2], other], stored) == ["3/1", "3/0"]


def _packed_order(monkeypatch, own_parts: int) -> list[str]:
    """What a tight prompt takes first: ``own`` parts of the citing article or ``other``."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    citing, *own = _article("3", _SHORT_PACKAGE, *[f"**პუნქტი 2.** ნაწილი {part}." for part in range(own_parts)])
    best = _primary_with_refs(chunk_id="best", refs=[_cites("9")]).model_copy(update={"similarity_score": 0.9})
    other = _article("9", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** წესი.")
    primary = [best, citing.model_copy(update={"similarity_score": 0.4})]

    packed = pack_vector_knowledge_for_prompt(_bundle_with_references(primary=primary, references=[*other, *own]))

    return ["own" if "მუხლი 3" in header else "other" for header in packed.headers[2:]]


def test_pack_completes_a_paragraph_of_the_same_article_before_other_articles(monkeypatch):
    """With one part from each article in turn, the half of point 2 with the
    licensees did not fit in the real prompt."""
    assert _packed_order(monkeypatch, own_parts=2) == ["own", "own", "other", "other"]


def test_pack_does_not_let_the_same_article_crowd_out_the_others(monkeypatch):
    assert _packed_order(monkeypatch, own_parts=5) == ["own", "own", "own", "other", "own", "other", "own"]


@pytest.mark.parametrize("mode, expected", [("on", ["3/3"]), ("shadow", ["3/1", "3/2", "3/3"])])
def test_a_cited_article_brings_only_what_the_prompt_does_not_have(monkeypatch, mode, expected):
    """Nor the uncited point 1 in place of the cited points that are there already."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", mode)
    stored = _article("3", "**პუნქტი 1.** წესი.", *_FIVE_PARAGRAPHS[1:4])
    bundle = _bundle([_primary_with_refs(chunk_id="p", refs=[_cites("3", number) for number in "234"])])
    bundle.paragraph_chunks = stored[1:3]

    resolved = resolve_reference_chunks(bundle, store=_ReferenceAwareFakeStore(response=stored))

    assert [chunk.id for chunk in resolved] == expected


def _in_document(chunk: VectorChunkRecord, key: str, **changes) -> VectorChunkRecord:
    """The chunk as part of the document with this name. The database id differs from the name."""
    return chunk.model_copy(update={"document_id": f"id-{key}", "source_key": key, "id": f"{key}:{chunk.id}", **changes})


class _LibraryStore:
    """Finds articles by the id or the name of a document, like the database."""

    def __init__(self, stored):
        self._stored = stored
        self.pairs: list[tuple[str, str]] = []

    def fetch_chunks_by_article(self, pairs):
        self.pairs = list(pairs)
        return [
            chunk
            for chunk in self._stored
            if {(chunk.document_id, chunk.article_number), (chunk.source_key, chunk.article_number)} & set(pairs)
        ]


def _citing_text(text: str, key: str = "transitory_market_rules") -> VectorChunkRecord:
    """A chunk with the references that the chunker stores for its text."""
    from knowledge.vector_reference_parser import parse_outgoing_references

    chunk = _primary_with_refs(chunk_id="citing", refs=parse_outgoing_references(text))
    return _in_document(chunk, key, text_content=text)


def test_a_reference_into_another_document_is_followed_there():
    """Article 10.2 of the Transitory Rules names the sellers on the exchange only by citing the Concept."""
    concept = [_in_document(chunk, "market_concept_design") for chunk in _article("17(4)", *_FIVE_PARAGRAPHS)]
    citing = _citing_text("გამყიდველებს წარმოადგენენ კონცეფციის 17⁴ მუხლის მე-4 პუნქტით განსაზღვრული პირები.")

    resolved = resolve_reference_chunks(_bundle([citing]), store=_LibraryStore(concept))

    assert [chunk.id for chunk in resolved][:1] == ["market_concept_design:17(4)/3"]


def test_a_reference_into_another_document_does_not_bring_the_same_article_of_this_one():
    own = [_in_document(chunk, "market_concept_design") for chunk in _article("23", "**პუნქტი 1.** კონცეფციის წესი.")]
    law = [_in_document(chunk, "law_on_energy_and_water_supply") for chunk in _article("23", "**პუნქტი 1.** კანონის წესი.")]
    citing = _citing_text(
        "„ენერგეტიკისა და წყალმომარაგების შესახებ“ საქართველოს კანონის 23-ე მუხლის შესაბამისად.", "market_concept_design"
    )

    resolved = resolve_reference_chunks(_bundle([citing]), store=_LibraryStore(own + law))

    assert [chunk.source_key for chunk in resolved] == ["law_on_energy_and_water_supply"]


def test_a_reference_into_a_law_that_the_library_does_not_have_brings_nothing():
    own = [_in_document(chunk, "transitory_market_rules") for chunk in _article("23", "**პუნქტი 1.** წესი.")]
    citing = _citing_text("„ელექტროენერგეტიკისა და ბუნებრივი გაზის შესახებ“ საქართველოს კანონის 23-ე მუხლის მიხედვით.")

    assert resolve_reference_chunks(_bundle([citing]), store=_LibraryStore(own)) == []


def test_one_text_may_cite_the_same_article_of_two_documents():
    own = [_in_document(chunk, "transitory_market_rules") for chunk in _article("5", "**პუნქტი 1.** წესი.")]
    concept = [_in_document(chunk, "market_concept_design") for chunk in _article("5", "**პუნქტი 1.** კონცეფცია.")]
    citing = _citing_text("კონცეფციის მე-5 მუხლის და ამ წესების მე-5 მუხლის მიხედვით.")

    resolved = resolve_reference_chunks(_bundle([citing]), store=_LibraryStore(own + concept))

    assert {chunk.source_key for chunk in resolved} == {"transitory_market_rules", "market_concept_design"}


def test_an_inserted_article_of_another_document_is_found_when_it_is_cited_with_a_dot():
    """The Transitory Rules write both ``17⁴`` and ``17.4`` for the same article of the Concept."""
    concept = [_in_document(chunk, "market_concept_design") for chunk in _article("17(4)", *_FIVE_PARAGRAPHS)]
    citing = _citing_text("კონცეფციის 17.4 მუხლის მე-4 პუნქტით გათვალისწინებული შემთხვევა.")

    resolved = resolve_reference_chunks(_bundle([citing]), store=_LibraryStore(concept))

    assert [chunk.id for chunk in resolved][:1] == ["market_concept_design:17(4)/3"]


def test_a_chunk_cited_from_two_documents_comes_once():
    concept = [_in_document(chunk, "market_concept_design") for chunk in _article("17(4)", "**პუნქტი 1.** წესი.")]
    from_rules = _citing_text("კონცეფციის 17⁴ მუხლით.")
    from_concept = _citing_text("ამ კონცეფციის 17⁴ მუხლით.", "market_concept_design")

    resolved = resolve_reference_chunks(_bundle([from_rules, from_concept]), store=_LibraryStore(concept))

    assert [chunk.id for chunk in resolved] == ["market_concept_design:17(4)/0"]


def test_pack_ranks_an_article_of_another_document_by_the_chunk_that_cites_it(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    concept = [_in_document(chunk, "market_concept_design") for chunk in _article("17(4)", "**პუნქტი 1.** კონცეფცია.")]
    own = [_in_document(chunk, "transitory_market_rules") for chunk in _article("9", "**პუნქტი 1.** წესი.")]
    best = _citing_text("კონცეფციის 17⁴ მუხლით.")
    weak = _citing_text("ამ წესების მე-9 მუხლით.").model_copy(update={"id": "weak", "chunk_index": 7, "similarity_score": 0.4})

    packed = pack_vector_knowledge_for_prompt(_bundle_with_references(primary=[weak, best], references=own + concept))

    assert "მუხლი 17(4)" in packed.headers[2]
    assert "მუხლი 9" in packed.headers[3]


def test_a_cited_paragraph_comes_whole():
    """The list of sellers takes more chunks than an article gives otherwise."""
    items = [f"{letter}) პირი;" for letter in "აბგდ"]
    stored = _article("14", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** უფლება აქვთ:", *items, "**პუნქტი 3.** წესი.")

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("14", "2")])], stored)

    assert ids == ["14/1", "14/2", "14/3", "14/4", "14/5"]


def test_a_very_long_cited_paragraph_is_cut_off():
    from knowledge.vector_retrieval import WHOLE_PARAGRAPH_LIMIT

    stored = _article("2", "**პუნქტი 1.** ტერმინები:", *(f"{number}) ტერმინი;" for number in range(1, 46)))

    ids = _resolved_ids([_primary_with_refs(chunk_id="p", refs=[_cites("2", "1")])], stored)

    assert ids == [f"2/{position}" for position in range(WHOLE_PARAGRAPH_LIMIT)]


# ---------------------------------------------------------------------------
# The rest of a paragraph that was found
# ---------------------------------------------------------------------------


class _IndexStore:
    def __init__(self, stored):
        self._stored = stored
        self.calls = 0

    def fetch_chunks_by_index(self, pairs):
        self.calls += 1
        return [chunk for chunk in self._stored if (chunk.document_id, chunk.chunk_index) in set(pairs)][::-1]


def _rest_of_paragraph(found: list[VectorChunkRecord], stored: list[VectorChunkRecord]) -> list[str]:
    store = _IndexStore(stored)
    ids = [chunk.id for chunk in resolve_paragraph_chunks(_bundle(found), store=store)]
    assert store.calls == 1
    return ids


_LONG_LIST = _article(
    "3",
    "**პუნქტი 2.** წესი.",
    "**პუნქტი 3.** წესი.",
    "**პუნქტი 4.** რეგისტრაციისათვის წარმოდგენილი უნდა იქნეს:",
    "ა) განაცხადი;",
    "ბ) ამონაწერი;",
    "გ) თანხმობა;",
    "დ) გარანტია.\n\n**პუნქტი 5.** წესი.",
    "**პუნქტი 6.** წესი.",
)


@pytest.mark.parametrize(
    "found, rest",
    [
        (2, [3, 4, 5, 6]),
        # The middle of the list also brings the words that say what is listed.
        (4, [2, 3, 5, 6]),
        # These two are not part of a longer paragraph.
        (0, []),
        (7, []),
    ],
)
def test_a_found_paragraph_comes_whole(found, rest):
    assert _rest_of_paragraph([_LONG_LIST[found]], _LONG_LIST) == [f"3/{position}" for position in rest]


def test_chunks_that_were_found_are_not_brought_again():
    assert _rest_of_paragraph([_LONG_LIST[4], _LONG_LIST[2]], _LONG_LIST) == ["3/3", "3/5", "3/6"]


def test_the_rest_of_a_paragraph_whose_start_is_repeated_comes_too():
    """A chunk repeats the end of the one before it, here the first words of paragraph 7."""
    stored = _article(
        "17",
        "**პუნქტი 6.** წესი.\n\n**პუნქტი 7.** უფლება აქვთ:",
        "**პუნქტი 7.** უფლება აქვთ:\n\nა) პირველს;",
        "ა) პირველს;\n\nბ) მეორეს;",
        "ბ) მეორეს;\n\nგ) მესამეს.",
        "**პუნქტი 8.** წესი.",
    )

    assert _rest_of_paragraph([stored[0]], stored) == ["17/1", "17/2", "17/3"]


def test_nothing_of_a_paragraph_that_is_too_long_to_come_whole():
    stored = _article("2", "**პუნქტი 1.** ტერმინები:", *(f"{number}) ტერმინი;" for number in range(1, 46)))

    assert _rest_of_paragraph([stored[20]], stored) == []


def test_a_paragraph_ends_with_its_article():
    first = _article("3", "**პუნქტი 1.** ჩამონათვალი:", "ა) პირველი;")
    second = _article("4", "ტექსტი პუნქტების გარეშე.", "გაგრძელება.", first_index=102)

    assert _rest_of_paragraph([first[0]], first + second) == ["3/1"]


def test_only_a_chunk_of_an_article_has_a_rest():
    store = _IndexStore([])

    assert resolve_paragraph_chunks(_bundle([_make_chunk(chunk_id="intro", chunk_index=5)]), store=store) == []
    assert resolve_paragraph_chunks(_bundle([]), store=store) == []
    assert store.calls == 0


def test_a_failed_lookup_of_the_rest_leaves_the_answer_with_what_was_found():
    class _ExplodingStore:
        def fetch_chunks_by_index(self, pairs):
            raise RuntimeError("db down")

    assert resolve_paragraph_chunks(_bundle([_LONG_LIST[2]]), store=_ExplodingStore()) == []


def test_neighbours_and_the_rest_of_paragraphs_take_one_lookup(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")

    class _Store(_IndexStore):
        def search_chunks(self, **kwargs):
            return [_LONG_LIST[2]]

    store = _Store(_LONG_LIST)
    bundle = retrieve_vector_knowledge(
        "q", retrieval_mode=VectorKnowledgeMode.active, store=store, embedding_provider=FakeEmbeddingProvider()
    )

    assert store.calls == 1
    assert {chunk.id for chunk in bundle.adjacent_chunks} == {"3/1", "3/3"}
    assert [chunk.id for chunk in bundle.paragraph_chunks] == ["3/3", "3/4", "3/5", "3/6"]


@pytest.mark.parametrize("mode, expected", [("off", []), ("shadow", ["3/3"]), ("on", ["3/3"])])
def test_the_rest_of_a_paragraph_follows_the_setting_for_neighbours(monkeypatch, mode, expected):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", mode)
    stored = _article("3", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** წესი.", "**პუნქტი 3.** ჩამონათვალი:", "ა) პირველი.")

    class _Store(_IndexStore):
        def search_chunks(self, **kwargs):
            return [stored[2]]

    bundle = retrieve_vector_knowledge(
        "q", retrieval_mode=VectorKnowledgeMode.active, store=_Store(stored), embedding_provider=FakeEmbeddingProvider()
    )

    assert [chunk.id for chunk in bundle.paragraph_chunks] == expected
    assert ("ა) პირველი." in pack_vector_knowledge_for_prompt(bundle).prompt) is (mode == "on")


def test_pack_puts_the_rest_of_a_found_paragraph_before_references_and_other_neighbours(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    found = _LONG_LIST[2].model_copy(update={"similarity_score": None, "outgoing_refs": [_cites("14")]})
    other = _article("20", *_FIVE_PARAGRAPHS[:3], first_index=300)
    better = other[1].model_copy(update={"similarity_score": 0.9})
    around = [_LONG_LIST[1], _LONG_LIST[3], other[0], other[2]]
    bundle = _bundle_with_references(primary=[better, found], references=_article("14", "წესი."), adjacent=around)
    bundle.paragraph_chunks = _LONG_LIST[3:7]

    packed = pack_vector_knowledge_for_prompt(bundle)

    order = [re.search(r"წესი\.$|\w\) \w+", part).group(0) for part in packed.prompt.split("\n\n[")[3:7]]
    assert order == ["ა) განაცხადი", "ბ) ამონაწერი", "გ) თანხმობა", "დ) გარანტია"]
    assert "| referenced" in packed.headers[6]
    assert all("| adjacent" in header for header in packed.headers[7:])
    assert len(packed.headers) == 10


def test_pack_still_adds_a_reference_when_a_part_of_a_paragraph_does_not_fit(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    found = _LONG_LIST[2].model_copy(update={"similarity_score": 0.9, "outgoing_refs": [_cites("14")]})
    too_long = _LONG_LIST[3].model_copy(update={"text_content": "ა) " + "განაცხადი " * 200})
    bundle = _bundle_with_references(primary=[found], references=_article("14", "წესი."))
    bundle.paragraph_chunks = [too_long]

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=600)

    assert "| referenced" in packed.headers[1]
    assert packed.truncated and packed.dropped_expansion_count == 1


def test_a_chunk_that_begins_with_the_last_item_of_a_list_brings_the_list():
    """The item is also at the end of the chunk before, but the list starts further up."""
    stored = _article(
        "3",
        "**პუნქტი 3.** წესი.",
        "**პუნქტი 4.** დოკუმენტებია:\nა) განაცხადი;",
        "ა) განაცხადი;\nბ) ამონაწერი;",
        "ბ) ამონაწერი;\nგ) ცნობა.",
        "გ) ცნობა.\n\n**პუნქტი 5.** წესი.",
    )

    assert _rest_of_paragraph([stored[4]], stored) == ["3/1", "3/2", "3/3"]


def _list_around_its_middle(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    found, after, later = _article(
        "3",
        "**პუნქტი 4.** დოკუმენტებია:\nა) განაცხადი;",
        "**პუნქტი 4.** დოკუმენტებია:\nა) განაცხადი;\nბ) ამონაწერი;",
        "ბ) ამონაწერი;\nგ) ცნობა.",
    )
    return _bundle([found]), after, later


def test_an_added_passage_leaves_out_what_the_one_before_it_says(monkeypatch):
    bundle, after, later = _list_around_its_middle(monkeypatch)
    bundle.paragraph_chunks = [after, later]

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=5000)

    for line in ("**პუნქტი 4.** დოკუმენტებია:", "ა) განაცხადი;", "ბ) ამონაწერი;", "გ) ცნობა."):
        assert packed.prompt.count(line) == 1
    assert packed.headers[1].endswith("| adjacent | continues [1]")
    assert packed.headers[2].endswith("| adjacent | continues [2]")


def test_an_added_passage_is_whole_when_the_one_before_it_is_not_in_the_prompt(monkeypatch):
    bundle, _, later = _list_around_its_middle(monkeypatch)
    bundle.paragraph_chunks = [later]

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=5000)

    assert "ბ) ამონაწერი;\nგ) ცნობა." in packed.prompt
    assert "continues" not in packed.prompt


def test_a_found_passage_is_always_whole(monkeypatch):
    bundle, after, _ = _list_around_its_middle(monkeypatch)
    both = _bundle([*bundle.chunks, after])

    packed = pack_vector_knowledge_for_prompt(both, max_chars=5000)

    assert packed.prompt.count("ა) განაცხადი;") == 2
    assert "continues" not in packed.prompt


def test_pack_never_repeats_a_chunk(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    stored = _article("14", *_FIVE_PARAGRAPHS[:3])
    found = stored[0].model_copy(update={"similarity_score": 0.9, "outgoing_refs": [_cites("14", "2")]})

    packed = pack_vector_knowledge_for_prompt(
        _bundle_with_references(primary=[found], references=[stored[1]], adjacent=[stored[1]])
    )

    assert packed.prompt.count("წესი 2.") == 1


def test_reference_order_follows_what_the_chunker_cuts_and_repeats():
    from knowledge.vector_chunking import ChunkingConfig, chunk_markdown_text

    document = """## მუხლი 14. საჯაროობა

**პუნქტი 1.** ამ მუხლის წესი ვრცელდება ყველა საწარმოზე და ყველა მომხმარებელზე.

**პუნქტი 2.** საწარმო აქვეყნებს:

ა) ტარიფს;

ბ) ხელშეკრულების ნიმუშს და მის დანართებს;

გ) წლიურ ანგარიშს აუდიტის დასკვნასთან ერთად.

**პუნქტი 3.** ანგარიში საჯაროა.
"""
    chunked = chunk_markdown_text(document, config=ChunkingConfig(target_tokens=18, overlap_tokens=5))
    stored = _article("14", *(chunk.text_content for chunk in chunked))
    store = _ReferenceAwareFakeStore(response=stored[::-1])
    citing = _primary_with_refs(chunk_id="p", refs=[_cites("14", "2")])

    resolved = resolve_reference_chunks(_bundle([citing]), store=store)

    assert [chunk.text_content for chunk in resolved] == [
        "**პუნქტი 2.** საწარმო აქვეყნებს:\n\nა) ტარიფს;\n\nბ) ხელშეკრულების ნიმუშს და მის დანართებს;",
        "ბ) ხელშეკრულების ნიმუშს და მის დანართებს;\n\nგ) წლიურ ანგარიშს აუდიტის დასკვნასთან ერთად.",
        "**პუნქტი 1.** ამ მუხლის წესი ვრცელდება ყველა საწარმოზე და ყველა მომხმარებელზე.",
    ]


def test_reference_mode_off_keeps_bundle_field_empty(monkeypatch):
    """Default ``off`` mode: ``bundle.reference_chunks`` stays empty even
    when top-K chunks carry ``outgoing_refs``. The safe-rollback invariant
    for the B.3 wiring."""
    monkeypatch.delenv("VECTOR_REFERENCE_EXPANSION_MODE", raising=False)

    target = _target_chunk(chunk_id="t-14", document_id="doc-A", article_number="14")

    class _MixedStore:
        def __init__(self):
            self.search_called = False
            self.article_calls: list = []

        def search_chunks(self, **kwargs):
            self.search_called = True
            return [
                _primary_with_refs(
                    chunk_id="p-1", chunk_index=5,
                    refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
                )
            ]

        def fetch_chunks_by_article(self, pairs):
            self.article_calls.append(pairs)
            return [target]

    store = _MixedStore()
    bundle = retrieve_vector_knowledge(
        "test query",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert bundle.reference_chunks == []
    assert store.article_calls == []


def test_reference_mode_shadow_populates_field(monkeypatch):
    """Shadow mode fetches resolved chunks and exposes them on the bundle,
    but pack output stays byte-identical to off (B.4 owns the cutover)."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "shadow")

    target = _target_chunk(chunk_id="t-14", document_id="doc-A", article_number="14")

    class _MixedStore:
        def __init__(self):
            self.article_calls: list = []

        def search_chunks(self, **kwargs):
            return [
                _primary_with_refs(
                    chunk_id="p-1", chunk_index=5,
                    refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
                )
            ]

        def fetch_chunks_by_article(self, pairs):
            self.article_calls.append([(str(d), str(a)) for d, a in pairs])
            return [target]

    store = _MixedStore()
    bundle = retrieve_vector_knowledge(
        "test query",
        retrieval_mode=VectorKnowledgeMode.active,
        store=store,
        embedding_provider=FakeEmbeddingProvider(),
    )

    assert len(bundle.reference_chunks) == 1
    assert bundle.reference_chunks[0].id == "t-14"
    assert store.article_calls == [[("doc-A", "14")]]

    # Pack output does NOT include the reference chunk (B.4 owns it).
    packed = pack_vector_knowledge_for_prompt(bundle)
    assert len(packed.headers) == 1
    assert "body of article 14" not in packed.prompt


def test_reference_mode_unknown_value_treated_as_off(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "enabled")  # invalid

    class _Store:
        def search_chunks(self, **kwargs):
            return [
                _primary_with_refs(
                    chunk_id="p-1", chunk_index=5,
                    refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
                )
            ]

        def fetch_chunks_by_article(self, pairs):
            raise AssertionError("should not be called")

    bundle = retrieve_vector_knowledge(
        "test query",
        retrieval_mode=VectorKnowledgeMode.active,
        store=_Store(),
        embedding_provider=FakeEmbeddingProvider(),
    )
    assert bundle.reference_chunks == []


# ---------------------------------------------------------------------------
# Phase B.4 — reference-pack cutover + ordering vs. adjacency
# ---------------------------------------------------------------------------


def _bundle_with_references(
    primary: list[VectorChunkRecord],
    references: list[VectorChunkRecord],
    adjacent: list[VectorChunkRecord] | None = None,
) -> VectorKnowledgeBundle:
    return VectorKnowledgeBundle(
        query="test",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=len(primary),
        chunk_count=len(primary),
        chunks=primary,
        reference_chunks=references,
        adjacent_chunks=adjacent or [],
    )


def test_pack_b4_on_appends_references_after_primary(monkeypatch):
    """Under ``VECTOR_REFERENCE_EXPANSION_MODE=on`` reference chunks pack
    AFTER the primary chunks, tagged ``| referenced``."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    monkeypatch.delenv("VECTOR_ADJACENCY_MODE", raising=False)

    bundle = _bundle_with_references(
        primary=[VectorChunkRecord(
            id="p-30", document_id="doc-A", document_title="Market Rules",
            chunk_index=30, section_title="მუხლი 30",
            article_number="30", section_kind="article",
            text_content="Article 30 body cites article 14.",
            similarity_score=0.9,
            outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
        )],
        references=[VectorChunkRecord(
            id="ref-14", document_id="doc-A", document_title="Market Rules",
            chunk_index=14, section_title="მუხლი 14",
            article_number="14", section_kind="article",
            text_content="Article 14 body — the referenced content.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    assert len(packed.headers) == 2
    assert packed.headers[0].startswith("[1] Market Rules")
    assert "referenced" not in packed.headers[0]
    assert packed.headers[1].startswith("[2] Market Rules")
    assert packed.headers[1].endswith("| referenced")
    assert "Article 14 body — the referenced content." in packed.prompt


def test_pack_b4_off_keeps_byte_identical_output(monkeypatch):
    """``off`` keeps pack output byte-identical to pre-cutover. This is
    the rollback invariant: setting the env back to ``off`` reverts the
    prompt content even if ``bundle.reference_chunks`` is populated."""
    monkeypatch.delenv("VECTOR_REFERENCE_EXPANSION_MODE", raising=False)
    monkeypatch.delenv("VECTOR_ADJACENCY_MODE", raising=False)

    bundle = _bundle_with_references(
        primary=[VectorChunkRecord(
            id="p-30", document_id="doc-A", document_title="Market Rules",
            chunk_index=30, section_title="მუხლი 30",
            text_content="Article 30 body.", similarity_score=0.9,
        )],
        references=[VectorChunkRecord(
            id="ref-14", document_id="doc-A", document_title="Market Rules",
            chunk_index=14, section_title="მუხლი 14",
            article_number="14", text_content="Article 14 body.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    assert len(packed.headers) == 1
    assert "Article 14 body." not in packed.prompt
    assert "| referenced" not in packed.prompt


def test_pack_b4_shadow_does_not_pack_references(monkeypatch):
    """Shadow exposes ``bundle.reference_chunks`` for trace observability
    but pack output must stay identical to ``off``."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "shadow")
    monkeypatch.delenv("VECTOR_ADJACENCY_MODE", raising=False)

    bundle = _bundle_with_references(
        primary=[VectorChunkRecord(
            id="p-30", document_id="doc-A", document_title="Market Rules",
            chunk_index=30, section_title="მუხლი 30",
            text_content="Article 30 body.", similarity_score=0.9,
        )],
        references=[VectorChunkRecord(
            id="ref-14", document_id="doc-A", document_title="Market Rules",
            chunk_index=14, section_title="მუხლი 14",
            article_number="14", text_content="Article 14 body.",
        )],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    assert len(packed.headers) == 1
    assert "Article 14 body." not in packed.prompt


def test_pack_b4_references_pack_before_adjacency_when_both_on(monkeypatch):
    """When both expansion strategies are on, references pack BEFORE
    adjacency — references are higher-signal (the citing chunk
    explicitly cited them) so they earn budget priority."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")

    primary = VectorChunkRecord(
        id="p-30", document_id="doc-A", document_title="Doc",
        chunk_index=30, section_title="A30",
        article_number="30", text_content="primary body",
        similarity_score=0.9,
        outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    reference = VectorChunkRecord(
        id="ref-14", document_id="doc-A", document_title="Doc",
        chunk_index=14, section_title="A14",
        article_number="14", text_content="referenced body",
    )
    adjacent = VectorChunkRecord(
        id="adj-31", document_id="doc-A", document_title="Doc",
        chunk_index=31, section_title="A31",
        text_content="adjacent body",
    )
    bundle = _bundle_with_references(
        primary=[primary], references=[reference], adjacent=[adjacent],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    # Order in headers: primary [1], referenced [2], adjacent [3].
    assert len(packed.headers) == 3
    assert "| referenced" not in packed.headers[0]
    assert "| referenced" in packed.headers[1]
    assert "| adjacent" in packed.headers[2]


def test_pack_b4_budget_drops_references_before_truncating_primary(monkeypatch):
    """Under budget pressure references drop entirely before any primary
    truncates. Primary chunks remain sacred — they're the direct match
    results, never displaced by an expansion."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")

    primary_a = VectorChunkRecord(
        id="p-1", document_id="doc-A", document_title="Doc",
        chunk_index=5, section_title="A5",
        text_content="A" * 200, similarity_score=0.95,
        outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    primary_b = VectorChunkRecord(
        id="p-2", document_id="doc-A", document_title="Doc",
        chunk_index=10, section_title="A10",
        text_content="B" * 200, similarity_score=0.85,
    )
    big_ref = VectorChunkRecord(
        id="ref-14", document_id="doc-A", document_title="Doc",
        chunk_index=14, section_title="A14",
        article_number="14", text_content="C" * 800,
    )
    bundle = _bundle_with_references(
        primary=[primary_a, primary_b], references=[big_ref],
    )
    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=700)

    # Both primaries packed, reference dropped.
    assert sum(1 for h in packed.headers if "| referenced" not in h and "| adjacent" not in h) == 2
    assert sum(1 for h in packed.headers if "| referenced" in h) == 0
    assert packed.truncated is True


def test_pack_b4_orders_references_by_citing_parent_score(monkeypatch):
    """When multiple references compete for budget, the one cited by the
    highest-scoring primary packs first."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")

    high_primary = VectorChunkRecord(
        id="p-high", document_id="doc-A", document_title="Doc",
        chunk_index=5, section_title="HighArticle",
        text_content="primary high", similarity_score=0.95,
        outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    low_primary = VectorChunkRecord(
        id="p-low", document_id="doc-A", document_title="Doc",
        chunk_index=10, section_title="LowArticle",
        text_content="primary low", similarity_score=0.55,
        outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="30", raw_text="30-ე მუხლი")],
    )
    ref_high = VectorChunkRecord(
        id="ref-14", document_id="doc-A", document_title="Doc",
        chunk_index=14, section_title="CitedByHigh",
        article_number="14", text_content="ref cited by high",
    )
    ref_low = VectorChunkRecord(
        id="ref-30", document_id="doc-A", document_title="Doc",
        chunk_index=30, section_title="CitedByLow",
        article_number="30", text_content="ref cited by low",
    )
    bundle = _bundle_with_references(
        primary=[high_primary, low_primary],
        # Deliberately pass them low-first so the sort visibly fires.
        references=[ref_low, ref_high],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)

    referenced_headers = [h for h in packed.headers if "| referenced" in h]
    assert len(referenced_headers) == 2
    assert "CitedByHigh" in referenced_headers[0]
    assert "CitedByLow" in referenced_headers[1]


def test_pack_puts_the_cited_part_of_every_article_before_the_rest_of_any(monkeypatch):
    """The space left after the primary chunks holds about three chunks, so
    whole articles one after another would leave the later ones out."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    high = _primary_with_refs(chunk_id="p-1", chunk_index=1, refs=[_cites("14", "2"), _cites("30")], similarity=0.9)
    low = _primary_with_refs(chunk_id="p-2", chunk_index=2, refs=[_cites("50")], similarity=0.5)
    references = [
        *_article("14", "cited in 14", "rest of 14", "more of 14"),
        *_article("30", "start of 30", "rest of 30"),
        *_article("50", "start of 50"),
    ]

    packed = pack_vector_knowledge_for_prompt(_bundle_with_references([high, low], references))

    # Each entry is a header line and then the text of the chunk.
    bodies = [entry.partition("\n")[2] for entry in packed.prompt.split("\n\n")]
    assert bodies[-6:] == [
        "cited in 14", "start of 30", "start of 50", "rest of 14", "rest of 30", "more of 14"
    ]


def test_pack_b4_a3_independent_envs_can_flip_separately(monkeypatch):
    """References ``on`` + adjacency ``off`` → only references pack.
    Inverse case: references ``off`` + adjacency ``on`` → only adjacency
    packs. Pins the independence of the two env flags."""
    primary = VectorChunkRecord(
        id="p-30", document_id="doc-A", document_title="Doc",
        chunk_index=30, section_title="A30",
        text_content="primary body", similarity_score=0.9,
        outgoing_refs=[ChunkReference(kind=ChunkReferenceKind.article, number="14", raw_text="მე-14 მუხლი")],
    )
    reference = VectorChunkRecord(
        id="ref-14", document_id="doc-A", document_title="Doc",
        chunk_index=14, section_title="A14",
        article_number="14", text_content="referenced body",
    )
    adjacent = VectorChunkRecord(
        id="adj-31", document_id="doc-A", document_title="Doc",
        chunk_index=31, section_title="A31",
        text_content="adjacent body",
    )

    # References on, adjacency off.
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "off")
    bundle = _bundle_with_references(
        primary=[primary], references=[reference], adjacent=[adjacent],
    )
    packed = pack_vector_knowledge_for_prompt(bundle)
    assert any("| referenced" in h for h in packed.headers)
    assert not any("| adjacent" in h for h in packed.headers)

    # Inverse: references off, adjacency on.
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "off")
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    packed = pack_vector_knowledge_for_prompt(bundle)
    assert not any("| referenced" in h for h in packed.headers)
    assert any("| adjacent" in h for h in packed.headers)


def test_factory_path_caches_repeat_query_embeddings(monkeypatch):
    from knowledge import vector_retrieval

    calls = {"n": 0}

    class CountingProvider:
        _model = "cache-test-model"

        def embed_query(self, text):
            calls["n"] += 1
            return [0.1, 0.2, 0.3]

    provider = CountingProvider()
    monkeypatch.setattr(
        "knowledge.vector_embeddings.get_embedding_provider", lambda: provider
    )
    vector_retrieval._QUERY_EMBEDDING_CACHE.clear()
    try:
        for _ in range(2):
            bundle = retrieve_vector_knowledge(
                "Why did balancing electricity price change?",
                retrieval_mode=VectorKnowledgeMode.shadow,
                question_analysis=_analysis(),
                store=FakeStore(),
                embedding_provider=None,
            )
            assert bundle.chunk_count == 1
        assert calls["n"] == 1

        retrieve_vector_knowledge(
            "How are transmission tariffs set?",
            retrieval_mode=VectorKnowledgeMode.shadow,
            question_analysis=_analysis(),
            store=FakeStore(),
            embedding_provider=None,
        )
        assert calls["n"] == 2
    finally:
        vector_retrieval._QUERY_EMBEDDING_CACHE.clear()


def test_injected_provider_bypasses_embedding_cache():
    calls = {"n": 0}

    class CountingProvider:
        def embed_query(self, text):
            calls["n"] += 1
            return [0.1, 0.2, 0.3]

    provider = CountingProvider()
    for _ in range(2):
        retrieve_vector_knowledge(
            "Why did balancing electricity price change?",
            retrieval_mode=VectorKnowledgeMode.shadow,
            question_analysis=_analysis(),
            store=FakeStore(),
            embedding_provider=provider,
        )
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# Failure diagnostics
# ---------------------------------------------------------------------------
# A per-request provider-attempt collision and a rejected API call both
# surfaced as "reason=ProviderExecutionError" with no further detail, which is
# why report-side retrieval read as an outage for days. These pin the extra
# content-free attribution that separates them.


def test_failure_cause_chain_reports_the_wrapped_cause():
    from knowledge.vector_retrieval import _failure_cause_chain

    root = ValueError("inner")
    try:
        try:
            raise root
        except ValueError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as outer:
        assert _failure_cause_chain(outer) == "RuntimeError<-ValueError"


def test_failure_cause_chain_is_bounded_and_survives_cycles():
    from knowledge.vector_retrieval import _failure_cause_chain

    first = RuntimeError("a")
    second = RuntimeError("b")
    first.__cause__ = second
    second.__cause__ = first
    chain = _failure_cause_chain(first)
    assert chain == "RuntimeError<-RuntimeError"
    assert _failure_cause_chain(ValueError("x")) == "ValueError"


def test_failure_provider_context_attributes_a_provider_execution_error():
    from knowledge.vector_retrieval import _failure_provider_context
    from utils.provider_attempts import (
        ProviderDeliveryDisposition,
        ProviderExecutionError,
    )

    error = ProviderExecutionError(
        "provider execution already recorded for actor-bound request",
        provider="gemini",
        stage="query_embedding",
        disposition=ProviderDeliveryDisposition.COMPLETED,
    )
    context = _failure_provider_context(error)
    assert "provider=gemini" in context
    assert "stage=query_embedding" in context
    # The enum's value, not its repr — an attempt collision is identifiable
    # from the disposition alone.
    assert "disposition=completed" in context


def test_failure_provider_context_tolerates_unattributed_errors():
    from knowledge.vector_retrieval import _failure_provider_context

    assert _failure_provider_context(TimeoutError("slow")) == "unattributed"


def _packing_chunk(index: int, size: int) -> VectorChunkRecord:
    return VectorChunkRecord(
        id=f"chunk-{index}",
        document_id="doc-1",
        document_title="Doc",
        source_key="doc",
        section_title=f"Section {index}",
        text_content="X" * size,
    )


def test_packing_separates_a_lost_primary_from_a_skipped_expansion():
    """`truncated` alone cannot say whether high-signal knowledge was lost.

    Three different events set it: a primary semantic match that did not fit,
    a cited reference that did not fit, and an adjacent sibling that did not
    fit. The first discards a top-ranked match; the last is context bleed the
    packer deliberately deprioritises. Every production log so far reported
    all three as `packed_truncated: true`, so job c3138586 packing four of
    nine chunks read the same as one skipping a sibling.
    """

    bundle = VectorKnowledgeBundle(
        query="q",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=3,
        chunk_count=3,
        chunks=[_packing_chunk(index, 200) for index in range(3)],
    )

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=400)

    assert packed.truncated is True
    assert packed.dropped_primary_count == 2
    assert packed.dropped_expansion_count == 0


def test_a_passage_that_does_not_fit_leaves_the_others_in(monkeypatch):
    """A first passage of 37,060 characters used to empty the prompt: packing stopped at it (audit F47)."""
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    long, short, rest, cited, article, beside = (_packing_chunk(index, size) for index, size in enumerate([37_060, 200, 210, 220, 230, 240]))
    bundle = VectorKnowledgeBundle(
        query="q", retrieval_mode=VectorKnowledgeMode.active, strategy=RetrievalStrategy.hybrid, top_k=2, chunk_count=2,
        chunks=[long, short], paragraph_chunks=[rest], reference_chunks=[cited], article_chunks=[article], adjacent_chunks=[beside],
    )

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=9000)

    assert [len(run) for run in re.findall("XX+", packed.prompt)] == [200, 210, 220, 230, 240]
    assert packed.truncated and (packed.dropped_primary_count, packed.dropped_expansion_count) == (1, 0)
    assert packed.dropped == {"doc": [0]}


def test_a_skipped_expansion_is_not_reported_as_lost_knowledge():
    """Every primary fits; only a sibling is skipped. Not the same failure."""

    bundle = VectorKnowledgeBundle(
        query="q",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=1,
        chunk_count=1,
        chunks=[_packing_chunk(0, 100)],
        adjacent_chunks=[_packing_chunk(9, 5000)],
    )

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=400)

    assert packed.dropped_primary_count == 0
    assert packed.dropped_expansion_count >= 0


def test_a_fully_packed_bundle_reports_no_loss():
    bundle = VectorKnowledgeBundle(
        query="q",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=2,
        chunk_count=2,
        chunks=[_packing_chunk(index, 50) for index in range(2)],
    )

    packed = pack_vector_knowledge_for_prompt(bundle, max_chars=9000)

    assert packed.truncated is False
    assert packed.dropped_primary_count == 0
    assert packed.dropped_expansion_count == 0


# ---------------------------------------------------------------------------
# The whole of a short article
# ---------------------------------------------------------------------------


def _rest_of_articles(found, stored, *, paragraphs=(), references=()):
    from knowledge.vector_retrieval import resolve_article_chunks

    bundle = _bundle(found)
    bundle.paragraph_chunks, bundle.reference_chunks = list(paragraphs), list(references)
    return [chunk.id for chunk in resolve_article_chunks(bundle, store=_LibraryStore(stored))]


def test_a_short_article_that_was_found_comes_whole():
    """Points 6 to 8 of article 17(4) say who may trade. A search found points 1 to 5 only."""
    stored = _article("17(4)", *(f"**პუნქტი {number}.** წესი." for number in range(1, 9)))

    assert _rest_of_articles([stored[2]], stored) == [f"17(4)/{n}" for n in (0, 1, 3, 4, 5, 6, 7)]


def test_a_short_article_that_was_cited_comes_whole_after_the_found_one():
    found = _article("5", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** წესი.")
    cited = _article("9", "**პუნქტი 1.** წესი.", "**პუნქტი 2.** წესი.", "**პუნქტი 3.** წესი.", first_index=300)

    assert _rest_of_articles([found[0]], found + cited, references=[cited[1]]) == ["5/1", "9/0", "9/2"]


def test_a_long_article_does_not_come_whole():
    from knowledge.vector_retrieval import WHOLE_ARTICLE_MAX_CHARS

    stored = _article("2", *("ტ" * 1_000 for _ in range(WHOLE_ARTICLE_MAX_CHARS // 1_000 + 1)))

    assert _rest_of_articles([stored[0]], stored) == []


def test_what_the_prompt_has_already_does_not_come_again():
    stored = _article("5", *(f"**პუნქტი {number}.** წესი." for number in range(1, 5)))

    assert _rest_of_articles([stored[0]], stored, paragraphs=[stored[1]], references=[stored[2]]) == ["5/3"]


def test_a_text_outside_the_articles_has_no_rest():
    store = _LibraryStore([])
    from knowledge.vector_retrieval import resolve_article_chunks

    assert resolve_article_chunks(_bundle([_make_chunk(chunk_id="intro")]), store=store) == []
    assert resolve_article_chunks(None, store=store) == []
    assert store.pairs == []


def test_a_failed_lookup_of_the_articles_leaves_the_answer_with_what_was_found():
    from knowledge.vector_retrieval import resolve_article_chunks

    class _ExplodingStore:
        def fetch_chunks_by_article(self, pairs):
            raise RuntimeError("db down")

    assert resolve_article_chunks(_bundle([_article("5", "წესი.")[0]]), store=_ExplodingStore()) == []


@pytest.mark.parametrize("mode, included", [("on", True), ("shadow", False)])
def test_pack_puts_the_rest_of_an_article_after_what_is_cited(monkeypatch, mode, included):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", mode)
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    stored = _article("5", "**პუნქტი 1.** პირველი.", "**პუნქტი 2.** მეორე.", "**პუნქტი 3.** მესამე.")
    cited = _article("9", "**პუნქტი 1.** მეცხრე.", first_index=300)
    bundle = _bundle_with_references([stored[0]], cited, adjacent=[stored[1]])
    bundle.article_chunks = [stored[1], stored[2]]

    prompt = pack_vector_knowledge_for_prompt(bundle, max_chars=5_000).prompt

    assert ("მესამე" in prompt) is included
    if included:
        assert prompt.index("პირველი") < prompt.index("მეცხრე") < prompt.index("მეორე") < prompt.index("მესამე")
        assert prompt.count("მეორე") == 1


def test_a_search_completes_the_short_articles_it_found(monkeypatch):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "off")
    stored = _article("5", *(f"**პუნქტი {number}.** წესი." for number in range(1, 6)))

    class _Store(_LibraryStore):
        def search_chunks(self, **_kwargs):
            return [stored[0].model_copy(update={"similarity_score": 0.9})]

        def fetch_chunks_by_index(self, pairs):
            return []

    bundle = retrieve_vector_knowledge(
        "rule", retrieval_mode=VectorKnowledgeMode.active, store=_Store(stored), embedding_provider=FakeEmbeddingProvider()
    )

    assert [chunk.id for chunk in bundle.article_chunks] == ["5/1", "5/2", "5/3", "5/4"]
