import json
import os

import pytest
import sqlalchemy

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")


class _DummyResult:
    def fetchall(self):
        return []

    def keys(self):
        return []


class _DummyConnection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, *args, **kwargs):
        return _DummyResult()


class _DummyEngine:
    def connect(self):
        return _DummyConnection()


sqlalchemy.create_engine = lambda *args, **kwargs: _DummyEngine()  # type: ignore[assignment]

import core.llm as llm_core  # noqa: E402
from agent import pipeline, planner, summarizer  # noqa: E402
from contracts.question_analysis import QuestionAnalysis  # noqa: E402
from contracts.vector_knowledge import (  # noqa: E402
    RetrievalStrategy,
    VectorChunkRecord,
    VectorKnowledgeBundle,
    VectorKnowledgeMode,
)
from core.llm import SummaryEnvelope  # noqa: E402
from models import QueryContext  # noqa: E402
from skills.loader import load_reference  # noqa: E402


def _vector_bundle():
    return VectorKnowledgeBundle(
        query="What is GENEX?",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=4,
        chunk_count=1,
        chunks=[],
    )


def _analysis_payload():
    return {
        "version": "question_analysis_v1",
        "raw_query": "what is genex?",
        "canonical_query_en": "What is GENEX?",
        "language": {"input_language": "en", "answer_language": "en"},
        "classification": {
            "query_type": "conceptual_definition",
            "analysis_mode": "light",
            "intent": "market_participant_definition",
            "needs_clarification": False,
            "confidence": 0.95,
            "ambiguities": [],
        },
        "routing": {
            "preferred_path": "knowledge",
            "needs_sql": False,
            "needs_knowledge": True,
            "prefer_tool": False,
        },
        "knowledge": {"candidate_topics": [{"name": "market_structure", "score": 0.98}]},
        "tooling": {"candidate_tools": []},
        "sql_hints": {
            "metric": None,
            "entities": [],
            "aggregation": None,
            "dimensions": [],
            "period": None,
        },
        "visualization": {
            "chart_requested_by_user": False,
            "chart_recommended": False,
            "chart_confidence": 0.0,
            "preferred_chart_family": None,
        },
        "analysis_requirements": {
            "needs_driver_analysis": False,
            "needs_trend_context": False,
            "needs_correlation_context": False,
            "derived_metrics": [],
        },
    }


def _regulatory_payload():
    payload = _analysis_payload()
    payload["raw_query"] = "Who is eligible to participate in the electricity exchange?"
    payload["canonical_query_en"] = "Who is eligible to participate in the electricity exchange?"
    payload["classification"]["query_type"] = "regulatory_procedure"
    payload["classification"]["intent"] = "exchange_participation_eligibility"
    payload["routing"]["preferred_path"] = "knowledge"
    payload["routing"]["needs_sql"] = False
    payload["routing"]["needs_knowledge"] = True
    payload["knowledge"]["candidate_topics"] = [{"name": "market_structure", "score": 0.98}]
    return payload


def test_vector_prompt_allocation_is_route_aware_and_analyzer_driven():
    regulatory_ctx = QueryContext(
        query="Who is eligible?",
        question_analysis=QuestionAnalysis.model_validate(_regulatory_payload()),
        question_analysis_source="llm_active",
    )
    knowledge_ctx = QueryContext(
        query="What is GENEX?",
        question_analysis=QuestionAnalysis.model_validate(_analysis_payload()),
        question_analysis_source="llm_active",
    )
    data_ctx = QueryContext(query="Show the latest price")

    assert pipeline._select_vector_prompt_max_chars(regulatory_ctx) == 30000
    assert pipeline._select_vector_prompt_max_chars(knowledge_ctx) == 30000
    assert pipeline._select_vector_prompt_max_chars(data_ctx) == 9000


@pytest.mark.parametrize(
    ("query_type", "answer_kind", "path", "conceptual", "expected"),
    [
        # Answered from the legal texts: the full space, whatever the type.
        ("factual_lookup", "scalar", "knowledge", True, 30000),
        ("comparison", "comparison", "knowledge", False, 30000),
        ("ambiguous", "knowledge", "knowledge", False, 30000),
        ("conceptual_definition", "list", "knowledge", True, 30000),
        # Answered from data: the passages are only background.
        ("factual_lookup", "scalar", "tool", False, 9000),
        ("comparison", "comparison", "tool", False, 9000),
        ("data_explanation", "explanation", "tool", False, 18000),
    ],
)
def test_answers_from_the_legal_texts_get_the_full_space(
    query_type, answer_kind, path, conceptual, expected
):
    """On 2026-12-24 a direct-line question lost points 1 and 2 of Article 98.

    They fit in 30,000 characters and not in 24,000. The space went by question
    type, so a legal question of another type could get as little as 9,000.
    """
    payload = _analysis_payload()
    payload["classification"]["query_type"] = query_type
    payload["answer_kind"] = answer_kind
    payload["routing"]["preferred_path"] = path
    payload["routing"]["needs_knowledge"] = True
    ctx = QueryContext(
        query="Can a consumer receive electricity by a direct line?",
        question_analysis=QuestionAnalysis.model_validate(payload),
        question_analysis_source="llm_active",
    )
    ctx.is_conceptual = conceptual
    ctx.vector_knowledge = _vector_bundle()

    assert pipeline._select_vector_prompt_max_chars(ctx) == expected


def test_planner_passes_active_vector_prompt(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        planner,
        "_generate_plan_and_sql_with_retry",
        lambda **kwargs: captured.update(kwargs) or ({"intent": "general"}, "select 1"),
    )
    ctx = QueryContext(query="Need plan", mode="analyst", lang_instruction="Respond in English.")
    ctx.question_analysis = QuestionAnalysis.model_validate(_analysis_payload())
    ctx.question_analysis_source = "llm_active"
    ctx.vector_knowledge = _vector_bundle()
    ctx.vector_knowledge_source = "vector_active"
    ctx.vector_knowledge_prompt = "EXTERNAL_SOURCE_PASSAGES:\n[1] Market Rules"

    planner.generate_plan(ctx)

    assert "EXTERNAL_SOURCE_PASSAGES" in captured["vector_knowledge"]


def test_conceptual_summary_passes_active_vector_prompt(monkeypatch):
    captured = {}
    monkeypatch.setattr(summarizer, "get_relevant_domain_knowledge", lambda *args, **kwargs: '{"market_structure":"GENEX text"}')
    monkeypatch.setattr(
        summarizer,
        "llm_summarize_structured",
        lambda *args, **kwargs: captured.update(kwargs) or SummaryEnvelope(
            answer="GENEX answer",
            claims=[],
            citations=["domain_knowledge"],
            confidence=0.9,
        ),
    )
    ctx = QueryContext(query="what is genex?", lang_instruction="Respond in English.")
    ctx.question_analysis = QuestionAnalysis.model_validate(_analysis_payload())
    ctx.question_analysis_source = "llm_active"
    ctx.vector_knowledge = _vector_bundle()
    ctx.vector_knowledge_source = "vector_active"
    ctx.vector_knowledge_prompt = "EXTERNAL_SOURCE_PASSAGES:\n[1] Market Rules"

    out = summarizer.answer_conceptual(ctx)

    assert out.summary == "GENEX answer"
    assert "EXTERNAL_SOURCE_PASSAGES" in captured["vector_knowledge"]


def test_regulatory_list_summary_renders_one_visible_bullet_per_claim(monkeypatch):
    payload = _regulatory_payload()
    payload["answer_kind"] = "list"
    claims = [
        "Licensed producers may participate.",
        "Registered suppliers may participate.",
        "Eligible traders may participate.",
    ]
    monkeypatch.setattr(
        summarizer,
        "get_relevant_domain_knowledge",
        lambda *_args, **_kwargs: '{"market_structure":"participant rules"}',
    )
    monkeypatch.setattr(
        summarizer,
        "llm_summarize_structured",
        lambda *_args, **_kwargs: SummaryEnvelope(
            answer="Prose that accidentally merges all three source items.",
            claims=claims,
            citations=["external_source_passages"],
            confidence=0.92,
        ),
    )
    ctx = QueryContext(
        query=payload["raw_query"],
        question_analysis=QuestionAnalysis.model_validate(payload),
        question_analysis_source="llm_active",
    )

    out = summarizer.answer_conceptual(ctx)

    text, _, bullets = out.summary.partition("\n\n")
    assert bullets.splitlines() == [f"- {claim}" for claim in claims]
    # The prose stays: it can carry the scope and exceptions of the list.
    assert text.startswith("Prose that accidentally merges")
    assert out.summary_claims == claims


def _summary_request(monkeypatch, *, answer_kind, response_mode, skills=True):
    """Return what the model is asked for: (list rules and schema, whole prompt)."""
    captured = {}

    class _NoCache:
        def get(self, _key):
            return None

        def set(self, _key, _value):
            return None

    class _Reply:
        content = '{"answer":"- one","citations":["external_source_passages"],"confidence":0.9}'
        response_metadata = {}

    def _capture(_llm, messages, _model_name):
        captured["prompt"] = messages[1][1]
        return _Reply()

    monkeypatch.setattr(llm_core, "llm_cache", _NoCache())
    monkeypatch.setattr(llm_core, "ENABLE_SKILL_PROMPTS_SUMMARIZER", skills)
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(llm_core, "_invoke_with_resilience", _capture)
    payload = _regulatory_payload()
    payload["answer_kind"] = answer_kind
    llm_core.llm_summarize_structured(
        user_query=payload["canonical_query_en"],
        data_preview="",
        stats_hint="conceptual",
        lang_instruction="Respond in English.",
        vector_knowledge="EXTERNAL_SOURCE_PASSAGES:\n[1] Market rules",
        question_analysis=QuestionAnalysis.model_validate(payload),
        response_mode=response_mode,
    )
    schema = captured["prompt"].partition("Respond with JSON exactly matching this schema:\n")[2]
    return json.loads(schema.splitlines()[0]), captured["prompt"]


@pytest.mark.parametrize("skills", [True, False])
@pytest.mark.parametrize("answer_kind", ["list", "knowledge", "explanation"])
def test_legal_answer_is_requested_only_once(monkeypatch, answer_kind, skills):
    """The model wrote every statement twice, in the answer and again in claims.

    In the real runs of 2026-12-24 the second copy was a sixth of the reply, and
    long lists ran into the request deadline.
    """
    schema, prompt = _summary_request(
        monkeypatch, answer_kind=answer_kind, response_mode="knowledge_primary", skills=skills
    )

    assert set(schema) == {"answer", "citations", "confidence"}
    assert ("ATOMIC LIST CONTRACT" in prompt) == (answer_kind == "list")
    assert "claims" not in prompt.partition("ATOMIC LIST CONTRACT")[2]


@pytest.mark.parametrize("answer_kind", ["list", "explanation"])
def test_answers_from_data_still_request_claims(monkeypatch, answer_kind):
    schema, _prompt = _summary_request(
        monkeypatch, answer_kind=answer_kind, response_mode="data_primary"
    )

    assert "claims" in schema


@pytest.mark.parametrize("skills", [True, False])
def test_a_list_names_the_law_once(monkeypatch, skills):
    """A real answer repeated title, article and point after each of 17 items.

    That was 14 of the 101 seconds it took to write (2026-12-25).
    """
    _schema, prompt = _summary_request(
        monkeypatch, answer_kind="list", response_mode="knowledge_primary", skills=skills
    )
    rules = prompt.lower().splitlines()

    # Wherever the title is asked for, the rule for lists comes right after it.
    asked = [
        i for i, line in enumerate(rules)
        if "include the regulation/document title together with" in line
    ]
    assert len(asked) == (2 if skills else 1)
    for i in asked:
        assert rules[i + 1].startswith("- in a list, name the document, article and paragraph once")


def test_no_guidance_asks_for_the_reference_next_to_each_item():
    catalog = load_reference("answer-composer", "focus-guidance-catalog.md")

    assert "next to each item" not in catalog
    assert "name the article once in the line above the list" in catalog


def test_legal_list_items_are_taken_from_the_answer(monkeypatch):
    payload = _regulatory_payload()
    payload["answer_kind"] = "list"
    answer = (
        "**Temporary registration** (Article 4.1):\n\n"
        "- an application;\n"
        "- a registry extract.\n\n"
        "The sources do not give the general list."
    )
    monkeypatch.setattr(summarizer, "get_relevant_domain_knowledge", lambda *_a, **_k: "{}")
    monkeypatch.setattr(
        summarizer,
        "llm_summarize_structured",
        lambda *_a, **_k: SummaryEnvelope(
            answer=answer, citations=["external_source_passages"], confidence=0.92
        ),
    )
    ctx = QueryContext(
        query=payload["raw_query"],
        question_analysis=QuestionAnalysis.model_validate(payload),
        question_analysis_source="llm_active",
    )

    out = summarizer.answer_conceptual(ctx)

    assert out.summary == answer
    assert out.summary_claims == ["an application;", "a registry extract."]


def test_conceptual_summary_compacts_peer_domain_against_active_vector(monkeypatch):
    captured = {}
    duplicate = (
        "Official settlement rules require registered participants to submit schedules "
        "before the gate closes for the relevant trading interval."
    )
    complement = (
        "Curated context explains how late schedule changes increase operational "
        "imbalance exposure after registration."
    )
    domain_payload = json.dumps(
        {
            "market_structure": (
                "# Market Structure\n\n## Scheduling and Registration\n"
                f"{duplicate}\n\n{complement}\n\n## Archive\n"
                + ("Unrelated archive details. " * 1000)
            )
        }
    )
    monkeypatch.setattr(
        summarizer,
        "get_relevant_domain_knowledge",
        lambda *_args, **_kwargs: domain_payload,
    )
    monkeypatch.setattr(
        summarizer,
        "llm_summarize_structured",
        lambda *_args, **kwargs: captured.update(kwargs) or SummaryEnvelope(
            answer="Scheduling answer",
            claims=[],
            citations=["external_source_passages", "domain_knowledge"],
            confidence=0.9,
        ),
    )
    ctx = QueryContext(query="Explain participant scheduling and registration")
    ctx.vector_knowledge = _vector_bundle()
    ctx.vector_knowledge_source = "vector_active"
    ctx.vector_knowledge_prompt = f"EXTERNAL_SOURCE_PASSAGES:\n[1] Market Rules\n{duplicate}"

    summarizer.answer_conceptual(ctx)

    selected = captured["domain_knowledge"]
    assert len(selected) <= 12000
    assert duplicate not in selected
    assert complement in selected


def test_conceptual_summary_uses_vector_as_primary_evidence(monkeypatch):
    captured = {}

    def _fake_domain_knowledge(_query, use_cache=True, preferred_topics=None):
        captured["preferred_topics"] = preferred_topics
        return json.dumps(
            {
                "eligible_participants": "Eligible participants are listed in the market rules.",
                "exchange_participation": "Registration is required before participation.",
                "general_definitions": "General background definition.",
            }
        )

    monkeypatch.setattr(summarizer, "get_relevant_domain_knowledge", _fake_domain_knowledge)
    monkeypatch.setattr(
        summarizer,
        "llm_summarize_structured",
        lambda *args, **kwargs: captured.update(kwargs) or SummaryEnvelope(
            answer="Export answer",
            claims=[],
            citations=["external_source_passages"],
            confidence=0.9,
        ),
    )
    ctx = QueryContext(query="How can electricity be exported?", lang_instruction="Respond in English.")
    ctx.vector_knowledge = VectorKnowledgeBundle(
        query="How can electricity be exported?",
        retrieval_mode=VectorKnowledgeMode.active,
        strategy=RetrievalStrategy.hybrid,
        top_k=4,
        chunk_count=1,
        chunks=[
            VectorChunkRecord(
                id="chunk-1",
                document_id="doc-1",
                document_title="Electricity (Capacity) Market Rules",
                source_key="capacity_rules",
                section_title="Export conditions",
                text_content="Export is allowed subject to the listed procedure.",
            )
        ],
        filters={"preferred_topics": ["eligible_participants", "exchange_participation"]},
    )
    ctx.vector_knowledge_source = "vector_active"
    ctx.vector_knowledge_prompt = (
        "EXTERNAL_SOURCE_PASSAGES:\n"
        "[1] Electricity (Capacity) Market Rules | section: Export conditions"
    )

    out = summarizer.answer_conceptual(ctx)

    assert out.summary == "Export answer"
    # Pin the post-`29f79d7` "SOURCE INTEGRATION RULES" prompt rather than the
    # earlier "PRIMARY EVIDENCE RULES (MANDATORY)" wording.  The current prompt
    # still designates external_source_passages as primary evidence for
    # regulatory/procedural content; DOMAIN_KNOWLEDGE is now a peer source
    # rather than strictly secondary background.  Both invariants must hold.
    assert "SOURCE INTEGRATION RULES" in captured["stats_hint"]
    assert "EXTERNAL_SOURCE_PASSAGES contain primary evidence" in captured["stats_hint"]
    assert captured["preferred_topics"] == ["eligible_participants", "exchange_participation"]
    assert json.loads(captured["domain_knowledge"]) == {
        "eligible_participants": "Eligible participants are listed in the market rules.",
        "exchange_participation": "Registration is required before participation.",
        "general_definitions": "General background definition.",
    }
    assert "EXTERNAL_SOURCE_PASSAGES" in captured["vector_knowledge"]


def test_structured_summary_prompt_prioritizes_external_source_passages(monkeypatch):
    captured = {}

    class _DummyCache:
        def get(self, _key):
            return None

        def set(self, _key, _value):
            return None

    class _DummyMessage:
        content = '{"answer":"ok","claims":[],"citations":["external_source_passages"],"confidence":0.9}'
        response_metadata = {}

    monkeypatch.setattr(llm_core, "llm_cache", _DummyCache())
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_args, **_kwargs: None)

    def _capture_invoke(_llm, messages, _model_name):
        captured["system"] = messages[0][1]
        captured["prompt"] = messages[1][1]
        return _DummyMessage()

    monkeypatch.setattr(llm_core, "_invoke_with_resilience", _capture_invoke)

    llm_core.llm_summarize_structured(
        user_query="How can electricity be exported?",
        data_preview="",
        stats_hint="conceptual",
        lang_instruction="Respond in English.",
        domain_knowledge='{"general_definitions":"background"}',
        vector_knowledge="EXTERNAL_SOURCE_PASSAGES:\n[1] Capacity rules | section: Export conditions",
    )

    # The system prompt establishes the source hierarchy: DOMAIN_KNOWLEDGE and
    # EXTERNAL_SOURCE_PASSAGES are peer evidence sources with EXTERNAL_SOURCE_PASSAGES
    # winning on direct fact conflicts. Prior wording said "primary evidence";
    # the current wording (commit 39af7e1 era) says "peer evidence sources".
    assert "peer evidence sources" in captured["system"].lower()
    assert "prefer external_source_passages" in captured["system"].lower()
    # User-prompt citation rules: cite external_source_passages for verbatim
    # quotes from regulation text; include regulation title + article identifier.
    assert 'cite "external_source_passages" for that quote' in captured["prompt"].lower()
    assert "include the regulation/document title together with the article/section identifier" in captured["prompt"].lower()


def test_structured_summary_prompt_includes_data_shape_rule(monkeypatch):
    """Regression for Fix #4 (2026-05-16): the system prompt must include the
    DATA-SHAPE RULE that tells the LLM not to invent per-entity numeric
    values when the dataset only has aggregate + composition-share columns.

    Q2 production trace c5bc0f77 — query "compare avg monthly balancing
    price for small hydro / wind / thermal sellers" — the LLM fabricated
    per-category prices that weren't in the data; grounding gate caught 11
    unmatched numeric tokens and the user got a generic fallback answer.
    """
    captured = {}

    class _DummyCache:
        def get(self, _key):
            return None

        def set(self, _key, _value):
            return None

    class _DummyMessage:
        content = '{"answer":"ok","claims":[],"citations":["data_preview"],"confidence":0.9}'
        response_metadata = {}

    monkeypatch.setattr(llm_core, "llm_cache", _DummyCache())
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_args, **_kwargs: None)

    def _capture_invoke(_llm, messages, _model_name):
        captured["system"] = messages[0][1]
        captured["prompt"] = messages[1][1]
        return _DummyMessage()

    monkeypatch.setattr(llm_core, "_invoke_with_resilience", _capture_invoke)

    llm_core.llm_summarize_structured(
        user_query=(
            "Compare the average monthly balancing electricity price ESCO paid to "
            "small hydro, wind, and thermal sellers in 2024."
        ),
        data_preview="balancing_price_gel,share_regulated_hpp,share_regulated_old_tpp\n100.0,0.4,0.3\n",
        stats_hint="comparison",
        lang_instruction="Respond in English.",
    )

    system_lower = captured["system"].lower()
    # The rule must appear by name.
    assert "data-shape rule" in system_lower
    # Revision (2026-05-18): the rule no longer bakes in Georgia-specific
    # column-name mappings (the old text wrongly asserted "regulated HPPs
    # are mostly small" and mapped "small hydro" to ``price_regulated_hpp_*``
    # — see comment in core/llm.py:3554). Authoritative mappings come from
    # DOMAIN_KNOWLEDGE via vector retrieval. The prompt only asserts the
    # generic procedure: inspect columns, state mapping in human-readable
    # terms, never invent per-category numbers, treat the
    # aggregate+composition-shares case honestly. Tests here assert ONLY
    # on the generic principles.
    assert "inspect" in system_lower
    # The "state the mapping" requirement (substring matches "mapping"
    # inside "the mapping" or similar phrasing).
    assert "mapping" in system_lower or " map " in system_lower
    # Phase 3 (2026-05-18): the rule must instruct human-readable
    # labels and forbid raw column/database identifiers in the
    # user-facing answer. Before this revision the rule's own example
    # used ``<column_name>`` in backticks and the LLM copied that
    # pattern verbatim — leaking ``price_deregulated_ren_gel`` into
    # user-facing prose.
    assert "human-readable" in system_lower
    assert "never cite raw column" in system_lower or "raw column" in system_lower
    # Anti-fabrication invariant — the heart of the rule.
    assert "do not invent" in system_lower or "not invent" in system_lower
    # The aggregate+composition-shares fallback case.
    assert "composition-share" in system_lower or "composition shares" in system_lower
    # The rule must illustrate vernacular categories without prescribing
    # specific data-column mappings (those are domain content, not rule
    # content).
    assert "vernacular" in system_lower or "category" in system_lower


def test_structured_summary_prompt_treats_regulatory_procedure_as_conceptual(monkeypatch):
    captured = {}

    class _DummyCache:
        def get(self, _key):
            return None

        def set(self, _key, _value):
            return None

    class _DummyMessage:
        content = '{"answer":"ok","claims":[],"citations":["external_source_passages"],"confidence":0.9}'
        response_metadata = {}

    monkeypatch.setattr(llm_core, "llm_cache", _DummyCache())
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_args, **_kwargs: None)

    def _capture_invoke(_llm, messages, _model_name):
        captured["system"] = messages[0][1]
        captured["prompt"] = messages[1][1]
        return _DummyMessage()

    monkeypatch.setattr(llm_core, "_invoke_with_resilience", _capture_invoke)

    llm_core.llm_summarize_structured(
        user_query="Who is eligible to participate in the electricity exchange?",
        data_preview="",
        stats_hint="regulation",
        lang_instruction="Respond in English.",
        domain_knowledge='{"market_structure":"background"}',
        vector_knowledge="EXTERNAL_SOURCE_PASSAGES:\n[1] Market Rules | section: Participant registration",
        question_analysis=QuestionAnalysis.model_validate(_regulatory_payload()),
    )

    # Same source-hierarchy invariant as the previous test — current wording
    # (commit 39af7e1) uses "peer evidence sources" + conflict resolution.
    assert "peer evidence sources" in captured["system"].lower()
    assert 'prefer external_source_passages' in captured["system"].lower()
