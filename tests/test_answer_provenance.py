"""Tests for agent.answer_provenance (design item 5 — answer-provenance surface)."""

from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pytest

from agent.answer_provenance import build_answer_provenance
from agent.public_metadata import build_public_response_metadata
from contracts.chat_gateway_v2 import build_chat_gateway_v2_response
from models import QueryContext, TerminalOutcome


def _ctx(**overrides):
    ctx = QueryContext(query="test")
    for key, value in overrides.items():
        setattr(ctx, key, value)
    return ctx


def test_deterministic_render_path():
    ctx = _ctx(summary_source="generic_renderer", used_tool=True,
               tool_name="get_prices", provenance_source="tool",
               vector_retrieval_tier="skip")
    block = build_answer_provenance(ctx)
    assert block["answer_path"] == "deterministic_render"
    assert block["tool_name"] == "get_prices"
    assert block["used_sql"] is False
    assert block["retrieval_tier"] == "skip"


def test_specialized_formatter_path():
    ctx = _ctx(summary_source="deterministic_share_summary")
    assert build_answer_provenance(ctx)["answer_path"] == "specialized_formatter"


def test_narrative_and_gate_fields():
    ctx = _ctx(summary_source="structured_summary_grounding_fallback",
               summary_provenance_gate_passed=False,
               summary_provenance_gate_reason="coverage_below_threshold",
               summary_provenance_coverage=0.42)
    block = build_answer_provenance(ctx)
    assert block["answer_path"] == "guardrail_fallback"
    assert block["grounding_gate"] == {
        "passed": False, "reason": "coverage_below_threshold", "coverage": 0.42,
    }


def test_citation_gate_fallback_has_explicit_guardrail_path():
    block = build_answer_provenance(_ctx(summary_source="citation_gate_fallback"))
    assert block["answer_path"] == "guardrail_fallback"


def test_grounded_subset_has_own_answer_path():
    """A repaired grounded-subset answer is a partial-but-grounded path, distinct
    from the guardrail apology and from a full narrative answer."""
    block = build_answer_provenance(_ctx(summary_source="grounded_subset"))
    assert block["answer_path"] == "grounded_subset"


def test_sql_fallback_flagged():
    ctx = _ctx(summary_source="structured_summary", used_tool=False,
               safe_sql="SELECT 1", tool_name="")
    block = build_answer_provenance(ctx)
    assert block["used_sql"] is True
    assert block["tool_name"] == ""


def test_clarify_and_unknown_paths():
    assert build_answer_provenance(_ctx(summary_source="clarification_request"))["answer_path"] == "clarify"
    assert build_answer_provenance(_ctx())["answer_path"] == "unknown"


def test_analyzer_subblock_without_analysis():
    block = build_answer_provenance(_ctx())
    assert block["analyzer"] == {
        "authoritative": False, "query_type": "", "answer_kind": "", "confidence": 0.0,
    }


def test_never_crashes_on_partial_context():
    """The block must never be able to fail a response — /ask tests use
    duck-typed SimpleNamespace stand-ins for QueryContext."""
    from types import SimpleNamespace

    block = build_answer_provenance(SimpleNamespace())
    assert block["answer_path"] == "unknown"
    assert block["analyzer"]["authoritative"] is False
    assert block["grounding_gate"]["passed"] is False


def _published(ctx):
    """Whether the answer passed the check, and why, in every place a caller can read it."""
    provenance = build_answer_provenance(ctx)
    trust = build_chat_gateway_v2_response(
        ctx, answer="answer", request_id="r", execution_time=0.1, answer_provenance=provenance, session_continuity_available=False).trust
    metadata = build_public_response_metadata(
        ctx, request_id="r", trace_id="t", metric_unit_registry_version="1", request_deadline={}, answer_provenance=provenance)
    gate = provenance["grounding_gate"]
    return {(gate["passed"], gate["reason"]), (trust.grounding_passed, trust.grounding_reason),
            (metadata["summary_provenance_gate_passed"], metadata["summary_provenance_gate_reason"])}


@pytest.mark.parametrize("outcome", [o for o in TerminalOutcome if o is not TerminalOutcome.DATA_ANSWER])
@pytest.mark.parametrize("written", [True, False], ids=["enum", "text"])
def test_only_an_answer_from_data_can_say_that_it_passed_the_check(outcome, written):
    """The writers mark a refusal as passed, and the check then finds no claims to reject (audit F53)."""
    ctx = _ctx(terminal_outcome=outcome if written else outcome.value,
               summary_provenance_gate_passed=True, summary_provenance_gate_reason="no_claims", summary_provenance_coverage=1.0)
    assert _published(ctx) == {(False, f"not_applicable_{outcome.value}")}


def test_a_specific_reason_is_kept():
    ctx = _ctx(is_conceptual=True, summary_provenance_gate_passed=True, summary_provenance_gate_reason="not_applicable_brief_knowledge")
    assert _published(ctx) == {(False, "not_applicable_brief_knowledge")}


def test_a_checked_data_answer_still_says_that_it_passed():
    ctx = _ctx(terminal_outcome="data_answer", summary_provenance_gate_passed=True, summary_provenance_gate_reason="ok")
    assert _published(ctx) == {(True, "ok")}
