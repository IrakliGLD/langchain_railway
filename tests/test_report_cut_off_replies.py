"""A report plan or draft that the provider cut off is never used as if it were whole (audit F32)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pytest

import core.llm as llm
from agent.report_document_generation import ReportDocumentGenerationError, generate_report_document
from agent.report_intent import build_report_planning_context
from contracts.report import ReportPlan
from contracts.report_document import ReportDocumentDraft, ReportDocumentSectionRole
from core.provider_clients import IncompleteReply, Reply, _Client
from core.report_job_processor import ReportJobFailure, ReportJobProcessor
from models import QueryContext
from tests.fixtures_report_manifest import _manifest, _plan_payload
from tests.test_report_document_pipeline_v2 import _QUERY, _document_components, _valid_document_draft
from tests.test_report_job_processor import _V2_QUERY, _Control, _lease
from tests.test_report_research_llm import _response_payload
from tests.test_report_sections import _draft

METHODS = ["json_schema", "function_calling", "prompt"]


class _Scripted(_Client):
    """A provider that gives these replies in turn, in the place where the requested method puts them."""

    def __init__(self, *replies):
        self.replies, self.calls, self.ended = replies, 0, None

    def _send(self, _messages, output, **_options):
        text, self.ended = self.replies[self.calls]
        self.calls += 1
        if output and output.method == "function_calling":
            return Reply("", None, {"finish_reason": self.ended}, text)
        return Reply(text, None, {"finish_reason": self.ended})

    def stored(self, *_arguments):
        assert self.ended == "stop", "a cut-off reply was stored for reuse"


@pytest.fixture
def provider(monkeypatch):
    def install(method, *replies):
        client = _Scripted(*replies)
        monkeypatch.setattr(llm, "REPORT_MODEL_TYPE", "openai", raising=False)
        monkeypatch.setattr(llm, "REPORT_MODEL", "gpt-5.6-luna", raising=False)
        monkeypatch.setattr(llm, "REPORT_STRUCTURED_OUTPUT_METHOD", method, raising=False)
        monkeypatch.setattr(llm, "get_llm_for_stage", lambda *_a, **_k: client)
        monkeypatch.setattr(llm, "_cache_get_or_reserve", lambda _key, **_k: (None, "token"))
        monkeypatch.setattr(llm, "_cache_set", client.stored)
        return client

    return install


def whole_plan():
    return {k: v for k, v in _response_payload().items() if k not in ("contract_version", "query_digest", "language_code")}


def cut_plan():
    """The last question ends in the middle. Every required field has arrived, so no later check can notice."""
    plan = whole_plan()
    track = plan["tracks"][-1]
    track["research_questions"] = [*track.pop("research_questions"), "Which rules set the balancing price?"]
    text = json.dumps(plan)
    return text[:text.index("set the balancing price?")]


def plan_failure():
    processor = ReportJobProcessor(research_executor=lambda *_a, **_k: pytest.fail("research ran on part of a plan"))
    with pytest.raises(ReportJobFailure) as failure:
        processor(_lease(query=_V2_QUERY), _Control())
    return failure.value.error_code, failure.value.retryable


def cut_draft():
    document_plan, manifest = _document_components()[5], _document_components()[2]
    draft = _valid_document_draft(document_plan, manifest).model_dump(mode="json")
    text, last = json.dumps(draft), json.dumps(draft["sections"][-1]["paragraphs"][0]["text"])
    marker = '"evidence_refs": ["'
    end = text.index(marker, text.index(last[:40])) + len(marker) + 1
    return text[:end]


def sections_of(draft, *section_ids):
    """A whole reply with these sections of the draft, or with all of them."""
    sections = [s for s in draft.model_dump(mode="json")["sections"] if not section_ids or s["section_id"] in section_ids]
    return json.dumps({"contract_version": "report-document-repair-v1", "sections": sections}), "stop"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("text", [cut_plan(), json.dumps(whole_plan())], ids=["part", "whole"])
def test_a_plan_that_was_cut_off_is_retried_and_never_researched(text, method, provider):
    """Text that reads whole is refused too: only the provider knows whether it had finished."""
    client = provider(method, (text, "length"), (text, "length"))
    assert [plan_failure(), plan_failure()] == [("REPORT_PLAN_INVALID", True)] * 2
    assert client.calls == 2


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("part", [True, False], ids=["part", "whole"])
def test_a_draft_that_was_cut_off_is_not_a_draft(part, method, provider):
    research_plan, packets, manifest, _, _, plan = _document_components()
    provider(method, (cut_draft() if part else _valid_document_draft(plan, manifest).model_dump_json(), "length"))
    written = llm.llm_write_report_document(_QUERY, plan, research_plan, manifest, packets)
    assert not isinstance(written, ReportDocumentDraft) and not written.get("sections")


@pytest.mark.parametrize("method", METHODS)
def test_a_draft_that_was_cut_off_is_written_again(method, provider):
    """The second reply is cut off too, so this also covers a repair that never arrived whole."""
    research_plan, packets, manifest, _, _, plan = _document_components()
    whole = _valid_document_draft(plan, manifest)
    client = provider(method, (cut_draft(), "length"), (sections_of(whole)[0][:-40], "length"), sections_of(whole))
    draft = generate_report_document(
        _QUERY, plan, research_plan, manifest, packets, write_document=llm.llm_write_report_document, max_repair_attempts=2)
    assert draft == whole and client.calls == 3


@pytest.mark.parametrize("method", METHODS)
def test_a_full_report_writes_only_the_group_of_sections_that_was_cut_off_again(method, provider):
    research_plan, packets, manifest, _, _, plan = _document_components()
    whole = _valid_document_draft(plan, manifest)
    analysis = [s.section_id for s in plan.sections if s.role is ReportDocumentSectionRole.ANALYSIS]
    synthesis = [s.section_id for s in plan.sections if s.role is not ReportDocumentSectionRole.ANALYSIS]
    client = provider(method, (sections_of(whole, *analysis)[0][:-40], "length"),
                      sections_of(whole, *analysis), sections_of(whole, *synthesis))
    draft = generate_report_document(_QUERY, plan, research_plan, manifest, packets, max_repair_attempts=1)
    assert draft == whole and client.calls == 3


@pytest.mark.parametrize("method", METHODS)
def test_a_report_that_is_cut_off_every_time_ends_after_its_repairs(method, provider):
    research_plan, packets, manifest, _, _, plan = _document_components()
    client = provider(method, *[(cut_draft(), "length")] * 5)
    with pytest.raises(ReportDocumentGenerationError):
        generate_report_document(
            _QUERY, plan, research_plan, manifest, packets, write_document=llm.llm_write_report_document, max_repair_attempts=2)
    assert client.calls == 3


@pytest.mark.parametrize("call", ["plan", "repaired plan", "section", "answer"])
def test_any_other_text_that_was_cut_off_is_refused_and_not_stored(call, provider):
    """The text reads whole, so only the provider's reason tells that something is missing."""
    plan, manifest = ReportPlan.model_validate(_plan_payload()), _manifest()
    ask, text = {
        "plan": (lambda: llm.llm_plan_report("Explain the price trend.", manifest), _plan_payload()),
        "repaired plan": (lambda: llm.llm_repair_report_plan(
            "Explain the price trend.", manifest, build_report_planning_context(QueryContext(query="Explain the price trend.")), {}, []), _plan_payload()),
        "section": (lambda: llm.llm_write_report_section("Explain the price trend.", plan, plan.sections[1], manifest), _draft(plan.sections[1])),
        "answer": (lambda: llm.llm_summarize("What was the price?", "price 10", "Rows: 1"), "The price was 10"),
    }[call]
    provider("prompt", (text if isinstance(text, str) else json.dumps(text), "length"))
    with pytest.raises(IncompleteReply):
        ask()
