"""A question that needs data, background and law keeps some of each.

A live answer of 2026-12-25 had 97,120 characters of material. It was cut to
74,976 to save time: all of the background and half of the law went, and the
model was not told. The sizes below are the ones of that request.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pytest  # noqa: E402

import core.llm as llm_core  # noqa: E402
from contracts.question_analysis import AnswerKind  # noqa: E402
from utils.request_deadline import (  # noqa: E402
    RequestDeadline,
    bind_request_execution_scope,
)

SOURCES = {"DATA": 11_748, "STAT": 32_136, "KNOW": 11_927, "LAWX": 18_727}
NOTE = "SHORTENED SOURCES"


def _lines(tag: str, size: int) -> str:
    lines: list[str] = []
    while sum(map(len, lines)) < size:
        lines.append(f"{tag}{len(lines):04d} text of this line, 2024-{len(lines) % 12 + 1:02d}.\n")
    return "".join(lines)


def _kept(monkeypatch, *, seconds=90, kind=AnswerKind.EXPLANATION, sources=SOURCES, budget=100_000):
    """Ask through the real prompt builder: (share kept of each source, prompt)."""
    seen: dict[str, str] = {}

    class _Reply:
        content = '{"answer":"x","claims":["x"],"citations":["statistics"],"confidence":0.9}'
        response_metadata: dict = {}

    def _capture(_llm, messages, _model):
        seen["prompt"] = messages[1][1]
        return _Reply()

    monkeypatch.setattr(llm_core, "SUMMARIZER_PROMPT_BUDGET_MAX_CHARS", budget)
    monkeypatch.setattr(llm_core, "_cache_get_or_reserve", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(llm_core, "_cache_set", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_a, **_k: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_core, "_invoke_with_resilience", _capture)
    texts = {tag: _lines(tag, size) for tag, size in sources.items()}
    deadline = RequestDeadline.from_budget_ms(budget_ms=seconds * 1000, source="test")
    with bind_request_execution_scope(deadline=deadline):
        llm_core.llm_summarize_structured(
            user_query="Why did the price change and what do the rules say?",
            data_preview=texts["DATA"],
            stats_hint=texts["STAT"],
            lang_instruction="Respond in English.",
            conversation_history=[{"question": "HIST earlier question", "answer": "earlier " * 150}],
            domain_knowledge=texts["KNOW"],
            vector_knowledge=texts["LAWX"],
            effective_answer_kind=kind,
            response_mode="data_primary",
        )
    prompt = seen["prompt"]
    share = {
        tag: len(set(re.findall(tag + r"\d{4}", prompt))) / max(1, text.count("\n"))
        for tag, text in texts.items()
    }
    return share, prompt


@pytest.mark.parametrize("seconds", [100, 70, 45])
def test_little_time_does_not_remove_evidence(monkeypatch, seconds):
    share, prompt = _kept(monkeypatch, seconds=seconds)

    assert min(share.values()) > 0.95
    assert NOTE not in prompt


@pytest.mark.parametrize(
    "kind",
    [AnswerKind.EXPLANATION, AnswerKind.COMPARISON, AnswerKind.SCENARIO, AnswerKind.FORECAST],
)
def test_every_source_keeps_a_share_when_not_everything_fits(monkeypatch, kind):
    share, prompt = _kept(monkeypatch, kind=kind, budget=75_000)

    assert min(share.values()) > 0.45
    assert len(prompt) <= 75_000
    # The earlier conversation goes first: it is no evidence for this answer.
    assert "HIST earlier question" not in prompt


def test_the_order_still_decides_when_even_the_shares_do_not_fit(monkeypatch):
    share, prompt = _kept(monkeypatch, budget=45_000)

    assert len(prompt) <= 45_000
    assert share["KNOW"] < share["LAWX"] or share["KNOW"] == share["LAWX"] == 0
    assert share["STAT"] > share["LAWX"]


def test_the_model_is_told_what_was_cut(monkeypatch):
    _share, prompt = _kept(monkeypatch, budget=75_000)
    note = prompt.partition(NOTE)[2]

    assert "DOMAIN_KNOWLEDGE" in note
    assert "EXTERNAL_SOURCE_PASSAGES" in note
    assert "STATISTICS" not in note
    assert "CONVERSATION_HISTORY" not in note
    assert "Do not conclude" in note
    # It is an instruction, so it stands outside the untrusted blocks.
    assert prompt.rindex(">>>") < prompt.index(NOTE)


def test_a_source_that_was_empty_is_not_reported_as_cut(monkeypatch):
    sources = {**SOURCES, "KNOW": 0}
    _share, prompt = _kept(monkeypatch, sources={k: v for k, v in sources.items()}, budget=60_000)

    assert "DOMAIN_KNOWLEDGE" not in prompt.partition(NOTE)[2]
