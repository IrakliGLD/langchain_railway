"""How much of the background notes and of the data table reaches the answer.

``DOMAIN_KNOWLEDGE_MAX_CHARS_WITH_VECTOR`` was added on 2026-05-15 and set to
50,000 in production. On 2026-08-13 a fixed 12,000 replaced it, and nobody
noticed that the setting did nothing: a live price question kept 11,927 of
64,041 characters.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import config  # noqa: E402
from agent import summarizer  # noqa: E402
from contracts.vector_knowledge import (  # noqa: E402
    RetrievalStrategy,
    VectorChunkRecord,
    VectorKnowledgeBundle,
    VectorKnowledgeMode,
)
from core import llm as llm_core  # noqa: E402
from models import QueryContext  # noqa: E402

NAME = "DOMAIN_KNOWLEDGE_MAX_CHARS_WITH_VECTOR"


def _notes(sections: int) -> str:
    return json.dumps(
        {"balancing_price": "# Price\n\n" + "\n\n".join(f"## Part {n:03d}\n" + "price text " * 90 for n in range(sections))}
    )


@pytest.mark.parametrize("value, expected", [(None, "40000"), ("50000", "50000"), ("50,000", "must be an integer")])
def test_the_setting_is_read(value, expected):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop(NAME, None)
    if value is not None:
        env[NAME] = value
    code = f"import config; print(config.{NAME})"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=Path(__file__).parents[1]
    )

    assert expected in (done.stdout + done.stderr).strip().splitlines()[-1]


def _ask(monkeypatch, answer, ctx) -> str:
    """The notes that the answer writer is given."""
    seen: dict = {}

    class _Stop(Exception):
        pass

    def _capture(*_args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(summarizer, "llm_summarize_structured", _capture)
    monkeypatch.setattr(summarizer, "llm_summarize", lambda *_a, **_k: "text", raising=False)
    monkeypatch.setattr(summarizer, "get_relevant_domain_knowledge", lambda *_a, **_k: _notes(60))
    try:
        answer(ctx)
    except _Stop:
        pass
    return seen["domain_knowledge"]


def _context(**changes) -> QueryContext:
    chunk = VectorChunkRecord(id="1", document_id="d", document_title="Rules", text_content="A rule.", similarity_score=0.9)
    ctx = QueryContext(query="Why did the balancing price change?")
    ctx.vector_knowledge = VectorKnowledgeBundle(
        query="q", retrieval_mode=VectorKnowledgeMode.active, strategy=RetrievalStrategy.hybrid, top_k=1, chunk_count=1,
        chunks=[chunk],
    )
    ctx.vector_knowledge_source = "vector_active"
    ctx.vector_knowledge_prompt = "EXTERNAL_SOURCE_PASSAGES:\n\n[1] Rules\nA rule."
    for key, value in changes.items():
        setattr(ctx, key, value)
    return ctx


@pytest.mark.parametrize("limit", [20_000, 50_000])
def test_both_kinds_of_answer_use_the_setting(monkeypatch, limit):
    monkeypatch.setattr(summarizer, NAME, limit)
    data = {
        "df": pd.DataFrame({"date": [pd.Timestamp("2024-01-01")], "p_bal_gel": [100.0]}),
        "rows": [("2024-01-01", 100.0)],
        "cols": ["date", "p_bal_gel"],
        "preview": "date,p_bal_gel\n2024-01-01,100",
        "stats_hint": "Rows: 1",
    }
    monkeypatch.setattr(summarizer, "_should_load_data_summary_domain_knowledge", lambda *_a, **_k: True)

    for kept in (
        _ask(monkeypatch, summarizer.answer_conceptual, _context()),
        _ask(monkeypatch, summarizer.summarize_data, _context(**data)),
    ):
        assert limit - 1_500 < len(kept) <= limit


# ---------------------------------------------------------------------------
# The data table, and what gives way when not everything fits
# ---------------------------------------------------------------------------


def _table(months: int) -> str:
    rows = [f"{2000 + n // 12}-{n % 12 + 1:02d}-01," + ",".join(["123.4567"] * 11) for n in range(months)]
    return "\n".join(["date," + ",".join(f"series_{n}" for n in range(11)), *rows])


def _prompt(monkeypatch, *, table: str, notes: str, law: str = "LAW " * 4_000, budget=100_000, answer_kind=None) -> str:
    seen: dict = {}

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
    llm_core.llm_summarize_structured(
        user_query="What is the surplus rule?", data_preview=table, stats_hint="STAT " * 4_000,
        domain_knowledge=notes, vector_knowledge=law, response_mode="data_primary",
    )
    return seen["prompt"]


def _block(prompt: str, name: str) -> str:
    return prompt.split(f"UNTRUSTED_{name}:\n<<<", 1)[1].split(">>>", 1)[0]


def test_the_table_comes_whole_when_there_is_room(monkeypatch):
    table = _table(260)
    assert 26_000 < len(table) < config.PREVIEW_MAX_CHARS

    assert _block(_prompt(monkeypatch, table=table, notes=""), "DATA_PREVIEW") == table


def test_what_does_not_fit_is_chosen_by_relevance_not_by_place(monkeypatch):
    """The section about the question is the last one: a cut from the end takes it first."""
    notes = json.loads(_notes(45))
    notes["balancing_price"] += "\n\n## The surplus rule\nSURPLUS-ANSWER " + "surplus rule " * 60
    prompt = _prompt(monkeypatch, table=_table(260), notes=json.dumps(notes), budget=95_000)

    kept = _block(prompt, "DOMAIN_KNOWLEDGE")
    assert "SURPLUS-ANSWER" in kept
    json.loads(kept)  # whole sections, not a text that breaks off
    assert "[truncated]" not in prompt
    assert len(prompt) <= 95_000
    assert "DOMAIN_KNOWLEDGE" in prompt.split("SHORTENED SOURCES", 1)[1]


def test_the_law_and_the_statistics_stay_whole_when_notes_and_table_can_give_way(monkeypatch):
    law = "LAW " * 4_600
    prompt = _prompt(monkeypatch, table=_table(280), notes=_notes(48), law=law)

    assert _block(prompt, "EXTERNAL_SOURCE_PASSAGES") == law
    assert _block(prompt, "STATISTICS").strip() == ("STAT " * 4_000).strip()
    table = _block(prompt, "DATA_PREVIEW")
    assert "2000-01-01" in table and "2023-04-01" in table
    assert "[truncated]" not in prompt
