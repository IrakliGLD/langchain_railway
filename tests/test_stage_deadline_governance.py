"""A slow analyzer must not spend the summarizer's budget.

Incident 2026-08-17, requests 4 and 5. Budget 115,000 ms. Stage 0.2 took 41.5 s
and 36.1 s, leaving 72.2 s and 77.5 s; the per-call timeout is clamped to
``remaining - REQUEST_CLEANUP_ALLOWANCE_MS`` by
``RequestDeadline.bounded_timeout_seconds``, so Stage 4 got 69.2 s and 74.5 s
for a 22.4k-token prompt at reasoning_effort=high. Both timed out at exactly
those figures and shipped a 77-character "temporarily unavailable" string after
a 112-second wait. Nothing overspent -- the split was simply never governed.

Two properties are pinned here:

1. Stage 4 keeps a reserve, so an analyzer overrun is bounded and visible
   rather than silently charged to it. (Expressed as the summarizer's reserve
   rather than the analyzer's share -- the share form regressed production;
   tests/test_analyzer_deadline_floor.py records why.)
2. When Stage 4 starts with little time it is asked for a shorter answer rather
   than starting a call that cannot finish. A shorter answer beats a 112-second
   failure. Until 2026-12-26 it was given less evidence instead, which cost the
   answer its sources and saved almost no time.
"""

from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pytest  # noqa: E402

import config  # noqa: E402
import core.llm as llm_core  # noqa: E402
from utils.request_deadline import (  # noqa: E402
    RequestDeadline,
    bind_request_execution_scope,
)


def _deadline(budget_ms: int) -> RequestDeadline:
    return RequestDeadline.from_budget_ms(budget_ms=budget_ms, source="test")


def test_the_split_between_the_stages_is_configured():
    """An unstated split is what let Stage 0.2 take 41s of a 115s budget."""
    assert config.SUMMARIZER_DEADLINE_RESERVE_MS > 0
    assert 0.0 < config.ANALYZER_MINIMUM_DEADLINE_SHARE < 1.0


def test_analyzer_call_is_bounded_by_stage_4s_reserve():
    """A 115s budget must not hand Stage 0.2 the whole thing.

    Bounded by what Stage 4 needs, not by a fraction of the budget -- see
    tests/test_analyzer_deadline_floor.py for why the fraction was wrong.
    """
    with bind_request_execution_scope(deadline=_deadline(115_000)):
        seconds = llm_core._analyzer_timeout_seconds(configured_seconds=120.0)

    assert seconds > 0
    assert seconds < 115.0
    assert 115_000 - seconds * 1000 >= config.SUMMARIZER_DEADLINE_RESERVE_MS * 0.95


def test_analyzer_cap_never_exceeds_what_the_request_has_left():
    """Late in a request the share is irrelevant; the remaining budget rules."""
    with bind_request_execution_scope(deadline=_deadline(4_000)):
        seconds = llm_core._analyzer_timeout_seconds(configured_seconds=120.0)

    assert seconds <= 4.0


def test_analyzer_cap_is_inert_without_a_deadline():
    """Offline and test entry points have no request scope; keep them working."""
    assert llm_core._analyzer_timeout_seconds(configured_seconds=120.0) == 120.0


def test_reading_time_does_not_decide_how_much_evidence_is_kept():
    """Evidence used to be cut to 900 characters per second left.

    Reading is not what takes the time. Two live answers of 2026-12-25 took 75.3 s
    with 25,689 tokens read and 75.1 s with 7,966; both wrote about 2,350. The cut
    had removed the background and half of the law from the first one.
    tests/test_mixed_evidence_budget.py covers what is kept and the length limit
    that takes over.
    """
    assert not hasattr(llm_core, "_deadline_aware_summarizer_budget")
    assert not hasattr(llm_core, "_SUMMARIZER_CHARS_PER_SECOND")


@pytest.mark.parametrize("seconds", [72.2, 77.5, 87.8, 100])
def test_an_answer_from_data_gets_a_length_that_fits_the_time_left(seconds):
    """The time-outs of August and September 2026 had 72 to 88 s left.

    The slowest live answer from data took 0.20 s for each word, thinking at high
    effort included. Thinking does not grow with the length, so running a fifth
    over adds about a tenth to the time.
    """
    words = llm_core._answer_word_limit(int(seconds * 1000), from_law=False)

    assert words * 0.20 * 1.1 < seconds - 3
    assert words * 0.20 > (seconds - 3) * 0.7
    assert words < llm_core._answer_word_limit(int(seconds * 1000), from_law=True)


def test_structured_summarizer_reserves_execution_time_while_coalescing(monkeypatch):
    observed: dict = {}

    def _cached(_key, **kwargs):
        observed.update(kwargs)
        return (
            '{"answer":"cached","claims":[],"citations":[],"confidence":0.9}',
            None,
        )

    monkeypatch.setattr(llm_core, "_cache_get_or_reserve", _cached)

    result = llm_core.llm_summarize_structured(
        user_query="Why did the price change?",
        data_preview="date,value\n2026-07-01,112.1",
        stats_hint="Previous value: 140.99",
    )

    assert result.answer == "cached"
    assert observed["minimum_remaining_ms"] == config.SUMMARIZER_DEADLINE_RESERVE_MS


def test_structured_summarizer_releases_reservation_on_provider_failure(monkeypatch):
    reservation = object()
    cancelled: list[tuple[str, object]] = []

    monkeypatch.setattr(
        llm_core,
        "_cache_get_or_reserve",
        lambda *_args, **_kwargs: (None, reservation),
    )
    monkeypatch.setattr(
        llm_core,
        "_cache_cancel_in_flight",
        lambda key, token=None: cancelled.append((key, token)),
    )
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_args, **_kwargs: object())

    def _fail(*_args, **_kwargs):
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(llm_core, "_invoke_at_stage", _fail)

    try:
        llm_core.llm_summarize_structured(
            user_query="Why did the price change?",
            data_preview="date,value\n2026-07-01,112.1",
            stats_hint="Previous value: 140.99",
        )
    except TimeoutError:
        pass
    else:
        raise AssertionError("provider failure should escape the LLM boundary")

    assert len(cancelled) == 1
    assert cancelled[0][1] is reservation


class _DummyCache:
    def get(self, _key):
        return None

    def set(self, _key, _value):
        return None


class _DummyMessage:
    content = '{"answer":"ok","claims":[],"citations":[],"confidence":0.9}'
    response_metadata: dict = {}


def test_a_cramped_stage_4_asks_for_a_short_answer_from_the_same_evidence(monkeypatch):
    """End to end: little time must shorten the answer and leave its sources whole."""
    captured: dict = {}

    monkeypatch.setattr(llm_core, "llm_cache", _DummyCache())
    monkeypatch.setattr(llm_core, "SUMMARIZER_PROMPT_BUDGET_MAX_CHARS", 100_000)
    monkeypatch.setattr(llm_core, "get_llm_for_stage", lambda *_a, **_k: object())
    monkeypatch.setattr(llm_core, "_log_usage_for_message", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_core.metrics, "log_llm_call", lambda *_a, **_k: None)

    def _capture(_llm, messages, *_args, **_kwargs):
        captured.setdefault("prompts", []).append(messages[1][1])
        return _DummyMessage()

    monkeypatch.setattr(llm_core, "_invoke_at_stage", _capture)

    big_preview = "\n".join(
        f"2026-{month:02d}-01,{0.19 + month / 1000:.4f},{180 + month}" for month in range(1, 13)
    ) * 40
    kwargs = dict(
        user_query="Is retail cheaper than wholesale for a 35-100 kV customer?",
        data_preview="date,final_price_net_gel_kwh,p_bal_gel\n" + big_preview,
        stats_hint="--- ANNUAL MAKE-OR-BUY COMPARISON ---\n" + ("stat line\n" * 400),
        domain_knowledge="domain " * 2000,
        vector_knowledge="passage " * 2000,
    )

    with bind_request_execution_scope(deadline=_deadline(300_000)):
        llm_core.llm_summarize_structured(**kwargs)
    with bind_request_execution_scope(deadline=_deadline(25_000)):
        llm_core.llm_summarize_structured(**kwargs)

    roomy_prompt, cramped_prompt = captured["prompts"]
    assert "ANSWER LENGTH CONTRACT" not in roomy_prompt
    assert "Write at most 50 words" in cramped_prompt
    for text in ("stat line", "domain ", "passage ", "2026-"):
        assert cramped_prompt.count(text) == roomy_prompt.count(text)
