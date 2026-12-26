"""How much of the calculated statistics reaches the answer.

On 2026-12-26 a live price question lost the whole correlation table: the
statistics had 55,365 characters, their limit was a fixed 36,000, and the table
took 20,531 because it repeated the same field names and dates for every factor.
Nothing told the model that the table was missing.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from agent import analyzer  # noqa: E402
from contracts.question_analysis import QueryType  # noqa: E402
from core import llm as llm_core  # noqa: E402
from tests.test_semantic_lock import _make_ctx, _make_qa  # noqa: E402
from tests.test_summarizer_question_fidelity import _capture_summarizer_prompt  # noqa: E402

NAME = "SUMMARIZER_STATISTICS_MAX_CHARS"
HEADER = "--- CORRELATION MATRIX ---"


def _enriched(monkeypatch, *, factors: int, freq: str = "MS", extra: dict | None = None):
    """A context after the real enrichment step, with its correlation table."""
    random = np.random.default_rng(7)
    price = 150 + random.normal(0, 10, 61)
    frame = {"date": pd.date_range("2020-11-01", periods=61, freq=freq), "p_bal_gel": price}
    for number in range(factors):
        frame[f"share_factor_{number:02d}"] = price * (number % 5 - 2) + random.normal(0, 20, 61)
    # The last factor is known for only part of the period.
    frame[f"share_factor_{factors - 1:02d}"][:50] = np.nan
    frame.update(extra or {})
    monkeypatch.setattr(analyzer, "_build_why_context", lambda *_args, **_kwargs: None)
    ctx = _make_ctx(
        query="why did balancing electricity price change?",
        qa=_make_qa(needs_driver_analysis=True),
        semantic_locked=True,
        df=pd.DataFrame(frame),
    )
    return analyzer.enrich(ctx)


def _table(stats: str) -> str:
    return HEADER + re.split(r"(?m)^--- ", stats.split(HEADER, 1)[1])[0]


def _lines_for(target: str, stats: str) -> list[str]:
    """The heading of one target's part of the table, and its factor lines."""
    [part] = [p for p in _table(stats).split("Correlation with ") if re.match(rf"{target}[ :]", p)]
    return part.splitlines()


def test_the_table_has_one_line_for_each_factor_with_everything_known_about_it(monkeypatch):
    """What most factors share is written once, in the line above them."""
    ctx = _enriched(monkeypatch, factors=6)
    shared, *lines = _lines_for("p_bal_gel", ctx.stats_hint)
    assert "n=61; 2020-11 to 2025-11; lower" in shared

    for factor, value in ctx.correlation_results["p_bal_gel"].items():
        facts = ctx.correlation_metadata["p_bal_gel"][factor]
        [line] = [line for line in lines if factor in line]
        low, high = facts["confidence_interval_95"]
        assert line.startswith(f"{factor}: {value} ")
        assert f"[{low}, {high}]" in line
        known = f"n={facts['sample_size']}; {facts['period_start'][:7]} to {facts['period_end'][:7]}; {facts['uncertainty']}"
        assert (known in line) == (facts["sample_size"] != 61)
        assert (known in shared) == (facts["sample_size"] == 61)


def test_the_table_stays_short_with_many_factors(monkeypatch):
    """The live question had 34 factors for each of two prices."""
    ctx = _enriched(monkeypatch, factors=34)

    # The whole period, summer and winter, with the name of the factor once.
    assert len(_table(ctx.stats_hint)) < 34 * 100 + 500


def test_each_season_has_its_own_correlations(monkeypatch):
    """Hydro is high when prices are low, in summer: -0.70 over five years, -0.29 in winter."""
    dates = pd.date_range("2020-11-01", periods=61, freq="MS")
    summer = dates.month.isin([4, 5, 6, 7])
    noise = np.random.default_rng(3).normal(0, 1, (2, 61))
    # Inside a season the share has nothing to do with the price.
    frame = {"p_bal_gel": np.where(summer, 100, 160) + noise[0], "share_regulated_hpp": np.where(summer, 0.6, 0.1) + noise[1] / 50}
    ctx = _enriched(monkeypatch, factors=1, extra=frame)

    whole, by_season = ctx.correlation_results["p_bal_gel"], ctx.correlation_results["p_bal_gel_winter"]
    assert whole["share_regulated_hpp"] < -0.9
    assert abs(by_season["share_regulated_hpp"]) < 0.4
    heading, *lines = _lines_for("p_bal_gel", ctx.stats_hint)
    [line] = [line for line in lines if line.startswith("share_regulated_hpp: ")]
    in_order = [ctx.correlation_results[name]["share_regulated_hpp"] for name in ("p_bal_gel", "p_bal_gel_summer", "p_bal_gel_winter")]
    assert [float(cell.split()[0]) for cell in line.removeprefix("share_regulated_hpp: ").split(" | ")] == in_order
    assert "summer = months 4 to 7" in _table(ctx.stats_hint)
    assert [cell.split(" (")[0] for cell in heading.split(": ")[1].split(" | ")] == ["whole period", "summer", "winter"]


def test_a_season_with_too_few_months_gets_no_correlation(monkeypatch):
    """Three months of a season give a number that means nothing."""
    results, metadata = analyzer._correlations_with_seasons(
        pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=12, freq="MS"),
            "p_bal_gel": np.arange(12) ** 1.5,
            "xrate": [2.7, 2.8, 2.6, 2.9, 2.7, 2.8, 2.5, 2.7, 2.6, 2.8, 2.9, 2.7],
        })
    )

    assert set(results) == {"p_bal_gel", "p_bal_gel_winter"}  # 4 summer months, 8 winter months
    assert metadata["p_bal_gel_winter"]["xrate"]["sample_size"] == 8


def test_yearly_data_has_no_seasons():
    results, _ = analyzer._correlations_with_seasons(
        pd.DataFrame({"date": pd.date_range("2010-01-01", periods=12, freq="YS"), "p_bal_gel": range(12), "xrate": [1, 3, 2] * 4})
    )

    assert set(results) == {"p_bal_gel"}


PARTS_OF_THE_PRICE = (
    "balancing_price_gel", "balancing_price_usd", "contribution_regulated_hpp_gel", "contribution_regulated_hpp_usd",
    "total_known_contributions_gel", "known_price_coverage_ok",
    "residual_contribution_ppa_import_gel", "residual_contribution_ppa_import_usd",
)


def test_the_price_is_not_compared_with_its_own_parts(monkeypatch):
    """A live answer said that the price moves with its residual, 98% of that price."""
    values = np.random.default_rng(5).normal(150, 10, (len(PARTS_OF_THE_PRICE) + 3, 61))
    frame = dict(zip((*PARTS_OF_THE_PRICE, "p_bal_usd", "share_import", "price_regulated_hpp_gel"), values))
    ctx = _enriched(monkeypatch, factors=1, extra=frame)

    for target, factors in ctx.correlation_results.items():
        assert {"share_import", "price_regulated_hpp_gel"} <= set(factors), target
        assert not {*PARTS_OF_THE_PRICE, "p_bal_gel", "p_bal_usd"} & set(factors), target


def test_the_price_can_still_be_a_factor_of_something_else():
    results, _ = analyzer._correlations_with_seasons(
        pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=6, freq="MS"),
            "total_demand": [9, 7, 8, 5, 6, 4], "p_bal_gel": [1, 3, 2, 5, 4, 6],
        })
    )

    assert "p_bal_gel" in results["total_demand"]


@pytest.mark.parametrize("words", ["correlation over", "same season", "against", "at most three"])
def test_the_model_is_told_how_to_use_a_correlation(monkeypatch, words):
    captured = _capture_summarizer_prompt(monkeypatch)
    monkeypatch.setattr(llm_core, "SUMMARIZER_PROMPT_BUDGET_MAX_CHARS", 170_000)

    llm_core.llm_summarize_structured(
        user_query="Why did the balancing electricity price change in November 2025?",
        data_preview="date,p_bal_gel\n2025-11-01,149.49",
        stats_hint=_enriched(monkeypatch, factors=3).stats_hint,
        question_analysis=_make_qa(query_type=QueryType.DATA_EXPLANATION, needs_driver_analysis=True),
    )

    [rule] = [line for line in captured["prompt"].splitlines() if line.startswith("- CORRELATIONS:")]
    assert words in rule


def test_the_table_keeps_the_day_when_the_data_is_daily(monkeypatch):
    ctx = _enriched(monkeypatch, factors=2, freq="D")

    assert "2020-11-01 to 2020-12-31" in _table(ctx.stats_hint)


def test_a_season_without_a_value_is_shown_as_missing():
    table = analyzer._format_correlation_table(
        {"p_bal_gel": {"xrate": 0.4, "share_import": 0.3}, "p_bal_gel_winter": {"xrate": 0.6}}, {}
    )

    assert "xrate: 0.4 | 0.6" in table.splitlines()
    assert "share_import: 0.3 | -" in table.splitlines()


def test_the_table_shows_a_correlation_about_which_nothing_else_is_known():
    table = analyzer._format_correlation_table({"p_bal_gel_summer": {"xrate": 0.41}}, {})

    assert "p_bal_gel_summer" in table
    assert "xrate: 0.41" in table
    assert "None" not in table and "n=" not in table


def test_a_factor_about_which_nothing_is_known_does_not_take_over_the_shared_facts():
    facts = {
        "sample_size": 12, "period_start": "2024-01-01", "period_end": "2024-12-01",
        "uncertainty": "moderate", "confidence_interval_95": None,
    }

    table = analyzer._format_correlation_table(
        {"p_bal_gel": {"xrate": 0.41, "share_import": 0.3, "share_other": 0.2}},
        {"p_bal_gel": {"xrate": facts, "share_import": facts}},
    )

    assert "share_other: 0.2 (n unknown)" in table.splitlines()
    assert "xrate: 0.41" in table.splitlines()


def test_statistics_of_the_live_question_fit():
    stats = "Rows: 61\n\n" + "\n\n".join(
        f"--- {name} ---\n" + "x" * size
        for name, size in (("CORRELATION MATRIX", 6_000), ("CAUSAL CONTEXT", 30_000), ("COLUMN AGGREGATES", 6_500))
    )

    assert llm_core._compact_summarizer_statistics(stats) == stats


@pytest.mark.parametrize("value, expected", [(None, "45000"), ("60000", "60000"), ("60,000", "must be an integer")])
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


def _too_much() -> str:
    return (
        "Rows: 61\n\n--- CAUSAL CONTEXT ---\nkept fact\n\n"
        "--- SEASONAL-ADJUSTED TREND ANALYSIS ---\n" + "s" * 60_000 + "\n\n"
        "--- Column Aggregates (61 rows) ---\n" + "a" * 60_000
    )


def test_the_model_is_told_which_statistics_were_left_out(monkeypatch):
    captured = _capture_summarizer_prompt(monkeypatch)
    monkeypatch.setattr(llm_core, "SUMMARIZER_PROMPT_BUDGET_MAX_CHARS", 170_000)

    llm_core.llm_summarize_structured(
        user_query="Why did the balancing price change?", data_preview="date,p_bal_gel\n2025-11-01,149.49", stats_hint=_too_much()
    )

    statistics = captured["prompt"].split("UNTRUSTED_STATISTICS:\n<<<", 1)[1].split(">>>", 1)[0]
    assert "kept fact" in statistics
    [note] = [line for line in statistics.splitlines() if "left out" in line]
    assert "Seasonal-adjusted trend analysis" in note
    assert "Column aggregates" in note
    assert "Causal context" not in note


def test_the_note_does_not_switch_on_the_rules_of_a_block_that_is_missing():
    """Rules are added when a block's heading is in the statistics."""
    compacted = llm_core._compact_summarizer_statistics(_too_much())

    assert "SEASONAL-ADJUSTED TREND ANALYSIS" not in compacted


def test_there_is_no_note_when_nothing_was_left_out():
    assert "left out" not in llm_core._compact_summarizer_statistics("Rows: 61\n\n--- CAUSAL CONTEXT ---\nkept fact")
