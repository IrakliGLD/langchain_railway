"""What is left of the price holds every source without a price, not PPA/CfD/import only.

In October and November 2025 the regulated thermal plants sold 11 and 12% of the
balancing electricity and had no tariff in the data. Their part of the price was
shown as 0 and told as PPA/CfD/import (2026-12-26).
"""
from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pandas as pd
import pytest

from agent import analyzer
from analysis.shares import PRICED_SOURCES, mark_unpriced_sources


def _frame(**changes):
    data = {"date": pd.to_datetime(["2025-09-01", "2025-11-01"]), "share_ppa_import_total": [0.8, 0.88],
            "residual_contribution_ppa_import_gel": [100.0, 149.0], "residual_contribution_ppa_import_usd": [37.0, 55.0]}
    for source in PRICED_SOURCES:
        data[f"share_{source}"] = [0.05, 0.03]
        for currency in ("gel", "usd"):
            data[f"price_{source}_{currency}"] = [120.0, 110.0]
            data[f"contribution_{source}_{currency}"] = [6.0, 3.3]
    return pd.DataFrame({**data, **changes})


@pytest.mark.parametrize("source", PRICED_SOURCES)
def test_any_source_without_a_price_is_named_in_what_is_left(source):
    marked = mark_unpriced_sources(_frame(**{
        f"price_{source}_gel": [120.0, None], f"price_{source}_usd": [44.0, None],
        f"contribution_{source}_gel": [6.0, 0.0], f"contribution_{source}_usd": [2.2, 0.0],
    }))

    assert marked["residual_includes"].tolist() == [
        "PPA/CfD/import", f"PPA/CfD/import + {PRICED_SOURCES[source]} (no price)"
    ]
    assert marked[f"contribution_{source}_gel"].isna().tolist() == [False, True]
    assert marked[f"contribution_{source}_usd"].isna().tolist() == [False, True]


def test_a_source_that_sold_nothing_needs_no_price():
    marked = mark_unpriced_sources(_frame(
        share_regulated_hpp=[0.05, 0.0], price_regulated_hpp_gel=[120.0, None], contribution_regulated_hpp_gel=[6.0, 0.0],
    ))
    assert set(marked["residual_includes"]) == {"PPA/CfD/import"}
    assert marked["contribution_regulated_hpp_gel"].tolist() == [6.0, 0.0]


def test_a_table_without_the_prices_makes_no_claim():
    frame = pd.DataFrame({"share_regulated_hpp": [0.1], "contribution_regulated_hpp_gel": [0.0]})
    pd.testing.assert_frame_equal(mark_unpriced_sources(frame), frame)


def _pressure(frame):
    def value(row, columns):
        for column in columns:
            if column in row and pd.notna(row[column].iloc[0]):
                return float(row[column].iloc[0])
        return None

    return {r["component"]: r for r in analyzer._build_component_pressure_summary(
        frame.iloc[[1]], frame.iloc[[0]], cur_gel=149.5, prev_gel=130.0, cur_usd=55.3, prev_usd=48.0, value_getter=value
    )}


def test_months_that_hold_different_sources_are_not_compared():
    frame = mark_unpriced_sources(_frame(
        price_regulated_new_tpp_gel=[120.0, None], price_regulated_new_tpp_usd=[44.0, None],
    ))
    record = _pressure(frame)["residual_ppa_import"]

    assert record["label"] == "residual PPA/CfD/import + regulated new TPP (no price) layer"
    assert record["includes_prev"] == "PPA/CfD/import"
    assert "not comparable" in record["mechanism_note"]
    assert "share is that of PPA/CfD/import only" in record["mechanism_note"]
    assert "contribution_delta_gel" not in record and "observed_pressure_gel" not in record
    assert record["contribution_cur_gel"] == 149.0


def test_months_that_hold_the_same_sources_are_compared():
    record = _pressure(mark_unpriced_sources(_frame()))["residual_ppa_import"]
    assert record["label"] == "residual PPA/CfD/import layer"
    assert record["contribution_delta_gel"] == 49.0
    assert record["observed_pressure_gel"] == "higher_residual_contribution"
