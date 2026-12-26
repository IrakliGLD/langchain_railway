"""
Pipeline Stage 3: Analysis & Enrichment

Handles share resolution, correlation analysis, forecast mode (CAGR),
"why" driver/association reasoning, trendline pre-calculation, and seasonal stats.
"""
import json
import logging
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text

from agent.provenance import sql_query_hash, stamp_provenance
from agent.router import extract_balancing_entities
from agent.scenario_contract import extract_scenario_requests, ground_scenario_requests
from agent.sql_executor import BALANCING_SHARE_PIVOT_SQL, ensure_share_dataframe, fetch_balancing_share_panel
from agent.user_supplied_series import attach_user_supplied_series
from analysis.seasonal_stats import (
    calculate_seasonal_stats,
    detect_monthly_timeseries,
    format_seasonal_stats,
)
from analysis.shares import UNPRICED_SOURCES, build_balancing_correlation_df, compute_regulated_plant_sales
from analysis.stats import quick_stats, rows_to_preview
from analysis.system_quantities import (
    normalize_period_series,
    normalize_period_series_with_granularity,
)
from contracts.question_analysis import AnswerKind, ChartIntent, RenderStyle, SemanticRole
from core.db_gateway import database_connection
from core.query_executor import ENGINE
from models import QueryContext
from utils.forecasting import (
    extract_excluded_years,
    extract_forecast_horizon_years,
    forecast_history_window_years,
)
from utils.share_thresholds import normalize_share_threshold
from utils.trace_logging import trace_detail

log = logging.getLogger("Enai")


# ---------------------------------------------------------------------------
# Constants — canonical definitions live in config.metric_config;
# re-exported here for backward compatibility with existing imports.
# ---------------------------------------------------------------------------

from agent.metric_registry import MetricContext, dispatch_metric
from config_metrics.metric_config import (
    BALANCING_SHARE_METADATA,
    DERIVED_METRIC_DEFAULTS,
    METRIC_VALUE_ALIASES,
    SEMANTIC_TO_COLUMNS,
    SUMMER_MONTHS,
)
from config_metrics.metric_units import metric_currency, metric_value_unit

MONTH_NAME_TO_NUMBER = {
    "january": 1, "jan": 1, "february": 2, "feb": 2,
    "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

# Minimum R² required to keep a linear-regression trendline in the forecast
# summary / chart.  Below this the fit explains too little variance to be
# useful (common case: USD prices driven by FX noise rather than a time trend).
_TRENDLINE_MIN_R_SQUARED = 0.30

_SCENARIO_TOTAL_INCOME_QUERY_SIGNALS = (
    "total income",
    "total revenue",
    "combined income",
    "combined revenue",
    "overall income",
    "overall revenue",
    "market sale",
    "market sales",
    "sell",
    "sales",
)
_SCENARIO_COMPONENT_QUERY_SIGNALS = (
    "cfd",
    "compensation",
    "payoff",
)
_SCENARIO_REFERENCE_QUERY_SIGNALS = (
    "strike",
    "reference",
    "benchmark",
    "threshold",
    "cap",
)


# ---------------------------------------------------------------------------
# Share summary helpers (moved from main.py)
# ---------------------------------------------------------------------------

def build_share_shift_notes(
    cur_shares: dict[str, float],
    prev_shares: dict[str, float],
) -> List[str]:
    """Generate textual notes describing month-over-month share changes."""
    notes = []
    if not cur_shares or not prev_shares:
        return notes

    deltas = []
    for key in cur_shares:
        cur_val = cur_shares.get(key, 0)
        prev_val = prev_shares.get(key, 0)
        delta = cur_val - prev_val
        meta = BALANCING_SHARE_METADATA.get(key, {})
        label = meta.get("label", key.replace("_", " "))
        cost = meta.get("cost", "unknown")
        usd = meta.get("usd_linked", False)
        deltas.append((label, delta, cost, usd, key))

    deltas.sort(key=lambda x: abs(x[1]), reverse=True)

    significant = [(lbl, d, c, u, k) for lbl, d, c, u, k in deltas if abs(d) >= 0.005]
    if not significant:
        return notes

    parts = []
    for label, delta, cost, usd, key in significant[:5]:
        direction = "↑" if delta > 0 else "↓"
        parts.append(f"{label} {direction}{abs(delta)*100:.1f}pp")

    notes.append(f"Share shifts month-over-month: {', '.join(parts)}.")

    cheap_delta = sum(d for _, d, c, _, _ in significant if c == "cheap")
    moderate_delta = sum(d for _, d, c, _, _ in significant if c == "moderate")
    expensive_delta = sum(d for _, d, c, _, _ in significant if c == "expensive")

    if cheap_delta < -0.01:
        notes.append("Cheaper balancing supply contracted — upward price pressure.")
    if cheap_delta > 0.01:
        notes.append("Cheaper balancing supply expanded — downward price pressure.")

    if moderate_delta > 0.01:
        notes.append("Moderate-cost groups expanded.")
    if moderate_delta < -0.01:
        notes.append("Moderate-cost groups contracted.")

    if expensive_delta > 0.01:
        notes.append("Expensive balancing supply expanded — upward price pressure.")
    if expensive_delta < -0.01:
        notes.append("Expensive balancing supply contracted — downward price pressure.")

    usd_delta = sum(d for _, d, _, u, _ in significant if u)
    if abs(usd_delta) >= 0.01:
        direction = "expanded" if usd_delta > 0 else "contracted"
        notes.append(f"USD-denominated sellers {direction} by {abs(usd_delta)*100:.1f}pp — xrate sensitivity {'increased' if usd_delta > 0 else 'decreased'}.")

    return notes


_COMPONENT_PRESSURE_SPECS = (
    {
        "component": "deregulated_ren",
        "share_col": "share_deregulated_ren",
        "label": "deregulated renewable",
        "price_cols": {
            "gel": "price_deregulated_ren_gel",
            "usd": "price_deregulated_ren_usd",
        },
        "contribution_cols": {
            "gel": "contribution_deregulated_ren_gel",
            "usd": "contribution_deregulated_ren_usd",
        },
        "mechanism_note": "seasonal hydro layer; summer is often below balancing price, winter must use observed price.",
    },
    {
        "component": "regulated_hpp",
        "share_col": "share_regulated_hpp",
        "label": "regulated HPP",
        "price_cols": {
            "gel": "price_regulated_hpp_gel",
            "usd": "price_regulated_hpp_usd",
        },
        "contribution_cols": {
            "gel": "contribution_regulated_hpp_gel",
            "usd": "contribution_regulated_hpp_usd",
        },
        "mechanism_note": "regulated hydro tariff layer; usually below balancing price when its share is material.",
    },
    {
        "component": "regulated_new_tpp",
        "share_col": "share_regulated_new_tpp",
        "label": "regulated new TPP",
        "price_cols": {
            "gel": "price_regulated_new_tpp_gel",
            "usd": "price_regulated_new_tpp_usd",
        },
        "contribution_cols": {
            "gel": "contribution_regulated_new_tpp_gel",
            "usd": "contribution_regulated_new_tpp_usd",
        },
        "mechanism_note": "regulated thermal tariff layer; gas-price and xrate linkage can matter.",
    },
    {
        "component": "regulated_old_tpp",
        "share_col": "share_regulated_old_tpp",
        "label": "regulated old TPP",
        "price_cols": {
            "gel": "price_regulated_old_tpp_gel",
            "usd": "price_regulated_old_tpp_usd",
        },
        "contribution_cols": {
            "gel": "contribution_regulated_old_tpp_gel",
            "usd": "contribution_regulated_old_tpp_usd",
        },
        "mechanism_note": "regulated thermal tariff layer; gas-price and xrate linkage can matter.",
    },
    {
        "component": "residual_ppa_import",
        "share_col": "share_ppa_import_total",
        "label": "residual PPA/CfD/import layer",
        "price_cols": {},
        "contribution_cols": {
            "gel": "residual_contribution_ppa_import_gel",
            "usd": "residual_contribution_ppa_import_usd",
        },
        "mechanism_note": "residual PPA/CfD/import layer; contribution is observed, but direct source prices are not exposed (confidential).",
    },
)


def _round_or_none(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return round(float(value), digits)


def _relative_price_position(price_value: float | None, balancing_value: float | None) -> str | None:
    if price_value is None or balancing_value is None:
        return None
    delta = float(price_value) - float(balancing_value)
    if abs(delta) <= 0.05:
        return "near_balancing"
    return "above_balancing" if delta > 0 else "below_balancing"


def _pressure_from_share_shift(relative_position: str | None, share_delta: float | None) -> str | None:
    if relative_position is None or share_delta is None:
        return None
    if abs(share_delta) < 0.0005:
        return "share_stable"
    if relative_position == "above_balancing":
        return "upward_pressure" if share_delta > 0 else "removed_upward_pressure"
    if relative_position == "below_balancing":
        return "downward_pressure" if share_delta > 0 else "removed_downward_pressure"
    return "neutral_pressure"


def _residual_pressure_from_contribution(contribution_delta: float | None) -> str | None:
    if contribution_delta is None:
        return None
    if abs(contribution_delta) < 0.05:
        return "contribution_stable"
    return "higher_residual_contribution" if contribution_delta > 0 else "lower_residual_contribution"


def _residual_includes(row: pd.DataFrame) -> str | None:
    """Return the sources that the residual of this month holds, if the table says."""
    if row.empty or "residual_includes" not in row.columns:
        return None
    value = row["residual_includes"].iloc[0]
    return str(value) if pd.notna(value) else None


def _build_component_pressure_summary(
    cur_row: pd.DataFrame,
    prev_row: pd.DataFrame,
    *,
    cur_gel: float | None,
    prev_gel: float | None,
    cur_usd: float | None,
    prev_usd: float | None,
    value_getter: Callable[[pd.DataFrame, list[str] | tuple[str, ...]], float | None],
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []

    for spec in _COMPONENT_PRESSURE_SPECS:
        share_col = spec["share_col"]
        share_cur = value_getter(cur_row, [share_col])
        share_prev = value_getter(prev_row, [share_col]) if not prev_row.empty else None
        share_delta = None
        if share_cur is not None or share_prev is not None:
            share_delta = (share_cur or 0.0) - (share_prev or 0.0)

        contrib_prev_gel = value_getter(prev_row, [spec["contribution_cols"].get("gel", "")]) if not prev_row.empty else None
        contrib_cur_gel = value_getter(cur_row, [spec["contribution_cols"].get("gel", "")])
        contrib_prev_usd = value_getter(prev_row, [spec["contribution_cols"].get("usd", "")]) if not prev_row.empty else None
        contrib_cur_usd = value_getter(cur_row, [spec["contribution_cols"].get("usd", "")])

        material_share = any(v is not None and abs(v) >= 0.0005 for v in (share_prev, share_cur))
        material_contribution = any(
            v is not None and abs(v) >= 0.05
            for v in (contrib_prev_gel, contrib_cur_gel, contrib_prev_usd, contrib_cur_usd)
        )
        if not (material_share or material_contribution):
            continue

        # The residual also holds any source without a price in that month. Two
        # months that hold different sources cannot be subtracted.
        label, mechanism_note, comparable = spec["label"], spec["mechanism_note"], True
        includes_prev = None
        if spec["component"] == "residual_ppa_import":
            includes_cur = _residual_includes(cur_row)
            includes_prev = _residual_includes(prev_row) if not prev_row.empty else None
            if includes_cur:
                label = f"residual {includes_cur} layer"
                mechanism_note = mechanism_note.replace(spec["label"], label)
                if label != spec["label"]:
                    mechanism_note += f" The share is that of {UNPRICED_SOURCES} only."
            if includes_cur and includes_prev and includes_prev != includes_cur:
                comparable = False
                mechanism_note += " The two months hold different sources, so their residuals are not comparable."

        record: dict[str, Any] = {
            "component": spec["component"],
            "label": label,
            "includes_prev": includes_prev if not comparable else None,
            "share_prev": _round_or_none(share_prev, 4),
            "share_cur": _round_or_none(share_cur, 4),
            "share_delta_pp": _round_or_none((share_delta * 100.0) if share_delta is not None else None, 2),
            "mechanism_note": mechanism_note,
        }

        for currency, balancing_prev, balancing_cur in (
            ("gel", prev_gel, cur_gel),
            ("usd", prev_usd, cur_usd),
        ):
            price_col = spec["price_cols"].get(currency)
            contribution_col = spec["contribution_cols"].get(currency)
            price_prev = value_getter(prev_row, [price_col]) if price_col and not prev_row.empty else None
            price_cur = value_getter(cur_row, [price_col]) if price_col else None
            contrib_prev = value_getter(prev_row, [contribution_col]) if contribution_col and not prev_row.empty else None
            contrib_cur = value_getter(cur_row, [contribution_col]) if contribution_col else None

            record[f"price_prev_{currency}"] = _round_or_none(price_prev, 2)
            record[f"price_cur_{currency}"] = _round_or_none(price_cur, 2)
            record[f"price_delta_{currency}"] = _round_or_none(
                (price_cur - price_prev) if price_cur is not None and price_prev is not None else None,
                2,
            )
            record[f"price_vs_balancing_prev_{currency}"] = _round_or_none(
                (price_prev - balancing_prev)
                if price_prev is not None and balancing_prev is not None
                else None,
                2,
            )
            record[f"price_vs_balancing_cur_{currency}"] = _round_or_none(
                (price_cur - balancing_cur)
                if price_cur is not None and balancing_cur is not None
                else None,
                2,
            )
            record[f"relative_price_prev_{currency}"] = _relative_price_position(price_prev, balancing_prev)
            record[f"relative_price_cur_{currency}"] = _relative_price_position(price_cur, balancing_cur)
            record[f"contribution_prev_{currency}"] = _round_or_none(contrib_prev, 2)
            record[f"contribution_cur_{currency}"] = _round_or_none(contrib_cur, 2)
            contribution_delta = (
                (contrib_cur - contrib_prev)
                if comparable and contrib_cur is not None and contrib_prev is not None
                else None
            )
            record[f"contribution_delta_{currency}"] = _round_or_none(contribution_delta, 2)
            observed_pressure = _pressure_from_share_shift(record[f"relative_price_cur_{currency}"], share_delta)
            if observed_pressure is None and spec["component"] == "residual_ppa_import":
                observed_pressure = _residual_pressure_from_contribution(contribution_delta)
            record[f"observed_pressure_{currency}"] = observed_pressure

        summary.append({k: v for k, v in record.items() if v is not None})

    return summary



def _is_balancing_price_query(query_text: str) -> bool:
    query_lower = query_text.lower()
    has_price = any(term in query_lower for term in ["price", "p_bal"])
    has_balancing_context = any(
        term in query_lower
        for term in [
            "balancing price",
            "balancing electricity price",
            "balancing electricity",
            "balancing market",
            " p_bal",
        ]
    ) or query_lower.startswith("p_bal")
    return has_price and has_balancing_context


def _metric_aliases(metric: str) -> list[str]:
    metric_name = str(metric or "").strip()
    if not metric_name:
        return []
    if metric_name in METRIC_VALUE_ALIASES:
        return METRIC_VALUE_ALIASES[metric_name]
    if metric_name in SEMANTIC_TO_COLUMNS:
        return SEMANTIC_TO_COLUMNS[metric_name]
    return [metric_name]


def _find_time_series_column(df: pd.DataFrame) -> Optional[str]:
    """Return the most likely time column from an analysis frame."""
    return next(
        (
            c for c in df.columns
            if any(k in c.lower() for k in ["date", "year", "month", "period"])
        ),
        None,
    )


def _normalize_query_target_metric(query: str, target_metric: Optional[str]) -> Optional[str]:
    """Correct common analyzer target drift for technical correlation questions."""
    query_lower = str(query or "").lower()
    target = str(target_metric or "").strip().lower() or None
    if any(token in query_lower for token in ("demand", "consumption")):
        return "demand"
    if any(token in query_lower for token in ("import dependency", "import dependence", "energy security", "self-sufficiency")):
        return "import_dependency"
    if "generation" in query_lower:
        return "generation"
    return target


def _normalize_correlation_request(
    query: str,
    metric: Optional[str],
    target_metric: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Correct common analyzer drift for two-series technical correlations."""

    query_lower = str(query or "").lower()
    normalized_metric = str(metric or "").strip().lower() or None
    normalized_target = _normalize_query_target_metric(query, target_metric)

    balancing_terms = (
        "balancing electricity price",
        "balancing price",
        "balancing electricity cost",
        "balancing cost",
        "p_bal",
    )
    has_balancing = any(term in query_lower for term in balancing_terms)

    comparison_metric = None
    if any(token in query_lower for token in ("demand", "consumption")):
        comparison_metric = "demand"
    elif any(
        token in query_lower
        for token in ("import dependency", "import dependence", "energy security", "self-sufficiency")
    ):
        comparison_metric = "import_dependency"
    elif "generation" in query_lower:
        comparison_metric = "generation"

    if has_balancing and comparison_metric:
        return comparison_metric, "balancing"

    return normalized_metric, normalized_target


_PRICE_TARGETS = frozenset({"p_bal_gel", "p_bal_usd"})
_PRICE_PART_PREFIXES = (
    "p_bal_",
    "balancing_price_",
    "contribution_",
    "total_known_contributions_",
    "residual_contribution_",
    "known_price_coverage_",
)
# Two summers. From fewer months a correlation is mostly chance.
_SEASON_MIN_OBSERVATIONS = 8


_SEASONS = ("summer", "winter")


def _is_season_of(name: str, results: dict[str, Any]) -> bool:
    """Whether ``name`` is the summer or winter of another target in ``results``."""
    target, _, season = name.rpartition("_")
    return season in _SEASONS and target in results


def _is_part_of_target(factor: str, target: str) -> bool:
    """Whether ``factor`` is the balancing price again, or a share of its sum.

    The residual is the price minus the known contributions, so it moves with the
    price by construction. A live answer presented that as a finding (2026-12-26).
    """
    return target in _PRICE_TARGETS and str(factor).startswith(_PRICE_PART_PREFIXES)


def _build_correlation_matrix_from_frame(
    df: pd.DataFrame, *, min_observations: int = 1
) -> dict[str, dict[str, float]]:
    """Compute pairwise correlations from the current analysis frame."""
    if df is None or df.empty:
        return {}

    working = df.copy()
    time_col = _find_time_series_column(working)
    if time_col and time_col in working.columns:
        working[time_col] = normalize_period_series(working[time_col])
        working = working.dropna(subset=[time_col]).sort_values(time_col)

    candidate_cols = [col for col in working.columns if col != time_col]
    numeric_df = working[candidate_cols].apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.dropna(axis=1, how="all")
    if len(numeric_df) < 3 or numeric_df.shape[1] < 2:
        return {}

    preferred_targets = [
        "p_bal_gel",
        "p_bal_usd",
        "total_demand",
        "total_domestic_generation",
        "local_generation",
        "import_dependency_ratio",
        "import_dependent_supply",
    ]
    targets = [col for col in preferred_targets if col in numeric_df.columns]
    if not targets:
        return {}

    corr_results: dict[str, dict[str, float]] = {}
    corr_matrix = numeric_df.corr(min_periods=min_observations, numeric_only=True)
    for target in targets:
        if target not in corr_matrix.columns:
            continue
        series = corr_matrix[target].drop(
            labels=[c for c in corr_matrix.columns if c == target or _is_part_of_target(c, target)]
        ).dropna()
        if not series.empty:
            corr_results[target] = series.sort_values(ascending=False).round(3).to_dict()
    return corr_results


def _scope_correlation_frame(ctx: QueryContext, df: pd.DataFrame) -> pd.DataFrame:
    """Limit fallback correlation evidence to the structured requested period."""
    if df is None or df.empty or "date" not in df.columns:
        return df
    start_date = ctx.tool_params.get("start_date")
    end_date = ctx.tool_params.get("end_date")
    if ctx.has_authoritative_question_analysis:
        period = ctx.question_analysis.sql_hints.period
        if period is not None:
            start_date = period.start_date or start_date
            end_date = period.end_date or end_date
    scoped = df.copy()
    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce")
    scoped = scoped.dropna(subset=["date"])
    if start_date:
        scoped = scoped[scoped["date"] >= pd.Timestamp(start_date)]
    if end_date:
        scoped = scoped[scoped["date"] <= pd.Timestamp(end_date)]
    return scoped.sort_values("date")


def _build_correlation_metadata(
    df: pd.DataFrame,
    results: dict[str, dict[str, float]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Expose pairwise N, exact period, and Fisher-interval uncertainty."""
    if df is None or df.empty:
        return {}
    time_col = _find_time_series_column(df)
    dates = (
        pd.to_datetime(df[time_col], errors="coerce")
        if time_col and time_col in df.columns else pd.Series(dtype="datetime64[ns]")
    )
    metadata: dict[str, dict[str, dict[str, Any]]] = {}
    for target, drivers in results.items():
        if target not in df.columns:
            continue
        target_meta: dict[str, dict[str, Any]] = {}
        for driver, coefficient in drivers.items():
            if driver not in df.columns:
                continue
            pair = pd.DataFrame({
                "target": pd.to_numeric(df[target], errors="coerce"),
                "driver": pd.to_numeric(df[driver], errors="coerce"),
                "date": dates,
            }).dropna(subset=["target", "driver"])
            n = len(pair)
            period_start = None
            period_end = None
            if "date" in pair and pair["date"].notna().any():
                period_start = pair["date"].min().date().isoformat()
                period_end = pair["date"].max().date().isoformat()
            confidence_interval = None
            if n > 3 and abs(float(coefficient)) < 1:
                z = np.arctanh(float(coefficient))
                margin = 1.96 / np.sqrt(n - 3)
                confidence_interval = [
                    round(float(np.tanh(z - margin)), 3),
                    round(float(np.tanh(z + margin)), 3),
                ]
            uncertainty = "high" if n < 12 else ("moderate" if n < 36 else "lower")
            target_meta[driver] = {
                "sample_size": n,
                "period_start": period_start,
                "period_end": period_end,
                "uncertainty": uncertainty,
                "confidence_interval_95": confidence_interval,
            }
        if target_meta:
            metadata[target] = target_meta
    return metadata


def _correlations_with_seasons(
    df: pd.DataFrame,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, Any]]]]:
    """Correlations over the whole period, and over its summers and winters.

    Prices and the generation mix both follow the season, so the whole period
    shows a relation between them where a single season may have none.
    """
    results = _build_correlation_matrix_from_frame(df)
    metadata = _build_correlation_metadata(df, results)
    time_col = _find_time_series_column(df) if results else None
    if not time_col:
        return results, metadata
    summer = pd.to_datetime(normalize_period_series(df[time_col]), errors="coerce").dt.month.isin(SUMMER_MONTHS)
    if summer.all() or not summer.any():
        return results, metadata
    for season, rows in zip(_SEASONS, (summer, ~summer)):
        part = df[rows]
        found = _build_correlation_matrix_from_frame(part, min_observations=_SEASON_MIN_OBSERVATIONS)
        facts = _build_correlation_metadata(part, found)
        results.update({f"{target}_{season}": factors for target, factors in found.items()})
        metadata.update({f"{target}_{season}": known for target, known in facts.items()})
    return results, metadata


def _correlation_facts(facts: dict[str, Any]) -> str:
    """The observations, period and uncertainty behind one correlation."""
    parts = []
    if facts.get("sample_size") is not None:
        parts.append(f"n={facts['sample_size']}")
    start, end = facts.get("period_start"), facts.get("period_end")
    if start and end:
        if start.endswith("-01") and end.endswith("-01"):
            start, end = start[:-3], end[:-3]
        parts.append(f"{start} to {end}")
    if facts.get("uncertainty"):
        parts.append(str(facts["uncertainty"]))
    return "; ".join(parts)


def _format_correlation_table(
    results: dict[str, dict[str, float]],
    metadata: dict[str, dict[str, dict[str, Any]]],
) -> str:
    """Write one line per factor, and what most factors share only once.

    As JSON, the field names and dates repeated for every factor took three
    quarters of the space, and the table was left out of a live answer (2026-12-26).
    """
    lines = [
        "Each value: correlation [95% confidence interval]; n = observations; "
        "first to last period; uncertainty; - = too few observations; "
        f"summer = months {min(SUMMER_MONTHS)} to {max(SUMMER_MONTHS)}"
    ]
    for target in (name for name in results if not _is_season_of(name, results)):
        columns = [("whole period", target)] + [
            (season, f"{target}_{season}") for season in _SEASONS if f"{target}_{season}" in results
        ]
        cells: dict[str, list[str]] = {factor: [] for _, name in columns for factor in results[name]}
        headings = []
        for label, name in columns:
            known = metadata.get(name, {})
            facts = {factor: _correlation_facts(known.get(factor, {})) for factor in results[name]}
            counted = Counter(filter(None, facts.values()))
            shared, times = counted.most_common(1)[0] if counted else ("", 0)
            if times < 2:
                shared = ""
            headings.append(f"{label} ({shared})" if shared else label)
            for factor, row in cells.items():
                correlation = results[name].get(factor)
                if correlation is None:
                    row.append("-")
                    continue
                cell = str(correlation)
                interval = known.get(factor, {}).get("confidence_interval_95")
                if interval:
                    cell += f" [{interval[0]}, {interval[1]}]"
                if facts[factor] != shared:
                    cell += f" ({facts[factor] or 'n unknown'})"
                row.append(cell)
        lines.append(f"Correlation with {target}: {' | '.join(headings)}")
        lines.extend(f"{factor}: {' | '.join(row)}" for factor, row in cells.items())
    return "\n".join(lines)


def _scenario_fallback_requests(
    query: str,
    canonical_query: str | None = None,
) -> list[dict[str, Any]]:
    """Extract a subject-aware scenario request or fail closed."""

    requests = extract_scenario_requests(query, canonical_query=canonical_query)
    if requests:
        request = requests[0]
        log.info(
            "Scenario fallback: grounded %s on %s (factor=%.2f)",
            request["metric_name"],
            request["metric"],
            request["scenario_factor"],
        )
    return requests


def _active_analysis_requests(ctx: QueryContext) -> list[dict[str, Any]]:
    # Prefer structured analyzer requests, then fall back to heuristic scenario extraction.
    if ctx.has_authoritative_question_analysis:
        requests = []
        for req in ctx.question_analysis.analysis_requirements.derived_metrics:
            payload = req.model_dump(mode="json")
            if payload.get("metric_name") == "correlation_to_target":
                payload["metric"], payload["target_metric"] = _normalize_correlation_request(
                    ctx.query,
                    payload.get("metric"),
                    payload.get("target_metric"),
                )
            requests.append(payload)
        if requests:
            return ground_scenario_requests(
                ctx.query,
                requests,
                canonical_query=ctx.question_analysis.canonical_query_en,
            )
        log.info(
            "QA derived_metrics empty, trying scenario fallback for: %.80s",
            ctx.query,
        )

    # When the LLM question-analyzer didn't produce scenario requests,
    # try heuristic extraction from the raw query text.
    scenario_reqs = _scenario_fallback_requests(
        ctx.query,
        (
            ctx.question_analysis.canonical_query_en
            if ctx.question_analysis is not None
            else (ctx.resolved_query or None)
        ),
    )
    if scenario_reqs:
        return scenario_reqs

    if ctx.question_analysis is not None:
        log.info(
            "Scenario fallback also empty, using defaults for: %.80s",
            ctx.query,
        )
    return [dict(item) for item in DERIVED_METRIC_DEFAULTS]


def _find_yoy_row(df: pd.DataFrame, time_col: str, ts: Optional[pd.Timestamp]) -> pd.DataFrame:
    if ts is None or pd.isna(ts):
        return pd.DataFrame()
    ts = pd.to_datetime(ts)
    yoy_match = df[df[time_col].dt.to_period("M") == (ts - pd.DateOffset(years=1)).to_period("M")]
    if not yoy_match.empty:
        return yoy_match.tail(1)
    return pd.DataFrame()


def _find_historical_month_rows(
    df: pd.DataFrame, time_col: str, ts: Optional[pd.Timestamp], lookback_years: int = 5
) -> pd.DataFrame:
    """Return rows for the same calendar month from up to ``lookback_years`` previous years."""
    if ts is None or pd.isna(ts):
        return pd.DataFrame()
    ts = pd.to_datetime(ts)
    rows: list[pd.DataFrame] = []
    for offset in range(1, lookback_years + 1):
        candidate_period = (ts - pd.DateOffset(years=offset)).to_period("M")
        match = df[df[time_col].dt.to_period("M") == candidate_period]
        if not match.empty:
            rows.append(match.tail(1))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _query_requests_seasonal_comparison(query: str) -> bool:
    normalized = re.sub(r"[_-]+", " ", str(query or "").casefold())
    return any(
        phrase in normalized
        for phrase in (
            "same calendar month",
            "same month",
            "seasonal",
            "seasonality",
            "year over year",
            "year on year",
            "yoy",
            "summer",
            "winter",
            "სეზონურ",
            "ზაფხულ",
            "ზამთარ",
            "სეზонн",
            "летн",
            "зимн",
        )
    )


def _semantic_focus_periods(
    df: pd.DataFrame,
    time_col: str,
    target_ts: Optional[pd.Timestamp],
    value_columns: list[str],
) -> list[pd.Timestamp]:
    """Choose trend landmarks: boundaries, extrema, and largest movement."""

    if target_ts is None or pd.isna(target_ts) or df.empty:
        return []
    working = df[df[time_col] <= pd.to_datetime(target_ts)].copy()
    working = working.dropna(subset=[time_col]).sort_values(time_col)
    value_col = next(
        (
            column
            for column in value_columns
            if column in working.columns
            and pd.to_numeric(working[column], errors="coerce").notna().any()
        ),
        None,
    )
    if value_col is None or working.empty:
        return []
    values = pd.to_numeric(working[value_col], errors="coerce")
    valid = working.loc[values.notna(), [time_col]].copy()
    valid["__value"] = values[values.notna()].astype(float).values
    if valid.empty:
        return []
    selected = {
        pd.to_datetime(valid.iloc[0][time_col]).normalize(),
        pd.to_datetime(valid.iloc[-1][time_col]).normalize(),
        pd.to_datetime(valid.loc[valid["__value"].idxmin(), time_col]).normalize(),
        pd.to_datetime(valid.loc[valid["__value"].idxmax(), time_col]).normalize(),
    }
    changes = valid["__value"].diff().abs()
    if changes.notna().any():
        change_index = changes.idxmax()
        position = valid.index.get_loc(change_index)
        selected.add(pd.to_datetime(valid.iloc[position][time_col]).normalize())
        if position > 0:
            selected.add(
                pd.to_datetime(valid.iloc[position - 1][time_col]).normalize()
            )
    return sorted(selected)


def _build_historical_month_context(
    historical_rows: pd.DataFrame,
    current_row: pd.DataFrame,
    time_col: str,
    _get_val,
) -> dict[str, Any]:
    """Build 5-year historical context for the same calendar month.

    Returns a dict with price_gel / price_usd stats (min, max, avg, trend)
    and a cross_currency comparison separating real price movement from
    exchange-rate effects.
    """
    if historical_rows.empty:
        return {}

    # Collect per-currency history so Stage 4 can compare the target month with its seasonal peers.
    result: dict[str, Any] = {
        "years_found": len(historical_rows),
        "periods": [str(historical_rows[time_col].iloc[i]) for i in range(len(historical_rows))],
    }

    for metric_key, label in [("p_bal_gel", "gel"), ("p_bal_usd", "usd")]:
        aliases = _metric_aliases(metric_key)
        values: list[float] = []
        periods: list[str] = []
        for i in range(len(historical_rows)):
            row_slice = historical_rows.iloc[[i]]
            val = None
            for alias in aliases:
                if alias in row_slice.columns:
                    v = row_slice[alias].iloc[0]
                    if v is not None and pd.notna(v):
                        try:
                            val = float(v)
                        except (ValueError, TypeError):
                            continue
                        break
            if val is not None:
                values.append(val)
                periods.append(str(row_slice[time_col].iloc[0]))

        if not values:
            continue

        cur_val = _get_val(current_row, aliases)
        stats: dict[str, Any] = {
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "avg": round(sum(values) / len(values), 2),
            "observations": len(values),
            "values_by_year": dict(zip(periods, [round(v, 2) for v in values])),
        }

        # Trend: linear slope over historical observations (oldest → newest)
        if len(values) >= 3:
            x = np.arange(len(values), dtype=float)
            slope = float(np.polyfit(x, values, deg=1)[0])
            stats["trend_slope_per_year"] = round(slope, 2)
            # Use relative threshold (2% of average) so the label works for
            # both GEL (~5-15) and USD (~2-5) price scales.
            threshold = stats["avg"] * 0.02 if stats["avg"] > 0 else 0.5
            stats["trend_direction"] = "rising" if slope > threshold else ("falling" if slope < -threshold else "stable")

        # Position the current observation inside the historical min/max envelope.
        if cur_val is not None:
            stats["current_value"] = round(cur_val, 2)
            range_size = stats["max"] - stats["min"]
            if range_size > 0:
                percentile = (cur_val - stats["min"]) / range_size * 100
                stats["current_percentile_in_range"] = round(percentile, 1)
            if cur_val > stats["max"]:
                stats["current_vs_history"] = "above_historical_max"
            elif cur_val < stats["min"]:
                stats["current_vs_history"] = "below_historical_min"
            else:
                stats["current_vs_history"] = "within_range"

        result[f"price_{label}"] = stats

    # Cross-currency comparison helps separate real price movement from exchange-rate effects.
    gel_stats = result.get("price_gel")
    usd_stats = result.get("price_usd")
    if (
        gel_stats and usd_stats
        and "current_value" in gel_stats
        and "current_value" in usd_stats
    ):
        gel_avg, usd_avg = gel_stats["avg"], usd_stats["avg"]
        gel_cur, usd_cur = gel_stats["current_value"], usd_stats["current_value"]
        if gel_avg > 0 and usd_avg > 0:
            gel_change_pct = (gel_cur - gel_avg) / gel_avg * 100
            usd_change_pct = (usd_cur - usd_avg) / usd_avg * 100
            result["cross_currency"] = {
                "gel_vs_5yr_avg_pct": round(gel_change_pct, 1),
                "usd_vs_5yr_avg_pct": round(usd_change_pct, 1),
                "currency_effect_pct": round(gel_change_pct - usd_change_pct, 1),
                "note": (
                    "If GEL change >> USD change, the difference is currency depreciation effect. "
                    "If both change similarly, the price movement is real (not currency-driven)."
                ),
            }

    return result


def _row_share_snapshot(row: Optional[pd.DataFrame]) -> dict[str, float]:
    """Read the share columns out of one period row.

    Single authority for "what were the shares in this period", so the current,
    previous, and year-ago snapshots cannot drift apart.
    """

    snapshot: dict[str, float] = {}
    if row is None or row.empty:
        return snapshot
    for col in [c for c in row.columns if c.startswith("share_")]:
        val = row[col].iloc[0]
        if pd.notna(val):
            try:
                snapshot[col] = float(val)
            except (ValueError, TypeError):
                pass
    return snapshot


def _build_requested_analysis_evidence(
    ctx: QueryContext,
    df: pd.DataFrame,
    time_col: str,
    current_ts: Optional[pd.Timestamp],
    current_row: pd.DataFrame,
    previous_ts: Optional[pd.Timestamp],
    previous_row: pd.DataFrame,
    cur_shares: dict[str, float],
    prev_shares: dict[str, float],
) -> pd.DataFrame:
    requests = _active_analysis_requests(ctx)
    if not requests:
        return pd.DataFrame()

    # Build one shared metric context so each registry function sees the same resolved periods and snapshots.
    yoy_row = _find_yoy_row(df, time_col, current_ts)
    yoy_ts = pd.to_datetime(yoy_row[time_col].iloc[0], errors="coerce") if not yoy_row.empty else None
    yoy_shares = _row_share_snapshot(yoy_row)
    # A share metric cannot be computed without these. Only the balancing
    # why-context path supplied them, so on job 40e55527 a plain composition
    # track requested share_delta_mom three times, received nothing, and was
    # declared PARTIAL over shares its own frame was carrying. A caller that
    # resolved them its own way still wins.
    if not cur_shares:
        cur_shares = _row_share_snapshot(current_row)
    if not prev_shares:
        prev_shares = _row_share_snapshot(previous_row)

    mctx = MetricContext(
        df=df,
        time_col=time_col,
        current_ts=current_ts,
        current_row=current_row,
        previous_ts=previous_ts,
        previous_row=previous_row,
        cur_shares=cur_shares,
        prev_shares=prev_shares,
        yoy_row=yoy_row,
        yoy_ts=yoy_ts,
        yoy_shares=yoy_shares,
        correlation_results=ctx.correlation_results,
        correlation_metadata=ctx.correlation_metadata,
    )

    # Dispatch each requested metric to the registry and keep only successful materializations.
    evidence_rows: list[dict[str, Any]] = []
    for request in requests:
        metric_name = str(request.get("metric_name", "")).strip()
        metric = str(request.get("metric", "")).strip()
        target_metric = str(request.get("target_metric", "")).strip() or None
        if not metric_name or not metric:
            continue

        record: dict[str, Any] = {
            "record_type": "derived",
            "derived_metric_name": metric_name,
            "metric": metric,
            "target_metric": target_metric,
            "period": str(current_ts) if current_ts is not None and not pd.isna(current_ts) else None,
            "comparison_period": None,
            "current_value": None,
            "previous_value": None,
            "absolute_change": None,
            "percent_change": None,
            "correlation_value": None,
            "trend_slope": None,
            "formula": "",
        }

        result = dispatch_metric(request, record, mctx)
        if result is not None:
            evidence_rows.append(result)

    return pd.DataFrame(evidence_rows)


def _find_chart_time_column(df: pd.DataFrame) -> Optional[str]:
    """Return the most likely time column for semantic chart overrides."""
    if df.empty:
        return None
    return next(
        (
            col
            for col in df.columns
            if any(
                hint in col.lower()
                for hint in ["date", "year", "month", "period", "თვე", "წელი", "თარიღი"]
            )
        ),
        None,
    )


# Semantic chart override helpers translate derived evidence into ready-to-render series.
def _format_chart_time_values(values: pd.Series) -> list[str]:
    """Format time values consistently with Stage 5 chart output."""
    if values.empty:
        return []

    raw_values = values.reset_index(drop=True)
    first_val = raw_values.iloc[0]
    dt_values: pd.Series
    try:
        if isinstance(first_val, (int, float)) or str(type(first_val).__name__) == "Decimal":
            first_num = float(first_val)
            if 1900 <= first_num <= 2100:
                dt_values = pd.to_datetime(raw_values.astype(int), format="%Y", errors="coerce")
            else:
                dt_values = pd.to_datetime(raw_values, errors="coerce")
        else:
            dt_values = pd.to_datetime(raw_values, errors="coerce")
    except Exception:
        return raw_values.astype(str).tolist()

    if dt_values.isna().all():
        return raw_values.astype(str).tolist()

    all_first_of_month = dt_values.dt.day.eq(1).all()
    all_january = all_first_of_month and dt_values.dt.month.eq(1).all()
    if all_january and len(dt_values) > 1:
        return dt_values.dt.strftime("%Y").tolist()
    if all_first_of_month:
        return dt_values.dt.strftime("%Y-%m").tolist()
    return dt_values.dt.strftime("%Y-%m-%d").tolist()


def _price_unit_for_metric(metric: str) -> str:
    return metric_value_unit(metric)


def _amount_unit_for_metric(metric: str) -> str:
    return metric_currency(metric) or metric_value_unit(metric)


def _metric_label(metric: str) -> str:
    from context import COLUMN_LABELS

    return COLUMN_LABELS.get(metric, metric.replace("_", " "))


def _scenario_chart_request(
    ctx: QueryContext,
) -> Optional[Tuple[ChartIntent, list[SemanticRole], dict[str, Any], dict[str, Any]]]:
    """Return the single supported scenario request/evidence pair for chart overrides."""
    qa = ctx.question_analysis
    scenario_rows = [
        row
        for row in (ctx.analysis_evidence or [])
        if row.get("record_type") == "scenario"
    ]
    if len(scenario_rows) != 1:
        return None
    scenario_row = scenario_rows[0]

    request = {
        "metric_name": scenario_row.get("derived_metric_name"),
        "metric": scenario_row.get("metric"),
        "scenario_factor": scenario_row.get("scenario_factor"),
        "scenario_energy_mwh": scenario_row.get("scenario_energy_mwh"),
        "scenario_capacity_mw": scenario_row.get("scenario_capacity_mw"),
        "scenario_aggregation": scenario_row.get("scenario_aggregation"),
        "scenario_scope": scenario_row.get("scenario_scope"),
    }

    chart_intent: Optional[ChartIntent] = None
    target_roles: list[SemanticRole] = []
    if qa is not None:
        vis = qa.visualization
        if vis.chart_intent is not None and len(vis.target_series) >= 2:
            chart_intent = vis.chart_intent
            target_roles = list(vis.target_series)

    if chart_intent is None:
        chart_intent, target_roles = _default_scenario_chart_hint(ctx, request, scenario_row)
        if chart_intent is None or len(target_roles) < 2:
            return None

    return chart_intent, target_roles, request, scenario_row


def _default_scenario_chart_hint(
    ctx: QueryContext,
    request: dict[str, Any],
    scenario_row: dict[str, Any],
) -> Tuple[Optional[ChartIntent], list[SemanticRole]]:
    """Infer a deterministic default chart hint for supported scenario queries."""
    metric_name = str(request.get("metric_name", "")).strip()
    query_lower = (ctx.query or "").lower()

    if metric_name in {"scenario_scale", "scenario_offset"}:
        return ChartIntent.TREND_COMPARE, [SemanticRole.OBSERVED, SemanticRole.DERIVED]

    if metric_name != "scenario_payoff":
        return None, []

    has_total_income_signals = any(signal in query_lower for signal in _SCENARIO_TOTAL_INCOME_QUERY_SIGNALS)
    has_component_signals = any(signal in query_lower for signal in _SCENARIO_COMPONENT_QUERY_SIGNALS)
    has_reference_signals = any(signal in query_lower for signal in _SCENARIO_REFERENCE_QUERY_SIGNALS)
    has_components = (
        scenario_row.get("market_component_aggregate") is not None
        and scenario_row.get("combined_total_aggregate") is not None
    )

    if has_components and has_total_income_signals and has_component_signals:
        return ChartIntent.DECOMPOSITION, [
            SemanticRole.COMPONENT_PRIMARY,
            SemanticRole.COMPONENT_SECONDARY,
        ]

    if has_reference_signals:
        return ChartIntent.TREND_COMPARE, [SemanticRole.OBSERVED, SemanticRole.REFERENCE]

    return ChartIntent.TREND_COMPARE, [SemanticRole.OBSERVED, SemanticRole.REFERENCE]


def _scenario_chart_base(
    ctx: QueryContext,
    metric: str,
    scope: str,
) -> Optional[Tuple[pd.Series, list[str], str, str]]:
    """Resolve the observed scenario series once for single or multi charts."""

    if ctx.df.empty:
        return None
    time_col = _find_chart_time_column(ctx.df)
    if not time_col or time_col not in ctx.df.columns:
        return None
    value_col = next(
        (alias for alias in _metric_aliases(metric) if alias in ctx.df.columns),
        None,
    )
    if value_col is None:
        return None
    raw = pd.to_numeric(ctx.df[value_col], errors="coerce")
    chart_df = ctx.df.loc[raw.notna()].copy()
    if chart_df.empty:
        return None
    sortable = pd.to_datetime(chart_df[time_col], errors="coerce")
    if sortable.notna().any():
        chart_df = (
            chart_df.assign(_scenario_time=sortable)
            .sort_values("_scenario_time")
            .drop(columns=["_scenario_time"])
        )
    if scope == "latest":
        chart_df = chart_df.tail(1)
    base_series = (
        pd.to_numeric(chart_df[value_col], errors="coerce")
        .astype(float)
        .reset_index(drop=True)
    )
    time_values = _format_chart_time_values(chart_df[time_col])
    if not time_values or len(time_values) != len(base_series):
        return None
    return base_series, time_values, value_col, time_col


def _resolve_multi_scenario_chart_roles(ctx: QueryContext) -> Optional[Dict[str, Any]]:
    """Build one observed series plus every compatible sensitivity scenario."""

    rows = [
        row
        for row in (ctx.analysis_evidence or [])
        if row.get("record_type") == "scenario"
    ]
    if len(rows) <= 1:
        return None
    metric_names = {str(row.get("derived_metric_name") or "") for row in rows}
    metrics = {str(row.get("metric") or "") for row in rows}
    scopes = {str(row.get("scenario_scope") or "latest") for row in rows}
    if (
        len(metric_names) != 1
        or len(metrics) != 1
        or len(scopes) != 1
        or not metric_names.issubset({
            "scenario_scale",
            "scenario_offset",
            "scenario_payoff",
        })
    ):
        return None

    metric_name = next(iter(metric_names))
    metric = next(iter(metrics))
    scope = next(iter(scopes))
    base = _scenario_chart_base(ctx, metric, scope)
    if base is None:
        return None
    base_series, time_values, value_col, time_col = base
    unit = _price_unit_for_metric(value_col)
    base_label = _metric_label(value_col)
    resolved_series: list[dict[str, Any]] = [{
        "role": SemanticRole.OBSERVED.value,
        "label": base_label,
        "values": base_series.round(6).tolist(),
        "unit": unit,
    }]

    seen_labels = {base_label}
    for row in rows:
        factor = float(row.get("scenario_factor") or 0.0)
        if metric_name == "scenario_scale":
            values = (base_series * factor).round(6).tolist()
            label = f"Scaled {base_label} (×{factor:g})"
            role = SemanticRole.DERIVED.value
        elif metric_name == "scenario_offset":
            values = (base_series + factor).round(6).tolist()
            label = f"Adjusted {base_label} ({factor:+g})"
            role = SemanticRole.DERIVED.value
        else:
            values = [round(factor, 6)] * len(base_series)
            label = f"Strike Price ({factor:g})"
            role = SemanticRole.REFERENCE.value
        if label in seen_labels:
            continue
        seen_labels.add(label)
        resolved_series.append({
            "role": role,
            "label": label,
            "values": values,
            "unit": unit,
        })

    if len(resolved_series) <= 2:
        return None
    return {
        "intent": ChartIntent.TREND_COMPARE.value,
        "time_field": "date",
        "x_axis_title": time_col,
        "time_values": time_values,
        "series": resolved_series,
        "unit": unit,
    }


def _resolve_chart_roles(ctx: QueryContext) -> Optional[Dict[str, Any]]:
    """Resolve semantic chart roles into chart-ready deterministic series."""
    multi = _resolve_multi_scenario_chart_roles(ctx)
    if multi is not None:
        return multi

    resolved_request = _scenario_chart_request(ctx)
    if resolved_request is None or ctx.df.empty:
        return None

    chart_intent, target_roles, request, evidence_row = resolved_request
    metric = str(request.get("metric", "")).strip()
    scope = str(
        request.get("scenario_scope")
        or evidence_row.get("scenario_scope")
        or "latest"
    )
    base = _scenario_chart_base(ctx, metric, scope)
    if base is None:
        return None
    base_series, time_values, value_col, time_col = base

    metric_name = str(request.get("metric_name", "")).strip()
    factor = float(request.get("scenario_factor") or evidence_row.get("scenario_factor") or 0.0)
    energy_raw = (
        request.get("scenario_energy_mwh")
        if request.get("scenario_energy_mwh") is not None
        else evidence_row.get("scenario_energy_mwh")
    )
    energy_mwh = float(energy_raw) if energy_raw is not None else None
    base_label = _metric_label(value_col)

    if chart_intent == ChartIntent.TREND_COMPARE:
        resolved_series: list[dict[str, Any]] = []
        units: list[str] = []

        for role in target_roles:
            if role == SemanticRole.OBSERVED:
                resolved_series.append(
                    {
                        "role": role.value,
                        "label": base_label,
                        "values": base_series.round(6).tolist(),
                        "unit": _price_unit_for_metric(value_col),
                    }
                )
                units.append(_price_unit_for_metric(value_col))
            elif role == SemanticRole.REFERENCE:
                if metric_name != "scenario_payoff":
                    return None
                resolved_series.append(
                    {
                        "role": role.value,
                        "label": "Strike Price",
                        "values": [round(factor, 6)] * len(base_series),
                        "unit": _price_unit_for_metric(value_col),
                    }
                )
                units.append(_price_unit_for_metric(value_col))
            elif role == SemanticRole.DERIVED:
                if metric_name == "scenario_scale":
                    values = (base_series * factor).round(6).tolist()
                    label = f"Scaled {base_label}"
                    unit = _price_unit_for_metric(value_col)
                elif metric_name == "scenario_offset":
                    values = (base_series + factor).round(6).tolist()
                    label = f"Adjusted {base_label}"
                    unit = _price_unit_for_metric(value_col)
                elif metric_name == "scenario_payoff":
                    payoff_series = factor - base_series
                    if energy_mwh is not None:
                        payoff_series = payoff_series * energy_mwh
                    values = payoff_series.round(6).tolist()
                    label = (
                        "CfD Financial Compensation"
                        if energy_mwh is not None
                        else "CfD Payoff Rate"
                    )
                    unit = (
                        _amount_unit_for_metric(value_col)
                        if energy_mwh is not None
                        else _price_unit_for_metric(value_col)
                    )
                else:
                    return None
                resolved_series.append(
                    {
                        "role": role.value,
                        "label": label,
                        "values": values,
                        "unit": unit,
                    }
                )
                units.append(unit)
            else:
                return None

        if not resolved_series or len(set(units)) != 1:
            return None

        return {
            "intent": chart_intent.value,
            "time_field": "date",
            "x_axis_title": time_col,
            "time_values": time_values,
            "series": resolved_series,
            "unit": units[0],
        }

    if chart_intent == ChartIntent.DECOMPOSITION:
        if metric_name != "scenario_payoff" or energy_mwh is None:
            return None

        component_map = {
            SemanticRole.COMPONENT_PRIMARY: {
                "label": "Balancing Market Sales Income",
                "values": (base_series * energy_mwh).round(6).tolist(),
            },
            SemanticRole.COMPONENT_SECONDARY: {
                "label": "CfD Financial Compensation",
                "values": ((factor - base_series) * energy_mwh).round(6).tolist(),
            },
        }

        resolved_series = []
        for role in target_roles:
            component = component_map.get(role)
            if component is None:
                return None
            resolved_series.append(
                {
                    "role": role.value,
                    "label": component["label"],
                    "values": component["values"],
                    "unit": _amount_unit_for_metric(value_col),
                }
            )

        return {
            "intent": chart_intent.value,
            "time_field": "date",
            "x_axis_title": "date",
            "time_values": time_values,
            "series": resolved_series,
            "unit": _amount_unit_for_metric(value_col),
        }

    return None


def _build_chart_override(ctx: QueryContext, resolved_roles: Dict[str, Any]) -> Optional[Tuple[list[dict[str, Any]], str, dict[str, Any]]]:
    """Build chart override payloads from resolved semantic roles."""
    time_field = resolved_roles["time_field"]
    time_values = resolved_roles["time_values"]
    series = resolved_roles["series"]
    labels = [item["label"] for item in series]

    if resolved_roles["intent"] == ChartIntent.TREND_COMPARE.value:
        chart_rows: list[dict[str, Any]] = []
        for idx, time_value in enumerate(time_values):
            row: dict[str, Any] = {time_field: time_value}
            for item in series:
                row[item["label"]] = item["values"][idx]
            chart_rows.append(row)

        title = " vs ".join(labels) if len(labels) <= 2 else f"Trend Comparison: {' vs '.join(labels)}"
        meta = {
            "xAxisTitle": resolved_roles["x_axis_title"],
            "yAxisTitle": resolved_roles["unit"],
            "title": title,
            "axisMode": "single",
            "labels": labels,
        }
        return chart_rows, "line", meta

    if resolved_roles["intent"] == ChartIntent.DECOMPOSITION.value:
        chart_rows = []
        for idx, time_value in enumerate(time_values):
            for item in series:
                chart_rows.append(
                    {
                        "date": time_value,
                        "category": item["label"],
                        "value": item["values"][idx],
                    }
                )

        meta = {
            "xAxisTitle": resolved_roles["x_axis_title"],
            "yAxisTitle": resolved_roles["unit"],
            "title": "Derived Component Breakdown",
            "axisMode": "single",
            "labels": labels,
        }
        return chart_rows, "stackedbar", meta

    return None


def _materialize_chart_override(ctx: QueryContext) -> None:
    """Build a deterministic chart override when semantic chart hints are fully satisfiable."""
    ctx.chart_override_data = None
    ctx.chart_override_type = None
    ctx.chart_override_meta = None

    resolved_roles = _resolve_chart_roles(ctx)
    if resolved_roles is None:
        return

    override = _build_chart_override(ctx, resolved_roles)
    if override is None:
        return

    chart_data, chart_type, chart_meta = override
    ctx.chart_override_data = chart_data
    ctx.chart_override_type = chart_type
    ctx.chart_override_meta = chart_meta
    log.info(
        "📊 Derived chart override prepared (intent=%s, type=%s, rows=%d)",
        resolved_roles["intent"],
        chart_type,
        len(chart_data),
    )


def _build_why_provenance_snapshot(
    current_ts: Optional[pd.Timestamp],
    previous_ts: Optional[pd.Timestamp],
    *,
    cur_gel: Optional[float],
    prev_gel: Optional[float],
    cur_usd: Optional[float],
    prev_usd: Optional[float],
    cur_xrate: Optional[float],
    prev_xrate: Optional[float],
    cur_shares: dict[str, float],
    prev_shares: dict[str, float],
) -> pd.DataFrame:
    share_cols = sorted(set(cur_shares) | set(prev_shares))
    cols = ["date", "p_bal_gel", "p_bal_usd", "xrate"] + share_cols
    records: List[Dict[str, Any]] = []

    def _build_record(
        ts: Optional[pd.Timestamp],
        gel: Optional[float],
        usd: Optional[float],
        xrate: Optional[float],
        shares: dict[str, float],
    ) -> None:
        if ts is None or pd.isna(ts):
            return
        record: Dict[str, Any] = {
            "date": pd.to_datetime(ts),
            "p_bal_gel": gel,
            "p_bal_usd": usd,
            "xrate": xrate,
        }
        for key in share_cols:
            record[key] = shares.get(key)
        records.append(record)

    _build_record(previous_ts, prev_gel, prev_usd, prev_xrate, prev_shares)
    _build_record(current_ts, cur_gel, cur_usd, cur_xrate, cur_shares)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)[cols]


def _parse_period_hint(period_hint: str, user_query: str) -> Optional[pd.Period]:
    """Derive a pandas Period (monthly or yearly) from the LLM plan or the raw query."""
    if not period_hint:
        return None
    period_hint = str(period_hint).strip()

    # Try YYYY-MM format
    m = re.match(r"^(\d{4})-(\d{1,2})$", period_hint)
    if m:
        try:
            return pd.Period(f"{m.group(1)}-{m.group(2)}", freq="M")
        except Exception:
            pass

    # Try YYYY format
    m = re.match(r"^(\d{4})$", period_hint)
    if m:
        try:
            return pd.Period(m.group(1), freq="Y")
        except Exception:
            pass

    # Try month name + year from query
    for month_name, month_num in MONTH_NAME_TO_NUMBER.items():
        if month_name in user_query.lower():
            years = re.findall(r"(20\d{2})", user_query)
            if years:
                try:
                    return pd.Period(f"{years[0]}-{month_num:02d}", freq="M")
                except Exception:
                    pass
    return None


# Share-target resolution helpers map user phrasing onto the share_* columns already in evidence.
def _select_share_column(share_cols: list[str], target_text: str) -> Optional[str]:
    """Choose the most relevant share column based on the user's target description."""
    target_lower = target_text.lower()

    # Direct entity matches
    priority_map = {
        "cfd_scheme": "share_cfd_scheme",
        "cfd": "share_cfd_scheme",
        "import": "share_import",
        "renewable_ppa": "share_renewable_ppa",
        "thermal_ppa": "share_thermal_ppa",
        "deregulated_ren": "share_deregulated_ren",
        "regulated_hpp": "share_regulated_hpp",
        "all_ppa": "share_all_ppa",
        "ppa": "share_all_ppa",
        "all_renewables": "share_all_renewables",
        "renewable": "share_all_renewables",
        "total_hpp": "share_total_hpp",
        "hydro": "share_total_hpp",
    }

    for keyword, col_name in priority_map.items():
        if keyword in target_lower and col_name in share_cols:
            return col_name

    return share_cols[0] if share_cols else None


def _share_label_from_column(col_name: str) -> str:
    meta = BALANCING_SHARE_METADATA.get(col_name, {})
    return meta.get("label", col_name.replace("share_", "").replace("_", " "))


_GROUP_SHARE_ALIAS_SIGNALS = (
    "regulated thermal",
    "regulated thermals",
    "all regulated thermal",
    "all regulated thermals",
    "regulated tpp",
    "regulated tpps",
    "remaining electricity",
    "remaining energy",
    "residual ppa/cfd/import",
    "ppa cfd import residual",
)


_EXPLICIT_SHARE_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:,|\band\b|\+)\s*")


def _share_fraction_to_pct(value: Any) -> float:
    numeric = float(value)
    return numeric * 100 if numeric <= 1 else numeric


def _extract_share_component_clause(target_lower: str) -> str:
    patterns = (
        r"share\s+(?:of|or)\s+(?P<clause>.+?)\s+in\s+balancing(?:\s+electricity)?",
        r"share\s+(?:of|or)\s+(?P<clause>.+?)(?:\s+(?:more than|above|over|greater than|at least|below|under|less than|exceed(?:ed|s|ing)?)\b|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, target_lower)
        if match:
            clause = str(match.group("clause") or "").strip()
            if clause:
                return clause
    return target_lower


def _extract_explicit_share_segments(target_lower: str) -> list[str]:
    clause = _extract_share_component_clause(target_lower)
    segments = [
        re.sub(r"^[\s:;.-]+|[\s:;?.-]+$", "", segment).strip()
        for segment in _EXPLICIT_SHARE_SEGMENT_SPLIT_RE.split(clause)
    ]
    return [segment for segment in segments if segment]


def _extract_combined_share_components(
    target_text: str,
    share_cols: list[str],
) -> tuple[list[str], bool]:
    """Resolve explicit multi-component share requests into component columns."""
    target_lower = str(target_text or "").lower()
    if not target_lower:
        return [], False
    clause = _extract_share_component_clause(target_lower)

    # Only treat this as an aggregate when the query explicitly asks for a total/
    # combined/summed share or enumerates multiple components via commas/and.
    explicit_combine = any(
        token in clause
        for token in ("total share", "combined share", "sum of", ",", " and ")
    )
    if not explicit_combine and not any(signal in clause for signal in _GROUP_SHARE_ALIAS_SIGNALS):
        return [], False

    # Evidence frames expose share_* columns in lowercase snake_case
    # (for example ``share_cfd_scheme``), while routing uses canonical
    # balancing entity IDs such as ``CfD_scheme``. Normalize both sides so
    # deterministic combined-share answers don't miss live columns due to case.
    entity_to_col = {col.removeprefix("share_").lower(): col for col in share_cols}
    components: list[str] = []

    if explicit_combine:
        unresolved_segment = False
        for segment in _extract_explicit_share_segments(clause):
            segment_entities = extract_balancing_entities(segment)
            if not segment_entities:
                unresolved_segment = True
                break
            segment_component_count = 0
            for entity in segment_entities:
                col_name = entity_to_col.get(str(entity).lower())
                if not col_name:
                    continue
                segment_component_count += 1
                if col_name not in components:
                    components.append(col_name)
            if segment_component_count == 0:
                unresolved_segment = True
                break
        requested_combination = True
        if unresolved_segment or len(components) <= 1:
            return [], True
        return components, requested_combination

    extracted_entities = extract_balancing_entities(clause)
    for entity in extracted_entities:
        col_name = entity_to_col.get(str(entity).lower())
        if col_name and col_name not in components:
            components.append(col_name)

    requested_combination = len(components) > 1
    if requested_combination and len(components) <= 1:
        return [], True
    return components, requested_combination


def _build_combined_share_label(target_text: str, components: list[str]) -> str:
    labels = [_share_label_from_column(col_name) for col_name in components]
    return " + ".join(labels)


def _resolve_share_target(
    df: pd.DataFrame,
    share_cols: list[str],
    target_text: str,
) -> tuple[pd.DataFrame, Optional[str], Optional[str], list[str]]:
    """Return dataframe + selected share target, supporting explicit combinations."""
    combined_components, requested_combination = _extract_combined_share_components(target_text, share_cols)
    if combined_components:
        working = df.copy()
        synthetic_col = "share_combined_target"
        running = pd.Series(0.0, index=working.index, dtype="float64")
        for col_name in combined_components:
            running = running.add(pd.to_numeric(working[col_name], errors="coerce").fillna(0.0), fill_value=0.0)
        working[synthetic_col] = running
        return working, synthetic_col, _build_combined_share_label(target_text, combined_components), combined_components
    if requested_combination:
        return df, None, None, []

    selected_col = _select_share_column(share_cols, target_text)
    if not selected_col:
        return df, None, None, []
    return df, selected_col, _share_label_from_column(selected_col), [selected_col]


def _build_share_summary_grounding_hint(
    matched: pd.DataFrame,
    *,
    date_col: str,
    selected_col: str,
    label: str,
    threshold_pct: Optional[float] = None,
    component_cols: Optional[list[str]] = None,
    gel_col: Optional[str] = None,
    usd_col: Optional[str] = None,
) -> str:
    """Emit deterministic numeric evidence so provenance can ground computed share answers."""
    component_cols = component_cols or []
    lines = ["DETERMINISTIC SHARE SUMMARY EVIDENCE:"]
    if threshold_pct is not None:
        lines.append(f"requested_threshold_pct={threshold_pct:.1f}")
    if len(component_cols) > 1:
        lines.append(f"combined_components={','.join(component_cols)}")

    evidence_rows = matched.copy()
    evidence_rows[date_col] = pd.to_datetime(evidence_rows[date_col], errors="coerce")
    evidence_rows[selected_col] = pd.to_numeric(evidence_rows[selected_col], errors="coerce")
    evidence_rows = evidence_rows.dropna(subset=[date_col, selected_col]).sort_values(date_col)

    for _, row in evidence_rows.iterrows():
        share_value = float(row[selected_col])
        share_pct = _share_fraction_to_pct(share_value)
        period_str = pd.to_datetime(row[date_col]).strftime("%B %Y")
        line = f"{period_str}: {label}={share_pct:.1f}%"
        if len(component_cols) > 1:
            component_bits = []
            for component_col in component_cols:
                component_val = pd.to_numeric(pd.Series([row.get(component_col)]), errors="coerce").iloc[0]
                if pd.notna(component_val):
                    component_pct = _share_fraction_to_pct(component_val)
                    component_bits.append(f"{_share_label_from_column(component_col)}={component_pct:.1f}%")
            if component_bits:
                line += f"; components: {', '.join(component_bits)}"
        if gel_col and pd.notna(row.get(gel_col)):
            line += f"; balancing_price_gel={float(row[gel_col]):.1f}"
        if usd_col and pd.notna(row.get(usd_col)):
            line += f"; balancing_price_usd={float(row[usd_col]):.1f}"
        lines.append(line)

    return "\n".join(lines)


_SHARE_THRESHOLD_RULES: list[tuple[str, str, str]] = [
    (r"(more than|above|over|exceed(?:ed|s|ing)?|greater than)\s+(\d+(?:\.\d+)?)\s*%?", "gt", "exceeded"),
    (r"(at least|not less than|minimum of)\s+(\d+(?:\.\d+)?)\s*%?", "ge", "was at least"),
    (r"(less than|below|under|fewer than)\s+(\d+(?:\.\d+)?)\s*%?", "lt", "was below"),
    (r"(at most|no more than|maximum of)\s+(\d+(?:\.\d+)?)\s*%?", "le", "was at most"),
]


def _extract_share_threshold(user_query: str) -> Optional[tuple[str, float, str]]:
    """Parse threshold operators like '> 99%' from a share query."""
    query_lower = str(user_query or "").lower()
    if "share" not in query_lower:
        return None

    for pattern, operator, phrase in _SHARE_THRESHOLD_RULES:
        match = re.search(pattern, query_lower)
        if not match:
            continue
        try:
            raw_value = float(match.group(2))
        except (TypeError, ValueError):
            continue
        threshold = normalize_share_threshold(raw_value, match.group(0))
        return operator, threshold, phrase
    return None


def _share_query_requests_prices(user_query: str) -> bool:
    query_lower = str(user_query or "").lower()
    return any(token in query_lower for token in ("price", "gel", "usd"))


def _find_share_answer_price_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    gel_col = next((c for c in ["balancing_price_gel", "p_bal_gel"] if c in df.columns), None)
    usd_col = next((c for c in ["balancing_price_usd", "p_bal_usd"] if c in df.columns), None)
    return gel_col, usd_col


def _build_share_summary_artifact(
    df: pd.DataFrame,
    plan: Dict[str, Any],
    user_query: str,
) -> tuple[Optional[str], str]:
    """Produce deterministic share summary text plus grounding support text."""
    if df is None or df.empty:
        return None, ""

    share_cols = [c for c in df.columns if c.startswith("share_")]
    if not share_cols:
        return None, ""

    target_text = str(plan.get("target", "")) + " " + user_query
    period_hint = str(plan.get("period", ""))
    period = _parse_period_hint(period_hint, user_query)

    working_df, selected_col, label, component_cols = _resolve_share_target(df, share_cols, target_text)
    if not selected_col or not label:
        return None, ""

    date_cols = [c for c in working_df.columns if any(k in c.lower() for k in ["date", "time_month"])]
    threshold_rule = _extract_share_threshold(user_query)

    if threshold_rule and date_cols:
        date_col = date_cols[0]
        working = working_df.copy()
        working[date_col] = pd.to_datetime(working[date_col], errors="coerce")
        working[selected_col] = pd.to_numeric(working[selected_col], errors="coerce")
        working = working.dropna(subset=[date_col, selected_col]).sort_values(date_col)
        if working.empty:
            return None, ""

        operator, threshold, phrase = threshold_rule
        if operator == "gt":
            matched = working[working[selected_col] > threshold]
        elif operator == "ge":
            matched = working[working[selected_col] >= threshold]
        elif operator == "lt":
            matched = working[working[selected_col] < threshold]
        else:
            matched = working[working[selected_col] <= threshold]

        threshold_pct = threshold * 100 if threshold <= 1 else threshold
        gel_col, usd_col = _find_share_answer_price_columns(matched)
        grounding_hint = _build_share_summary_grounding_hint(
            matched if not matched.empty else working.head(0),
            date_col=date_col,
            selected_col=selected_col,
            label=label,
            threshold_pct=threshold_pct,
            component_cols=component_cols,
            gel_col=gel_col,
            usd_col=usd_col,
        )
        if matched.empty:
            return (
                f"No months were found where **{label.title()}** {phrase} "
                f"**{threshold_pct:.1f}%** of balancing electricity in the available data."
            ), grounding_hint

        include_prices = _share_query_requests_prices(user_query)
        summary_parts = [
            f"Months where **{label.title()}** {phrase} **{threshold_pct:.1f}%** of balancing electricity:"
        ]
        for _, row in matched.iterrows():
            share_value = float(row[selected_col])
            share_pct = _share_fraction_to_pct(share_value)
            period_str = pd.to_datetime(row[date_col]).strftime("%B %Y")
            line = f"- {period_str}: {share_pct:.1f}%"
            if include_prices:
                price_bits = []
                if gel_col and pd.notna(row.get(gel_col)):
                    price_bits.append(f"{float(row[gel_col]):.1f} GEL/MWh")
                if usd_col and pd.notna(row.get(usd_col)):
                    price_bits.append(f"{float(row[usd_col]):.1f} USD/MWh")
                if price_bits:
                    line += f"; balancing price {', '.join(price_bits)}"
            summary_parts.append(line)
            if include_prices and not (gel_col or usd_col):
                summary_parts.append("- Balancing price columns were not available in the retrieved evidence for these months.")
        return "\n".join(summary_parts), grounding_hint

    # Find the row matching the period
    if date_cols:
        date_col = date_cols[0]
        df = working_df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)

        if period:
            if period.freq and str(period.freq) == "M":
                mask = (df[date_col].dt.year == period.year) & (df[date_col].dt.month == period.month)
                filtered = df[mask]
            else:
                mask = df[date_col].dt.year == period.year
                filtered = df[mask]
        else:
            filtered = df.tail(1)
    else:
        filtered = df.tail(1)

    if filtered.empty:
        filtered = df.tail(1)

    row = filtered.iloc[-1]
    value = row.get(selected_col)
    if value is None or pd.isna(value):
        return None, ""

    value_pct = _share_fraction_to_pct(value)

    # Format period
    if date_cols and date_cols[0] in filtered.columns:
        ts = pd.to_datetime(filtered.iloc[-1][date_cols[0]])
        period_str = ts.strftime("%B %Y")
    elif period:
        period_str = str(period)
    else:
        period_str = "latest available period"

    summary_parts = [f"**{label.title()}** accounted for **{value_pct:.1f}%** of balancing electricity in {period_str}."]

    # Add breakdown for aggregate columns
    if selected_col == "share_all_ppa":
        renewable = row.get("share_renewable_ppa")
        thermal = row.get("share_thermal_ppa")
        if renewable is not None and pd.notna(renewable) and thermal is not None and pd.notna(thermal):
            r_pct = _share_fraction_to_pct(renewable)
            t_pct = _share_fraction_to_pct(thermal)
            summary_parts.append(f"  - Renewable PPA: {r_pct:.1f}%")
            summary_parts.append(f"  - Thermal PPA: {t_pct:.1f}%")

    grounding_hint = _build_share_summary_grounding_hint(
        filtered.tail(1),
        date_col=date_cols[0] if date_cols else "date",
        selected_col=selected_col,
        label=label,
        component_cols=component_cols,
    ) if date_cols else ""
    return "\n".join(summary_parts), grounding_hint


def generate_share_summary(df: pd.DataFrame, plan: Dict[str, Any], user_query: str) -> Optional[str]:
    """Produce a deterministic textual answer for share queries to avoid LLM hallucinations."""
    summary, _grounding_hint = _build_share_summary_artifact(df, plan, user_query)
    return summary


# ---------------------------------------------------------------------------
# Forecast helpers (moved from ask_post inner functions)
# ---------------------------------------------------------------------------

def _extract_forecast_horizon(query: str, structured_horizon_years: int | None = None) -> int:
    """Extract forecast duration (in years) from user query."""
    return extract_forecast_horizon_years(
        query,
        structured_horizon_years=structured_horizon_years,
    )


def _cap_trendline_horizon_to_history_depth(
    extend_to: Optional[str],
    df: Optional[pd.DataFrame],
    cols: list,
) -> Optional[str]:
    """Cap a requested trendline horizon at half the available history depth.

    Phase D (2026-05-22) — production trace c507e4d7 had 12 monthly rows
    of source data but ``trendline_extend_to`` was ``2036-12-01`` (~11
    years out). Extrapolating linear regression across 11 future years
    from 1 year of data is mathematically meaningless; the surviving
    winter trendline (R²=0.568 on 4 points) projected to
    "12.49 GEL/MWh" — winter forecast 10× lower than current price.

    The ``forecast-caveats.md`` rule "Long-term (5+ years) → focus on
    structural drivers rather than linear extrapolation" lives in the
    LLM-facing skill guidance (Phase C routes FORECAST through the
    LLM). This helper adds a code-level guardrail: cap the trendline
    projection at half the available history.

      - 8 years of data → max projection 4 years out
      - 5 years of data → max projection 2 years out
      - 1 year of data  → max projection 1 year out (floor)

    The LLM can still *discuss* longer horizons via structural drivers
    in the narrative — but the extrapolated NUMBERS that ship to the
    user via ``stats_hint`` stay within statistical plausibility.

    Returns the (possibly-capped) extend_to date as an ISO string, or
    the input unchanged if no cap applies (missing data, parse error,
    horizon already within bounds).
    """
    if not extend_to or df is None or df.empty:
        return extend_to
    time_col = next(
        (c for c in (cols or []) if any(k in c.lower() for k in ("date", "year", "month", "period"))),
        None,
    )
    if not time_col or time_col not in df.columns:
        return extend_to
    date_series = pd.to_datetime(df[time_col], errors="coerce").dropna()
    if date_series.empty:
        return extend_to
    hist_min = date_series.min()
    hist_max = date_series.max()
    history_years = max(1, int((hist_max - hist_min).days / 365.25))
    max_horizon_years = max(1, history_years // 2)
    max_extend = hist_max + pd.DateOffset(years=max_horizon_years)
    extend_dt = pd.to_datetime(extend_to, errors="coerce")
    if pd.isna(extend_dt) or extend_dt <= max_extend:
        return extend_to
    return max_extend.strftime("%Y-%m-%d")


def _month_from_text(s: str) -> Optional[int]:
    months = {
        # English
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        # Georgian (prefix-matched)
        "იანვ": 1, "თებ": 2, "მარტ": 3, "აპრ": 4, "მაის": 5, "ივნ": 6,
        "ივლ": 7, "აგვ": 8, "სექტ": 9, "ოქტ": 10, "ნოემ": 11, "დეკ": 12,
        # Russian (prefix-matched)
        "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6,
        "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
    }
    s_lower = s.lower()
    for k, v in months.items():
        if k in s_lower:
            return v
    return None


def _choose_target_for_forecast(df_in: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Return (time_col, value_col) for forecasting.

    Single-column legacy entry point retained for tests and callers that only
    need one forecast target.  For balancing-price queries where both GEL and
    USD are present, prefer :func:`_gather_forecast_value_cols` so the
    forecast includes both currencies (the documented requirement in
    ``knowledge/balancing_price.md`` "For Forecasting" and
    ``skills/answer-composer/references/forecast-caveats.md``).
    """
    time_col, value_cols = _gather_forecast_value_cols(df_in)
    return time_col, (value_cols[0] if value_cols else None)


def _gather_forecast_value_cols(df_in: pd.DataFrame) -> Tuple[Optional[str], List[str]]:
    """Return (time_col, [value_cols]) for multi-currency forecast support.

    When both ``p_bal_gel`` and ``p_bal_usd`` are present, both are returned
    so the seasonal-CAGR branch can produce a forecast row per (year, season)
    with both currencies populated.  This matches the answer-composer rule
    that forecast narratives must cover both GEL and USD: see
    ``knowledge/balancing_price.md`` and
    ``skills/answer-composer/references/forecast-caveats.md``.

    Outside the balancing-price pair, the function falls back to legacy
    single-column behaviour (price / tariff / quantity / first numeric).
    """
    time_candidates = [c for c in df_in.columns if any(k in c.lower() for k in ["date", "year", "month"])]
    time_col = time_candidates[0] if time_candidates else None

    cols_lower = {c.lower(): c for c in df_in.columns}
    balancing_pair = [cols_lower[name] for name in ("p_bal_gel", "p_bal_usd") if name in cols_lower]
    if balancing_pair:
        return time_col, balancing_pair

    for c in df_in.columns:
        if any(k in c.lower() for k in ["price", "tariff", "p_bal"]):
            return time_col, [c]
    for c in df_in.columns:
        if any(k in c.lower() for k in ["quantity_tech", "quantity", "volume_tj", "generation", "demand"]):
            return time_col, [c]
    for c in df_in.columns:
        if pd.api.types.is_numeric_dtype(df_in[c]):
            return time_col, [c]
    return time_col, []


def _latest_fixed_xrate(df_in: pd.DataFrame, time_col: Optional[str]) -> Optional[float]:
    """Return the latest (current) GEL-per-USD exchange rate from an ``xrate``
    column, or ``None`` if unavailable.

    Used to hold FX fixed for balancing-price forecasts: we trend-forecast USD
    and convert to GEL at this constant rate (see ``_generate_cagr_forecast``),
    per the documented methodology in ``knowledge/balancing_price.md`` and
    ``skills/answer-composer/references/forecast-caveats.md``.
    """
    xrate_col = next((c for c in df_in.columns if str(c).lower() == "xrate"), None)
    if xrate_col is None:
        return None
    cols = [c for c in (time_col, xrate_col) if c is not None]
    sub = df_in[cols].dropna(subset=[xrate_col])
    if sub.empty:
        return None
    if time_col is not None and time_col in sub.columns:
        sub = sub.sort_values(time_col)
    try:
        val = float(sub[xrate_col].iloc[-1])
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _detect_data_type(value_col: str) -> str:
    """Classify column into 'price', 'quantity', or 'other'."""
    c = value_col.lower()
    if any(k in c for k in ["p_bal", "price", "tariff"]):
        return "price"
    if any(k in c for k in ["quantity", "volume_tj", "demand", "generation"]):
        return "quantity"
    return "other"


def _robust_endpoint_value(series: "pd.Series", *, window: int = 3, which: str) -> float:
    """Return an endpoint value damped against single-year noise.

    Instead of using the raw first or last observation, average the first or
    last ``window`` observations.  Used by :func:`_generate_cagr_forecast` so
    that a single anomalous edge year does not distort a multi-decade CAGR
    projection.

    Important short-series behaviour
    --------------------------------
    When the series has fewer than ``2 * window`` observations, the leading
    and trailing windows would overlap and collapse to the same mean, which
    forces any CAGR computed from them to zero (flat forecast).  In that
    regime we intentionally fall back to the raw first/last value so the
    forecast still reflects the observed endpoint movement.  Damping only
    kicks in once the series is long enough for the two windows to be
    disjoint.

    Parameters
    ----------
    series:
        Numeric pandas Series, ordered chronologically (oldest first).
    window:
        Maximum number of observations to average at the chosen endpoint.
    which:
        ``"first"`` for the leading window, ``"last"`` for the trailing window.
    """
    if series is None or len(series) == 0:
        return float("nan")
    n = len(series)
    w = max(1, int(window))
    # Short-series guard: if leading+trailing windows would overlap, fall
    # back to the raw endpoint to avoid a degenerate first_val == last_val
    # collapse that would zero out the CAGR.
    if n < 2 * w:
        if which == "first":
            return float(series.iloc[0])
        if which == "last":
            return float(series.iloc[-1])
        raise ValueError(f"Unknown endpoint selector: {which!r}")
    if which == "first":
        return float(series.iloc[:w].mean())
    if which == "last":
        return float(series.iloc[-w:].mean())
    raise ValueError(f"Unknown endpoint selector: {which!r}")


# Minimum monthly points a trimmed fit window must retain; below this the
# trim is skipped so short fetches keep every observation for the seasonal
# CAGR split.
_MIN_FIT_WINDOW_POINTS = 24


def _trim_forecast_fit_window(
    df: pd.DataFrame,
    time_col: str,
    time_granularity: Optional[str],
    user_query: str,
    structured_horizon_years: int | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Trim the CAGR fit window to the canonical history width.

    Different routing paths fetch different history spans for the same
    forecast question (the analyzer path expands to the canonical window;
    the router fallback fetches everything), and the CAGR baseline shifted
    with the fetch (2026-07-10 model-variance report: 2.29% vs 1.09% for
    the same query). Anchoring the fit at the LAST OBSERVATION with the
    shared ``forecast_history_window_years`` policy makes the fit — and
    therefore the forecast — identical regardless of the fetch span.

    Skipped when the user explicitly pins a historical scope (a year at or
    before the anchor year appears in the query), for yearly-granularity
    frames, and when trimming would leave fewer than
    ``_MIN_FIT_WINDOW_POINTS`` monthly points.
    """
    if str(time_granularity or "") == "year":
        return df, ""
    if df is None or df.empty:
        return df, ""
    anchor = df[time_col].max()
    if pd.isna(anchor):
        return df, ""
    query_text = str(user_query or "")
    explicit_years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", query_text)}
    if any(year <= int(anchor.year) for year in explicit_years):
        return df, ""
    horizon = _extract_forecast_horizon(query_text, structured_horizon_years)
    excluded = extract_excluded_years(query_text)
    window_years = forecast_history_window_years(horizon, len(excluded))
    window_start = pd.Timestamp(year=int(anchor.year) - window_years + 1, month=int(anchor.month), day=1)
    trimmed = df[df[time_col] >= window_start]
    if len(trimmed) == len(df) or len(trimmed) < _MIN_FIT_WINDOW_POINTS:
        return df, ""
    note = (
        f"Fit window: {window_start.date().isoformat()}..{anchor.date().isoformat()} "
        f"({len(trimmed)} of {len(df)} observations; older history excluded for a "
        f"stable {window_years}-year fit)."
    )
    return trimmed.copy(), note


def _generate_cagr_forecast(
    df_in: pd.DataFrame,
    user_query: str,
    structured_horizon_years: int | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Generate CAGR-based forecast for price or quantity data.

    When the input contains both ``p_bal_gel`` and ``p_bal_usd``, forecast
    rows include both currencies on the same (year, season) line so the
    summarizer's forecast frame can emit a GEL entry AND a USD entry per
    season, satisfying the seasonal+currency split rule in
    ``knowledge/balancing_price.md`` "For Forecasting".  Otherwise the
    function uses the first available value column (legacy single-column
    behaviour).
    """
    df = df_in.copy()
    time_col, value_cols = _gather_forecast_value_cols(df)
    if not time_col or not value_cols:
        return df_in, "Forecast skipped: no clear time/value columns."
    # Legacy single-target reference kept for code paths and notes that use
    # the "primary" value column.
    value_col = value_cols[0]

    df[time_col], time_granularity = normalize_period_series_with_granularity(df[time_col])
    df = df.dropna(subset=[time_col])
    for vc in value_cols:
        df[vc] = pd.to_numeric(df[vc], errors="coerce")
    # Drop rows where ALL forecast value columns are NaN — keep partial rows so
    # one currency missing for a month does not lose the other.
    df = df.dropna(subset=value_cols, how="all")
    if df.empty:
        return df_in, "Forecast skipped: no numeric data."

    data_type = _detect_data_type(value_col)
    note_parts = []

    # Deterministic fit window: identical forecasts regardless of how much
    # history the routing path happened to fetch.
    df, fit_window_note = _trim_forecast_fit_window(
        df,
        time_col,
        time_granularity,
        user_query,
        structured_horizon_years,
    )
    if fit_window_note:
        note_parts.append(fit_window_note)

    def _strip_scratch(df_out: pd.DataFrame) -> pd.DataFrame:
        """Drop internal ``__forecast_*`` scratch columns before returning.

        ``is_forecast`` (marker) and ``season`` (user-visible dimension) are
        preserved. Defence-in-depth against these columns leaking downstream
        into chart builders / num-col resolvers.
        """
        drop_cols = [c for c in df_out.columns if str(c).startswith("__forecast_")]
        if drop_cols:
            return df_out.drop(columns=drop_cols)
        return df_out

    def _usable_yearly_points_message(yearly_count: int) -> str:
        noun = "point" if yearly_count == 1 else "points"
        return f"Forecast skipped: only {yearly_count} usable yearly {noun} after normalization/filtering."

    def _resolve_target_years(last_year: int) -> list[int]:
        horizon = _extract_forecast_horizon(user_query, structured_horizon_years)
        yrs_in_q = re.findall(r"(20\d{2})", user_query)
        return sorted({int(y) for y in yrs_in_q if int(y) > last_year}) or [
            int(last_year) + i for i in range(1, horizon + 1)
        ]

    excluded_years = extract_excluded_years(user_query)
    if excluded_years:
        observed_years = set(df[time_col].dt.year.dropna().astype(int).tolist())
        applied_exclusions = sorted(observed_years & excluded_years)
        if applied_exclusions:
            note_parts.append(
                f"Excluded years from model fit: {', '.join(map(str, applied_exclusions))}."
            )
            df = df[~df[time_col].dt.year.isin(applied_exclusions)].copy()

    if data_type == "quantity":
        df["__forecast_year"] = df[time_col].dt.year
        df_y = (
            df.groupby("__forecast_year")[value_col]
            .sum()
            .dropna()
            .sort_index()
            .reset_index()
            .rename(columns={"__forecast_year": "year"})
        )
        if len(df_y) < 2:
            return df_in, " ".join(note_parts + [_usable_yearly_points_message(len(df_y))]).strip()
        first, last = df_y.iloc[0], df_y.iloc[-1]
        span = last["year"] - first["year"]
        if span <= 0 or first[value_col] <= 0:
            return df_in, "Invalid data for CAGR."
        # Fix 5: damp endpoint noise with a 3-year trailing average at both ends.
        first_val = _robust_endpoint_value(df_y[value_col], window=3, which="first")
        last_val = _robust_endpoint_value(df_y[value_col], window=3, which="last")
        if first_val <= 0 or last_val <= 0 or np.isnan(first_val) or np.isnan(last_val):
            return df_in, "Invalid data for CAGR."
        cagr = (last_val / first_val) ** (1 / span) - 1
        note_parts.append(f"Yearly CAGR={cagr*100:.2f}% ({int(first['year'])}→{int(last['year'])}).")
        target_years = _resolve_target_years(int(last["year"]))
        f_rows = []
        for y in target_years:
            # Project from the damped last value to match the CAGR formula above.
            val = last_val * ((1 + cagr) ** (y - last["year"]))
            # Force year to int to avoid 2026.0-01-01 errors
            f_rows.append({time_col: pd.to_datetime(f"{int(y)}-01-01"), value_col: val, "is_forecast": True})
        if "is_forecast" not in df.columns:
            df["is_forecast"] = False
        df_f = pd.concat([df, pd.DataFrame(f_rows)], ignore_index=True)
        note_parts.append(f"Forecast years: {', '.join(map(str, target_years))}.")
        # Phase G (2026-05-22) — emit projected end-of-horizon value(s) so
        # the LLM can cite them verbatim. Pre-Phase-G, the LLM saw the CAGR
        # rate + baseline in stats_hint and DERIVED the projection itself
        # (e.g. 160 × 1.0027^10 ≈ 165), but that derived number wasn't in
        # the evidence corpus, so the provenance gate flagged it as
        # ungrounded and the conservative-fallback answer replaced the
        # substantive one. See production trace 6aba2969 (2026-05-22).
        if target_years:
            end_year = max(target_years)
            end_val = last_val * ((1 + cagr) ** (end_year - last["year"]))
            note_parts.append("--- CAGR PROJECTIONS ---")
            note_parts.append(
                f"{value_col}: baseline={last_val:.2f} (year {int(last['year'])}), "
                f"CAGR={cagr*100:.2f}%/year, "
                f"projection by {int(end_year)} = {end_val:.2f}"
            )
        # Phase H (2026-06-28) — also serialize the full per-year series (see the
        # companion comment in the price branch below): hand the LLM every
        # projected year to quote verbatim, not just the end value, so grounding
        # matches the narrated path instead of forcing the model to recompute it.
        if f_rows:
            series_lines = ["--- FORECAST SERIES (per year) ---"]
            for row in f_rows:
                ts = row.get(time_col)
                year = getattr(ts, "year", ts)
                val = row.get(value_col)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                series_lines.append(f"{int(year)} {value_col} = {val:.2f}")
            if len(series_lines) > 1:  # more than just the header
                note_parts.append("\n".join(series_lines))
        return _strip_scratch(df_f), " ".join(note_parts)

    elif data_type == "price":
        df["__forecast_year"] = df[time_col].dt.year
        df["__forecast_month"] = df[time_col].dt.month
        df["__forecast_season"] = np.where(df["__forecast_month"].isin(SUMMER_MONTHS), "summer", "winter")

        def format_cagr(cagr_val):
            return f"{cagr_val*100:.2f}" if not np.isnan(cagr_val) else "N/A"

        # Compute per-currency yearly + seasonal CAGRs.  Each currency is
        # treated as an independent series; rows with NaN in that currency
        # are dropped for that currency's CAGR computation only.
        per_currency: dict[str, dict] = {}
        for vc in value_cols:
            sub = df.dropna(subset=[vc])
            if sub.empty:
                continue
            df_y_vc = (
                sub.groupby("__forecast_year")[vc]
                .mean()
                .dropna()
                .sort_index()
                .reset_index()
                .rename(columns={"__forecast_year": "year"})
            )
            if len(df_y_vc) < 2:
                continue
            first_vc, last_vc = df_y_vc.iloc[0], df_y_vc.iloc[-1]
            span_vc = last_vc["year"] - first_vc["year"]
            first_val_vc = _robust_endpoint_value(df_y_vc[vc], window=3, which="first")
            last_val_vc = _robust_endpoint_value(df_y_vc[vc], window=3, which="last")
            # Fallback is 0 (flat), NOT np.nan, and the asymmetry with the seasonal
            # CAGRs below (which fall back to np.nan) is deliberate: cagr_y is the
            # primary projection driver at (1 + cagr_y) ** n, and cagr_s/cagr_w use
            # np.nan as a "no distinct seasonal trend -> reuse cagr_y" sentinel
            # (consumed below at the `else stats["cagr_y"]` branches). A np.nan here
            # would propagate through both the yearly projection and that seasonal
            # fallback, turning the whole forecast frame into NaN; 0 degrades
            # gracefully to a flat projection when no trend is computable.
            cagr_y_vc = (
                (last_val_vc / first_val_vc) ** (1 / span_vc) - 1
                if span_vc > 0 and first_val_vc > 0 and last_val_vc > 0
                and not np.isnan(first_val_vc) and not np.isnan(last_val_vc)
                else 0
            )

            cagr_s_vc = np.nan
            cagr_w_vc = np.nan
            s_last_vc = float("nan")
            w_last_vc = float("nan")
            if time_granularity != "year":
                df_s_vc = (
                    sub.groupby(["__forecast_year", "__forecast_season"])[vc]
                    .mean()
                    .dropna()
                    .reset_index()
                    .rename(columns={"__forecast_year": "year", "__forecast_season": "season"})
                )
                summer_vc = df_s_vc[df_s_vc["season"] == "summer"].sort_values("year")
                winter_vc = df_s_vc[df_s_vc["season"] == "winter"].sort_values("year")
                if len(summer_vc) >= 2:
                    s_first = _robust_endpoint_value(summer_vc[vc], window=3, which="first")
                    s_last_vc = _robust_endpoint_value(summer_vc[vc], window=3, which="last")
                    s_span = summer_vc["year"].iloc[-1] - summer_vc["year"].iloc[0]
                    cagr_s_vc = (
                        (s_last_vc / s_first) ** (1 / s_span) - 1
                        if s_span > 0 and s_first > 0 and s_last_vc > 0
                        and not np.isnan(s_first) and not np.isnan(s_last_vc)
                        else np.nan
                    )
                if len(winter_vc) >= 2:
                    w_first = _robust_endpoint_value(winter_vc[vc], window=3, which="first")
                    w_last_vc = _robust_endpoint_value(winter_vc[vc], window=3, which="last")
                    w_span = winter_vc["year"].iloc[-1] - winter_vc["year"].iloc[0]
                    cagr_w_vc = (
                        (w_last_vc / w_first) ** (1 / w_span) - 1
                        if w_span > 0 and w_first > 0 and w_last_vc > 0
                        and not np.isnan(w_first) and not np.isnan(w_last_vc)
                        else np.nan
                    )

            per_currency[vc] = {
                "last_val": last_val_vc,
                "last_year": int(last_vc["year"]),
                "cagr_y": cagr_y_vc,
                "cagr_s": cagr_s_vc,
                "cagr_w": cagr_w_vc,
                "s_last": s_last_vc,
                "w_last": w_last_vc,
            }

        if not per_currency:
            # No currency had >=2 usable yearly points.  Mirror the legacy
            # short-series early return so callers see the same note shape.
            df_y_primary = (
                df.dropna(subset=[value_col])
                .groupby("__forecast_year")[value_col]
                .mean()
                .dropna()
                .sort_index()
            )
            return df_in, " ".join(note_parts + [_usable_yearly_points_message(len(df_y_primary))]).strip()

        # Fixed-FX override: per the documented methodology (knowledge/balancing_price.md,
        # skills/answer-composer/references/forecast-caveats.md) we do NOT separately
        # forecast the exchange rate. When both GEL and USD balancing-price columns are
        # present, trend-forecast USD only and derive GEL = USD x the fixed current
        # (latest) xrate, so both series share one growth path and FX is held constant.
        # Independent per-currency CAGRs otherwise extrapolate historical FX drift
        # (prod trace 11a670ce: GEL winter fell while USD winter rose). Falls back to the
        # original per-currency behavior when USD or a usable xrate is unavailable.
        usd_col = next((c for c in per_currency if str(c).lower().endswith("_usd")), None)
        gel_col = next((c for c in per_currency if str(c).lower().endswith("_gel")), None)
        if usd_col and gel_col:
            xrate_fixed = _latest_fixed_xrate(df, time_col)
            if xrate_fixed is None:
                # Imply the current rate from the latest GEL/USD levels.
                u_last = per_currency[usd_col]["last_val"]
                g_last = per_currency[gel_col]["last_val"]
                if (
                    u_last and u_last > 0
                    and not np.isnan(u_last) and not np.isnan(g_last)
                ):
                    xrate_fixed = g_last / u_last
            if xrate_fixed and xrate_fixed > 0:
                us = per_currency[usd_col]

                def _to_gel(v):
                    return (
                        v * xrate_fixed
                        if v is not None and not (isinstance(v, float) and np.isnan(v))
                        else v
                    )

                # GEL is fully derived from the USD forecast at the fixed rate, so it
                # shares USD's per-season growth (GEL = USD x xrate_fixed everywhere).
                per_currency[gel_col] = {
                    "last_val": us["last_val"] * xrate_fixed,
                    "last_year": us["last_year"],
                    "cagr_y": us["cagr_y"],
                    "cagr_s": us["cagr_s"],
                    "cagr_w": us["cagr_w"],
                    "s_last": _to_gel(us["s_last"]),
                    "w_last": _to_gel(us["w_last"]),
                }
                note_parts.append(
                    f"Exchange-rate assumption: held fixed at the latest level "
                    f"(xrate={xrate_fixed:.4f} GEL/USD). Only USD is trend-forecast; "
                    f"GEL = USD x fixed xrate."
                )

        # Legacy aliases (kept so any external reader sees primary-column
        # values where the single-column form expects them).
        primary_stats = per_currency.get(value_col) or next(iter(per_currency.values()))
        last_val = primary_stats["last_val"]

        # Build per-currency CAGR note.  Single-currency cases preserve the
        # legacy "Yearly CAGR=X%, Summer=Y%, Winter=Z%" line for downstream
        # parsers (e.g. ``_build_forecast_frame_from_cagr_rows``).
        if len(per_currency) == 1 and value_col in per_currency:
            stats0 = per_currency[value_col]
            if time_granularity == "year":
                note_parts.append(
                    f"Yearly CAGR={format_cagr(stats0['cagr_y'])}% using yearly averages."
                )
            else:
                note_parts.append(
                    f"Yearly CAGR={format_cagr(stats0['cagr_y'])}%, "
                    f"Summer={format_cagr(stats0['cagr_s'])}%, "
                    f"Winter={format_cagr(stats0['cagr_w'])}%."
                )
        else:
            cagr_lines = []
            for vc, stats in per_currency.items():
                currency_label = (
                    "GEL" if vc.lower().endswith("_gel")
                    else "USD" if vc.lower().endswith("_usd")
                    else vc
                )
                if time_granularity == "year" or (
                    np.isnan(stats["cagr_s"]) and np.isnan(stats["cagr_w"])
                ):
                    cagr_lines.append(
                        f"{currency_label} Yearly CAGR={format_cagr(stats['cagr_y'])}%"
                    )
                else:
                    cagr_lines.append(
                        f"{currency_label} Yearly CAGR={format_cagr(stats['cagr_y'])}%, "
                        f"Summer={format_cagr(stats['cagr_s'])}%, "
                        f"Winter={format_cagr(stats['cagr_w'])}%"
                    )
            note_parts.append("; ".join(cagr_lines) + ".")

        # Use the latest historical year across currencies as the anchor for
        # target-year resolution so forecast horizons stay aligned.
        target_years = _resolve_target_years(
            max(stats["last_year"] for stats in per_currency.values())
        )

        f_rows: list[dict] = []
        if time_granularity == "year":
            for y in target_years:
                row: dict = {
                    time_col: pd.to_datetime(f"{int(y)}-01-01"),
                    "is_forecast": True,
                }
                for vc, stats in per_currency.items():
                    val = stats["last_val"] * (
                        (1 + stats["cagr_y"]) ** (y - stats["last_year"])
                    )
                    row[vc] = val
                f_rows.append(row)
        else:
            for y in target_years:
                # One row per (year, season) with every currency populated so
                # the forecast frame can emit a GEL entry AND a USD entry per
                # season.
                for season_tag, month in (("summer", 4), ("winter", 12)):
                    row = {
                        time_col: pd.to_datetime(f"{int(y)}-{month:02d}-01"),
                        "__forecast_season": season_tag,
                        "is_forecast": True,
                    }
                    for vc, stats in per_currency.items():
                        if season_tag == "summer":
                            base = (
                                stats["s_last"]
                                if not np.isnan(stats["s_last"]) and stats["s_last"] > 0
                                else stats["last_val"]
                            )
                            cagr = (
                                stats["cagr_s"]
                                if not np.isnan(stats["cagr_s"])
                                else stats["cagr_y"]
                            )
                        else:
                            base = (
                                stats["w_last"]
                                if not np.isnan(stats["w_last"]) and stats["w_last"] > 0
                                else stats["last_val"]
                            )
                            cagr = (
                                stats["cagr_w"]
                                if not np.isnan(stats["cagr_w"])
                                else stats["cagr_y"]
                            )
                        row[vc] = base * ((1 + cagr) ** (y - stats["last_year"]))
                    f_rows.append(row)

        if "is_forecast" not in df.columns:
            df["is_forecast"] = False
        if time_granularity != "year" and "season" not in df.columns and "__forecast_season" in df.columns:
            df["season"] = df["__forecast_season"]
        df_f = pd.concat([df, pd.DataFrame(f_rows)], ignore_index=True)
        if time_granularity != "year" and "__forecast_season" in df_f.columns:
            df_f["season"] = df_f.get("season").fillna(df_f["__forecast_season"])
        note_parts.append(f"Forecast years: {', '.join(map(str, target_years))}.")
        # Phase G (2026-05-22) — emit projected end-of-horizon value(s) so
        # the LLM can cite them verbatim. See companion comment in the
        # quantity branch above and production trace 6aba2969 (2026-05-22).
        # Shared currency-label derivation (GEL/USD from the value-column suffix),
        # reused by both the projections summary and the per-year series block.
        def _ccy_label(vc: str) -> str:
            vc_lower = vc.lower()
            if vc_lower.endswith("_gel"):
                return "GEL"
            if vc_lower.endswith("_usd"):
                return "USD"
            return vc

        if target_years:
            end_year = max(target_years)
            projection_lines = ["--- CAGR PROJECTIONS ---"]
            for vc, stats in per_currency.items():
                currency_label = _ccy_label(vc)
                cagr_y_vc = stats["cagr_y"]
                if np.isnan(cagr_y_vc):
                    continue
                baseline_vc = stats["last_val"]
                horizon_years = end_year - stats["last_year"]
                end_val = baseline_vc * ((1 + cagr_y_vc) ** horizon_years)
                projection_lines.append(
                    f"{currency_label} (yearly): baseline={baseline_vc:.2f} "
                    f"(year {stats['last_year']}), CAGR={format_cagr(cagr_y_vc)}%/year, "
                    f"projection by {int(end_year)} = {end_val:.2f}"
                )
                # Seasonal projections, when available, give the LLM a
                # cite-able number for the summer/winter end values too.
                if not np.isnan(stats["cagr_s"]) and not np.isnan(stats["s_last"]) and stats["s_last"] > 0:
                    end_s = stats["s_last"] * ((1 + stats["cagr_s"]) ** horizon_years)
                    projection_lines.append(
                        f"{currency_label} (summer): baseline={stats['s_last']:.2f}, "
                        f"CAGR={format_cagr(stats['cagr_s'])}%/year, "
                        f"projection by {int(end_year)} = {end_s:.2f}"
                    )
                if not np.isnan(stats["cagr_w"]) and not np.isnan(stats["w_last"]) and stats["w_last"] > 0:
                    end_w = stats["w_last"] * ((1 + stats["cagr_w"]) ** horizon_years)
                    projection_lines.append(
                        f"{currency_label} (winter): baseline={stats['w_last']:.2f}, "
                        f"CAGR={format_cagr(stats['cagr_w'])}%/year, "
                        f"projection by {int(end_year)} = {end_w:.2f}"
                    )
            if len(projection_lines) > 1:  # more than just the header
                note_parts.append("\n".join(projection_lines))

        # Phase H (2026-06-28) — serialize the FULL per-year projected series (the
        # authoritative f_rows) into the note → stats_hint. Without this the
        # summarizer prompt carries only baseline + CAGR%/year + final-year value,
        # forcing the LLM to recompute the intermediate years itself; its arithmetic
        # diverges from these rows and trips the grounding guardrail (prod trace
        # abb741aa). Emitting the series lets the LLM quote authoritative values AND
        # places them in the grounding corpus, while invented numbers still fail.
        if f_rows:
            series_lines = ["--- FORECAST SERIES (per year) ---"]
            for row in f_rows:
                ts = row.get(time_col)
                year = getattr(ts, "year", ts)
                season = row.get("__forecast_season")
                season_suffix = f" {season}" if season else ""
                for vc in per_currency:
                    val = row.get(vc)
                    if val is None or (isinstance(val, float) and np.isnan(val)):
                        continue
                    series_lines.append(
                        f"{int(year)} {_ccy_label(vc)}{season_suffix} = {val:.2f}"
                    )
            # Per-year YEARLY projections alongside the seasonal lines. A
            # 10-year forecast is narrated as annual values; with only
            # summer/winter available the LLM invents (summer+winter)/2
            # averages that fail grounding (2026-07-10 report, trace
            # 1d2d2ca6). These lines are the authoritative yearly-CAGR path —
            # the same numbers as "--- CAGR PROJECTIONS ---" extended to
            # every intermediate year.
            if time_granularity != "year":
                for y in target_years:
                    for vc, stats in per_currency.items():
                        if np.isnan(stats["cagr_y"]):
                            continue
                        yearly_val = stats["last_val"] * (
                            (1 + stats["cagr_y"]) ** (y - stats["last_year"])
                        )
                        series_lines.append(
                            f"{int(y)} {_ccy_label(vc)} yearly = {yearly_val:.2f}"
                        )
            if len(series_lines) > 1:  # more than just the header
                note_parts.append("\n".join(series_lines))
        return _strip_scratch(df_f), " ".join(note_parts)

    else:
        return df_in, "Forecast skipped: unrecognized data type."


# ---------------------------------------------------------------------------
# Main pipeline stage
# ---------------------------------------------------------------------------

def enrich(ctx: QueryContext) -> QueryContext:
    """Stage 3: Enrich query results with statistics, shares, correlations, forecasts.

    Reads: ctx.df, ctx.rows, ctx.cols, ctx.plan, ctx.query
    Writes: ctx.preview, ctx.stats_hint, ctx.share_summary_override,
            ctx.correlation_results, ctx.df (possibly enriched), ctx.add_trendlines,
            ctx.trendline_extend_to
    """
    # Defensive backfill of `effective_answer_kind` so enrich() stays robust
    # when invoked outside the pipeline orchestrator (tests, tool-runner
    # entry points, etc.).  Pipeline.py populates this authoritatively after
    # Stage 0.2; here we fall back to the active analyzer's emitted value if
    # it's still unset.
    if ctx.effective_answer_kind is None and ctx.has_authoritative_question_analysis:
        ctx.effective_answer_kind = ctx.question_analysis.answer_kind

    # --- Share resolution ---
    # Structural signal: analyzer indicates share/composition intent or tool is
    # get_balancing_composition.  `analyzer_indicates_share_intent` internally
    # gates on authoritative QA, so the tool_name branch remains the analyzer-
    # absent fallback path (router / evidence planner may still pick the
    # composition tool via keyword heuristics — F1).
    share_query_detected = (
        ctx.analyzer_indicates_share_intent
        or ctx.tool_name == "get_balancing_composition"
    )
    share_df_for_summary = ctx.df

    if share_query_detected:
        try:
            with database_connection(ENGINE, operation="share_enrichment", read_only=True) as conn:
                resolved_df, used_fallback = ensure_share_dataframe(ctx.df, conn)
            if used_fallback:
                log.warning("🔄 Share query lacked usable rows — using deterministic balancing share pivot.")
                ctx.df = resolved_df
                share_df_for_summary = resolved_df
                ctx.cols = list(resolved_df.columns)
                ctx.rows = [tuple(r) for r in resolved_df.itertuples(index=False, name=None)]
                stamp_provenance(
                    ctx,
                    ctx.cols,
                    ctx.rows,
                    source="sql",
                    query_hash=sql_query_hash(BALANCING_SHARE_PIVOT_SQL),
                )
            else:
                share_df_for_summary = resolved_df
        except Exception as fallback_err:
            log.warning(f"Share pivot resolution failed: {fallback_err}")

    # --- Apply labels and compute preview/stats ---
    from context import COLUMN_LABELS, DERIVED_LABELS
    _all_labels = {**COLUMN_LABELS, **DERIVED_LABELS}
    cols_labeled = [_all_labels.get(c, c) for c in ctx.cols]
    ctx.preview = rows_to_preview(ctx.rows, cols_labeled)
    ctx.stats_hint = quick_stats(ctx.rows, cols_labeled)
    _append_column_aggregates(ctx)
    _append_annual_comparison(ctx)
    _pin_make_or_buy_render_style(ctx)

    # --- Seasonal stats ---
    # Administered prices have no season. GNERC approves one transmission,
    # distribution and supply tariff per regulatory period and it holds for
    # every month in it, so a summer-versus-winter split describes the
    # regulator's calendar, not the market. Handing the summarizer 20 seasonal
    # metrics about a constant series invites an answer built on an artefact.
    timeseries_info = None if _is_administered_price_frame(ctx.df) else detect_monthly_timeseries(ctx.df)
    if timeseries_info:
        time_col, value_col = timeseries_info
        try:
            seasonal_stats = calculate_seasonal_stats(ctx.df, time_col, value_col)
            seasonal_text = format_seasonal_stats(seasonal_stats)
            ctx.stats_hint += f"\n\n{seasonal_text}"
            log.info("✅ Added seasonal-adjusted statistics to stats_hint")
        except Exception as e:
            log.warning(f"⚠️ Seasonal stats calculation failed: {e}")

    # --- Share summary override ---
    # NOTE: `share_summary_override` is a *permanent* specialized LIST/SCALAR
    # formatter for share-intent queries, analogous to how §3.4 treats
    # SCENARIO and FORECAST as specialized formatters for domain-specific
    # decomposition. It is NOT legacy regex-based dispatch — the decision
    # to build it is gated on the structured analyzer signal
    # `ctx.analyzer_indicates_share_intent` (see §3.4 "Specialized formatters
    # — only for domain-specific decomposition"). The artifact decomposes
    # `share_all_ppa` into its renewable/thermal components and joins
    # per-period prices, which the domain-agnostic generic renderer
    # intentionally does not know about.
    #
    # Evidence precedence: do not generate share override if a non-share tool result
    # already exists. A get_prices result aligned with a price-comparison semantic
    # target should not be displaced by a share override.
    if share_query_detected and ctx.semantic_locked:
        has_non_share_result = (
            not ctx.df.empty
            and ctx.used_tool
            and ctx.tool_name != "get_balancing_composition"
        )
        if has_non_share_result:
            log.info(
                "Skipping share_summary_override: non-share tool %s result "
                "already exists (semantic_locked)",
                ctx.tool_name,
            )
            share_query_detected = False

    if share_query_detected:
        try:
            summary_override, grounding_hint = _build_share_summary_artifact(share_df_for_summary, ctx.plan, ctx.query)
            ctx.share_summary_override = summary_override
            if grounding_hint:
                ctx.stats_hint += f"\n\n{grounding_hint}"
            if ctx.share_summary_override:
                log.info("✅ Generated deterministic share summary override.")
        except Exception as share_err:
            log.warning(f"Share summary override failed: {share_err}")

    # --- Correlation analysis ---
    needs_correlation_analysis = False
    if ctx.has_authoritative_question_analysis:
        qa_reqs = ctx.question_analysis.analysis_requirements
        requested_metric_names = {
            getattr(metric.metric_name, "value", str(metric.metric_name or "")).strip()
            for metric in (qa_reqs.derived_metrics or [])
        }
        if "correlation_to_target" in requested_metric_names:
            log.info("Semantic intent → correlation (derived_metrics include correlation_to_target).")
            needs_correlation_analysis = True
        elif qa_reqs.needs_correlation_context:
            log.info("Semantic intent → correlation (needs_correlation_context=True).")
            needs_correlation_analysis = True
        elif qa_reqs.needs_driver_analysis:
            log.info("Semantic intent → correlation (needs_driver_analysis=True).")
            needs_correlation_analysis = True

    if needs_correlation_analysis:
        log.info("🔍 Building correlation analysis from aligned evidence")
        try:
            found, facts = _correlations_with_seasons(ctx.df)
            ctx.correlation_results.update(found)
            ctx.correlation_metadata.update(facts)

            if not ctx.correlation_results:
                with database_connection(ENGINE, operation="share_correlation", read_only=True) as conn:
                    corr_df = build_balancing_correlation_df(conn)
                corr_df = _scope_correlation_frame(ctx, corr_df)

                allowed_targets = ["p_bal_gel", "p_bal_usd"]
                allowed_drivers = [
                    "xrate", "share_import", "share_deregulated_ren",
                    "share_regulated_hpp", "share_renewable_ppa",
                    "share_all_ppa", "share_all_renewables", "share_all_hydro",
                    "enguri_tariff_gel", "gardabani_tpp_tariff_gel",
                    "grouped_old_tpp_tariff_gel"
                ]
                corr_df = corr_df[[c for c in corr_df.columns if c in (["date"] + allowed_targets + allowed_drivers)]].copy()

                found, facts = _correlations_with_seasons(corr_df)
                ctx.correlation_results.update(found)
                ctx.correlation_metadata.update(facts)

            if ctx.correlation_results:
                ctx.stats_hint += "\n\n--- CORRELATION MATRIX ---\n" + _format_correlation_table(
                    ctx.correlation_results, ctx.correlation_metadata
                )
                log.info(f"✅ Consolidated correlations computed: {list(ctx.correlation_results.keys())}")
                # Surface each target's current/previous LEVEL (not just the
                # coefficient) so a why-answer can cite grounded price levels.
                _add_correlation_target_levels(ctx)
            else:
                log.info("⚠️ No valid correlations found")

        except Exception as e:
            log.warning(f"⚠️ Correlation analysis failed: {e}")

    # --- Stage 3 per-answer_kind enrichment switch (§3.4 alignment) ---
    # All per-kind enrichment dispatches from the single source of truth
    # `ctx.effective_answer_kind` (populated by pipeline.py after Stage 0.2;
    # falls back to analyzer's emitted value for shadow/failed runs — F1).
    #
    # Structure:
    #   * FORECAST — CAGR enrichment runs independently of the analytical
    #     branch below, so "forecast + MoM/YoY" queries get both forecast
    #     projection AND derived-metric evidence.
    #   * EXPLANATION vs standalone analysis are mutually exclusive: causal
    #     reasoning (_build_why_context) owns the full enrichment path for
    #     why/how queries; standalone analysis computes MoM/YoY/scenario for
    #     every other analytical kind that still requests derived metrics.
    #   * LIST / KNOWLEDGE / CLARIFY / SCALAR-without-derived-metrics: no
    #     Stage 3 enrichment — they route straight to the generic renderer.
    answer_kind = ctx.effective_answer_kind

    if answer_kind == AnswerKind.FORECAST and not ctx.df.empty:
        try:
            structured_horizon = (
                ctx.question_analysis.analysis_requirements.forecast_horizon_years
                if ctx.has_authoritative_question_analysis else None
            )
            if structured_horizon is None:
                ctx.df, _forecast_note = _generate_cagr_forecast(
                    ctx.df,
                    ctx.effective_query,
                )
            else:
                ctx.df, _forecast_note = _generate_cagr_forecast(
                    ctx.df,
                    ctx.effective_query,
                    structured_horizon,
                )
            ctx.stats_hint += f"\n\n--- FORECAST NOTE ---\n{_forecast_note}"
            projected_rows = 0
            if "is_forecast" in ctx.df.columns:
                projected_rows = int(ctx.df["is_forecast"].fillna(False).astype(bool).sum())
            log.info(
                "Forecast generation completed: projected_rows=%d",
                projected_rows,
            )
        except Exception as _e:
            log.warning(f"Forecast generation failed: {_e}")

    if answer_kind == AnswerKind.EXPLANATION and not ctx.df.empty:
        try:
            _build_why_context(ctx)
        except Exception as _e:
            log.warning(f"'Why' reasoning context build failed: {_e}")
    elif not ctx.df.empty and _needs_standalone_analysis(ctx):
        try:
            _build_standalone_analysis_evidence(ctx)
        except Exception as _e:
            log.warning(f"Standalone analysis evidence build failed: {_e}")

    # --- Semantic chart override materialization ---
    if not ctx.df.empty:
        try:
            _materialize_chart_override(ctx)
        except Exception as _e:
            log.warning(f"Chart override materialization failed: {_e}")

    # --- Phase 15 (§16.4.5): generalized derived-chart overrides ---
    # Only fires when Stage 0.2 is authoritative and the contract indicates a
    # derived view (MoM/YoY, indexed growth, decomposition, seasonal, forecast).
    # Writes to ``ctx.chart_override_specs`` which takes precedence over the
    # legacy single-spec path in ``_apply_chart_override`` (Phase 10).
    if not ctx.df.empty and ctx.has_authoritative_question_analysis:
        try:
            from agent.derived_chart_builder import dispatch_derived_chart
            derived_specs = dispatch_derived_chart(ctx)
            if derived_specs:
                ctx.chart_override_specs = derived_specs
                log.info(
                    "📊 Derived chart override assigned (%d specs) via dispatch_derived_chart",
                    len(derived_specs),
                )
        except Exception as _e:
            log.warning("Derived chart dispatch failed: %s", _e)

    # --- Trendline detection ---
    # Mirrors the FORECAST branch of the switch above — reuses the local
    # `answer_kind` so keyword-derived forecast queries also get trendline
    # extension on analyzer failure (F1).
    #
    # Fix 3: if `_generate_cagr_forecast` already produced `is_forecast=True`
    # projection rows, skip trendline calculation entirely — those projection
    # rows already drive the chart's forecast line and overlaying linear
    # trendlines on top creates redundant / conflicting visuals.  Trendlines
    # remain as a fallback when CAGR produced nothing.
    _cagr_produced_rows = bool(
        answer_kind == AnswerKind.FORECAST
        and "is_forecast" in getattr(ctx.df, "columns", [])
        and bool(ctx.df["is_forecast"].fillna(False).any())
    )
    ctx.add_trendlines = (answer_kind == AnswerKind.FORECAST) and not _cagr_produced_rows
    if answer_kind == AnswerKind.FORECAST and _cagr_produced_rows:
        log.info(
            "📈 Skipping trendline extension: CAGR forecast rows already present "
            "(%d is_forecast=True rows).",
            int(ctx.df["is_forecast"].fillna(False).sum()),
        )

    if ctx.add_trendlines:
        year_matches = re.findall(r'\b(20[2-9][0-9])\b', ctx.query)
        if year_matches:
            future_year = max(int(year) for year in year_matches)
            ctx.trendline_extend_to = f"{future_year}-12-01"
        else:
            from datetime import datetime, timezone
            # UTC explicitly: production runs UTC; keeps dev boxes in other
            # timezones from computing a different "current year" at NYE.
            current_year = datetime.now(timezone.utc).year
            structured_horizon = (
                ctx.question_analysis.analysis_requirements.forecast_horizon_years
                if ctx.has_authoritative_question_analysis else None
            )
            horizon = _extract_forecast_horizon(ctx.effective_query, structured_horizon)
            ctx.trendline_extend_to = f"{current_year + horizon}-12-01"

        # Phase D (2026-05-22) — cap horizon to history depth.
        # See ``_cap_trendline_horizon_to_history_depth`` below for rationale.
        try:
            capped = _cap_trendline_horizon_to_history_depth(
                ctx.trendline_extend_to,
                ctx.df,
                ctx.cols or [],
            )
            if capped != ctx.trendline_extend_to:
                log.info(
                    "📈 Capping trendline horizon: %s -> %s "
                    "(history//2 rule). LLM can still discuss longer "
                    "horizons via structural-drivers caveats.",
                    ctx.trendline_extend_to,
                    capped,
                )
                ctx.trendline_extend_to = capped
        except Exception as cap_err:
            log.warning("Trendline horizon cap failed (non-fatal): %s", cap_err)

        log.info(f"📈 Trendline requested: extending to {ctx.trendline_extend_to}")

        # Pre-calculate trendlines for forecast answer generation
        _precalculate_trendlines(ctx, cols_labeled)

    # Figures the user typed into the question. Attached last so the block sits
    # beside the measured evidence rather than being overwritten by any of the
    # stats builders above, and so a question that pastes a profile has that
    # profile available for weighting instead of silently dropping it.
    try:
        attach_user_supplied_series(ctx)
    except Exception as _series_err:  # never let a paste break enrichment
        log.warning("User-supplied series attach failed: %s", _series_err)

    trace_detail(
        log,
        ctx,
        "stage_3_analyzer_enrich",
        "enrichment_ready",
        preview_len=len(ctx.preview or ""),
        stats_hint_len=len(ctx.stats_hint or ""),
        share_override=bool(ctx.share_summary_override),
        analysis_evidence_count=len(ctx.analysis_evidence or []),
        correlation_keys=list(ctx.correlation_results.keys()),
        add_trendlines=bool(ctx.add_trendlines),
        trendline_extend_to=ctx.trendline_extend_to or "",
        semantic_locked=ctx.semantic_locked,
    )
    return ctx


def _resolve_analysis_target_period(
    ctx: QueryContext,
    df: pd.DataFrame,
    time_col: str,
) -> pd.Timestamp:
    """Resolve the comparison anchor, preferring the authoritative period end."""
    if ctx.has_authoritative_question_analysis:
        period = ctx.question_analysis.sql_hints.period
        if period is not None:
            period_end = pd.to_datetime(period.end_date, errors="coerce")
            if not pd.isna(period_end):
                return period_end

    years = [int(year) for year in re.findall(r"(20\d{2})", ctx.query)]
    month = _month_from_text(ctx.query.lower())
    if month is None and ctx.question_analysis is not None:
        canonical = getattr(ctx.question_analysis, "canonical_query_en", "") or ""
        if canonical.strip():
            month = _month_from_text(canonical.lower())
    return (
        pd.Timestamp(years[0], month or 1, 1)
        if years
        else pd.to_datetime(df[time_col].iloc[-1])
    )


def _prepare_timeseries_rows(
    ctx: QueryContext,
) -> Optional[Tuple[pd.DataFrame, str, Optional[pd.Timestamp], pd.DataFrame, Optional[pd.Timestamp], pd.DataFrame]]:
    """Extract current/previous rows from a time-series DataFrame.

    Returns ``(df, time_col, current_ts, current_row, previous_ts, previous_row)``
    or ``None`` if the data lacks a usable time column or rows.
    """
    # Reuse one normalized time-series snapshot for standalone MoM/YoY analysis.
    t_series_col = _find_time_series_column(ctx.df)
    if not t_series_col:
        return None

    df = ctx.df.copy()
    df[t_series_col] = normalize_period_series(df[t_series_col])
    df = df.dropna(subset=[t_series_col]).sort_values(t_series_col)
    if df.empty:
        return None

    target_period = _resolve_analysis_target_period(ctx, df, t_series_col)

    cur_row = df.loc[df[t_series_col] == target_period]
    if cur_row.empty:
        cur_row = df[df[t_series_col] <= target_period].tail(1)
    if cur_row.empty:
        return None

    current_ts = pd.to_datetime(cur_row[t_series_col].iloc[0], errors="coerce")
    prev_row = df[df[t_series_col] < cur_row[t_series_col].iloc[0]].tail(1)
    previous_ts = pd.to_datetime(prev_row[t_series_col].iloc[0], errors="coerce") if not prev_row.empty else None

    return df, t_series_col, current_ts, cur_row, previous_ts, prev_row


#: Above this many series, per-series aggregates would crowd out the rest of
#: stats_hint, so the frame is described instead of enumerated. Sized to clear
#: the retail fleet -- two supply companies x eight end-user categories -- so a
#: broad tariff question still gets every category enumerated rather than an
#: apology, which is what the domain owner asked for on 2026-08-15.
_MAX_ENUMERATED_SERIES = 20

#: Time columns split a series along its own axis rather than into separate
#: series, so they are never series keys.
_TIME_COLUMN_NAMES = frozenset(
    {"date", "day", "week", "month", "quarter", "year", "period", "time", "timestamp"}
)


def _is_administered_price_frame(df) -> bool:
    """Whether the frame holds regulator-set prices rather than market ones.

    Transmission, distribution and supply tariffs are approved by GNERC for a
    regulatory period and are identical in every month of it. Seasonal
    decomposition of such a series measures the revision calendar, not
    seasonality, so it is suppressed rather than reported.

    Detected from the frame's own columns so it holds for any frame carrying
    these tariffs, not only the one the retail tool builds.
    """
    if df is None or getattr(df, "empty", True):
        return False
    from agent.tools.end_user_price_tools import COMPONENT_COLUMNS, NET_TOTAL_COLUMN

    present = set(df.columns)
    if present & ({NET_TOTAL_COLUMN} | set(COMPONENT_COLUMNS)):
        return True

    # The same tariffs also arrive under LLM-authored column names when the
    # typed tool did not run -- "regulated_final_price_gel_per_kwh",
    # "distribution_tariff_gel_kwh" and so on. Matching only the tool's exact
    # names let seasonality through on precisely the fallback path where the
    # answer is already least controlled (2026-08-15). Recognise the shape:
    # a per-kWh column naming one of the administered components.
    lowered = [str(col).lower() for col in present]
    per_kwh = [c for c in lowered if "kwh" in c]
    return any(
        any(token in col for token in ("transmission", "distribution", "supply", "final_price"))
        for col in per_kwh
    )


def _time_column(df):
    """The frame's time axis, or None. Used to order a series before measuring
    change across it -- an unordered first/last pair measures nothing."""
    import pandas as _pd

    for col in df.columns:
        if _pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if str(col).lower() in _TIME_COLUMN_NAMES:
            return col
    return None


def _series_growth(group, col: str, time_col) -> str:
    """First-to-last change for one series, computed here rather than by the LLM.

    A model asked to characterise a trend computes its own CAGR from the
    preview rows, produces a number that appears nowhere in the corpus, and
    the strict-numeric grounding gate strips the claim -- which is how a
    1,708-character answer shipped as 409 characters on 2026-08-15. Serialising
    the figure makes it quotable.

    Returns "" when the series is too short or the basis would be undefined,
    because a growth rate off a zero or single-point base is not a fact.
    """
    if time_col is None or time_col not in group.columns:
        return ""

    ordered = group.sort_values(time_col)
    values = ordered[col].dropna()
    if len(values) < 2:
        return ""

    first = float(values.iloc[0])
    last = float(values.iloc[-1])
    if first == 0:
        return ""
    if first == last:
        # No movement to report. A flat regulated tariff printing "+0.0% cagr"
        # is noise, and these lines are repeated once per series.
        return ""

    total_change_pct = (last / first - 1.0) * 100.0

    # Annualise only when the span is known and at least a year; below that a
    # CAGR extrapolates noise into a headline figure.
    import pandas as _pd

    detail = f" change_first_to_last={total_change_pct:+.1f}%"
    try:
        start = _pd.to_datetime(ordered[time_col].iloc[0])
        end = _pd.to_datetime(ordered[time_col].iloc[-1])
        years = (end - start).days / 365.25
    except (TypeError, ValueError):
        return detail

    if years >= 1.0 and first > 0 and last > 0:
        cagr_pct = ((last / first) ** (1.0 / years) - 1.0) * 100.0
        detail += f" cagr={cagr_pct:+.1f}%/yr({years:.1f}yr)"
    return detail


def _component_share_line(group) -> str:
    """Each tariff component as a percentage of the final price.

    "Distribution is 37% of the bill" is the natural thing to say about a
    stack, and the model says it whether or not the figure exists in the
    corpus -- so strict-numeric grounding strips the claim and the answer
    ships gutted. On 2026-08-15 the same six tokens
    (37, 48, 74, 86, 111, 124) were rejected on two consecutive runs.
    Computing the shares here makes them quotable.

    Returns "" for a frame that is not a component stack.
    """
    from agent.tools.end_user_price_tools import COMPONENT_COLUMNS, NET_TOTAL_COLUMN

    if NET_TOTAL_COLUMN not in group.columns:
        return ""
    if not set(COMPONENT_COLUMNS) <= set(group.columns):
        return ""

    total = group[NET_TOTAL_COLUMN].dropna()
    if total.empty or float(total.mean()) == 0:
        return ""
    total_mean = float(total.mean())

    parts = []
    for column in COMPONENT_COLUMNS:
        values = group[column].dropna()
        if values.empty:
            continue
        share = float(values.mean()) / total_mean * 100.0
        parts.append(f"{column.replace('_tariff_gel_kwh', '')}={share:.1f}%")
    if not parts:
        return ""
    return "  share of final price: " + " ".join(parts)


def _series_key_columns(df, numeric_cols) -> tuple:
    """Columns that split ``df`` into series which must not be pooled.

    Returns ``(columns, series_count)``; an empty column list means the frame
    is a single series and pooled aggregates are legitimate.

    Redundant labels are dropped: ``category_label`` mirrors ``category``
    one-for-one, so adding it multiplies nothing and only lengthens the scope
    prefix. A column is kept only when it actually increases the series count.
    """
    import pandas as _pd

    candidates = []
    for col in df.columns:
        if col in numeric_cols:
            continue
        values = df[col]
        if _pd.api.types.is_datetime64_any_dtype(values) or _pd.api.types.is_numeric_dtype(
            values
        ):
            continue
        name = str(col).lower()
        if name in _TIME_COLUMN_NAMES or name == "id" or name.endswith("_id"):
            continue
        distinct = values.nunique(dropna=False)
        if distinct <= 1:
            continue
        candidates.append((col, distinct))

    selected: list = []
    series_count = 1
    for col, _distinct in sorted(candidates, key=lambda item: -item[1]):
        trial = selected + [col]
        trial_count = df.groupby(trial, dropna=False).ngroups
        if trial_count > series_count:
            selected = trial
            series_count = trial_count

    return selected, series_count


def _append_column_aggregates(ctx: QueryContext) -> None:
    """Append numeric column aggregates to stats_hint.

    Uses ctx.df directly (original column names, not labels) so we bypass
    the quick_stats labeling issue where "date" → "Period (Year-Month-Day)"
    causes date-column detection to fail.

    Gives the LLM pre-computed sums/means/ranges so it can reference them
    instead of doing row-by-row arithmetic — reducing both response time
    and grounding false positives (aggregates enter the grounding corpus
    via stats_hint).
    """
    if ctx.df is None or ctx.df.empty:
        return
    numeric_cols = ctx.df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return

    from analysis.stats import is_intensive_metric
    from context import COLUMN_LABELS

    series_cols, series_count = _series_key_columns(ctx.df, numeric_cols)
    time_col = _time_column(ctx.df)

    def _describe(values, col: str) -> str:
        """One aggregate line body for a numeric series."""
        # A series that never moves is fully described by its one value.
        # Regulated tariffs hold flat between revisions, so this is common and
        # the four-statistic form is pure repetition.
        if values.min() == values.max():
            return f"constant {values.min():.4f} over {len(values)} periods"

        # Never expose a SUM for intensive (per-unit) columns like prices — a
        # summed per-MWh price is meaningless and gets misread as a level.
        # Space-separated rather than comma-separated: at 16 series x 8 value
        # columns the separators alone cost a kilobyte of a prompt that runs
        # near its budget on exactly these questions.
        body = (
            f"mean={values.mean():.4f} min={values.min():.4f} "
            f"max={values.max():.4f} n={len(values)}"
        )
        if is_intensive_metric(col):
            return body
        return f"sum={values.sum():.4f} " + body

    lines = [f"\n--- Column Aggregates ({len(ctx.df)} rows) ---"]

    if not series_cols:
        for col in numeric_cols:
            values = ctx.df[col].dropna()
            if values.empty:
                continue
            lines.append(f"{COLUMN_LABELS.get(col, col)}: {_describe(values, col)}")
        # A single-series frame is exactly what a scoped retail question
        # produces, so it needs the component shares just as much.
        shares = _component_share_line(ctx.df)
        if shares:
            lines.append(shares.strip())
    else:
        # The frame holds several distinct series. Pooling them produces a
        # figure that matches no series -- an "average tariff" across two
        # suppliers and eight customer categories is not a price anyone pays,
        # and stats_hint feeds the grounding corpus, so the answer quotes it
        # as though it were a level.
        dimensions = "/".join(str(c) for c in series_cols)
        lines.append(
            f"Frame holds {series_count} distinct series by {dimensions}. "
            "Figures below are per series; do not average across them."
        )
        if series_count <= _MAX_ENUMERATED_SERIES:
            # One block per series: the scope is stated once as a header rather
            # than repeated on every metric line, and column names are used raw
            # because they already carry their unit. At 16 series that is the
            # difference between roughly 8 KB and 4 KB of a summarizer prompt
            # that runs near its budget on retail questions.
            for keys, group in ctx.df.groupby(series_cols, dropna=False, sort=True):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                scope = ", ".join(f"{c}={k}" for c, k in zip(series_cols, keys))
                block = []
                for col in numeric_cols:
                    values = group[col].dropna()
                    if values.empty:
                        continue
                    growth = _series_growth(group, col, time_col)
                    block.append(f"  {col}: {_describe(values, col)}{growth}")
                shares = _component_share_line(group)
                if shares:
                    block.append(shares)
                if block:
                    lines.append(f"[{scope}]")
                    lines.extend(block)
        else:
            # Too many series to enumerate is still not a licence to pool them.
            for col in numeric_cols:
                values = ctx.df[col].dropna()
                if values.empty:
                    continue
                label = COLUMN_LABELS.get(col, col)
                lines.append(
                    f"{label}: spans {series_count} series; no pooled average is "
                    f"reported. Range across all series: min={values.min():.4f}, "
                    f"max={values.max():.4f}, count={len(values)}. Quote per-series "
                    "values from the data preview."
                )

    if len(lines) > 1:
        ctx.stats_hint += "\n".join(lines)
        log.info(
            "Added column aggregates to stats_hint for %d numeric columns "
            "(series=%d by %s)",
            len(numeric_cols),
            series_count,
            "/".join(str(c) for c in series_cols) or "none",
        )


#: The two columns that make a frame a make-or-buy comparison. Both must be
#: present: the block compares them, and either alone is a different question.
from agent.tools.end_user_price_tools import (  # noqa: E402 -- single authority for the column names
    MAKE_OR_BUY_BENCHMARK_COLUMN as _MAKE_OR_BUY_BENCHMARK_COLUMN,
)
from agent.tools.end_user_price_tools import (  # noqa: E402
    MAKE_OR_BUY_TARIFF_COLUMN as _MAKE_OR_BUY_TARIFF_COLUMN,
)

#: Rows this block may enumerate before it stops naming individual series.
#: 8 series x 6 years is ~48 lines and ~6 KB on an 11.7 KB stats_hint, which
#: fits. _MAX_ENUMERATED_SERIES (20) would allow 120 lines (~15 KB) in a prompt
#: that already runs near its budget on exactly these questions, so this block
#: is capped on emitted ROWS rather than on series.
_MAX_ANNUAL_COMPARISON_ROWS = 60

_MONTH_ABBR = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

_ANNUAL_COMPARISON_HEADER = "--- ANNUAL MAKE-OR-BUY COMPARISON ---"


def _annual_comparison_verdict(spread: float) -> str:
    """Which side sat lower, at the precision the block actually reports.

    Rounded before comparing so a float artefact in the eighth decimal cannot
    be reported as a verdict against a printed spread of 0.0000.
    """
    rounded = round(spread, 4)
    if rounded == 0:
        return "level"
    return "regulated cheaper" if rounded < 0 else "wholesale cheaper"


def _pin_make_or_buy_render_style(ctx: QueryContext) -> None:
    """A make-or-buy answer is written, not rendered.

    On 2026-08-17 the same question came back once as ``deterministic`` and once
    as ``narrative``; the deterministic run produced the worse answer. The
    deterministic renderer emits values, and this answer's substance is the
    caveats around them -- irreversibility, the seasonal/unweighted benchmark,
    the consumer's load shape, the regulatory-cycle true-up. None of those
    survive a value renderer.

    The system already detected the mismatch and only logged it: that run
    carried ``Plan validation: render_style=DETERMINISTIC but plan has 1
    narrative-augmentation step(s)``. This promotes that observation into the
    decision.

    Same override idiom, and the same authoritative-analysis guard, as the
    uncorrectable-evidence-gap degrade in ``agent/evidence_finalizer.py``.
    Deliberately narrow: keyed on the benchmark columns, so a plain retail
    tariff series still renders deterministically.
    """
    if ctx.df is None or ctx.df.empty:
        return
    if not {_MAKE_OR_BUY_TARIFF_COLUMN, _MAKE_OR_BUY_BENCHMARK_COLUMN} <= set(ctx.df.columns):
        return
    if not ctx.has_authoritative_question_analysis:
        return
    if ctx.question_analysis.render_style == RenderStyle.NARRATIVE:
        return

    log.info(
        "Make-or-buy frame: pinning render_style %s -> narrative",
        getattr(ctx.question_analysis.render_style, "value", None),
    )
    ctx.question_analysis.render_style = RenderStyle.NARRATIVE


def _append_annual_comparison(ctx: QueryContext) -> None:
    """Per-year regulated-vs-wholesale comparison, one line per series per year.

    ``_append_column_aggregates`` reports one mean per series over the WHOLE
    span. For a make-or-buy question that is the wrong grain: a 2021-2026 mean
    spread averages away the year-to-year sign flips the question is about --
    on the domain owner's own reading, 2022 sat regulated-cheaper and 2024
    wholesale-cheaper, and a single mean shows neither.

    Emitted into ``stats_hint`` rather than the preview because the preview is
    row-compacted twice (528 -> 124 -> 60 rows on the 2026-08-16 trace, which
    dropped 2022-2025 entirely), while ``stats_hint`` is compacted by whole
    block at a priority this section is registered for.

    Both unit renderings are printed for every value: the grounding gate
    tokenises the corpus and ``_add_rounded_source_variants`` rounds a token but
    never derives a x1000 form, so a corpus holding only 0.1450 cannot ground
    the "145 GEL/MWh" the comparison is actually discussed in.
    """
    import pandas as _pd

    if ctx.df is None or ctx.df.empty:
        return
    df = ctx.df
    if not {_MAKE_OR_BUY_TARIFF_COLUMN, _MAKE_OR_BUY_BENCHMARK_COLUMN} <= set(df.columns):
        return
    time_col = _time_column(df)
    if time_col is None:
        return

    # Coverage is counted on PAIRED months only. The benchmark reaches the frame
    # through a LEFT JOIN on price_with_usd, so a month can carry a tariff and no
    # benchmark; averaging the tariff over twelve months against a benchmark over
    # six would compare two different periods and call it a spread.
    paired = df.dropna(
        subset=[_MAKE_OR_BUY_TARIFF_COLUMN, _MAKE_OR_BUY_BENCHMARK_COLUMN]
    ).copy()
    if paired.empty:
        return
    periods = _pd.to_datetime(paired[time_col], errors="coerce")
    paired = paired.loc[periods.notna()].copy()
    if paired.empty:
        return
    periods = periods.loc[paired.index]
    paired["__year"] = periods.dt.year.astype(int)
    paired["__month"] = periods.dt.month.astype(int)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    series_cols, series_count = _series_key_columns(df, numeric_cols)
    years = sorted(paired["__year"].unique())
    if not years:
        return

    # A load shape the QUESTION supplied, never one inferred. Present only when
    # the consumer stated their monthly consumption.
    profile = None
    if ctx.has_authoritative_question_analysis:
        profile = ctx.question_analysis.analysis_requirements.monthly_consumption or None

    # State the span explicitly. The summarizer answers the analyzer's canonical
    # query, which on 2026-08-17 named a single month on a dateless question, and
    # the answer was titled for that month while six years sat in this block.
    # A grounded statement of what the comparison covers gives it a basis for
    # saying so.
    _span = (
        f"{periods.min():%Y-%m}"
        f" to {periods.max():%Y-%m}"
    )
    lines = [
        f"\n{_ANNUAL_COMPARISON_HEADER}",
        f"This comparison covers {_span} — every period below, not any single "
        "month named in the question.",
        "Regulated supply tariff vs like-for-like wholesale benchmark (balancing "
        "price + guaranteed capacity fee + ESCO service fee), averaged per calendar "
        "year. Figures are per series; never average across them. A PARTIAL year is "
        "computed only from the months named: the wholesale side is seasonal and the "
        "tariff is not, so a partial year is not comparable like-for-like with a full "
        "one. Spread is tariff minus benchmark, so a negative spread means the "
        "regulated side sat below it.",
        "The annual benchmark is an UNWEIGHTED mean of its months. The wholesale "
        "side is seasonal -- summer months are hydro-dominant and cost less -- so it "
        "equals what a consumer actually pays only if their consumption is flat "
        "across the year: a summer-heavy consumer pays less than it shows, a "
        "winter-heavy one more. The seasonal split on each line is the size of that "
        "effect. The regulated stack is administered and flat, so its mean IS its "
        "per-kWh price and is never split by season.",
    ]

    def _measure(group):
        """(tariff mean, benchmark mean, spread, sorted months) for one year."""
        months = sorted(int(m) for m in group["__month"].unique())
        tariff = float(group[_MAKE_OR_BUY_TARIFF_COLUMN].mean())
        benchmark = float(group[_MAKE_OR_BUY_BENCHMARK_COLUMN].mean())
        return tariff, benchmark, tariff - benchmark, months

    def _seasonal_benchmark(group) -> str:
        """Summer and winter means of the WHOLESALE side only.

        The tariff is administered and flat, so splitting it would invite exactly
        the summer-versus-winter comparison the retail rules forbid for
        administered prices. The benchmark split is what tells a reader how much
        their own consumption profile can move the answer: it is the difference
        between paying the summer price and paying the winter one.
        """
        from config import SUMMER_MONTHS

        is_summer = group["__month"].isin(SUMMER_MONTHS)
        parts = []
        for label, values in (
            ("summer", group.loc[is_summer, _MAKE_OR_BUY_BENCHMARK_COLUMN].dropna()),
            ("winter", group.loc[~is_summer, _MAKE_OR_BUY_BENCHMARK_COLUMN].dropna()),
        ):
            # A window with no months of a season has no mean for it. Emitting one
            # anyway would be inventing a figure.
            if values.empty:
                continue
            mean = float(values.mean())
            parts.append(f"{label}={mean:.4f} ({mean * 1000:.1f})")
        return f" | benchmark by season: {' '.join(parts)}" if parts else ""

    def _weighted_benchmark(group, tariff: float) -> str:
        """The benchmark weighted by the consumer's own monthly consumption.

        Computed here rather than left to the model: a weighted mean the model
        works out appears in no row of the corpus, so the provenance gate strips
        it. Only relative weights matter, so the profile may be stated in kWh,
        MWh or shares and the result is identical.

        The benchmark is collapsed to one value per month first, so the weighting
        is unaffected by how many rows a month happens to have.
        """
        if not profile:
            return ""
        per_month = group.groupby("__month")[_MAKE_OR_BUY_BENCHMARK_COLUMN].mean()
        pairs = [
            (float(profile[month]), float(value))
            for month, value in per_month.items()
            if month in profile and _pd.notna(value) and profile[month] > 0
        ]
        if not pairs:
            return ""
        total = sum(weight for weight, _ in pairs)
        if total <= 0:
            return ""
        weighted = sum(weight * value for weight, value in pairs) / total
        weighted_spread = tariff - weighted
        return (
            f" | consumption-weighted={weighted:.4f} ({weighted * 1000:.1f}) "
            f"over {len(pairs)}/12 months, "
            f"weighted spread={weighted_spread:+.4f} ({weighted_spread * 1000:+.1f}) "
            f"{_annual_comparison_verdict(weighted_spread)}"
        )

    def _year_line(year: int, group) -> str:
        tariff, benchmark, spread, months = _measure(group)
        full = len(months) == 12
        span = "" if full else f" ({_MONTH_ABBR[months[0] - 1]}-{_MONTH_ABBR[months[-1] - 1]})"
        return (
            f"  {year} {'FULL   ' if full else 'PARTIAL'} {len(months)}/12{span}: "
            f"supply={tariff:.4f} GEL/kWh ({tariff * 1000:.1f} GEL/MWh) "
            f"benchmark={benchmark:.4f} ({benchmark * 1000:.1f}) "
            f"spread={spread:+.4f} ({spread * 1000:+.1f}) "
            f"{_annual_comparison_verdict(spread)}"
            f"{_seasonal_benchmark(group)}"
            f"{_weighted_benchmark(group, tariff)}"
        )

    # Too many series to name is not a licence to pool them: report how the
    # verdict split across series in each year and ask for a narrower scope.
    if series_cols and series_count * len(years) > _MAX_ANNUAL_COMPARISON_ROWS:
        lines.append(
            f"Frame holds {series_count} series over {len(years)} years, above the "
            "enumeration budget, so per-series detail is omitted. Name one company "
            "and one customer category to get it."
        )
        for year in years:
            verdicts = [
                _annual_comparison_verdict(_measure(group)[2])
                for _keys, group in paired[paired["__year"] == year].groupby(
                    series_cols, dropna=False, sort=True
                )
            ]
            total = len(verdicts)
            lines.append(
                f"  {year}: regulated cheaper in {verdicts.count('regulated cheaper')} "
                f"of {total}, wholesale cheaper in {verdicts.count('wholesale cheaper')} "
                f"of {total}."
            )
        ctx.stats_hint += "\n".join(lines)
        log.info(
            "Added annual make-or-buy comparison to stats_hint "
            "(series=%d years=%d, tally only)",
            series_count,
            len(years),
        )
        return

    groups = (
        paired.groupby(series_cols, dropna=False, sort=True)
        if series_cols
        else [((), paired)]
    )
    for keys, series_frame in groups:
        if series_cols:
            if not isinstance(keys, tuple):
                keys = (keys,)
            lines.append(
                "[" + ", ".join(f"{c}={k}" for c, k in zip(series_cols, keys)) + "]"
            )
        full_year_verdicts = []
        for year, year_frame in series_frame.groupby("__year", sort=True):
            lines.append(_year_line(int(year), year_frame))
            if year_frame["__month"].nunique() == 12:
                full_year_verdicts.append(
                    _annual_comparison_verdict(_measure(year_frame)[2])
                )
        # Full years only: a six-month stub must not swing the headline.
        lines.append(
            f"  Full years: {len(full_year_verdicts)}; "
            f"regulated cheaper in {full_year_verdicts.count('regulated cheaper')}, "
            f"wholesale cheaper in {full_year_verdicts.count('wholesale cheaper')}."
        )

    ctx.stats_hint += "\n".join(lines)
    log.info(
        "Added annual make-or-buy comparison to stats_hint (series=%d years=%d)",
        series_count,
        len(years),
    )


def _add_correlation_target_levels(ctx: QueryContext) -> None:
    """Serialize each correlation target's current & previous LEVEL to stats_hint.

    The correlation matrix exposes coefficients and ``_add_column_aggregates``
    exposes min/mean/max, but a "why did X change" answer cites the actual
    current and previous LEVELS of the driven metric (e.g. this month's
    balancing price vs last month's). Those temporal levels otherwise live only
    in the raw frame — and were absent as labeled facts when why-context signal
    extraction returned null (prod trace span-7b62…), so the summarizer had no
    grounded price level to cite. Emitting them as labeled stats makes the
    levels visible to the summarizer and grounded via stats_hint. Additive and
    computed from real frame values, so it cannot introduce ungrounded numbers.
    """
    if ctx.df is None or ctx.df.empty or not ctx.correlation_results:
        return
    time_col = _find_time_series_column(ctx.df)
    if not time_col or time_col not in ctx.df.columns:
        return
    frame = ctx.df.copy()
    frame[time_col] = normalize_period_series(frame[time_col])
    frame = frame.dropna(subset=[time_col]).sort_values(time_col)
    if frame.empty:
        return

    from context import COLUMN_LABELS

    def _fmt_period(value: Any) -> str:
        try:
            return pd.Timestamp(value).strftime("%Y-%m")
        except (ValueError, TypeError):
            return str(value)

    lines: list[str] = []
    for target in ctx.correlation_results:
        if target not in frame.columns:
            continue
        series = pd.to_numeric(frame[target], errors="coerce")
        mask = series.notna()
        if not mask.any():
            continue
        values = series[mask].tolist()
        periods = frame.loc[mask, time_col].tolist()
        label = COLUMN_LABELS.get(target, target)
        parts = [f"latest={values[-1]:.4f} ({_fmt_period(periods[-1])})"]
        if len(values) >= 2:
            parts.append(f"previous={values[-2]:.4f} ({_fmt_period(periods[-2])})")
        lines.append(f"{label}: " + ", ".join(parts))

    if lines:
        ctx.stats_hint += "\n\n--- SERIES LEVELS ---\n" + "\n".join(lines)
        log.info("Added correlation target levels to stats_hint for %d targets", len(lines))


# Scenario metric registry keys (kept as strings to mirror METRIC_REGISTRY).
# Scenario math operates on the whole series, so these requests do not need
# the MoM/YoY current/previous row prep and must survive when
# `_prepare_timeseries_rows()` fails to resolve a target period.
_SCENARIO_METRIC_NAME_STRINGS = frozenset({
    "scenario_scale",
    "scenario_offset",
    "scenario_payoff",
})


def _has_active_scenario_request(ctx: QueryContext) -> bool:
    """Return True when any active derived-metric request is a scenario metric."""
    try:
        return any(
            str(req.get("metric_name", "")) in _SCENARIO_METRIC_NAME_STRINGS
            for req in _active_analysis_requests(ctx)
        )
    except Exception:
        return False


# Answer shapes whose prose reports change across periods. EXPLANATION is
# absent on purpose: _build_why_context owns its full enrichment path and the
# two are mutually exclusive at the call site.
_DERIVED_EVIDENCE_ANSWER_KINDS = frozenset({
    AnswerKind.COMPARISON,
    AnswerKind.TIMESERIES,
})


def _needs_standalone_analysis(ctx: QueryContext) -> bool:
    """Return True when derived metrics should be computed outside why-mode."""
    # These answer shapes state period-over-period change, so their deltas are
    # the substance of the answer rather than an enrichment. The analyzer can
    # classify such a query light with no derived_metrics (traces
    # span-e29376193b14, span-9b42bf97); enrichment was skipped,
    # ctx.analysis_evidence stayed empty, and the summarizer computed the
    # change itself — reporting 17.8 where the rows give 17.7432, which Stage 4
    # then had no computed value to check against. Keyed on the answer shape
    # rather than on analysis_mode so the two cannot disagree, and covering
    # both kinds because the analyzer returns them interchangeably for the same
    # question. A single-period frame simply yields no MoM row and drops out.
    if ctx.effective_answer_kind in _DERIVED_EVIDENCE_ANSWER_KINDS:
        return True
    qa = ctx.question_analysis if ctx.has_authoritative_question_analysis else None
    if qa is not None:
        if qa.analysis_requirements.derived_metrics:
            return True
        if qa.classification.analysis_mode.value == "analyst":
            return True
    # Fallback: heuristic mode detection still triggers analysis
    # even when question_analysis failed validation.
    if ctx.mode == "analyst":
        return True
    # Scenario fallback requests (heuristic scenario extraction) must also
    # trigger standalone enrichment so scenario answers survive when the
    # analyzer produced no structured derived_metrics.
    if _has_active_scenario_request(ctx):
        return True
    return False


def _build_standalone_analysis_evidence(ctx: QueryContext) -> None:
    """Compute derived metrics (MoM/YoY/scenario) for non-why analyst-mode queries.

    Populates ``ctx.analysis_evidence`` and appends the evidence block to
    ``ctx.stats_hint`` so that computed values enter the grounding corpus.

    Scenario metrics operate on the whole series and do not require
    MoM/YoY current/previous row prep. When ``_prepare_timeseries_rows()``
    cannot resolve a target period (e.g. no explicit year in the query,
    or the DataFrame lacks a recognised time column), we still run scenario
    dispatch against the full frame so payoff / scale / offset answers
    do not silently drop.
    """
    setup = _prepare_timeseries_rows(ctx)
    if setup is not None:
        df, time_col, current_ts, current_row, previous_ts, previous_row = setup
    elif _has_active_scenario_request(ctx) and ctx.df is not None and not ctx.df.empty:
        # Degraded fallback for scenario-only enrichment: no current/previous
        # rows, but the scenario compute function only needs `df` and
        # `time_col`. MoM/YoY requests in this mode will return None
        # gracefully and be dropped from the evidence rows.
        df = ctx.df.copy()
        time_col = _find_time_series_column(df) or ""
        if time_col and time_col in df.columns:
            df[time_col] = normalize_period_series(df[time_col])
            df = df.dropna(subset=[time_col]).sort_values(time_col)
        current_ts = None
        current_row = pd.DataFrame()
        previous_ts = None
        previous_row = pd.DataFrame()
    else:
        return
    evidence_df = _build_requested_analysis_evidence(
        ctx, df, time_col, current_ts, current_row,
        previous_ts, previous_row,
        cur_shares={}, prev_shares={},
    )
    if evidence_df.empty:
        return
    ctx.analysis_evidence = evidence_df.to_dict(orient="records")
    ctx.stats_hint += (
        "\n\n--- DERIVED ANALYSIS EVIDENCE (TOP 12) ---\n"
        + json.dumps(ctx.analysis_evidence[:12], default=str, indent=2)
    )
    # Stamp provenance so the grounding corpus includes derived values.
    stamp_provenance(
        ctx,
        list(evidence_df.columns),
        [tuple(r) for r in evidence_df.itertuples(index=False, name=None)],
        source=str(ctx.provenance_source or "sql"),
        query_hash=sql_query_hash(f"{ctx.query}|analysis_evidence"),
    )
    log.info(
        "Standalone analysis evidence (%d records) attached to stats_hint.",
        len(ctx.analysis_evidence),
    )


def _format_regulated_plant_sales_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Normalize regulated plant-sales rows for compact prompt inclusion."""
    if df is None or df.empty:
        return []

    working = df.copy()
    if "date" in working.columns:
        working["date"] = pd.to_datetime(working["date"], errors="coerce")
    sort_cols = [c for c in ["date", "regulated_group", "balancing_quantity", "plant"] if c in working.columns]
    if sort_cols:
        ascending = [False if c == "balancing_quantity" else True for c in sort_cols]
        working = working.sort_values(sort_cols, ascending=ascending)

    records: list[dict[str, Any]] = []
    for row in working.to_dict(orient="records"):
        record = {
            "regulated_group": row.get("regulated_group"),
            "plant": row.get("plant"),
            "entity_code": row.get("entity_code"),
        }
        if row.get("date") is not None and not pd.isna(row.get("date")):
            record["date"] = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
        for field in (
            "balancing_quantity",
            "tariff_gel",
            "tariff_usd",
            "share_of_total_balancing",
            "share_within_group",
        ):
            value = row.get(field)
            if value is None or pd.isna(value):
                continue
            record[field] = round(float(value), 6)
        records.append(record)
    return records


# Why-context assembly adds comparison drivers, historical bounds, and plant-level evidence to stats_hint.
def _build_why_context(ctx: QueryContext) -> None:
    """Build causal context for 'why' queries. Modifies ctx.stats_hint."""
    why_ctx: Dict[str, Any] = {"notes": [], "signals": {}}

    t_series_col = _find_time_series_column(ctx.df)
    if not t_series_col:
        return

    df = ctx.df.copy()
    df[t_series_col] = normalize_period_series(df[t_series_col])
    df = df.dropna(subset=[t_series_col]).sort_values(t_series_col)

    target_period = _resolve_analysis_target_period(ctx, df, t_series_col)

    cur_row = df.loc[df[t_series_col] == target_period]
    if cur_row.empty:
        cur_row = df[df[t_series_col] <= target_period].tail(1)

    if cur_row.empty:
        log.warning("No data found for target period in 'why' analysis")
        return

    prev_row = df[df[t_series_col] < cur_row[t_series_col].iloc[0]].tail(1)
    prev_ts = pd.to_datetime(prev_row[t_series_col].iloc[0], errors="coerce") if not prev_row.empty else None

    def _get_val(row, cols_):
        if row.empty:
            return None
        for c in cols_:
            if c in row.columns:
                val = row[c].iloc[0] if len(row) > 0 else None
                if val is not None and pd.notna(val):
                    try:
                        return float(val)
                    except (ValueError, TypeError):
                        continue
        return None

    cur_gel = _get_val(cur_row, _metric_aliases("p_bal_gel"))
    prev_gel = _get_val(prev_row, _metric_aliases("p_bal_gel")) if not prev_row.empty else None
    cur_usd = _get_val(cur_row, _metric_aliases("p_bal_usd"))
    prev_usd = _get_val(prev_row, _metric_aliases("p_bal_usd")) if not prev_row.empty else None
    cur_xrate = _get_val(cur_row, _metric_aliases("xrate"))
    prev_xrate = _get_val(prev_row, _metric_aliases("xrate")) if not prev_row.empty else None

    target_ts = pd.to_datetime(cur_row[t_series_col].iloc[0], errors="coerce") if not cur_row.empty else None

    # YoY: same month from the previous year
    yoy_row = _find_yoy_row(df, t_series_col, target_ts)
    yoy_gel = _get_val(yoy_row, _metric_aliases("p_bal_gel")) if not yoy_row.empty else None
    yoy_usd = _get_val(yoy_row, _metric_aliases("p_bal_usd")) if not yoy_row.empty else None
    yoy_xrate = _get_val(yoy_row, _metric_aliases("xrate")) if not yoy_row.empty else None

    canonical_query = str(
        getattr(getattr(ctx, "question_analysis", None), "canonical_query_en", "")
        or ""
    )
    seasonal_comparison = _query_requests_seasonal_comparison(
        f"{ctx.query} {canonical_query}"
    )
    # Same-month history is meaningful only when the request is explicitly
    # seasonal/YoY. General explanations use trend landmarks instead.
    historical_rows = (
        _find_historical_month_rows(
            df,
            t_series_col,
            target_ts,
            lookback_years=5,
        )
        if seasonal_comparison
        else pd.DataFrame()
    )

    # Focus periods for anchored explanation charts: the same periods the
    # narrative cites (same month across prior years, previous month, anchor)
    # in chronological order. Consumed by dispatch_derived_chart so the chart
    # shows the comparison the answer talks about instead of the whole
    # derived-metrics fetch window (2026-07-10 report).
    focus_periods: list[pd.Timestamp] = []
    if not historical_rows.empty:
        focus_periods.extend(pd.to_datetime(historical_rows[t_series_col]).tolist())
    else:
        preferred_value_columns = [
            *[column for column in _metric_aliases("p_bal_gel") if column in df.columns],
            *[column for column in _metric_aliases("p_bal_usd") if column in df.columns],
            *[
                column
                for column in df.select_dtypes(include="number").columns
                if column != t_series_col
            ],
        ]
        focus_periods.extend(
            _semantic_focus_periods(
                df,
                t_series_col,
                target_ts,
                list(dict.fromkeys(preferred_value_columns)),
            )
        )
    for candidate_ts in (prev_ts, target_ts):
        if candidate_ts is not None and not pd.isna(candidate_ts):
            focus_periods.append(pd.to_datetime(candidate_ts))
    ctx.why_chart_periods = sorted({ts.normalize() for ts in focus_periods})

    regulated_plant_sales_df = pd.DataFrame()
    regulated_plant_sales_block: dict[str, Any] = {}

    if target_ts is not None:
        plant_window = [ts for ts in [prev_ts, target_ts] if ts is not None]
        if plant_window:
            try:
                with database_connection(ENGINE, operation="scenario_enrichment", read_only=True) as conn:
                    regulated_plant_sales_df = compute_regulated_plant_sales(
                        conn,
                        start_date=min(plant_window).strftime("%Y-%m-%d"),
                        end_date=max(plant_window).strftime("%Y-%m-%d"),
                    )
            except Exception as plant_err:
                log.warning("Regulated plant sales evidence build failed: %s", plant_err)

    if not regulated_plant_sales_df.empty:
        regulated_plant_sales_df = regulated_plant_sales_df.copy()
        regulated_plant_sales_df["date"] = pd.to_datetime(regulated_plant_sales_df["date"], errors="coerce")
        current_plants = regulated_plant_sales_df[
            regulated_plant_sales_df["date"].dt.to_period("M") == target_ts.to_period("M")
        ] if target_ts is not None else pd.DataFrame()
        previous_plants = regulated_plant_sales_df[
            regulated_plant_sales_df["date"].dt.to_period("M") == prev_ts.to_period("M")
        ] if prev_ts is not None else pd.DataFrame()
        if not current_plants.empty:
            regulated_plant_sales_block["current_period"] = _format_regulated_plant_sales_records(current_plants)
        if not previous_plants.empty:
            regulated_plant_sales_block["previous_period"] = _format_regulated_plant_sales_records(previous_plants)

    share_cols = [c for c in df.columns if c.startswith("share_")]
    cur_shares: dict[str, float] = {}
    prev_shares: dict[str, float] = {}
    yoy_shares: dict[str, float] = {}

    def _populate_from_frame(frame, dest):
        if frame is None or frame.empty:
            return
        for col in share_cols:
            if col in frame.columns and not frame[col].empty:
                val = frame[col].iloc[0]
                if pd.notna(val):
                    try:
                        dest[col] = float(val)
                    except (ValueError, TypeError):
                        continue

    if share_cols:
        _populate_from_frame(cur_row, cur_shares)
        if not prev_row.empty:
            _populate_from_frame(prev_row, prev_shares)
        if not yoy_row.empty:
            _populate_from_frame(yoy_row, yoy_shares)
    else:
        # Fall back to deterministic panel
        try:
            with database_connection(ENGINE, operation="regulated_sales_enrichment", read_only=True) as conn:
                share_panel = fetch_balancing_share_panel(conn)
        except Exception:
            share_panel = pd.DataFrame()

        if not share_panel.empty:
            share_panel = share_panel.copy()
            if "segment" in share_panel.columns:
                share_panel = share_panel[share_panel["segment"] == "balancing"]
            share_panel["date"] = pd.to_datetime(share_panel["date"], errors="coerce")
            share_panel = share_panel.dropna(subset=["date"]).sort_values("date")
            share_cols = [c for c in share_panel.columns if c.startswith("share_")]

            def _match_share_row(ts):
                if ts is None or pd.isna(ts):
                    return pd.DataFrame()
                ts = pd.to_datetime(ts)
                exact = share_panel[share_panel["date"] == ts]
                if not exact.empty:
                    return exact.tail(1)
                monthly = share_panel[share_panel["date"].dt.to_period("M") == ts.to_period("M")]
                if not monthly.empty:
                    return monthly.tail(1)
                earlier = share_panel[share_panel["date"] <= ts]
                if not earlier.empty:
                    return earlier.tail(1)
                return pd.DataFrame()

            share_cur = _match_share_row(target_ts)
            if share_cur.empty and not share_panel.empty:
                share_cur = share_panel.tail(1)
            if not share_cur.empty:
                for col in share_cols:
                    val = share_cur[col].iloc[0]
                    if pd.notna(val):
                        try:
                            cur_shares[col] = float(val)
                        except (ValueError, TypeError):
                            continue
                prev_cutoff = share_cur["date"].iloc[0]
                share_prev = share_panel[share_panel["date"] < prev_cutoff].tail(1)
                if share_prev.empty and target_ts is not None:
                    share_prev = share_panel[share_panel["date"] < target_ts].tail(1)
                if not share_prev.empty:
                    for col in share_cols:
                        val = share_prev[col].iloc[0]
                        if pd.notna(val):
                            try:
                                prev_shares[col] = float(val)
                            except (ValueError, TypeError):
                                continue
                # YoY shares from panel
                if target_ts is not None:
                    yoy_share_row = _match_share_row(target_ts - pd.DateOffset(years=1))
                    if not yoy_share_row.empty:
                        for col in share_cols:
                            val = yoy_share_row[col].iloc[0]
                            if pd.notna(val):
                                try:
                                    yoy_shares[col] = float(val)
                                except (ValueError, TypeError):
                                    continue

    deltas = {k: round(cur_shares.get(k, 0) - prev_shares.get(k, 0), 4) for k in cur_shares}

    why_ctx["signals"] = {
        "period": str(cur_row[t_series_col].iloc[0]) if not cur_row.empty else None,
        "p_bal_gel": {"cur": cur_gel, "prev": prev_gel, "yoy": yoy_gel},
        "p_bal_usd": {"cur": cur_usd, "prev": prev_usd, "yoy": yoy_usd},
        "xrate": {"cur": cur_xrate, "prev": prev_xrate, "yoy": yoy_xrate},
        "share_deltas": deltas,
    }

    if cur_shares:
        why_ctx["signals"]["share_snapshot"] = {k: round(v, 4) for k, v in cur_shares.items()}
    if prev_shares:
        why_ctx["signals"]["share_prev_snapshot"] = {k: round(v, 4) for k, v in prev_shares.items()}
    if yoy_shares:
        why_ctx["signals"]["share_yoy_snapshot"] = {k: round(v, 4) for k, v in yoy_shares.items()}

    # 5-year historical month stats
    historical_ctx = _build_historical_month_context(
        historical_rows, cur_row, t_series_col, _get_val,
    )
    if historical_ctx:
        why_ctx["signals"]["historical_month"] = historical_ctx

    if cur_shares:
        sorted_mix = sorted(cur_shares.items(), key=lambda kv: kv[1], reverse=True)
        mix_parts = []
        for key, value in sorted_mix[:5]:
            label = BALANCING_SHARE_METADATA.get(key, {}).get("label", key.replace("_", " "))
            mix_parts.append(f"{label} {value * 100:.1f}%")
        if mix_parts:
            why_ctx["notes"].append("Current balancing mix composition: " + ", ".join(mix_parts) + ".")

    share_notes = build_share_shift_notes(cur_shares, prev_shares)
    why_ctx["notes"].extend(share_notes)
    if regulated_plant_sales_block.get("current_period"):
        why_ctx["notes"].append(
            "Regulated plant sales detail is available for the focal month; use the named HPP/TPP sellers to explain the regulated source layer."
        )

    # YoY comparison note
    if yoy_gel is not None and cur_gel is not None:
        yoy_delta = cur_gel - yoy_gel
        direction = "higher" if yoy_delta > 0 else ("lower" if yoy_delta < 0 else "unchanged from")
        yoy_period = str(yoy_row[t_series_col].iloc[0]) if not yoy_row.empty else "same month last year"
        why_ctx["notes"].append(
            f"Year-over-year: balancing price is {direction} than {yoy_period} "
            f"({yoy_gel:.1f} \u2192 {cur_gel:.1f} GEL/MWh, {yoy_delta:+.1f})."
        )

    # 5-year historical month notes
    if historical_ctx:
        month_name = target_ts.strftime("%B") if target_ts else "this month"
        n_years = historical_ctx.get("years_found", 0)

        for hist_label, metric_label in [("price_gel", "GEL/MWh"), ("price_usd", "USD/MWh")]:
            hist_stats = historical_ctx.get(hist_label)
            if not hist_stats:
                continue
            note = (
                f"Historical {month_name} ({n_years}-year window): "
                f"{metric_label} ranged {hist_stats['min']:.1f}\u2013{hist_stats['max']:.1f}, "
                f"avg {hist_stats['avg']:.1f}"
            )
            if "trend_direction" in hist_stats:
                note += f", trend: {hist_stats['trend_direction']}"
            if "current_vs_history" in hist_stats:
                note += f". Current is {hist_stats['current_vs_history'].replace('_', ' ')}"
            why_ctx["notes"].append(note + ".")

        cc = historical_ctx.get("cross_currency")
        if cc:
            why_ctx["notes"].append(
                f"GEL price is {cc['gel_vs_5yr_avg_pct']:+.1f}% vs 5-year {month_name} avg, "
                f"USD price is {cc['usd_vs_5yr_avg_pct']:+.1f}% \u2014 "
                f"~{cc['currency_effect_pct']:+.1f}pp of the GEL change is associated with currency movement."
            )

    why_ctx["notes"].append("Balancing price is a weighted average of electricity sold as balancing energy.")
    why_ctx["notes"].append("Regulated HPP and deregulated renewable prices depend weakly on xrate; thermal PPAs and imports depend strongly on xrate.")
    why_ctx["notes"].append("When GEL depreciates, electricity prices generally rise because USD-denominated constituents (like imported gas) become more expensive.")
    why_ctx["notes"].append("If GEL depreciates, GEL-denominated balancing price rises due to USD-linked gas/import costs.")
    why_ctx["notes"].append("Composition shift toward thermal or import increases price; more hydro or renewable lowers it.")

    analysis_evidence_df = _build_requested_analysis_evidence(
        ctx,
        df,
        t_series_col,
        target_ts,
        cur_row,
        prev_ts,
        prev_row,
        cur_shares,
        prev_shares,
    )
    ctx.analysis_evidence = (
        analysis_evidence_df.replace({np.nan: None}).to_dict(orient="records")
        if not analysis_evidence_df.empty
        else []
    )
    component_pressure_summary = _build_component_pressure_summary(
        cur_row,
        prev_row,
        cur_gel=cur_gel,
        prev_gel=prev_gel,
        cur_usd=cur_usd,
        prev_usd=prev_usd,
        value_getter=_get_val,
    )
    component_pressure_df = (
        pd.DataFrame(component_pressure_summary) if component_pressure_summary else pd.DataFrame()
    )

    why_prov_df = _build_why_provenance_snapshot(
        target_ts,
        prev_ts,
        cur_gel=cur_gel,
        prev_gel=prev_gel,
        cur_usd=cur_usd,
        prev_usd=prev_usd,
        cur_xrate=cur_xrate,
        prev_xrate=prev_xrate,
        cur_shares=cur_shares,
        prev_shares=prev_shares,
    )
    combined_prov_df = why_prov_df
    # Add YoY row to provenance so the grounding gate can verify YoY claims.
    if not yoy_row.empty:
        yoy_prov_cols = [c for c in combined_prov_df.columns if c in yoy_row.columns]
        combined_prov_df = pd.concat(
            [combined_prov_df, yoy_row[yoy_prov_cols] if yoy_prov_cols else yoy_row],
            ignore_index=True, sort=False,
        )
    # Add 5-year historical month rows to provenance for grounding gate.
    if not historical_rows.empty:
        hist_prov_cols = [c for c in combined_prov_df.columns if c in historical_rows.columns]
        combined_prov_df = pd.concat(
            [combined_prov_df, historical_rows[hist_prov_cols] if hist_prov_cols else historical_rows],
            ignore_index=True, sort=False,
        )
    if not analysis_evidence_df.empty:
        combined_prov_df = pd.concat([combined_prov_df, analysis_evidence_df], ignore_index=True, sort=False)
    if not component_pressure_df.empty:
        combined_prov_df = pd.concat([combined_prov_df, component_pressure_df], ignore_index=True, sort=False)
    if not regulated_plant_sales_df.empty:
        combined_prov_df = pd.concat([combined_prov_df, regulated_plant_sales_df], ignore_index=True, sort=False)
    # Add share-delta values as a provenance row so the provenance gate can
    # ground LLM claims like "6.66 pp" via _tokenize_cell_value(0.0666) → 6.66.
    if cur_shares and prev_shares:
        delta_record: dict[str, Any] = {}
        for key in sorted(set(cur_shares) | set(prev_shares)):
            delta = cur_shares.get(key, 0) - prev_shares.get(key, 0)
            if abs(delta) >= 0.005:
                delta_record[key] = round(delta, 6)
        if delta_record:
            delta_df = pd.DataFrame([delta_record])
            combined_prov_df = pd.concat(
                [combined_prov_df, delta_df], ignore_index=True, sort=False,
            )
    # Add price absolute-change values so the provenance gate can verify LLM
    # claims like "6.78 GEL/MWh drop" derived from cur − prev.
    # _tokenize_cell_value adds an unsigned twin so storing -6.78 also
    # registers "6.78" in the token index.
    price_diff_record: dict[str, Any] = {}
    if cur_gel is not None and prev_gel is not None:
        price_diff_record["mom_change_gel"] = round(cur_gel - prev_gel, 4)
    if cur_usd is not None and prev_usd is not None:
        price_diff_record["mom_change_usd"] = round(cur_usd - prev_usd, 4)
    if cur_gel is not None and yoy_gel is not None:
        price_diff_record["yoy_change_gel"] = round(cur_gel - yoy_gel, 4)
    if cur_usd is not None and yoy_usd is not None:
        price_diff_record["yoy_change_usd"] = round(cur_usd - yoy_usd, 4)
    if price_diff_record:
        price_diff_df = pd.DataFrame([price_diff_record])
        combined_prov_df = pd.concat(
            [combined_prov_df, price_diff_df], ignore_index=True, sort=False,
        )
    if not combined_prov_df.empty:
        base_hash = str(ctx.provenance_query_hash or "")
        if cur_shares or prev_shares:
            why_hash = sql_query_hash(f"{base_hash}|why_summary|{BALANCING_SHARE_PIVOT_SQL}")
        else:
            why_hash = base_hash or sql_query_hash(f"{ctx.query}|why_summary")
        stamp_provenance(
            ctx,
            list(combined_prov_df.columns),
            [tuple(r) for r in combined_prov_df.itertuples(index=False, name=None)],
            source=str(ctx.provenance_source or "sql"),
            query_hash=why_hash,
        )

    # Why-queries are handled by the LLM summarizer using the enriched
    # stats_hint (composition data, correlations, why-context JSON attached
    # below). The deterministic override is removed — the LLM produces
    # more nuanced multi-factor causal analysis.

    trace_detail(
        log,
        ctx,
        "stage_3_analyzer_enrich",
        "why_context",
        why_override=False,
        analysis_evidence_count=len(ctx.analysis_evidence or []),
        component_pressure_count=len(component_pressure_summary),
        regulated_plant_rows=len(regulated_plant_sales_df),
        signals=why_ctx.get("signals", {}),
    )
    trace_detail(
        log,
        ctx,
        "stage_3_analyzer_enrich",
        "artifact",
        debug=True,
        why_context=why_ctx,
        component_pressure_summary=component_pressure_summary,
        analysis_evidence=ctx.analysis_evidence,
    )

    # PRIORITY 1: Causal Context (High value, small size)
    # Put this first so it survives prompt truncation.
    ctx.stats_hint += "\n\n--- CAUSAL CONTEXT ---\n" + json.dumps(why_ctx, default=str, indent=2)

    # PRIORITY 2: Deterministic component pressure summary (High value, compact)
    if component_pressure_summary:
        ctx.stats_hint += (
            "\n\n--- COMPONENT PRESSURE SUMMARY ---\n"
            + json.dumps(component_pressure_summary, default=str, indent=2)
        )

    # PRIORITY 3: Regulated plant-level seller evidence (compact but valuable)
    if regulated_plant_sales_block:
        ctx.stats_hint += (
            "\n\n--- REGULATED PLANT SALES ---\n"
            + json.dumps(regulated_plant_sales_block, default=str, indent=2)
        )

    # PRIORITY 4: Detailed Evidence (Lower value, large size)
    # Prune to top 12 to reduce prompt bloat and truncation risk.
    if ctx.analysis_evidence:
        evidence_subset = ctx.analysis_evidence[:12]
        ctx.stats_hint += "\n\n--- DERIVED ANALYSIS EVIDENCE (TOP 12) ---\n" + json.dumps(evidence_subset, default=str, indent=2)

    log.info("Why-context (prioritized) attached to stats_hint.")


def _precalculate_trendlines(ctx: QueryContext, cols_labeled: list) -> None:
    """Pre-calculate trendlines for forecast answer generation."""
    try:
        from visualization.chart_builder import calculate_trendline

        time_key = next((c for c in ctx.cols if any(k in c.lower() for k in ["date", "year", "month", "period", "თვე", "წელი", "თარიღი"])), None)
        season_col = next((c for c in ctx.cols if c.lower() in ["season", "სეზონი"]), None)

        if time_key and time_key in ctx.df.columns:
            ctx.df[time_key] = normalize_period_series(ctx.df[time_key])

        num_cols = [c for c in ctx.cols if c != time_key and c != season_col]
        df_calc = ctx.df.copy()
        for c in num_cols:
            try:
                df_calc[c] = pd.to_numeric(df_calc[c], errors="coerce")
            except Exception:
                pass

        if not time_key or time_key not in df_calc.columns or not num_cols:
            return

        trendline_forecasts = {}

        def _accept_trendline(td: Optional[Dict[str, Any]]) -> bool:
            """R² gate — reject trendlines whose fit explains < 30% of variance."""
            if not td or not td.get("dates") or not td.get("values"):
                return False
            return float(td.get("r_squared", 0.0)) >= _TRENDLINE_MIN_R_SQUARED

        if season_col and season_col in df_calc.columns:
            log.info("📈 Seasonal forecast detected - calculating separate trendlines")
            seasons = df_calc[season_col].dropna().unique()
            for season in seasons:
                season_df = df_calc[df_calc[season_col] == season].copy()
                for col in num_cols:
                    td = calculate_trendline(season_df, time_key, col, extend_to_date=ctx.trendline_extend_to)
                    if not _accept_trendline(td):
                        if td is not None:
                            log.info(
                                "📈 Skipping trendline %s (%s): R²=%.3f < %.2f threshold",
                                col, season, float(td.get("r_squared", 0.0)), _TRENDLINE_MIN_R_SQUARED,
                            )
                        continue
                    forecast_key = f"{col}_{season}"
                    trendline_forecasts[forecast_key] = {
                        "target_date": td["dates"][-1],
                        "forecast_value": round(td["values"][-1], 2),
                        "equation": td["equation"],
                        "r_squared": round(td["r_squared"], 3),
                        "season": season,
                    }
        else:
            # Overall (non-seasonal) trendlines
            for col in num_cols:
                td = calculate_trendline(df_calc, time_key, col, extend_to_date=ctx.trendline_extend_to)
                if not _accept_trendline(td):
                    if td is not None:
                        log.info(
                            "📈 Skipping trendline %s (overall): R²=%.3f < %.2f threshold",
                            col, float(td.get("r_squared", 0.0)), _TRENDLINE_MIN_R_SQUARED,
                        )
                    continue
                trendline_forecasts[col] = {
                    "target_date": td["dates"][-1],
                    "forecast_value": round(td["values"][-1], 2),
                    "equation": td["equation"],
                    "r_squared": round(td["r_squared"], 3),
                }

            # Derive seasonal split from month when no explicit season column
            try:
                dates = pd.to_datetime(df_calc[time_key], errors="coerce")
                months = dates.dt.month
                if months.notna().sum() > 6:
                    summer_df = df_calc[months.isin(SUMMER_MONTHS)].copy()
                    winter_df = df_calc[~months.isin(SUMMER_MONTHS)].copy()
                    for season_label, s_df in [("summer", summer_df), ("winter", winter_df)]:
                        if len(s_df) < 3:
                            continue
                        for col in num_cols:
                            td = calculate_trendline(s_df, time_key, col, extend_to_date=ctx.trendline_extend_to)
                            if not _accept_trendline(td):
                                if td is not None:
                                    log.info(
                                        "📈 Skipping trendline %s (%s): R²=%.3f < %.2f threshold",
                                        col, season_label, float(td.get("r_squared", 0.0)),
                                        _TRENDLINE_MIN_R_SQUARED,
                                    )
                                continue
                            forecast_key = f"{col}_{season_label}"
                            trendline_forecasts[forecast_key] = {
                                "target_date": td["dates"][-1],
                                "forecast_value": round(td["values"][-1], 2),
                                "equation": td["equation"],
                                "r_squared": round(td["r_squared"], 3),
                                "season": season_label,
                            }
                    if any(fi.get("season") for fi in trendline_forecasts.values()):
                        log.info("📈 Derived seasonal trendlines from month-based split")
            except Exception as seasonal_err:
                log.warning(f"Seasonal split derivation failed: {seasonal_err}")

        if trendline_forecasts:
            forecast_summary = f"\n\n--- TRENDLINE FORECASTS (Linear Regression) ---\nTarget date: {ctx.trendline_extend_to}\n"
            for col, fi in trendline_forecasts.items():
                if "season" in fi:
                    forecast_summary += f"\n{col.replace('_' + fi['season'], '')} ({fi['season']}):\n"
                else:
                    forecast_summary += f"\n{col}:\n"
                forecast_summary += f"  - Forecast value: {fi['forecast_value']}\n"
                forecast_summary += f"  - Equation: {fi['equation']}\n"
                forecast_summary += f"  - R² (goodness of fit): {fi['r_squared']}\n"
            ctx.stats_hint += forecast_summary
            log.info(f"📊 Added {len(trendline_forecasts)} forecast values to stats_hint")

    except Exception as e:
        log.warning(f"Trendline pre-calculation failed: {e}")
