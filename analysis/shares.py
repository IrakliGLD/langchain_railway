"""
Share calculations and price decomposition for energy market analysis.

Handles:
- Entity share calculations (import, hydro, thermal, PPAs)
- Balancing price correlation analysis with driver variables
- Entity-level price contribution decomposition
- Weighted balancing price contributions by month
"""
import logging
from typing import Any, Optional

import pandas as pd
from sqlalchemy import text

from config import MAX_ROWS
from core.query_executor import check_dataframe_memory

log = logging.getLogger("Enai")

# The sources of balancing electricity whose price is known, as answers call them.
PRICED_SOURCES = {
    "deregulated_ren": "deregulated renewables",
    "regulated_hpp": "regulated HPP",
    "regulated_new_tpp": "regulated new TPP",
    "regulated_old_tpp": "regulated old TPP",
}
# The sources whose price is confidential.
UNPRICED_SOURCES = "PPA/CfD/import"


def unpriced_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Return, for each priced source and row, whether it sold without a price.

    What such a source added to the balancing price is not known, so it stays in
    the residual. A source that the table has no share or price column for is left
    out: nothing is known about it.
    """
    return pd.DataFrame(
        {
            source: (pd.to_numeric(df[f"share_{source}"], errors="coerce") > 0)
            & pd.to_numeric(df[f"price_{source}_gel"], errors="coerce").isna()
            for source in PRICED_SOURCES
            if {f"share_{source}", f"price_{source}_gel"} <= set(df.columns)
        },
        index=df.index,
    )


def mark_unpriced_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Say in each row what the residual holds, and clear contributions not known.

    ``residual_includes`` names the confidential sources and every other source
    that sold in that month without a price. The contribution of such a source is
    empty, not 0: the price it sold at is missing, not free.
    """
    unpriced = unpriced_sources(df)
    if unpriced.empty and not len(unpriced.columns):
        return df
    df = df.copy()
    for source in unpriced.columns:
        for column in (f"contribution_{source}_gel", f"contribution_{source}_usd"):
            if column in df.columns:
                df[column] = df[column].mask(unpriced[source])
    df["residual_includes"] = [
        " + ".join([UNPRICED_SOURCES, *(f"{PRICED_SOURCES[s]} (no price)" for s in unpriced.columns if row[s])])
        for row in unpriced.to_dict(orient="records")
    ]
    return df


def build_balancing_correlation_df(conn: Any) -> pd.DataFrame:
    """
    Returns a monthly panel with balancing price and driver variables.

    Variables included:
    - Targets: p_bal_gel, p_bal_usd
    - Drivers: xrate, entity shares (import, deregulated_ren, regulated_hpp,
               renewable_ppa, thermal_ppa), tariffs from mv_balancing_trade_with_tariff
               (Enguri, Gardabani, old TPPs weighted by balancing quantity)

    CRITICAL: Shares are calculated using ONLY the canonical balancing
    segment filter LOWER(REPLACE(segment, ' ', '_')) = 'balancing' to
    properly reflect the composition affecting balancing price.

    Args:
        conn: SQLAlchemy connection object

    Returns:
        DataFrame with monthly panel of prices, shares, and tariffs

    Examples:
        >>> from sqlalchemy import create_engine
        >>> engine = create_engine(DB_URL)
        >>> with engine.connect() as conn:
        ...     df = build_balancing_correlation_df(conn)
        ...     print(df[['date', 'p_bal_gel', 'share_import']].head())
    """
    # Assemble one monthly panel where the target price series, driver shares, and tariff layers align by date.
    sql = """
    WITH shares AS (
      SELECT
        t.date,
        SUM(t.quantity) AS total_qty,
        SUM(CASE WHEN t.entity = 'import' THEN t.quantity ELSE 0 END) AS qty_import,
        SUM(CASE WHEN t.entity = 'deregulated_ren' THEN t.quantity ELSE 0 END) AS qty_dereg_ren,
        SUM(CASE WHEN t.entity = 'regulated_hpp' THEN t.quantity ELSE 0 END) AS qty_reg_hpp,
        SUM(CASE WHEN t.entity = 'regulated_new_tpp' THEN t.quantity ELSE 0 END) AS qty_reg_new_tpp,
        SUM(CASE WHEN t.entity = 'regulated_old_tpp' THEN t.quantity ELSE 0 END) AS qty_reg_old_tpp,
        SUM(CASE WHEN t.entity = 'renewable_ppa' THEN t.quantity ELSE 0 END) AS qty_ren_ppa,
        SUM(CASE WHEN t.entity = 'thermal_ppa' THEN t.quantity ELSE 0 END) AS qty_thermal_ppa,
        SUM(CASE WHEN t.entity = 'CfD_scheme' THEN t.quantity ELSE 0 END) AS qty_cfd_scheme
      FROM trade_derived_entities t
      WHERE LOWER(REPLACE(t.segment, ' ', '_')) = 'balancing'
      GROUP BY t.date
    ),
    tariffs AS (
      SELECT
        mv.month,
        SUM(CASE WHEN mv.entity = 'enguri hpp'
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN mv.entity = 'enguri hpp'
            THEN mv.balancing_quantity END), 0)
          AS enguri_tariff_gel,
        SUM(CASE WHEN mv.entity = 'gardabani tpp'
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN mv.entity = 'gardabani tpp'
            THEN mv.balancing_quantity END), 0)
          AS gardabani_tpp_tariff_gel,
        SUM(CASE WHEN em.type = 'tpp'
              AND mv.entity NOT IN ('gardabani tpp', 'gardabani2 tpp')
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN em.type = 'tpp'
              AND mv.entity NOT IN ('gardabani tpp', 'gardabani2 tpp')
            THEN mv.balancing_quantity END), 0)
          AS grouped_old_tpp_tariff_gel
      FROM mv_balancing_trade_with_tariff mv
      JOIN entities_mv em ON em.entity = mv.entity_code
      GROUP BY mv.month
    )
    SELECT
      p.date,
      p.p_bal_gel,
      p.p_bal_usd,
      p.xrate,
      (s.qty_import / NULLIF(s.total_qty,0)) AS share_import,
      (s.qty_dereg_ren / NULLIF(s.total_qty,0)) AS share_deregulated_ren,
      (s.qty_reg_hpp / NULLIF(s.total_qty,0)) AS share_regulated_hpp,
      (s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) AS share_regulated_new_tpp,
      (s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) AS share_regulated_old_tpp,
      (s.qty_ren_ppa / NULLIF(s.total_qty,0)) AS share_renewable_ppa,
      (s.qty_thermal_ppa / NULLIF(s.total_qty,0)) AS share_thermal_ppa,
      (s.qty_cfd_scheme / NULLIF(s.total_qty,0)) AS share_cfd_scheme,
      ((s.qty_ren_ppa + s.qty_thermal_ppa) / NULLIF(s.total_qty,0)) AS share_all_ppa,
      ((s.qty_dereg_ren + s.qty_reg_hpp + s.qty_ren_ppa + s.qty_cfd_scheme) / NULLIF(s.total_qty,0)) AS share_all_renewables,
      ((s.qty_dereg_ren + s.qty_reg_hpp) / NULLIF(s.total_qty,0)) AS share_all_hydro,
      tr.enguri_tariff_gel,
      tr.gardabani_tpp_tariff_gel,
      tr.grouped_old_tpp_tariff_gel
    FROM price_with_usd p
    LEFT JOIN shares s ON s.date = p.date
    LEFT JOIN tariffs tr ON tr.month = p.date
    ORDER BY p.date
    """
    # Add LIMIT using configured MAX_ROWS
    sql_with_limit = f"{sql.strip()}\nLIMIT {MAX_ROWS};"
    res = conn.execute(text(sql_with_limit))
    df = pd.DataFrame(res.fetchall(), columns=list(res.keys()))
    check_dataframe_memory(df)
    return df


def compute_regulated_plant_sales(
    conn: Any,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Return plant-level regulated balancing sales with tariff context.

    This exposes the regulated plants that actually sold balancing electricity
    in a month so balancing explanations can name the active HPP/TPP sellers
    behind the grouped regulated buckets.
    """
    filters = []
    params: dict[str, Any] = {}
    if start_date:
        filters.append("cs.date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        filters.append("cs.date <= :end_date")
        params["end_date"] = end_date

    # Expose the actual regulated plants behind the grouped buckets used in balancing explanations.
    sql = f"""
    WITH plant_sales AS (
      SELECT
        mv.month,
        mv.entity,
        mv.entity_code,
        SUM(mv.balancing_quantity) AS balancing_quantity,
        SUM(mv.tariff_gel * mv.balancing_quantity) / NULLIF(SUM(mv.balancing_quantity), 0) AS tariff_gel
      FROM mv_balancing_trade_with_tariff mv
      GROUP BY mv.month, mv.entity, mv.entity_code
    ),
    classified_sales AS (
      SELECT
        ps.month AS date,
        CASE
          WHEN em.type = 'hpp' THEN 'regulated_hpp'
          WHEN ps.entity = 'gardabani tpp' THEN 'regulated_new_tpp'
          WHEN em.type = 'tpp' AND ps.entity NOT IN ('gardabani tpp', 'gardabani2 tpp') THEN 'regulated_old_tpp'
          ELSE NULL
        END AS regulated_group,
        ps.entity AS plant,
        ps.entity_code,
        ps.balancing_quantity,
        ps.tariff_gel
      FROM plant_sales ps
      JOIN entities_mv em ON em.entity = ps.entity_code
    ),
    balancing_totals AS (
      SELECT
        t.date,
        SUM(t.quantity) AS total_balancing_qty
      FROM trade_derived_entities t
      WHERE LOWER(REPLACE(t.segment, ' ', '_')) = 'balancing'
      GROUP BY t.date
    ),
    group_totals AS (
      SELECT
        cs.date,
        cs.regulated_group,
        SUM(cs.balancing_quantity) AS group_qty
      FROM classified_sales cs
      WHERE cs.regulated_group IS NOT NULL
      GROUP BY cs.date, cs.regulated_group
    )
    SELECT
      cs.date,
      cs.regulated_group,
      cs.plant,
      cs.entity_code,
      cs.balancing_quantity,
      cs.tariff_gel,
      cs.tariff_gel / NULLIF(p.xrate, 0) AS tariff_usd,
      cs.balancing_quantity / NULLIF(bt.total_balancing_qty, 0) AS share_of_total_balancing,
      cs.balancing_quantity / NULLIF(gt.group_qty, 0) AS share_within_group
    FROM classified_sales cs
    JOIN balancing_totals bt ON bt.date = cs.date
    LEFT JOIN group_totals gt
      ON gt.date = cs.date
     AND gt.regulated_group = cs.regulated_group
    LEFT JOIN price_with_usd p ON p.date = cs.date
    WHERE cs.regulated_group IS NOT NULL
    {"AND " + " AND ".join(filters) if filters else ""}
    ORDER BY cs.date, cs.regulated_group, cs.balancing_quantity DESC, cs.plant
    """
    sql_with_limit = f"{sql.strip()}\nLIMIT {MAX_ROWS};"
    res = conn.execute(text(sql_with_limit), params)
    df = pd.DataFrame(res.fetchall(), columns=list(res.keys()))
    check_dataframe_memory(df)
    return df


def compute_weighted_balancing_price(conn: Any) -> pd.DataFrame:
    """
    Compute each month's contribution to the grand-total weighted-average balancing price.

    Returns monthly panel with:
    - date: Month
    - p_bal_gel, p_bal_usd: Monthly balancing price (actual weighted average)
    - contribution_gel, contribution_usd: Month's contribution to all-time average

    Formula: (monthly_price * monthly_quantity) / total_quantity_across_all_months

    Note: The monthly weighted average price is already in price_with_usd.
    This function calculates how much each month contributes to the grand average.

    CRITICAL: Uses ONLY balancing segment to calculate weights.
    Uses case-insensitive segment matching.

    Args:
        conn: SQLAlchemy connection object

    Returns:
        DataFrame with monthly contributions to weighted average

    Examples:
        >>> with engine.connect() as conn:
        ...     df = compute_weighted_balancing_price(conn)
        ...     total_contribution = df['contribution_gel'].sum()
        ...     print(f"Total should equal weighted average: {total_contribution:.2f}")
    """
    # Weight each month's observed balancing price by balancing volume to explain the all-period average.
    sql = """
    WITH t AS (
      SELECT date, entity, SUM(quantity) AS qty
      FROM trade_derived_entities
      WHERE LOWER(REPLACE(segment, ' ', '_')) = 'balancing'
        AND entity IN ('deregulated_ren','import','regulated_hpp',
                       'regulated_new_tpp','regulated_old_tpp',
                       'renewable_ppa','thermal_ppa')
      GROUP BY date, entity
    ),
    w AS (SELECT date, SUM(qty) AS total_qty FROM t GROUP BY date)
    SELECT
      p.date,
      p.p_bal_gel,
      p.p_bal_usd,
      (p.p_bal_gel * w.total_qty) / NULLIF(SUM(w.total_qty) OVER (),0) AS contribution_gel,
      (p.p_bal_usd * w.total_qty) / NULLIF(SUM(w.total_qty) OVER (),0) AS contribution_usd
    FROM price_with_usd p
    JOIN w ON w.date = p.date
    ORDER BY p.date;
    """
    res = conn.execute(text(sql))
    df = pd.DataFrame(res.fetchall(), columns=list(res.keys()))
    check_dataframe_memory(df)
    return df


def compute_entity_price_contributions(
    conn: Any,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Decompose balancing price into entity-level contributions.

    Returns monthly panel showing:
    - Balancing price (actual weighted average)
    - Each entity's share in balancing electricity
    - Entity-level reference prices (where available)
    - Estimated contribution to balancing price: share × reference_price

    CRITICAL NOTES:
    - Regulated entities (regulated_hpp, regulated TPPs): quantity-weighted
      tariff_gel from mv_balancing_trade_with_tariff (weighted by balancing_quantity).
      Tariffs reflect only months when the entity actually sold on balancing.
      NULL when a regulated group had no balancing sales in a month.
    - Deregulated renewable: use p_dereg_gel from price_with_usd
    - PPAs and imports: reference prices NOT available in database (confidential), but reference number are provided in domain_knowldege.py
    - Actual balancing transaction prices differ from reference prices
    - This provides directional insight, not exact decomposition

    Use this to explain:
    - Which entities drove price changes month-over-month
    - How composition shifts affected weighted average price
    - Relative contribution of cheap vs expensive sources

    Args:
        conn: SQLAlchemy connection object

    Returns:
        DataFrame with entity shares, reference prices, and estimated contributions

    Examples:
        >>> with engine.connect() as conn:
        ...     df = compute_entity_price_contributions(conn)
        ...     print(df[['date', 'balancing_price_gel', 'share_import',
        ...              'contribution_deregulated_ren_gel']].head())
    """
    share_filters = []
    price_filters = []
    params = {}
    if start_date:
        share_filters.append("t.date >= :start_date")
        price_filters.append("p.date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        share_filters.append("t.date <= :end_date")
        price_filters.append("p.date <= :end_date")
        params["end_date"] = end_date

    share_where = " AND ".join(
        ["LOWER(REPLACE(t.segment, ' ', '_')) = 'balancing'"] + share_filters,
    )
    price_where = (
        "WHERE " + " AND ".join(price_filters)
        if price_filters
        else "WHERE p.date >= '2015-01-01'"
    )
    if price_filters:
        price_where += " AND p.date >= '2015-01-01'"

    # Build one decomposition table that combines shares, observable source prices, and residual contribution.
    sql = f"""
    WITH shares AS (
      SELECT
        t.date,
        SUM(t.quantity) AS total_qty,
        SUM(CASE WHEN t.entity = 'import' THEN t.quantity ELSE 0 END) AS qty_import,
        SUM(CASE WHEN t.entity = 'deregulated_ren' THEN t.quantity ELSE 0 END) AS qty_dereg_ren,
        SUM(CASE WHEN t.entity = 'regulated_hpp' THEN t.quantity ELSE 0 END) AS qty_reg_hpp,
        SUM(CASE WHEN t.entity = 'regulated_new_tpp' THEN t.quantity ELSE 0 END) AS qty_reg_new_tpp,
        SUM(CASE WHEN t.entity = 'regulated_old_tpp' THEN t.quantity ELSE 0 END) AS qty_reg_old_tpp,
        SUM(CASE WHEN t.entity = 'renewable_ppa' THEN t.quantity ELSE 0 END) AS qty_ren_ppa,
        SUM(CASE WHEN t.entity = 'thermal_ppa' THEN t.quantity ELSE 0 END) AS qty_thermal_ppa,
        SUM(CASE WHEN t.entity = 'CfD_scheme' THEN t.quantity ELSE 0 END) AS qty_cfd_scheme
      FROM trade_derived_entities t
      WHERE {share_where}
      GROUP BY t.date
    ),
    weighted_tariffs AS (
      SELECT
        mv.month,
        -- regulated_hpp: all HPPs with tariffs (view already filters to tariff_gen)
        SUM(CASE WHEN em.type = 'hpp'
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN em.type = 'hpp'
            THEN mv.balancing_quantity END), 0)
          AS wtariff_hpp_gel,
        -- regulated_new_tpp: Gardabani only
        SUM(CASE WHEN mv.entity = 'gardabani tpp'
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN mv.entity = 'gardabani tpp'
            THEN mv.balancing_quantity END), 0)
          AS wtariff_new_tpp_gel,
        -- regulated_old_tpp: all TPPs except Gardabani variants
        SUM(CASE WHEN em.type = 'tpp'
              AND mv.entity NOT IN ('gardabani tpp', 'gardabani2 tpp')
            THEN mv.tariff_gel * mv.balancing_quantity END)
          / NULLIF(SUM(CASE WHEN em.type = 'tpp'
              AND mv.entity NOT IN ('gardabani tpp', 'gardabani2 tpp')
            THEN mv.balancing_quantity END), 0)
          AS wtariff_old_tpp_gel
      FROM mv_balancing_trade_with_tariff mv
      JOIN entities_mv em ON em.entity = mv.entity_code
      GROUP BY mv.month
    ),
    entity_prices AS (
      SELECT
        p.date,
        p.p_dereg_gel AS price_deregulated_ren_gel,
        p.p_dereg_usd AS price_deregulated_ren_usd,
        wt.wtariff_hpp_gel AS price_regulated_hpp_gel,
        wt.wtariff_hpp_gel / NULLIF(p.xrate, 0) AS price_regulated_hpp_usd,
        wt.wtariff_new_tpp_gel AS price_regulated_new_tpp_gel,
        wt.wtariff_new_tpp_gel / NULLIF(p.xrate, 0) AS price_regulated_new_tpp_usd,
        wt.wtariff_old_tpp_gel AS price_regulated_old_tpp_gel,
        wt.wtariff_old_tpp_gel / NULLIF(p.xrate, 0) AS price_regulated_old_tpp_usd
        -- Note: PPA and import prices are NOT available in database
      FROM price_with_usd p
      LEFT JOIN weighted_tariffs wt ON wt.month = p.date
      {price_where}
    )
    SELECT
      p.date,
      p.p_bal_gel AS balancing_price_gel,
      p.p_bal_usd AS balancing_price_usd,
      p.xrate,

      -- Shares
      (s.qty_import / NULLIF(s.total_qty,0)) AS share_import,
      (s.qty_dereg_ren / NULLIF(s.total_qty,0)) AS share_deregulated_ren,
      (s.qty_reg_hpp / NULLIF(s.total_qty,0)) AS share_regulated_hpp,
      (s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) AS share_regulated_new_tpp,
      (s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) AS share_regulated_old_tpp,
      (s.qty_ren_ppa / NULLIF(s.total_qty,0)) AS share_renewable_ppa,
      (s.qty_thermal_ppa / NULLIF(s.total_qty,0)) AS share_thermal_ppa,
      (s.qty_cfd_scheme / NULLIF(s.total_qty,0)) AS share_cfd_scheme,

      -- Reference prices (where available)
      ep.price_deregulated_ren_gel,
      ep.price_deregulated_ren_usd,
      ep.price_regulated_hpp_gel,
      ep.price_regulated_hpp_usd,
      ep.price_regulated_new_tpp_gel,
      ep.price_regulated_new_tpp_usd,
      ep.price_regulated_old_tpp_gel,
      ep.price_regulated_old_tpp_usd,

      -- Estimated contributions to balancing price
      -- (share × reference_price) = estimated contribution in GEL/MWh or USD/MWh
      (s.qty_dereg_ren / NULLIF(s.total_qty,0)) * COALESCE(ep.price_deregulated_ren_gel, 0)
        AS contribution_deregulated_ren_gel,
      (s.qty_reg_hpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_hpp_gel, 0)
        AS contribution_regulated_hpp_gel,
      (s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_new_tpp_gel, 0)
        AS contribution_regulated_new_tpp_gel,
      (s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_old_tpp_gel, 0)
        AS contribution_regulated_old_tpp_gel,
      (s.qty_dereg_ren / NULLIF(s.total_qty,0)) * COALESCE(ep.price_deregulated_ren_usd, 0)
        AS contribution_deregulated_ren_usd,
      (s.qty_reg_hpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_hpp_usd, 0)
        AS contribution_regulated_hpp_usd,
      (s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_new_tpp_usd, 0)
        AS contribution_regulated_new_tpp_usd,
      (s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * COALESCE(ep.price_regulated_old_tpp_usd, 0)
        AS contribution_regulated_old_tpp_usd,

      -- Sum of known contributions
      COALESCE((s.qty_dereg_ren / NULLIF(s.total_qty,0)) * ep.price_deregulated_ren_gel, 0) +
      COALESCE((s.qty_reg_hpp / NULLIF(s.total_qty,0)) * ep.price_regulated_hpp_gel, 0) +
      COALESCE((s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_new_tpp_gel, 0) +
      COALESCE((s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_old_tpp_gel, 0)
        AS total_known_contributions_gel,
      COALESCE((s.qty_dereg_ren / NULLIF(s.total_qty,0)) * ep.price_deregulated_ren_usd, 0) +
      COALESCE((s.qty_reg_hpp / NULLIF(s.total_qty,0)) * ep.price_regulated_hpp_usd, 0) +
      COALESCE((s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_new_tpp_usd, 0) +
      COALESCE((s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_old_tpp_usd, 0)
        AS total_known_contributions_usd,

      -- Residual calculations are valid only when every positive-share known bucket has a price.
      CASE WHEN
        (s.qty_dereg_ren = 0 OR ep.price_deregulated_ren_gel IS NOT NULL) AND
        (s.qty_reg_hpp = 0 OR ep.price_regulated_hpp_gel IS NOT NULL) AND
        (s.qty_reg_new_tpp = 0 OR ep.price_regulated_new_tpp_gel IS NOT NULL) AND
        (s.qty_reg_old_tpp = 0 OR ep.price_regulated_old_tpp_gel IS NOT NULL)
      THEN TRUE ELSE FALSE END AS known_price_coverage_ok,

      -- Residual: PPA, CfD and import, and any source above without a price in that
      -- month. ``mark_unpriced_sources`` names them in ``residual_includes``.
      p.p_bal_gel - (
        COALESCE((s.qty_dereg_ren / NULLIF(s.total_qty,0)) * ep.price_deregulated_ren_gel, 0) +
        COALESCE((s.qty_reg_hpp / NULLIF(s.total_qty,0)) * ep.price_regulated_hpp_gel, 0) +
        COALESCE((s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_new_tpp_gel, 0) +
        COALESCE((s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_old_tpp_gel, 0)
      ) AS residual_contribution_ppa_import_gel,
      p.p_bal_usd - (
        COALESCE((s.qty_dereg_ren / NULLIF(s.total_qty,0)) * ep.price_deregulated_ren_usd, 0) +
        COALESCE((s.qty_reg_hpp / NULLIF(s.total_qty,0)) * ep.price_regulated_hpp_usd, 0) +
        COALESCE((s.qty_reg_new_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_new_tpp_usd, 0) +
        COALESCE((s.qty_reg_old_tpp / NULLIF(s.total_qty,0)) * ep.price_regulated_old_tpp_usd, 0)
      ) AS residual_contribution_ppa_import_usd,

      -- Shares of PPA, CfD, and import (for context on residual)
      (s.qty_ren_ppa / NULLIF(s.total_qty,0)) +
      (s.qty_thermal_ppa / NULLIF(s.total_qty,0)) +
      (s.qty_cfd_scheme / NULLIF(s.total_qty,0)) +
      (s.qty_import / NULLIF(s.total_qty,0)) AS share_ppa_import_total

    FROM (
      SELECT *
      FROM price_with_usd p
      {price_where}
    ) p
    LEFT JOIN shares s ON s.date = p.date
    LEFT JOIN entity_prices ep ON ep.date = p.date
    ORDER BY p.date
    """
    # Add LIMIT using configured MAX_ROWS
    sql_with_limit = f"{sql.strip()}\nLIMIT {MAX_ROWS};"
    res = conn.execute(text(sql_with_limit), params)
    df = pd.DataFrame(res.fetchall(), columns=list(res.keys()))
    check_dataframe_memory(df)
    return mark_unpriced_sources(df)
