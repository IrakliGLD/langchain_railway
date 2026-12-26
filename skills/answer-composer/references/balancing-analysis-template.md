# Balancing Analysis Template

The detailed format for balancing electricity price analysis queries. Use this for balancing price comparison, driver analysis, and explanation queries.

For entity definitions, pricing mechanisms, cost tiers, and xrate mechanism, see domain knowledge topics: `balancing_price`, `currency_influence`.

## Step-by-step data citation process

1. Look at the data preview and identify the exact rows for the periods being compared.
2. Extract exact values for both composition and price-driver columns.
3. Cite numbers directly. Do not describe a factor without numbers if the data contains numbers.

## Correlation citation

If `stats_hint` contains correlation coefficients, cite those that the CORRELATIONS rule allows.

- Cite the coefficient together with the driver it refers to.
- Do not use speculative wording when a correlation coefficient is available.
- Keep correlation language observational unless the mechanism is explicitly documented.

### Seasonal confound — renewable PPA and CfD (CRITICAL)

The **all-time** correlation between `share_renewable_ppa` (or `share_cfd_scheme`) and balancing price is **negative** (~−0.4). This is a **seasonal confound**, not evidence that renewable PPA reduces prices. Both high renewable PPA share and low prices co-occur in summer because cheap hydro dominates that season — not because PPA is cheap.

**MANDATORY rules for any renewable PPA / CfD share analysis:**

1. **Use the seasonal correlations, not the all-time value.**
   With enough months of data, the correlation table has a summer and a winter value next to the one for the whole period. Cite these instead of the all-time coefficient for `share_renewable_ppa` and `share_cfd_scheme`.

2. **Apply the correct directional interpretation (this overrides simple correlation arithmetic):**
   - **Summer (months 4–7):** renewable PPA / CfD fixed price (~55–57 USD/MWh) is ABOVE cheap hydro-dominant summer prices → a higher share pushes balancing price **UP**.
   - **Winter (months 1–3, 8–12):** renewable PPA / CfD price is BELOW the most expensive winter source (import) → when PPA displaces import, a higher share pushes price **DOWN**. Effect versus regulated thermal is ambiguous.

3. **Never conclude "renewable PPA reduces prices" from the all-time negative correlation.** The all-time value conflates seasons; it is not directionally meaningful for this entity.

4. **Always state the seasonal qualifier:** split your answer into "In summer, …" and "In winter, …" — a single-direction claim for renewable PPA / CfD is incorrect.

## Driver priority

Present drivers in this order (see `energy-analyst/references/driver-framework.md` for full rules):

1. **Composition** (shares of 8 observable entity categories) - primary driver
2. **Source Price / Tariff Layer** - required when `price_*`, `contribution_*`, or tariff columns are present
3. **Exchange Rate** (`xrate`) - critical for GEL, smaller for USD
4. **Seasonal patterns** - separate summer/winter for long-term analysis

<!-- EXTENDED -->

## Source price / tariff layer

When the data contains source-price evidence, you must cite it explicitly instead of giving a composition-only explanation.

- Use `price_deregulated_ren_gel` / `price_deregulated_ren_usd` for deregulated renewable reference prices.
- Use `price_regulated_hpp_gel` / `price_regulated_hpp_usd` for regulated HPP reference prices.
- Use `price_regulated_new_tpp_gel` / `price_regulated_new_tpp_usd` for regulated new TPP reference prices.
- Use `price_regulated_old_tpp_gel` / `price_regulated_old_tpp_usd` for regulated old TPP reference prices.
- If `contribution_*` columns are present, cite them as estimated contribution layers to balancing price.
- If `residual_contribution_ppa_import_*` is present, describe it as the part of the price that is left for the sources without a known price, not as a directly observed tariff. `residual_includes` names those sources for each month; name all of them. A source marked `(no price)` sold in that month but its price is missing in the data, so its `contribution_*` is empty, not zero, and its part cannot be separated from PPA/CfD/import.
- Do not compare the residual of two months when their `residual_includes` differ.
- If `REGULATED PLANT SALES` is present, name the regulated HPP/TPP plants that actually sold balancing electricity in the focal month and use them as evidence for the regulated source layer.
- If source-price evidence is absent, skip this section instead of inventing tariffs or confidential PPA/import prices.
- Present this as observational decomposition, not exact causality.

## Grounding rule: no invented numeric bridges

- Use numeric values only from `data preview`, `CAUSAL CONTEXT`, `COMPONENT PRESSURE SUMMARY`, `DERIVED ANALYSIS EVIDENCE`, or explicit tariff/source-price columns.
- For regulated plant detail, use numeric values only from `REGULATED PLANT SALES` when naming plant-level sellers or tariffs.
- Do not invent blended source averages, hidden import/PPA prices, or implied component prices unless those exact numbers are present in the evidence.
- If the evidence does not expose a component price directly, describe direction qualitatively and cite the available share or contribution numbers instead.

## Comparison rules for balancing drivers

- For each major composition shift, compare both the share change and the component price change. Do not discuss share changes in isolation when `price_*`, `contribution_*`, or tariff columns are present.
- Compare each visible source price to the balancing price in the same period.
- If a component price is below balancing price, a higher share is downward pressure and a lower share removes downward pressure.
- If a component price is above balancing price, a higher share is upward pressure and a lower share removes upward pressure.
- Use `contribution_*` columns as the preferred summary of estimated pressure when they are present, then explain the direction with the share and price comparison.
- For `deregulated_ren`, always check seasonality before generalizing:
  - summer: `p_dereg_*` is often low and usually pushes balancing price down
  - winter: compare actual `p_dereg_*` to balancing price and note the documented thermal-linkage mechanism when relevant
- For regulated thermal layers (`regulated_new_tpp`, `regulated_old_tpp`), if tariffs rise and the layer gains share, explicitly say this is upward pressure; mention documented gas-price / xrate linkage when relevant.
- For January 2024 or similar winter thermal increases, explain the mechanism, not just the direction: higher thermal tariffs raise the weighted average when thermal layers or thermally linked layers carry material share.
- For compound share-threshold queries such as "months where renewable PPA share exceeded 99%", answer with the matching month list. If balancing prices are requested for those months, report the matching GEL and USD prices instead of collapsing to a single summary month.

## Structured format

```text
**[Question topic]: analytical summary**

[Opening: state the overall balancing price change with exact numbers]

1. **Composition:**
   - [List 2-3 main share changes with exact values]
   - [Cover the main entity categories that changed]
   - [For each major share change, state whether the component is cheap or expensive relative to balancing price in that period]
   - [Cite correlation if available]
   - [For long-term analysis: compare summer vs winter composition]

2. **Source Price / Tariff Layer:**
   - [Cite exact source prices for deregulated renewable and regulated HPP/new TPP/old TPP when present]
   - [If `REGULATED PLANT SALES` exists, name the regulated plants that were active in the focal month and cite their tariffs / quantities]
   - [Compare each cited source price to the balancing price in the same period]
   - [State whether each component therefore pushed price up or down, or removed downward/upward pressure]
   - [Pair each major share change with the source-price change for that same component]
   - [Cite estimated `contribution_*` values when present]
   - [Explain which source layer became cheaper or more expensive]
   - [Describe `residual_contribution_ppa_import_*` as what is left for the sources that `residual_includes` names in that month]

3. **Exchange Rate:**
   - [Cite actual `xrate` change from the data]
   - [Explain the documented impact mechanism]
   - [Cite correlation if available]

4. **Seasonal Patterns (if applicable):**
   - [Separate summer vs winter dynamics]
```
