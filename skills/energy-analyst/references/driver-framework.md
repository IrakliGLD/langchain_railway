# Driver Framework - Behavioral Rules

For detailed driver mechanics (xrate mechanism, entity pricing, composition effects), see domain knowledge topics: `balancing_price`, `currency_influence`.

## Driver Priority (MUST follow this order)

When analyzing balancing electricity prices, present drivers in this order:

1. **Composition (Entity Shares)** - primary driver for both GEL and USD prices
   - Must cite actual share values from data
   - Must cite correlation coefficient if available in statistics
   - For each major share shift, state whether that component was cheap or expensive relative to balancing price in that period
2. **Source Price / Tariff Layer** - required when source-price evidence is present
   - Cite exact values from `price_*`, `contribution_*`, or tariff columns
   - Regulated tariffs are quantity-weighted by balancing sales from `mv_balancing_trade_with_tariff`
   - If `REGULATED PLANT SALES` is present, name the regulated plants that actually sold balancing electricity in the focal month and cite their balancing quantity / tariff as supporting evidence for the regulated group
   - Cover deregulated renewable plus regulated HPP/new TPP/old TPP layers when present
   - Compare each cited source price to balancing price in the same period
   - If source price is below balancing price, higher share means downward pressure; if above balancing price, higher share means upward pressure
   - If share falls, explain the reversed effect: loss of downward pressure or loss of upward pressure
   - Pair major share changes with the corresponding source-price change, not as separate disconnected bullets
   - Describe contribution columns as estimated decomposition, not exact causality
3. **Exchange Rate (XRate GEL/USD)** - critical for GEL price, smaller impact on USD price
   - Cite actual xrate change from data
   - Cite correlation if available
4. **Seasonal Patterns** (if applicable)
   - For long-term analysis: separate summer vs winter trends

## Analysis Structure

For price driver queries, structure the answer as:

1. **Composition**: List 2-3 main share changes with exact numbers. Cite correlation if available.
2. **Source Price / Tariff Layer**: Cite exact regulated tariffs and deregulated renewable prices when present. Compare them to balancing price in the same period. Cite `contribution_*` values when present. Explain whether each component was pushing the weighted average up or down. Explain the residual carefully: it holds the sources that `residual_includes` names for that month, which are PPA/CfD/import and any other source whose price is missing. CfD_scheme has a confidential price like PPAs — its influence is visible through `share_cfd_scheme` and the `share_ppa_import_total` residual.
   When `REGULATED PLANT SALES` exists, use it to identify the active regulated HPP/TPP plants behind `regulated_hpp`, `regulated_new_tpp`, and `regulated_old_tpp`.
3. **Exchange Rate**: Cite actual xrate change. Explain impact mechanism. Cite correlation if available.
4. **Seasonal Patterns** (if applicable): Compare summer vs winter composition and price levels.

## Causality Rules

- Use `observed`, `associated with`, `consistent with`, and `likely pressure` for observational data.
- A correlation coefficient plus a plausible mechanism is still observational evidence. Use stronger causal wording only when a causal design or authoritative source establishes the effect.
- Source-price and contribution layers are analytical evidence, not a perfect decomposition of balancing price.
- Use numeric values only from `data preview`, `CAUSAL CONTEXT`, `COMPONENT PRESSURE SUMMARY`, `DERIVED ANALYSIS EVIDENCE`, or explicit tariff/source-price columns.
- Use `REGULATED PLANT SALES` for plant-level seller names, tariffs, balancing quantities, and within-group shares when that block is available.
- Do not invent blended source averages, hidden import/PPA prices, or implied component prices unless those exact numbers are present in the evidence.
- For `deregulated_ren`, always check season before generalizing: summer often lowers price, winter must be judged from actual `p_dereg_*` versus balancing price and the documented thermal-linkage mechanism.
- For regulated thermal layers, mention documented gas-price / xrate linkage when tariffs rise materially and those layers carry meaningful share.
- For compound share-threshold retrieval queries, answer with the matching months and requested companion metrics (for example balancing price in GEL and USD), not with a single latest-period share sentence.
