# The SDG 7 conceptual ladder — from reported stock to modern energy service

*(OffGrid-AI methodology file; aligned with `../../DATA_CONTRACT.md`.)*

The central measurement error is to treat **reported nameplate capacity** as if it were **access to modern energy services**. They sit on different rungs of a ladder, and every transformation requires additional data and assumptions.

## The seven layers

| Layer | Quantity | Definition | Formula / source | Measurable here? |
|---|---|---|---|---|
| 1 | **Reported gross nameplate capacity** | Reported installed stock, not verified operating capacity | authoritative `capacity_mw` leaf-node sum | yes |
| 2 | **Irradiance-normalised energy index** | Relative average energy-yield index; not firm capacity | `nameplate × CF(GHI) / mean(CF)` | yes, as an index only |
| 3 | **Generation** | Energy actually produced | `GWh`; requires time-weighted capacity and generation data | not reported for the off-grid panel |
| 4 | **Available electricity** | Delivered energy after losses | `generation × (1 − losses)` | not reported |
| 5 | **Accessible electricity** | Share of population with a connection | World Bank / SDG 7.1.1 survey access | yes |
| 6 | **Affordable electricity** | Cost relative to ability to pay | conditional LCOE/LCOS and income scenarios | partly |
| 7 | **Modern energy services** | Reliability, cooking, heating, cooling, ICT | multi-dimensional service measures | partly |

## What each indicator measures — and its blind spot

* **Total SDG 7.b.1** sits on rung 1 and uses total renewable capacity per capita. The off-grid renewable indicator is a separately named sub-indicator; it is not added to the total.
* **The irradiance-normalised energy index** also sits between rungs 1 and 3, but it is an average energy-yield index. It is **not** reliable capacity, capacity credit or ELCC.
* **SDG 7.1.1** sits on rung 5. Its blind spot is reliability: a connection is not a guarantee of continuous supply.
* The indicators can move in different directions because reporting coverage, grid reliability, income and off-grid deployment follow different processes.

## Quantitative use in this project

The project compares reported nameplate stock with the irradiance-normalised energy index in `tables/irradiance_adjusted_energy_index.csv` and `fig13_nameplate_vs_energy_index`. The comparison describes how an average energy-yield index reorders countries; it does not estimate peak reliability or storage requirements.

Off-grid generation is not reported in the authoritative panel. The project therefore does not fabricate rung 3 from the energy index. Module 33 provides a separate hourly resource–load reliability scenario with synthetic load shapes; it does not turn the energy index into reliable capacity. Empirical reliable-capacity or ELCC claims require observed hourly load and national fleet dispatch, which are not currently available.

## Association with access, not marginal contribution

`tables/sdg_access_association_by_region.csv` reports descriptive region-level associations between off-grid capacity per capita and survey access. The slopes are not causal marginal contributions: baseline conditions, reverse causality, reporting coverage and omitted variables can all affect them.

## Reporting rule

Every headline number must carry its rung label and scope. Reported nameplate capacity must not be described as operating capacity, reliable capacity, generation or energy access.
