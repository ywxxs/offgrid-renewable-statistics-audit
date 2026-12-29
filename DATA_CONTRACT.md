# IRENA Three-Project Unified Data Contract

Version: 1.1
Scope: OffGrid-SDG7 (A), RePipeline (B), OffGrid-AI (C)
Status: normative basis of the P0 remediation; every new analysis must satisfy this contract first.

## 1. General principles

1. **Define the measurement object before computing any indicator.** Every indicator must bind a physical quantity, unit, energy scope, supply scope, technology scope, stock/flow type, time basis and aggregation rule.
2. **One authoritative panel.** Downstream modules must not read an old panel known to have scope defects; old panels serve audit comparisons only.
3. **Missing is not zero.** Unreported, not-applicable and true-zero must be distinguished.
4. **Same-source agreement is not independent validation.** Record source provenance before fusion, then decide independence and weights.
5. **Conclusions bind to result tables.** Numbers in READMEs, claims, figures and reports must be recomputable from the single result tables; hard-coding changed results is forbidden.
6. **Strong claims default to downgraded.** Conclusions that fail identification, physical, unit, time-split or coverage tests are flagged `exploratory` or `under validation`.

## 2. Country and time keys

- Country key: `iso3` (ISO 3166-1 alpha-3).
- Region join: use the `country_reference` master table; never infer regions from the analysis sample.
- Time key: `year` (integer).
- Population denominator: mid-year population; capacity basis: end-of-year installed capacity unless explicitly stated otherwise.
- Cross-version comparison: compare only years and technology leaf nodes covered by both versions.

## 3. The authoritative off-grid renewable capacity panel

Canonical name:

```text
offgrid_renewable_capacity_panel.parquet
```

Authoritative source: the IRENA *Off-grid Renewable Energy Statistics 2024* dedicated extract (`irena_offgrid_extract_2024.xlsx`), reconciled class-by-class against the official PDF Total rows. A's generic *Renewable Energy Statistics* extract is used only for the total-renewable construct and cross-version audit, never directly as the off-grid capacity authority.

Required fields:

| Field | Meaning |
|---|---|
| `iso3` | country code |
| `year` | year |
| `technology_leaf` | technology leaf node |
| `capacity_mw` | capacity, MW |
| `energy_scope` | fixed to `renewable` |
| `grid_scope` | fixed to `off_grid` |
| `stock_type` | fixed to `reported_gross`, unless a functioning-stock model states otherwise |
| `source_vintage` | source version |
| `included_in_total` | whether the row enters the authoritative total |

Hard rules:

1. Keep only `re_flag == "Total Renewable"`.
2. Keep only `producer_type == "Off-grid electricity"`.
3. Keep technology leaf nodes only; parents and subclasses must never both enter the total.
4. `THECAP` (solar cookers and other heat capacity) must never enter the electricity capacity panel.
5. Capacity units are uniformly MW; generation units are uniformly GWh.
6. Negative capacity is an error flag and must never be silently converted to zero.
7. True zeros are kept as `0`; unreported values stay missing with a `missing_reason`.
8. 2023 electricity leaf-node checksum: **11,143.169 MW** (after excluding parents, of-which subclasses, solar cookers and ethanol cookers). The 2023 totals of A and C must match this, or explain the difference in documentation.

## 4. The authoritative off-grid electricity beneficiaries panel

Canonical name:

```text
offgrid_renewable_beneficiaries_panel.parquet
```

Hard rules:

1. Keep only `ELECACC` (off-grid electricity beneficiaries).
2. `THEACC`, `BIOACC` and similar cooking-beneficiary fields enter a separate heat panel and must never be mixed into electricity beneficiaries.
3. Units are uniformly `thousand_people`.
4. Beneficiary counts, capacity and population are different physical quantities and must never substitute for one another.

## 5. Standard indicators

| Indicator | Formula | Unit |
|---|---|---|
| `total_renewable_capacity_w_per_capita` | total renewable capacity MW × 1e6 / population | W/person |
| `offgrid_renewable_capacity_w_per_capita` | off-grid renewable capacity MW × 1e6 / population | W/person |
| `renewable_generation_kwh_per_capita` | renewable generation GWh × 1e6 / population | kWh/person |
| `reported_gross_capacity_mw` | sum of authoritative leaf-node capacity | MW |
| `functioning_capacity_mw` | output only of an independently calibrated stock–flow model | MW |

Forbidden:

- adding total-renewable installations to off-grid installations again;
- calling the off-grid capacity sub-indicator the official total SDG 7.b.1;
- treating `MW/person` multiplied by `1e3` as `W/person`;
- computing a capacity factor from end-of-year capacity as if it were annual-average capacity without stating the bias.

## 6. Physical and unit invariants

Every analysis must pass the following tests:

```text
1 MW = 1,000,000 W
1 GWh = 1,000 MWh
capacity_factor = generation_gwh × 1000 / (average_capacity_mw × hours)
0 <= capacity_factor <= 1
sum(leaf_nodes) == published_total (documented rounding difference allowed)
offgrid_capacity <= total_renewable_capacity
missing != 0
```

Capacity factors should prefer annual-average or time-weighted capacity; end-of-year capacity must be flagged as an approximation.

## 7. Source provenance and independence

Every source records at least:

```text
publisher, distributor, url, download_date_utc, sha256, bytes,
license, source_vintage, upstream_parent, role
```

Provenance adjudication priority:

1. upstream metadata / official methodology statements;
2. the data-generation process;
3. statistical signatures (correlation, residuals, revisions).

Correlation can only corroborate; it cannot prove independence by itself. When UN SDG 7.b.1 is supplied by IRENA, it must be assigned to the same provenance cluster.

## 8. Error and uncertainty

- The DQI is a descriptive audit score, not a reliability probability, unless externally calibrated.
- Capacity error, coverage error, population error, classification error and version error are modelled separately.
- Global aggregates must retain correlated between-country error, common regional error, common version error and common source error.
- Ranking significance uses pairwise difference intervals, simultaneous intervals or hierarchical bootstrap; inferring all ranking relations from the overlap of adjacent marginal intervals alone is forbidden.
- Every imputation must pass a masking backtest; every confidence interval must pass a synthetic-truth coverage check.

## 9. Time and forecasting

- Every backtest origin satisfies: `last training-target year < first forecast year`.
- Forecasting uses only information available before the origin.
- Scalers, feature selection, imputation, anomaly detection and tuning are fitted only on the training window.
- Production forecasts and backtests follow the same information-cutoff rules.

## 10. Storage and reliability

- Charge and discharge efficiencies are set separately; round-trip efficiency is their product.
- LCOS must include charging cost, O&M, degradation, replacement, residual value and financing cost.
- Off-grid PV costs must not default to utility-scale PV costs.
- MILP and hourly simulation must satisfy non-negative SOC and hourly energy conservation.
- "Cheaper" must be stated as a result under specific load, resource, reliability, logistics and price conditions.

## 11. Project responsibilities

- **A**: produces the renewable, off-grid, leaf-node authoritative panels and indicators for the IRENA 2021/2024 vintages; maintains scope, units, provenance and revision history. A's `data/processed/offgrid_renewable_capacity_panel.parquet` is the single physical authority for off-grid capacity across the three projects.
- **C**: consumes A's 2024 authoritative panel directly. C's `02_clean.py` must not re-filter or re-estimate capacity values; it may only join descriptive metadata on `iso3/year/technology_leaf`, generating local materialised views with `upstream_path` and `upstream_sha256`; a hash mismatch fails the run. C is responsible for forecasting, functioning stock, storage and scenario analysis.
- **B**: maintains the coverage and provenance contract of the global renewable-generation pipeline; its capacity indicators are explicitly limited to reporting-country solar, wind and geothermal, or the full technology scope must be completed before the term "global renewable capacity" is used. B never misuses the off-grid panel as its global electricity denominator and never consumes the A/C off-grid panel; the two are different measurement objects.

## 12. Functioning capacity and partial identification

- Reported stock, functioning stock and functional capacity must be named separately.
- Without an independent lifetime/sales/survey truth, Weibull parameters may only serve as scenarios; parameter ranges, revision bounds and functioning-capacity lower/upper bounds must be output together.
- Partial-identification intervals must come from an executable constraint grid or dependence-coefficient sensitivity; a single-point scenario must never be packaged as an estimate.
- Simulation-recovery checks must report the share of truth inside the interval and distinguish parameter identification from external calibration.

## 13. Forecast intervals

- Backtest origins satisfy `last training-target year < first forecast year`.
- Conformal/split intervals may only use calibration residuals from before the current origin; test-period truth must never be used.
- Intervals must be calibrated separately by horizon and sample-size mechanism, with empirical coverage reported.
- Backtest error quantiles may only serve as scenario radii and must not automatically be called nominal confidence intervals.

## 14. Reliable capacity and capacity credit

- Average capacity factors and the irradiation-normalised energy index are not reliable capacity, capacity credit or ELCC.
- Reliable capacity requires hourly or typical-year resource series matched against hourly load series.
- If the load is a synthetic scenario it must be flagged; results may only be called scenario reliable capacity, never a measured national ELCC.
- When storage participates in reliable-capacity computation it must satisfy SOC, efficiency, power and energy-conservation constraints.

## 15. VIIRS independent observational validation

- VIIRS annual composites must record URL, year, bytes, SHA-256 and preprocessing steps.
- Country zonal statistics must use ISO3 and China-boundary handling consistent with the capacity panel.
- VIIRS is an independent observation with confounding and measurement error, not truth; it cannot by itself prove on-grid/off-grid causal effects.
- The main pipeline may mark VIIRS validation as run only after the real rasters are downloaded and zonal statistics complete.
- Declared artefacts of C module 34: `tables/viirs_zonal_stats.csv`, `tables/viirs_validation_panel.csv`, `tables/viirs_validation_summary.json`, `data/raw/viirs_sources.json` and `figures/fig38_viirs_validation.png`.
- Large VIIRS ZIP/GeoTIFF files are re-downloadable caches and are not version-controlled; portable provenance, zonal statistics and figures must be kept.

## 16. Technology-category sensitivity and mirror reconciliation

- When a single technology category exceeds 30% of the global total, a leave-one-technology-out sensitivity must be reported; main results must not be published without disclosing the dependency.
- Declared artefacts of C module 35: `tables/technology_loo_country_2023.csv`, `tables/technology_loo_ranking.csv`, `tables/technology_loo_active_capacity.csv`, `tables/technology_loo_forecast.csv`, `tables/technology_sensitivity_summary.json` and `figures/fig39_biofuels_sensitivity.png`.
- The sensitivity view is not a revised official estimate; the paper and the summary must report with/without results together.
- When A's 2021 generic statistics come from a public mirror, A module `21_mirror_audit.py` must audit its zero-fill artefact and classification coverage; revision statistics use positive-start cells only. Because the 2021 official PDF (Spanish-language printing) has misaligned capacity-row extraction, a cell-by-cell mirror-versus-official reconciliation is not implemented for now; this limitation is disclosed in the A README, METHOD and the paper manuscript.
- The mirror audit only reads A's `data/processed/irena_2021_clean.parquet` and the authoritative panel; it must never write back to the authoritative panel.

## 17. The PXWeb official channel and the third version time point

- The IRENA PXWeb API (pxweb.irena.org) is an official channel; A module `25_pxweb_official.py` caches the 2026 H2 snapshot under `data/raw/pxweb/` (ELECSTAT off-grid/on-grid capacity, PUBFIN public investment), with SHA-256 recorded in `data/raw/_SOURCES.json`.
- The Off-grid classification scope of the 2026 H2 generic statistics differs from the off-grid dedicated extract (the former includes developed-country non-grid-connected capacity); both views must be reported together, and neither may be treated as the other's revision.
- Declared artefacts of the three-vintage revision chain (2021 mirror → 2024 extract → 2026 H2 API) and the scope-drift decomposition: `tables/pxweb_reconciliation_tech.csv`, `tables/pxweb_scope_drift.csv`, `tables/pxweb_revision_chain.csv`, `tables/pxweb_out_of_time.csv`, `tables/pxweb_official_summary.json`.
- The out-of-time comparison must report both the full sample and the matched-scope subset (excluding scope-expansion countries), or scope drift will be misread as forecast failure.

## 18. The finance side and beneficiary counts

- Public finance flows do not split on-grid/off-grid; the "off-grid finance share" is not identifiable, and any analysis must declare this boundary (A module `22_public_flows.py`).
- ELECACC beneficiary counts are single-vintage reported values with no revision history; a beneficiary interval can only be the implicit envelope of "capacity × people per MW", not a confidence interval for the reported counts (A module `23_beneficiary_uncertainty.py`).
- Declared artefacts for finance flows and beneficiary counts: `tables/public_flows_country_year.csv`, `tables/public_flows_panel_fe.csv`, `tables/public_flows_summary.json`, `tables/beneficiary_uncertainty_country_year.csv`, `tables/beneficiary_uncertainty_summary.json`.

## 19. The functioning-capacity pathway to 2030

- C module `37_active_pathway.py` composes the gross-stock forecast of module 04 with the Weibull retirement scenarios of module 22 into a functioning pathway; declared artefacts: `tables/active_pathway_country_year.csv`, `tables/active_pathway_summary.json`, `figures/fig40_active_pathway.png`.
- The pathway is a composite "forecast × retirement" scenario in which both links are conditional; the envelope is a monotone propagation of the gross conformal band, not a probabilistic interval.
- C module `38_viirs_subnational.py` treats admin-1 zonal statistics as an ecological design at country level; declared artefacts: `tables/viirs_subnational_admin1.csv`, `tables/viirs_subnational_summary.json`, `figures/fig41_viirs_subnational.png`.
- The implied capacity factor of C module `39_capacity_factor.py` (off-grid generation/capacity pairing) is a reporting-consistency diagnostic, not a physical capacity credit; declared artefacts: `tables/offgrid_capacity_factor_country_year.csv`, `tables/offgrid_capacity_factor_summary.json`; cells with cf > 1 are flagged as physically impossible, not deleted.

## 20. Publication-transparency audit

- A module `26_source_notes.py` scans the four official off-grid statistics PDFs page by page; declared artefacts: `tables/source_notes_scan.csv`, `tables/source_notes_summary.json`.
- Verified negative result: none of the four PDFs (2021–2024) contains source annotations; any "source-triplet extraction" has no object at the publication level, and source annotations must never be fabricated or LLM-generated.

## 21. Acceptance gates

Before any project claims "reproducible", it must satisfy:

1. `make all` covers every published module.
2. All authoritative panels pass the invariant tests of Sections 3–6.
3. Key numbers agree across README, claims, result tables and figures.
4. No future-information leakage.
5. No placeholder authors, repository URLs or secrets.
6. Every strong claim has a corresponding identification or physical test; otherwise it is downgraded.
