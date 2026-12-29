# Method Documentation

**RePipeline** · Reporting-Country Solar, Wind and Geothermal Capacity and Global Renewable Generation

This document defines what B measures, how each number is produced, and where the evidence stops. The central distinction is between **global renewable generation** and **reporting-country solar PV, wind and geothermal capacity**. B does not estimate complete global renewable capacity, active capacity, firm capacity, ELCC or storage requirements.

## 1. Scope and acquisition

### 1.1 Dataset registry

All inputs are declared in `src/common.py::DATASETS` and fetched by `src/01_download.py`.

| key | source | measure | vintage used |
|---|---|---|---|
| `generation_by_source` | Ember via OWID | generation by source | 1900–2025; 2025 partial |
| `capacity_solar_pv` | Ember via OWID | solar PV nameplate capacity | 2000–2025 |
| `capacity_wind` | Ember via OWID | wind nameplate capacity | 2000–2025 |
| `capacity_geothermal` | Ember via OWID | geothermal nameplate capacity | 2000–2025 |
| `population` | UN WPP 2024 via OWID | population | 2000–2023 |
| `wb_population` | World Bank WDI API | related population series | 2000–2024 |
| `electricity_mix_total` | Ember via OWID | published total generation | 1900–2025 |
| `share_elec_by_source` | Ember via OWID | retained cross-check | 1900–2025 |
| `solar_pv_price_vs_capacity` | OWID compilation | descriptive cost/capacity context | 1975–2025 |

The capacity charts contain reporting countries, not a complete global inventory. No World capacity row is imputed.

### 1.2 Atomic, hash-verified acquisition

For each source, the downloader:

1. requests HEAD metadata with up to three attempts;
2. reuses a local file only when HEAD returns 200, the recorded and registry-pinned expected SHA-256 both match the local file, and ETag or Last-Modified validators match the recorded values;
3. streams GET content to `<target>.part`;
4. validates mandatory CSV key columns;
5. computes SHA-256, requires it to equal the registry-pinned expected hash, and atomically replaces the target;
6. verifies the target hash after replacement.

A failed HEAD does not authorize cache reuse. A failed GET raises an error; it never silently falls back to an old file. A hash mismatch leaves the previous target unchanged and removes the partial file. World Bank JSON is converted to the same CSV contract, retried, and passed through the same cache/force and atomic-replacement path.

`data/raw/_SOURCES.json` is itself written through a `.part` file and atomic replace.

### 1.3 Reference year

Headline cross-sections use **2024**. The 2025 generation vintage has 126 reporting entities, compared with 198 in 2024 and a maximum of 214. It is retained and flagged as partial, not treated as complete.

## 2. Cleaning and units

### 2.1 Tidy output contract

Stage 02 writes long tables with original value, original unit and source column where applicable:

- `generation_long`: GWh;
- `capacity_long`: MW;
- `population_long`: persons, two sources;
- `aggregates_long`: named aggregate generation;
- `cross_source_regions`: publisher-branded regional generation.

### 2.2 Entity triage

ISO3-coded rows are countries after intersection with the curated registry. Kosovo is assigned `XKX`. Named aggregates are retained for global/regional generation. `(Ember)` and `(EI)` regional series are retained separately for reconciliation. Unmapped rows are logged rather than silently admitted.

### 2.3 Capacity units

| technology | source unit | conversion to MW |
|---|---|---:|
| solar PV | GW | ×1,000 |
| wind | GW | ×1,000 |
| geothermal | MW | ×1 |

The geothermal registry and cleaning table both use MW. Unit tests regress all three conversions and preservation of `original_value`/`original_unit`.

### 2.4 Deduplication

Duplicate keys are collapsed by the larger value and every collision group is written to `_dedup_quarantine_*.csv`. This is an explicit audit rule, not an assertion that the larger value is always correct.

### 2.5 Population alignment across publisher labels

Population sources are joined by ISO3 for countries and by entity name for aggregates. Publisher-specific labels such as “Bahamas” and “Bahamas, The” therefore produce one paired country-year rather than two single-source rows. The fused output is unique on `(iso3, year)` for countries.

## 3. Validation and forensic diagnostics

Validation flags, never deletes.

### 3.1 Layers

- **Type/range:** finite, non-negative values; missing values are flagged.
- **Cross-table coverage:** capacity without generation and generation without capacity.
- **Implied capacity factor:** `CF = E[GWh] × 1,000 / (P[MW] × 8,760)`.
- **Stock logic:** year-over-year declines and implausible additions relative to a rolling baseline.
- **Vintage completeness:** entity counts and year-over-year coverage drops.
- **Benford:** first-digit chi-square on counts, with small-sample rejection.

### 3.2 Capacity-factor screening envelopes

| technology | lower | upper |
|---|---:|---:|
| solar PV | 0.03 | 0.30 |
| wind | 0.05 | 0.60 |
| geothermal | 0.30 | 0.95 |

A hard screening ceiling of 0.95 is also reported. These are screening priors, not proof of error. End-year capacity is not a time-weighted annual average; capacity and generation may differ in coverage, timing or definition. A flag is therefore a **candidate inconsistency**.

The current run has 6,740 matched rows: 2,818 flagged, comprising 2,414 below envelope, 282 above envelope/hard ceiling, and 122 not computable. The 282 include 124 above CF 0.95. Under ±20% upper-bound perturbations, the above-envelope count ranges from 227 to 505. Robustness of an anomaly mass does not identify its cause.

### 3.3 Benford interpretation

A conformant Benford result means no departure was detected at the chosen threshold. It does not establish authenticity. Small regional samples are marked insufficient.

## 4. Reconciliation and population fusion

### 4.1 Energy-balance constraint

For each aggregate-year with a published total:

`residual_pct = 100 × (published_total − sum_of_components) / published_total`.

The current data contain 127 violations above 0.1%, all in the historical regional segment and ending in 2003. The World series balances to within 0.72% over the full available period. The arithmetic pattern is separable from missing columns and rounding in the registered tests, but the mechanism is not identified.

### 4.2 Ember versus Energy Institute

Named regional pairs are compared by relative difference and banded:

| band | absolute difference | interpretation |
|---|---:|---|
| consistent | ≤1% | agreement within the screening band |
| definition/calendar candidate | 1–5% | possible definition or calendar effect |
| scope/vintage candidate | 5–10% | possible scope or vintage effect |
| unresolved | >10% | discrepancy requiring attribution |

The labels are hypotheses, not confirmed causes. Europe and Latin America/Caribbean differences are large enough that scope/vintage metadata should be obtained before causal interpretation.

### 4.3 Lineage, not correlation

`SOURCE_LINEAGE_GROUPS` explicitly assigns:

- `un_wpp_owid → UN_WPP_family`;
- `world_bank_wdi → UN_WPP_family`.

Level correlation is reported as a diagnostic only. It cannot establish independence or shared ancestry.

### 4.4 Shared-ancestry fusion

When both inputs belong to one effective lineage:

`fused_population = (UN_WPP + World_Bank) / 2`

and the fused sigma remains the empirical cross-source sigma; it is **not** divided by `sqrt(2)`. Single-source rows pass through with `n_effective_sources = 1`.

For explicitly distinct lineages, the implementation supports inverse-variance fusion:

`w_s = 1 / sigma_s^2`, `fused = sum(w_s X_s) / sum(w_s)`, `var = 1 / sum(w_s)`.

The empirical sigma is estimated per country from at least five overlapping years, with dataset-median and 1.5% fallbacks. For the current related sources it is a lower bound on total population uncertainty.

## 5. Scenario uncertainty propagation

### 5.1 Why capacity sigma is not empirical

The input provides no direct country-level capacity-error distribution. Generation-side Ember/EI differences measure a different quantity and confound scope, vintage and generation reporting. They are not used as capacity sigma.

`tables/uncertainty_assumptions.json` instead records pre-declared scenario assumptions in percent:

| component | low | central | high |
|---|---:|---:|---:|
| independent capacity reporting | 1.0 | 3.0 | 10.0 |
| region-common capacity reporting | 0.5 | 2.0 | 5.0 |
| population independent floor | 0.2 | 0.5 | 1.5 |
| global-common population | 0.2 | 0.5 | 1.5 |
| coverage | 2.0 | 10.0 | 25.0 |
| classification/version | 0.5 | 2.0 | 5.0 |

These are sensitivity assumptions, not calibrated probabilities.

### 5.2 Country simulation

For relative standard deviation `sigma`, a mean-one lognormal multiplier is:

`M = exp(sigma × Z − sigma² / 2)`, `Z ~ N(0,1)`.

For country `i` in region `r`:

`capacity_draw_i = capacity_i × M_cap_independent_i × M_cap_region_r × M_class_global`

`population_draw_i = population_i × M_pop_independent_i × M_pop_global`

`W_draw_i = capacity_draw_i × 10^6 / population_draw_i`.

The point estimate is the deterministic observed ratio. Country rankings require all three technologies and population in the requested year; missing technologies are not treated as zero.

### 5.3 Paired rank inference

For each pair `(i, j)`, draws are paired within the same simulation and the difference `W_draw_i − W_draw_j` is formed. Marginal 95% percentile intervals are reported, but rank decisions use simultaneous intervals:

- all pairs: tail probability `alpha / (2 × m_all)`;
- Top-5: tail probability `alpha / (2 × 10)`.

The Top-5 verdict is at familywise 5%. “No difference resolved” means failure to resolve, not equality.

### 5.4 World-series construction

Let `C_t` be reported solar PV + wind + geothermal capacity in countries with both capacity and population, `P_t` their fused population, and `G_t` global population.

| indicator | point formula | uncertainty applied |
|---|---|---|
| reporting-country W/person | `C_t × 10^6 / P_t` | capacity + population |
| reported capacity/global person | `C_t × 10^6 / G_t` | capacity + coverage + population |
| fixed-panel W/person | `C_fixed,t × 10^6 / P_fixed,t` | capacity + population |
| fixed-panel reported/global person | `C_fixed,t × 10^6 / G_t` | capacity + population |

Coverage is `100 × P_t / G_t`. The fixed panel requires all three technologies and population in every year 2000–2024. It currently contains nine countries.

The reported-capacity/global-person indicator is **not** global renewable capacity per capita. Its point numerator is incomplete by construction, and its interval includes an explicit coverage scenario. That coverage multiplier is a symmetric sensitivity assumption around the reported numerator; it does not impute missing capacity and the interval is not a global-capacity interval.

### 5.5 Sensitivity and synthetic coverage test

Low, central and high scenarios are run through the same country and world engines. `tables/uncertainty_sensitivity.csv` reports interval widths and Top-5 conclusions.

A unit test simulates known capacity and population truths under the declared lognormal model and checks empirical 95% interval coverage across 400 synthetic replicates. This tests the interval engine under its own model; it does not calibrate real-world capacity uncertainty.

## 6. Volatility and DQI

### 6.1 Volatility

For 2010–2024 annual capacity additions, `CV = standard_deviation(additions) / mean(additions)`. High CV can reflect real deployment dynamics, restatements or re-basing. It is descriptive, not a fault diagnosis.

### 6.2 DQI

Five dimensions are normalised to [0,1] and equally weighted:

- completeness;
- cross-source agreement;
- severe anomaly rate;
- volatility;
- timeliness.

The composite is `100 / (1 + exp(-2 × (s − 0.5)))`. Equal weights are a design choice. PCA is diagnostic only. In the current run PC1 explains 43.3% of variance but has a concentrated cross-source loading (0.965), so it does not validate the weights. DQI is not a calibrated probability of reliability.

## 7. Known limitations and excluded claims

1. No active-capacity identification is performed.
2. No firm-capacity, ELCC or storage estimate is produced.
3. Capacity uncertainty scenarios are assumptions, not empirical error distributions.
4. UN WPP and World Bank population share ancestry; their spread is a lower bound.
5. Reporter composition and population coverage change over time.
6. The fixed panel is balanced but small and not globally representative.
7. The 2025 vintage is partial.
8. Physical flags are candidate inconsistencies, not proof of source error.
9. Regional source differences have candidate scope/vintage explanations, not identified mechanisms.
10. The solar cost/capacity fit is descriptive and non-causal.

## 8. Reproducibility and tests

`python run_all.py` executes download, cleaning, analysis, claim adjudication, figures and narrative, then verifies all declared artefacts and checks that derived outputs were rewritten. `python run_all.py --verify-only` checks existence.

The test suite covers:

- MW/GW conversion and original-unit preservation;
- ISO3 population alignment despite publisher label variants;
- lineage-aware fusion without pseudo-independent sqrt(2) precision;
- scenario ordering and common shocks;
- paired-difference rank tests and Top-5 familywise conclusions;
- strict fixed-panel construction;
- world numerator/denominator/scope fields;
- synthetic-truth interval coverage;
- atomic replacement, hash mismatch behaviour, failed HEAD/GET behaviour, World Bank retry/cache/force;
- complete/stale artefact verification;
- validation, volatility, Benford and claim-regression checks.

All random draws use fixed seeds. Raw provenance, cleaning logs, analysis logs, scenario assumptions and claim verdicts are retained alongside the outputs.
