# Claim Register — claims, evidence and status

**RePipeline** · every conclusion records its evidence, derivation, falsifier, actual test and current status.

Status meanings:

- `SURVIVES`: passes tests within the stated scope;
- `BOUND`: holds only under explicit assumptions or data ranges;
- `ROBUST`: stable across the sensitivity designs tested;
- `UNRESOLVED`: current data cannot identify the mechanism;
- `NOT_SUPPORTED`: the original strong claim should be withdrawn.

The default scope of capacity conclusions is **reporting-country solar PV, wind and geothermal**, not complete global renewable capacity. Global generation conclusions are kept separate from capacity conclusions.

---

## C1 · World generation total and the sum of nine components agree within 0.72%

**Claim**: the absolute residual between the published World total generation and the sum of nine generation components does not exceed 0.72%.

| Item | Content |
|---|---|
| Evidence | `tables/constraint_generation_balance.csv` |
| Derivation | per entity-year, `100 × (published_total − component_sum) / published_total` |
| Falsifier | any World year with absolute residual > 1% |
| Test | full constraint graph; World maximum absolute residual 0.72% |
| Status | **SURVIVES** (the arithmetic identity only) |

## C2 · Long historical regional series carry energy-balance residuals over 1985–2003

**Claim**: residuals of 127 regional entity-years exceed 0.1%, and the violations end in 2003; the maximum absolute residual is about 17.5%.

| Item | Content |
|---|---|
| Evidence | `tables/claim_c2_violations.csv`, `tables/claim_c2_test_results.csv`, `tables/claim_c2_verdict.json` |
| Derivation | same as C1, focused on the plain long historical regional series |
| Falsifier | violations caused by missing components or rounding; violations extending beyond 2003; no difference in period distribution |
| Test | 127/127 violating rows have all nine components; large-series residuals > 11%; Mann–Whitney p ≈ 2.3e-47; 7/8 entities' last violation falls in 1999–2003; mixed signs |
| Mechanism | **UNRESOLVED**. Divergent country composition is a candidate explanation only; pre-2000 member-state series are insufficient to recompute the historical composition |
| Status | **SURVIVES** (the arithmetic residual pattern); mechanism **UNRESOLVED** |

## C3 · Ember versus EI regional differences come mainly from scope

**Claim**: the Europe and Latin America/Caribbean mean differences of about +28.7% and +24.4% may be related to geographic scope or vintage.

| Item | Content |
|---|---|
| Evidence | `tables/reconciliation_generation_overview.csv`, `tables/independence_audit.json` |
| Derivation | 12 named series, 483 year-pairs; relative difference bands |
| Falsifier | if differences remain > 20% after unifying member composition and vintage, the scope explanation is weakened |
| Test | difference bands computed; unified-composition historical metadata not obtained |
| Status | **BOUND**: scope/vintage is a candidate attribution, not a proven mechanism; the level correlation is diagnostic only |

## C4 · UN WPP and World Bank populations are not independent replicates

**Claim**: the two sources share upstream methodology, and their agreement is a lower bound on population uncertainty.

| Item | Content |
|---|---|
| Evidence | `tables/population_independence_audit.json`, `tables/reconciliation_population.csv`, `tables/population_fused.csv` |
| Derivation | explicit `SOURCE_LINEAGE_GROUPS` metadata; country-name variants aligned by ISO3 |
| Falsifier | documented evidence that the two upstream provenances are fully independent |
| Test | 5,208 paired population rows (5,184 country-year + 24 World aggregate-year); both sources map to `UN_WPP_family`; fusion mode `shared_ancestry_collapsed` |
| Rule feedback | fused values average; sigma is not divided by `sqrt(2)`; single-source rows pass through |
| Status | **BOUND**: effective source counts follow the explicit provenance assumption; the empirical spread remains a lower bound |

## C5 · Top-5 per-capita capacity rankings are only partially resolvable under scenario uncertainty

**Claim**: "marginal interval overlap" can no longer be used to declare all Top-5 ranks unresolved. In the central scenario, 7/10 Top-5 pairwise differences exclude zero at the Bonferroni familywise 5% level.

| Item | Content |
|---|---|
| Evidence | `tables/percapita_capacity_with_ci.csv`, `tables/ranking_pairwise_comparisons.csv`, `tables/top5_rank_conclusion.json`, `tables/uncertainty_sensitivity.csv` |
| Derivation | 27 three-technology complete reporting countries; 2,000 paired Monte Carlo draws; Bonferroni over the 10 Top-5 comparisons |
| Falsifier | no Top-5 difference resolvable under any reasonable pre-set scenario; or an error in the pairwise-interval or multiple-comparison implementation |
| Test | familywise-significant pairs 9/7/3 in low/central/high; at least one pair resolvable in all three; the exact significant set changes with assumptions |
| Status | **BOUND**: partial rank separation is robust to scenarios; the specific separation pattern is not. Failure to exclude zero is not equality |

## C6 · Capacity-factor violations are candidate data inconsistencies

**Claim**: of 6,740 matched rows, 282 exceed the technology envelope or the hard screening bound, and 124 have CF > 0.95; these are candidate inconsistencies, not proven errors.

| Item | Content |
|---|---|
| Evidence | `tables/layer4_physical_flags.csv`, `tables/claim_c6_envelope_sensitivity.csv`, `tables/claim_c6_verdict.json` |
| Derivation | `CF = E×1000/(P×8760)`, against engineering screening envelopes |
| Falsifier | the anomalous set vanishes completely under a substantially different envelope; or metadata prove capacity/generation definitions identical and time-averaged |
| Test | robust-quantile envelope Jaccard 0.972; ±20% upper-bound counts 227–505; the CF > 0.95 subset does not change with the technology envelope |
| Status | **ROBUST** (anomalous mass to envelope width); cause **UNRESOLVED** |

## C7 · The 2025 generation vintage is incomplete

**Claim**: 2025 has only 126 reporting entities versus 198 in 2024 and a maximum of 214; the headline uses 2024.

| Item | Content |
|---|---|
| Evidence | `tables/vintage_completeness.csv` |
| Derivation | per-year entity counts, non-zero cells and coverage drop |
| Falsifier | 2025 coverage reaches 90% with no zero-filled regional series |
| Test | 2025 = 126 (58.6%), 2024 = 198 (92.1%) |
| Status | **SURVIVES** |

## C8 · Benford tests detect no regional first-digit deviation

**Claim**: the current sample shows no Benford deviation at the 5% level; this does not prove the data are genuine.

| Item | Content |
|---|---|
| Evidence | `tables/benford_forensics.csv` |
| Derivation | first-digit counts chi-square test, df = 8; small samples not rejected |
| Falsifier | any adequately sampled region with p < 0.05 |
| Test | 14 tests; all currently conformant; North America / South Asia flagged as insufficient samples |
| Status | **SURVIVES** ("no deviation detected" only) |

## C9 · Reporting-country new-installation volatility has descriptive value

**Claim**: the median CV of 2010–2024 country-technology new installations is 1.70.

| Item | Content |
|---|---|
| Evidence | `tables/volatility_capacity.csv`, `tables/volatility_regional.csv` |
| Derivation | `CV = sd(annual_additions) / mean(annual_additions)` |
| Falsifier | the median is far below 1 and uncorrelated with correction/rebasing indicators |
| Test | median 1.70; descriptive comparison against stock flags |
| Status | **BOUND**: high volatility can come from real deployment, corrections or rebasing, and cannot alone diagnose a data problem |

## C10 · The equal-weight DQI design is not supported by PCA

**Original claim**: the five dimensions are sufficiently independent for PCA to support equal weighting.

| Item | Content |
|---|---|
| Evidence | `tables/dqi_pca_diagnostic.json` |
| Derivation | five-dimension PCA; PC1 variance share and loadings |
| Test | PC1 = 43.3%, but the cross-source loading is 0.965 and loadings concentrate |
| Status | **NOT_SUPPORTED**. PCA does not validate weights; the DQI is only a descriptive audit ordering, not a reliability probability |

---

## Conclusions explicitly excluded

B currently does not claim:

- complete global renewable capacity;
- active capacity, effective capacity, reliable capacity or ELCC;
- storage power, duration or dispatch requirements;
- that capacity sigma has been empirically calibrated from generation differences;
- that Top-5 countries are equal;
- that physical flags prove source-data errors;
- that learning-curve slopes are causal learning rates.

These conclusions need additional capacity sources, hourly operation data, load/resource/outage data, provenance metadata and calibration evidence; they belong to downstream A/C work or future data upgrades.

## Usage

1. When citing a `BOUND` or `UNRESOLVED` result, cite its limitation as well.
2. New conclusions must write the falsifier first, then run the test.
3. `src/claim_c2_falsification.py` and `src/claim_c6_sensitivity.py` re-adjudicate on every full run.
4. No downstream project may rename `reported_capacity_per_global_person` as global per-capita renewable capacity.
