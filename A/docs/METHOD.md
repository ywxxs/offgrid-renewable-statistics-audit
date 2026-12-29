# METHOD — OffGrid-SDG7 methodology

## 1. Research question

This project studies the measurement object, scope error, source provenance, revision process and uncertainty propagation of off-grid renewable energy statistics. The goal is not to treat reported values as truth directly, but to establish a traceable, testable, falsifiable measurement process.

## 2. Data sources

| Input | Use | Provenance note |
|---|---|---|
| IRENA Off-grid Renewable Energy Statistics 2024 | off-grid authoritative capacity, leaf nodes | dedicated off-grid statistical production system |
| IRENA Renewable Energy Statistics 2024 | total renewable capacity, generation, SDG 7.b.1 | original statistical production system |
| IRENA 2021 historical edition | revision history | same institution as the 2024 edition, different vintage |
| UN SDG 7.b.1 | total-renewable reconciliation | fed by IRENA, a same-progeny source |
| World Bank / OWID | population, electrification rate, GDP, Gini, line losses | partly shares UN WPP denominators |
| PV-GIS TMY | hourly irradiance and the energy index | independent resource observation |

Every raw file records URL, download date, SHA-256, bytes, publisher, distributor and licence.

## 3. The authoritative data contract

Authoritative off-grid capacity panel: `data/processed/offgrid_renewable_capacity_panel.parquet`.

Hard rules:

1. 2024 off-grid capacity uses the dedicated extract; that source is itself off-grid renewable statistics, filtered by `ELECCAP/MW` and a technology whitelist;
2. the generic Renewable Energy Statistics extract is used only for the total-renewable construct, generation and cross-version audit;
3. technology leaf nodes only; parent totals are never summed together with subclasses;
4. heat capacity such as `THECAP`, solar cookers and ethanol cookers never enters electricity capacity;
5. capacity units are uniformly MW, generation uniformly GWh;
6. missing stays NaN, true zero stays 0;
7. the country–year master table aggregates only from the authoritative panel;
8. the 2023 electricity leaf-node checksum is **11,143.169 MW**; this value is used for the A/C cross-project consistency test.

Indicator names:

```text
total_renewable_capacity_w_per_capita
offgrid_renewable_capacity_w_per_capita
renewable_generation_kwh_per_capita
```

The off-grid indicator is a sub-indicator of the total-renewable indicator; the two are never added.

## 4. Cleaning and validation

### 4.1 Technology classification tree

Parent-total rows (such as Biogas, Liquid biofuels, Solar energy and the same-named sub-technology of Solar thermal energy) are excluded from leaf-node totals when subclasses exist. Same-named rows without subclasses — renewable hydro, wind, geothermal and peers — are retained.

### 4.2 Five-layer validation

- L1: types, negative capacity, anomalous magnitudes, ISO3, years;
- L2: consistency of the generic IRENA detail recomputation with published SDG 7.b.1 (total-renewable construct);
- L3: generic IRENA vs OWID same-source version drift (total-renewable construct);
- L4: generic generation/on-grid capacity physical constraints; off-grid generation physical constraints use authoritative-panel capacity + generic generation;
- L5: off-grid annual cliffs/pulses and Benford forensics use the authoritative panel only.

All flags keep attribution, `validation_scope` and input scopes; nothing is silently deleted. `irena_2024_validated.parquet` carries only the generic generation / total-renewable / SDG scopes; off-grid capacity validation is written separately to `offgrid_renewable_capacity_validated.parquet` and `offgrid_validation_flags.csv`. A non-rejection by Benford cannot prove absence of fabrication, and a significant deviation cannot by itself prove fabrication.

### 4.3 Physical dimensions

```text
generation_mwh = generation_gwh × 1000
capacity_factor = generation_mwh / (average_capacity_mw × hours)
0 <= capacity_factor <= 1
```

The current conceptual ladder uses end-of-year capacity as an approximation, flagged in the `capacity_basis` field; future runs should switch to annual-average or time-weighted capacity.

## 5. Provenance-aware fusion

IRENA detail data, IRENA published values and UN SDG 7.b.1 belong to the same provenance cluster. Fusion rules:

1. metadata takes priority over statistical signatures;
2. same-progeny sources count as one effective observation;
3. the within-cluster log mean serves as the point estimate;
4. uncertainty takes the larger of within-cluster dispersion and the global residual;
5. `1 / Σw` is no longer used to treat the three same-progeny sources as independent observations.

Outputs retain `n_effective_sources`, `fusion_mode`, `sigma_log_capacity` and `log_discrepancy`.

Naive three-source independent fusion serves only as a null control, demonstrating the precision overstatement caused by pseudo-replication.

## 6. Revision-history meta-science

For 2021→2024 same cells:

```text
revision_rate = (x_2024 - x_2021) / max(x_2021, epsilon)
rel_abs = |x_2024 - x_2021| / max(|x_2021|, |x_2024|)
```

- only years covered by both versions are compared;
- 2024 off-grid capacity reads the authoritative panel only; the 2021 generic mirror serves only as a cross-version comparison, with `capacity_scope_2024` / `capacity_scope_2021` recorded in outputs;
- missing and zero are distinguished;
- positive-start cells enter the true revision rate;
- newly reported and vanished cells are listed separately and never mixed into the revision rate;
- LogNormal is descriptive only; errors are not assumed normal by default;
- H1–H3 tests report effect sizes, p-values and sample sizes;
- forward early warning uses 2021-time-point features to predict large 2024 revisions, evaluated by AUC, Brier, hit rate and calibration.

The 2021 edition comes from a public mirror (irena.org 403; SHA-256 pinned; not an official release). `21_mirror_audit.py` quantifies the mirror's zero-fill artefact (93.7% of off-grid rows are exact zeros) and confirms that revision statistics use positive-start cells only (0→positive goes to `new_reporting`); the year-by-year total difference between mirror and official mixes classification scope with genuine revision and is reported only as a coverage difference. Revision conclusions are conditional on that audit.

## 7. Layered uncertainty

Off-grid capacity error decomposes as:

```text
log observed capacity
= log true capacity
+ independent country-year revision error
+ shared region-year-vintage error
+ shared vintage-common error
+ imputation error
+ measurement error
```

Population error propagates separately. The current region–year–version and version-common errors are explicit assumptions (log σ of 2% and 1% respectively); the country–year error is estimated from revision history with reasonable bounds of 5%–100%. The DQI never participates in probability conversion.

C's `36_vintage_sigma.py` tests these assumptions against the four official PDFs: most cells are unchanged between adjacent versions, revisions concentrate in a few cells, and the dispersion of changed cells far exceeds the 1% shared assumption. The version-common term is therefore not the dominant uncertainty; the country term carries revision uncertainty. The test is a consistency check, not a recalibration.

In every simulation, all countries of the same `(region, year, source_vintage)` share one regional shock, and all years of the same `source_vintage` share one version shock; country–year shocks are mutually independent. Country intervals, the reporting-country global aggregate and the 2022 ranking pairwise comparisons reuse the same draws; independent marginal normals are never regenerated for different downstream uses.

Monte Carlo outputs:

- total renewable capacity W/person with CI;
- off-grid renewable capacity W/person with CI;
- per-country, region–year–version and version-common sigma;
- `country_shock_id`, `region_year_vintage_shock_id`, `vintage_common_shock_id`;
- reporting-country aggregate variance decomposition and the cross-year covariance matrix;
- imputation flags, error sources and the reporting-country population scope.

Internal diagnostics include:

1. randomly masking observed positive-capacity cells and comparing recovery error of linear, MICE, KNN and ensemble imputation;
2. masking one same-progeny fusion source at a time and assessing the remaining sources' recovery of the held-out source;
3. checking coverage on synthetic truth with known country, region–year–version and version-common covariance structure.

These diagnostics are not external calibration and cannot prove that the current σ assumptions are calibrated against independent truth.

## 8. Rankings and inequality

Ranking significance uses Monte Carlo intervals of pairwise differences. The top five additionally outputs all 10 pairwise comparisons; the full pairwise output `sdg7_pairwise_covariance.csv` reports covariance, correlation, difference variance and shared-shock identifiers. Marginal CI overlap is display only and never used to infer all ranking relations.

OEI is a descriptive energy-justice index synthesised from the off-grid share, Gini and the electricity gap; it is not a causal policy effect.

## 9. Nameplate and the energy index

PV-GIS hourly irradiance is used to compute:

```text
specific_yield = eta × GHI × (1 - losses)
CF_pv = specific_yield / 8760
energy_index = nameplate × CF_pv / mean(CF_pv)
```

The index is an irradiation-normalised average energy-output index, not reliable capacity, capacity credit or ELCC. Reliable capacity must further match resource and load timing, storage and reliability targets.

## 10. The conceptual ladder and descriptive associations

L1 nameplate → L2 energy index → L3 generation → L4 available → L5 affordability proxy → L6 energy-service proxy.

The cross-sectional OLS of `access_pct ~ log(capacity_per_capita) + region` reports descriptive associations only. Sample selection, reverse causality and omitted variables prevent interpreting it as the causal effect of "each additional installation delivers X electrification".

## 11. The 2030 baseline pathway

Bootstrapping the 2015–2022 annual growth rates of reporting-country renewable capacity extrapolates a 2030 distribution. The result is a comparison of a baseline pathway with the COP28 target, not a mathematical proof that "the target is unreachable"; the reporting-country aggregate is also not a complete global total.

## 12. Known limitations

1. IRENA capacity remains a single reporting system with limited independent truth;
2. the revision history has only two versions, making method changes hard to separate fully from real data changes;
3. region–year–version / version-common errors are explicit assumptions, not yet calibrated against external independent truth; internal masking backtests and synthetic coverage do not replace external calibration;
4. the DQI has not completed external validity calibration and serves only as an audit priority;
5. the energy index is not reliable capacity;
6. cross-sectional associations are not causal effects;
7. reporting-country coverage changes affect historical series;
8. the VIIRS independent observation is not yet complete in this repository;
9. the 2021 mirror carries classification and encoding residual noise; the zero-fill artefact has been excluded from revision statistics, but classification-mapping and encoding differences cannot be fully excluded;
10. per-capita rankings are dominated by microstates and territories; the population-threshold sensitivity table is published, and rankings are never interpreted as national performance.
