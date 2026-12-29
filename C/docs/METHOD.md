# METHOD — measurement contract, uncertainty scenarios and decision boundaries

## 1. Scientific scope

Project C studies how reported off-grid renewable electricity statistics can be
corrected for scope, propagated through explicit uncertainty scenarios, and
used in conditional forecasting and physical storage decisions.  It does not
claim that model complexity is a scientific contribution, that baseline-group
associations are causal, or that survey access validates off-grid deployment.

## 2. Authoritative data contract

`src/02_clean.py` consumes A's single physical authority and writes C's metadata-enriched materialised view. Capacity values are never re-cleaned or re-estimated in C. The sidecar records `upstream_path` and `upstream_sha256`; a hash mismatch is a hard failure. Run `A/src/02_clean.py` before the C pipeline; C does not fall back to an independent cleaning path.

| Panel | Content | Exclusions |
|---|---|---|
| `offgrid_renewable_capacity_panel.parquet` | `ELECCAP`, MW, renewable, off-grid electricity, non-overlapping leaf technologies | `THECAP`, cooking capacity, non-renewable rows, parent totals, of-which children |
| `offgrid_renewable_beneficiaries_panel.parquet` | `ELECACC`, thousands of people | `THEACC`, `BIOACC` |
| `total_renewable_capacity_panel.parquet` | separate reported total-renewable series | never added to off-grid capacity |

Zero is an observed value. Missing is not converted to zero in ratio metrics.
Negative capacity is excluded and retained in the raw audit flags.  Duplicate
keys are collapsed by maximum after flagging.  Pre-contract panels are archived
only as `audit_baseline_*` and are consumed only by audit modules 22 and 23.

All downstream modules call `common.load_authoritative_capacity()` or
`common.load_authoritative_beneficiaries()`.  Module 23 performs audit comparison
only; it never rescales a forecast, storage or causal output.

## 3. Renewable capacity per capita

Two distinct indicators are reported:

```text
offgrid_renewable_capacity_w_per_capita = offgrid_capacity_mw / population * 1e6
total_renewable_capacity_w_per_capita  = total_renewable_capacity_mw / population * 1e6
```

The off-grid indicator is a sub-indicator, not total SDG 7.b.1.  Monte-Carlo
intervals propagate an explicitly uncalibrated capacity-error scenario and
1.5% population error.  They are sensitivity intervals, not calibrated
confidence intervals.  DQI is a descriptive audit score and is not a
reliability probability.

## 4. Rolling-origin forecasting

Origins are 2013, 2015, 2017 and 2019, with horizons 1-4.  For every origin:

```text
train target last year <= origin
forecast first year = origin + 1
therefore train target last year < forecast first year
```

Models, in priority order:

1. last-observation naive;
2. naive drift;
3. ARIMA(1,1,1) with trend;
4. Holt damped trend;
5. compact TFT, diagnostic only.

TFT sequence and static features use years at or before the origin.  Sequence
and static scalers and missing-value fills are fit on training samples only.
No future covariates, full-sample z-scores or test-period imputation are used.
The production ensemble uses simple baselines plus TFT only if TFT improves
rolling-origin median MAPE by at least 5% relative to the best simple baseline.
Otherwise `tft_negative_result.json` records the negative result and TFT is
removed from the headline forecast.

Production intervals use leakage-safe split-conformal radii.  For each target
origin, calibration scores come only from earlier rolling origins; radii are
reported by horizon and country-size regime, with horizon clamping when a regime
has too few earlier scores.  Walk-forward coverage is reported in
`tables/conformal_coverage.csv`.  These are finite-sample calibration results,
not guarantees under arbitrary distribution shift.

## 5. Anomaly and revision diagnostics

Anomaly features are past-only: trailing medians, means and standard deviations
are shifted before computation.  Scalers, imputers, Isolation Forest,
autoencoder and logistic reference are fit on years <=2018 and evaluated on
2019-2023.  Labels are retrospective audit targets and may use later
information; predictors may not.

Revision early warning uses forward transitions.  Imputation medians are fit
on the training transition only.  Revision volatility versus GDP uses 2020
baseline GDP, not the maximum over 2000-2023.

## 6. Baseline-group association, not causal identification

The baseline group is defined by below-median electricity access in 2010.  It is
a country characteristic, not a policy treatment.  The two-period regression is
an adjusted association between that baseline group and 2010-2023 log solar
growth.  GDP per capita and population are 2010 values.

The cross-fitted partial-linear estimator reports an influence-function
sampling standard error:

```text
theta = sum(resid_T * resid_Y) / sum(resid_T^2)
IF_i  = resid_Ti * (resid_Yi - theta * resid_Ti) / mean(resid_T^2)
SE    = sd(IF) / sqrt(n)
```

The standard deviation across three random seeds is not used.  Subgroup
bootstrap differences are descriptive.  Module 20 reads the estimate and its
interval from the result table and propagates them only as scenario sensitivity.
No causal effect, DID or policy lever is identified by this design.

## 7. Claimed off-grid growth versus survey access change

The quantitative comparison in module 10 uses IRENA `ELECACC` beneficiary growth and World Bank survey electricity-access change. Survey access includes grid and off-grid electrification and therefore cannot validate off-grid deployment. Module 10 is explicitly marked `independent_validation=False`, `grid_offgrid_separable=False`, and `viirs_status=not_run_in_this_survey_comparison`. The real VIIRS raster pipeline is implemented and reported separately in `34_viirs_validation.py`.

## 8. VIIRS independent observational check

`34_viirs_validation.py` downloads the real VIIRS/VJ146A4 annual all-angle snow-free composites for 2021 and 2023 from the documented open mirror. Every ZIP is checked against pinned byte count and SHA-256 before extraction; the GeoTIFF hash and byte count are stored in a sidecar. Country statistics use pixel-center containment and cosine-latitude area weights, with the same standard China boundary and ten-dash rendering as the other maps.

The paired panel joins VIIRS change to authoritative off-grid capacity and beneficiary change. Correlations and regressions with baseline GDP/population controls are descriptive. VIIRS is an independent observational proxy, not ground truth: nighttime lights also respond to grid expansion, urban and industrial activity, airports, fishing, clouds, snow, sensor effects and spatial spillovers. The module reports `tables/viirs_zonal_stats.csv`, `tables/viirs_validation_panel.csv`, `tables/viirs_validation_summary.json`, `data/raw/viirs_sources.json`, and Figure 38. It sets `ground_truth=False`, `causal_identification=False`, `independent_validation=False`, and `grid_offgrid_separable=False`.

## 9. Storage physics and economics

Charge and discharge efficiencies are separate.  Round-trip efficiency is:

```text
RTE = eta_charge * eta_discharge
```

LCOS includes:

- initial capex and replacements at the earliest of cycle life, calendar life
  or degradation to 80% capacity;
- annual O&M;
- charging energy `discharged_kWh / RTE` and a charging-cost scenario;
- discounted discharged AC energy.

PV-plus-storage comparisons use off-grid PV LCOE scenarios rather than treating
utility-scale PV cost as an off-grid country estimate.  Diesel logistics are
added explicitly.  Results are conditional crossover grids.

The island MILP uses:

```text
PV + eta_discharge * discharge + diesel + unserved = load + charge
SOC_t = SOC_{t-1} + eta_charge * charge - discharge / eta_discharge
0 <= SOC_t <= battery_kwh
SOC_last = SOC_first
```

It also includes C/2 limits, diesel on/off gating, LPSP <=2%, battery
replacements, O&M, charging cost, off-grid PV capex and diesel logistics.
Acceptance tests check non-negative SOC and energy conservation.

## 10. Stock/flow and retirement scenarios

Reported stock is treated as a stock series.  Positive differences are gross
additions; negative differences are recorded as revisions and are not negative
installation cohorts.  Missing years are carried forward and counted.  The
first observed stock is an age-0 burn-in cohort.

Functioning stock is a Weibull cohort convolution.  Regular and early parameter
sets are scenario extrapolations, not estimated service lives.  Outputs are
capped at reported stock and labelled `scenario_extrapolation_not_estimated`.

The partial-identification layer evaluates a pre-declared grid of admissible
Weibull parameters and a common multiplicative reporting-revision envelope.  It
reports lower/upper functioning-capacity bounds by family and for the world.
The bounds are conditional on those grids and assumptions; they are not
externally calibrated service-life estimates.  Simulation recovery checks that
known truths drawn from the admissible grid fall inside the bounds, but this is
internal validation rather than external calibration.

## 11. Bass, SCM and capture overlap

Bass is fit directly to reported stock as a cumulative-adoption proxy.  Stock is
never cumsummed again.  SCM also uses reported stock directly.  Placebo results
are associational and depend on donor-pool assumptions.

The 2021 and 2024 capture lists come from the same reporting system.  They are
aligned by ISO3 and by the authoritative panel's region.  Lincoln-Petersen
values are reported only as independence scenarios.  Capture independence is
not credible, so no identifiable lower bound is claimed.  Module 25 also
intersects Fréchet bounds with explicit capture-probability and binary-
dependence constraints; the resulting intervals are conditional partial-
identification bounds, not externally calibrated population estimates.

## 12. Evidence chain and acceptance

`21_evidence_chain.py` reads every displayed number from result tables.
`14_report.py` generates `docs/RESULTS.md` from tables. `run_all.py` verifies
all declared artefacts and rejects outputs not rewritten by the current run.
`15_status.py` checks:

- authoritative scope and parent/child uniqueness;
- MW/person to W/person conversion;
- rolling-origin temporal contracts and input hashes;
- split-conformal calibration origins, finite intervals and walk-forward coverage;
- active-capacity partial-identification bounds and simulation recovery;
- TFT exclusion rules;
- RTE, SOC and energy conservation;
- hourly reliable-capacity resource provenance and reliability-target checks;
- verified real VIIRS raster byte counts, SHA-256 pins, country coverage and non-causal boundaries;
- Bass/SCM stock invariants;
- MSE/VIIRS/association boundaries;
- Makefile/run_all module consistency;
- document numbers and non-claims against tables.

## 13. Hourly reliable-capacity scenarios

`33_reliable_capacity.py` downloads NASA POWER hourly GHI for eight documented country reference points, records SHA-256 provenance, and combines it with explicitly synthetic flat and evening-peak load shapes. A chronological dispatcher serves load directly from PV, charges and discharges a battery with separate efficiencies, enforces minimum/maximum SOC and power limits, and prohibits simultaneous charge/discharge.

The module reports the maximum unit-peak load served per 1 MWac reference PV at a 1% annual unserved-energy target, with 0/2/4/6/8 h storage. This is an ELCC-like scenario metric. NASA POWER is modelled resource, the load is synthetic, and one reference point is not a national average; therefore the result is not empirical national ELCC or a fleet-adequacy conclusion.

## 14. Limitations

1. Single-source capacity statistics; no independent operational-capacity census.
2. Retirement and uncertainty parameters are not externally calibrated.
3. Hourly resource-load matching is implemented only for synthetic load scenarios; irradiance-normalised energy remains a separate average-energy index.
4. Survey access cannot separate grid from off-grid. Module 34 uses verified real VIIRS composites, but nighttime lights remain a confounded observation with measurement error, not ground truth or causal evidence.
5. Baseline-group associations are not policy causal effects.
6. Same-system capture lists do not identify a statistical lower bound without dependence assumptions.
