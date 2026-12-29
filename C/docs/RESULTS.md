# Results summary (auto-generated from authoritative tables)

Authoritative panel: 17,471 rows, 147 countries, 2000-2023. It contains only ELECCAP, renewable, off-grid electricity leaf technologies. The 2023 world total is **11,143.2 MW**.

## 1. Renewable capacity per capita

* Off-grid renewable capacity: median **0.898 W/person**; total renewable capacity: median **81.518 W/person**.
* MW/person is converted to W/person with `1e6`. Intervals propagate explicitly uncalibrated capacity scenarios and 1.5% population error; they are not calibrated confidence intervals.

## 2. Rolling-origin forecasting

* Production model set: `naive_last, naive_drift, arima, damped_trend`.

* TFT status: **negative_result_excluded**.

| model | median MAPE (%) | mean MAPE (%) | median RMSE (MW) |
|---|---|---|---|

| naive_last | 16.6 | 39.7 | 0.35 |

| naive_drift | 17.9 | 52.3 | 0.58 |

| arima | 19.3 | 44.1 | 0.50 |

| damped_trend | 22.5 | 48.8 | 0.60 |

| tft | 30.1 | 72.9 | 0.69 |

| tft_covariates | 32.3 | 76.2 | 0.76 |

* Selected-model global 2030 sum: **14,045.7 MW**. This is a conditional point forecast. Country conformal intervals are not aggregated because cross-country forecast-error correlation is not identified; no aggregate interval is attached to this sum.

* Walk-forward split-conformal coverage across horizon/size regimes: **90.1%** on 1764 scores; calibration uses earlier origins only.

## 3. Forward anomaly diagnostics (negative result)

Fit window <=2018; evaluation window 2019-2023. Features are past-only.


| track | detector | precision | recall | ROC-AUC |
|---|---|---|---|---|

| value_anomaly | robust_z | 0.003 | 1.000 | 0.559 |

| value_anomaly | isolation_forest | 0.026 | 1.000 | 0.950 |

| value_anomaly | autoencoder | 0.016 | 1.000 | 0.918 |

| value_anomaly | logistic_cv | 0.002 | 1.000 | 0.281 |

| reporting_discontinuation | robust_z | nan | nan | nan |

| reporting_discontinuation | isolation_forest | nan | nan | nan |

| reporting_discontinuation | autoencoder | nan | nan | nan |

| reporting_discontinuation | logistic_cv | nan | nan | nan |


All detectors flag nearly the whole evaluation window (recall 1.000 with precision 0.002-0.026), so the high ROC-AUC reflects extreme class imbalance, not usable detection. This module is reported as a negative result: fixed-threshold anomaly scores do not identify revision events in this panel and are not used downstream. The revision early-warning module (19) replaces this approach.

## 4. Conditional storage economics

| technology | LCOS (USD/kWh) | charge eff. | discharge eff. | RTE | replacement (yr) |
|---|---|---|---|---|---|

| THES packed-bed | 0.111 | 0.750 | 0.750 | 0.562 | 30.0 |

| Li-ion LFP | 0.177 | 0.960 | 0.960 | 0.922 | 11.0 |

| VRFB flow | 0.188 | 0.900 | 0.900 | 0.810 | 20.0 |

| Lead-acid | 0.340 | 0.900 | 0.900 | 0.810 | 4.4 |

| LAES | 0.347 | 0.750 | 0.750 | 0.562 | 22.2 |

LCOS includes charging cost, O&M and replacements. Crossover tables are conditional scenario grids; no universal country cost-superiority claim is made.

## 5. Physical MILP scenarios

* 24 conditional island scenarios; maximum SOC capacity violation `2.274e-13` kWh; maximum energy-balance residual `3.252e-09` kWh.
* The model uses separate charge/discharge efficiencies, non-negative SOC, cyclic energy conservation, charging cost, battery replacements, O&M, off-grid PV capex and diesel logistics.

## 6. Baseline-group association (not causal)

* Cross-fitted adjusted association: **0.419** (sampling SE 0.268; 95% CI [-0.10718258559182153, 0.9447223784911034]).
* Treatment is a 2010 low-access baseline characteristic, not a policy. GDP and population are 2010 baseline values. No causal effect is identified.

## 7. Claimed off-grid growth vs survey access change

* Spearman rho = **0.261** (n=116).
* This survey comparison does not run VIIRS and cannot validate off-grid deployment or distinguish supply modes. The satellite pipeline is reported separately by `34_viirs_validation.py`.

## 8. Retirement scenarios

* Reported 2023 stock: **11.143 GW**; functioning-stock scenarios: **9.604-7.592 GW**.
* Weibull parameters are scenario extrapolations, not estimated service lives. Missing years are carried forward and negative revisions are separated from additions.

## 9. Active-capacity partial identification

* Conditional 2023 functioning-capacity bounds: **4.623-14.658 GW** around reported stock 11.143 GW.
* Parameter status: `not_externally_identified`. Bounds are conditional on the stated Weibull grids and reporting-revision envelope, not externally calibrated service-life estimates.

## 10. Capture overlap and conditional partial identification

* 2021/2024 same-system overlap: n1=1596, n2=1746, n11=1316.
* Capture independence is not credible; Lincoln-Petersen values are independence scenarios, not identifiable lower bounds.

* Dependence-aware conditional population bounds under the stated capture assumptions: **2,026-3,544** country-years.

## 11. Hourly resource-load reliable-capacity scenarios

* 8 countries and 80 resource/load/storage scenarios; median 4 h evening-peak capacity credit = **24.6%**.
* NASA POWER hourly GHI is modelled resource; load shapes are synthetic. The metric is an ELCC-like screening scenario, not empirical national ELCC.

## 12. Leave-one-technology-out sensitivity

* The 'Other solid biofuels (electricity)' family is **45.7%** of the 2023 reported world stock (6,054 vs 11,143 MW); its top-5 countries hold **94.0%** of the family.
* Without the family, the functioning-stock bounds fall from **4.62-14.66 GW** to **2.97-7.87 GW**, and the 2030 baseline forecast from **14,046** to **8,009 MW**.
* Headline off-grid totals, rankings and forecasts are materially dependent on one technology family. Both views are reported; neither is a revised official estimate. See `tables/technology_sensitivity_summary.json` and `tables/technology_loo_ranking.csv`.

## 13. Empirical vintage dispersion

* Across the four official PDF vintages, the share of identical cells that change between adjacent vintages is **58%** (2021->2022), **27%** (2022->2023) and **16%** (2023->2024).
* Among changed cells, the median robust log-ratio sigma is **0.80**, one to two orders of magnitude above the 0.01 shared-vintage assumption used in A.
* Most cells are carried forward unchanged; revision uncertainty is dominated by idiosyncratic country revision, not by the shared-vintage common term. This is a consistency check, not a recalibration; the 2021 PDF is the Spanish edition and part of its dispersion is extraction noise.

## 14. VIIRS independent observational check

* Verified real annual composites: 2021, 2023; 171 countries in the zonal table and 171 complete country pairs.
* Descriptive Spearman rho between VIIRS log-change and off-grid capacity log-change: **-0.003** (n=116).
* VIIRS is an independent observational proxy with confounding and measurement error, not ground truth. The comparison cannot separate grid from off-grid drivers and is not causal validation.

## 16. Functioning-capacity pathway to 2030

* The 2030 gross forecast is **14,046 MW**; under the regular retirement scenario the functioning stock is **9,847 MW** (70% of gross), and under the early-loss scenario **6,524 MW** (46%).
* The scenario envelope (gross conformal band propagated through the same convolution) is **5,330-16,217 MW**.
* The pathway is a compound scenario (forecast x retirement), conditional on both; the envelope is not a probability interval. See `tables/active_pathway_country_year.csv`.

## 17. VIIRS subnational (admin-1) analysis

* 1967 admin-1 units across 99 off-grid countries (2021 and 2023 composites).
* Within-country admin-1 light Gini vs national off-grid density: Spearman rho = **0.0759** (p = 0.4554, n = 99).
* The design remains ecological: capacity is a country-level treatment and the analysis cannot identify within-country deployment effects.

## 18. Figures

* Figure 1 | Authoritative electricity-only, renewable, leaf-node off-grid capacity. Parent/child overlaps and cooking capacity are excluded.
* Figure 2 | Rolling-origin accuracy across multiple origins and horizons. Blue models are in the production ensemble; grey TFT rows are diagnostic and excluded unless they beat the best simple baseline by 5%.
* Figure 3 | Forecasts use the authoritative panel and the rolling-origin selected model set. Bands are leakage-safe split-conformal intervals calibrated on earlier origins by horizon and size regime; coverage is reported separately and is not guaranteed under distribution shift.
* Figure 4 | Forward anomaly evaluation. Features are past-only; scalers, imputers and detectors are fit on <=2018 and scored on 2019-2023.
* Figure 5 | Per-country revision volatility across adjacent IRENA vintages. This is a descriptive audit metric, not a calibrated error probability.
* Figure 6 | Descriptive association between revision volatility and 2020 baseline GDP per capita. No causal interpretation is made.
* Figure 7 | Descriptive DQI for audit prioritisation. It is not a calibrated probability of reliability and is not used as a causal weight.
* Figure 8 | Off-grid renewable electricity capacity per capita. MW/person is converted to W/person with 1e6. Intervals propagate explicitly uncalibrated capacity scenarios and population error.
* Figure 9 | Conditional LCOS by storage technology and duration. RTE is charge efficiency times discharge efficiency; charging cost, O&M and replacements are included.
* Figure 10 | Conditional crossover across off-grid PV cost, storage autonomy, diesel price and logistics. Values are shares of scenario cells, not empirical country win rates.
* Figure 11 | Storage-demand screening scenario for the authoritative fleet; total=38.5 GWh. This is not observed storage capacity.
* Figure 12 | This survey comparison does not run VIIRS. World Bank survey access includes grid and off-grid electrification, so it cannot validate off-grid deployment; the real satellite pipeline is reported separately in module 34.
* Figure 13 | Irradiance-normalised energy-yield index. It is not reliable capacity, ELCC or an hourly capacity-value measure.
* Figure 14 | Conditional CAGR scenarios with bootstrap dispersion. Probabilities are scenario outputs, not calibrated forecast probabilities.
* Figure 15 | Physical plausibility audit flags and theoretical PV capacity-factor screening. Flags are audit items, not proof of fraud or error.
* Figure 16 | Retrospective masked-cell imputation error (n=441 masked cells). (a) MAE and RMSE: linear interpolation beats MICE-lite and KNN by ~20x because off-grid capacity series are smooth and monotone; ML imputers overshoot at structural breaks. (b) MAPE on a log scale is dominated by near-zero cells and is not a meaningful ranking criterion here. This is not a forward forecasting test; imputed values are not used as forecast features.
* Figure 37 | Scenario reliable-capacity credit per 1 MWac reference PV at a 1% annual unserved-energy target, using hourly resource, synthetic flat and evening-peak local-time loads, and chronological PV/battery dispatch. Storage has separate charge and discharge efficiencies, a 10% minimum SOC, and a 1 MW power rating per 1 MWac PV. NASA POWER hourly GHI (modelled, not ground-observed). Loads are synthetic scenarios, not observed country load. This is an ELCC-like scenario metric, not empirical national ELCC or a national fleet-adequacy result.
* Figure 38 | Descriptive observational association between VIIRS annual-composite nighttime-light change and authoritative off-grid capacity/beneficiary change, 2021–2023. VIIRS is an independent observational proxy, not ground truth; the analysis is not causal and cannot separate grid from off-grid drivers.
* Figure 39 | Leave-one-technology-out sensitivity of headline off-grid results to the 'Other solid biofuels (electricity)' family, the largest single technology family. All values are conditional reported-stock or scenario aggregates, not observed functioning capacity.
* Functioning-stock pathway to 2030: forecast gross stock convolved with the regular/early Weibull retirement scenarios of module 22; the envelope propagates the gross forecast conformal band through the same convolution and is a scenario envelope, not a probability interval.
* Subnational VIIRS negative result. (a) Within-country admin-1 light inequality (2023) versus national off-grid capacity per capita: no association. (b) Country mean admin-1 light in low- vs high-density halves: no significant difference, and the direction is opposite to the 'lights follow capacity' hypothesis. The country-level negative result (module 34) is not an aggregation artifact; the design remains ecological.
* Figure 20 | Table-driven evidence chain from the authoritative measurement panel through forecasts, storage and reliable-capacity scenarios to a separate VIIRS observational check. Every number is read from a result table; scientific boundaries are stated explicitly.

## Scientific limitations

* Single-source capacity statistics; no independent operational-capacity census.
* Retirement and uncertainty parameters are scenarios, not externally calibrated estimates.
* No observed national hourly load or fleet-dispatch validation; module 33 is an ELCC-like scenario, not empirical national ELCC.
* Survey access cannot separate grid from off-grid; the survey comparison is not independent validation. The separate VIIRS module uses verified real rasters but remains a confounded observational check, not ground truth or causal evidence.
* Headline totals depend materially on the biofuels family; leave-one-technology-out results are reported but do not remove the dependence.
* The IRENA 2021 generic statistics were obtained from a public mirror (irena.org returned 403); mirror-vs-official reconciliation is reported separately and revision claims are conditional on that check.
* Baseline-group associations are not policy causal effects.
