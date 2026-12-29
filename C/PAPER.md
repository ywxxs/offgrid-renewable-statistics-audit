# From Gross Installations to Conditional Energy Services: Functioning Capacity, Forecasting and Reliable Capacity of Off-Grid Renewables

*Companion paper C of the off-grid renewable energy statistics audit programme (repositories A, B, C and the umbrella audit).*

---

## Abstract

Off-grid renewable capacity statistics report gross installed stock, but decisions about energy services depend on capacity that still functions, that can be counted on during the evening peak, and that storage can make dispatchable. This paper completes the measurement chain from nameplate to conditional energy services, consuming the authoritative leaf-node panel of companion paper A under a hash-verified data contract and never re-cleaning capacity values. First, Weibull cohort convolution with two pre-declared retirement scenarios gives 2023 functioning stock of 9.604 GW (regular) and 7.592 GW (early-loss) against 11.143 GW gross — retirement gaps of 13.8% and 31.9%; under a parameter grid (lifetime scale × 0.75–1.5, shape × 0.8–1.2) with a ±25% revision envelope, the conditional interval is 4.623–14.658 GW, flagged not externally identifiable, with synthetic-truth coverage of 95.3% at country level (1,098/1,152) and 95.8% for region–year–vintage (138/144). Second, rolling-origin forecasting with a pre-declared rule — the time-series transformer enters the production ensemble only if it beats the best simple baseline by at least 5%, which it does not — yields conformal intervals whose walk-forward coverage is reported by horizon and country size. Third, composing the forecasts with the retirement scenarios, the 2030 gross forecast of 14,046 MW corresponds to 9,847 MW (regular) or 6,524 MW (early) of functioning capacity, with a scenario envelope of 5,330–16,217 MW: retirement consumes 30–54% of the gross stock within seven years. Fourth, a leave-one-out analysis shows the single solid-biofuels category (45.7% of the 2023 stock, 94% in five countries) moves the 2030 forecast from 14,046 MW to 8,009 MW (−43.0%), and both views are published with the dependency disclosed. Fifth, hourly resource–load simulation over eight countries and 80 scenarios gives an ELCC-like capacity credit with a median of 24.6% (range 16.4–35.0%) under a four-hour evening-peak scenario — near a twofold country difference under identical resource assumptions — and storage duration is a stronger sensitivity dimension than country. Sixth, levelised storage costs of 0.10–0.30 USD/kWh sit below diesel delivered costs of 0.40–1.05 USD/kWh across the scenario grid, with an explicit reversal near 0.30 USD/kWh. Seventh, real VIIRS annual composites (downloaded and hash-verified) show a country-level association of lights change with off-grid capacity change of ρ = −0.003 (n = 116, p = 0.97) — a descriptive null that validates neither deployment nor its absence. The implied capacity factor of the paired generation/capacity panel has a median of 0.195 with only 1.3% physically impossible observations, a reporting-consistency diagnostic rather than a physical capacity credit. All scenario results are conditional, not measurements; the paper's non-claims are published alongside its results.

**Keywords:** off-grid renewable energy; functioning capacity; partial identification; forecasting; reliable capacity; capacity credit; storage economics

---

## 1 Introduction

A megawatt of off-grid solar that was installed in 2010 and retired in 2018 still appears in the 2023 statistics of most countries. Reported gross stock — the questionnaire value IRENA publishes — counts it. Functioning stock does not. Reliable capacity asks a third question: how much of the surviving stock can be counted on during the evening peak. Storage economics asks a fourth: what does it cost to make the rest dispatchable. The four constructs differ by multiples, and public communication routinely conflates them.

This paper is the decision-layer companion of a three-repository audit programme. Companion paper A establishes the authoritative off-grid capacity panel and its measurement properties; companion paper B reconstructs the global generation and capacity base; this paper consumes A's panel directly — hash-verified, never re-cleaned — and completes the chain from gross installations to conditional energy services. Its questions are: how much of the reported stock still functions; how do the derived quantities behave under forecasting; what does the pathway to 2030 look like once retirement is priced in; which technology categories dominate the answers; and what can and cannot be said about reliable capacity and storage economics.

The paper's posture is deliberately conditional. Retirement parameters are scenario extrapolations, not estimated lifetimes; loads are synthetic shapes, unvalidated against real dispatch; the resource is modelled data. Every result is labelled with its identifiability status, and a published non-claims list marks what the data cannot support.

## 2 Data and the data contract

All capacity values enter through a single contract. Repository A's panel — renewable, off-grid electricity, mutually exclusive leaf nodes, end-of-year reported gross stock in MW, 2000–2023, 147 countries — is consumed directly with a recorded upstream path and SHA-256; a hash mismatch fails the run. The 2023 authoritative total of 11,143.2 MW reconciles class-by-class against the official PDF totals with a maximum difference of 0.072 MW. Beneficiary counts (ELECACC) and the separate total-renewable construct are consumed under the same discipline and are never added to the off-grid sub-indicator. VIIRS annual composites are downloaded, verified and recorded with product, licence and raster hashes; Natural Earth admin-1 boundaries provide the subnational geography. Resources come from NASA POWER hourly global horizontal irradiance (measured caches for eight countries, no synthetic fallback) and PV-GIS typical meteorological years.

## 3 Methods

### 3.1 Functioning capacity by cohort convolution

Positive increments enter surviving cohorts; negative revisions are handled separately and never converted into negative installations; missing years are forward-filled; first-year stock is burned in at age zero. Survival follows a Weibull form with two pre-declared scenarios: regular lifetimes per technology family, and an early-loss variant with more aggressive early failure. Partial identification is layered on top: a parameter grid (lifetime scale × 0.75–1.5, shape × 0.8–1.2) and a common multiplicative revision envelope (±25%) produce lower and upper bounds flagged `not_externally_identified` — the data themselves cannot choose among the scenarios.

### 3.2 Forecasting with information discipline

Rolling origins at 2013, 2015, 2017 and 2019 run forward chains in which the last training-target year is strictly earlier than the first forecast year. Candidate models are naive, drift, ARIMA, damped trend and a time-series transformer. The transformer enters the production ensemble only if it improves on the best simple baseline by at least 5% in the rolling backtest; otherwise the negative result is recorded. Production intervals use split-conformal radii calibrated only on earlier origins, with walk-forward coverage reported by horizon and country-size mechanism.

### 3.3 Reliable capacity and storage economics

Reliable capacity is computed by hourly simulation: NASA POWER irradiance drives a modelled resource, synthetic load shapes (evening-peak and all-day) and state-of-charge constraints define the dispatch problem, and the capacity credit is the ELCC-like fraction of nameplate that serves the target load. Storage economics compute the levelised cost of storage with charge and discharge efficiency set separately (round-trip efficiency is their product), charging cost, operation and maintenance, degradation and cycle/calendar replacement; hybrid sizing is a mixed-integer linear program with explicit state-of-charge, power and cyclic energy constraints.

### 3.4 Descriptive validation with independent observations

VIIRS annual composites provide an independent observational proxy: country zonal statistics are paired with the authoritative panel's capacity and beneficiary changes in a descriptive panel. The design is ecological; VIIRS is not truth, a running rate, or causal evidence, and the results are reported with their confounding boundaries. As a physical corroboration, the implied capacity factor pairs off-grid generation with capacity (2015–2022, 147 countries, 2,755 country–year–family observations) as a reporting-consistency diagnostic.

## 4 Results

### 4.1 Functioning capacity, 2023

The regular scenario gives 9.604 GW and the early-loss scenario 7.592 GW of functioning stock against 11.143 GW gross — retirement gaps of 13.8% and 31.9%. Per person in reporting countries, nameplate capacity is 2.19 W, while functioning capacity is 1.89 or 1.49 W — less than half the draw of a 5-watt LED bulb. The pre-declared parameter grid and revision envelope give a conditional interval of 4.623–14.658 GW. Synthetic-truth coverage checks show 95.3% at country level (1,098/1,152), 95.8% for region–year–vintage (138/144) and 100% at version and global levels — well calibrated against the nominal 95%, as an internal diagnostic rather than an external calibration.

### 4.2 Forecasts

The rolling backtests prefer simple models. The time-series transformer fails the pre-declared improvement rule and stays out of the production ensemble; the production forecast is a median ensemble of the simple models, and the conformal intervals' walk-forward coverage is reported by horizon and size mechanism. The discipline matters more than the point forecasts: the same-origin information cut-off and the calibration-only-on-the-past rule are what make the intervals interpretable.

### 4.3 The 2030 pathway

Composing the 2030 gross forecast of 14,046 MW with the retirement scenarios, functioning stock reaches 9,847 MW under the regular scenario (70% of gross) and 6,524 MW under the early scenario (46%); propagating the gross forecast's conformal interval through the same convolution gives a scenario envelope of 5,330–16,217 MW. Under the advocacy framing of "14 GW of off-grid installations by 2030", actual functioning capacity is about 6.5–9.8 GW — retirement consumes 30–54% of the gross stock within seven years. The pathway is a composite "forecast × retirement" scenario in which both links are conditional, and it is labelled as such.

### 4.4 One category dominates

"Other solid biofuels (electricity)" is 45.7% of the 2023 global stock (5,089 of 11,143 MW), 94.0% of it in five countries (Indonesia 3,034 MW, India 1,013 MW, Malaysia 532 MW, Bolivia 133 MW, Peru 73 MW). The category is volatile (4,281 MW in 2016, 3,627 MW in 2017, 4,772 MW in 2022, 5,089 MW in 2023) and is plausibly an estimate rather than questionnaire data. Excluding it moves the 2030 forecast from 14,046 MW to 8,009 MW (−43.0%), the functioning lower bound from 4.623 GW to 2.974 GW (−35.7%) and the upper bound from 14.658 GW to 7.873 GW (−46.3%). Neither view is treated as a revised estimate; both are published, and any citation must disclose the dependency.

### 4.5 Reliable capacity

Across eight countries and 80 resource/load/storage scenarios, the median capacity credit under a four-hour evening-peak scenario is 24.6% (range 16.4–35.0%) — close to a twofold country difference under identical resource assumptions. Storage duration is a stronger sensitivity dimension than country: raising duration from one to eight hours raises the credit substantially, with different slopes across countries. The result is a screening scenario, not a measured national ELCC; loads are synthetic and unvalidated against real dispatch.

### 4.6 Storage economics

Across the scenario grid (diesel delivered cost 0.40–1.05 USD/kWh; system LCOS 0.10–0.30 USD/kWh), system LCOS lies below the diesel delivered cost in every combination. The reversal condition is explicit: when diesel delivered cost falls below about 0.30 USD/kWh (the grid's highest system LCOS), the advantage reverses. "Cheaper in every combination" holds only within the grid; it is not a universal conclusion. The mixed-integer sizing satisfies non-negative state of charge, upper bounds, power limits and cyclic energy conservation, with a maximum energy-balance residual of 3.25×10⁻⁹ kWh.

### 4.7 Independent observational checks

Real VIIRS annual composites (downloaded and hash-verified) yield a country-level Spearman association of lights change with off-grid capacity change of ρ = −0.003 (n = 116, p = 0.97); the corresponding association for beneficiary change is ρ = −0.225 (n = 101, p = 0.024); the survey-access comparison gives ρ = 0.261 (n = 116, p = 0.0047) and cannot separate on-grid from off-grid. All are descriptive. The implied capacity factor has a median of 0.195 (hydro 0.393, bioenergy 0.300, wind 0.200, solar PV 0.164), with only 1.3% of observations physically impossible — a reporting-consistency diagnostic, not a physical capacity credit.

## 5 Discussion

The paper's contribution is a measurement chain with published identifiability: gross stock (reported), functioning stock (partially identified), reliable capacity (ELCC-like scenario), storage economics (conditional on cost assumptions). Each link is weaker than the one before, and the paper says so where it matters. The 2030 pathway is the clearest case: 14,046 MW gross becomes 6.5–9.8 GW functioning under scenarios whose parameters cannot be externally identified, and the whole path is dominated by a single technology category that the leave-one-out shows to be decisive.

The non-claims are part of the contribution. The paper does not claim priority, causal effects from baseline-group associations, survey electrification as independent validation, VIIRS as truth, capacity factors or energy indices as reliable capacity, or empirical cost superiority in all countries. These exclusions are the boundary of what the data identify, published with the results rather than buried in prose.

## 6 Conclusions

Functioning capacity is identifiable only conditionally: 4.623–14.658 GW in 2023 under pre-declared scenarios, against 11.143 GW gross. The 2030 gross forecast of 14,046 MW corresponds to 6.5–9.8 GW of functioning capacity once retirement is priced in, and a single biofuels category moves the forecast by 43%. Reliable capacity is an ELCC-like scenario with a median credit of 24.6% and a near-twofold country spread; storage is cost-competitive within the scenario grid with an explicit reversal near 0.30 USD/kWh diesel delivered cost; VIIRS and survey data provide descriptive checks, not validation. Decisions built on these statistics should carry the same boundaries the paper publishes — the numbers and their identifiability status together.

## References

1. IRENA. *Off-grid Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
2. IRENA. *Renewable Power Generation Costs in 2023*. Abu Dhabi: International Renewable Energy Agency, 2024.
3. NASA. *POWER Data Access Viewer* (hourly global horizontal irradiance). Washington, DC: NASA Langley Research Center.
4. European Commission JRC. *PV-GIS typical meteorological year* (PVGIS-SARAH2).
5. NOAA. *VIIRS Earth Observation Group annual composites*. Boulder: NOAA National Centers for Environmental Information.
6. Keane, A., et al. (2011). Capacity value of wind power. *IEEE Transactions on Power Systems*, 26(2), 564–572.
7. Gelman, A., et al. *Bayesian Data Analysis* (3rd ed.). Boca Raton: CRC Press, 2013.
8. Companion paper A. *Measurement, provenance and revision behaviour in IRENA off-grid renewable electricity statistics: a reproducible audit*. Manuscript, repository A (OffGrid-SDG7).
9. Companion paper B. *A provenance-constrained reconstruction of global renewable electricity generation and capacity, 1940–2025*. Manuscript, repository B (RePipeline).
10. Umbrella audit. *Measurement and uncertainty in off-grid renewable energy statistics: a reproducible multi-version audit of official data*. Manuscript, `paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md`.

## Data and code availability

All code, hash-verified input records, result tables and figures are released in repository C (OffGrid-AI) of the public repository accompanying the audit programme. Repository C consumes the authoritative panel of repository A under the data contract (`DATA_CONTRACT.md`) with SHA-256 verification. Processed derivative data are released under CC-BY-4.0; IRENA, NASA, NOAA and JRC source data remain under their respective licences.
