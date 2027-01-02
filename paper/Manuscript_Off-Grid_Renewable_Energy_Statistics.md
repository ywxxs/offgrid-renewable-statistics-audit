# Measurement and Uncertainty in Off-Grid Renewable Energy Statistics: A Reproducible Multi-Version Audit of Official Data

---

## Highlights

- Off-grid renewable electricity statistics are audited across three data vintages, 2000–2023.
- A leaf-node scope correction reconciles the 2023 world total to 11,143.2 MW (max diff 0.072 MW).
- Off-grid revisions exceed on-grid revisions; income and statistical capacity do not explain them.
- The official 2026 API restates the 2023 total at +32.3%; about 70% of the gap is classification scope.
- Lineage-aware intervals, functioning-stock scenarios and 2030 pathways quantify decision risk.

---

## Abstract

Off-grid renewable energy is an integral component of United Nations Sustainable Development Goal 7 (SDG 7), yet its official statistics have long been published as single reported values, leaving measurement problems — definition changes, classification double-counting, missing retirement records and cross-version revisions — invisible behind the aggregate totals. Using the IRENA 2021 and 2024 statistics vintages, the dedicated *Off-grid Renewable Energy Statistics 2024* dataset, the UN SDG 7.b.1 indicator database, and public data from the World Bank and Our World in Data, this paper constructs an authoritative panel of off-grid renewable electricity technology leaf nodes covering 147 countries over 2000–2023, and conducts a reproducible, systematic audit of the statistical product along four dimensions: measurement scope, the statistical production process, data provenance, and uncertainty propagation. The study first completes a scope correction at the technology leaf-node level; the corrected 2023 global off-grid renewable capacity is 11,143.2 MW, with a maximum absolute difference of only 0.072 MW against a class-by-class reconciliation with the official PDF totals. Second, a revision-history analysis based on 2,875 positive-start revision cells shows that off-grid statistics are revised significantly more heavily than on-grid statistics (Mann–Whitney one-sided test p = 2.42×10⁻⁹⁸), a result that survives a same-system control (p = 7.0×10⁻¹²⁶); revision magnitude is explained neither by per-capita income nor by the World Bank Statistical Performance Indicators, indicating that revision practice stems more from reporting conventions than from statistical-capacity gaps. The IRENA official PXWeb API detected in the second half of 2026 constitutes a third version time point: its 2023 off-grid total is 14,744.9 MW, 32.3% above the 2024 dedicated dataset; a cell-by-cell decomposition shows that about 70% of the difference comes from classification scope expansion and about 30% from cell-level restatement, and the two cannot be separated at the cell level. The three-vintage revision chain swings by ±1.9 GW under native scopes but changes by only 2.4% once restricted to identical country-by-technology-family cells, indicating that what varies is scope rather than the values themselves. Against the 2026 official values, the forecasts produced by the 2024 vintage show a median deviation of +49.6%, and conformal intervals achieve only 42.8% coverage — version-to-version restatement, not model noise, dominates forecast error. For uncertainty quantification, three-source fusion of the total-renewable indicator counts only one effective observation because of common progeny; the corrected median 95% confidence-interval relative width is 25.4%. The off-grid sub-indicator has a single data source, and revision propagation yields a median interval width of 31.1%; the conversion between beneficiary counts and capacity carries roughly ±40% of definitional freedom. For functioning capacity, pre-declared Weibull scenarios give a conditional interval of 4.623–14.658 GW for 2023; extending the scenarios over forecast cohorts, the 2030 gross stock of 14,046 MW corresponds to only 6.5–9.8 GW of functioning capacity. The study also identifies the structural dominance of a single technology category: solid biofuels generation accounts for 45.7% of the 2023 global total, 94% of it concentrated in five countries, and excluding that category lowers the 2030 forecast from 14,046 MW to 8,009 MW. Public investment flows are cross-validated by two independent channels (r = 0.989) but show no significant association with off-grid deployment under country fixed effects. The contribution of this paper is not a new forecasting model; it is the restoration of official reported values into measurement results that carry scope, provenance, revision and uncertainty information, and a reproducible audit path for statistical agencies and decision-makers.

**Keywords:** off-grid renewable energy; SDG 7.b.1; measurement error; data provenance; revisions; uncertainty propagation; reliable capacity

---

## 1 Introduction

### 1.1 Background

Energy statistics are the foundation of energy policy. When the statistical object is a grid-connected power plant, installed capacity, generation and fuel consumption are tied together by a relatively mature cross-validation system. When the object shifts to off-grid renewable energy, that system faces fundamental difficulties. Off-grid installations are small, numerous and dispersed; a large share of the equipment — solar lights, solar home systems, off-grid bioenergy generation — falls outside the coverage of conventional power statistics. The technology categories straddle electrical and non-electrical applications (lighting, cooking, water pumping), so measurement scopes are easily confused. Retirement is not systematically recorded, and the reported value is in effect a gross stock of "ever installed" rather than a stock of "currently operating" capacity.

The *Off-grid Renewable Energy Statistics* published annually by the International Renewable Energy Agency (IRENA) is the most authoritative public data source in this field, and the UN Statistics Division's SDG 7.b.1 indicator (installed renewable energy-generating capacity in developing countries, watts per capita) is built primarily on it. GOGLA's global off-grid solar market reports and the World Bank's *Tracking SDG7: The Energy Progress Report* provide complementary perspectives from industry sales and energy access, respectively. Yet all of these public aggregations present single reported values without uncertainty information. For decision-makers and researchers who use these data, at least four classes of measurement problem are invisible in the aggregate totals.

The first is scope. Off-grid statistics straddle multiple dimensions — electrical versus non-electrical applications, total renewable versus off-grid, on-grid versus off-grid, gross versus functioning stock — and parent/"of which" subcategory structures invite double-counting; heat-based scopes of non-electrical applications such as solar cookers can also leak into electrical capacity. The second is revision. The same historical number is modified repeatedly in successive versions; revisions themselves carry important information about the statistical production process, but public aggregations usually display only the latest value and the revision trajectory is invisible. The third is provenance. The off-grid component of UN SDG 7.b.1 is supplied by IRENA, so "data consistency" across sources may reflect same-progeny reuse rather than independent validation, and uncertainty estimates built on it systematically overstate precision. The fourth is uncertainty. Rankings, forecasts and policy-target tracking are all built on these reported values, yet no public product publishes a credible interval.

### 1.2 Related literature

The literature relevant to this paper falls into four streams.

On the off-grid data ecosystem: IRENA's off-grid statistics rest on member-state questionnaires and reporting and cover installed capacity and beneficiaries; GOGLA's market reports rest on commercial sales data; *Tracking SDG7* synthesises energy-access surveys by the World Bank and the World Health Organization. The three measure different objects — capacity, sales and access — and cannot substitute for one another. This paper treats IRENA statistics as the authoritative source for capacity data and uses survey-access and market data only as descriptive comparators, so that numbers with different constructs are not conflated.

On data-quality frameworks for official statistics: the International Monetary Fund's Data Quality Assessment Framework (DQAF) emphasises traceability, scope consistency and revision transparency, and UN SDG indicator metadata require documentation of sources and computation methods. This paper's five-layer validation system and claim register are a concrete instantiation of those ideas in the off-grid domain. It should be noted that Benford first-digit tests exhibit known systematic deviations on bounded, mixed-magnitude capacity data of this kind, so this paper uses them only as descriptive diagnostics and for no fraud inference.

On revisions and meta-science: Hoesly and Smith (2018) quantified revision behaviour using 17 consecutive editions of BP energy statistics: about 70% of non-zero data points were revised within one year of publication, 26% within two years and 13% within three. By comparison, revision studies of IRENA off-grid statistics are scarce. This paper adds evidence in that direction using two complete editions (2021 and 2024) and four official PDF vintages.

On uncertainty and multi-source fusion: hierarchical Bayesian models and multi-level uncertainty-propagation frameworks (Gelman et al., 2013) require a strict separation of independent and shared error. When several "sources" in fact share the same upstream production process, merging them as independent observations artificially compresses variance — the pseudo-replication problem. This paper applies that principle to the same-progeny cluster formed by IRENA detail data, IRENA published values and UN SDG 7.b.1.

On reliable capacity and storage: the capacity-value literature shows that reliable capacity must be assessed through the temporal matching of resource and load; nameplate capacity cannot be used directly in reliability analysis. The economics of off-grid storage depend heavily on diesel prices, load factors and cost assumptions and remain conditional conclusions. This paper's hourly resource–load scenarios and levelised cost of storage (LCOS) analysis respect that boundary.

### 1.3 Research questions and contributions

The paper is organised around three progressive questions. First, the measurement question: what is the statistical scope of off-grid renewable capacity, and which parent/subcategory structures and heat or non-electrical scopes contaminate the totals? Second, the statistical-production question: what patterns do revisions, missingness and multi-source consistency exhibit, and can those patterns be used to anticipate future revisions? Third, the decision question: how uncertain are functioning capacity, reliable capacity and the 2030 forecasts, and which conclusions are dominated by a single technology category?

Relative to existing research, the contributions are sixfold. First, a unique authoritative panel is established at the technology leaf-node level and reconciled class-by-class against the official PDF totals with a maximum absolute difference of 0.072 MW, laying a scope-explicit foundation for all subsequent analysis. Second, a revision history and mirror-artefact audit of off-grid statistics is provided, showing that off-grid revisions are significantly heavier than on-grid and that the result is not an artefact of product switching. Third, using the official PXWeb API snapshot from the second half of 2026, a complete decomposition of the three-vintage revision chain and scope drift is delivered, showing that the scope difference between IRENA's off-grid publication products is real but undocumented for users, and that version revision dominates forecast error. Fourth, conditional intervals for functioning capacity are derived from pre-declared parameter grids and extended to a 2030 pathway, with the 45.7% structural dominance of a single technology category disclosed alongside. Fifth, the finance side (SDG 7.a.1) and beneficiary counts are brought into the audit for the first time: public finance shows no significant within-country association with off-grid deployment, and capacity-to-beneficiary conversion carries roughly ±40% of definitional freedom. Sixth, all circumstantial evidence — nightlights, survey access, finance–deployment associations — is downgraded to descriptive evidence, making the non-causal boundary of the study explicit.

The remainder of the paper proceeds as follows. Section 2 describes data sources, the version system and the publication-transparency audit. Section 3 sets out the methods: authoritative-panel construction, the validation framework, revision analysis, provenance-aware fusion, functioning-capacity scenarios, forecasting design and reliable-capacity assessment. Section 4 reports results. Section 5 discusses implications and limitations. Section 6 concludes.

The programme is published as four self-contained manuscripts: this umbrella audit and three companion papers, each corresponding to one repository and each independently readable — companion paper A on the measurement layer (scope correction, revision meta-science, provenance fusion, public finance and beneficiaries; repository A), companion paper B on the provenance-constrained reconstruction of global generation and capacity (repository B), and companion paper C on functioning capacity, forecasting, reliable capacity and storage economics (repository C). The companion papers are cited where their results bear, and the umbrella integrates them into a single audit chain.

---

## 2 Data

### 2.1 Data sources and the version system

Table 1 registers every source used in this paper, its producer, coverage, access channel and role. Five channels matter most.

**Table 1. Data source register: producer, coverage, access and role in this study.**

| ID | Dataset | Producer | Coverage / vintage | Access and pinning | Role |
|----|---------|----------|-------------------|--------------------|------|
| S1 | *Off-grid Renewable Energy Statistics 2024*, dedicated extract | IRENA | 147 countries, 2000–2023, renewable electricity technology leaf nodes | Downloaded from irena.org; SHA-256 recorded in `A/data/raw/_SOURCES.json` | Authoritative capacity source |
| S2 | *Renewable Energy Statistics 2024*, generic dataset | IRENA | Global, 2000–2023, on-grid and off-grid | Public GitHub mirror, SHA-256 pinned | Generic-scope comparison; SDG 7.b.1 total-renewable reconciliation |
| S3 | *Renewable Energy Statistics 2021*, generic dataset | IRENA (2021) | 2000–2020 | Public GitHub mirror (Korean-processed edition, no longer served at the original IRENA URL), SHA-256 pinned | First revision vintage |
| S4 | PXWeb official API, 2026 H2 snapshot (pxweb.irena.org) | IRENA | Electricity statistics: 224 countries/areas, 2000–2025, on/off-grid split; public investment: 162 countries/areas plus 10 aggregate rows, 2000–2024 | Official API, retrieved in 2026 H2; cached under `A/data/raw/pxweb/` with SHA-256 | Third version time point; public investment flows (SDG 7.a.1) |
| S5 | SDG 7.b.1 indicator database | UN Statistics Division | 2000–2023 | Public download | Cross-source consistency audit |
| S6 | World Development Indicators | World Bank | Various, 2000–2023 | API: SP.POP.TOTL, NY.GDP.PCAP.CD, SI.POV.GINI, EG.ELC.LOSS.ZS, EG.ELC.ACCS.ZS, EG.CFT.ACCS.ZS, SPI.INDEX | Population, GDP, Gini, access, losses; Statistical Performance Indicators |
| S7 | Our World in Data (UN World Population Prospects; electricity by source) | Global Change Data Lab | Various | Fixed archive `owid-datasets.tar.gz`, SHA-256 verified on every run | Population denominators; descriptive generation comparisons |
| S8 | Official off-grid statistics PDFs, 2021–2024 | IRENA | Four vintages, 237 pages, ~0.43 million characters of text layer | Downloaded from irena.org; local text-layer extraction | Vintage dispersion test; source-notes transparency scan |
| S9 | NASA POWER | NASA | Hourly global horizontal irradiance | API; measured caches for eight countries, no synthetic fallback | Modelled resource for reliable-capacity scenarios |
| S10 | PV-GIS TMY | European Commission JRC | Typical meteorological year | API | Irradiation-normalised energy index |
| S11 | GOGLA market reports; *Tracking SDG7* | GOGLA; ESMAP, IEA, IRENA, World Bank | Semi-annual; annual | Public | Descriptive context only; never used as capacity truth |

Together these channels form a multi-version system: the 2021 mirror (wide scope) → the 2024 dedicated extract (narrow scope) → the 2026 H2 official API (wide scope). The value of the system is that, for the first time, the difference between the same indicator across publication products can be decomposed cell by cell, rather than remaining at the level of scope descriptions in product documentation.

Two provenance caveats are recorded here and carried through the analysis. First, the 2021 generic edition is a Korean-processed public mirror, not an IRENA official release; it is used only as a version time point, and every revision statistic that depends on it is flagged accordingly (Section 3.3). Second, irena.org returned HTTP 403 in the study environment for the generic statistics, so S2 and S3 were obtained from public GitHub mirrors with SHA-256 pinning; the dedicated 2024 extract (S1), the official PDFs (S8) and the PXWeb API (S4) were retrieved from official channels.

### 2.2 Mirror audit

During data cleaning, a systematic zero-fill artefact was discovered in the GitHub mirror: for "non-existent combinations", the mirror fills exact zeros, so that 93.7% of off-grid rows are exact zeros. Left uncorrected, this artefact would severely distort revision statistics, because large numbers of zeros would be misread as "growth from zero". The mirror audit quantified the artefact, and the revision analysis that follows uses positive-start cells only: zero-to-positive changes are classified as "newly reported" and never enter the revision-rate computation.

The total difference between mirror and official data in overlapping years mixes classification scope with genuine revision. For 2020, the mirror total is 11,443 MW against an official value of 8,656 MW, a difference of −24.4%. To decompose this, a family-restriction exercise was run: restricting the mirror to the four technology families shared by the two versions (bioenergy, hydro, solar, wind) yields a difference of −24.0% — family coverage explains only 0.37 percentage points, and the remaining ~24 points come from within-family classification scope (generic statistics versus off-grid leaf nodes) and genuine revision. The difference is therefore reported as a coverage difference and never as a mirror error rate.

### 2.3 A transparency negative result

The provenance stage also produced a transparency audit whose result is a strict negative. The research plan had listed "extraction of country–data point–source triplets (Source Notes)" as an innovation of the data-supply-chain audit: extracting the source annotation of every published data point from the official statistical publications. A page-by-page scan of the four official off-grid statistics PDFs (2021–2024; 237 pages; ~0.43 million characters of text layer) shows that none of the four vintages contains any data-point-level source annotation; the patterns "Source", "Notes", "Sources" and "References" have zero hits.

The negative result is itself a transparency finding. The tables of IRENA's off-grid statistics publish no country–data point–source triplets; at the publication level there is no object for a "data supply chain audit" to extract. The study had to rebuild provenance from file-level hashing and cross-version comparison precisely because the publication does not provide it. This finding directly supports the recommendation to statistical agencies in Section 5: publish source annotations alongside totals.

---

## 3 Methods

### 3.1 Authoritative panel construction and scope correction

The object of measurement is off-grid renewable electricity capacity, defined precisely as: energy scope restricted to renewables; supply mode restricted to off-grid electricity; technology classification restricted to mutually exclusive leaf nodes; physical quantity equal to end-of-year reported gross stock in MW; and a time span of 2000–2023. Four constructs that are easily confused must be distinguished. Gross reported stock is the questionnaire and reporting value of IRENA, including units that have been retired but not yet deducted. Functioning stock is an estimate after retirement-scenario adjustment; this paper gives only a conditional interval, not a point estimate. The energy index is an irradiation-normalised average energy-output proxy and is not reliable capacity. Reliable capacity, or capacity credit, is an ELCC-like scenario value given a resource, a load and a reliability target — not a measured national ELCC.

The authoritative panel follows four rules. First, only rows satisfying all three dimensions — renewable, off-grid electricity, technology leaf node — are retained; parent totals, "of which" subcategories, solar cookers (THECAP) and ethanol cookers are excluded. Second, true zeros are retained and missing values are recorded as NaN; the two are strictly distinguished in all statistics. Third, every data point keeps its version and technology attribution labels, and no anomaly is silently deleted. Fourth, every number in the panel can be traced upward to a specific table of the official PDFs.

The necessity of scope correction is best shown by a contrast. An early version of this paper's pipeline reported a 2023 global off-grid renewable capacity of 14,679.8 MW, which is 3,536.7 MW (31.7%) above the official 2024 dedicated figure of 11,143.2 MW. The overstatement originated entirely in the pipeline's own processing errors, not in IRENA's publication, and its composition was: double-counting of the solar-pump "of which" subcategory, 1,165.4 MW; double-counting of the lights and solar-home-system parent, 493.8 MW; double-counting of other off-grid PV subcategories, 1,593.8 MW; heat-scope leakage from solar cookers, 77.1 MW; and electrical-capacity scope leakage from ethanol cookers, 206.6 MW. The corrected authoritative panel reconciles class-by-class against the official PDF totals with a maximum absolute difference of 0.072 MW, and the 2023 checksum of 11,143.169 MW is hard-asserted in the test code; the panels of repositories A and C agree row by row.

The case demonstrates that in off-grid statistics a "total" is highly sensitive to scope choices: nothing more than parent/subcategory structure and the treatment of non-electrical scopes produces a 31.7% difference. Any total quoted without a declared scope is unreliable.

### 3.2 Audit framework for the statistical production process

A validation system covering five layers was constructed. Type and unit validation checks that every data point carries correct unit and energy-attribute labels. Coverage-matrix validation checks the completeness of country–year–technology coverage. Physical-constraint validation checks that capacity factors lie within physically possible bounds. Stock-logic validation checks the monotonicity and consistency of historical series. Version-completeness validation checks the appearance and disappearance of the same number across versions. The five layers flag 9,586 cells in total; every flag retains its technology attribution and scope labels, and nothing is silently deleted. These flags are the foundation of all subsequent uncertainty analysis.

On this basis, a descriptive data quality index (DQI) is computed for every country–year. The DQI aggregates five dimensions — missingness, revision magnitude, cross-source agreement, validation-flag rate and series continuity — on a 0–100 scale. The DQI is a descriptive audit score, not a probabilistic statement about data reliability; its purpose is to identify countries and technology categories that should be prioritised for review, not to attach credibility weights to individual numbers.

### 3.3 Revision-history analysis

The revision analysis compares the 2021 and 2024 editions on the same cells, using only years covered by both editions (2000–2020) to remove coverage-change interference. Relative revision rates are computed on 2,875 positive-start revision cells; 1,107 zero-to-positive changes are classified as "newly reported", and 528 vanished cells are tracked separately. The difference in revision magnitude between off-grid and on-grid is assessed with a one-sided Mann–Whitney test.

The design contains an asymmetry that must be addressed: the 2024 off-grid value comes from the off-grid dedicated panel while the 2021 value comes from the generic mirror — different products — whereas the on-grid side compares within the generic mirror. To exclude a product-switching artefact, a same-system control was added: the off-grid rows of the generic 2024 versus generic 2021 editions at technology-family granularity (n = 4,152). The same-system off-grid median relative revision is 0.048, still significantly above the same-system on-grid value of 0.000 (p = 7.0×10⁻¹²⁶), while the cross-system increment over the same-system value is not significant (p = 0.062). "Off-grid revision is heavier" is therefore not a product-switching artefact, although its magnitude still contains a small component of scope rearrangement.

As explanatory variables, the paper tests per-capita GDP, the World Bank Statistical Performance Indicators (SPI) and regional dummies against revision magnitude. The motivation for SPI is direct: if revisions reflect statistical-capacity gaps, an instrument that directly measures statistical capacity should explain revision magnitude.

### 3.4 Provenance-aware uncertainty quantification

The paper involves two capacity indicators, and the provenance correction applies to only one of them. The total-renewable indicator (the SDG 7.b.1 construct) is composed of three sources: IRENA detail recomputation, IRENA published values and UN SDG 7.b.1. UN metadata explicitly states that the indicator is fed by IRENA, and the pairwise correlations of the three sources exceed 0.99 — together these facts place the three sources in one provenance cluster, a same-progeny copy relationship. Fusion therefore counts a single effective observation (n_effective_sources = 1), and within-cluster dispersion and the global residual form the lower bound of uncertainty.

Treating the three same-progeny sources as independent (dividing the variance by three) would narrow the intervals by roughly √3. The paper uses this contrast to quantify the pseudo-independence cost: the median 95% confidence-interval relative width is 25.4% under provenance awareness versus 14.6% under the pseudo-independent control. It must be noted that the revision-history standard-deviation floor (0.0645) dominates the fused standard deviation in almost all cells (4,083 of 4,176 rows share one constant), so the contrast is mathematically close to the √3 pseudo-replication cost; its empirical content is the qualitative judgement that the three sources share one progeny, and the width comparison is a quantified demonstration of that judgement, not an independently measured effect size.

The off-grid sub-indicator has a single data source (the IRENA off-grid dedicated extract); there is nothing to fuse and the provenance correction is structurally inapplicable. Its uncertainty comes from revision propagation: for every country–year, lognormal sampling with the country's revision standard deviation, plus a shared region–year–vintage term (2%) and a shared version term (1%), yields Monte Carlo 95% confidence intervals for 2,280 country–years.

The beneficiary indicator requires different treatment again. The ELECACC beneficiary count is a single-vintage reported value: it has no revision history (the 2024 extract is the only vintage), no external truth, and neither revision propagation nor external calibration applies. The most rigorous analysis available connects counts to capacity through "people per MW", performing a consistency audit and constructing a capacity-implied interval: the capacity side is sampled lognormally with country revision standard deviations, the conversion side is bootstrapped from country empirical distributions, and two rounds of 2,000 Monte Carlo draws produce the implied interval. The interval is an envelope of the "capacity × conversion rate" construct, not a confidence interval for the reported count.

### 3.5 Functioning-capacity scenario modelling

Reported gross stock is not the capacity currently operating: equipment retires, but the statistical system does not record retirement events systematically. This paper models functioning stock with Weibull cohort convolution: positive increments enter surviving cohorts; negative revisions are handled separately (never converted into negative installations); missing years are forward-filled; and first-year stock is burned in at age zero. Two retirement scenarios are defined: the regular scenario uses standard lifetime assumptions per technology family, and the early-loss scenario assumes more aggressive early failure. The Weibull parameters are scenario extrapolations, not estimated lifetimes — a point essential to interpreting the results.

For parameter uncertainty, a conditional interval for 2023 functioning capacity is computed under a pre-declared parameter grid (lifetime scale × 0.75–1.5, shape × 0.8–1.2) and a common multiplicative revision envelope (±25%). The parameter status is flagged "not_externally_identified": the data themselves cannot choose among these scenarios.

### 3.6 Forecasting and early-warning design

The forecasting module runs forward-chain backtests from four rolling origins — 2013, 2015, 2017 and 2019 — with the last training-target year strictly earlier than the first forecast year, avoiding information leakage. Candidate models are naive, drift, ARIMA, damped trend and a time-series transformer (TFT); the production forecast is a median ensemble of the simple models, with conformal intervals calibrated mechanistically by forecast horizon and country size.

The revision early-warning module trains a logistic regression on features observed at the 2021 time point (coverage years, series volatility, first reporting year, capacity scale, log GDP) to predict which cells will be revised in later versions. Evaluation operates at two levels, five-fold cross-validation and a forward test; the forward test uses 2021→2022→2023 as the training segment and 2023→2024 as the test segment, closer to the actual use case.

### 3.7 Reliable capacity and storage economics

The reliable-capacity module uses NASA POWER hourly global horizontal irradiance as a modelled resource (measured caches for eight countries, no synthetic fallback), overlays synthetic load shapes (evening-peak and all-day) and state-of-charge constraints, and computes an ELCC-like capacity credit through hourly simulation. The question answered is: of one megawatt of nameplate PV, how much can be counted as reliable capacity during the evening peak?

The storage-economics module computes the levelised cost of storage (LCOS), separating charge and discharge efficiency (round-trip efficiency is their product) and including charging cost, operation and maintenance, degradation and cycle/calendar replacement costs, benchmarked against diesel generation cost. Hybrid system sizing is solved as a mixed-integer linear program with explicit constraints on non-negative state of charge, state-of-charge upper bounds, power limits and cyclic energy conservation.

---

## 4 Results

### 4.1 Technology composition: single-category dominance

The corrected authoritative panel reveals the technology composition and temporal evolution of global off-grid renewable capacity. The 2023 global total is 11,143.2 MW, of which a single category — "Other solid biofuels (electricity)" — accounts for 5,089.1 MW, or 45.7%. Solar leaf nodes (solar lights, home systems, off-grid PV, pumping systems and allied categories combined) are the second-largest component and have driven most of the growth since 2015: cumulative global additions over 2015–2023 were 9,395 MW, with the solar family contributing the majority. Hydro and wind hold smaller but stable shares.

This concentration motivates several of the sensitivity analyses that follow. A single category holding 45.7% of the global total will dominate the behaviour of the global aggregate through its data quality and scope changes; Section 4.7 shows that merely excluding this category lowers the 2030 forecast by 43%.

![Figure 1. Global off-grid renewable capacity by technology, 2000–2023](figures/fig01_technology_stacked.png)

*Figure 1 | Global off-grid renewable capacity technology stack, 2000–2023.* (a) Stored stock by technology: "Other solid biofuels (electricity)" is the largest single category throughout (46% in 2023). (b) Annual gross additions: solar leaf nodes drive the post-2015 growth, cumulative +9,395 MW. (c) Technology share evolution (100% stack). Data: IRENA (2024) off-grid dedicated extract (S1) and stock–flow table `C/tables/stock_flow_tech_family.csv`; computation: `paper/make_paper_figures.py` (fig01).

### 4.2 Multi-version revisions and scope drift

This section reports the core empirical findings of the paper: revision behaviour in off-grid statistics, cross-version scope drift, and the dominance of both over forecast error.

The first group of revision results concerns country differences in revision magnitude. The geographic distribution of the data quality index is weakest in Sub-Saharan Africa and the Caribbean/Central American countries and small territories; the geography of revision magnitude coincides closely, concentrated in the East African, West African and Central American core markets of off-grid deployment rather than scattered randomly across the globe. The geographic concentration is itself an actionable finding: data-quality improvement should be allocated by map, not spread evenly across a country list.

![Figure 2. Geographic distribution of data quality and revision magnitude](figures/fig_world_maps.png)

*Figure 2 | Geographic distribution of data quality and revision magnitude.* (a) Descriptive data quality audit score DQI (0–100; five dimensions: missingness, revision, cross-source agreement, flag rate, continuity; not a reliability probability). (b) Mean relative revision magnitude 2021→2024 (|Δ|/max). Grey = not covered by the source. Data: S1–S3, S5; computation: `A/src/05_dqi_uncertainty.py` and `A/src/07_revision_meta.py`, tables `A/tables/dqi_scores.csv` and `A/tables/revision_country.csv`.

The second group concerns the systematic off-grid–on-grid difference. On the 2,875 positive-start revision cells, off-grid revisions are significantly larger than on-grid revisions (Mann–Whitney one-sided p = 2.42×10⁻⁹⁸, n = 16,013). The same-system control described in Section 3.3 confirms that the result is not a product-switching artefact: the same-system off-grid median relative revision is 0.048, still significantly above the same-system on-grid 0.000 (p = 7.0×10⁻¹²⁶), while the cross-system increment is not significant (p = 0.062). Notably, revision magnitude is explained neither by per-capita income (simple linear association p = 0.1549) nor by the World Bank Statistical Performance Indicators (p = 0.416, n = 97; p = 0.587 jointly with log GDP), while regional differences are significant (ANOVA p = 0.03496). Together these negative results point to one interpretation: revision practice stems more from reporting conventions than from observable statistical-capacity or income gaps.

The scope of cross-version changes is equally worth recording. A dispersion test across the four official PDF vintages shows that most cells are unchanged between adjacent versions, with changed shares of 58% (2021→2022), 27% (2022→2023) and 16% (2023→2024); the robust standard deviation of log-ratios among changed cells is 0.80, far larger than the 1% shared version error assumed in the hierarchical uncertainty model. Revision uncertainty is therefore carried mainly by country-level terms, and the shared version term is not the dominant source. The test is a consistency check, not a recalibration (the 2021 edition is a Spanish-language printing, so part of the dispersion is extraction noise).

The third group — the paper's central finding — comes from the third version time point formed by the official PXWeb API snapshot of the second half of 2026. Under that snapshot, the 2023 off-grid total renewable capacity is 14,744.9 MW (all technology families, including 50 MW of geothermal), which is 3,601.7 MW — 32.3% — above the authoritative panel of the 2024 dedicated dataset (11,143.2 MW). The gap is not a simple data update; it decomposes cell by cell into three components that close exactly against the total difference.

**Table 2. Cell-by-cell decomposition of the 2023 off-grid capacity scope drift.**

| Component | Cells | MW | Share | Nature |
|---|---:|---:|---:|---|
| Classification scope expansion | 32 | +2,536.5 | 70.4% | The generic statistics' off-grid dimension covers 30 countries/areas previously absent, plus 50 MW of geothermal |
| Restatement | 104 | +1,075.1 | 29.9% | Revision and scope restatement are inseparable at cell level |
| Disappearance | 16 | −9.9 | −0.3% | Small downward adjustments |
| Total | | +3,601.7 | 100.0% | Closes digit-for-digit against the total difference |

The first component is classification scope expansion. The generic statistics' off-grid dimension covers 30 countries/areas that the off-grid dedicated statistics do not cover, including China (PV 431 MW, wind 555 MW) but also high-income countries — France (373 MW), Thailand (379 MW), Portugal (171 MW), Lithuania (171 MW), Ireland (135 MW) and Serbia (115 MW). This is not a data error; it is scope drift of the same "off-grid" indicator across publication products of the same institution: the off-grid dedicated statistics cover developing countries only, whereas the generic statistics' off-grid dimension includes non-grid-connected capacity in developed countries. It is isomorphic to the cross-institution scope problem and constitutes a within-institution empirical demonstration of the proposition that scope precedes indicators.

The second component is restatement. The values of 104 cells changed, ranging from large backfill reports — Syria (+929 MW, post-conflict reporting), India (+556 MW) and solid biofuels (+351 MW) — to a fourteen-fold jump in Argentine bioenergy generation from 6.4 MW to 90.5 MW, which cannot be a revision of the same physical quantity and can only be a scope restatement. Naming this component "restatement" is deliberate: the cell level mixes genuine revision with scope restatement, the two are inseparable in this comparison, and that inseparability is part of the argument rather than noise to be apologised for.

The third component is the 16 vanished cells, totalling only −9.9 MW.

The three-vintage revision chain provides evidence from another angle. Take 2020, observed in all three versions: the 2021 edition reports 10,513 MW; the 2024 edition corrects it to 8,656 MW (−1,857); the 2026 H2 edition returns to 10,672 MW (+2,017). On its face this is a violently swinging series, but the three values have different scopes — the 2021 and 2026 editions are generic statistics (wide scope) while the 2024 edition is the off-grid dedicated dataset (narrow scope, 147 countries). A two-level matching recomputation confirms this: restricted to the same countries, the series runs 8,569 → 8,656 → 9,189 MW (+7.2%); restricted further to identical country × technology-family cells (removing family-coverage changes), it runs 8,489 → 8,656 → 8,693 MW, a total movement of only +2.4%. Under a common scope the 2020 value is highly stable across versions; the variation is scope, not the values.

This finding corroborates the scope-drift decomposition: the same institution and the same indicator can manufacture an apparent swing of ±1.9 GW between wide and narrow scopes. For any cross-version comparison — including the official time series itself — scope decomposition must precede the comparison, or scope drift will contaminate the revision signal.

![Figure 3. Decomposition of the scope jump and the three-vintage revision chain](figures/fig_drift_waterfall.png)

*Figure 3 | Decomposition of the official PXWeb 2026 H2 scope jump (2023) and the three-vintage revision chain (2020).* (a) Waterfall from the 2024 dedicated extract (11,143 MW, narrow scope) to the PXWeb official API (14,745 MW, wide scope): +3,602 MW total, split into classification scope expansion +2,536 (32 cells / 30 countries), restatement +1,075 (104 cells) and disappearance −10 (16 cells), closing digit-for-digit. (b) "Apparent versus common-scope" three-vintage chain: −17.7%/+23% as published, but only +2.4% across identical country × technology-family cells. (c) Scope-expansion increments arise mainly from China (986 MW) and high-income countries (THA 379, FRA 373, PRT 171, LTU 171, IRL 135, SRB 115). Data: S1, S4; computation: `A/src/25_pxweb_official.py`, tables `pxweb_scope_drift.csv` and `pxweb_revision_chain.csv`; figure: `paper/make_paper_figures.py` (fig_drift_waterfall).

Before closing the section, one misleading coincidence must be defused. The total of the paper's early erroneous scope (14,679.8 MW) differs from the official PXWeb 2026 H2 total (14,744.9 MW) by only 65 MW (0.4%). This is a mechanism-free coincidence: an erroneous method multiplied by a wider scope and a correct method multiplied by the official wider scope happen to land in the same magnitude. It is not mutual validation, and it certainly cannot be read as "the early erroneous panel was right" — its country composition is wrong; only the total happens to be close.

### 4.3 The limited power of revision early warning

If revisions are systematic, they should in principle be predictable. The paper trains a logistic regression on features observed at the 2021 time point to predict which cells are revised in later versions. Five-fold cross-validation gives an AUC of 0.602, accuracy of 60.4% and a Brier score of 0.245; a random forest as a nonlinear control reaches a cross-validation AUC of 0.566. The forward test, closer to the use case (train 2021→2022→2023, test 2023→2024), gives a test AUC of 0.719 against a history-only baseline of 0.649 — an increment of +0.070. The top-decile precision is 0.206 against a baseline of 0.189; the 1.83× lift is relative to an 11.3% base rate, not relative to the baseline model.

The model's increment over "history only" is small, the calibration curve is flat and the score distributions overlap heavily. This is a weak early warning, not a deterministic prediction and not a strong tool. The conclusion agrees with Section 4.2: revisions are driven by reporting conventions, and conventions are hard to observe and hard to model.

![Figure 4. Revision early warning: calibration and score separation](figures/fig24_revision_calibration.png)

*Figure 4 | Calibration and score separation of the revision early-warning model (n = 101).* (a) Calibration of predicted-probability deciles against actual revision frequency (dashed line = perfect calibration). (b) Score distributions grouped by actual label (horizontal lines = medians). (c) Score-density histograms coloured by actual label. Data: S1–S3; computation: `A/src/16_revision_forecast.py`, table `revision_forecast_eval.json`; figure: `paper/make_paper_figures.py` (fig24).

### 4.4 Weak association between public finance and deployment

The finance side is a dimension previously untouched in audits of off-grid statistics. The PXWeb official public-investment table provides public investment series for 162 countries/areas, 20 technology categories and 2000–2024, in constant 2023 US dollars. The table also contains 10 aggregate rows that cannot be attributed to countries (EU-27, multilateral institutions, unspecified countries and seven official-development-assistance regional residuals), which total 4,540 MUSD in 2022, about 14% of the table's records. This paper removes these aggregates from all country-level summaries, avoiding both double counting between the EU and its member states and contamination of concentration statistics.

After removal, the 2022 global public finance flow is 27,028 MUSD, of which the renewable subset is 20,262 MUSD. Finance is highly concentrated: the top five countries (Saudi Arabia, Brazil, the United Arab Emirates, India and Egypt) take 53.7%, and the Herfindahl–Hirschman index is 0.082. Two independent channels — the PXWeb API and the public-finance columns embedded in the 2024 dataset — agree with a median relative difference of 3.9% across 2,540 overlapping country-years, with a correlation of 0.989, validating each other.

One scope boundary must be declared before any analysis: IRENA's public finance flows are reported by technology type and do not distinguish on-grid from off-grid, so the "share of finance reaching off-grid" is not identifiable in public data. What this section performs is an ecological association analysis between public finance and off-grid deployment, not an attribution of finance flows.

Panel regressions with country and year fixed effects give three specifications. With off-grid gross stock as the dependent variable, the finance-flow coefficient is negative and insignificant (−0.19 MW/MUSD, p = 0.885, n = 3,013). With off-grid gross additions as the dependent variable, the coefficient is positive but insignificant (+0.35 MW/MUSD, p = 0.386, n = 2,882). With total-renewable gross additions as the dependent variable, the coefficient is negative and marginally insignificant (−73.9 MW/MUSD, p = 0.088, n = 3,525).

**Table 3. Panel fixed-effects regressions of public finance flows on deployment.**

| Dependent variable | Coefficient (MW/MUSD) | p-value | Observations | Conclusion |
|---|---:|---:|---:|---|
| Off-grid gross stock | −0.19 | 0.885 | 3,013 | Not significant |
| Off-grid gross additions | +0.35 | 0.386 | 2,882 | Not significant |
| Total-renewable gross additions | −73.9 | 0.088 | 3,525 | Not significant |

Once country scale and common time shocks are absorbed, no significant association remains between public finance flows and off-grid deployment. A reasonable interpretation is that public finance operates project-by-project, acts with lags and is driven by policy cycles, so its within-country annual fluctuations are not synchronised with installation fluctuations. The finding contrasts with the spurious correlation that can appear in cross-sections — country scale raises finance and installations simultaneously, and the association vanishes once fixed effects absorb scale. It points to the same conclusion as the Section 4.2 finding that revisions are not explained by capacity or income: cross-country differences in statistical production and finance allocation are driven mainly by reporting conventions and project cycles, not by observable economic variables.

![Figure 5. Public investment flows, 2000–2024](figures/fig27_public_flows.png)

*Figure 5 | IRENA PXWeb official public investment flows (constant 2023 USD, 162 countries/areas).* (a) Annual trend: all technologies and the renewable subset. (b) 2022 technology composition (top 8). (c) 2022 country concentration (top five and the remaining 157 countries). 2022–2023 run at about USD 27.0–27.3 billion per year. Data: S4 (PUBFIN table); computation: `A/src/22_public_flows.py`, tables `public_flows_summary.json` and `public_flows_panel_fe.csv`.

### 4.5 Provenance-corrected uncertainty

This section reports the core uncertainty results. As set out in Section 3.4, the three sources of the total-renewable indicator (the SDG 7.b.1 construct) form a single provenance cluster, and fusion counts one effective observation. Across 4,176 country–years, the median 95% confidence-interval relative width is 25.4% under provenance-aware fusion; the pseudo-independent control, which assumes three independent sources, gives 14.6%. Country-by-country, the provenance-aware interval is wider without exception. Because the fused standard deviation is dominated by the revision-history floor, the contrast is mathematically close to the √3 pseudo-replication cost; it is a quantified demonstration of the same-progeny judgement — which rests on correlations above 0.99 and on the UN metadata statement of the supply relationship — rather than an independently measured effect size.

The off-grid sub-indicator has a single source, so the provenance correction is structurally inapplicable. Its uncertainty comes from revision propagation: across 2,280 country–years, the median 95% confidence-interval relative width is 31.1%. The 25.4% and 31.1% figures are interval widths of two different physical quantities; they cannot be subtracted from one another, nor described as two layers of the same indicator.

![Figure 6. Provenance audit: pairwise log-residual σ](figures/fig22_lineage_audit.png)

*Figure 6 | Provenance audit criteria.* (a) Median log-residual σ for each source pair (red = same-progeny copy; orange = same institution, different vintage; cyan = independent source with tail outliers; σ and n annotated). (b) Residual σ against within-pair correlation (Pearson r); the dashed line marks the revision-history floor σ = 0.0645. High correlation is not independent validation; statistical signatures can only corroborate a same-progeny judgement. Data: S1–S5; computation: `A/src/15_lineage_claims.py` and `A/src/17_fusion_lineage.py`, tables `lineage_audit.csv` and `lineage_clusters.csv`.

![Figure 7. 95% CI relative widths before and after the provenance correction](figures/fig25_fusion_ci.png)

*Figure 7 | 95% confidence-interval relative widths before and after the provenance correction (4,176 country–years, SDG 7.b.1 total-renewable construct).* (a) Median widths: pseudo-independent control (14.6%) versus provenance-aware (25.4%). (b) Country-level scatter (diagonal y = x; all points lie above it). (c) Distribution of provenance-aware widths (vertical lines = two-vintage medians). Data: S1–S5; computation: `A/src/17_fusion_lineage.py`, table `fusion_lineage.json`.

### 4.6 Uncertainty of rankings and beneficiary counts

Per-capita capacity rankings are the most frequently cited derived indicator of off-grid statistics, yet their uncertainty had never been quantified. The 2022 ranking covers 81 countries. Of the 10 pairwise comparisons among the top five, 6 are distinguishable at the 95% level; distinguishability comes from covariance-aware difference intervals under shared shocks, not from the naive overlap of marginal intervals. The ranking is highly sensitive to population thresholds: without a threshold, the top ten is dominated by microstates and territories (Falkland Islands, Maldives, Guyana, Seychelles, British Virgin Islands and peers); raising the threshold to 500,000 adds Bolivia, Eritrea, Papua New Guinea and Uruguay; raising it to one million adds Peru and Yemen. The ranking is descriptive and must not be interpreted as national performance.

![Figure 8. Per-capita off-grid renewable capacity heatmap](figures/fig03_percapita_heatmap.png)

*Figure 8 | Per-capita off-grid renewable capacity.* (a) Heatmap of the top 25 countries by 2022 value (log colour scale; grey = no report). (b) 2022 regional medians. (c) All countries by region, scatter on a log horizontal axis (black lines = medians) — regional medians are close, but within-region spreads exceed two orders of magnitude. Data: S1–S7; computation: `A/src/08_sdg7_ladder.py`; figure: `paper/make_paper_figures.py` (fig03).

![Figure 9. 2022 per-capita off-grid capacity ranking with 95% CI](figures/fig12_ranking_ci.png)

*Figure 9 | 2022 per-capita off-grid capacity ranking with 95% confidence intervals (top 40 countries).* (a) Ranking with covariance-aware intervals (coloured by region; † marks a territory rather than a sovereign state). (b) Interval relative width against point estimate (dashed line = median relative width 31%). Data: S1–S7; computation: `A/src/05_dqi_uncertainty.py` and `A/src/08_sdg7_ladder.py`, table `sdg7_b1_with_ci.csv`.

The beneficiary indicator reveals a further source of uncertainty. In 2023, 119 countries reported a combined 155 million beneficiaries (118 of them with the capacity and revision standard deviations needed for the implied-interval analysis). The top three reporters — India (36.2 million), Kenya (25.9 million) and Nigeria (14.1 million) — account for 49% of the reported total.

Across 2,160 country–years, 75.6% of reported beneficiary counts fall inside the capacity-implied 95% interval (80.4% in 2023, n = 112), below the nominal 95%. The 2023 reported total is 155 million people, while the median sum of the "capacity × people-per-MW" implied intervals is 263 million: reported counts run systematically about 41% below the capacity-implied values. The gap does not say the reported counts are wrong — counts come from questionnaires and estimates, capacity from installation statistics, and the two production paths have no reason to obey one conversion rate — it says the two sets of reported values are not bound by a stable conversion relationship. Any "capacity → beneficiaries" conversion, common in advocacy material, carries roughly ±40% of definitional freedom.

![Figure 10. Beneficiaries: reported values and capacity-implied intervals](figures/fig_beneficiaries.png)

*Figure 10 | Beneficiaries in 2023: who is counted, and what capacity implies.* (a) Top 12 countries by reported beneficiaries (millions). (b) Reported count against the capacity-implied interval by country (log scale; vertical lines = 95% intervals; dashed line = y = x). Data: S1 (ELECACC panel); computation: `A/src/23_beneficiary_uncertainty.py`, tables `beneficiary_uncertainty_country_year.csv` and `beneficiary_uncertainty_summary.json`; figure: `paper/make_paper_figures.py` (fig_beneficiaries).

### 4.7 Functioning capacity and the 2030 pathway

Reported gross stock is not the capacity still operating. Weibull cohort convolution gives two scenario estimates of 2023 functioning capacity: 9.604 GW under the regular scenario and 7.592 GW under the early-loss scenario — retirement gaps of 13.8% and 31.9% against the reported 11.143 GW. Per person in reporting countries, nameplate capacity is 2.19 W per person, while functioning capacity is 1.89 or 1.49 W per person — less than half the draw of a 5-watt LED bulb.

Under the pre-declared parameter grid (lifetime scale × 0.75–1.5, shape × 0.8–1.2) and the common multiplicative revision envelope (±25%), the conditional interval for 2023 functioning capacity is 4.623–14.658 GW, with parameters flagged as not externally identifiable. Synthetic-truth coverage checks show country-level coverage of 95.3% (1,098/1,152), region–year–vintage coverage of 95.8% (138/144) and version-level and global coverage of 100% — well calibrated against the nominal 95%. This is an internal diagnostic, not an external calibration.

![Figure 11. The measurement ladder: nameplate to functioning capacity](figures/fig_measurement_ladder.png)

*Figure 11 | The measurement ladder: reported nameplate capacity is not capacity that still works.* (a) Three constructs in 2023 (grey = retired or never operating). (b) Per person in reporting countries. All values are conditional scenarios, not measurements. Data: S1; computation: `C/src/22_stock_flow.py` (`stock_flow_summary.json`, `active_capacity_summary.json`); figure: `paper/make_paper_figures.py` (fig_measurement_ladder).

A further structural feature of off-grid statistics is the dominance of a single technology category. "Other solid biofuels (electricity)" is 45.7% of the 2023 global total (5,089 of 11,143 MW), with 94.0% concentrated in five countries (Indonesia 3,034 MW, India 1,013 MW, Malaysia 532 MW, Bolivia 133 MW, Peru 73 MW). The category is itself volatile: 4,281 MW in 2016, 3,627 MW in 2017, 4,772 MW in 2022 and 5,089 MW in 2023. The category is plausibly IRENA's estimate of off-grid bioenergy in a few countries rather than questionnaire data.

**Table 4. Leave-one-out sensitivity to the bioenergy category.**

| Indicator | With bioenergy | Without bioenergy | Relative change |
|---|---:|---:|---:|
| 2023 reported total | 11,143 MW | 6,054 MW | −45.7% |
| Functioning lower bound | 4.623 GW | 2.974 GW | −35.7% |
| Functioning upper bound | 14.658 GW | 7.873 GW | −46.3% |
| 2030 baseline forecast | 14,046 MW | 8,009 MW | −43.0% |

The leave-one-out analysis shows that excluding the category moves the global total, the functioning interval and the 2030 forecast sharply downward. This paper neither deletes the category nor treats the without-category view as a revised estimate; both sets of results are published together, and any citation must disclose the dependency.

![Figure 12. Leave-one-out sensitivity to the bioenergy category](figures/fig39_loo.png)

*Figure 12 | Leave-one-out sensitivity to the single bioenergy technology category.* (a) Global total, functioning interval and 2030 baseline forecast with and without the category. (b) Top five countries in 2023 category capacity. (c) The category's 45.7% share of the 2023 global stock. Data: S1; computation: `C/src/35_technology_sensitivity.py`, tables `technology_loo_*` and `technology_sensitivity_summary.json`; figure: `paper/make_paper_figures.py` (fig39).

The time dimension of functioning capacity extends to 2030. The 2030 baseline forecast of Table 4 (14,046 MW) is a gross stock, while the functioning interval above runs only to 2023. Combining the two: for each forecast country, the predicted 2024–2030 gross increments are allocated to leaf-level cohorts by the 2023 technology-leaf shares, and the same Weibull scenarios are convolved over the cohorts to produce a functioning-stock pathway. The result: the 2030 gross stock of 14,046 MW corresponds to 9,847 MW of functioning capacity under the regular scenario (70% of gross) and 6,524 MW under the early scenario (46% of gross); propagating the conformal interval of the gross stock through the same convolution gives a scenario envelope of 5,330–16,217 MW. In other words, under the advocacy framing of "14 GW of off-grid installations by 2030", actual functioning capacity is about 6.5–9.8 GW — retirement consumes 30–54% of the gross stock within seven years.

The pathway is a composite "forecast × retirement" scenario in which both links are conditional: the retirement parameters are scenario extrapolations, not estimated lifetimes; the forecast increments are allocated by 2023 leaf shares, and later changes in deployment structure are not modelled; the envelope is a monotonically propagated conformal band, not a probabilistic interval. It completes the promise of the paper's title — from gross installations to reliable energy services — through 2030, but it remains a conditional scenario, not an official forecast.

![Figure 13. Functioning-capacity pathway to 2030](figures/fig40_active_pathway.png)

*Figure 13 | Functioning-capacity pathway, 2024–2030.* (a) Global total: orange = forecast gross stock; blue/green = functioning stock under the regular/early retirement scenarios; light-blue band = scenario envelope from propagating the gross conformal interval through the same convolution. (b) 2030 functioning capacity by region (regular scenario). (c) 2023 (observed) versus 2030 (scenario). Data: S1, S4; computation: `C/src/37_active_pathway.py`, tables `active_pathway_country_year.csv` and `active_pathway_summary.json`.

As physical corroboration of the functioning-capacity narrative, the paper also computes the implied capacity factor of off-grid systems. Pairing off-grid generation with capacity in the 2024 dataset (2015–2022, 147 countries, 2,755 country–year–family observations) gives cf = generation × 1000 / (capacity × 8760). The full-sample median cf is 0.195; by family, hydro 0.393, bioenergy 0.300, wind 0.200 and solar PV 0.164 (interquartile range 0.147–0.186). Physically impossible observations (cf > 1, generation above year-round full-nameplate output) account for only 1.3%, indicating that these two quantities — never cross-validated at the source within the same reporting system — are broadly self-consistent. The distribution is a reporting-consistency diagnostic, not a physical capacity credit; the cf of off-grid PV sits below the lower edge of typical grid-connected PV values, consistent with partial loading, outages and maintenance downtime in off-grid systems.

### 4.8 Reliable capacity and storage economics

Functioning capacity asks whether a plant is still running; reliable capacity asks how much it contributes during the evening peak. Using NASA POWER hourly irradiance as a modelled resource, with synthetic load shapes and state-of-charge constraints, the paper computes ELCC-like capacity credits for eight countries across 80 resource/load/storage scenarios. The median capacity credit under the four-hour evening-peak scenario is 24.6%, with a range of 16.4–35.0% — close to a twofold country difference even under identical resource assumptions. Storage duration is a stronger sensitivity dimension than country: raising duration from one to eight hours raises the capacity credit substantially, with different slopes across countries. The indicator is a screening scenario, not a measured national ELCC; loads are synthetic shapes, unvalidated against real dispatch.

![Figure 14. Hourly resource–load reliable-capacity scenarios](figures/fig37_reliable_capacity.png)

*Figure 14 | Hourly resource–load reliable-capacity scenarios.* (a) Capacity credit for eight countries under the four-hour evening-peak scenario (dashed line = median 24.6%). (b) Storage-duration sensitivity (evening peak / flat, eight-country medians). (c) Region × duration median capacity-credit heatmap. All results are ELCC-like scenarios under NASA POWER modelled resource and synthetic loads. Data: S9; computation: `C/src/33_reliable_capacity.py`, table `reliable_capacity_summary.json`.

On storage economics, across the scenario grid (diesel delivered cost 0.40–1.05 USD/kWh; system LCOS 0.10–0.30 USD/kWh), the system LCOS of every scenario combination lies below the diesel delivered cost. The reversal condition is explicit: when diesel delivered cost falls below about 0.30 USD/kWh (the highest system LCOS in the grid), the cost advantage reverses. "Cheaper in every combination" holds only within this grid; it is not a universal conclusion. The mixed-integer sizing of hybrid systems constrains non-negative state of charge, state-of-charge upper bounds, power limits and cyclic energy conservation explicitly, with a maximum energy-balance residual of 3.25×10⁻⁹ kWh.

---

## 5 Discussion

### 5.1 Scope precedes indicators

Every finding of this paper reduces to one proposition: scope precedes indicators. In off-grid statistics the word "capacity" has at least four distinct meanings — gross reported stock, functioning stock, the energy index and reliable capacity — differing from one another by multiples. A total quoted without a declared scope is unreliable; a cross-version comparison without scope decomposition is invalid.

Within-institution scope drift makes the problem sharper. For the same "2023 off-grid capacity", the official 2026 H2 API and the 2024 dedicated dataset give answers 32.3% apart, of which about 70% is classification scope expansion and about 30% is cell-level restatement. The three-vintage revision chain swings ±1.9 GW under native scopes but moves only 2.4% restricted to identical country × technology-family cells. Combined with the cross-product mirror scope gap (−24.4%), the conclusion is that "off-grid capacity" has no denominator that is declared stable across versions. Any cross-version comparison — including the official time series itself — must take scope decomposition as its precondition.

For IRENA and peer statistical agencies, the direct implication is that statistical releases should state the country and technology scope of the off-grid classification explicitly and publish a bridge table whenever the scope changes. Without a bridge table, the official historical series itself breaks at every scope change, and users cannot distinguish a break caused by real change from one caused by scope adjustment.

### 5.2 Recommendations for statistical producers

The audit supports four concrete recommendations. First, publish technology-leaf detail alongside totals. Headline totals do not show the 45.7% structural dominance of a single category and the scope ambiguity; leaf detail is cheap to publish and rich in information. Second, publish revision history and revision uncertainty intervals. The revision-propagation analysis shows that the 31.1% median interval width of the off-grid sub-indicator can be reconstructed from a public revision history; users should not have to guess. Third, publish source annotations. The transparency audit of Section 2.3 shows that none of the four official off-grid PDFs contains source annotations — the publication provides no provenance, so users can only rebuild it from file hashes. Fourth, the bioenergy category should be a priority review object: its 45.7% global share, its 94% concentration in five countries and its own volatility make it the single point with the greatest influence on total stability in the entire system.

### 5.3 Implications for decision-makers

For users of off-grid statistics, the findings carry three direct implications. First, the true uncertainty of any single-vintage forecast or target is dominated by version revision rather than model noise: the 2026 official values deviate from the 2024-vintage forecasts by a median of +49.6%, and conformal coverage is only 42.8%. Treating version updates as first-order risk and model error as second-order noise is the correct posture toward these statistics. Second, "installed capacity" in advocacy framing should be read as gross stock: the 2030 gross forecast of 14 GW corresponds to 6.5–9.8 GW of functioning capacity, retirement consuming 30–54% within seven years. Third, capacity-to-beneficiary conversion carries ±40% of definitional freedom, and communication built on "XX million beneficiaries" should state its conversion basis.

### 5.4 Limitations

The limitations of this paper are as visible as its contributions. First, descriptive is not causal. Cross-sectional associations (Africa slope +5.51, p = 0.00413, n = 47) are baseline-group characteristics, not policy causal effects; the country-level correlation of nightlights with off-grid capacity change (ρ = −0.003, n = 116, p = 0.97) and the corresponding correlation for beneficiary change (ρ = −0.225, n = 101, p = 0.024) cannot validate off-grid deployment; the survey-access comparison (ρ = 0.261, n = 116, p = 0.0047) cannot separate on-grid from off-grid; and the public-finance association under country fixed effects is insignificant. All causal language has been downgraded to association description. Second, functioning capacity and reliable capacity are scenarios, not measurements: the Weibull parameters are not externally identifiable, loads are synthetic shapes and the resource is modelled data. Third, some data were unavailable in this environment: a country-level residential electricity-price series (the World Bank API returns errors, and residential prices are not among its standard indicators) keeps the diesel-reversal conclusion in scenario-grid form rather than a country map; the 2026 off-grid dedicated statistics and the 2021 official generic release depend on IRENA's publication.

---

## 6 Conclusions

This paper restores off-grid renewable energy statistics from single reported values to measurement results that carry scope, provenance, revision and uncertainty, and delivers a reproducible audit chain. Six conclusions follow.

First, scope precedes indicators, and scope drifts within institutions. Without separating energy attributes, supply mode, technology leaf nodes and physical quantity, SDG 7.b.1-type indicators inflate through parent/subcategory double-counting and heat-scope leakage — the paper's own early pipeline erred by 31.7%. The corrected 2023 official total is 11,143.2 MW (maximum reconciliation difference 0.072 MW against the official PDF), while the official 2026 H2 API gives 14,744.9 MW for the same year (+32.3%), of which about 70% is classification scope expansion and about 30% is cell-level restatement. Same institution, same indicator, no denominator declared stable across products.

Second, same-progeny agreement is not independent validation. Three-source fusion of the total-renewable indicator counts one effective observation; the 25.4% versus 14.6% width difference is mainly the √3 pseudo-replication cost. The off-grid sub-indicator is single-source and uses revision propagation instead (31.1%, 2,280 country–years). The beneficiary count is single-vintage; its capacity-implied interval agrees with 75.6% of reported values, and capacity-to-count conversion carries ±40% of definitional freedom.

Third, revision is the dominant uncertainty and is not explained by capacity variables. The three-vintage chain swings ±1.9 GW under native scopes but only 2.4% restricted to identical country × technology-family cells — the denominator is unstable, not the values. Revision magnitude correlates with neither GDP nor the Statistical Performance Indicators; the 2026 official values deviate from 2024-vintage forecasts by a median of +49.6% with 42.8% conformal coverage — version-to-version restatement dominates forecast error.

Fourth, functioning capacity is identifiable only conditionally, and 2030 is no exception. The 2023 conditional interval is 4.623–14.658 GW; extending the retirement scenarios over forecast cohorts, the 2030 gross stock of 14,046 MW corresponds to 6.5–9.8 GW of functioning capacity, with the whole path dominated by a single technology category (the 2030 forecast without bioenergy is 8,009 MW).

Fifth, the off-grid share of finance is not identifiable, and finance does not follow installations. Public investment flows (USD 27 billion in 2022) are validated by two independent channels (r = 0.989) but show no significant association with off-grid deployment under country fixed effects.

Sixth, decisions must carry boundaries. Reliable capacity is an ELCC-like scenario; storage is viable under specific cost assumptions (reversal below about 0.30 USD/kWh diesel delivered cost); the forecast global total carries no aggregated interval; the revision early warning is a weak tool. These boundaries matter as much as the numbers themselves.

For IRENA and peer statistical agencies, the audit chain — scope decomposition, revision history, provenance analysis, uncertainty propagation — demonstrates that a measurement-science audit of an official statistical product is feasible at a cost far below its value. For users, the most important caution may be this: in these statistics, the most dangerous number is not the one with the largest error, but the single reported value that looks most precise.

---

## References

1. IRENA. *Off-grid Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
2. IRENA. *Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
3. IRENA. *Off-grid Renewable Energy Statistics 2021*. Abu Dhabi: International Renewable Energy Agency, 2021.
4. IRENA. *Renewable Power Generation Costs in 2023*. Abu Dhabi: International Renewable Energy Agency, 2024.
5. UN Statistics Division. *SDG Indicator 7.b.1: Installed renewable energy-generating capacity in developing countries (watts per capita) — Metadata*. New York: United Nations.
6. World Bank. *World Development Indicators* (API: SP.POP.TOTL, NY.GDP.PCAP.CD, SI.POV.GINI, EG.ELC.LOSS.ZS, EG.ELC.ACCS.ZS, EG.CFT.ACCS.ZS). Washington, DC: World Bank.
7. ESMAP, IEA, IRENA, & World Bank. *Tracking SDG7: The Energy Progress Report*. Washington, DC: World Bank, annual.
8. GOGLA. *Global Off-Grid Solar Market Report*. Utrecht: Global Off-Grid Lighting Association, semi-annual.
9. International Monetary Fund. *Data Quality Assessment Framework (DQAF)*. Washington, DC: IMF.
10. Our World in Data. *Population* (UN World Population Prospects) and *Electricity production by source*. Oxford: Global Change Data Lab.
11. Hoesly, R. M., & Smith, S. J. (2018). A functional data analysis of the revision process of energy statistics. *Environmental Research Letters*.
12. Gelman, A., et al. *Bayesian Data Analysis* (3rd ed.). Boca Raton: CRC Press, 2013.
13. Keane, A., et al. (2011). Capacity value of wind power. *IEEE Transactions on Power Systems*, 26(2), 564–572.
14. Companion paper A. *Measurement, provenance and revision behaviour in IRENA off-grid renewable electricity statistics: a reproducible audit*. Manuscript, repository A (OffGrid-SDG7), `A/PAPER.md`.
15. Companion paper B. *A provenance-constrained reconstruction of global renewable electricity generation and capacity, 1940–2025*. Manuscript, repository B (RePipeline), `B/PAPER.md`.
16. Companion paper C. *From gross installations to conditional energy services: functioning capacity, forecasting and reliable capacity of off-grid renewables*. Manuscript, repository C (OffGrid-AI), `C/PAPER.md`.

---

## Appendix A. Provenance and calculation index for headline numbers

Every headline number in the paper, its source and the computation that produces it. Modules refer to the repository accompanying the paper (A = OffGrid-SDG7, C = OffGrid-AI); all result tables are machine-generated and hash-pinned inputs are recorded in `A/data/raw/_SOURCES.json`.

| # | Quantity | Value | Source(s) | Computation (module → table) |
|---|----------|-------|-----------|------------------------------|
| 1 | 2023 global off-grid renewable capacity (corrected) | 11,143.2 MW | S1 | `A/src/02_clean.py`, `04_reconcile.py` → `offgrid_renewable_capacity_panel.parquet`; class-by-class reconciliation with official PDF Total rows |
| 2 | Reconciliation max absolute difference vs official PDF | 0.072 MW | S1, S8 | `A/src/04_reconcile.py` → `reconciliation_report` |
| 3 | 2023 checksum (test-asserted) | 11,143.169 MW | S1 | hard assertion in `A/tests/test_clean.py` |
| 4 | Cumulative gross additions 2015–2023 | 9,395 MW | S1 | sum of positive annual increments (flow), `C/tables/stock_flow_tech_family.csv` |
| 5 | Revision cells analysed | 2,875 positive-start; 1,107 newly reported; 528 vanished | S2, S3 | `A/src/07_revision_meta.py` → `revision_country.csv` |
| 6 | Off-grid vs on-grid revision test | p = 2.42×10⁻⁹⁸ (n = 16,013) | S2, S3 | one-sided Mann–Whitney, `A/src/07_revision_meta.py` |
| 7 | Same-system control | median 0.048 vs 0.000, p = 7.0×10⁻¹²⁶; increment p = 0.062 (n = 4,152) | S2, S3 | `A/src/07_revision_meta.py` → `revision_system_comparison.csv` |
| 8 | Revision vs GDP / SPI / region | p = 0.1549 / 0.416 (n = 97) / 0.587 / ANOVA p = 0.03496 | S2, S3, S6 | `A/src/07_revision_meta.py`, `24_spi_covariate.py` → `revision_spi_tests.csv` |
| 9 | Vintage dispersion of four official PDFs | changed shares 58%/27%/16%; log-ratio robust σ = 0.80 | S8 | `C/src/36_vintage_sigma.py` → `vintage_sigma_summary.json` |
| 10 | 2023 total under PXWeb 2026 H2 | 14,744.9 MW (+3,601.7 MW, +32.3%) | S4 | `A/src/25_pxweb_official.py` → `pxweb_official_summary.json` |
| 11 | Scope-drift decomposition | +2,536.5 (32 cells) / +1,075.1 (104) / −9.9 (16) | S1, S4 | `A/src/25_pxweb_official.py` → `pxweb_scope_drift.csv` |
| 12 | Three-vintage chain, 2020 | 10,513 → 8,656 → 10,672 MW as published; 8,489 → 8,656 → 8,693 MW (+2.4%) common scope | S2, S3, S4 | `A/src/25_pxweb_official.py` → `pxweb_revision_chain.csv` |
| 13 | Out-of-time forecast check | median deviation +49.6%; conformal coverage 42.8% (43.9% matched-scope, n = 132) | S4 | `A/src/25_pxweb_official.py` → `pxweb_out_of_time.csv` |
| 14 | Revision early warning | CV-AUC 0.602 (RF 0.566); forward AUC 0.719 vs baseline 0.649 | S1–S3 | `A/src/16_revision_forecast.py` → `revision_forecast_eval.json` |
| 15 | Provenance-aware fusion | median 95% CI width 25.4% (4,176 country–years); pseudo-independent 14.6% | S1–S5 | `A/src/17_fusion_lineage.py` → `fusion_lineage.json` |
| 16 | Off-grid revision-propagated CI | median width 31.1% (2,280 country–years) | S1 | `A/src/05_dqi_uncertainty.py` → `sdg7_b1_with_ci.csv` |
| 17 | Beneficiaries 2023 | 155 M reported (119 countries); implied median 263 M; agreement 75.6% (2023: 80.4%, n = 112) | S1 | `A/src/23_beneficiary_uncertainty.py` → `beneficiary_uncertainty_summary.json` |
| 18 | 2022 ranking | 81 countries; 6/10 top-5 pairs distinguishable at 95% | S1–S7 | covariance-aware pairwise intervals, `A/src/05_dqi_uncertainty.py` |
| 19 | Functioning capacity 2023 | regular 9.604 GW; early-loss 7.592 GW; conditional interval 4.623–14.658 GW | S1 | Weibull cohort convolution, `C/src/22*` → `stock_flow_summary.json`, `active_capacity_summary.json` |
| 20 | Synthetic-truth coverage | country 95.3% (1,098/1,152); region–year–vintage 95.8% (138/144); version/global 100% | S1 | `A/src/05_dqi_uncertainty.py` → `synthetic_truth_coverage.json` |
| 21 | Bioenergy dominance | 45.7% of 2023 total (5,089/11,143 MW); 94.0% in five countries | S1 | `C/src/35_technology_sensitivity.py` → `technology_sensitivity_summary.json` |
| 22 | Leave-one-out (bioenergy) | 2030 forecast 14,046 → 8,009 MW (−43.0%) | S1 | `C/src/35_technology_sensitivity.py` → `technology_loo_forecast.csv` |
| 23 | 2030 functioning pathway | gross 14,046 → functioning 9,847 (regular) / 6,524 MW (early); envelope 5,330–16,217 MW | S1, S4 | `C/src/37_active_pathway.py` → `active_pathway_summary.json` |
| 24 | Implied capacity factor | median 0.195; cf > 1 in 1.3% (2,755 country–year–family obs.) | S1 | `C/src/39_capacity_factor.py` → `offgrid_capacity_factor_summary.json` |
| 25 | Public investment flows 2022 | 27,028 MUSD (renewable 20,262); top-5 share 53.7%; HHI 0.082; channels r = 0.989 | S4 | `A/src/22_public_flows.py` → `public_flows_summary.json` |
| 26 | Finance–deployment fixed effects | −0.19 (p = 0.885) / +0.35 (p = 0.386) / −73.9 (p = 0.088) MW/MUSD | S4 | `A/src/22_public_flows.py` → `public_flows_panel_fe.csv` |
| 27 | Reliable capacity | 8 countries, 80 scenarios; median credit 24.6% (16.4–35.0%), evening-peak 4 h | S9 | `C/src/33_reliable_capacity.py` → `reliable_capacity_summary.json` |
| 28 | Storage economics | LCOS 0.10–0.30 vs diesel 0.40–1.05 USD/kWh; reversal ≈ 0.30 USD/kWh; MILP residual 3.25×10⁻⁹ kWh | S9 + cost grid | `C/src/` storage modules → `storage_lcoe_comparison.csv`, `island_microgrid_milp.csv` |

## Appendix B. Reproducibility map

| Paper figure | Generating script | Input result tables |
|---|---|---|
| Fig. 1 | `paper/make_paper_figures.py` (fig01) | `C/tables/stock_flow_tech_family.csv` |
| Fig. 2 | `paper/make_paper_figures.py` (fig_world_maps) | `A/tables/dqi_scores.csv`, `A/tables/revision_country.csv` |
| Fig. 3 | `paper/make_paper_figures.py` (fig_drift_waterfall) | `A/tables/pxweb_scope_drift.csv`, `pxweb_revision_chain.csv` |
| Fig. 4 | `paper/make_paper_figures.py` (fig24) | `A/tables/revision_forecast_eval.json` |
| Fig. 5 | `A/src/22_public_flows.py` | `A/tables/public_flows_summary.json`, `public_flows_panel_fe.csv` |
| Fig. 6 | `paper/make_paper_figures.py` (fig22_lineage_audit) | `A/tables/lineage_audit.csv`, `lineage_clusters.csv` |
| Fig. 7 | `paper/make_paper_figures.py` (fig25) | `A/tables/fusion_lineage.json` |
| Fig. 8 | `paper/make_paper_figures.py` (fig03) | `A/tables/sdg7_b1_with_ci.csv` |
| Fig. 9 | `paper/make_paper_figures.py` (fig12) | `A/tables/sdg7_b1_with_ci.csv` |
| Fig. 10 | `paper/make_paper_figures.py` (fig_beneficiaries) | `A/tables/beneficiary_uncertainty_country_year.csv` |
| Fig. 11 | `paper/make_paper_figures.py` (fig_measurement_ladder) | `C/tables/stock_flow_summary.json`, `active_capacity_summary.json` |
| Fig. 12 | `paper/make_paper_figures.py` (fig39) | `C/tables/technology_sensitivity_summary.json` |
| Fig. 13 | `C/src/37_active_pathway.py` | `C/tables/active_pathway_country_year.csv` |
| Fig. 14 | `paper/make_paper_figures.py` (fig37) | `C/tables/reliable_capacity_summary.json` |

## Data and code availability

All code, hash-pinned input records, result tables and figures are released in the public repository accompanying this paper (subrepositories A, B and C plus the `paper/` directory). The authoritative panel is `A/data/processed/offgrid_renewable_capacity_panel.parquet`; provenance hashes are recorded in `A/data/raw/_SOURCES.json`; the data contract that binds all three subrepositories is `DATA_CONTRACT.md`. IRENA raw data remain the property of IRENA and are used under its publication licence; World Bank, UN and Our World in Data data are used under their respective public licences.
