# Measurement, Provenance and Revision Behaviour in IRENA Off-Grid Renewable Electricity Statistics: A Reproducible Audit

*Companion paper A of the off-grid renewable energy statistics audit programme (repositories A, B, C and the umbrella audit).*

---

## Abstract

Off-grid renewable electricity is a pillar of Sustainable Development Goal 7, yet its official statistics publish single reported values that leave scope changes, parent/subcategory double-counting, missing retirement records, same-progeny source reuse and continuous revision undocumented. This paper audits the IRENA off-grid statistics at the measurement layer. It first establishes a single authoritative leaf-node panel — renewable, off-grid electricity, mutually exclusive technologies, end-of-year reported gross stock in MW — covering 147 countries over 2000–2023, reconciled class-by-class against the official PDF totals with a maximum absolute difference of 0.072 MW; the corrected 2023 world total is 11,143.2 MW, and the paper's own early pipeline erred by 31.7% purely through scope handling, a demonstration that any total quoted without a declared scope is unreliable. Second, a revision meta-science on 2,875 positive-start cells shows off-grid revisions are significantly heavier than on-grid (Mann–Whitney one-sided p = 2.42×10⁻⁹⁸), a result that survives a same-system control (p = 7.0×10⁻¹²⁶) while the cross-system increment is not significant (p = 0.062); revision magnitude is explained neither by income (p = 0.1549) nor by the World Bank Statistical Performance Indicators (p = 0.416), locating the driver in reporting conventions rather than statistical capacity. Third, a provenance audit shows the three sources of the SDG 7.b.1 total-renewable indicator are same-progeny (UN metadata states the indicator is fed by IRENA; correlations exceed 0.99), so fusion counts one effective observation and the median 95% interval widens from a naive 14.6% to an honest 25.4%, while the single-source off-grid sub-indicator uses revision propagation (31.1%, 2,280 country–years). Fourth, an official PXWeb API snapshot from the second half of 2026 provides a third version time point: its 2023 off-grid total is 14,744.9 MW, 32.3% above the 2024 dedicated extract, and a cell-by-cell decomposition closes exactly into classification scope expansion (+2,536.5 MW, 70.4%), restatement (+1,075.1 MW, 29.9%) and disappearance (−9.9 MW); the three-vintage revision chain for 2020 swings ±1.9 GW under native scopes but moves only 2.4% on identical country × technology-family cells — the variation is scope, not the values. Fifth, public investment flows (2022: USD 27.0 billion) are cross-validated by two independent channels (r = 0.989) but show no significant association with off-grid deployment under country and year fixed effects, and the off-grid share of finance is not identifiable in public data. Sixth, beneficiary counts (155 million reported in 2023) sit systematically about 41% below capacity-implied values, quantifying a ±40% definitional freedom in capacity-to-beneficiaries conversion. A transparency audit of the four official PDFs (237 pages) finds zero source annotations — a strict negative result that motivates the paper's recommendations. The contribution is not a new model but the restoration of official reported values into measurement results that carry scope, provenance, revision and uncertainty information.

**Keywords:** off-grid renewable energy; SDG 7.b.1; measurement error; data provenance; revisions; uncertainty propagation

---

## 1 Introduction

Energy statistics are the foundation of energy policy. For grid-connected power, installed capacity, generation and fuel consumption are cross-validated by a mature accounting system. For off-grid renewables, that system faces fundamental difficulties: the assets are small, numerous and dispersed; the technology categories straddle electrical and non-electrical applications; retirement is not systematically recorded; and the reporting chain runs through questionnaires whose returns are uneven. The International Renewable Energy Agency's *Off-grid Renewable Energy Statistics* is the most authoritative public source in this field, and the UN SDG 7.b.1 indicator is built primarily on it. Yet both publish single values, and at least four classes of measurement problem hide inside the totals.

The first is scope. Off-grid statistics straddle electrical versus non-electrical applications, total renewable versus off-grid, on-grid versus off-grid, and gross versus functioning stock; parent and "of which" subcategory structures invite double-counting, and heat-based scopes can leak into electrical capacity. The second is revision. The same historical number is modified repeatedly across editions, and the public record keeps only the latest value. The third is provenance. The off-grid component of SDG 7.b.1 is supplied by IRENA, so agreement between the two is not independent validation. The fourth is uncertainty. Rankings, forecasts and policy tracking all rest on these values, yet no public product publishes a credible interval.

This paper is the measurement-layer companion of a three-repository audit programme: repository B reconstructs the global generation and capacity base (companion paper B), repository C analyses functioning capacity, forecasting and reliable capacity on top of this paper's panel (companion paper C), and the umbrella audit integrates all three. The paper's questions are three. What is the statistical scope of off-grid renewable capacity, and which structures contaminate the totals? What patterns do revision, missingness and multi-source consistency exhibit, and can they be anticipated? How uncertain are the derived quantities, and where does the uncertainty actually come from?

## 2 Data and the authoritative panel

Table 1 of the umbrella audit registers every source; the measurement layer relies on five. The IRENA *Off-grid Renewable Energy Statistics 2024* dedicated extract is the capacity authority: 147 countries, 2000–2023, renewable electricity technology leaf nodes, downloaded from irena.org with the SHA-256 recorded in a provenance register. The IRENA generic statistics 2024 and 2021 editions — the 2021 edition obtained from a public GitHub mirror because irena.org returned HTTP 403 in the study environment, a Korean-processed edition used only as a version time point — provide the total-renewable construct and the first revision vintage. The UN SDG 7.b.1 database provides the cross-institution reconciliation. The official PXWeb API, snapshotted in the second half of 2026, provides a third version time point (224 countries/areas, 2000–2025, on/off-grid split, plus public investment for 162 countries/areas, 2000–2024). World Bank and OWID series provide covariates and denominators.

The authoritative panel follows four rules. Only renewable, off-grid electricity, technology leaf-node rows enter; parent totals, "of which" subclasses, solar cookers and ethanol cookers are excluded. True zeros are kept and missing values stay NaN — the two are statistically distinct. Every point retains its version and technology attribution; nothing is silently deleted. Every number traces to a specific table of the official PDFs.

The necessity of scope correction is best shown by failure. An early version of this project's pipeline reported 14,679.8 MW for 2023 — 3,536.7 MW (31.7%) above the official 11,143.2 MW. The error was entirely in the pipeline: double-counting of the solar-pump "of which" subclass (1,165.4 MW), of the lights and solar-home-system parent (493.8 MW) and of other off-grid PV subclasses (1,593.8 MW), plus heat-scope leakage from solar cookers (77.1 MW) and electrical-capacity leakage from ethanol cookers (206.6 MW). The corrected panel reconciles class-by-class with the official PDF totals to 0.072 MW, and the 2023 checksum of 11,143.169 MW is hard-asserted in the test suite. Nothing in IRENA's publication caused the error; scope handling alone produced 31.7%.

## 3 Methods

### 3.1 Five-layer validation

Type and unit validation checks that every point carries correct unit and energy-attribute labels. Coverage-matrix validation checks country–year–technology completeness. Physical-constraint validation checks capacity factors against physical bounds. Stock-logic validation checks monotonicity and one-sided changes. Version-completeness validation checks the appearance and disappearance of the same number across versions. The five layers flag 9,586 cells, each retaining attribution and scope labels. A descriptive data quality index (DQI) aggregates missingness, revision magnitude, cross-source agreement, flag rate and continuity on a 0–100 scale — an audit-prioritisation score, never a reliability probability, and a PCA diagnostic shows its dimensions are redundant (first component 43.3%, cross-source loading 0.965), so equal weighting is not supported.

### 3.2 Revision meta-science

The 2021 and 2024 editions are aligned cell by cell on years both cover (2000–2020). Relative revision rates are computed on positive-start cells only — the 2021 mirror fills non-existent combinations with exact zeros, so zero-to-positive changes are classified as "newly reported" (1,107 cells) and excluded from revision rates, while 528 vanished cells are tracked separately. Off-grid versus on-grid differences use a one-sided Mann–Whitney test. Because the off-grid side is a cross-product comparison (authoritative 2024 panel versus generic 2021 mirror) while the on-grid side compares within the generic mirror, a same-system control at technology-family granularity (n = 4,152) separates genuine revision behaviour from product switching. Explanatory covariates are log GDP, region and the World Bank Statistical Performance Indicators.

### 3.3 Provenance-aware fusion

The total-renewable indicator has three sources: IRENA detail recomputation, IRENA published values and UN SDG 7.b.1. UN metadata states the indicator is fed by IRENA; pairwise correlations exceed 0.99. The three sources form one provenance cluster and fusion counts a single effective observation, with within-cluster dispersion and the global residual forming the uncertainty floor. The off-grid sub-indicator has a single source and uses revision propagation instead: lognormal sampling with the country's revision standard deviation, plus a shared region–year–vintage term (2%) and a shared version term (1%), over 2,280 country–years. Beneficiary counts, single-vintage with no revision history, are connected to capacity through "people per MW" to construct capacity-implied intervals.

### 3.4 The third version time point

The PXWeb official API snapshot is compared against the 2024 dedicated extract at three levels: technology-level reconciliation for 2023, country × technology-family decomposition of the gap, and a three-vintage revision chain for 2020 (2021 mirror, 2024 extract, 2026 H2 API) under native and common scopes. An out-of-time check compares the 2026 H2 observed 2024 values against forecasts produced by the 2024 vintage.

## 4 Results

### 4.1 Scope correction and validation

The corrected 2023 world total is 11,143.2 MW with a maximum class-by-class reconciliation difference of 0.072 MW against the official PDF. The five validation layers flag 9,586 cells; the physical layers flag 1,939 capacity-factor violations and 3,711 generation-without-capacity cells, all retained with attribution. Of the 220 countries in the conceptual ladder, one reports generation above the nameplate physical ceiling. The old scope's inclusion of non-renewable off-grid capacity — a root-scope error — is removed from the main pipeline.

### 4.2 Revision behaviour

Off-grid revisions are significantly heavier than on-grid (p = 2.42×10⁻⁹⁸, n = 16,013). The same-system control confirms the direction: the same-system off-grid median relative revision is 0.048 against same-system on-grid 0.000 (p = 7.0×10⁻¹²⁶), while the cross-system increment is not significant (p = 0.062). "Off-grid revision is heavier" is therefore not a product-switching artefact, though its magnitude contains a small scope-rearrangement component. Revision magnitude correlates with neither log GDP (p = 0.1549) nor the Statistical Performance Indicators (p = 0.416, n = 97; p = 0.587 jointly with log GDP), while regional differences are significant (ANOVA p = 0.035). The interpretation is that revision practice stems from reporting conventions rather than observable capacity or income gaps. An early-warning logistic regression on 2021-time-point features reaches a five-fold cross-validation AUC of 0.602 (random-forest control 0.566) — a weak tool, not a deterministic prediction.

### 4.3 The third version time point: scope drift

For 2023, the PXWeb 2026 H2 official total is 14,744.9 MW — 3,601.7 MW (32.3%) above the authoritative panel. The decomposition closes digit-for-digit: classification scope expansion (+2,536.5 MW across 32 cells and 30 countries, including China and high-income countries such as France, Portugal, Lithuania, Ireland and Serbia, plus 50 MW of geothermal), restatement (+1,075.1 MW across 104 cells, where genuine revision and scope restatement are inseparable — the Argentine bioenergy jump from 6.4 MW to 90.5 MW can only be a restatement), and disappearance (−9.9 MW across 16 cells). The three-vintage chain for 2020 runs 10,513 → 8,656 → 10,672 MW under native scopes — an apparent swing of ±1.9 GW — but 8,489 → 8,656 → 8,693 MW on identical country × technology-family cells, a total movement of 2.4%. Under a common scope the 2020 value is stable; what varies is scope. The out-of-time check shows a median forecast deviation of +49.6% and conformal coverage of 42.8% (43.9% on the matched-scope subset): version-to-version restatement, not model noise, dominates forecast error.

### 4.4 Provenance-aware uncertainty

Across 4,176 country–years, the median 95% interval width is 25.4% under provenance-aware fusion against 14.6% for the pseudo-independent control. Because the fused standard deviation is dominated by the revision-history floor (4,083 of 4,176 rows share one constant), the contrast approximates the √3 pseudo-replication cost; its empirical content is the same-progeny judgement, which rests on correlations above 0.99 and on UN metadata, not on the width comparison. The off-grid sub-indicator's revision-propagated intervals have a median width of 31.1% across 2,280 country–years. The 25.4% and 31.1% figures are widths of different physical quantities and cannot be subtracted.

### 4.5 Public finance

The PXWeb public-investment table provides 162 countries/areas over 2000–2024 in constant 2023 USD. Ten aggregate rows unattributable to countries (EU-27, multilateral institutions, unspecified countries and seven ODA regional residuals; 4,540 MUSD in 2022) are removed from country-level summaries. The 2022 total is 27,028 MUSD (renewable subset 20,262), with a top-five share of 53.7% and an HHI of 0.082. Two independent channels agree with a median relative difference of 3.9% across 2,540 country-years (r = 0.989). Under country and year fixed effects, public finance shows no significant association with off-grid gross stock (−0.19 MW/MUSD, p = 0.885), off-grid additions (+0.35, p = 0.386) or total-renewable additions (−73.9, p = 0.088). IRENA's finance flows do not split on-grid from off-grid, so the off-grid share of finance is not identifiable — itself a data-boundary finding.

### 4.6 Beneficiaries

In 2023, 119 countries reported 155 million beneficiaries. Across 2,160 country–years, 75.6% of reported counts fall inside the capacity-implied 95% interval (80.4% in 2023, n = 112), below the nominal 95%. The 2023 reported total of 155 million compares with a capacity-implied median of 263 million: reported counts run systematically about 41% below the "capacity × rate" construct. The gap does not say the reported counts are wrong; it says the two sets of reported values are not bound by a stable conversion, and any capacity-to-beneficiaries conversion carries roughly ±40% of definitional freedom.

### 4.7 Publication transparency: a negative result

A page-by-page scan of the four official off-grid statistics PDFs (2021–2024; 237 pages; about 0.43 million characters of text layer) finds zero data-point-level source annotations: the patterns "Source", "Notes", "Sources" and "References" have no hits. The planned extraction of country–data point–source triplets has no object at the publication level. The negative result is itself the finding, and it supports the recommendation that source annotations be published alongside totals.

## 5 Discussion

Three implications follow. For statistical producers: publish technology-leaf detail, revision history with uncertainty, source annotations, and prioritise the bioenergy category for review — its 45.7% global share, 94% concentration in five countries and internal volatility make it the single point of greatest influence on total stability. For users: treat version updates as first-order risk and model error as second-order noise, read "installed capacity" as gross stock, and state the conversion basis of any beneficiary figure. For the measurement literature: scope precedes indicators, and a total quoted without a declared scope is unreliable — a proposition this paper demonstrates within a single institution, across its own publication products.

The limitations are the mirror provenance of the 2021 edition (zero-fill artefact audited, positive-start cells only), the inseparability of revision and scope restatement at cell level, and the single-vintage nature of the beneficiary data. None of these weakens the central results; each is disclosed where it bears.

## 6 Conclusions

The audit restores IRENA off-grid statistics from single reported values to measurement results carrying scope, provenance, revision and uncertainty. The corrected 2023 total is 11,143.2 MW; the same institution's 2026 H2 API gives 14,744.9 MW for the same year, about 70% of the gap being classification scope expansion; the three-vintage chain moves 2.4% on common scope; revisions are heavier off-grid and not explained by income or statistical capacity; the three sources of the total-renewable indicator are one progeny; finance does not follow deployment; beneficiaries are not bound to capacity by a stable conversion; and the official PDFs publish no source annotations. For users of these statistics, the most dangerous number is not the one with the largest error but the single reported value that looks most precise.

## References

1. IRENA. *Off-grid Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
2. IRENA. *Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
3. IRENA. *Renewable Energy Statistics 2021* (public mirror; Korean-processed edition). Abu Dhabi: International Renewable Energy Agency, 2021.
4. UN Statistics Division. *SDG Indicator 7.b.1 metadata*. New York: United Nations.
5. IRENA. *PXWeb official API* (pxweb.irena.org), 2026 H2 snapshot. Abu Dhabi: International Renewable Energy Agency, 2026.
6. World Bank. *World Development Indicators and Statistical Performance Indicators* (API). Washington, DC: World Bank.
7. Our World in Data. *Population (UN WPP), electricity by source*. Oxford: Global Change Data Lab.
8. International Monetary Fund. *Data Quality Assessment Framework*. Washington, DC: IMF.
9. Hoesly, R. M., & Smith, S. J. (2018). A functional data analysis of the revision process of energy statistics. *Environmental Research Letters*.
10. Gelman, A., et al. *Bayesian Data Analysis* (3rd ed.). Boca Raton: CRC Press, 2013.
11. Companion paper B. *A provenance-constrained reconstruction of global renewable electricity generation and capacity, 1940–2025*. Manuscript, repository B (RePipeline).
12. Companion paper C. *From gross installations to conditional energy services: functioning capacity, forecasting and reliable capacity of off-grid renewables*. Manuscript, repository C (OffGrid-AI).
13. Umbrella audit. *Measurement and uncertainty in off-grid renewable energy statistics: a reproducible multi-version audit of official data*. Manuscript, `paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md`.

## Data and code availability

All code, hash-pinned input records, result tables and figures are released in repository A (OffGrid-SDG7) of the public repository accompanying the audit programme. The authoritative panel is `data/processed/offgrid_renewable_capacity_panel.parquet`; the data contract binding all three repositories is `DATA_CONTRACT.md`. Processed derivative data are released under CC-BY-4.0; IRENA raw data remain the property of IRENA.
