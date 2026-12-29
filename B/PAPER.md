# A Provenance-Constrained Reconstruction of Global Renewable Electricity Generation and Capacity, 1940–2025

*Companion paper B of the off-grid renewable energy statistics audit programme (repositories A, B, C and the umbrella audit).*

---

## Abstract

Reconstructions of global renewable electricity generation and capacity routinely combine sources with different vintages, geographic scopes and statistical production processes, yet the resulting series are usually presented without a record of which disagreements were tested and which were merely reconciled away. This paper documents RePipeline, a reproducible reconstruction of global renewable generation (1940–2025) and reporting-country capacity (2000–2025) built from twelve named series, and formalises its findings as a claim register: every claim carries hard-numbered evidence, an explicit falsifier, the test that adjudicates it, and a status of survives, bounded, robust, unresolved or not supported. The register supports three families of results. First, arithmetic integrity: the World total generation agrees with the sum of nine components within 0.72%, while 127 regional entity-years between 1985 and 2003 carry residuals above 0.1% (maximum about 17.5%) whose mechanism remains unresolved. Second, provenance discipline: UN WPP and World Bank populations are not independent replicates — both map to the UN WPP family — so fusion averages values but does not divide uncertainty by √2; Ember and EI regional generation differences of +28.7% (Europe) and +24.4% (Latin America and the Caribbean) are attributed to scope and vintage as candidates, not proven facts. Third, honest inference: under scenario uncertainty, 7 of 10 pairwise differences among the top five per-capita capacity countries exclude zero at the Bonferroni 5% level in the central scenario, but the significant set changes across low/central/high scenarios (9/7/3), so partial rank separation is robust while any specific separation pattern is not; capacity-factor violations (282 of 6,740 matched rows) are robust as anomalous mass but their cause is unresolved; and a PCA diagnostic (first component 43.3%, cross-source loading 0.965) refutes the original equal-weight design of the composite data quality index, which is retained only as a descriptive audit ordering. The paper contributes a template for reconstructions in which the boundary between demonstrated and merely plausible is itself a published, falsifiable result.

**Keywords:** renewable energy statistics; data reconstruction; provenance; claim register; uncertainty; data quality index

---

## 1 Introduction

Global renewable electricity statistics are assembled, not observed. Generation series are compiled from national statistical offices, industry reports and, for recent years, direct corporate disclosures; capacity series come from a parallel reporting system; population denominators come from yet another. Any reconstruction that spans more than a decade necessarily stitches together sources whose vintages, geographic scopes and production processes differ. The standard presentation — a single clean line on a chart — hides exactly the decisions that make the line possible: which disagreements were resolved, on what evidence, and with what residual doubt.

This paper documents RePipeline, the reconstruction layer of a three-repository audit programme for off-grid renewable energy statistics (companion papers A and C; umbrella audit). RePipeline maintains the global renewable generation and capacity base used by the other two repositories. Its design goal is not a smoother line but a defensible one: every aggregation is backed by an arithmetic identity, every source combination is backed by an explicit provenance judgement, and every strong claim is registered with the evidence and the falsifier that would overturn it.

The contribution is threefold. First, a constraint-graph approach to arithmetic integrity: component series must sum to published totals, and the residuals of that constraint are measured, not assumed away (Section 4.1–4.2). Second, a provenance discipline for source combination: sources are clustered by documented upstream parentage before any independence is claimed, and fusion follows the clustering (Section 4.3–4.4). Third, a claim register that converts scattered findings into falsifiable statements with statuses (Section 3.2 and 4.5–4.10), including an honest negative result about the project's own data quality index (Section 4.10).

The remainder of the paper is organised as follows. Section 2 describes the sources. Section 3 sets out the methods: the constraint graph, the claim register, provenance clustering, population fusion and ranking inference. Section 4 reports the ten registered claims. Section 5 discusses what the register buys and what it cannot. Section 6 concludes.

## 2 Data

The reconstruction rests on twelve named series: IRENA generic statistics (2024 edition), Ember year-2022 archive, Ember current (2026 vintage), BP energy mix 2020 and 2021 editions, UN SDG 7.b.1, UN World Population Prospects, World Bank World Development Indicators, OWID-hosted population and electrification series, and EI statistical review data. Every raw file records URL, download date, SHA-256, byte size, publisher, distributor and licence in a provenance register; the multi-version OWID archive ships with the repository and is hash-verified on every run.

Three provenance facts drive the analysis. First, Ember compiles national official data and industry reports and is therefore a candidate independent source relative to IRENA — a judgement that must be corroborated, not assumed (companion paper A). Second, UN WPP and World Bank population both derive from the UN WPP family, so their agreement is a lower bound on population uncertainty, not an independent replication. Third, the EI review and Ember differ in geographic scope for some regions (notably Europe and Latin America/Caribbean), so level differences between them are expected even when both are correct.

## 3 Methods

### 3.1 The constraint graph

For every entity-year, the published World total generation is compared with the sum of nine component series, and the same identity is checked for regional aggregates. The residual is measured as `100 × (published total − component sum) / published total`. Violations are counted per entity-year, their magnitudes are tabulated, and their temporal endpoints are located. A violation is not treated as an error in either source: it is treated as a fact about the published series that demands a mechanism.

### 3.2 The claim register

Each claim is registered as a row with six fields: identifier, claim, evidence (hard numbers with table references), derivation, falsifier (the observation that would overturn the claim), and the actual test performed. Statuses are discrete: SURVIVES (passes within the stated scope), BOUND (holds only under explicit assumptions), ROBUST (stable across the sensitivity designs tested), UNRESOLVED (current data cannot identify the mechanism) and NOT_SUPPORTED (the original strong claim should be withdrawn). The register is re-adjudicated on every full run by dedicated falsification and sensitivity scripts (`claim_c2_falsification.py`, `claim_c6_sensitivity.py`), so a claim that silently loses its evidence fails the build.

### 3.3 Provenance clustering and population fusion

Sources are clustered by documented upstream parentage before fusion. The UN WPP and WDI population series both map to the `UN_WPP_family` cluster; fusion therefore averages the values but does not divide the spread by √2, and the effective source count follows the explicit provenance assumption rather than the raw count. The fused uncertainty remains a lower bound.

### 3.4 Ranking inference under scenario uncertainty

Per-capita capacity rankings are computed for 27 reporting countries with complete three-technology data. Uncertainty is propagated with 2,000 paired Monte Carlo draws, and pairwise differences among the top five are tested at the Bonferroni-corrected 5% familywise level across three pre-set scenarios (low, central, high). A difference that fails to exclude zero is never reported as equality.

## 4 Results

### 4.1 Arithmetic integrity of the World total (C1)

The absolute residual between the published World total generation and the sum of nine components does not exceed 0.72% in any year. This is the identity the reconstruction stands on, and it survives within the stated scope. It is an arithmetic statement, not a validation of either source.

### 4.2 Long historical regional residuals (C2)

Residuals of 127 regional entity-years exceed 0.1%, all between 1985 and 2003, with a maximum absolute residual of about 17.5%. The pattern is robust: all 127 violating rows have complete components, the large-series residuals exceed 11%, a Mann–Whitney test rejects equality of residual distributions across periods (p ≈ 2.3×10⁻⁴⁷), 7 of 8 affected entities' last violations fall in 1999–2003, and the signs are mixed. The mechanism, however, is unresolved: divergent country composition is a candidate explanation, but pre-2000 member-state series are insufficient to recompute the historical composition. The claim therefore SURVIVES as an arithmetic pattern while its mechanism remains UNRESOLVED — a deliberate refusal to narrativise.

### 4.3 Ember versus EI regional differences (C3)

The mean differences between Ember and EI for Europe (+28.7%) and Latin America/Caribbean (+24.4%) may be related to geographic scope or vintage, but unified-composition historical metadata were not obtainable, so the scope explanation remains a candidate attribution rather than a proven mechanism. The claim is BOUND.

### 4.4 Population: same-progeny, not independent (C4)

The two population sources agree closely across 5,208 paired rows (5,184 country-year plus 24 World aggregate-year). Both map to the `UN_WPP_family`; the fused values average the sources and the spread is not divided by √2. The claim is BOUND on the explicit provenance assumption, and the empirical spread remains a lower bound on population uncertainty.

### 4.5 Top-5 rank separation (C5)

In the central scenario, 7 of 10 pairwise differences among the top five per-capita capacity countries exclude zero at the Bonferroni 5% familywise level. Across low, central and high scenarios the familywise-significant counts are 9, 7 and 3: at least one pair is resolvable in every scenario, so partial rank separation is ROBUST to the scenario choice, while the specific separation pattern is not. Failure to exclude zero is not equality, and the register says so.

### 4.6 Capacity-factor violations (C6)

Of 6,740 matched rows, 282 exceed the technology screening envelope or the hard bound, and 124 have capacity factors above 0.95. The anomalous mass is ROBUST — a robust-quantile envelope gives a Jaccard index of 0.972, and ±20% envelope widths leave the counts between 227 and 505 — but the cause is UNRESOLVED: the flags are candidate data inconsistencies, not proven errors, and metadata proving identical, time-averaged capacity and generation definitions would dissolve them.

### 4.7 The 2025 vintage is incomplete (C7)

The 2025 generation vintage covers 126 entities against 198 in 2024 (58.6% versus 92.1% of the maximum 214). The headline reconstruction year is therefore 2024, and the claim SURVIVES.

### 4.8 Benford forensics (C8)

First-digit counts show no significant deviation from Benford's law at the 5% level across 14 regional tests with adequate samples; two regions are flagged as insufficient-sample. This is a "no deviation detected" result only — it cannot prove authenticity, and the register words it accordingly.

### 4.9 New-installation volatility (C9)

The median coefficient of variation of 2010–2024 country-technology new installations is 1.70. The statistic is BOUND as a descriptive quantity: high volatility can arise from real deployment, corrections or rebasing, and cannot alone diagnose a data problem.

### 4.10 The data quality index is not equal-weight (C10)

A PCA diagnostic of the five DQI dimensions returns a first component explaining 43.3% of variance with a cross-source loading of 0.965 — the dimensions are redundant and the loadings concentrate. The original equal-weight design is NOT_SUPPORTED. The DQI is retained only as a descriptive audit ordering, never a reliability probability; the finding is published as a negative result about the project's own design.

## 5 Discussion

The claim register is the paper's central methodological device. Its value is not that every claim survives — several do not, and one refutes the project's own design choice — but that the status of every statement is explicit, evidence-linked and falsifiable. A reader who disagrees with a BOUND or UNRESOLVED status can locate the exact evidence and the exact test that produced it, and the falsifier states what would change the verdict. This converts methodological caution from a prose apology into a testable artefact.

The register also disciplines scope. Capacity conclusions default to reporting-country solar, wind and geothermal; global generation conclusions are kept separate; and the register explicitly excludes claims the data cannot support — active or reliable capacity, storage dispatch, empirically calibrated capacity sigma, causal learning rates. These exclusions are not hedges; they are the boundary of the reconstruction, published alongside its results.

## 6 Conclusions

A reconstruction of global renewable electricity statistics can be arithmetically clean and still epistemically fragile. The constraint graph catches the arithmetic fragility (one unresolved regional residual cluster, 1985–2003); the provenance clustering catches the epistemic one (same-progeny population, scope-driven Ember–EI differences); and the claim register makes both visible. The reconstruction supports a 2024 headline year, a World generation total consistent with its components within 0.72%, and a ranking statement that is honest about which pairs of countries can and cannot be ordered. It deliberately does not support the claims a smoother presentation would invite.

## References

1. IRENA. *Renewable Energy Statistics 2024*. Abu Dhabi: International Renewable Energy Agency, 2024.
2. Ember. *Yearly Electricity Data* (2022 archive and 2026 vintage). London: Ember.
3. BP. *Statistical Review of World Energy* (2020 and 2021 editions). London: bp p.l.c.
4. Energy Institute. *Statistical Review of World Energy*. London: Energy Institute.
5. UN Statistics Division. *SDG Indicator 7.b.1 metadata*. New York: United Nations.
6. United Nations. *World Population Prospects*. New York: UN DESA, Population Division.
7. World Bank. *World Development Indicators* (API). Washington, DC: World Bank.
8. Our World in Data. *Population, electricity by source, electrification*. Oxford: Global Change Data Lab.
9. Hoesly, R. M., & Smith, S. J. (2018). A functional data analysis of the revision process of energy statistics. *Environmental Research Letters*.
10. OECD (2015). *Measuring Data Revision*. OECD Statistics Working Papers.
11. Companion paper A. *Measurement, provenance and revision behaviour in IRENA off-grid renewable electricity statistics: a reproducible audit*. Manuscript, repository A (OffGrid-SDG7).
12. Companion paper C. *From gross installations to conditional energy services: functioning capacity, forecasting and reliable capacity of off-grid renewables*. Manuscript, repository C (OffGrid-AI).
13. Umbrella audit. *Measurement and uncertainty in off-grid renewable energy statistics: a reproducible multi-version audit of official data*. Manuscript, `paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md`.

## Data and code availability

All code, provenance records, result tables and the claim register are released in repository B (RePipeline) of the public repository accompanying the audit programme. The claim register is `docs/CLAIM_REGISTER.md` and `tables/claim_register.csv`; the falsification and sensitivity scripts re-adjudicate every registered claim on each full run. Processed derivative data are released under CC-BY-4.0; upstream sources remain under their respective licences.
