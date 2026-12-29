# Off-Grid Renewable Energy Statistics: Measurement, Provenance and Uncertainty

**Executive summary for IRENA — December 2026 revision audit and reproducible pipeline**

*Full manuscript: `Manuscript_Off-Grid_Renewable_Energy_Statistics.md` (same folder).*

---

## 1. Purpose

This note summarises a reproducible audit of IRENA's off-grid renewable electricity statistics, built on the *Off-grid Renewable Energy Statistics 2024* extract and the 2021–2024 official PDFs. The audit asks three questions: what exactly the reported numbers measure, where the error comes from, and how uncertainty should enter decisions. It is offered as constructive methodological feedback from a user of IRENA data, not as a criticism of IRENA's published totals.

One acknowledgement belongs before any finding. IRENA is the only international organisation that publishes off-grid renewable energy statistics every year, and the PXWeb API makes those statistics open and machine-readable. This audit was possible precisely because IRENA publishes enough to be audited — an openness that is rare in official statistics and worth protecting.

## 2. Key findings

1. **The published 2023 world total reconciles to the official PDF.** Our authoritative leaf-node panel sums to **11,143.2 MW** for 2023 and matches the PDF Total rows by technology with a maximum absolute difference of **0.072 MW**. This is the strongest validation in the audit and should be read as confirmation of IRENA's published total, not a challenge to it.
2. **Revision is systematic, off-grid revision is heavier than on-grid, and revisions are not explained by income or statistical capacity.** Across 2,875 positive-start cells (2021→2024), off-grid revisions are significantly larger than on-grid revisions (Mann–Whitney one-sided p = 2.42×10⁻⁹⁸). A same-system control (n = 4,152) confirms the direction (p = 7.0×10⁻¹²⁶); the cross-product increment is not significant (p = 0.062). Neither GDP (p = 0.15) nor the World Bank Statistical Performance Indicators (p = 0.42) explain revision magnitude — revision practice follows reporting conventions, not statistical capacity. A forward early-warning model reaches test AUC 0.719 versus a history-only baseline of 0.649 — a real but modest increment.
3. **The official PXWeb API (2026 H2 snapshot) shows that the scope difference between IRENA's off-grid products is real but undocumented for users.** Under the official 2026 H2 generic-statistics API, the 2023 off-grid total is **14,744.9 MW** (all technology families) — 32.3% above the 2024 off-grid-extract figure (11,143.2 MW). Decomposition closes exactly: ~70% of the gap is classification scope (the generic Off-grid dimension includes non-off-grid-connected capacity in 30 mostly developed countries and China, e.g. FRA 373 MW, CHN 986 MW (wind 555 + solar PV 431), plus 50 MW of geothermal absent from the extract), ~30% is cell-level restatement (SYR +929 MW, IND +556 MW, and jumps such as ARG Bioenergy 6.4→90.5 MW that can only be restatements). A three-vintage revision chain (2021 mirror → 2024 extract → 2026 H2 API) for 2020 swings by ±1.9 GW as published (−1,857 / +2,017 MW) — but the three vintages have different scopes (wide / narrow / wide); restricted to identical country x technology-family cells the whole chain moves only **+2.4%** (8,489 → 8,656 → 8,693 MW). The values are stable under a common scope; what is missing is a published bridge that tells the user the scopes differ — which is precisely why the bridge-table recommendation matters.
4. **Revisions dominate forecast error.** Against the 2026 H2 official values for 2024, the 2024-vintage model's one-step-ahead forecast shows a median deviation of **+49.6%** and a conformal coverage of only **42.8%** (43.9% on a matched-scope subset where 13 of the 30 scope-expansion countries are excluded; the other 17 were never in the forecast panel). The failure is not model noise — it is that version-to-version restatement (revision and reclassification, inseparable at cell level) is larger than the model's historical error. Any decision based on a single vintage carries revision risk as the first-order uncertainty.
5. **One technology family dominates the world total.** "Other solid biofuels (electricity)" is **45.7%** of the 2023 world stock and **94%** of it sits in five countries (IDN, IND, MYS, BOL, PER). Headline totals, rankings, active-capacity bounds and the 2030 baseline forecast all move materially when this family is excluded (2030 forecast: 14,046 → 8,009 MW).
6. **Same-source agreement is not independent validation — and the indicators need different uncertainty strategies.** For the **total-renewable indicator (SDG 7.b.1)**, provenance-aware fusion of the 4,176 country-years yields a median 95% CI width of **25.4%**; the pseudo-independent alternative (14.6%) is mostly the √3 pseudo-replication cost. The **off-grid sub-indicator** has only one source; its 2,280 country-years use revision-propagated intervals (median width **31.1%**). The **beneficiary count** (155 million people reported in 2023 across 119 countries; 118 usable for the implied interval) is single-vintage with no revision history; its "capacity × people-per-MW" implied envelope agrees with only **75.6%** of reported values, and the implied median (263 million) runs ~41% above reported — capacity-to-beneficiaries conversion carries a ±40% definitional freedom.
7. **Gross reported stock is not functioning stock — including in 2030.** Under pre-declared Weibull grids and a ±25% revision envelope, the 2023 functioning-stock interval is **4.623–14.658 GW**. Extending the retirement scenarios over the forecast cohorts, the 2030 gross forecast of 14,046 MW corresponds to only **6.5–9.8 GW** of functioning capacity (46–70% of gross).
8. **Public finance does not follow off-grid deployment within countries.** Public investment flows (2022: USD 27.0 billion) are cross-validated by two independent channels (r = 0.989), but once country and year fixed effects are included they show no significant association with off-grid deployment. IRENA's public-finance data do not split off-grid from on-grid, so the off-grid share of finance is not identifiable in public data.

## 3. Five actionable recommendations

1. **Publish technology-leaf detail, revision history, source annotations and uncertainty intervals alongside headline totals.** The leaf-level panel and its reconciliation to the PDF Total rows (max diff 0.072 MW) show this is feasible without changing the headline — and a full-text scan of the four official off-grid statistics PDFs (2021–2024, 237 pages) found **zero hits** for "Source", "Notes", "Sources" and "References": no data-point-level provenance annotation exists in the published tables.
2. **Publish a bridge table whenever the Off-grid classification changes scope.** The 32.3% gap between the 2024 off-grid extract and the 2026 H2 generic API for the same year (2023) is mostly definitional; without a bridge, every cross-version comparison mixes scope drift into "revisions".
3. **Put the biofuels national estimates on the priority review list.** Because one family carries 45.7% of the world total and 94% of it sits in five countries, small methodology changes there move global statistics.
4. **State explicitly that multi-source agreement is same-provenance evidence.** UN SDG 7.b.1 metadata already notes that the indicator is fed by IRENA; a one-line provenance note in the statistics release would prevent pseudo-independent use.
5. **Label the headline as gross reported stock and publish retirement/active-stock scenarios separately.** Users otherwise treat reported stock as functioning capacity; by 2030 the gap is a factor of 1.4–2.2.

The five recommendations are ordered by implementation cost, from near-zero (a one-line scope statement and a same-provenance note) through low (a bridge table whenever scope changes) to the largest (data-point-level source annotations and published revision history).

## 4. Data provenance and a request

The official **PXWeb API (pxweb.irena.org)** is open and machine-readable and served as a third official channel: the 2026 H2 electricity-statistics table (224 countries/areas, 2000–2025, On/Off-grid split) and the public-investment table (162 countries/areas plus 10 aggregate/unallocable rows, 2000–2024) were retrieved from it, hash-pinned and cached. This openness is what makes independent verification of IRENA statistics possible, and it is worth protecting. The 2024 off-grid extract and the 2021–2024 official PDFs were downloaded directly from irena.org; automated access to irena.org returned HTTP 403 in our environment, so the 2021/2024 generic statistics were obtained from public GitHub mirrors with SHA-256 pinned (the 2021 file is no longer served at its original URL). We audited the mirror's 0-fill convention (93.7% of off-grid rows are exact zeros) and excluded it from revision statistics by construction.

**Request to IRENA:** (i) please share the official 2021 generic-statistics extract (or a stable archive URL) so the revision chain can be run entirely on official files; (ii) please confirm the intended scope of the Off-grid classification in the generic statistics versus the off-grid-specific statistics, and whether a bridge table for historical series is available.

## 5. Boundaries

* All associations are descriptive; no causal effects are identified.
* The public-finance analysis is ecological: flows are not split by grid connection, so the off-grid share of finance is not identifiable; the fixed-effects result is an association, not a causal effect of finance.
* The beneficiary-count interval is a "capacity × people-per-MW" envelope, not a confidence interval for reported counts; ELECACC has a single vintage and no revision history.
* VIIRS nighttime lights are an independent observational proxy with confounding and measurement error — not ground truth and not a validation of off-grid deployment. The country-level result (Spearman ρ = −0.003, n = 116) is confirmed at admin-1 resolution (within-country light Gini vs off-grid density: ρ = 0.076, p = 0.456, n = 99): the negative finding is not an aggregation artifact.
* Survey access comparisons cannot separate grid from off-grid electrification.
* Reliable-capacity credits are ELCC-like scenarios using modelled NASA POWER resource and synthetic load, not empirical national ELCC.
* Storage results are conditional on explicit cost assumptions; the system is cheaper than diesel across the scenario grid, but the conclusion reverses when delivered diesel falls below about 0.30 USD/kWh.
* The 2030 global sum is a conditional point forecast without an aggregate interval; the functioning-stock pathway to 2030 is a compound scenario (forecast × retirement) and its envelope is not a probability interval.
* The 2026 H2 PXWeb snapshot is an official API extract, but the generic-statistics Off-grid classification differs in scope from the off-grid-specific statistics; both views are reported and neither is treated as a revision of the other.
* Implied off-grid capacity factors (median 0.195; solar PV 0.164; cf>1 in only 1.3% of 2,755 country-family-year observations) are a reporting-consistency diagnostic, not a physical capacity credit.

## 6. Reproducibility

Three repositories, each with a single-command pipeline, pinned input hashes and a numerical acceptance suite:

* **A — OffGrid-SDG7**: measurement, provenance, revision meta-science (three-vintage chain, scope-drift decomposition), public flows, beneficiary uncertainty, publication-transparency audit, uncertainty propagation (54 tests).
* **B — RePipeline**: cross-source reconciliation of global renewable generation/capacity (55 tests; 78 declared artefacts).
* **C — OffGrid-AI**: active capacity (including the 2030 functioning pathway), reliable capacity, storage, forecasting, VIIRS country and subnational checks (106 tests; 18/18 numerical checks).

All inputs are hash-pinned; every headline number is bound to a result table and re-checked by `15_status.py`. The reproducibility package is submitted together with this note; public hosting (GitHub repository + Zenodo DOI) is part of the submission package.
