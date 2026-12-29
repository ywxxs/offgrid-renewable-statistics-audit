# Meta-science analysis: multi-source revision history and source/vintage differences (IRENA / Ember / BP, four channels)

> Meta-science research report (v1 §2.3/§5.4/§11.1.2 + v2 deep-dive 5).
> Corresponding code: `src/revision.py`, `src/07_revision_meta.py`, `src/14_multivintage.py`;
> results: `tables/revision_*.csv`, `tables/multivintage_*.csv`, `figures/fig21`.

## 1. Research question

International agencies publish new statistics every year, and **historical data get revised**. Studying "the revision itself" as data is meta-science: it quantifies the true uncertainty behind "precise numbers". v1 flagged this direction as the most likely headline (innovation #2); this report extends it from the single IRENA channel to **four source/vintage channels**, without assuming independence between channels.

## 2. Method

**Alignment**: 2024 off-grid capacity is aggregated from the authoritative panel by `(iso3, year, tech_family)`; the 2021 generic mirror is aligned on the same keys, off-grid subset only, intersection years only (2000–2020). The two scopes are written to `capacity_scope_2024` and `capacity_scope_2021`.
**Robust revision rate**: `R = (v2024 − v2021)/v2021` (positive starts) + `|Δ|/max(|old|,|new|)` (sign-free).
**Distribution modelling**: |R| ~ LogNormal(μ, σ) (descriptive fit; σ is not a reliability probability).
**Hypothesis tests**: OLS (H1), Mann–Whitney U (H2), one-way ANOVA (H3).

## 3. Results

- 28,581 off-grid cell pairs aligned: **revised 2,875, new_reporting 1,107, disappeared 528**, absent_both 24,071.
- Global |revision rate| LogNormal fit: **μ = −2.544, σ = 2.979** (median |R| ≈ 7.9%).

### Hypothesis tests

| Hypothesis | Method | Result | Verdict |
|---|---|---|---|
| H1 higher GDP per capita → smaller revisions | OLS (n = 102) | β = −0.0315, p = 0.155 | **not supported** (honest negative result: country size/income does not predict revision) |
| H2 off-grid revision heavier than on-grid | Mann–Whitney U one-sided (n = 16,013) | median difference +4.25pp, **p = 2.42e-98** | **supported** |
| H3 revision magnitude differs across regions | ANOVA (n = 108) | F = 2.98, **p = 0.0350** | **supported** |

### Most heavily revised countries (mean |Δ|/max)

GTM Guatemala 93.6%, PAN Panama 77.7%, SEN Senegal 77.6%, GNQ Equatorial Guinea 75.4%, MLI Mali 74.9%, BFA Burkina Faso 74.7%, NAM Namibia 73.5%, UGA Uganda 71.1%, CMR Cameroon 71.0%, TGO Togo 69.6%.

**Countries with the largest σ (revision volatility)**: HND 162.8, ARG 52.5, SAU 6.83, ZMB 6.65, SYC 6.36 — these estimates must be read together with sample sizes and the hierarchical uncertainty model; they are not fixed error magnitudes.

## 4. Comparison with the literature benchmark

Hoesly & Smith (2018) tracked UN energy statistics and found that about 70% of non-zero data points are revised within one year. In this study, the IRENA off-grid subset has a three-year-span touch rate of 13.9% (a different construct: non-annual, non-exhaustive) — in magnitude, the revision density of IRENA off-grid data is far below the historical level of UN energy balances, but the **off-grid > on-grid relative difference** (H2) is consistent with the expectation that a new agency's data "lack mature balance constraints".

## 5. Downstream uses of the revision history

1. One descriptive dimension of the DQI (country revision magnitude; the DQI is not a reliability probability).
2. One source of the revision-history lower bound of fusion uncertainty.
3. The revision-rate heatmap (fig06) and distribution plot (fig18).

## 6. Four-channel extension (src/14_multivintage.py) — source/vintage differences

The revision history expands from the single IRENA channel to four channels (all from multi-version data genuinely available in this environment; the UN WPP official download page is SPA-unparseable in this environment and the World Bank electricity-price indicator is archived, so neither is included — see METHOD.md limitations):

| Channel | Alignment | n (non-zero cells) | Median R | Share revised > 5% | LogN (μ, σ) |
|---|---|---|---|---|---|
| IRENA 2021→2024 (off-grid) | (iso3, year, tech) capacity; 2024 authoritative panel | 2,875 | 4.4% | **48.8%** | (−2.56, 3.01) |
| Ember 2022 archive→refresh | (entity, year, tech) generation TWh | 11,790 | 0.0% | 21.0% | (−3.89, 3.19) |
| Ember 2022→2026 vintage | same, against the current RePipeline series | 10,875 | 0.0% | 17.7% | (−4.13, 3.86) |
| BP 2020→2021 | (entity, year, tech) primary energy TWh | 7,239 | 0.0% | **7.1%** | (−9.20, 3.86) |

**Descriptive result C4**: the revision density of the IRENA off-grid channel (>5% in 48.8% of cells) is higher than Ember (21.0%) and BP (7.1%). But the four channels differ in year windows, technology sets, units, missingness rules and source provenance, so this can only be called a "source/vintage revision-rate difference" and must not be interpreted directly as institutional culture or default uncertainty.

## 7. Limitations (updated)

- The IRENA channel has only 2 versions (ideally 4–5; no 2018/2022/2025 mirrors were found on GitHub, and irena.org returns 403), so the revision path (one-off large revision versus annual fine-tuning) is not resolvable; the other channels provide descriptive comparisons only and cannot fully compensate;
- the 2021 mirror is a Korean-processed edition, and technology-classification alignment carries residual noise (mitigated by coarse tech_family alignment);
- the negative H1 result may reflect GDP being a poor proxy (national statistical capacity is not determined by income alone); a direct test with an IRENA questionnaire-return-rate indicator is recommended.

## 8. References

- Hoesly, R. & Smith, S. (2018). *Digging into uncertainty in energy consumption data*. PNNL.
- OECD (2015). *Measuring Data Revision*. OECD Statistics Working Papers.
- World Bank (2020). *Statistical Quality Framework*.
