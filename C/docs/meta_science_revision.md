# Meta-science report: how much do IRENA off-grid statistics revise?

*(OffGrid-AI; v1 §5.4 / innovation #2, v2 deep-dives 1.3 & 5.)*

## Question

International statistics are usually consumed as point estimates. This
report treats **the revision itself** as data: using four report vintages
(2021, 2022, 2023, 2024 IRENA *Off-grid Renewable Energy Statistics*), each
cell `(country, technology, year)` is aligned across publications and the
revision rate `R = |new - old| / old` is measured on adjacent vintage pairs.

## Data

The PDF tables of each vintage are parsed by an x-anchored table extractor
(`src/07_llm_extract.py`), yielding 7.3k-17.2k rows per vintage. The
revision dataset contains **18,410 cells** present in at least two
vintages. Only cells present in both vintages of a pair contribute to that
pair's revision rate; rates are winsorised at the 99th percentile (cells
jumping from a near-zero baseline otherwise produce unbounded ratios).

## Findings

1. **Revision is the norm, not the exception.** Between adjacent vintages,
   **32.5%** of matched cells change value, and **26.8%** change by more
   than 10%. For comparison, Hoesly & Smith (2018, *Environmental Data
   Science*) found that in UN energy input data ~70% of non-zero points
   were revised within one year — IRENA's off-grid series are *more*
   stable than that benchmark but still carry a revision-driven
   uncertainty of the order of ±20% at the cell level.
2. **The revision distribution is heavy-tailed.** A LogNormal fit to
   nonzero revision rates gives μ = −0.57, σ = 2.09 (log-rate space). The
   tail matters: a cell's "number" can move by a factor of several between
   vintages, which is why per-country σ (below) is a better quality index
   than the mean revision rate.
3. **Revisions are predictable.** An OLS regression of country revision σ
   on log GDP per capita and log population (HAC-robust errors) finds:

   * σ vs log GDP: slope **−0.062**, p = **0.026**, R² = 0.19, n = 120.
   * A Mann-Whitney test of big-revision counts between above/below-median
     GDP groups: p < 0.001.

   Wealthier statistical systems produce *more stable* off-grid series.
   The message for data users: the uncertainty of an off-grid number is
   itself a function of who reported it, and it is measurable.
4. **The most-revised countries** (`revision_sigma_by_country.csv`):
   Sudan (σ = 2.42), Sri Lanka (1.84), Venezuela (1.75), Maldives (1.56),
   Palestine (1.40), Syria (1.35), Ethiopia (1.28), Nigeria (1.27). These
   are the countries whose off-grid statistics should be quoted with the
   widest intervals — conflict, currency and capacity stress all show up
   in the revision record.
5. **Where revisions landed structurally.** 798 technology series show a
   measurable late-vintage shift statistic (mean +0.31 in log space after
   the 2023→2024 restatement). 22 solar series were discontinued entirely
   between 2021 and 2024 — the fingerprint of the off-grid methodological
   boundary moving (mini-grid reclassification, SHS definition changes).

## What this changes downstream

* Off-grid renewable capacity per-capita scenario intervals use an explicitly
  uncalibrated capacity-sigma scenario linked to the descriptive DQI. The DQI
  is not a reliability probability; the intervals are sensitivity scenarios,
  not calibrated confidence intervals (METHOD.md §3).
* The PDF extractor's own accuracy is measured against the Excel extract
  (the 'manual entry' reference): precision 0.80-0.85 on in-scope capacity
  cells, rising to an exact-match rate of 24% for the 2024 vintage
  (`llm_extractor_evaluation.csv`). The extraction pipeline therefore
  separates *its own* error from the statistical revisions it measures.

## Links

This analysis feeds: `fig05_revision_sigma`, `fig06_revision_vs_gdp`,
`tables/revision_*`, and the DQI volatility dimension.
