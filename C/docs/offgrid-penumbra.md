# The off-grid penumbra: missingness and partial identification

*(OffGrid-AI methodology file; aligned with `../../DATA_CONTRACT.md`.)*

## Hypothesis

Off-grid statistics depend on national questionnaires whose reporting capacity varies. If missingness were random, empty cells would not systematically coincide with countries where off-grid energy matters most. The penumbra hypothesis is therefore that missingness is selective and that the unobserved cells contain part of the population in greatest need.

## What the authoritative panel shows

The A/C authority contains **17,471 electricity-only renewable leaf rows** for **147 countries**, 2000–2023. Country-year totals are complete once a country reports, but technology-level absence is largely structural: a country may never report a given technology. Structural absence must not be treated as a random missing value to be imputed.

Negative and missing capacity values are removed from the authority and retained in audit outputs. The former negative Kiribati 2009 cell is therefore not part of the authoritative total. Reporting discontinuations and physical inconsistencies are audit events, not automatic proof of source error.

Sources: `data/processed/offgrid_renewable_capacity_panel.parquet`, `tables/data_quality_flags_raw.csv`, `tables/reporting_discontinuation_events.csv`, `tables/physical_impossible_flags.csv`.

## Association with reporting capacity

The descriptive DQI prioritises audit; it is not a reliability probability. Revision volatility and baseline GDP per capita show a descriptive association, but the cross-section does not identify a causal effect of statistical capacity. Reverse causality, country size, technology mix and institutional factors remain possible explanations.

## Boundaries that blur measurement

1. **Mini-grid reclassification.** A mini-grid that interconnects can move from the off-grid to the grid statistical boundary, creating a discontinuity rather than a deployment trend.
2. **One-shot systems.** Solar lights and SHS may be recorded as capacity even when the underlying product is short-lived; reported stock is not verified operating stock.
3. **Industry data lead official questionnaires.** Industry sales and national questionnaires have different timing and coverage.
4. **Same-system capture lists.** The 2021 and 2024 IRENA lists overlap but are not independent capture samples. Their overlap cannot identify a true missing population without dependence assumptions.

## What the pipeline does

- Keeps missingness visible and publishes descriptive DQI by country.
- Does not silently impute structural technology absence.
- Validates retrospective imputation only on masked observed values.
- Reports every aggregate with its contributing-row count.
- Reports MSE results as dependence-aware scenarios or partial-identification bounds, never as an identified lower bound. The bounds are conditional on capture-probability and binary-dependence assumptions and are not externally calibrated.
