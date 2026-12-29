# Reconciliation, provenance and validation report

Corresponding code: `src/03_validate.py`, `src/04_reconcile.py`, `src/15_lineage_claims.py`, `src/17_fusion_lineage.py`.

## 1. Reconciliation objects

| Source | Construct | Note |
|---|---|---|
| s1 IRENA 2024 detail | leaf-node renewable capacity / population | primary measurement |
| s2 IRENA 2024 published values | the file's own 7.b.1 column | same-institution published column |
| s3 UN SDG 7.b.1 | fed by IRENA | same progeny as s1 |
| s4 IRENA 2021 | historical vintage | revision-history dimension |

## 2. Current validation results

- L2 component-versus-published residual > 2%: 1,571 country–years;
- published zero but detail positive: 16 country–years;
- IRENA vs OWID same-source version drift > 5%: 608 pairs;
- L4 physically impossible: 1,939 cells (generic 1,652 + authoritative off-grid panel 287);
- generation without capacity: 3,711 cells (generic 3,488 + authoritative off-grid panel 223);
- off-grid share > 50%: 342 country–years (authoritative off-grid capacity + generic on-grid total renewable capacity);
- annual change > 50%: 1,370 authoritative-panel technology leaf-node cells;
- Benford testable in 114 countries, 102 deviate significantly; auxiliary forensics only.
- 9,586 flags in total; `validation_scope` separates generic generation / total-renewable / SDG scopes from the authoritative off-grid capacity scope.

## 3. Provenance audit

Current correlation matrix:

| Correlation | s1 detail | s2 published | s3 UN |
|---|---:|---:|---:|
| s1 | 1.0000 | 0.9935 | 0.9999 |
| s2 | 0.9935 | 1.0000 | 0.9934 |
| s3 | 0.9999 | 0.9934 | 1.0000 |

Metadata show that UN 7.b.1 is fed by IRENA, so the three sources form one provenance cluster. Correlation can only corroborate; it cannot prove independence alone.

## 4. Fusion rules and results

- the three same-progeny sources merge into one effective observation;
- the point estimate uses a log median, preventing near-zero published values from pulling results toward zero;
- the within-cluster scale uses a robust MAD;
- the uncertainty lower bound is estimated from revision history, currently a log-sigma floor of about 0.065;
- 4,176 country–years complete fusion;
- the provenance-corrected median CI relative width is ~25.4%;
- naive pseudo-independent three-source fusion gives ~14.6%, retained only as a null control.

## 5. Residual interpretation

The largest residuals usually come from near-zero published columns, out-of-scope countries or lagged denominators. All residuals are kept in the `log_discrepancy` field of `reconciliation_fusion.csv` and are not hidden inside point estimates.

## 6. Boundary of conclusions

1. multi-source agreement is not independent validation;
2. same-progeny fusion must not double-count evidence;
3. near-zero published values are scope/definition signals, not truths;
4. residual attribution is a hypothetical classification and needs further validation with member-state series or official methodology statements;
5. the current fusion CI still relies on the revision-history floor and common-error assumptions; it is not a fully calibrated posterior interval.
