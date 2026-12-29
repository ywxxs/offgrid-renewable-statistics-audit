# Off-grid statistics missingness and the "penumbra" analysis

Corresponding code: `src/09_rupture_penumbra.py`; results: `tables/penumbra_*.csv`, `tables/rupture_detection.csv`.

## 1. Research question

The original hypothesis was: off-grid data depend on country questionnaires, poorer countries may have more missing data, and missingness therefore systematically undercounts the populations most in need of attention.

The hypothesis is falsifiable. This project does not treat the missingness map as a conclusion; it tests whether missingness is systematically associated with income, region and reporting onset.

## 2. Current scope

- capacity from the IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract;
- renewable electricity leaf nodes only;
- missingness distinguished from true zeros;
- analysis window 2010–2022;
- covariates include log GDP per capita, region and reporting start year.

## 3. Current results

| Test | Result | Interpretation |
|---|---|---|
| H4: missingness ~ log GDP | β = +0.0584, p = 2.16e-07, n = 134 | higher-income countries have more missingness, opposite to the original hypothesis |
| H5: Africa has more missingness after controlling for income | β = +0.0564, p = 0.0833 | not supported |
| H5b: Africa vs non-Africa | median difference = 0, p = 0.831 | not supported |
| Reporting start year: high-income vs low-income groups | median 2013 vs 2000 | difference significant |

The results are consistent with the "delayed reporting onset in high-income countries" explanation but cannot by themselves prove the causal mechanism. Missingness can also come from statistical scope, project definitions and version coverage changes.

## 4. Relation to the revision history

The revision-history analysis finds off-grid capacity revision magnitude significantly higher than on-grid (Mann–Whitney p = 2.42e-98). Two dimensions must therefore be distinguished:

1. **coverage dimension**: some countries do not report early years;
2. **stability dimension**: already-reported series can still be heavily revised.

Both are sources of measurement error, but one dimension cannot substitute for the other.

## 5. Policy implications

- early missing years should be explicitly flagged as "unreported" and never imputed as zero;
- heavily revised countries should receive intervals and version notes;
- international comparisons should report both the covered country set and a fixed country set;
- missingness mechanisms should be interpreted together with real deployment fluctuations, classification changes and statistical scope changes.

## 6. Limitations

1. Reporting continuity is not a direct measure of questionnaire timeliness;
2. the missing-versus-true-zero boundary depends on IRENA reporting rules;
3. income is only a proxy for statistical capacity;
4. current results cannot prove that high-income countries "deliberately under-report";
5. breakpoint detection finds structural changes in time series and cannot automatically be attributed to method changes.
