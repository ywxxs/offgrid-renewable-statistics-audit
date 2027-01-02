# Off-Grid Renewable Energy Statistics: Measurement, Provenance and Uncertainty

[![CI](https://github.com/ywxxs/offgrid-renewable-statistics-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/ywxxs/offgrid-renewable-statistics-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A reproducible audit of IRENA's off-grid renewable electricity statistics (2000–2023), released as one executive summary, four self-contained English manuscripts, three analysis packages and fifteen publication figures.

**The one-sentence version:** official off-grid statistics publish single reported values; this project restores them to measurement results that carry scope, provenance, revision and uncertainty — and shows that the uncertainty is dominated by version revision, not model noise.

![Audit pipeline overview](paper/figures/fig00_pipeline.png)
*The audit pipeline: six data channels → one cleaning layer → the authoritative leaf panel (11,143.2 MW for 2023, reconciling to the official PDFs with a maximum difference of 0.072 MW) → three analysis packages. Dashed green denotes verification, not data flow.*

---

## The four manuscripts

| # | Manuscript | What it covers |
|---|---|---|
| 0 | [Executive summary for policymakers](paper/IRENA_Executive_Summary.md) | The two-page first entry: findings, what IRENA should publish, what decision-makers should carry |
| 1 | [Umbrella audit](paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md) | The integrated chain: scope → provenance → revisions → uncertainty → decisions |
| 2 | [Paper A — measurement layer](A/PAPER.md) | Authoritative panel, five-layer validation, revision meta-science, provenance fusion, scope drift, public finance, beneficiaries |
| 3 | [Paper B — global reconstruction](B/PAPER.md) | Provenance-constrained reconstruction of global generation and capacity, 1940–2025, with a falsifiable claim register |
| 4 | [Paper C — decisions](C/PAPER.md) | Functioning capacity, forecasting, the 2030 pathway, reliable capacity, storage economics |

Each manuscript is independently readable and cross-cites the other three.

## Headline results

1. **The 2023 world total reconciles to the official PDF**: 11,143.2 MW, maximum class-by-class difference 0.072 MW.
2. **Off-grid revision is heavier than on-grid** (p = 2.42×10⁻⁹⁸) and is explained neither by income (p = 0.15) nor by statistical capacity (p = 0.42).
3. **The scope gap between IRENA's products is real but undocumented**: the official 2026 API gives 14,744.9 MW for 2023 (+32.3%); ~70% of the gap is classification scope expansion. On identical country × technology cells the three-vintage chain moves only 2.4% — the difference is scope, and no published bridge table tells the user.
4. **Revisions dominate forecast error**: the 2026 official values deviate from 2024-vintage forecasts by a median +49.6%; conformal coverage 42.8%.
5. **One technology category dominates**: solid biofuels is 45.7% of the 2023 stock (94% in five countries); excluding it moves the 2030 forecast by −43%.
6. **Same-source agreement is not independent validation**: provenance-aware fusion widens the median 95% CI from 14.6% to 25.4%; capacity-to-beneficiaries conversion carries ±40% definitional freedom.
7. **Gross stock is not functioning stock**: 2023 functioning capacity is 4.623–14.658 GW; the 2030 gross forecast of 14,046 MW corresponds to 6.5–9.8 GW functioning.
8. **Public finance does not follow off-grid deployment within countries** (fixed effects insignificant), and the off-grid share of finance is not identifiable in public data.

## Repository layout

| Path | Contents |
|------|----------|
| `paper/` | Umbrella manuscript, executive summary, 15 publication figures (PNG; 12 also as PDF), figure script |
| `A/` | **OffGrid-SDG7** — measurement base: panel, validation, DQI, revision meta-science, provenance fusion, ranking uncertainty, PXWeb reconciliation, public flows, beneficiaries (54 tests) |
| `B/` | **RePipeline** — global renewable generation/capacity reconstruction with the claim register (55 tests) |
| `C/` | **OffGrid-AI** — functioning capacity, forecasting, reliable capacity, storage, technology sensitivity, VIIRS checks (106 tests + 18 status checks) |
| `DATA_CONTRACT.md` | The normative data contract binding the three packages |

Dependency chain: `RePipeline → OffGrid-SDG7 → OffGrid-AI`. A produces the single authoritative off-grid capacity panel; C consumes it hash-verified and never re-cleans capacity values.

## Reproducing

```bash
(cd A && python run_all.py && python -m pytest tests/ -q)   # 54 tests
(cd B && python -m pytest tests/ -q)                        # 55 tests, standalone
(cd C && python run_all.py && python -m pytest tests/ -q)   # 106 tests
python paper/make_paper_figures.py                          # 14 figures (fig00 pipeline overview is pre-built)
```

First runs download the PXWeb 2026 H2 snapshot (~6 MB), World Bank SPI and VIIRS composites (~1.5 GB, not version-controlled); all hashes are recorded in `A/data/raw/_SOURCES.json` and `C/data/raw/viirs_sources.json`. `A/data/external/owid-datasets.tar.gz` ships with the repository as a fixed, SHA-verified archive. B runs standalone (`python -m pytest tests/ -q`, 55 tests).

## Data provenance and licences

- IRENA raw data remain the property of IRENA and are used under its publication licence. The dedicated 2024 extract, the official PDFs and the PXWeb API snapshot came from official channels; the 2021/2024 generic statistics come from public GitHub mirrors with SHA-256 pinning.
- Code is released under the MIT License (root `LICENSE`; per-repository `LICENSE` files). Processed derivative data are CC-BY-4.0. World Bank, UN and Our World in Data data are used under their respective public licences.
- All associations reported are descriptive; no causal effects are identified. Scenario results (functioning capacity, reliable capacity, storage) are conditional, not measurements.
