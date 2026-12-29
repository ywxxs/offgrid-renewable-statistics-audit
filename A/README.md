# OffGrid-SDG7 — measurement layer of the off-grid statistics audit

Builds the single authoritative off-grid renewable capacity panel (147 countries, 2000–2023) and audits its scope, provenance and revision behaviour. This is where reported values become measurement results: one panel, five validation layers, one provenance judgement, one revision history.

**Headline numbers**

- **11,143.2 MW** — the corrected 2023 world total, reconciling to the official PDF totals with a maximum difference of **0.072 MW**
- **p = 2.42×10⁻⁹⁸** — off-grid revisions are significantly heavier than on-grid; same-system control confirms (p = 7.0×10⁻¹²⁶), and neither income (p = 0.15) nor statistical capacity (p = 0.42) explains them
- **+32.3%** — the official 2026 API gives 14,744.9 MW for the same 2023 total; ~70% of the gap is classification scope expansion, and on identical cells the three-vintage chain moves only 2.4%

**Run**

```bash
cd A
python run_all.py            # or: make all
python -m pytest tests/ -q   # 54 tests
```

**Repository guide**

| Path | What it is |
|---|---|
| [`PAPER.md`](PAPER.md) | The paper — *Measurement, provenance and revision behaviour in IRENA off-grid renewable electricity statistics* |
| `docs/METHOD.md` | Methods: panel rules, validation layers, fusion, revision analysis, uncertainty |
| `docs/*.md` | Revision meta-science, reconciliation report, penumbra analysis, conceptual ladder, worklog |
| `figures/` + `figures/CAPTIONS.md` | 27 analysis figures with captions |
| `tables/` | Result tables — every number in the paper comes from here |
| `data/` | Hash-pinned inputs (`_SOURCES.json`), the authoritative panel and country–year master table |

**Dependencies**

Upstream: RePipeline (B) supplies the population-σ sensitivity via `13_b_integration.py`. Downstream: OffGrid-AI (C) consumes `data/processed/offgrid_renewable_capacity_panel.parquet` hash-verified. The normative contract for all three packages is [`../DATA_CONTRACT.md`](../DATA_CONTRACT.md). The umbrella audit is [`../paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md`](../paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md).
