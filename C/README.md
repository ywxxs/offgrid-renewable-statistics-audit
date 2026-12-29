# OffGrid-AI — from gross installations to conditional energy services

Functioning capacity, rolling-origin forecasting, reliable capacity and storage economics on top of the authoritative panel from repository A. Capacity values are consumed hash-verified and never re-cleaned; every scenario result is labelled with its identifiability status, and a published non-claims list marks what the data cannot support.

**Headline numbers**

- **6.5–9.8 GW** — functioning capacity in 2030 from the 14,046 MW gross forecast; retirement consumes 30–54% of the gross stock within seven years
- **4.623–14.658 GW** — the 2023 functioning-capacity conditional interval (pre-declared Weibull scenarios, flagged not externally identifiable; synthetic-truth coverage 95.3% at country level)
- **24.6%** — median ELCC-like capacity credit across eight countries and 80 scenarios (evening peak, 4 h); storage duration is a stronger sensitivity dimension than country

**Run**

```bash
cd C
python run_all.py            # or: make all; --verify-only checks declared artefacts
python -m pytest tests/ -q   # 106 tests + 18 status checks
```

**Repository guide**

| Path | What it is |
|---|---|
| [`PAPER.md`](PAPER.md) | The paper — *From gross installations to conditional energy services* |
| `docs/METHOD.md` | Methods: data contract, Weibull scenarios, forecasting discipline, ELCC-like simulation, storage MILP |
| `docs/RESULTS.md` · `docs/EVIDENCE_CHAIN.md` | Auto-generated results and the claim-to-table evidence chain |
| `docs/WORKLOG.md` | Tuning decisions, hard findings and mid-course corrections |
| `docs/conceptual-ladder.md` · `docs/meta_science_revision.md` · `docs/offgrid-penumbra.md` | Conceptual framing, revision meta-science and missingness analyses shared with package A |
| `figures/` + `figures/_CAPTIONS.json` | Analysis figures with machine-readable captions |
| `tables/` | Result tables — every number in the paper comes from here |
| `data/` | Upstream panel (hash-verified), VIIRS provenance, resource caches |

**Dependencies**

Upstream: OffGrid-SDG7 (A) — `src/02_clean.py` consumes `../A/data/processed/offgrid_renewable_capacity_panel.parquet` and fails on hash mismatch. The normative contract is [`../DATA_CONTRACT.md`](../DATA_CONTRACT.md). The umbrella audit is [`../paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md`](../paper/Manuscript_Off-Grid_Renewable_Energy_Statistics.md).
