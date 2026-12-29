# RePipeline — global renewable generation and capacity reconstruction

A provenance-constrained reconstruction of global renewable electricity generation (1940–2025) and reporting-country capacity, formalised as a falsifiable claim register: every claim carries hard-numbered evidence, an explicit falsifier, the test that adjudicates it, and a status — survives, bounded, robust, unresolved or not supported.

**Headline numbers**

- **0.72%** — maximum residual between the published World generation total and the sum of nine components; but 127 regional entity-years (1985–2003) carry residuals above 0.1%, mechanism unresolved
- **7 of 10** — top-five per-capita capacity pairs distinguishable at the Bonferroni 5% level in the central scenario; the significant set changes across scenarios (9/7/3), so partial separation is robust while any specific pattern is not
- **NOT_SUPPORTED** — the PCA diagnostic (first component 43.3%, cross-source loading 0.965) refutes the original equal-weight data quality index; the project publishes the negative result about its own design

**Run**

```bash
cd B
python run_all.py            # or: make all
python -m pytest tests/ -q   # 55 tests
```

**Repository guide**

| Path | What it is |
|---|---|
| [`PAPER.md`](PAPER.md) | The paper — *A provenance-constrained reconstruction of global renewable electricity generation and capacity, 1940–2025* |
| `docs/METHOD.md` | Methods: constraint graph, provenance clustering, population fusion, ranking inference |
| `docs/CLAIM_REGISTER.md` | The ten registered claims with evidence, falsifiers and statuses |
| `figures/` + `figures/_captions.json` | Analysis figures with machine-readable captions |
| `tables/` | Result tables, including the claim register |
| `data/` | Provenance-pinned sources and the multi-vintage OWID archive |

**Dependencies**

Standalone: B maintains the global generation/capacity base and feeds repository A (population-σ sensitivity, Ember out-of-lineage check) via A's `13_b_integration.py`. The normative contract is [`../DATA_CONTRACT.md`](../DATA_CONTRACT.md).
