# Data

Three layers, in descending order of authority:

| Directory | What it is | Version-controlled? |
|---|---|---|
| `raw/` | Hash-pinned source downloads. `_SOURCES.json` records URL, date, SHA-256, byte size, publisher, distributor and licence for every input. The IRENA 2024 dedicated extract and the 2021/2024 mirrors are re-downloadable from their official channels — the hashes here prove integrity. | Only the small register files and fixed geojson assets; the large binaries are excluded by `.gitignore` |
| `processed/` | The authoritative panel and country–year master table produced by `src/`, each with a same-named JSON sidecar recording its producer script, inputs, hashes and parameters | Yes — these are the products every downstream number depends on |
| `external/` | Fixed, SHA-verified third-party archives (the OWID multi-version dataset bundle) | Yes |

The single most important file is `processed/offgrid_renewable_capacity_panel.parquet` — the authoritative panel consumed by repository C under the data contract (`../DATA_CONTRACT.md`).
