# Data

Three layers, in descending order of authority:

| Directory | What it is | Version-controlled? |
|---|---|---|
| `raw/` | Hash-pinned source inputs. `_SOURCES.json` records URL, date, SHA-256, byte size, publisher, distributor and licence for every input (VIIRS composites, World Bank API caches, NASA POWER caches, Natural Earth boundaries). The IRENA 2024 dedicated extract is re-downloadable from irena.org — its SHA-256 here proves integrity. | Only the register files, boundary geojson and small API caches; large binaries are excluded by `.gitignore` |
| `processed/` | The contract panels produced by `src/02_clean.py` and the audit baselines (`audit_baseline_*.parquet` — the pre-contract panels archived for the audit comparisons in modules 22 and 23), each with a same-named JSON sidecar | Yes |
| `upstream/` | Local materialised views of repository A's authoritative panel, joined with descriptive metadata under the data contract (`../DATA_CONTRACT.md`); `upstream_sha256` is verified on every run | Yes |

The single most important input is `upstream/offgrid_renewable_capacity_panel.parquet` — a hash-verified copy of repository A's authoritative panel.
