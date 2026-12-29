# Data

Three layers, in descending order of authority:

| Directory | What it is | Version-controlled? |
|---|---|---|
| `raw/` | Hash-pinned source inputs. `_SOURCES.json` records URL, date, SHA-256, byte size, publisher, distributor and licence for every input (VIIRS composites, World Bank API caches, NASA POWER caches, Natural Earth boundaries). The IRENA 2024 dedicated extract is re-downloadable from irena.org — its SHA-256 here proves integrity. | Only the register files, boundary geojson and small API caches; large binaries are excluded by `.gitignore` |
| `processed/` | The contract panels produced by `src/02_clean.py` — metadata-enriched materialisations of repository A's authoritative panel (capacity values copied hash-verified, never re-cleaned; each sidecar records `upstream_path` and `upstream_sha256`, and a hash mismatch fails the run) — plus the audit baselines (`audit_baseline_*.parquet`, the pre-contract panels archived for the audit comparisons in modules 22 and 23) | Yes |
| `metadata/` | `fields.json`, the field dictionary mapping IRENA's native taxonomy labels to the canonical analysis categories | Yes |

The single most important inputs are `processed/offgrid_renewable_capacity_panel.parquet` and `processed/offgrid_renewable_beneficiaries_panel.parquet` — hash-verified materialisations of repository A's authoritative panels under the data contract (`../DATA_CONTRACT.md`).
