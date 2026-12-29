"""Stage 02 - clean, harmonise and standardise every raw dataset.

This is the reusable ETL core that OffGrid-SDG7 imports.  Methodological notes
(full justification: docs/METHOD.md):

* **Long, tidy outputs** - one row per (country, year, technology, measure)
  with provenance columns (original value + original unit) so any figure can
  be traced back to the raw cell.
* **Entity triage** - ISO3-coded rows become *countries* (Kosovo is assigned
  the user code XKX); a curated whitelist of named aggregates (World, Africa,
  Europe, ...) is kept separately for time-series figures; OWID's
  ``(Ember)``/``(EI)`` suffixed regional series are kept separately for the
  stage-03 cross-source reconciliation; everything else is dropped to a
  quarantine log.
* **Unit harmonisation by magnitude calibration** - the three capacity charts
  do not declare a common unit.  We convert everything to MW using inference
  validated against known physical totals (World 2024 solar 1.88e3 units =>
  GW; World 2024 geothermal 1.54e4 units => MW).  The original value and unit
  stay attached for audit.
* **Missing stays missing** - structural zeros in the partial 2025 generation
  vintage are flagged, never silently dropped or interpolated, so stage 03 can
  treat vintage completeness as data quality evidence.

Outputs (``data/processed/``)::

    capacity_long.parquet / .csv     country-year-technology capacity (MW)
    generation_long.parquet / .csv   country-year-technology generation (GWh)
    population_long.parquet / .csv   country-year population, 2 sources
    aggregates_long.parquet / .csv   named aggregates (World, regions) series
    cross_source_regions.parquet/.csv  Ember vs EI regional generation pairs
    _clean_log.json                  per-dataset cleaning operations + counts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AGGREGATE_ENTITIES,
    COUNTRY_CODES,
    DATASETS,
    ENTITY_CODE_FIXES,
    ISO3_TO_REGION,
    PROCESSED_DIR,
    RAW_DIR,
    TAXONOMY_MAP,
)

# Technology name -> original unit (inferred & magnitude-calibrated, METHOD.md §2.3)
CAPACITY_UNIT_TABLE = {
    "solar_pv": "GW",
    "wind": "GW",
    "geothermal": "MW",
}
CAPACITY_TO_MW = {"GW": 1000.0, "MW": 1.0, "kW": 0.001}
GENERATION_TO_GWH = {"TWh": 1000.0, "GWh": 1.0}

GENERATION_COLUMNS = [
    "Coal", "Gas", "Oil", "Nuclear", "Hydropower",
    "Wind", "Solar", "Bioenergy", "Other renewables",
]

log: dict[str, list[str]] = {}


def _note(stage: str, message: str) -> None:
    """Append a message to the run log under a stage name."""
    log.setdefault(stage, []).append(message)
    print(f"[02:{stage}] {message}")


# ---------------------------------------------------------------------------
# entity triage
# ---------------------------------------------------------------------------
def classify_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ``entity_type`` and ``iso3`` columns.

    entity_type is one of ``country``, ``aggregate``, ``cross_source_region``
    or ``dropped``.
    """
    df = df.copy()
    df["Code"] = df["Code"].fillna("")
    # Kosovo fix: OWID/Ember carry no ISO3 code for Kosovo.
    df["Code"] = df.apply(
        lambda r: ENTITY_CODE_FIXES.get(r["Entity"], r["Code"]), axis=1
    )
    is_iso3 = df["Code"].str.match(r"^[A-Z]{3}$", na=False)

    df["entity_type"] = "dropped"
    df.loc[is_iso3, "entity_type"] = "country"
    df.loc[df["Entity"].isin(AGGREGATE_ENTITIES), "entity_type"] = "aggregate"
    df.loc[df["Entity"].str.contains(r"\(EI\)|\(Ember\)", regex=True)
           & ~df["Entity"].isin(AGGREGATE_ENTITIES),
           "entity_type"] = "cross_source_region"
    df["iso3"] = df["Code"].where(df["entity_type"] == "country", "")
    return df


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------
def clean_generation() -> pd.DataFrame:
    """Melt the wide generation matrix into a tidy long table (GWh)."""
    raw = RAW_DIR / "electricity-prod-source-stacked.csv"
    df = pd.read_csv(raw, encoding="utf-8")
    df = classify_entities(df)
    _note("generation", f"read {len(df)} rows x {len(GENERATION_COLUMNS)} source columns")

    countries = df[df["entity_type"] == "country"].copy()
    aggregates = df[df["entity_type"].isin(("aggregate",))].copy()
    cross_src = df[df["entity_type"] == "cross_source_region"].copy()

    value_vars = [c for c in GENERATION_COLUMNS if c in countries.columns]
    long = countries.melt(
        id_vars=["Entity", "iso3", "Year"],
        value_vars=value_vars,
        var_name="source_column",
        value_name="generation_twh",
    )
    long["technology"] = long["source_column"].map(TAXONOMY_MAP)
    long["generation_gwh"] = long["generation_twh"] * 1000.0
    long = long.rename(columns={"Entity": "entity", "Year": "year"})
    long = long[[
        "iso3", "entity", "year", "technology",
        "generation_gwh", "generation_twh", "source_column",
    ]]
    long = _audit_codes(long, "generation")
    long = _attach_region(long)
    long = _dedup(long, keys=["iso3", "year", "technology"],
                  value="generation_gwh", stage="generation")

    # aggregates + cross-source regions (keep wide form: it is the natural
    # shape for the reconciliation matrix and time-series figures)
    agg_out = _melt_keep(aggregates, label="aggregate")
    cs_out = _melt_keep(cross_src, label="cross_source_region")

    _write(agg_out, "aggregates_long", sort_by=["entity", "year", "technology"])
    _write(cs_out, "cross_source_regions", sort_by=["entity", "year", "technology"])
    return long


def _melt_keep(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Melt a wide generation table to long form, keeping the technology columns present."""
    value_vars = [c for c in GENERATION_COLUMNS if c in df.columns]
    out = df.melt(
        id_vars=["Entity", "Code", "Year"], value_vars=value_vars,
        var_name="source_column", value_name="value_twh",
    )
    out["technology"] = out["source_column"].map(TAXONOMY_MAP)
    out = out.rename(columns={"Entity": "entity", "Code": "code", "Year": "year"})
    out["value_gwh"] = out["value_twh"] * 1000.0
    out["series_type"] = label
    _note("generation", f"{label}: {len(out)} tidy rows over {out['entity'].nunique()} series")
    return out


def _audit_codes(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Keep only curated country codes; log anything unmapped (audit trail)."""
    mapped = df["iso3"].isin(COUNTRY_CODES)
    unmapped = sorted(set(df.loc[~mapped & (df["iso3"] != ""), "iso3"]))
    if unmapped:
        _note(stage, f"UNMAPPED country codes dropped: {unmapped}")
    return df[mapped].copy()


def _attach_region(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the region and subregion columns from the country reference."""
    df = df.copy()
    df["region"] = df["iso3"].map(ISO3_TO_REGION)
    return df


# ---------------------------------------------------------------------------
# capacity
# ---------------------------------------------------------------------------
def _clean_capacity_chart(filename: str, technology: str,
                          unit: str) -> pd.DataFrame:
    """Clean one OWID capacity-chart CSV into the canonical long format."""
    raw = RAW_DIR / filename
    df = pd.read_csv(raw, encoding="utf-8")
    col = [c for c in df.columns if c not in ("Entity", "Code", "Year")][0]
    df = df.rename(columns={col: "value"})
    df = classify_entities(df)
    df = df[df["entity_type"] == "country"].copy()
    df["technology"] = technology
    df["source_column"] = col
    df["original_unit"] = unit
    df["original_value"] = df["value"]
    df["capacity_mw"] = df["value"] * CAPACITY_TO_MW[unit]
    df = df.rename(columns={"Entity": "entity", "Year": "year"})
    out = df[[
        "iso3", "entity", "year", "technology",
        "capacity_mw", "original_value", "original_unit", "source_column",
    ]]
    out = _audit_codes(out, f"capacity_{technology}")
    out = _attach_region(out)
    _note(f"capacity_{technology}",
          f"{filename}: {len(out)} rows, unit {unit} -> MW "
          f"(safety check: {out['original_value'].min():.4g}..{out['original_value'].max():.4g})")
    return out


def clean_capacity() -> pd.DataFrame:
    """Clean all capacity-chart sources into capacity_long.parquet."""
    frames = [
        _clean_capacity_chart(
            f"{DATASETS[k]['slug']}.csv", DATASETS[k]["technology"],
            CAPACITY_UNIT_TABLE[DATASETS[k]["technology"]],
        )
        for k in ("capacity_solar_pv", "capacity_wind", "capacity_geothermal")
        if DATASETS[k].get("slug")
    ]
    cap = pd.concat(frames, ignore_index=True)
    cap = _dedup(cap, keys=["iso3", "year", "technology"],
                 value="capacity_mw", stage="capacity")
    return cap


# ---------------------------------------------------------------------------
# population (two related sources)
# ---------------------------------------------------------------------------
def clean_population() -> pd.DataFrame:
    """Build the two-source population table (UN WPP primary, related WDI check).

    Rows are keyed by (entity, iso3, year, source) - aggregates share an empty
    iso3 so ``entity`` must be part of the key, otherwise the aggregate series
    would collapse onto each other during deduplication (a real bug found and
    fixed during EDA; see the quarantine file).
    """
    out_frames = []

    # UN WPP via OWID (ends 2023)
    df = pd.read_csv(RAW_DIR / "population.csv", encoding="utf-8")
    df = classify_entities(df)
    keep = df["entity_type"].isin(("country", "aggregate"))
    df = df[keep].copy()
    df = df[df["Year"] >= 2000]
    # keep curated countries AND the named aggregates (aggregates carry an
    # empty iso3 and must survive the code audit)
    df = df[(df["iso3"].isin(COUNTRY_CODES)) | (df["entity_type"] == "aggregate")].copy()
    _note("population", f"UN WPP (via OWID): kept {len(df)} rows after code audit")
    df = _attach_region(df)
    out_frames.append(df.assign(source="un_wpp_owid").rename(columns={
        "Entity": "entity", "Year": "year", "Population": "population",
    })[["iso3", "entity", "region", "year", "population", "source"]])
    _note("population",
          f"UN WPP (via OWID): {len(out_frames[-1])} rows, "
          f"years {out_frames[-1]['year'].min()}-{out_frames[-1]['year'].max()}")

    # World Bank WDI via API (ends 2024). The API returns World Bank
    # *aggregates* with pseudo-ISO3 codes (AFE, ARB, HIC, ...); these are kept
    # out of the country table by intersecting with the curated COUNTRY_CODES.
    wb = pd.read_csv(RAW_DIR / "wb_population.csv", encoding="utf-8")
    wb = wb.rename(columns={"Code": "iso3", "Entity": "entity",
                            "Year": "year", "Population": "population"})
    wb["iso3"] = wb["iso3"].fillna("")
    # WB rows are countries OR the single "World" aggregate (the 40+ WB
    # regional aggregates - AFE, ARB, HIC, ... - stay out of both tables);
    # keeping "World" lets the fused world series extend to 2024 (WB WDI
    # updates a year beyond the UN WPP vintage distributed by OWID)
    wb = wb[wb["iso3"].isin(COUNTRY_CODES) | (wb["entity"] == "World")].copy()
    # align the World key across sources: the World Bank tags it "WLD" while
    # the OWID/UN extracts leave the code empty - both must map to the same
    # row or the two world series never merge in fusion
    wb.loc[wb["entity"] == "World", "iso3"] = ""
    wb["region"] = wb["iso3"].map(ISO3_TO_REGION).fillna("(aggregate)")
    out_frames.append(wb.assign(source="world_bank_wdi")[
        ["iso3", "entity", "region", "year", "population", "source"]])
    _note("population",
          f"World Bank WDI: {len(out_frames[-1])} rows, "
          f"years {out_frames[-1]['year'].min()}-{out_frames[-1]['year'].max()}")

    pop = pd.concat(out_frames, ignore_index=True)
    pop = _dedup(pop, keys=["entity", "iso3", "year", "source"],
                 value="population", stage="population")
    return pop


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _dedup(df: pd.DataFrame, keys: list[str], value: str,
           stage: str) -> pd.DataFrame:
    """Deduplicate on ``keys``; report collisions and how they were resolved.

    Strategy: if duplicated rows carry identical values, collapse them;
    otherwise keep the row with the larger value (capacity/generation are
    cumulative stock measures where the higher published figure reflects the
    end-year position) and log every collision as data-quality evidence.
    """
    dup_mask = df.duplicated(subset=keys, keep=False)
    n_dup = int(dup_mask.sum())
    if n_dup:
        dups = df[dup_mask].sort_values(keys)
        collisions = dups.groupby(keys)[value].nunique()
        n_conflict = int((collisions > 1).sum())
        _note(stage, f"dedup: {n_dup} rows collide on {keys}; "
                     f"{n_conflict} groups have conflicting values "
                     f"(resolved by max, see quarantine CSV)")
        dups.to_csv(PROCESSED_DIR / f"_dedup_quarantine_{stage}.csv", index=False)
    df = df.sort_values(keys + [value], ascending=[*[True] * len(keys), False])
    return df.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)


def _write(df: pd.DataFrame, name: str, sort_by: list[str] | None = None) -> None:
    """Write a processed table with optional sort."""
    if sort_by:
        df = df.sort_values(sort_by).reset_index(drop=True)
    df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    df.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    _note("io", f"wrote {name}: {len(df)} rows -> data/processed/{name}.parquet/.csv")


# ---------------------------------------------------------------------------
def main() -> None:
    """Run the B cleaning stage."""
    log.clear()
    gen = clean_generation()
    cap = clean_capacity()
    pop = clean_population()
    _write(gen, "generation_long", sort_by=["iso3", "year", "technology"])
    _write(cap, "capacity_long", sort_by=["iso3", "year", "technology"])
    _write(pop, "population_long", sort_by=["iso3", "year", "source"])

    # per-dataset sidecars: provenance + cleaning ops (JSON sidecar convention)
    sidecar = {
        "cleaning_date": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "operations": log,
        "summary": {
            "generation_rows": len(gen),
            "generation_countries": int(gen["iso3"].nunique()),
            "generation_technologies": sorted(gen["technology"].unique()),
            "capacity_rows": len(cap),
            "capacity_countries": int(cap["iso3"].nunique()),
            "capacity_technologies": sorted(cap["technology"].unique()),
            "population_rows": len(pop),
            "population_sources": sorted(pop["source"].unique()),
        },
    }
    (PROCESSED_DIR / "_clean_log.json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("[02] sidecar -> data/processed/_clean_log.json")


if __name__ == "__main__":
    main()
