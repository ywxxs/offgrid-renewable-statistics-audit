"""02_clean.py — build the authoritative off-grid analysis panels.

The capacity panel is the sole authority for every downstream model.  It is
restricted to ELECCAP, renewable technologies, non-overlapping leaf nodes and
off-grid electricity.  Cooking capacity (including the mislabelled ELECCAP
"Ethanol cookers" series) is excluded.  The beneficiary panel is ELECACC only.

The pre-contract panels are copied to ``audit_baseline_*`` before replacement
and are retained only for audit comparisons.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from common import (
    AUTHORITATIVE_BENEFICIARIES,
    AUTHORITATIVE_CAPACITY,
    DATA_CONTRACT_VERSION,
    DATA_PROC,
    DATA_RAW,
    AUDIT_BASELINE_BENEFICIARIES,
    AUDIT_BASELINE_CAPACITY,
    ROOT,
    UPSTREAM_AUTHORITY,
    ensure_dirs,
    file_sha256,
    log,
    save_table,
    write_sidecar,
)

FLOW_CAPACITY = "Off-grid capacity"
FLOW_ACCESS = "Off-grid energy access"
FLOW_BIOGAS = "Off-grid biogas production"
OFFGRID_2023_CHECKSUM_MW = 11143.169341147257

CHILD_PATTERNS = (
    "Other off-grid solar PV (of which",
    "Solar pumps (agriculture)",
    "Solar pumps (public water supply)",
)
PARENT_TECHNOLOGIES = {
    "Solar lights and solar home systems (SHS)",
}

# Exact non-overlapping electricity leaves.  Ethanol cookers are deliberately
# absent: although IRENA tags them ELECCAP, they are a cooking technology, not
# an electricity-service technology.
LEAF_FAMILIES = {
    "Solar lights (<11 W)": "lights",
    "Solar home systems (SHS 11-50 W)": "shs_mid",
    "Solar home systems (SHS >50 W)": "shs_large",
    "Solar mini-grids": "minigrid",
    "Solar pumps": "pumps",
    "Other off-grid solar PV": "other_pv",
    "Hydropower": "hydro",
    "Onshore wind energy": "wind",
    "Biogas (electricity)": "biogas",
    "Other solid biofuels (electricity)": "biofuels",
}


def load_offgrid_extract() -> pd.DataFrame:
    """Load the raw IRENA 2024 extract from the Excel data sheet."""
    path = DATA_RAW / "irena_offgrid_extract_2024.xlsx"
    df = pd.read_excel(path, sheet_name="data")
    df = df.rename(columns={
        "ISO Code": "iso3", "Country": "country", "IRENA Label": "irena_label",
        "Region": "region", "UN Sub-region": "un_subregion", "Flow": "flow",
        "Group Technology": "tech_group", "Sub-Technology": "subtech",
        "Technology": "technology", "DataType": "data_type", "Value": "value",
        "Unit": "unit", "Year": "year", "Product Code": "product_code",
        "Publication": "publication",
    })
    write_sidecar(DATA_RAW / "offgrid_extract_processing", {
        "source": path.relative_to(ROOT.parent).as_posix(),
        "source_sha256": file_sha256(path),
        "rows_raw": int(len(df)),
        "renamed_to_snake_case": True,
    })
    return df


def validate_layers(df: pd.DataFrame) -> pd.DataFrame:
    """Layer-1 type checks plus layer-2 duplicate checks."""
    df = df.copy()
    df["flag_negative"] = df["value"] < 0
    df["flag_year_range"] = ~df["year"].between(2000, 2030)
    df["flag_missing_unit"] = df["unit"].isna()
    dup_keys = ["iso3", "year", "flow", "tech_group", "subtech",
                "technology", "data_type"]
    df["flag_duplicate"] = df.duplicated(dup_keys, keep=False)
    return df


def split_flows(df: pd.DataFrame):
    """Split the extract into electricity capacity, electricity access and biogas."""
    cap = df[(df["flow"] == FLOW_CAPACITY)
             & (df["data_type"] == "ELECCAP")
             & (df["unit"] == "MW")].copy()
    ben = df[(df["flow"] == FLOW_ACCESS)
             & (df["data_type"] == "ELECACC")
             & (df["unit"] == "Thousands")].copy()
    bio = df[(df["flow"] == FLOW_BIOGAS)].copy()
    cap["capacity_mw"] = pd.to_numeric(cap["value"], errors="coerce")
    ben["beneficiaries_thousand"] = pd.to_numeric(ben["value"], errors="coerce")
    cap = cap.dropna(subset=["capacity_mw"])
    ben = ben.dropna(subset=["beneficiaries_thousand"])
    return cap, ben, bio


def build_authoritative_capacity(raw: pd.DataFrame) -> pd.DataFrame:
    """Materialise C's enriched view from A's single physical authority.

    Capacity values are never re-cleaned or re-estimated here.  They are read
    from A's authoritative parquet and joined only to descriptive metadata from
    the dedicated extract.  The upstream path and SHA-256 are recorded in the
    sidecar so the two projects can prove they consumed the same physical data.
    """
    if not UPSTREAM_AUTHORITY.exists():
        raise FileNotFoundError(
            f"A authoritative panel is required: {UPSTREAM_AUTHORITY}. "
            "Run A/src/02_clean.py first.")
    upstream = pd.read_parquet(UPSTREAM_AUTHORITY)
    required = {"iso3", "year", "technology_leaf", "capacity_mw", "energy_scope",
                "grid_scope", "stock_type", "source_vintage", "included_in_total"}
    missing = required - set(upstream.columns)
    if missing:
        raise ValueError(f"A authority missing contract columns: {sorted(missing)}")
    if upstream["capacity_mw"].isna().any() or (upstream["capacity_mw"] < 0).any():
        raise ValueError("A authority contains missing or negative capacity")
    if not upstream["included_in_total"].all():
        raise ValueError("A authority contains rows excluded from the total")
    total_2023 = float(upstream.loc[upstream["year"] == 2023, "capacity_mw"].sum())
    if abs(total_2023 - OFFGRID_2023_CHECKSUM_MW) > 0.2:
        raise ValueError(f"A authority 2023 checksum drifted: {total_2023}")

    meta = raw[raw["data_type"].eq("ELECCAP") & raw["unit"].eq("MW")].copy()
    meta = meta.sort_values("value")
    meta = meta.drop_duplicates(["iso3", "year", "technology"], keep="last")
    meta = meta[["iso3", "year", "technology", "country", "region", "un_subregion",
                 "tech_group", "subtech", "publication"]]
    out = upstream.merge(meta, left_on=["iso3", "year", "technology_leaf"],
                         right_on=["iso3", "year", "technology"], how="left",
                         validate="one_to_one")
    if out[["country", "region", "tech_group"]].isna().any().any():
        raise ValueError("A authority rows could not be matched to extract metadata")
    out["family"] = out["technology_leaf"].map(LEAF_FAMILIES)
    if out["family"].isna().any():
        raise ValueError("A authority contains an unmapped technology leaf")
    out["data_type"] = "ELECCAP"
    out["supply_scope"] = "offgrid"
    out["stock_flow"] = "stock"
    out["is_leaf"] = True
    keep = ["iso3", "country", "region", "un_subregion", "year", "tech_group",
            "subtech", "technology", "technology_leaf", "family", "capacity_mw", "data_type",
            "energy_scope", "grid_scope", "supply_scope", "stock_type", "stock_flow",
            "is_leaf", "source_vintage", "included_in_total", "publication"]
    return out[keep].sort_values(["iso3", "year", "technology_leaf"]).reset_index(drop=True)


def build_authoritative_beneficiaries(ben: pd.DataFrame) -> pd.DataFrame:
    """Keep ELECACC only; zero is a valid observation and is not missing."""
    out = ben.copy()
    out["energy_scope"] = "renewable"
    out["supply_scope"] = "offgrid"
    out = out.sort_values("beneficiaries_thousand").drop_duplicates(
        subset=["iso3", "year", "technology"], keep="last")
    out = out[out["beneficiaries_thousand"] >= 0]
    keep = ["iso3", "country", "region", "un_subregion", "year", "technology",
            "beneficiaries_thousand", "data_type", "energy_scope", "supply_scope"]
    return out[keep].reset_index(drop=True)


def _archive_precontract(path, legacy_path) -> bool:
    """Copy a pre-contract panel to its audit name once; never archive v2 twice."""
    if not path.exists():
        return False
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.exists():
        try:
            if json.loads(sidecar.read_text(encoding="utf-8")).get(
                    "data_contract_version") == DATA_CONTRACT_VERSION:
                return False
        except (ValueError, OSError):
            pass
    if not legacy_path.exists():
        shutil.copy2(path, legacy_path)
    return True


def load_population() -> pd.DataFrame:
    """Load the OWID population table."""
    p = pd.read_csv(DATA_RAW / "owid_population.csv")
    p = p.rename(columns={"Entity": "country_owid", "Code": "iso3",
                          "Year": "year", "Population": "population"})
    p = p[p["year"] >= 1995]
    return p[["iso3", "year", "population"]]


def load_wb(name: str, value_col: str) -> pd.DataFrame:
    """Load one World Bank API JSON dump as a long table."""
    rows = json.loads((DATA_RAW / name).read_text(encoding="utf-8"))
    df = pd.DataFrame(rows).dropna(subset=["value"])
    df = df.rename(columns={"value": value_col})
    return df[["iso3", "year", value_col]]


def build_master(pop: pd.DataFrame) -> pd.DataFrame:
    """Join population, World Bank series and the upstream panel into the master country-year table."""
    frames = [pop]
    for name, col in [("wb_gdp_per_capita.json", "gdp_per_capita"),
                      ("wb_gini.json", "gini"),
                      ("wb_access_electricity.json", "access_electricity"),
                      ("wb_access_clean_fuels.json", "access_clean_fuels")]:
        frames.append(load_wb(name, col))
    master = frames[0]
    for f in frames[1:]:
        master = master.merge(f, on=["iso3", "year"], how="left")
    return master


def build_total_renewable_panel() -> pd.DataFrame:
    """Build a separate total-renewable panel from on/off-grid leaf rows.

    This is a read-only cross-project input.  The raw table stores capacity on
    producer-type rows rather than ``All types`` rows, so on-grid and off-grid
    electricity leaves are summed.  It is never mixed into the off-grid authority.
    """
    source = ROOT.parent / "A" / "data" / "raw" / "IRENA_Stats_extract_2024_H2.xlsx"
    if not source.exists():
        return pd.DataFrame(columns=["iso3", "country", "region", "year",
                                     "capacity_mw", "energy_scope", "supply_scope"])
    raw = pd.read_excel(source, sheet_name="All data")
    raw = raw[(raw["RE or Non-RE"] == "Total Renewable") &
              raw["Producer Type"].isin(["On-grid electricity", "Off-grid electricity"])].copy()
    raw = raw.rename(columns={
        "Country": "country", "ISO3 code": "iso3", "Region": "region",
        "Group Technology": "tech_group", "Technology": "technology",
        "Sub-Technology": "subtech", "Year": "year",
        "Electricity Installed Capacity (MW)": "capacity_mw",
    })
    raw = raw.dropna(subset=["iso3", "year", "capacity_mw"])
    raw["capacity_mw"] = pd.to_numeric(raw["capacity_mw"], errors="coerce")
    raw = raw.dropna(subset=["capacity_mw"])
    total = (raw.groupby(["iso3", "country", "region", "year"], as_index=False)
             .agg(capacity_mw=("capacity_mw", "sum")))
    total["energy_scope"] = "renewable"
    total["supply_scope"] = "all"
    total["stock_flow"] = "stock"
    write_sidecar(DATA_PROC / "total_renewable_capacity_panel.parquet", {
        "source": source.relative_to(ROOT.parent).as_posix(),
        "source_sha256": file_sha256(source),
        "rows": int(len(total)),
        "years": [int(total["year"].min()), int(total["year"].max())],
        "scope": "reported total renewable installed capacity; on-grid + off-grid leaf rows",
        "limitation": "reporting-country coverage changes over time; not a complete world census",
    })
    return total


def main() -> int:
    """Run the C cleaning stage (contract panels, audit baselines, sidecars)."""
    ensure_dirs()
    raw = load_offgrid_extract()
    log(f"raw extract rows: {len(raw)}")
    raw = validate_layers(raw)
    flags = raw.loc[
        raw[["flag_negative", "flag_year_range", "flag_missing_unit",
             "flag_duplicate"]].any(axis=1),
        ["iso3", "country", "year", "flow", "tech_group", "subtech",
         "value", "flag_negative", "flag_year_range", "flag_missing_unit",
         "flag_duplicate"]]
    save_table(flags, "data_quality_flags_raw.csv",
               "Layer-1/2 validation flags from the raw IRENA off-grid extract.")
    log(f"flagged rows: {len(flags)}")

    cap, ben, bio = split_flows(raw)
    cap_out = build_authoritative_capacity(raw)
    ben_out = build_authoritative_beneficiaries(ben)
    log(f"authoritative rows: capacity={len(cap_out)}, beneficiaries={len(ben_out)}")

    archived_cap = _archive_precontract(AUTHORITATIVE_CAPACITY, AUDIT_BASELINE_CAPACITY)
    archived_ben = _archive_precontract(AUTHORITATIVE_BENEFICIARIES,
                                        AUDIT_BASELINE_BENEFICIARIES)
    old_corrected = DATA_PROC / "offgrid_capacity_panel_corrected.parquet"
    legacy_corrected = DATA_PROC / "audit_baseline_corrected_panel.parquet"
    if old_corrected.exists() and not legacy_corrected.exists():
        old_corrected.replace(legacy_corrected)

    cap_out.to_parquet(AUTHORITATIVE_CAPACITY, index=False)
    ben_out.to_parquet(AUTHORITATIVE_BENEFICIARIES, index=False)
    write_sidecar(AUTHORITATIVE_CAPACITY, {
        "data_contract_version": DATA_CONTRACT_VERSION,
        "authoritative": True,
        "source": "A/data/processed/offgrid_renewable_capacity_panel.parquet",
        "upstream_path": "../A/data/processed/offgrid_renewable_capacity_panel.parquet",
        "upstream_sha256": file_sha256(UPSTREAM_AUTHORITY),
        "source_sha256": file_sha256(UPSTREAM_AUTHORITY),
        "materialisation": "metadata-enriched view; capacity values copied without re-cleaning",
        "rows": int(len(cap_out)),
        "countries": int(cap_out["iso3"].nunique()),
        "years": [int(cap_out["year"].min()), int(cap_out["year"].max())],
        "flows_included": FLOW_CAPACITY,
        "data_types_included": ["ELECCAP"],
        "energy_scope": "renewable",
        "grid_scope": "off_grid",
        "supply_scope": "offgrid electricity",
        "stock_type": "reported_gross",
        "stock_flow": "stock",
        "source_vintage": "IRENA Off-grid Renewable Energy Statistics 2024",
        "included_in_total": True,
        "units": "capacity_mw (MW)",
        "leaf_technologies": sorted(LEAF_FAMILIES),
        "excluded": ["THECAP", "THEACC", "BIOACC", "Ethanol cookers",
                     "parent combined lights/SHS", "of-which children"],
        "legacy_archived": archived_cap,
        "cleaning_ops": [
            "capacity values consumed from A authority without re-cleaning",
            "metadata joined from the dedicated extract by iso3/year/technology_leaf",
            "root-contract fields validated before materialisation",
        ],
    })
    write_sidecar(AUTHORITATIVE_BENEFICIARIES, {
        "data_contract_version": DATA_CONTRACT_VERSION,
        "authoritative": True,
        "source": "irena_offgrid_extract_2024.xlsx",
        "source_sha256": file_sha256(DATA_RAW / "irena_offgrid_extract_2024.xlsx"),
        "rows": int(len(ben_out)),
        "data_types_included": ["ELECACC"],
        "energy_scope": "renewable",
        "supply_scope": "offgrid electricity",
        "units": "beneficiaries_thousand (thousands of people)",
        "excluded": ["THEACC", "BIOACC"],
        "zero_is_observed": True,
        "legacy_archived": archived_ben,
    })

    total = build_total_renewable_panel()
    total.to_parquet(DATA_PROC / "total_renewable_capacity_panel.parquet", index=False)

    pop = load_population()
    master = build_master(pop)
    master = master[master["year"] >= 2000].reset_index(drop=True)
    master.to_parquet(DATA_PROC / "country_year_master.parquet", index=False)
    write_sidecar(DATA_PROC / "country_year_master.parquet", {
        "data_contract_version": DATA_CONTRACT_VERSION,
        "sources": ["owid_population.csv (UN WPP via OWID)",
                    "wb_gdp_per_capita.json", "wb_gini.json",
                    "wb_access_electricity.json", "wb_access_clean_fuels.json"],
        "rows": int(len(master)),
    })

    cov = cap_out.groupby("year")["capacity_mw"].agg(["sum", "count"]).reset_index()
    cov.columns = ["year", "total_capacity_mw", "n_rows"]
    save_table(cov, "offgrid_capacity_coverage_by_year.csv",
               "Authoritative off-grid renewable electricity capacity totals by year (MW).")
    log("coverage summary written")
    log(f"capacity panel: {len(cap_out)} rows, {cap_out['iso3'].nunique()} countries, "
        f"{cap_out['year'].min()}-{cap_out['year'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
