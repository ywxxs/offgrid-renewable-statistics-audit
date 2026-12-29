#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
common.py — OffGrid-SDG7 shared utilities
================================
Path conventions, JSON sidecar provenance, country-code mapping, validation logging and other common functions.
Every script imports this module, keeping path and provenance conventions consistent.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
METADATA = ROOT / "data" / "metadata"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
DOCS = ROOT / "docs"

OFFGRID_PANEL_FILENAME = "offgrid_renewable_capacity_panel.parquet"
GENERIC_IRENA_FILENAME = "irena_2024_clean.parquet"
OFFGRID_PANEL_SCOPE = "canonical_offgrid_renewable_capacity_panel"
GENERIC_IRENA_SCOPE = "generic_irena_generation_total_renewable_sdg_cross_vintage"

# RePipeline reuse (v1 §1.2: RePipeline's ETL products are imported directly by OffGrid-SDG7)
B_ROOT = ROOT.parent / "B"
B_PROCESSED = B_ROOT / "data" / "processed"
B_TABLES = B_ROOT / "tables"
B_AVAILABLE = B_PROCESSED.exists()

for d in (PROCESSED, METADATA, FIGURES, TABLES, DOCS):
    d.mkdir(parents=True, exist_ok=True)

PIPELINE_VERSION = "1.0.0"


# ---------------------------------------------------------------- provenance sidecar
def write_sidecar(name: str, ops: list[str], description: str,
                  inputs: list[str], outputs: list[str],
                  extra: dict | None = None) -> None:
    """Write a JSON sidecar for every processed file, recording cleaning operations and the source chain."""
    rec = {
        "file": name,
        "description": description,
        "pipeline_version": PIPELINE_VERSION,
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "inputs": inputs,
        "outputs": outputs,
        "cleaning_ops": ops,
    }
    if extra:
        rec.update(extra)
    (PROCESSED / (Path(name).stem + ".json")).write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")


def load_sources() -> dict:
    """Read the data/raw/_SOURCES.json provenance register."""
    f = RAW / "_SOURCES.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# ---------------------------------------------------------------- country mapping
def build_country_reference(irena_clean: pd.DataFrame) -> pd.DataFrame:
    """Build the country reference table from the (ISO3, M49, name, region) extracted from IRENA 2024."""
    ref = (irena_clean
           .groupby(["iso3", "m49", "irena_name", "region", "sub_region"], dropna=False)
           .size().reset_index().rename(columns={"irena_name": "irena_name"})
           [["iso3", "m49", "irena_name", "region", "sub_region"]])
    ref = ref.dropna(subset=["iso3"]).drop_duplicates(subset=["iso3"])
    ref["m49"] = pd.to_numeric(ref["m49"], errors="coerce").astype("Int64")
    return ref.sort_values("iso3").reset_index(drop=True)


# ---------------------------------------------------------------- display
def log(msg: str) -> None:
    """Print a stage-prefixed log line."""
    print(f"  {msg}")


def summary(df: pd.DataFrame, label: str) -> None:
    """Log a DataFrame's shape."""
    log(f"{label}: {len(df)} rows × {df.shape[1]} cols")


# ---------------------------------------------------------------- SDG 7 constants
# SDG 7.b.1 official definition (UN metadata; fed by IRENA):
#   installed renewable electricity-generating capacity per capita (W/person)
#  YEAR_HOURS = 8760 (mean hours per year, leap and non-leap; used in capacity-factor physical checks)
HOURS_PER_YEAR = 8760

# capacity-factor physical bounds (layer-4 validation)
CF_UPPER_BOUND = 0.95   # physically impossible to exceed (units must be down/derated at times)
CF_LOWER_BOUND = 0.0    # negative generation has no physical meaning

# typical solar-home-system capacity (for a "systems → capacity" conversion reminder; not used in main computations)
SHS_TYPICAL_W = 50.0

# technology classification mapping: IRENA 2024 Technology → unified technology family
TECH_FAMILY = {
    "Solar photovoltaic": "Solar PV",
    "Solar thermal energy": "CSP",
    "Concentrated solar power": "CSP",
    "On-grid Solar photovoltaic": "Solar PV",
    "Off-grid Solar photovoltaic": "Solar PV",
    "Renewable hydropower": "Hydropower",
    "Mixed Hydro Plants": "Hydropower",
    "Pumped storage": "Pumped storage",
    "Onshore wind energy": "Wind",
    "Offshore wind energy": "Wind",
    "Solid biofuels": "Bioenergy",
    "Biogas": "Bioenergy",
    "Liquid biofuels": "Bioenergy",
    "Renewable municipal waste": "Bioenergy",
    "Geothermal energy": "Geothermal",
    "Marine energy": "Marine",
    "Multiple renewables*": "Mixed",
    "Other renewable energy": "Other RE",
}

RE_GROUP = "Total Renewable"

OFFGRID_EXTRACT_TECH_FAMILY = {
    "Other off-grid solar PV": "Solar PV",
    "Solar mini-grids": "Solar PV",
    "Solar lights (<11 W)": "Solar PV",
    "Solar pumps": "Solar PV",
    "Solar home systems (SHS 11-50 W)": "Solar PV",
    "Solar home systems (SHS >50 W)": "Solar PV",
    "Onshore wind energy": "Wind",
    "Hydropower": "Hydropower",
    "Biogas (electricity)": "Bioenergy",
    "Other solid biofuels (electricity)": "Bioenergy",
}

OFFGRID_EXTRACT_EXCLUDE = {
    "Ethanol cookers",
    "Solar lights and solar home systems (SHS)",
}

# Rows whose sub-technology repeats the parent technology are aggregate rows
# when child rows exist. They must not be summed together with their children.
RENEWABLE_PARENT_TOTAL_ROWS = {
    "Biogas",
    "Liquid biofuels",
    "Solar energy",
    "Solar thermal energy",
}


def renewable_leaf_mask(df: pd.DataFrame) -> pd.Series:
    """Return True for non-overlapping renewable technology leaf rows."""
    parent_total = (
        df["technology"].isin(RENEWABLE_PARENT_TOTAL_ROWS)
        & df["sub_tech"].eq(df["technology"])
    )
    return ~parent_total


def filter_offgrid_renewable(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical off-grid renewable electricity scope."""
    mask = (
        df["producer_type"].eq("Off-grid electricity")
        & df["re_flag"].eq(RE_GROUP)
        & renewable_leaf_mask(df)
    )
    return df.loc[mask].copy()


def mw_to_w_per_capita(capacity_mw, population):
    """Convert MW and persons to W/person without unit ambiguity."""
    import numpy as np

    cap = np.asarray(capacity_mw, dtype=float)
    pop = np.asarray(population, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = cap * 1e6 / pop
    return np.where(pop > 0, out, np.nan)


def gwh_to_mwh(generation_gwh):
    """Convert GWh to MWh."""
    return generation_gwh * 1000.0


def load_offgrid_panel() -> pd.DataFrame:
    """Load the only authoritative off-grid renewable capacity panel."""
    return pd.read_parquet(PROCESSED / OFFGRID_PANEL_FILENAME)


def offgrid_country_year(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate canonical off-grid capacity to country-year without imputing."""
    if panel is None:
        panel = load_offgrid_panel()
    return (panel.groupby(["iso3", "year"], as_index=False)
            .agg(offgrid_renewable_capacity_mw=("capacity_mw", "sum")))

# analysis window
ANALYSIS_YEARS = (2000, 2023)


def capacity_factor(generation_gwh, capacity_mw, hours: int = HOURS_PER_YEAR):
    """capacity factor = generation (MWh) / (capacity (MW) × hours per year). GWh→MWh needs ×1000.

    Returns an array shaped like the input; capacity ≤ 0 or missing generation → NaN.
    """
    import numpy as np
    gen = pd.Series(generation_gwh) if not isinstance(generation_gwh, pd.Series) else generation_gwh
    cap = pd.Series(capacity_mw) if not isinstance(capacity_mw, pd.Series) else capacity_mw
    cf = (gen.astype(float) * 1000.0) / (cap.astype(float) * hours)
    return cf.where((cap.astype(float) > 0) & gen.notna())
