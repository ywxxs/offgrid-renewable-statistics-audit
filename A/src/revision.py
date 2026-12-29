#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
revision.py — IRENA 2021 → 2024 revision-rate computation (shared by T5 DQI and T7 meta-science)

Alignment: join the two unified long tables on (iso3, year, technology, producer_type),
compute the per-cell revision rate R = (v2024 - v2021) / max(v2021, ε), with scope constraints:
- compare 2000–2020 only (the intersection years of the two editions)
- the 2021 mirror fills "non-existent combinations" with 0; 0→positive differences are recorded as new_reporting (not revisions)
- pairs with positive starts > 0 are true revisions (v2 §1.3 definition)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

EPS = 1e-6


def compute_revision_rates(tech_level: bool = True) -> pd.DataFrame:
    """Return the per-cell revision-rate long table + country-dimension summary.

    2024 off-grid capacity reads the authoritative panel only; the 2021 generic mirror serves as a cross-version comparison only.
    tech_level=True → align by technology family (more robust to cross-version taxonomy differences)
    """
    panel = C.load_offgrid_panel()
    i21 = pd.read_parquet(C.PROCESSED / "irena_2021_clean.parquet")
    ref = pd.read_parquet(C.PROCESSED / "country_reference.parquet")[["iso3", "irena_name"]]

    renewable_families = {
        "Solar PV", "Wind", "Hydropower", "Bioenergy", "Geothermal",
        "Marine", "CSP", "Other RE", "Mixed",
    }
    v24 = panel[(panel["year"] <= 2020) & panel["tech_family"].isin(renewable_families)]
    v21 = i21[(i21["year"] <= 2020)
              & (i21["producer_type"] == "Off-grid electricity")
              & i21["tech_family"].isin(renewable_families)].copy()

    key24 = ["iso3", "year", "tech_family"]
    s24 = (v24.groupby(key24)["capacity_mw"].sum().rename("cap_2024").reset_index())
    key21 = ["irena_name", "year", "tech_family"]
    s21 = (v21.groupby(key21)["capacity_mw"].sum().rename("cap_2021").reset_index()
           .merge(ref, on="irena_name", how="left").dropna(subset=["iso3"]))
    s21 = s21[["iso3", "year", "tech_family", "cap_2021"]]

    m = s24.merge(s21, on=key24, how="outer")
    m = m.merge(ref, on="iso3", how="left")
    m["producer_type"] = "Off-grid electricity"
    m = m.dropna(subset=["iso3"])

    m["cap_2021"] = m["cap_2021"].fillna(0.0)
    m["cap_2024"] = m["cap_2024"].fillna(0.0)
    m["revision"] = m["cap_2024"] - m["cap_2021"]
    m["revision_rate"] = np.where(
        m["cap_2021"] > EPS,
        (m["cap_2024"] - m["cap_2021"]) / m["cap_2021"].clip(lower=EPS), np.nan)
    # attribution categories
    m["revision_class"] = np.where(
        m["cap_2021"] <= EPS,
        np.where(m["cap_2024"] > EPS, "new_reporting", "absent_both"),
        np.where(m["cap_2024"] <= EPS, "disappeared", "revised"))
    m["capacity_scope_2024"] = C.OFFGRID_PANEL_SCOPE
    m["capacity_scope_2021"] = "generic_irena_2021_cross_vintage_comparator"
    m["source_vintage_2024"] = "IRENA Off-grid Renewable Energy Statistics 2024"
    return m


def country_revision_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Country-dimension summary: revision-rate mean/std (σ, the v2 §1.3 quality index) and a LogNormal fit."""
    rev = cells[cells["revision_class"] == "revised"].copy()
    g = rev.groupby("iso3")
    out = g.agg(
        n_cells=("revision_rate", "size"),
        revision_rate_mean=("revision_rate", "mean"),
        revision_rate_sigma=("revision_rate", "std"),
        revision_abs_mean=("revision", lambda s: s.abs().mean()),
    )
    # relative revision magnitude (|Δ| / max(|old|, |new|), removing the effect of sign)
    rev["rel_abs"] = (rev["revision"].abs() /
                      rev[["cap_2021", "cap_2024"]].abs().max(axis=1))
    out["rel_abs_mean"] = rev.groupby("iso3")["rel_abs"].mean()
    out = out.reset_index().merge(
        cells.drop_duplicates("iso3")[["iso3", "irena_name"]], on="iso3", how="left")
    return out.sort_values("rel_abs_mean", ascending=False)


if __name__ == "__main__":
    cells = compute_revision_rates()
    print("off-grid revision cells:", len(cells))
    print(cells["revision_class"].value_counts().to_dict())
    print(country_revision_summary(cells).head(15).to_string())
