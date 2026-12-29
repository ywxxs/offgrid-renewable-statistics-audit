
"""24_application_sectors.py — What do off-grid solar MW actually do?

IRENA's 2024 extract breaks "Other off-grid solar PV" into application
sectors (health, education, agriculture, industry, commercial/public,
communication, tourism, public lighting, residential, multi-purpose) and
splits solar pumps into agriculture / public water. No published analysis
uses this breakdown. This module classifies every solar application into
productive / social / public / residential / unspecified buckets and
delivers:

  1. world application mix 2000-2023 (capacity MW, stacked)
  2. country productive-use share ranking (2023)
  3. sector contribution to world growth by period
  4. health+education electrification ranking (social infrastructure)

Outputs
  tables/application_sector_world_year.csv
  tables/application_sector_country_2023.csv
  tables/sector_growth_decomposition.csv
  figures/fig27_sector_stacked_world.png/.svg
  figures/fig28_productive_share_countries.png/.svg
  figures/fig29_health_education_ranking.png/.svg
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, TAB, load_authoritative_capacity

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "irena_offgrid_extract_2024.xlsx"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SECTOR_MAP = {
    "Other off-grid solar PV (of which agriculture)": "productive",
    "Other off-grid solar PV (of which industry)": "productive",
    "Other off-grid solar PV (of which commercial/public)": "productive",
    "Other off-grid solar PV (of which communication)": "productive",
    "Other off-grid solar PV (of which tourism)": "productive",
    "Other off-grid solar PV (of which multi-purpose)": "productive",
    "Solar pumps (agriculture)": "productive",
    "Other off-grid solar PV (of which health)": "social",
    "Other off-grid solar PV (of which education)": "social",
    "Solar pumps (public water supply)": "social",
    "Other off-grid solar PV (of which public lighting)": "public",
    "Other off-grid solar PV (of which residential)": "residential",
    "Other off-grid solar PV (of which not specified)": "unspecified",
    "Solar lights (<11 W)": "residential",
    "Solar home systems (SHS 11-50 W)": "residential",
    "Solar home systems (SHS >50 W)": "residential",
    "Solar mini-grids": "minigrid",
}
SECTOR_ORDER = ["residential", "productive", "social", "public", "minigrid", "unspecified"]
SECTOR_COLOR = {
    "residential": "#2D7FF9", "productive": "#E8A33D", "social": "#10B981",
    "public": "#8B5CF6", "minigrid": "#6B7280", "unspecified": "#D1D5DB",
}


def load_applications() -> pd.DataFrame:
    """Load the application-sector sheet from the raw extract."""
    raw = pd.read_excel(RAW, sheet_name="data")
    cap = raw[(raw["DataType"] == "ELECCAP") & (raw["Unit"] == "MW")].copy()
    cap = cap[cap["Technology"].isin(SECTOR_MAP)].copy()
    cap["sector"] = cap["Technology"].map(SECTOR_MAP)
    return cap.rename(columns={"Country": "country", "ISO Code": "iso3", "Year": "year"})


def main() -> None:
    """Run the application-sectors stage."""
    load_authoritative_capacity()  # child-sector analysis may read raw only for non-overlapping children
    app = load_applications()

    # 1. world mix by year
    world = app.groupby(["year", "sector"])["Value"].sum().unstack(fill_value=0.0)
    for s in SECTOR_ORDER:
        if s not in world.columns:
            world[s] = 0.0
    world = world[SECTOR_ORDER]
    world_out = world.reset_index().round(2)
    world_out.to_csv(TAB / "application_sector_world_year.csv", index=False)

    # 2. country productive-use share, 2023 (solar applications only, excl. mini-grids)
    c23 = (app[app["year"] == 2023]
           .pivot_table(index=["iso3", "country"], columns="sector",
                        values="Value", aggfunc="sum", fill_value=0.0))
    for s in SECTOR_ORDER:
        if s not in c23.columns:
            c23[s] = 0.0
    c23["total"] = c23[SECTOR_ORDER].sum(axis=1)
    c23["productive_share"] = c23["productive"] / c23["total"].replace(0, np.nan)
    c23["social_share"] = c23["social"] / c23["total"].replace(0, np.nan)
    c23 = c23[c23["total"] >= 1.0]  # >=1 MW for a meaningful share
    c23_out = c23.reset_index().round(3)
    c23_out.to_csv(TAB / "application_sector_country_2023.csv", index=False)

    # 3. sector contribution to world growth by period
    periods = [(2000, 2010), (2010, 2019), (2019, 2023)]
    rows = []
    for y0, y1 in periods:
        w0 = world.loc[y0] if y0 in world.index else None
        w1 = world.loc[y1] if y1 in world.index else None
        if w0 is None or w1 is None:
            continue
        for s in SECTOR_ORDER:
            rows.append({"period": f"{y0}-{y1}", "sector": s,
                         "delta_mw": round(float(w1[s] - w0[s]), 1)})
    gd = pd.DataFrame(rows)
    gd.to_csv(TAB / "sector_growth_decomposition.csv", index=False)

    # 4. figures
    # fig27 stacked area
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    ax.stackplot(world.index, [world[s].values / 1000 for s in SECTOR_ORDER],
                 labels=SECTOR_ORDER, colors=[SECTOR_COLOR[s] for s in SECTOR_ORDER],
                 alpha=0.9)
    ax.set_ylabel("off-grid solar capacity (GW)")
    ax.set_xlabel("year")
    ax.set_title("What off-grid solar MW do: application mix, 2000-2023")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig27_sector_stacked_world.png")
    fig.savefig(FIG / "fig27_sector_stacked_world.svg")
    plt.close(fig)

    # fig28 productive-use share ranking
    top = c23.sort_values("productive_share", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=200)
    ax.barh(top.index.get_level_values("country"), top["productive_share"] * 100,
            color="#E8A33D")
    ax.set_xlabel("productive-use share of solar application capacity (%)")
    ax.set_title("Top-20 countries: productive use (agriculture/industry/commercial), 2023")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig28_productive_share_countries.png")
    fig.savefig(FIG / "fig28_productive_share_countries.svg")
    plt.close(fig)

    # fig29 health+education ranking
    soc = c23.sort_values("social", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=200)
    ax.barh(soc.index.get_level_values("country"), soc["social"], color="#10B981")
    ax.set_xlabel("health + education + public water solar capacity (MW)")
    ax.set_title("Top-20 countries: social-infrastructure electrification, 2023")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig29_health_education_ranking.png")
    fig.savefig(FIG / "fig29_health_education_ranking.svg")
    plt.close(fig)

    # summary
    w23 = world.loc[2023]
    tot23 = float(w23.sum())
    growth_rows = []
    for y0, y1 in periods:
        if y0 in world.index and y1 in world.index:
            d = world.loc[y1] - world.loc[y0]
            tot_d = float(d.sum())
            for s in SECTOR_ORDER:
                growth_rows.append({"period": f"{y0}-{y1}", "sector": s,
                                    "share_of_growth_pct": round(float(d[s] / tot_d * 100), 1)
                                    if tot_d > 0 else np.nan})
    summary = {
        "module": "24_application_sectors",
        "world_2023_gw": {s: round(float(w23[s]) / 1000, 3) for s in SECTOR_ORDER},
        "world_2023_share_pct": {s: round(float(w23[s]) / tot23 * 100, 1) for s in SECTOR_ORDER},
        "growth_decomposition": growth_rows,
        "productive_top5_2023": [
            {"country": c, "share_pct": round(float(r["productive_share"]) * 100, 1),
             "productive_mw": round(float(r["productive"]), 1)}
            for c, r in c23.sort_values("productive_share", ascending=False).head(5).iterrows()
        ],
        "social_top5_2023": [
            {"country": c, "social_mw": round(float(r["social"]), 1)}
            for c, r in c23.sort_values("social", ascending=False).head(5).iterrows()
        ],
        "note": ("Solar applications only (lights, SHS, mini-grids, pumps, "
                 "Other off-grid solar PV of-which children); hydro/wind/biogas "
                 "are generation, not end-use, and are excluded."),
    }
    with open(TAB / "application_sector_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
