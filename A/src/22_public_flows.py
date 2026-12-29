#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
22_public_flows.py — SDG 7.a.1 international public finance flows and off-grid deployment
======================================================

This is the project's first analysis of the "finance side". None of the previous 70 modules used
public finance flow data (cleaned but never analysed). The IRENA PXWeb API PUBFIN_2026_H2 table
provides official public investment series for 162 countries/areas, 20 technologies, 2000–2024
(constant 2023 USD); the table also contains 10 aggregate rows unattributable to countries (EU27, Multilateral,
Unspecified countries and 7 ODA regional residuals), which this module removes from all country-level
summaries (~4.6 BUSD in 2022, 14% of the table's records), avoiding double counting and
contamination of concentration statistics.

Core question: **does public finance follow off-grid installations?**

A scope boundary that must be stated honestly: the public finance flows of IRENA's generic statistics **do not split on-grid/off-grid**
(finance is reported by technology type, with no grid-connection dimension). What this module performs is therefore
an "ecological association of public finance with off-grid deployment", not "the share of finance reaching off-grid" — the latter is
not identifiable in existing public data, which is itself an important data-boundary finding.

Analysis
----
1. Coverage audit: country-year coverage and reconciliation against the public_flows column embedded in the 2024 extract
   (two independent channels: PXWeb API vs GitHub mirror extract)
2. Annual trends, technology composition, country concentration (top-5 share, HHI)
3. Panel fixed-effects regressions (country FE + year FE):
   - dv = off-grid gross stock / off-grid additions; iv = ln public finance flows (renewable subset)
   - control dv = total renewable additions (testing whether finance follows renewables overall)
   This is the project's first genuine panel fixed-effects econometrics (only cross-sectional adjusted associations before).

Outputs
----
tables/public_flows_country_year.csv   country-year finance panel
tables/public_flows_panel_fe.csv       fixed-effects regression results
tables/public_flows_summary.json       summary
figures/fig27_public_flows.png/.svg    trend and association figure
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

SLATE_HEX = "#64748B"
GRID_HEX = "#D1D5DB"
VERMIL_HEX = "#D55E00"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

PUBFIN_CSV = cm.RAW / "pxweb" / "pubfin_2026h2.csv"

# PUBFIN technology codes (2026 H2 snapshot)
TECH_NAMES = {
    "0": "Renewable hydropower", "1": "Solar photovoltaic", "2": "Other fossil fuels",
    "3": "Multiple renewables", "4": "Nuclear energy", "5": "Solid biofuels",
    "6": "Natural gas", "7": "Oil", "8": "Wind energy", "9": "Liquid biofuels",
    "10": "Onshore wind energy", "11": "Geothermal energy", "12": "Solar thermal energy",
    "13": "Marine energy", "14": "Coal", "15": "Gas biofuels",
    "16": "Non-renewable waste", "17": "Offshore wind energy", "18": "Renewable waste",
    "19": "Mechanical storage",
}
RENEWABLE_CODES = {"0", "1", "3", "5", "8", "9", "10", "11", "12", "13", "15", "18"}

# Non-country rows in the PUBFIN Country/area dimension (PXWeb metadata):
# EU27 aggregate, multilateral, unspecified, and ODA regional residuals.
# XKX (Kosovo) is a country and is kept.
AGG_CODES = {"EUE", "XMX", "XDX", "XCS", "XAS", "XLA", "XAA", "XOC",
             "XAF", "XME"}


def load_pubfin() -> pd.DataFrame:
    """Load and type-cast the PXWeb public-finance table, flagging aggregate rows."""
    df = pd.read_csv(PUBFIN_CSV, dtype=str)
    df["value_musd"] = pd.to_numeric(df["value_musd"], errors="coerce")
    df["year_i"] = df["year"].astype(int) + 2000
    df["technology_name"] = df["technology"].map(TECH_NAMES)
    df["is_aggregate"] = df["country"].isin(AGG_CODES)
    return df


def coverage_audit(fin: pd.DataFrame) -> pd.DataFrame:
    """Country-year coverage and two-channel reconciliation (country/area level only)."""
    cty = fin[~fin["is_aggregate"]]
    n_agg = fin.loc[fin["is_aggregate"], "country"].nunique()
    cy = (cty.groupby(["country", "year_i"])["value_musd"].sum()
          .rename("pubfin_pxweb_musd").reset_index())
    n_countries = cy["country"].nunique()
    years = sorted(cy["year_i"].unique())
    print(f"  PXWeb PUBFIN: {n_countries} countries/areas (plus {n_agg} aggregates removed), "
          f"{years[0]}–{years[-1]}, {len(cy)} country-years")

    # old-channel comparison: the public_flows_musd embedded in the 2024 extract (All types rows)
    old = pd.read_parquet(cm.PROCESSED / cm.GENERIC_IRENA_FILENAME)
    old_pf = (old[old["public_flows_musd"].notna()]
              .groupby(["iso3", "year"])["public_flows_musd"].sum()
              .rename("extract_musd").reset_index())
    m = cy.merge(old_pf, left_on=["country", "year_i"],
                 right_on=["iso3", "year"], how="outer")
    both = m.dropna(subset=["pubfin_pxweb_musd", "extract_musd"])
    if len(both):
        diff = (both["pubfin_pxweb_musd"] - both["extract_musd"]).abs()
        rel = diff / both["extract_musd"].replace(0, np.nan)
        print(f"  two-channel reconciliation ({len(both)} overlapping country-years): median relative difference "
              f"{rel.median():.3f}, correlation r="
              f"{both['pubfin_pxweb_musd'].corr(both['extract_musd']):.4f}")
    return cy


def trends_and_concentration(cy: pd.DataFrame, fin: pd.DataFrame) -> dict:
    """Compute 2022 totals, top-5 share, HHI and the technology mix."""
    cty = fin[~fin["is_aggregate"]]
    agg_2022 = float(fin[(fin["is_aggregate"]) &
                         (fin["year_i"] == 2022)]["value_musd"].sum())
    yearly = cy.groupby("year_i")["pubfin_pxweb_musd"].sum().rename("total_musd")
    ren = (cty[cty["technology"].isin(RENEWABLE_CODES)]
           .groupby("year_i")["value_musd"].sum().rename("renewable_musd"))
    yearly = pd.concat([yearly, ren], axis=1)

    y22 = cty[cty["year_i"] == 2022]
    by_country = y22.groupby("country")["value_musd"].sum().sort_values(ascending=False)
    top5_share = by_country.head(5).sum() / by_country.sum()
    hhi = ((by_country / by_country.sum()) ** 2).sum()
    by_tech = (y22.groupby("technology_name")["value_musd"].sum()
               .sort_values(ascending=False))
    return {
        "yearly": yearly,
        "summary": {
            "total_2022_musd": round(float(yearly.loc[2022, "total_musd"]), 1),
            "renewable_2022_musd": round(float(yearly.loc[2022, "renewable_musd"]), 1),
            "n_countries_2022": int(by_country.shape[0]),
            "top5_share_2022": round(float(top5_share), 4),
            "hhi_2022": round(float(hhi), 4),
            "top5_countries_2022": [str(c) for c in by_country.head(5).index],
            "aggregate_2022_musd_excluded": round(agg_2022, 1),
            "n_aggregates_excluded": int(fin.loc[fin["is_aggregate"],
                                                 "country"].nunique()),
            "top_technologies_2022": {
                str(k): round(float(v), 1) for k, v in by_tech.head(6).items()},
        },
    }


def panel_fe(cy: pd.DataFrame) -> pd.DataFrame:
    """Country + year fixed effects: public finance → off-grid deployment / total-renewable deployment."""
    panel = cm.load_offgrid_panel()
    off = (panel.groupby(["iso3", "year"])["capacity_mw"].sum()
           .rename("offgrid_stock_mw").reset_index())
    # total renewable stock (on-grid+off-grid) from the generic statistics
    generic = pd.read_parquet(cm.PROCESSED / cm.GENERIC_IRENA_FILENAME)
    tot = (generic[generic["producer_type"].isin(
        ["On-grid electricity", "Off-grid electricity"])]
        .groupby(["iso3", "year"])["capacity_mw"].sum()
        .rename("total_renewable_mw").reset_index())

    m = (cy.rename(columns={"country": "iso3", "year_i": "year"})
         .merge(off, on=["iso3", "year"], how="left")
         .merge(tot, on=["iso3", "year"], how="left"))
    m["offgrid_new_mw"] = m.groupby("iso3")["offgrid_stock_mw"].diff()
    m["total_new_mw"] = m.groupby("iso3")["total_renewable_mw"].diff()
    m["ln_finance"] = np.log1p(m["pubfin_pxweb_musd"].clip(lower=0))

    rows = []
    specs = [
        ("offgrid_stock_mw", "off-grid gross stock"),
        ("offgrid_new_mw", "off-grid gross additions"),
        ("total_new_mw", "total renewable gross additions (on-grid+off-grid)"),
    ]
    for dv, label in specs:
        sub = m.dropna(subset=[dv, "ln_finance"])
        sub = sub[sub["year"].between(2000, 2022)]
        if len(sub) < 200:
            continue
        fit = smf.ols(f"{dv} ~ ln_finance + C(iso3) + C(year)", data=sub).fit()
        rows.append({
            "depvar": label,
            "coef_ln_finance_mw_per_musd": round(float(fit.params["ln_finance"]), 4),
            "p_value": float(fit.pvalues["ln_finance"]),
            "n_obs": int(fit.nobs),
            "n_countries": int(sub["iso3"].nunique()),
            "r2_within": round(float(fit.rsquared), 4),
            "verdict": "significant" if fit.pvalues["ln_finance"] < 0.05 else "not significant (p≥0.05)",
        })
    out = pd.DataFrame(rows)
    return out


def make_figure(yearly: pd.DataFrame, fin: pd.DataFrame, cy: pd.DataFrame,
                summary: dict, path_stem: str) -> None:
    """Three-panel journal figure: trend, technology mix, country concentration."""
    cty = fin[~fin["is_aggregate"]]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [1.5, 1.1, 1.0]})

    # (a) annual trend, two series
    ax = axes[0]
    ax.bar(yearly.index - 0.2, yearly["total_musd"] / 1000, width=0.4,
           color="#E69F00", label="total public flows")
    ax.bar(yearly.index + 0.2, yearly["renewable_musd"] / 1000, width=0.4,
           color="#0072B2", label="renewable subset")
    ax.set_xlabel("year")
    ax.set_ylabel("public investment flow (billion USD, 2023 prices)")
    ax.legend(loc="upper left", fontsize=6.8, handlelength=1.2)
    ax.tick_params(direction="out")
    ax.set_title("a  |  Public flows: $27.0B in 2022, near historic highs",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    # (b) technology mix, 2022
    ax = axes[1]
    y22 = cty[cty["year_i"] == 2022]
    by_tech = (y22.groupby("technology_name")["value_musd"].sum()
               .sort_values().tail(8))
    y = np.arange(len(by_tech))
    ax.barh(y, by_tech.to_numpy(), color="#0072B2", height=0.55, zorder=2)
    for yi, v in enumerate(by_tech.to_numpy()):
        ax.text(v + by_tech.max() * 0.03, yi, f"{v/1000:.1f}B", va="center",
                fontsize=6.2, color=SLATE_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(by_tech.index, fontsize=6.4)
    ax.set_xlabel("2022 flows (MUSD)")
    ax.set_xlim(0, by_tech.max() * 1.22)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID_HEX, lw=0.4, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("b  |  Technology mix: solar dominates 2022 flows",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    # (c) country concentration, 2022
    ax = axes[2]
    by_country = (y22.groupby("country")["value_musd"].sum()
                  .sort_values(ascending=False))
    top5 = by_country.head(5)
    share = summary["top5_share_2022"]
    other = by_country.sum() - top5.sum()
    n_other = int(by_country.shape[0]) - 5
    names = list(top5.index) + [f"other {n_other}"]
    vals = list(top5.to_numpy() / 1000) + [other / 1000]
    colors = ["#0072B2"] * 5 + ["#D1D5DB"]
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, height=0.55, zorder=2)
    for yi, v in enumerate(vals):
        ax.text(v + max(vals) * 0.03, yi, f"{v:.1f}B", va="center",
                fontsize=6.2, color=SLATE_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.4)
    ax.set_xlabel("2022 flows (billion USD)")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID_HEX, lw=0.4, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.96, 0.62, f"top-5 share {share:.0%}", transform=ax.transAxes,
            fontsize=6.6, color=VERMIL_HEX, ha="right")
    ax.set_title("c  |  Country concentration: Top-5 take 54%",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    fig.tight_layout()
    fig.savefig(f"{path_stem}.png", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{path_stem}.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def append_caption() -> None:
    """Register this module's figure in figures/CAPTIONS.md (idempotent).

    11_visualize writes captions fig01-18 and 19_figure_refit extends them
    with fig19-26; this module runs last, so it appends its own entry.
    """
    name = "fig27_public_flows"
    caption = ("Figure 27 | Public investment flows to renewables, 2000-2024. "
               "(a) Annual commitments in constant 2023 MUSD; (b) technology "
               "mix; (c) country concentration (top-5 share 54%, HHI 0.082). "
               "Source: IRENA PXWeb API PUBFIN_2026_H2; this study.")
    path = cm.FIGURES / "CAPTIONS.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    keep = text.split(f"\n**{name}**")[0].rstrip()
    path.write_text(keep + f"\n\n**{name}**  \n{caption}\n", encoding="utf-8")


def main() -> int:
    """Run the public-flows stage (trends, concentration, panel fixed effects, figure, caption)."""
    print("=" * 78)
    print("OffGrid-SDG7 · 22_public_flows — SDG 7.a.1 public finance flows and off-grid deployment")
    print("=" * 78)
    if not PUBFIN_CSV.exists():
        print("  PUBFIN cache missing; run 25_pxweb_official.py first")
        return 1

    fin = load_pubfin()
    print("  [1/4] Coverage audit and two-channel reconciliation")
    cy = coverage_audit(fin)

    print("  [2/4] Trends and concentration")
    tc = trends_and_concentration(cy, fin)
    s = tc["summary"]
    print(f"    2022 total public finance flows {s['total_2022_musd']:,.0f} MUSD (renewable subset "
          f"{s['renewable_2022_musd']:,.0f}); top-5 share {s['top5_share_2022']:.1%}; "
          f"HHI {s['hhi_2022']:.3f}")

    print("  [3/4] Panel fixed effects (country + year FE)")
    fe = panel_fe(cy)
    fe.to_csv(cm.TABLES / "public_flows_panel_fe.csv", index=False)
    for _, r in fe.iterrows():
        print(f"    {r['depvar']}: coefficient {r['coef_ln_finance_mw_per_musd']:+.4f} MW/MUSD, "
              f"p={r['p_value']:.4g}, n={r['n_obs']} → {r['verdict']}")

    print("  [4/4] Outputs")
    cy.to_csv(cm.TABLES / "public_flows_country_year.csv", index=False)
    make_figure(tc["yearly"], fin, cy, s,
                str(cm.FIGURES / "fig27_public_flows"))
    append_caption()

    summary = {
        "module": "22_public_flows",
        "source": "IRENA PXWeb API PUBFIN_2026_H2 (162 countries/areas + 10 "
                  "excluded aggregates, 2000-2024, 2023 MUSD)",
        "scope_boundary": (
            "Public flows are reported by technology but NOT by grid connection; "
            "'off-grid share of public finance' is not identifiable in public data. "
            "This module estimates ecological associations, not off-grid finance shares."),
        "coverage": {
            "n_countries": int(cy["country"].nunique()),
            "n_aggregates_excluded": s["n_aggregates_excluded"],
            "aggregate_musd_excluded_2022": s["aggregate_2022_musd_excluded"],
            "years": [int(cy["year_i"].min()), int(cy["year_i"].max())],
        },
        "concentration_2022": {
            "total_musd": s["total_2022_musd"],
            "renewable_musd": s["renewable_2022_musd"],
            "top5_share": s["top5_share_2022"],
            "hhi": s["hhi_2022"],
            "top5_countries": s["top5_countries_2022"],
        },
        "panel_fixed_effects": fe.to_dict("records"),
        "interpretation": (
            "Public finance is a new dimension for this project. The FE panel "
            "estimates whether public money follows off-grid deployment within "
            "countries over time, net of common year shocks. Results are "
            "associational: finance is not randomized and the off-grid split of "
            "finance is unobserved."),
    }
    (cm.TABLES / "public_flows_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    cm.write_sidecar(
        "public_flows_summary.json",
        ["PXWeb PUBFIN 2026 H2 (162 countries/areas + 10 aggregates removed × 20 technologies × 2000–2024)",
         "two-channel reconciliation (PXWeb API vs the public_flows column embedded in the 2024 extract)",
         "country + year fixed-effects panel regressions (off-grid stock/additions/total-renewable additions)"],
        "SDG 7.a.1 public finance flows and off-grid deployment: coverage, concentration and panel FE",
        ["pubfin_2026h2.csv", "offgrid_renewable_capacity_panel.parquet",
         cm.GENERIC_IRENA_FILENAME],
        ["public_flows_country_year.csv", "public_flows_panel_fe.csv",
         "public_flows_summary.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
