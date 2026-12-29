
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
14_multivintage.py — multi-source revision-history meta-science (v1 §2.3/§11.1.2 + v2 deep-dive 5, cross-institution delivery)
=============================================================================
v1 flagged "revision-history meta-science" as the most likely headline (#2). Only the single IRENA 2021→2024 channel existed before.
This module extends the revision history to **four source/vintage channels**, all from multi-version data genuinely available in this environment:

Channels
----
- Ch-IRENA        IRENA 2021 mirror vs 2024 extract (off-grid subset; from revision.py)
- Ch-EMBER-ARCH   EMBER 2022 archive vs 2022 refresh (same-year OWID snapshot refresh — archiving is itself a revision event)
- Ch-EMBER-CUR    EMBER 2022 vs RePipeline's current Ember series (2022→2026 vintage drift)
- Ch-BP           BP energy mix 2020 vs 2021 (annual vintage revision)

Per-channel metrics
----------
- per-cell revision rate R = |new−old|/old (positive starts)
- share of non-zero cells revised (benchmarked against Hoesly & Smith 2018's UN energy baselines 70%/26%/13%)
- LogNormal fit (μ, σ); between-channel differences must be interpreted with scope, year windows and provenance in view

Outputs
----
tables/multivintage_revision_rates.csv   per-cell four-channel revision long table
tables/multivintage_summary.csv          channel summary + Hoesly–Smith benchmark comparison
figures/fig21_multivintage_revision.png  channel comparison figure
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC
import revision as R

EXT = CC.RAW.parent / "external" / "owid-extract" / "owid-datasets-master" / "datasets"
T, P = CC.TABLES, CC.PROCESSED
warnings.filterwarnings("ignore")

# comparable renewable technology columns (present in every vintage)
EMBER_TECHS = ["Electricity from solar (TWh)", "Electricity from wind (TWh)",
               "Electricity from hydro (TWh)", "Electricity from bioenergy (TWh)"]
BP_TECHS = ["Solar (TWh – sub method)", "Wind (TWh – sub method)",
            "Hydro (TWh – sub method)", "Renewables (TWh – sub method)"]
B_TECH_MAP = {"solar_pv": "Electricity from solar (TWh)",
              "wind": "Electricity from wind (TWh)",
              "hydropower": "Electricity from hydro (TWh)",
              "bioenergy": "Electricity from bioenergy (TWh)"}


def _rate_pair(old: pd.DataFrame, new: pd.DataFrame, cols: list[str],
               channel: str, tech_map: dict | None = None) -> pd.DataFrame:
    """Align (entity, year) × cols and compute revision rates. tech_map: column name → unified technology name."""
    tm = tech_map or {c: c for c in cols}
    o = old[["Entity", "Year"] + cols].melt(
        id_vars=["Entity", "Year"], value_vars=cols, var_name="col", value_name="old")
    n = new[["Entity", "Year"] + cols].melt(
        id_vars=["Entity", "Year"], var_name="col", value_name="new")
    m = o.merge(n, on=["Entity", "Year", "col"], how="inner")
    m["technology"] = m["col"].map(tm)
    m["value_old"] = pd.to_numeric(m["old"], errors="coerce")
    m["value_new"] = pd.to_numeric(m["new"], errors="coerce")
    m = m.dropna(subset=["value_old", "value_new"])
    m = m[(m["value_old"] > 0) & (m["value_new"] > 0)]
    m["revision_rate"] = (m["value_new"] - m["value_old"]).abs() / m["value_old"]
    m["channel"] = channel
    return m[["channel", "Entity", "Year", "technology",
              "value_old", "value_new", "revision_rate"]]


def channel_ember_archive() -> pd.DataFrame:
    """Load the Ember/BP 2022-archive electricity-mix channel."""
    a = pd.read_csv(EXT / "Electricity mix from BP & EMBER (2022) - archive"
                    / "Electricity mix from BP & EMBER (2022) - archive.csv")
    b = pd.read_csv(EXT / "Electricity mix from BP & EMBER (2022)"
                    / "Electricity mix from BP & EMBER (2022).csv")
    return _rate_pair(a, b, EMBER_TECHS, "Ember 2022 archive→refresh")


def channel_ember_current() -> pd.DataFrame:
    """Ember 2022 vintage vs RePipeline's current Ember series (column/scope differences, custom alignment)."""
    old = pd.read_csv(EXT / "Electricity mix from BP & EMBER (2022)"
                      / "Electricity mix from BP & EMBER (2022).csv")
    bgen = pd.read_parquet(CC.B_PROCESSED / "generation_long.parquet")
    cur = (bgen.pivot_table(index=["entity", "year"], columns="technology",
                            values="generation_twh", aggfunc="sum").reset_index())
    col_map = {"solar_pv": "Electricity from solar (TWh)",
               "wind": "Electricity from wind (TWh)",
               "hydropower": "Electricity from hydro (TWh)",
               "bioenergy": "Electricity from bioenergy (TWh)"}
    cur = cur.rename(columns={k: v for k, v in col_map.items() if k in cur.columns})
    cur = cur.rename(columns={"entity": "Entity", "year": "Year"})
    techs = [c for c in col_map.values() if c in cur.columns]
    if not techs:
        return pd.DataFrame()
    o = old[["Entity", "Year"] + techs].melt(
        id_vars=["Entity", "Year"], value_vars=techs, var_name="technology", value_name="value_old")
    n = cur[["Entity", "Year"] + techs].melt(
        id_vars=["Entity", "Year"], value_vars=techs, var_name="technology", value_name="value_new")
    m = o.merge(n, on=["Entity", "Year", "technology"], how="inner")
    m["value_old"] = pd.to_numeric(m["value_old"], errors="coerce")
    m["value_new"] = pd.to_numeric(m["value_new"], errors="coerce")
    m = m.dropna(subset=["value_old", "value_new"])
    m = m[(m["value_old"] > 0) & (m["value_new"] > 0)]
    m["revision_rate"] = (m["value_new"] - m["value_old"]).abs() / m["value_old"]
    m["channel"] = "Ember 2022→current(2026)"
    return m[["channel", "Entity", "Year", "technology",
              "value_old", "value_new", "revision_rate"]]


def channel_bp() -> pd.DataFrame:
    """Load the BP 2020 energy-mix channel."""
    a = pd.read_csv(EXT / "Energy mix from BP (2020)" / "Energy mix from BP (2020).csv")
    b = pd.read_csv(EXT / "Energy mix from BP (2021)" / "Energy mix from BP (2021).csv")
    cols = [c for c in BP_TECHS if c in a.columns and c in b.columns]
    tm = {c: c.split(" (")[0] for c in cols}
    return _rate_pair(a, b, cols, "BP 2020→2021", tech_map=tm)


def channel_irena() -> pd.DataFrame:
    """Load the IRENA revision-rate channel."""
    cells = R.compute_revision_rates()
    rev = cells[cells["revision_class"] == "revised"].copy()
    rev = rev[rev["cap_2021"] > R.EPS]
    out = pd.DataFrame({
        "channel": "IRENA 2021→2024 (off-grid)",
        "Entity": rev["irena_name"].values,
        "Year": rev["year"].astype(int).values,
        "technology": rev["tech_family"].values,
        "value_old": rev["cap_2021"].values,
        "value_new": rev["cap_2024"].values,
        "revision_rate": rev["revision_rate"].abs().values,
    })
    return out.dropna()


def hoesly_smith_benchmark() -> pd.DataFrame:
    """Hoesly & Smith 2018 benchmark: ~70% of non-zero UN energy data points revised within one year, 26% within two, 13% within three.

    This study's comparable construct: between adjacent vintages of the same channel, the share of non-zero cells touched (any non-zero revision).
    """
    return pd.DataFrame([
        {"benchmark": "Hoesly & Smith 2018 (UN energy, annual)", "share_revised_1yr": 0.70,
         "share_revised_2yr": 0.26, "share_revised_3yr": 0.13},
    ])


def summarize(channels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise the multi-vintage channels into one comparison table."""
    rows = []
    for name, df in channels.items():
        if not len(df):
            continue
        r = df["revision_rate"].values
        r_nz = r[r > 1e-9]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s, loc, scale = stats.lognorm.fit(r_nz, floc=0) if len(r_nz) > 30 else (np.nan, np.nan, np.nan)
        rows.append({
            "channel": name,
            "n_cells": len(df),
            "median_R": float(np.median(r)),
            "mean_R": float(np.mean(r)),
            "share_revised_any": float((r > 1e-9).mean()),
            "share_revised_gt5pct": float((r > 0.05).mean()),
            "lognorm_mu": float(np.log(scale)) if np.isfinite(scale) else np.nan,
            "lognorm_sigma": float(s) if np.isfinite(s) else np.nan,
        })
    return pd.DataFrame(rows)


def make_figure(summary: pd.DataFrame, channels: dict) -> None:
    """Render the multi-vintage comparison figure."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    order = summary.sort_values("median_R")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    axes[0].barh(order["channel"], order["median_R"] * 100, color="#2D7FF9")
    for i, v in enumerate(order["median_R"] * 100):
        axes[0].text(v, i, f" {v:.1f}%", va="center", fontsize=8)
    axes[0].set_xlabel("Median revision rate (%)")
    axes[0].set_title("Median revision magnitude by channel", fontsize=10)
    axes[1].barh(order["channel"], order["share_revised_gt5pct"] * 100, color="#F59E0B")
    axes[1].axvline(70, color="k", ls="--", lw=1, label="Hoesly-Smith 1-year benchmark 70%")
    for i, v in enumerate(order["share_revised_gt5pct"] * 100):
        axes[1].text(v, i, f" {v:.0f}%", va="center", fontsize=8)
    axes[1].set_xlabel("Share of cells revised >5% (%)")
    axes[1].set_title("Revision density (vs Hoesly-Smith)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CC.FIGURES / "fig21_multivintage_revision.png", bbox_inches="tight")
    fig.savefig(CC.FIGURES / "fig21_multivintage_revision.svg", bbox_inches="tight")
    plt.close(fig)
    print("    saved fig21_multivintage_revision")


def main() -> int:
    """Run the multi-vintage stage."""
    print("=" * 78)
    print("OffGrid-SDG7 | 14_multivintage - multi-source revision meta-science (four channels)")
    print("=" * 78)
    channels = {}
    try:
        channels["IRENA 2021→2024 (off-grid)"] = channel_irena()
    except Exception as e:
        print("  IRENA channel failed:", e)
    try:
        channels["Ember 2022 archive→refresh"] = channel_ember_archive()
    except Exception as e:
        print("  Ember archive channel failed:", e)
    try:
        channels["Ember 2022→current(2026)"] = channel_ember_current()
    except Exception as e:
        print("  Ember current channel failed:", e)
    try:
        channels["BP 2020→2021"] = channel_bp()
    except Exception as e:
        print("  BP channel failed:", e)

    for k, v in channels.items():
        print(f"  {k:32s} {len(v)} non-zero cells")

    allf = pd.concat(channels.values(), ignore_index=True)
    allf.to_csv(T / "multivintage_revision_rates.csv", index=False)
    summary = summarize(channels)
    bench = hoesly_smith_benchmark()
    summary.to_csv(T / "multivintage_summary.csv", index=False)
    bench.to_csv(T / "multivintage_benchmark.csv", index=False)

    print("\n  channel summary (revision rate R = |new−old|/old):")
    for _, r in summary.iterrows():
        print(f"    {r['channel']:34s} n={int(r['n_cells']):6d} median R={r['median_R']:7.1%} "
              f">5% share={r['share_revised_gt5pct']:6.1%} "
              f"LogN μ={r['lognorm_mu']:.2f} σ={r['lognorm_sigma']:.2f}")
    print(f"\n  Hoesly & Smith (2018) benchmark: UN energy data annual revision rates ≈ 70%/26%/13% (1/2/3 years)")
    print("  → this study's channels are adjacent-vintage constructs, different from the annual benchmark; "
          "differences are descriptive comparisons only and cannot be interpreted directly as institutional culture")
    if len(summary):
        make_figure(summary, channels)
    CC.write_sidecar("multivintage_summary.csv",
                     ["adjacent-vintage revision rates for four source/vintage channels: IRENA (2021→2024),"
                      "Ember(archive→refresh), Ember(2022→2026), BP(2020→2021)",
                      "per-cell R = |new−old|/old (positive starts); LogNormal fit μ, σ",
                      "benchmarked against the Hoesly & Smith (2018) UN energy revision baselines"],
                    "multi-source revision-history meta-science",
                    ["irena_2021_clean.parquet", "offgrid_renewable_capacity_panel.parquet",
                     "data/external/owid-extract (OWID datasets old vintage)",
                     "../B/data/processed/generation_long.parquet"],
                    ["multivintage_revision_rates.csv", "multivintage_summary.csv",
                     "multivintage_benchmark.csv", "fig21_multivintage_revision"],
                    extra={"irena_2024_offgrid_scope": CC.OFFGRID_PANEL_SCOPE,
                           "irena_2021_scope": "generic_cross_vintage_comparator"})
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
