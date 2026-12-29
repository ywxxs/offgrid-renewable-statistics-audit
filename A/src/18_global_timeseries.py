
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
18_global_timeseries.py — Reporting-country CI time series and 2030 baseline bootstrap
=====================================================================================

- yearly reporting-country totals = sampled aggregation across countries (lineage-corrected per-country σ)
- 2024–2030 uses a bootstrap of 2015–2022 historical growth rates
- only compares the baseline pathway with the COP28 target; never claims the target is mathematically unreachable
- the reporting-country scope is not a complete global total

Outputs
----
tables/global_timeseries_ci.csv     yearly global total/per-capita + 95% CI
tables/global_2030_scenarios.csv    2030 scenario comparison
figures/fig26_global_timeseries.png global CI time series + target line
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

T, P, F = CC.TABLES, CC.PROCESSED, CC.FIGURES
warnings.filterwarnings("ignore")
RNG = np.random.default_rng(2030)
COP28_TARGET_GW = 11000.0
B = 3000


def build_series() -> pd.DataFrame:
    """Yearly global aggregation (lineage-corrected per-country σ sampling)."""
    fl = pd.read_csv(T / "fusion_lineage.csv")
    pop = pd.read_csv(T / "multi_source_wide.csv")[["iso3", "year", "population"]]
    d = fl.merge(pop, on=["iso3", "year"], how="left")
    rows = []
    for year in sorted(d["year"].unique()):
        dy = d[d["year"] == year].dropna(subset=["population"])
        dy = dy[dy["population"] > 0]
        if len(dy) < 50:
            continue
        cap = (dy["fused_lineage_wc"] * dy["population"] / 1e6).to_numpy(dtype=float)
        s = dy["sigma_log_capacity"].to_numpy(dtype=float)
        world_pop = float(dy["population"].sum())
        totals = np.zeros(B)
        reg_codes, reg_names = pd.factorize(dy["region"])
        region_shocks = RNG.normal(0, 0.02, size=(len(reg_names), B))
        vintage_shock = RNG.normal(0, 0.01, size=(1, B))
        for start in range(0, len(cap), 80):
            ch = np.arange(start, min(start + 80, len(cap)))
            country_noise = RNG.normal(
                0, np.maximum(s[ch, None], 1e-4), size=(len(ch), B))
            draws = cap[ch, None] * np.exp(
                country_noise + region_shocks[reg_codes[ch], :] + vintage_shock)
            totals += draws.sum(axis=0)
        rows.append({
            "year": int(year),
            "n_countries": len(dy),
            "global_cap_gw": float(cap.sum() / 1000),
            "ci_low_gw": float(np.percentile(totals, 2.5) / 1000),
            "ci_high_gw": float(np.percentile(totals, 97.5) / 1000),
            "world_pop": world_pop,
            "percapita_wc": float(cap.sum() * 1e6 / world_pop),
            "pc_low": float(np.percentile(totals, 2.5) * 1e6 / world_pop),
            "pc_high": float(np.percentile(totals, 97.5) * 1e6 / world_pop),
        })
    return pd.DataFrame(rows)


def scenarios(ts: pd.DataFrame):
    """Bootstrap historical growth paths; do not call the target impossible."""
    base = ts[ts["year"] == 2022]
    if not len(base):
        return pd.DataFrame(), np.nan, np.nan, np.nan
    b22 = float(base["global_cap_gw"].iloc[0])
    hist = ts[(ts["year"] >= 2015) & (ts["year"] <= 2022)].sort_values("year")
    if len(hist) < 3:
        return pd.DataFrame(), np.nan, np.nan, np.nan
    growth = np.diff(np.log(hist["global_cap_gw"].clip(lower=1e-9).to_numpy()))
    rng = np.random.default_rng(2030)
    draws = np.exp(rng.choice(growth, size=(10000, 8), replace=True).sum(axis=1))
    proj_draws = b22 * draws
    proj = float(np.median(proj_draws))
    lo, hi = np.percentile(proj_draws, [2.5, 97.5])
    cagr = float(np.exp(np.mean(growth)) - 1)
    rows = [
        {"scenario": "Historical-growth bootstrap (2015-2022)",
         "cap_2030_gw": proj, "ci_low_gw": float(lo), "ci_high_gw": float(hi),
         "vs_cop28_target": proj - COP28_TARGET_GW,
         "target_above_95pct": bool(COP28_TARGET_GW > hi)},
        {"scenario": "COP28 target (11,000 GW)",
         "cap_2030_gw": COP28_TARGET_GW, "ci_low_gw": np.nan, "ci_high_gw": np.nan,
         "vs_cop28_target": 0.0, "target_above_95pct": False},
    ]
    out = pd.DataFrame(rows)
    out["gap_pct"] = (COP28_TARGET_GW - proj) / proj
    return out, cagr, float((hi - lo) / (2 * 1.96 * proj)), proj


def make_figure(ts: pd.DataFrame, scen, cagr, cum, proj) -> None:
    """Render the global time-series figure (history, growth scenarios, cumulative additions)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.fill_between(ts["year"], ts["ci_low_gw"], ts["ci_high_gw"],
                    alpha=0.3, color="#0072B2", label="95% CI (lineage-corrected)")
    ax.plot(ts["year"], ts["global_cap_gw"], color="#0072B2", lw=1.8,
            label="Reporting-country renewable capacity (observed)")
    # extrapolation
    tail = ts[ts["year"] <= 2022]
    yr = np.array([2022, 2030])
    ax.plot(yr, [float(tail[tail["year"] == 2022]["global_cap_gw"].iloc[0]), proj],
            ls="--", color="#E69F00", lw=1.8,
            label="Historical-growth bootstrap (2015-2022)")
    row = scen.iloc[0]
    ax.fill_between(yr,
                    [float(tail[tail["year"] == 2022]["global_cap_gw"].iloc[0]),
                     float(row["ci_low_gw"])],
                    [float(tail[tail["year"] == 2022]["global_cap_gw"].iloc[0]),
                     float(row["ci_high_gw"])],
                    alpha=0.25, color="#E69F00")
    ax.axhline(COP28_TARGET_GW, color="#D55E00", lw=1.6,
               label="COP28 2030 target 11,000 GW")
    ax.scatter([2022], [float(tail[tail["year"] == 2022]["global_cap_gw"].iloc[0])],
               s=42, color="#0072B2", zorder=5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Reporting-country renewable capacity (GW)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Reporting-country trajectory vs COP28 target: baseline bootstrap", fontsize=11)
    fig.savefig(F / "fig26_global_timeseries.png", bbox_inches="tight")
    fig.savefig(F / "fig26_global_timeseries.svg", bbox_inches="tight")
    plt.close(fig)
    print("    saved fig26_global_timeseries")


def main() -> int:
    """Run the global time-series stage."""
    print("=" * 78)
    print("OffGrid-SDG7 | 18_global_timeseries - global CI time series vs the 2030 target")
    print("=" * 78)
    ts = build_series()
    ts.to_csv(T / "global_timeseries_ci.csv", index=False)
    print(f"  time series: {len(ts)} years ({int(ts['year'].min())}–{int(ts['year'].max())}), "
          f"{int(ts['n_countries'].min())}–{int(ts['n_countries'].max())} countries sampled per year")
    scen, cagr, cum, proj = scenarios(ts)
    scen.to_csv(T / "global_2030_scenarios.csv", index=False)
    b22 = float(ts[ts["year"] == 2022]["global_cap_gw"].iloc[0])
    print(f"  2022 reporting-country baseline: {b22:,.0f} GW; 2015–2022 CAGR = {cagr:.2%}")
    print(f"  historical-growth bootstrap 2030: {proj:,.0f} GW "
          f"[{scen.iloc[0]['ci_low_gw']:,.0f}, {scen.iloc[0]['ci_high_gw']:,.0f}]")
    print(f"  the COP28 target of 11,000 GW exceeds the baseline median by {COP28_TARGET_GW - proj:+,.0f} GW;"
          f"target_above_95pct={bool(scen.iloc[0]['target_above_95pct'])}")
    print("  → this is a comparison of a baseline pathway with the target; the target is not called mathematically unreachable.")
    make_figure(ts, scen, cagr, cum, proj)
    CC.write_sidecar("global_timeseries_ci.csv",
                     ["yearly reporting-country aggregate CI (lineage-corrected per-country σ sampling)",
                      "2030 historical-growth bootstrap (resampled 2015–2022 growth rates)",
                      "against the COP28 11,000 GW target: a baseline-pathway comparison only"],
                    "Global CI time series and the 2030 target",
                    ["fusion_lineage.csv", "multi_source_wide.csv"],
                    ["global_timeseries_ci.csv", "global_2030_scenarios.csv",
                     "fig26_global_timeseries"])
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
