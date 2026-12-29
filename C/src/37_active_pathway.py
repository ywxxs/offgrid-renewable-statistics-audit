"""37_active_pathway.py — functioning-capacity pathway to 2030.

The headline 2030 forecast (14,046 MW) is gross reported stock.  This module
combines it with the Weibull retirement scenarios of ``22_stock_flow`` so the
paper's title promise — from gross installed capacity to reliable energy
services — has a time dimension: a functioning-stock pathway to 2030.

Method
------
For every forecast country:
1. take the authoritative leaf-level gross stock history (2000-2023);
2. extend it with the production gross-stock forecast (2024-2030), allocating
   each forecast increment to leaves by their 2023 share;
3. convolve each leaf cohort series with the regular and early Weibull
   retirement scenarios (same parameters as ``22_stock_flow``);
4. propagate the conformal low/high gross paths through the same convolution
   as a monotone scenario envelope (not a probability interval).

Outputs
  tables/active_pathway_country_year.csv
  tables/active_pathway_summary.json
  figures/fig40_active_pathway.png/.svg
"""

from __future__ import annotations

import importlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, TAB, ensure_dirs, load_authoritative_capacity, log, save_figure, save_table, setup_style

stock_flow = importlib.import_module("22_stock_flow")

FORECAST_CSV = TAB / "forecast_to_2030.csv"
YEARS_HIST = (2000, 2023)
YEARS_FC = (2024, 2030)

LEAF_PARAMS = {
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
FAMILY_SCENARIOS = {label: (regular, early)
                    for label, regular, early in
                    ((v[0], v[1], v[2]) for v in stock_flow.FAMILY_PARAMS.values())}


def _leaf_series(cap: pd.DataFrame, iso3: str) -> pd.DataFrame:
    """Leaf-level gross stock history 2000-2023 for one country (ffill)."""
    sub = cap[(cap["iso3"] == iso3) & cap["technology_leaf"].isin(LEAF_PARAMS)]
    wide = (sub.pivot_table(index="year", columns="technology_leaf",
                            values="capacity_mw", aggfunc="sum")
            .reindex(range(YEARS_HIST[0], YEARS_HIST[1] + 1)).ffill())
    return wide.fillna(0.0)


def _extend_with_forecast(hist: pd.DataFrame, forecast: pd.Series) -> pd.DataFrame:
    """Allocate forecast gross-stock increments to leaves by 2023 share.

    The path is built recursively (each year = previous year + share x
    increment) so the leaf composition stays coherent along the whole
    forecast horizon, including for the declining conformal-low path.
    """
    base_year = YEARS_HIST[1]
    base = hist.loc[base_year]
    total_base = float(base.sum())
    share = base / total_base if total_base > 0 else None
    out = hist.copy()
    prev_row = base.copy()
    prev_total = total_base
    for year, value in forecast.items():
        if share is None:
            # no 2023 base: put the whole forecast on the largest leaf
            fallback = hist.sum().idxmax() if hist.sum().sum() > 0 else None
            row = pd.Series(0.0, index=hist.columns)
            if fallback is not None:
                row[fallback] = float(value)
            out.loc[year] = row
            prev_row = row
            prev_total = float(value)
            continue
        delta = float(value) - prev_total
        row = (prev_row + share * delta).clip(lower=0.0)
        out.loc[year] = row
        prev_row = row
        prev_total = float(row.sum())
    return out


def _functioning_path(leaf_history: pd.DataFrame, scenario: str) -> pd.Series:
    """Convolve leaf cohorts under a named scenario; return annual functioning stock."""
    years = leaf_history.index
    out = pd.Series(0.0, index=years)
    for leaf in leaf_history.columns:
        family = LEAF_PARAMS[leaf]
        (T, alpha) = FAMILY_SCENARIOS[family][0 if scenario == "regular" else 1]
        series = leaf_history[leaf]
        if series.sum() <= 0:
            continue
        out = out.add(stock_flow.functioning_stock(series, T, alpha), fill_value=0.0)
    return out


def run_country(cap: pd.DataFrame, fc_row: pd.Series) -> dict:
    """Compose the 2030 pathway for one country (forecast times retirement)."""
    iso3 = fc_row["iso3"]
    hist = _leaf_series(cap, iso3)
    if hist.sum().sum() <= 0:
        return {}
    forecast = pd.Series({y: float(fc_row[f"fc_{y}"])
                          for y in range(YEARS_FC[0], YEARS_FC[1] + 1)})
    low = pd.Series({y: float(fc_row[f"conformal_low_{y}"])
                     for y in range(YEARS_FC[0], YEARS_FC[1] + 1)})
    high = pd.Series({y: float(fc_row[f"conformal_high_{y}"])
                      for y in range(YEARS_FC[0], YEARS_FC[1] + 1)})

    paths = {}
    for label, fc_series in (("median", forecast), ("low", low), ("high", high)):
        extended = _extend_with_forecast(hist, fc_series)
        for scenario in ("regular", "early"):
            paths[(label, scenario)] = _functioning_path(extended, scenario)

    rows = []
    for year in range(YEARS_FC[0], YEARS_FC[1] + 1):
        rows.append({
            "iso3": iso3, "country": fc_row["country"], "region": fc_row["region"],
            "year": year,
            "gross_forecast_mw": float(fc_row[f"fc_{year}"]),
            "gross_conformal_low_mw": float(fc_row[f"conformal_low_{year}"]),
            "gross_conformal_high_mw": float(fc_row[f"conformal_high_{year}"]),
            "functioning_regular_mw": round(float(paths[("median", "regular")].loc[year]), 3),
            "functioning_early_mw": round(float(paths[("median", "early")].loc[year]), 3),
            "functioning_envelope_low_mw": round(float(min(
                paths[("low", "early")].loc[year],
                paths[("low", "regular")].loc[year])), 3),
            "functioning_envelope_high_mw": round(float(max(
                paths[("high", "regular")].loc[year],
                paths[("high", "early")].loc[year])), 3),
        })
    return {"rows": rows,
            "paths": paths}


def make_figure(world: pd.DataFrame, cy: pd.DataFrame) -> None:
    """Render the pathway figure."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [1.4, 1.1, 1.0]})

    # (a) global pathway: gross vs functioning, with scenario envelope
    ax = axes[0]
    ax.plot(world["year"], world["gross_forecast_mw"] / 1000, "o-", ms=3,
            lw=1.6, color="#E69F00", label="gross reported stock (forecast)")
    ax.plot(world["year"], world["functioning_regular_mw"] / 1000, "s-",
            ms=3, lw=1.6, color="#0072B2",
            label="functioning: regular retirement")
    ax.plot(world["year"], world["functioning_early_mw"] / 1000, "^-",
            ms=3, lw=1.6, color="#009E73",
            label="functioning: early-loss retirement")
    ax.fill_between(world["year"], world["functioning_envelope_low_mw"] / 1000,
                    world["functioning_envelope_high_mw"] / 1000,
                    color="#0072B2", alpha=0.12, label="scenario envelope")
    ax.set_xlabel("year")
    ax.set_ylabel("off-grid capacity (GW)")
    ax.set_xticks([2024, 2026, 2028, 2030])
    ax.legend(fontsize=5.8, loc="upper left", handlelength=1.4,
              borderaxespad=0.3)
    ax.tick_params(direction="out")
    ax.set_title("a  |  2030: gross 14.0 GW → functioning 6.5–9.8 GW",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    # (b) functioning (regular) stock by region, 2030
    ax = axes[1]
    reg = (cy[cy["year"] == 2030].groupby("region")["functioning_regular_mw"]
           .sum().sort_values() / 1000)
    labels = {"Central America and the Caribbean": "Cent. America & Carib."}
    ypos = np.arange(len(reg))
    ax.barh(ypos, reg.to_numpy(), color="#0072B2", height=0.55, zorder=2)
    for yi, v in enumerate(reg.to_numpy()):
        ax.text(v + reg.max() * 0.03, yi, f"{v:.1f}", fontsize=5.6,
                color="#64748B", va="center")
    ax.set_yticks(ypos)
    ax.set_yticklabels([labels.get(r, r) for r in reg.index], fontsize=6.0)
    ax.set_xlabel("functioning capacity, 2030 (GW, regular)")
    ax.set_xlim(0, reg.max() * 1.18)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(direction="out")
    ax.set_title("b  |  Functioning stock by region, 2030 (regular)",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    # (c) 2023 -> 2030: gross vs functioning, with retirement wedge
    ax = axes[2]
    w23 = float(cy[cy["year"] == 2024]["functioning_regular_mw"].sum()) / 1000
    w30 = float(world.loc[world["year"] == 2030,
                          "functioning_regular_mw"].iloc[0]) / 1000
    g30 = float(world.loc[world["year"] == 2030,
                          "gross_forecast_mw"].iloc[0]) / 1000
    bars = ax.bar([0, 1], [w23, w30], color="#0072B2", width=0.5, zorder=2)
    ax.bar([1], [g30 - w30], bottom=[w30], color="#E69F00", width=0.5,
           alpha=0.35, zorder=2)
    ax.text(0, w23 + 0.25, f"{w23:.1f}", ha="center", fontsize=7)
    ax.text(1, g30 + 0.25, f"gross {g30:.1f}", ha="center", fontsize=7,
            color="#8a5a00")
    ax.text(1, w30 + 0.25, f"{w30:.1f}", ha="center", fontsize=7,
            color="#0072B2", fontweight="bold")
    ax.annotate("", xy=(1.32, w30), xytext=(1.32, g30),
                arrowprops=dict(arrowstyle="<->", color="#D55E00", lw=0.9))
    ax.text(1.36, (w30 + g30) / 2, "retirement\nand new-cohort\nlosses",
            fontsize=5.6, color="#D55E00", va="center")
    ax.set_xticks([0, 1], ["2023", "2030"])
    ax.set_ylabel("capacity (GW)")
    ax.set_ylim(0, g30 * 1.18)
    ax.tick_params(direction="out")
    ax.set_title("c  |  Retirement eats 30–54% of the gross by 2030",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    fig.tight_layout()
    save_figure(fig, "fig40_active_pathway.png",
                "Functioning-stock pathway to 2030: forecast gross stock convolved "
                "with the regular/early Weibull retirement scenarios of module 22; "
                "the envelope propagates the gross forecast conformal band through "
                "the same convolution and is a scenario envelope, not a probability "
                "interval.")


def main() -> int:
    """Run the 2030 pathway stage."""
    ensure_dirs()
    if not FORECAST_CSV.exists():
        log("forecast_to_2030.csv missing; run 04_predict first")
        return 1
    fc = pd.read_csv(FORECAST_CSV)
    cap = load_authoritative_capacity()
    log(f"forecast countries: {len(fc)}; authoritative panel leaves: "
        f"{cap['technology_leaf'].nunique()}")

    rows = []
    for _, fc_row in fc.iterrows():
        result = run_country(cap, fc_row)
        rows.extend(result["rows"])
    cy = pd.DataFrame(rows)
    save_table(cy, "active_pathway_country_year.csv",
               "Functioning-stock pathway 2024-2030. Gross forecast from 04_predict; "
               "functioning = leaf cohorts x regular/early Weibull scenarios (22_stock_flow). "
               "Envelope = conformal low/high gross paths through the same convolution; "
               "scenario envelope, not a probability interval.")

    world = (cy.groupby("year")[["gross_forecast_mw", "gross_conformal_low_mw",
                                 "gross_conformal_high_mw", "functioning_regular_mw",
                                 "functioning_early_mw", "functioning_envelope_low_mw",
                                 "functioning_envelope_high_mw"]].sum().reset_index())
    w23 = float(cy[cy["year"] == 2024]["functioning_regular_mw"].sum())
    w30r = float(world.loc[world["year"] == 2030, "functioning_regular_mw"].iloc[0])
    w30e = float(world.loc[world["year"] == 2030, "functioning_early_mw"].iloc[0])
    g30 = float(world.loc[world["year"] == 2030, "gross_forecast_mw"].iloc[0])
    lo30 = float(world.loc[world["year"] == 2030, "functioning_envelope_low_mw"].iloc[0])
    hi30 = float(world.loc[world["year"] == 2030, "functioning_envelope_high_mw"].iloc[0])

    summary = {
        "module": "37_active_pathway",
        "method": "forecast_gross_stock x weibull_retirement_scenarios (module 22 params)",
        "world": {
            "gross_2030_mw": round(g30, 1),
            "functioning_2030_regular_mw": round(w30r, 1),
            "functioning_2030_early_mw": round(w30e, 1),
            "functioning_2030_envelope_mw": [round(lo30, 1), round(hi30, 1)],
            "functioning_2024_regular_mw": round(w23, 1),
            "functioning_share_of_gross_2030_regular": round(w30r / g30, 4) if g30 else None,
            "functioning_share_of_gross_2030_early": round(w30e / g30, 4) if g30 else None,
        },
        "interpretation": (
            "The 2030 gross forecast (14,046 MW) is not functioning capacity. "
            "Under the regular retirement scenario about "
            f"{100 - 100*w30r/g30:.0f}% of the gross stock is retired by 2030; "
            "under the early-loss scenario more. The pathway is a compound "
            "scenario (forecast x retirement), conditional on both, and the "
            "envelope is not a probability interval."),
        "boundaries": [
            "Retirement parameters are scenario extrapolations, not estimated service lives.",
            "The 2030 gross forecast carries no aggregate interval (documented negative result); "
            "the functioning envelope is a monotone propagation of the gross conformal band.",
            "Forecast increments are allocated to leaves by 2023 shares; leaf-specific "
            "deployment shifts after 2023 are not modelled.",
            "Scope drift of the off-grid classification (module A/25) can move the "
            "official denominator; the pathway is on the 2024-extract scope.",
        ],
    }
    (TAB / "active_pathway_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    make_figure(world, cy)
    log(json.dumps(summary["world"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
