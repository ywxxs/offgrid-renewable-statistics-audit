"""35_technology_sensitivity.py — leave-one-technology-out sensitivity.

``Other solid biofuels (electricity)`` is the largest single off-grid
technology family (about 46% of the 2023 reported world stock) and is itself
volatile.  This module quantifies how much of the headline results depend on
that one family: 2023 world/country totals, per-capita top rankings, the
active-capacity partial-identification bounds, and the 2030 baseline forecast.

The module never deletes biofuels from the authoritative panel; it recomputes
downstream aggregates on a biofuels-excluded view and reports both sides.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    FIG,
    TAB,
    ensure_dirs,
    load_authoritative_capacity,
    load_country_year_master,
    log,
    save_figure,
    save_table,
)
import importlib

stock_flow = importlib.import_module("22_stock_flow")
predict = importlib.import_module("04_predict")

BIOFUELS_FAMILY = "biofuels"
YEAR = 2023
FORECAST_END = 2030
POPULATION_THRESHOLDS = (0, 500_000, 1_000_000)


def _world_total(panel: pd.DataFrame, year: int = YEAR) -> float:
    """World capacity total in a year."""
    return float(panel.loc[panel["year"] == year, "capacity_mw"].sum())


def country_loo_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-country 2023 reported capacity with and without biofuels."""
    y = panel[panel["year"] == YEAR]
    total = (y.groupby(["iso3", "country"], as_index=False)
             .agg(with_biofuels_mw=("capacity_mw", "sum")))
    without = (y[y["family"] != BIOFUELS_FAMILY]
               .groupby("iso3", as_index=False)["capacity_mw"].sum()
               .rename(columns={"capacity_mw": "without_biofuels_mw"}))
    out = total.merge(without, on="iso3", how="left")
    out["without_biofuels_mw"] = out["without_biofuels_mw"].fillna(0.0)
    out["biofuels_mw"] = out["with_biofuels_mw"] - out["without_biofuels_mw"]
    out["biofuels_share"] = out["biofuels_mw"] / out["with_biofuels_mw"].replace(0, np.nan)
    return out.sort_values("with_biofuels_mw", ascending=False).reset_index(drop=True)


def ranking_loo_table(panel: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Per-capita top-10 rankings with/without biofuels and population floors."""
    pop = master[master["year"] == YEAR][["iso3", "population"]]
    country = country_loo_table(panel).merge(pop, on="iso3", how="left")
    rows = []
    for threshold in POPULATION_THRESHOLDS:
        eligible = country[country["population"] > threshold] \
            if threshold > 0 else country
        for scope, column in (("with_biofuels", "with_biofuels_mw"),
                              ("without_biofuels", "without_biofuels_mw")):
            ranked = eligible.dropna(subset=["population"]).copy()
            ranked["w_per_capita"] = ranked[column] * 1e6 / ranked["population"]
            ranked = ranked.sort_values("w_per_capita", ascending=False).head(10)
            for position, (_, row) in enumerate(ranked.iterrows(), start=1):
                rows.append({
                    "population_floor": threshold,
                    "scope": scope,
                    "rank": position,
                    "iso3": row["iso3"],
                    "country": row["country"],
                    "capacity_mw": float(row[column]),
                    "population": float(row["population"]),
                    "w_per_capita": float(row["w_per_capita"]),
                })
    return pd.DataFrame(rows)


def active_capacity_loo(panel: pd.DataFrame) -> pd.DataFrame:
    """Active-capacity partial-identification bounds with/without biofuels."""
    frames = []
    for scope, filtered in (("with_biofuels", panel),
                            ("without_biofuels",
                             panel[panel["family"] != BIOFUELS_FAMILY])):
        bounds = stock_flow.active_capacity_partial_identification(filtered)
        world = bounds[bounds["scope"] == "world"].iloc[0]
        frames.append({
            "scope": scope,
            "reported_mw": float(world["reported_mw"]),
            "functioning_lower_mw": float(world["functioning_lower_mw"]),
            "functioning_upper_mw": float(world["functioning_upper_mw"]),
            "parameter_status": world["parameter_status"],
        })
    return pd.DataFrame(frames)


def forecast_loo(panel: pd.DataFrame) -> pd.DataFrame:
    """2030 baseline-ensemble point forecast with/without biofuels.

    Uses the same four headline baselines as the production forecast and the
    median path per country.  Conformal intervals are intentionally not
    propagated: the sensitivity question is the point-forecast dependence.
    """
    horizon = FORECAST_END - 2023
    frames = []
    for scope, filtered in (("with_biofuels", panel),
                            ("without_biofuels",
                             panel[panel["family"] != BIOFUELS_FAMILY])):
        modelling = (filtered.groupby(
            ["iso3", "country", "region", "year"], as_index=False)
            .agg(capacity_mw=("capacity_mw", "sum")))
        total = 0.0
        n_countries = 0
        for iso, grp in modelling.groupby("iso3"):
            series = grp.sort_values("year").set_index("year")["capacity_mw"]
            history = series.loc[:2023]
            if len(history) == 0 or history.iloc[-1] <= 0:
                continue
            paths = np.stack([
                predict.forecast_naive_last(history, horizon),
                predict.forecast_naive_drift(history, horizon),
                predict.forecast_arima(history, horizon),
                predict.forecast_damped_trend(history, horizon),
            ])
            median = np.median(paths, axis=0)
            median = np.where(np.isfinite(median), median, float(history.iloc[-1]))
            total += float(median[-1])
            n_countries += 1
        frames.append({"scope": scope, "n_countries": n_countries,
                       "forecast_2030_mw": total})
    return pd.DataFrame(frames)


def biofuels_concentration(panel: pd.DataFrame) -> dict:
    """Biofuels 2023 concentration (share, top-5, HHI)."""
    y = panel[(panel["year"] == YEAR) & (panel["family"] == BIOFUELS_FAMILY)]
    by_country = (y.groupby(["iso3", "country"], as_index=False)
                  .agg(biofuels_mw=("capacity_mw", "sum"))
                  .sort_values("biofuels_mw", ascending=False))
    total = float(by_country["biofuels_mw"].sum())
    top5 = by_country.head(5)
    return {
        "biofuels_2023_mw": total,
        "n_countries_with_biofuels": int(len(by_country)),
        "top5_countries": top5.to_dict("records"),
        "top5_share": float(top5["biofuels_mw"].sum()) / total if total else np.nan,
    }


def make_figure(summary: pd.DataFrame) -> None:
    """Render the leave-one-out sensitivity figure."""
    labels = {
        "reported_2023_mw": "Reported stock 2023",
        "functioning_lower_mw": "Functioning lower bound",
        "functioning_upper_mw": "Functioning upper bound",
        "forecast_2030_mw": "Baseline 2030 forecast",
    }
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
    xpos = np.arange(len(labels))
    width = 0.36
    with_values = [summary.loc[summary["metric"] == key, "with_biofuels"].iloc[0]
                   for key in labels]
    without_values = [summary.loc[summary["metric"] == key, "without_biofuels"].iloc[0]
                      for key in labels]
    ax.bar(xpos - width / 2, np.array(with_values) / 1000, width,
           color="#2D7FF9", label="with biofuels")
    ax.bar(xpos + width / 2, np.array(without_values) / 1000, width,
           color="#E8A33D", label="without biofuels")
    ax.set_xticks(xpos, list(labels.values()), fontsize=8)
    ax.set_ylabel("GW")
    ax.set_title("Leave-one-technology-out sensitivity: biofuels dependence",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(
        fig, "fig39_biofuels_sensitivity",
        "Figure 39 | Leave-one-technology-out sensitivity of headline off-grid "
        "results to the 'Other solid biofuels (electricity)' family, the largest "
        "single technology family. All values are conditional reported-stock or "
        "scenario aggregates, not observed functioning capacity.")


def main() -> int:
    """Run the technology-sensitivity stage."""
    ensure_dirs()
    panel = load_authoritative_capacity()
    master = load_country_year_master()

    world_with = _world_total(panel)
    world_without = _world_total(panel[panel["family"] != BIOFUELS_FAMILY])
    share = (world_with - world_without) / world_with if world_with else np.nan

    country = country_loo_table(panel)
    save_table(
        country, "technology_loo_country_2023.csv",
        "Per-country 2023 reported off-grid capacity with and without the "
        "biofuels family. Descriptive sensitivity, not a revised estimate.")

    ranking = ranking_loo_table(panel, master)
    save_table(
        ranking, "technology_loo_ranking.csv",
        "Per-capita top-10 rankings with/without biofuels under population "
        "floors of 0, 0.5 and 1 million. Rankings are descriptive and "
        "scale-sensitive.")

    active = active_capacity_loo(panel)
    save_table(
        active, "technology_loo_active_capacity.csv",
        "Active-capacity partial-identification bounds with/without the "
        "biofuels family; same admissible Weibull grids and revision bounds "
        "as the production module.")

    forecast = forecast_loo(panel)
    save_table(
        forecast, "technology_loo_forecast.csv",
        "2030 baseline-ensemble point forecast with/without biofuels. "
        "Point forecasts only; no aggregate conformal interval is attached.")

    concentration = biofuels_concentration(panel)

    metric_rows = [{"metric": "reported_2023_mw", "with_biofuels": world_with,
                    "without_biofuels": world_without}]
    with_active = active[active["scope"] == "with_biofuels"].iloc[0]
    without_active = active[active["scope"] == "without_biofuels"].iloc[0]
    for bound in ("functioning_lower_mw", "functioning_upper_mw"):
        metric_rows.append({"metric": bound,
                            "with_biofuels": float(with_active[bound]),
                            "without_biofuels": float(without_active[bound])})
    with_fc = forecast[forecast["scope"] == "with_biofuels"].iloc[0]
    without_fc = forecast[forecast["scope"] == "without_biofuels"].iloc[0]
    metric_rows.append({"metric": "forecast_2030_mw",
                        "with_biofuels": float(with_fc["forecast_2030_mw"]),
                        "without_biofuels": float(without_fc["forecast_2030_mw"])})
    metric_table = pd.DataFrame(metric_rows)
    metric_table["relative_change"] = (
        metric_table["without_biofuels"] - metric_table["with_biofuels"]) \
        / metric_table["with_biofuels"]

    payload = {
        "module": "35_technology_sensitivity",
        "biofuels_family": BIOFUELS_FAMILY,
        "year": YEAR,
        "world_2023_with_biofuels_mw": world_with,
        "world_2023_without_biofuels_mw": world_without,
        "biofuels_share_of_2023_world": share,
        "biofuels_concentration": concentration,
        "active_capacity_bounds": active.to_dict("records"),
        "forecast_2030": forecast.to_dict("records"),
        "metric_sensitivity": metric_table.to_dict("records"),
        "interpretation": (
            "Biofuels is the largest single family; headline totals, rankings, "
            "active-capacity bounds and the 2030 baseline forecast are "
            "materially dependent on it. Results are reported with and without "
            "the family; neither view is a revised official estimate."
        ),
    }
    (TAB / "technology_sensitivity_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(metric_table)
    log(f"technology sensitivity: biofuels share of 2023 world={share:.1%}; "
        f"2030 forecast with={with_fc['forecast_2030_mw']:.1f} MW, "
        f"without={without_fc['forecast_2030_mw']:.1f} MW")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
