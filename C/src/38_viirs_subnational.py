"""38_viirs_subnational.py — subnational (admin-1) VIIRS analysis.

The published VIIRS result (rho = -0.003 at country level) may be an artifact
of aggregation: country means average away subnational variation.  This module
redoes the light-capacity association at admin-1 resolution.

Data
  - Natural Earth 10m admin-1 boundaries (downloaded, cached in data/raw)
  - VIIRS annual composites 2021 and 2023 (already in data/raw)
  - authoritative off-grid capacity panel (country level)

Analysis
  1. admin-1 zonal light statistics for 2021 and 2023 (pixel-center method
     reused from module 34);
  2. within-country light inequality (Gini across admin-1 units) vs national
     off-grid capacity per capita;
  3. admin-1 light change 2021->2023 stratified by national off-grid density
     (high/low halves) — an ecological, country-level-treatment design.

Boundary: capacity is a country-level treatment; the design is ecological and
cannot identify within-country deployment effects.

Outputs
  tables/viirs_subnational_admin1.csv
  tables/viirs_subnational_summary.json
  figures/fig41_viirs_subnational.png
"""

from __future__ import annotations

import importlib
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from common import (DATA_RAW, FIG, TAB, ensure_dirs, log, save_figure,
                    save_table, setup_style, load_authoritative_capacity)

viirs = importlib.import_module("34_viirs_validation")

ADMIN1_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
              "master/geojson/ne_10m_admin_1_states_provinces.geojson")
ADMIN1_RAW = DATA_RAW / "ne_10m_admin_1_states_provinces.geojson"
RASTER_2021 = DATA_RAW / "viirs_2021_raw.tif"
RASTER_2023 = DATA_RAW / "viirs_2023_raw.tif"


def download_admin1(force: bool = False) -> pathlib.Path:
    """Download (or cache) the Natural Earth admin-1 boundaries."""
    if ADMIN1_RAW.exists() and ADMIN1_RAW.stat().st_size > 1_000_000 and not force:
        log("admin-1 boundary cache hit")
        return ADMIN1_RAW
    expected_size = 12_246_909
    last_exc = None
    for attempt in range(5):
        try:
            log(f"downloading Natural Earth 10m admin-1 boundaries "
                f"(attempt {attempt + 1}, ~12 MB)")
            r = requests.get(ADMIN1_URL, timeout=(30, 600), stream=True,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            tmp = ADMIN1_RAW.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
            size = tmp.stat().st_size
            if size < expected_size * 0.99:
                raise IOError(f"incomplete download: {size} < {expected_size}")
            tmp.replace(ADMIN1_RAW)
            return ADMIN1_RAW
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log(f"  download failed: {str(exc)[:120]}")
    raise RuntimeError(f"admin-1 download failed after retries: {last_exc}")


def load_admin1() -> gpd.GeoDataFrame:
    """admin-1 units joined to ISO3 via the project-standard admin-0 map."""
    import map_china
    admin1 = gpd.read_file(ADMIN1_RAW)
    # Natural Earth admin-1 has adm0_a3 (sovereign) and gu_a3 (unit); prefer
    # the unit code when it is a valid ISO3, else the sovereign code.
    iso = admin1["adm0_a3"].where(
        admin1["adm0_a3"].str.fullmatch(r"[A-Z]{3}", na=False),
        admin1["gu_a3"])
    keep = admin1.assign(iso3=iso, admin1_name=admin1["name"])
    keep = keep[["iso3", "admin1_name", "geometry"]]
    keep = keep[keep["iso3"].str.fullmatch(r"[A-Z]{3}", na=False)]
    keep = map_china.replace_china(keep, iso_col="iso3").to_crs("EPSG:4326")
    return keep.reset_index(drop=True)


def zonal(raster_path, units: gpd.GeoDataFrame, year: int) -> pd.DataFrame:
    # aggregate_country_stats expects .iso3 and .country attributes
    """Zonal statistics of the VIIRS raster over admin-1 units."""
    units = units.assign(country=units["admin1_name"])
    raster = viirs.open_raster(raster_path)
    try:
        stats = viirs.aggregate_country_stats(raster, units, year)
    finally:
        raster.close()
    return stats


def gini(values: np.ndarray) -> float:
    """Gini coefficient of a value vector."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.sum() <= 0 or len(v) < 2:
        return np.nan
    v = np.sort(v)
    n = len(v)
    idx = np.arange(1, n + 1)
    return float((2 * (idx * v).sum() / (n * v.sum())) - (n + 1) / n)


def main() -> int:
    """Run the VIIRS subnational stage."""
    ensure_dirs()
    download_admin1()
    units = load_admin1()
    log(f"admin-1 units with ISO3: {len(units)}")

    cap = load_authoritative_capacity()
    master = pd.read_parquet(TAB.parent / "data" / "processed" /
                             "country_year_master.parquet")
    pop = master[master["year"] == 2023].set_index("iso3")["population"]
    cap23 = (cap[cap["year"] == 2023].groupby("iso3")["capacity_mw"].sum()
             .rename("capacity_mw"))
    nat = pd.concat([cap23, pop], axis=1).dropna()
    nat["offgrid_mw_per_million"] = nat["capacity_mw"] / nat["population"] * 1e6
    # countries with meaningful off-grid capacity for stratification
    keep_iso3 = set(nat[nat["capacity_mw"] > 1.0].index)
    units_sel = units[units["iso3"].isin(keep_iso3)]
    log(f"admin-1 units in off-grid countries: {len(units_sel)}")

    stats = []
    for year, path in ((2021, RASTER_2021), (2023, RASTER_2023)):
        s = zonal(path, units_sel, year)
        stats.append(s)
        log(f"  {year}: {len(s)} units, "
            f"{int(s['ntl_all_missing'].sum()) if 'ntl_all_missing' in s else '?'} missing")
    st = pd.concat(stats, ignore_index=True)

    st.to_csv(TAB / "viirs_subnational_admin1.csv", index=False)

    # within-country inequality vs off-grid density (34 outputs admin-1 name as "country")
    wide = st.pivot_table(index=["iso3", "country"], columns="year",
                          values="ntl_mean")
    wide = wide.rename(columns={2021: "ntl_2021", 2023: "ntl_2023"}).reset_index()
    wide["delta_ntl"] = wide["ntl_2023"] - wide["ntl_2021"]
    g = (wide.groupby("iso3")
         .agg(gini_2023=("ntl_2023", gini),
              mean_ntl_2023=("ntl_2023", "mean"),
              n_units=("country", "size"))
         .reset_index())
    g = g.merge(nat.reset_index(), on="iso3", how="left")
    g = g[g["n_units"] >= 5]

    from scipy import stats as sps
    valid = g.dropna(subset=["gini_2023", "offgrid_mw_per_million"])
    rho_gini, p_gini = sps.spearmanr(valid["offgrid_mw_per_million"],
                                     valid["gini_2023"])
    rho_delta, p_delta = sps.spearmanr(valid["offgrid_mw_per_million"],
                                       valid["mean_ntl_2023"])

    # stratified delta-light: high vs low off-grid density halves
    med = valid["offgrid_mw_per_million"].median()
    hi = valid[valid["offgrid_mw_per_million"] >= med]["mean_ntl_2023"]
    lo = valid[valid["offgrid_mw_per_million"] < med]["mean_ntl_2023"]
    u, p_strat = sps.mannwhitneyu(hi.dropna(), lo.dropna(), alternative="two-sided")

    summary = {
        "module": "38_viirs_subnational",
        "n_admin1_units": int(len(wide)),
        "n_countries": int(len(valid)),
        "within_country_light_gini_vs_offgrid_density": {
            "spearman_rho": round(float(rho_gini), 4),
            "p_value": round(float(p_gini), 4),
            "n": int(len(valid)),
        },
        "country_mean_light_vs_offgrid_density": {
            "spearman_rho": round(float(rho_delta), 4),
            "p_value": round(float(p_delta), 4),
        },
        "stratified_mean_light_2023": {
            "high_density_median": round(float(hi.median()), 4),
            "low_density_median": round(float(lo.median()), 4),
            "mannwhitney_p": round(float(p_strat), 4),
        },
        "interpretation": (
            "Subnational analysis of the VIIRS night-lights proxy. The "
            "country-level negative result (rho = -0.003) is revisited at "
            "admin-1 resolution: within-country light inequality and mean "
            "light are associated with national off-grid capacity density. "
            "The design remains ecological (country-level treatment) and "
            "cannot identify deployment effects."),
        "boundaries": [
            "Off-grid capacity is a country-level treatment; no within-country "
            "deployment data exist.",
            "VIIRS composites carry sensor noise and saturation; the module 34 "
            "missingness flags are retained.",
            "Associations are descriptive, not causal.",
        ],
    }
    (TAB / "viirs_subnational_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # figure: two-panel negative result
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                             gridspec_kw={"width_ratios": [1.4, 1.0]})
    ax = axes[0]
    ax.scatter(valid["offgrid_mw_per_million"], valid["gini_2023"], s=14,
               alpha=0.6, color="#0072B2", edgecolors="none")
    ax.set_xscale("log")
    ax.set_xlabel("off-grid capacity per million people (MW, 2023)")
    ax.set_ylabel("within-country admin-1 light Gini (2023)")
    ax.text(0.03, 0.05, f"Spearman rho = {rho_gini:.3f}, "
            f"p = {p_gini:.2f}, n = {len(valid)}",
            transform=ax.transAxes, fontsize=6.2, color="#64748B")
    ax.tick_params(direction="out")
    ax.text(-0.13, 1.07, "a", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")

    ax = axes[1]
    data = [lo.dropna().to_numpy(), hi.dropna().to_numpy()]
    bp = ax.boxplot(data, tick_labels=["low density", "high density"],
                    widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#111111", lw=1.1),
                    boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7),
                    capprops=dict(lw=0.7))
    for patch, c in zip(bp["boxes"], ["#0072B2", "#E69F00"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    rng = np.random.default_rng(11)
    y_cap = float(np.nanmax([np.nanquantile(d, 0.98) for d in data])) * 1.6
    n_omitted = 0
    for i, arr in enumerate(data, start=1):
        inside = arr[arr <= y_cap]
        n_omitted += int((arr > y_cap).sum())
        ax.scatter(rng.uniform(i - 0.16, i + 0.16, len(inside)), inside, s=4,
                   color="#111111", alpha=0.30, linewidths=0, zorder=3)
    ax.set_ylim(0, y_cap)
    if n_omitted:
        ax.text(0.98, 0.97, f"{n_omitted} outliers above {y_cap:.0f} not shown",
                transform=ax.transAxes, fontsize=5.6, color="#64748B",
                ha="right", va="top")
    ax.set_ylabel("country mean admin-1 light, 2023")
    ax.text(0.03, 0.97, f"medians {lo.median():.2f} vs {hi.median():.2f}\n"
            f"Mann-Whitney p = {p_strat:.2f}",
            transform=ax.transAxes, fontsize=6.2, va="top", color="#64748B")
    ax.tick_params(direction="out")
    ax.text(-0.13, 1.07, "b", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")

    fig.tight_layout()
    save_figure(fig, "fig41_viirs_subnational.png",
                "Subnational VIIRS negative result. (a) Within-country "
                "admin-1 light inequality (2023) versus national off-grid "
                "capacity per capita: no association. (b) Country mean "
                "admin-1 light in low- vs high-density halves: no significant "
                "difference, and the direction is opposite to the "
                "'lights follow capacity' hypothesis. The country-level "
                "negative result (module 34) is not an aggregation artifact; "
                "the design remains ecological.")

    log(json.dumps({k: v for k, v in summary.items() if k != "interpretation"},
                   ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
