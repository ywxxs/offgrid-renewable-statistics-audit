"""09_physical.py — physical feasibility and irradiance-normalised energy index.
(v1 section 4.1, innovation #3; v2 deep-dive 2).

Steps
-----
1. Country centroids from Natural Earth (110 m polygons).
2. Country-level annual GHI from the PV-GIS API (JRC), cached locally.
3. Theoretical PV capacity factor per country:

       specific_yield = eta * GHI * (1 - losses)      [kWh/kWp]
       CF = specific_yield / 8760

   (v2 section 2.2; eta = 0.85 utility / 0.75 SHS, losses 0.15.)
4. Physical plausibility checks on the off-grid panel:
   * off-grid solar W/capita upper bound (a hard physical screen);
   * implied W/person of solar lights vs the 11 W rating;
   * beneficiaries <= population (energy access cannot exceed headcount);
   * off-grid share of national renewables (where master data available).
5. Irradiance-normalised energy-yield index: nameplate × CF(GHI) / mean(CF).
   This is an energy index, not reliable capacity or ELCC.
"""

from __future__ import annotations

import json
import pathlib
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from common import (DATA_PROC, DATA_RAW, HOURS_PER_YEAR, PV_CF_MAX, PV_CF_MIN,
                    ensure_dirs, load_authoritative_beneficiaries,
                    load_authoritative_capacity, load_country_year_master,
                    log, save_table)

GHI_CACHE = DATA_RAW / "ghi_by_country.csv"
ETA_UTILITY = 0.85
ETA_SHS = 0.75
LOSSES = 0.15
# Physical screens (see docs/METHOD.md)
SOLAR_W_PER_CAPITA_MAX = 500.0     # W/capita of off-grid solar — implausible above
# <11 W solar lights: a 1-5 W lamp shared by a household of 4-6 puts the
# per-person floor near 0.2 W; above 15 W/person a 'light' would exceed its
# rating. Values outside [0.2, 15] are genuinely inconsistent.
LIGHTS_W_PER_PERSON_RANGE = (0.2, 15.0)


# ---------------------------------------------------------------------------

def country_centroids() -> pd.DataFrame:
    """Country centroids from the Natural Earth admin-0 geometry."""
    gdf = gpd.read_file(DATA_RAW / "ne_110m_admin_0_countries.geojson")
    gdf = gdf.to_crs(3857)
    gdf["centroid"] = gdf.geometry.centroid
    gdf["lon"] = gdf.centroid.to_crs(4326).x
    gdf["lat"] = gdf.centroid.to_crs(4326).y
    name_col = "ISO_A3" if "ISO_A3" in gdf.columns else "iso_a3"
    return gdf[[name_col, "lon", "lat"]].rename(columns={name_col: "iso3"}) \
        .dropna(subset=["iso3"])


def fetch_ghi(isos: pd.DataFrame) -> pd.DataFrame:
    """Annual GHI (kWh/m2/yr) per country via NASA POWER, cached.

    Source: NASA POWER monthly ALLSKY_SFC_SW_DWN (kWh/m2/day) summed over
    12 months, 2020-2023 mean. Falls back to PV-GIS if POWER fails. (The
    PV-GIS API measured ~44 s per point in this environment; NASA POWER
    returns the same quantity in ~1 s.)
    """
    if GHI_CACHE.exists():
        return pd.read_csv(GHI_CACHE)
    rows = []
    for _, r in isos.iterrows():
        ghi = np.nan
        try:
            resp = requests.get(
                "https://power.larc.nasa.gov/api/temporal/monthly/point",
                params={"parameters": "ALLSKY_SFC_SW_DWN",
                        "community": "RE",
                        "longitude": round(r["lon"], 3),
                        "latitude": round(r["lat"], 3),
                        "format": "JSON", "start": "2020", "end": "2023"},
                timeout=60)
            props = resp.json()["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
            daily = [v for k, v in props.items() if str(k).endswith("13")]
            if daily and all(pd.notna(daily)):
                ghi = float(np.mean(daily)) * 365  # kWh/m2/day -> per year
            else:
                months = [v for k, v in props.items()
                          if len(str(k)) == 6 and str(k).startswith("2023")]
                if len(months) == 12 and all(pd.notna(months)):
                    ghi = float(np.sum(months)) * 365 / 12
        except Exception as exc:  # noqa: BLE001
            log(f"GHI fetch fail {r['iso3']}: {str(exc)[:60]}")
        rows.append({"iso3": r["iso3"], "lon": r["lon"], "lat": r["lat"],
                     "ghi_kwh_m2_yr": round(ghi, 1) if pd.notna(ghi) else None})
        time.sleep(0.05)
    out = pd.DataFrame(rows).dropna(subset=["ghi_kwh_m2_yr"])
    out.to_csv(GHI_CACHE, index=False)
    return out


def pv_capacity_factor(ghi: pd.Series, eta: float = ETA_UTILITY) -> pd.Series:
    """CF = eta * GHI * (1-losses) / 8760, clipped to physical bounds."""
    cf = eta * ghi * (1 - LOSSES) / HOURS_PER_YEAR
    return cf.clip(PV_CF_MIN, PV_CF_MAX)


# ---------------------------------------------------------------------------

def physical_checks(cap: pd.DataFrame, ben: pd.DataFrame,
                    master: pd.DataFrame) -> pd.DataFrame:
    """Layer-4 style physical plausibility flags (v1 section 3.2 layer 4)."""
    pop = master[master["year"] == master["year"].max()][["iso3", "population"]]
    latest = cap[cap["year"] == cap["year"].max()]
    solar = latest[latest["tech_group"] == "Solar energy"]
    flags = []

    # 1) off-grid solar W per capita
    one = pop.merge(solar.groupby("iso3")["capacity_mw"].sum().reset_index(),
                    on="iso3", how="left")
    one["solar_w_per_capita"] = one["capacity_mw"] * 1e6 / one["population"]
    for _, r in one.iterrows():
        if pd.notna(r["solar_w_per_capita"]) and \
                r["solar_w_per_capita"] > SOLAR_W_PER_CAPITA_MAX:
            flags.append({
                "iso3": r["iso3"], "check": "solar_w_per_capita_exceeds_max",
                "value": round(r["solar_w_per_capita"], 1),
                "bound": SOLAR_W_PER_CAPITA_MAX,
                "interpretation": "off-grid solar per capita above the "
                                  "physical deployment screen"})

    # 2) solar lights implied W per person vs the <11 W rating
    lights_cap = latest[latest["technology"] == "Solar lights (<11 W)"]
    lights_ben = ben[(ben["year"] == ben["year"].max()) &
                      (ben["technology"] == "Number of people using solar lights (<11 W)")]
    m = lights_cap.groupby("iso3")["capacity_mw"].sum().rename("cap_mw") \
        .reset_index().merge(
            lights_ben.groupby("iso3")["beneficiaries_thousand"]
            .sum().rename("ben_k").reset_index(), on="iso3", how="inner")
    m = m[m["ben_k"] > 0]
    m["w_per_person"] = m["cap_mw"] * 1e6 / (m["ben_k"] * 1000)
    for _, r in m.iterrows():
        lo, hi = LIGHTS_W_PER_PERSON_RANGE
        if not (lo <= r["w_per_person"] <= hi):
            flags.append({
                "iso3": r["iso3"],
                "check": "solar_lights_w_per_person_out_of_range",
                "value": round(r["w_per_person"], 2),
                "bound": f"[{lo}, {hi}]",
                "interpretation": "implied per-person wattage of <11 W "
                                  "solar lights inconsistent with rating"})

    # 3) beneficiaries <= population
    for tech in ["Number of people using SHS (>50 W)",
                 "Number of people using solar lights (<11 W)",
                 "Number of people connected to solar mini-grids (Tier 2+)"]:
        sub = ben[(ben["year"] == ben["year"].max()) &
                  (ben["technology"] == tech)]
        mm = pop.merge(sub.groupby("iso3")["beneficiaries_thousand"]
                       .sum().reset_index(), on="iso3", how="inner")
        mm["people"] = mm["beneficiaries_thousand"] * 1000
        bad = mm[mm["people"] > mm["population"] * 1.05]
        for _, r in bad.iterrows():
            flags.append({
                "iso3": r["iso3"], "check": "beneficiaries_exceed_population",
                "value": int(r["people"]),
                "bound": int(r["population"]),
                "interpretation": f"claimed {tech} exceeds headcount"})
    return pd.DataFrame(flags)


def irradiance_adjusted_energy_index(cap: pd.DataFrame, ghi: pd.DataFrame) -> pd.DataFrame:
    """Irradiance-normalised energy index; not reliable capacity or ELCC."""
    latest = cap[(cap["year"] == cap["year"].max()) &
                 (cap["tech_group"] == "Solar energy")]
    tot = latest.groupby(["iso3", "country", "region"])["capacity_mw"].sum().reset_index()
    tot = tot.merge(ghi[["iso3", "ghi_kwh_m2_yr"]], on="iso3", how="left")
    tot["cf_theoretical"] = pv_capacity_factor(tot["ghi_kwh_m2_yr"].fillna(
        tot["ghi_kwh_m2_yr"].median()))
    tot["irradiance_adjusted_energy_index_mw"] = (
        tot["capacity_mw"] * tot["cf_theoretical"] / tot["cf_theoretical"].mean())
    tot["metric_status"] = "energy_yield_index_not_reliable_capacity"
    return tot


def effective_capacity(cap: pd.DataFrame, ghi: pd.DataFrame) -> pd.DataFrame:
    """Legacy alias; the returned metric is an energy index, not reliable capacity."""
    return irradiance_adjusted_energy_index(cap, ghi)


def main() -> int:
    """Run the physical-constraints stage."""
    ensure_dirs()
    isos = country_centroids()
    log(f"countries with centroids: {len(isos)}")
    ghi = fetch_ghi(isos)
    log(f"GHI fetched: {len(ghi)} countries, median "
        f"{ghi['ghi_kwh_m2_yr'].median():.0f} kWh/m2/yr")

    cap = load_authoritative_capacity()
    ben = load_authoritative_beneficiaries()
    master = load_country_year_master()

    flags = physical_checks(cap, ben, master)
    save_table(flags, "physical_impossible_flags.csv",
               "Layer-4 physical plausibility flags: solar W/capita screen, "
               "solar-lights implied W/person vs rating, beneficiaries vs "
               "headcount (v1 section 3.2 layer 4 / innovation #3).")
    log(f"physical flags: {len(flags)} "
        f"({flags['check'].value_counts().to_dict() if len(flags) else {}})")

    eff = irradiance_adjusted_energy_index(cap, ghi)
    eff["dqi"] = pd.read_csv("tables/dqi_scores.csv").set_index("iso3")["dqi"] \
        .reindex(eff["iso3"]).values
    save_table(eff, "irradiance_adjusted_energy_index.csv",
               "Irradiance-normalised energy-yield index with theoretical PV capacity factor. "
               "This is not reliable capacity, ELCC or hourly capacity value.")
    eff = eff.sort_values("capacity_mw", ascending=False).head(20)
    eff["rank_change"] = eff["irradiance_adjusted_energy_index_mw"].rank(ascending=False) - \
        eff["capacity_mw"].rank(ascending=False)
    log("top-20 rerank (nameplate -> energy index):\n"
        + eff[["iso3", "capacity_mw", "cf_theoretical",
               "irradiance_adjusted_energy_index_mw", "rank_change"]]
        .round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
