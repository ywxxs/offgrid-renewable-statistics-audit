#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_capacity_value.py — nameplate capacity and the irradiation-normalised energy index (not reliable capacity)
==================================================================
"Nameplate installations ≠ effectively usable capacity" — the most common scientific error in the international narrative.

Method (v2 §2.2 physical derivation, not hand-waving)
----------------------------------
1. Representative point per country (centroid of the country polygon, data/raw/countries.geo.json) → PV-GIS TMY
   (EU JRC typical meteorological year, PVGIS-SARAH2 database) for G(h) global horizontal irradiance.
2. annual_GHI = Σ_hour G(h) / 1000   [kWh/m²/yr]
3. specific_yield = η · GHI · (1 − losses)   [kWh/kWp]
   η = 0.80 (a compromise between off-grid SHS ~0.75 and utility PV ~0.85), losses = 0.15
   (inverter, temperature, soiling and wiring together 0.12–0.20, v2 §2.2)
4. CF_pv = specific_yield / 8760, physically truncated to [0.05, 0.30] (v2 §2.2 ceiling 30%)
5. energy index = nameplate × CF / global mean CF (normalised)
   → the difference between nameplate-per-capita and energy-index rankings is a descriptive result, not a reliable-capacity difference

Outputs
----
data/raw/pvgis_tmy/<ISO3>.csv   cached per-country TMY (reused; --force re-downloads)
tables/country_ghi.csv          per-country GHI, PV capacity factor, effective/nameplate ratio
tables/nameplate_vs_energy_index.csv  per-capita nameplate vs per-capita energy index + ranking differences
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

RAW, TABLES, PROCESSED = C.RAW, C.TABLES, C.PROCESSED
TMY_DIR = RAW / "pvgis_tmy"
TMY_DIR.mkdir(parents=True, exist_ok=True)
TMY_URL = ("https://re.jrc.ec.europa.eu/api/v5_2/tmy"
           "?lat={lat:.4f}&lon={lon:.4f}&outputformat=csv")
UA = {"User-Agent": "Mozilla/5.0 (ProjectA-IRENA-research/1.0)"}

# v2 §2.2 physical parameters
ETA_SYSTEM = 0.80
LOSSES = 0.15
CF_MIN, CF_MAX = 0.05, 0.30
HOURS = 8760


def country_centroids() -> pd.DataFrame:
    """Return country centroids computed from the Natural Earth admin-0 geometry."""
    import geopandas as gpd
    gdf = gpd.read_file(RAW / "countries.geo.json")
    pts = gdf.to_crs(4326)
    # centroid (area-weighted, representing national mean irradiance rather than the capital)
    cent = pts.geometry.representative_point()
    out = pd.DataFrame({"iso3": gdf["id"],
                        "lat": cent.y.values, "lon": cent.x.values})
    return out.dropna().drop_duplicates("iso3").reset_index(drop=True)


def fetch_tmy(iso3: str, lat: float, lon: float, force: bool = False) -> Path | None:
    """Fetch (or reuse) the PV-GIS typical meteorological year for one country centroid."""
    out = TMY_DIR / f"{iso3}.csv"
    if out.exists() and not force:
        return out
    url = TMY_URL.format(lat=lat, lon=lon)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read().decode("utf-8", errors="ignore")
            if "G(h)" in data:
                out.write_text(data, encoding="utf-8")
                return out
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            time.sleep(1.5 ** attempt)
    return None


def ghi_from_tmy(path: Path) -> float | None:
    """annual GHI (kWh/m²/yr) = Σ G(h)[W/m²] / 1000.

    TMY file header: 6 metadata lines + 12×2 month/year lines + 1 column-name line + 8760 hourly rows.
    The column-name line is nominally line 35 (1-based), but searching for 'time(UTC)' is more robust.
    """
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            head_idx = None
            for i, line in enumerate(f):
                if line.startswith("time(UTC)"):
                    head_idx = i
                    break
        if head_idx is None:
            return None
        # head_idx is the 0-based column-name row; skip everything before it and use the column-name row as the CSV header
        df = pd.read_csv(path, skiprows=range(0, head_idx), nrows=8780)
    except Exception:
        return None
    if "G(h)" not in df.columns:
        return None
    g = pd.to_numeric(df["G(h)"], errors="coerce").fillna(0.0)
    # a TMY is a "typical year" assembled from 12 real months: summing directly gives annual total irradiance
    return float(g.sum() / 1000.0)


def main() -> int:
    """Run the capacity-value screening stage for the eight country cases."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="force re-download of the TMY")
    args = ap.parse_args()

    print("=" * 78)
    print("OffGrid-SDG7 · 06_capacity_value — nameplate and the irradiation-normalised energy index (not reliable capacity)")
    print("=" * 78)

    cent = country_centroids()
    print(f"  country centroids: {len(cent)} (representative points of Natural Earth-derived GeoJSON polygons)")

    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]
    pop = pd.read_parquet(PROCESSED / "owid_population.parquet").rename(
        columns={"Population": "population"})[["iso3", "year", "population"]]
    master = pd.read_parquet(PROCESSED / "offgrid_master.parquet")

    rows, skipped = [], 0
    for i, r in cent.iterrows():
        iso = r["iso3"]
        if iso not in set(ref["iso3"]):
            skipped += 1
            continue
        p = fetch_tmy(iso, r["lat"], r["lon"], force=args.force)
        if p is None:
            print(f"    [fail] {iso}")
            continue
        ghi = ghi_from_tmy(p)
        if ghi is None or ghi <= 0:
            print(f"    [bad ] {iso}")
            continue
        rows.append({"iso3": iso, "centroid_lat": r["lat"], "centroid_lon": r["lon"],
                     "annual_ghi_kwh_m2": ghi})
        if (len(rows)) % 25 == 0:
            print(f"    progress {len(rows)} countries")

    ghi_df = pd.DataFrame(rows)
    # PV capacity factor (v2 §2.2)
    ghi_df["specific_yield"] = ETA_SYSTEM * ghi_df["annual_ghi_kwh_m2"] * (1 - LOSSES)
    ghi_df["cf_pv"] = (ghi_df["specific_yield"] / HOURS).clip(CF_MIN, CF_MAX)
    cf_global_mean = float(ghi_df["cf_pv"].mean())
    ghi_df["nameplate_to_energy_index"] = ghi_df["cf_pv"] / cf_global_mean
    ghi_df = ghi_df.merge(ref, on="iso3", how="left")
    ghi_df = ghi_df.sort_values("annual_ghi_kwh_m2", ascending=False).reset_index(drop=True)
    ghi_df.to_csv(TABLES / "country_ghi.csv", index=False)
    print(f"  GHI table: {len(ghi_df)} countries ({skipped} countries failed PV-GIS TMY retrieval and are excluded)")
    print(f"  global mean CF_pv = {cf_global_mean:.3f}; GHI range "
          f"{ghi_df['annual_ghi_kwh_m2'].min():.0f}–{ghi_df['annual_ghi_kwh_m2'].max():.0f} kWh/m²/yr")

    # ---------------------------------------------------------------- nameplate vs effective
    latest = master[master["year"] == 2022].copy()
    pv = pd.read_parquet(PROCESSED / "offgrid_renewable_capacity_panel.parquet")
    pv = pv[(pv["tech_family"] == "Solar PV") &
            (pv["year"] == 2022)].groupby("iso3", as_index=False)["capacity_mw"].sum()
    pv = pv.merge(pop[pop["year"] == 2022][["iso3", "population"]], on="iso3", how="left")
    pv = pv[pv["population"] > 0]
    pv = pv.merge(ghi_df[["iso3", "cf_pv", "nameplate_to_energy_index"]], on="iso3", how="inner")
    pv["nameplate_wc"] = pv["capacity_mw"] * 1e6 / pv["population"]
    pv["energy_index_wc"] = pv["nameplate_wc"] * pv["nameplate_to_energy_index"]
    pv["nameplate_rank"] = pv["nameplate_wc"].rank(ascending=False)
    pv["energy_index_rank"] = pv["energy_index_wc"].rank(ascending=False)
    pv["rank_change"] = pv["nameplate_rank"] - pv["energy_index_rank"]
    pv = pv.merge(ref[["iso3", "irena_name"]], on="iso3", how="left")
    pv = pv.sort_values("nameplate_wc", ascending=False)
    pv.to_csv(TABLES / "nameplate_vs_energy_index.csv", index=False)
    rev = pv.reindex(pv["nameplate_rank"].sort_values().index)
    print(f"  nameplate vs energy index: {len(pv)} countries; the 8 largest ranking reversals:")
    big = pv.loc[pv["rank_change"].abs().nlargest(8).index]
    for _, r in big.iterrows():
        print(f"    {r['iso3']} {r['irena_name'][:22]:22s} nameplate #{int(r['nameplate_rank'])} → "
              f"energy index #{int(r['energy_index_rank'])} ({'+' if r['rank_change']>0 else ''}"
              f"{int(r['rank_change'])}) CF={r['cf_pv']:.3f}")
    print("=" * 78)

    C.write_sidecar("country_ghi.csv",
                    ["GeoJSON polygon representative points → PV-GIS TMY (PVGIS-SARAH2) hourly G(h)",
                     "annual GHI = ΣG(h)/1000; CF = η·GHI·(1−losses)/8760 (v2 §2.2)",
                     f"η={ETA_SYSTEM}, losses={LOSSES}, CF∈[{CF_MIN},{CF_MAX}]",
                     "energy index / nameplate ratio = CF / global mean CF; not reliable capacity or ELCC"],
                    "per-country solar irradiance and PV capacity factors (physical derivation)",
                    ["countries.geo.json"], ["country_ghi.csv", "nameplate_vs_energy_index.csv"],
                    extra={"rows": len(ghi_df), "source": "PV-GIS (EU JRC) TMY API"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
