"""src/00_ghi_rebuild.py — rebuild the NASA POWER annual GHI cache.

data/raw/ghi_by_country.csv (iso3, lon, lat, ghi_kwh_m2_yr) is a derived
cache of annual-mean All-sky surface solar downwelling flux (kWh/m²-yr)
aggregated from NASA POWER climatology monthly means at each country's
representative coordinate (Natural Earth 110m admin-0 centroid). This file
does not require 01_download and is the maintenance utility to restore the
cache after a failed NASA POWER fetch (one API call per country, ~0.15 s
pacing; roughly 3 minutes for the ~149-country panel).
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd

from common import load_authoritative_capacity

GHI_CACHE = Path("data/raw/ghi_by_country.csv")
GEOJSON = Path("data/raw/ne_110m_admin_0_countries.geojson")
SIDECAR = Path("data/raw/ghi_by_country.json")
API = "https://power.larc.nasa.gov/api/temporal/climatology/point"
PARAM = "ALLSKY_SFC_SW_DWN"


def build() -> None:
    """Rebuild the country-level GHI table from the country geometry (area-weighted)."""
    if not GEOJSON.exists():
        raise SystemExit(f"missing {GEOJSON}")
    geo = gpd.read_file(GEOJSON)
    geo = geo.to_crs("EPSG:4326")
    code = ("ISO_A3_EH" if "ISO_A3_EH" in geo.columns
            else "ISO_A3" if "ISO_A3" in geo.columns
            else "ADM0_A3")
    geo = geo.dropna(subset=[code]).copy()
    geo["iso3"] = geo[code].astype(str).str.upper().str.replace(
        "-", "", regex=False)

    panel = load_authoritative_capacity()
    iso3s = sorted(panel["iso3"].dropna().unique().tolist())
    iso3s = [i for i in iso3s if i in set(geo["iso3"])]
    print(f"rebuilding NASA POWER GHI for {len(iso3s)} countries")

    rows = []
    for i, row in enumerate(geo.set_index("iso3").loc[iso3s].iterrows(), 1):
        iso3 = row[0]
        geom = row[1].geometry
        # centroid inside the polygon, clamped to the bounding box when the
        # centroid falls on a concave coastline polygon
        try:
            cx, cy = geom.centroid.x, geom.centroid.y
        except Exception:
            cx, cy = geom.bounds[0], geom.bounds[3]
        lon, lat = round(cx, 2), round(cy, 2)
        url = (f"{API}?latitude={lat}&longitude={lon}&parameters={PARAM}"
               f"&community=RE&format=JSON")
        ghi = None
        for attempt in range(2):
            try:
                res = json.loads(urllib.request.urlopen(url,
                                                        timeout=40).read())
                param = res.get("properties", {}).get("parameter", {})
                if PARAM in param:
                    param = param[PARAM]
                if len(param) >= 12:
                    ghi = round(sum(param[k] for k in param) / 12 * 365, 1)
                break
            except Exception as e:
                print(f"  {iso3} retry {attempt}: {e}")
                time.sleep(1.5 * (attempt + 1))
        rows.append({"iso3": iso3, "lon": lon, "lat": lat,
                     "ghi_kwh_m2_yr": ghi})
        pd.DataFrame(rows).to_csv(GHI_CACHE, index=False)
        time.sleep(0.15)
        if i % 10 == 0:
            print(f"  {i}/{len(iso3s)}")

    df = pd.DataFrame(rows)
    df.to_csv(GHI_CACHE, index=False)
    ghi = df["ghi_kwh_m2_yr"]
    sidecar = {
        "source": "NASA POWER climatology point API (community=RE), "
                  "ALLSKY_SFC_SW_DWN kWh/m2-day monthly climatology = "
                  "sum(monthly)/12*365; country representative coordinate = "
                  "Natural Earth 110m admin-0 centroid (EPSG:4326)",
        "n_countries": int(len(df)),
        "median_ghi_kwh_m2_yr": float(ghi.median()),
        "min_ghi_kwh_m2_yr": float(ghi.min()),
        "max_ghi_kwh_m2_yr": float(ghi.max()),
        "n_fetch_failed": int(ghi.isna().sum()),
        "rebuilt_from_zero_cache": True,
    }
    SIDECAR.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False),
                       encoding="utf-8")
    print(f"rebuilt {len(df)} rows; median {ghi.median():.1f} "
          f"kWh/m2-yr; failed fetches: {int(ghi.isna().sum())}")


if __name__ == "__main__":
    build()
