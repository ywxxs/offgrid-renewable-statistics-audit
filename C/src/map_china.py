"""map_china.py — sovereignty-correct China rendering for world choropleths.

The base world files (countries.geo.json / Natural Earth admin_0) render
Taiwan (TWN) as a separate unit and omit the South China Sea islands and the
ten-dash line. This helper replaces China with the standard national
boundary feature (DataV GeoAtlas adcode 100000, sourced from
https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json), which includes
Taiwan, the South China Sea islands, and the ten-dash line, so a choropleth
paints all of them with China's data value.

Usage:
    import map_china
    gdf = map_china.replace_china(gdf, iso_col="id", china_path=...)   # drop TWN+CHN, append std feature
    map_china.ten_dash(ax)                                             # dashed ten-dash overlay
"""

from __future__ import annotations

import json
import pathlib

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

_DEFAULT_PATHS = [
    pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "china_std.geojson",
]


def china_std_gdf(iso_col: str = "iso3",
                  path: pathlib.Path | None = None) -> gpd.GeoDataFrame:
    """Standard China feature (Taiwan + SCS islands included) as one row."""
    p = path or _DEFAULT_PATHS[0]
    data = json.loads(p.read_text(encoding="utf-8"))
    feat = data["features"][0]
    return gpd.GeoDataFrame(
        {iso_col: ["CHN"], "name": ["China"]},
        geometry=[shape(feat["geometry"])], crs="EPSG:4326")


def replace_china(gdf: gpd.GeoDataFrame, iso_col: str = "id",
                  path: pathlib.Path | None = None) -> gpd.GeoDataFrame:
    """Drop the TWN/CHN rows of a world frame and append the standard China."""
    out = gdf[~gdf[iso_col].isin(["TWN", "CHN"])].copy()
    std = china_std_gdf(iso_col=iso_col, path=path)
    out = pd.concat([out, std], ignore_index=True)
    return out


def ten_dash(ax, lw: float = 0.9, color: str = "#1a1a1a") -> None:
    """Overlay the official ten-dash line (South China Sea) as dashed segments."""
    p = _DEFAULT_PATHS[0]
    data = json.loads(p.read_text(encoding="utf-8"))
    geom = shape(data["features"][0]["geometry"])
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for poly in polys:
        minx, miny, maxx, maxy = poly.bounds
        # the ten dashes are the small rings along the U (lon 105-125, lat 0-25)
        if not (105 < minx and maxx < 125 and -1 < miny and maxy < 25.5):
            continue
        # the ten dashes are elongated rings (>=0.9 deg along one axis);
        # real islands are compact (<0.8 deg)
        if max(maxx - minx, maxy - miny) < 0.9:
            continue
        xs, ys = poly.exterior.xy
        ax.plot(xs, ys, ls=(0, (3, 2)), lw=lw, color=color, zorder=6,
                solid_capstyle="round")
