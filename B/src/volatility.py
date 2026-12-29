"""Innovation #8 - data volatility index (v1 §11.3.1).

The volatility index is the coefficient of variation of annual capacity
additions over a rolling window.  It is the cheapest possible reliability
signal: a country whose reported additions swing by +/-200% year on year is
reporting statistics that are being restated, not deployed.

Two variants are produced:

* ``addition_cv``  - std/mean of annual additions (MW) per country-technology,
* ``generation_cv``- std/mean of year-over-year generation growth, capturing
  reporting instability on the flow side.

Both are standardised on a common window (2010..LATEST_YEAR) so countries are
comparable, and are published per country and aggregated to region level for
the reliability figure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LATEST_YEAR  # noqa: E402

VOLATILITY_START = 2010  # window start - post-2010 additions are large enough
                          # to make the CV meaningful in most countries


def capacity_addition_cv(capacity: pd.DataFrame,
                         start_year: int = VOLATILITY_START,
                         end_year: int = LATEST_YEAR) -> pd.DataFrame:
    """Coefficient of variation of annual capacity additions per country."""
    win = capacity[(capacity["year"] >= start_year)
                   & (capacity["year"] <= end_year)].copy()
    win["addition_mw"] = win.groupby(["iso3", "technology"])["capacity_mw"].diff()
    g = win.dropna(subset=["addition_mw"]).groupby(
        ["iso3", "entity", "region", "technology"])
    stats = g["addition_mw"].agg(["mean", "std", "count"]).reset_index()
    stats["addition_cv"] = stats["std"] / stats["mean"].abs().replace(0, np.nan)
    stats = stats[stats["count"] >= 5]
    return stats


def generation_growth_cv(generation: pd.DataFrame,
                         start_year: int = VOLATILITY_START,
                         end_year: int = LATEST_YEAR) -> pd.DataFrame:
    """Coefficient of variation of YoY generation growth per country."""
    win = generation[(generation["year"] >= start_year)
                     & (generation["year"] <= end_year) &
                     (generation["technology"].isin([
                         "solar_pv", "wind", "hydropower"]))].copy()
    piv = win.pivot_table(index=["iso3", "entity", "region", "technology"],
                          columns="year", values="generation_gwh",
                          aggfunc="sum")
    growth = piv.pct_change(axis=1) * 100.0
    growth = growth.replace([np.inf, -np.inf], np.nan)
    rows = []
    for (iso3, entity, region, tech), row in growth.iterrows():
        vals = row.dropna().to_numpy()
        if vals.size < 5:
            continue
        # clip extreme outliers (a real data jump does not make the index
        # more informative; a 30000% first-year growth is a basis effect)
        vals = np.clip(vals, -100.0, 300.0)
        rows.append({
            "iso3": iso3, "entity": entity, "region": region,
            "technology": tech,
            "growth_mean_pct": float(vals.mean()),
            "growth_cv": float(vals.std() / abs(vals.mean()))
            if vals.mean() != 0 else np.nan,
            "n_years": int(vals.size),
        })
    return pd.DataFrame(rows)


def regional_volatility(vol_country: pd.DataFrame) -> pd.DataFrame:
    """Regional distribution of the capacity-addition volatility index."""
    src = vol_country.dropna(subset=["addition_cv"])
    if src.empty:
        return pd.DataFrame()
    g = src.groupby("region")["addition_cv"]
    return pd.DataFrame({
        "n_countries": g.size(),
        "median_cv": g.median(),
        "iqr_cv": g.quantile(0.75) - g.quantile(0.25),
        "p90_cv": g.quantile(0.90),
    }).reset_index()
