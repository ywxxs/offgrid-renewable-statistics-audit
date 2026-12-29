"""Data Quality Index (v1 §3.3.1, formalised in v2 §1.8/§5.4).

The DQI compresses five auditable dimensions into a single 0-100 descriptive
audit-prioritisation score per country.  It is not a calibrated reliability
probability.  Equal weights are a transparent design choice; the PCA diagnostic
only describes redundancy among dimensions and does not validate the weights:

| dimension        | weight | measure (this project)                          |
|------------------|--------|-------------------------------------------------|
| completeness     | 0.20   | share of years 2000-2024 with generation data   |
| cross-source     | 0.20   | mean abs UN-vs-WB population rel. diff (1: low) |
| anomaly rate     | 0.20   | Layer-4+5 flagged rows / total rows (1: low)    |
| volatility       | 0.20   | addition CV relative to regional median          |
| timeliness       | 0.20   | reports in the latest complete vintage (2024)   |

Each input is normalised with a documented transform; the composite is passed
through the v1 sigmoid ``100 / (1 + exp(-2 (s - 0.5)))`` which sharpens the
middle of the range without distorting the extremes.  The PCA diagnostic
reports how much of the five-dimensional variance sits on the first principal
component - a diagnostic of whether the dimensions are near-duplicates, not a
weight-validation procedure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_YEAR_SPAN,
    COUNTRY_CODES,
    FIRST_YEAR,
    LATEST_YEAR,
)

DQI_WEIGHTS = {
    "completeness": 0.20,
    "cross_source": 0.20,
    "anomaly": 0.20,
    "volatility": 0.20,
    "timeliness": 0.20,
}


def _sigmoid(x: np.ndarray | float, k: float = 2.0,
             center: float = 0.5) -> np.ndarray | float:
    """Logistic squashing to 0-100 used by the DQI dimensions."""
    return 100.0 / (1.0 + np.exp(-k * (np.asarray(x) - center)))


def dqi_components(generation: pd.DataFrame,
                   pop_comparison: pd.DataFrame,
                   validation_flags: pd.DataFrame,
                   volatility: pd.DataFrame,
                   ) -> pd.DataFrame:
    """Compute the five normalised components per country (all in [0,1]).

    ``pop_comparison`` is the paired UN-vs-WB table from reconcile (used for
    the cross-source dimension), ``validation_flags`` the Layer-4/5 physical
    and stock-logic flags, ``volatility`` the innovation-#8 country table.
    """
    n_years = ANALYSIS_YEAR_SPAN[1] - ANALYSIS_YEAR_SPAN[0] + 1

    # 1. completeness: share of analysis years with any generation data
    cov = (generation[generation["year"].between(*ANALYSIS_YEAR_SPAN)]
           .groupby("iso3")["year"].nunique() / n_years)
    comps = pd.DataFrame({"completeness": cov})

    # 2. cross-source: 1 - min(mean abs rel diff / 2%, 1); 2% is the band
    #    below which a UN-vs-WB population difference is immaterial
    cs = (pop_comparison.groupby("iso3")["rel_diff_pct"]
          .apply(lambda s: s.abs().mean())
          if "rel_diff_pct" in pop_comparison.columns
          else pd.Series(dtype=float))
    comps["cross_source"] = 1.0 - (cs / 2.0).clip(0, 1)

    # 3. anomaly rate: 1 - flagged share (layers 4 & 5 flags only)
    flagged = validation_flags[validation_flags["flag"] != ""]
    if len(validation_flags):
        rate = (flagged.groupby("iso3").size()
                / validation_flags.groupby("iso3").size())
    else:
        rate = pd.Series(dtype=float)
    comps["anomaly"] = 1.0 - rate.clip(0, 1)
    comps["anomaly"] = comps["anomaly"].fillna(1.0)  # no rows at all: neutral

    # 4. volatility: 1 - CV/2 clipped (a CV of 2 earns zero credit)
    vol = volatility.dropna(subset=["addition_cv"])
    vol_s = (vol.groupby("iso3")["addition_cv"].median()
             if "addition_cv" in vol.columns else pd.Series(dtype=float))
    comps["volatility"] = 1.0 - (vol_s / 2.0).clip(0, 1)

    # 5. timeliness: reported in the latest complete vintage
    latest = generation[generation["year"] == LATEST_YEAR]["iso3"].unique()
    comps["timeliness"] = pd.Series(
        np.where(comps.index.isin(latest), 1.0, 0.3), index=comps.index
    )

    out = comps.reset_index()
    out["region"] = out["iso3"].map(_region_lookup())
    return out


def _region_lookup():
    """Return the ISO3-to-region mapping from common."""
    from common import ISO3_TO_REGION
    return ISO3_TO_REGION


def dqi(components: pd.DataFrame) -> pd.DataFrame:
    """Composite DQI (0-100) with sigmoid sharpening (v1/v2 formula)."""
    cols = list(DQI_WEIGHTS)
    values = components[cols].astype(float).fillna(0.5).to_numpy()
    weights = np.array([DQI_WEIGHTS[c] for c in cols])
    score = values @ weights
    components_out = components.copy()
    components_out["score"] = score
    components_out["dqi"] = _sigmoid(score)
    return components_out


def pca_diagnostic(components: pd.DataFrame) -> dict:
    """PCA on the five components (v2 §5.4): do they measure distinct things?"""
    from sklearn.decomposition import PCA

    cols = list(DQI_WEIGHTS)
    X = components[cols].astype(float).fillna(0.5).to_numpy()
    if len(X) < 10:
        return {"n_countries": int(len(X)), "verdict": "insufficient_sample"}
    pca = PCA(n_components=min(5, len(cols)))
    pca.fit(X)
    evr = pca.explained_variance_ratio_
    loadings = pd.DataFrame(
        pca.components_[0], index=cols, columns=["PC1_loading"]
    )
    max_abs_loading = float(loadings["PC1_loading"].abs().max())
    return {
        "n_countries": int(len(X)),
        "explained_variance_ratio": [float(v) for v in evr],
        "pc1_share": float(evr[0]),
        "pc1_loadings": loadings["PC1_loading"].round(3).to_dict(),
        "pc1_max_abs_loading": max_abs_loading,
        "verdict": ("dimensions_redundant" if evr[0] > 0.8
                    else "pc1_below_80pct_but_loading_concentrated"
                    if max_abs_loading > 0.8
                    else "dimensions_distinct_enough"),
    }
