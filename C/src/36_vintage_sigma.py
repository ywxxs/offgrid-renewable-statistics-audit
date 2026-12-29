"""36_vintage_sigma.py — empirical vintage-dispersion estimate.

Project A's uncertainty stack uses explicit constants for the shared
region-year-vintage and vintage-common log-errors (0.02 and 0.01).  This module
estimates the *total* adjacent-vintage dispersion of the same off-grid cells
from the four official IRENA PDF vintages (2021-2024) and compares it with
those assumptions.

The estimate is the total year-to-year revision scale, not a pure measurement
error: it bounds what a shared-vintage term could plausibly absorb and shows
whether the assumed common errors are small relative to idiosyncratic revision.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import TAB, ensure_dirs, log, save_table

VINTAGE_COLUMNS = ["2021", "2022", "2023", "2024"]
ADJACENT_PAIRS = [("2021", "2022"), ("2022", "2023"), ("2023", "2024")]
EPS = 1e-9
A_REGION_COMMON_LOG_SIGMA = 0.02
A_VINTAGE_COMMON_LOG_SIGMA = 0.01


def _family(tech: str) -> str:
    """Map a technology to its family."""
    name = str(tech).lower()
    if "hydro" in name:
        return "hydro"
    if "wind" in name:
        return "wind"
    if "biogas" in name:
        return "biogas"
    if "biofuel" in name or "biomass" in name:
        return "biofuels"
    if "solar" in name or "pv" in name or "shs" in name or "light" in name:
        return "solar_pv"
    if "pump" in name:
        return "pumps"
    if "mini" in name or "grid" in name:
        return "minigrid"
    return "other"


def _robust_sigma(values: np.ndarray) -> dict:
    """Robust sigma (1.4826 times the median absolute deviation)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "changed_n": 0, "changed_share": np.nan,
                "median_log_ratio": np.nan, "robust_sigma": np.nan,
                "robust_sigma_changed": np.nan, "iqr_sigma": np.nan,
                "p90_abs_log_ratio": np.nan}
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    changed = values[np.abs(values) > 1e-12]
    if changed.size:
        changed_median = float(np.median(changed))
        changed_mad = float(np.median(np.abs(changed - changed_median)))
        changed_sigma = float(1.4826 * changed_mad)
    else:
        changed_sigma = np.nan
    q75, q25 = np.percentile(values, [75, 25])
    return {
        "n": int(values.size),
        "changed_n": int(changed.size),
        "changed_share": float(changed.size / values.size),
        "median_log_ratio": median,
        "robust_sigma": float(1.4826 * mad),
        "robust_sigma_changed": changed_sigma,
        "iqr_sigma": float((q75 - q25) / (2 * 0.6744897501960817)),
        "p90_abs_log_ratio": float(np.percentile(np.abs(values), 90)),
    }


def adjacent_vintage_dispersion(dataset: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-vintage dispersion per country-technology."""
    rows = []
    for prev_col, next_col in ADJACENT_PAIRS:
        pairs = dataset[[prev_col, next_col]].dropna()
        pairs = pairs[(pairs[prev_col] > EPS) & (pairs[next_col] > EPS)]
        log_ratio = np.log(pairs[next_col] / pairs[prev_col])
        stats = _robust_sigma(log_ratio.to_numpy())
        rows.append({
            "vintage_pair": f"{prev_col}->{next_col}",
            "scope": "all", "family": "all", **stats,
        })
        work = dataset.copy()
        work["family"] = work["tech_n"].map(_family)
        for family, group in work.groupby("family"):
            pairs = group[[prev_col, next_col]].dropna()
            pairs = pairs[(pairs[prev_col] > EPS) & (pairs[next_col] > EPS)]
            if pairs.empty:
                continue
            log_ratio = np.log(pairs[next_col] / pairs[prev_col])
            stats = _robust_sigma(log_ratio.to_numpy())
            rows.append({
                "vintage_pair": f"{prev_col}->{next_col}",
                "scope": "family", "family": family, **stats,
            })
    return pd.DataFrame(rows)


def main() -> int:
    """Run the vintage-sigma stage."""
    ensure_dirs()
    path = TAB / "revision_dataset_vintages.csv"
    dataset = pd.read_csv(path, low_memory=False)
    dispersion = adjacent_vintage_dispersion(dataset)
    save_table(
        dispersion, "vintage_sigma_empirical.csv",
        "Adjacent-vintage log-ratio dispersion of identical off-grid cells across "
        "the four official IRENA PDF vintages. Total revision scale, not pure "
        "measurement error.")

    overall = dispersion[(dispersion["scope"] == "all") &
                         (dispersion["vintage_pair"].notna())]
    pooled_sigma = float(np.nanmedian(overall["robust_sigma"])) if len(overall) else np.nan
    pooled_changed_sigma = float(
        np.nanmedian(overall["robust_sigma_changed"])) if len(overall) else np.nan
    changed_shares = overall.set_index("vintage_pair")["changed_share"]
    family_rows = dispersion[dispersion["scope"] == "family"]
    family_sigma = (family_rows.groupby("family")["robust_sigma_changed"].median()
                    .sort_values(ascending=False))

    payload = {
        "module": "36_vintage_sigma",
        "source_table": "tables/revision_dataset_vintages.csv",
        "vintages": VINTAGE_COLUMNS,
        "definition": (
            "For each adjacent vintage pair, log(v_next/v_prev) over cells with "
            "both values > 0. robust_sigma = 1.4826 * MAD; this is the total "
            "year-to-year revision dispersion, not a pure common measurement error."
        ),
        "overall_pairs": overall.to_dict("records"),
        "pooled_median_robust_sigma": pooled_sigma,
        "pooled_median_robust_sigma_changed_cells": pooled_changed_sigma,
        "changed_share_by_pair": {k: float(v)
                                  for k, v in changed_shares.items()},
        "family_median_robust_sigma_changed": {k: float(v)
                                               for k, v in family_sigma.items()},
        "a_assumptions": {
            "region_common_log_sigma": A_REGION_COMMON_LOG_SIGMA,
            "vintage_common_log_sigma": A_VINTAGE_COMMON_LOG_SIGMA,
        },
        "comparison": (
            "Most cells are carried forward unchanged between adjacent vintages, "
            "so the all-cell robust sigma is zero; revisions concentrate in a "
            "minority of cells. Among changed cells the dispersion is one to two "
            "orders of magnitude larger than A's 0.01 shared-vintage assumption. "
            "The hierarchical stack carries revision uncertainty in the "
            "country-specific term; the common-vintage term is not the dominant "
            "uncertainty source."
        ),
        "interpretation": (
            "This is a consistency check, not a recalibration: replacing the "
            "common-vintage assumption with the changed-cell dispersion would "
            "conflate revision with measurement error and double-count the "
            "country term."
        ),
        "caveats": [
            "The 2021 official PDF is the Spanish edition and its automated "
            "extraction has the lowest recall of the four vintages (module 07); "
            "part of the 2021->2022 changed share and dispersion is extraction "
            "noise rather than IRENA revision.",
            "Cells with a missing value in either vintage are excluded; "
            "0-to-positive entries are not treated as revisions here because "
            "both values must be strictly positive.",
        ],
        "table": "vintage_sigma_empirical.csv",
    }
    (TAB / "vintage_sigma_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"vintage sigma: changed-cell median robust sigma={pooled_changed_sigma:.4f}; "
        f"changed shares={ {k: round(float(v), 3) for k, v in changed_shares.items()} }; "
        f"A vintage-common assumption={A_VINTAGE_COMMON_LOG_SIGMA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
