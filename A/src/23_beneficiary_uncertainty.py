#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
23_beneficiary_uncertainty.py — capacity-implied intervals for beneficiary counts (ELECACC)
================================================================

Motivation
----
The capacity indicator received a layered Monte Carlo with 4,000 draws, but beneficiary counts (155 million people, 119 countries)
had no uncertainty propagation at all. ELECACC is a single-vintage reported value: no revision history (the 2024 extract
is the only vintage), no external truth, so neither "revision propagation" nor "external calibration" applies.

The most rigorous thing this module can do is connect counts to capacity through "people per MW" (the frontier,
C repo module 27) and perform a **consistency audit + capacity-implied interval**:

1. capacity side: following A's layered MC convention, capacity ~ LogNormal(reported, σ_c), with σ_c from
   the country off-grid revision σ in sdg7_b1_with_ci.csv;
2. conversion side: bootstrap from the frontier's country empirical distribution (people_per_mw across years
   for the same country, excluding implausible flags);
3. implied beneficiaries = capacity_draw × rate_draw;
4. consistency: the share of reported counts falling inside the implied 95% interval.

Scope boundary (must be read with the results): this is the implied interval of the "capacity × rate" construct, not a confidence interval
for the reported counts; it tests whether the two sets of reported values (counts vs capacity) are consistent with each other,
not an estimate of the uncertainty of true beneficiary counts.

Outputs
----
tables/beneficiary_uncertainty_country_year.csv
tables/beneficiary_uncertainty_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

C_ROOT = cm.ROOT.parent / "C"
BEN_PARQUET = C_ROOT / "data" / "processed" / "offgrid_renewable_beneficiaries_panel.parquet"
FRONTIER_CSV = C_ROOT / "tables" / "beneficiaries_frontier_country_year.csv"
CI_CSV = cm.TABLES / "sdg7_b1_with_ci.csv"
N_DRAWS = 2000
SEED = 42


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the beneficiaries panel and the capacity-implied conversion rates."""
    ben = pd.read_parquet(BEN_PARQUET)
    frontier = pd.read_csv(FRONTIER_CSV)
    ci = pd.read_csv(CI_CSV)
    return ben, frontier, ci


def rate_pool(frontier: pd.DataFrame, iso3: str) -> np.ndarray:
    """Same-country frontier rate pool (implausible excluded); the global pool is used when fewer than 3."""
    sub = frontier[(frontier["iso3"] == iso3)
                   & (~frontier["implausible_ratio"].astype(bool))
                   & frontier["people_per_mw"].notna()
                   & (frontier["people_per_mw"] > 0)]
    if len(sub) >= 3:
        return sub["people_per_mw"].to_numpy(dtype=float)
    glob = frontier[(~frontier["implausible_ratio"].astype(bool))
                    & frontier["people_per_mw"].notna()
                    & (frontier["people_per_mw"] > 0)]
    return glob["people_per_mw"].to_numpy(dtype=float)


def main() -> int:
    """Run the beneficiary-uncertainty stage (implied intervals, coverage)."""
    print("=" * 78)
    print("OffGrid-SDG7 · 23_beneficiary_uncertainty — capacity-implied intervals for beneficiary counts")
    print("=" * 78)
    ben, frontier, ci = load_inputs()
    sigma = ci.set_index(["iso3", "year"])["sigma_log_cap_offgrid"]
    ben_cy = (ben.groupby(["iso3", "year"])["beneficiaries_thousand"].sum()
              .rename("reported_thousand").reset_index())
    cap = cm.load_offgrid_panel()
    cap_cy = (cap.groupby(["iso3", "year"])["capacity_mw"].sum()
              .rename("capacity_mw").reset_index())
    m = ben_cy.merge(cap_cy, on=["iso3", "year"], how="inner")
    m = m.merge(sigma.rename("sigma").reset_index(), on=["iso3", "year"], how="left")
    m = m[m["capacity_mw"] > 0.05]
    print(f"  country-years with capacity + σ + counts: {len(m)} ({int(m['sigma'].isna().sum())} rows"
          " filled with the global median σ where σ is missing)")
    m["sigma"] = m["sigma"].fillna(float(m["sigma"].median()))

    rng = np.random.default_rng(SEED)
    rate_cache = {iso3: rate_pool(frontier, iso3) for iso3 in m["iso3"].unique()}

    lows, highs, covered = [], [], []
    for _, row in m.iterrows():
        pool = rate_cache[row["iso3"]]
        if len(pool) == 0:
            lows.append(np.nan); highs.append(np.nan); covered.append(False)
            continue
        cap_draws = np.exp(rng.normal(
            np.log(row["capacity_mw"]), row["sigma"], size=N_DRAWS))
        rate_draws = rng.choice(pool, size=N_DRAWS, replace=True)
        implied_thousand = cap_draws * rate_draws / 1000.0
        lo, hi = np.percentile(implied_thousand, [2.5, 97.5])
        lows.append(float(lo)); highs.append(float(hi))
        covered.append(bool(lo <= row["reported_thousand"] <= hi))

    m["implied_ci_low_thousand"] = np.round(lows, 3)
    m["implied_ci_high_thousand"] = np.round(highs, 3)
    m["reported_within_implied_ci"] = covered
    m.to_csv(cm.TABLES / "beneficiary_uncertainty_country_year.csv", index=False)

    y23 = m[m["year"] == 2023]
    cov_rate = float(m["reported_within_implied_ci"].mean())
    cov_23 = float(y23["reported_within_implied_ci"].mean()) if len(y23) else np.nan
    print(f"  country-year consistency: {cov_rate:.1%} of reported counts fall inside the capacity-implied 95% interval")
    if len(y23):
        print(f"  2023: {cov_23:.1%} (n={len(y23)});"
              f"reported total {y23['reported_thousand'].sum()/1e3:.0f} million people,"
              f"implied-interval median total "
              f"{((y23['implied_ci_low_thousand']+y23['implied_ci_high_thousand'])/2).sum()/1e3:.0f} million people")

    summary = {
        "module": "23_beneficiary_uncertainty",
        "method": "capacity LogNormal MC (sigma from revision propagation) x "
                  "bootstrap of country frontier rates (people per MW)",
        "n_draws": N_DRAWS,
        "seed": SEED,
        "n_country_years": int(len(m)),
        "n_countries": int(m["iso3"].nunique()),
        "reported_2023_million": round(float(
            y23["reported_thousand"].sum() / 1000), 2) if len(y23) else None,
        "consistency_rate_all": round(cov_rate, 4),
        "consistency_rate_2023": round(cov_23, 4) if len(y23) else None,
        "interpretation": (
            "Reported beneficiary counts are single-vintage values with no "
            "revision history and no external truth. The implied interval is "
            "the 'capacity x people-per-MW' envelope, not a confidence interval "
            "for reported counts; the coverage rate measures whether the two "
            "reported quantities (people and capacity) tell a mutually "
            "consistent story. A coverage near the nominal 95% would indicate "
            "consistency; large deviation indicates the two reports are not "
            "tied by a stable conversion."),
        "boundaries": [
            "No revision history exists for ELECACC (single 2024 extract).",
            "Frontier rates are themselves reported-value ratios, not physical constants.",
            "The interval propagates capacity sigma and rate dispersion only; "
            "reporting error in the beneficiary counts themselves is not modelled.",
        ],
    }
    (cm.TABLES / "beneficiary_uncertainty_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    cm.write_sidecar(
        "beneficiary_uncertainty_summary.json",
        ["capacity ~ LogNormal(reported, country off-grid revision σ) (same convention as the layer-05 MC)",
         "people per MW bootstrapped from the frontier country empirical distribution (implausible excluded)",
         "consistency audit of the implied interval against reported counts"],
        "Capacity-implied intervals for beneficiary counts (ELECACC single vintage, no revision history)",
        ["offgrid_renewable_beneficiaries_panel.parquet (C)",
         "beneficiaries_frontier_country_year.csv (C)",
         "sdg7_b1_with_ci.csv", "offgrid_renewable_capacity_panel.parquet"],
        ["beneficiary_uncertainty_country_year.csv",
         "beneficiary_uncertainty_summary.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
