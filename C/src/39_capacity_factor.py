"""39_capacity_factor.py — off-grid capacity factors by country x tech family.

The physical dimension was only used for flag screening so far (module 03).
This module turns the pair (generation_gwh, capacity_mw) in the generic
2024 extract into an implied off-grid capacity factor:

    cf = generation_gwh * 1000 / (capacity_mw * 8760)

Data: off-grid rows of irena_2024_clean.parquet (2000-2022, 152 countries
with positive generation; 2023 is capacity-only in this extract).

Outputs
  tables/offgrid_capacity_factor_country_year.csv
  tables/offgrid_capacity_factor_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

GENERIC_PARQUET = (cm.ROOT.parent / "A" / "data" / "processed"
                   / "irena_2024_clean.parquet")


def main() -> int:
    """Run the implied capacity-factor stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 39_capacity_factor — off-grid capacity factor (country × technology family)")
    print("=" * 78)
    df = pd.read_parquet(GENERIC_PARQUET)
    og = df[(df["producer_type"] == "Off-grid electricity")
            & df["generation_gwh"].notna() & (df["generation_gwh"] > 0)
            & df["capacity_mw"].notna() & (df["capacity_mw"] > 0.05)].copy()
    og["capacity_factor"] = (og["generation_gwh"] * 1000.0
                             / (og["capacity_mw"] * 8760.0))
    og["cf_physically_implausible"] = og["capacity_factor"] > 1.0
    og = og[og["year"] >= 2015]
    print(f"  2015–2022 computable observations: {len(og)} ({og['iso3'].nunique()} countries,"
          f"physically impossible cf>1: {og['cf_physically_implausible'].mean():.1%})")

    out = og[["iso3", "irena_name", "tech_family", "year", "capacity_mw",
              "generation_gwh", "capacity_factor",
              "cf_physically_implausible"]].round(6)
    out.to_csv(cm.TAB / "offgrid_capacity_factor_country_year.csv",
               index=False)

    plausible = og[~og["cf_physically_implausible"]]
    by_family = (plausible.groupby("tech_family")["capacity_factor"]
                 .agg(["count", "median", lambda s: s.quantile(0.25),
                       lambda s: s.quantile(0.75)])
                 .rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"}))
    by_region = (plausible.groupby("region")["capacity_factor"]
                 .agg(["count", "median"]).rename(columns={"median": "cf_median"}))
    latest = plausible[plausible["year"] == plausible["year"].max()]
    print(f"  latest year {int(latest['year'].max())}: n={len(latest)}, "
          f"median cf={latest['capacity_factor'].median():.3f}")
    print(by_family.round(3).to_string())

    summary = {
        "module": "39_capacity_factor",
        "source": "IRENA 2024 generic extract, off-grid rows, 2015-2022",
        "n_observations": int(len(og)),
        "n_countries": int(og["iso3"].nunique()),
        "share_cf_above_one": round(float(og["cf_physically_implausible"].mean()), 4),
        "median_cf_plausible": round(float(plausible["capacity_factor"].median()), 4),
        "by_family": {str(k): {"n": int(v["count"]),
                               "median": round(float(v["median"]), 4)}
                      for k, v in by_family.iterrows()},
        "by_region": {str(k): {"n": int(v["count"]),
                               "median": round(float(v["cf_median"]), 4)}
                      for k, v in by_region.iterrows()},
        "interpretation": (
            "Implied off-grid capacity factors from reported generation and "
            "capacity. The distribution is a reporting-consistency diagnostic, "
            "not a physical capacity credit: reported off-grid generation and "
            "capacity are independent reporting tracks, and values above 1.0 "
            "(physically impossible) indicate the two tracks disagree for "
            "those country-family-years. The median sits far below on-grid "
            "solar/wind fleet factors, consistent with part-time operation "
            "and reporting noise."),
        "boundaries": [
            "Generation and capacity come from the same extract but are not "
            "reconciled at source; cf>1 cells are flagged, not dropped from "
            "the raw table.",
            "No adjustment for curtailment, downtime or seasonality; this is "
            "an implied ratio, not a measured plant-level factor.",
            "2023 generation is absent from the extract; latest year is 2022.",
        ],
    }
    (cm.TAB / "offgrid_capacity_factor_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    cm.write_sidecar(
        GENERIC_PARQUET,
        {"ops": "39_capacity_factor: implied off-grid capacity factor "
                "(generation_gwh x1000 / capacity_mw / 8760), 2015-2022, "
                "cf>1 flagged as physically implausible"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
