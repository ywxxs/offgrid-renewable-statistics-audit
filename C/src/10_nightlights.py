"""10_nightlights.py — claimed off-grid growth vs survey access change.

This module does not run VIIRS.  It compares IRENA ELECACC beneficiary growth
with World Bank survey access change and cannot distinguish grid from off-grid
electrification.  The real satellite pipeline is `34_viirs_validation.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import ensure_dirs, load_authoritative_beneficiaries, load_country_year_master, log, save_table


def viirs_zonal_stats(raster_path, countries_gdf, out_csv):
    """Optional VIIRS zonal statistics; not executed by this pipeline."""
    import rasterio  # noqa: F401
    from rasterstats import zonal_stats  # noqa: F401
    stats = zonal_stats(countries_gdf, raster_path, stats=["mean"], geojson_out=False)
    countries_gdf = countries_gdf.copy()
    countries_gdf["ntl_mean"] = [s["mean"] for s in stats]
    countries_gdf.to_csv(out_csv, index=False)
    return countries_gdf


def build_claimed_vs_survey() -> pd.DataFrame:
    """Build the claimed-beneficiaries versus survey-access comparison."""
    ben = load_authoritative_beneficiaries()
    master = load_country_year_master()
    claimed = (ben.groupby(["iso3", "country", "region", "year"], as_index=False)
               ["beneficiaries_thousand"].sum())
    access = master[["iso3", "year", "access_electricity"]]
    df = claimed.merge(access, on=["iso3", "year"], how="inner")
    df = df.dropna(subset=["access_electricity"]).sort_values(["iso3", "year"])
    rows = []
    for iso, grp in df.groupby("iso3"):
        if len(grp) < 6:
            continue
        first, last = grp.iloc[:3], grp.iloc[-3:]
        ben_first = float(first["beneficiaries_thousand"].mean())
        ben_last = float(last["beneficiaries_thousand"].mean())
        years = float(grp["year"].max() - grp["year"].min())
        rows.append({
            "iso3": iso, "country": grp["country"].iloc[0], "region": grp["region"].iloc[0],
            "beneficiaries_first_k": ben_first, "beneficiaries_last_k": ben_last,
            "beneficiaries_growth_multiple": ben_last / ben_first if ben_first > 0 else np.nan,
            "beneficiaries_log_growth": (np.log1p(ben_last) - np.log1p(ben_first)) / years
            if years > 0 else np.nan,
            "access_first_pct": float(first["access_electricity"].mean()),
            "access_last_pct": float(last["access_electricity"].mean()),
            "access_delta_pct_points": float(last["access_electricity"].mean() -
                                             first["access_electricity"].mean()),
            "access_delta_per_year": float((last["access_electricity"].mean() -
                                            first["access_electricity"].mean()) / years)
            if years > 0 else np.nan,
            "years_covered": years,
            "viirs_status": "not_run_in_this_survey_comparison",
            "viirs_module": "34_viirs_validation.py",
            "independent_validation": False,
            "grid_offgrid_separable": False,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col, new_col in [("beneficiaries_log_growth", "claimed_z"),
                         ("access_delta_per_year", "survey_access_z")]:
        sd = out[col].std()
        out[new_col] = ((out[col] - out[col].mean()) / sd
                        if pd.notna(sd) and sd > 0 else np.nan)
    out["growth_access_gap_z"] = out["claimed_z"] - out["survey_access_z"]
    out["interpretation"] = "descriptive_comparison_not_offgrid_validation"
    return out


def main() -> int:
    """Run the nightlights descriptive stage."""
    ensure_dirs()
    df = build_claimed_vs_survey()
    save_table(df.sort_values("growth_access_gap_z", ascending=False),
               "claimed_offgrid_growth_vs_survey_access_change.csv",
               "Claimed off-grid beneficiary growth versus survey-measured access change. "
               "VIIRS is handled separately in 34_viirs_validation.py; this comparison "
               "cannot separate grid from off-grid and is not independent validation.")
    sub = df.dropna(subset=["beneficiaries_log_growth", "access_delta_per_year"])
    if len(sub) >= 3:
        rho, p = spearmanr(sub["beneficiaries_log_growth"], sub["access_delta_per_year"])
    else:
        rho, p = np.nan, np.nan
    save_table(pd.DataFrame([{
        "n_countries": len(sub), "spearman_rho": rho, "p_value": p,
        "viirs_status": "not_run_in_this_survey_comparison",
        "viirs_module": "34_viirs_validation.py",
        "independent_validation": False,
        "grid_offgrid_separable": False,
        "interpretation": "descriptive_comparison_not_offgrid_validation",
    }]), "claimed_vs_survey_correlation.csv",
        "Correlation of claimed off-grid growth and survey access change; not validation. "
        "The real VIIRS pipeline is reported separately in 34_viirs_validation.py.")
    log(f"compared countries={len(df)}; Spearman rho={rho:.3f}; VIIRS=separate_module_34")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
