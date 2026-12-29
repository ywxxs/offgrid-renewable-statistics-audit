"""25_mse_undercount.py — dependence-aware partial identification of undercount.

The 2021 and 2024 lists come from the same IRENA reporting system.  They are
aligned by ISO3 and by the authoritative panel's region, but capture
independence is not credible.  Lincoln-Petersen values are therefore reported
only as independence scenarios, never as identifiable lower bounds.  Formal
bounds are conditional on explicit capture-probability and binary-dependence
constraints.
"""

from __future__ import annotations

import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import multivariate_normal

from common import DATA_RAW, FIG, ROOT, TAB, load_authoritative_capacity

A_DATA = ROOT.parent / "A" / "data" / "processed" / "irena_2021_clean.parquet"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
SOLAR_FAMILIES = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
CAPTURE_PROBABILITY_BOUNDS = {
    "lower": 0.25,
    "upper": 0.95,
    "status": "assumption_not_externally_identified",
}
DEPENDENCE_GRID = (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75)
DEPENDENCE_RANGE = (-0.75, 0.75)
COPULA_Z_95 = 1.959963984540054


def norm_name(s: str) -> str:
    """Normalise a country name for matching."""
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    fixes = {
        "democratic republic of the congo": "drc", "republic of the congo": "congo",
        "united republic of tanzania": "tanzania", "iran islamic republic of": "iran",
        "venezuela bolivarian republic of": "venezuela",
        "bolivia plurinational state of": "bolivia", "republic of korea": "korea",
        "democratic people s republic of korea": "dpr korea",
        "united states of america": "usa", "united states": "usa",
        "cote d ivoire": "cote divoire", "ivory coast": "cote divoire",
        "n korea": "dpr korea", "lao people s democratic republic": "laos",
        "lao pdr": "laos", "turkey": "turkiye", "czechia": "czech republic",
    }
    return fixes.get(s, s)


def iso_name_map() -> dict:
    """ISO3-to-name map from the authoritative panel."""
    cap = load_authoritative_capacity()
    mapping = {}
    for _, row in cap[["iso3", "country"]].drop_duplicates().iterrows():
        mapping[norm_name(row["country"])] = row["iso3"]
    raw_path = DATA_RAW / "irena_offgrid_extract_2024.xlsx"
    if raw_path.exists():
        raw = pd.read_excel(raw_path, sheet_name="data",
                            usecols=["ISO Code", "Country", "IRENA Label"])
        for _, row in raw.drop_duplicates().iterrows():
            for name in [row["Country"], row["IRENA Label"]]:
                if pd.notna(name):
                    mapping[norm_name(name)] = row["ISO Code"]
    return mapping


def load_lists():
    """Load the 2021 and 2024 country lists."""
    v21 = pd.read_parquet(A_DATA)
    v21 = v21[(v21["producer_type"] == "Off-grid electricity") &
              (v21["technology"].str.contains("solar", case=False, na=False) |
               v21["tech_family"].str.contains("Solar", case=False, na=False)) &
              (v21["capacity_mw"] > 0) & (v21["year"] <= 2020)].copy()
    mapping = iso_name_map()
    v21["iso3"] = v21["irena_name"].map(lambda x: mapping.get(norm_name(x)))
    v21 = v21.dropna(subset=["iso3"])
    l1 = v21[["iso3", "year"]].drop_duplicates().copy()
    l1["key"] = l1["iso3"] + "|" + l1["year"].astype(str)

    corr = load_authoritative_capacity()
    v24 = corr[(corr["family"].isin(SOLAR_FAMILIES)) & (corr["capacity_mw"] > 0) &
               (corr["year"] <= 2020)].copy()
    l2 = v24[["iso3", "region", "year"]].drop_duplicates(subset=["iso3", "year"]).copy()
    l2["key"] = l2["iso3"] + "|" + l2["year"].astype(str)
    region_map = corr.drop_duplicates("iso3").set_index("iso3")["region"]
    l1["region"] = l1["iso3"].map(region_map)
    return l1, l2, v24


def lp(n1: int, n2: int, n11: int) -> float:
    """Lincoln-Petersen estimator (nan when the overlap is zero)."""
    return float("nan") if n11 == 0 else n1 * n2 / n11


def _gaussian_copula_joint(p1, p2, rho):
    """Joint capture probability implied by a Gaussian copula."""
    p1, p2 = np.broadcast_arrays(np.asarray(p1, dtype=float),
                                  np.asarray(p2, dtype=float))
    if rho == 1.0:
        return np.minimum(p1, p2)
    if rho == -1.0:
        return np.maximum(0.0, p1 + p2 - 1.0)
    if rho == 0.0:
        return p1 * p2

    flat1, flat2 = p1.ravel(), p2.ravel()
    joint = np.empty_like(flat1)
    interior = ((flat1 > 0.0) & (flat1 < 1.0) &
                (flat2 > 0.0) & (flat2 < 1.0))
    if interior.any():
        thresholds = np.column_stack((ndtri(flat1[interior]),
                                      ndtri(flat2[interior])))
        joint[interior] = multivariate_normal.cdf(
            thresholds, mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    joint[(flat1 == 0.0) | (flat2 == 0.0)] = 0.0
    joint[flat1 == 1.0] = flat2[flat1 == 1.0]
    joint[flat2 == 1.0] = flat1[flat2 == 1.0]
    return np.clip(joint.reshape(p1.shape), 0.0, 1.0)


def binary_capture_interval(p1: float, p2: float, rho: float) -> tuple[float, float]:
    """Fréchet bounds intersected with a Gaussian-copula dependence constraint."""
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        raise ValueError("capture probabilities must lie in [0, 1]")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    frechet_lower = max(0.0, p1 + p2 - 1.0)
    frechet_upper = min(1.0, p1, p2)
    copula = float(_gaussian_copula_joint(p1, p2, rho))
    copula = min(frechet_upper, max(frechet_lower, copula))
    return float(copula), float(copula)


def capture_recapture_bounds(n1: int, n2: int, n11: int, rho: float | None,
                              p_min: float | None = None,
                              p_max: float | None = None) -> dict:
    """Integer-population bounds under capture and dependence constraints.

    A 95% binomial normal-approximation interval around the Gaussian-copula
    joint probability prevents exact integer overlaps from being rejected
    merely because they do not equal a continuous probability.
    """
    if min(n1, n2, n11) < 0 or n11 > min(n1, n2):
        raise ValueError("invalid two-list overlap counts")
    if rho is None:
        rho_lower, rho_upper = DEPENDENCE_RANGE
    else:
        if not -1.0 <= rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1]")
        rho_lower = rho_upper = float(rho)
    p_min = CAPTURE_PROBABILITY_BOUNDS["lower"] if p_min is None else float(p_min)
    p_max = CAPTURE_PROBABILITY_BOUNDS["upper"] if p_max is None else float(p_max)
    if not 0.0 < p_min <= p_max <= 1.0:
        raise ValueError("require 0 < p_min <= p_max <= 1")
    if n1 == 0 or n2 == 0:
        return {
            "n_population_lower": np.nan, "n_population_upper": np.nan,
            "n_population_feasible": 0, "n_unseen_lower": np.nan,
            "n_unseen_upper": np.nan,
            "dependence_rho": float(rho) if rho is not None else np.nan,
            "dependence_rho_lower": rho_lower,
            "dependence_rho_upper": rho_upper,
            "capture_probability_lower": p_min, "capture_probability_upper": p_max,
            "bound_status": "not_identified_empty_list",
        }
    population_low = int(np.ceil(max(n1, n2) / p_max - 1e-12))
    population_high = int(np.floor(min(n1, n2) / p_min + 1e-12))
    if population_high < population_low:
        return {
            "n_population_lower": np.nan, "n_population_upper": np.nan,
            "n_population_feasible": 0, "n_unseen_lower": np.nan,
            "n_unseen_upper": np.nan,
            "dependence_rho": float(rho) if rho is not None else np.nan,
            "dependence_rho_lower": rho_lower,
            "dependence_rho_upper": rho_upper,
            "capture_probability_lower": p_min, "capture_probability_upper": p_max,
            "bound_status": "no_admissible_population",
        }
    population = np.arange(population_low, population_high + 1, dtype=float)
    p1 = n1 / population
    p2 = n2 / population
    p11 = n11 / population
    joint_lower = _gaussian_copula_joint(p1, p2, rho_lower)
    joint_upper = _gaussian_copula_joint(p1, p2, rho_upper)
    se_lower = np.sqrt(np.maximum(joint_lower * (1.0 - joint_lower) / population, 0.0))
    se_upper = np.sqrt(np.maximum(joint_upper * (1.0 - joint_upper) / population, 0.0))
    copula_lower = joint_lower - COPULA_Z_95 * se_lower
    copula_upper = joint_upper + COPULA_Z_95 * se_upper
    lower = np.maximum.reduce([
        np.zeros_like(population), p1 + p2 - 1.0, copula_lower])
    upper = np.minimum.reduce([
        np.ones_like(population), p1, p2, copula_upper])
    feasible = (p11 >= lower - 1e-10) & (p11 <= upper + 1e-10)
    if not feasible.any():
        return {
            "n_population_lower": np.nan, "n_population_upper": np.nan,
            "n_population_feasible": 0, "n_unseen_lower": np.nan,
            "n_unseen_upper": np.nan,
            "dependence_rho": float(rho) if rho is not None else np.nan,
            "dependence_rho_lower": rho_lower,
            "dependence_rho_upper": rho_upper,
            "capture_probability_lower": p_min, "capture_probability_upper": p_max,
            "bound_status": "no_admissible_population",
        }
    feasible_population = population[feasible]
    n_lower = int(np.floor(feasible_population.min()))
    n_upper = int(np.ceil(feasible_population.max()))
    union = n1 + n2 - n11
    return {
        "n_population_lower": n_lower,
        "n_population_upper": n_upper,
        "n_population_feasible": int(feasible.sum()),
        "n_unseen_lower": max(0, n_lower - union),
        "n_unseen_upper": max(0, n_upper - union),
        "dependence_rho": float(rho) if rho is not None else np.nan,
        "dependence_rho_lower": rho_lower,
        "dependence_rho_upper": rho_upper,
        "capture_probability_lower": p_min,
        "capture_probability_upper": p_max,
        "bound_status": "conditional_partial_identification",
    }


def build_mse_partial_identification(l1: pd.DataFrame, l2: pd.DataFrame) -> pd.DataFrame:
    """Bounds for pooled, year and region scopes across the dependence grid."""
    scopes = [("pooled", "all", l1, l2)]
    for year in sorted(set(l1["year"]) | set(l2["year"])):
        scopes.append(("year", str(int(year)),
                       l1[l1["year"] == year], l2[l2["year"] == year]))
    for region in sorted(set(l1["region"].dropna()) | set(l2["region"].dropna())):
        scopes.append(("region", str(region),
                       l1[l1["region"] == region], l2[l2["region"] == region]))
    rows = []
    for scope, scope_value, left, right in scopes:
        keys1, keys2 = set(left["key"]), set(right["key"])
        n1, n2, n11 = len(keys1), len(keys2), len(keys1 & keys2)
        scope_rows = []
        for rho in DEPENDENCE_GRID:
            row = {"scope": scope, "scope_value": scope_value,
                   "n1": n1, "n2": n2, "n11": n11,
                   "n_union": n1 + n2 - n11,
                   **capture_recapture_bounds(n1, n2, n11, rho)}
            scope_rows.append(row)
        all_bounds = capture_recapture_bounds(n1, n2, n11, rho=None)
        if all_bounds["bound_status"] == "conditional_partial_identification":
            all_bounds["bound_status"] = \
                "conditional_partial_identification_over_dependence_range"
        all_row = {
            "scope": scope, "scope_value": scope_value,
            "n1": n1, "n2": n2, "n11": n11, "n_union": n1 + n2 - n11,
            **all_bounds,
        }
        rows.append(all_row)
        rows.extend(scope_rows)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the MSE undercount stage."""
    l1, l2, v24 = load_lists()
    keys1, keys2 = set(l1["key"]), set(l2["key"])
    n1, n2, n11 = len(keys1), len(keys2), len(keys1 & keys2)
    estimate = lp(n1, n2, n11)
    pooled = {
        "n1_2021": n1, "n2_2024": n2, "n11_both": n11,
        "n10_only2021": n1 - n11, "n01_only2024": n2 - n11,
        "lp_independence_scenario": round(estimate, 1),
        "unseen_independence_scenario": round(estimate - n1 - n2 + n11, 1),
        "unseen_share_scenario_pct": round((estimate - n1 - n2 + n11) / estimate * 100, 2),
        "identification_status": "not_identified_same_reporting_system",
        "lp_interpretation": "independence_scenario_only_not_lower_bound",
    }
    years = sorted(set(l1["year"].unique()) & set(l2["year"].unique()))
    rows = []
    for year in years:
        k1 = set(l1.loc[l1["year"] == year, "key"])
        k2 = set(l2.loc[l2["year"] == year, "key"])
        value = lp(len(k1), len(k2), len(k1 & k2))
        rows.append({"year": int(year), "n1": len(k1), "n2": len(k2),
                     "n11": len(k1 & k2), "lp_independence_scenario": value,
                     "unseen_independence_scenario": value - len(k1) - len(k2) + len(k1 & k2)})
    per_year = pd.DataFrame(rows)
    per_year["unseen_share_scenario_pct"] = (
        per_year["unseen_independence_scenario"] /
        per_year["lp_independence_scenario"] * 100).round(2)

    reg_rows = []
    for region in sorted(l2["region"].dropna().unique()):
        k1 = set(l1.loc[l1["region"] == region, "key"])
        k2 = set(l2.loc[l2["region"] == region, "key"])
        value = lp(len(k1), len(k2), len(k1 & k2))
        reg_rows.append({"region": region, "n1": len(k1), "n2": len(k2),
                         "n11": len(k1 & k2), "lp_independence_scenario": value,
                         "unseen_independence_scenario": value - len(k1) - len(k2) + len(k1 & k2)})
    reg_df = pd.DataFrame(reg_rows)
    reg_df["unseen_share_scenario_pct"] = (
        reg_df["unseen_independence_scenario"] /
        reg_df["lp_independence_scenario"] * 100).round(2)
    per_year.to_csv(TAB / "mse_capture_histories.csv", index=False)
    reg_df.to_csv(TAB / "mse_region_estimates.csv", index=False)

    partial = build_mse_partial_identification(l1, l2)
    partial.to_csv(TAB / "mse_partial_identification.csv", index=False)
    pooled_all = partial[(partial["scope"] == "pooled") &
                         partial["dependence_rho"].isna()].iloc[0].to_dict()
    pooled_sensitivity = partial[(partial["scope"] == "pooled") &
                                 partial["dependence_rho"].notna()].copy()
    pooled_sensitivity = pooled_sensitivity.sort_values("dependence_rho")

    cap = load_authoritative_capacity()
    published_2023_gw = float(cap[(cap["year"] == 2023) &
                                  cap["family"].isin(SOLAR_FAMILIES)]["capacity_mw"].sum() / 1000)
    scenarios = {}
    for phi in (0.10, 0.20, 0.35, 0.50):
        scenarios[f"phi_{phi}"] = {"invisible_share_assumed": phi,
                                   "true_gw_scenario": round(published_2023_gw / (1 - phi), 2),
                                   "status": "assumption_not_estimate"}
    summary = {
        "module": "25_mse_undercount", "design": "same-system vintage overlap; ISO3 + authoritative region",
        "pooled": pooled, "per_year": per_year.to_dict("records"),
        "region_estimates": reg_df.to_dict("records"),
        "dependence_caveat": "Both lists share one reporting system; capture independence is not credible.",
        "partial_identification": {
            "method": "two_list_overlap_with_capture_probability_and_binary_dependence_constraints",
            "capture_probability_bounds": CAPTURE_PROBABILITY_BOUNDS,
            "copula_overlap_constraint": "95% binomial normal-approximation interval around Gaussian-copula joint probability",
            "dependence_grid": list(DEPENDENCE_GRID),
            "pooled": pooled_all,
            "dependence_sensitivity": pooled_sensitivity.to_dict("records"),
            "assumptions": [
                "The target population is the set of country-years with off-grid solar activity.",
                "Each list captures every population unit with a probability in [0.25, 0.95].",
                "Binary capture dependence is represented by a Gaussian-copula correlation on the stated grid.",
                "Observed overlap is feasible within a 95% binomial normal-approximation interval around the Gaussian-copula joint probability.",
                "Observed list and overlap counts are exact conditional on the two vintages.",
                "Bounds are conditional on these assumptions; they are not externally calibrated.",
                "Lincoln-Petersen is retained only as the rho=0 independence scenario, not as truth.",
            ],
            "table": "mse_partial_identification.csv",
        },
        "scenario_bounds_2023_solar_gw": {"published_authoritative_gw": published_2023_gw,
                                           **scenarios},
    }
    (TAB / "mse_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                          encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    ax.plot(per_year["year"], per_year["n1"], "o-", ms=3, lw=1.4,
            color="#B45309", label="captured in 2021 vintage")
    ax.plot(per_year["year"], per_year["n2"], "s-", ms=3, lw=1.4,
            color="#2D7FF9", label="captured in 2024 vintage")
    ax.plot(per_year["year"], per_year["lp_independence_scenario"], "^-", ms=3,
            lw=1.6, color="#111827", label="LP independence scenario (not identified)")
    ax.set_xlabel("year")
    ax.set_ylabel("country-years with off-grid solar activity")
    ax.set_title("Descriptive capture overlap across two same-system vintages")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig30_mse_undercount.png")
    fig.savefig(FIG / "fig30_mse_undercount.svg")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
