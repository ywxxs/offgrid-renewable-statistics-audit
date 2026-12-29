"""22_stock_flow.py — audit the legacy panel and model retirement scenarios.

The authoritative panel is built by ``02_clean.py``.  This module never writes
it.  It compares the authoritative electricity-only leaves with the archived
``legacy_buggy`` panel, then applies explicitly labelled Weibull retirement
scenarios.  Negative year-to-year revisions are recorded separately and are
never converted into negative installation cohorts.
"""

from __future__ import annotations

import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    DATA_PROC,
    DATA_RAW,
    FIG,
    AUDIT_BASELINE_CAPACITY,
    ROOT,
    TAB,
    load_authoritative_capacity,
    load_country_year_master,
)

TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

CHILD_PATTERNS = (
    "Other off-grid solar PV (of which",
    "Solar pumps (agriculture)",
    "Solar pumps (public water supply)",
)
COMBINED_PARENT = "Solar lights and solar home systems (SHS)"

# Technology -> (family label, regular scenario (T, alpha), early scenario (T, alpha))
# These are scenario parameters, not estimated service lives.
FAMILY_PARAMS = {
    "Solar lights (<11 W)": ("lights", (5.0, 2.0), (3.0, 2.0)),
    "Solar home systems (SHS 11-50 W)": ("shs_mid", (10.0, 2.2), (6.0, 1.6)),
    "Solar home systems (SHS >50 W)": ("shs_large", (12.0, 2.2), (8.0, 1.6)),
    "Solar mini-grids": ("minigrid", (25.0, 3.0), (15.0, 2.0)),
    "Solar pumps": ("pumps", (15.0, 2.5), (10.0, 1.8)),
    "Other off-grid solar PV": ("other_pv", (15.0, 2.5), (10.0, 1.8)),
    "Hydropower": ("hydro", (35.0, 3.0), (25.0, 2.2)),
    "Onshore wind energy": ("wind", (22.0, 2.8), (15.0, 2.0)),
    "Biogas (electricity)": ("biogas", (15.0, 2.5), (10.0, 1.8)),
    "Other solid biofuels (electricity)": ("biofuels", (20.0, 2.5), (12.0, 1.8)),
}

ACTIVE_CAPACITY_YEAR = 2023
ACTIVE_CAPACITY_CALIBRATION_ENV = "ACTIVE_CAPACITY_CALIBRATION_FILE"
LIFETIME_SCALE_MULTIPLIERS = (0.75, 1.0, 1.25, 1.5)
LIFETIME_SHAPE_MULTIPLIERS = (0.8, 1.0, 1.2)
REPORTING_REVISION_BOUNDS = {
    "relative_error_lower": -0.25,
    "relative_error_upper": 0.25,
    "stock_multiplier_lower": 0.8,
    "stock_multiplier_upper": 4.0 / 3.0,
    "assumption": (
        "Reporting error is a common multiplicative vintage distortion across all "
        "years and cohorts: observed = true * (1 + r), with r in [-0.25, 0.25]. "
        "Time-varying revisions are not covered by this bound."
    ),
}

PDF_TOTAL_2023 = {
    "Solar lights (<11 W)": 68.259,
    "Solar home systems (SHS 11-50 W)": 110.019,
    "Solar home systems (SHS >50 W)": 315.480,
    "Solar lights and solar home systems (SHS)": 493.758,
    "Solar mini-grids": 723.805,
    "Solar pumps": 1338.529,
    "Other off-grid solar PV": 1595.515,
    "Hydropower": 1671.016,
    "Biogas (electricity)": 38.211,
    "Other solid biofuels (electricity)": 5089.0,
}


def build_corrected_panel():
    """Compatibility wrapper: return the authoritative panel, raw extract and audit."""
    authority = load_authoritative_capacity()
    raw = pd.read_excel(DATA_RAW / "irena_offgrid_extract_2024.xlsx", sheet_name="data")
    wide = authority.pivot_table(index=["iso3", "technology"], columns="year",
                                 values="capacity_mw", aggfunc="sum")
    d = wide.diff(axis=1).iloc[:, 1:]
    declines = int((d < 0).sum().sum())
    valid = int(d.notna().sum().sum())
    mono = {"decline_cells": declines, "valid_cells": valid,
            "decline_share": round(declines / valid, 4) if valid else np.nan}
    return authority, raw, mono


def audit_2023(corr: pd.DataFrame, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Reconcile authoritative leaves to PDF totals and quantify legacy inflation."""
    legacy = pd.read_parquet(AUDIT_BASELINE_CAPACITY)
    y = 2023
    rows = []
    for tech, (fam, _, _) in FAMILY_PARAMS.items():
        ext = float(corr[(corr["technology"] == tech) & (corr["year"] == y)]
                    ["capacity_mw"].sum())
        pdf_v = PDF_TOTAL_2023.get(tech, np.nan)
        old = legacy[legacy["year"] == y]
        if tech == "Solar pumps":
            pn = float(old[old["subtech"].str.startswith("Solar pumps")]
                       ["capacity_mw"].sum())
        elif tech == "Other off-grid solar PV":
            pn = float(old[old["subtech"].str.startswith("Solar PV")]
                       ["capacity_mw"].sum())
        elif tech == "Solar lights (<11 W)":
            pn = float(old[old["subtech"].isin(["Solar lights", "Solar lights and SHS"])]
                       ["capacity_mw"].sum())
        elif tech.startswith("Solar home systems"):
            pn = float(old[old["subtech"] == "Solar home systems"]["capacity_mw"].sum())
        else:
            pn = float(old[old["technology"] == tech]["capacity_mw"].sum())
        rows.append({"technology": tech, "family": fam,
                     "authoritative_2023_mw": round(ext, 3),
                     "pdf_official_2023_mw": pdf_v,
                     "authoritative_minus_pdf": round(ext - pdf_v, 3)
                     if pd.notna(pdf_v) else np.nan,
                     "legacy_buggy_2023_mw": round(pn, 3)})
    return pd.DataFrame(rows)


def weibull_survival(tau: np.ndarray, T: float, alpha: float) -> np.ndarray:
    """Weibull survival function S(tau) = exp(-(tau/T)^alpha)."""
    return np.exp(-np.power(np.maximum(tau, 0.0) / T, alpha))


def functioning_stock(stock_series: pd.Series, T: float, alpha: float,
                      return_diagnostics: bool = False):
    """Cohort convolution on an annual grid.

    Missing years are carried forward (stock persists) and the first observed
    stock enters as an age-0 burn-in cohort.  Negative differences are revisions,
    not negative installations; they are recorded separately.  Scenario output
    is capped at reported stock because a restated lower stock cannot contain
    more functioning capacity than the reported total.
    """
    s = stock_series.dropna().sort_index()
    if s.empty:
        empty = pd.Series(dtype=float)
        return (empty, {}) if return_diagnostics else empty
    years = pd.Index(range(int(s.index.min()), int(s.index.max()) + 1), name="year")
    filled = s.reindex(years).ffill().bfill()
    vals = filled.to_numpy(dtype=float)
    delta = np.diff(np.concatenate([[0.0], vals]))
    cohorts = np.maximum(delta, 0.0)
    negative_revisions = np.minimum(delta, 0.0)
    out = np.zeros_like(vals, dtype=float)
    for i in range(len(vals)):
        ages = np.arange(i, -1, -1)
        out[i] = np.sum(cohorts[: i + 1] * weibull_survival(ages.astype(float), T, alpha))
    out = np.minimum(out, vals)
    result = pd.Series(out, index=years)
    if return_diagnostics:
        return result, {
            "filled_years": int(len(years) - len(s)),
            "negative_revision_mw": float(negative_revisions.sum()),
            "gross_additions_mw": float(cohorts.sum()),
        }
    return result


def default_parameter_grid(family: str) -> list[tuple[float, float]]:
    """Admissible Weibull grid around the regular and early scenario anchors."""
    matches = [params for params in FAMILY_PARAMS.values() if params[0] == family]
    if not matches:
        raise ValueError(f"unknown technology family: {family}")
    _, regular, early = matches[0]
    scales = sorted({round(T * multiplier, 8)
                     for T, _ in (regular, early)
                     for multiplier in LIFETIME_SCALE_MULTIPLIERS})
    shapes = sorted({round(alpha * multiplier, 8)
                     for _, alpha in (regular, early)
                     for multiplier in LIFETIME_SHAPE_MULTIPLIERS})
    return [(T, alpha) for T in scales for alpha in shapes]


def _positive_grid(values, label: str) -> tuple[float, ...]:
    """Validate and return a positive parameter grid."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError(f"{label} must contain finite positive values")
    return tuple(sorted({round(float(value), 8) for value in arr}))


def _normalise_external_calibration(payload) -> dict:
    """Normalise an external calibration payload into family parameter grids."""
    if isinstance(payload, dict):
        payload = payload.get("families", payload.get("parameter_grids", payload))
    if isinstance(payload, list):
        grouped = {}
        for row in payload:
            family = row["family"]
            grouped.setdefault(family, {"T": [], "alpha": []})
            grouped[family]["T"].append(row["T"])
            grouped[family]["alpha"].append(row["alpha"])
        payload = grouped
    if not isinstance(payload, dict):
        raise ValueError("external calibration must be a JSON object or records")
    known = {params[0] for params in FAMILY_PARAMS.values()}
    out = {}
    for family, spec in payload.items():
        if family not in known:
            raise ValueError(f"external calibration has unknown family: {family}")
        if isinstance(spec, dict) and "grid" in spec:
            grid = spec["grid"]
            scales = [row["T"] for row in grid]
            shapes = [row["alpha"] for row in grid]
        elif isinstance(spec, dict):
            scales = spec.get("T", spec.get("T_values", spec.get("scale")))
            shapes = spec.get("alpha", spec.get("alpha_values", spec.get("shape")))
        else:
            raise ValueError(f"invalid external calibration for {family}")
        out[family] = {
            "T": _positive_grid(scales, f"{family}.T"),
            "alpha": _positive_grid(shapes, f"{family}.alpha"),
        }
    return out


def load_external_calibration(path=None) -> dict:
    """Load optional family-level Weibull grids from JSON or CSV.

    JSON accepts either ``{family: {T: [...], alpha: [...]}}`` or a list of
    ``{family, T, alpha}`` records. CSV uses the same record columns.
    """
    path = path or os.environ.get(ACTIVE_CAPACITY_CALIBRATION_ENV)
    if not path:
        return {}
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"external active-capacity calibration not found: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = pd.read_csv(path).to_dict("records")
    return _normalise_external_calibration(payload)


def _grid_for_family(family: str, calibration: dict | None) -> list[tuple[float, float]]:
    """Return the (T, alpha) grid for one technology family."""
    if calibration and family in calibration:
        spec = calibration[family]
        return [(T, alpha) for T in spec["T"] for alpha in spec["alpha"]]
    return default_parameter_grid(family)


def _functioning_bounds_for_series(stock_series: pd.Series,
                                   parameter_grid: list[tuple[float, float]],
                                   reporting_revision_bounds: dict | None = None) -> dict:
    """Compute the functioning-stock bounds for one series over the parameter grid."""
    bounds = reporting_revision_bounds or REPORTING_REVISION_BOUNDS
    lower_multiplier = float(bounds["stock_multiplier_lower"])
    upper_multiplier = float(bounds["stock_multiplier_upper"])
    lower = None
    upper = None
    lower_params = upper_params = None
    for multiplier, keep_lower in ((lower_multiplier, True), (upper_multiplier, False)):
        adjusted = stock_series * multiplier
        for T, alpha in parameter_grid:
            value = float(functioning_stock(adjusted, T, alpha).iloc[-1])
            if keep_lower and (lower is None or value < lower):
                lower, lower_params = value, (T, alpha)
            if not keep_lower and (upper is None or value > upper):
                upper, upper_params = value, (T, alpha)
    return {
        "functioning_lower_mw": max(float(lower), 0.0),
        "functioning_upper_mw": max(float(upper), float(lower)),
        "lower_T": lower_params[0],
        "lower_alpha": lower_params[1],
        "upper_T": upper_params[0],
        "upper_alpha": upper_params[1],
        "revision_stock_multiplier_lower": lower_multiplier,
        "revision_stock_multiplier_upper": upper_multiplier,
    }


def active_capacity_partial_identification(corr: pd.DataFrame,
                                           calibration: dict | None = None,
                                           year: int = ACTIVE_CAPACITY_YEAR,
                                           reporting_revision_bounds: dict | None = None
                                           ) -> pd.DataFrame:
    """Conditional lower/upper functioning-capacity bounds for one year."""
    if isinstance(calibration, (str, os.PathLike)):
        calibration = load_external_calibration(calibration)
    rows = []
    for family, group in corr[corr["year"] <= year].groupby("family"):
        stock = group.groupby("year")["capacity_mw"].sum().sort_index()
        if len(stock) < 2 or year not in stock.index:
            continue
        grid = _grid_for_family(family, calibration)
        result = _functioning_bounds_for_series(
            stock, grid, reporting_revision_bounds=reporting_revision_bounds)
        reported = float(stock.loc[year])
        status = "externally_calibrated" if calibration and family in calibration \
            else "not_externally_identified"
        rows.append({
            "scope": "family", "family": family, "year": int(year),
            "reported_mw": reported,
            **result,
            "functioning_lower_share_reported": result["functioning_lower_mw"] / reported
                if reported > 0 else np.nan,
            "functioning_upper_share_reported": result["functioning_upper_mw"] / reported
                if reported > 0 else np.nan,
            "n_parameter_combinations": len(grid),
            "parameter_status": status,
        })
    if not rows:
        return pd.DataFrame()
    world = {
        "scope": "world", "family": "world", "year": int(year),
        "reported_mw": float(sum(row["reported_mw"] for row in rows)),
        "functioning_lower_mw": float(sum(row["functioning_lower_mw"] for row in rows)),
        "functioning_upper_mw": float(sum(row["functioning_upper_mw"] for row in rows)),
        "lower_T": np.nan, "lower_alpha": np.nan,
        "upper_T": np.nan, "upper_alpha": np.nan,
        "revision_stock_multiplier_lower": REPORTING_REVISION_BOUNDS["stock_multiplier_lower"],
        "revision_stock_multiplier_upper": REPORTING_REVISION_BOUNDS["stock_multiplier_upper"],
        "n_parameter_combinations": int(sum(row["n_parameter_combinations"] for row in rows)),
        "parameter_status": "mixed_family_grids" if len({row["parameter_status"] for row in rows}) > 1
            else rows[0]["parameter_status"],
    }
    world["functioning_lower_share_reported"] = world["functioning_lower_mw"] / world["reported_mw"] \
        if world["reported_mw"] > 0 else np.nan
    world["functioning_upper_share_reported"] = world["functioning_upper_mw"] / world["reported_mw"] \
        if world["reported_mw"] > 0 else np.nan
    return pd.DataFrame(rows + [world])


def simulate_active_capacity_recovery(n_simulations: int = 50, seed: int = 42,
                                      calibration: dict | None = None,
                                      reporting_revision_bounds: dict | None = None) -> dict:
    """Check bound coverage when true lifetimes and revisions are known."""
    if n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    rng = np.random.default_rng(seed)
    years = pd.Index(range(2000, ACTIVE_CAPACITY_YEAR + 1), name="year")
    covered = 0
    total = 0
    failures = []
    widths = []
    for family in sorted({params[0] for params in FAMILY_PARAMS.values()}):
        grid = _grid_for_family(family, calibration)
        base_cohorts = np.linspace(1.0, 4.0, len(years))
        for simulation in range(n_simulations):
            cohorts = base_cohorts * rng.uniform(0.8, 1.2, len(years))
            reported = pd.Series(np.cumsum(cohorts), index=years)
            true_T, true_alpha = grid[int(rng.integers(len(grid)))]
            truth = float(functioning_stock(reported, true_T, true_alpha).iloc[-1])
            revision = float(rng.uniform(-0.25, 0.25))
            observed = reported * (1.0 + revision)
            bounds = _functioning_bounds_for_series(
                observed, grid, reporting_revision_bounds=reporting_revision_bounds)
            ok = bounds["functioning_lower_mw"] - 1e-10 <= truth <= \
                bounds["functioning_upper_mw"] + 1e-10
            covered += int(ok)
            total += 1
            widths.append(bounds["functioning_upper_mw"] - bounds["functioning_lower_mw"])
            if not ok and len(failures) < 10:
                failures.append({"family": family, "simulation": simulation,
                                 "true_T": true_T, "true_alpha": true_alpha,
                                 "revision": revision, "truth_mw": truth, **bounds})
    return {
        "n_simulations": total,
        "n_covered": covered,
        "coverage_rate": covered / total,
        "median_bound_width_mw": float(np.median(widths)),
        "revision_range": [-0.25, 0.25],
        "true_parameters": "known by simulation and drawn from the admissible grid",
        "failures": failures,
    }


def run_stock_flow(corr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the cohort stock-flow model (regular and early-loss scenarios)."""
    recs = []
    for (iso3, country, family), g in corr.groupby(["iso3", "country", "family"]):
        s = g.groupby("year")["capacity_mw"].sum().sort_index()
        if len(s) < 3:
            continue
        params = next(p for p in FAMILY_PARAMS.values() if p[0] == family)
        (T_r, a_r), (T_e, a_e) = params[1], params[2]
        f_reg, diag = functioning_stock(s, T_r, a_r, return_diagnostics=True)
        f_ear, _ = functioning_stock(s, T_e, a_e, return_diagnostics=True)
        for yr in s.index:
            recs.append({
                "iso3": iso3, "country": country, "family": family, "year": int(yr),
                "reported_mw": round(float(s[yr]), 3),
                "functioning_regular_scenario_mw": round(float(f_reg[yr]), 3),
                "functioning_early_scenario_mw": round(float(f_ear[yr]), 3),
                "gap_regular_scenario_mw": round(float(s[yr] - f_reg[yr]), 3),
                "gap_early_scenario_mw": round(float(s[yr] - f_ear[yr]), 3),
                "negative_revision_mw": round(float(diag["negative_revision_mw"]), 3),
                "filled_years": int(diag["filled_years"]),
                "parameter_status": "scenario_extrapolation_not_estimated",
            })
    cy = pd.DataFrame(recs)
    fam_year = (cy.groupby(["family", "year"])
                .agg(reported_mw=("reported_mw", "sum"),
                     functioning_regular_scenario_mw=("functioning_regular_scenario_mw", "sum"),
                     functioning_early_scenario_mw=("functioning_early_scenario_mw", "sum"))
                .reset_index())
    fam_year["gap_regular_share"] = 1 - fam_year["functioning_regular_scenario_mw"] / fam_year["reported_mw"]
    fam_year["gap_early_share"] = 1 - fam_year["functioning_early_scenario_mw"] / fam_year["reported_mw"]
    return cy, fam_year


def make_figures(cy: pd.DataFrame, fam_year: pd.DataFrame) -> dict:
    """Render the functioning-capacity figures."""
    w = cy.groupby("year")[["reported_mw", "functioning_regular_scenario_mw",
                            "functioning_early_scenario_mw"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.plot(w["year"], w["reported_mw"] / 1000, "o-", ms=3, lw=1.6,
            color="#B45309", label="reported stock (retirement not adjusted)")
    ax.plot(w["year"], w["functioning_regular_scenario_mw"] / 1000, "s-", ms=3, lw=1.6,
            color="#2D7FF9", label="functioning stock: regular scenario")
    ax.plot(w["year"], w["functioning_early_scenario_mw"] / 1000, "^-", ms=3, lw=1.6,
            color="#10B981", label="functioning stock: early-loss scenario")
    ax.fill_between(w["year"], w["functioning_early_scenario_mw"] / 1000,
                    w["reported_mw"] / 1000, color="#E8A33D", alpha=0.15)
    ax.set_xlabel("year")
    ax.set_ylabel("off-grid renewable electricity capacity (GW)")
    ax.set_title("Retirement scenarios: reported vs functioning stock, 2000-2023")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig24_stock_flow_world.png")
    fig.savefig(FIG / "fig24_stock_flow_world.svg")
    plt.close(fig)

    f23 = fam_year[fam_year["year"] == 2023].sort_values("gap_early_share")
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ypos = np.arange(len(f23))
    ax.barh(ypos - 0.2, f23["gap_regular_share"] * 100, height=0.38,
            color="#2D7FF9", label="regular scenario")
    ax.barh(ypos + 0.2, f23["gap_early_share"] * 100, height=0.38,
            color="#E8A33D", label="early-loss scenario")
    ax.set_yticks(ypos, f23["family"], fontsize=8)
    ax.set_xlabel("scenario share of reported stock estimated retired (%)")
    ax.set_title("Retirement scenarios by technology family, 2023")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig25_stock_gap_by_family.png")
    fig.savefig(FIG / "fig25_stock_gap_by_family.svg")
    plt.close(fig)

    c23 = (cy[cy["year"] == 2023]
           .groupby("country")[["reported_mw", "gap_early_scenario_mw",
                                "gap_regular_scenario_mw"]].sum()
           .sort_values("gap_early_scenario_mw", ascending=False).head(15).iloc[::-1])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    ax.barh(c23.index, c23["gap_early_scenario_mw"], color="#E8A33D",
            label="early-loss scenario")
    ax.barh(c23.index, c23["gap_regular_scenario_mw"], color="#2D7FF9",
            label="regular scenario")
    ax.set_xlabel("scenario retirement gap (MW) in 2023")
    ax.set_title("Top-15 countries: retirement scenarios, 2023")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig26_top_gap_countries.png")
    fig.savefig(FIG / "fig26_top_gap_countries.svg")
    plt.close(fig)
    return w


def main() -> None:
    """Run the stock-flow stage."""
    corr, raw, mono = build_corrected_panel()
    audit = audit_2023(corr, raw)
    audit.to_csv(TAB / "data_audit_reconciliation.csv", index=False)

    cy, fam_year = run_stock_flow(corr)
    cy.to_csv(TAB / "stock_flow_country_year.csv", index=False)
    fam_year.to_csv(TAB / "stock_flow_tech_family.csv", index=False)

    calibration_path = os.environ.get(ACTIVE_CAPACITY_CALIBRATION_ENV)
    calibration = load_external_calibration(calibration_path)
    active_bounds = active_capacity_partial_identification(corr, calibration=calibration)
    active_bounds.to_csv(TAB / "active_capacity_partial_identification.csv", index=False)
    simulation = simulate_active_capacity_recovery(calibration=calibration)
    active_world = active_bounds[active_bounds["scope"] == "world"].iloc[0].to_dict()
    active_summary = {
        "module": "22_stock_flow",
        "year": ACTIVE_CAPACITY_YEAR,
        "method": "conditional_partial_identification_over_admissible_grids",
        "parameter_status": "externally_calibrated" if calibration else "not_externally_identified",
        "external_calibration_file": calibration_path,
        "parameter_grids": {
            family: {
                "T": list(calibration[family]["T"]) if calibration and family in calibration
                else sorted({T for T, _ in default_parameter_grid(family)}),
                "alpha": list(calibration[family]["alpha"]) if calibration and family in calibration
                else sorted({alpha for _, alpha in default_parameter_grid(family)}),
                "status": "externally_calibrated" if calibration and family in calibration
                else "not_externally_identified",
            }
            for family in sorted({params[0] for params in FAMILY_PARAMS.values()})
        },
        "reporting_revision_bounds": REPORTING_REVISION_BOUNDS,
        "assumptions": [
            "Functioning capacity is a Weibull cohort convolution of positive reported-stock changes.",
            "The first observed stock is an age-0 burn-in cohort and missing years are carried forward.",
            "Negative stock changes are reporting revisions, not negative installations.",
            "Bounds are conditional on the stated parameter grids and common multiplicative revision bound.",
            "Scenario parameters are not estimated service lives.",
        ],
        "world": active_world,
        "families": active_bounds[active_bounds["scope"] == "family"].to_dict("records"),
        "simulation_recovery": simulation,
    }
    (TAB / "active_capacity_summary.json").write_text(
        json.dumps(active_summary, ensure_ascii=False, indent=1), encoding="utf-8")
    w = make_figures(cy, fam_year)

    legacy = pd.read_parquet(AUDIT_BASELINE_CAPACITY)
    old23 = legacy[legacy["year"] == 2023]
    new23 = corr[corr["year"] == 2023]
    old_total = float(old23["capacity_mw"].sum())
    new_total = float(new23["capacity_mw"].sum())
    pumps_old = float(old23[old23["subtech"].str.startswith("Solar pumps")]["capacity_mw"].sum())
    pumps_new = float(new23[new23["technology"] == "Solar pumps"]["capacity_mw"].sum())
    pv_old = float(old23[old23["subtech"].str.startswith("Solar PV")]["capacity_mw"].sum())
    pv_new = float(new23[new23["technology"] == "Other off-grid solar PV"]["capacity_mw"].sum())
    lights_parent = float(old23[old23["technology"] == COMBINED_PARENT]["capacity_mw"].sum())
    thermal_leak = float(pd.to_numeric(
        raw[(raw["Year"] == 2023) & (raw["DataType"] == "THECAP")]["Value"],
        errors="coerce").sum())
    cooking_elec = float(old23[old23["technology"].eq("Ethanol cookers")]["capacity_mw"].sum())

    master = load_country_year_master()
    pop23 = master[master["year"] == 2023].set_index("iso3")["population"]
    cy23 = cy[cy["year"] == 2023].groupby("iso3")[
        ["reported_mw", "functioning_early_scenario_mw"]].sum()
    j = cy23.join(pop23, how="inner")
    pc_reported = j["reported_mw"].sum() * 1e6 / j["population"].sum()
    pc_early = j["functioning_early_scenario_mw"].sum() * 1e6 / j["population"].sum()

    w23 = w[w["year"] == 2023].iloc[0]
    summary = {
        "module": "22_stock_flow",
        "data_audit": {
            "legacy_buggy_world_2023_mw": round(old_total, 1),
            "authoritative_world_2023_mw": round(new_total, 1),
            "inflation_mw": round(old_total - new_total, 1),
            "inflation_pct": round((old_total - new_total) / new_total * 100, 2),
            "inflation_sources_mw": {
                "pumps_children_double_count": round(pumps_old - pumps_new, 1),
                "lights_shs_parent_double_count": round(lights_parent, 1),
                "other_pv_children_double_count": round(pv_old - pv_new, 1),
                "thecap_solar_cookers_leak": round(thermal_leak, 1),
                "ethanol_cookers_eleccap_scope_leak": round(cooking_elec, 1),
            },
            "monotonicity_evidence": mono,
            "reconciliation_max_abs_diff_extract_vs_pdf_mw": float(
                audit["authoritative_minus_pdf"].abs().max()),
        },
        "stock_flow_2023_scenarios": {
            "reported_gw": round(float(w23["reported_mw"]) / 1000, 3),
            "functioning_regular_scenario_gw": round(
                float(w23["functioning_regular_scenario_mw"]) / 1000, 3),
            "functioning_early_scenario_gw": round(
                float(w23["functioning_early_scenario_mw"]) / 1000, 3),
            "gap_regular_share": round(
                1 - w23["functioning_regular_scenario_mw"] / w23["reported_mw"], 4),
            "gap_early_share": round(
                1 - w23["functioning_early_scenario_mw"] / w23["reported_mw"], 4),
        },
        "percapita_2023_w_per_person": {
            "reported": round(float(pc_reported), 2),
            "functioning_early_scenario": round(float(pc_early), 2),
        },
        "params_note": (
            "Weibull parameters are regular/early scenario extrapolations, not "
            "estimated service lives. Missing years are carried forward; negative "
            "revisions are separated from gross additions; first stock is age-0 burn-in."
        ),
        "active_capacity_partial_identification_2023": {
            "reported_gw": round(float(active_world["reported_mw"]) / 1000, 3),
            "functioning_lower_gw": round(float(active_world["functioning_lower_mw"]) / 1000, 3),
            "functioning_upper_gw": round(float(active_world["functioning_upper_mw"]) / 1000, 3),
            "parameter_status": active_summary["parameter_status"],
            "simulation_coverage_rate": simulation["coverage_rate"],
            "table": "active_capacity_partial_identification.csv",
            "summary": "active_capacity_summary.json",
        },
    }
    (TAB / "stock_flow_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
