"""Scenario-based uncertainty propagation for reporting-country capacity.

The capacity inputs cover solar PV, wind and geothermal only.  They are not a
complete global renewable-capacity inventory.  Uncertainty bands in this module
are therefore *scenario assumptions*, not empirically calibrated capacity
errors: capacity reporting, coverage, population and classification/version
errors are propagated separately, with region and global common shocks.

Ranking tests use paired Monte-Carlo differences.  Marginal interval overlap is
not used as a test of rank differences.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FIRST_YEAR,
    LATEST_YEAR,
    MC_DRAWS,
    RANDOM_SEED,
)

CAPACITY_TECHS = ("solar_pv", "wind", "geothermal")
DEFAULT_SCENARIO = "central"

# Relative standard deviations.  These are transparent sensitivity assumptions,
# not estimates from the Ember-vs-EI generation reconciliation.
UNCERTAINTY_SCENARIOS = {
    "low": {
        "capacity_reporting_independent_rel_sigma": 0.010,
        "capacity_reporting_region_common_rel_sigma": 0.005,
        "population_independent_rel_sigma_floor": 0.002,
        "population_global_common_rel_sigma": 0.002,
        "coverage_rel_sigma": 0.020,
        "classification_version_rel_sigma": 0.005,
    },
    "central": {
        "capacity_reporting_independent_rel_sigma": 0.030,
        "capacity_reporting_region_common_rel_sigma": 0.020,
        "population_independent_rel_sigma_floor": 0.005,
        "population_global_common_rel_sigma": 0.005,
        "coverage_rel_sigma": 0.100,
        "classification_version_rel_sigma": 0.020,
    },
    "high": {
        "capacity_reporting_independent_rel_sigma": 0.100,
        "capacity_reporting_region_common_rel_sigma": 0.050,
        "population_independent_rel_sigma_floor": 0.015,
        "population_global_common_rel_sigma": 0.015,
        "coverage_rel_sigma": 0.250,
        "classification_version_rel_sigma": 0.050,
    },
}


def _assumptions(scenario: str | dict) -> dict:
    """Resolve a scenario name (or dict) into the uncertainty assumption set."""
    if isinstance(scenario, dict):
        values = scenario
    else:
        if scenario not in UNCERTAINTY_SCENARIOS:
            raise KeyError(f"Unknown uncertainty scenario: {scenario}")
        values = UNCERTAINTY_SCENARIOS[scenario]
    required = set(UNCERTAINTY_SCENARIOS[DEFAULT_SCENARIO])
    missing = required.difference(values)
    if missing:
        raise KeyError(f"Missing uncertainty assumptions: {sorted(missing)}")
    return {key: float(values[key]) for key in required}


def uncertainty_metadata(capacity: pd.DataFrame,
                         population_fused: pd.DataFrame) -> dict:
    """Return auditable assumptions and the fixed-panel definition."""
    fixed = fixed_country_set(capacity, population_fused)
    scenarios = {}
    for name, values in UNCERTAINTY_SCENARIOS.items():
        scenarios[name] = {
            key: round(value * 100.0, 4)
            for key, value in values.items()
        }
    return {
        "schema_version": "2.0",
        "status": "scenario_assumptions_not_empirical_capacity_errors",
        "default_scenario": DEFAULT_SCENARIO,
        "scenarios": scenarios,
        "fixed_country_set": {
            "definition": (
                "Countries with non-missing solar PV, wind and geothermal "
                "capacity and fused population in every year 2000-2024."
            ),
            "n_countries": len(fixed),
            "iso3": fixed,
        },
        "cross_sectional_ranking_definition": (
            "Countries with non-missing solar PV, wind and geothermal "
            "capacity and fused population in the requested year."
        ),
        "limitations": [
            "No direct country-level capacity uncertainty is published by the input source.",
            "Coverage and classification/version errors are scenario assumptions, not calibrated probabilities.",
            "The coverage multiplier is a symmetric sensitivity assumption around the reported numerator; it does not impute missing global capacity.",
            "UN WPP and World Bank population agreement is a lower bound because the sources share ancestry.",
            "Failure to resolve a rank difference is not evidence that the underlying quantities are equal.",
        ],
    }


def _lognormal_multiplier(rng: np.random.Generator, sigma: float | np.ndarray,
                          size: tuple[int, ...]) -> np.ndarray:
    """Mean-one lognormal multiplier for a relative standard deviation."""
    sigma_arr = np.asarray(sigma, dtype=float)
    return np.exp(sigma_arr * rng.standard_normal(size) - 0.5 * sigma_arr ** 2)


def _prepare_country_data(capacity: pd.DataFrame,
                          population_fused: pd.DataFrame,
                          year: int,
                          require_all_technologies: bool = False) -> pd.DataFrame:
    """Assemble the per-country inputs for one forecast year."""
    cap = (capacity[(capacity["year"] == year)
                    & capacity["technology"].isin(CAPACITY_TECHS)]
           .groupby(["iso3", "entity", "region"], as_index=False)
           .agg(capacity_mw=("capacity_mw", "sum"),
                n_capacity_technologies=("technology", "nunique")))
    if require_all_technologies:
        cap = cap[cap["n_capacity_technologies"] == len(CAPACITY_TECHS)]
    pop = population_fused[(population_fused["year"] == year)
                           & (population_fused["iso3"] != "")]
    merged = cap.merge(
        pop[["iso3", "population_fused", "sigma_pop_abs"]],
        on="iso3", how="inner", validate="one_to_one",
    )
    merged = merged[merged["population_fused"] > 0].copy()
    return merged.sort_values("iso3").reset_index(drop=True)


def _simulate_country_components(capacity: pd.DataFrame,
                                 population_fused: pd.DataFrame,
                                 year: int, assumptions: dict,
                                 n_draws: int,
                                 rng: np.random.Generator,
                                 require_all_technologies: bool = False) -> tuple[
                                     pd.DataFrame, np.ndarray, np.ndarray,
                                     np.ndarray]:
    """Run the paired Monte Carlo draws for one country-year."""
    merged = _prepare_country_data(
        capacity, population_fused, year,
        require_all_technologies=require_all_technologies,
    )
    n = len(merged)
    if n == 0:
        return (merged, np.empty((n_draws, 0)),
                np.empty((n_draws, 0)), np.ones(n_draws))

    cap0 = merged["capacity_mw"].to_numpy(dtype=float)
    pop0 = merged["population_fused"].to_numpy(dtype=float)
    empirical_pop_sigma = np.where(
        np.isfinite(merged["sigma_pop_abs"].to_numpy(dtype=float)),
        merged["sigma_pop_abs"].to_numpy(dtype=float) / pop0,
        0.0,
    )
    pop_sigma = np.maximum(
        empirical_pop_sigma,
        assumptions["population_independent_rel_sigma_floor"],
    )

    cap_ind = _lognormal_multiplier(
        rng, assumptions["capacity_reporting_independent_rel_sigma"],
        (n_draws, n),
    )
    regions = sorted(merged["region"].fillna("(unknown)").unique())
    region_codes = pd.Categorical(
        merged["region"].fillna("(unknown)"), categories=regions,
    ).codes
    region_draws = _lognormal_multiplier(
        rng, assumptions["capacity_reporting_region_common_rel_sigma"],
        (n_draws, len(regions)),
    )
    cap_common_class = _lognormal_multiplier(
        rng, assumptions["classification_version_rel_sigma"], (n_draws, 1),
    )
    cap_draws = (cap0 * cap_ind * region_draws[:, region_codes]
                 * cap_common_class)

    pop_ind = _lognormal_multiplier(rng, pop_sigma, (n_draws, n))
    pop_global = _lognormal_multiplier(
        rng, assumptions["population_global_common_rel_sigma"], (n_draws, 1),
    )
    pop_draws = pop0 * pop_ind * pop_global

    merged["population_empirical_sigma_rel"] = empirical_pop_sigma
    merged["population_independent_sigma_rel_used"] = pop_sigma
    return merged, cap_draws, pop_draws, pop_global[:, 0]


def _summarise_draws(point: np.ndarray, draws: np.ndarray) -> dict:
    """Return the 2.5 and 97.5 percentiles of the draws."""
    return {
        "ci_low": np.percentile(draws, 2.5, axis=0),
        "ci_high": np.percentile(draws, 97.5, axis=0),
    }


def mc_percapita_capacity(capacity: pd.DataFrame,
                          population_fused: pd.DataFrame,
                          scenario: str | dict = DEFAULT_SCENARIO,
                          n_draws: int = MC_DRAWS,
                          seed: int = RANDOM_SEED,
                          year: int = LATEST_YEAR,
                          return_draws: bool = False):
    """Paired Monte-Carlo intervals for reporting-country capacity per capita.

    Countries must report all three capacity technologies and population in
    the requested year; missing technologies are never treated as zero.  The
    point estimate is the deterministic observed ratio.  Draws separately
    propagate capacity reporting, region-common reporting, population,
    global-common population and classification/version assumptions.  When
    ``return_draws`` is true, the draw matrix aligned to the returned rows is
    also returned for paired ranking tests.
    """
    assumptions = _assumptions(scenario)
    rng = np.random.default_rng(seed)
    merged, cap_draws, pop_draws, _ = _simulate_country_components(
        capacity, population_fused, year, assumptions, n_draws, rng,
        require_all_technologies=True,
    )
    if merged.empty:
        out = merged.copy()
        out["w_per_capita"] = np.nan
        out["ci_low"] = np.nan
        out["ci_high"] = np.nan
        out["ci_rel_pct"] = np.nan
        out["rank"] = pd.Series(dtype=int)
        return (out, np.empty((n_draws, 0))) if return_draws else out

    point = merged["capacity_mw"].to_numpy(dtype=float) * 1e6 / \
        merged["population_fused"].to_numpy(dtype=float)
    draws = cap_draws * 1e6 / pop_draws
    order = np.argsort(-point, kind="stable")
    out = merged.iloc[order].reset_index(drop=True)
    draws = draws[:, order]
    out["w_per_capita"] = point[order]
    out["ci_low"] = np.percentile(draws, 2.5, axis=0)
    out["ci_high"] = np.percentile(draws, 97.5, axis=0)
    out["ci_rel_pct"] = (
        (out["ci_high"] - out["ci_low"]) / 2.0 / out["w_per_capita"] * 100.0
    )
    out["rank"] = np.arange(1, len(out) + 1)
    return (out, draws) if return_draws else out


def pairwise_rank_comparisons(ranked: pd.DataFrame, draws: np.ndarray,
                              alpha: float = 0.05,
                              top_n: int | None = None) -> pd.DataFrame:
    """All paired country differences with marginal and simultaneous intervals."""
    if draws.ndim != 2 or draws.shape[1] != len(ranked):
        raise ValueError("draws columns must align with ranked rows")
    if top_n is not None:
        ranked = ranked.head(top_n)
        draws = draws[:, :top_n]
    n = len(ranked)
    if n < 2:
        return pd.DataFrame()

    m_all = n * (n - 1) // 2
    m_top5 = min(5, n) * (min(5, n) - 1) // 2
    tail_all = alpha / (2.0 * m_all)
    tail_top5 = alpha / (2.0 * m_top5) if m_top5 else alpha / 2.0
    rows = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = draws[:, i] - draws[:, j]
            lo, hi = np.percentile(diff, [100.0 * alpha / 2.0,
                                          100.0 * (1.0 - alpha / 2.0)])
            blo, bhi = np.percentile(diff, [100.0 * tail_all,
                                           100.0 * (1.0 - tail_all)])
            p_mc = min(1.0, 2.0 * min(float(np.mean(diff <= 0.0)),
                                      float(np.mean(diff >= 0.0))))
            row = {
                "rank_hi": int(ranked.iloc[i]["rank"]),
                "iso3_hi": ranked.iloc[i]["iso3"],
                "rank_lo": int(ranked.iloc[j]["rank"]),
                "iso3_lo": ranked.iloc[j]["iso3"],
                "point_diff_w_per_capita": float(
                    ranked.iloc[i]["w_per_capita"]
                    - ranked.iloc[j]["w_per_capita"]
                ),
                "mean_draw_diff_w_per_capita": float(diff.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "significant_95": bool(lo > 0.0 or hi < 0.0),
                "p_mc": p_mc,
                "bonferroni_all_ci_low": float(blo),
                "bonferroni_all_ci_high": float(bhi),
                "significant_bonferroni_all": bool(blo > 0.0 or bhi < 0.0),
                "top5_ci_low": np.nan,
                "top5_ci_high": np.nan,
                "top5_significant_bonferroni": False,
            }
            if i < 5 and j < 5:
                tlo, thi = np.percentile(
                    diff, [100.0 * tail_top5, 100.0 * (1.0 - tail_top5)],
                )
                row.update({
                    "top5_ci_low": float(tlo),
                    "top5_ci_high": float(thi),
                    "top5_significant_bonferroni": bool(tlo > 0.0 or thi < 0.0),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def top5_rank_conclusion(ranked: pd.DataFrame,
                         pairwise: pd.DataFrame,
                         alpha: float = 0.05) -> dict:
    """Familywise Top-5 conclusion from paired-difference intervals."""
    top5 = ranked.head(5)
    if len(top5) < 2 or pairwise.empty:
        return {
            "alpha": alpha,
            "n_top5_countries": len(top5),
            "n_pairs": 0,
            "n_significant_unadjusted_95": 0,
            "n_significant_bonferroni_top5": 0,
            "conclusion": "insufficient_countries_for_top5_test",
            "all_pairwise_differences_include_zero": False,
        }
    pairs = pairwise[
        (pairwise["rank_hi"] <= len(top5))
        & (pairwise["rank_lo"] <= len(top5))
    ]
    if pairs.empty:
        return {
            "alpha": alpha,
            "n_top5_countries": len(top5),
            "n_pairs": 0,
            "n_significant_unadjusted_95": 0,
            "n_significant_bonferroni_top5": 0,
            "conclusion": "insufficient_countries_for_top5_test",
            "all_pairwise_differences_include_zero": False,
        }
    all_zero = bool(
        ((pairs["top5_ci_low"] <= 0.0)
         & (pairs["top5_ci_high"] >= 0.0)).all()
    )
    max_row = pairs.loc[pairs["point_diff_w_per_capita"].abs().idxmax()]
    return {
        "alpha": alpha,
        "n_top5_countries": len(top5),
        "n_pairs": int(len(pairs)),
        "n_significant_unadjusted_95": int(pairs["significant_95"].sum()),
        "n_significant_bonferroni_top5": int(
            pairs["top5_significant_bonferroni"].sum()
        ),
        "all_pairwise_differences_include_zero": all_zero,
        "max_abs_point_diff_w_per_capita": float(
            max_row["point_diff_w_per_capita"]
        ),
        "max_abs_point_diff_pair": (
            f"{max_row['iso3_hi']} vs {max_row['iso3_lo']}"
        ),
        "conclusion": (
            "no_top5_pairwise_difference_resolved_at_familywise_5pct"
            if all_zero else
            "at_least_one_top5_pairwise_difference_resolved_at_familywise_5pct"
        ),
        "interpretation": (
            "Intervals include zero for every Top-5 pair; this is failure to "
            "resolve differences, not proof of equality."
            if all_zero else
            "At least one Top-5 paired difference excludes zero after "
            "Bonferroni control within the ten Top-5 comparisons."
        ),
    }


def fixed_country_set(capacity: pd.DataFrame,
                      population_fused: pd.DataFrame) -> list[str]:
    """Strict balanced panel: all three technologies and population every year."""
    years = set(range(FIRST_YEAR, LATEST_YEAR + 1))
    cap = capacity[(capacity["year"].isin(years))
                   & capacity["technology"].isin(CAPACITY_TECHS)]
    wide = cap.pivot_table(
        index=["iso3", "year"], columns="technology",
        values="capacity_mw", aggfunc="sum",
    )
    complete = wide.dropna().reset_index()
    cap_counts = complete.groupby("iso3")["year"].nunique()
    cap_ids = set(cap_counts[cap_counts == len(years)].index)

    pop = population_fused[(population_fused["year"].isin(years))
                           & (population_fused["iso3"] != "")]
    pop_counts = pop.groupby("iso3")["year"].nunique()
    pop_ids = set(pop_counts[pop_counts == len(years)].index)
    return sorted(cap_ids.intersection(pop_ids))


def _ci_fields(prefix: str, point: float, draws: np.ndarray) -> dict:
    """Return the named low/high confidence-interval fields for an output."""
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        prefix: float(point),
        f"{prefix}_ci_low": float(lo),
        f"{prefix}_ci_high": float(hi),
    }


def mc_world_percapita_series(capacity: pd.DataFrame,
                              population_fused: pd.DataFrame,
                              scenario: str | dict = DEFAULT_SCENARIO,
                              n_draws: int = MC_DRAWS,
                              seed: int = RANDOM_SEED,
                              fixed_countries: list[str] | None = None,
                              ) -> pd.DataFrame:
    """World series with matched numerators/denominators and coverage.

    Four distinct indicators are emitted:

    * reporting-country capacity per reporting-country person;
    * reported capacity per global person (reported numerator, global denominator);
    * fixed-complete-panel capacity per fixed-panel person;
    * fixed-panel reported capacity per global person.

    Coverage and classification/version uncertainty apply only where stated in
    the output schema; they are never presented as calibrated global capacity.
    """
    assumptions = _assumptions(scenario)
    fixed = (fixed_country_set(capacity, population_fused)
             if fixed_countries is None else sorted(set(fixed_countries)))
    rows = []
    for year in range(FIRST_YEAR, LATEST_YEAR + 1):
        rng = np.random.default_rng(seed + year)
        merged, cap_draws, pop_draws, pop_global = \
            _simulate_country_components(
                capacity, population_fused, year, assumptions, n_draws, rng,
            )
        world = population_fused[
            (population_fused["entity"] == "World")
            & (population_fused["year"] == year)
        ]
        if merged.empty or world.empty:
            continue
        world_pop = float(world.iloc[0]["population_fused"])
        if world_pop <= 0:
            continue

        cap_sum = float(merged["capacity_mw"].sum())
        pop_sum = float(merged["population_fused"].sum())
        cap_draws_sum = cap_draws.sum(axis=1)
        pop_draws_sum = pop_draws.sum(axis=1)

        world_empirical_sigma = float(world.iloc[0]["sigma_pop_abs"]) / world_pop
        world_pop_sigma = max(
            world_empirical_sigma,
            assumptions["population_independent_rel_sigma_floor"],
        )
        global_pop_draws = (
            world_pop
            * _lognormal_multiplier(rng, world_pop_sigma, (n_draws,))
            * pop_global
        )
        coverage_mult = _lognormal_multiplier(
            rng, assumptions["coverage_rel_sigma"], (n_draws,),
        )
        capacity_reporters = capacity[
            (capacity["year"] == year)
            & capacity["technology"].isin(CAPACITY_TECHS)
        ]

        reporting_pc_draws = cap_draws_sum * 1e6 / pop_draws_sum
        reported_global_draws = (
            cap_draws_sum * coverage_mult * 1e6 / global_pop_draws
        )
        row = {
            "year": year,
            "capacity_reporting_countries": int(
                capacity_reporters["iso3"].nunique()
            ),
            "matched_reporting_countries": int(len(merged)),
            "n_reporters_all_three_technologies": int(
                (merged["n_capacity_technologies"] == len(CAPACITY_TECHS)).sum()
            ),
            "matched_reporting_country_capacity_mw": cap_sum,
            "reporting_country_population": pop_sum,
            "global_population": world_pop,
            "population_coverage_pct": pop_sum / world_pop * 100.0,
            "global_population_empirical_sigma_rel": world_empirical_sigma,
            "global_population_independent_sigma_rel_used": world_pop_sigma,
            "coverage_rel_sigma_assumption": assumptions["coverage_rel_sigma"],
            "classification_version_rel_sigma_assumption": assumptions[
                "classification_version_rel_sigma"
            ],
            "fixed_country_set_size": len(fixed),
        }
        row.update(_ci_fields(
            "reporting_country_w_per_capita",
            cap_sum * 1e6 / pop_sum, reporting_pc_draws,
        ))
        row.update(_ci_fields(
            "reported_capacity_per_global_person",
            cap_sum * 1e6 / world_pop, reported_global_draws,
        ))

        fixed_mask = merged["iso3"].isin(fixed).to_numpy()
        if fixed_mask.any():
            fixed_cap = float(merged.loc[fixed_mask, "capacity_mw"].sum())
            fixed_pop = float(merged.loc[fixed_mask, "population_fused"].sum())
            fixed_cap_draws = cap_draws[:, fixed_mask].sum(axis=1)
            fixed_pop_draws = pop_draws[:, fixed_mask].sum(axis=1)
            row.update({
                "fixed_country_set_capacity_mw": fixed_cap,
                "fixed_country_set_population": fixed_pop,
                "fixed_country_set_population_coverage_pct":
                    fixed_pop / world_pop * 100.0,
            })
            row.update(_ci_fields(
                "fixed_country_set_w_per_capita",
                fixed_cap * 1e6 / fixed_pop,
                fixed_cap_draws * 1e6 / fixed_pop_draws,
            ))
            row.update(_ci_fields(
                "fixed_country_set_reported_capacity_per_global_person",
                fixed_cap * 1e6 / world_pop,
                fixed_cap_draws * 1e6 / global_pop_draws,
            ))
        else:
            for name in (
                "fixed_country_set_capacity_mw",
                "fixed_country_set_population",
                "fixed_country_set_population_coverage_pct",
                "fixed_country_set_w_per_capita",
                "fixed_country_set_w_per_capita_ci_low",
                "fixed_country_set_w_per_capita_ci_high",
                "fixed_country_set_reported_capacity_per_global_person",
                "fixed_country_set_reported_capacity_per_global_person_ci_low",
                "fixed_country_set_reported_capacity_per_global_person_ci_high",
            ):
                row[name] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def uncertainty_sensitivity(capacity: pd.DataFrame,
                            population_fused: pd.DataFrame,
                            n_draws: int = MC_DRAWS,
                            seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Compare pre-declared low/central/high uncertainty scenarios."""
    rows = []
    for name in UNCERTAINTY_SCENARIOS:
        pc, draws = mc_percapita_capacity(
            capacity, population_fused, scenario=name,
            n_draws=n_draws, seed=seed, return_draws=True,
        )
        pairs = pairwise_rank_comparisons(pc, draws, top_n=5)
        verdict = top5_rank_conclusion(pc, pairs)
        world = mc_world_percapita_series(
            capacity, population_fused, scenario=name,
            n_draws=n_draws, seed=seed,
        )
        last = world.iloc[-1]
        rows.append({
            "scenario": name,
            "median_country_ci_rel_halfwidth_pct":
                float(pc["ci_rel_pct"].median()),
            "top5_n_significant_unadjusted_95":
                verdict["n_significant_unadjusted_95"],
            "top5_n_significant_bonferroni":
                verdict["n_significant_bonferroni_top5"],
            "top5_conclusion": verdict["conclusion"],
            "reporting_country_w_per_capita_2024":
                last["reporting_country_w_per_capita"],
            "reporting_country_ci_rel_halfwidth_pct_2024":
                (last["reporting_country_w_per_capita_ci_high"]
                 - last["reporting_country_w_per_capita_ci_low"])
                / 2.0 / last["reporting_country_w_per_capita"] * 100.0,
            "reported_capacity_per_global_person_2024":
                last["reported_capacity_per_global_person"],
            "reported_capacity_global_ci_rel_halfwidth_pct_2024":
                (last["reported_capacity_per_global_person_ci_high"]
                 - last["reported_capacity_per_global_person_ci_low"])
                / 2.0 / last["reported_capacity_per_global_person"] * 100.0,
            "population_coverage_pct_2024":
                last["population_coverage_pct"],
        })
    return pd.DataFrame(rows)
