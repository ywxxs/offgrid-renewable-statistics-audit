# -*- coding: utf-8 -*-
"""Shared Monte Carlo shocks for off-grid capacity uncertainty."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OffgridSimulation:
    table: pd.DataFrame
    global_summary: pd.DataFrame
    global_covariance: pd.DataFrame
    ranking_draws: pd.DataFrame | None
    capacity_draws: np.ndarray | None
    population_draws: np.ndarray | None


def _factor_keys(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, list[str]]:
    """Build composite factor keys from the given columns for shared-term grouping."""
    keys = frame[columns].fillna("missing").astype(str).agg("|".join, axis=1)
    codes, uniques = pd.factorize(keys, sort=True)
    return codes.astype(int), uniques.tolist()


def simulate_offgrid(
    d: pd.DataFrame,
    *,
    n_draws: int = 4000,
    seed: int = 2026,
    region_sigma: float = 0.02,
    vintage_sigma: float = 0.01,
    population_sigma: float = 0.005,
    ranking_year: int | None = None,
    chunk_size: int = 400,
    return_draws: bool = False,
) -> OffgridSimulation:
    """Simulate capacity with shared region-year-vintage and vintage shocks.

    Country-year errors are independent. Every row in the same
    (region, year, source_vintage) cell receives exactly the same region shock,
    and every row in a source vintage receives exactly the same vintage shock.
    The resulting draws are used for country intervals, global aggregates and
    the saved ranking-year paired-comparison draws.
    """
    required = {
        "iso3", "region", "year", "source_vintage", "off_cap_used",
        "sigma_country_used", "pop",
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"missing simulation columns: {sorted(missing)}")

    x = d.copy().reset_index(drop=True)
    x["source_vintage"] = x["source_vintage"].fillna("unspecified").astype(str)
    x["region"] = x["region"].fillna("missing").astype(str)
    x["country_shock_id"] = "country:" + x["iso3"].astype(str)
    x["region_year_vintage_shock_id"] = (
        "region_year_vintage:"
        + x["region"] + "|" + x["year"].astype(str) + "|" + x["source_vintage"]
    )
    x["vintage_common_shock_id"] = "vintage:" + x["source_vintage"]

    n = len(x)
    if n_draws < 2:
        raise ValueError("n_draws must be at least 2")
    cap = x["off_cap_used"].to_numpy(dtype=float)
    sigma_country = x["sigma_country_used"].to_numpy(dtype=float)
    pop = x["pop"].to_numpy(dtype=float)
    if not (np.isfinite(cap).all() and (cap > 0).all()):
        raise ValueError("off_cap_used must be finite and positive")
    if not (np.isfinite(sigma_country).all() and (sigma_country >= 0).all()):
        raise ValueError("sigma_country_used must be finite and non-negative")

    reg_codes, reg_ids = _factor_keys(x, ["region", "year", "source_vintage"])
    vint_codes, vint_ids = _factor_keys(x, ["source_vintage"])
    rng = np.random.default_rng(seed)
    region_shocks = rng.normal(0.0, region_sigma, size=(len(reg_ids), n_draws))
    vintage_shocks = rng.normal(0.0, vintage_sigma, size=(len(vint_ids), n_draws))

    point = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    cap_lo = np.full(n, np.nan)
    cap_hi = np.full(n, np.nan)
    years = sorted(x["year"].unique().tolist())
    cap_totals = {year: np.zeros(n_draws) for year in years}
    pop_totals = {year: np.zeros(n_draws) for year in years}
    ranking_blocks: list[pd.DataFrame] = []
    capacity_draws = np.full((n, n_draws), np.nan) if return_draws else None
    population_draws = np.full((n, n_draws), np.nan) if return_draws else None

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        ch = np.arange(start, stop)
        m = len(ch)
        country_noise = rng.normal(
            0.0, sigma_country[ch, None], size=(m, n_draws))
        region_noise = region_shocks[reg_codes[ch], :]
        vintage_noise = vintage_shocks[vint_codes[ch], :]
        cap_draws = np.exp(
            np.log(cap[ch, None]) + country_noise + region_noise + vintage_noise)
        pop_draws = np.clip(
            pop[ch, None] * rng.normal(1.0, population_sigma, size=(m, n_draws)),
            1.0,
            None,
        )
        wc_draws = cap_draws * 1e6 / pop_draws

        point[ch] = np.median(wc_draws, axis=1)
        lo[ch] = np.percentile(wc_draws, 2.5, axis=1)
        hi[ch] = np.percentile(wc_draws, 97.5, axis=1)
        cap_lo[ch] = np.percentile(cap_draws, 2.5, axis=1)
        cap_hi[ch] = np.percentile(cap_draws, 97.5, axis=1)
        if return_draws:
            capacity_draws[ch, :] = cap_draws
            population_draws[ch, :] = pop_draws

        for year in x.iloc[ch]["year"].unique():
            local = np.flatnonzero(x.iloc[ch]["year"].to_numpy() == year)
            rows = ch[local]
            cap_totals[year] += cap_draws[local, :].sum(axis=0)
            pop_totals[year] += pop_draws[local, :].sum(axis=0)

        if ranking_year is not None:
            for local, row_idx in enumerate(ch):
                row = x.iloc[row_idx]
                if int(row["year"]) != int(ranking_year):
                    continue
                draw_ids = np.arange(n_draws, dtype=int)
                ranking_blocks.append(pd.DataFrame({
                    "iso3": row["iso3"],
                    "draw_id": draw_ids,
                    "offgrid_renewable_capacity_w_per_capita": wc_draws[local, :],
                    "offgrid_renewable_capacity_mw": cap_draws[local, :],
                    "country_shock_id": row["country_shock_id"],
                    "region_year_vintage_shock_id": row["region_year_vintage_shock_id"],
                    "vintage_common_shock_id": row["vintage_common_shock_id"],
                    "log_country_shock": country_noise[local, :],
                    "log_region_year_vintage_shock": region_noise[local, :],
                    "log_vintage_common_shock": vintage_noise[local, :],
                }))

    x["offgrid_capacity_ci_low_mw"] = cap_lo
    x["offgrid_capacity_ci_high_mw"] = cap_hi
    x["offgrid_point"] = point
    x["offgrid_ci_low"] = lo
    x["offgrid_ci_high"] = hi
    x["mc_seed"] = seed
    x["mc_draws"] = n_draws

    global_rows = []
    for year in years:
        idx = np.flatnonzero(x["year"].to_numpy() == year)
        cy = x.iloc[idx]
        totals = cap_totals[year]
        pops = pop_totals[year]
        point_cap = float(cap[idx].sum())
        point_pop = float(pop[idx].sum())
        country_var = float(np.sum((cap[idx] * sigma_country[idx]) ** 2))

        region_var = 0.0
        for _, group in cy.groupby(["region", "year", "source_vintage"], sort=False):
            gidx = group.index.to_numpy(dtype=int)
            region_var += float((cap[gidx].sum() * region_sigma) ** 2)
        vintage_var = 0.0
        for _, group in cy.groupby("source_vintage", sort=False):
            gidx = group.index.to_numpy(dtype=int)
            vintage_var += float((cap[gidx].sum() * vintage_sigma) ** 2)
        analytic_var = country_var + region_var + vintage_var
        empirical_var = float(np.var(totals, ddof=1))
        wc_totals = totals * 1e6 / pops
        global_rows.append({
            "year": int(year),
            "n_countries": len(idx),
            "reporting_country_offgrid_capacity_mw": point_cap,
            "reporting_country_offgrid_capacity_mean_mw": float(np.mean(totals)),
            "reporting_country_offgrid_capacity_ci_low_mw": float(np.percentile(totals, 2.5)),
            "reporting_country_offgrid_capacity_ci_high_mw": float(np.percentile(totals, 97.5)),
            "reporting_country_offgrid_capacity_variance_mw2": empirical_var,
            "country_variance_contribution_mw2": country_var,
            "region_year_vintage_variance_contribution_mw2": region_var,
            "vintage_common_variance_contribution_mw2": vintage_var,
            "first_order_variance_total_mw2": analytic_var,
            "country_variance_share": country_var / analytic_var if analytic_var > 0 else np.nan,
            "region_year_vintage_variance_share": region_var / analytic_var if analytic_var > 0 else np.nan,
            "vintage_common_variance_share": vintage_var / analytic_var if analytic_var > 0 else np.nan,
            "reporting_country_population": point_pop,
            "reporting_country_population_ci_low": float(np.percentile(pops, 2.5)),
            "reporting_country_population_ci_high": float(np.percentile(pops, 97.5)),
            "reporting_country_offgrid_capacity_w_per_capita": point_cap * 1e6 / point_pop,
            "reporting_country_offgrid_capacity_w_per_capita_mean": float(np.mean(wc_totals)),
            "reporting_country_offgrid_capacity_w_per_capita_ci_low": float(np.percentile(wc_totals, 2.5)),
            "reporting_country_offgrid_capacity_w_per_capita_ci_high": float(np.percentile(wc_totals, 97.5)),
            "population_scope": "reporting_countries_only",
            "shock_model": "independent_country_year+shared_region_year_vintage+shared_vintage_common",
            "mc_seed": seed,
            "mc_draws": n_draws,
        })
    global_summary = pd.DataFrame(global_rows)

    cov_rows = []
    total_matrix = np.vstack([cap_totals[year] for year in years])
    cov = np.cov(total_matrix, ddof=1)
    if len(years) == 1:
        cov = np.array([[float(np.var(total_matrix[0], ddof=1))]])
    corr = np.corrcoef(total_matrix)
    if len(years) == 1:
        corr = np.array([[1.0]])
    for i, yi in enumerate(years):
        for j, yj in enumerate(years):
            cov_rows.append({
                "row_year": int(yi),
                "column_year": int(yj),
                "covariance_mw2": float(cov[i, j]),
                "correlation": float(corr[i, j]),
                "mc_seed": seed,
                "mc_draws": n_draws,
            })
    global_covariance = pd.DataFrame(cov_rows)
    ranking_draws = (
        pd.concat(ranking_blocks, ignore_index=True)
        if ranking_blocks else None
    )
    return OffgridSimulation(
        table=x,
        global_summary=global_summary,
        global_covariance=global_covariance,
        ranking_draws=ranking_draws,
        capacity_draws=capacity_draws,
        population_draws=population_draws,
    )


def synthetic_truth_coverage(
    *,
    n_regions: int = 6,
    n_countries: int = 8,
    n_years: int = 4,
    n_vintages: int = 6,
    n_draws: int = 2000,
    seed: int = 9091,
) -> tuple[pd.DataFrame, dict]:
    """Check country, region-year-vintage, vintage and global CI coverage."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_regions):
        for c in range(n_countries):
            for y in range(n_years):
                for v in range(n_vintages):
                    rows.append({
                        "iso3": f"C{r:02d}{c:02d}",
                        "region": f"R{r:02d}",
                        "year": 2019 + y,
                        "source_vintage": f"V{v:02d}",
                        "true_capacity_mw": float(np.exp(rng.normal(np.log(100.0), 0.5))),
                    })
    truth = pd.DataFrame(rows)
    reg_codes, _ = _factor_keys(truth, ["region", "year", "source_vintage"])
    vint_codes, _ = _factor_keys(truth, ["source_vintage"])
    sigma_country, sigma_region, sigma_vintage = 0.10, 0.04, 0.02
    obs_country = rng.normal(0.0, sigma_country, size=len(truth))
    obs_region = rng.normal(0.0, sigma_region, size=int(reg_codes.max()) + 1)
    obs_vintage = rng.normal(0.0, sigma_vintage, size=int(vint_codes.max()) + 1)
    observed = truth["true_capacity_mw"].to_numpy() * np.exp(
        obs_country + obs_region[reg_codes] + obs_vintage[vint_codes])
    d = truth.copy()
    d["off_cap_used"] = observed
    d["sigma_country_used"] = sigma_country
    d["pop"] = 1_000_000.0
    sim = simulate_offgrid(
        d,
        n_draws=n_draws,
        seed=seed + 1,
        region_sigma=sigma_region,
        vintage_sigma=sigma_vintage,
        return_draws=True,
    )
    draws = sim.capacity_draws
    if draws is None:
        raise RuntimeError("synthetic simulation did not return draws")

    coverage_rows = []
    for i, row in truth.iterrows():
        low, high = np.percentile(draws[i], [2.5, 97.5])
        coverage_rows.append({
            "level": "country",
            "group_id": f"{row['iso3']}|{row['year']}|{row['source_vintage']}",
            "n_cells": 1,
            "truth": float(row["true_capacity_mw"]),
            "mean": float(draws[i].mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "covered": bool(low <= row["true_capacity_mw"] <= high),
        })
    for keys, group in truth.groupby(["region", "year", "source_vintage"], sort=True):
        idx = group.index.to_numpy(dtype=int)
        totals = draws[idx, :].sum(axis=0)
        low, high = np.percentile(totals, [2.5, 97.5])
        target = float(group["true_capacity_mw"].sum())
        coverage_rows.append({
            "level": "region_year_vintage",
            "group_id": "|".join(map(str, keys)),
            "n_cells": len(idx),
            "truth": target,
            "mean": float(totals.mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "covered": bool(low <= target <= high),
        })
    for vintage, group in truth.groupby("source_vintage", sort=True):
        idx = group.index.to_numpy(dtype=int)
        totals = draws[idx, :].sum(axis=0)
        low, high = np.percentile(totals, [2.5, 97.5])
        target = float(group["true_capacity_mw"].sum())
        coverage_rows.append({
            "level": "vintage",
            "group_id": str(vintage),
            "n_cells": len(idx),
            "truth": target,
            "mean": float(totals.mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "covered": bool(low <= target <= high),
        })
    totals = draws.sum(axis=0)
    low, high = np.percentile(totals, [2.5, 97.5])
    target = float(truth["true_capacity_mw"].sum())
    coverage_rows.append({
        "level": "global",
        "group_id": "all",
        "n_cells": len(truth),
        "truth": target,
        "mean": float(totals.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "covered": bool(low <= target <= high),
    })
    coverage = pd.DataFrame(coverage_rows)

    within_region_cov = []
    for _, group in truth.groupby(["region", "year", "source_vintage"], sort=True):
        idx = group.index.to_numpy(dtype=int)
        if len(idx) < 2:
            continue
        c = np.cov(draws[idx, :], ddof=1)
        within_region_cov.append(float(c[np.triu_indices_from(c, k=1)].mean()))
    cross_year_cov = []
    for _, group in truth.groupby(["iso3", "source_vintage"], sort=True):
        idx = group.index.to_numpy(dtype=int)
        if len(idx) < 2:
            continue
        c = np.cov(draws[idx, :], ddof=1)
        cross_year_cov.append(float(c[np.triu_indices_from(c, k=1)].mean()))
    cross_region_cov = []
    for _, group in truth.groupby(["year", "source_vintage"], sort=True):
        idx = group.index.to_numpy(dtype=int)
        if len(idx) < 2:
            continue
        c = np.cov(draws[idx, :], ddof=1)
        cross_region_cov.append(float(c[np.triu_indices_from(c, k=1)].mean()))

    summary = coverage.groupby("level", as_index=False).agg(
        n_groups=("covered", "size"),
        n_covered=("covered", "sum"),
        coverage_rate=("covered", "mean"),
    )
    diagnostics = {
        "seed": seed,
        "n_draws": n_draws,
        "n_cells": len(truth),
        "sigma_country": sigma_country,
        "sigma_region_year_vintage": sigma_region,
        "sigma_vintage_common": sigma_vintage,
        "coverage": summary.to_dict(orient="records"),
        "mean_within_region_year_vintage_covariance_mw2": float(np.mean(within_region_cov)),
        "mean_cross_year_same_country_vintage_covariance_mw2": float(np.mean(cross_year_cov)),
        "mean_cross_region_same_year_vintage_covariance_mw2": float(np.mean(cross_region_cov)),
        "independent_country_error_covariance_assumption": 0.0,
        "interpretation": "synthetic coverage and covariance diagnostic; not external calibration",
    }
    return coverage, diagnostics
