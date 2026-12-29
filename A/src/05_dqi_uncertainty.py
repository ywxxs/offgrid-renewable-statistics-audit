# -*- coding: utf-8 -*-
"""
05_dqi_uncertainty.py — descriptive DQI scoring + shared-shock uncertainty propagation and backtests.

The DQI serves audit prioritisation and sensitivity analysis only; it is never converted into a reliability probability.
Off-grid capacity error decomposes into country revision error, shared region–year–version error and shared version error;
population error propagates separately. The total-renewable construct and the off-grid renewable sub-indicator are output separately.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import revision as R
import uncertainty as U

warnings.filterwarnings("ignore")

PROCESSED, TABLES = C.PROCESSED, C.TABLES
N_MC = 4_000
POP_REL_SIGMA = 0.005
REGION_COMMON_LOG_SIGMA = 0.02
VINTAGE_COMMON_LOG_SIGMA = 0.01
RANKING_YEAR = 2022


def compute_dqi() -> pd.DataFrame:
    """Compute a descriptive DQI; missing dimensions never earn credit."""
    master = pd.read_parquet(PROCESSED / "offgrid_master.parquet")
    flags_path = TABLES / "offgrid_validation_flags.csv"
    flags = pd.read_csv(flags_path) if flags_path.exists() else pd.DataFrame()
    cells = R.compute_revision_rates()

    core = ["offgrid_renewable_capacity_mw", "offgrid_renewable_generation_gwh",
            "Population", "access_pct"]
    d1 = master.assign(
        miss=master[core].isna().sum(axis=1) / len(core)).rename(columns={"miss": "d1_missing"})

    csum = R.country_revision_summary(cells)[["iso3", "rel_abs_mean"]].rename(
        columns={"rel_abs_mean": "d2_revision"})
    d = d1.merge(csum, on="iso3", how="left")

    attr = pd.read_csv(TABLES / "reconciliation_attribution.csv")
    d3 = attr.groupby("iso3")["abs_log_gap"].mean().rename("d3_cross_source").reset_index()
    d = d.merge(d3, on="iso3", how="left")

    if len(flags):
        flag_keys = flags[["iso3", "year"]].drop_duplicates()
        numerator = flag_keys.groupby("iso3").size().rename("n_flagged_years")
        denominator = master.groupby("iso3")["year"].nunique().rename("n_reported_years")
        rate = (numerator / denominator).rename("d4_flag_rate").reset_index()
        d4_scope = C.OFFGRID_PANEL_SCOPE
    else:
        val = pd.read_parquet(PROCESSED / "irena_2024_validated.parquet")
        fcols = [c for c in val.columns if c.startswith("flag_")]
        fcols = [c for c in fcols if c != "flag_source_discrepancy"]
        n_flag = val[fcols].any(axis=1).groupby(val["iso3"]).mean().rename("d4_flag_rate")
        rate = n_flag.reset_index()
        d4_scope = C.GENERIC_IRENA_SCOPE
    d = d.merge(rate, on="iso3", how="left")
    d["d4_flag_rate"] = d["d4_flag_rate"].fillna(0.0)
    d["d4_flag_scope"] = d4_scope

    yrs = d.groupby("iso3")["year"].agg(["min", "max", "count"])
    yrs["span"] = yrs["max"] - yrs["min"] + 1
    yrs["d5_continuity"] = yrs["count"] / yrs["span"]
    d = d.merge(yrs[["d5_continuity"]], on="iso3", how="left")

    def norm01(s):
        """Rank-normalise a series to the 0-1 interval."""
        return s.rank(pct=True)

    d["DQ1"] = 1 - norm01(d["d1_missing"])
    d["DQ2"] = 1 - norm01(d["d2_revision"])
    d["DQ3"] = 1 - norm01(d["d3_cross_source"])
    d["DQ4"] = 1 - norm01(d["d4_flag_rate"])
    d["DQ5"] = norm01(d["d5_continuity"])
    dim_cols = ["DQ1", "DQ2", "DQ3", "DQ4", "DQ5"]
    d["n_dimensions"] = d[dim_cols].notna().sum(axis=1)
    d["dqi_raw"] = d[dim_cols].mean(axis=1, skipna=True)
    d["dqi"] = np.where(
        d["n_dimensions"] >= 3,
        100 / (1 + np.exp(-2 * (d["dqi_raw"] - 0.5))),
        np.nan,
    )
    d["dqi_status"] = np.where(
        d["n_dimensions"] >= 3, "descriptive_score", "insufficient_dimensions")

    keep = ["iso3", "irena_name", "region", "year", "offgrid_renewable_capacity_mw",
            "offgrid_renewable_w_per_capita", "Population", "access_pct", "gdp_pc_usd",
            "d1_missing", "d2_revision", "d3_cross_source", "d4_flag_rate", "d4_flag_scope",
            "d5_continuity", "DQ1", "DQ2", "DQ3", "DQ4", "DQ5",
            "n_dimensions", "dqi_raw", "dqi", "dqi_status"]
    d = d[[c for c in keep if c in d.columns]]
    d.to_csv(TABLES / "dqi_scores.csv", index=False)

    sub = d[dim_cols].dropna()
    if len(sub) >= 5:
        pca = PCA(n_components=5).fit(sub)
        print("  DQI five-dimension PCA (describing collinearity, not validating weights):")
        print(f"    explained variance ratio: {np.round(pca.explained_variance_ratio_, 3)}")
        if pca.explained_variance_ratio_[0] > 0.5:
            print("    → first component > 50%, the dimensions are redundant; this cannot support equal weighting.")
        else:
            print("    → first component ≤ 50%; PCA still cannot validate weights.")
    print("    The DQI is a descriptive audit score only, never interpreted as a reliability probability.")
    d.to_parquet(PROCESSED / "dqi_table.parquet", index=False)
    print(f"  DQI table: {len(d)} rows; {int(d['dqi'].notna().sum())} rows with valid scores")
    return d


def _capacity_panel() -> pd.DataFrame:
    """Load the authoritative capacity panel aggregated to country-year rows."""
    panel = C.load_offgrid_panel()
    return panel.pivot_table(index="iso3", columns="year", values="capacity_mw")


def _imputation_method_wides(pnl: pd.DataFrame, dqi: pd.DataFrame,
                             seed: int = 2026) -> dict[str, pd.DataFrame]:
    """Impute missing country-year capacities under several methods to expose imputation sensitivity."""
    countries = list(pnl.index)
    years = list(pnl.columns)
    lin_wide = pnl.interpolate(axis=1, limit_area="inside")

    aux = dqi.groupby("iso3").agg(
        log_pop=("Population", lambda s: np.log(s.dropna().iloc[-1]) if s.notna().any() else np.nan),
        log_gdp=("gdp_pc_usd", lambda s: np.log(s.dropna().iloc[-1]) if s.notna().any() else np.nan),
    ).reindex(countries)

    feats = np.log1p(pnl)
    feats["log_pop"] = aux["log_pop"].values
    feats["log_gdp"] = aux["log_gdp"].values
    mat = feats.to_numpy(dtype=float)
    n_year_cols = len(years)

    mice_wides = []
    for m in range(5):
        imp = IterativeImputer(max_iter=10, random_state=seed + m, sample_posterior=True)
        filled = imp.fit_transform(mat)
        mice_wides.append(pd.DataFrame(
            np.expm1(filled[:, :n_year_cols]), index=countries, columns=years).clip(lower=0))

    imp = KNNImputer(n_neighbors=5, weights="distance")
    filled = imp.fit_transform(mat)
    knn_wide = pd.DataFrame(np.expm1(filled[:, :n_year_cols]),
                            index=countries, columns=years).clip(lower=0)
    return {
        "linear": lin_wide,
        "mice": pd.concat(mice_wides).groupby(level=0).mean(),
        "knn": knn_wide,
    }


def _stack_caps(w: pd.DataFrame) -> pd.Series:
    """Stack a wide country-by-year frame into a long frame with capacity values."""
    s = w.stack()
    s.index.names = ["iso3", "year"]
    return s


def impute_offgrid_missing(dqi: pd.DataFrame) -> pd.DataFrame:
    """Three-method imputation with masking-independent uncertainty bookkeeping."""
    pnl = _capacity_panel()
    methods = _imputation_method_wides(pnl, dqi)

    lin_s = _stack_caps(methods["linear"]).rename("linear")
    mice_s = _stack_caps(methods["mice"]).rename("mice")
    knn_s = _stack_caps(methods["knn"]).rename("knn")
    grid = pd.concat([lin_s, mice_s, knn_s], axis=1).reset_index()
    grid["n_methods"] = grid[["linear", "mice", "knn"]].notna().sum(axis=1)

    miss_mask = pnl.stack().isna().rename("was_missing").reset_index()
    grid = grid.merge(miss_mask, on=["iso3", "year"], how="left")
    imp_cells = grid[grid["was_missing"] & (grid["n_methods"] > 0)].copy()
    ests = imp_cells[["linear", "mice", "knn"]].to_numpy(dtype=float)
    imp_cells["estimate_mw"] = np.nanmean(ests, axis=1)
    log_ests = np.log(np.clip(ests, 1e-3, None))
    with np.errstate(invalid="ignore"):
        between_log = np.nanvar(log_ests, axis=1, ddof=0)
    pos = pnl.stack()
    pos = pos[pos > 0]
    logdiff = np.log(pos).groupby(level=0).diff().dropna()
    within_log = float(logdiff.std()) if len(logdiff) > 10 else 0.3
    imp_cells["rel_uncertainty"] = np.sqrt(
        np.nan_to_num(between_log) + within_log ** 2)
    imp_cells["uncertainty_mw"] = imp_cells["estimate_mw"] * imp_cells["rel_uncertainty"]
    out = imp_cells[["iso3", "year", "estimate_mw", "uncertainty_mw",
                     "rel_uncertainty", "n_methods", "linear", "mice", "knn"]]
    out = out[out["estimate_mw"].notna() & (out["estimate_mw"] > 0)]
    out.to_csv(TABLES / "imputed_with_uncertainty.csv", index=False)
    print(f"  imputation: {len(out)} missing cells; between-method and within-method uncertainty retained")
    return out


def _simulation_input(dqi: pd.DataFrame, imputed: pd.DataFrame) -> pd.DataFrame:
    """Assemble the Monte Carlo input frame (point values plus per-country sigma) for the uncertainty run."""
    fusion = pd.read_csv(TABLES / "reconciliation_fusion.csv")
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[
        ["iso3", "irena_name", "region"]]
    panel = C.load_offgrid_panel()
    off = C.offgrid_country_year(panel)
    pop = dqi.groupby(["iso3", "year"], as_index=False).agg(pop=("Population", "first"))
    d = fusion[["iso3", "year", "fused_wc", "fused_ci_low", "fused_ci_high"]].merge(
        off, on=["iso3", "year"], how="left").merge(pop, on=["iso3", "year"], how="left")
    d = d.merge(ref, on="iso3", how="left")
    d = d.dropna(subset=["fused_wc"]).copy()
    d["sigma_log_cap_total"] = (
        np.log(d["fused_ci_high"]) - np.log(d["fused_ci_low"])) / (2 * 1.96)

    cells = R.compute_revision_rates()
    rev = cells[cells["revision_class"] == "revised"].copy()
    rev["abs_log_revision"] = np.abs(np.log(
        rev["cap_2024"].clip(lower=R.EPS) /
        rev["cap_2021"].clip(lower=R.EPS)))
    country_sigma = (rev.groupby("iso3")["abs_log_revision"]
                     .median().mul(1.4826).rename("sigma_country"))
    global_sigma = float(country_sigma.median()) if len(country_sigma) else 0.20
    global_sigma = float(np.clip(global_sigma, 0.05, 1.0))
    d = d.merge(country_sigma, on="iso3", how="left")
    d["sigma_country"] = d["sigma_country"].fillna(global_sigma).clip(0.05, 1.0)
    d["sigma_region_common"] = REGION_COMMON_LOG_SIGMA
    d["sigma_vintage_common"] = VINTAGE_COMMON_LOG_SIGMA

    imp = imputed.rename(columns={
        "estimate_mw": "off_cap_imp",
        "rel_uncertainty": "sigma_imputation",
    })[["iso3", "year", "off_cap_imp", "sigma_imputation"]]
    d = d.merge(imp, on=["iso3", "year"], how="left")
    was_imputed = d["offgrid_renewable_capacity_mw"].isna() & d["off_cap_imp"].notna()
    d["was_imputed"] = was_imputed
    d["off_cap_used"] = d["offgrid_renewable_capacity_mw"].where(~was_imputed, d["off_cap_imp"])
    base_sigma = np.where(
        was_imputed,
        np.sqrt(d["sigma_country"] ** 2 + d["sigma_imputation"].fillna(0.0) ** 2),
        d["sigma_country"],
    )
    d["sigma_country_used"] = base_sigma
    d["sigma_log_cap_offgrid"] = np.sqrt(
        base_sigma ** 2 + REGION_COMMON_LOG_SIGMA ** 2
        + VINTAGE_COMMON_LOG_SIGMA ** 2)
    d["capacity_uncertainty_source"] = np.where(
        was_imputed, "revision+imputation+region+vintage", "revision+region+vintage")
    vintages = panel["source_vintage"].dropna().astype(str).unique().tolist()
    d["source_vintage"] = vintages[0] if len(vintages) == 1 else "mixed_source_vintages"
    d["country_shock_id"] = "country:" + d["iso3"].astype(str)
    d["region_year_vintage_shock_id"] = (
        "region_year_vintage:" + d["region"].fillna("missing").astype(str)
        + "|" + d["year"].astype(str) + "|" + d["source_vintage"])
    d["vintage_common_shock_id"] = "vintage:" + d["source_vintage"]
    return d


def monte_carlo_sdg7(dqi: pd.DataFrame, imputed: pd.DataFrame) -> pd.DataFrame:
    """Propagate independent country and shared region/vintage shocks."""
    d = _simulation_input(dqi, imputed)
    valid = d[d["off_cap_used"].gt(0) & d["pop"].gt(0)].copy().reset_index(drop=True)
    sim = U.simulate_offgrid(
        valid,
        n_draws=N_MC,
        seed=2026,
        region_sigma=REGION_COMMON_LOG_SIGMA,
        vintage_sigma=VINTAGE_COMMON_LOG_SIGMA,
        population_sigma=POP_REL_SIGMA,
        ranking_year=RANKING_YEAR,
    )
    summary_cols = [
        "iso3", "year", "offgrid_capacity_ci_low_mw", "offgrid_capacity_ci_high_mw",
        "offgrid_point", "offgrid_ci_low", "offgrid_ci_high", "mc_seed", "mc_draws",
    ]
    d = d.merge(sim.table[summary_cols], on=["iso3", "year"], how="left")
    d["offgrid_share"] = d["off_cap_used"] / (
        d["fused_wc"] * d["pop"] / 1e6)
    d["population_scope"] = "reporting_country_population"

    out = d[[
        "iso3", "irena_name", "region", "year", "pop", "population_scope",
        "fused_wc", "fused_ci_low", "fused_ci_high", "sigma_log_cap_total",
        "off_cap_used", "was_imputed", "sigma_country_used",
        "sigma_region_common", "sigma_vintage_common", "sigma_log_cap_offgrid",
        "capacity_uncertainty_source", "offgrid_point", "offgrid_ci_low",
        "offgrid_ci_high", "offgrid_share", "source_vintage", "country_shock_id",
        "region_year_vintage_shock_id", "vintage_common_shock_id", "mc_seed", "mc_draws",
    ]].rename(columns={
        "fused_wc": "total_renewable_capacity_w_per_capita",
        "fused_ci_low": "total_renewable_capacity_ci_low",
        "fused_ci_high": "total_renewable_capacity_ci_high",
        "off_cap_used": "offgrid_renewable_capacity_mw",
        "offgrid_point": "offgrid_renewable_capacity_w_per_capita",
        "offgrid_ci_low": "offgrid_renewable_capacity_ci_low",
        "offgrid_ci_high": "offgrid_renewable_capacity_ci_high",
    })
    out.to_csv(TABLES / "sdg7_b1_with_ci.csv", index=False)
    if sim.ranking_draws is not None:
        sim.ranking_draws.to_parquet(
            PROCESSED / "sdg7_offgrid_mc_draws_2022.parquet", index=False)
    sim.global_summary.to_csv(TABLES / "global_covariance_summary.csv", index=False)
    sim.global_covariance.to_csv(TABLES / "global_covariance_matrix.csv", index=False)
    (PROCESSED / "global_covariance_summary.json").write_text(
        json.dumps({
            "summary": sim.global_summary.to_dict(orient="records"),
            "covariance_matrix": sim.global_covariance.to_dict(orient="records"),
            "shock_model": "independent_country_year+shared_region_year_vintage+shared_vintage_common",
            "interpretation": "reporting-country off-grid aggregate; not a global-complete estimate",
        }, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    ok = out.dropna(subset=["offgrid_renewable_capacity_ci_low"])
    width = ((ok["offgrid_renewable_capacity_ci_high"]
              - ok["offgrid_renewable_capacity_ci_low"])
             / ok["offgrid_renewable_capacity_w_per_capita"])
    print(f"  shared-shock Monte Carlo propagation ({N_MC} draws per cell): {len(out)} country-years")
    print(f"    with off-grid 95% CI: {len(ok)}; median relative width {width.median():.1%}")
    print("    error decomposition: independent country-year revision + shared region-year-version + shared version + population.")
    print("    The global aggregate and the 2022 ranking pairwise comparisons reuse the same shocks; no external calibration.")
    return out


def _error_metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    """Return MAE, RMSE and bias between synthetic truth and predictions."""
    err = pred - truth
    return {
        "n": int(len(truth)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err) / truth)),
        "bias_pct": float(np.mean(err / truth)),
        "median_ape": float(np.median(np.abs(err) / truth)),
    }


def masking_backtests(dqi: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mask observed imputation cells and one fusion source at a time."""
    pnl = _capacity_panel()
    observed = pnl.where(pnl.gt(0))
    candidates = np.argwhere(observed.notna().to_numpy())
    if len(candidates):
        rng = np.random.default_rng(5150)
        n_mask = min(len(candidates), 200, max(20, int(round(len(candidates) * 0.10))))
        chosen = candidates[rng.choice(len(candidates), size=n_mask, replace=False)]
        masked = observed.copy()
        for i, j in chosen:
            masked.iat[i, j] = np.nan
        methods = _imputation_method_wides(masked, dqi, seed=5150)
        methods["ensemble"] = pd.concat(
            [methods["linear"], methods["mice"], methods["knn"]]
        ).groupby(level=0).mean()
        truth = np.array([observed.iat[i, j] for i, j in chosen], dtype=float)
        cell_rows = []
        summary_rows = []
        for method, wide in methods.items():
            pred = np.array([wide.iat[i, j] for i, j in chosen], dtype=float)
            keep = np.isfinite(pred)
            if not keep.any():
                continue
            summary_rows.append({"method": method, **_error_metrics(truth[keep], pred[keep])})
            for (i, j), t, p in zip(chosen[keep], truth[keep], pred[keep]):
                cell_rows.append({
                    "method": method,
                    "iso3": pnl.index[i],
                    "year": int(pnl.columns[j]),
                    "truth_mw": float(t),
                    "prediction_mw": float(p),
                    "error_mw": float(p - t),
                    "absolute_percentage_error": float(abs(p - t) / t),
                })
        imp_cells = pd.DataFrame(cell_rows)
        imp_summary = pd.DataFrame(summary_rows)
    else:
        imp_cells = pd.DataFrame(columns=[
            "method", "iso3", "year", "truth_mw", "prediction_mw", "error_mw",
            "absolute_percentage_error"])
        imp_summary = pd.DataFrame(columns=[
            "method", "n", "mae", "rmse", "mape", "bias_pct", "median_ape"])
    imp_cells.to_csv(TABLES / "imputation_masking_backtest.csv", index=False)
    imp_summary.to_csv(TABLES / "imputation_masking_summary.csv", index=False)

    w = pd.read_csv(TABLES / "multi_source_wide.csv")
    source_cols = ["s1_irena_detail_wc", "s2_irena_published_wc", "s3_un_official_wc"]
    f = w.dropna(subset=source_cols).copy()
    f = f[(f[source_cols] > 0).all(axis=1)].reset_index(drop=True)
    if len(f):
        rng = np.random.default_rng(5151)
        idx = rng.choice(len(f), size=min(500, len(f)), replace=False)
        sample = f.iloc[idx].copy()
        fusion_cells = []
        fusion_summary = []
        for masked_source in source_cols:
            remaining = [c for c in source_cols if c != masked_source]
            pred = np.exp(np.median(np.log(sample[remaining].to_numpy(dtype=float)), axis=1))
            truth = sample[masked_source].to_numpy(dtype=float)
            fusion_summary.append({
                "masked_source": masked_source,
                **_error_metrics(truth, pred),
            })
            for pos, (_, row) in enumerate(sample.iterrows()):
                fusion_cells.append({
                    "masked_source": masked_source,
                    "iso3": row["iso3"],
                    "year": int(row["year"]),
                    "held_out_source_value_w_per_capita": float(truth[pos]),
                    "prediction_from_remaining_sources_w_per_capita": float(pred[pos]),
                    "absolute_percentage_error": float(abs(pred[pos] - truth[pos]) / truth[pos]),
                })
        fusion_cells = pd.DataFrame(fusion_cells)
        fusion_summary = pd.DataFrame(fusion_summary)
    else:
        fusion_cells = pd.DataFrame(columns=[
            "masked_source", "iso3", "year", "held_out_source_value_w_per_capita",
            "prediction_from_remaining_sources_w_per_capita", "absolute_percentage_error"])
        fusion_summary = pd.DataFrame(columns=[
            "masked_source", "n", "mae", "rmse", "mape", "bias_pct", "median_ape"])
    fusion_cells.to_csv(TABLES / "fusion_masking_backtest.csv", index=False)
    fusion_summary.to_csv(TABLES / "fusion_masking_summary.csv", index=False)

    payload = {
        "imputation": imp_summary.to_dict(orient="records"),
        "fusion": fusion_summary.to_dict(orient="records"),
        "imputation_scope": "mask observed positive canonical-panel cells; held-out values are reporting truth",
        "fusion_scope": "mask one same-progeny source; held-out source recovery is not independent truth calibration",
        "external_calibration": False,
    }
    (PROCESSED / "masking_backtest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"  imputation masking backtest: {int(imp_summary['n'].sum()) if len(imp_summary) else 0} method-cells")
    print(f"  fusion masking backtest: {int(fusion_summary['n'].sum()) if len(fusion_summary) else 0} source-cells")
    print("    the backtests assess reported-value/inter-source recovery only; they are not external calibration.")
    return imp_summary, fusion_summary


def synthetic_coverage_check() -> pd.DataFrame:
    """Check the empirical coverage of the synthetic-truth uncertainty intervals."""
    coverage, diagnostics = U.synthetic_truth_coverage()
    coverage.to_csv(TABLES / "synthetic_truth_coverage.csv", index=False)
    (PROCESSED / "synthetic_truth_coverage.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    rates = coverage.groupby("level")["covered"].mean()
    print("  synthetic-truth coverage (country / region-year-version / version / global):")
    for level, rate in rates.items():
        print(f"    {level:24s} {rate:.1%}")
    print("    synthetic coverage and covariance diagnostics are not external calibration.")
    return coverage


def main() -> int:
    """Run the DQI and revision-propagated uncertainty stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 05_dqi_uncertainty — DQI, shared uncertainty and backtests")
    print("=" * 78)
    dqi = compute_dqi()
    print()
    imputed = impute_offgrid_missing(dqi)
    print()
    monte_carlo_sdg7(dqi, imputed)
    print()
    masking_backtests(dqi)
    print()
    synthetic_coverage_check()
    print("=" * 78)
    C.write_sidecar(
        "dqi_scores.csv",
        ["the five-dimension DQI is a descriptive audit score only; the missingness dimension does not raise the score",
         "PCA describes collinearity only; it does not validate equal weighting",
         "off-grid capacity and validation flags come from the authoritative panel; the 2024 end of revision rates comes from the authoritative panel",
         "shared shocks: independent country-year + shared region-year-version + shared version + population",
         "masking backtests and synthetic-truth coverage are internal diagnostics, not external calibration"],
        "Descriptive data-quality scoring, shared uncertainty and backtests",
        [C.OFFGRID_PANEL_FILENAME, "offgrid_master.parquet",
         "offgrid_validation_flags.csv", "revision_cells.csv",
         "reconciliation_attribution.csv", "reconciliation_fusion.csv"],
        ["dqi_scores.csv", "sdg7_b1_with_ci.csv", "global_covariance_summary.csv",
         "global_covariance_matrix.csv", "imputation_masking_summary.csv",
         "fusion_masking_summary.csv", "synthetic_truth_coverage.csv"],
        extra={"rows": len(dqi), "mc_draws": N_MC, "external_calibration": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
