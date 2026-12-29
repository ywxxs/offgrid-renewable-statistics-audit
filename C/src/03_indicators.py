"""03_indicators.py — unit-correct renewable capacity indicators and audits.

The off-grid indicator is a sub-indicator, not total SDG 7.b.1.  Total
renewable capacity and off-grid renewable capacity are reported in separate,
explicitly named columns.  DQI is a descriptive audit score; it is not a
calibrated probability and is only used to define uncertainty scenarios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression

from common import (
    DATA_PROC,
    ensure_dirs,
    load_authoritative_beneficiaries,
    load_authoritative_capacity,
    load_country_year_master,
    load_total_renewable_capacity,
    log,
    save_table,
)

N_MC = 5000
FORECAST_MIN_YEAR = 2000


def load_panels():
    """Load the capacity, beneficiaries and derived indicator tables."""
    cap = load_authoritative_capacity()
    ben = load_authoritative_beneficiaries()
    master = load_country_year_master()
    total = load_total_renewable_capacity()
    return cap, ben, master, total


def country_year_capacity(cap: pd.DataFrame) -> pd.DataFrame:
    """Total authoritative off-grid renewable electricity capacity (MW)."""
    return (cap.groupby(["iso3", "country", "region", "year"], as_index=False)
            .agg(capacity_mw=("capacity_mw", "sum")))


def mw_per_person_to_w_per_person(capacity_mw, population):
    """Convert MW/person to W/person; zero capacity is valid, zero population is not."""
    capacity = np.asarray(capacity_mw, dtype=float)
    pop = np.asarray(population, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = capacity * 1e6 / pop
    out = np.where(pop > 0, out, np.nan)
    if out.ndim == 0:
        return float(out)
    return out


def mc_capacity_per_capita(cap_wide: pd.DataFrame, master: pd.DataFrame,
                           prefix: str, n_mc: int = N_MC,
                           seed: int = 42) -> pd.DataFrame:
    """Monte-Carlo capacity per capita with explicit scenario uncertainty."""
    rng = np.random.default_rng(seed)
    df = cap_wide.merge(master[["iso3", "year", "population"]],
                        on=["iso3", "year"], how="left")
    df = df.dropna(subset=["population", "capacity_mw"])
    df = df[(df["population"] > 0) & (df["capacity_mw"] >= 0)].copy()
    sigma = df.get("sigma_capacity_scenario", pd.Series(0.15, index=df.index))
    sigma = sigma.fillna(0.15).clip(0.0, 1.0)
    cap_draws = rng.normal(df["capacity_mw"].to_numpy()[:, None],
                           (df["capacity_mw"].to_numpy()[:, None] * sigma.to_numpy()[:, None]),
                           size=(len(df), n_mc))
    cap_draws = np.clip(cap_draws, 0, None)
    pop_draws = df["population"].to_numpy()[:, None] * rng.normal(
        1.0, 0.015, size=(len(df), n_mc))
    pop_draws = np.clip(pop_draws, 1, None)
    draws = cap_draws * 1e6 / pop_draws
    df[f"{prefix}_w_per_capita"] = mw_per_person_to_w_per_person(
        df["capacity_mw"], df["population"])
    df[f"{prefix}_ci_low"] = np.percentile(draws, 2.5, axis=1)
    df[f"{prefix}_ci_high"] = np.percentile(draws, 97.5, axis=1)
    df["sigma_capacity_scenario"] = sigma.to_numpy()
    df["uncertainty_status"] = "scenario_not_calibrated_probability"
    return df


def mc_sdg7_b1(cap_wide: pd.DataFrame, master: pd.DataFrame,
               total_wide: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return separate total and off-grid renewable capacity per capita."""
    off = mc_capacity_per_capita(
        cap_wide, master, "offgrid_renewable_capacity", seed=42)
    if total_wide is None or total_wide.empty:
        for col in ["total_renewable_capacity_w_per_capita",
                    "total_renewable_capacity_ci_low",
                    "total_renewable_capacity_ci_high"]:
            off[col] = np.nan
        return off
    total = mc_capacity_per_capita(
        total_wide, master, "total_renewable_capacity", seed=43)
    total = total.rename(columns={"capacity_mw": "total_capacity_mw"})
    cols = ["iso3", "year", "total_capacity_mw",
            "total_renewable_capacity_w_per_capita",
            "total_renewable_capacity_ci_low",
            "total_renewable_capacity_ci_high"]
    return off.merge(total[cols], on=["iso3", "year"], how="left")


def dqi_scores(cap: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Descriptive country audit score; not a reliability probability.

    Anomaly and volatility features use only information available up to each
    observation.  The final country score is retrospective and is intended for
    audit prioritisation and sensitivity analysis only.
    """
    df = cap[["iso3", "country", "region", "year", "capacity_mw"]].copy()
    grid = pd.MultiIndex.from_product(
        [sorted(df["iso3"].unique()), range(2000, 2024)],
        names=["iso3", "year"]).to_frame(index=False)
    obs = df.groupby(["iso3", "year"])["capacity_mw"].sum().reset_index()
    grid = grid.merge(obs, on=["iso3", "year"], how="left")
    grid["present"] = grid["capacity_mw"].notna().astype(int)
    grid["nonzero"] = (grid["capacity_mw"].fillna(0) > 0).astype(int)
    grid = grid.sort_values(["iso3", "year"])
    grid["yoy"] = grid.groupby("iso3")["capacity_mw"].pct_change()
    grid["past_mean"] = grid.groupby("iso3")["yoy"].transform(
        lambda s: s.shift(1).expanding().mean())
    grid["past_std"] = grid.groupby("iso3")["yoy"].transform(
        lambda s: s.shift(1).expanding().std())
    grid["is_anomaly"] = (
        (grid["past_std"] > 0) &
        ((grid["yoy"] - grid["past_mean"]).abs() > 4 * grid["past_std"])
    ).astype(int)

    comp = grid.groupby("iso3")["present"].mean().rename("completeness")
    longest = {}
    for iso, grp in grid.groupby("iso3"):
        run = best = 0
        for nz in grp["nonzero"].values:
            run = run + 1 if nz else 0
            best = max(best, run)
        span = max(int(grp["year"].max() - grp["year"].min() + 1), 1)
        longest[iso] = best / span
    contig = pd.Series(longest, name="contiguity")

    yoy = grid.pivot(index="year", columns="iso3", values="capacity_mw").pct_change()
    vol = (yoy.std() / yoy.mean().replace(0, np.nan)).clip(0, 3).fillna(3)
    vol_dim = (1 - vol / 3).rename("low_volatility")
    anom_rate = grid.groupby("iso3")["is_anomaly"].mean().rename("anomaly_rate")
    low_anom = (1 - anom_rate.clip(0, 1)).rename("low_anomaly")

    latest_year = int(df["year"].max())
    reported_last = (df[df["year"] == latest_year]
                     .groupby("iso3")["capacity_mw"].sum())
    cont = reported_last.notna().astype(float).rename("continuity")

    dqi = pd.concat([comp, contig, vol_dim, low_anom, cont], axis=1)
    for col in ["completeness", "contiguity", "low_volatility", "low_anomaly",
                "continuity"]:
        dqi[col + "_n"] = dqi[col].rank(method="min", pct=True)
    norm_cols = [c + "_n" for c in
                 ["completeness", "contiguity", "low_volatility", "low_anomaly",
                  "continuity"]]
    dqi["dqi_raw"] = dqi[norm_cols].mean(axis=1)
    dqi["dqi"] = 100 / (1 + np.exp(-6 * (dqi["dqi_raw"] - 0.45)))
    dqi = dqi.reset_index().rename(columns={"index": "iso3"})
    dqi["score_status"] = "descriptive_audit_score_not_probability"
    return dqi


def attach_sigma(cap_wide: pd.DataFrame, dqi: pd.DataFrame) -> pd.DataFrame:
    """Attach an explicitly uncalibrated capacity-error scenario."""
    out = cap_wide.merge(dqi[["iso3", "dqi"]], on="iso3", how="left")
    out["dqi"] = out["dqi"].fillna(50.0)
    out["sigma_capacity_scenario"] = 0.01 + (100 - out["dqi"]) / 100 * 0.39
    return out


def impute_with_uncertainty(cap: pd.DataFrame) -> pd.DataFrame:
    """Retrospective missing-cell imputation; never used as a forecast feature."""
    tot = country_year_capacity(cap)
    grid = pd.MultiIndex.from_product(
        [sorted(tot["iso3"].unique()), range(2000, 2024)],
        names=["iso3", "year"]).to_frame(index=False)
    g = grid.merge(tot[["iso3", "year", "capacity_mw"]], on=["iso3", "year"],
                   how="left")
    g = g.sort_values(["iso3", "year"])
    g["est_linear"] = g.groupby("iso3")["capacity_mw"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both"))
    g["est_linear"] = g.groupby("iso3")["est_linear"].ffill().bfill()

    feat = g.copy()
    feat["year_c"] = feat["year"] - 2011.5
    region_map = cap.drop_duplicates("iso3").set_index("iso3")["region"]
    feat["region_id"] = feat["iso3"].map(region_map).astype("category").cat.codes
    obs_m = feat.dropna(subset=["capacity_mw"])
    X_obs = obs_m[["year_c", "region_id"]].values
    y_obs = np.log1p(obs_m["capacity_mw"].values)
    model = RandomForestRegressor(n_estimators=300, random_state=42,
                                  min_samples_leaf=3)
    model.fit(X_obs, y_obs)
    feat["est_mice"] = np.expm1(model.predict(feat[["year_c", "region_id"]].values))

    kn = feat[["year_c", "region_id", "capacity_mw"]].copy()
    kn["capacity_mw"] = np.log1p(kn["capacity_mw"])
    filled = KNNImputer(n_neighbors=5, weights="distance").fit_transform(kn.values)
    feat["est_knn"] = np.expm1(filled[:, 2])

    ests = feat[["est_linear", "est_mice", "est_knn"]].clip(lower=0)
    g["capacity_imputed"] = ests.mean(axis=1).values
    g["imputation_uncertainty"] = ests.std(axis=1).values
    g["was_imputed"] = feat["capacity_mw"].isna().values
    return g


def imputation_holdout_evaluation(cap: pd.DataFrame,
                                  mask_fraction: float = 0.15,
                                  seed: int = 42) -> pd.DataFrame:
    """Mask real observations and report retrospective imputation error."""
    rng = np.random.default_rng(seed)
    tot = country_year_capacity(cap)
    pivot = tot.pivot(index="iso3", columns="year", values="capacity_mw")
    counts = pivot.notna().sum(axis=1)
    eligible = counts[counts >= 10].index
    mask = pd.DataFrame(False, index=pivot.index, columns=pivot.columns)
    for iso in eligible:
        years = pivot.columns[pivot.loc[iso].notna()]
        years = years[1:-1]
        n_mask = max(1, int(len(years) * mask_fraction))
        picked = rng.choice(years, size=n_mask, replace=False)
        mask.loc[iso, picked] = True

    truth = pivot.where(mask)
    masked = pivot.mask(mask)
    lin = masked.interpolate(method="linear", axis=1, limit_direction="both")
    lin = lin.ffill(axis=1).bfill(axis=1)

    region_map = cap.drop_duplicates("iso3").set_index("iso3")["region"]
    long = masked.stack().rename("capacity_mw").reset_index()
    long["region_id"] = long["iso3"].map(region_map).astype("category").cat.codes
    long["year_c"] = long["year"] - 2011.5
    obs = long.dropna(subset=["capacity_mw"])
    rf = RandomForestRegressor(n_estimators=300, random_state=42,
                               min_samples_leaf=3)
    rf.fit(obs[["year_c", "region_id"]], np.log1p(obs["capacity_mw"]))
    long["est_mice"] = np.expm1(rf.predict(long[["year_c", "region_id"]]))
    kn_vals = long[["year_c", "region_id", "capacity_mw"]].copy()
    kn_vals["capacity_mw"] = np.log1p(kn_vals["capacity_mw"])
    filled = KNNImputer(n_neighbors=5, weights="distance").fit_transform(kn_vals.values)
    long["est_knn"] = np.expm1(filled[:, 2])

    truth_long = truth.stack().rename("truth").reset_index()
    merged = long.merge(truth_long, on=["iso3", "year"])
    merged = merged[merged["truth"].notna()]
    rows = []
    for method, col in [("linear_interpolation", "pred"),
                        ("MICE-lite (RF chained regression)", "est_mice"),
                        ("KNN (k=5, distance weighted)", "est_knn")]:
        if method == "linear_interpolation":
            m = merged.merge(lin.stack().rename("pred").reset_index(),
                             on=["iso3", "year"])
            pred, tr = m["pred"].values, m["truth"].values
        else:
            pred, tr = merged[col].values, merged["truth"].values
        rows.append({
            "method": method,
            "n_masked": len(tr),
            "MAE_MW": float(np.mean(np.abs(pred - tr))),
            "RMSE_MW": float(np.sqrt(np.mean((pred - tr) ** 2))),
            "MAPE_pct": float(np.mean(np.abs(pred - tr) / np.maximum(tr, 0.1)) * 100),
        })
    return pd.DataFrame(rows)


def volatility_index(cap: pd.DataFrame) -> pd.DataFrame:
    """Per-country volatility index of capacity additions."""
    tot = country_year_capacity(cap).sort_values(["iso3", "year"])
    tot["yoy"] = tot.groupby("iso3")["capacity_mw"].pct_change()
    vol = (tot.groupby(["iso3", "country"])
           .agg(vol_cv=("yoy", lambda s: s.std() / max(abs(np.nanmean(s)), 1e-9)),
                yoy_max=("yoy", "max"), n_obs=("year", "count"),
                capacity_2023=("capacity_mw", "last"))
           .reset_index())
    vol["vol_index"] = vol["vol_cv"].clip(0, 10)
    vol["unreliable"] = vol["vol_index"] > 2.0
    return vol


def sdg_access_association_by_region(master: pd.DataFrame,
                                     cap_wide: pd.DataFrame) -> pd.DataFrame:
    """Descriptive association between off-grid capacity and survey access."""
    df = cap_wide.merge(
        master[["iso3", "year", "access_electricity", "gdp_per_capita"]],
        on=["iso3", "year"], how="inner")
    df = df.dropna(subset=["access_electricity"])
    df = df[df["capacity_mw"] > 0]
    rows = []
    for region, grp in df.groupby("region"):
        sub = grp.copy()
        sub["log_cap_pc"] = np.log10(
            sub["offgrid_renewable_capacity_w_per_capita"].clip(lower=1e-3))
        if len(sub) > 20 and sub["log_cap_pc"].std() > 0:
            reg = LinearRegression().fit(sub[["log_cap_pc"]],
                                         sub["access_electricity"])
            slope = float(reg.coef_[0])
            r2 = float(reg.score(sub[["log_cap_pc"]], sub["access_electricity"]))
        else:
            slope, r2 = np.nan, np.nan
        rows.append({"region": region, "n_obs": len(sub),
                     "slope_access_per_logcap": slope, "r2": r2,
                     "mean_access": float(sub["access_electricity"].mean()),
                     "interpretation": "descriptive_association_not_causal"})
    return pd.DataFrame(rows)


def main() -> int:
    """Run the indicators stage."""
    ensure_dirs()
    cap, ben, master, total = load_panels()

    dqi = dqi_scores(cap, master)
    save_table(dqi, "dqi_scores.csv",
               "Descriptive audit score (0-100), not a calibrated reliability probability.")

    cap_wide = attach_sigma(country_year_capacity(cap), dqi)
    total_wide = (total.groupby(["iso3", "country", "region", "year"], as_index=False)
                  .agg(capacity_mw=("capacity_mw", "sum"))) if not total.empty else total
    sdg = mc_sdg7_b1(cap_wide, master, total_wide)
    save_table(sdg, "renewable_capacity_per_capita.csv",
               "Separate total-renewable and off-grid-renewable capacity per capita. "
               "MW/person is converted to W/person with 1e6. Intervals propagate "
               "explicitly uncalibrated capacity scenarios and 1.5% population error; "
               "they are not calibrated confidence intervals.")

    imputed = impute_with_uncertainty(cap)
    save_table(imputed[imputed["was_imputed"]], "imputed_with_uncertainty.csv",
               "Retrospective missing-cell imputation; not used as a forecast feature.")
    imputed.to_parquet(DATA_PROC / "country_year_capacity_imputed.parquet", index=False)

    holdout = imputation_holdout_evaluation(cap)
    save_table(holdout, "imputation_holdout_evaluation.csv",
               "Retrospective masked-cell imputation error; not a forward forecast test.")
    log("imputation hold-out: " + "; ".join(
        f"{r['method']} MAE={r['MAE_MW']:.1f} MW" for _, r in holdout.iterrows()))

    save_table(volatility_index(cap), "volatility_index.csv",
               "Year-over-year volatility index per country; descriptive only.")
    save_table(sdg_access_association_by_region(master, sdg),
               "sdg_access_association_by_region.csv",
               "Descriptive region-level association, not a causal marginal contribution.")

    latest = sdg[sdg["year"] == 2023]
    log(f"DQI: median={dqi['dqi'].median():.1f}; "
        f"off-grid renewable 2023 median={latest['offgrid_renewable_capacity_w_per_capita'].median():.3f} "
        f"W/person; imputed cells={int(imputed['was_imputed'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
