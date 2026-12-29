"""11_causal.py — baseline-group associations, not causal identification.

The legacy filename is retained for pipeline numbering.  ``low_access_baseline``
is a 2010 country characteristic, not a policy treatment.  Estimates are
adjusted associations / two-period group differences and must not be interpreted
as causal effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold

from common import DATA_RAW, TAB, ensure_dirs, load_authoritative_capacity, load_country_year_master, log, save_table

SEED = 42


def build_association_table() -> pd.DataFrame:
    """Build the association table (finance and access versus capacity), explicitly non-causal."""
    cap = load_authoritative_capacity()
    master = load_country_year_master()
    ghi_path = DATA_RAW / "ghi_by_country.csv"
    ghi = pd.read_csv(ghi_path)[["iso3", "ghi_kwh_m2_yr"]] if ghi_path.exists() else pd.DataFrame(
        columns=["iso3", "ghi_kwh_m2_yr"])

    def total(year, solar=False):
        """Total capacity in a year, optionally solar only."""
        sub = cap[cap["year"] == year]
        if solar:
            sub = sub[sub["tech_group"] == "Solar energy"]
        return sub.groupby("iso3")["capacity_mw"].sum()

    base = master[master["year"] == 2010].set_index("iso3")
    df = pd.DataFrame({
        "cap_2010": total(2010), "cap_2023": total(2023),
        "solar_2010": total(2010, solar=True), "solar_2023": total(2023, solar=True),
        "access_2010": base["access_electricity"],
        "gdp_per_capita_2010": base["gdp_per_capita"],
        "population_2010": base["population"],
    })
    df["region"] = cap.groupby("iso3")["region"].first()
    df = df.reset_index().merge(ghi, on="iso3", how="left")
    df["ghi_kwh_m2_yr"] = df["ghi_kwh_m2_yr"].fillna(df["ghi_kwh_m2_yr"].median())
    required = ["cap_2010", "cap_2023", "solar_2010", "solar_2023",
                "access_2010", "gdp_per_capita_2010", "population_2010"]
    df = df.dropna(subset=required).copy()
    df = df[(df["gdp_per_capita_2010"] > 0) & (df["population_2010"] > 0)]
    df["log_gdp_2010"] = np.log1p(df["gdp_per_capita_2010"])
    df["log_pop_2010"] = np.log1p(df["population_2010"])
    df["log_solar_growth"] = np.log1p(df["solar_2023"]) - np.log1p(df["solar_2010"])
    access_med = df["access_2010"].median()
    df["low_access_baseline"] = (df["access_2010"] < access_med).astype(int)
    df["group_definition"] = "2010 access below sample median; baseline feature, not policy"
    df["identification_status"] = "associational_only"
    return df


def two_period_group_difference(df: pd.DataFrame) -> dict:
    """Adjusted association between baseline low access and 2010-2023 growth."""
    model = smf.ols(
        "log_solar_growth ~ low_access_baseline + log_gdp_2010 + log_pop_2010 + C(region)",
        data=df).fit(cov_type="HC1")
    beta = float(model.params["low_access_baseline"])
    se = float(model.bse["low_access_baseline"])
    cap = load_authoritative_capacity()
    solar_2000 = (cap[(cap["year"] == 2000) & (cap["tech_group"] == "Solar energy")]
                  .groupby("iso3")["capacity_mw"].sum())
    pre = pd.DataFrame({"solar_2000": solar_2000}).join(
        df.set_index("iso3")[["solar_2010", "low_access_baseline"]], how="inner")
    pre["pre_growth"] = np.log1p(pre["solar_2010"]) - np.log1p(pre["solar_2000"])
    pre_model = smf.ols("pre_growth ~ low_access_baseline", data=pre).fit(cov_type="HC1")
    return {
        "adjusted_association_log_growth": beta,
        "se_sampling": se,
        "ci95": [beta - 1.96 * se, beta + 1.96 * se],
        "p_value": float(model.pvalues["low_access_baseline"]),
        "n": int(model.nobs),
        "pretrend_association_coef": float(pre_model.params["low_access_baseline"]),
        "pretrend_association_p": float(pre_model.pvalues["low_access_baseline"]),
        "interpretation": "two_period_adjusted_association_not_DID_not_causal",
    }


def partial_linear_association(df: pd.DataFrame, n_folds: int = 5) -> dict:
    """Cross-fitted partial-linear association with sampling influence-function SE."""
    y = df["log_solar_growth"].to_numpy(dtype=float)
    t = df["low_access_baseline"].to_numpy(dtype=float)
    x = pd.get_dummies(df[["log_gdp_2010", "log_pop_2010", "ghi_kwh_m2_yr", "region"]],
                       columns=["region"], drop_first=True, dtype=float)
    X = x.to_numpy(dtype=float)
    resid_y = np.zeros(len(df))
    resid_t = np.zeros(len(df))
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for train, test in kf.split(X):
        my = RandomForestRegressor(n_estimators=300, random_state=SEED,
                                   min_samples_leaf=5).fit(X[train], y[train])
        mt = RandomForestClassifier(n_estimators=300, random_state=SEED,
                                    min_samples_leaf=5).fit(X[train], t[train])
        resid_y[test] = y[test] - my.predict(X[test])
        resid_t[test] = t[test] - mt.predict_proba(X[test])[:, 1]
    denom = float(np.mean(resid_t ** 2))
    if denom <= 0:
        raise ValueError("partial-linear association is not identified")
    theta = float(np.dot(resid_t, resid_y) / np.dot(resid_t, resid_t))
    influence = resid_t * (resid_y - theta * resid_t) / denom
    se = float(np.std(influence, ddof=1) / np.sqrt(len(df)))
    return {
        "adjusted_association_log_growth": theta,
        "se_sampling": se,
        "ci95": [theta - 1.96 * se, theta + 1.96 * se],
        "se_method": "cross_fitted_influence_function_not_seed_sd",
        "n": int(len(df)), "n_low_access_baseline": int(t.sum()),
        "interpretation": "adjusted_association_not_causal_effect",
    }


def heterogeneity_association(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive subgroup differences with bootstrap intervals."""
    rng = np.random.default_rng(SEED)
    df = df.copy()
    df["ghi_tercile"] = pd.qcut(df["ghi_kwh_m2_yr"], 3, labels=["low", "mid", "high"])
    rows = []
    for (region, tercile), grp in df.groupby(["region", "ghi_tercile"], observed=True):
        if len(grp) < 10 or grp["low_access_baseline"].nunique() < 2:
            continue
        diffs = []
        for _ in range(300):
            sample = grp.sample(len(grp), replace=True, random_state=int(rng.integers(1e9)))
            mu1 = sample.loc[sample["low_access_baseline"] == 1, "log_solar_growth"].mean()
            mu0 = sample.loc[sample["low_access_baseline"] == 0, "log_solar_growth"].mean()
            if pd.notna(mu1) and pd.notna(mu0):
                diffs.append(mu1 - mu0)
        if not diffs:
            continue
        diffs = np.asarray(diffs)
        rows.append({"region": region, "ghi_tercile": tercile, "n": len(grp),
                     "n_low_access_baseline": int(grp["low_access_baseline"].sum()),
                     "group_difference_log_growth": float(diffs.mean()),
                     "ci_low": float(np.percentile(diffs, 2.5)),
                     "ci_high": float(np.percentile(diffs, 97.5)),
                     "interpretation": "descriptive_subgroup_difference_not_causal"})
    return pd.DataFrame(rows)


# Legacy aliases for external notebooks; all are associational.
build_causal_table = build_association_table
did_estimate = two_period_group_difference
doubleml_plr = partial_linear_association
causal_forest_lite = heterogeneity_association


def main() -> int:
    """Run the association stage."""
    ensure_dirs()
    df = build_association_table()
    save_table(df, "association_panel.csv",
               "Baseline-group association table. GDP and population are 2010 values; "
               "low_access_baseline is not a policy treatment.")
    two = two_period_group_difference(df)
    save_table(pd.DataFrame([two]), "association_two_period_result.csv",
               "Adjusted two-period group difference; not DID and not causal.")
    plr = partial_linear_association(df)
    save_table(pd.DataFrame([plr]), "association_partial_linear_result.csv",
               "Cross-fitted partial-linear association with influence-function sampling SE; "
               "not a causal effect.")
    het = heterogeneity_association(df)
    save_table(het, "association_heterogeneity.csv",
               "Descriptive subgroup differences with bootstrap intervals; not causal forest effects.")
    log(f"association table: {len(df)} countries; "
        f"two-period beta={two['adjusted_association_log_growth']:.4f}; "
        f"partial-linear theta={plr['adjusted_association_log_growth']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
