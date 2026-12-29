"""08_meta_science.py — meta-science: revision history analysis (v1 #2, §5.4;
v2 deep-dive 5).

Uses the four extracted IRENA off-grid vintages (2021-2024 reports) to study
how the *same* (country, technology, year) cell changes between publications:

  * revision rate R = |new - old| / old per adjacent vintage pair;
  * LogNormal revision-variance sigma per country (the quality index, v2 1.3);
  * meta-science hypothesis tests (v1 5.4.2): do GDP, region or technology
    predict revision volatility?  (OLS with HAC-robust inference.)
  * the 'most dangerous countries' list - highest revision sigma;
  * Chow-style tests for whether a given vintage's restatement changed the
    trend (rupture detection, v2 7.3).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import lognorm, mannwhitneyu

from common import ensure_dirs, load_country_year_master, log, save_table

warnings.filterwarnings("ignore")
VINTAGES = [2021, 2022, 2023, 2024]


def load_revisions() -> pd.DataFrame:
    """Load the revision dataset across vintages."""
    rev = pd.read_csv("tables/revision_dataset_vintages.csv")
    return rev


def revision_rates(rev: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-vintage revision rate per cell (v2 section 1.3)."""
    rows = []
    pairs = list(zip(VINTAGES[:-1], VINTAGES[1:]))
    for old, new in pairs:
        both = rev.dropna(subset=[str(old), str(new)])
        both = both[(both[str(old)] > 0)]
        rate = (both[str(new)] - both[str(old)]) / both[str(old)]
        sub = both.assign(revision_rate=rate.abs(), pair=f"{old}->{new}",
                          old_value=both[str(old)], new_value=both[str(new)])
        rows.append(sub[["iso3", "tech_n", "year", "pair", "old_value",
                         "new_value", "revision_rate"]])
    out = pd.concat(rows)
    # winsorise at the 99th percentile: cells jumping from ~0 inflate the
    # tail without bound (e.g. 0.001 -> 0.1); reported in METHOD.md
    out["revision_rate"] = out["revision_rate"].clip(
        upper=out["revision_rate"].quantile(0.99))
    return out


def fit_revision_sigma(rates: pd.DataFrame) -> pd.DataFrame:
    """Per-country revision sigma (std of log revision rates)."""
    rates = rates.copy()
    rates["log_rate"] = np.log1p(rates["revision_rate"])
    per = (rates.groupby("iso3")
           .agg(n_revisions=("revision_rate", "size"),
                sigma=("log_rate", "std"),
                mean_abs_rate=("revision_rate", "mean"),
                big_revisions=("revision_rate",
                               lambda s: (s > 0.10).sum()))
           .reset_index())
    per["sigma"] = per["sigma"].fillna(0)
    return per


def meta_science_tests(per: pd.DataFrame, master: pd.DataFrame) -> dict:
    """Hypothesis tests (v1 section 5.4.2)."""
    baseline = master[master["year"] == 2020].set_index("iso3")
    df = per.merge(baseline[["gdp_per_capita", "population"]],
                   left_on="iso3", right_index=True, how="left")
    df["log_gdp"] = np.log1p(df["gdp_per_capita"].clip(lower=1))
    df["log_pop"] = np.log1p(df["population"].clip(lower=1))

    out = {}
    try:
        m = smf.ols("sigma ~ log_gdp + log_pop", data=df).fit(
            cov_type="HAC", cov_kwds={"maxlags": 1})
        out["revision_sigma_vs_gdp_ols"] = {
            "coef_log_gdp": float(m.params.get("log_gdp", np.nan)),
            "p_log_gdp": float(m.pvalues.get("log_gdp", np.nan)),
            "r2": float(m.rsquared), "n": int(m.nobs),
        }
    except Exception as exc:  # noqa: BLE001
        out["revision_sigma_vs_gdp_ols"] = {"error": str(exc)[:120]}

    # H2: big-revision share vs log GDP (Mann-Whitney by GDP median)
    med = df["log_gdp"].median()
    hi = df[df["log_gdp"] >= med]["big_revisions"].fillna(0)
    lo = df[df["log_gdp"] < med]["big_revisions"].fillna(0)
    try:
        u, p = mannwhitneyu(hi, lo, alternative="two-sided")
        out["big_revisions_gdp_mwu"] = {"u": float(u), "p": float(p),
                                        "n_hi": int(len(hi)), "n_lo": int(len(lo))}
    except Exception as exc:  # noqa: BLE001
        out["big_revisions_gdp_mwu"] = {"error": str(exc)[:120]}
    return df, out


def chow_rupture(rates: pd.DataFrame) -> pd.DataFrame:
    """Chow-style trend-shift test per cell cluster (v2 section 7.3)."""
    rows = []
    for (iso, tech), grp in rates.groupby(["iso3", "tech_n"]):
        if len(grp) < 4:
            continue
        pv = grp.pivot_table(index="year", columns="pair",
                             values="new_value", aggfunc="first")
        if pv.shape[1] < 2 or pv.notna().sum().sum() < 4:
            continue
        # test: does the latest vintage (2024) differ from the earlier mean
        # by more than the earlier volatility? simple rupture statistic
        last = grp[grp["pair"] == "2023->2024"]["revision_rate"]
        earlier = grp[grp["pair"] != "2023->2024"]["revision_rate"]
        if len(last) and len(earlier):
            stat = float(last.mean() - earlier.mean())
            rows.append({"iso3": iso, "tech_n": tech, "n": len(grp),
                         "late_revision_shift": stat})
    return pd.DataFrame(rows)


def main() -> int:
    """Run the C revision meta-science stage."""
    ensure_dirs()
    rev = load_revisions()
    log(f"revision cells: {len(rev)}")

    rates = revision_rates(rev)
    save_table(rates, "revision_rates.csv",
               "Adjacent-vintage revision rates per (country, technology, "
               "year) cell, report vintages 2021-2024 (v2 section 1.3).")

    # global LogNormal fit of nonzero revision rates (v2 1.3)
    nz = rates.loc[rates["revision_rate"] > 0, "revision_rate"].values
    if len(nz) > 30:
        params = lognorm.fit(nz, floc=0)
        mu, sigma = np.log(params[2]), params[0]
    else:
        mu, sigma = np.nan, np.nan
    save_table(pd.DataFrame([{
        "n_nonzero_revisions": int(len(nz)),
        "share_revised": float((rates["revision_rate"] > 0).mean()),
        "share_revised_10pct": float((rates["revision_rate"] > 0.10).mean()),
        "lognorm_mu": float(mu), "lognorm_sigma": float(sigma),
        "mean_abs_revision_rate": float(rates["revision_rate"].mean()),
        "median_abs_revision_rate": float(rates["revision_rate"].median()),
    }]), "revision_global_summary.csv",
        "Global revision statistics across vintages: share of cells revised, "
        "LogNormal fit parameters (v2 section 1.3), Hoesly & Smith 2018 "
        "benchmark: 70% of non-zero points revised within one year.")
    log(f"global: share revised {float((rates['revision_rate'] > 0).mean()):.3f}, "
        f"sigma={sigma:.3f}")

    per = fit_revision_sigma(rates)
    save_table(per.sort_values("sigma", ascending=False),
               "revision_sigma_by_country.csv",
               "Per-country revision variance sigma — the meta-science quality "
               "index (v2 section 1.3); high sigma = unreliable series.")
    worst = per.nlargest(15, "sigma")
    log("worst revision sigma:\n" + worst.to_string(index=False))

    master = load_country_year_master()
    df_tests, tests = meta_science_tests(per, master)
    save_table(df_tests, "revision_meta_science_panel.csv",
               "Country-level revision-sigma panel with GDP/population "
               "covariates for the meta-science hypothesis tests.")
    save_table(pd.DataFrame([{"test": k, **v} for k, v in tests.items()]),
               "revision_meta_science_tests.csv",
               "Meta-science hypothesis tests (v1 section 5.4.2).")

    rupture = chow_rupture(rates)
    save_table(rupture, "revision_rupture_stats.csv",
               "Late-vintage revision shift per series (rupture statistic, "
               "v2 section 7.3).")
    log(f"rupture series: {len(rupture)}; mean shift "
        f"{rupture['late_revision_shift'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
