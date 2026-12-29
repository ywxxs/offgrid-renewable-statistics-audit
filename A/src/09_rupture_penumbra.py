#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
09_rupture_penumbra.py — methodological dating + data volatility + penumbra systematic-bias tests
======================================================================
(v1 §11.2.2 dating + §11.3.1 volatility + §5.2 penumbra; v2 deep-dive 7 §7.2 and §5.1/§5.3)

1. Methodological dating (v2 §7.2)
--------------------------
PELT breakpoint detection (ruptures, rbf kernel) on each country's off-grid installation time series:
  - breakpoint positions align with IRENA methodology update years (2018 beneficiary-count scope, 2020 off-grid boundary adjustment)
  - Chow test per breakpoint (segmented regression, v2 §7.3): did the pre/post trends truly change
  - outputs a list of "not directly comparable year segments" (for grey shading bands in SDG 7 time-series charts)

2. Data volatility map (v1 §11.3.1)
---------------------------------
Coefficient of variation CV = σ/μ (annual off-grid installation series); higher = less trustworthy.

3. Penumbra systematic-bias tests (v1 §5.2 + v2 §5.1)
------------------------------------------------
H4: missingness ~ log(GDP per capita) — high-income countries missing significantly less (systematic bias holds if p<0.01)
H5: missingness ~ is-Africa — does Africa remain worse after controlling for income?
Missingness definition: the share of years 2010–2022 with off-grid data reported (inverse = penumbra depth).

Outputs
----
tables/rupture_detection.csv    per-country breakpoints + Chow test + attribution
tables/volatility_cv.csv        per-country coefficient of variation
tables/penumbra_tests.csv       H4/H5 test results
tables/penumbra_missing_by_country.csv  penumbra depth by country
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

PROCESSED, TABLES = CC.PROCESSED, CC.TABLES
warnings.filterwarnings("ignore")

SIDE_COST = 8760  # unused placeholder, kept for structural consistency


def _capacity_country_year() -> pd.DataFrame:
    """Aggregate the authoritative panel to country-year totals."""
    panel = CC.load_offgrid_panel()
    out = CC.offgrid_country_year(panel)
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[
        ["iso3", "irena_name", "region"]]
    return out.merge(ref, on="iso3", how="left")


# ---------------------------------------------------------------- dating detection
def detect_ruptures() -> pd.DataFrame:
    """Detect level-shift ruptures in country capacity series with a change-point model."""
    master = _capacity_country_year()
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]
    pnl = master.pivot_table(index="iso3", columns="year", values="offgrid_renewable_capacity_mw")
    # detect only countries with ≥ 10 years of coverage
    coverage = pnl.notna().sum(axis=1)
    keep = coverage[coverage >= 10].index

    rows = []
    # IRENA methodology key years (public methodology update windows, for attribution comparison)
    MILESTONES = {2015: "reporting intensification after the SDG launch", 2018: "beneficiary-count scope introduced",
                  2020: "off-grid boundary definition adjusted", 2021: "questionnaire revised"}

    for iso in keep:
        s = pnl.loc[iso]
        y = s.dropna()
        if len(y) < 10 or (y.max() or 0) <= 0:
            continue
        sig = y.to_numpy(dtype=float)
        try:
            algo = rpt.Pelt(model="rbf").fit(sig)
            bps = algo.predict(pen=2)
        except Exception:
            continue
        year_index = {i: int(yy) for i, yy in enumerate(y.index)}
        bps_years = [year_index[b - 1] for b in bps if b - 1 in year_index and 2004 <= year_index[b - 1] <= 2021]
        for by in bps_years:
            # Chow test: split at the breakpoint year, compare slopes
            yl = y.reset_index()
            yl.columns = ["year", "cap"]
            yl = yl[yl["cap"].notna()]
            pre = yl[yl["year"] < by]
            post = yl[yl["year"] >= by]
            if len(pre) < 4 or len(post) < 4:
                continue
            full = yl.copy()
            full["post"] = (full["year"] >= by).astype(int)
            full["postyr"] = full["post"] * (full["year"] - by)
            try:
                m_red = smf.ols("cap ~ year", data=full).fit()
                m_full = smf.ols("cap ~ year + post + postyr", data=full).fit()
                n1, n2 = len(pre), len(post)
                k = 4
                rss_r, rss_f = float(np.sum(m_red.resid ** 2)), float(np.sum(m_full.resid ** 2))
                df1, df2 = k, len(full) - k
                if rss_f > 0 and df2 > 0:
                    F = ((rss_r - rss_f) / df1) / (rss_f / df2)
                    pv = 1 - stats.f.cdf(F, df1, df2)
                else:
                    F, pv = np.nan, np.nan
            except Exception:
                F, pv = np.nan, np.nan
            near = [str(ky) for ky, v in MILESTONES.items() if abs(ky - by) <= 1]
            attribution = ("methodological-dating candidate (near the IRENA " + ", ".join(near) + " updates)"
                           if near else "policy/market event or data revision (not a methodology window)")
            rows.append({"iso3": iso, "break_year": by, "n_pre": len(pre), "n_post": len(post),
                         "chow_F": F, "chow_p": pv,
                         "significant": (np.isfinite(pv) and pv < 0.05),
                         "attribution": attribution})
    res = pd.DataFrame(rows)
    if len(res):
        res = res.merge(ref, on="iso3", how="left")
        res = res.sort_values(["chow_F"], ascending=False).reset_index(drop=True)
    res.to_csv(TABLES / "rupture_detection.csv", index=False)
    sig = res[res["significant"]] if len(res) else res
    print(f"  dating detection: {len(res)} countries with candidate breakpoints, {len(sig)} passing the Chow test (p<0.05)")
    if len(sig):
        print("    Top 10 significant breakpoints:")
        for _, r in sig.head(10).iterrows():
            print(f"      {r['iso3']} {r['irena_name'][:20]:20s} {int(r['break_year'])} "
                  f"F={r['chow_F']:.1f} p={r['chow_p']:.3g}  {r['attribution'][:34]}")
    return res


# ---------------------------------------------------------------- volatility
def volatility() -> pd.DataFrame:
    """Compute per-country log-difference volatility of new installations."""
    master = _capacity_country_year()
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]
    master["lg"] = np.log1p(master["offgrid_renewable_capacity_mw"].clip(lower=0))
    g = master.groupby("iso3")["lg"]
    out = pd.DataFrame({
        "cv_log": g.std() / g.mean().replace(0, np.nan),
        "yoy_vol": master.groupby("iso3")["lg"].diff().groupby(
            master.groupby("iso3")["lg"].cumcount() // 1).std().groupby(master["iso3"]).first()
            if False else master.groupby("iso3")["lg"].apply(
                lambda s: s.diff().std() if len(s) > 5 else np.nan),
        "n_years": master.groupby("iso3")["lg"].size(),
    }).reset_index()
    out = out[out["n_years"] >= 8]
    out = out.merge(ref, on="iso3", how="left")
    out = out.sort_values("cv_log", ascending=False).reset_index(drop=True)
    out.to_csv(TABLES / "volatility_cv.csv", index=False)
    print(f"  volatility: {len(out)} countries (≥8 years coverage); CV log median {out['cv_log'].median():.2f}")
    print(f"    the 8 most volatile countries: " + ", ".join(
        f"{r.iso3}({r.cv_log:.2f})" for r in out.head(8).itertuples()))
    return out


# ---------------------------------------------------------------- penumbra
def penumbra_tests(vol: pd.DataFrame) -> pd.DataFrame:
    """Run the penumbra tests: missingness against GDP, region and capacity."""
    master = _capacity_country_year()
    gdp = pd.read_parquet(PROCESSED / "wb_gdp.parquet")
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]

    # penumbra depth definition: only for countries with a "real off-grid sector" (at least 1 year 2000–2023 with off-grid installations > 0),
    # compute the share of years 2010–2022 with missing off-grid data (no row or zero).
    # This avoids misjudging "high-income countries without an off-grid sector" (e.g. France, Norway) as "reporting failure".
    has_sector = set(master.loc[master["offgrid_renewable_capacity_mw"].fillna(0) > 0, "iso3"])
    yr = master[(master["year"] >= 2010) & (master["year"] <= 2022)
                & (master["iso3"].isin(has_sector))]
    present = yr.groupby("iso3")["year"].agg(n_report="count")
    present["n_nonzero"] = yr.assign(
        nz=yr["offgrid_renewable_capacity_mw"].fillna(0) > 0).groupby("iso3")["nz"].sum()
    present["missing_rate"] = 1 - (present["n_nonzero"] / 13)
    present = present.reset_index().merge(ref, on="iso3", how="left")
    g21 = gdp[gdp["year"] == 2021][["iso3", "gdp_pc_usd"]]
    d = present.merge(g21, on="iso3", how="left")
    d["log_gdp"] = np.log(d["gdp_pc_usd"].clip(lower=100))
    d["africa"] = (d["region"] == "Africa").astype(int)
    d.to_csv(TABLES / "penumbra_missing_by_country.csv", index=False)
    d2 = d.dropna(subset=["log_gdp"])

    tests = []
    m4 = smf.ols("missing_rate ~ log_gdp", data=d2).fit()
    # Expected direction: v1 §5.2 hypothesised "poorer countries miss more". The empirics may reverse — see the onset analysis
    onset = master[master["offgrid_renewable_capacity_mw"].fillna(0) > 0].groupby("iso3")["year"].min()
    d2 = d2.assign(onset=onset.reindex(d2["iso3"]).values)
    oecd_onset = d2.loc[d2["log_gdp"] > np.log(20000), "onset"]
    poor_onset = d2.loc[d2["log_gdp"] < np.log(4000), "onset"]
    tests.append(dict(test="H4: missingness ~ log(GDP per capita)", coef=m4.params["log_gdp"],
                      p=m4.pvalues["log_gdp"], n=int(m4.nobs),
                      verdict=("direction reversed (empirical): high-income countries miss more — consistent with the 'delayed reporting onset' "
                               "explanation, but this alone cannot prove the causal mechanism. "
                               f"High-income group off-grid reporting onset median {oecd_onset.median():.0f}, "
                               f"low-income group {poor_onset.median():.0f} (onset test: "
                               f"{'significant' if stats.mannwhitneyu(poor_onset, oecd_onset, alternative='less').pvalue < 0.01 else 'not significant'})"
                               if m4.pvalues["log_gdp"] < 0.01 and m4.params["log_gdp"] > 0
                               else ("supported (high-income countries miss significantly less)"
                                     if m4.pvalues["log_gdp"] < 0.01 and m4.params["log_gdp"] < 0
                                     else "not supported (p≥0.01)"))))
    m5 = smf.ols("missing_rate ~ log_gdp + africa", data=d2).fit()
    a = m5.params.get("africa", np.nan)
    pa = m5.pvalues.get("africa", np.nan)
    tests.append(dict(test="H5: after controlling for income, Africa misses more", coef=a, p=pa, n=int(m5.nobs),
                      verdict="supported (the Africa penalty is significant)" if (np.isfinite(pa) and pa < 0.05 and a > 0)
                      else "not supported (p≥0.05)"))
    # simple grouped comparison
    af = d2[d2["africa"] == 1]["missing_rate"]
    naf = d2[d2["africa"] == 0]["missing_rate"]
    t = stats.mannwhitneyu(af, naf, alternative="greater")
    tests.append(dict(test="H5b: Africa vs non-Africa missingness (Mann-Whitney U, one-sided)",
                      coef=af.median() - naf.median(), p=t.pvalue,
                      n=int(len(af) + len(naf)),
                      verdict="supported" if t.pvalue < 0.05 else "not supported"))
    hdf = pd.DataFrame(tests)
    hdf.to_csv(TABLES / "penumbra_tests.csv", index=False)
    print("\n  Penumbra tests:")
    for _, r in hdf.iterrows():
        print(f"    {r['test']}\n      coefficient={r['coef']:.4f} p={r['p']:.3g} n={r['n']} → {r['verdict']}")
    # the deepest-penumbra countries (a real off-grid sector but the largest reporting gaps)
    top = d.nlargest(8, "missing_rate")
    print(f"    deepest penumbra (an off-grid sector but the largest 2010–2022 reporting gap): " +
          ", ".join(f"{r.iso3}({r.missing_rate:.0%})" for r in top.itertuples()))
    return hdf


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the rupture and penumbra stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 09_rupture_penumbra — dating / volatility / penumbra")
    print("=" * 78)
    detect_ruptures()
    print()
    vol = volatility()
    print()
    penumbra_tests(vol)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
