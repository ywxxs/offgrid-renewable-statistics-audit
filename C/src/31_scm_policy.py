
"""31_scm_policy.py — Synthetic control: Bangladesh's off-grid solar scale-up.

Treatment: Bangladesh's IDCOL solar home system programme, the world's
largest off-grid SHS programme, reached scale around 2010 (from ~0.5 MW in
2007 to multi-MW annual additions). Unit treated = Bangladesh; donor pool =
countries with pre-2010 off-grid solar data and complete series.

Method (Abadie, Diamond & Hainmueller 2010, JASA): fit non-negative weights
summing to 1 on pre-treatment cumulative capacity trajectories (2000-2009);
post-treatment gap = treated - synthetic. Inference: placebo permutation -
re-run SCM for every donor country as pseudo-treated and compare RMSPE
ratios (post/pre); p-value = rank of the true unit.

Outputs
  tables/scm_bangladesh.csv        year, treated, synthetic, gap
  tables/scm_summary.json          ATT, placebo p-value, fit quality
  figures/fig36_scm_bangladesh.png/.svg
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import FIG, TAB, load_authoritative_capacity

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

TREATED = "Bangladesh"
TREAT_YEAR = 2010
PRE = list(range(2000, TREAT_YEAR))
POST = list(range(TREAT_YEAR, 2024))


def scm_weights(donor_pre: np.ndarray, treated_pre: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to 1 minimising pre-treatment MSE."""
    n = donor_pre.shape[1]

    def loss(w):
        """Inner objective: mean squared pre-treatment gap."""
        return float(np.mean((treated_pre - donor_pre @ w) ** 2))

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(loss, np.ones(n) / n, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n, constraints=cons,
                   options={"maxiter": 800, "ftol": 1e-10})
    # Renormalise: SLSQP satisfies the equality constraint only to its
    # tolerance, which varies across platforms; the simplex contract is exact.
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def run_scm(panel: pd.DataFrame, treated: str, treat_year: int):
    """Run synthetic control for one treated country and treatment year."""
    stock = panel.groupby(["country", "year"])["capacity_mw"].sum().unstack(fill_value=np.nan)
    if treated not in stock.index:
        return None
    pre_years = [y for y in stock.columns if y < treat_year]
    donors = [c for c in stock.index if c != treated
              and stock.loc[c, pre_years].notna().all()
              and stock.loc[c, max(pre_years)] > 0]
    if len(donors) < 10:
        return None
    X1 = stock.loc[treated, pre_years].to_numpy(dtype=float)
    X0 = stock.loc[donors, pre_years].to_numpy(dtype=float).T
    w = scm_weights(X0, X1)
    rows = []
    for y in stock.columns:
        syn = float(np.nansum(w * stock.loc[donors, y].to_numpy(dtype=float)))
        tru = float(stock.loc[treated, y]) if pd.notna(stock.loc[treated, y]) else np.nan
        rows.append({"year": int(y), "treated_mw": round(tru, 2) if tru == tru else None,
                     "synthetic_mw": round(syn, 2),
                     "gap_mw": round(tru - syn, 2) if tru == tru else None})
    return pd.DataFrame(rows), donors, w, stock


def main() -> None:
    """Run the synthetic-control policy stage."""
    corr = load_authoritative_capacity()
    solar_fams = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
    panel = (corr[corr["family"].isin(solar_fams)]
             .groupby(["country", "year"])["capacity_mw"].sum().reset_index())

    res = run_scm(panel, TREATED, TREAT_YEAR)
    if res is None:
        raise SystemExit("SCM setup failed: insufficient donor pool")
    out, donors, w, cum = res
    out.to_csv(TAB / "scm_bangladesh.csv", index=False)

    pre_rmspe = float(np.sqrt(np.mean(
        out.loc[out["year"] < TREAT_YEAR, "gap_mw"].dropna() ** 2)))
    post = out.loc[out["year"] >= TREAT_YEAR, "gap_mw"].dropna()
    post_rmspe = float(np.sqrt(np.mean(post ** 2)))
    att = float(post.mean())

    # placebo permutation: every donor as pseudo-treated
    ratios = []
    for d in donors:
        r = run_scm(panel, d, TREAT_YEAR)
        if r is None:
            continue
        o = r[0]
        pre = float(np.sqrt(np.mean(
            o.loc[o["year"] < TREAT_YEAR, "gap_mw"].dropna() ** 2)))
        po = float(np.sqrt(np.mean(
            o.loc[o["year"] >= TREAT_YEAR, "gap_mw"].dropna() ** 2)))
        if pre > 0:
            ratios.append(po / pre)
    true_ratio = post_rmspe / pre_rmspe if pre_rmspe > 0 else np.nan
    p_value = float(np.mean(np.array(ratios) >= true_ratio)) if ratios else np.nan

    summary = {
        "module": "31_scm_policy",
        "treated": TREATED, "treatment_year": TREAT_YEAR,
        "donor_pool_size": len(donors),
        "fit": {"pre_rmspe_mw": round(pre_rmspe, 2),
                "top_weights": sorted(
                    [(donors[i], round(float(w[i]), 3)) for i in range(len(donors))
                     if w[i] > 0.01], key=lambda x: -x[1])[:5]},
        "effect": {"att_mw": round(att, 1),
                   "post_rmspe_mw": round(post_rmspe, 2),
                   "rmspe_ratio": round(true_ratio, 2),
                   "placebo_p_value": round(p_value, 3),
                   "n_placebos": len(ratios)},
        "interpretation": ("positive gap = programme scale-up associated with "
                           "capacity above the synthetic counterfactual; the "
                           "placebo p-value is the Abadie permutation inference"),
        "caveat": ("treatment date is the programme scale-up era (2010), not a "
                   "randomised rollout; SCM reports an association, and the donor "
                   "pool is the set of countries with pre-2010 data. Reported stock "
                   "is used directly and is never cumsummed again."),
    }
    with open(TAB / "scm_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    ax.plot(out["year"], out["treated_mw"], "o-", ms=3, lw=1.6, color="#B45309",
            label="Bangladesh (treated)")
    ax.plot(out["year"], out["synthetic_mw"], "s--", ms=3, lw=1.4, color="#2D7FF9",
            label="synthetic counterfactual")
    ax.axvline(TREAT_YEAR, color="#EF4444", lw=1, ls=":", label="programme scale-up (2010)")
    ax.set_xlabel("year")
    ax.set_ylabel("reported off-grid solar stock (MW)")
    ax.set_title("Synthetic control association: Bangladesh off-grid solar stock")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig36_scm_bangladesh.png")
    fig.savefig(FIG / "fig36_scm_bangladesh.svg")
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
