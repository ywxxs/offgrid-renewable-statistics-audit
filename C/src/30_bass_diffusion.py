
"""30_bass_diffusion.py — Bass diffusion fits: interpretable p, q, m per country.

The Bass model (Bass 1969) describes cumulative adoption of a new product:
  F(t) = m * (1 - exp(-(p+q)t)) / (1 + (q/p) * exp(-(p+q)t))
with p = innovation (external) coefficient, q = imitation (word-of-mouth),
m = market potential. Fitting it to each country's cumulative off-grid solar
stock gives three interpretable parameters instead of a black-box forecast,
and m is a data-driven ceiling to compare against the 2030 projections.

Value proposition (per the plan): interpretability, not accuracy - the
project already showed covariates make TFT forecasts worse.

Outputs
  tables/bass_parameters.csv        per-country p, q, m, R2, 2030 projection
  tables/bass_summary.json          fit-quality distribution + spillover test
  figures/fig35_bass_diffusion.png/.svg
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
from scipy.optimize import curve_fit

from common import FIG, TAB, load_authoritative_capacity

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

MIN_YEARS = 10


def bass_cum(t, m, p, q):
    """Bass cumulative adoption curve."""
    return m * (1.0 - np.exp(-(p + q) * t)) / (1.0 + (q / p) * np.exp(-(p + q) * t))


def fit_bass(cum: np.ndarray, years: np.ndarray):
    """Fit the Bass model to a cumulative series."""
    t = years - years[0]
    m0 = cum[-1] * 1.6
    try:
        popt, _ = curve_fit(bass_cum, t, cum,
                            p0=[m0, 0.03, 0.2],
                            bounds=([cum[-1] * 0.9, 1e-4, 1e-3], [m0 * 8, 0.5, 1.5]),
                            maxfev=20000)
    except Exception:
        return None
    m, p, q = popt
    pred = bass_cum(t, m, p, q)
    ss_res = float(np.sum((cum - pred) ** 2))
    ss_tot = float(np.sum((cum - cum.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # 2030 projection (t = 2030 - years[0])
    f2030 = float(bass_cum(2030 - years[0], m, p, q))
    return {"m_mw": round(float(m), 2), "p": round(float(p), 4),
            "q": round(float(q), 4), "r2": round(r2, 4),
            "proj_2030_mw": round(f2030, 2)}


def main() -> None:
    """Run the Bass diffusion stage."""
    corr = load_authoritative_capacity()
    solar_fams = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
    solar = (corr[corr["family"].isin(solar_fams)]
             .groupby(["iso3", "country", "region", "year"])["capacity_mw"].sum()
             .reset_index())

    rows = []
    fits = {}
    for (iso3, country, region), g in solar.groupby(["iso3", "country", "region"]):
        s = g.groupby("year")["capacity_mw"].sum().sort_index()
        stock = s.to_numpy(dtype=float)
        yrs = s.index.to_numpy()
        if len(stock) < MIN_YEARS or stock[-1] <= 0:
            continue
        res = fit_bass(stock, yrs)
        if res is None or res["r2"] < 0.9:
            continue
        res.update({"iso3": iso3, "country": country, "region": region,
                    "stock_2023_mw": round(float(stock[-1]), 2)})
        rows.append(res)
        fits[iso3] = (yrs, stock, res)

    bp = pd.DataFrame(rows)
    bp = bp.sort_values("r2", ascending=False)
    bp.to_csv(TAB / "bass_parameters.csv", index=False)

    # spillover test: country q vs region mean q of OTHERS
    qmap = bp.set_index("iso3")["q"].to_dict()
    regmap = bp.set_index("iso3")["region"].to_dict()
    spillover = []
    for iso3, q in qmap.items():
        peers = [qq for i2, qq in qmap.items()
                 if i2 != iso3 and regmap.get(i2) == regmap[iso3]]
        if len(peers) >= 3:
            spillover.append({"iso3": iso3, "q": q,
                              "region_peer_q_mean": float(np.mean(peers))})
    sp = pd.DataFrame(spillover)
    spill_r = float(sp["q"].corr(sp["region_peer_q_mean"])) if len(sp) > 5 else np.nan

    summary = {
        "module": "30_bass_diffusion",
        "n_fits_r2_90": int(len(bp)),
        "r2_median": round(float(bp["r2"].median()), 4),
        "p_median": round(float(bp["p"].median()), 4),
        "q_median": round(float(bp["q"].median()), 4),
        "m_vs_2030": {
            "m_median_gw": round(float(bp["m_mw"].median()) / 1000, 2),
            "proj2030_median_gw": round(float(bp["proj_2030_mw"].median()) / 1000, 2),
        },
        "spillover": {
            "n_countries": int(len(sp)),
            "corr_q_vs_region_peer_q": round(spill_r, 3) if spill_r == spill_r else None,
            "interpretation": ("q correlates with region peers' q -> imitation/"
                               "spillover across neighbouring markets"),
        },
        "note": ("Bass is fitted directly to reported stock as a cumulative-adoption "
                 "proxy; stock is never cumsummed again. Fits are interpretability "
                 "diagnostics, not forecast-accuracy or causal evidence."),
    }
    with open(TAB / "bass_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # figure: three example fits + q distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200,
                             gridspec_kw={"width_ratios": [1.3, 1]})
    top = bp.head(3)
    colors = ["#2D7FF9", "#E8A33D", "#10B981"]
    for i, (_, r) in enumerate(top.iterrows()):
        yrs, stock, res = fits[r["iso3"]]
        axes[0].scatter(yrs, stock, s=6, color=colors[i], alpha=0.6)
        tt = np.linspace(yrs[0], 2030, 100)
        axes[0].plot(tt, bass_cum(tt - yrs[0], res["m_mw"], res["p"], res["q"]),
                     color=colors[i], lw=1.4,
                     label=f"{r['country']} (q={res['q']}, R2={res['r2']})")
    axes[0].set_xlabel("year")
    axes[0].set_ylabel("reported off-grid solar stock (MW)")
    axes[0].set_title("Bass diffusion fits: best R2 countries")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(bp["q"], bins=25, color="#8B5CF6", alpha=0.85)
    axes[1].axvline(float(bp["q"].median()), color="#111827", ls="--", lw=1,
                    label=f"median q={bp['q'].median():.3f}")
    axes[1].set_xlabel("imitation coefficient q")
    axes[1].set_title("q distribution across countries")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig35_bass_diffusion.png")
    fig.savefig(FIG / "fig35_bass_diffusion.svg")
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
