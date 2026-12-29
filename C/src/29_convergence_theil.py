
"""29_convergence_theil.py — Sigma/beta convergence and Theil decomposition.

Question: is the off-grid energy system converging across countries (poorer
countries catching up) or diverging? Uses the corrected electricity
beneficiaries panel and per-capita population. Three standard tests:

  sigma convergence: cross-country SD of log(per-capita beneficiaries) by year
  beta convergence : growth 2010-2023 regressed on log(initial level);
                     beta < 0 => catch-up
  Theil decomposition: global inequality split into within-region vs
                     between-region components (who is converging with whom)

Outputs
  tables/convergence_sigma.csv
  tables/convergence_beta.csv
  tables/theil_decomposition.csv
  tables/convergence_summary.json
  figures/fig34_convergence_theil.png/.svg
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
import statsmodels.formula.api as smf

from common import FIG, TAB, load_authoritative_beneficiaries, load_country_year_master

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def theil_index(y: np.ndarray) -> float:
    """Theil-T index of a positive vector."""
    y = y[y > 0]
    if len(y) < 2:
        return np.nan
    mu = y.mean()
    return float(np.mean((y / mu) * np.log(y / mu)))


def theil_decompose(y: np.ndarray, groups: np.ndarray):
    """Theil-T split into within-group and between-group components."""
    df = pd.DataFrame({"y": y, "g": groups})
    df = df[df["y"] > 0]
    total = theil_index(df["y"].to_numpy())
    Y = df["y"].sum()
    mu = df["y"].mean()
    within = 0.0
    between = 0.0
    for g, sub in df.groupby("g"):
        yk = sub["y"].sum()
        share = yk / Y
        within += share * theil_index(sub["y"].to_numpy())
        between += share * np.log(sub["y"].mean() / mu)
    return total, within, between


def main() -> None:
    """Run the beneficiaries convergence (Theil) stage."""
    ben = load_authoritative_beneficiaries()
    master = load_country_year_master()
    df = (ben.groupby(["iso3", "country", "region", "year"])["beneficiaries_thousand"]
          .sum().reset_index()
          .merge(master[["iso3", "year", "population"]],
                 on=["iso3", "year"], how="inner"))
    df["b_pc"] = df["beneficiaries_thousand"] * 1000.0 / df["population"]
    df = df[(df["b_pc"] > 0) & (df["population"] > 0)]
    df["log_bpc"] = np.log(df["b_pc"])

    # sigma convergence
    sigma = (df.groupby("year")["log_bpc"].std()
             .reset_index(name="sigma_log_bpc"))
    sigma.to_csv(TAB / "convergence_sigma.csv", index=False)

    # beta convergence: growth 2010-2023 on log initial level
    d0 = df[df["year"] == 2010].set_index("iso3")
    d1 = df[df["year"] == 2023].set_index("iso3")
    j = d0[["log_bpc", "region"]].join(
        d1[["log_bpc"]], how="inner", lsuffix="_2010", rsuffix="_2023")
    j["growth"] = j["log_bpc_2023"] - j["log_bpc_2010"]
    j = j.reset_index()
    beta_model = smf.ols("growth ~ log_bpc_2010", data=j).fit()
    beta_region = smf.ols("growth ~ log_bpc_2010 + C(region)", data=j).fit()
    beta = pd.DataFrame({
        "specification": ["pooled", "region_fixed_effects"],
        "beta": [round(float(beta_model.params["log_bpc_2010"]), 4),
                 round(float(beta_region.params["log_bpc_2010"]), 4)],
        "p_value": [round(float(beta_model.pvalues["log_bpc_2010"]), 4),
                    round(float(beta_region.pvalues["log_bpc_2010"]), 4)],
        "n": [int(beta_model.nobs), int(beta_region.nobs)],
    })
    beta.to_csv(TAB / "convergence_beta.csv", index=False)

    # Theil decomposition by year
    rows = []
    for y in sorted(df["year"].unique()):
        sub = df[df["year"] == y]
        t, w, b = theil_decompose(sub["b_pc"].to_numpy(), sub["region"].to_numpy())
        rows.append({"year": int(y), "theil_total": round(t, 4),
                     "within_region": round(w, 4), "between_region": round(b, 4),
                     "between_share_pct": round(b / t * 100, 1) if t > 0 else np.nan})
    theil = pd.DataFrame(rows)
    theil.to_csv(TAB / "theil_decomposition.csv", index=False)

    # figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    ax1.plot(sigma["year"], sigma["sigma_log_bpc"], "o-", ms=3, lw=1.6,
             color="#2D7FF9")
    ax1.set_xlabel("year")
    ax1.set_ylabel("SD of log(per-capita beneficiaries)")
    ax1.set_title("Sigma convergence across countries")
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.stackplot(theil["year"], theil["within_region"], theil["between_region"],
                  colors=["#2D7FF9", "#E8A33D"], alpha=0.85,
                  labels=["within-region", "between-region"])
    ax2.set_xlabel("year")
    ax2.set_ylabel("Theil index")
    ax2.set_title("Inequality decomposed: within vs between regions")
    ax2.legend(loc="upper left", frameon=False, fontsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig34_convergence_theil.png")
    fig.savefig(FIG / "fig34_convergence_theil.svg")
    plt.close(fig)

    sig = lambda y: float(sigma.loc[sigma["year"] == y, "sigma_log_bpc"].iloc[0])
    th = lambda y: theil.loc[theil["year"] == y].iloc[0]
    summary = {
        "module": "29_convergence_theil",
        "variable": "per-capita off-grid electricity beneficiaries (corrected panel)",
        "sigma": {"2000": round(sig(2000), 3), "2010": round(sig(2010), 3),
                  "2020": round(sig(2020), 3), "2023": round(sig(2023), 3),
                  "direction": "declining sigma = convergence"},
        "beta_2010_2023": beta.to_dict("records"),
        "theil": {
            "2000": {"total": float(th(2000)["theil_total"]),
                     "between_share_pct": float(th(2000)["between_share_pct"])},
            "2023": {"total": float(th(2023)["theil_total"]),
                     "between_share_pct": float(th(2023)["between_share_pct"])},
        },
        "interpretation": ("sigma falling + beta < 0 = countries are converging in "
                           "per-capita off-grid access; the between-region share of "
                           "inequality says whether catch-up is global or regional"),
    }
    with open(TAB / "convergence_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
