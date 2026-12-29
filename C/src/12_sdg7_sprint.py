"""12_sdg7_sprint.py — SDG7 'last sprint' scenario simulator (v1 #7).

Builds 2024-2030 trajectories for every country's off-grid capacity under
three scenarios, with uncertainty:

  * high  — growth continues at the 90th percentile of each country's
            historical 5-year CAGR;
  * central — historical median CAGR, damped toward mature-market growth;
  * low    — growth frozen at recent deployment levels.

For each scenario the module computes the probability that the country's
2030 off-grid capacity exceeds its own 2023 level by the SDG7-spirited
'doubling' benchmark (v1 #7), from 2000 bootstrap resamples of the CAGR
distribution.  Outputs a global pathway table and attainment probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import TAB, ensure_dirs, load_authoritative_capacity, log, save_table

BOOTSTRAPS = 2000
TARGET_YEAR = 2030


def historical_cagr(cap: pd.DataFrame) -> pd.DataFrame:
    """Country 1-/3-/5-year compound growth history of off-grid capacity."""
    panel = (cap.groupby(["iso3", "country", "region", "year"],
                         as_index=False)["capacity_mw"].sum())
    panel = panel.sort_values(["iso3", "year"])
    rows = []
    for iso, grp in panel.groupby("iso3"):
        s = grp.set_index("year")["capacity_mw"]
        s = s[s > 0]
        if len(s) < 4:
            continue
        cagrs = []
        for window in (1, 3, 5):
            if len(s) > window:
                start = s.iloc[-window - 1]
                end = s.iloc[-1]
                if start > 0 and end > 0 and end >= start:
                    cagrs.append((end / start) ** (1 / window) - 1)
        if not cagrs:
            continue
        rows.append({
            "iso3": iso, "country": grp["country"].iloc[-1],
            "region": grp["region"].iloc[-1], "capacity_2023": float(s.iloc[-1]),
            "cagr_median": float(np.median(cagrs)),
            "cagr_p10": float(np.percentile(cagrs, 10)),
            "cagr_p90": float(np.percentile(cagrs, 90)),
            "n_cagr_obs": len(cagrs),
        })
    return pd.DataFrame(rows)


def simulate(df: pd.DataFrame) -> pd.DataFrame:
    """Monte Carlo the SDG 7.b.1 sprint trajectories."""
    rng = np.random.default_rng(7)
    years = list(range(2024, TARGET_YEAR + 1))
    rows = []
    for _, rec in df.iterrows():
        # scenario growth rates with bootstrap noise on the CAGR spread
        spread = max(rec["cagr_p90"] - rec["cagr_p10"], 0.02)
        central = np.clip(rec["cagr_median"], -0.05, 0.80)
        high = np.clip(rec["cagr_p90"] + 0.5 * spread, -0.05, 1.20)
        low = max(central - spread, 0.0)
        paths = {}
        for name, g in [("high", high), ("central", central), ("low", low)]:
            # damp growth toward mature-market rates (exponential decay to 60%)
            gs = [g * (0.6 ** (y / 7)) for y in range(1, len(years) + 1)]
            boot = rng.normal(gs, spread / 2, size=(BOOTSTRAPS, len(years)))
            boot = np.clip(boot, -0.5, 1.5)
            base = rec["capacity_2023"]
            path = base * np.cumprod(1 + boot, axis=1)
            paths[name] = path
            rows.append({
                "iso3": rec["iso3"], "country": rec["country"],
                "region": rec["region"], "scenario": name,
                "capacity_2023_mw": rec["capacity_2023"],
                **{f"fc_{years[i]}": float(np.median(path[:, i]))
                   for i in range(len(years))},
                "ci_low_2030": float(np.percentile(path[:, -1], 5)),
                "ci_high_2030": float(np.percentile(path[:, -1], 95)),
                "prob_double_by_2030": float((
                    path[:, -1] >= 2 * base).mean()),
            })
    out = pd.DataFrame(rows)
    # wide comparison + scenario ranking
    return out


def main() -> int:
    """Run the sprint stage."""
    ensure_dirs()
    cap = load_authoritative_capacity()
    cagr = historical_cagr(cap)
    save_table(cagr, "historical_cagr.csv",
               "Country historical compound growth rates (1/3/5-year windows) "
               "of off-grid capacity — the simulator's empirical input.")
    log(f"countries with CAGR history: {len(cagr)}")

    paths = simulate(cagr)
    save_table(paths, "sdg7_sprint_scenarios.csv",
               "SDG7 Sprint Simulator: 2024-2030 off-grid capacity pathways "
               "under high/central/low scenarios with bootstrap 90% CI and "
               "the probability of doubling by 2030 (v1 innovation #7).")

    central = paths[paths["scenario"] == "central"]
    log(f"central scenario: median 2030 capacity "
        f"{central['fc_2030'].median():.1f} MW; "
        f"P(double by 2030) median "
        f"{central['prob_double_by_2030'].median():.2f}")
    top = central.nlargest(8, "prob_double_by_2030")
    log("highest doubling probabilities:\n" + top[
        ["iso3", "capacity_2023_mw", "fc_2030", "ci_low_2030",
         "ci_high_2030", "prob_double_by_2030"]].round(2).to_string(index=False))
    # global pathway
    globe = paths.groupby(["scenario", ])[
        [c for c in paths.columns if c.startswith("fc_")]].sum()
    save_table(globe.reset_index(), "sdg7_sprint_global_pathway.csv",
               "Global off-grid capacity pathway 2024-2030 by scenario "
               "(sum over countries; CI in the country table).")
    log("global 2030 pathway\n" + globe[["fc_2024", "fc_2030"]]
        .round(0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
