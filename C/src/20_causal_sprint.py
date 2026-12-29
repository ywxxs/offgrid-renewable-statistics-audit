"""20_causal_sprint.py — association-based scenario sensitivity.

The legacy filename is retained for pipeline numbering.  The lever is read
from ``association_partial_linear_result.csv`` and its interval is propagated
as a scenario sensitivity.  No credible causal identification is claimed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from common import TAB, ensure_dirs, load_authoritative_capacity, log, save_table

BOOTSTRAPS = 2000
TARGET_YEAR = 2030


def _load_sprint():
    """Load the sprint module by path."""
    spec = importlib.util.spec_from_file_location(
        "sprint12", Path(__file__).with_name("12_sdg7_sprint.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_association_result() -> dict:
    """Load the partial-linear association result."""
    path = TAB / "association_partial_linear_result.csv"
    if not path.exists():
        raise FileNotFoundError(f"required association result not found: {path}")
    row = pd.read_csv(path).iloc[0]
    theta = float(row["adjusted_association_log_growth"])
    low, high = map(float, row["ci95"].strip("[]").split(","))
    return {"theta": theta, "ci_low": low, "ci_high": high,
            "identification_status": "associational_scenario_only"}


def simulate_with_lever(df: pd.DataFrame, theta: float = 0.0,
                        lever_iso: set | None = None) -> pd.DataFrame:
    """Scenario simulation; ``theta`` is an associational lever, not an intervention."""
    rng = np.random.default_rng(7)
    years = list(range(2024, TARGET_YEAR + 1))
    rows = []
    for _, rec in df.iterrows():
        spread = max(rec["cagr_p90"] - rec["cagr_p10"], 0.02)
        central = np.clip(rec["cagr_median"], -0.05, 0.80)
        high = np.clip(rec["cagr_p90"] + 0.5 * spread, -0.05, 1.20)
        low = max(central - spread, 0.0)
        lever = theta if lever_iso is None or rec["iso3"] in lever_iso else 0.0
        for name, g in [("high", high), ("central", central), ("low", low)]:
            gs = [g * (0.6 ** (y / 7)) for y in range(1, len(years) + 1)]
            boot = rng.normal(gs, spread / 2, size=(BOOTSTRAPS, len(years)))
            boot = np.clip(boot, -0.5, 1.5)
            base = rec["capacity_2023"]
            path = base * np.cumprod(1 + boot, axis=1)
            final = path[:, -1] * np.exp(lever)
            rows.append({"iso3": rec["iso3"], "scenario": name,
                         "capacity_2023_mw": base, "fc_2030": float(np.median(final)),
                         "prob_double_by_2030": float((final >= 2 * base).mean())})
    return pd.DataFrame(rows)


def decomposition(prob: pd.DataFrame, association: pd.DataFrame) -> pd.DataFrame:
    """Decompose the 2030 doubling probability by association strength."""
    df = association.merge(prob[["iso3", "prob_double_by_2030"]], on="iso3", how="inner")
    df = df.dropna(subset=["prob_double_by_2030"])
    drivers = ["ghi_kwh_m2_yr", "log_gdp_2010", "access_2010", "low_access_baseline",
               "log_solar_growth", "log_pop_2010"]
    d = df[drivers].copy()
    d["log_fleet"] = np.log1p(df["cap_2023"])
    drivers = drivers + ["log_fleet"]
    d = d.fillna(d.median())
    z = (d - d.mean()) / d.std().replace(0, 1)
    y = (df["prob_double_by_2030"] >= 0.5).astype(int)
    model = sm.Logit(y, sm.add_constant(z)).fit(disp=0)
    hgb = HistGradientBoostingClassifier(max_depth=3, random_state=0).fit(z, y)
    imp = permutation_importance(hgb, z, y, n_repeats=20, random_state=0)
    out = pd.DataFrame({"driver": drivers,
                        "std_logistic_beta": [float(model.params[c]) for c in drivers],
                        "p_value": [float(model.pvalues[c]) for c in drivers],
                        "perm_importance": imp.importances_mean,
                        "interpretation": "associational_attribution_not_causal"})
    out["direction"] = np.where(out["std_logistic_beta"] > 0,
                                "raises P(double)", "lowers P(double)")
    return out.sort_values("perm_importance", ascending=False).reset_index(drop=True)


def main() -> int:
    """Run the sprint-causal stage."""
    ensure_dirs()
    sprint = _load_sprint()
    cap = load_authoritative_capacity()
    cagr = sprint.historical_cagr(cap)
    association = pd.read_csv(TAB / "association_panel.csv")
    result = load_association_result()
    lever_iso = set(association.loc[association["low_access_baseline"] == 1, "iso3"])

    base = simulate_with_lever(cagr)
    scenarios = {
        "association_low": simulate_with_lever(cagr, result["ci_low"], lever_iso),
        "association_central": simulate_with_lever(cagr, result["theta"], lever_iso),
        "association_high": simulate_with_lever(cagr, result["ci_high"], lever_iso),
    }
    rows = []
    for name, tab in scenarios.items():
        central = tab[tab["scenario"] == "central"]
        rows.append({"pathway": name,
                     "theta_scenario": {"association_low": result["ci_low"],
                                        "association_central": result["theta"],
                                        "association_high": result["ci_high"]}[name],
                     "theta_ci_low": result["ci_low"], "theta_ci_high": result["ci_high"],
                     "global_2030_mw": float(central["fc_2030"].sum()),
                     "median_prob_double": float(central["prob_double_by_2030"].median()),
                     "mean_prob_double": float(central["prob_double_by_2030"].mean()),
                     "n_countries_p_above_0.5": int((central["prob_double_by_2030"] > 0.5).sum()),
                     "identification_status": "associational_scenario_only"})
    pathway = pd.DataFrame(rows)
    save_table(pathway, "association_scenario_pathway.csv",
               "Scenario sensitivity using the adjusted association and its interval. "
               "This is not a causal intervention or causal confidence interval.")

    bt = base[base["scenario"] == "central"].set_index("iso3")
    lever_rows = []
    for name, tab in scenarios.items():
        central = tab[tab["scenario"] == "central"].set_index("iso3")
        for iso in sorted(lever_iso & set(bt.index)):
            lever_rows.append({"iso3": iso, "scenario": name,
                               "base_prob_double": float(bt.loc[iso, "prob_double_by_2030"]),
                               "scenario_prob_double": float(central.loc[iso, "prob_double_by_2030"]),
                               "delta_prob": float(central.loc[iso, "prob_double_by_2030"] -
                                                   bt.loc[iso, "prob_double_by_2030"]),
                               "theta_scenario": float(pathway.set_index("pathway").loc[name, "theta_scenario"]),
                               "identification_status": "associational_scenario_only"})
    save_table(pd.DataFrame(lever_rows), "association_scenario_lever_by_country.csv",
               "Per-country scenario sensitivity for the baseline low-access group; not causal effects.")

    prob = base[base["scenario"] == "central"][["iso3", "prob_double_by_2030"]]
    dec = decomposition(prob, association)
    rename = {"ghi_kwh_m2_yr": "GHI (NASA POWER)",
              "log_gdp_2010": "log GDP per capita (2010)",
              "access_2010": "2010 electricity access (%)",
              "low_access_baseline": "low-access baseline group",
              "log_solar_growth": "2010-23 log solar growth",
              "log_pop_2010": "log population (2010)", "log_fleet": "log fleet size"}
    dec["driver"] = dec["driver"].map(rename)
    save_table(dec, "association_scenario_decomposition.csv",
               "Associational driver attribution for scenario doubling probabilities; not causal.")
    log(pathway.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
