"""16_anomaly_fusion.py — forward-calibrated anomaly diagnostics.

Calibration is fit on <=2018 and evaluated on 2019-2023.  Suppression tests use
only past-only medians and a training-window threshold.  DQI v2 remains a
descriptive audit score, not a probability of data reliability.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from common import TAB, ensure_dirs, load_authoritative_capacity, log, save_table

TRAIN_END = 2018
TEST_YEARS = (2019, 2023)


def calibrate() -> pd.DataFrame:
    """Calibrate the anomaly fusion weights."""
    detail = pd.read_csv(TAB / "anomaly_scores_detail.csv")
    cols = ["value_anomaly_robust_z", "value_anomaly_isolation_forest",
            "value_anomaly_autoencoder"]
    y = detail["label_value"].to_numpy(dtype=int)
    train = detail["year"].le(TRAIN_END).to_numpy()
    test = detail["year"].between(*TEST_YEARS).to_numpy()
    rows = []
    out = detail[["iso3", "country", "year"]].copy()
    out["score_status"] = np.where(train, "in_sample_diagnostic", "forward_out_of_sample")
    for col in cols:
        name = col.replace("value_anomaly_", "")
        x = detail[[col]].to_numpy(dtype=float)
        if len(np.unique(y[train])) < 2:
            continue
        lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(x[train], y[train])
        p = lr.predict_proba(x)[:, 1]
        out[f"p_{name}"] = p
        rows.append({"detector": name,
                     "brier_forward": float(brier_score_loss(y[test], p[test])),
                     "mean_p_forward": float(p[test].mean()),
                     "n_train": int(train.sum()), "n_test": int(test.sum()),
                     "positive_rate_train": float(y[train].mean()),
                     "positive_rate_test": float(y[test].mean()),
                     "fit_window": "<=2018", "evaluation_window": "2019-2023"})
    out["p_anomaly_ml"] = out[[c for c in out.columns if c.startswith("p_")]].mean(axis=1)
    save_table(pd.DataFrame(rows), "anomaly_calibration.csv",
               "Forward Platt calibration: fit <=2018, evaluate 2019-2023. "
               "Probabilities are diagnostic and not externally calibrated.")
    save_table(out, "anomaly_probabilities.csv",
               "Forward-calibrated anomaly diagnostic probabilities with score status.")
    log("calibration:\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    return out


def dqi_v2(p: pd.DataFrame) -> pd.DataFrame:
    """Compute DQI v2 with the anomaly dimension."""
    dqi = pd.read_csv(TAB / "dqi_scores.csv")
    per = p.groupby("iso3")["p_anomaly_ml"].mean().rename("ml_anomaly_rate")
    merged = dqi.merge(per, on="iso3", how="left")
    merged["ml_anomaly_rate"] = merged["ml_anomaly_rate"].fillna(
        merged["ml_anomaly_rate"].median())
    merged["low_anomaly_ml_n"] = 1 - merged["ml_anomaly_rate"].rank(pct=True)
    norm_cols = ["completeness_n", "contiguity_n", "low_volatility_n",
                 "low_anomaly_ml_n", "continuity_n"]
    merged["dqi_raw_v2"] = merged[norm_cols].mean(axis=1)
    merged["dqi_v2"] = 100 / (1 + np.exp(-6 * (merged["dqi_raw_v2"] - 0.45)))
    merged["score_status"] = "descriptive_audit_score_not_probability"
    save_table(merged, "dqi_v2.csv",
               "DQI v2 descriptive audit score with forward anomaly diagnostic; not a probability.")
    return merged


def anomaly_suppressed_backtest() -> pd.DataFrame:
    """Backtest forecasting with anomaly-suppressed training."""
    pred = importlib.import_module("04_predict")
    p = pd.read_csv(TAB / "anomaly_probabilities.csv")
    threshold = float(p.loc[p["year"] <= TRAIN_END, "p_anomaly_ml"].quantile(0.90))
    flagged = set(zip(p.loc[(p["year"] <= TRAIN_END) &
                            (p["p_anomaly_ml"] > threshold), "iso3"],
                      p.loc[(p["year"] <= TRAIN_END) &
                            (p["p_anomaly_ml"] > threshold), "year"]))
    cap = load_authoritative_capacity()
    panel = (cap.groupby(["iso3", "country", "region", "year"], as_index=False)
             .agg(capacity_mw=("capacity_mw", "sum")))
    panel["clean"] = panel["capacity_mw"]
    for iso, year in flagged:
        mask = (panel["iso3"] == iso) & (panel["year"] == year)
        if mask.any():
            hist = panel[(panel["iso3"] == iso) &
                         (panel["year"].between(year - 5, year - 1))]
            if len(hist):
                panel.loc[mask, "clean"] = hist["capacity_mw"].median()
    origin = 2019
    rows = []
    for iso, grp in panel.groupby("iso3"):
        sub = grp.sort_values("year")
        train_raw = sub[sub["year"] <= origin]["capacity_mw"]
        train_clean = sub[sub["year"] <= origin]["clean"]
        test = sub[sub["year"].between(origin + 1, origin + 4)]
        if len(test) == 0 or train_raw.empty:
            continue
        truth = test.set_index("year")["capacity_mw"].reindex(range(2020, 2024)).to_numpy()
        for variant, train in [("raw", train_raw), ("anomaly_suppressed", train_clean)]:
            for model, fn in [("naive_drift", pred.forecast_naive_drift),
                              ("arima", pred.forecast_arima),
                              ("damped_trend", pred.forecast_damped_trend)]:
                forecast = np.asarray(fn(train, 4), dtype=float)
                rows.append({"iso3": iso, "variant": variant, "model": model,
                             **pred._score(truth, forecast)})
    res = pd.DataFrame(rows)
    out = res.pivot_table(index="model", columns="variant", values="MAPE_pct",
                          aggfunc="median").reset_index()
    out["delta_MAPE_pct"] = out["anomaly_suppressed"] - out["raw"]
    save_table(out, "backtest_anomaly_suppression.csv",
               "Forward 2019-origin test. Threshold fit <=2018; replacement uses "
               "year-5..year-1 medians only. Negative delta means suppression helps.")
    log("suppression test:\n" + out.round(2).to_string(index=False))
    return out


def main() -> int:
    """Run the anomaly-fusion stage."""
    ensure_dirs()
    p = calibrate()
    dqi_v2(p)
    anomaly_suppressed_backtest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
