"""32_tune_models.py — forward-validated tuning diagnostics.

Tuning is fit on training windows only and evaluated forward.  The module does
not add models to the headline; it tests whether existing simple baselines and
diagnostics are limited by optimisation rather than information.
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import ensure_dirs, load_authoritative_capacity, log, save_table  # noqa: E402

warnings.filterwarnings("ignore")
m05 = importlib.import_module("05_anomaly")
m19 = importlib.import_module("19_revision_early_warning")
m30 = importlib.import_module("30_bass_diffusion")
TAB = C.TAB


def tune_isolation_forest() -> pd.DataFrame:
    """Tune the isolation-forest anomaly detector."""
    panel = m05.build_features()
    labels = m05.label_ground_truth(panel)
    df = panel.merge(labels[["iso3", "year", "label_value"]], on=["iso3", "year"])
    rows = []
    grid = [(ne, mf, bs) for ne in (100, 300, 500)
            for mf in (0.5, 1.0) for bs in (False, True)]
    for track, frame, cols, lab in [
        ("value_anomaly", df, m05.FEATS_A, "label_value"),
        ("reporting_discontinuation", m05.build_tech_panel(), m05.FEATS_B,
         "label_discontinuation"),
    ]:
        frame = frame.sort_values(["year", "iso3"]).reset_index(drop=True)
        train = frame["year"] <= m05.TRAIN_END
        test = frame["year"].between(*m05.TEST_YEARS)
        prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        X_train = prep.fit_transform(frame.loc[train, cols])
        X_test = prep.transform(frame.loc[test, cols])
        y_test = frame.loc[test, lab].to_numpy(dtype=int)
        for ne, mf, bs in grid:
            model = IsolationForest(n_estimators=ne, max_features=mf,
                                    bootstrap=bs, random_state=42).fit(X_train)
            score = -model.score_samples(X_test)
            rows.append({"track": track, "n_estimators": ne, "max_features": mf,
                         "bootstrap": bs, "roc_auc": roc_auc_score(y_test, score),
                         "pr_auc": average_precision_score(y_test, score),
                         "n_train": int(train.sum()), "n_test": int(test.sum()),
                         "baseline": (ne, mf, bs) == (100, 1.0, False)})
    out = pd.DataFrame(rows).sort_values(["track", "roc_auc"], ascending=[True, False])
    save_table(out, "tune_isolation_forest.csv",
               "Forward IsolationForest grid: fit <=2018, test 2019-2023; no full-sample fitting.")
    return out


def tune_early_warning() -> pd.DataFrame:
    """Tune the revision early-warning threshold."""
    rates = pd.read_csv(TAB / "revision_rates.csv")
    vint = pd.read_csv(TAB / "revision_dataset_vintages.csv")
    vint.columns = [str(c) for c in vint.columns]
    cap = load_authoritative_capacity()
    cov = pd.read_csv(TAB / "revision_meta_science_panel.csv")
    cov = cov.merge(cap.groupby("iso3")["region"].first().rename("region"), on="iso3", how="left")
    samples = m19.build_samples(rates, vint, cov)
    train, test = samples[2], samples[3]
    tech_levels = train["tech_n"].value_counts().head(12).index.tolist()
    region_levels = sorted(train["region"].dropna().unique().tolist())
    xtr, ytr, medians = m19.prep(train, tech_levels, region_levels)
    xte, yte, _ = m19.prep(test, tech_levels, region_levels, medians=medians)
    rows = []
    for mi in (100, 200, 400):
        for lr in (0.03, 0.05, 0.1):
            for md in (3, 4, None):
                for mln in (15, 31):
                    model = HistGradientBoostingClassifier(
                        max_iter=mi, learning_rate=lr, max_depth=md,
                        max_leaf_nodes=mln, class_weight="balanced", random_state=0)
                    cv = cross_val_score(model, xtr, ytr,
                                         cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                         scoring="roc_auc")
                    model.fit(xtr, ytr)
                    p = model.predict_proba(xte)[:, 1]
                    k = max(int(len(yte) * 0.10), 1)
                    top = np.argsort(-p)[:k]
                    rows.append({"max_iter": mi, "learning_rate": lr, "max_depth": md,
                                 "max_leaf_nodes": mln, "cv_auc_train": float(cv.mean()),
                                 "test_auc": roc_auc_score(yte, p),
                                 "top_decile_lift": float(yte[top].mean() / max(yte.mean(), 1e-9)),
                                 "baseline": (mi, lr, md, mln) == (200, 0.05, 4, 31)})
    out = pd.DataFrame(rows).sort_values("cv_auc_train", ascending=False)
    save_table(out, "tune_early_warning.csv",
               "Forward early-warning grid; imputation and model fitting use training data only.")
    return out


def tune_bass() -> pd.DataFrame:
    """Tune the Bass fit with a multistart search."""
    corr = load_authoritative_capacity()
    solar_fams = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
    g = (corr[corr["family"].isin(solar_fams)]
         .groupby(["iso3", "year"])["capacity_mw"].sum().reset_index()
         .sort_values(["iso3", "year"]))

    def fit_multistart(stock, years):
        """Multistart Bass fit."""
        t = years - years[0]
        best, best_sse = None, np.inf
        for m0f in (1.3, 1.6, 2.5):
            for p0 in (0.005, 0.02, 0.08, 0.3):
                for q0 in (0.05, 0.2, 0.6):
                    try:
                        popt, _ = curve_fit(
                            m30.bass_cum, t, stock,
                            p0=[stock[-1] * m0f, p0, q0],
                            bounds=([stock[-1] * 0.9, 1e-4, 1e-3],
                                    [stock[-1] * m0f * 8, 0.5, 1.5]), maxfev=5000)
                    except Exception:
                        continue
                    sse = float(np.sum((stock - m30.bass_cum(t, *popt)) ** 2))
                    if sse < best_sse:
                        best_sse, best = sse, popt
        if best is None:
            return None
        ss_tot = float(np.sum((stock - stock.mean()) ** 2))
        r2 = 1 - best_sse / ss_tot if ss_tot > 0 else np.nan
        return r2, float(m30.bass_cum(2030 - years[0], *best))

    rows = []
    for iso, sub in g.groupby("iso3"):
        stock = sub["capacity_mw"].to_numpy(dtype=float)
        years = sub["year"].to_numpy(dtype=float)
        if len(stock) < 8 or stock[-1] <= 0:
            continue
        base = m30.fit_bass(stock, years)
        tuned = fit_multistart(stock, years)
        rows.append({"iso3": iso, "r2_baseline": base["r2"] if base else np.nan,
                     "r2_multistart": round(tuned[0], 4) if tuned else np.nan,
                     "proj_2030_baseline": base["proj_2030_mw"] if base else np.nan,
                     "proj_2030_multistart": round(tuned[1], 1) if tuned else np.nan})
    out = pd.DataFrame(rows)
    out["r2_gain"] = out["r2_multistart"] - out["r2_baseline"]
    out["improved"] = out["r2_gain"] > 1e-4
    save_table(out, "tune_bass_multistart.csv",
               "Bass multi-start fit directly to reported stock; stock is never cumsummed again.")
    return out


def tune_arima() -> pd.DataFrame:
    """Tune the ARIMA order search."""
    corr = load_authoritative_capacity()
    solar_fams = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
    g = (corr[corr["family"].isin(solar_fams)]
         .groupby(["iso3", "year"])["capacity_mw"].sum().reset_index()
         .sort_values(["iso3", "year"]))

    def mape(actual, forecast):
        """Mean absolute percentage error."""
        actual, forecast = np.asarray(actual), np.asarray(forecast)
        mask = actual > 1.0
        return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask]))) \
            if mask.sum() else np.nan

    rows = []
    for iso, sub in g.groupby("iso3"):
        y = sub["capacity_mw"].to_numpy(dtype=float)
        if len(y) < 14 or y[-6] <= 0:
            continue
        train, test = y[:-5], y[-5:]
        try:
            m_b = mape(test, ARIMA(train, order=(1, 1, 1), trend="t").fit().forecast(5))
        except Exception:
            m_b = np.nan
        best_aic, best_order = np.inf, None
        for p in (0, 1, 2):
            for q in (0, 1, 2):
                if p == 0 and q == 0:
                    continue
                try:
                    fit = ARIMA(train, order=(p, 1, q), trend="t").fit()
                    k = p + q + 1
                    aicc = fit.aic + 2 * k * (k + 1) / max(len(train) - k - 1, 1)
                except Exception:
                    continue
                if aicc < best_aic:
                    best_aic, best_order = aicc, (p, 1, q)
        if best_order is None:
            continue
        try:
            m_t = mape(test, ARIMA(train, order=best_order, trend="t").fit().forecast(5))
        except Exception:
            m_t = np.nan
        rows.append({"iso3": iso, "fixed_order_mape": m_b,
                     "selected_order_mape": m_t, "selected_order": str(best_order)})
    out = pd.DataFrame(rows)
    out["improved"] = out["selected_order_mape"] < out["fixed_order_mape"]
    save_table(out, "tune_arima_order.csv",
               "Forward final-five-year holdout on authoritative solar stock; AICc selection uses train only.")
    return out


def main() -> int:
    """Run the model-tuning stage."""
    ensure_dirs()
    log("== forward tuning: IsolationForest ==")
    tune_isolation_forest()
    log("== forward tuning: revision early warning ==")
    tune_early_warning()
    log("== Bass multi-start on stock ==")
    tune_bass()
    log("== ARIMA order holdout ==")
    tune_arima()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
