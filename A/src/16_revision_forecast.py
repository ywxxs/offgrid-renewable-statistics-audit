
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
16_revision_forecast.py — revision-rate prediction: turning meta-science from "reporting a phenomenon" into "an early-warning tool"
=========================================================================
(review comment #1; the tooling of the v1 §11.1.2 headline)

Task setting (falsifiable)
-----------------
**Before the 2024 edition is published**, using only data-quality features observable at the 2021 time point, can we anticipate which countries
off-grid statistics will be heavily revised between 2021→2024?

- label: the 2021→2024 relative revision magnitude rel_abs_mean (revision.py), binarised (> median = high revision risk)
- features (all available at the 2021 time point):
  the 2021 mirror's coverage years, log series volatility, first reporting year, mean capacity scale (log),
  World Bank log GDP per capita, IRENA region
- models: logistic regression (baseline, interpretable coefficients) + random forest (nonlinear control)
- evaluation: 5-fold cross-validation AUC, out-of-sample accuracy, Brier calibration score
- outputs: a per-country "probability of a large revision next round" table + hit-rate evaluation + calibration plot

Early-warning meaning: if AUC is significantly > 0.5, IRENA can prioritise questionnaire review for high-risk countries before publication —
meta-science becomes an **operational quality-control tool**.

Outputs
----
tables/revision_forecast_features.csv   feature table (2021 time point)
tables/revision_forecast_eval.csv       model evaluation (AUC/accuracy/Brier)
tables/revision_forecast_risk.csv       per-country probability of a large revision next round (with actual labels)
figures/fig24_revision_forecast.png     calibration and hit-rate plot
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC
import revision as R

T, P, F = CC.TABLES, CC.PROCESSED, CC.FIGURES
warnings.filterwarnings("ignore")
SEED = 2026


def build_features() -> pd.DataFrame:
    """2021-time-point observable features + label (2021→2024 revision magnitude)."""
    i21 = pd.read_parquet(P / "irena_2021_clean.parquet")
    ref = pd.read_parquet(P / "country_reference.parquet")[["iso3", "irena_name", "region"]]
    gdp = pd.read_parquet(P / "wb_gdp.parquet")

    off = i21[i21["producer_type"] == "Off-grid electricity"].copy()
    off["lg_cap"] = np.log1p(off["capacity_mw"].clip(lower=0))
    g = off.groupby("irena_name").agg(
        n_years_2021=("year", "count"),
        vol_2021=("lg_cap", "std"),
        first_year=("year", "min"),
        mean_cap=("capacity_mw", "mean"),
    ).reset_index()
    feat = g.merge(ref, on="irena_name", how="left").dropna(subset=["iso3"])
    g21 = gdp[gdp["year"] == 2021][["iso3", "gdp_pc_usd"]]
    feat = feat.merge(g21, on="iso3", how="left")
    feat["log_gdp"] = np.log(feat["gdp_pc_usd"].clip(lower=100))

    # label: 2021→2024 revision magnitude
    cells = R.compute_revision_rates()
    lab = R.country_revision_summary(cells)[["iso3", "rel_abs_mean"]]
    feat = feat.merge(lab, on="iso3", how="inner")
    feat["high_risk"] = (feat["rel_abs_mean"] > feat["rel_abs_mean"].median()).astype(int)
    feat = feat.dropna(subset=["vol_2021", "log_gdp"])
    feat["mean_log_cap"] = np.log1p(feat["mean_cap"].clip(lower=0))
    feat.to_csv(T / "revision_forecast_features.csv", index=False)
    return feat


def train_evaluate(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and evaluate the revision early-warning model (logistic regression, five-fold CV)."""
    feat_cols = ["n_years_2021", "vol_2021", "first_year", "mean_log_cap", "log_gdp"]
    X = feat[feat_cols].to_numpy(dtype=float)
    y = feat["high_risk"].to_numpy()
    # region one-hot (forest only; the logistic regression keeps numeric features for interpretability)
    regions = pd.get_dummies(feat["region"]).to_numpy(dtype=float)
    Xf = np.hstack([X, regions])

    models = {
        "Logistic regression (baseline, interpretable)": (X, LogisticRegression(max_iter=2000, C=10)),
        "Random forest (non-linear control)": (Xf, RandomForestClassifier(
            n_estimators=500, min_samples_leaf=1, max_depth=6,
            random_state=SEED)),
    }
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, oof = [], []
    for name, (Xm, mdl) in models.items():
        yprob = np.zeros(len(y))
        for tr, te in skf.split(Xm, y):
            m = mdl.__class__(**mdl.get_params())
            m.fit(Xm[tr], y[tr])
            yprob[te] = m.predict_proba(Xm[te])[:, 1]
        auc = roc_auc_score(y, yprob)
        acc = accuracy_score(y, (yprob > 0.5).astype(int))
        brier = brier_score_loss(y, yprob)
        rows.append({"model": name, "cv_auc": round(auc, 3),
                     "cv_accuracy": round(acc, 3), "brier": round(brier, 3),
                     "n": int(len(y)), "n_high_risk": int(y.sum())})
        oof.append((name, yprob))
        print(f"  {name:34s} CV AUC={auc:.3f} accuracy={acc:.3f} Brier={brier:.3f}")

    # feature importance (logistic-regression coefficients + forest importance)
    lr = LogisticRegression(max_iter=2000, C=10).fit(X, y)
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=1,
                                max_depth=6,
                                random_state=SEED).fit(Xf, y)
    imp = pd.DataFrame({
        "feature": feat_cols + list(pd.get_dummies(feat["region"]).columns),
        "lr_coef": np.round(list(lr.coef_[0]) + [np.nan] * regions.shape[1], 3),
        "rf_importance": np.round(rf.feature_importances_, 3),
    }).sort_values("rf_importance", ascending=False)
    imp.to_csv(T / "revision_forecast_importance.csv", index=False)
    print(f"\n  feature importance (top 5):")
    for _, r in imp.head(5).iterrows():
        print(f"    {r['feature']:18s} RF={r['rf_importance']:.3f} "
               + (f"LR coefficient={r['lr_coef']:+.2f}" if np.isfinite(r["lr_coef"]) else ""))

    # risk-prediction table (production model = the higher out-of-sample AUC; currently the logistic regression)
    best_name, best_prob = max(oof, key=lambda kv: roc_auc_score(y, kv[1]))
    risk = feat[["iso3", "irena_name", "region"]].copy()
    risk["model"] = best_name
    risk["prob_high_revision"] = best_prob
    risk["actual"] = y
    risk["hit"] = ((risk["prob_high_revision"] > 0.5) & (risk["actual"] == 1)) | \
                  ((risk["prob_high_revision"] <= 0.5) & (risk["actual"] == 0))
    risk = risk.sort_values("prob_high_revision", ascending=False).reset_index(drop=True)
    risk.to_csv(T / "revision_forecast_risk.csv", index=False)
    hit_rate = float(risk["hit"].mean())
    print(f"\n  production model: {best_name}")
    print(f"  early-warning hit rate (full sample, 0.5 threshold): {hit_rate:.1%} (random baseline 50%)")
    print(f"  high-risk top 10 (most likely to be heavily revised next round):")
    for _, r in risk.head(10).iterrows():
        print(f"    {r['iso3']} {r['irena_name'][:20]:20s} p={r['prob_high_revision']:.2f} "
              f"observed={'high' if r['actual'] == 1 else 'low'} {'hit' if r['hit'] else '✗'}")
    return pd.DataFrame(rows), risk


def make_figure(risk: pd.DataFrame) -> None:
    """Render the revision-risk figure."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    # left: calibration curve
    frac_pos, mean_pred = calibration_curve(risk["actual"], risk["prob_high_revision"],
                                            n_bins=6, strategy="quantile")
    axes[0].plot(mean_pred, frac_pos, "o-", color="#2D7FF9", label="model")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    axes[0].set_xlabel("predicted probability"); axes[0].set_ylabel("actual high-revision share")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Revision early-warning: calibration curve", fontsize=10)
    # right: risk-score distribution (by actual label)
    axes[1].hist(risk.loc[risk["actual"] == 0, "prob_high_revision"], bins=20,
                 alpha=0.6, color="#10B981", label="actual low-revision")
    axes[1].hist(risk.loc[risk["actual"] == 1, "prob_high_revision"], bins=20,
                 alpha=0.6, color="#EF4444", label="actual high-revision")
    axes[1].axvline(0.5, color="k", ls=":", lw=1)
    axes[1].set_xlabel("predicted high-revision probability (2021 features)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Risk-score distribution (by actual outcome)", fontsize=10)
    fig.tight_layout()
    fig.savefig(F / "fig24_revision_forecast.png", bbox_inches="tight")
    fig.savefig(F / "fig24_revision_forecast.svg", bbox_inches="tight")
    plt.close(fig)
    print("    saved fig24_revision_forecast")


def main() -> int:
    """Run the revision-forecasting stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 16_revision_forecast — revision-rate prediction (meta-science → early warning)")
    print("=" * 78)
    feat = build_features()
    print(f"  feature table: {len(feat)} countries (label: high revision {int(feat['high_risk'].sum())} / "
          f"{len(feat)})")
    print()
    rows, risk = train_evaluate(feat)
    rows.to_csv(T / "revision_forecast_eval.csv", index=False)
    make_figure(risk)
    CC.write_sidecar("revision_forecast_eval.csv",
                     ["label: 2021→2024 relative revision magnitude binarised (> median = high revision risk)",
                      "features all observable at the 2021 time point (coverage years/volatility/first year/capacity scale/income)",
                      "the 2024 off-grid label comes from the authoritative panel; the 2021 generic serves as cross-version features/comparison only",
                      "LogReg + RandomForest, 5-fold CV; AUC/accuracy/Brier calibration",
                      "if AUC is significantly > 0.5 → IRENA can prioritise review of high-risk countries before publication"],
                    "revision-rate prediction (early-warning tool)",
                    ["irena_2021_clean.parquet", "offgrid_renewable_capacity_panel.parquet",
                     "wb_gdp.parquet"], ["revision_forecast_features.csv",
                                         "revision_forecast_eval.csv",
                                         "revision_forecast_risk.csv",
                                         "revision_forecast_importance.csv",
                                         "fig24_revision_forecast"])
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
