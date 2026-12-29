"""20_tune_models.py — hyperparameter tuning for the revision early-warning
models in 16_revision_forecast.

Same features (cached table from 16), same StratifiedKFold(5) protocol, same
seed. Baseline = 16's configuration (RF: n_estimators=500,
min_samples_leaf=4; LR: default C=1).

Grid
- RandomForest: max_features {sqrt, 0.3, 0.5} x min_samples_leaf {1, 2, 4, 8}
  x max_depth {6, 10, None}
- LogisticRegression: C {0.01, 0.1, 1, 10} with balanced class weights
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC  # noqa: E402
from common import log  # noqa: E402

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, brier_score_loss,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 2026
T = CC.TABLES


def main() -> int:
    """Tune the revision-forecasting hyperparameters."""
    feat = pd.read_csv(T / "revision_forecast_features.csv")
    feat_cols = ["n_years_2021", "vol_2021", "first_year", "mean_log_cap",
                 "log_gdp"]
    X = feat[feat_cols].to_numpy(dtype=float)
    y = feat["high_risk"].to_numpy()
    regions = pd.get_dummies(feat["region"]).to_numpy(dtype=float)
    Xf = np.hstack([X, regions])
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def cv_auc(m, Xm):
        """Cross-validated AUC of a model on the feature matrix."""
        yprob = np.zeros(len(y))
        for tr, te in skf.split(Xm, y):
            mdl = m.__class__(**m.get_params())
            mdl.fit(Xm[tr], y[tr])
            yprob[te] = mdl.predict_proba(Xm[te])[:, 1]
        return (roc_auc_score(y, yprob), yprob)

    rows = []
    # ---- RandomForest grid (16 baseline: min_samples_leaf=4, rest default) ----
    for mf in ("sqrt", 0.3, 0.5):
        for leaf in (1, 2, 4, 8):
            for depth in (6, 10, None):
                m = RandomForestClassifier(
                    n_estimators=500, max_features=mf,
                    min_samples_leaf=leaf, max_depth=depth,
                    random_state=SEED, n_jobs=-1)
                auc, _ = cv_auc(m, Xf)
                rows.append({"model": "rf", "param": f"mf={mf},leaf={leaf},depth={depth}",
                             "cv_auc": round(auc, 4),
                             "baseline": mf == "sqrt" and leaf == 4 and depth is None})
    # ---- LogisticRegression grid (16 baseline: C=1) ----
    for c in (0.01, 0.1, 1.0, 10.0):
        m = LogisticRegression(max_iter=2000, C=c)
        auc, _ = cv_auc(m, X)
        rows.append({"model": "logreg", "param": f"C={c}",
                     "cv_auc": round(auc, 4), "baseline": c == 1.0})
    out = pd.DataFrame(rows)
    out = out.sort_values(["model", "cv_auc"], ascending=[True, False])
    out.to_csv(T / "tune_revision_forecast.csv", index=False)
    log(f"tune_revision_forecast.csv written ({len(out)} configs)")
    for mdl in ("rf", "logreg"):
        sub = out[out["model"] == mdl]
        b, best = sub[sub["baseline"]].iloc[0], sub.iloc[0]
        log(f"{mdl}: CV-AUC {b['cv_auc']:.4f} -> {best['cv_auc']:.4f} "
            f"[{best['param']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
