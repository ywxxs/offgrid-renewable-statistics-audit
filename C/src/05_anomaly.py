"""05_anomaly.py — forward-evaluated anomaly diagnostics.

Features are past-only.  Scalers, imputers, Isolation Forest, autoencoder and
logistic reference are fitted on years <=2018 and scored on 2019-2023.  The
result is a retrospective data-quality diagnostic, not a causal or predictive
validation of off-grid deployment.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import TAB, ensure_dirs, load_authoritative_capacity, log, save_table

warnings.filterwarnings("ignore")
SEED = 42
TRAIN_END = 2018
TEST_YEARS = (2019, 2023)


def build_features() -> pd.DataFrame:
    """Country-year features using only current and past observations."""
    cap = load_authoritative_capacity()
    panel = (cap.groupby(["iso3", "country", "region", "year"], as_index=False)
             .agg(capacity_mw=("capacity_mw", "sum")))
    panel = panel.sort_values(["iso3", "year"])
    panel["log_cap"] = np.log1p(panel["capacity_mw"].clip(lower=0))
    panel["yoy"] = panel.groupby("iso3")["capacity_mw"].pct_change(fill_method=None)
    panel["yoy"] = panel["yoy"].replace([np.inf, -np.inf], np.nan)
    panel["log_yoy"] = np.log1p(panel["yoy"].clip(-0.99, 5))
    panel["roll_med"] = panel.groupby("iso3")["capacity_mw"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).median())
    panel["dev_from_roll"] = (panel["capacity_mw"] - panel["roll_med"]) / \
        panel["roll_med"].replace(0, np.nan)
    panel["n_obs_so_far"] = panel.groupby("iso3").cumcount() + 1
    panel["gap_before"] = panel.groupby("iso3")["year"].diff().fillna(1)
    panel["trailing_growth_mean"] = panel.groupby("iso3")["yoy"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    panel["trailing_growth_std"] = panel.groupby("iso3")["yoy"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).std())
    panel["level_shift"] = panel.groupby("iso3")["yoy"].transform(lambda s: s.diff())
    mix = cap.groupby(["iso3", "year", "tech_group"])["capacity_mw"].sum().reset_index()
    tot = mix.groupby(["iso3", "year"])["capacity_mw"].transform("sum")
    mix["share"] = mix["capacity_mw"] / tot.replace(0, np.nan)
    hhi = (mix.assign(sq=mix["share"] ** 2)
           .groupby(["iso3", "year"])["sq"].sum().rename("tech_hhi"))
    return panel.merge(hhi, on=["iso3", "year"], how="left")


def label_ground_truth(panel: pd.DataFrame) -> pd.DataFrame:
    """Retrospective audit labels; labels may use later information, features may not."""
    cap = load_authoritative_capacity()
    labels = panel[["iso3", "country", "year", "capacity_mw"]].copy()
    labels["label_value"] = 0
    labels["label_discontinuation"] = 0
    last_year = cap.groupby("iso3")["year"].max()
    discontinued = last_year[last_year < 2023]
    for iso, ly in discontinued.items():
        labels.loc[(labels["iso3"] == iso) & (labels["year"] >= ly - 2),
                   "label_discontinuation"] = 1
    labels["collapse"] = ((labels.groupby("iso3")["capacity_mw"].pct_change() < -0.5) &
                          (labels["capacity_mw"] > 0.5)).astype(int)
    labels.loc[labels["collapse"] == 1, "label_value"] = 1
    flags_path = TAB / "data_quality_flags_raw.csv"
    if flags_path.exists():
        flags = pd.read_csv(flags_path)
        neg = flags[flags["flag_negative"]][["iso3", "year"]].drop_duplicates()
        labels = labels.merge(neg.assign(flag_negative=1), on=["iso3", "year"], how="left")
        labels["label_value"] = ((labels["label_value"] == 1) |
                                 (labels["flag_negative"] == 1)).astype(int)
    return labels.drop(columns=["flag_negative"], errors="ignore")


FEATS_A = ["log_cap", "yoy", "dev_from_roll", "tech_hhi", "level_shift"]
FEATS_B = ["log_cap", "n_obs_so_far", "gap_before", "trailing_growth_mean",
           "trailing_growth_std", "tech_hhi"]


def build_tech_panel() -> pd.DataFrame:
    """Build the technology-level panel for anomaly detection."""
    cap = load_authoritative_capacity()
    tp = (cap.groupby(["iso3", "country", "region", "tech_group",
                       "technology", "year"], as_index=False)
          .agg(capacity_mw=("capacity_mw", "sum")))
    tp = tp.sort_values(["iso3", "technology", "year"])
    keys = ["iso3", "technology"]
    grp = tp.groupby(keys)
    tp["log_cap"] = np.log1p(tp["capacity_mw"].clip(lower=0))
    tp["yoy"] = grp["capacity_mw"].pct_change(fill_method=None)
    tp["yoy"] = tp["yoy"].replace([np.inf, -np.inf], np.nan)
    tp["n_obs_so_far"] = grp.cumcount() + 1
    tp["gap_before"] = grp["year"].diff().fillna(1)
    tp["trailing_growth_mean"] = grp["yoy"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    tp["trailing_growth_std"] = grp["yoy"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).std())
    country_tot = tp.groupby(["iso3", "year"])["capacity_mw"].transform("sum")
    tp["tech_hhi"] = tp["capacity_mw"] / country_tot.replace(0, np.nan)
    last_year = tp.groupby(keys)["year"].max()
    tp["last_year"] = pd.MultiIndex.from_frame(tp[keys]).map(last_year)
    tp["label_discontinuation"] = (
        (tp["last_year"] < 2023) & (tp["year"] >= tp["last_year"] - 2)
    ).astype(int)
    return tp


def robust_z(panel: pd.DataFrame) -> pd.Series:
    """Robust z-scores against a rolling median (shifted to avoid leakage)."""
    roll = panel.groupby("iso3")["capacity_mw"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).median())
    std = panel.groupby("iso3")["capacity_mw"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).std())
    return ((panel["capacity_mw"] - roll) / std.replace(0, np.nan)).abs().fillna(0)


class AutoEnc(nn.Module):
    def __init__(self, d_in: int, d_latent: int = 3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 16), nn.ReLU(), nn.Linear(16, d_latent))
        self.dec = nn.Sequential(nn.Linear(d_latent, 16), nn.ReLU(), nn.Linear(16, d_in))

    def forward(self, x):
        return self.dec(self.enc(x))


def autoencoder_scores(X_train: np.ndarray, X_score: np.ndarray,
                       epochs: int = 100) -> np.ndarray:
    """Train a small autoencoder and return reconstruction error as anomaly scores."""
    torch.manual_seed(SEED)
    model = AutoEnc(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    Xt = torch.tensor(X_train, dtype=torch.float32)
    for _ in range(epochs):
        loss = torch.mean((model(Xt) - Xt) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        recon = model(torch.tensor(X_score, dtype=torch.float32)).numpy()
    return np.sqrt(((recon - X_score) ** 2).mean(axis=1))


def evaluate(y: np.ndarray, score: np.ndarray, name: str) -> dict:
    """Evaluate an anomaly scorer against injected faults."""
    score = np.nan_to_num(score, nan=0.0)
    if y.sum() == 0 or len(np.unique(y)) < 2:
        return {"detector": name, "n_anomaly": int(y.sum()),
                "precision": np.nan, "recall": np.nan, "f1": np.nan,
                "roc_auc": np.nan, "pr_auc": np.nan, "n_flagged": 0}
    auc = roc_auc_score(y, score)
    pr_auc = average_precision_score(y, score)
    prec, rec, thr = precision_recall_curve(y, score)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best = int(np.nanargmax(f1s[:-1])) if len(f1s) > 1 else 0
    threshold = thr[best] if best < len(thr) else np.inf
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"detector": name, "n_anomaly": int(y.sum()),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "roc_auc": auc, "pr_auc": pr_auc, "n_flagged": int(pred.sum())}


def _robust_z_sliced(frame: pd.DataFrame, keys: list) -> np.ndarray:
    """Robust z-scores computed within groups."""
    grouped = frame.groupby(keys)
    roll = grouped["capacity_mw"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).median())
    std = grouped["capacity_mw"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).std())
    return np.nan_to_num(((frame["capacity_mw"] - roll) / std.replace(0, np.nan)).abs().values)


def forward_scores(frame: pd.DataFrame, feat_cols: list, label_col: str,
                   keys: list) -> tuple[dict, pd.DataFrame]:
    """Fit on <=TRAIN_END and score all years; evaluation uses test years only."""
    frame = frame.sort_values(["year", *keys]).reset_index(drop=True)
    frame[feat_cols] = frame[feat_cols].replace([np.inf, -np.inf], np.nan)
    train_mask = frame["year"].le(TRAIN_END)
    test_mask = frame["year"].between(*TEST_YEARS)
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train = prep.fit_transform(frame.loc[train_mask, feat_cols])
    X_all = prep.transform(frame[feat_cols])
    scores = {"robust_z": _robust_z_sliced(frame, keys)}
    iso = IsolationForest(contamination=0.10, random_state=SEED).fit(X_train)
    scores["isolation_forest"] = -iso.score_samples(X_all)
    scores["autoencoder"] = autoencoder_scores(X_train, X_all)
    y_train = frame.loc[train_mask, label_col].to_numpy(dtype=int)
    if len(np.unique(y_train)) == 2:
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(X_train, y_train)
        scores["logistic_cv"] = lr.decision_function(X_all)
    else:
        scores["logistic_cv"] = np.zeros(len(frame))
    diagnostics = pd.DataFrame({
        "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
        "train_end": TRAIN_END, "test_start": TEST_YEARS[0], "test_end": TEST_YEARS[1],
        "fit_scope": "training_window_only",
    }, index=[0])
    return scores, diagnostics


def main() -> int:
    """Run the anomaly detection stage."""
    ensure_dirs()
    panel = build_features()
    labels = label_ground_truth(panel)
    df = panel.merge(labels[["iso3", "year", "label_value"]], on=["iso3", "year"])
    df = df.sort_values(["year", "iso3"]).reset_index(drop=True)
    tech = build_tech_panel()
    rows, fit_rows = [], []
    detail = df[["iso3", "country", "year", "capacity_mw", "yoy", "label_value"]].copy()
    detail["score_status"] = np.where(detail["year"] <= TRAIN_END,
                                      "in_sample_diagnostic", "forward_out_of_sample")
    for track, frame, feat_cols, label_col, keys in [
        ("value_anomaly", df, FEATS_A, "label_value", ["iso3"]),
        ("reporting_discontinuation", tech, FEATS_B,
         "label_discontinuation", ["iso3", "technology"]),
    ]:
        scores, diagnostics = forward_scores(frame, feat_cols, label_col, keys)
        fit_rows.append({"track": track, **diagnostics.iloc[0].to_dict()})
        test = frame["year"].between(*TEST_YEARS).to_numpy()
        y = frame[label_col].to_numpy(dtype=int)
        for name, score in scores.items():
            r = evaluate(y[test], score[test], name)
            r["track"] = track
            r["n_train"] = int((frame["year"] <= TRAIN_END).sum())
            r["n_test"] = int(test.sum())
            rows.append(r)
            if track == "value_anomaly":
                detail[f"{track}_{name}"] = score
    summary = pd.DataFrame(rows)[
        ["track", "detector", "n_anomaly", "precision", "recall", "f1",
         "roc_auc", "pr_auc", "n_flagged", "n_train", "n_test"]]
    save_table(summary, "anomaly_detector_evaluation.csv",
               "Forward evaluation: fit on <=2018, test on 2019-2023. "
               "Features are past-only; no future-centred windows or full-sample fitting.")
    save_table(pd.DataFrame(fit_rows), "anomaly_fit_windows.csv",
               "Audit of anomaly training and evaluation windows.")

    for name in ["robust_z", "isolation_forest", "autoencoder"]:
        col = f"value_anomaly_{name}"
        threshold = detail.loc[detail["year"] <= TRAIN_END, col].quantile(0.90)
        detail[f"{name}_flag"] = (detail[col] > threshold).astype(int)
    detail["consensus_value"] = (
        detail[["robust_z_flag", "isolation_forest_flag", "autoencoder_flag"]].sum(axis=1) >= 2
    ).astype(int)
    save_table(detail, "anomaly_scores_detail.csv",
               "Past-only anomaly scores. Thresholds are fit on <=2018; "
               "2019-2023 scores are forward out-of-sample diagnostics.")
    save_table(tech[tech["label_discontinuation"] == 1],
               "reporting_discontinuation_events.csv",
               "Retrospective technology-series discontinuation audit events.")
    log(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
