"""19_revision_early_warning.py — a falsifiable early-warning predictor for
data revisions (T17; v2 deep-dive 5 meta-science).

Question: can the *history* of a cell's revisions forecast whether the next
IRENA vintage will revise it by more than 10%? If yes, a downstream user of
the 2024 vintage could be told "treat these cells as provisional".

Design (forward chaining, no leakage):

  train  features from 2021->2022      label: big revision in 2022->2023
  test   features from 2021->2022 and
         2022->2023                   label: big revision in 2023->2024

Features per cell (iso3 x technology x year): number and mean magnitude of
prior big revisions, most recent revision magnitude, log of the reported
value, log GDP per capita and log population (country), region, technology.

Caveat documented in the output: the big-revision base rate collapses across
vintages (0.49 -> 0.23 -> 0.13 — the database converges), so a model trained
on the turbulent 2021->2023 era is evaluated on a much calmer 2023->2024
transition. Metrics therefore emphasise *ranking* (ROC-AUC, top-decile lift
over the base rate) and calibration rather than raw accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import TAB, ensure_dirs, load_authoritative_capacity, log, save_table

BIG_THRESHOLD = 0.10            # |revision rate| counted as a big revision
PAIRS = [("2021->2022", 1), ("2022->2023", 2), ("2023->2024", 3)]


def build_samples(rates: pd.DataFrame, vint: pd.DataFrame,
                  cov: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """One feature/label table per target transition (t = 2, 3)."""
    rates = rates.copy()
    rates["pair_idx"] = rates["pair"].map(dict(PAIRS))
    wide = rates.pivot_table(index=["iso3", "tech_n", "year"],
                             columns="pair_idx", values="revision_rate")
    samples = {}
    for t in (2, 3):
        hist = wide[[c for c in wide.columns if c < t]] if t > 1 else wide[[]]
        lab = wide[t] if t in wide.columns else pd.Series(
            np.nan, index=wide.index)
        feats = []
        for (iso3, tech, year), row in wide.iterrows():
            h = row[[c for c in wide.columns if c < t]].dropna()
            if len(h) == 0:
                continue
            label = row.get(t, np.nan)
            if pd.isna(label):
                continue            # cell not reported in both vintages
            base_year = str(2021 + (t - 1))  # vintage the revision starts from
            val = np.nan
            if base_year in vint.columns:
                sel = vint[(vint["iso3"] == iso3)
                           & (vint["tech_n"] == tech)
                           & (vint["year"] == year)]
                if len(sel):
                    v = sel[base_year].iloc[0]
                    val = v if pd.notna(v) else np.nan
            feats.append({
                "iso3": iso3, "tech_n": tech, "year": year,
                "hist_big_count": int((h.abs() > BIG_THRESHOLD).sum()),
                "hist_mean_abs": float(h.abs().mean()),
                "last_abs": float(h.abs().iloc[-1]),
                "n_prior_pairs": int(len(h)),
                "log_value": (np.log1p(abs(val)) if pd.notna(val)
                              else np.nan),
                "label": int(abs(label) > BIG_THRESHOLD),
            })
        df = pd.DataFrame(feats)
        df = df.merge(cov, on="iso3", how="left")
        samples[t] = df
    return samples


def prep(df: pd.DataFrame, tech_levels: list[str], region_levels: list[str],
         medians: dict | None = None):
    """Design matrix with imputation values fit on the training table only."""
    x = df.copy()
    if medians is None:
        medians = {c: float(x[c].median()) for c in
                   ["log_gdp", "log_pop", "log_value"]}
    for col in ["log_gdp", "log_pop", "log_value"]:
        x[col] = x[col].fillna(medians[col])
    tech = x["tech_n"].where(x["tech_n"].isin(tech_levels), "other")
    region = x["region"].where(x["region"].isin(region_levels), "other")
    dummies = pd.get_dummies(tech, prefix="tech", dummy_na=False)
    dummies = dummies.join(pd.get_dummies(region, prefix="reg"))
    num = x[["hist_big_count", "hist_mean_abs", "last_abs", "log_value",
             "log_gdp", "log_pop"]]
    return num.join(dummies).astype(float), x["label"].values, medians


def main() -> int:
    """Run the revision early-warning stage (2021 features versus later revisions)."""
    ensure_dirs()
    rates = pd.read_csv(TAB / "revision_rates.csv")
    vint = pd.read_csv(TAB / "revision_dataset_vintages.csv")
    vint.columns = [str(c) for c in vint.columns]   # year headers -> str
    cap = load_authoritative_capacity()
    cov = pd.read_csv(TAB / "revision_meta_science_panel.csv")
    region = (cap.groupby("iso3")["region"].first().rename("region"))
    cov = cov.merge(region, on="iso3", how="left")

    samples = build_samples(rates, vint, cov)
    for t, df in samples.items():
        log(f"transition {t}: {len(df)} cells, "
            f"big-revision rate {df['label'].mean():.3f}")

    train, test = samples[2], samples[3]
    tech_levels = (train["tech_n"].value_counts().head(12).index.tolist())
    region_levels = sorted(train["region"].dropna().unique().tolist())
    xtr, ytr, medians = prep(train, tech_levels, region_levels)
    xte, yte, _ = prep(test, tech_levels, region_levels, medians=medians)

    models = {
        "logistic": make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000,
                                                     class_weight="balanced")),
        "grad-boost": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=4,
            class_weight="balanced", random_state=0),
    }
    rows = []
    preds = {}
    for name, m in models.items():
        cv = cross_val_score(m, xtr, ytr, cv=StratifiedKFold(5, shuffle=True,
                                                             random_state=0),
                             scoring="roc_auc")
        m.fit(xtr, ytr)
        p = m.predict_proba(xte)[:, 1]
        preds[name] = p
        auc = roc_auc_score(yte, p)
        brier = brier_score_loss(yte, p)
        # top-decile hit rate: flag the 10% highest-risk cells
        k = max(int(len(yte) * 0.10), 1)
        top = np.argsort(-p)[:k]
        hit = float(yte[top].mean())
        rows.append({
            "model": name,
            "cv_auc_train": float(cv.mean()), "cv_auc_train_sd": float(cv.std()),
            "test_auc": float(auc), "test_brier": float(brier),
            "top_decile_precision": hit,
            "top_decile_lift": hit / max(yte.mean(), 1e-9),
            "base_rate_test": float(yte.mean()),
        })
    # baseline: rank by prior big-revision count only
    base_score = xte["hist_big_count"].values + xte["last_abs"].values
    k = max(int(len(yte) * 0.10), 1)
    top = np.argsort(-base_score)[:k]
    hit = float(yte[top].mean())
    rows.append({
        "model": "baseline (history only, no model)",
        "cv_auc_train": np.nan, "cv_auc_train_sd": np.nan,
        "test_auc": float(roc_auc_score(yte, base_score)),
        "test_brier": np.nan,
        "top_decile_precision": hit,
        "top_decile_lift": hit / max(yte.mean(), 1e-9),
        "base_rate_test": float(yte.mean()),
    })
    metrics = pd.DataFrame(rows)
    save_table(metrics, "revision_early_warning_metrics.csv",
               "Falsifiable early-warning predictor for >10% data revisions: "
               "trained on the 2021->2022 -> 2022->2023 transition, tested "
               "forward on 2023->2024. Base rate collapses across vintages "
               "(database converges), so ranking and decile lift — not "
               "accuracy — are the decision-relevant metrics.")
    log(metrics.round(3).to_string(index=False))

    best = max(preds, key=lambda n: roc_auc_score(yte, preds[n]))
    out = test[["iso3", "tech_n", "year", "hist_big_count", "last_abs",
                "label"]].copy()
    out["predicted_p"] = preds[best]
    out = out.sort_values("predicted_p", ascending=False)
    save_table(out, "revision_early_warning.csv",
               f"Per-cell predicted probability of a >10% revision in the "
               f"2024 vintage ({best} model, forward test on 2023->2024). "
               f"Sorted by risk; the top decile is the actionable "
               f"'treat as provisional' list.")
    log(f"top-20 flagged cells:\n" + out.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
