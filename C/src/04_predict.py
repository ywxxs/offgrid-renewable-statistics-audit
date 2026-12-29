"""04_predict.py — leakage-safe rolling-origin forecasting with simple baselines.

Every origin satisfies ``train target last year < forecast first year``.
Scalers, missing-value fills and TFT features are fitted on the training
window only.  TFT is a diagnostic model and enters the production ensemble
only if it beats the best simple baseline by at least 5% in rolling-origin
median MAPE; otherwise the negative result is written explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from common import (
    DATA_PROC,
    DATA_RAW,
    TAB,
    ensure_dirs,
    load_authoritative_capacity,
    load_country_year_master,
    log,
    save_table,
)

warnings.filterwarnings("ignore")

FREQ_YEARS = list(range(2000, 2024))
ROLLING_ORIGINS = (2013, 2015, 2017, 2019)
BACKTEST_HORIZON = 4
FORECAST_END = 2030
SEED = 42
QUANTILES = (0.1, 0.5, 0.9)
COV_COLS = ["ghi_kwh_m2_yr", "access_electricity", "log_gdp_per_capita"]
CONFORMAL_ALPHA = 0.10
COUNTRY_SIZE_THRESHOLD_MW = 10.0
SIZE_REGIMES = ("small_fleet", "large_fleet")


def country_panel() -> pd.DataFrame:
    """Country-year modelling panel from the sole authoritative capacity table."""
    cap = load_authoritative_capacity()
    master = load_country_year_master()
    panel = (cap.groupby(["iso3", "country", "region", "year"], as_index=False)
             .agg(capacity_mw=("capacity_mw", "sum")))
    panel = panel.merge(master[["iso3", "year", "population"]],
                        on=["iso3", "year"], how="left")
    panel["log_cap"] = np.log1p(panel["capacity_mw"].clip(lower=0))
    return panel.sort_values(["iso3", "year"]).reset_index(drop=True)


def forecast_naive_last(series: pd.Series, horizon: int) -> np.ndarray:
    """Naive forecast: repeat the last observation."""
    return np.repeat(float(series.iloc[-1]), horizon)


def forecast_naive_drift(series: pd.Series, horizon: int) -> np.ndarray:
    """Drift forecast: last value plus the average historical change."""
    last = float(series.iloc[-1])
    growth = series.pct_change().replace([np.inf, -np.inf], np.nan)
    g = float(np.nanmedian(growth.tail(5))) if len(series) > 5 else 0.0
    g = max(min(g, 0.6), -0.2)
    return np.array([last * (1 + g) ** h for h in range(1, horizon + 1)])


def forecast_naive(series: pd.Series, horizon: int) -> np.ndarray:
    """Backward-compatible name for the last-observation naive baseline."""
    return forecast_naive_last(series, horizon)


def forecast_arima(series: pd.Series, horizon: int) -> np.ndarray:
    """ARIMA forecast with a small order search."""
    y = series.values.astype(float)
    order = (1, 1, 1) if len(y) >= 12 else (1, 1, 0)
    try:
        fit = ARIMA(y, order=order, trend="t").fit()
        return np.asarray(fit.forecast(horizon), dtype=float)
    except Exception:
        return np.repeat(y[-1], horizon)


def forecast_damped_trend(series: pd.Series, horizon: int) -> np.ndarray:
    """Holt damped-trend baseline."""
    y = series.values.astype(float)
    try:
        fit = ExponentialSmoothing(
            y, trend="add", damped_trend=True,
            initialization_method="estimated").fit(optimized=True)
        return np.asarray(fit.forecast(horizon), dtype=float)
    except Exception:
        return np.repeat(y[-1], horizon)


class GatedResidualNetwork(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 context_dim: int = 0, dropout: float = 0.1):
        """Initialise the gated residual block."""
        super().__init__()
        self.fc1 = nn.Linear(in_dim + context_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.gate = nn.Linear(2 * out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, context=None):
        """Apply gating over the concatenated context."""
        ctx = torch.cat([x, context], dim=-1) if context is not None else x
        h = self.dropout(self.fc2(torch.relu(self.fc1(ctx))))
        x_ = self.skip(x)
        g = torch.sigmoid(self.gate(torch.cat([x_, h], dim=-1)))
        return self.norm(x_ + g * h)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_vars: int, hidden: int, in_dim: int = 1):
        """Initialise the gated residual block."""
        super().__init__()
        self.weights = nn.Linear(n_vars * in_dim, n_vars)
        self.grns = nn.ModuleList(
            [GatedResidualNetwork(in_dim, hidden, hidden) for _ in range(n_vars)])

    def forward(self, x):
        """Apply gating over the concatenated context."""
        flat = x.flatten(start_dim=1)
        sel = torch.softmax(self.weights(flat), dim=-1)
        trans = torch.stack([g(x[:, i]) for i, g in enumerate(self.grns)], dim=1)
        return (trans * sel.unsqueeze(-1)).sum(dim=1), sel


class TFT(nn.Module):
    """Compact TFT used only as a diagnostic learner."""

    def __init__(self, n_static: int, n_seq_feats: int, hidden: int = 16,
                 n_heads: int = 2, dropout: float = 0.1,
                 horizon: int = 4, n_quantiles: int = 3):
        """Initialise the gated residual block."""
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.static_select = VariableSelectionNetwork(n_static, hidden)
        self.seq_proj = nn.Linear(n_seq_feats, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout,
                                          batch_first=True)
        self.post_attn = GatedResidualNetwork(hidden, hidden, hidden,
                                              context_dim=hidden, dropout=dropout)
        self.quantile_head = nn.Linear(hidden, horizon * n_quantiles)

    def forward(self, static, seq):
        """Apply gating over the concatenated context."""
        static_emb, _ = self.static_select(static.unsqueeze(-1))
        seq_emb = self.seq_proj(seq)
        seq_emb = seq_emb * (1.0 + static_emb.unsqueeze(1))
        enc, _ = self.lstm(seq_emb)
        attended, _ = self.attn(enc, enc, enc)
        ctx = enc.mean(dim=1, keepdim=True).expand_as(attended)
        h = self.post_attn(attended, ctx)
        out = self.quantile_head(h.mean(dim=1))
        return out.view(-1, self.horizon, self.n_quantiles)


def load_covariates() -> pd.DataFrame:
    """Raw, unscaled covariates; all filling/scaling happens inside training."""
    ghi_path = DATA_RAW / "ghi_by_country.csv"
    ghi = pd.read_csv(ghi_path)[["iso3", "ghi_kwh_m2_yr"]] if ghi_path.exists() \
        else pd.DataFrame(columns=["iso3", "ghi_kwh_m2_yr"])
    master = load_country_year_master()
    cov = master[["iso3", "year", "access_electricity", "gdp_per_capita"]].copy()
    cov = cov.merge(ghi, on="iso3", how="left")
    cov["log_gdp_per_capita"] = np.log1p(cov["gdp_per_capita"].clip(lower=0))
    return cov[["iso3", "year", *COV_COLS]].sort_values(["iso3", "year"])


def _region_map(panel: pd.DataFrame) -> dict:
    """Map regions to integer categories for the static features."""
    return {r: i for i, r in enumerate(sorted(panel["region"].dropna().unique()))}


def _static_vector(sub: pd.DataFrame, origin: int, region_cats: dict,
                   year: int) -> np.ndarray:
    """Build the static feature vector for one country at an origin."""
    hist = sub[sub["year"] <= origin]
    pop_rows = hist.dropna(subset=["population"])
    pop = float(pop_rows["population"].iloc[-1]) if len(pop_rows) else 0.0
    cap = float(hist.loc[hist["year"] == year, "capacity_mw"].iloc[0]) \
        if (hist["year"] == year).any() else float(hist["capacity_mw"].iloc[-1])
    return np.array([
        region_cats.get(hist["region"].iloc[0], 0),
        np.log1p(max(pop, 0.0)),
        np.log1p(max(cap, 0.0)),
        (year - 2000) / 23.0,
    ], dtype=np.float32)


def _sequence_vector(sub: pd.DataFrame, year: int, n_lags: int,
                     covariates: pd.DataFrame | None) -> tuple[np.ndarray, list[int]]:
    """Build the lagged sequence features for one country-year."""
    years = list(range(year - n_lags + 1, year + 1))
    full = sub.set_index("year")["capacity_mw"].reindex(
        range(2000, year + 1)).ffill()
    hist = full.reindex(years)
    if hist.isna().any():
        return np.empty((0, 0), dtype=np.float32), years
    lags = np.log1p(hist.clip(lower=0).to_numpy(dtype=float))
    base = np.column_stack([lags, np.arange(n_lags) / n_lags])
    if covariates is None:
        return base.astype(np.float32), years
    idx = covariates.set_index(["iso3", "year"])
    iso = sub["iso3"].iloc[0]
    rows = []
    for y in years:
        try:
            row = idx.loc[(iso, y)]
            rows.append([float(row[c]) for c in COV_COLS])
        except KeyError:
            rows.append([np.nan] * len(COV_COLS))
    return np.hstack([base, np.asarray(rows, dtype=np.float32)]), years


def make_tft_dataset(panel: pd.DataFrame, countries: list, origin: int,
                     horizon: int, covariates: pd.DataFrame | None = None,
                     n_lags: int = 3):
    """Build training samples whose targets end at or before ``origin``."""
    train_panel = panel[panel["year"] <= origin].copy()
    region_cats = _region_map(train_panel)
    feats, statics, targets, meta = [], [], [], []
    for iso in countries:
        sub = train_panel[train_panel["iso3"] == iso].sort_values("year")
        if sub.empty:
            continue
        full = sub.set_index("year")["capacity_mw"].reindex(
            range(2000, origin + 1))
        first_year = 2000 + n_lags - 1
        for year in range(first_year, origin - horizon + 1):
            seq, _ = _sequence_vector(sub, year, n_lags, covariates)
            if seq.size == 0:
                continue
            fut = full.loc[year + 1:year + horizon].to_numpy(dtype=float)
            if len(fut) != horizon or np.isnan(fut).any():
                continue
            feats.append(seq)
            statics.append(_static_vector(sub, origin, region_cats, year))
            targets.append(np.log1p(np.clip(fut, 0, None)).astype(np.float32))
            meta.append({"iso3": iso, "sample_year": int(year),
                         "target_last_year": int(year + horizon),
                         "origin": int(origin)})
    if not feats:
        return (np.empty((0, n_lags, 2 + (len(COV_COLS) if covariates is not None else 0)),
                         dtype=np.float32),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, horizon), dtype=np.float32), meta)
    validate_temporal_contract(meta, origin, horizon)
    return (np.asarray(feats, dtype=np.float32),
            np.asarray(statics, dtype=np.float32),
            np.asarray(targets, dtype=np.float32), meta)


def validate_temporal_contract(meta: list[dict], origin: int, horizon: int) -> None:
    """Hard guard against target or feature leakage in TFT samples."""
    forecast_first = origin + 1
    for row in meta:
        if row["target_last_year"] >= forecast_first:
            raise ValueError(
                f"temporal leakage: target last year {row['target_last_year']} "
                f">= forecast first year {forecast_first}")
        if row["sample_year"] > origin:
            raise ValueError("temporal leakage: feature year after origin")
        if row["target_last_year"] > origin:
            raise ValueError("temporal leakage: training target after origin")
    if horizon < 1:
        raise ValueError("horizon must be positive")


def train_tft(panel: pd.DataFrame, countries: list, origin: int,
              horizon: int, epochs: int = 50, hidden: int = 16,
              covariates: pd.DataFrame | None = None) -> TFT:
    """Train the time-series transformer on the rolling-origin panel."""
    torch.manual_seed(SEED)
    seq, static, target, meta = make_tft_dataset(
        panel, countries, origin, horizon, covariates=covariates)
    validate_temporal_contract(meta, origin, horizon)
    if len(seq) < 50:
        raise RuntimeError("TFT dataset too small")

    seq_flat = seq.reshape(-1, seq.shape[-1])
    fill = np.nanmedian(seq_flat, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    seq_filled = np.where(np.isfinite(seq), seq, fill)
    seq_scaler = StandardScaler().fit(seq_filled.reshape(-1, seq.shape[-1]))
    static_scaler = StandardScaler().fit(static)
    seq_t = torch.tensor(seq_scaler.transform(seq_filled.reshape(-1, seq.shape[-1]))
                         .reshape(seq.shape), dtype=torch.float32)
    static_t = torch.tensor(static_scaler.transform(static), dtype=torch.float32)
    target_t = torch.tensor(target, dtype=torch.float32)

    model = TFT(n_static=static.shape[1], n_seq_feats=seq.shape[-1],
                hidden=hidden, horizon=horizon)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    q = torch.tensor(QUANTILES, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(seq_t, static_t, target_t),
        batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for s, st, y in loader:
            out = model(st, s)
            err = y.unsqueeze(-1) - out
            loss = torch.mean(torch.max(q * err, (q - 1) * err))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    model._static_scaler = static_scaler
    model._seq_scaler = seq_scaler
    model._seq_fill = fill
    model._region_cats = _region_map(panel[panel["year"] <= origin])
    model._origin = int(origin)
    model._horizon = int(horizon)
    model._covariates = covariates is not None
    return model


def predict_tft(model: TFT, panel: pd.DataFrame, iso: str, horizon: int,
                origin: int, covariates: pd.DataFrame | None = None) -> np.ndarray:
    """Forecast from information at ``origin`` only."""
    if origin != model._origin:
        raise ValueError("prediction origin differs from training origin")
    sub = panel[(panel["iso3"] == iso) & (panel["year"] <= origin)] \
        .sort_values("year")
    if sub.empty:
        raise ValueError(f"no history for {iso} at origin {origin}")
    seq, _ = _sequence_vector(sub, int(sub["year"].max()), 3, covariates)
    if seq.size == 0:
        return np.repeat(float(sub["capacity_mw"].iloc[-1]), horizon)
    seq = np.where(np.isfinite(seq), seq, model._seq_fill)
    seq = model._seq_scaler.transform(seq).astype(np.float32)
    static = _static_vector(sub, origin, model._region_cats, int(sub["year"].max()))
    static = model._static_scaler.transform(static.reshape(1, -1)).astype(np.float32)
    with torch.no_grad():
        out = model(torch.tensor(static), torch.tensor(seq).unsqueeze(0))
        med = out[0, :, 1].numpy()
    return np.expm1(med[:horizon])


def mape(y_true, y_pred):
    """Mean absolute percentage error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0.01)
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _score(truth: np.ndarray, pred: np.ndarray) -> dict:
    """Return the error metrics (MAPE, RMSE) for one forecast."""
    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    valid = np.isfinite(truth) & np.isfinite(pred)
    if valid.sum() == 0:
        return {"MAPE_pct": np.nan, "RMSE_MW": np.nan, "MAE_MW": np.nan}
    t, p = truth[valid], pred[valid]
    return {"MAPE_pct": mape(t, p),
            "RMSE_MW": float(np.sqrt(np.mean((t - p) ** 2))),
            "MAE_MW": float(np.mean(np.abs(t - p)))}


def country_size_regime(capacity_mw: float) -> str:
    """Leakage-safe size regime using capacity known at the forecast origin."""
    return "small_fleet" if float(capacity_mw) < COUNTRY_SIZE_THRESHOLD_MW \
        else "large_fleet"


def conformal_quantile(scores, alpha: float = CONFORMAL_ALPHA) -> float:
    """Finite-sample split-conformal order statistic for absolute errors."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    values = np.asarray(scores, dtype=float)
    values = np.sort(values[np.isfinite(values)])
    if values.size == 0:
        return float("nan")
    rank = int(np.ceil((values.size + 1) * (1.0 - alpha)))
    if rank > values.size:
        return float(values[-1])
    return float(values[rank - 1])


def build_ensemble_conformal_scores(results: pd.DataFrame,
                                    selection: dict) -> pd.DataFrame:
    """Absolute errors for the same median ensemble used in production."""
    selected = list(selection["headline_models"])
    base = results[results["model"].isin(selected)].copy()
    if base.empty:
        return pd.DataFrame(columns=[
            "iso3", "origin", "horizon", "size_regime", "actual_mw",
            "forecast_mw", "abs_error_mw", "n_models", "complete_model_set"])
    if "size_regime" not in base:
        base["size_regime"] = "unknown_regime"
    group_cols = ["iso3", "origin", "horizon", "size_regime"]
    scores = (base.groupby(group_cols, as_index=False)
              .agg(actual_mw=("actual_mw", "first"),
                   forecast_mw=("forecast_mw", "median"),
                   n_models=("model", "nunique")))
    scores["abs_error_mw"] = (
        scores["actual_mw"] - scores["forecast_mw"]).abs()
    scores["complete_model_set"] = scores["n_models"].eq(len(selected))
    return scores.sort_values(group_cols).reset_index(drop=True)


def build_conformal_calibration(scores: pd.DataFrame,
                                target_origins=None,
                                alpha: float = CONFORMAL_ALPHA) -> pd.DataFrame:
    """Calibrate each origin only from strictly earlier rolling origins."""
    if scores.empty:
        return pd.DataFrame(columns=[
            "target_origin", "horizon", "size_regime", "n_calibration_scores",
            "n_calibration_origins", "min_calibration_origin",
            "max_calibration_origin", "conformal_radius_mw", "target_coverage",
            "quantile_rank", "finite_sample_fallback", "temporal_contract_ok",
            "calibration_horizon", "method"])
    if target_origins is None:
        target_origins = sorted(scores["origin"].unique())
    horizons = sorted(int(value) for value in scores["horizon"].unique())
    regimes = list(SIZE_REGIMES) + ["all"]
    rows = []
    for target_origin in sorted(set(int(value) for value in target_origins)):
        for horizon in horizons:
            for regime in regimes:
                earlier = scores[(scores["origin"] < target_origin) &
                                 (scores["horizon"] == horizon)]
                if "complete_model_set" in earlier:
                    earlier = earlier[earlier["complete_model_set"]]
                if regime != "all":
                    earlier = earlier[earlier["size_regime"] == regime]
                errors = earlier["abs_error_mw"].to_numpy(dtype=float)
                errors = errors[np.isfinite(errors)]
                n_scores = int(errors.size)
                radius = conformal_quantile(errors, alpha=alpha)
                rank = int(np.ceil((n_scores + 1) * (1.0 - alpha))) \
                    if n_scores else 0
                origins = earlier["origin"].astype(int)
                rows.append({
                    "target_origin": int(target_origin),
                    "horizon": int(horizon),
                    "size_regime": regime,
                    "n_calibration_scores": n_scores,
                    "n_calibration_origins": int(origins.nunique()),
                    "min_calibration_origin": int(origins.min()) if n_scores else np.nan,
                    "max_calibration_origin": int(origins.max()) if n_scores else np.nan,
                    "conformal_radius_mw": radius,
                    "target_coverage": 1.0 - alpha,
                    "quantile_rank": rank,
                    "finite_sample_fallback": bool(n_scores and rank > n_scores),
                    "temporal_contract_ok": bool(n_scores == 0 or origins.max() < target_origin),
                    "calibration_horizon": int(horizon),
                    "method": "split_conformal_absolute_error",
                })
    return pd.DataFrame(rows)


def lookup_conformal_radius(calibration: pd.DataFrame, origin: int,
                            horizon: int, regime: str) -> tuple[float, dict, str]:
    """Look up a radius with explicit regime/horizon fallbacks."""
    if calibration.empty:
        return float("nan"), {}, "no_calibration"
    candidates = calibration[(calibration["target_origin"] == origin) &
                             calibration["conformal_radius_mw"].notna()]
    exact = candidates[(candidates["horizon"] == horizon) &
                       (candidates["size_regime"] == regime)]
    fallback = "none"
    if exact.empty:
        exact = candidates[(candidates["horizon"] == horizon) &
                           (candidates["size_regime"] == "all")]
        fallback = "regime_pooled"
    if exact.empty:
        regime_rows = candidates[candidates["size_regime"] == regime]
        if regime_rows.empty:
            regime_rows = candidates[candidates["size_regime"] == "all"]
        if regime_rows.empty:
            return float("nan"), {}, "no_calibration"
        chosen_horizon = min(regime_rows["horizon"].astype(int),
                             key=lambda value: (abs(int(value) - horizon), int(value)))
        exact = regime_rows[regime_rows["horizon"].astype(int) == chosen_horizon]
        fallback = "horizon_clamped" if horizon > int(chosen_horizon) \
            else "nearest_horizon"
    row = exact.sort_values(["horizon", "size_regime"]).iloc[0].to_dict()
    return float(row["conformal_radius_mw"]), row, fallback


def apply_conformal_interval(prediction_mw: float, radius_mw: float) -> tuple[float, float]:
    """Finite, ordered, non-negative capacity interval."""
    prediction = float(prediction_mw)
    radius = float(radius_mw)
    if not np.isfinite(prediction) or not np.isfinite(radius) or radius < 0:
        raise ValueError("prediction and conformal radius must be finite; radius non-negative")
    center = max(prediction, 0.0)
    return max(center - radius, 0.0), center + radius


def summarize_conformal_coverage(scores: pd.DataFrame,
                                 calibration: pd.DataFrame) -> pd.DataFrame:
    """Empirical walk-forward coverage by horizon and origin-defined size regime."""
    if scores.empty or calibration.empty:
        return pd.DataFrame(columns=[
            "horizon", "size_regime", "n_scores", "n_covered", "coverage",
            "target_coverage", "n_target_origins", "mean_radius_mw"])
    cal = calibration[["target_origin", "horizon", "size_regime",
                       "conformal_radius_mw", "target_coverage"]].rename(columns={
                           "target_origin": "origin"})
    merged = scores.merge(cal, on=["origin", "horizon", "size_regime"], how="inner")
    merged = merged[merged["conformal_radius_mw"].notna()].copy()
    if merged.empty:
        return pd.DataFrame(columns=[
            "horizon", "size_regime", "n_scores", "n_covered", "coverage",
            "target_coverage", "n_target_origins", "mean_radius_mw"])
    merged["covered"] = merged["abs_error_mw"] <= merged["conformal_radius_mw"] + 1e-12
    coverage = (merged.groupby(["horizon", "size_regime"], as_index=False)
                .agg(n_scores=("covered", "size"),
                     n_covered=("covered", "sum"),
                     coverage=("covered", "mean"),
                     target_coverage=("target_coverage", "first"),
                     n_target_origins=("origin", "nunique"),
                     mean_radius_mw=("conformal_radius_mw", "mean")))
    return coverage.sort_values(["horizon", "size_regime"]).reset_index(drop=True)


def _input_hash(panel: pd.DataFrame, covariates: pd.DataFrame | None,
                origin: int) -> str:
    """Hash the training inputs for the artefact sidecar."""
    train = panel[panel["year"] <= origin].sort_values(["iso3", "year"])
    h = hashlib.sha256(pd.util.hash_pandas_object(train, index=True).values.tobytes())
    if covariates is not None:
        cov = covariates[covariates["year"] <= origin].sort_values(["iso3", "year"])
        h.update(pd.util.hash_pandas_object(cov, index=True).values.tobytes())
    return h.hexdigest()


def rolling_origin_backtest(panel: pd.DataFrame,
                            origins=ROLLING_ORIGINS,
                            horizon: int = BACKTEST_HORIZON,
                            min_series: int = 8,
                            include_tft: bool = True):
    """Forward-chaining backtest over multiple origins and horizons."""
    covariates = load_covariates() if include_tft else None
    rows = []
    for origin in origins:
        countries = []
        for iso, grp in panel.groupby("iso3"):
            n_train = int((grp["year"] <= origin).sum())
            n_test = int(grp["year"].between(origin + 1, origin + horizon).sum())
            if n_train >= min_series and n_test > 0:
                countries.append(iso)
        if not countries:
            continue
        log(f"rolling origin {origin}: {len(countries)} countries, "
            f"forecast {origin + 1}-{origin + horizon}")
        input_hash = _input_hash(panel, covariates, origin)
        tft = tft_cov = None
        if include_tft:
            try:
                tft = train_tft(panel, countries, origin, horizon)
                log(f"  TFT trained at origin {origin}")
            except Exception as exc:
                log(f"  TFT failed at origin {origin}: {exc}")
            try:
                tft_cov = train_tft(panel, countries, origin, horizon,
                                    covariates=covariates)
                log(f"  TFT-covariates trained at origin {origin}")
            except Exception as exc:
                log(f"  TFT-covariates failed at origin {origin}: {exc}")

        for iso in countries:
            sub = panel[panel["iso3"] == iso].sort_values("year")
            train = sub[sub["year"] <= origin]["capacity_mw"]
            preds = {
                "naive_last": forecast_naive_last(train, horizon),
                "naive_drift": forecast_naive_drift(train, horizon),
                "arima": forecast_arima(train, horizon),
                "damped_trend": forecast_damped_trend(train, horizon),
            }
            if tft is not None:
                preds["tft"] = predict_tft(tft, panel, iso, horizon, origin)
            if tft_cov is not None:
                preds["tft_covariates"] = predict_tft(
                    tft_cov, panel, iso, horizon, origin, covariates=covariates)
            actual = (sub[sub["year"].between(origin + 1, origin + horizon)]
                      .set_index("year")["capacity_mw"]
                      .reindex(range(origin + 1, origin + horizon + 1)))
            for h in range(1, horizon + 1):
                year = origin + h
                truth = actual.loc[year]
                if pd.isna(truth):
                    continue
                for name, path in preds.items():
                    if h > len(path):
                        continue
                    rows.append({
                        "iso3": iso, "model": name, "origin": int(origin),
                        "train_last_year": int(origin),
                        "forecast_first_year": int(origin + 1),
                        "forecast_year": int(year), "horizon": int(h),
                        "actual_mw": float(truth),
                        "forecast_mw": float(path[h - 1]),
                        "capacity_at_origin_mw": float(train.iloc[-1]),
                        "size_regime": country_size_regime(float(train.iloc[-1])),
                        "input_sha256": input_hash,
                        **_score(np.array([truth]), np.array([path[h - 1]])),
                    })
    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError("rolling-origin backtest produced no scores")
    summary = (results.groupby("model")
               .agg(n_scores=("actual_mw", "size"),
                    n_countries=("iso3", "nunique"),
                    n_origins=("origin", "nunique"),
                    median_MAPE_pct=("MAPE_pct", "median"),
                    mean_MAPE_pct=("MAPE_pct", "mean"),
                    median_RMSE_MW=("RMSE_MW", "median"),
                    mean_RMSE_MW=("RMSE_MW", "mean"),
                    median_MAE_MW=("MAE_MW", "median"))
               .sort_values("median_MAPE_pct").reset_index())
    by_horizon = (results.groupby(["model", "horizon"])
                  .agg(n_scores=("actual_mw", "size"),
                       median_MAPE_pct=("MAPE_pct", "median"),
                       median_MAE_MW=("MAE_MW", "median"))
                  .reset_index())
    return results, summary, by_horizon


def select_models(summary: pd.DataFrame) -> dict:
    """Apply the pre-declared rule: the transformer enters only if it beats the best simple baseline by 5%."""
    baseline_names = ["naive_last", "naive_drift", "arima", "damped_trend"]
    baseline = summary[summary["model"].isin(baseline_names)]
    best_baseline = float(baseline["median_MAPE_pct"].min())
    selected = baseline_names
    excluded = []
    tft_rows = summary[summary["model"].isin(["tft", "tft_covariates"])]
    tft_selected = []
    for _, row in tft_rows.iterrows():
        if row["median_MAPE_pct"] <= 0.95 * best_baseline and row["n_origins"] >= 3:
            selected.append(row["model"])
            tft_selected.append(row["model"])
        else:
            excluded.append({"model": row["model"],
                             "median_MAPE_pct": float(row["median_MAPE_pct"]),
                             "reason": "did_not_beat_best_simple_baseline_by_5pct"})
    return {
        "protocol": "rolling_origin",
        "origins": list(ROLLING_ORIGINS),
        "horizon": BACKTEST_HORIZON,
        "best_baseline_median_MAPE_pct": best_baseline,
        "headline_models": selected,
        "tft_selected": tft_selected,
        "excluded_models": excluded,
        "tft_status": "selected" if tft_selected else "negative_result_excluded",
    }


def run_backtest(panel: pd.DataFrame, min_series: int = 8):
    """Compatibility wrapper returning the rolling-origin tables."""
    results, summary, by_horizon = rolling_origin_backtest(
        panel, min_series=min_series)
    regime_rows = []
    if results["model"].isin(["tft", "tft_covariates"]).any():
        for regime in SIZE_REGIMES:
            for model in ["tft", "tft_covariates"]:
                sub = results[(results["model"] == model) &
                              (results["size_regime"] == regime)]
                if len(sub):
                    regime_rows.append({
                        "data_regime": regime, "model": model,
                        "n_countries": sub["iso3"].nunique(),
                        "median_MAPE_pct": float(sub["MAPE_pct"].median()),
                        "mean_MAPE_pct": float(sub["MAPE_pct"].mean()),
                    })
    diag = pd.DataFrame([{
        "status": "no_causal_interpretation",
        "note": "Residual diagnostics are descriptive; covariates are not policy treatments.",
    }])
    return results, summary, pd.DataFrame(regime_rows), diag


def run_forecast(panel: pd.DataFrame, results: pd.DataFrame,
                 selection: dict, origin: int = 2023,
                 end_year: int = FORECAST_END,
                 calibration: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fit selected models and apply leakage-safe split-conformal radii."""
    horizon = end_year - origin
    countries = []
    for iso, grp in panel.groupby("iso3"):
        history = grp.loc[grp["year"] <= origin, "capacity_mw"]
        if len(history) and history.iloc[-1] > 0:
            countries.append(iso)
    covariates = load_covariates()
    tft = tft_cov = None
    if "tft" in selection["headline_models"]:
        tft = train_tft(panel, countries, origin, horizon)
    if "tft_covariates" in selection["headline_models"]:
        tft_cov = train_tft(panel, countries, origin, horizon, covariates=covariates)
    if calibration is None:
        scores = build_ensemble_conformal_scores(results, selection)
        calibration = build_conformal_calibration(
            scores, target_origins=[*ROLLING_ORIGINS, origin])

    rows = []
    for iso in countries:
        sub = panel[(panel["iso3"] == iso) & (panel["year"] <= origin)] \
            .sort_values("year")
        series = sub["capacity_mw"]
        preds = {
            "naive_last": forecast_naive_last(series, horizon),
            "naive_drift": forecast_naive_drift(series, horizon),
            "arima": forecast_arima(series, horizon),
            "damped_trend": forecast_damped_trend(series, horizon),
        }
        if tft is not None:
            preds["tft"] = predict_tft(tft, panel, iso, horizon, origin)
        if tft_cov is not None:
            preds["tft_covariates"] = predict_tft(
                tft_cov, panel, iso, horizon, origin, covariates=covariates)
        paths = np.stack([preds[m] for m in selection["headline_models"]])
        median = np.median(paths, axis=0)
        median = np.where(np.isfinite(median), median, float(series.iloc[-1]))
        regime = country_size_regime(float(series.iloc[-1]))
        row = {
            "iso3": iso,
            "country": sub["country"].iloc[-1],
            "region": sub["region"].iloc[-1],
            "capacity_2023_mw": float(series.iloc[-1]),
            "origin": int(origin),
            "forecast_first_year": int(origin + 1),
            "model_set": "|".join(selection["headline_models"]),
            "conformal_regime": regime,
            "conformal_alpha": CONFORMAL_ALPHA,
            "conformal_method": "split_conformal_absolute_error",
        }
        final_meta = None
        for h in range(1, horizon + 1):
            radius, cal_row, fallback = lookup_conformal_radius(
                calibration, origin, h, regime)
            if not np.isfinite(radius):
                raise RuntimeError(
                    f"no leakage-safe conformal radius for {iso}, horizon {h}, {regime}")
            low, high = apply_conformal_interval(float(median[h - 1]), radius)
            year = origin + h
            row[f"fc_{year}"] = float(median[h - 1])
            row[f"conformal_low_{year}"] = low
            row[f"conformal_high_{year}"] = high
            row[f"conformal_radius_{year}_mw"] = radius
            row[f"conformal_calibration_horizon_{year}"] = int(
                cal_row.get("calibration_horizon", cal_row.get("horizon", h)))
            row[f"conformal_calibration_n_{year}"] = int(
                cal_row.get("n_calibration_scores", 0))
            row[f"conformal_fallback_{year}"] = fallback
            final_meta = (low, high, radius, cal_row, fallback)
        low, high, radius, cal_row, fallback = final_meta
        row.update({
            "ci_low_2030": low,
            "ci_high_2030": high,
            "ci_low": low,
            "ci_high": high,
            "conformal_low_2030": low,
            "conformal_high_2030": high,
            "conformal_radius_2030_mw": radius,
            "conformal_calibration_n_2030": int(cal_row.get("n_calibration_scores", 0)),
            "conformal_calibration_horizon_2030": int(
                cal_row.get("calibration_horizon", cal_row.get("horizon", horizon))),
            "conformal_fallback_2030": fallback,
            "ci_radius_pct_of_capacity": float(radius / max(median[-1], 0.001) * 100),
            "growth_multiple_2023_to_2030": float(median[-1] / max(series.iloc[-1], 0.001)),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    """Run the forecasting stage (rolling origins, conformal calibration, model selection)."""
    ensure_dirs()
    panel = country_panel()
    log(f"authoritative modelling panel: {len(panel)} rows, {panel['iso3'].nunique()} countries")
    results, summary, by_horizon = rolling_origin_backtest(panel)
    save_table(results, "backtest_by_country_model.csv",
               "Rolling-origin scores. Every row satisfies train_last_year < "
               "forecast_first_year; input_sha256 identifies the origin-specific training window.")
    save_table(summary, "model_accuracy_summary.csv",
               "Rolling-origin model comparison. Simple baselines are the headline; "
               "TFT is diagnostic unless it beats the best baseline by 5%.")
    save_table(by_horizon, "model_accuracy_by_horizon.csv",
               "Rolling-origin accuracy by forecast horizon.")
    selection = select_models(summary)
    (TAB / "forecast_model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8")
    if selection["tft_status"] != "selected":
        (TAB / "tft_negative_result.json").write_text(json.dumps({
            "status": "negative_result",
            "message": "TFT did not beat the best simple baseline by 5% and is excluded "
                       "from the production ensemble and headline forecast.",
            "selection": selection,
        }, indent=2), encoding="utf-8")
    log("model selection: " + json.dumps(selection, ensure_ascii=False))

    conformal_scores = build_ensemble_conformal_scores(results, selection)
    calibration = build_conformal_calibration(
        conformal_scores, target_origins=[*ROLLING_ORIGINS, 2023])
    calibration.to_csv(TAB / "conformal_calibration.csv", index=False)
    coverage = summarize_conformal_coverage(conformal_scores, calibration)
    coverage.to_csv(TAB / "conformal_coverage.csv", index=False)
    log(f"conformal coverage rows: {len(coverage)}; "
        f"median empirical coverage={coverage['coverage'].median():.3f}" if len(coverage)
        else "conformal coverage: no walk-forward scores")

    fc = run_forecast(panel, results, selection, calibration=calibration)
    save_table(fc, "forecast_to_2030.csv",
               "Production forecast from the authoritative panel using the selected "
               "rolling-origin model set; intervals use leakage-safe split-conformal "
               "absolute-error radii by horizon and origin-defined country-size regime.")
    log(f"forecast: {len(fc)} countries; global 2030={fc['fc_2030'].sum():.1f} MW; "
        f"median growth={fc['growth_multiple_2023_to_2030'].median():.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
