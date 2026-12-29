"""Unit tests for Bass diffusion (30) and synthetic control (31)."""

import importlib
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

bd = importlib.import_module("30_bass_diffusion")
scm = importlib.import_module("31_scm_policy")


def test_bass_cum_shape():
    t = np.arange(0, 30, dtype=float)
    f = bd.bass_cum(t, m=100.0, p=0.03, q=0.3)
    assert f[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(f) >= -1e-9)          # monotone adoption
    assert f[-1] <= 100.0                        # bounded by market potential


def test_bass_fit_recovers_synthetic():
    t = np.arange(0, 24, dtype=float)
    truth = bd.bass_cum(t, m=500.0, p=0.02, q=0.35)
    res = bd.fit_bass(truth, t.astype(int) + 2000)
    assert res["r2"] > 0.999
    assert res["m_mw"] == pytest.approx(500.0, rel=0.15)
    assert res["q"] == pytest.approx(0.35, rel=0.4)


def test_scm_weights_simplex():
    rng = np.random.default_rng(3)
    donor = rng.uniform(1, 50, (10, 20))
    treated = donor @ rng.uniform(0, 1, 20) + 1.0
    w = scm.scm_weights(donor, treated)
    assert np.all(w >= -1e-9)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-3)  # SLSQP tolerance


def test_scm_constant_stock_does_not_inflate():
    rows = []
    for country in [f"C{i:02d}" for i in range(12)]:
        for year in range(2000, 2016):
            rows.append({"country": country, "year": year, "capacity_mw": 10.0})
    panel = pd.DataFrame(rows)
    out, _, _, _ = scm.run_scm(panel, "C00", 2010)
    assert out["treated_mw"].eq(10.0).all()
    assert out["synthetic_mw"].eq(10.0).all()
    assert out["gap_mw"].abs().max() < 1e-6


def test_summary_invariants():
    s_b = bd.json.load(open(bd.TAB / "bass_summary.json", encoding="utf-8"))
    assert 0 <= s_b["r2_median"] <= 1
    assert 0 < s_b["q_median"] < 1
    s_s = scm.json.load(open(scm.TAB / "scm_summary.json", encoding="utf-8"))
    assert 0 <= s_s["effect"]["placebo_p_value"] <= 1
    assert np.isfinite(s_s["effect"]["att_mw"])
