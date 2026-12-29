"""Unit tests for convergence/Theil module (src/29_convergence_theil.py)."""

import importlib
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

ct = importlib.import_module("29_convergence_theil")


def test_theil_index_zero_for_equal_shares():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    assert ct.theil_index(y) == pytest.approx(0.0, abs=1e-9)


def test_theil_index_positive_for_skewed():
    y = np.array([1.0, 1.0, 1.0, 97.0])
    assert ct.theil_index(y) > 0.5


def test_theil_decomposition_adds_up():
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.lognormal(0, 1, 50), rng.lognormal(2, 1, 50)])
    g = np.array(["A"] * 50 + ["B"] * 50)
    total, within, between = ct.theil_decompose(y, g)
    assert total == pytest.approx(within + between, abs=1e-6)


def test_summary_reports_convergence_without_forcing_story():
    s = ct.json.load(open(ct.TAB / "convergence_summary.json", encoding="utf-8"))
    for spec in s["beta_2010_2023"]:
        assert np.isfinite(spec["beta"])
        assert 0 <= spec["p_value"] <= 1
    assert np.isfinite(s["sigma"]["2023"])
    assert 0 <= s["theil"]["2023"]["between_share_pct"] <= 100
