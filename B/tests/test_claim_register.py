"""Regression tests: the claim-adjudication scripts run and produce
verdicts with the expected structure.

These tests are skipped unless the pipeline outputs exist (they are products
of stages 01-03), so a fresh clone can run the unit suite before its first
``run_all.py``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _pipeline_ready() -> bool:
    return (ROOT / "data" / "processed" / "generation_long.parquet").exists()


pytestmark = pytest.mark.skipif(
    not _pipeline_ready(), reason="pipeline outputs not built yet")


def _run(script: str) -> dict:
    r = subprocess.run([sys.executable, f"src/{script}"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"{script} failed:\n{r.stderr[-1500:]}")
    return r


def test_claim_c2_verdict_structure():
    _run("claim_c2_falsification.py")
    verdict_path = ROOT / "tables" / "claim_c2_verdict.json"
    assert verdict_path.exists()
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    assert verdict["claim"].startswith(
        "The long-history plain regional aggregate series")
    for key in ("A_missingness", "B_magnitude", "C_era", "D_timing",
                "E_sign", "F_series"):
        assert key in verdict["tests"]
        assert verdict["tests"][key]["result"] in ("SURVIVES", "REFUTED",
                                                   "EXPLAINS_PART")
    # the claim must survive every artefact-explanation test
    for key in ("A_missingness", "B_magnitude"):
        assert verdict["tests"][key]["result"] in ("REFUTED", "EXPLAINS_PART"), (
            f"{key} should refute the artefact explanation, not the claim")
    assert verdict["overall"] == "SURVIVES"
    assert (ROOT / "tables" / "claim_c2_violations.csv").exists()
    assert (ROOT / "tables" / "claim_c2_test_results.csv").exists()


def test_claim_c6_verdict_structure():
    _run("claim_c6_sensitivity.py")
    verdict_path = ROOT / "tables" / "claim_c6_verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    assert verdict["verdict"] == "ROBUST"
    # robust-quantile agreement between engineering and empirical envelopes
    jac = verdict["design2_robust_quantiles"]["mean_jaccard_eng_vs_robust"]
    assert jac >= 0.5
    # the hard physical ceiling sub-set is non-empty
    assert verdict["design4_hard_physical_ceiling"]["n_above_cf_0.95"] > 0
    assert (ROOT / "tables" / "claim_c6_envelope_sensitivity.csv").exists()
