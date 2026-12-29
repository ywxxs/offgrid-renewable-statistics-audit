#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_all.py — end-to-end reproduction script (equivalent to make all; used when make is unavailable on Windows)."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("01_download", "src/01_download.py"),
    ("02_clean", "src/02_clean.py"),
    ("03_validate", "src/03_validate.py"),
    ("04_reconcile", "src/04_reconcile.py"),
    ("05_dqi_uncertainty", "src/05_dqi_uncertainty.py"),
    ("06_capacity_value", "src/06_capacity_value.py"),
    ("07_revision_meta", "src/07_revision_meta.py"),
    ("21_mirror_audit", "src/21_mirror_audit.py"),
    ("25_pxweb_official", "src/25_pxweb_official.py"),
    ("26_source_notes", "src/26_source_notes.py"),
    ("22_public_flows", "src/22_public_flows.py"),
    ("23_beneficiary_uncertainty", "src/23_beneficiary_uncertainty.py"),
    ("24_spi_covariate", "src/24_spi_covariate.py"),
    ("08_sdg7_ladder", "src/08_sdg7_ladder.py"),
    ("09_rupture_penumbra", "src/09_rupture_penumbra.py"),
    ("10_inequality", "src/10_inequality.py"),
    ("13_b_integration", "src/13_b_integration.py"),
    ("14_multivintage", "src/14_multivintage.py"),
    ("16_revision_forecast", "src/16_revision_forecast.py"),
    ("20_tune_models", "src/20_tune_models.py"),
    ("17_fusion_lineage", "src/17_fusion_lineage.py"),
    ("18_global_timeseries", "src/18_global_timeseries.py"),
    ("15_lineage_claims", "src/15_lineage_claims.py"),
    ("11_visualize", "src/11_visualize.py"),
    ("19_figure_refit", "src/19_figure_refit.py"),
    ("12_rag_demo", "src/12_rag_demo.py"),
    ("tests", None),
]
STEPS = STAGES

def main() -> int:
    t0 = time.time()
    print("#" * 78)
    print("# OffGrid-SDG7 · end-to-end reproduction (run_all)" + time.strftime("%Y-%m-%d %H:%M"))
    print("#" * 78)
    for name, script in STAGES:
        t = time.time()
        if script is None:
            r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                               cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        else:
            r = subprocess.run([sys.executable, script], cwd=ROOT,
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        ok = r.returncode == 0
        tail = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-4:]
        print(f"\n[{name}] {'OK' if ok else 'FAIL'} ({time.time()-t:.0f}s)")
        for ln in tail:
            print("   ", ln[:110])
        if not ok:
            print("STDERR:", r.stderr[-400:])
            print(f"### pipeline failed at {name}")
            return 1
    print(f"\n### end-to-end reproduction succeeded (total {time.time()-t0:.0f}s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
