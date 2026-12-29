#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""17_fusion_lineage.py — audit the effect of provenance-aware fusion.

The corrected estimate comes from 04_reconcile.py, where IRENA detail,
IRENA published and UN SDG 7.b.1 are collapsed into one effective source.
The naive three-independent-source calculation is retained only as an
invalid comparator that shows how pseudo-replication narrows intervals.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal_style  # noqa: E402,F401
import common as CC

T, P, F = CC.TABLES, CC.PROCESSED, CC.FIGURES
warnings.filterwarnings("ignore")


def cluster_and_fuse() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster the total-renewable sources by provenance and fuse with one effective observation."""
    w = pd.read_csv(T / "multi_source_wide.csv")
    corrected = pd.read_csv(T / "reconciliation_fusion.csv")
    source_cols = ["s1_irena_detail_wc", "s2_irena_published_wc", "s3_un_official_wc"]
    d = w.dropna(subset=source_cols).copy()
    d = d[(d[source_cols] > 0).all(axis=1)]
    logs = np.log(d[source_cols].to_numpy(dtype=float))
    cluster_mean = logs.mean(axis=1)
    cluster_sigma = (
        np.median(np.abs(logs - np.median(logs, axis=1)[:, None]), axis=1) * 1.4826)

    # Invalid comparator: treat the three same-progeny series as independent.
    # It is deliberately labelled naive and never used downstream.
    global_sigma = float(corrected["sigma_log_capacity"].median())
    var_old = global_sigma ** 2 / 3.0
    log_old = logs.mean(axis=1)

    out = d[["iso3", "irena_name", "region", "year"]].copy()
    out["fused_old_wc"] = np.exp(log_old)
    out["ci_old_low"] = np.exp(log_old - 1.96 * np.sqrt(var_old))
    out["ci_old_high"] = np.exp(log_old + 1.96 * np.sqrt(var_old))
    out = out.merge(
        corrected[["iso3", "year", "fused_wc", "fused_ci_low", "fused_ci_high",
                   "sigma_log_capacity", "n_effective_sources", "fusion_mode"]],
        on=["iso3", "year"], how="left")
    out = out.rename(columns={
        "fused_wc": "fused_lineage_wc",
        "fused_ci_low": "ci_lineage_low",
        "fused_ci_high": "ci_lineage_high",
    })
    out["cluster_sigma"] = cluster_sigma
    out["ci_width_old_pct"] = (out["ci_old_high"] - out["ci_old_low"]) / out["fused_old_wc"]
    out["ci_width_lineage_pct"] = (
        (out["ci_lineage_high"] - out["ci_lineage_low"]) / out["fused_lineage_wc"])
    out.to_csv(T / "fusion_lineage.csv", index=False)

    comp = pd.DataFrame([
        {"scheme": "naive pseudo-independent three-source (invalid comparator)",
         "median_ci_width": float(out["ci_width_old_pct"].median()),
         "mean_ci_width": float(out["ci_width_old_pct"].mean()),
         "n": len(out),
         "interpretation": "same-progeny sources incorrectly counted as independent"},
        {"scheme": "provenance-aware one-effective-source",
         "median_ci_width": float(out["ci_width_lineage_pct"].median()),
         "mean_ci_width": float(out["ci_width_lineage_pct"].mean()),
         "n": len(out),
         "interpretation": "corrected estimate from 04_reconcile; no variance division by 3"},
    ])
    comp.to_csv(T / "fusion_lineage_comparison.csv", index=False)
    print(f"  provenance fusion audit: {len(out)} country-years")
    print(comp[["scheme", "median_ci_width"]].to_string(index=False))
    return comp, out


def make_figure(out: pd.DataFrame) -> None:
    """Render the provenance-aware fusion figure (25.4% versus 14.6% interval widths)."""
    import matplotlib.pyplot as plt

    old_w = pd.to_numeric(out["ci_width_old_pct"], errors="coerce")
    new_w = pd.to_numeric(out["ci_width_lineage_pct"], errors="coerce")
    new_w = new_w[np.isfinite(new_w)].clip(upper=2.0)
    old_const = float(old_w.median())
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.hist(new_w * 100, bins=45, alpha=0.75, color="#2D7FF9",
            label="Provenance-aware CI width")
    ax.axvline(old_const * 100, color="#EF4444", ls="--", lw=2,
               label=f"Naive pseudo-independent width {old_const:.1%}")
    ax.set_xlabel("95% CI relative width (%)")
    ax.set_ylabel("Country-years")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Lineage audit: removing pseudo-replication widens uncertainty", fontsize=11)
    fig.savefig(F / "fig25_fusion_lineage.png", bbox_inches="tight")
    fig.savefig(F / "fig25_fusion_lineage.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Run the provenance-aware fusion stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 17_fusion_lineage — provenance fusion audit")
    print("=" * 78)
    comp, out = cluster_and_fuse()
    make_figure(out)
    CC.write_sidecar(
        "fusion_lineage.csv",
        ["corrected estimates read the provenance-merged results of 04_reconcile",
         "naive three-source independent fusion is a null control only and never enters downstream",
         "the CI width difference quantifies the precision overstatement caused by pseudo-replication"],
        "provenance fusion sensitivity audit",
        ["multi_source_wide.csv", "reconciliation_fusion.csv"],
        ["fusion_lineage.csv", "fusion_lineage_comparison.csv", "fig25_fusion_lineage"],
        extra={"rows": len(out)})
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
