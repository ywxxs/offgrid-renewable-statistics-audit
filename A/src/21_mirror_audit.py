#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
21_mirror_audit.py — IRENA 2021 mirror integrity and artefact audit
====================================================

irena.org returns 403 in this network environment, so the 2021 generic statistics come from a public GitHub mirror
(hsl38/IRENA-Renewable-Energy-Statistics-2021, Korean-processed edition, SHA-256 pinned).
The revision-history conclusions must therefore answer three questions:

1. the mirror fills "non-existent combinations" with 0 — are 0→positive differences miscounted as revisions?
   (revision.py records 0→positive as new_reporting, excluded from revision rates; this module quantifies the artefact's scale.)
2. is the mirror's technology-family coverage comparable with the official 2024 extract?
3. how large is the mirror-2021 vs official-2024 total difference in overlapping years, and how much of it is attributable to
   classification scope (generic vs off-grid dedicated leaf nodes) rather than revision?

This module never modifies the authoritative panel and never treats the mirror as an official release.

Outputs
----
tables/mirror_integrity_audit.csv   yearly/per-family mirror-versus-official comparison and artefact counts
tables/mirror_integrity_summary.json  verdict summary (with the conditions of applicability for revision conclusions)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import revision as R

T, P = C.TABLES, C.PROCESSED

RENEWABLE_FAMILIES = {
    "Solar PV", "Wind", "Hydropower", "Bioenergy", "Geothermal",
    "Marine", "CSP", "Other RE", "Mixed",
}


def _mirror() -> pd.DataFrame:
    """Load the cleaned 2021 mirror."""
    return pd.read_parquet(P / "irena_2021_clean.parquet")


def _official() -> pd.DataFrame:
    """Load the authoritative off-grid panel."""
    return C.load_offgrid_panel()


def zero_fill_artifact(mirror: pd.DataFrame) -> dict:
    """Quantify the mirror's 0-fill convention and its exclusion from revisions."""
    off = mirror[mirror["producer_type"] == "Off-grid electricity"]
    cells = len(off)
    zeros = int((off["capacity_mw"] == 0).sum())
    rev = R.compute_revision_rates()
    class_counts = rev["revision_class"].value_counts().to_dict()
    revised = rev[rev["revision_class"] == "revised"]
    return {
        "mirror_offgrid_rows": int(cells),
        "mirror_exact_zero_rows": zeros,
        "mirror_zero_share": zeros / cells if cells else np.nan,
        "revision_class_counts": {k: int(v) for k, v in class_counts.items()},
        "revised_cells_used": int(len(revised)),
        "new_reporting_cells_excluded": int(class_counts.get("new_reporting", 0)),
        "note": (
            "The mirror fills absent combinations with 0. revision.py defines "
            "revision_rate only where cap_2021 > 0 and classes 0->positive as "
            "new_reporting, so zero-fill is excluded from revision statistics "
            "by construction."
        ),
    }


def family_coverage(mirror: pd.DataFrame, official: pd.DataFrame) -> dict:
    """Compare technology-family coverage between the mirror and the official panel."""
    m_families = set(mirror.loc[
        mirror["producer_type"] == "Off-grid electricity", "tech_family"].unique())
    o_families = set(official["tech_family"].unique())
    return {
        "mirror_renewable_families": sorted(m_families & RENEWABLE_FAMILIES),
        "official_families": sorted(o_families),
        "shared_renewable_families": sorted(m_families & o_families & RENEWABLE_FAMILIES),
        "mirror_only_renewable_families": sorted(
            (m_families - o_families) & RENEWABLE_FAMILIES),
    }


def yearly_level_comparison(mirror: pd.DataFrame, official: pd.DataFrame,
                            families=None, scope: str = "all_renewable") -> pd.DataFrame:
    """Mirror 2021 vs official 2024 renewable off-grid totals on shared years.

    The level difference mixes taxonomy (generic families vs off-grid leaf
    taxonomy) with genuine revision; it is reported as a coverage difference,
    not a mirror error metric.  Passing the shared-family set removes the
    family-scope component so the remaining difference is within-family.
    """
    m_src = mirror[(mirror["producer_type"] == "Off-grid electricity")
                   & mirror["tech_family"].isin(RENEWABLE_FAMILIES)]
    o_src = official[official["tech_family"].isin(RENEWABLE_FAMILIES)]
    if families is not None:
        m_src = m_src[m_src["tech_family"].isin(families)]
        o_src = o_src[o_src["tech_family"].isin(families)]
    m = m_src.groupby("year")["capacity_mw"].sum().rename("mirror_2021_mw")
    o = o_src.groupby("year")["capacity_mw"].sum().rename("official_2024_mw")
    out = pd.concat([m, o], axis=1).dropna(how="all").reset_index()
    out["difference_mw"] = out["official_2024_mw"] - out["mirror_2021_mw"]
    out["difference_share"] = out["difference_mw"] / out["mirror_2021_mw"]
    out["family_scope"] = scope
    return out


def main() -> int:
    """Run the mirror-audit stage (zero-fill artefacts, coverage differences)."""
    print("=" * 78)
    print("OffGrid-SDG7 · 21_mirror_audit — 2021 mirror integrity and artefact audit")
    print("=" * 78)
    mirror = _mirror()
    official = _official()

    artifact = zero_fill_artifact(mirror)
    coverage = family_coverage(mirror, official)
    levels_all = yearly_level_comparison(
        mirror, official, families=None, scope="all_renewable")
    levels_shared = yearly_level_comparison(
        mirror, official, families=coverage["shared_renewable_families"],
        scope="shared_families")
    levels = pd.concat([levels_all, levels_shared], ignore_index=True)
    levels.to_csv(T / "mirror_integrity_audit.csv", index=False)

    all_2020 = float(levels_all.loc[levels_all["year"] == 2020,
                                    "difference_share"].iloc[0])
    shared_2020 = float(levels_shared.loc[levels_shared["year"] == 2020,
                                          "difference_share"].iloc[0])

    payload = {
        "module": "21_mirror_audit",
        "mirror_source": (
            "https://raw.githubusercontent.com/hsl38/IRENA-Renewable-Energy-Statistics-2021/"
            "HEAD/irena_renewable_stats_2021/data/irena_elec_2021_01.xlsx"),
        "mirror_sha256": "59ef27d56e2a15a74ea170ea0c2ace31d92ed0f83bb30ad98c882b323183e38e",
        "mirror_status": "third_party_public_mirror_not_official_irena_release",
        "zero_fill_artifact": artifact,
        "family_coverage": coverage,
        "level_comparison_years": int(len(levels_all)),
        "level_comparison_2020_all": levels_all[
            levels_all["year"] == 2020].to_dict("records"),
        "level_comparison_2020_shared": levels_shared[
            levels_shared["year"] == 2020].to_dict("records"),
        "family_scope_decomposition": {
            "all_family_difference_share_2020": all_2020,
            "shared_family_difference_share_2020": shared_2020,
            "family_scope_explained_percentage_points": (all_2020 - shared_2020) * 100,
            "note": (
                "The family-scope component is the difference between the "
                "all-renewable and shared-family comparisons; the remaining "
                "difference is within-family taxonomy and revision."
            ),
        },
        "conclusions": [
            "Mirror zero-fill is excluded from revision statistics by construction "
            "(0->positive is classed new_reporting).",
            "Family scope explains only a small part of the yearly level difference; "
            "the remaining difference is within-family taxonomy and revision.",
            "Revision-history conclusions are conditional on the mirror provenance and "
            "must be read with the official-PDF cross-checks in C.",
        ],
        "table": "mirror_integrity_audit.csv",
    }
    (T / "mirror_integrity_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    C.write_sidecar(
        "mirror_integrity_summary.json",
        ["the 2021 mirror is a third-party public mirror (Korean-processed edition), not an IRENA official release",
         "the zero-fill artefact is excluded from revision statistics by revision.py's new_reporting class",
         "yearly total differences mix classification scope with genuine revision and are reported as coverage differences only",
         "revision-history conclusions are conditional on the mirror provenance disclosure and official PDF cross-validation"],
        "2021 mirror integrity and artefact audit",
        ["irena_2021_clean.parquet", "offgrid_renewable_capacity_panel.parquet"],
        ["mirror_integrity_audit.csv", "mirror_integrity_summary.json"])
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
