"""23_scope_rebase.py — audit the scope correction; never rescale model outputs.

All models are rerun on the authoritative panel by ``02_clean`` consumers.
This module only compares the authoritative panels with the archived legacy
panels and records the already-rerun sprint pathway for audit.
"""

from __future__ import annotations

import json

import pandas as pd

from common import (
    AUTHORITATIVE_BENEFICIARIES,
    AUTHORITATIVE_CAPACITY,
    DATA_PROC,
    DATA_RAW,
    AUDIT_BASELINE_BENEFICIARIES,
    AUDIT_BASELINE_CAPACITY,
    TAB,
    load_authoritative_beneficiaries,
    load_authoritative_capacity,
    load_country_year_master,
)

TAB.mkdir(exist_ok=True)
RAW = DATA_RAW / "irena_offgrid_extract_2024.xlsx"


def build_corrected_beneficiaries() -> pd.DataFrame:
    """Compatibility wrapper returning the authoritative ELECACC panel."""
    return load_authoritative_beneficiaries()


def main() -> None:
    """Run the scope-rebase stage (audit baselines versus authoritative panel)."""
    cap = load_authoritative_capacity()
    ben = load_authoritative_beneficiaries()
    old_cap = pd.read_parquet(AUDIT_BASELINE_CAPACITY)
    old_ben = pd.read_parquet(AUDIT_BASELINE_BENEFICIARIES)

    cap_old = float(old_cap[old_cap["year"] == 2023]["capacity_mw"].sum())
    cap_new = float(cap[cap["year"] == 2023]["capacity_mw"].sum())
    ben_old = float(old_ben[old_ben["year"] == 2023]["beneficiaries_thousand"].sum())
    ben_new = float(ben[ben["year"] == 2023]["beneficiaries_thousand"].sum())

    raw = pd.read_excel(RAW, sheet_name="data")
    acc23 = raw[(raw["DataType"].isin(["ELECACC", "THEACC", "BIOACC"]))
                & (raw["Year"] == 2023)]
    split23 = acc23.groupby("DataType")["Value"].sum() / 1000.0

    master = load_country_year_master()
    pop23 = master[master["year"] == 2023].set_index("iso3")["population"]
    new_j = (cap[cap["year"] == 2023].groupby("iso3")["capacity_mw"].sum()
             .to_frame("mw").join(pop23, how="inner"))
    old_j = (old_cap[old_cap["year"] == 2023].groupby("iso3")["capacity_mw"].sum()
             .to_frame("mw").join(pop23, how="inner"))
    pc_new = float(new_j["mw"].sum() * 1e6 / new_j["population"].sum())
    pc_old = float(old_j["mw"].sum() * 1e6 / old_j["population"].sum())

    sprint_path = TAB / "sdg7_sprint_global_pathway.csv"
    sprint = pd.read_csv(sprint_path) if sprint_path.exists() else pd.DataFrame()
    if not sprint.empty:
        audit_path = sprint.copy()
        audit_path["panel_scope"] = "authoritative_offgrid_renewable_electricity"
        audit_path["legacy_ratio_audit_only"] = cap_new / cap_old
        audit_path["model_rescaled"] = False
        audit_path.to_csv(TAB / "scope_audit_pathway.csv", index=False)
        central = sprint[sprint["scenario"] == "central"]
        central_2030 = float(central["fc_2030"].iloc[0]) if len(central) else None
    else:
        central_2030 = None

    summary = {
        "module": "23_scope_rebase",
        "mode": "audit_only_no_model_rescaling",
        "capacity_2023": {
            "legacy_buggy_mw": round(cap_old, 1),
            "authoritative_mw": round(cap_new, 1),
            "ratio_authoritative_over_legacy": round(cap_new / cap_old, 4),
        },
        "beneficiaries_2023_million": {
            "legacy_buggy_total": round(ben_old / 1000.0, 1),
            "authoritative_electricity_only": round(ben_new / 1000.0, 1),
            "raw_split_by_type": {k: round(float(v), 1) for k, v in split23.items()},
        },
        "downstream_audit": {
            "sprint_2030_central_authoritative_gw": round(central_2030 / 1000, 3)
            if central_2030 is not None else None,
            "percapita_offgrid_w_per_person_legacy": round(pc_old, 2),
            "percapita_offgrid_w_per_person_authoritative": round(pc_new, 2),
            "storage_demand": "read tables/storage_demand_by_tech_region.csv; rerun on authority",
        },
        "note": ("No forecast, storage or causal output is multiplied by a scope ratio. "
                 "The ratio is retained only as an audit comparison with the legacy panel."),
    }
    (TAB / "scope_rebase_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
