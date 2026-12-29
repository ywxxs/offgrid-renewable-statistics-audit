#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
25_pxweb_official.py — IRENA PXWeb official API (2026 H2): scope drift and the three-vintage revision chain
==========================================================================

Background
----
The off-grid capacity authoritative panel of this project comes from the dedicated extract of IRENA's
*Off-grid Renewable Energy Statistics 2024* (SHA-256 pinned). In December 2026 the main irena.org site
still returned 403, but the official PXWeb API (pxweb.irena.org) is open; its
``Country_ELECSTAT_2026_H2_PX.px`` table provides official capacity series for 2000–2025,
224 countries/areas, split by On-grid/Off-grid.

This table is three things at once:

1. **Official-channel comparison** — the 2023 off-grid total renewable capacity is 14,744.9 MW, while the
   2024 dedicated-extract authoritative panel is 11,143.2 MW (+3,601.7 MW, +32.3%);
2. **Empirical scope drift** — the difference is mainly not revision but classification scope: the Off-grid
   dimension of the 2026 H2 generic statistics includes non-grid-connected capacity in developed countries
   (FRA/PRT/LTU/IRL/SRB...) and China, whereas the off-grid dedicated statistics cover developing countries only;
3. **A third version time point** — 2021 (mirror) → 2024 (dedicated extract) → 2026 H2
   (generic API): the revision history upgrades from a two-vintage chain to a three-vintage chain.

This module fixes the PXWeb download into the pipeline (caching + provenance) and completes the reconciliation,
the scope-drift decomposition, the three-vintage revision chain and the out-of-time forecast comparison.

Outputs
----
tables/pxweb_reconciliation_tech.csv   technology-level two-vintage reconciliation (2023)
tables/pxweb_scope_drift.csv           country × technology-family drift decomposition (2023)
tables/pxweb_revision_chain.csv        2020 three-vintage chain + 2023 two-vintage chain
tables/pxweb_out_of_time.csv           2026 H2 observed vs 2024-vintage model forecast
tables/pxweb_official_summary.json     summary
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PXWEB_BASE = "https://pxweb.irena.org/api/v1/en/IRENASTAT/"
ELEC_TABLE = PXWEB_BASE + requests.utils.quote("Power Capacity and Generation") + "/Country_ELECSTAT_2026_H2_PX.px"
FIN_TABLE = PXWEB_BASE + requests.utils.quote("Finance") + "/PUBFIN_2026_H2_PX.px"
RAW_PX = C.RAW / "pxweb"

UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}

# PXWeb technology code -> IRENA technology family (consistent with revision.py renewable_families)
TECH_TO_FAMILY = {
    "1": "Total Renewable",
    "3": "Hydropower", "25": "Hydropower", "16": "Hydropower",
    "4": "Solar PV",
    "9": "CSP",
    "5": "Wind", "21": "Wind",
    "17": "Marine",
    "15": "Geothermal",
    "10": "Bioenergy", "20": "Bioenergy", "12": "Bioenergy", "8": "Bioenergy",
}
FAMILY_ORDER = ["Solar PV", "Wind", "Hydropower", "Bioenergy", "Geothermal",
                "Marine", "CSP", "Total Renewable"]


# ---------------------------------------------------------------- download layer
def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _px_meta(url: str) -> dict:
    """Fetch PXWeb table metadata (dimensions, codes) from the API."""
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    return r.json()


def _px_query(url: str, selections: list[tuple], label: str,
              max_retry: int = 3) -> list[dict]:
    """POST a PXWeb query with retries; return the JSON response."""
    payload = {
        "query": [
            {"code": c, "selection": {"filter": f, "values": v}}
            for c, f, v in selections
        ],
        "response": {"format": "json"},
    }
    last_exc: Exception | None = None
    for attempt in range(max_retry):
        try:
            r = requests.post(url, headers=UA, data=json.dumps(payload), timeout=600)
            r.raise_for_status()
            data = r.json()
            rows = data.get("data", data) if isinstance(data, dict) else data
            print(f"    {label}: {len(rows)} rows")
            return rows
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"    {label}: attempt {attempt + 1} failed: {str(exc)[:90]}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"PXWeb query failed: {label} ({last_exc})")


def _rows_to_csv(rows: list[dict], path: Path, key_names: list[str],
                 value_name: str) -> None:
    """Flatten PXWeb JSON rows into a CSV with key columns and one value column."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(key_names + [value_name])
        for row in rows:
            w.writerow(row["key"] + row["values"])


def download_pxweb(force: bool = False) -> dict:
    """Download and cache the three PXWeb 2026 H2 tables; skip if present and non-empty."""
    RAW_PX.mkdir(parents=True, exist_ok=True)
    files = {
        "offgrid": RAW_PX / "elecstat_2026h2_offgrid_capacity.csv",
        "ongrid": RAW_PX / "elecstat_2026h2_ongrid_total_renewable.csv",
        "pubfin": RAW_PX / "pubfin_2026h2.csv",
    }
    if not force and all(p.exists() and p.stat().st_size > 1000 for p in files.values()):
        print("  PXWeb cache hit, skipping download")
        return {k: str(p) for k, p in files.items()}

    elec_meta = _px_meta(ELEC_TABLE)
    vars_by_code = {v["code"]: v for v in elec_meta["variables"]}
    tech_map = dict(zip(vars_by_code["Technology"]["values"],
                        vars_by_code["Technology"]["valueTexts"]))
    year_codes = vars_by_code["Year"]["values"]
    year_texts = vars_by_code["Year"]["valueTexts"]
    ren_codes = [c for c, t in tech_map.items() if t in {
        "Total Renewable", "Renewable hydropower", "Pure hydropower",
        "Mixed hydropower", "Solar photovoltaic", "Solar thermal energy",
        "Onshore wind energy", "Offshore wind energy", "Marine energy",
        "Geothermal energy", "Solid biofuels", "Liquid biofuels",
        "Gas biofuels", "Renewable waste",
    }]
    mid = len(year_codes) // 2
    rows: list[dict] = []
    for years in (year_codes[:mid], year_codes[mid:]):
        rows.extend(_px_query(ELEC_TABLE, [
            ("Country/area", "all", ["*"]),
            ("Technology", "item", ren_codes),
            ("Data Type", "item", ["1"]),
            ("Grid connection", "item", ["2"]),
            ("Year", "item", years),
        ], f"Off-grid renewable capacity {year_texts[years[0]]}-{year_texts[years[-1]]}"))
        time.sleep(2)
    _rows_to_csv(rows, files["offgrid"],
                 ["country", "technology", "data_type", "grid_connection", "year"],
                 "value")

    on_rows = _px_query(ELEC_TABLE, [
        ("Country/area", "all", ["*"]),
        ("Technology", "item", ["1"]),
        ("Data Type", "item", ["1"]),
        ("Grid connection", "item", ["0", "1"]),
        ("Year", "all", ["*"]),
    ], "On-grid+all total renewable capacity")
    _rows_to_csv(on_rows, files["ongrid"],
                 ["country", "technology", "data_type", "grid_connection", "year"],
                 "value")
    time.sleep(2)

    fin_meta = _px_meta(FIN_TABLE)
    fin_year_var = [v for v in fin_meta["variables"] if v["code"] == "Year"][0]
    keep = [i for i, y in enumerate(fin_year_var["valueTexts"]) if int(y) >= 2000]
    fin_years = [fin_year_var["values"][i] for i in keep]
    fin_rows: list[dict] = []
    for i in range(0, len(fin_years), 13):
        chunk = fin_years[i:i + 13]
        fin_rows.extend(_px_query(FIN_TABLE, [
            ("Country/area", "all", ["*"]),
            ("Technology", "all", ["*"]),
            ("Year", "item", chunk),
        ], f"Public investment {chunk[0]}-{chunk[-1]}"))
        time.sleep(2)
    _rows_to_csv(fin_rows, files["pubfin"], ["country", "technology", "year"],
                 "value_musd")

    _register_sources(files)
    return {k: str(p) for k, p in files.items()}


def _register_sources(files: dict) -> None:
    """Append the PXWeb channel into data/raw/_SOURCES.json."""
    path = C.RAW / "_SOURCES.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "sources": []}
    existing = {r.get("fname") for r in payload.get("sources", [])}
    desc = {
        "elecstat_2026h2_offgrid_capacity.csv":
            "IRENA PXWeb API Electricity statistics 2026 H2 — Off-grid renewable "
            "capacity (MW) by country/technology, 2000-2025",
        "elecstat_2026h2_ongrid_total_renewable.csv":
            "IRENA PXWeb API Electricity statistics 2026 H2 — On-grid/All total "
            "renewable capacity (MW), 2000-2025",
        "pubfin_2026h2.csv":
            "IRENA PXWeb API Public Investments (2023 Million USD) by "
            "country/technology, 2000-2024",
    }
    for key, path_str in files.items():
        p = Path(path_str)
        fname = p.name
        if fname in existing:
            continue
        payload["sources"].append({
            "fname": fname,
            "url": ELEC_TABLE if key != "pubfin" else FIN_TABLE,
            "channel": "IRENA PXWeb official API (2026 H2 data snapshot)",
            "sha256": _sha256(p),
            "bytes": p.stat().st_size,
            "status": "ok",
            "download_date": dt.date.today().isoformat(),
            "manual_note": desc.get(fname, ""),
        })
    payload.setdefault("project", "A · off-grid renewable energy statistics cleaning and SDG 7.b.1 accounting")
    payload["pxweb_note"] = (
        "The main irena.org site returns 403 in this environment, but the official PXWeb API "
        "(pxweb.irena.org) is open; the 2026 H2 data snapshot was retrieved through the API, providing "
        "the official-channel comparison, the scope-drift evidence and a third version time point.")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")


# ---------------------------------------------------------------- loading layer
def load_pxweb_offgrid() -> pd.DataFrame:
    """Load the snapshotted PXWeb off-grid capacity table."""
    df = pd.read_csv(RAW_PX / "elecstat_2026h2_offgrid_capacity.csv", dtype=str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["year_i"] = df["year"].astype(int) + 2000
    df["family"] = df["technology"].map(TECH_TO_FAMILY)
    return df


def load_pxweb_pubfin() -> pd.DataFrame:
    """Load the snapshotted PXWeb public-finance table."""
    df = pd.read_csv(RAW_PX / "pubfin_2026h2.csv", dtype=str)
    df["value_musd"] = pd.to_numeric(df["value_musd"], errors="coerce")
    df["year_i"] = df["year"].astype(int) + 2000
    return df


# ---------------------------------------------------------------- analysis layer
def _panel_family_year(year: int) -> pd.DataFrame:
    """Annual aggregation of the authoritative panel by iso3 × tech_family."""
    panel = C.load_offgrid_panel()
    return (panel[panel["year"] == year]
            .groupby(["iso3", "tech_family"])["capacity_mw"].sum()
            .rename("extract_mw").reset_index())


def reconcile_tech(px: pd.DataFrame) -> pd.DataFrame:
    """Technology-level two-vintage reconciliation (2023). All-technology-family scope, closes against scope_drift."""
    px23 = (px[px["year_i"] == 2023].groupby("family")["value"].sum()
            .rename("pxweb_2026h2_mw"))
    panel_family = (C.load_offgrid_panel()[C.load_offgrid_panel()["year"] == 2023]
                    .groupby("tech_family")["capacity_mw"].sum())
    rows = []
    for family in ["Solar PV", "Wind", "Hydropower", "Bioenergy",
                   "Geothermal", "Marine", "CSP"]:
        rows.append({
            "family": family,
            "extract_2024_mw": round(float(panel_family.get(family, 0.0)), 3),
            "pxweb_2026h2_mw": round(float(px23.get(family, 0.0)), 3),
        })
    out = pd.DataFrame(rows)
    out["diff_mw"] = (out["pxweb_2026h2_mw"] - out["extract_2024_mw"]).round(3)
    denom = out["extract_2024_mw"].where(out["extract_2024_mw"] != 0)
    out["diff_pct"] = (out["diff_mw"] / denom * 100).round(2)
    total = pd.DataFrame([{
        "family": "Total Renewable",
        "extract_2024_mw": round(out["extract_2024_mw"].sum(), 3),
        "pxweb_2026h2_mw": round(out["pxweb_2026h2_mw"].sum(), 3),
        "diff_mw": round(out["diff_mw"].sum(), 3),
        "diff_pct": round(out["diff_mw"].sum() / out["extract_2024_mw"].sum() * 100, 2),
    }])
    return pd.concat([out, total], ignore_index=True)


def scope_drift(px: pd.DataFrame) -> pd.DataFrame:
    """Country × technology-family 2023 drift decomposition: scope expansion / restatement / disappearance / consistent.

    Note "restatement": the cell level mixes genuine revision and scope restatement (e.g.
    the ARG Bioenergy 6.4→90.5 magnitude can only be a restatement); the two are inseparable —
    this is part of the "scope precedes indicators" argument, not noise to apologise for.
    """
    px23 = (px[(px["year_i"] == 2023) & (px["family"] != "Total Renewable")]
            .groupby(["country", "family"])["value"].sum()
            .rename("pxweb_mw").reset_index())
    auth = _panel_family_year(2023).rename(
        columns={"tech_family": "family", "iso3": "country"})

    m = px23.merge(auth, on=["country", "family"], how="outer").fillna(0.0)
    m["diff_mw"] = (m["pxweb_mw"] - m["extract_mw"]).round(3)
    eps = 0.05
    m["drift_class"] = "consistent"
    m.loc[(m["extract_mw"] <= eps) & (m["pxweb_mw"] > eps), "drift_class"] = "scope_expansion"
    m.loc[(m["extract_mw"] > eps) & (m["pxweb_mw"] <= eps), "drift_class"] = "disappeared"
    m.loc[(m["extract_mw"] > eps) & (m["pxweb_mw"] > eps)
          & (m["diff_mw"].abs() > eps), "drift_class"] = "restate"
    return m.sort_values("diff_mw", ascending=False)


def revision_chain(px: pd.DataFrame) -> pd.DataFrame:
    """Three-vintage revision chain: 2020 (2021 mirror / 2024 / 2026 H2) + 2023 two-vintage."""
    i21 = pd.read_parquet(C.PROCESSED / "irena_2021_clean.parquet")
    ref = pd.read_parquet(C.PROCESSED / "country_reference.parquet")[["iso3", "irena_name"]]
    renewable_families = {"Solar PV", "Wind", "Hydropower", "Bioenergy",
                          "Geothermal", "Marine", "CSP", "Other RE", "Mixed"}
    v21 = (i21[(i21["year"] == 2020) & (i21["producer_type"] == "Off-grid electricity")
              & i21["tech_family"].isin(renewable_families)]
           .groupby(["irena_name", "tech_family"])["capacity_mw"].sum()
           .rename("v2021").reset_index()
           .merge(ref, on="irena_name", how="left").dropna(subset=["iso3"]))
    v21 = v21.groupby(["iso3", "tech_family"])["v2021"].sum().reset_index()

    panel = C.load_offgrid_panel()
    v24 = (panel[panel["year"] == 2020]
           .groupby(["iso3", "tech_family"])["capacity_mw"].sum().rename("v2024").reset_index())
    px20 = (px[(px["year_i"] == 2020) & (px["family"] != "Total Renewable")]
            .groupby(["country", "family"])["value"].sum().rename("v2026h2").reset_index()
            .rename(columns={"country": "iso3", "family": "tech_family"}))

    chain = v21.merge(v24, on=["iso3", "tech_family"], how="outer") \
               .merge(px20, on=["iso3", "tech_family"], how="outer").fillna(0.0)
    # The three vintages have different scopes: v2021 = generic mirror (wide), v2024 = off-grid dedicated extract
    # (narrow, 147 countries), v2026h2 = PXWeb generic statistics (wide, 224 countries). The "direction reversal"
    # comes mainly from the narrower 2024 dedicated scope. Two matching levels:
    #   in_2024_scope      — country level (the country has a 2024 value)
    #   in_2024_cell_scope — country × technology-family level (the country has a 2024 value for that family;
    #     excludes family-coverage changes such as PNG Geothermal / THA Bioenergy)
    scope_countries = set(v24["iso3"])
    cell_scope = set(zip(v24["iso3"], v24["tech_family"]))
    chain["in_2024_scope"] = chain["iso3"].isin(scope_countries)
    chain["in_2024_cell_scope"] = [
        (i, f) in cell_scope
        for i, f in zip(chain["iso3"], chain["tech_family"])]
    chain["revision_2021_to_2024"] = chain["v2024"] - chain["v2021"]
    chain["revision_2024_to_2026h2"] = chain["v2026h2"] - chain["v2024"]
    chain = chain[(chain[["v2021", "v2024", "v2026h2"]].max(axis=1) > 0.05)]
    return chain.sort_values("revision_2024_to_2026h2", ascending=False)


def out_of_time(px: pd.DataFrame) -> pd.DataFrame:
    """2026 H2 observed 2024/2025 vs the 2024-vintage model forecast for 2024 (C repo module 04 product)."""
    fc_path = C.ROOT.parent / "C" / "tables" / "forecast_to_2030.csv"
    if not fc_path.exists():
        return pd.DataFrame()
    fc = pd.read_csv(fc_path)
    px24 = (px[px["year_i"] == 2024].groupby("country")["value"].sum()
            .rename("actual_2024_mw"))
    px25 = (px[px["year_i"] == 2025].groupby("country")["value"].sum()
            .rename("actual_2025_mw"))
    m = (fc[["iso3", "country", "capacity_2023_mw", "fc_2024", "fc_2030",
             "conformal_low_2024", "conformal_high_2024"]]
         .set_index("iso3"))
    m = m.join(px24).join(px25)
    m = m.dropna(subset=["actual_2024_mw"]).reset_index()
    m["forecast_error_mw"] = m["actual_2024_mw"] - m["fc_2024"]
    denom = m["actual_2024_mw"].where(m["actual_2024_mw"] != 0)
    m["forecast_error_pct"] = (m["forecast_error_mw"] / denom * 100).round(2)
    m["covered_by_conformal"] = ((m["actual_2024_mw"] >= m["conformal_low_2024"])
                                 & (m["actual_2024_mw"] <= m["conformal_high_2024"]))
    # Matched-scope subset: excluding countries newly covered by 2026 H2 gives the pure forecast accuracy
    drift = scope_drift(px)
    expansion_iso3 = set(drift.loc[drift["drift_class"] == "scope_expansion", "country"])
    m["matched_scope"] = ~m["iso3"].isin(expansion_iso3)
    return m


def main() -> int:
    """Run the PXWeb official stage (download, reconcile, scope-drift decomposition)."""
    print("=" * 78)
    print("OffGrid-SDG7 · 25_pxweb_official — IRENA PXWeb 2026 H2 official comparison")
    print("=" * 78)

    print("  [1/5] Download/cache PXWeb tables")
    download_pxweb()
    px = load_pxweb_offgrid()

    print("  [2/5] Technology-level reconciliation (2023)")
    recon = reconcile_tech(px)
    recon.to_csv(C.TABLES / "pxweb_reconciliation_tech.csv", index=False)
    total = recon[recon["family"] == "Total Renewable"].iloc[0]
    print(f"    PXWeb 2026 H2 off-grid total renewable 2023: {total['pxweb_2026h2_mw']:,.1f} MW")
    print(f"    2024 dedicated-extract authoritative panel:  {total['extract_2024_mw']:,.1f} MW")
    print(f"    Difference: {total['diff_mw']:+,.1f} MW ({total['diff_pct']:+.1f}%)")

    print("  [3/5] Scope-drift decomposition (country × technology family)")
    drift = scope_drift(px)
    drift.to_csv(C.TABLES / "pxweb_scope_drift.csv", index=False)
    cls = drift.groupby("drift_class")["diff_mw"].agg(["count", "sum"])
    print(cls.round(1).to_string())
    n_scope = int((drift["drift_class"] == "scope_expansion").sum())
    dev = drift[drift["drift_class"] == "scope_expansion"].copy()
    dev_countries = sorted(dev["country"].unique())
    print(f"    Scope-expansion cells: {n_scope}, covering {len(dev_countries)} countries/areas; "
          f"restatement (revision and scope restatement inseparable) "
          f"{int((drift['drift_class'] == 'restate').sum())} cells")

    print("  [4/5] Three-vintage revision chain (2020)")
    chain = revision_chain(px)
    chain.to_csv(C.TABLES / "pxweb_revision_chain.csv", index=False)
    tot21 = chain["v2021"].sum(); tot24 = chain["v2024"].sum(); tot26 = chain["v2026h2"].sum()
    print(f"    2020 off-grid total renewable (native scopes): 2021 edition {tot21:,.0f} → "
          f"2024 edition {tot24:,.0f} → 2026 H2 edition {tot26:,.0f} MW")
    # Common-scope chain: restrict all three editions to the 2024 extract's country scope
    sc = chain[chain["in_2024_scope"]]
    m21 = sc["v2021"].sum(); m24 = sc["v2024"].sum(); m26 = sc["v2026h2"].sum()
    print(f"    Same-country chain: {m21:,.0f} → {m24:,.0f} → {m26:,.0f} MW"
          f"({m26/m21-1:+.1%} overall)")
    # Strictest: country × technology-family cell-level matching (excluding family-coverage changes)
    cc = chain[chain["in_2024_cell_scope"]]
    c21 = cc["v2021"].sum(); c24 = cc["v2024"].sum(); c26 = cc["v2026h2"].sum()
    print(f"    Same-cell chain (country × family): {c21:,.0f} → {c24:,.0f} → {c26:,.0f} MW"
          f"({c26/c21-1:+.1%} overall)")
    print(f"    The swing comes mainly from the narrower 2024 dedicated scope; under a common scope the 2020 values are basically stable across versions")

    print("  [5/5] Out-of-time forecast comparison")
    oot = out_of_time(px)
    if len(oot):
        oot.to_csv(C.TABLES / "pxweb_out_of_time.csv", index=False)
        cov = oot["covered_by_conformal"].mean()
        med_err = oot["forecast_error_pct"].median()
        mm = oot[oot["matched_scope"]]
        print(f"    2024 observed vs forecast (full sample): n={len(oot)}, median error {med_err:+.1f}, "
              f"conformal coverage {cov:.1%}")
        if len(mm):
            print(f"    Matched-scope subset (excluding scope-expansion countries): n={len(mm)}, "
                  f"median error {mm['forecast_error_pct'].median():+.1f}, "
                  f"coverage {mm['covered_by_conformal'].mean():.1%}")
    else:
        print("    C/tables/forecast_to_2030.csv not found, skipping")

    summary = {
        "module": "25_pxweb_official",
        "source": "IRENA PXWeb API, Electricity statistics 2026 H2 snapshot",
        "download_date": dt.date.today().isoformat(),
        "reconciliation_2023": {
            "pxweb_offgrid_total_renewable_mw": round(float(total["pxweb_2026h2_mw"]), 1),
            "extract_2024_authoritative_mw": round(float(total["extract_2024_mw"]), 1),
            "diff_mw": round(float(total["diff_mw"]), 1),
            "diff_pct": round(float(total["diff_pct"]), 2),
        },
        "scope_drift_2023": {
            "n_cells_scope_expansion": int((drift["drift_class"] == "scope_expansion").sum()),
            "mw_scope_expansion": round(float(
                drift.loc[drift["drift_class"] == "scope_expansion", "diff_mw"].sum()), 1),
            "n_cells_restate": int((drift["drift_class"] == "restate").sum()),
            "mw_restate": round(float(
                drift.loc[drift["drift_class"] == "restate", "diff_mw"].sum()), 1),
            "n_cells_disappeared": int((drift["drift_class"] == "disappeared").sum()),
            "mw_disappeared": round(float(
                drift.loc[drift["drift_class"] == "disappeared", "diff_mw"].sum()), 1),
            "n_countries_scope_expansion": len(dev_countries),
            "scope_expansion_countries": dev_countries,
            "note": (
                "Scope drift uses all technology families (incl. Geothermal 50 MW "
                "absent from the 2024 extract), so the components sum exactly to "
                "the total gap. 'restate' = cell-level restatement: genuine "
                "revision and classification restatement are inseparable at cell "
                "level (e.g. ARG Bioenergy 6.4->90.5 MW)."),
        },
        "revision_chain_2020": {
            "note": ("Three vintages have different scopes (v2021 generic "
                     "mirror = wide, v2024 off-grid extract = narrow 147 "
                     "countries, v2026h2 PXWeb generic = wide 224). The "
                     "swing is mostly the narrower 2024 scope, not "
                     "revision instability."),
            "as_published_mw": {
                "v2021": round(float(tot21), 1),
                "v2024": round(float(tot24), 1),
                "v2026h2": round(float(tot26), 1)},
            "matched_scope_mw": {
                "v2021": round(float(m21), 1),
                "v2024": round(float(m24), 1),
                "v2026h2": round(float(m26), 1),
                "total_change_pct": round(float(m26 / m21 - 1) * 100, 2)},
            "cell_matched_scope_mw": {
                "note": ("Strictest match: country x tech-family cells with "
                         "a 2024 value; excludes family-coverage changes "
                         "(PNG Geothermal, THA Bioenergy)."),
                "v2021": round(float(c21), 1),
                "v2024": round(float(c24), 1),
                "v2026h2": round(float(c26), 1),
                "total_change_pct": round(float(c26 / c21 - 1) * 100, 2)},
        },
        "out_of_time_2024": ({
            "n_countries": int(len(oot)),
            "median_forecast_error_pct": round(float(oot["forecast_error_pct"].median()), 2),
            "conformal_coverage": round(float(oot["covered_by_conformal"].mean()), 4),
            "matched_scope_n": int(oot["matched_scope"].sum()),
            "matched_scope_median_error_pct": round(float(
                oot.loc[oot["matched_scope"], "forecast_error_pct"].median()), 2)
                if oot["matched_scope"].any() else None,
            "matched_scope_conformal_coverage": round(float(
                oot.loc[oot["matched_scope"], "covered_by_conformal"].mean()), 4)
                if oot["matched_scope"].any() else None,
        } if len(oot) else None),
        "interpretation": (
            "The 2023 off-grid total of the 2026 H2 official API is 32.3% above the 2024 dedicated extract; "
            "the decomposition shows the main component is classification scope expansion (the Off-grid dimension of "
            "the generic statistics includes developed-country and Chinese non-grid-connected capacity), not pure data revision. The scope drift of the same "
            "'off-grid' indicator across publication products of the same institution is isomorphic to the cross-institution scope problem, "
            "and is the within-institution empirical demonstration of the 'scope precedes indicators' proposition."),
    }
    (C.TABLES / "pxweb_official_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:900])
    C.write_sidecar(
        "pxweb_official_summary.json",
        ["PXWeb API download (cached under data/raw/pxweb/, provenance in _SOURCES.json)",
         "Technology-code → technology-family mapping (consistent with revision.py renewable_families)",
         "2023 technology-level reconciliation + country × family scope-drift decomposition + 2020 three-vintage revision chain + out-of-time"],
        "IRENA PXWeb 2026 H2 official comparison: scope drift and the three-vintage revision chain",
        ["elecstat_2026h2_offgrid_capacity.csv",
         "elecstat_2026h2_ongrid_total_renewable.csv",
         "offgrid_renewable_capacity_panel.parquet",
         "irena_2021_clean.parquet"],
        ["pxweb_reconciliation_tech.csv", "pxweb_scope_drift.csv",
         "pxweb_revision_chain.csv", "pxweb_out_of_time.csv",
         "pxweb_official_summary.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
