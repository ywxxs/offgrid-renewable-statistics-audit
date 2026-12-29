#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_clean.py — OffGrid-SDG7 data cleaning layer
=================================
Cleans the six raw channels under data/raw/ into processed tables with a unified schema,
each product carrying a JSON sidecar with provenance (source files, cleaning operations, retained raw-value columns).

Outputs (data/processed/)
-----------------------
irena_2024_clean.parquet      IRENA 2024 unified long table (country × technology × producer type × year)
irena_2021_clean.parquet      IRENA 2021 historical-edition long table (revision-history analysis input)
country_reference.parquet     country reference table (ISO3 ↔ M49 ↔ IRENA name ↔ region)
owid_population.parquet       population (UN WPP, OWID-hosted)
owid_access.parquet           electrification rate (WB/WHO, OWID-hosted)
owid_solar_capacity.parquet   solar installations (IRENA construct, for cross-source reconciliation)
owid_renewable_gen.parquet    renewable generation (IRENA construct, for capacity-factor checks)
owid_lcoe.parquet             renewable LCOE (IRENA, economics reference)
wb_access.parquet / wb_gdp.parquet / wb_gini.parquet
un_sdg7b1.parquet             UN SDG 7.b.1 official series (W/person)
offgrid_renewable_capacity_panel.parquet  authoritative off-grid renewable technology leaf-node panel
offgrid_master.parquet        off-grid renewable country–year master table (dedicated-extract capacity + generic-extract generation)

Cleaning rules (all recorded in the sidecar)
-----------------------------
- Units: capacity uniformly MW, generation GWh, finance 2021 USD millions, per-capita capacity W/person; raw-value columns retained.
- Deduplication: IRENA 2024 aggregates on the key (iso3, technology, producer_type, year).
- In the 2021 edition the "grid" column is the true on/off-grid dimension (the technology-name prefix duplicates it; strip the prefix).
- The 2021 edition mixes aggregate rows (Fossil fuels etc.) with detail rows; only detail rows are used when normalising to technology families.
- Country codes are unified to ISO3; UN SDG geoAreaCode (M49) is mapped through the reference table.
- OWID's OWID_ prefixed codes (regional aggregates) and the WB's aggregate entries are dropped; sovereign states are retained.
- "Missingness as evidence" everywhere: no silent filling, NaN is kept, and downstream layer 05 does uncertainty-aware imputation.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C

RAW, PROC = C.RAW, C.PROCESSED


# ---------------------------------------------------------------- IRENA 2024
def clean_irena_2024() -> pd.DataFrame:
    """Clean the IRENA 2024 dedicated extract into the authoritative off-grid capacity panel."""
    src = RAW / "IRENA_Stats_extract_2024_H2.xlsx"
    df = pd.read_excel(src, sheet_name="Country")
    ops = [
        "Read sheet='Country' (90,552 rows × 17 columns)",
        "Rename columns: normalise whitespace, make units explicit (Electricity Installed Capacity (MW) → capacity_mw etc.)",
        "Years to int; capacity/generation/heat/finance flows to numeric (text numbers → numeric, unparseable → NaN kept)",
        "Drop international-organisation rows with empty iso3 (e.g. 'European Union')",
        "Deduplicate on key (iso3, technology, producer_type, year): duplicate rows aggregated by groupby mean (no duplicates in this data)",
        "Keep original columns iso3/m49/country/region; add the tech_family technology-family mapping",
    ]
    df.columns = [c.strip() for c in df.columns]
    ren = {
        "Region": "region", "Sub-region": "sub_region", "Country": "irena_name",
        "ISO3 code": "iso3", "M49 code": "m49", "RE or Non-RE": "re_flag",
        "Group Technology": "group_tech", "Technology": "technology",
        "Sub-Technology": "sub_tech", "Producer Type": "producer_type", "Year": "year",
        "Electricity Generation (GWh)": "generation_gwh",
        "Electricity Installed Capacity (MW)": "capacity_mw",
        "Heat Generation (TJ)": "heat_tj",
        "Public Flows (2021 USD M)": "public_flows_musd",
        "SDG 7a1 Intl. Public Flows (2021 USD M)": "sdg7a1_musd",
        "SDG 7b1 RE capacity per capita (W/inhabitant)": "sdg7b1_w_per_capita",
    }
    df = df.rename(columns=ren)
    for col in ("generation_gwh", "capacity_mw", "heat_tj", "public_flows_musd",
                "sdg7a1_musd", "sdg7b1_w_per_capita"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["m49"] = pd.to_numeric(df["m49"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["iso3"])
    n0 = len(df)
    dup = df.duplicated(subset=["iso3", "technology", "producer_type", "year"]).sum()
    df = (df.groupby(["iso3", "m49", "irena_name", "region", "sub_region", "re_flag",
                      "group_tech", "technology", "sub_tech", "producer_type", "year"],
                     dropna=False, as_index=False)
            .agg(generation_gwh=("generation_gwh", "mean"),
                 capacity_mw=("capacity_mw", "mean"),
                 heat_tj=("heat_tj", "mean"),
                 public_flows_musd=("public_flows_musd", "mean"),
                 sdg7a1_musd=("sdg7a1_musd", "mean"),
                 sdg7b1_w_per_capita=("sdg7b1_w_per_capita", "mean")))
    df["tech_family"] = df["technology"].map(C.TECH_FAMILY).fillna("Other")
    df = df.sort_values(["iso3", "year", "technology", "producer_type"]).reset_index(drop=True)
    ops.append(f"Dropped empty ISO3 → {n0} rows; {int(dup)} duplicate keys (mean aggregation)")
    out = PROC / "irena_2024_clean.parquet"
    df.to_parquet(out, index=False)
    C.write_sidecar(out.name, ops, "IRENA 2024 official statistics extract, unified long table",
                    ["data/raw/IRENA_Stats_extract_2024_H2.xlsx"], [out.name],
                    extra={"rows": len(df), "years": "2000–2023",
                           "source_citation": "IRENA (2024), Renewable energy statistics 2024, "
                                              "International Renewable Energy Agency, Abu Dhabi"})
    C.summary(df, "irena_2024_clean")
    return df


# ---------------------------------------------------------------- IRENA 2021
def clean_irena_2021() -> pd.DataFrame:
    """Clean the IRENA 2021 generic-statistics mirror into a comparable wide table."""
    src = RAW / "irena_elec_2021_01.xlsx"
    df = pd.read_excel(src, sheet_name="data")
    ops = [
        "Read sheet='data' (195,804 rows × 7 columns; Korean-processed mirror, original source IRENA 2021 statistics)",
        "Normalise columns: grid → producer_type (On-grid/Off-grid electricity)",
        "'Strip the 'On-grid '/'Off-grid ' prefix from technology names (the prefix duplicates the grid column's encoding of the same dimension)",
        "Capacity/generation to numeric (0 is a legitimate zero; the source fills missing combinations with 0, kept to distinguish from missing)",
        "Years to int; country names kept as-is (mapped to ISO3 downstream via the name table)",
    ]
    df = df.rename(columns={"country": "irena_name", "technology": "technology_raw",
                            "grid": "producer_type", "year": "year",
                            "capacity": "capacity_mw", "generation": "generation_gwh"})
    df["technology"] = (df["technology_raw"]
                        .str.replace("^On-grid ", "", regex=True)
                        .str.replace("^Off-grid ", "", regex=True))
    df["producer_type"] = df["producer_type"].map(
        {"On-grid": "On-grid electricity", "Off-grid": "Off-grid electricity"})
    for col in ("capacity_mw", "generation_gwh"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["tech_family"] = df["technology"].map(C.TECH_FAMILY).fillna("Other")
    df = df[["irena_name", "technology_raw", "technology", "tech_family",
             "producer_type", "year", "capacity_mw", "generation_gwh"]]
    df = df.sort_values(["irena_name", "year", "technology", "producer_type"]).reset_index(drop=True)
    out = PROC / "irena_2021_clean.parquet"
    df.to_parquet(out, index=False)
    C.write_sidecar(out.name, ops, "IRENA 2021 historical-edition unified long table (revision-history meta-science input)",
                    ["data/raw/irena_elec_2021_01.xlsx"], [out.name],
                    extra={"rows": len(df), "years": "2000–2020",
                           "note": "the grid column is the true on/off-grid dimension; technology-name prefixes stripped; "
                                   "0 = reported as zero, NaN = originally missing (this mirror filled missing combinations with 0)"})
    C.summary(df, "irena_2021_clean")
    return df


# ---------------------------------------------------------------- OWID
def _clean_owid(fname: str, value_col: str, out_name: str,
                description: str, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Reshape one OWID CSV into a long country-year table with the canonical columns."""
    df = pd.read_csv(RAW / fname)
    df.columns = [c.strip() for c in df.columns]
    ren = {"Entity": "entity", "Code": "iso3", "Year": "year"}
    df = df.rename(columns=ren)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    keep = ["iso3", "entity", "year", value_col] + (extra_cols or [])
    df = df[[c for c in keep if c in df.columns]]
    n0 = len(df)
    df = df[~df["iso3"].astype(str).str.startswith("OWID_")].dropna(subset=["iso3"])
    df = df.dropna(subset=[value_col])
    out = PROC / out_name
    df.to_parquet(out, index=False)
    ops = [f"Read {fname}", "Normalise Entity/Code/Year", "Drop OWID_ regional aggregate codes",
           f"Drop rows missing {value_col}", f"{n0} → {len(df)} rows"]
    C.write_sidecar(out.name, ops, description, [f"data/raw/{fname}"], [out.name],
                    extra={"rows": len(df)})
    C.summary(df, out_name.replace(".parquet", ""))
    return df


def clean_owid_all() -> dict[str, pd.DataFrame]:
    """Clean every OWID series (population, electricity mix, electrification) into processed parquets."""
    pop = _clean_owid("population.csv", "Population", "owid_population.parquet",
                      "Population (UN World Population Prospects, OWID-hosted)")
    acc = _clean_owid("share-of-the-population-with-access-to-electricity.csv",
                      "Share of the population with access to electricity",
                      "owid_access.parquet",
                      "Electrification rate (World Bank/WHO, OWID-hosted)")
    acc = acc.rename(columns={acc.columns[-1]: "access_pct"})
    acc.to_parquet(PROC / "owid_access.parquet", index=False)
    sol = _clean_owid("installed-solar-pv-capacity.csv", "Solar",
                      "owid_solar_capacity.parquet",
                      "Solar installations (IRENA Renewable Capacity Statistics, cross-source reconciliation reference, GW)")
    sol = sol.rename(columns={"Solar": "solar_gw"})
    sol.to_parquet(PROC / "owid_solar_capacity.parquet", index=False)
    gen = _clean_owid("modern-renewable-prod.csv", "Solar",
                      "owid_renewable_gen.parquet",
                      "Renewable generation by source (IRENA construct, TWh)", extra_cols=["Wind", "Hydropower"])
    gen = gen.rename(columns={"Solar": "solar_twh", "Wind": "wind_twh",
                              "Hydropower": "hydro_twh"})
    gen.to_parquet(PROC / "owid_renewable_gen.parquet", index=False)
    lcoe = pd.read_csv(RAW / "levelized-cost-of-energy.csv")
    lcoe.columns = [c.strip() for c in lcoe.columns]
    lcoe = lcoe.rename(columns={"Entity": "entity", "Code": "iso3", "Year": "year"})
    lcoe["year"] = pd.to_numeric(lcoe["year"], errors="coerce").astype("Int64")
    lcoe = lcoe[~lcoe["iso3"].astype(str).str.startswith("OWID_")].dropna(subset=["iso3"])
    lcoe.to_parquet(PROC / "owid_lcoe.parquet", index=False)
    C.write_sidecar("owid_lcoe.parquet", ["Read CSV", "Normalise column names", "Drop OWID_ aggregate codes"],
                    "Renewable LCOE (IRENA, USD/kWh)", ["data/raw/levelized-cost-of-energy.csv"],
                    ["owid_lcoe.parquet"], extra={"rows": len(lcoe)})
    C.summary(lcoe, "owid_lcoe")
    return dict(pop=pop, access=acc, solar=sol, gen=gen, lcoe=lcoe)


# ---------------------------------------------------------------- World Bank
def _clean_wb(fname: str, out_name: str, value_name: str, description: str) -> pd.DataFrame:
    """Reshape one World Bank API JSON dump into a long country-year table."""
    j = json.loads((RAW / fname).read_text(encoding="utf-8"))
    rows = j[1]
    df = pd.DataFrame([{
        "iso3": r.get("countryiso3code") or None,
        "wb_name": (r.get("country") or {}).get("value"),
        "year": int(r["date"]),
        value_name: r.get("value"),
    } for r in rows])
    n0 = len(df)
    df = df[df["iso3"].notna() & (df["iso3"] != "")]
    df = df[~df["wb_name"].isin(["World", "Euro area", "European Union",
                                 "High income", "Low income", "Middle income",
                                 "Upper middle income", "Lower middle income",
                                 "OECD members", "Post-demographic dividend",
                                 "Demographic dividend", "IDA total",
                                 "IBRD only", "IDA blend", "IDA only",
                                 "Least developed countries", "Heavily indebted poor countries"]) ]
    df = df[df["iso3"].str.len() == 3]
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df = df.dropna(subset=[value_name])
    df = df.reset_index(drop=True)
    out = PROC / out_name
    df.to_parquet(out, index=False)
    ops = [f"Parse World Bank API JSON ({len(rows)} records)",
           "Drop income-group/region aggregates (High income, Euro area etc.)",
           "ISO3 length check (= 3)", f"Drop rows missing {value_name}", f"{n0} → {len(df)} rows"]
    C.write_sidecar(out.name, ops, description, [f"data/raw/{fname}"], [out.name],
                    extra={"rows": len(df)})
    C.summary(df, out_name.replace(".parquet", ""))
    return df


def clean_wb_all() -> dict[str, pd.DataFrame]:
    """Clean every World Bank indicator used by the audit into processed parquets."""
    return dict(
        access=_clean_wb("wb_access_electricity.csv", "wb_access.parquet", "access_pct",
                         "Electrification rate (World Bank EG.ELC.ACCS.ZS)"),
        gdp=_clean_wb("wb_gdp_per_capita.csv", "wb_gdp.parquet", "gdp_pc_usd",
                      "GDP per capita (World Bank NY.GDP.PCAP.CD, current USD)"),
        gini=_clean_wb("wb_gini.csv", "wb_gini.parquet", "gini",
                       "Gini coefficient (World Bank SI.POV.GINI)"),
        tnd_loss=_clean_wb("wb_tnd_loss.csv", "wb_tnd_loss.parquet", "tnd_loss_pct",
                           "Transmission and distribution losses (World Bank EG.ELC.LOSS.ZS, % of output)"
                           "— the country-level empirical calibration of conceptual-ladder L4 line losses"),
    )


# ---------------------------------------------------------------- UN SDG 7.b.1
def clean_un_sdg():
    """UN SDG 7.b.1: records carry the 'Type of renewable technology' dimension (ALL/SOLAR/WIND/...).

    Returns (total_df, by_tech_df):
      total   — the per-capita total series with tech == 'ALL' (the cross-institution reconciliation master)
      by_tech — technology-disaggregated series (solar, hydro etc., for reconciling with IRENA technology layers)
    """
    rows = json.loads((RAW / "un_sdg_7b1.json").read_text(encoding="utf-8"))
    recs = []
    for r in rows:
        dims = r.get("dimensions") or {}
        recs.append({
            "m49": r.get("geoAreaCode"),
            "un_name": r.get("geoAreaName"),
            "year": int(float(r["timePeriodStart"])),
            "sdg7b1_w_per_capita": pd.to_numeric(r.get("value"), errors="coerce")
                if r.get("value") not in (None, "None") else None,
            "nature": (r.get("attributes") or {}).get("Nature"),
            "un_tech": dims.get("Type of renewable technology"),
            "reporting_type": dims.get("Reporting Type"),
        })
    df = pd.DataFrame(recs)
    df["m49"] = pd.to_numeric(df["m49"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["sdg7b1_w_per_capita"])
    # country records are flagged nature='E' (Estimated, IRENA estimate submitted) in this API view;
    # 'N' (Non-relevant) is a no-data placeholder; drop it.
    df = df[df["nature"] == "E"]
    df = df[df["m49"] < 900].pipe(lambda d: d[d["m49"] != 1])  # drop aggregate codes and World
    df = df[df["reporting_type"] == "G"]  # G = Globally monitored

    total = df[df["un_tech"] == "ALL"].reset_index(drop=True)
    total = total.drop_duplicates(subset=["m49", "year"], keep="first")
    out_t = PROC / "un_sdg7b1.parquet"
    total.to_parquet(out_t, index=False)

    by_tech = df[df["un_tech"] != "ALL"].reset_index(drop=True)
    by_tech = by_tech.drop_duplicates(subset=["m49", "year", "un_tech"], keep="first")
    out_b = PROC / "un_sdg7b1_by_tech.parquet"
    by_tech.to_parquet(out_b, index=False)

    ops = ["Parse UN SDG API JSON (44,800 records)",
           "Extract dimensions Type of renewable technology / Reporting Type",
           "Keep nature='E' (IRENA-estimated country records), reporting_type='G' (global monitoring)",
           "Drop M49 ≥ 900 regional aggregates and World; tech='ALL' is the total (deduplicated master)",
           f"→ total {len(total)} rows; by-tech {len(by_tech)} rows"]
    C.write_sidecar(out_t.name, ops, "UN SDG 7.b.1 official total series (fed by IRENA, W/person, tech=ALL)",
                    ["data/raw/un_sdg_7b1.json"], [out_t.name, out_b.name],
                    extra={"rows": len(total),
                           "source_note": "Renewable electricity generating capacity from IRENA's "
                                          "electricity capacity database; population from UN WPP "
                                          "(year-end capacity, mid-year population)"})
    C.summary(total, "un_sdg7b1")
    C.summary(by_tech, "un_sdg7b1_by_tech")
    return total


# ---------------------------------------------------------------- country reference table
def build_reference(irena24: pd.DataFrame) -> pd.DataFrame:
    """Build the country reference table (ISO3, IRENA name, region, subregion) from the 2024 extract."""
    ref = C.build_country_reference(irena24)
    ref.to_parquet(PROC / "country_reference.parquet", index=False)
    C.write_sidecar("country_reference.parquet",
                    ["Unique-ify (ISO3, M49, IRENA name, Region, Sub-region) extracted from IRENA 2024",
                     "The country-key reference for all cross-source joins"],
                    "Country reference table", ["data/raw/IRENA_Stats_extract_2024_H2.xlsx"],
                    ["country_reference.parquet"], extra={"rows": len(ref)})
    C.summary(ref, "country_reference")
    return ref


# ---------------------------------------------------------------- off-grid authoritative panel
def build_offgrid_renewable_panel() -> pd.DataFrame:
    """Build the canonical panel from the dedicated off-grid extract."""
    src = RAW / "irena_offgrid_extract_2024.xlsx"
    raw = pd.read_excel(src, sheet_name="data")
    d = raw[(raw["DataType"] == "ELECCAP") & (raw["Unit"] == "MW")].copy()
    d = d[~d["Technology"].str.startswith(
        ("Other off-grid solar PV (of which", "Solar pumps (public water supply)",
         "Solar pumps (agriculture)"), na=False)]
    d = d[~d["Technology"].isin(C.OFFGRID_EXTRACT_EXCLUDE)]
    d = d[d["Technology"].isin(C.OFFGRID_EXTRACT_TECH_FAMILY)].copy()
    d["technology_leaf"] = d["Technology"]
    d["tech_family"] = d["Technology"].map(C.OFFGRID_EXTRACT_TECH_FAMILY)
    d = d.rename(columns={"ISO Code": "iso3", "Year": "year", "Value": "capacity_mw"})
    d["capacity_mw"] = pd.to_numeric(d["capacity_mw"], errors="coerce")
    invalid = d[d["capacity_mw"].isna() | (d["capacity_mw"] < 0)].copy()
    if len(invalid):
        invalid["exclusion_reason"] = np.where(
            invalid["capacity_mw"].isna(), "missing_value", "negative_value")
        invalid[["iso3", "year", "technology_leaf", "capacity_mw", "exclusion_reason"]].to_csv(
            PROC / "offgrid_renewable_capacity_excluded.csv", index=False)
    d = d[d["capacity_mw"].notna() & (d["capacity_mw"] >= 0)].copy()
    panel = (d.groupby(["iso3", "year", "technology_leaf", "tech_family"],
                       as_index=False, dropna=False)
             .agg(capacity_mw=("capacity_mw", "sum")))
    panel["generation_gwh"] = np.nan
    panel["energy_scope"] = "renewable"
    panel["grid_scope"] = "off_grid"
    panel["stock_type"] = "reported_gross"
    panel["source_vintage"] = "IRENA Off-grid Renewable Energy Statistics 2024"
    panel["included_in_total"] = True
    out = PROC / "offgrid_renewable_capacity_panel.parquet"
    panel.to_parquet(out, index=False)
    C.write_sidecar(
        out.name,
        ["Read the IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract",
         "Keep only ELECCAP/MW and renewable electricity technology leaf nodes",
         "Exclude parent totals, of-which subclasses, solar cookers and ethanol cookers",
         "Move missing and negative capacities out of the authoritative panel into offgrid_renewable_capacity_excluded.csv; true zeros stay",
         "Capacity uniformly MW; generation is provided separately by the generic statistics extract"],
        "Authoritative off-grid renewable capacity panel (dedicated-extract leaf nodes)",
        ["data/raw/irena_offgrid_extract_2024.xlsx"], [out.name],
        extra={"rows": len(panel), "years": "2000–2023",
               "energy_scope": "renewable", "grid_scope": "off_grid",
               "stock_type": "reported_gross"})
    C.summary(panel, out.name.replace(".parquet", ""))
    return panel


# ---------------------------------------------------------------- off-grid master table
def build_offgrid_master(irena24: pd.DataFrame, ref: pd.DataFrame,
                         owid: dict, wb: dict, un: pd.DataFrame) -> pd.DataFrame:
    """Country-year master built only from the canonical off-grid RE panel."""
    panel = build_offgrid_renewable_panel()
    ops = [
        "Aggregate offgrid_renewable_capacity_panel.parquet by (iso3, year)",
        "Capacity/generation column names explicitly carry the renewable and offgrid scopes",
        "Left-join population, electrification rate, GDP, Gini and the UN total-renewable SDG 7.b.1",
        "Missing stays NaN; off-grid capacity is never added to total-renewable capacity",
    ]
    agg = (panel.groupby(["iso3", "year"], as_index=False)
             .agg(offgrid_renewable_capacity_mw=("capacity_mw", "sum")))
    gen = (C.filter_offgrid_renewable(irena24)
           .groupby(["iso3", "year"], as_index=False)
           .agg(offgrid_renewable_generation_gwh=("generation_gwh", "sum")))
    agg = agg.merge(gen, on=["iso3", "year"], how="left")
    agg = agg.merge(ref[["iso3", "irena_name", "region", "sub_region", "m49"]],
                    on="iso3", how="left")
    agg = agg.merge(owid["pop"][["iso3", "year", "Population"]], on=["iso3", "year"], how="left")
    agg = agg.merge(owid["access"][["iso3", "year", "access_pct"]], on=["iso3", "year"], how="left")
    agg = agg.merge(wb["gdp"][["iso3", "year", "gdp_pc_usd"]], on=["iso3", "year"], how="left")
    agg = agg.merge(wb["gini"][["iso3", "year", "gini"]], on=["iso3", "year"], how="left")
    agg = agg.merge(
        un[["m49", "year", "sdg7b1_w_per_capita"]].rename(
            columns={"sdg7b1_w_per_capita": "total_renewable_capacity_w_per_capita"}),
        on=["m49", "year"], how="left")
    # UN 7.b.1 is the total-renewable construct; the off-grid sub-indicator is named separately and must not be added.
    agg["pop_million"] = agg["Population"] / 1e6
    agg["offgrid_renewable_w_per_capita"] = C.mw_to_w_per_capita(
        agg["offgrid_renewable_capacity_mw"], agg["Population"])
    agg = agg.sort_values(["iso3", "year"]).reset_index(drop=True)
    out = PROC / "offgrid_master.parquet"
    agg.to_parquet(out, index=False)
    C.write_sidecar(out.name, ops,
                    "Off-grid renewable electricity country–year master table (the single authoritative aggregation scope)",
                    ["offgrid_renewable_capacity_panel.parquet", "irena_2024_clean.parquet",
                     "owid_population.parquet", "owid_access.parquet", "wb_gdp.parquet",
                     "wb_gini.parquet", "un_sdg7b1.parquet"], [out.name], extra={"rows": len(agg)})
    C.summary(agg, "offgrid_master")
    return agg


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the full cleaning stage: IRENA extracts, OWID and World Bank series, country reference."""
    print("=" * 78)
    print("OffGrid-SDG7 · 02_clean — data cleaning starting")
    print("=" * 78)
    irena24 = clean_irena_2024()
    irena21 = clean_irena_2021()
    ref = build_reference(irena24)
    owid = clean_owid_all()
    wb = clean_wb_all()
    un = clean_un_sdg()
    print("\n" + "-" * 78)
    build_offgrid_master(irena24, ref, owid, wb, un)
    print("\n" + "=" * 78)
    print("Cleaning complete. Products in data/processed/ (each .parquet has a same-named .json sidecar)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
