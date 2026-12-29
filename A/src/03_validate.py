#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_validate.py — OffGrid-SDG7 five-layer validation engine (v1 §3.2; deepened per v2 §1.4/§5.2)
========================================================================
Runs the five-layer validation over the unified long tables in data/processed/. Every flagged cell gets a technical attribution
(scope difference / technology misclassification / questionnaire non-reporting / physical impossibility / revision or anomaly) rather than a silent drop.

The five layers (v1 §3.2)
-------------------
L1 types            capacity positive, year an integer, country in the reference table
L2 cross-table      country-year-technology alignment of capacity and generation tables; components sum to total (v2 §1.4 constraint graph)
L3 cross-source     IRENA installations vs OWID (IRENA construct) solar installations; relative difference > 5% → suspicious
L4 physics          capacity factor ∈ (0, 0.95]; generation ≤ capacity × 8760 h; off-grid ≤ total capacity
L5 one-sided logic  capacity cliff → revision_flag (separating revision from error); Benford forensics (v2 §5.2b)

Outputs
----
tables/validation_flags.csv     one row per flagged cell + attribution category + attribution reason
tables/validation_summary.csv   flag counts per layer
tables/constraint_violations.csv summation-identity constraint violations (v2 §1.4 phase A)
tables/benford_test.csv         per-country first-digit Benford test (chi2, p-value)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PROCESSED = C.PROCESSED
TABLES = C.TABLES


# ---------------------------------------------------------------- L1 types
def layer1_type(df: pd.DataFrame, include_offgrid: bool = True) -> pd.DataFrame:
    """Capacity non-negative and finite, year an integer, ISO3 in the reference table. Zero is legitimate (reported as zero); negative is not."""
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")
    valid_iso3 = set(ref["iso3"])

    n_before = len(df)
    flags = []
    capacity_scope = pd.Series(True, index=df.index)
    if not include_offgrid:
        capacity_scope = df["producer_type"].ne("Off-grid electricity")
    capacity_values = df["capacity_mw"].where(capacity_scope)
    mask_neg = (capacity_values < 0) & capacity_values.notna()
    mask_huge = capacity_values > 5e6  # a single country-technology > 5 million MW (the magnitude of the world total) is a type error
    bad_iso = ~df["iso3"].isin(valid_iso3)
    bad_year = df["year"].isna() | (df["year"] < 1990) | (df["year"] > 2030)

    out = df.copy()
    out["flag_type"] = ""
    out.loc[mask_neg, "flag_type"] = "negative_capacity"
    out.loc[mask_huge, "flag_type"] = "implausible_magnitude"
    out.loc[bad_iso, "flag_type"] = "unknown_iso3"
    out.loc[bad_year, "flag_type"] = "invalid_year"

    for mask, code, reason in [
        (mask_neg, "negative_capacity", "negative capacity: physically meaningless, suspected sign-entry error"),
        (mask_huge, "implausible_magnitude", "single country-technology capacity exceeds the world-total magnitude: suspected unit error (GW/unconverted)"),
        (bad_iso, "unknown_iso3", "ISO3 not in the IRENA 2024 reference table: suspected country-code mismatch"),
        (bad_year, "invalid_year", "year missing or outside [1990, 2030]: type error"),
    ]:
        if mask.any():
            sub = out.loc[mask, ["iso3", "irena_name", "year", "technology",
                                 "producer_type", "capacity_mw"]].copy()
            sub["layer"] = "L1_type"
            sub["code"] = code
            sub["reason"] = reason
            flags.append(sub)
    return out, pd.concat(flags, ignore_index=True) if flags else _empty_flags()


# ---------------------------------------------------------------- L2 cross-table consistency (constraint graph)
def layer2_cross_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Constraint graph (v2 §1.4 phase A): component generation/capacity detail vs the SDG 7.b.1 published values embedded in the extract file.

    The extract's sdg7b1_w_per_capita is stored by (iso3, year, technology) in 'All types' rows
    (W/person, decomposed by technology; summing gives the country's total renewable per-capita capacity).
    Constraint: Σ detail capacity / population × 1e6 ≈ Σ published values (residual > 2% = inconsistent).
    """
    pop = pd.read_parquet(PROCESSED / "owid_population.parquet").rename(
        columns={"Population": "pop"})[["iso3", "year", "pop"]]

    pub = (df[df["sdg7b1_w_per_capita"].notna()]
           .groupby(["iso3", "year"])["sdg7b1_w_per_capita"].sum()
           .rename("b1_published_wc"))
    det = (df[(df["re_flag"] == C.RE_GROUP) &
              (df["producer_type"].isin(["On-grid electricity", "Off-grid electricity"]))]
           .groupby(["iso3", "year"])["capacity_mw"].sum().rename("cap_detail_mw"))
    chk = (pd.concat([det, pub], axis=1)
           .merge(pop, left_index=True, right_on=["iso3", "year"], how="inner")
           .dropna(subset=["cap_detail_mw", "b1_published_wc"]))
    chk["b1_detail_wc"] = chk["cap_detail_mw"] * 1e6 / chk["pop"]
    chk["rel_diff"] = (chk["b1_detail_wc"] - chk["b1_published_wc"]) / \
        chk[["b1_detail_wc", "b1_published_wc"]].max(axis=1)
    # country-years where published is all zero but detail > 0 (outside 7.b.1 maintenance scope) are classified separately
    pub_zero = chk["b1_published_wc"] == 0
    big = (chk["rel_diff"].abs() > 0.02) & ~pub_zero

    flags = []
    if big.any():
        v = chk[big].merge(_ref_names(), on="iso3", how="left")
        f = v[["iso3", "irena_name", "year"]].copy()
        f["technology"] = "TOTAL_RE"
        f["producer_type"] = "All types"
        f["capacity_mw"] = v["cap_detail_mw"].values
        f["evidence"] = v["rel_diff"].values
        f["layer"] = "L2_cross_table"
        f["code"] = "sdg7b1_sum_mismatch"
        f["reason"] = ("SDG 7.b.1 recomputed from component capacities differs from the file's published value by "
                       + (v["rel_diff"].abs() * 100).round(1).astype(str)
                        + "% (>2%): component and published scopes disagree; the published series likely lags detail revisions"
                       ).tolist()
        flags.append(f)
    if pub_zero.any() & ((chk["cap_detail_mw"] > 0) & pub_zero).any():
        v = chk[pub_zero & (chk["cap_detail_mw"] > 0)].merge(_ref_names(), on="iso3", how="left")
        f = v[["iso3", "irena_name", "year"]].copy()
        f["technology"] = "TOTAL_RE"
        f["producer_type"] = "All types"
        f["capacity_mw"] = v["cap_detail_mw"].values
        f["evidence"] = v["b1_detail_wc"].values
        f["layer"] = "L2_cross_table"
        f["code"] = "sdg7b1_zero_but_detail_positive"
        f["reason"] = ("detail capacity > 0 but the SDG 7.b.1 published value = 0: this country-year is outside the 7.b.1 published-series coverage"
                       "(the official 7.b.1 scope covers developing countries only); flagged as a scope difference, not an error")
        flags.append(f)

    out = df.copy()
    bad_keys = set(zip(chk.loc[big, "iso3"], chk.loc[big, "year"].astype(int)))
    out["flag_sdg7b1_mismatch"] = [ (i, int(y)) in bad_keys
                                    for i, y in zip(out["iso3"], out["year"]) ]
    return out, (pd.concat(flags, ignore_index=True) if flags else _empty_flags())


# ---------------------------------------------------------------- L3 cross-source comparison
def layer3_cross_source(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IRENA 2024 total solar PV installations (on+off grid) vs OWID (IRENA construct) solar installations.

    The two sources are same-progeny (OWID's solar installation data source is the IRENA Renewable Capacity Statistics),
    but snapshots/revisions differ; a >5% difference = version-drift evidence (the v2 §1.4 common-ancestor empirics).
    """
    irena = (df[df["technology"] == "Solar photovoltaic"]
             .groupby(["iso3", "year"])["capacity_mw"].sum().rename("cap_irena_mw")
             / 1000.0)  # → GW
    owid = pd.read_parquet(PROCESSED / "owid_solar_capacity.parquet")
    owid = owid.rename(columns={"solar_gw": "cap_owid_gw"})
    m = pd.concat([irena, owid.set_index(["iso3", "year"])["cap_owid_gw"]], axis=1).dropna()
    m = m[(m["cap_irena_mw"] > 0.001) & (m["cap_owid_gw"] > 0.001)]
    m["rel_diff"] = (m["cap_irena_mw"] - m["cap_owid_gw"]) / \
        m[["cap_irena_mw", "cap_owid_gw"]].max(axis=1)

    flags = []
    susp = m[np.abs(m["rel_diff"]) > 0.05].reset_index()
    if len(susp):
        f = susp.merge(_ref_names(), on="iso3", how="left").copy()
        f["technology"] = "Solar photovoltaic"
        f["producer_type"] = "on+off grid total (IRENA) vs OWID (IRENA construct)"
        f["capacity_mw"] = f["cap_irena_mw"] * 1000
        f["evidence"] = f["rel_diff"].values
        f["layer"] = "L3_cross_source"
        f["code"] = "source_discrepancy"
        f["reason"] = ("IRENA 2024 extract " + f["cap_irena_mw"].round(2).astype(str)
                        + " GW vs OWID (IRENA construct) " + f["cap_owid_gw"].round(2).astype(str)
                        + " GW, relative difference " + (f["rel_diff"] * 100).round(1).astype(str)
                        + "% (>5%): the two databases share the same source (IRENA) but differ in snapshot version — the difference measures"
                         "version drift, not an independent-scope difference (v2 §1.4 same-progeny warning)").tolist()
        flags.append(f[["iso3", "irena_name", "year", "technology", "producer_type",
                        "capacity_mw", "layer", "code", "reason", "evidence"]])
    out = df.copy()
    susp_idx = m.index[np.abs(m["rel_diff"]) > 0.05]
    bad_pairs = {(iso, int(yr)) for iso, yr in susp_idx}
    pair_col = [(i, int(y)) for i, y in zip(out["iso3"], out["year"])]
    out["flag_source_discrepancy"] = [(p in bad_pairs) and (t == "Solar photovoltaic")
                                      for p, t in zip(pair_col, out["technology"])]
    return out, (pd.concat(flags, ignore_index=True) if flags else _empty_flags())


# ---------------------------------------------------------------- L4 physical constraints
def layer4_physical(df: pd.DataFrame, check_offgrid_share: bool = True,
                    include_offgrid: bool = True) -> pd.DataFrame:
    """Capacity-factor physical bounds (v1 §3.2 layer 4 + v2 §2.7).

    CF = generation_gwh / (capacity_mw × 8760); valid range (0, 0.95].
    Additional: generation with no capacity → sourceless generation; off-grid share > 50% → soft suspicion (informational).
    """
    out = df.copy().sort_values(
        ["iso3", "technology", "producer_type", "year"]).reset_index(drop=True)
    capacity_values = out["capacity_mw"]
    if not include_offgrid:
        capacity_values = capacity_values.where(out["producer_type"].ne("Off-grid electricity"))
    out["_capacity_for_check"] = capacity_values
    prev_cap = out.groupby(["iso3", "technology", "producer_type"])[
        "_capacity_for_check"].shift(1)
    out["average_capacity_mw"] = (
        (out["_capacity_for_check"] + prev_cap) / 2.0).fillna(out["_capacity_for_check"])
    out = out.drop(columns="_capacity_for_check")
    out["capacity_basis"] = np.where(
        prev_cap.notna(), "two_year_average", "year_end_fallback")
    # CF = generation (MWh) / (average capacity (MW) × 8760 h); generation_gwh × 1000 → MWh
    out["capacity_factor"] = np.where(
        (out["average_capacity_mw"].fillna(0) > 0),
        out["generation_gwh"] * 1000.0 /
        (out["average_capacity_mw"] * C.HOURS_PER_YEAR), np.nan)

    flags = []
    capacity_scope = pd.Series(True, index=out.index)
    if not include_offgrid:
        capacity_scope = out["producer_type"].ne("Off-grid electricity")
    has_gen = out["generation_gwh"].notna() & (out["generation_gwh"] > 0) & capacity_scope
    has_cap = (out["average_capacity_mw"].fillna(0) > 0) & capacity_scope
    cf_imp = has_gen & has_cap & (out["capacity_factor"] > C.CF_UPPER_BOUND)
    zero_gen = out["generation_gwh"].notna() & (out["generation_gwh"] <= 0) & has_cap
    if cf_imp.any():
        sub = out.loc[cf_imp, ["iso3", "irena_name", "year", "technology",
                               "producer_type", "capacity_mw", "capacity_factor"]].copy()
        sub["layer"] = "L4_physical"
        sub["code"] = "physical_impossible"
        sub["reason"] = ("capacity factor " + sub["capacity_factor"].round(3).astype(str)
                          + " exceeds the physical ceiling 0.95 (two-year average capacity, first-year fallback to end-of-year):"
                           "generation/capacity scope mismatch, technology misclassification or data error").tolist()
        flags.append(sub.rename(columns={"capacity_factor": "evidence"}))
    if zero_gen.any():
        sub = out.loc[zero_gen, ["iso3", "irena_name", "year", "technology",
                                 "producer_type", "capacity_mw", "generation_gwh"]].copy()
        sub["layer"] = "L4_physical"
        sub["code"] = "zero_or_negative_generation"
        sub["reason"] = ("capacity > 0 but generation ≤ 0: suspected zero-generation reporting error, a scope without generation, or unregistered retirement")
        flags.append(sub.rename(columns={"generation_gwh": "evidence"}))

    no_cap = has_gen & (out["average_capacity_mw"].fillna(0) == 0)
    if no_cap.any():
        sub = out.loc[no_cap, ["iso3", "irena_name", "year", "technology",
                               "producer_type", "capacity_mw", "generation_gwh"]].copy()
        sub["layer"] = "L4_physical"
        sub["code"] = "generation_without_capacity"
        sub["reason"] = "generation > 0 but capacity is 0/missing: missing installation row or unit-scope mismatch"
        flags.append(sub.rename(columns={"generation_gwh": "evidence"}))

    # Off-grid share soft check: canonical off-grid panel + generic on-grid total RE.
    if check_offgrid_share:
        tot_all = out[out["re_flag"] == C.RE_GROUP].groupby(["iso3", "year"])["capacity_mw"].sum().rename("cap_nation")
        off_sum = (out[(out["producer_type"] == "Off-grid electricity") &
                       (out["re_flag"] == C.RE_GROUP) &
                       C.renewable_leaf_mask(out)]
                   .groupby(["iso3", "year"])["capacity_mw"].sum().rename("cap_off"))
        share = pd.concat([off_sum, tot_all], axis=1).dropna()
        share = share[share["cap_nation"] > 0]
        share["offgrid_share"] = share["cap_off"] / share["cap_nation"]
        high = share[share["offgrid_share"] > 0.5]
        if len(high):
            v = high.reset_index().merge(_ref_names(), on="iso3", how="left")
            f = v[["iso3", "irena_name", "year"]].copy()
            f["technology"] = "TOTAL_OFFGRID"
            f["producer_type"] = "Off-grid electricity"
            f["capacity_mw"] = v["cap_off"].values
            f["evidence"] = v["offgrid_share"].values
            f["layer"] = "L4_physical"
            f["code"] = "offgrid_share_high"
            f["reason"] = ("off-grid installations are " + (v["offgrid_share"] * 100).round(1).astype(str)
                            + "% of the national total (>50%): physically possible but rare (small countries without a dominant grid), soft flag"
                             "for manual review").tolist()
            flags.append(f)

    flag_idx = cf_imp | no_cap | zero_gen
    out["flag_physical"] = flag_idx.values
    return out, (pd.concat(flags, ignore_index=True) if flags else _empty_flags())


# ---------------------------------------------------------------- L5 one-sided logic + Benford
def layer5_logic(df: pd.DataFrame, include_offgrid: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Capacity cliffs/surges → revision_flag (separating real retirement from statistical revision); Benford forensics."""
    out = df.copy()
    if include_offgrid:
        d = out[(out["producer_type"] == "Off-grid electricity")
                & (out["re_flag"] == C.RE_GROUP)
                & C.renewable_leaf_mask(out)].sort_values(["iso3", "year"])
    else:
        d = out.iloc[0:0].copy()
    d["yoy"] = d.groupby(["iso3", "technology"])["capacity_mw"].pct_change()
    d["yoy"] = d["yoy"].replace([np.inf, -np.inf], np.nan)
    # Thresholds (v2 §5.3 pulse detection): absolute change within one year > 50% with a non-zero start
    cliff = d["yoy"].abs() > 0.5

    flags = []
    if cliff.any():
        sub = d.loc[cliff, ["iso3", "irena_name", "year", "technology",
                            "producer_type", "capacity_mw", "yoy"]].copy()
        sub["layer"] = "L5_logic"
        sub["code"] = "revision_or_pulse"
        sub["reason"] = ("off-grid capacity annual change " + (sub["yoy"] * 100).round(0).astype(str)
                          + "% (|Δ|>50%): could be a methodological adjustment, a scope change"
                           "(revision) or a one-off pulse (v2 §5.3); needs breakpoint detection (layer 04) for attribution").tolist()
        flags.append(sub.rename(columns={"yoy": "evidence"}))

    out = out.merge(d[["iso3", "year", "technology", "producer_type", "yoy"]],
                    on=["iso3", "year", "technology", "producer_type"], how="left")
    cliff_keys = set(zip(d.loc[cliff, "iso3"], d.loc[cliff, "year"],
                         d.loc[cliff, "technology"], d.loc[cliff, "producer_type"]))
    key_tuples = list(zip(out["iso3"], out["year"].astype("object"),
                          out["technology"], out["producer_type"]))
    out["flag_revision"] = [k in cliff_keys for k in key_tuples]
    return out, (pd.concat(flags, ignore_index=True) if flags else _empty_flags())


def benford_foresic(df: pd.DataFrame) -> pd.DataFrame:
    """Benford first-digit test (v2 §5.2b): first-digit distribution of each country's off-grid capacity series vs Benford's law."""
    benford_p = np.array([np.log10(1 + 1 / d) for d in range(1, 10)])
    off = df[(df["producer_type"] == "Off-grid electricity")
             & (df["re_flag"] == C.RE_GROUP)
             & C.renewable_leaf_mask(df)
             & (df["capacity_mw"].fillna(0) > 0)]
    rows = []
    for iso3, g in off.groupby("iso3"):
        vals = g["capacity_mw"].dropna()
        vals = vals[vals > 0]
        if len(vals) < 30:  # minimum sample size
            continue
        digits = np.floor(np.log10(vals)).astype(int)
        first = (vals / 10.0 ** digits).astype(int)
        counts = np.bincount(first, minlength=10)[1:10]
        if counts.sum() == 0:
            continue
        freq = counts / counts.sum()
        chi2, p = stats.chisquare(counts, f_exp=benford_p * counts.sum())
        rows.append({"iso3": iso3, "n": int(counts.sum()),
                     "chi2": chi2, "p_value": p,
                     "deviation": float(np.abs(freq - benford_p).max()),
                     "verdict": "consistent" if p > 0.05 else "deviates"})
    res = pd.DataFrame(rows, columns=["iso3", "n", "chi2", "p_value",
                                      "deviation", "verdict"])
    if len(res):
        res = res.merge(_ref_names(), on="iso3", how="left")
    return res.sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------- helpers
def _empty_flags() -> pd.DataFrame:
    """Return an empty validation-flags frame with the canonical column set."""
    return pd.DataFrame(columns=["iso3", "irena_name", "year", "technology",
                                 "producer_type", "capacity_mw", "layer", "code", "reason"])


_ref_cache: pd.DataFrame | None = None


def _ref_names() -> pd.DataFrame:
    """Return the cached country reference mapping (IRENA name to ISO3/region)."""
    global _ref_cache
    if _ref_cache is None:
        _ref_cache = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name"]]
    return _ref_cache


# ---------------------------------------------------------------- off-grid authoritative panel validation
def _canonical_offgrid_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Restrict the panel to canonical off-grid electricity leaf rows with region labels."""
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[
        ["iso3", "irena_name", "region"]]
    off = panel.merge(ref, on="iso3", how="left")
    off["technology"] = off["technology_leaf"]
    off["sub_tech"] = off["technology_leaf"]
    off["producer_type"] = "Off-grid electricity"
    off["re_flag"] = C.RE_GROUP
    off["sdg7b1_w_per_capita"] = np.nan
    off["validation_scope"] = C.OFFGRID_PANEL_SCOPE
    return off


def _canonical_offgrid_generation(panel: pd.DataFrame, generic: pd.DataFrame) -> pd.DataFrame:
    """Join the off-grid panel with the generic mirror on country-year-family for cross checks."""
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[
        ["iso3", "irena_name", "region"]]
    gen = generic[(generic["producer_type"] == "Off-grid electricity")
                  & (generic["re_flag"] == C.RE_GROUP)
                  & C.renewable_leaf_mask(generic)]
    gen = (gen.groupby(["iso3", "year", "tech_family"], as_index=False)
           .agg(generation_gwh=("generation_gwh", lambda s: s.sum(min_count=1))))
    cap = (panel.groupby(["iso3", "year", "tech_family"], as_index=False)
           .agg(capacity_mw=("capacity_mw", "sum")))
    off = cap.merge(gen, on=["iso3", "year", "tech_family"], how="left")
    off = off.merge(ref, on="iso3", how="left")
    off["technology"] = off["tech_family"]
    off["sub_tech"] = off["tech_family"]
    off["producer_type"] = "Off-grid electricity"
    off["re_flag"] = C.RE_GROUP
    off["sdg7b1_w_per_capita"] = np.nan
    off["validation_scope"] = C.OFFGRID_PANEL_SCOPE
    return off


def validate_offgrid_capacity(panel: pd.DataFrame, generic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate off-grid capacity only from the canonical panel.

    Generic IRENA rows contribute generation and the on-grid component of the
    total-renewable denominator; they never supply off-grid capacity.
    """
    off = _canonical_offgrid_frame(panel)
    off, f1 = layer1_type(off)
    off, f5 = layer5_logic(off)
    gen = _canonical_offgrid_generation(panel, generic)
    gen, f4 = layer4_physical(gen, check_offgrid_share=False, include_offgrid=True)

    off_year = C.offgrid_country_year(panel)
    on = generic[(generic["producer_type"] == "On-grid electricity")
                 & (generic["re_flag"] == C.RE_GROUP)
                 & C.renewable_leaf_mask(generic)]
    on_year = (on.groupby(["iso3", "year"], as_index=False)
               .agg(on_grid_capacity_mw=("capacity_mw", "sum")))
    share = off_year.merge(on_year, on=["iso3", "year"], how="left")
    share["total_capacity_mw"] = (
        share["offgrid_renewable_capacity_mw"] + share["on_grid_capacity_mw"].fillna(0.0))
    share = share[share["total_capacity_mw"] > 0].copy()
    share["offgrid_share"] = share["offgrid_renewable_capacity_mw"] / share["total_capacity_mw"]
    high = share[share["offgrid_share"] > 0.5].copy()
    if len(high):
        high = high.merge(_ref_names(), on="iso3", how="left")
        high["technology"] = "TOTAL_OFFGRID"
        high["producer_type"] = "Off-grid electricity"
        high["capacity_mw"] = high["offgrid_renewable_capacity_mw"]
        high["evidence"] = high["offgrid_share"]
        high["layer"] = "L4_physical"
        high["code"] = "offgrid_share_high"
        high["reason"] = ("off-grid installations are "
                          + (high["offgrid_share"] * 100).round(1).astype(str)
                           + "% of national total renewable installations (>50%): soft flag, manual review needed with country size and scope in view")
        f4 = pd.concat([f4, high], ignore_index=True)

    flags = pd.concat([f1, f4, f5], ignore_index=True)
    if len(flags):
        flags["validation_scope"] = C.OFFGRID_PANEL_SCOPE
    else:
        flags["validation_scope"] = pd.Series(dtype=str)
    flags = flags[["layer", "code", "iso3", "irena_name", "year", "technology",
                   "producer_type", "capacity_mw", "evidence", "reason", "validation_scope"]]

    validated = off.copy()
    validated = validated.merge(
        gen[["iso3", "year", "tech_family", "flag_physical"]]
        .rename(columns={"tech_family": "technology"})
        .drop_duplicates(["iso3", "year", "technology"]),
        on=["iso3", "year", "technology"], how="left")
    validated["flag_revision"] = validated["flag_revision"].fillna(False).astype(bool)
    validated["flag_physical"] = validated["flag_physical"].fillna(False).astype(bool)
    high_keys = set(zip(high["iso3"], high["year"].astype(int))) if len(high) else set()
    validated["flag_offgrid_share_high"] = [
        (iso, int(year)) in high_keys for iso, year in zip(validated["iso3"], validated["year"])]
    return validated, flags, gen


# ---------------------------------------------------------------- main
def validate() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the five-layer validation: types/units, coverage, physics, stock logic, version completeness."""
    generic = pd.read_parquet(PROCESSED / C.GENERIC_IRENA_FILENAME)
    panel = C.load_offgrid_panel()
    print("=" * 78)
    print("OffGrid-SDG7 · 03_validate — five-layer validation starting")
    print("=" * 78)
    all_flags = []
    df, f1 = layer1_type(generic, include_offgrid=False)
    all_flags.append(f1); print(f"  L1 types            : {len(f1)} flags (off-grid capacity via the authoritative panel)")
    df, f2 = layer2_cross_table(df)
    all_flags.append(f2); print(f"  L2 cross-table      : {len(f2)} flags (total-renewable/SDG scope)")
    df, f3 = layer3_cross_source(df)
    all_flags.append(f3); print(f"  L3 cross-source     : {len(f3)} flags (total-renewable scope)")
    df, f4 = layer4_physical(df, check_offgrid_share=False, include_offgrid=False)
    all_flags.append(f4); print(f"  L4 physics          : {len(f4)} flags (generation/on-grid capacity)")
    df, f5 = layer5_logic(df, include_offgrid=False)
    all_flags.append(f5); print(f"  L5 one-sided logic  : {len(f5)} flags (off-grid logic via the authoritative panel)")

    off_validated, off_flags, _ = validate_offgrid_capacity(panel, generic)
    all_flags.append(off_flags)
    print(f"  Off-grid panel validation: {len(off_flags)} flags (L1/L4/L5)")

    generic_flags = pd.concat([f for f in all_flags[:-1] if len(f)], ignore_index=True)
    if len(generic_flags):
        generic_flags["validation_scope"] = C.GENERIC_IRENA_SCOPE
    else:
        generic_flags["validation_scope"] = pd.Series(dtype=str)
    flags = pd.concat([generic_flags, off_flags], ignore_index=True)
    flag_cols = ["layer", "code", "iso3", "irena_name", "year", "technology",
                 "producer_type", "capacity_mw", "evidence", "reason", "validation_scope"]
    flags = flags.reindex(columns=flag_cols)
    flags.to_csv(TABLES / "validation_flags.csv", index=False)
    off_flags.to_csv(TABLES / "offgrid_validation_flags.csv", index=False)

    summ = (flags.groupby(["validation_scope", "layer", "code"]).size().rename("n_flags")
            .reset_index().sort_values(["validation_scope", "layer", "n_flags"],
                                       ascending=[True, True, False]))
    summ.to_csv(TABLES / "validation_summary.csv", index=False)
    print("\n  Validation summary:")
    for _, r in summ.iterrows():
        print(f"    {r['validation_scope'][:18]:18s} {r['layer']:18s} {r['code']:24s} {int(r['n_flags'])}")
    print(f"  Total {len(flags)} flagged cells (all with technical attribution, none deleted)")

    bf = benford_foresic(off_validated)
    bf.to_csv(TABLES / "benford_test.csv", index=False)
    print(f"\n  Benford forensics: {len(bf)} countries testable (n ≥ 30), "
          f"{int((bf['verdict'] == 'deviates').sum())} countries with first-digit distributions deviating significantly (p<0.05)")

    df.to_parquet(PROCESSED / "irena_2024_validated.parquet", index=False)
    off_validated.to_parquet(PROCESSED / "offgrid_renewable_capacity_validated.parquet", index=False)
    C.write_sidecar("irena_2024_validated.parquet",
                    ["Five-layer validation (L1 types / L2 cross-table+summation / L3 cross-source / L4 physics / L5 logic)",
                     "generic IRENA is used only for generation, total renewable, SDG 7.b.1 and cross-source audit",
                     "off-grid capacity validation reads offgrid_renewable_capacity_panel.parquet separately",
                     "all flags are kept as in-row boolean columns; details in tables/validation_flags.csv",
                     "Benford forensics results in tables/benford_test.csv"],
                    "IRENA 2024 generic validated long table (generation/total-renewable/SDG scopes)",
                    [C.GENERIC_IRENA_FILENAME, C.OFFGRID_PANEL_FILENAME],
                    ["irena_2024_validated.parquet", "offgrid_validation_flags.csv"],
                    extra={"rows": len(df), "n_flags": int(len(flags)),
                           "generic_scope": C.GENERIC_IRENA_SCOPE,
                           "offgrid_scope": C.OFFGRID_PANEL_SCOPE})
    C.write_sidecar("offgrid_renewable_capacity_validated.parquet",
                    ["Off-grid capacity L1/L5 and Benford use the authoritative panel only",
                     "off-grid generation physics checks use authoritative-panel capacity + generic IRENA generation",
                     "the off-grid share uses authoritative off-grid capacity + generic on-grid total renewable capacity"],
                    "Off-grid renewable capacity authoritative-panel validation results",
                    [C.OFFGRID_PANEL_FILENAME, C.GENERIC_IRENA_FILENAME],
                    ["offgrid_renewable_capacity_validated.parquet", "offgrid_validation_flags.csv"],
                    extra={"rows": len(off_validated), "n_flags": int(len(off_flags))})
    print("=" * 78)
    return df, flags


if __name__ == "__main__":
    validate()
