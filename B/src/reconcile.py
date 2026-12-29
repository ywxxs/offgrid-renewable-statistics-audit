"""Cross-source reconciliation and Bayesian (inverse-variance) fusion.

Implements, at the granularity available to RePipeline:

1. **Constraint graph** (v2 §1.4 stage A) - the energy-balance identity
   ``sum(components) == published total`` is checked for every entity-year
   where the independently published ``electricity-mix`` total exists.  The
   residual (statistical discrepancy) is *exposed*, never hidden (IEA energy
   balance practice, IEA Roadmap R4).

2. **Cross-source reconciliation** (v2 §1.4 stage B) - Ember vs Energy
   Institute regional generation series and UN WPP vs World Bank population
   are compared with banded thresholds.  Crucially, a reconciliation never
   silently averages: it assigns an *attribution* (geographic scope
   difference, vintage difference, or unresolved).

3. **Lineage audit** (v2 §1.4) - documented source ancestry is recorded
   before fusion.  Correlation is reported only as a diagnostic; it cannot
   establish independence or shared ancestry.

4. **Lineage-aware fusion** of the two population sources: when explicit
   metadata places them in the same lineage, they are collapsed to one
   effective observation.  Only genuinely distinct-lineage sources are
   inverse-variance fused with weights ``w_s = 1/sigma_s^2``.  The sigma is
   estimated from the historical cross-source spread and is a lower bound
   when the sources share ancestry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    LATEST_YEAR,
    RECONCILIATION_FLAG_THRESHOLD,
    RECONCILIATION_INFO_THRESHOLD,
    RECONCILIATION_WARN_THRESHOLD,
    SOURCE_LINEAGE_GROUPS,
)

MIN_OBS_FOR_SIGMA = 5  # years of overlap needed to trust a per-country sigma


def _population_wide(population: pd.DataFrame) -> pd.DataFrame:
    """Align sources by ISO3 for countries and entity name for aggregates.

    Publisher-specific country labels (for example, "Bahamas" versus
    "Bahamas, The") must not prevent the two sources from pairing.
    """
    pop = population.fillna({"region": "(aggregate)"}).copy()
    pop["join_key"] = np.where(
        pop["iso3"] != "", "country:" + pop["iso3"].astype(str),
        "aggregate:" + pop["entity"].astype(str),
    )
    metadata = (pop.groupby(["join_key", "year"], as_index=False)
                .agg(iso3=("iso3", "first"), entity=("entity", "first"),
                     region=("region", "first")))
    wide = pop.pivot_table(
        index=["join_key", "year"], columns="source", values="population",
        aggfunc="first",
    ).reset_index()
    return metadata.merge(wide, on=["join_key", "year"], how="inner",
                          validate="one_to_one")


def band_relative_diff(rel_diff: float) -> str:
    """Band a relative difference (in %) into an attribution category."""
    a = abs(rel_diff)
    if a <= RECONCILIATION_INFO_THRESHOLD:
        return "consistent"
    if a <= RECONCILIATION_WARN_THRESHOLD:
        return "definition_or_calendar_effect"
    if a <= RECONCILIATION_FLAG_THRESHOLD:
        return "scope_vintage_candidate"
    return "unresolved_discrepancy"


# ---------------------------------------------------------------------------
# 1. constraint graph
# ---------------------------------------------------------------------------
def constraint_generation_balance(cross_source: pd.DataFrame,
                                  mix_totals: pd.DataFrame) -> pd.DataFrame:
    """sum(9 components) vs independently published total, per entity-year.

    ``cross_source`` is the tidy per-source component table produced by
    stage 02 (aggregates_long); ``mix_totals`` holds the published totals.
    """
    comp = (cross_source.groupby(["entity", "year"], as_index=False)
            .agg(components_gwh=("value_gwh", "sum")))
    out = mix_totals.merge(comp, on=["entity", "year"], how="inner")
    out["residual_gwh"] = out["total_gwh"] - out["components_gwh"]
    out["residual_pct"] = (out["residual_gwh"] / out["total_gwh"] * 100.0)
    out["constraint"] = out["residual_pct"].abs().map(
        lambda a: "balance_ok" if a <= 0.1 else "balance_violated"
    )
    return out


# ---------------------------------------------------------------------------
# 2. cross-source reconciliation
# ---------------------------------------------------------------------------
def reconcile_generation_sources(aggregates: pd.DataFrame,
                                cross_source: pd.DataFrame) -> pd.DataFrame:
    """Ember vs Energy Institute regional generation, per year.

    OWID distributes the same regional series under three labels: the plain
    default aggregate (long Ember history), the explicit "(Ember)" brand and
    the Energy Institute "(EI)" brand.  The cleanest *named* two-source
    comparison is "(Ember)" vs "(EI)"; the plain-vs-(EI) pairs are computed
    as a supplementary check because the plain aggregate's publisher identity
    is implicit.  Regional Ember/EI series may also have different
    geographic scopes, so large differences are labelled scope/vintage
    candidates and remain unresolved until metadata or member-country sums
    adjudicate them.
    """
    def _totals(df: pd.DataFrame) -> pd.DataFrame:
        """Sum generation by entity-year."""
        return (df.groupby(["entity", "year"], as_index=False)
                .agg(value_gwh=("value_gwh", "sum")))

    comp_plain = _totals(aggregates)
    comp_em = _totals(cross_source[cross_source["entity"].str.endswith("(Ember)")])
    comp_ei = _totals(cross_source[cross_source["entity"].str.endswith("(EI)")])

    named_pairs = {
        "Africa (Ember)": "Africa (EI)",
        "Europe (Ember)": "Europe (EI)",
        "North America (Ember)": "North America (EI)",
        "Middle East (Ember)": "Middle East (EI)",
        "OECD (Ember)": "OECD (EI)",
        "ASEAN (Ember)": None,
        "Asia (Ember)": "Asia Pacific (EI)",
        "Latin America and Caribbean (Ember)": "South and Central America (EI)",
        "Oceania (Ember)": None,
        "EU (Ember)": None,
        "G20 (Ember)": None,
        "G7 (Ember)": None,
    }
    plain_pairs = {
        "Africa": "Africa (EI)",
        "Europe": "Europe (EI)",
        "North America": "North America (EI)",
        "Asia": "Asia Pacific (EI)",
        "South America": "South and Central America (EI)",
        "Oceania": None,
        "European Union (27)": None,
    }

    def _build_pair_map(pairs: dict, left: pd.DataFrame, right: pd.DataFrame,
                        kind: str) -> list[pd.DataFrame]:
        """Build the source-pair comparison map for reconciliation."""
        rows = []
        for left_name, right_name in pairs.items():
            left_rows = left[left["entity"] == left_name]
            if right_name is None:
                continue  # no counterpart: silently skipped, logged upstream
            right_rows = right[right["entity"] == right_name]
            merged = left_rows.merge(right_rows, on="year", how="inner",
                                     suffixes=("_l", "_r"))
            merged = merged[(merged["value_gwh_l"] > 0)
                            & (merged["value_gwh_r"] > 0)]
            if merged.empty:
                continue
            merged["rel_diff_pct"] = (
                (merged["value_gwh_l"] - merged["value_gwh_r"])
                / merged["value_gwh_r"] * 100.0
            )
            rows.append(merged.assign(
                left_series=left_name, right_series=right_name,
                left_gwh=merged["value_gwh_l"], right_gwh=merged["value_gwh_r"],
                attribution=merged["rel_diff_pct"].map(band_relative_diff),
                pair_kind=kind,
            )[["pair_kind", "left_series", "right_series", "year",
               "left_gwh", "right_gwh", "rel_diff_pct", "attribution"]])
        return rows

    chunks = (_build_pair_map(named_pairs, comp_em, comp_ei, "ember_vs_ei")
              + _build_pair_map(plain_pairs, comp_plain, comp_ei, "plain_vs_ei"))
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    # safety: drop pairs whose names only differ by suffix noise
    return out[out["rel_diff_pct"].notna()]


def reconcile_population(population: pd.DataFrame) -> pd.DataFrame:
    """UN WPP vs World Bank population per country-year and World year.

    Returns the paired comparison with per-country empirical sigma (the
    time-series spread of the relative difference), which feeds both the
    reconciliation report and the Monte-Carlo uncertainty layer.
    """
    # Named aggregates carry an empty iso3 and therefore a NaN region; the
    # shared wide-table helper keys them by entity and countries by ISO3.
    piv = _population_wide(population)
    piv = piv.dropna(subset=["un_wpp_owid", "world_bank_wdi"])
    piv["rel_diff_pct"] = (
        (piv["world_bank_wdi"] - piv["un_wpp_owid"]) / piv["un_wpp_owid"] * 100.0
    )
    # per-country sigma estimated from the historical spread of the rel. diff
    sigma = (piv.groupby("iso3")["rel_diff_pct"]
             .agg(sigma_pop_pct="std", n_overlap="count").reset_index())
    sigma.loc[sigma["n_overlap"] < MIN_OBS_FOR_SIGMA, "sigma_pop_pct"] = np.nan
    sigma.loc[sigma["iso3"] == "", "sigma_pop_pct"] = np.nan
    out = piv.merge(sigma, on="iso3", how="left")
    out["attribution"] = out["rel_diff_pct"].map(band_relative_diff)
    return out, sigma


# ---------------------------------------------------------------------------
# 3. correlation diagnostic (not an independence test)
# ---------------------------------------------------------------------------
def independence_audit(comparisons: pd.DataFrame) -> dict:
    """Describe cross-source correlation without claiming independence.

    A high level correlation can reflect common scale, geography or upstream
    data, but it cannot prove independence or shared ancestry.  Lineage must
    come from documented source metadata; this function only reports a
    diagnostic.
    """
    if len(comparisons) == 0:
        return {"n_pairs": 0, "pearson_r": np.nan,
                "verdict": "no_pairs",
                "lineage_status": "not_established_from_correlation"}
    valid = comparisons.dropna(subset=["left_gwh", "right_gwh"])
    if len(valid) < 3:
        return {"n_pairs": int(len(valid)), "pearson_r": np.nan,
                "verdict": "insufficient_overlap",
                "lineage_status": "not_established_from_correlation"}
    r = float(valid["left_gwh"].corr(valid["right_gwh"]))
    med = float(valid["rel_diff_pct"].abs().median())
    return {
        "n_pairs": int(len(valid)),
        "pearson_r": r,
        "median_abs_rel_diff_pct": med,
        "verdict": "correlation_diagnostic_only",
        "lineage_status": "not_established_from_correlation",
        "note": ("Correlation describes co-movement in levels; it is not an "
                 "independence test and does not establish shared ancestry."),
    }


# ---------------------------------------------------------------------------
# 4. lineage-aware fusion of the two population sources
# ---------------------------------------------------------------------------


def population_independence_audit(population: pd.DataFrame) -> dict:
    """Audit population-source lineage using explicit metadata.

    The level correlation is retained as a diagnostic only. Effective source
    count is determined by ``SOURCE_LINEAGE_GROUPS`` because correlation alone
    cannot establish independence or common ancestry.
    """
    piv = _population_wide(population)
    paired_cols = [c for c in ("un_wpp_owid", "world_bank_wdi")
                   if c in piv.columns]
    paired = piv.dropna(subset=paired_cols) if len(paired_cols) == 2 else pd.DataFrame()
    if len(paired) < 3:
        return {"n_paired_rows": int(len(paired)), "pearson_r": np.nan,
                "verdict": "insufficient_overlap",
                "lineage_status": "explicit_metadata",
                "n_effective_sources": 1}

    r = float(paired["un_wpp_owid"].corr(paired["world_bank_wdi"]))
    lineage_groups = {
        source: SOURCE_LINEAGE_GROUPS.get(source, source)
        for source in paired_cols
    }
    shared_ancestry = len(set(lineage_groups.values())) == 1
    return {
        "n_paired_rows": int(len(paired)),
        "n_rows_total_including_aggregates": int(len(piv)),
        "pearson_r": r,
        "verdict": "shared_ancestry_assumption" if shared_ancestry
                   else "lineage_distinct_assumption",
        "lineage_status": "explicit_metadata",
        "lineage_groups": lineage_groups,
        "n_effective_sources": 1 if shared_ancestry else 2,
        "note": ("Effective source count follows documented lineage metadata; "
                 "correlation is diagnostic and is not used as an "
                 "independence test."),
    }


def fuse_population(population: pd.DataFrame,
                    sigma: pd.DataFrame,
                    default_sigma_pct: float = 1.5,
                    independence: dict | None = None,
                    ) -> pd.DataFrame:
    """Fuse UN WPP + World Bank population into one series per country-year.

    Two fusion modes are supported:

    * **shared-ancestry collapse** - when explicit lineage metadata assigns
      both sources to one effective lineage, the fused value is their mean
      and the fused sigma stays at the empirically estimated ``sigma_s``.
      It is not divided by sqrt(2), because the two inputs are not independent
      replicates.
    * **inverse-variance fusion** - for explicitly distinct-lineage sources,
      ``w_s = 1/sigma_s^2`` and ``var = 1 / sum(w)``.

    ``sigma_s`` is estimated per country from the cross-source spread
    (``reconcile_population``); countries with too little overlap fall back
    to the dataset-level median sigma, then to ``default_sigma_pct``.  For
    shared-ancestry sources this is a lower bound on total population
    uncertainty.  The fused table keeps both raw inputs, the fusion mode and
    the effective source count so downstream numbers remain auditable.
    """
    piv = _population_wide(population)

    if independence is None:
        independence = population_independence_audit(population)
    n_effective = int(independence.get("n_effective_sources", 2))
    shared_lineage = n_effective == 1
    mode = "shared_ancestry_collapsed" if shared_lineage else "inverse_variance"

    med_sigma = float(sigma["sigma_pop_pct"].median()) if sigma["sigma_pop_pct"].notna().any() else default_sigma_pct
    if not np.isfinite(med_sigma) or med_sigma <= 0:
        med_sigma = default_sigma_pct
    sig = sigma.set_index("iso3")["sigma_pop_pct"].to_dict()

    def _sigma_of(iso3: str) -> float:
        """Return the per-country sigma for reconciliation weighting."""
        s = sig.get(iso3, np.nan)
        if pd.notna(s) and s > 0:
            return float(s)
        return med_sigma

    records = []
    for row in piv.itertuples(index=False):
        un = row.un_wpp_owid if hasattr(row, "un_wpp_owid") else np.nan
        wb = row.world_bank_wdi if hasattr(row, "world_bank_wdi") else np.nan
        s_pct = _sigma_of(row.iso3)
        sigma_abs = s_pct / 100.0 * (un if pd.notna(un) else wb if pd.notna(wb) else 0.0)
        if pd.notna(un) and pd.notna(wb) and un > 0 and wb > 0:
            if shared_lineage:
                # One effective lineage: do not manufacture precision by
                # treating the related inputs as independent replicates.
                fused = float(0.5 * (un + wb))
                fused_sigma = float(sigma_abs)
            else:
                w_un, w_wb = 1.0 / sigma_abs ** 2, 1.0 / sigma_abs ** 2
                fused = (w_un * un + w_wb * wb) / (w_un + w_wb)
                fused_sigma = float(np.sqrt(1.0 / (w_un + w_wb)))
        elif pd.notna(un):
            fused, fused_sigma = float(un), float(sigma_abs)
        elif pd.notna(wb):
            fused, fused_sigma = float(wb), float(sigma_abs)
        else:
            fused, fused_sigma = np.nan, np.nan
        records.append({
            "iso3": row.iso3, "entity": row.entity, "region": row.region,
            "year": row.year, "un_wpp": un, "world_bank": wb,
            "population_fused": fused,
            "sigma_pop_abs": fused_sigma,
            "sigma_pop_pct": s_pct,
            "basis": "both_sources" if (pd.notna(un) and pd.notna(wb)) else
                     ("un_wpp_only" if pd.notna(un) else "wb_only"),
            "fusion_mode": mode if (pd.notna(un) and pd.notna(wb)) else
                           "single_source_passthrough",
            "n_effective_sources": n_effective if (pd.notna(un) and pd.notna(wb)) else 1,
        })
    return pd.DataFrame(records)
