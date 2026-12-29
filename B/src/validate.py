"""Five-layer validation + forensic statistics (v1 §3.2, v2 §1.8/§2.7/§5.2).

Each layer appends boolean/string flag columns rather than deleting rows, so
the audit trail is preserved: a flagged cell is *evidence*, not noise.

Layers
------
1. **Type/range**      - physical quantities are non-negative, years are
   integers in the analysis window, country codes are in the curated registry.
2. **Cross-table consistency** - a country-year must not claim capacity
   without the matching generation series existing (or vice versa) for the
   variable renewables; coverage mismatches are logged, not dropped.
3. **Cross-source**    - generation component sum vs the independently
   published total (``electricity-mix``) and UN WPP vs World Bank population;
   discrepancies are banded by thresholds justified in METHOD.md §4.
4. **Physical constraints** - implied capacity factor
   ``CF = E / (P * 8760)`` must fall inside technology-specific engineering
   bounds; national generation may not exceed ``P * 8760`` at all.
5. **Time-series logic** - capacity is a cumulative stock: year-over-year
   declines or implausibly large single-year jumps are flagged as
   ``revision_candidate`` (they are usually re-statistics, not real physics).

Forensic add-on (v2 §5.2): a Benford first-digit test per reporting region on
the generation matrix, exposing series whose digit distribution departs from
the law of anomalous numbers beyond chance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_YEAR_SPAN,
    CF_BOUNDS,
    CF_HARD_UPPER,
    COUNTRY_CODES,
    HOURS_PER_YEAR,
    LATEST_YEAR,
    RECONCILIATION_FLAG_THRESHOLD,
    RECONCILIATION_INFO_THRESHOLD,
    RECONCILIATION_WARN_THRESHOLD,
    RENEWABLE_TECHS,
)

FLAG_COL = "flag"


def layer1_type_range(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Layer 1 - type and range validation of a long measurement table."""
    out = df.copy()
    out["flag_type"] = ""
    out.loc[out[value_col] < 0, "flag_type"] = "negative_value"
    out.loc[out[value_col].isna(), "flag_type"] = "missing_value"
    out.loc[~out["year"].between(*ANALYSIS_YEAR_SPAN), "flag_type"] = "year_out_of_window"
    bad_codes = ~out["iso3"].isin(COUNTRY_CODES) & (out["iso3"] != "")
    out.loc[bad_codes, "flag_type"] = "unknown_country_code"
    return out


def layer2_cross_table(capacity: pd.DataFrame,
                       generation: pd.DataFrame) -> pd.DataFrame:
    """Layer 2 - coverage consistency between the capacity and generation tables.

    The comparison is restricted to technologies that the capacity tables
    actually carry (solar PV / wind / geothermal): comparing e.g. "coal" rows
    would flag a structural absence, not a data-quality issue.  The
    ``capacity_without_generation`` flag is expected for small territories,
    but ``generation_without_capacity`` for solar/wind is a reported coverage
    asymmetry worth documenting upstream.
    """
    cap_techs = set(capacity["technology"].unique())
    cap_keys = set(map(tuple, capacity[["iso3", "year", "technology"]].values))
    gen_keys = {
        t for t in map(tuple, generation[["iso3", "year", "technology"]].values)
        if t[2] in cap_techs
    }

    rows = []
    for iso3, year, tech in sorted(cap_keys | gen_keys):
        in_cap = (iso3, year, tech) in cap_keys
        in_gen = (iso3, year, tech) in gen_keys
        flag = ""
        if in_cap and not in_gen:
            flag = "capacity_without_generation"
        elif in_gen and not in_cap:
            flag = "generation_without_capacity"
        rows.append({"iso3": iso3, "year": year, "technology": tech,
                     "in_capacity": in_cap, "in_generation": in_gen,
                     FLAG_COL: flag})
    return pd.DataFrame(rows)


def layer4_physical(capacity: pd.DataFrame, generation: pd.DataFrame) -> pd.DataFrame:
    """Layer 4 - physical plausibility of the implied capacity factor.

    ``CF = E_gwh * 1e3 / (P_mw * 8760)`` is compared with an engineering
    screening envelope.  A CF above the envelope is a candidate inconsistency:
    capacity may be under-reported, generation mis-attributed, units wrong,
    or the capacity vintage/timing and generation definition mismatched.  The
    legacy ``cf_physically_impossible`` label denotes the hard screening
    ceiling only; it is not proof of source error.
    """
    merged = capacity.merge(
        generation[["iso3", "year", "technology", "generation_gwh"]],
        on=["iso3", "year", "technology"], how="inner",
    )
    merged["capacity_factor"] = (
        merged["generation_gwh"] * 1e3 / (merged["capacity_mw"] * HOURS_PER_YEAR)
    )
    merged = merged.replace([np.inf, -np.inf], np.nan)

    def _flag(row: pd.Series) -> str:
        """Return the validation flag for one capacity row (physical envelope check)."""
        tech = row["technology"]
        cf = row["capacity_factor"]
        if pd.isna(cf):
            return "cf_not_computable"
        if cf > CF_HARD_UPPER:
            return "cf_physically_impossible"
        lo, hi = CF_BOUNDS.get(tech, (0.0, CF_HARD_UPPER))
        if cf > hi:
            return f"cf_above_envelope({tech})"
        if cf < lo:
            return f"cf_below_envelope({tech})"
        return ""

    merged[FLAG_COL] = merged.apply(_flag, axis=1)
    return merged


def layer5_timeseries(capacity: pd.DataFrame) -> pd.DataFrame:
    """Layer 5 - stock logic on the cumulative capacity series.

    Solar/wind capacity is a cumulative stock: it falls only when plants are
    decommissioned or the statistic is restated.  We flag:

    * ``yoy_decline``           - any year-over-year decrease (rare; usually a
      re-statement or a classification change such as mini-grids migrating
      from off-grid to grid statistics),
    * ``implausible_jump``      - a single-year increase larger than 3x the
      country-technology mean addition of the preceding five years (pulses are
      the classic fingerprint of one-off re-basing rather than deployment).
    """
    out = capacity.sort_values(["iso3", "technology", "year"]).copy()
    out["addition_mw"] = out.groupby(["iso3", "technology"])["capacity_mw"].diff()
    out[FLAG_COL] = ""

    grp = out.groupby(["iso3", "technology"])["addition_mw"]
    # rolling mean of the previous 5 additions (shifted by one so the current
    # addition is excluded from its own baseline)
    rolling = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    out["baseline_addition_mw"] = rolling

    decline = out["addition_mw"] < 0
    out.loc[decline, FLAG_COL] = "yoy_decline"

    has_base = out["baseline_addition_mw"].notna() & (out["baseline_addition_mw"] > 0)
    pulse = has_base & (out["addition_mw"] > 3.0 * out["baseline_addition_mw"])
    out.loc[pulse, FLAG_COL] = "implausible_jump"
    return out


# ---------------------------------------------------------------------------
# forensic statistics (v2 §5.2)
# ---------------------------------------------------------------------------
BENFORD_PROBS = np.array([np.log10(1 + 1 / d) for d in range(1, 10)])


def benford_first_digit_test(values: np.ndarray) -> dict:
    """Chi-square test of the first-digit distribution against Benford's law.

    Benford's law is not a universal truth - it applies to numbers that span
    several orders of magnitude (which cumulative capacity/generation stocks
    do across countries).  A significant departure is *not* proof of
    fabrication, but it is a forensic signal worth surfacing alongside the
    validation layers (v2 §5.2).
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < 30:
        return {"n": int(arr.size), "chi2": np.nan, "p": np.nan,
                "verdict": "insufficient_sample"}
    digits = np.floor(np.log10(arr)).astype(int)  # magnitude
    first = (arr / 10.0 ** digits).astype(int)    # leading digit 1..9
    counts = np.bincount(first, minlength=10)[1:10].astype(float)
    obs = counts / arr.size
    # chi-square on counts: n * sum((obs - p)^2 / p), NOT the fraction alone
    chi2 = float((counts * (obs - BENFORD_PROBS) ** 2 / BENFORD_PROBS).sum())
    p = float(1.0 - sps.chi2.cdf(chi2, df=8))
    verdict = "benford_conformant" if p > 0.05 else "benford_departure"
    return {"n": int(arr.size), "chi2": chi2, "p": p,
            "verdict": verdict, "observed": obs.tolist()}


def benford_by_group(df: pd.DataFrame, value_col: str,
                     group_col: str) -> pd.DataFrame:
    """Run the Benford test per group (e.g. region) and return a summary frame."""
    records = []
    for key, chunk in df.groupby(group_col):
        res = benford_first_digit_test(chunk[value_col].to_numpy())
        records.append({group_col: key, **{
            k: v for k, v in res.items() if k != "observed"}})
    return pd.DataFrame(records).sort_values("p")


# ---------------------------------------------------------------------------
def vintage_completeness(generation: pd.DataFrame) -> pd.DataFrame:
    """Vintage audit: how complete is each reporting year across countries?

    Two distinct conditions are labelled:

    * ``partial_coverage`` - the year reports fewer than 90% of the entities
      present in the best-populated year (true for pre-2000 vintages where
      the underlying dataset simply has fewer country series);
    * ``coverage_drop``   - entity count fell by more than 5% versus the
      previous year, i.e. a *deterioration* rather than a young vintage.

    2025 is the live example of both: 126 of 215 entities report and the
    plain "Africa"/"North America" series are zero-filled, which is exactly
    why LATEST_YEAR is 2024 (METHOD.md §2.4).
    """
    counts = (generation.groupby("year")
              .agg(n_entities=("iso3", "nunique"),
                   n_nonzero_cells=("generation_gwh", lambda s: int((s > 0).sum())))
              .reset_index())
    counts["n_entities_pct_of_max"] = (
        counts["n_entities"] / counts["n_entities"].max()
    )
    counts["vintage"] = np.where(
        counts["n_entities_pct_of_max"] < 0.9, "partial_coverage", "final"
    )
    counts["yoy_change"] = counts["n_entities"].diff()
    counts["coverage_drop"] = counts["yoy_change"] < -0.05 * counts["n_entities"].shift(1)
    return counts
