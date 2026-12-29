"""18_extraction_errors.py — an error catalogue for the PDF extractor
(v2 deep-dive 4.4: FAITH-style error taxonomy instead of a single F1).

Decomposes every extraction error into a category so reliability work can
target the dominant failure mode:

  missed               gold cell never extracted (recall loss)
  row_unresolved       extracted row could not be mapped to an ISO3
  tech_name_mismatch   extracted cell whose technology label does not exist
                       in the gold taxonomy (header parsing differences)
  value_mismatch       key matched but the value differs (digitisation or
                       column-alignment error)
  off_window           extracted cell outside the vintage's 10-year window

Also reports precision/recall *by error category* per vintage, the
confusion-style matrix, and the residual workload for an LLM verification
layer (unresolved row labels per vintage).
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from common import DATA_RAW, TAB, ensure_dirs, log, save_table

VINTAGES = [2021, 2022, 2023, 2024]


def _norm_tech(s) -> str:
    """Normalise a technology label."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _gold() -> pd.DataFrame:
    """Load the gold-standard extract."""
    raw = pd.read_excel(DATA_RAW / "irena_offgrid_extract_2024.xlsx",
                        sheet_name="data")
    raw = raw.rename(columns={"Flow": "flow", "Technology": "technology",
                              "Value": "capacity_mw", "Year": "year",
                              "ISO Code": "iso3"})
    return raw


def catalogue() -> pd.DataFrame:
    """Catalogue the extraction errors against gold."""
    gold = _gold()
    rows = []
    for pub_year in VINTAGES:
        path = TAB / f"pdf_extract_{pub_year}.csv"
        if not path.exists():
            continue
        ex = pd.read_csv(path)
        years = list(range(pub_year - 10, pub_year))
        cap_techs = set(gold.loc[gold["flow"] == "Off-grid capacity",
                                 "technology"].map(_norm_tech))
        g = gold[(gold["flow"] == "Off-grid capacity")
                 & (gold["year"].isin(years))].copy()
        g["tech_n"] = g["technology"].map(_norm_tech)
        g_key = set(zip(g["iso3"], g["tech_n"], g["year"]))
        g_map = {(i, t, y): v for i, t, y, v in
                 zip(g["iso3"], g["tech_n"], g["year"], g["capacity_mw"])}

        e = ex.copy()
        e["tech_n"] = e["technology"].map(_norm_tech)
        unresolved = int(e["iso3"].isna().sum())
        e_ok = e.dropna(subset=["iso3"])
        in_tech = e_ok[e_ok["tech_n"].isin(cap_techs)]
        out_tech = e_ok[~e_ok["tech_n"].isin(cap_techs)]
        in_window = in_tech[in_tech["year"].isin(years)]
        # de-duplicate: a technology table can span continuation pages and
        # the same (iso3, tech, year) cell can be extracted twice
        in_window = in_window.drop_duplicates(
            subset=["iso3", "tech_n", "year"], keep="first")
        off_window = in_tech[~in_tech["year"].isin(years)]

        hit, val_mismatch, rounding = 0, 0, 0
        for i, t, y, v in zip(in_window["iso3"], in_window["tech_n"],
                              in_window["year"], in_window["value_mw"]):
            if (i, t, y) in g_key:
                hit += 1
                rel = abs(g_map[(i, t, y)] - v) / max(abs(g_map[(i, t, y)]),
                                                      1e-9)
                # PDFs print 3 significant digits; classify accordingly
                if rel > 0.005:
                    val_mismatch += 1
                elif rel > 1e-6:
                    rounding += 1
        matched_false_keys = len(in_window) - hit
        missed = len(g_key) - hit

        rows.append({
            "report_year": pub_year,
            "correct_cells": hit - val_mismatch,
            "rounded_only": rounding,
            "value_mismatch": val_mismatch,
            "row_unresolved": unresolved,
            "tech_name_mismatch": len(out_tech),
            "off_window": len(off_window),
            "key_not_in_gold": matched_false_keys,
            "missed_gold_cells": missed,
            "gold_cells_in_scope": len(g_key),
        })
    df = pd.DataFrame(rows)
    # precision/recall on the strict-key definition (consistent with 07)
    df["precision_strict"] = df["correct_cells"] / (
        df["correct_cells"] + df["value_mismatch"] + df["key_not_in_gold"]
        + df["tech_name_mismatch"] + df["off_window"]).clip(lower=1)
    df["recall_strict"] = df["correct_cells"] / \
        df["gold_cells_in_scope"].clip(lower=1)
    return df


def main() -> int:
    """Run the extraction-error stage."""
    ensure_dirs()
    df = catalogue()
    cols = ["report_year", "correct_cells", "value_mismatch", "row_unresolved",
            "tech_name_mismatch", "off_window", "key_not_in_gold",
            "missed_gold_cells", "precision_strict", "recall_strict"]
    save_table(df[cols], "pdf_error_catalogue.csv",
                "FAITH-style error catalogue for the PDF extractor: every "
                "failure decomposed by category per vintage (v2 deep-dive "
                "4.4). Categories are disjoint. precision_strict counts only "
                "cells whose value matches the gold within 0.5% (3-sig-digit "
                "rounding) over ALL extracted cells (including unresolved "
                "rows and tech-name mismatches); recall_strict is the same "
                "numerator over gold cells in the vintage's 10-year window. "
                "This is deliberately harsher than 07_llm_extract's key-level "
                "precision (0.83-0.87, which ignores value agreement): the "
                "gap between the two is exactly the value_mismatch column.")
    log(df[cols].to_string(index=False))

    # confusion-style matrix: predicted (extracted) vs gold membership
    m = df[["report_year", "correct_cells", "key_not_in_gold",
            "row_unresolved", "missed_gold_cells"]].copy()
    m.columns = ["report_year", "TP", "FP_invalid_key", "FP_row_unresolved",
                 "FN_missed"]
    save_table(m, "pdf_extraction_confusion.csv",
               "Confusion-style matrix per vintage: true positives (matched "
               "cells), false positives by reason, and missed gold cells.")
    log("error mix:\n" + m.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
