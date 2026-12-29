"""07_llm_extract.py — Sub-module 4: PDF-to-structured-data extraction.

IRENA publishes its off-grid statistics both as an Excel extract (ground
truth) and as PDF reports (one table page per technology, region totals +
country rows, trilingual headers).  This module implements a full
extraction pipeline with an evaluation protocol (v2 deep-dive 4.4):

  * `extract_pdf_tables` — x-anchored word-grouping table parser
    (country rows, year columns 2014-2023);
  * `LLMVerificationLayer` — the pluggable disambiguation hook: an LLM can
    be attached to resolve ambiguous country labels / merged cells; in this
    offline environment the deterministic resolver is used and its
    residual error is measured;
  * `evaluate_against_gold` — precision/recall/F1/MAE of the extracted
    (iso3, technology, year) cells against the IRENA Excel extract, the
    'manual entry' reference (v1 section 6.3.4);
  * `build_revision_dataset` — aligns the same cells across report
    vintages 2021-2024 for the meta-science revision analysis.
"""

from __future__ import annotations

import pathlib
import re
import unicodedata
from typing import Dict, List, Optional

import pandas as pd
import pdfplumber

from common import DATA_RAW, TAB, ensure_dirs, load_authoritative_capacity, log, save_table

LOCALIAS = {
    "cook is": "COK", "iran ir": "IRN", "united arab em": "ARE",
    "fr guiana": "GUF", "bosnia-herz": "BIH", "north macedonia": "MKD",
    "cote divoire": "CIV", "ivory coast": "CIV", "eswatini": "SWZ",
    "gambia": "GMB", "sudan (the)": "SDN", "sudan": "SDN",
    "tanzania": "TZA", "viet nam": "VNM", "bolivia": "BOL",
    "venezuela": "VEN", " democratic republic": "COD",
    "dr congo": "COD", "congo": "COG", "rep of congo": "COG",
    "cabo verde": "CPV", "cape verde": "CPV", "central african rep": "CAF",
    "equatorial guinea": "GNQ", "sao tome and principe": "STP",
    "sao tome": "STP", "st lucia": "LCA", "st vincent": "VCT",
    "st kitts": "KNA", "antigua": "ATG", "dominican rep": "DOM",
    "trinidad": "TTO", "south korea": "KOR", "korea": "KOR",
    "north korea": "PRK", "russia": "RUS", "czechia": "CZE",
    "moldova": "MDA", "syria": "SYR", "yemen": "YEM",
    "guinea-bissau": "GNB", "timor-leste": "TLS", "east timor": "TLS",
    "brunei": "BRN", "laos": "LAO", "myanmar": "MMR",
    "palestine": "PSE", "state of palestine": "PSE",
    "dem people": "PRK", "turkiye": "TUR", "turkey": "TUR",
    "united kingdom": "GBR", "usa": "USA", "united states": "USA",
    "dominica": "DMA", "kiribati": "KIR", "tuvalu": "TUV",
    "solomon is": "SLB", "marshall is": "MHL", "micronesia": "FSM",
    "papua new guinea": "PNG", "new zealand": "NZL",
}

REGION_TOKENS = {"africa", "asia", "europe", "oceania", "world",
                 "c america + carib", "s america", "middle east",
                 "c america and the caribbean", "central america and the caribbean",
                 "south america", "north america", "central america"}


def _norm(s: str) -> str:
    """ASCII-normalise a name for matching."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore")
    return s.decode().lower().strip()


def build_country_lookup() -> Dict[str, str]:
    """country-name -> iso3 lookup from the IRENA Excel extract."""
    cap = load_authoritative_capacity()
    lut = {}
    for name, iso in zip(cap["country"], cap["iso3"]):
        lut[_norm(name)] = iso
    # key PDF abbreviations
    for k, v in LOCALIAS.items():
        lut.setdefault(k, v)
    return lut


def name_to_iso(name: str, lut: Dict[str, str],
                state: Optional[dict] = None) -> Optional[str]:
    """Resolve a country name to ISO3, recording unresolved names."""
    n = _norm(name)
    if n in lut:
        return lut[n]
    for key in lut:
        if n and (key.startswith(n) or n.startswith(key)) and len(n) >= 4:
            return lut[key]
    if state is not None:
        state.setdefault("unresolved", []).append(name)
    return None


class LLMVerificationLayer:
    """Pluggable LLM disambiguation layer (v2 deep-dive 4.4).

    In the deployed setting an LLM resolves ambiguous row labels (e.g.
    truncated country names) and repairs merged cells.  Offline, this class
    records every ambiguity it *would* delegate, so the residual manual
    workload can be quantified (the human-in-the-loop metric of v2 4.4).
    """

    def __init__(self):
        """Initialise the resolver with an unresolved list."""
        self.delegated: List[str] = []

    def resolve(self, name: str, lut: Dict[str, str]) -> Optional[str]:
        """Resolve one name, delegating failures to the unresolved list."""
        iso = name_to_iso(name, lut, {"unresolved": self.delegated})
        if iso is None:
            self.delegated.append(name)
        return iso


NUM_RE = re.compile(r"^-?\d[\d ,.]*$")


def _is_num(tok: str) -> bool:
    """True when a token is numeric."""
    return bool(NUM_RE.match(tok.replace(" ", "")))


def _to_float(tok: str) -> float:
    """Parse a numeric token (spaces and thousands separators removed)."""
    cleaned = tok.replace(" ", "").replace(",", "")
    return float(cleaned)


def extract_pdf_tables(pdf_path: pathlib.Path, pub_year: int,
                       lut: Dict[str, str],
                       llm: Optional[LLMVerificationLayer] = None
                       ) -> pd.DataFrame:
    """Parse every technology table of an IRENA off-grid statistics PDF.

    Returns rows (report_year, page, technology, iso3, year, value_mw).
    Year columns run from pub_year-10 .. pub_year-1 (the reports print the
    last ten years).
    """
    llm = llm or LLMVerificationLayer()
    rows = []
    tech_header = None
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            first = text.splitlines()[0].strip() if text else ""
            if first and not _is_num(first.split()[-1]) and len(first) > 20:
                tech_header = first.split(" / ")[0].strip()
            if tech_header is None:
                continue
            words = page.extract_words()
            lines = {}
            for w in words:
                lines.setdefault(round(w["top"] / 3), []).append(w)
            # page-level column slots: cluster numeric x positions
            num_x = sorted(round(w["x0"]) for w in words
                           if _is_num(w["text"]))
            if len(num_x) < 20:
                continue
            slots = []
            for x in num_x:
                if slots and x - slots[-1][-1] <= 12:
                    slots[-1].append(x)
                else:
                    slots.append([x])
            # the reports print exactly ten year columns; spurious clusters
            # (page footers, mid-table label columns) are dropped by keeping
            # the ten most densely populated slots
            slots = sorted(slots, key=lambda s: -len(s))[:10]
            slots = sorted(slots, key=lambda s: s[0])
            slot_centers = [sum(s) / len(s) for s in slots]
            slot_of_x = {}
            for i, s in enumerate(slots):
                for x in s:
                    slot_of_x[x] = i
            n_cols = len(slots)
            year_cols = list(range(pub_year - n_cols, pub_year))
            for key in sorted(lines):
                ws = sorted(lines[key], key=lambda w: w["x0"])
                name_toks, nums = [], []
                for w in ws:
                    if _is_num(w["text"]) and w["x0"] > 120:
                        nums.append(w)
                    else:
                        name_toks.append(w["text"])
                name = " ".join(name_toks).strip()
                if not name or len(nums) < 5:
                    continue
                if _norm(name) in REGION_TOKENS:
                    continue  # skip region aggregates
                iso = llm.resolve(name, lut)
                # assign each numeric to its column slot -> year index
                cell = {}
                for w in nums:
                    x = round(w["x0"])
                    pos = min(range(n_cols),
                              key=lambda i: abs(slot_centers[i] - x))
                    if pos >= n_cols:
                        continue
                    cell[pos] = _to_float(w["text"])
                for pos, yr in enumerate(year_cols):
                    if pos in cell:
                        rows.append({
                            "report_year": pub_year, "page": pno,
                            "technology": tech_header, "row_label": name,
                            "iso3": iso, "year": yr, "value_mw": cell[pos],
                        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def _norm_tech(s) -> str:
    """Normalise a technology label."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def evaluate_against_gold(extracted: pd.DataFrame,
                          gold: pd.DataFrame) -> pd.DataFrame:
    """Precision/recall/F1/MAE against the Excel 'manual entry' reference.

    Fair-scope rule: the PDF only prints the ten years up to its publication
    year, so the gold set is restricted to those years before scoring.
    """
    pub_year = int(extracted["report_year"].iloc[0])
    years = list(range(pub_year - 10, pub_year))
    # restrict the comparison to *capacity* technologies: the PDF also prints
    # beneficiaries tables whose values are thousands of people, not MW
    cap_techs = set(gold.loc[gold["flow"] == "Off-grid capacity",
                             "technology"].map(_norm_tech))
    g = gold[(gold["flow"] == "Off-grid capacity")
             & (gold["year"].isin(years))].copy()
    g["tech_n"] = g["technology"].map(_norm_tech)
    g["key"] = list(zip(g["iso3"], g["tech_n"], g["year"]))
    gold_map = g.groupby("key")["capacity_mw"].first()

    ex = extracted.dropna(subset=["iso3"]).copy()
    ex["tech_n"] = ex["technology"].map(_norm_tech)
    ex = ex[ex["tech_n"].isin(cap_techs)]
    ex["key"] = list(zip(ex["iso3"], ex["tech_n"], ex["year"]))
    ex_map = ex.groupby("key")["value_mw"].first()

    common = set(ex_map.index) & set(gold_map.index)
    gold_only = set(gold_map.index) - set(ex_map.index)
    extract_only = set(ex_map.index) - set(gold_map.index)

    tp = len(common)
    fp = len(extract_only)
    fn = len(gold_only)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    diffs = [abs(ex_map[k] - gold_map[k]) for k in common]
    mae = float(pd.Series(diffs).mean()) if diffs else float("nan")
    rel = [abs(ex_map[k] - gold_map[k]) / max(abs(gold_map[k]), 1e-9)
           for k in common]
    rel_med = float(pd.Series(rel).median()) if rel else float("nan")
    exact = float(pd.Series([1 if abs(ex_map[k] - gold_map[k]) < 1e-6
                             else 0 for k in common]).mean()) if common else 0.0
    return pd.DataFrame([{
        "report_year": pub_year,
        "cells_extracted": len(ex_map), "cells_gold_in_scope": len(gold_map),
        "matched": tp, "precision": precision, "recall": recall, "f1": f1,
        "exact_match_rate": exact,
        "MAE_mw": mae, "median_rel_error": rel_med,
    }])


def build_revision_dataset(vintages: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Align (iso3, technology, year) cells across report vintages."""
    frames = []
    for pub_year, df in vintages.items():
        sub = df.dropna(subset=["iso3"]).copy()
        sub["tech_n"] = sub["technology"].map(_norm_tech)
        frames.append(sub[["report_year", "iso3", "tech_n", "year",
                           "value_mw"]])
    allx = pd.concat(frames)
    wide = allx.pivot_table(index=["iso3", "tech_n", "year"],
                            columns="report_year", values="value_mw",
                            aggfunc="first")
    return wide.reset_index()


# ---------------------------------------------------------------------------

def main() -> int:
    """Run the LLM-assisted extraction stage."""
    ensure_dirs()
    lut = build_country_lookup()
    llm = LLMVerificationLayer()

    pdfs = {2021: "irena_offgrid_statistics_2021.pdf",
            2022: "irena_offgrid_statistics_2022.pdf",
            2023: "irena_offgrid_statistics_2023.pdf",
            2024: "irena_offgrid_statistics_2024.pdf"}
    vintages = {}
    evals = []
    for pub_year, fname in sorted(pdfs.items()):
        path = DATA_RAW / fname
        if not path.exists():
            log(f"missing {fname}, skipping")
            continue
        df = extract_pdf_tables(path, pub_year, lut, llm)
        log(f"{fname}: extracted {len(df)} rows "
            f"({df['iso3'].notna().sum()} with ISO) "
            f"techs={df['technology'].nunique()}")
        df.to_csv(TAB / f"pdf_extract_{pub_year}.csv", index=False)
        vintages[pub_year] = df
        evals.append(evaluate_against_gold(df, _gold()))

    if evals:
        ev = pd.concat(evals)
        save_table(ev, "llm_extractor_evaluation.csv",
                   "PDF-extractor precision/recall/F1/MAE against the IRENA "
                   "Excel extract (the manual-entry reference), per report "
                   "vintage (v1 section 6.3.4, v2 deep-dive 4.4).")
        log(ev.to_string(index=False))
    save_table(pd.DataFrame({"unresolved_row_labels": llm.delegated}),
               "pdf_extractor_unresolved_labels.csv",
               "Row labels the extractor could not resolve to an ISO3 — the "
               "workload an LLM verification layer would absorb.")
    log(f"unresolved labels: {len(llm.delegated)}")

    if len(vintages) >= 2:
        rev = build_revision_dataset(vintages)
        save_table(rev, "revision_dataset_vintages.csv",
                   "Cell values aligned across report vintages (input to the "
                   "meta-science revision analysis).")
        log(f"revision dataset: {len(rev)} cells x {len(vintages)} vintages")
    return 0


def _gold() -> pd.DataFrame:
    """Load the gold-standard extract for accuracy scoring."""
    raw = pd.read_excel(DATA_RAW / "irena_offgrid_extract_2024.xlsx",
                        sheet_name="data")
    raw = raw.rename(columns={"Flow": "flow", "Technology": "technology",
                              "Value": "capacity_mw", "Year": "year",
                              "ISO Code": "iso3"})
    return raw


if __name__ == "__main__":
    raise SystemExit(main())
