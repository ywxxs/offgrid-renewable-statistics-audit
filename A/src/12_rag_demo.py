#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
12_rag_demo.py — lightweight retrieval demo: ask the "project data warehouse" questions (v1 §7.2.5 AI injection, mid-weight)
===============================================================================
IRENA's website is unreachable in this network environment (403), so IRENA PDF reports cannot be vectorised.
This demo is therefore a **data-warehouse retriever** (RAG-lite): it parses entities/intent from a natural-language question,
searches the clean sets in data/processed/ and the analysis results in tables/, and returns answers **with sources and uncertainty**.

Capabilities (question types it can answer)
--------------------------
1. "a country's off-grid installations in a given year"  → offgrid_master, returns value + DQI + revision-history note
2. "a country's/region's off-grid installation trend"   → time series + breakpoint hints
3. "a country's conceptual ladder / SDG indicator"      → conceptual ladder + UN reconciliation residuals + CI
4. "the most heavily revised countries"                 → revision_country
5. "the countries with the worst data quality"          → dqi_scores
6. "nameplate vs energy index"                          → nameplate_vs_energy_index
7. "which country has the highest off-grid share"       → conceptual_ladder

Usage
----
python src/12_rag_demo.py "Kenya 2020 off-grid installations"
python src/12_rag_demo.py "the 5 countries with the worst data quality in 2022"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

T, P = CC.TABLES, CC.PROCESSED

# Common country-name aliases -> ISO3 (IRENA data use English names; aliases cover variants)
NAME_ALIASES = {
    "Kenya": "KEN", "Nigeria": "NGA", "India": "IND", "China": "CHN", "Bangladesh": "BGD",
    "Ethiopia": "ETH", "Tanzania": "TZA", "Uganda": "UGA", "Ghana": "GHA", "South Africa": "ZAF",
    "Mali": "MLI", "Senegal": "SEN", "Burkina Faso": "BFA", "Togo": "TGO", "Cameroon": "CMR",
    "Zambia": "ZMB", "Zimbabwe": "ZWE", "Mozambique": "MOZ", "Malawi": "MWI", "Rwanda": "RWA",
    "Sudan": "SDN", "South Sudan": "SSD", "Somalia": "SOM", "Eritrea": "ERI", "Djibouti": "DJI",
    "Angola": "AGO", "Namibia": "NAM", "Botswana": "BWA", "Lesotho": "LSO", "Eswatini": "SWZ",
    "Madagascar": "MDG", "Mauritius": "MUS", "Cabo Verde": "CPV", "Gambia": "GMB", "Guinea": "GIN",
    "Sierra Leone": "SLE", "Liberia": "LBR", "Cote d'Ivoire": "CIV", "Benin": "BEN", "Niger": "NER",
    "Chad": "TCD", "Central Africa": "CAF", "Congo": "COG", "DR Congo": "COD", "Gabon": "GAB",
    "Brazil": "BRA", "Mexico": "MEX", "Argentina": "ARG", "Chile": "CHL", "Colombia": "COL",
    "Peru": "PER", "Bolivia": "BOL", "Ecuador": "ECU", "Venezuela": "VEN", "Cuba": "CUB",
    "Haiti": "HTI", "Guatemala": "GTM", "Honduras": "HND", "El Salvador": "SLV", "Nicaragua": "NIC",
    "Panama": "PAN", "Costa Rica": "CRI", "Jamaica": "JAM", "United States": "USA", "Canada": "CAN",
    "Japan": "JPN", "South Korea": "KOR", "North Korea": "PRK", "Mongolia": "MNG", "Vietnam": "VNM", "Thailand": "THA",
    "Indonesia": "IDN", "Philippines": "PHL", "Malaysia": "MYS", "Singapore": "SGP",
    "Myanmar": "MMR", "Cambodia": "KHM", "Laos": "LAO", "Sri Lanka": "LKA", "Nepal": "NPL",
    "Bhutan": "BTN", "Pakistan": "PAK", "Afghanistan": "AFG", "Iran": "IRN", "Iraq": "IRQ",
    "Syria": "SYR", "Yemen": "YEM", "Saudi Arabia": "SAU", "UAE": "ARE", "Israel": "ISR",
    "Jordan": "JOR", "Lebanon": "LBN", "Turkiye": "TUR", "Egypt": "EGY", "Libya": "LBY",
    "Tunisia": "TUN", "Algeria": "DZA", "Morocco": "MAR", "Mauritania": "MRT",
    "United Kingdom": "GBR", "France": "FRA", "Germany": "DEU", "Spain": "ESP", "Italy": "ITA",
    "Portugal": "PRT", "Netherlands": "NLD", "Belgium": "BEL", "Switzerland": "CHE", "Austria": "AUT",
    "Sweden": "SWE", "Norway": "NOR", "Denmark": "DNK", "Finland": "FIN", "Iceland": "ISL", "Ireland": "IRL",
    "Poland": "POL", "Ukraine": "UKR", "Romania": "ROU", "Serbia": "SRB", "Greece": "GRC",
    "Russia": "RUS", "Australia": "AUS", "New Zealand": "NZL", "Papua New Guinea": "PNG", "Fiji": "FJI",
    "Tonga": "TON", "Samoa": "WSM", "Vanuatu": "VUT", "Tuvalu": "TUV", "Nauru": "NRU",
    "Palau": "PLW", "Cook Islands": "COK", "Greenland": "GRL", "Brunei": "BRN", "Maldives": "MDV",
    "Bhutan": "BTN", "Timor-Leste": "TLS", "Kiribati": "KIR", "Marshall Islands": "MHL", "Micronesia": "FSM",
}


class DataWarehouse:
    """An in-memory index of the clean sets and result tables (a real RAG's 'vectorised corpus' is replaced here by structured tables)."""

    def __init__(self):
        """Load the master table into memory."""
        self.master = pd.read_parquet(P / "offgrid_master.parquet")
        self.dqi = pd.read_csv(T / "dqi_scores.csv")
        self.rev = pd.read_csv(T / "revision_country.csv")
        self.fusion = pd.read_csv(T / "reconciliation_fusion.csv")
        self.ladder = pd.read_csv(T / "conceptual_ladder.csv")
        self.rank = pd.read_csv(T / "sdg7_ranking_with_ci.csv")
        self.ne = pd.read_csv(T / "nameplate_vs_energy_index.csv")
        self.ref = pd.read_parquet(P / "country_reference.parquet")
        self.name2iso = {n.lower(): i for i, n in zip(self.ref["iso3"], self.ref["irena_name"])}
        self.iso2name = dict(zip(self.ref["iso3"], self.ref["irena_name"]))

    def resolve_country(self, text: str) -> str | None:
        """Resolve a free-text country mention to an ISO3 code via regex."""
        m = re.search(r"\b([A-Z]{3})\b", text)
        if m and m.group(1) in self.iso2name:
            return m.group(1)
        for nm, iso in self.name2iso.items():
            if nm and nm in text.lower():
                return iso
        for zh, iso in sorted(NAME_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if zh in text:
                return iso
        return None


def answer_capacity(dw: DataWarehouse, iso: str, year: int) -> str:
    """Answer a capacity lookup for one country-year from the warehouse."""
    r = dw.master[(dw.master["iso3"] == iso) & (dw.master["year"] == year)]
    if not len(r):
        return f"{dw.iso2name.get(iso, iso)} has no record in the off-grid master for {year} (missingness as evidence: possibly unreported)."
    r = r.iloc[0]
    out = [f"{dw.iso2name.get(iso, iso)} ({iso}) off-grid installations in {year} ≈ "
           f"{r['offgrid_renewable_capacity_mw']:.1f} MW"
            + (f", per capita {r['offgrid_renewable_w_per_capita']:.1f} W" if pd.notna(r["offgrid_renewable_w_per_capita"]) else "")]
    d = dw.dqi[(dw.dqi["iso3"] == iso) & (dw.dqi["year"] == year)]
    if len(d):
        out.append(f"DQI={d.iloc[0]['dqi']:.0f}/100")
    rv = dw.rev[dw.rev["iso3"] == iso]
    if len(rv) and pd.notna(rv.iloc[0]["rel_abs_mean"]):
        out.append(f"mean revision magnitude 2021→2024 {rv.iloc[0]['rel_abs_mean']:.0%}")
    return "; ".join(out) + ". Source: IRENA 2024 + this study's DQI/revision history."


def answer(dw: DataWarehouse, q: str) -> str:
    """Route a natural-language question to the retrieval answer (demo)."""
    q0 = q
    year = None
    m = re.search(r"(19[89]\d|20[0-2]\d)", q)
    if m:
        year = int(m.group(1))
    iso = dw.resolve_country(q)
    if iso and year and ("off-grid" in q or "installations" in q or " mw" in q.lower()):
        return answer_capacity(dw, iso, year)
    if "quality" in q or "dqi" in q.lower():
        y = year or 2022
        d = dw.dqi[dw.dqi["year"] == y].nsmallest(5, "dqi")
        return (f"The 5 lowest-DQI countries in {y}:" +
                "; ".join(f"{r.iso3}({r.dqi:.0f})" for r in d.itertuples()) +
                ". Source: this study's DQI (a descriptive audit score, not a reliability probability).")
    if "revision" in q.lower():
        d = dw.rev.nlargest(5, "rel_abs_mean")
        return ("The 5 most heavily revised countries 2021→2024:" +
                "; ".join(f"{r.iso3}({r.rel_abs_mean:.0%})" for r in d.itertuples()) +
                ". Source: IRENA 2021 vs 2024 aligned cell by cell.")
    if "nameplate" in q or "effective" in q or "energy index" in q:
        d = dw.ne.reindex(dw.ne["nameplate_rank"].sort_values().index)
        d = d[d["nameplate_wc"] > 0]
        top = d.head(5)
        return ("Off-grid solar nameplate per-capita top 5 and their irradiation-normalised energy-index ranks:" +
                "; ".join(f"{r.iso3} nameplate#{int(r.nameplate_rank)}→energy index#{int(r.energy_index_rank)}"
                          for r in top.itertuples()) +
                ". The index is not reliable capacity. Source: IRENA 2024 + PV-GIS GHI.")
    if "share" in q or "fraction" in q:
        d = dw.ladder.nlargest(5, "offgrid_share")[["iso3", "offgrid_share"]]
        return ("The 5 countries with the highest off-grid share of renewable installations:" +
                "; ".join(f"{r.iso3}({r.offgrid_share:.0%})" for r in d.itertuples()) +
                ". Source: IRENA 2024.")
    if "ranking" in q or "7.b.1" in q or "7b1" in q:
        d = dw.rank.head(10)
        return ("Off-grid renewable capacity top 10:" +
                "; ".join(f"#{int(r['rank'])} {r['iso3']}({r['offgrid_renewable_capacity_w_per_capita']:.0f} W/person)"
                          for _, r in d.iterrows()) +
                ". Ranking significance requires the pairwise difference-interval table. Source: this study's layered Monte Carlo.")
    if iso:
        r = dw.ladder[dw.ladder["iso3"] == iso]
        if len(r):
            r = r.iloc[0]
            return (f"{dw.iso2name.get(iso, iso)} conceptual ladder (2022): nameplate {r['L1_nameplate_mw']:.0f} MW, "
                    f"energy index {r['L2_energy_index_mw']:.0f} MW, available {r['L4_kwh_per_capita']:.0f} kWh/person, "
                    f"electrification rate {r['L6_access_pct'] if pd.notna(r['L6_access_pct']) else float('nan'):.0f}%. "
                    "Source: IRENA 2024 + conceptual ladder L1–L6.")
    return (f"Could not parse the question '{q0}'. Try: a country's off-grid installations in a given year / the most heavily revised countries / lowest DQI / "
            "nameplate vs energy-index ranking / highest off-grid share / off-grid renewable capacity ranking.")


def main() -> int:
    """Run the retrieval demo loop."""
    dw = DataWarehouse()
    questions = [
        "How much off-grid capacity did Kenya have in 2020",
        "IND 2022 off-grid installations",
        "the 5 countries with the lowest DQI in 2022",
        "which countries were revised most heavily from 2021 to 2024",
        "what is the nameplate vs energy-index ranking about",
        "who are the top 10 countries by per-capita off-grid renewable capacity",
        "which countries have the highest off-grid share",
    ]
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            print(f"\nQ: {q}\nA: {answer(dw, q)}")
    else:
        print("=" * 78)
        print("OffGrid-SDG7 · RAG demo — ask the data warehouse (5+ live question demos)")
        print("=" * 78)
        for q in questions:
            print(f"\nQ: {q}\nA: {answer(dw, q)}")
        print("\n" + "=" * 78)
        print("Tip: python src/12_rag_demo.py \"your question\" for interactive questioning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
