"""Shared constants, dataset registry and helpers for the IRENA-B pipeline.

All paths are relative to the repository root so that ``make all`` is fully
reproducible from a fresh clone.  The registry below is the single source of
truth for every raw dataset used by the project; ``src/01_download.py`` reads
it to know *what* to fetch and ``data/raw/_SOURCES.json`` records *what was
actually fetched* (URL, date, SHA-256, size).
"""

from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------
# Filesystem layout (relative to repo root = parent of this file's package)
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
TABLES_DIR = ROOT_DIR / "tables"
FIGURES_DIR = ROOT_DIR / "figures"
DOCS_DIR = ROOT_DIR / "docs"

for _d in (RAW_DIR, PROCESSED_DIR, METADATA_DIR, TABLES_DIR, FIGURES_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SOURCES_FILE = RAW_DIR / "_SOURCES.json"

# --------------------------------------------------------------------------
# Physical constants and methodological thresholds
# --------------------------------------------------------------------------
# Average hours per (leap-cycle) year.  Used as the theoretical maximum
# generator-hours denominator when converting <generation>/<capacity> ratio to
# a capacity factor.  8760 h is the leap-cycle average (365.25 * 24), the
# convention adopted by IRENA/IEA/Ember statistics.
HOURS_PER_YEAR = 8760.0

# Technological capacity-factor (CF) bounds used by the physical-plausibility
# validation layer (Layer 4).  Values are engineering priors consistent with
# IRENA "Renewable Power Generation Costs" and NREL ATB reporting:
#   * Solar PV: best-resource deserts reach CF ~ 0.28 (DC-derating excluded);
#     no utility fleet sustains > 0.30 on an AC nameplate basis.
#   * Wind: onshore fleets 0.20-0.50, offshore to ~0.55.
#   * Geothermal: baseload, 0.60-0.95 (availability-limited).
#   * Any technology: CF > 0.95 is a hard screening ceiling (maintenance,
#     outages, resource variability); flags remain candidate inconsistencies
#     until capacity/generation timing and definitions are reconciled.
CF_BOUNDS = {
    "solar_pv": (0.03, 0.30),
    "wind": (0.05, 0.60),
    "geothermal": (0.30, 0.95),
    "hydropower": (0.10, 0.95),
    "bioenergy": (0.10, 0.95),
}
CF_HARD_UPPER = 0.95  # hard screening ceiling; not proof of source error
CF_HARD_LOWER = 0.0   # generation is non-negative

# Cross-source reconciliation thresholds (relative difference in %)
RECONCILIATION_INFO_THRESHOLD = 1.0    # <= 1%: consistent
RECONCILIATION_WARN_THRESHOLD = 5.0    # 1-5%: note (definition/calendar effects)
RECONCILIATION_FLAG_THRESHOLD = 10.0   # > 10%: unresolved discrepancy to attribute

# Latest complete data vintage.  The 2025 generation vintage is confirmed
# partial by the raw data itself (only 160 of 248 reporting entities carry
# values, and the plain "Africa"/"North America" series are zero-filled), so
# all headline cross-sectional statistics use 2024 while 2025 rows are retained
# in the time series with a vintage flag.  See docs/METHOD.md §2.4.
LATEST_YEAR = 2024
FIRST_YEAR = 2000
ANALYSIS_YEAR_SPAN = (FIRST_YEAR, LATEST_YEAR)

# Monte-Carlo uncertainty quantification
MC_DRAWS = 2000
RANDOM_SEED = 20250914

# --------------------------------------------------------------------------
# Region mapping (World Bank-style geographic regions, curated for the ISO3
# universe covered by the OWID/Ember data; territories are assigned by
# geography and small island states follow WB conventions).
# --------------------------------------------------------------------------
REGION_NORTH_AMERICA = "North America"
REGION_ECA = "Europe & Central Asia"
REGION_EAP = "East Asia & Pacific"
REGION_LAC = "Latin America & Caribbean"
REGION_MENA = "Middle East & North Africa"
REGION_SAS = "South Asia"
REGION_SSA = "Sub-Saharan Africa"

# Seven reporting regions; the mapping is intentionally exhaustive for every
# ISO3 code encountered in the raw data (214 in the generation dataset plus
# 13 further codes present only in the capacity datasets).
ISO3_TO_REGION = {
    # --- North America (WB convention incl. Bermuda) -----------------------
    "BMU": REGION_NORTH_AMERICA, "CAN": REGION_NORTH_AMERICA,
    "USA": REGION_NORTH_AMERICA,
    # --- Europe & Central Asia ---------------------------------------------
    "ALB": REGION_ECA, "AND": REGION_ECA, "ARM": REGION_ECA, "AUT": REGION_ECA,
    "AZE": REGION_ECA, "BEL": REGION_ECA, "BGR": REGION_ECA, "BIH": REGION_ECA,
    "BLR": REGION_ECA, "CHE": REGION_ECA, "CYP": REGION_ECA, "CZE": REGION_ECA,
    "DEU": REGION_ECA, "DNK": REGION_ECA, "ESP": REGION_ECA, "EST": REGION_ECA,
    "FIN": REGION_ECA, "FRA": REGION_ECA, "FRO": REGION_ECA, "GBR": REGION_ECA,
    "GEO": REGION_ECA, "GIB": REGION_ECA, "GGY": REGION_ECA, "GRC": REGION_ECA,
    "GRL": REGION_ECA, "HRV": REGION_ECA, "HUN": REGION_ECA, "IMN": REGION_ECA,
    "IRL": REGION_ECA, "ISL": REGION_ECA, "ITA": REGION_ECA, "JEY": REGION_ECA,
    "KAZ": REGION_ECA, "KGZ": REGION_ECA, "LIE": REGION_ECA, "LTU": REGION_ECA,
    "LUX": REGION_ECA, "LVA": REGION_ECA, "MCO": REGION_ECA, "MDA": REGION_ECA,
    "MKD": REGION_ECA, "MNE": REGION_ECA, "NLD": REGION_ECA, "NOR": REGION_ECA,
    "POL": REGION_ECA, "PRT": REGION_ECA, "ROU": REGION_ECA, "RUS": REGION_ECA,
    "SJM": REGION_ECA, "SMR": REGION_ECA, "SRB": REGION_ECA, "SVK": REGION_ECA,
    "SVN": REGION_ECA, "SWE": REGION_ECA, "TJK": REGION_ECA, "TKM": REGION_ECA,
    "UKR": REGION_ECA, "UZB": REGION_ECA, "VAT": REGION_ECA,
    # --- East Asia & Pacific ------------------------------------------------
    "ASM": REGION_EAP, "AUS": REGION_EAP, "BRN": REGION_EAP, "CHN": REGION_EAP,
    "COK": REGION_EAP, "FJI": REGION_EAP, "FSM": REGION_EAP, "GUM": REGION_EAP,
    "HKG": REGION_EAP, "IDN": REGION_EAP, "JPN": REGION_EAP, "KHM": REGION_EAP,
    "KIR": REGION_EAP, "KOR": REGION_EAP, "LAO": REGION_EAP, "MAC": REGION_EAP,
    "MHL": REGION_EAP, "MNP": REGION_EAP, "MMR": REGION_EAP, "MNG": REGION_EAP,
    "MYS": REGION_EAP, "NCL": REGION_EAP, "NIU": REGION_EAP, "NRU": REGION_EAP,
    "NZL": REGION_EAP, "PHL": REGION_EAP, "PLW": REGION_EAP,
    "PNG": REGION_EAP, "PRK": REGION_EAP, "PYF": REGION_EAP, "SGP": REGION_EAP,
    "SLB": REGION_EAP, "THA": REGION_EAP, "TKL": REGION_EAP, "TLS": REGION_EAP,
    "TON": REGION_EAP, "TUV": REGION_EAP, "TWN": REGION_EAP, "VNM": REGION_EAP,
    "VUT": REGION_EAP, "WLF": REGION_EAP, "WSM": REGION_EAP,
    # --- Latin America & Caribbean ------------------------------------------
    "ABW": REGION_LAC, "AIA": REGION_LAC, "ARG": REGION_LAC, "ATG": REGION_LAC,
    "BES": REGION_LAC, "BHS": REGION_LAC, "BLM": REGION_LAC, "BLZ": REGION_LAC,
    "BOL": REGION_LAC, "BRA": REGION_LAC, "BRB": REGION_LAC, "CHL": REGION_LAC,
    "COL": REGION_LAC, "CRI": REGION_LAC, "CUB": REGION_LAC, "CUW": REGION_LAC,
    "CYM": REGION_LAC, "DMA": REGION_LAC, "DOM": REGION_LAC, "ECU": REGION_LAC,
    "FLK": REGION_LAC, "GLP": REGION_LAC, "GRD": REGION_LAC, "GTM": REGION_LAC,
    "GUF": REGION_LAC, "GUY": REGION_LAC, "HND": REGION_LAC, "HTI": REGION_LAC,
    "JAM": REGION_LAC, "KNA": REGION_LAC, "LCA": REGION_LAC, "MAF": REGION_LAC,
    "MEX": REGION_LAC, "MSR": REGION_LAC, "MTQ": REGION_LAC, "NIC": REGION_LAC,
    "PAN": REGION_LAC, "PER": REGION_LAC, "PRI": REGION_LAC, "PRY": REGION_LAC,
    "SGS": REGION_LAC, "SLV": REGION_LAC, "SUR": REGION_LAC, "SXM": REGION_LAC,
    "TCA": REGION_LAC, "SPM": REGION_LAC, "TTO": REGION_LAC, "URY": REGION_LAC,
    "VCT": REGION_LAC,
    "VEN": REGION_LAC, "VGB": REGION_LAC, "VIR": REGION_LAC, "ANT": REGION_LAC,
    # --- Middle East & North Africa (WB convention incl. Malta & Turkey) ----
    "ARE": REGION_MENA, "BHR": REGION_MENA, "DJI": REGION_MENA, "DZA": REGION_MENA,
    "EGY": REGION_MENA, "IRN": REGION_MENA, "IRQ": REGION_MENA, "ISR": REGION_MENA,
    "JOR": REGION_MENA, "KWT": REGION_MENA, "LBN": REGION_MENA, "LBY": REGION_MENA,
    "MAR": REGION_MENA, "MLT": REGION_MENA, "OMN": REGION_MENA, "PSE": REGION_MENA,
    "QAT": REGION_MENA, "SAU": REGION_MENA, "SYR": REGION_MENA, "TUN": REGION_MENA,
    "TUR": REGION_MENA, "YEM": REGION_MENA,
    # --- South Asia ----------------------------------------------------------
    "AFG": REGION_SAS, "BGD": REGION_SAS, "BTN": REGION_SAS, "IND": REGION_SAS,
    "LKA": REGION_SAS, "MDV": REGION_SAS, "NPL": REGION_SAS, "PAK": REGION_SAS,
    # --- Sub-Saharan Africa --------------------------------------------------
    "AGO": REGION_SSA, "BDI": REGION_SSA, "BEN": REGION_SSA, "BFA": REGION_SSA,
    "BWA": REGION_SSA, "CAF": REGION_SSA, "CIV": REGION_SSA, "CMR": REGION_SSA,
    "COD": REGION_SSA, "COG": REGION_SSA, "COM": REGION_SSA, "CPV": REGION_SSA,
    "ERI": REGION_SSA, "ESH": REGION_SSA, "ETH": REGION_SSA, "GAB": REGION_SSA,
    "GHA": REGION_SSA, "GIN": REGION_SSA, "GMB": REGION_SSA, "GNB": REGION_SSA,
    "GNQ": REGION_SSA, "KEN": REGION_SSA, "LBR": REGION_SSA, "LSO": REGION_SSA,
    "MDG": REGION_SSA, "MLI": REGION_SSA, "MOZ": REGION_SSA, "MRT": REGION_SSA,
    "MUS": REGION_SSA, "MWI": REGION_SSA, "MYT": REGION_SSA, "NAM": REGION_SSA,
    "NER": REGION_SSA, "NGA": REGION_SSA, "REU": REGION_SSA, "RWA": REGION_SSA,
    "SDN": REGION_SSA,
    "SEN": REGION_SSA, "SLE": REGION_SSA, "SHN": REGION_SSA, "SOM": REGION_SSA,
    "SSD": REGION_SSA, "STP": REGION_SSA, "SWZ": REGION_SSA, "SYC": REGION_SSA,
    "TCD": REGION_SSA, "TGO": REGION_SSA, "TZA": REGION_SSA, "UGA": REGION_SSA,
    "ZAF": REGION_SSA, "ZMB": REGION_SSA, "ZWE": REGION_SSA,
    # --- Kosovo (user-assigned code, see ENTITY_CODE_FIXES) ------------------
    "XKX": REGION_ECA,
}

#: The authoritative set of country codes (used to keep World Bank API
#: aggregates such as AFE/ARB/HIC out of the country tables).
COUNTRY_CODES = set(ISO3_TO_REGION)

# Kosovo carries no ISO3 code in the OWID/Ember extracts; the unofficial
# user-assigned code XKX is attached so it is treated as a country rather than
# an aggregate (documented in docs/METHOD.md §2.2).
ENTITY_CODE_FIXES = {"Kosovo": "XKX"}

# Named geographic aggregates that are deliberately KEPT (not dropped) for the
# world/regional time series and the cross-source reconciliation analysis.
AGGREGATE_ENTITIES = {
    "World", "Africa", "Asia", "Europe", "North America", "Oceania",
    "South America", "European Union (27)",
}
# OWID/Ember regional series tagged with their source publisher; these pairs
# are the basis of the Ember-vs-Energy-Institute cross-source reconciliation.
CROSS_SOURCE_REGION_PAIRS = [
    ("Africa", "Africa (EI)"),
    ("Asia Pacific (EI)", None),
    ("Europe", "Europe (EI)"),
    ("North America", "North America (EI)"),
    ("Middle East (EI)", None),
    ("OECD (EI)", None),
    ("South and Central America (EI)", None),
]

REGIONS = [
    REGION_NORTH_AMERICA, REGION_ECA, REGION_EAP, REGION_LAC,
    REGION_MENA, REGION_SAS, REGION_SSA,
]



OWID_GRAPHER_BASE = "https://ourworldindata.org/grapher/{slug}.csv"

DATASETS = {
    # ---- primary: generation by source (Ember, via OWID) ------------------
    "generation_by_source": {
        "slug": "electricity-prod-source-stacked",
        "expected_sha256": "d0d53f0d260a3cd2dd0bbf9343d55222e27637c41b41436536a75580e40838c7",
        "variable": "electricity_generation",
        "unit": "TWh",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "primary generation source by technology",
        "license": "CC-BY-4.0 (OWID); Ember data free to use with attribution",
    },
    # ---- primary: installed capacity by technology (Ember, via OWID) ------
    "capacity_solar_pv": {
        "slug": "installed-solar-pv-capacity",
        "expected_sha256": "b67451e97291c42cd655f8658e785b980216f26fdfb0725aaf7bc5e846ae8c95",
        "variable": "installed_capacity",
        "technology": "solar_pv",
        "unit": "GW",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "primary capacity source - solar PV",
        "license": "CC-BY-4.0 (OWID); Ember data free to use with attribution",
    },
    "capacity_wind": {
        "slug": "cumulative-installed-wind-energy-capacity-gigawatts",
        "expected_sha256": "63899819a07fd41c8255361029ad451228dad3439be65033924fe36db868c977",
        "variable": "installed_capacity",
        "technology": "wind",
        "unit": "GW",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "primary capacity source - wind (onshore + offshore)",
        "license": "CC-BY-4.0 (OWID); Ember data free to use with attribution",
    },
    "capacity_geothermal": {
        "slug": "installed-geothermal-capacity",
        "expected_sha256": "1277a33ba8259845abb4fcc9d7b4830f48b3e3b900add8140cc8a3bb120cae21",
        "variable": "installed_capacity",
        "technology": "geothermal",
        "unit": "MW",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "primary capacity source - geothermal",
        "license": "CC-BY-4.0 (OWID); Ember data free to use with attribution",
    },
    # ---- denominators and cross-source validation -------------------------
    "population": {
        "slug": "population",
        "expected_sha256": "6e72d4ffe8f0e940df60c90b13c8ad6eda85043b995b244e8b3e20b1e833b541",
        "variable": "population",
        "unit": "persons",
        "publisher": "UN World Population Prospects (2024 revision)",
        "distributor": "Our World in Data Grapher",
        "role": "denominator for per-capita indicators",
        "license": "CC-BY-4.0 (OWID); UN WPP free to use with attribution",
    },
    "electricity_mix_total": {
        "slug": "electricity-mix",
        "expected_sha256": "50d5d8eb0b22c6ede1553f190705dd911f5aba5c4227bc4bc7cdf04b10ea6d53",
        "variable": "total_electricity",
        "unit": "TWh",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "cross-source validation of generation totals",
        "license": "CC-BY-4.0 (OWID)",
    },
    "share_elec_by_source": {
        "slug": "share-elec-by-source",
        "expected_sha256": "3f0ad9b923cf6200b87e909d1f9e1b446b9794bdc99faed24db530d3bc73d424",
        "variable": "share_of_generation",
        "unit": "%",
        "publisher": "Ember, Yearly Electricity Data",
        "distributor": "Our World in Data Grapher",
        "role": "cross-source validation of generation shares",
        "license": "CC-BY-4.0 (OWID)",
    },
    "solar_pv_price_vs_capacity": {
        "slug": "solar-pv-prices-vs-cumulative-capacity",
        "expected_sha256": "6efdef913762771ab604677e8b1833fd7987863c937367317ca9c9436e036d49",
        "variable": "module_price_and_cumulative_capacity",
        "unit": "USD-2015/W and GW",
        "publisher": "Our World in Data (compilation)",
        "distributor": "Our World in Data Grapher",
        "role": "optional learning-curve context for Discussion",
        "license": "CC-BY-4.0 (OWID)",
    },
    # ---- second population source: World Bank API (dated vintage) ---------
    # Purpose (i) extend population denominator to 2024, one year beyond the
    # UN WPP series distributed by OWID (which ends in 2023); (ii) provide a
    # related second series for reconciliation. WDI draws on UN WPP and
    # national census inputs, so cross-source spread is a lower-bound
    # population uncertainty diagnostic, not an independent replicate
    # (METHOD.md §4.3).
    "wb_population": {
        "fetcher": "worldbank_json",
        "url": (
            "https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL"
            "?format=json&per_page=20000&date=2000:2024"
        ),
        "slug": None,
        "filename": "wb_population.csv",
        "expected_sha256": "fff0aba747cc17a18308bd1abd52eea08b768dfb274a1a678903dc46511f2c86",
        "variable": "population",
        "unit": "persons",
        "publisher": "World Bank, World Development Indicators (API, v2)",
        "distributor": "World Bank API",
        "role": "related second population source - 2024 denominator + lower-bound spread diagnostic",
        "license": "World Bank data: free to use with attribution (CC-BY-4.0)",
    },
}

# Explicit source-lineage assumptions.  Correlation is diagnostic only; it
# cannot establish independence.  The World Bank WDI population series draws on
# UN WPP and national census inputs, so it is treated as sharing upstream
# ancestry with the UN WPP series rather than as an independent replicate.
SOURCE_LINEAGE_GROUPS = {
    "un_wpp_owid": "UN_WPP_family",
    "world_bank_wdi": "UN_WPP_family",
}

# OWID-style electricity source taxonomy -> project taxonomy (IRENA-aligned).
# The left-hand names are the exact column headers used by the generation
# dataset; mapping them once keeps downstream code technology-agnostic.
TAXONOMY_MAP = {
    "Solar": "solar_pv",
    "Wind": "wind",
    "Hydropower": "hydropower",
    "Bioenergy": "bioenergy",
    "Other renewables": "other_renewables",
    "Geothermal": "geothermal",
    "Coal": "coal",
    "Gas": "gas",
    "Oil": "oil",
    "Nuclear": "nuclear",
}

# Technologies treated as "renewable" in this project (Ember/OWID convention,
# which excludes traditional biomass from modern renewables).
RENEWABLE_TECHS = {
    "solar_pv", "wind", "hydropower", "bioenergy",
    "geothermal", "other_renewables",
}


def project_info() -> dict:
    """Static project metadata reused by README/docs generation."""
    return {
        "title": "Reporting-Country Solar, Wind and Geothermal Capacity "
                 "and Global Renewable Generation: An End-to-End "
                 "Statistical Pipeline",
        "version": "1.1.0",
        "year_range": ANALYSIS_YEAR_SPAN,
    }


def load_sources() -> dict:
    """Read the raw-source provenance file, or return an empty record."""
    if SOURCES_FILE.exists():
        return json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    return {}


def save_sources(record: dict) -> None:
    """Atomically write the raw-source provenance file."""
    tmp = SOURCES_FILE.with_name(SOURCES_FILE.name + ".part")
    tmp.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(SOURCES_FILE)
