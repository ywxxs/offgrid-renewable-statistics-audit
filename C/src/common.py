
"""Shared utilities for the IRENA off-grid AI-for-Science project (OffGrid-AI).

Centralises paths, plotting style, provenance sidecars and small helpers so
every pipeline module reads/writes data the same way.

Conventions (from the project methodology document, section 8.4):
  * all paths are relative to the repository root;
  * every processed file gets a JSON sidecar recording cleaning operations;
  * figures are written twice (.png for README, .svg for submission);
  * every headline number is defined as a constant with a source comment.
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import hashlib
import pathlib
from typing import Any, Dict, Iterable, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
DATA_META = ROOT / "data" / "metadata"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
DOCS = ROOT / "docs"

DATA_CONTRACT_VERSION = 3
AUTHORITATIVE_CAPACITY = DATA_PROC / "offgrid_renewable_capacity_panel.parquet"
AUTHORITATIVE_BENEFICIARIES = DATA_PROC / "offgrid_renewable_beneficiaries_panel.parquet"
AUTHORITATIVE_TOTAL_RENEWABLE = DATA_PROC / "total_renewable_capacity_panel.parquet"
UPSTREAM_AUTHORITY = ROOT.parent / "A" / "data" / "processed" / "offgrid_renewable_capacity_panel.parquet"
AUDIT_BASELINE_CAPACITY = DATA_PROC / "audit_baseline_capacity_panel.parquet"
AUDIT_BASELINE_BENEFICIARIES = DATA_PROC / "audit_baseline_beneficiaries_panel.parquet"

CAPACITY_REQUIRED_COLUMNS = {
    "iso3", "country", "region", "un_subregion", "year", "tech_group",
    "subtech", "technology", "technology_leaf", "capacity_mw", "family", "data_type",
    "energy_scope", "grid_scope", "supply_scope", "stock_type", "stock_flow",
    "is_leaf", "source_vintage", "included_in_total",
}
BENEFICIARY_REQUIRED_COLUMNS = {
    "iso3", "country", "region", "un_subregion", "year", "technology",
    "beneficiaries_thousand", "data_type", "energy_scope", "supply_scope",
}


def file_sha256(path: pathlib.Path) -> str:
    """Return a stable SHA-256 for provenance and leakage audits."""
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_authoritative_capacity() -> pd.DataFrame:
    """Load and validate the sole authoritative electricity-only capacity panel."""
    import pandas as pd
    frame = pd.read_parquet(AUTHORITATIVE_CAPACITY)
    missing = CAPACITY_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"authoritative capacity panel missing columns: {sorted(missing)}")
    if not frame["data_type"].eq("ELECCAP").all():
        raise ValueError("authoritative capacity panel contains non-ELECCAP rows")
    if not frame["energy_scope"].eq("renewable").all():
        raise ValueError("authoritative capacity panel contains non-renewable rows")
    if not frame["supply_scope"].eq("offgrid").all():
        raise ValueError("authoritative capacity panel contains non-off-grid rows")
    if not frame["grid_scope"].eq("off_grid").all():
        raise ValueError("authoritative capacity panel contains non-off-grid grid_scope rows")
    if not frame["stock_type"].eq("reported_gross").all():
        raise ValueError("authoritative capacity panel contains non-reported-gross stock")
    if not frame["included_in_total"].all():
        raise ValueError("authoritative capacity panel contains rows excluded from total")
    if not frame["technology_leaf"].eq(frame["technology"]).all():
        raise ValueError("technology_leaf must match the selected leaf technology")
    if not frame["is_leaf"].all():
        raise ValueError("authoritative capacity panel contains parent/child rows")
    if frame["capacity_mw"].isna().any() or (frame["capacity_mw"] < 0).any():
        raise ValueError("authoritative capacity panel contains missing/negative capacity")
    if frame.duplicated(["iso3", "year", "technology"]).any():
        raise ValueError("authoritative capacity panel has duplicate keys")
    return frame


def load_authoritative_beneficiaries() -> pd.DataFrame:
    """Load and validate the sole authoritative ELECACC beneficiary panel."""
    import pandas as pd
    frame = pd.read_parquet(AUTHORITATIVE_BENEFICIARIES)
    missing = BENEFICIARY_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"authoritative beneficiaries panel missing columns: {sorted(missing)}")
    if not frame["data_type"].eq("ELECACC").all():
        raise ValueError("authoritative beneficiaries panel contains non-ELECACC rows")
    if frame["beneficiaries_thousand"].isna().any():
        raise ValueError("authoritative beneficiaries panel contains missing values")
    if (frame["beneficiaries_thousand"] < 0).any():
        raise ValueError("authoritative beneficiaries panel contains negative values")
    if frame.duplicated(["iso3", "year", "technology"]).any():
        raise ValueError("authoritative beneficiaries panel has duplicate keys")
    return frame


def load_country_year_master() -> pd.DataFrame:
    """Load the country-year covariate master."""
    import pandas as pd
    return pd.read_parquet(DATA_PROC / "country_year_master.parquet")


def load_total_renewable_capacity() -> pd.DataFrame:
    """Load the separate total-renewable capacity panel used by SDG reporting."""
    import pandas as pd
    return pd.read_parquet(AUTHORITATIVE_TOTAL_RENEWABLE)


# IRENA's own reported fossil-fuel benchmark, 2023 (RPGC 2023, Table S1 notes)
FOSSIL_FUEL_LCOE_2023 = 0.100  # USD/kWh, IRENA 2023 fossil range midpoint
# IRENA utility-scale solar PV LCOE 2023 (RPGC 2023, Table S1)
IRENA_LCOE_2023 = {
    "solar_pv": {"2010": 0.460, "2023": 0.044, "cost_2010": 5310, "cost_2023": 758,
                 "cf_2010": 0.14, "cf_2023": 0.16},
    "onshore_wind": {"2010": 0.111, "2023": 0.033, "cost_2010": 2272, "cost_2023": 1160,
                     "cf_2010": 0.27, "cf_2023": 0.36},
    "offshore_wind": {"2010": 0.203, "2023": 0.075, "cost_2010": 5409, "cost_2023": 2800,
                      "cf_2010": 0.38, "cf_2023": 0.41},
    "csp": {"2010": 0.393, "2023": 0.117, "cost_2010": 10453, "cost_2023": 6589,
            "cf_2010": 0.30, "cf_2023": 0.55},
    "hydropower": {"2010": 0.043, "2023": 0.057, "cost_2010": 1459, "cost_2023": 2806,
                   "cf_2010": 0.44, "cf_2023": 0.53},
    "bioenergy": {"2010": 0.084, "2023": 0.072, "cost_2010": 3010, "cost_2023": 2730,
                  "cf_2010": 0.72, "cf_2023": 0.72},
    "geothermal": {"2010": 0.054, "2023": 0.071, "cost_2010": 3011, "cost_2023": 4589,
                   "cf_2010": 0.87, "cf_2023": 0.82},
}

# Hours in a (leap-averaged) year, used for capacity-factor screening.
HOURS_PER_YEAR = 8760
# Physical screening bounds for PV capacity factors (see docs/METHOD.md).
PV_CF_MIN, PV_CF_MAX = 0.03, 0.30

# Consistent, light, journal-friendly plotting style.
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
}
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00", "#CC79A7", "#8B5CF6", "#64748B"]


def setup_style() -> None:
    """Apply the project plotting style."""
    mpl.rcParams.update(STYLE)
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=PALETTE)


def ensure_dirs() -> None:
    """Create the C output directories."""
    for d in (DATA_PROC, DATA_META, FIG, TAB, DOCS):
        d.mkdir(parents=True, exist_ok=True)


def write_sidecar(processed_path: pathlib.Path, ops: Dict[str, Any]) -> None:
    """Write the JSON provenance sidecar next to a processed file."""
    sidecar = processed_path.with_suffix(processed_path.suffix + ".json")
    sidecar.write_text(json.dumps(ops, indent=2, ensure_ascii=False, default=str),
                       encoding="utf-8")


def save_figure(fig: plt.Figure, name: str, caption: str,
                subfolder: Optional[str] = None) -> Dict[str, str]:
    """Save a figure as png+svg and write its caption into figures/_CAPTIONS.json."""
    out = FIG if subfolder is None else FIG / subfolder
    out.mkdir(parents=True, exist_ok=True)
    png = (out / name).with_suffix(".png")
    svg = (out / name).with_suffix(".svg")
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)
    book = FIG / "_CAPTIONS.json"
    data = json.loads(book.read_text(encoding="utf-8")) if book.exists() else {}
    prefix = name.split("_", 1)[0]
    if prefix.startswith("fig") and prefix[3:].isdigit():
        for old_name in list(data):
            if old_name.startswith(prefix + "_"):
                del data[old_name]
    data[name] = caption
    book.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"png": str(png), "svg": str(svg), "caption": caption}


def save_table(frame, name: str, notes: str = "") -> pathlib.Path:
    """Write a results table (CSV) and register notes."""
    import pandas as pd  # local import to keep module import light
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / name
    if isinstance(frame, pd.DataFrame):
        frame.to_csv(path, index=False)
    else:
        path.write_text(str(frame), encoding="utf-8")
    if notes:
        ledger = TAB / "_NOTES.json"
        data = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {}
        data[name] = notes
        ledger.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    return path


def log(*args: Any) -> None:
    """Print a C-prefixed log line."""
    print("[C]", *args)


def iter_years(start: int, end: int) -> Iterable[int]:
    """Inclusive year range."""
    return range(start, end + 1)
