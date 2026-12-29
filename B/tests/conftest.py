"""Shared fixtures: scratch directories and tiny synthetic tables."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import COUNTRY_CODES, ISO3_TO_REGION  # noqa: E402


@pytest.fixture
def tmp_repo(tmp_path, monkeypatch) -> Path:
    """Redirect common.* path constants to a scratch repo (no side effects)."""
    import common

    for name in ("RAW_DIR", "PROCESSED_DIR", "TABLES_DIR", "FIGURES_DIR",
                 "DOCS_DIR", "SOURCES_FILE"):
        monkeypatch.setattr(common, name, tmp_path / name.lower())
    for name in ("RAW_DIR", "PROCESSED_DIR", "TABLES_DIR", "FIGURES_DIR",
                 "DOCS_DIR"):
        getattr(common, name).mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def sample_capacity() -> pd.DataFrame:
    """A toy capacity table exercising the stock-logic layer."""
    return pd.DataFrame({
        "iso3": ["DEU"] * 5 + ["USA"] * 5,
        "entity": ["Germany"] * 5 + ["United States"] * 5,
        "year": [2020, 2021, 2022, 2023, 2024] * 2,
        "technology": ["solar_pv"] * 10,
        "capacity_mw": [50.0, 60.0, 75.0, 140.0, 150.0]   # DEU: huge pulse in 2023
                 + [100.0, 120.0, 110.0, 120.0, 120.0],  # USA: decline in 2022
        "region": ["Europe & Central Asia"] * 5 + ["North America"] * 5,
    })


@pytest.fixture
def sample_generation() -> pd.DataFrame:
    """A toy generation table: DEU impossible CF in 2024, USA healthy."""
    return pd.DataFrame({
        "iso3": ["DEU", "DEU", "USA", "USA"],
        "entity": ["Germany", "Germany", "United States", "United States"],
        "year": [2023, 2024, 2023, 2024],
        "technology": ["solar_pv"] * 4,
        "generation_gwh": [70.0, 1400.0, 260.0, 300.0],
        "region": ["Europe & Central Asia", "Europe & Central Asia",
                   "North America", "North America"],
    })


def test_country_codes_are_consistent():
    """Every region-mapped code is in COUNTRY_CODES and regions are known."""
    assert COUNTRY_CODES == set(ISO3_TO_REGION)
    assert ISO3_TO_REGION["XKX"] == "Europe & Central Asia"
    assert ISO3_TO_REGION["HND"] == "Latin America & Caribbean"
