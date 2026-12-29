"""Tests for the reproducible VIIRS annual-composite validation module."""

from __future__ import annotations

import hashlib
import importlib
import math
import pathlib
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

viirs = importlib.import_module("34_viirs_validation")


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        for start in range(0, len(self.payload), chunk_size):
            yield self.payload[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None


class _FakeSession:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def get(self, url, stream: bool, timeout):
        assert stream is True
        assert url == "https://example.invalid/viirs.tif"
        self.calls += 1
        return _FakeResponse(self.payload)


def test_download_is_atomic_hash_verified_and_cached(tmp_path):
    payload = b"synthetic VIIRS cache fixture\x00\x01"
    expected = hashlib.sha256(payload).hexdigest()
    destination = tmp_path / "viirs_fixture.zip"
    session = _FakeSession(payload)

    first = viirs.download_cached(
        "https://example.invalid/viirs.tif", destination,
        expected_sha256=expected, expected_bytes=len(payload), opener=session)
    second = viirs.download_cached(
        "https://example.invalid/viirs.tif", destination,
        expected_sha256=expected, expected_bytes=len(payload), opener=session)

    assert first["cache_status"] == "downloaded_verified"
    assert second["cache_status"] == "hit_verified"
    assert session.calls == 1
    assert destination.read_bytes() == payload
    assert not list(tmp_path.glob("*.part"))

    destination.write_bytes(b"corrupt".ljust(len(payload), b"!"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        viirs.download_cached(
            "https://example.invalid/viirs.tif", destination,
            expected_sha256=expected, expected_bytes=len(payload), opener=session)


def test_failed_hash_does_not_publish_partial_file(tmp_path):
    destination = tmp_path / "viirs_fixture.tif"
    session = _FakeSession(b"actual bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        viirs.download_cached(
            "https://example.invalid/viirs.tif", destination,
            expected_sha256=hashlib.sha256(b"other bytes").hexdigest(),
            expected_bytes=len(b"actual bytes"), opener=session)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))


def test_country_aggregation_uses_pixel_centers_and_area_weights():
    values = np.arange(1.0, 17.0).reshape(4, 4)
    raster = viirs.ArrayRaster(values, left=0.0, top=4.0, xres=1.0, yres=-1.0)
    countries = gpd.GeoDataFrame(
        {"iso3": ["AAA"], "country": ["Alpha"]},
        geometry=[box(0.0, 0.0, 2.0, 4.0)], crs="EPSG:4326")

    result = viirs.aggregate_country_stats(raster, countries, 2021).iloc[0]

    selected = np.array([1.0, 2.0, 5.0, 6.0, 9.0, 10.0, 13.0, 14.0])
    latitudes = np.array([3.5, 2.5, 1.5, 0.5])
    weights = np.repeat(np.cos(np.deg2rad(latitudes)), 2)
    expected_weighted = float(np.dot(selected, weights) / weights.sum())
    assert result["ntl_valid_pixel_count"] == 8
    assert result["ntl_missing_pixel_count"] == 0
    assert result["ntl_mean"] == pytest.approx(7.5)
    assert result["ntl_area_weighted_mean"] == pytest.approx(expected_weighted)
    assert result["ntl_status"] == "ok"


def test_block_aggregation_accumulates_every_row_beyond_128_rows():
    height, width = 260, 3
    values = np.arange(1.0, height * width + 1.0).reshape(height, width)
    values[10, 1] = np.nan
    values[200, 2] = -9999.0
    raster = viirs.ArrayRaster(
        values, left=0.0, top=90.0, xres=1.0, yres=-0.5, nodata=-9999.0)
    countries = gpd.GeoDataFrame(
        {"iso3": ["AAA"], "country": ["Alpha"]},
        geometry=[box(0.0, -40.0, 3.0, 90.0)], crs="EPSG:4326")

    result = viirs.aggregate_country_stats(raster, countries, 2021).iloc[0]

    valid_mask = np.isfinite(values) & (values != raster.nodata)
    row_weights = np.cos(np.deg2rad(
        raster.top + (np.arange(height) + 0.5) * raster.yres))
    weights = np.broadcast_to(row_weights[:, None], values.shape)
    expected_weighted = float(
        np.sum(values[valid_mask] * weights[valid_mask]) / weights[valid_mask].sum())

    assert result["ntl_candidate_pixel_count"] == height * width
    assert result["ntl_valid_pixel_count"] == int(valid_mask.sum())
    assert result["ntl_missing_pixel_count"] == int((~valid_mask).sum())
    assert result["ntl_mean"] == pytest.approx(values[valid_mask].mean())
    assert result["ntl_area_weighted_mean"] == pytest.approx(expected_weighted)
    assert result["ntl_status"] == "ok"


def test_missing_pixels_are_flagged_and_zero_is_observed():
    raster = viirs.ArrayRaster(
        np.array([[np.nan, 0.0], [0.0, 0.0]]),
        left=0.0, top=2.0, xres=1.0, yres=-1.0)
    countries = gpd.GeoDataFrame(
        {"iso3": ["AAA", "BBB"], "country": ["Alpha", "Beta"]},
        geometry=[box(0.0, 0.0, 2.0, 2.0), box(10.0, 10.0, 11.0, 11.0)],
        crs="EPSG:4326")

    result = viirs.aggregate_country_stats(raster, countries, 2023).set_index("iso3")

    alpha = result.loc["AAA"]
    assert alpha["ntl_valid_pixel_count"] == 3
    assert alpha["ntl_missing_pixel_count"] == 1
    assert alpha["ntl_mean"] == 0.0
    assert bool(alpha["ntl_all_missing"]) is False
    assert alpha["ntl_valid_fraction"] == pytest.approx(0.75)
    beta = result.loc["BBB"]
    assert beta["ntl_valid_pixel_count"] == 0
    assert math.isnan(beta["ntl_mean"])
    assert bool(beta["ntl_all_missing"]) is True
    assert beta["ntl_status"] == "outside_raster_coverage"


def test_invalid_country_geometry_is_repaired_for_zonal_stats():
    from shapely.geometry import Polygon

    raster = viirs.ArrayRaster(
        np.ones((4, 4)), left=0.0, top=4.0, xres=0.75, yres=-1.0)
    invalid = Polygon([(0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0)])
    assert not invalid.is_valid
    countries = gpd.GeoDataFrame(
        {"iso3": ["AAA"], "country": ["Alpha"]}, geometry=[invalid], crs="EPSG:4326")

    result = viirs.aggregate_country_stats(raster, countries, 2021).iloc[0]

    assert result["ntl_valid_pixel_count"] > 0
    assert result["ntl_area_weighted_mean"] == pytest.approx(1.0)


def test_synthetic_geotiff_backends_agree(tmp_path):
    if viirs.rasterio is None:
        pytest.skip("rasterio is not installed")
    from rasterio.transform import from_origin

    path = tmp_path / "synthetic_viirs.tif"
    values = np.arange(16, dtype="float32").reshape(4, 4)
    with viirs.rasterio.open(
        path, "w", driver="GTiff", width=4, height=4, count=1,
        dtype="float32", crs="EPSG:4326", transform=from_origin(0, 4, 1, 1),
        nodata=-9999.0, compress="LZW",
    ) as dataset:
        dataset.write(values, 1)

    with viirs.TiffRaster(path) as custom, viirs.RasterioRaster(path) as accelerated:
        np.testing.assert_allclose(custom.read_window(1, 1, 2, 2), values[1:3, 1:3])
        np.testing.assert_allclose(accelerated.read_window(1, 1, 2, 2), values[1:3, 1:3])
        rows = np.array([0, 1, 2, 3])
        columns = np.array([0, 1, 2, 3])
        np.testing.assert_allclose(custom.read_points(rows, columns), values[rows, columns])
        np.testing.assert_allclose(accelerated.read_points(rows, columns), values[rows, columns])
        np.testing.assert_allclose(custom.read_rows(2, columns), values[2, columns])
        np.testing.assert_allclose(accelerated.read_rows(2, columns), values[2, columns])
        assert custom.left == accelerated.left == 0.0
        assert custom.top == accelerated.top == 4.0
        assert custom.xres == accelerated.xres == 1.0
        assert custom.yres == accelerated.yres == -1.0


def test_validation_panel_retains_missing_country_pairs():
    zonal = pd.DataFrame({
        "iso3": ["AAA", "AAA", "BBB", "BBB"],
        "country": ["Alpha", "Alpha", "Beta", "Beta"],
        "year": [2021, 2023, 2021, 2023],
        "ntl_area_weighted_mean": [1.0, 2.0, np.nan, 3.0],
    })
    capacity = pd.DataFrame({
        "iso3": ["AAA", "AAA"], "country": ["Alpha", "Alpha"],
        "year": [2021, 2023], "capacity_mw": [1.0, 2.0],
    })
    beneficiaries = pd.DataFrame({
        "iso3": ["AAA", "AAA"], "country": ["Alpha", "Alpha"],
        "year": [2021, 2023], "beneficiaries_thousand": [10.0, 20.0],
    })
    master = pd.DataFrame({
        "iso3": ["AAA", "AAA"], "year": [2021, 2023],
        "population": [100.0, 110.0], "gdp_per_capita": [1000.0, 1200.0],
    })

    panel = viirs.build_validation_panel(
        zonal, capacity, beneficiaries, master, (2021, 2023)).set_index("iso3")

    assert set(panel.index) == {"AAA", "BBB"}
    assert bool(panel.loc["AAA", "viirs_pair_complete"]) is True
    assert bool(panel.loc["BBB", "viirs_pair_complete"]) is False
    assert bool(panel.loc["BBB", "capacity_pair_complete"]) is False
    assert math.isnan(panel.loc["BBB", "capacity_change_mw"])


def test_standard_china_boundary_replaces_taiwan_row():
    countries = viirs.load_countries()
    assert countries["iso3"].eq("CHN").sum() == 1
    assert not countries["iso3"].eq("TWN").any()
    china = countries.loc[countries["iso3"].eq("CHN"), "geometry"].iloc[0]
    assert china.bounds[3] > 50.0
    assert china.bounds[2] > 120.0


def test_validation_figure_renders_missing_country_values(monkeypatch):
    countries = gpd.GeoDataFrame(
        {"iso3": ["AAA", "BBB"], "country": ["Alpha", "Beta"]},
        geometry=[box(0.0, 0.0, 2.0, 2.0), box(10.0, 10.0, 11.0, 11.0)],
        crs="EPSG:4326")
    panel = pd.DataFrame({
        "iso3": ["AAA", "BBB"],
        "ntl_log_change": [0.2, np.nan],
        "capacity_log_change": [0.1, np.nan],
        "beneficiaries_log_change": [0.3, np.nan],
        "first_year": [2021, 2021],
        "last_year": [2023, 2023],
    })
    captured = {}

    def capture_figure(fig, *args, **kwargs):
        captured["figure"] = fig
        viirs.plt.close(fig)

    monkeypatch.setattr(viirs, "save_figure", capture_figure)
    viirs.create_validation_figure(panel, countries)

    assert "figure" in captured


def test_summary_keeps_non_causal_boundary_labels():
    panel = pd.DataFrame(columns=[
        "iso3", "viirs_pair_complete", "capacity_pair_complete",
        "beneficiaries_pair_complete", "ntl_log_change", "capacity_log_change",
        "beneficiaries_log_change", "complete_case_capacity_model",
        "complete_case_beneficiaries_model", "first_year", "last_year",
        "log_gdp_pc_baseline", "log_population_baseline", "delta_log_gdp_pc",
        "delta_log_population", "country_lon", "country_lat",
    ])
    empty_summary = viirs.build_validation_summary(
        panel, sources=[], raster_metadata=[], years=(2021, 2023))
    assert empty_summary["validation_status"] == "not_run_no_real_raster"
    metadata = [{
        "cache_status": "hit_verified",
        "raster_cache_status": "hit_verified",
        "path": str(viirs.ROOT / "data" / "raw" / "viirs_2021_raw.zip"),
        "raster_path": str(viirs.ROOT / "data" / "raw" / "viirs_2021_raw.tif"),
    }]
    summary = viirs.build_validation_summary(
        panel, sources=[{"path": str(viirs.ROOT / "data" / "raw" / "source.json")}],
        raster_metadata=metadata, years=(2021, 2023))

    assert summary["validation_status"] == "completed_real_raster"
    assert summary["outputs"] == {
        "zonal_stats": "tables/viirs_zonal_stats.csv",
        "validation_panel": "tables/viirs_validation_panel.csv",
        "summary": "tables/viirs_validation_summary.json",
        "figure_png": "figures/fig38_viirs_validation.png",
    }
    assert summary["sources"][0]["path"] == "data/raw/source.json"
    assert summary["raster_metadata"][0]["raster_path"] == "data/raw/viirs_2021_raw.tif"
    assert "D:\\" not in str(summary)
    assert summary["ground_truth"] is False
    assert summary["causal_identification"] is False
    assert summary["independent_validation"] is False
    assert summary["grid_offgrid_separable"] is False
    assert summary["interpretation"] == "descriptive_association_not_causal_offgrid_validation"
    assert {
        "spatial_autocorrelation", "saturation", "grid_offgrid_confounding",
        "cloud_sensor", "causal_boundary",
    } <= set(summary["limitations"])
