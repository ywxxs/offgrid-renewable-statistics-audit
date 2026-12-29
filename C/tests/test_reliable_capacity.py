"""Tests for Project C hourly resource-load reliable-capacity scenarios."""

import importlib
import json
import pathlib
import sys
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
rc = importlib.import_module("33_reliable_capacity")


class FakeResponse:
    def __init__(self, content: bytes, url: str = "https://example.test/data"):
        self.content = content
        self.url = url
        self.status_code = 200

    def raise_for_status(self):
        return None


def test_nasa_csv_parser_converts_hourly_units_and_orders_utc():
    frame, raw = rc.synthetic_resource("KEN", 0.5, 37.5)
    parsed = rc.parse_nasa_csv(raw)
    assert len(parsed) == 8760
    assert parsed["timestamp_utc"].iloc[0] == pd.Timestamp("2023-01-01", tz="UTC")
    assert parsed["timestamp_utc"].iloc[-1] == pd.Timestamp("2023-12-31 23:00", tz="UTC")
    assert parsed["ghi_kw_m2"].equals(parsed["ghi_wh_m2"] / 1000.0)
    assert parsed["ghi_kw_m2"].max() > 0.5
    assert frame["ghi_kw_m2"].max() > 0.5


def test_nasa_csv_parser_rejects_incomplete_hours():
    _, raw = rc.synthetic_resource("KEN", 0.5, 37.5)
    text = raw.decode("utf-8").rstrip().rsplit("\n", 1)[0] + "\n"
    with pytest.raises(rc.ResourceDataError, match="complete"):
        rc.parse_nasa_csv(text.encode("utf-8"))


def test_synthetic_fixture_is_deterministic_and_has_day_night_cycle():
    first, raw_first = rc.synthetic_resource("KEN", 0.5, 37.5)
    second, raw_second = rc.synthetic_resource("KEN", 0.5, 37.5)
    pd.testing.assert_frame_equal(first, second)
    assert raw_first == raw_second
    assert first["ghi_kw_m2"].min() == 0.0
    assert first["ghi_kw_m2"].max() > 0.5
    assert b"SYNTHETIC FIXTURE" in raw_first


def test_load_scenarios_are_unit_peak_and_evening_peak_is_local():
    timestamps = pd.date_range("2023-01-01", periods=48, freq="h", tz="UTC")
    flat = rc.make_load_shape(timestamps, "flat", "Africa/Nairobi")
    evening = rc.make_load_shape(timestamps, "evening_peak", "Africa/Nairobi")
    assert np.all(flat == 1.0)
    assert evening.max() == pytest.approx(1.0)
    local_hours = timestamps.tz_convert("Africa/Nairobi").hour
    assert local_hours[int(np.argmax(evening))] == 20


def test_nasa_url_requests_hourly_utc_csv():
    spec = {"lat": 0.5, "lon": 37.5}
    url = rc.nasa_power_url(spec, 2023)
    query = parse_qs(urlparse(url).query)
    assert query["parameters"] == [rc.NASA_PARAMETER]
    assert query["format"] == ["CSV"]
    assert query["time-standard"] == ["UTC"]
    assert query["start"] == ["2023"]
    assert query["end"] == ["2023"]


def test_battery_charge_and_discharge_efficiencies_are_separate():
    charge_trace = rc.simulate_system(
        np.array([1.0, 0.0]), np.zeros(2),
        battery_energy_mwh=2.0, battery_power_mw=1.0,
        charge_efficiency=0.5, discharge_efficiency=0.8,
        min_soc_fraction=0.0,
    )
    assert charge_trace["battery_charge_mw"][0] == pytest.approx(1.0)
    assert charge_trace["soc_mwh"][0] == pytest.approx(0.5)
    assert charge_trace["battery_discharge_mw"][0] == 0.0

    discharge_trace = rc.simulate_system(
        np.zeros(1), np.array([1.0]),
        battery_energy_mwh=2.0, battery_power_mw=1.0,
        charge_efficiency=0.5, discharge_efficiency=0.8,
        min_soc_fraction=0.0, initial_soc_mwh=1.0,
    )
    assert discharge_trace["battery_discharge_mw"][0] == pytest.approx(0.8)
    assert discharge_trace["soc_mwh"][0] == pytest.approx(0.0)
    assert discharge_trace["unserved_mw"][0] == pytest.approx(0.2)


def test_battery_respects_power_and_minimum_soc():
    trace = rc.simulate_system(
        np.array([10.0, 0.0]), np.array([0.0, 10.0]),
        battery_energy_mwh=2.0, battery_power_mw=0.5,
        charge_efficiency=1.0, discharge_efficiency=1.0,
        min_soc_fraction=0.1,
    )
    assert trace["battery_charge_mw"][0] == pytest.approx(0.5)
    assert trace["battery_discharge_mw"][1] == pytest.approx(0.5)
    assert trace["soc_mwh"].min() >= trace["min_soc_mwh"] - 1e-12
    assert trace["soc_mwh"].max() <= trace["max_soc_mwh"] + 1e-12


def test_dispatch_energy_balance_and_no_simultaneous_charge_discharge():
    rng = np.random.default_rng(7)
    pv = np.maximum(rng.normal(0.4, 0.8, 240), 0.0)
    load = np.maximum(rng.normal(0.35, 0.2, 240), 0.0)
    trace = rc.simulate_system(
        pv, load, battery_energy_mwh=4.0, battery_power_mw=0.8,
        charge_efficiency=0.93, discharge_efficiency=0.97,
        min_soc_fraction=0.1,
    )
    np.testing.assert_allclose(
        trace["pv_direct_mw"] + trace["battery_charge_mw"] + trace["pv_curtailed_mw"],
        pv, atol=1e-12,
    )
    np.testing.assert_allclose(
        trace["pv_direct_mw"] + trace["battery_discharge_mw"] + trace["unserved_mw"],
        load, atol=1e-12,
    )
    assert not np.any((trace["battery_charge_mw"] > 1e-12)
                      & (trace["battery_discharge_mw"] > 1e-12))
    soc_expected = (trace["initial_soc_mwh"]
                    + np.cumsum(trace["battery_charge_mw"] * 0.93
                                - trace["battery_discharge_mw"] / 0.97))
    np.testing.assert_allclose(trace["soc_mwh"], soc_expected, atol=1e-12)


def test_no_storage_credit_is_exact_unserved_energy_boundary():
    pv = np.array([0.0, 0.2, 0.4, 0.6])
    shape = np.ones(4)
    credit = rc.capacity_credit_without_storage(pv, shape, target_pct=25.0)
    assert credit == pytest.approx(0.2, abs=1e-5)
    at_boundary = rc.simulate_system(pv, shape * credit)
    above_boundary = rc.simulate_system(pv, shape * (credit + 1e-4))
    at_fraction = at_boundary["unserved_mwh"].sum() / (shape * credit).sum()
    above_fraction = above_boundary["unserved_mwh"].sum() / (shape * (credit + 1e-4)).sum()
    assert at_fraction <= 0.25 + 1e-8
    assert above_fraction > 0.25


def test_storage_credit_is_monotone_and_meets_target():
    resource, _ = rc.synthetic_resource("KEN", 0.5, 37.5)
    timestamps = pd.DatetimeIndex(resource["timestamp_utc"])
    pv = resource["ghi_kw_m2"].to_numpy() * rc.PV_DERATE
    shape = rc.make_load_shape(timestamps, "evening_peak", "Africa/Nairobi")
    credits = [rc.capacity_credit_without_storage(pv, shape)]
    for duration in (2.0, 4.0):
        credits.append(rc.capacity_credit_with_storage(
            pv, shape, storage_duration_h=duration
        ))
    assert 0.0 <= credits[0] <= credits[1] + 1e-6 <= credits[2] + 1e-6
    assert credits[1] > 0.0
    for duration, credit in zip((0.0, 2.0, 4.0), credits):
        power = rc.BATTERY_POWER_PER_PV_MW if duration else 0.0
        trace = rc.simulate_system(
            pv, shape * credit, battery_energy_mwh=power * duration,
            battery_power_mw=power,
        )
        annual_load = float((shape * credit).sum())
        if annual_load == 0.0:
            assert credit == 0.0
            assert trace["unserved_mwh"].sum() == 0.0
            continue
        unserved_fraction = trace["unserved_mwh"].sum() / annual_load
        assert unserved_fraction <= rc.RELIABILITY_TARGET_UNSERVED_ENERGY_PCT / 100.0 + 1e-8


def test_downloader_cache_hash_verification_and_force(monkeypatch, tmp_path):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(b"resource-v1", url)

    monkeypatch.setattr(rc.requests, "get", fake_get)
    raw, meta, cache_hit = rc.download_cached(
        "https://example.test/data", tmp_path, "resource.csv"
    )
    assert raw == b"resource-v1"
    assert cache_hit is False
    assert meta["sha256"] == rc._sha256_bytes(raw)

    raw_cached, meta_cached, cache_hit = rc.download_cached(
        "https://example.test/data", tmp_path, "resource.csv"
    )
    assert raw_cached == raw
    assert meta_cached == meta
    assert cache_hit is True
    assert len(calls) == 1

    (tmp_path / "resource.csv").write_bytes(b"tampered")
    with pytest.raises(rc.CacheIntegrityError, match="SHA-256 mismatch"):
        rc.download_cached("https://example.test/data", tmp_path, "resource.csv")

    raw_forced, meta_forced, cache_hit = rc.download_cached(
        "https://example.test/data", tmp_path, "resource.csv", force=True
    )
    assert raw_forced == b"resource-v1"
    assert cache_hit is False
    assert meta_forced["sha256"] == rc._sha256_bytes(raw_forced)
    assert len(calls) == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_downloader_rejects_expected_hash_mismatch_without_writing(monkeypatch, tmp_path):
    monkeypatch.setattr(rc.requests, "get", lambda url, **kwargs: FakeResponse(b"actual", url))
    with pytest.raises(rc.ResourceDataError, match="SHA-256 mismatch"):
        rc.download_cached(
            "https://example.test/data", tmp_path, "resource.csv",
            expected_sha256="0" * 64,
        )
    assert not (tmp_path / "resource.csv").exists()
    assert not (tmp_path / "resource.csv.json").exists()


def test_country_fallback_retains_exact_blocker(monkeypatch, tmp_path):
    spec = {"iso3": "KEN", "lat": 0.5, "lon": 37.5}

    def blocked(*args, **kwargs):
        raise rc.requests.Timeout("exact network blocker")

    monkeypatch.setattr(rc, "download_cached", blocked)
    frame, source = rc.load_country_resource(spec, tmp_path, allow_fallback=True)
    assert len(frame) == 8760
    assert source["resource_source_kind"] == "synthetic_fixture"
    assert source["resource_observation_status"] == "synthetic_not_observed"
    assert "Timeout: exact network blocker" == source["download_blocker"]


def test_country_selection_uses_authoritative_solar_capacity():
    capacity = pd.DataFrame([
        {"iso3": "KEN", "country": "Kenya", "region": "Africa", "year": 2023,
         "tech_group": "Solar energy", "family": "shs_mid", "capacity_mw": 10.0},
        {"iso3": "KEN", "country": "Kenya", "region": "Africa", "year": 2023,
         "tech_group": "Solar energy", "family": "lights", "capacity_mw": 2.0},
        {"iso3": "KEN", "country": "Kenya", "region": "Africa", "year": 2022,
         "tech_group": "Solar energy", "family": "lights", "capacity_mw": 99.0},
        {"iso3": "IND", "country": "India", "region": "Asia", "year": 2023,
         "tech_group": "Solar energy", "family": "shs_mid", "capacity_mw": 100.0},
    ])
    specs = rc.select_country_specs(capacity, ["KEN"])
    assert len(specs) == 1
    assert specs[0]["capacity_year"] == 2023
    assert specs[0]["authoritative_offgrid_solar_mw"] == pytest.approx(12.0)
    assert specs[0]["authoritative_solar_families_mw"]["lights"] == pytest.approx(2.0)


def test_full_fixture_pipeline_writes_required_outputs(tmp_path):
    capacity = pd.DataFrame([
        {"iso3": "KEN", "country": "Kenya", "region": "Africa", "year": 2023,
         "tech_group": "Solar energy", "family": "shs_mid", "capacity_mw": 12.0},
    ])
    summary, hourly, assumptions = rc.run_pipeline(
        tmp_path,
        use_synthetic_fixture=True,
        countries=["KEN"],
        storage_durations_hours=(0.0, 2.0),
        capacity_frame=capacity,
    )
    assert len(summary) == 4
    assert len(hourly) == 4 * 8760
    assert summary["resource_source_kind"].eq("synthetic_fixture").all()
    assert summary["load_scenario_kind"].str.startswith("synthetic_scenario").all()
    assert summary["metric_status"].eq(rc.METRIC_STATUS).all()
    assert summary["reliability_target_met"].all()
    assert assumptions["not_empirical_national_elcc"] is True
    assert assumptions["synthetic_fixture"]["all_countries_synthetic"] is True

    expected = [
        "tables/reliable_capacity_summary.csv",
        "tables/reliable_capacity_hourly.parquet",
        "tables/reliable_capacity_assumptions.json",
        "figures/fig37_reliable_capacity.png",
        "figures/_CAPTIONS.json",
    ]
    for relative in expected:
        assert (tmp_path / relative).exists(), relative
    captions = json.loads((tmp_path / "figures" / "_CAPTIONS.json").read_text(encoding="utf-8"))
    assert "not empirical national ELCC" in captions["fig37_reliable_capacity"]
    saved = pd.read_csv(tmp_path / "tables" / "reliable_capacity_summary.csv")
    assert len(saved) == len(summary)
