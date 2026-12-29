"""Unit tests for atomic acquisition, unit cleaning and run-all verification."""
from __future__ import annotations

import hashlib
import importlib
import json
import os

import pandas as pd
import pytest

import common


def _download_module():
    return importlib.import_module("01_download")


def _csv_response(body: bytes, status: int = 200):
    import requests

    class FakeResponse:
        def __init__(self):
            self.status_code = status

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size=1):
            yield body

    return FakeResponse()


def test_sha256_of(tmp_path):
    mod = _download_module()
    p = tmp_path / "f.csv"
    p.write_bytes(b"hello")
    assert mod.sha256_of(p) == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")


def test_download_csv_rejects_html_error_page(tmp_path, monkeypatch):
    mod = _download_module()
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(
        b"<html>error page</html>"
    ))
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": None, "last_modified": None,
        "content_length": None,
    })
    target = tmp_path / "bad.csv"
    with pytest.raises(ValueError, match="missing mandatory key columns"):
        mod.download_csv("http://example.com/bad.csv", target)
    assert not target.exists()
    assert not (tmp_path / "bad.csv.part").exists()


def test_download_csv_atomically_replaces_target_and_leaves_no_part(tmp_path,
                                                                   monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    target.write_bytes(b"old")
    body = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(body))
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v1", "last_modified": None,
        "content_length": str(len(body)),
    })
    record = mod.download_csv("http://example.com/data.csv", target)
    assert target.read_bytes() == body
    assert record["sha256"] == hashlib.sha256(body).hexdigest()
    assert not (tmp_path / "data.csv.part").exists()


def test_download_hash_mismatch_preserves_old_target(tmp_path, monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    old = b"Entity,Code,Year,Value\nWorld,,2023,1\n"
    target.write_bytes(old)
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(
        b"Entity,Code,Year,Value\nWorld,,2024,2\n"
    ))
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v2", "last_modified": None,
        "content_length": None,
    })
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.download_csv("http://example.com/data.csv", target,
                         expected_sha256="0" * 64)
    assert target.read_bytes() == old
    assert not (tmp_path / "data.csv.part").exists()


def test_all_registry_sources_pin_expected_sha256():
    for key, spec in common.DATASETS.items():
        digest = spec.get("expected_sha256")
        assert isinstance(digest, str) and len(digest) == 64, key


def test_expected_hash_mismatch_blocks_cache_reuse(tmp_path, monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    body = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    target.write_bytes(body)
    sources = tmp_path / "_SOURCES.json"
    sources.write_text(json.dumps({"data.csv": {
        "sha256": hashlib.sha256(body).hexdigest(), "etag": "v1",
    }}), encoding="utf-8")
    monkeypatch.setattr(mod, "SOURCES_FILE", sources)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v1", "last_modified": None,
        "content_length": None,
    })
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(body))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.download_csv("http://example.com/data.csv", target,
                         expected_sha256="0" * 64)
    assert target.read_bytes() == body


def test_failed_get_never_silently_reuses_old_file(tmp_path, monkeypatch):
    import requests

    mod = _download_module()
    target = tmp_path / "data.csv"
    old = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    target.write_bytes(old)
    sources = tmp_path / "_SOURCES.json"
    sources.write_text(json.dumps({"data.csv": {
        "sha256": hashlib.sha256(old).hexdigest(), "etag": "v1",
    }}), encoding="utf-8")
    monkeypatch.setattr(mod, "SOURCES_FILE", sources)
    monkeypatch.setattr(mod, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v1", "last_modified": None,
        "content_length": None,
    })

    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(mod.requests, "get", fail_get)
    with pytest.raises(requests.ConnectionError):
        mod.download_csv("http://example.com/data.csv", target, overwrite=True)
    assert target.read_bytes() == old
    assert not (tmp_path / "data.csv.part").exists()


def test_failed_head_does_not_authorize_cache_reuse(tmp_path, monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    old = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    target.write_bytes(old)
    sources = tmp_path / "_SOURCES.json"
    sources.write_text(json.dumps({"data.csv": {
        "sha256": hashlib.sha256(old).hexdigest(), "etag": "v1",
    }}), encoding="utf-8")
    monkeypatch.setattr(mod, "SOURCES_FILE", sources)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {"status": 500})
    new = b"Entity,Code,Year,Value\nWorld,,2024,2\n"
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(new))
    record = mod.download_csv("http://example.com/data.csv", target)
    assert record["status"] == "downloaded"
    assert target.read_bytes() == new


def test_hash_verified_cache_avoids_get(tmp_path, monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    body = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    target.write_bytes(body)
    sources = tmp_path / "_SOURCES.json"
    sources.write_text(json.dumps({"data.csv": {
        "sha256": hashlib.sha256(body).hexdigest(), "etag": "v1",
    }}), encoding="utf-8")
    monkeypatch.setattr(mod, "SOURCES_FILE", sources)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v1", "last_modified": None,
        "content_length": None,
    })

    def unexpected_get(*args, **kwargs):
        raise AssertionError("cache hit must not GET")

    monkeypatch.setattr(mod.requests, "get", unexpected_get)
    record = mod.download_csv("http://example.com/data.csv", target)
    assert record["status"] == "reused_hash_verified"
    assert target.read_bytes() == body


def test_cache_without_validators_is_not_reused(tmp_path, monkeypatch):
    mod = _download_module()
    target = tmp_path / "data.csv"
    old = b"Entity,Code,Year,Value\nWorld,,2024,1\n"
    target.write_bytes(old)
    sources = tmp_path / "_SOURCES.json"
    sources.write_text(json.dumps({"data.csv": {
        "sha256": hashlib.sha256(old).hexdigest(),
    }}), encoding="utf-8")
    monkeypatch.setattr(mod, "SOURCES_FILE", sources)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {"status": 200})
    new = b"Entity,Code,Year,Value\nWorld,,2024,2\n"
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _csv_response(new))
    record = mod.download_csv("http://example.com/data.csv", target)
    assert record["status"] == "downloaded"
    assert target.read_bytes() == new


def test_head_metadata_retries_server_errors(monkeypatch):
    mod = _download_module()

    class FakeHead:
        def __init__(self, status):
            self.status_code = status
            self.headers = {"ETag": "v1"} if status == 200 else {}

    calls = {"n": 0}

    def fake_head(*args, **kwargs):
        calls["n"] += 1
        return FakeHead(500 if calls["n"] == 1 else 200)

    monkeypatch.setattr(mod.requests, "head", fake_head)
    monkeypatch.setattr(mod, "MAX_ATTEMPTS", 2)
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    meta = mod._head_metadata("http://example.com/data.csv")
    assert meta["status"] == 200
    assert meta["etag"] == "v1"
    assert calls["n"] == 2


def test_worldbank_fetch_retries_and_converts_json(tmp_path, monkeypatch):
    import requests

    mod = _download_module()
    payload = [{"page": 1}, [{
        "country": {"value": "World"}, "countryiso3code": "WLD",
        "date": "2024", "value": "8000000000",
    }]]

    class FakeWBResponse:
        status_code = 200

        def __init__(self, payload_value=None):
            self.payload_value = payload_value

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload_value

    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("temporary")
        if calls["n"] == 2:
            return FakeWBResponse({"unexpected": "payload"})
        return FakeWBResponse(payload)

    monkeypatch.setattr(mod.requests, "get", fake_get)
    monkeypatch.setattr(mod, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    csv_bytes, n_rows, status, attempts = mod._fetch_worldbank_population(
        "http://example.com/wb"
    )
    assert n_rows == 1
    assert status == 200
    assert attempts == 3
    assert b"Entity,Code,Year,Population" in csv_bytes
    assert b"World,WLD,2024,8000000000" in csv_bytes


def test_worldbank_entry_cache_and_force(tmp_path, monkeypatch):
    mod = _download_module()
    raw = tmp_path / "raw"
    raw.mkdir()
    target = raw / "wb_population.csv"
    body = b"Entity,Code,Year,Population\nWorld,WLD,2024,8000000000\n"
    target.write_bytes(body)
    monkeypatch.setattr(mod, "RAW_DIR", raw)
    monkeypatch.setattr(mod, "_head_metadata", lambda url: {
        "status": 200, "etag": "v1", "last_modified": None,
        "content_length": None,
    })
    sources = {"wb_population.csv": {
        "sha256": hashlib.sha256(body).hexdigest(), "etag": "v1",
        "bytes": len(body),
    }}
    spec = {
        "fetcher": "worldbank_json", "filename": "wb_population.csv",
        "url": "http://example.com/wb", "variable": "population",
        "unit": "persons", "publisher": "WB", "distributor": "WB",
        "role": "test", "license": "test",
    }

    def unexpected_fetch(*args, **kwargs):
        raise AssertionError("cache hit must not fetch World Bank")

    monkeypatch.setattr(mod, "_fetch_worldbank_population", unexpected_fetch)
    cached = mod.download_entry("wb_population", spec, False, sources)
    assert cached["status"] == "reused_hash_verified"

    new_body = b"Entity,Code,Year,Population\nWorld,WLD,2024,9000000000\n"
    monkeypatch.setattr(mod, "_fetch_worldbank_population",
                        lambda url: (new_body, 1, 200, 1))
    forced = mod.download_entry("wb_population", spec, True, sources)
    assert forced["status"] == "downloaded"
    assert target.read_bytes() == new_body
    assert not (raw / "wb_population.csv.part").exists()


def test_capacity_registry_units_match_conversion_table():
    mod = importlib.import_module("02_clean")
    assert common.DATASETS["capacity_solar_pv"]["unit"] == "GW"
    assert common.DATASETS["capacity_wind"]["unit"] == "GW"
    assert common.DATASETS["capacity_geothermal"]["unit"] == "MW"
    assert mod.CAPACITY_UNIT_TABLE == {
        "solar_pv": "GW", "wind": "GW", "geothermal": "MW",
    }


@pytest.mark.parametrize("technology,filename,value,expected_mw", [
    ("solar_pv", "solar.csv", 1.5, 1500.0),
    ("wind", "wind.csv", 2.0, 2000.0),
    ("geothermal", "geothermal.csv", 1500.0, 1500.0),
])
def test_capacity_unit_conversion_mw_gw(tmp_path, monkeypatch, technology,
                                        filename, value, expected_mw):
    mod = importlib.import_module("02_clean")
    monkeypatch.setattr(mod, "RAW_DIR", tmp_path)
    pd.DataFrame({
        "Entity": ["Germany"], "Code": ["DEU"], "Year": [2024],
        "Capacity": [value],
    }).to_csv(tmp_path / filename, index=False)
    unit = "MW" if technology == "geothermal" else "GW"
    out = mod._clean_capacity_chart(filename, technology, unit)
    assert out.iloc[0]["capacity_mw"] == pytest.approx(expected_mw)
    assert out.iloc[0]["original_value"] == pytest.approx(value)
    assert out.iloc[0]["original_unit"] == unit


def test_classify_entities_kosovo_and_aggregates():
    mod = importlib.import_module("02_clean")
    df = pd.DataFrame({
        "Entity": ["Kosovo", "Germany", "World", "Africa (EI)"],
        "Code": ["", "DEU", "", ""],
        "Year": [2020] * 4,
    })
    out = mod.classify_entities(df)
    assert list(out["entity_type"]) == ["country", "country", "aggregate",
                                        "cross_source_region"]
    assert out.loc[0, "iso3"] == "XKX"


def test_dedup_resolves_conflict_by_max(tmp_path, monkeypatch):
    mod = importlib.import_module("02_clean")
    df = pd.DataFrame({
        "iso3": ["DEU", "DEU", "DEU"],
        "year": [2020, 2020, 2021],
        "technology": ["solar_pv", "solar_pv", "solar_pv"],
        "capacity_mw": [100.0, 130.0, 150.0],
    })
    monkeypatch.setattr(mod, "PROCESSED_DIR", tmp_path)
    out = mod._dedup(df, keys=["iso3", "year", "technology"],
                     value="capacity_mw", stage="test")
    assert len(out) == 2
    assert out.loc[(out.year == 2020), "capacity_mw"].iloc[0] == 130.0
    assert (tmp_path / "_dedup_quarantine_test.csv").exists()


def test_audit_codes_drops_unmapped():
    mod = importlib.import_module("02_clean")
    df = pd.DataFrame({
        "iso3": ["DEU", "Z99", "USA"], "year": [2020] * 3,
        "technology": ["solar_pv"] * 3, "capacity_mw": [1.0, 2.0, 3.0],
    })
    out = mod._audit_codes(df, "unit")
    assert list(out.iso3) == ["DEU", "USA"]


def test_run_all_declares_new_outputs_and_detects_stale(tmp_path, monkeypatch):
    import run_all

    assert "uncertainty_assumptions.json" in run_all.TABLE_FILES
    assert "top5_rank_conclusion.json" in run_all.TABLE_FILES
    assert "capacity_sigma.json" not in run_all.TABLE_FILES
    monkeypatch.setattr(run_all, "EXPECTED_RAW", [])
    monkeypatch.setattr(run_all, "EXPECTED_DERIVED", [
        "tables/present.csv", "tables/missing.csv",
    ])
    monkeypatch.setattr(run_all, "EXPECTED", run_all.EXPECTED_DERIVED)
    present = tmp_path / "tables" / "present.csv"
    present.parent.mkdir()
    present.write_text("x\n", encoding="utf-8")
    os.utime(present, ns=(1, 1))
    missing, stale = run_all.verify_artefacts(tmp_path, newer_than_ns=2)
    assert missing == ["tables/missing.csv"]
    assert stale == ["tables/present.csv"]
