"""33_reliable_capacity.py — hourly resource–load reliability scenarios.

This module moves beyond the irradiance-normalised energy index by combining
hourly solar resource with explicit synthetic load shapes and a chronological
PV/battery dispatch.  The reported capacity credit is the maximum peak load
served per 1 MWac of reference PV while annual unserved energy stays at or
below a stated screening target.  It is an ELCC-like scenario metric, not
empirical national ELCC: neither country load nor national fleet dispatch is
observed.

Resource
-------
NASA POWER hourly ALLSKY_SFC_SW_DWN at one documented reference point per
country.  NASA POWER is satellite/model-based resource, not a ground-observed
irradiance record.  The API's hourly values are Wh/m2 per hourly interval and
are divided by 1000 to obtain average kW/m2.  A failed request raises by
default; a clearly labelled synthetic fixture is used only when explicitly
requested with ``--fixture`` or ``allow_fallback=True``.

Outputs
-------
tables/reliable_capacity_summary.csv
tables/reliable_capacity_hourly.parquet
tables/reliable_capacity_assumptions.json
figures/fig37_reliable_capacity.png
figures/fig37_reliable_capacity.svg
figures/_CAPTIONS.json (entry: fig37_reliable_capacity)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pathlib
import tempfile
from datetime import datetime, timezone

import journal_style  # noqa: F401,E402

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from common import AUTHORITATIVE_CAPACITY, ROOT, UPSTREAM_AUTHORITY, file_sha256, load_authoritative_capacity

RESOURCE_YEAR = 2023
NASA_API_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
NASA_PARAMETER = "ALLSKY_SFC_SW_DWN"
NASA_DOCS_URL = "https://power.larc.nasa.gov/docs/tutorials/service-data-request/api/"
REFERENCE_PV_MW = 1.0
PV_DERATE = 0.85
RELIABILITY_TARGET_UNSERVED_ENERGY_PCT = 1.0
BATTERY_POWER_PER_PV_MW = 1.0
CHARGE_EFFICIENCY = 0.95
DISCHARGE_EFFICIENCY = 0.95
MIN_SOC_FRACTION = 0.10
STORAGE_DURATIONS_HOURS = (0.0, 2.0, 4.0, 6.0, 8.0)
UNSERVED_TOLERANCE_MW = 1e-9
METRIC_STATUS = "scenario_resource_load_credit_not_empirical_national_elcc"

COUNTRY_POINTS = {
    "IND": {"lat": 23.0, "lon": 82.0, "timezone": "Asia/Kolkata",
            "point_label": "central India reference point"},
    "IDN": {"lat": 0.0, "lon": 101.0, "timezone": "Asia/Jakarta",
            "point_label": "central Sumatra reference point"},
    "YEM": {"lat": 14.0, "lon": 45.0, "timezone": "Asia/Aden",
            "point_label": "central Yemen reference point"},
    "BGD": {"lat": 24.0, "lon": 90.0, "timezone": "Asia/Dhaka",
            "point_label": "central Bangladesh reference point"},
    "SDN": {"lat": 15.0, "lon": 32.0, "timezone": "Africa/Khartoum",
            "point_label": "central Sudan reference point"},
    "KEN": {"lat": 0.5, "lon": 37.5, "timezone": "Africa/Nairobi",
            "point_label": "central Kenya reference point"},
    "NGA": {"lat": 9.0, "lon": 8.0, "timezone": "Africa/Lagos",
            "point_label": "central Nigeria reference point"},
    "PER": {"lat": -8.5, "lon": -73.5, "timezone": "America/Lima",
            "point_label": "central Peru reference point"},
}

LOAD_SCENARIOS = {
    "flat": {
        "kind": "synthetic_scenario_not_observed_country_load",
        "description": "Constant unit-peak load in every hour.",
        "formula": "shape[h] = 1.0",
    },
    "evening_peak": {
        "kind": "synthetic_scenario_not_observed_country_load",
        "description": ("Synthetic local-time load with a small morning rise and a "
                        "dominant 20:00 peak; normalised to unit peak."),
        "formula": ("raw[h] = 0.35 + 0.25*N(h;7,1.5) + 0.15*N(h;13,2.5) "
                    "+ 0.65*N(h;20,2.0); shape = raw / max(raw)"),
    },
}


class CacheIntegrityError(RuntimeError):
    """Raised when an existing cache cannot be trusted."""


class ResourceDataError(ValueError):
    """Raised when a resource response does not match the expected schema."""


def atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    """Write bytes through a same-directory temporary file and atomic replace."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as fh:
            tmp_name = fh.name
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_text(path: pathlib.Path, text: str) -> None:
    """Atomically write text (temporary file plus replace)."""
    atomic_write_bytes(pathlib.Path(path), text.encode("utf-8"))


def atomic_write_json(path: pathlib.Path, payload) -> None:
    """Atomically write JSON."""
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False,
                                       default=str) + "\n")


def _sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def download_cached(url: str, cache_dir: pathlib.Path, filename: str, *,
                    force: bool = False, expected_sha256: str | None = None,
                    timeout: float = 90.0) -> tuple[bytes, dict, bool]:
    """Download once, record SHA-256, and verify it on every cache hit.

    ``expected_sha256`` is optional for live APIs whose response bytes may be
    revised.  The recorded hash protects the local cache from corruption; an
    expected hash additionally authenticates a particular response.  A stale
    or corrupt cache raises CacheIntegrityError and is never silently used.
    """
    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / filename
    meta_path = cache_dir / (filename + ".json")

    if data_path.exists() and meta_path.exists() and not force:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CacheIntegrityError(
                f"Unreadable cache metadata {meta_path}: {exc}; use --force"
            ) from exc
        actual = file_sha256(data_path)
        if meta.get("url") != url:
            raise CacheIntegrityError(
                f"Cache URL mismatch for {data_path}; use --force"
            )
        if meta.get("sha256") != actual:
            raise CacheIntegrityError(
                f"SHA-256 mismatch for {data_path}: expected "
                f"{meta.get('sha256')}, found {actual}; use --force"
            )
        if expected_sha256 is not None and actual != expected_sha256:
            raise CacheIntegrityError(
                f"Expected SHA-256 mismatch for {data_path}: {actual}; use --force"
            )
        return data_path.read_bytes(), meta, True

    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "IRENA-ProjectC/1.0 reliable-capacity research"},
    )
    response.raise_for_status()
    raw = response.content
    if not raw:
        raise ResourceDataError(f"Empty response from {url}")
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ResourceDataError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256}, found {digest}"
        )

    atomic_write_bytes(data_path, raw)
    meta = {
        "url": url,
        "final_url": getattr(response, "url", url),
        "sha256": digest,
        "bytes": len(raw),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(meta_path, meta)
    return raw, meta, False


def nasa_power_url(spec: dict, year: int = RESOURCE_YEAR) -> str:
    """Build the NASA POWER hourly URL for one site-year."""
    params = {
        "parameters": NASA_PARAMETER,
        "community": "RE",
        "longitude": f"{spec['lon']:.3f}",
        "latitude": f"{spec['lat']:.3f}",
        "start": str(year),
        "end": str(year),
        "format": "CSV",
        "header": "true",
        "time-standard": "UTC",
    }
    return requests.Request("GET", NASA_API_URL, params=params).prepare().url


def parse_nasa_csv(raw: bytes, expected_year: int = RESOURCE_YEAR) -> pd.DataFrame:
    """Parse NASA POWER hourly CSV and convert Wh/m2 to average kW/m2."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ResourceDataError(f"Resource response is not UTF-8: {exc}") from exc
    lines = text.splitlines()
    try:
        end_header = lines.index("-END HEADER-")
    except ValueError as exc:
        raise ResourceDataError("Missing NASA POWER -END HEADER- marker") from exc
    header = "\n".join(lines[:end_header + 1])
    if NASA_PARAMETER not in header:
        raise ResourceDataError(f"Header does not contain {NASA_PARAMETER}")
    if "Wh/m^2" not in header and "Wh/m²" not in header:
        raise ResourceDataError("Expected hourly ALLSKY_SFC_SW_DWN units Wh/m^2")
    if "in UTC" not in header:
        raise ResourceDataError("Expected NASA POWER time-standard UTC")

    body = "\n".join(lines[end_header + 1:])
    try:
        data = pd.read_csv(io.StringIO(body))
    except Exception as exc:
        raise ResourceDataError(f"Could not parse NASA POWER CSV body: {exc}") from exc
    required = {"YEAR", "MO", "DY", "HR", NASA_PARAMETER}
    missing = required - set(data.columns)
    if missing:
        raise ResourceDataError(f"NASA POWER CSV missing columns: {sorted(missing)}")
    if data.empty:
        raise ResourceDataError("NASA POWER CSV has no hourly rows")

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[list(required)].isna().any().any():
        raise ResourceDataError("NASA POWER CSV contains non-numeric or missing values")
    if not data["YEAR"].eq(expected_year).all():
        raise ResourceDataError(f"Expected only year {expected_year}")
    values = data[NASA_PARAMETER].to_numpy(dtype=float)
    if (values < 0).any():
        raise ResourceDataError(
            f"NASA POWER CSV contains {int((values < 0).sum())} negative/missing values"
        )

    try:
        timestamps = pd.DatetimeIndex(pd.to_datetime(
            data[["YEAR", "MO", "DY", "HR"]].rename(
                columns={"YEAR": "year", "MO": "month", "DY": "day", "HR": "hour"}
            )
        )).tz_localize("UTC")
    except Exception as exc:
        raise ResourceDataError(f"Invalid NASA POWER timestamps: {exc}") from exc
    expected = pd.date_range(f"{expected_year}-01-01", f"{expected_year + 1}-01-01",
                             freq="h", inclusive="left", tz="UTC")
    if not np.array_equal(timestamps.asi8, expected.asi8):
        raise ResourceDataError("NASA POWER hours must be unique, ordered, and complete")

    return pd.DataFrame({
        "timestamp_utc": timestamps,
        "ghi_wh_m2": values,
        "ghi_kw_m2": values / 1000.0,
    })


def synthetic_resource(iso3: str, lat: float, lon: float,
                       year: int = RESOURCE_YEAR) -> tuple[pd.DataFrame, bytes]:
    """Return a deterministic, explicitly synthetic hourly solar fixture."""
    timestamps = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01",
                               freq="h", inclusive="left", tz="UTC")
    doy = timestamps.dayofyear.to_numpy(dtype=float)
    utc_hour = timestamps.hour.to_numpy(dtype=float)
    days_in_year = 366 if pd.Timestamp(year=year, month=12, day=31).is_leap_year else 365
    seed = int(hashlib.sha256(iso3.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=days_in_year)
    smooth = np.convolve(noise, np.ones(5) / 5.0, mode="same")
    smooth /= max(float(smooth.std()), 1e-12)
    daily_cloud = np.clip(0.76 + 0.14 * smooth + rng.normal(0.0, 0.07, days_in_year),
                          0.28, 0.97)
    cloud = daily_cloud[doy.astype(int) - 1]
    cloud *= 1.0 + 0.04 * np.sin(2.0 * np.pi * (utc_hour + lon / 15.0) / 24.0)

    phi = np.deg2rad(lat)
    declination = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0)
    hour_angle = np.deg2rad(15.0 * (utc_hour + lon / 15.0 - 12.0))
    sin_elevation = (np.sin(phi) * np.sin(declination)
                     + np.cos(phi) * np.cos(declination) * np.cos(hour_angle))
    extraterrestrial = 1367.0 * (1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0))
    clear_sky = extraterrestrial * np.maximum(sin_elevation, 0.0) ** 1.1
    ghi_wh = np.round(np.maximum(clear_sky * cloud, 0.0), 3)

    frame = pd.DataFrame({
        "timestamp_utc": timestamps,
        "ghi_wh_m2": ghi_wh,
        "ghi_kw_m2": ghi_wh / 1000.0,
    })
    header = (
        "-BEGIN HEADER-\n"
        "SYNTHETIC FIXTURE - not NASA POWER and not observed data\n"
        f"Dates (month/day/year): 01/01/{year} through 12/31/{year} in UTC\n"
        "Parameter(s):\n"
        f"{NASA_PARAMETER}     Synthetic clear-sky/cloud fixture (Wh/m^2)\n"
        "-END HEADER-\n"
    )
    body = pd.DataFrame({
        "YEAR": timestamps.year,
        "MO": timestamps.month,
        "DY": timestamps.day,
        "HR": timestamps.hour,
        NASA_PARAMETER: ghi_wh,
    }).to_csv(index=False)
    return frame, (header + body).encode("utf-8")


def load_country_resource(spec: dict, cache_dir: pathlib.Path, *,
                          year: int = RESOURCE_YEAR, force: bool = False,
                          use_synthetic_fixture: bool = False,
                          allow_fallback: bool = False) -> tuple[pd.DataFrame, dict]:
    """Load one country resource, retaining exact provenance or fallback error."""
    if use_synthetic_fixture:
        frame, raw = synthetic_resource(spec["iso3"], spec["lat"], spec["lon"], year)
        atomic_write_bytes(pathlib.Path(cache_dir) /
                           f"SYNTHETIC_{spec['iso3']}_{year}.csv", raw)
        return frame, {
            "resource_source_kind": "synthetic_fixture",
            "resource_source_name": "Project C deterministic synthetic solar fixture",
            "resource_observation_status": "synthetic_not_observed",
            "source_url": f"synthetic://project-c/reliable-capacity/v1/{spec['iso3']}/{year}",
            "source_sha256": _sha256_bytes(raw),
            "cache_status": "fixture",
            "download_blocker": "Explicit --fixture: no download attempted.",
        }

    url = nasa_power_url(spec, year)
    try:
        raw, meta, cache_hit = download_cached(
            url, cache_dir, f"NASA_POWER_{spec['iso3']}_{year}.csv", force=force
        )
        frame = parse_nasa_csv(raw, expected_year=year)
        return frame, {
            "resource_source_kind": "downloaded_modelled_resource",
            "resource_source_name": "NASA POWER hourly ALLSKY_SFC_SW_DWN",
            "resource_observation_status": "modelled_satellite_reanalysis_not_ground_observed",
            "source_url": meta["url"],
            "source_final_url": meta.get("final_url", meta["url"]),
            "source_sha256": meta["sha256"],
            "cache_status": "cache_hit" if cache_hit else "downloaded",
            "download_blocker": None,
        }
    except CacheIntegrityError:
        raise
    except (requests.RequestException, ResourceDataError, ValueError, KeyError) as exc:
        blocker = f"{type(exc).__name__}: {exc}"
        if not allow_fallback:
            raise
        frame, raw = synthetic_resource(spec["iso3"], spec["lat"], spec["lon"], year)
        atomic_write_bytes(pathlib.Path(cache_dir) /
                           f"SYNTHETIC_{spec['iso3']}_{year}.csv", raw)
        return frame, {
            "resource_source_kind": "synthetic_fixture",
            "resource_source_name": "Project C deterministic synthetic solar fixture",
            "resource_observation_status": "synthetic_not_observed",
            "source_url": f"synthetic://project-c/reliable-capacity/v1/{spec['iso3']}/{year}",
            "source_sha256": _sha256_bytes(raw),
            "cache_status": "synthetic_fallback",
            "download_blocker": blocker,
        }


def select_country_specs(capacity: pd.DataFrame,
                         iso3s: list[str] | tuple[str, ...] | None = None) -> list[dict]:
    """Select documented countries with positive authoritative off-grid solar MW."""
    latest_year = int(capacity["year"].max())
    solar = capacity[(capacity["year"] == latest_year)
                     & (capacity["tech_group"] == "Solar energy")
                     & (capacity["capacity_mw"] > 0)]
    totals = (solar.groupby(["iso3", "country", "region"], as_index=False)["capacity_mw"]
              .sum())
    selected = list(COUNTRY_POINTS) if iso3s is None else [s.strip().upper() for s in iso3s]
    if not selected:
        raise ValueError("At least one country must be selected")
    unknown_points = sorted(set(selected) - set(COUNTRY_POINTS))
    if unknown_points:
        raise ValueError(f"No documented reference point for: {unknown_points}")

    specs = []
    for iso3 in selected:
        row = totals[totals["iso3"] == iso3]
        if row.empty:
            raise ValueError(f"No positive authoritative off-grid solar capacity for {iso3}")
        rec = row.iloc[0]
        spec = {
            "iso3": iso3,
            "country": str(rec["country"]),
            "region": str(rec["region"]),
            "capacity_year": latest_year,
            "authoritative_offgrid_solar_mw": float(rec["capacity_mw"]),
            **COUNTRY_POINTS[iso3],
        }
        families = (solar[solar["iso3"] == iso3].groupby("family")["capacity_mw"]
                    .sum().sort_values(ascending=False))
        spec["authoritative_solar_families_mw"] = {
            str(k): float(v) for k, v in families.items()
        }
        specs.append(spec)
    return specs


def make_load_shape(timestamps: pd.DatetimeIndex, scenario: str,
                    timezone_name: str) -> np.ndarray:
    """Create a unit-peak synthetic load shape on the country's local clock."""
    timestamps = pd.DatetimeIndex(timestamps)
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    if scenario == "flat":
        return np.ones(len(timestamps), dtype=float)
    if scenario != "evening_peak":
        raise ValueError(f"Unknown load scenario: {scenario}")
    local_hour = (timestamps.tz_convert(timezone_name).hour.to_numpy(dtype=float)
                  + timestamps.tz_convert(timezone_name).minute.to_numpy(dtype=float) / 60.0)
    raw = (0.35
           + 0.25 * np.exp(-0.5 * ((local_hour - 7.0) / 1.5) ** 2)
           + 0.15 * np.exp(-0.5 * ((local_hour - 13.0) / 2.5) ** 2)
           + 0.65 * np.exp(-0.5 * ((local_hour - 20.0) / 2.0) ** 2))
    return raw / raw.max()


def simulate_system(pv_mw, load_mw, *, battery_energy_mwh: float = 0.0,
                    battery_power_mw: float = 0.0,
                    charge_efficiency: float = CHARGE_EFFICIENCY,
                    discharge_efficiency: float = DISCHARGE_EFFICIENCY,
                    min_soc_fraction: float = MIN_SOC_FRACTION,
                    initial_soc_mwh: float | None = None,
                    dt_h: float = 1.0) -> dict[str, np.ndarray | float]:
    """Chronological direct-PV, charge, then discharge dispatch with SOC limits."""
    pv = np.asarray(pv_mw, dtype=float)
    load = np.asarray(load_mw, dtype=float)
    if pv.ndim != 1 or load.ndim != 1 or len(pv) != len(load) or len(pv) == 0:
        raise ValueError("pv_mw and load_mw must be non-empty one-dimensional arrays of equal length")
    if not np.isfinite(pv).all() or not np.isfinite(load).all():
        raise ValueError("pv_mw and load_mw must be finite")
    if (pv < 0).any() or (load < 0).any():
        raise ValueError("pv_mw and load_mw must be non-negative")
    if dt_h <= 0 or not 0 < charge_efficiency <= 1 or not 0 < discharge_efficiency <= 1:
        raise ValueError("Invalid time step or battery efficiency")
    if battery_energy_mwh < 0 or battery_power_mw < 0:
        raise ValueError("Battery energy and power must be non-negative")
    if (battery_energy_mwh == 0) != (battery_power_mw == 0):
        raise ValueError("Battery energy and power must both be zero or both be positive")
    if not 0 <= min_soc_fraction <= 1:
        raise ValueError("min_soc_fraction must be between zero and one")

    n = len(pv)
    capacity = float(battery_energy_mwh)
    power = float(battery_power_mw)
    min_soc = capacity * float(min_soc_fraction)
    initial_soc = min_soc if initial_soc_mwh is None else float(initial_soc_mwh)
    if initial_soc < min_soc - 1e-12 or initial_soc > capacity + 1e-12:
        raise ValueError("Initial SOC is outside the allowed battery bounds")
    soc = min(max(initial_soc, min_soc), capacity)

    direct = np.zeros(n)
    charge = np.zeros(n)
    discharge = np.zeros(n)
    soc_path = np.zeros(n)
    unserved = np.zeros(n)
    curtailed = np.zeros(n)

    for i in range(n):
        direct[i] = min(pv[i], load[i])
        surplus = pv[i] - direct[i]
        deficit = load[i] - direct[i]
        if capacity > 0:
            charge[i] = min(surplus, power, max(0.0, (capacity - soc) /
                                               (charge_efficiency * dt_h)))
            soc += charge[i] * charge_efficiency * dt_h
            available_discharge = max(0.0, (soc - min_soc) * discharge_efficiency / dt_h)
            discharge[i] = min(deficit, power, available_discharge)
            soc -= discharge[i] * dt_h / discharge_efficiency
            soc = min(max(soc, min_soc), capacity)
        soc_path[i] = soc
        curtailed[i] = max(0.0, surplus - charge[i])
        unserved[i] = max(0.0, deficit - discharge[i])

    return {
        "pv_direct_mw": direct,
        "battery_charge_mw": charge,
        "battery_discharge_mw": discharge,
        "soc_mwh": soc_path,
        "pv_curtailed_mw": curtailed,
        "unserved_mw": unserved,
        "unserved_mwh": unserved * dt_h,
        "initial_soc_mwh": float(initial_soc),
        "final_soc_mwh": float(soc_path[-1]),
        "min_soc_mwh": float(min_soc),
        "max_soc_mwh": float(capacity),
    }


def capacity_credit_without_storage(pv_per_mw: np.ndarray, load_shape: np.ndarray, *,
                                    target_pct: float = RELIABILITY_TARGET_UNSERVED_ENERGY_PCT) -> float:
    """Find the no-storage load scale meeting the annual unserved-energy target."""
    pv_per_mw = np.asarray(pv_per_mw, dtype=float)
    load_shape = np.asarray(load_shape, dtype=float)
    if len(pv_per_mw) != len(load_shape) or len(pv_per_mw) == 0:
        raise ValueError("Resource and load shape must have equal non-zero length")
    if (load_shape <= 0).any():
        raise ValueError("Load shape must be strictly positive")
    if not 0 <= target_pct < 100:
        raise ValueError("Reliability target must be in [0, 100)")
    target_fraction = target_pct / 100.0

    def meets(scale: float) -> bool:
        """Inner feasibility check: does this PV scale serve the target load?"""
        if scale == 0:
            return True
        load = load_shape * scale
        unserved = float(np.maximum(load - pv_per_mw, 0.0).sum())
        return unserved <= target_fraction * float(load.sum()) + 1e-12

    lower, upper = 0.0, 1.0
    while meets(upper):
        lower = upper
        upper *= 2.0
        if upper > 64.0:
            raise RuntimeError("Could not bracket a finite reliable-capacity boundary")
    for _ in range(40):
        middle = (lower + upper) / 2.0
        if meets(middle):
            lower = middle
        else:
            upper = middle
        if upper - lower < 1e-5:
            break
    return float(lower)


def capacity_credit_with_storage(pv_per_mw: np.ndarray, load_shape: np.ndarray, *,
                                 storage_duration_h: float,
                                 target_pct: float = RELIABILITY_TARGET_UNSERVED_ENERGY_PCT) -> float:
    """Find maximum unit-peak load meeting the unserved-energy target by search."""
    if storage_duration_h <= 0:
        raise ValueError("Storage duration must be positive")
    if not 0 <= target_pct < 100:
        raise ValueError("Reliability target must be in [0, 100)")
    pv_per_mw = np.asarray(pv_per_mw, dtype=float)
    load_shape = np.asarray(load_shape, dtype=float)
    if len(pv_per_mw) != len(load_shape) or len(pv_per_mw) == 0:
        raise ValueError("Resource and load shape must have equal non-zero length")
    target_fraction = target_pct / 100.0
    battery_energy = storage_duration_h * REFERENCE_PV_MW * BATTERY_POWER_PER_PV_MW
    battery_power = REFERENCE_PV_MW * BATTERY_POWER_PER_PV_MW

    def meets(scale: float) -> bool:
        """Inner feasibility check: does this PV scale serve the target load?"""
        load = load_shape * scale
        trace = simulate_system(
            pv_per_mw, load,
            battery_energy_mwh=battery_energy,
            battery_power_mw=battery_power,
        )
        unserved = float(np.sum(trace["unserved_mwh"]))
        return unserved <= target_fraction * float(load.sum()) + 1e-12

    lower, upper = 0.0, 1.0
    while meets(upper):
        lower = upper
        upper *= 2.0
        if upper > 64.0:
            raise RuntimeError("Could not bracket a finite reliable-capacity boundary")
    for _ in range(40):
        middle = (lower + upper) / 2.0
        if meets(middle):
            lower = middle
        else:
            upper = middle
        if upper - lower < 1e-5:
            break
    return float(lower)


def _summary_row(spec: dict, source: dict, scenario: str, duration: float,
                 timestamps: pd.DatetimeIndex, pv_per_mw: np.ndarray,
                 load_shape: np.ndarray, credit: float) -> tuple[dict, pd.DataFrame]:
    """Assemble one summary row from a simulation run."""
    load = load_shape * credit
    battery_power = REFERENCE_PV_MW * BATTERY_POWER_PER_PV_MW if duration > 0 else 0.0
    battery_energy = battery_power * duration
    trace = simulate_system(
        pv_per_mw, load,
        battery_energy_mwh=battery_energy,
        battery_power_mw=battery_power,
    )
    n_hours = len(pv_per_mw)
    lol_hours = int(np.count_nonzero(trace["unserved_mw"] > UNSERVED_TOLERANCE_MW))
    annual_load = float(np.sum(load))
    annual_unserved = float(np.sum(trace["unserved_mwh"]))
    unserved_energy_pct = annual_unserved / annual_load * 100.0 if annual_load > 0 else 0.0
    annual_pv = float(np.sum(pv_per_mw))
    row = {
        "iso3": spec["iso3"],
        "country": spec["country"],
        "region": spec["region"],
        "capacity_year": spec["capacity_year"],
        "authoritative_offgrid_solar_mw": spec["authoritative_offgrid_solar_mw"],
        "authoritative_capacity_role": "coverage_context_only_not_simulated_fleet",
        "resource_year": RESOURCE_YEAR,
        "resource_source_kind": source["resource_source_kind"],
        "resource_observation_status": source["resource_observation_status"],
        "source_sha256": source["source_sha256"],
        "load_scenario": scenario,
        "load_scenario_kind": LOAD_SCENARIOS[scenario]["kind"],
        "storage_duration_h": float(duration),
        "reliability_target_type": "annual_unserved_energy_share",
        "reliability_target_unserved_energy_pct": RELIABILITY_TARGET_UNSERVED_ENERGY_PCT,
        "reference_pv_mw": REFERENCE_PV_MW,
        "reliable_capacity_mw": credit * REFERENCE_PV_MW,
        "reliable_peak_load_mw": credit,
        "capacity_credit_pct": credit / REFERENCE_PV_MW * 100.0,
        "elcc_like_capacity_credit_pct": credit / REFERENCE_PV_MW * 100.0,
        "capacity_credit_status": ("zero_no_positive_load_meets_target"
                                   if credit <= 1e-8 else "positive_boundary"),
        "metric_status": METRIC_STATUS,
        "annual_load_mwh": annual_load,
        "annual_pv_mwh": annual_pv,
        "annual_served_mwh": annual_load - annual_unserved,
        "annual_unserved_mwh": annual_unserved,
        "unserved_energy_pct": unserved_energy_pct,
        "lol_hours": lol_hours,
        "lol_hours_pct": lol_hours / n_hours * 100.0,
        "reliability_target_met": unserved_energy_pct <= RELIABILITY_TARGET_UNSERVED_ENERGY_PCT + 1e-8,
        "battery_power_mw": battery_power,
        "battery_energy_mwh": battery_energy,
        "min_soc_mwh": float(trace["min_soc_mwh"]),
        "max_soc_mwh": float(trace["max_soc_mwh"]),
        "final_soc_mwh": float(trace["final_soc_mwh"]),
        "annual_pv_direct_mwh": float(np.sum(trace["pv_direct_mw"])),
        "annual_battery_charge_mwh": float(np.sum(trace["battery_charge_mw"])),
        "annual_battery_discharge_mwh": float(np.sum(trace["battery_discharge_mw"])),
        "annual_pv_curtailed_mwh": float(np.sum(trace["pv_curtailed_mw"])),
        "pv_derate": PV_DERATE,
        "dispatch": "greedy_direct_pv_then_charge_then_discharge",
    }
    hourly = pd.DataFrame({
        "timestamp_utc": timestamps,
        "hour_index": np.arange(1, n_hours + 1),
        "iso3": spec["iso3"],
        "resource_year": RESOURCE_YEAR,
        "resource_source_kind": source["resource_source_kind"],
        "load_scenario": scenario,
        "load_scenario_kind": LOAD_SCENARIOS[scenario]["kind"],
        "storage_duration_h": float(duration),
        "ghi_kw_m2": pv_per_mw / PV_DERATE,
        "pv_mw": pv_per_mw,
        "load_shape": load_shape,
        "load_mw": load,
        "pv_direct_mw": trace["pv_direct_mw"],
        "battery_charge_mw": trace["battery_charge_mw"],
        "battery_discharge_mw": trace["battery_discharge_mw"],
        "soc_mwh": trace["soc_mwh"],
        "pv_curtailed_mw": trace["pv_curtailed_mw"],
        "unserved_mw": trace["unserved_mw"],
        "unserved_mwh": trace["unserved_mwh"],
        "lol_flag": trace["unserved_mw"] > UNSERVED_TOLERANCE_MW,
    })
    return row, hourly


def _build_assumptions(specs: list[dict], sources: list[dict], durations: tuple[float, ...],
                       all_synthetic: bool) -> dict:
    """Build the assumptions sidecar (hashes, scenarios, provenance)."""
    capacity_hash = file_sha256(AUTHORITATIVE_CAPACITY) if AUTHORITATIVE_CAPACITY.exists() else None
    fallback = [s for s in sources if s["resource_source_kind"] == "synthetic_fixture"]
    return {
        "module": "33_reliable_capacity",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_status": METRIC_STATUS,
        "metric_definition": (
            "Maximum unit-peak load served per 1 MWac reference PV while annual "
            "unserved energy share is at or below the stated target. Reliable capacity "
            "equals this peak-load MW for the unit-peak shapes; capacity credit is "
            "reliable capacity divided by reference PV MW."
        ),
        "not_empirical_national_elcc": True,
        "capacity_source": {
            "path": "data/processed/offgrid_renewable_capacity_panel.parquet",
            "sha256": capacity_hash,
            "upstream_a_path": "../A/data/processed/offgrid_renewable_capacity_panel.parquet",
            "upstream_a_sha256": file_sha256(UPSTREAM_AUTHORITY) if UPSTREAM_AUTHORITY.exists() else None,
            "filters": {
                "year": "latest available year",
                "tech_group": "Solar energy",
                "supply_scope": "offgrid (validated by common loader)",
                "capacity_mw": "> 0",
            },
            "selection_rule": (
                "Seven largest-current-stock countries in the project panel plus Peru, "
                "the highest-stock South American country; a documented reference point "
                "is required for each selected country."
            ),
            "role": (
                "Authoritative capacity establishes country coverage and is reported as "
                "context only. The heterogeneous off-grid solar stock (including lights, "
                "pumps and mini-grids) is not treated as a simulated national fleet."
            ),
        },
        "resource_source": {
            "provider": "NASA POWER",
            "product": " hourly point CSV, ALLSKY_SFC_SW_DWN",
            "api_url": NASA_API_URL,
            "documentation_url": NASA_DOCS_URL,
            "parameter": NASA_PARAMETER,
            "native_units": "Wh/m^2 per hourly interval",
            "conversion": "average kW/m^2 = native value / 1000",
            "time_standard": "UTC",
            "year": RESOURCE_YEAR,
            "spatial_basis": "one documented reference point per country; not population-weighted",
            "observation_status": (
                "Downloaded NASA POWER values are satellite/model-based resource, not "
                "ground-observed irradiance. Any synthetic fallback is labelled separately."
            ),
            "cache": (
                "Raw response plus JSON metadata in data/raw/reliable_capacity; SHA-256 "
                "is recorded and re-verified on every cache hit. --force atomically "
                "replaces the cached response."
            ),
        },
        "countries": sources,
        "load_scenarios": {
            "time_basis": "UTC resource converted to each country's IANA local time zone",
            "normalisation": "every scenario has peak shape = 1.0 MW",
            "observation_status": "All load shapes are synthetic scenarios, not observed country load.",
            "scenarios": LOAD_SCENARIOS,
        },
        "pv_model": {
            "formula": "PV MW = GHI kW/m^2 * 1 MW reference capacity * PV_DERATE",
            "reference_pv_mw": REFERENCE_PV_MW,
            "pv_derate": PV_DERATE,
            "derate_interpretation": (
                "Fixed GHI-to-AC screening factor for inverter and system losses; it does "
                "not model plane-of-array geometry, temperature, soiling or tracking."
            ),
        },
        "battery_model": {
            "storage_durations_hours": list(durations),
            "power_rating_rule": "battery power MW = 1 MW per 1 MWac reference PV",
            "energy_rating_rule": "battery energy MWh = rated battery power MW * duration h",
            "charge_efficiency": CHARGE_EFFICIENCY,
            "discharge_efficiency": DISCHARGE_EFFICIENCY,
            "round_trip_efficiency": CHARGE_EFFICIENCY * DISCHARGE_EFFICIENCY,
            "min_soc_fraction": MIN_SOC_FRACTION,
            "initial_soc_rule": "minimum allowed SOC at the start of the single year",
            "dispatch": (
                "Each hour: serve load directly from PV, charge from surplus subject to "
                "power and SOC room, then discharge to residual load subject to power and "
                "SOC. Simultaneous charge and discharge is not allowed."
            ),
            "interannual_carryover": False,
        },
        "reliability": {
            "target_type": "annual_unserved_energy_share",
            "target_unserved_energy_pct": RELIABILITY_TARGET_UNSERVED_ENERGY_PCT,
            "definition": (
                "Annual unserved AC energy divided by annual AC load. Loss-of-load "
                "hours are reported as a diagnostic: an hour counts when unserved AC "
                "load exceeds 1e-9 MW."
            ),
            "target_status": "screening scenario target, not an observed national reliability standard",
            "zero_credit_interpretation": (
                "A zero credit means no positive load scale meets the target; it is not "
                "perfect reliability. Solar-only cases can be zero because any positive "
                "overnight load is unserved."
            ),
            "unserved_tolerance_mw": UNSERVED_TOLERANCE_MW,
        },
        "capacity_credit_method": {
            "without_storage": (
                "Monotone bisection on load scale using hourly max(load - PV, 0); "
                "the returned lower bound meets the annual unserved-energy target."
            ),
            "with_storage": (
                "Monotone bisection on load scale, re-running the chronological dispatch "
                "until the annual unserved-energy constraint is met; returned lower bound "
                "meets the target."
            ),
            "comparison": "with and without storage use the same resource, load shape and target",
        },
        "synthetic_fixture": {
            "all_countries_synthetic": all_synthetic,
            "fallback_countries": [s["iso3"] for s in fallback],
            "description": (
                "Deterministic clear-sky geometry plus seeded smooth cloud variation; "
                "created only for explicit --fixture runs or documented download/parse failures."
            ),
            "exact_blockers": {s["iso3"]: s["download_blocker"] for s in fallback},
        },
        "outputs": [
            "tables/reliable_capacity_summary.csv",
            "tables/reliable_capacity_hourly.parquet",
            "tables/reliable_capacity_assumptions.json",
            "figures/fig37_reliable_capacity.png",
            "figures/fig37_reliable_capacity.svg",
            "figures/_CAPTIONS.json",
        ],
        "limitations": [
            "NASA POWER is modelled satellite/reanalysis resource, not ground observation.",
            "One reference point per country is not a national or demand-weighted resource average.",
            "Load shapes are synthetic flat and evening-peak scenarios, not observed country load.",
            "Horizontal GHI with a fixed derate is a screening PV model, not a site-specific PV simulation.",
            "Greedy dispatch is not optimal; no backup generator, curtailment market or interannual SOC carryover is modelled.",
            "One year (2023) cannot represent multi-year weather variability or climate trends.",
            "The 1% annual unserved-energy target is a stated screening assumption, not a national standard.",
            "Solar-only capacity credit can be zero when no positive overnight load meets the target.",
            "Authoritative off-grid solar capacity is coverage context only and includes heterogeneous end uses.",
            "The capacity credit is an ELCC-like scenario metric, not empirical national ELCC or a fleet adequacy result.",
        ],
    }


def _save_figure(summary: pd.DataFrame, assumptions: dict,
                 fig_dir: pathlib.Path) -> None:
    """Render the reliable-capacity figure."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    countries = [s["iso3"] for s in assumptions["countries"]]
    evening = summary[summary["load_scenario"] == "evening_peak"].copy()
    durations = sorted(summary["storage_duration_h"].unique())
    comparison_duration = 4.0 if 4.0 in durations else max(durations)
    no_storage = (evening[evening["storage_duration_h"] == 0]
                  .set_index("iso3").reindex(countries)["capacity_credit_pct"])
    with_storage = (evening[evening["storage_duration_h"] == comparison_duration]
                    .set_index("iso3").reindex(countries)["capacity_credit_pct"])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=180,
                             gridspec_kw={"width_ratios": [1.0, 1.15]})
    x = np.arange(len(countries))
    width = 0.36
    axes[0].bar(x - width / 2, no_storage, width, label="No storage", color="#3C5488")
    axes[0].bar(x + width / 2, with_storage, width,
                label=f"{comparison_duration:g} h storage", color="#00A087")
    axes[0].set_xticks(x, countries)
    axes[0].set_ylabel("Capacity credit (% of 1 MWac PV)")
    axes[0].set_title("Evening-peak scenario: storage effect")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    for i, iso3 in enumerate(countries):
        sub = evening[evening["iso3"] == iso3].sort_values("storage_duration_h")
        axes[1].plot(sub["storage_duration_h"], sub["capacity_credit_pct"],
                     marker="o", ms=3, lw=1.3, label=iso3)
    axes[1].set_xlabel("Battery duration at 1 MW per 1 MWac PV (h)")
    axes[1].set_ylabel("Capacity credit (% of 1 MWac PV)")
    axes[1].set_title("Evening-peak duration sensitivity")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=7, ncol=2)

    if assumptions["synthetic_fixture"]["all_countries_synthetic"]:
        resource_note = "SYNTHETIC solar fixture; not NASA or observed resource"
    elif assumptions["synthetic_fixture"]["fallback_countries"]:
        resource_note = ("Mixed provenance: NASA POWER modelled resource plus labelled "
                         "synthetic fallbacks; see assumptions JSON")
    else:
        resource_note = "NASA POWER hourly GHI (modelled, not ground-observed)"
    fig.suptitle("Hourly resource-load reliable-capacity scenarios\n"
                 "1% annual unserved-energy target; not empirical national ELCC",
                 fontsize=11)
    fig.text(0.5, 0.01,
             f"{resource_note}. Loads are synthetic local-time scenarios.",
             ha="center", va="bottom", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.86))

    png = fig_dir / "fig37_reliable_capacity.png"
    svg = fig_dir / "fig37_reliable_capacity.svg"
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)

    caption = (
        "Figure 37 | Scenario reliable-capacity credit per 1 MWac reference PV at a 1% "
        "annual unserved-energy target, using hourly resource, synthetic flat and "
        "evening-peak local-time loads, and chronological PV/battery dispatch. Storage "
        "has separate charge and discharge efficiencies, a 10% minimum SOC, and a 1 MW "
        "power rating per 1 MWac PV. " + resource_note + ". Loads are synthetic scenarios, "
        "not observed country load. This is an ELCC-like scenario metric, not empirical "
        "national ELCC or a national fleet-adequacy result."
    )
    caption_path = fig_dir / "_CAPTIONS.json"
    captions = json.loads(caption_path.read_text(encoding="utf-8")) if caption_path.exists() else {}
    captions["fig37_reliable_capacity"] = caption
    atomic_write_json(caption_path, captions)


def run_pipeline(output_root: pathlib.Path = ROOT, *,
                 use_synthetic_fixture: bool = False, force: bool = False,
                 countries: list[str] | tuple[str, ...] | None = None,
                 storage_durations_hours: tuple[float, ...] = STORAGE_DURATIONS_HOURS,
                 capacity_frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run the complete reliable-capacity pipeline and return its main artefacts."""
    output_root = pathlib.Path(output_root)
    table_dir = output_root / "tables"
    figure_dir = output_root / "figures"
    cache_dir = output_root / "data" / "raw" / "reliable_capacity"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    durations = tuple(float(d) for d in storage_durations_hours)
    if not durations or any(d < 0 for d in durations) or len(set(durations)) != len(durations):
        raise ValueError("Storage durations must be unique and non-negative")
    if 0.0 not in durations:
        durations = (0.0,) + durations

    capacity = load_authoritative_capacity() if capacity_frame is None else capacity_frame
    specs = select_country_specs(capacity, countries)
    resources = []
    sources = []
    for spec in specs:
        frame, source = load_country_resource(
            spec, cache_dir, force=force, use_synthetic_fixture=use_synthetic_fixture
        )
        resources.append(frame)
        sources.append({**spec, **source})

    summary_rows = []
    hourly_frames = []
    for spec, resource, source in zip(specs, resources, sources):
        timestamps = pd.DatetimeIndex(resource["timestamp_utc"])
        pv_per_mw = resource["ghi_kw_m2"].to_numpy(dtype=float) * PV_DERATE
        for scenario in LOAD_SCENARIOS:
            shape = make_load_shape(timestamps, scenario, spec["timezone"])
            for duration in durations:
                if duration == 0:
                    credit = capacity_credit_without_storage(pv_per_mw, shape)
                else:
                    credit = capacity_credit_with_storage(
                        pv_per_mw, shape, storage_duration_h=duration
                    )
                row, hourly = _summary_row(
                    spec, source, scenario, duration, timestamps, pv_per_mw, shape, credit
                )
                summary_rows.append(row)
                hourly_frames.append(hourly)

    summary = pd.DataFrame(summary_rows)
    hourly = pd.concat(hourly_frames, ignore_index=True)
    summary.to_csv(table_dir / "reliable_capacity_summary.csv", index=False)
    hourly.to_parquet(table_dir / "reliable_capacity_hourly.parquet", index=False)

    all_synthetic = all(s["resource_source_kind"] == "synthetic_fixture" for s in sources)
    assumptions = _build_assumptions(specs, sources, durations, all_synthetic)
    atomic_write_json(table_dir / "reliable_capacity_assumptions.json", assumptions)
    _save_figure(summary, assumptions, figure_dir)
    return summary, hourly, assumptions


def main(argv: list[str] | None = None) -> int:
    """Run the reliable-capacity stage (eight countries, 80 scenarios)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="bypass verified caches and atomically replace downloads")
    parser.add_argument("--fixture", action="store_true",
                        help="use a clearly labelled deterministic synthetic solar fixture")
    parser.add_argument("--countries", default="",
                        help="comma-separated ISO3 subset; default is the documented eight-country set")
    parser.add_argument("--output-dir", type=pathlib.Path, default=ROOT,
                        help="output root; defaults to the Project C root")
    parser.add_argument("--storage-durations", default="0,2,4,6,8",
                        help="comma-separated battery durations in hours")
    args = parser.parse_args(argv)
    countries = tuple(s for s in args.countries.split(",") if s.strip()) or None
    durations = tuple(float(s) for s in args.storage_durations.split(",") if s.strip())
    summary, hourly, assumptions = run_pipeline(
        args.output_dir,
        use_synthetic_fixture=args.fixture,
        force=args.force,
        countries=countries,
        storage_durations_hours=durations,
    )
    print(json.dumps({
        "module": "33_reliable_capacity",
        "countries": [s["iso3"] for s in assumptions["countries"]],
        "summary_rows": int(len(summary)),
        "hourly_rows": int(len(hourly)),
        "all_resource_synthetic": assumptions["synthetic_fixture"]["all_countries_synthetic"],
        "fallback_countries": assumptions["synthetic_fixture"]["fallback_countries"],
        "download_blockers": assumptions["synthetic_fixture"]["exact_blockers"],
        "source_sha256": {s["iso3"]: s["source_sha256"] for s in assumptions["countries"]},
        "outputs": assumptions["outputs"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
