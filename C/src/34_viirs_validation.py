"""34_viirs_validation.py — reproducible VIIRS annual-composite validation.

The module downloads the openly redistributed VJ146A4 annual
``AllAngle_Composite_Snow_Free`` GeoTIFFs, verifies their SHA-256 digests,
computes country zonal statistics, and compares two-year nighttime-light
change with authoritative IRENA off-grid capacity and beneficiary change.

VIIRS is an observational proxy with many concurrent drivers.  It is not a
measurement of off-grid assets and is never treated as ground truth or as a
causal identification strategy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import shapely
import statsmodels.api as sm
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

try:  # Optional accelerated backend; the pure-Python reader remains available.
    import rasterio
    from rasterio.windows import Window
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    rasterio = None
    Window = None

import map_china
from common import (
    DATA_RAW,
    FIG,
    ROOT,
    TAB,
    load_authoritative_beneficiaries,
    load_authoritative_capacity,
    load_country_year_master,
    log,
    save_figure,
    save_table,
    setup_style,
)


VIIRS_SOURCES: dict[int, dict[str, Any]] = {
    2021: {
        "url": "https://www2.lightpollutionmap.info/data/v2/viirs_2021_raw.zip",
        "source_page": "https://www.lightpollutionmap.info/help.html#FAQ30",
        "product": "VJ146A4",
        "platform": "NOAA-20",
        "layer": "AllAngle_Composite_Snow_Free",
        "units": "nW/cm^2/sr",
        "license": "NASA Black Marble product CC0; openly redistributed by lightpollutionmap.info",
        "expected_bytes": 679_088_555,
        "expected_sha256": "7e3f775dfcc4e63fbe287096062734e78a9598821aaaf1a79b31932e0d6ffe10",
    },
    2023: {
        "url": "https://www2.lightpollutionmap.info/data/v2/viirs_2023_raw.zip",
        "source_page": "https://www.lightpollutionmap.info/help.html#FAQ30",
        "product": "VJ146A4",
        "platform": "NOAA-20",
        "layer": "AllAngle_Composite_Snow_Free",
        "units": "nW/cm^2/sr",
        "license": "NASA Black Marble product CC0; openly redistributed by lightpollutionmap.info",
        "expected_bytes": 887_185_590,
        "expected_sha256": "365472c611b5c885d58bb7f79a38d56a42d13d55d0173f7d707e48b0dbdf6f68",
    },
}

SATURATION_THRESHOLD = 1_000.0  # nW/cm^2/sr; diagnostic threshold, not a correction.
DEFAULT_YEARS = (2021, 2023)


def sha256_file(path: pathlib.Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Return a file SHA-256 without loading the file into memory."""
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_relative_path(path: pathlib.Path | str) -> str:
    """Convert a path to repo-relative form for the metadata sidecar."""
    candidate = pathlib.Path(path)
    try:
        return candidate.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return candidate.name


def _portable_metadata(value: Any) -> Any:
    """Make metadata JSON-portable (paths repo-relative)."""
    if isinstance(value, Mapping):
        return {
            key: (_repo_relative_path(item) if key in {"path", "raster_path"}
                  else _portable_metadata(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_portable_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [_portable_metadata(item) for item in value]
    return value


def _atomic_write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
        suffix=".part", delete=False)
    tmp = pathlib.Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def download_cached(
    url: str,
    destination: pathlib.Path | str,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    *,
    force: bool = False,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Download atomically to ``destination`` and verify size and SHA-256."""
    destination = pathlib.Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        actual_bytes = destination.stat().st_size
        actual_sha256 = sha256_file(destination)
        if expected_bytes is not None and actual_bytes != expected_bytes:
            raise ValueError(
                f"cached byte-count mismatch for {destination}: "
                f"{actual_bytes} != {expected_bytes}")
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(
                f"cached SHA-256 mismatch for {destination}: "
                f"{actual_sha256} != {expected_sha256}")
        return {
            "url": url, "path": str(destination), "bytes": actual_bytes,
            "sha256": actual_sha256, "cache_status": "hit_verified",
        }

    session = opener or requests
    tmp = pathlib.Path(
        tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=destination.name + ".",
            suffix=".part", delete=False).name)
    digest = hashlib.sha256()
    total = 0
    try:
        response = session.get(url, stream=True, timeout=(30, 180))
        response.raise_for_status()
        with response, tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                digest.update(chunk)
                total += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        actual_sha256 = digest.hexdigest()
        if expected_bytes is not None and total != expected_bytes:
            raise ValueError(
                f"download byte-count mismatch for {url}: {total} != {expected_bytes}")
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(
                f"download SHA-256 mismatch for {url}: "
                f"{actual_sha256} != {expected_sha256}")
        os.replace(tmp, destination)
        return {
            "url": url, "path": str(destination), "bytes": total,
            "sha256": actual_sha256, "cache_status": "downloaded_verified",
        }
    finally:
        if tmp.exists():
            tmp.unlink()


def _extract_zip_member(
    zip_path: pathlib.Path, member_name: str, destination: pathlib.Path,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    """Extract one safe ZIP member atomically."""
    with zipfile.ZipFile(zip_path) as archive:
        member = archive.getinfo(member_name)
        member_path = pathlib.PurePosixPath(member.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"unsafe ZIP member: {member.filename}")
        if expected_bytes is not None and member.file_size != expected_bytes:
            raise ValueError(
                f"uncompressed byte-count mismatch for {member.filename}: "
                f"{member.file_size} != {expected_bytes}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = pathlib.Path(
            tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=destination.name + ".",
                suffix=".part", delete=False).name)
        try:
            with archive.open(member) as source, tmp.open("wb") as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            os.replace(tmp, destination)
        finally:
            if tmp.exists():
                tmp.unlink()
    return {
        "path": str(destination), "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination), "zip_member": member.filename,
    }


def ensure_viirs_raster(
    year: int, raw_dir: pathlib.Path | str = DATA_RAW, *, force: bool = False,
) -> dict[str, Any]:
    """Ensure a verified annual GeoTIFF exists and return its provenance."""
    if year not in VIIRS_SOURCES:
        raise KeyError(f"no configured VIIRS source for {year}")
    raw_dir = pathlib.Path(raw_dir)
    source = VIIRS_SOURCES[year]
    if source["expected_sha256"].startswith("PENDING"):
        raise RuntimeError(f"SHA-256 pin has not been configured for VIIRS {year}")
    zip_path = raw_dir / f"viirs_{year}_raw.zip"
    tif_path = raw_dir / f"viirs_{year}_raw.tif"
    sidecar_path = raw_dir / f"viirs_{year}_raw.tif.json"
    downloaded = download_cached(
        source["url"], zip_path, source["expected_sha256"],
        source["expected_bytes"], force=force)
    if tif_path.exists() and sidecar_path.exists() and not force:
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            sidecar = {}
        if (sidecar.get("source_zip_sha256") == downloaded["sha256"]
                and sidecar.get("raster_sha256") == sha256_file(tif_path)
                and sidecar.get("raster_bytes") == tif_path.stat().st_size):
            return {**source, **sidecar, **downloaded,
                    "raster_path": str(tif_path), "raster_cache_status": "hit_verified"}
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist()
                   if name.lower().endswith((".tif", ".tiff"))]
        if len(members) != 1:
            raise ValueError(f"expected one TIFF in {zip_path}, found {members}")
        member = archive.getinfo(members[0])
        raster = _extract_zip_member(
            zip_path, members[0], tif_path, expected_bytes=member.file_size)
    record = {
        **source, **downloaded,
        "source_zip_sha256": downloaded["sha256"],
        "year": year, "raster_path": str(tif_path),
        "raster_bytes": raster["bytes"], "raster_sha256": raster["sha256"],
        "zip_member": raster["zip_member"],
        "raster_cache_status": "extracted_verified",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(sidecar_path, record)
    return record


def _decode_lzw_tiff(data: bytes, expected_size: int) -> bytes:
    """Decode the TIFF flavour of LZW (MSB bit order, early change)."""
    clear_code, eoi_code, first_code = 256, 257, 258
    table: list[bytes | None] = [bytes((i,)) for i in range(256)] + [None, None]
    next_code = first_code
    code_width = 9
    previous: bytes | None = None
    bit_position = 0
    output = bytearray()

    def read_code(width: int) -> int | None:
        """Read a TIFF tag code from the IFD."""
        nonlocal bit_position
        if bit_position + width > len(data) * 8:
            return None
        value = 0
        for _ in range(width):
            byte = data[bit_position >> 3]
            bit = 7 - (bit_position & 7)
            value = (value << 1) | ((byte >> bit) & 1)
            bit_position += 1
        return value

    while True:
        code = read_code(code_width)
        if code is None or code == eoi_code:
            break
        if code == clear_code:
            table = [bytes((i,)) for i in range(256)] + [None, None]
            next_code = first_code
            code_width = 9
            previous = None
            continue
        if code < len(table) and table[code] is not None:
            entry = table[code]
        elif code == next_code and previous is not None:
            entry = previous + previous[:1]
        else:
            raise ValueError(f"invalid TIFF LZW code {code}")
        output.extend(entry)
        if previous is not None and next_code < 4096:
            table.append(previous + entry[:1])
            next_code += 1
            if next_code == (1 << code_width) - 1 and code_width < 12:
                code_width += 1
        previous = entry
    if len(output) < expected_size:
        raise ValueError(
            f"short TIFF LZW decode: {len(output)} bytes, expected {expected_size}")
    return bytes(output[:expected_size])


_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1,
                    8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


@dataclass
class TiffInfo:
    width: int
    height: int
    bits_per_sample: int
    sample_format: int
    compression: int
    predictor: int
    samples_per_pixel: int
    rows_per_strip: int
    strip_offsets: np.ndarray
    strip_byte_counts: np.ndarray
    left: float
    top: float
    xres: float
    yres: float
    nodata: float | None


def _read_tiff_ifd(path: pathlib.Path) -> tuple[dict[int, tuple[int, int, Any]], str]:
    """Read a TIFF header and IFD tags with a minimal parser."""
    with path.open("rb") as handle:
        header = handle.read(8)
        if header[:2] not in (b"II", b"MM"):
            raise ValueError(f"not a little- or big-endian TIFF: {path}")
        endian = "<" if header[:2] == b"II" else ">"
        magic, ifd_offset = struct.unpack(endian + "HI", header[2:8])
        if magic != 42:
            raise ValueError(f"unsupported TIFF magic {magic}: {path}")
        handle.seek(ifd_offset)
        count_raw = handle.read(2)
        if len(count_raw) != 2:
            raise ValueError(f"truncated TIFF IFD: {path}")
        count = struct.unpack(endian + "H", count_raw)[0]
        entries: dict[int, tuple[int, int, Any]] = {}
        entries_start = ifd_offset + 2
        for entry_index in range(count):
            handle.seek(entries_start + entry_index * 12)
            raw = handle.read(12)
            if len(raw) != 12:
                raise ValueError(f"truncated TIFF IFD entry: {path}")
            tag, field_type, n_values = struct.unpack(endian + "HHI", raw[:8])
            type_size = _TIFF_TYPE_SIZES.get(field_type)
            if type_size is None:
                continue
            size = type_size * n_values
            value_field = raw[8:12]
            if size <= 4:
                payload = value_field[:size]
            else:
                value_offset = struct.unpack(endian + "L", value_field)[0]
                handle.seek(value_offset)
                payload = handle.read(size)
            if len(payload) != size:
                raise ValueError(f"truncated TIFF tag {tag}: {path}")
            if field_type in (1, 7):
                values: Any = struct.unpack(endian + f"{n_values}B", payload)
            elif field_type == 2:
                values = payload.rstrip(b"\x00").decode("ascii", errors="replace")
            elif field_type == 3:
                values = struct.unpack(endian + f"{n_values}H", payload)
            elif field_type == 4:
                values = struct.unpack(endian + f"{n_values}L", payload)
            elif field_type == 8:
                values = struct.unpack(endian + f"{n_values}h", payload)
            elif field_type == 9:
                values = struct.unpack(endian + f"{n_values}i", payload)
            elif field_type in (5, 10):
                fmt = "II" if field_type == 5 else "ii"
                values = struct.unpack(endian + f"{n_values * 2}{fmt}", payload)
            elif field_type in (11, 12):
                fmt = "f" if field_type == 11 else "d"
                values = struct.unpack(endian + f"{n_values}{fmt}", payload)
            else:
                values = payload
            entries[tag] = (field_type, n_values, values)
    return entries, endian


def _one(value: Any) -> Any:
    """Unwrap a single-element tuple."""
    return value[0] if isinstance(value, tuple) else value


def _parse_tiff(path: pathlib.Path) -> TiffInfo:
    """Parse the TIFF tags needed for georeferencing."""
    tags, _ = _read_tiff_ifd(path)

    def values(tag: int) -> Any:
        """Return the decoded values of a TIFF tag."""
        return tags[tag][2]

    width = int(_one(values(256)))
    height = int(_one(values(257)))
    bits = int(_one(values(258)))
    compression = int(_one(values(259)))
    predictor = int(_one(values(317))) if 317 in tags else 1
    samples = int(_one(values(277))) if 277 in tags else 1
    rows_per_strip = int(_one(values(278)))
    sample_format = int(_one(values(339))) if 339 in tags else 1
    strip_offsets = np.asarray(values(273), dtype=np.uint64)
    strip_byte_counts = np.asarray(values(279), dtype=np.uint64)
    if samples != 1:
        raise ValueError(f"only single-band VIIRS TIFFs are supported, got {samples} bands")
    if compression not in (1, 5):
        raise ValueError(f"unsupported TIFF compression {compression}")
    if bits not in (8, 16, 32, 64):
        raise ValueError(f"unsupported TIFF bits-per-sample {bits}")
    if sample_format not in (1, 3):
        raise ValueError(f"unsupported TIFF sample format {sample_format}")
    if 33550 not in tags or 33922 not in tags:
        raise ValueError("VIIRS GeoTIFF lacks ModelPixelScale/ModelTiepoint tags")
    scale = np.asarray(values(33550), dtype=float)
    tiepoint = np.asarray(values(33922), dtype=float)
    if len(scale) < 2 or len(tiepoint) < 6:
        raise ValueError("malformed GeoTIFF georeferencing tags")
    left = float(tiepoint[3] - tiepoint[0] * scale[0])
    top = float(tiepoint[4] - tiepoint[1] * scale[1])
    xres = float(scale[0])
    yres = -float(scale[1])
    if xres <= 0 or yres >= 0:
        raise ValueError("expected a north-up raster with positive x and negative y resolution")
    nodata = float(values(42113)) if 42113 in tags else None
    return TiffInfo(
        width=width, height=height, bits_per_sample=bits,
        sample_format=sample_format, compression=compression, predictor=predictor,
        samples_per_pixel=samples, rows_per_strip=rows_per_strip,
        strip_offsets=strip_offsets, strip_byte_counts=strip_byte_counts,
        left=left, top=top, xres=xres, yres=yres, nodata=nodata,
    )


class ArrayRaster:
    """Small in-memory raster used by tests and controlled fixtures."""

    def __init__(
        self, array: np.ndarray, *, left: float, top: float,
        xres: float, yres: float, nodata: float | None = None,
    ) -> None:
        self.array = np.asarray(array, dtype=float)
        if self.array.ndim != 2:
            raise ValueError("array raster must be two-dimensional")
        self.height, self.width = self.array.shape
        self.left, self.top = float(left), float(top)
        self.xres, self.yres = float(xres), float(yres)
        self.nodata = nodata

    def read_row(self, row: int) -> np.ndarray:
        """Read one raster row."""
        return self.array[row]

    def read_points(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Read pixel values at the given coordinates."""
        return self.array[np.asarray(rows, dtype=int), np.asarray(columns, dtype=int)]

    def read_rows(self, row: int, columns: np.ndarray) -> np.ndarray:
        """Read a set of pixels from one row."""
        return self.array[row, columns]

    def read_window(self, row: int, col: int, height: int, width: int) -> np.ndarray:
        """Read a raster window."""
        return self.array[row:row + height, col:col + width]


class RasterioRaster:
    """Efficient windowed backend for large stripped GeoTIFFs."""

    def __init__(self, path: pathlib.Path | str) -> None:
        if rasterio is None:
            raise RuntimeError("rasterio is not installed")
        self._env = rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024)
        self._env.__enter__()
        self._dataset = rasterio.open(path)
        self.width = int(self._dataset.width)
        self.height = int(self._dataset.height)
        transform = self._dataset.transform
        self.left, self.top = float(transform.c), float(transform.f)
        self.xres, self.yres = float(transform.a), float(transform.e)
        self.nodata = self._dataset.nodata

    def __enter__(self) -> "RasterioRaster":
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Exit the context manager and close the dataset."""
        self.close()

    def close(self) -> None:
        """Close the underlying dataset."""
        self._dataset.close()
        self._env.__exit__(None, None, None)

    def read_row(self, row: int) -> np.ndarray:
        """Read one raster row."""
        return self.read_window(row, 0, 1, self.width)[0]

    def read_rows(self, row: int, columns: np.ndarray) -> np.ndarray:
        """Read a set of pixels from one row."""
        return self._dataset.read(
            1, window=Window(int(columns.min()), row, int(columns.max() - columns.min() + 1), 1)
        )[0, columns - columns.min()].astype(np.float64, copy=False)

    def read_window(self, row: int, col: int, height: int, width: int) -> np.ndarray:
        """Read a raster window."""
        window = Window(col, row, width, height)
        return np.asarray(self._dataset.read(1, window=window))

    def read_points(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Read pixel values at the given coordinates."""
        return np.asarray([np.atleast_1d(value)[0] for value in self._dataset.sample(
            [(self.left + (int(col) + 0.5) * self.xres,
              self.top + (int(row) + 0.5) * self.yres)
             for row, col in zip(rows, columns)],
            indexes=1)], dtype=np.float64)


def open_raster(path: pathlib.Path | str) -> RasterioRaster | TiffRaster:
    """Open with rasterio when available, otherwise use the bundled reader."""
    if rasterio is not None:
        return RasterioRaster(path)
    return TiffRaster(path)


class TiffRaster:
    """Windowed reader for the stripped, single-band VIIRS GeoTIFFs."""

    def __init__(self, path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(path)
        self.info = _parse_tiff(self.path)
        self.width = self.info.width
        self.height = self.info.height
        self.left, self.top = self.info.left, self.info.top
        self.xres, self.yres = self.info.xres, self.info.yres
        self.nodata = self.info.nodata
        self._handle = self.path.open("rb")
        self._cached_strip = -1
        self._cached_rows: np.ndarray | None = None

    def __enter__(self) -> "TiffRaster":
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Exit the context manager and close the dataset."""
        self.close()

    def close(self) -> None:
        """Close the underlying dataset."""
        self._handle.close()

    def _decode_strip(self, strip_index: int) -> np.ndarray:
        """Decode one cached TIFF strip."""
        if strip_index == self._cached_strip and self._cached_rows is not None:
            return self._cached_rows
        info = self.info
        if strip_index < 0 or strip_index >= len(info.strip_offsets):
            raise IndexError(f"TIFF strip index out of range: {strip_index}")
        self._handle.seek(int(info.strip_offsets[strip_index]))
        compressed = self._handle.read(int(info.strip_byte_counts[strip_index]))
        if len(compressed) != int(info.strip_byte_counts[strip_index]):
            raise ValueError(f"truncated TIFF strip {strip_index}")
        first_row = strip_index * info.rows_per_strip
        rows = min(info.rows_per_strip, info.height - first_row)
        expected_values = rows * info.width
        expected_bytes = expected_values * (info.bits_per_sample // 8)
        raw = (compressed if info.compression == 1
               else _decode_lzw_tiff(compressed, expected_bytes))
        if len(raw) != expected_bytes:
            raise ValueError(
                f"strip {strip_index} decoded to {len(raw)} bytes, expected {expected_bytes}")
        if info.sample_format == 3 and info.bits_per_sample == 32:
            dtype = np.dtype("<f4")
        elif info.sample_format == 3 and info.bits_per_sample == 64:
            dtype = np.dtype("<f8")
        elif info.sample_format == 1 and info.bits_per_sample == 8:
            dtype = np.dtype("u1")
        elif info.sample_format == 1 and info.bits_per_sample == 16:
            dtype = np.dtype("<u2")
        elif info.sample_format == 1 and info.bits_per_sample == 32:
            dtype = np.dtype("<u4")
        elif info.sample_format == 1 and info.bits_per_sample == 64:
            dtype = np.dtype("<u8")
        else:
            raise ValueError("unsupported TIFF sample representation")
        array = np.frombuffer(raw, dtype=dtype).reshape(rows, info.width)
        if info.predictor == 2:
            array = np.cumsum(array, axis=1, dtype=dtype)
        elif info.predictor != 1:
            raise ValueError(f"unsupported TIFF predictor {info.predictor}")
        self._cached_strip = strip_index
        self._cached_rows = array
        return array

    def read_points(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Read pixel values at the given coordinates."""
        result = np.empty(len(rows), dtype=float)
        strip_indices = rows // self.info.rows_per_strip
        for strip_index in np.unique(strip_indices):
            mask = strip_indices == strip_index
            decoded = self._decode_strip(int(strip_index))
            row_in_strip = rows[mask] % self.info.rows_per_strip
            result[mask] = decoded[row_in_strip, columns[mask]]
        return result

    def read_rows(self, row: int, columns: np.ndarray) -> np.ndarray:
        """Read a set of pixels from one row."""
        strip_index = row // self.info.rows_per_strip
        row_in_strip = row % self.info.rows_per_strip
        decoded = self._decode_strip(strip_index)
        return decoded[row_in_strip, columns].astype(float, copy=False)

    def read_row(self, row: int) -> np.ndarray:
        """Read one raster row."""
        if row < 0 or row >= self.height:
            raise IndexError(f"raster row out of range: {row}")
        strip_index = row // self.info.rows_per_strip
        row_in_strip = row % self.info.rows_per_strip
        return self._decode_strip(strip_index)[row_in_strip]

    def read_window(self, row: int, col: int, height: int, width: int) -> np.ndarray:
        """Read a raster window."""
        if row < 0 or col < 0 or row + height > self.height or col + width > self.width:
            raise IndexError("raster window out of range")
        return np.vstack([self.read_row(index)[col:col + width]
                          for index in range(row, row + height)])


def load_countries(
    path: pathlib.Path | str = DATA_RAW / "ne_110m_admin_0_countries.geojson",
) -> gpd.GeoDataFrame:
    """Load Natural Earth and apply the project-standard China boundary."""
    countries = gpd.read_file(path)
    iso = countries["ISO_A3"].where(countries["ISO_A3"].str.len().eq(3),
                                    countries["ADM0_A3"])
    countries = countries.assign(iso3=iso, country=countries["ADMIN"])
    countries = countries[["iso3", "country", "geometry"]].copy()
    countries = countries[countries["iso3"].str.fullmatch(r"[A-Z]{3}", na=False)]
    countries = map_china.replace_china(countries, iso_col="iso3").to_crs("EPSG:4326")
    if countries["iso3"].duplicated().any():
        raise ValueError("duplicate ISO3 codes after China boundary replacement")
    return countries.reset_index(drop=True)


def _country_pixel_bounds(geometry: Any, raster: Any) -> tuple[int, int, int, int]:
    """Pixel bounds of a country geometry within the raster."""
    minx, miny, maxx, maxy = geometry.bounds
    col0 = max(0, int(math.floor((minx - raster.left) / raster.xres)))
    col1 = min(raster.width, int(math.ceil((maxx - raster.left) / raster.xres)))
    row0 = max(0, int(math.floor((raster.top - maxy) / -raster.yres)))
    row1 = min(raster.height, int(math.ceil((raster.top - miny) / -raster.yres)))
    return col0, col1, row0, row1


def aggregate_country_stats(
    raster: Any, countries: gpd.GeoDataFrame, year: int,
    saturation_threshold: float = SATURATION_THRESHOLD,
) -> pd.DataFrame:
    """Compute pixel-center zonal statistics with explicit missingness flags."""
    rows: list[dict[str, Any]] = []
    for feature in countries.itertuples(index=False):
        feature_geometry = feature.geometry
        if not feature_geometry.is_valid:
            feature_geometry = shapely.make_valid(feature_geometry)
        geometry = shapely.intersection(
            feature_geometry, shapely.box(
                raster.left, raster.top + raster.height * raster.yres,
                raster.left + raster.width * raster.xres, raster.top))
        if geometry is None or geometry.is_empty:
            rows.append({
                "iso3": feature.iso3, "country": feature.country, "year": int(year),
                "ntl_mean": np.nan, "ntl_area_weighted_mean": np.nan,
                "ntl_cos_weighted_sum": np.nan, "ntl_valid_pixel_count": 0,
                "ntl_missing_pixel_count": 0, "ntl_candidate_pixel_count": 0,
                "ntl_valid_fraction": np.nan, "ntl_saturated_pixel_count": 0,
                "ntl_saturated_fraction": np.nan, "ntl_all_missing": True,
                "ntl_status": "outside_raster_coverage" if not feature_geometry.is_empty else "empty_geometry",
            })
            continue
        col0, col1, row0, row1 = _country_pixel_bounds(geometry, raster)
        parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        parts = [part for part in parts if not part.is_empty]
        if not parts:
            rows.append({
                "iso3": feature.iso3, "country": feature.country, "year": int(year),
                "ntl_mean": np.nan, "ntl_area_weighted_mean": np.nan,
                "ntl_cos_weighted_sum": np.nan, "ntl_valid_pixel_count": 0,
                "ntl_missing_pixel_count": 0, "ntl_candidate_pixel_count": 0,
                "ntl_valid_fraction": np.nan, "ntl_saturated_pixel_count": 0,
                "ntl_saturated_fraction": np.nan, "ntl_all_missing": True,
                "ntl_status": "empty_geometry",
            })
            continue
        candidate = valid = missing = saturated = 0
        value_sum = 0.0
        weighted_sum = 0.0
        weight_sum = 0.0
        if col0 < col1 and row0 < row1:
            columns = np.arange(col0, col1)
            x = raster.left + (columns + 0.5) * raster.xres
            for block_start in range(row0, row1, 128):
                block_stop = min(block_start + 128, row1)
                block_height = block_stop - block_start
                block = raster.read_window(block_start, col0, block_height, col1 - col0)
                block_rows = np.arange(block_start, block_stop)
                y = raster.top + (block_rows + 0.5) * raster.yres
                inside = np.zeros(block.shape, dtype=bool)
                for part in parts:
                    minx, miny, maxx, maxy = part.bounds
                    if (maxx < x[0] or minx > x[-1]
                            or maxy < y[-1] or miny > y[0]):
                        continue
                    inside |= shapely.contains_xy(part, x[None, :], y[:, None])
                values = np.asarray(block[inside], dtype=float)
                candidate += int(values.size)
                finite = np.isfinite(values)
                if raster.nodata is not None:
                    finite &= ~np.isclose(values, raster.nodata, rtol=0.0, atol=1e-6)
                valid_values = values[finite]
                valid += int(valid_values.size)
                missing += int((~finite).sum())
                if valid_values.size:
                    value_sum += float(valid_values.sum())
                    row_weights = np.cos(np.deg2rad(y))
                    weights = np.broadcast_to(
                        row_weights[:, None], block.shape)[inside][finite]
                    weighted_sum += float(np.dot(valid_values, weights))
                    weight_sum += float(weights.sum())
                    saturated += int((valid_values >= saturation_threshold).sum())
        all_missing = valid == 0
        rows.append({
            "iso3": feature.iso3, "country": feature.country, "year": int(year),
            "ntl_mean": value_sum / valid if valid else np.nan,
            "ntl_area_weighted_mean": weighted_sum / weight_sum if weight_sum else np.nan,
            "ntl_cos_weighted_sum": weighted_sum if valid else np.nan,
            "ntl_valid_pixel_count": valid, "ntl_missing_pixel_count": missing,
            "ntl_candidate_pixel_count": candidate,
            "ntl_valid_fraction": valid / candidate if candidate else np.nan,
            "ntl_saturated_pixel_count": saturated,
            "ntl_saturated_fraction": saturated / valid if valid else np.nan,
            "ntl_all_missing": bool(all_missing),
            "ntl_status": "ok" if valid else (
                "no_pixel_centers" if candidate == 0 else "all_pixels_missing"),
        })
    return pd.DataFrame(rows)


def _safe_log1p(series: pd.Series) -> pd.Series:
    """log1p on non-negative values (NaN elsewhere)."""
    return series.where(series >= 0).map(lambda value: math.log1p(value))


def build_validation_panel(
    zonal: pd.DataFrame, capacity: pd.DataFrame, beneficiaries: pd.DataFrame,
    master: pd.DataFrame, years: Sequence[int] = DEFAULT_YEARS,
) -> pd.DataFrame:
    """Join paired VIIRS changes to authoritative off-grid changes and controls."""
    if len(years) != 2:
        raise ValueError("exactly two years are required")
    first_year, last_year = map(int, years)
    cap = (capacity.groupby(["iso3", "country", "year"], as_index=False)
           ["capacity_mw"].sum())
    ben = (beneficiaries.groupby(["iso3", "country", "year"], as_index=False)
           ["beneficiaries_thousand"].sum())
    cap_wide = cap.pivot(index="iso3", columns="year", values="capacity_mw")
    ben_wide = ben.pivot(index="iso3", columns="year", values="beneficiaries_thousand")
    country_names = (cap[["iso3", "country"]].drop_duplicates("iso3")
                     .rename(columns={"country": "authority_country"}))
    base = zonal.pivot(index="iso3", columns="year",
                       values="ntl_area_weighted_mean").rename(
                           columns={first_year: "ntl_baseline",
                                    last_year: "ntl_end"})
    names = zonal[["iso3", "country"]].drop_duplicates("iso3")
    panel = names.merge(base, on="iso3", how="left")
    panel = panel.merge(country_names, on="iso3", how="left")

    def wide_column(wide: pd.DataFrame, year: int) -> pd.Series:
        """Get a year's column from a wide frame."""
        column = wide.get(year)
        if column is None:
            return pd.Series(np.nan, index=wide.index)
        return column

    panel["capacity_baseline_mw"] = panel["iso3"].map(
        wide_column(cap_wide, first_year))
    panel["capacity_end_mw"] = panel["iso3"].map(wide_column(cap_wide, last_year))
    panel["beneficiaries_baseline_thousand"] = panel["iso3"].map(
        wide_column(ben_wide, first_year))
    panel["beneficiaries_end_thousand"] = panel["iso3"].map(
        wide_column(ben_wide, last_year))
    controls = master[master["year"].isin([first_year, last_year])].pivot(
        index="iso3", columns="year", values=["population", "gdp_per_capita"])
    for year, label in ((first_year, "baseline"), (last_year, "end")):
        population = controls.get(("population", year))
        gdp = controls.get(("gdp_per_capita", year))
        panel[f"population_{label}"] = panel["iso3"].map(
            population if population is not None else pd.Series(dtype=float))
        panel[f"gdp_per_capita_{label}"] = panel["iso3"].map(
            gdp if gdp is not None else pd.Series(dtype=float))
    panel["ntl_change"] = panel["ntl_end"] - panel["ntl_baseline"]
    panel["ntl_log_change"] = (_safe_log1p(panel["ntl_end"])
                               - _safe_log1p(panel["ntl_baseline"]))
    panel["capacity_change_mw"] = panel["capacity_end_mw"] - panel["capacity_baseline_mw"]
    panel["capacity_log_change"] = (_safe_log1p(panel["capacity_end_mw"])
                                    - _safe_log1p(panel["capacity_baseline_mw"]))
    panel["beneficiaries_change_thousand"] = (
        panel["beneficiaries_end_thousand"] - panel["beneficiaries_baseline_thousand"])
    panel["beneficiaries_log_change"] = (
        _safe_log1p(panel["beneficiaries_end_thousand"])
        - _safe_log1p(panel["beneficiaries_baseline_thousand"]))
    panel["log_gdp_pc_baseline"] = _safe_log1p(panel["gdp_per_capita_baseline"])
    panel["log_population_baseline"] = _safe_log1p(panel["population_baseline"])
    panel["delta_log_gdp_pc"] = (_safe_log1p(panel["gdp_per_capita_end"])
                                 - _safe_log1p(panel["gdp_per_capita_baseline"]))
    panel["delta_log_population"] = (_safe_log1p(panel["population_end"])
                                     - _safe_log1p(panel["population_baseline"]))
    panel["viirs_pair_complete"] = panel[["ntl_baseline", "ntl_end"]].notna().all(axis=1)
    panel["capacity_pair_complete"] = panel[
        ["capacity_baseline_mw", "capacity_end_mw"]].notna().all(axis=1)
    panel["beneficiaries_pair_complete"] = panel[
        ["beneficiaries_baseline_thousand", "beneficiaries_end_thousand"]].notna().all(axis=1)
    model_columns = [
        "ntl_log_change", "log_gdp_pc_baseline", "log_population_baseline",
        "delta_log_gdp_pc", "delta_log_population",
    ]
    panel["complete_case_capacity_model"] = (
        panel[model_columns + ["capacity_log_change"]].notna().all(axis=1))
    panel["complete_case_beneficiaries_model"] = (
        panel[model_columns + ["beneficiaries_log_change"]].notna().all(axis=1))
    panel["first_year"] = first_year
    panel["last_year"] = last_year
    return panel.sort_values("iso3").reset_index(drop=True)


def _morans_i_knn(
    frame: pd.DataFrame, values: np.ndarray, *, k: int = 4,
    permutations: int = 499, seed: int = 20261219,
) -> dict[str, Any]:
    """Small spatial-autocorrelation diagnostic using k-nearest neighbours."""
    n = len(frame)
    if n < 4:
        return {"morans_i": np.nan, "permutation_p_value": np.nan,
                "neighbors": max(0, n - 1), "status": "insufficient_countries"}
    coordinates = frame[["country_lon", "country_lat"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        return {"morans_i": np.nan, "permutation_p_value": np.nan,
                "neighbors": max(0, n - 1), "status": "missing_coordinates"}
    distances = cdist(coordinates, coordinates)
    np.fill_diagonal(distances, np.inf)
    neighbors = min(k, n - 1)
    nearest = np.argsort(distances, axis=1)[:, :neighbors]
    weights = np.zeros((n, n), dtype=float)
    weights[np.arange(n)[:, None], nearest] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)
    z = np.asarray(values, dtype=float)
    z = z - z.mean()
    denominator = float(np.dot(z, z))
    if denominator == 0:
        return {"morans_i": np.nan, "permutation_p_value": np.nan,
                "neighbors": neighbors, "status": "zero_variance"}
    s0 = float(weights.sum())

    def statistic(vector: np.ndarray) -> float:
        """Centred summary statistic for the bootstrap."""
        centered = vector - vector.mean()
        return float(n / s0 * np.dot(centered, weights @ centered)
                     / np.dot(centered, centered))

    observed = statistic(z)
    rng = np.random.default_rng(seed)
    null = np.array([statistic(rng.permutation(z)) for _ in range(permutations)])
    p_value = (1 + int((null >= observed).sum())) / (permutations + 1)
    return {
        "morans_i": observed, "permutation_p_value": p_value,
        "neighbors": int(neighbors), "permutations": int(permutations),
        "status": "ok",
        "interpretation": "positive residual spatial autocorrelation is expected; "
                          "the diagnostic does not make the regression causal",
    }


def fit_descriptive_model(
    panel: pd.DataFrame, exposure: str, *, complete_case_column: str,
) -> dict[str, Any]:
    """Fit a bounded descriptive OLS association with baseline GDP/population controls."""
    columns = [
        "ntl_log_change", exposure, "log_gdp_pc_baseline",
        "log_population_baseline", "delta_log_gdp_pc", "delta_log_population",
        "country_lon", "country_lat",
    ]
    data = panel.loc[panel[complete_case_column], columns].replace(
        [np.inf, -np.inf], np.nan).dropna().copy()
    if len(data) < 8:
        return {
            "status": "insufficient_complete_cases", "n_countries": int(len(data)),
            "exposure": exposure, "coefficient": np.nan,
            "hc3_standard_error": np.nan, "p_value": np.nan,
            "confidence_interval_95": [np.nan, np.nan], "r_squared": np.nan,
            "spatial_autocorrelation": _morans_i_knn(data, np.zeros(len(data))),
        }
    predictors = [
        exposure, "log_gdp_pc_baseline", "log_population_baseline",
        "delta_log_gdp_pc", "delta_log_population",
    ]
    design = sm.add_constant(data[predictors], has_constant="add")
    model = sm.OLS(data["ntl_log_change"], design).fit(cov_type="HC3")
    interval = model.conf_int().loc[exposure]
    residuals = np.asarray(model.resid, dtype=float)
    return {
        "status": "ok", "n_countries": int(len(data)), "exposure": exposure,
        "coefficient": float(model.params[exposure]),
        "hc3_standard_error": float(model.bse[exposure]),
        "p_value": float(model.pvalues[exposure]),
        "confidence_interval_95": [float(interval.iloc[0]), float(interval.iloc[1])],
        "r_squared": float(model.rsquared),
        "controls": predictors[1:],
        "covariance": "HC3; not clustered for spatial dependence",
        "spatial_autocorrelation": _morans_i_knn(data, residuals),
        "interpretation": "descriptive conditional association; not a causal effect",
    }


def _pair_correlation(panel: pd.DataFrame, column: str) -> dict[str, Any]:
    """Spearman correlation of lights change with one covariate."""
    data = panel[["ntl_log_change", column]].replace(
        [np.inf, -np.inf], np.nan).dropna()
    if len(data) < 3:
        return {"n_countries": int(len(data)), "pearson_r": np.nan,
                "pearson_p_value": np.nan, "spearman_rho": np.nan,
                "spearman_p_value": np.nan, "status": "insufficient_pairs"}
    pearson = pearsonr(data["ntl_log_change"], data[column])
    spearman = spearmanr(data["ntl_log_change"], data[column])
    return {
        "n_countries": int(len(data)), "pearson_r": float(pearson.statistic),
        "pearson_p_value": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p_value": float(spearman.pvalue), "status": "ok",
    }


def build_validation_summary(
    panel: pd.DataFrame, sources: Sequence[Mapping[str, Any]],
    raster_metadata: Sequence[Mapping[str, Any]], years: Sequence[int],
) -> dict[str, Any]:
    """Assemble machine-readable results with explicit non-causal boundaries."""
    real_raster = bool(raster_metadata) and all(
        record.get("cache_status") in ("hit_verified", "downloaded_verified")
        and record.get("raster_cache_status") in ("hit_verified", "extracted_verified")
        for record in raster_metadata)
    if real_raster:
        status = "completed_real_raster"
    elif raster_metadata:
        status = "incomplete_raster_verification"
    else:
        status = "not_run_no_real_raster"
    return {
        "module": "34_viirs_validation",
        "validation_status": status,
        "years": [int(year) for year in years],
        "countries": sorted(panel["iso3"].dropna().astype(str).unique().tolist()),
        "viirs_role": "independent_observational_proxy",
        "ground_truth": False,
        "causal_identification": False,
        "independent_validation": False,
        "grid_offgrid_separable": False,
        "interpretation": "descriptive_association_not_causal_offgrid_validation",
        "countries_in_zonal_table": int(panel["iso3"].nunique()),
        "countries_with_complete_viirs_pair": int(panel["viirs_pair_complete"].sum()),
        "countries_with_complete_capacity_pair": int(panel["capacity_pair_complete"].sum()),
        "countries_with_complete_beneficiary_pair": int(
            panel["beneficiaries_pair_complete"].sum()),
        "correlations": {
            "offgrid_capacity": _pair_correlation(panel, "capacity_log_change"),
            "offgrid_beneficiaries": _pair_correlation(panel, "beneficiaries_log_change"),
        },
        "descriptive_models": {
            "ntl_change_on_offgrid_capacity_change": fit_descriptive_model(
                panel, "capacity_log_change",
                complete_case_column="complete_case_capacity_model"),
            "ntl_change_on_offgrid_beneficiary_change": fit_descriptive_model(
                panel, "beneficiaries_log_change",
                complete_case_column="complete_case_beneficiaries_model"),
        },
        "saturation": {
            "diagnostic_threshold_nw_cm2_sr": SATURATION_THRESHOLD,
            "treatment": "reported as a diagnostic; bright pixels are not corrected or dropped",
        },
        "limitations": {
            "spatial_autocorrelation": "Country residuals are spatially dependent; HC3 "
                                      "intervals and the KNN Moran diagnostic do not solve "
                                      "spatial confounding.",
            "saturation": "VIIRS DNB can saturate over very bright cores; the annual "
                          "composite and the diagnostic threshold do not recover clipped radiance.",
            "grid_offgrid_confounding": "Nighttime lights respond to grid expansion, urban "
                                       "growth, industry, airports, fishing and other sources; "
                                       "they cannot isolate off-grid capacity or beneficiaries.",
            "cloud_sensor": "Annual cloud-free composites reduce but do not eliminate cloud, "
                            "moonlight, atmospheric, snow and background-filtering effects; "
                            "2021 and 2023 both use NOAA-20 VJ146A4, not a cross-sensor series.",
            "zonal_method": "Pixel-center containment and cosine-latitude weights are used; "
                            "small countries and complex coastlines remain scale-sensitive.",
            "causal_boundary": "No randomisation, exclusion restriction or counterfactual is "
                               "available; coefficients are associations only.",
        },
        "sources": _portable_metadata(list(sources)),
        "raster_metadata": _portable_metadata(list(raster_metadata)),
        "outputs": {
            "zonal_stats": "tables/viirs_zonal_stats.csv",
            "validation_panel": "tables/viirs_validation_panel.csv",
            "summary": "tables/viirs_validation_summary.json",
            "figure_png": "figures/fig38_viirs_validation.png",
        },
    }


def create_validation_figure(
    panel: pd.DataFrame, countries: gpd.GeoDataFrame,
) -> None:
    """Render the standard China map and two descriptive change scatters."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    map_frame = countries.merge(panel[["iso3", "ntl_log_change"]], on="iso3", how="left")
    map_frame.plot(color="#e5e7eb", ax=axes[0],
                   edgecolor="white", linewidth=0.25)
    map_frame.dropna(subset=["ntl_log_change"]).plot(
        column="ntl_log_change", cmap="viridis", legend=True, ax=axes[0],
        edgecolor="white", linewidth=0.25)
    map_china.ten_dash(axes[0])
    axes[0].set_title("VIIRS log-change, paired years")
    axes[0].set_axis_off()
    specs = [
        ("capacity_log_change", "Off-grid capacity log-change", "#2D7FF9"),
        ("beneficiaries_log_change", "Off-grid beneficiaries log-change", "#10B981"),
    ]
    for axis, (column, label, color) in zip(axes[1:], specs):
        data = panel[["ntl_log_change", column]].replace(
            [np.inf, -np.inf], np.nan).dropna()
        axis.scatter(data[column], data["ntl_log_change"], s=24, alpha=0.75,
                     color=color, edgecolors="none")
        if len(data) >= 2 and data[column].std() > 0:
            slope, intercept = np.polyfit(data[column], data["ntl_log_change"], 1)
            grid = np.linspace(data[column].min(), data[column].max(), 100)
            axis.plot(grid, intercept + slope * grid, color="#111827", lw=1.2)
        axis.axhline(0, color="#6b7280", lw=0.7)
        axis.axvline(0, color="#6b7280", lw=0.7)
        axis.set_xlabel(label)
        axis.set_ylabel("VIIRS area-weighted log-change")
        axis.set_title(f"Descriptive association (n={len(data)})")
    first_year, last_year = int(panel["first_year"].iloc[0]), int(panel["last_year"].iloc[0])
    fig.suptitle(
        f"VIIRS nighttime-light change and off-grid reporting, {first_year}–{last_year}",
        fontsize=12)
    fig.text(
        0.5, 0.01,
        "Observational association only; not causal. Nighttime lights also reflect grid "
        "expansion, urban/industrial activity, clouds and sensor effects.",
        ha="center", fontsize=8, color="#374151")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save_figure(
        fig, "fig38_viirs_validation",
        "Figure 38 | Descriptive observational association between VIIRS annual-composite "
        "nighttime-light change and authoritative off-grid capacity/beneficiary change, "
        "2021–2023. VIIRS is an independent observational proxy, not ground truth; the "
        "analysis is not causal and cannot separate grid from off-grid drivers.")


def _write_source_metadata(records: Sequence[Mapping[str, Any]]) -> None:
    """Write the VIIRS source-provenance sidecar."""
    payload = {
        "dataset": "VIIRS/VJ146A4 annual AllAngle_Composite_Snow_Free",
        "source_page": "https://www.lightpollutionmap.info/help.html#FAQ30",
        "download_access": "open direct HTTPS ZIP; no authentication required",
        "verification": "pinned byte count and SHA-256 checked before extraction",
        "records": _portable_metadata(list(records)),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(DATA_RAW / "viirs_sources.json", payload)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the VIIRS descriptive validation stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs=2, type=int, default=list(DEFAULT_YEARS))
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)
    years = tuple(sorted(args.years))
    if years[0] == years[1]:
        parser.error("two distinct years are required")
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    try:
        records: list[dict[str, Any]] = []
        zonal_frames: list[pd.DataFrame] = []
        countries = load_countries()
        for year in years:
            log(f"ensuring verified VIIRS raster for {year}")
            record = ensure_viirs_raster(year, force=args.force_download)
            records.append(record)
            with open_raster(record["raster_path"]) as raster:
                log(f"zonal statistics for {year}: {raster.width}x{raster.height}")
                zonal_frames.append(aggregate_country_stats(raster, countries, year))
        zonal = pd.concat(zonal_frames, ignore_index=True)
        save_table(
            zonal.sort_values(["iso3", "year"]), "viirs_zonal_stats.csv",
            "VIIRS country zonal statistics. Pixel-center containment; area-weighted mean "
            "uses cosine-latitude weights. VIIRS is an observational proxy, not ground truth.")
        capacity = load_authoritative_capacity()
        beneficiaries = load_authoritative_beneficiaries()
        master = load_country_year_master()
        panel = build_validation_panel(zonal, capacity, beneficiaries, master, years)
        panel = panel.merge(
            countries.assign(
                country_lon=countries.geometry.representative_point().x,
                country_lat=countries.geometry.representative_point().y,
            )[["iso3", "country_lon", "country_lat"]],
            on="iso3", how="left", validate="one_to_one")
        save_table(
            panel, "viirs_validation_panel.csv",
            "Paired VIIRS change and authoritative off-grid change with GDP/population "
            "controls. Descriptive association only; no causal or grid/off-grid attribution.")
        summary = build_validation_summary(panel, VIIRS_SOURCES.values(), records, years)
        _atomic_write_json(TAB / "viirs_validation_summary.json", summary)
        _write_source_metadata(records)
        create_validation_figure(panel, countries)
        log(f"VIIRS validation completed: countries={panel['iso3'].nunique()}, "
            f"complete VIIRS pairs={int(panel['viirs_pair_complete'].sum())}")
        return 0
    except Exception as exc:
        failure = {
            "module": "34_viirs_validation",
            "validation_status": "failed_no_completed_real_raster_validation",
            "ground_truth": False,
            "causal_identification": False,
            "independent_validation": False,
            "grid_offgrid_separable": False,
            "interpretation": "failure_not_a_validation_result",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "attempted_sources": [VIIRS_SOURCES[int(year)] for year in years],
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(TAB / "viirs_validation_summary.json", failure)
        log(f"VIIRS validation failed: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
