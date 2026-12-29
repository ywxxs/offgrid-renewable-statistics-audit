"""Stage 01 - atomic, hash-verified download of all raw datasets.

Every response is written to a ``.part`` file, schema-checked and hashed before
it replaces the target.  Cached files are reused only when the recorded SHA-256
matches the local file and HTTP validators do not indicate a change.  A failed
HEAD or GET never silently falls back to an old file.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATASETS,
    OWID_GRAPHER_BASE,
    RAW_DIR,
    SOURCES_FILE,
    save_sources,
)

USER_AGENT = (
    "IRENA-B-research-pipeline/1.0 "
    "(academic data pipeline; contact: project owner)"
)
TIMEOUT_SEC = 60
MAX_ATTEMPTS = 3
BACKOFF_BASE_SEC = 2.0
CHUNK_BYTES = 64 * 1024
MANDATORY_KEY_COLUMNS = ("Entity", "Code", "Year")


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file (streamed, constant memory)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _head_metadata(url: str) -> dict:
    """Fetch cache validators with retry; report failure explicitly."""
    last_err: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            r = requests.head(
                url, timeout=TIMEOUT_SEC, headers={"User-Agent": USER_AGENT},
                allow_redirects=True,
            )
            if r.status_code < 500 and r.status_code != 429:
                return {
                    "status": r.status_code,
                    "etag": r.headers.get("ETag"),
                    "last_modified": r.headers.get("Last-Modified"),
                    "content_length": r.headers.get("Content-Length"),
                }
            last_err = requests.HTTPError(f"HEAD HTTP {r.status_code}")
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_BASE_SEC * attempt)
        except requests.RequestException as err:
            last_err = err
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_BASE_SEC * attempt)
    return {"status": None, "error": type(last_err).__name__}


def _prior_record(target_path: Path) -> dict:
    """Load the prior provenance record for a target path from _SOURCES.json."""
    if not SOURCES_FILE.exists():
        return {}
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    return sources.get(target_path.name, {})


def _reusable_record(target_path: Path, meta: dict, prior: dict,
                     overwrite: bool, expected_sha256: str | None = None) -> dict | None:
    """Return a provenance record only for a hash-verified unchanged cache.

    The pinned SHA-256 is the validity guarantee.  A reachable server adds a
    freshness check (ETag / Last-Modified); an unreachable server must not
    force a re-download when the local copy already matches the pinned hash.
    """
    if overwrite or not target_path.exists() or not prior:
        return None
    local_hash = sha256_of(target_path)
    if not prior.get("sha256") or prior["sha256"] != local_hash:
        return None
    if expected_sha256 is not None and local_hash != expected_sha256:
        return None

    if meta.get("status") == 200:
        if meta.get("etag") and prior.get("etag"):
            unchanged = meta["etag"] == prior["etag"]
        elif meta.get("last_modified") and prior.get("last_modified"):
            unchanged = meta["last_modified"] == prior["last_modified"]
        else:
            unchanged = False
        if not unchanged:
            return None
        return {
            **prior,
            "status": "reused_hash_verified",
            "http_status": 200,
            "sha256": local_hash,
            "bytes": target_path.stat().st_size,
        }
    if meta.get("status") is None:
        # network unreachable: the pinned hash still guarantees the content
        return {
            **prior,
            "status": "reused_offline_hash_verified",
            "http_status": None,
            "sha256": local_hash,
            "bytes": target_path.stat().st_size,
        }
    return None


def _validate_csv_schema(path: Path) -> None:
    """Reject files that do not carry the mandatory OWID key columns."""
    import csv as _csv

    with path.open("r", encoding="utf-8", newline="") as fh:
        header = next(_csv.reader(fh), None)
    if header is None or not set(MANDATORY_KEY_COLUMNS).issubset(header):
        raise ValueError(
            f"{path.name} rejected: missing mandatory key columns "
            f"{MANDATORY_KEY_COLUMNS} (header was {header!r}). "
            "The endpoint probably returned an error page."
        )


def _part_path(target_path: Path) -> Path:
    """Return the .part download-staging path for a target."""
    return target_path.with_name(target_path.name + ".part")


def _verify_and_replace(part_path: Path, target_path: Path,
                        expected_sha256: str | None = None) -> str:
    """Verify a downloaded .part file's SHA-256 and atomically move it into place."""
    digest = sha256_of(part_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {target_path.name}: "
            f"expected {expected_sha256}, got {digest}"
        )
    part_path.replace(target_path)
    if sha256_of(target_path) != digest:
        raise OSError(f"Post-replacement hash verification failed: {target_path}")
    return digest


def download_csv(url: str, target_path: Path, overwrite: bool = False,
                 expected_sha256: str | None = None,
                 head_meta: dict | None = None) -> dict:
    """Download to ``.part``, validate, hash and atomically replace the target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    meta = head_meta if head_meta is not None else _head_metadata(url)
    prior = _prior_record(target_path)
    cached = _reusable_record(target_path, meta, prior, overwrite,
                              expected_sha256=expected_sha256)
    if cached is not None:
        return cached

    part_path = _part_path(target_path)
    last_err: Exception | None = None
    get_status = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with requests.get(
                url, stream=True, timeout=TIMEOUT_SEC,
                headers={"User-Agent": USER_AGENT},
            ) as r:
                get_status = r.status_code
                r.raise_for_status()
                with part_path.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=CHUNK_BYTES):
                        if chunk:
                            fh.write(chunk)
            _validate_csv_schema(part_path)
            digest = _verify_and_replace(
                part_path, target_path, expected_sha256=expected_sha256,
            )
            return {
                "url": url,
                "download_date_utc": _dt.datetime.now(
                    _dt.timezone.utc
                ).isoformat(timespec="seconds"),
                "http_status": get_status,
                "etag": meta.get("etag"),
                "last_modified": meta.get("last_modified"),
                "sha256": digest,
                "bytes": target_path.stat().st_size,
                "status": "downloaded",
                "attempts": attempt,
            }
        except requests.RequestException as err:
            last_err = err
            part_path.unlink(missing_ok=True)
            if attempt == MAX_ATTEMPTS:
                # last resort: a local copy pinned to the expected hash is
                # still valid even when the network is down; an explicit
                # overwrite request must never fall back to cache
                fallback = _reusable_record(
                    target_path, {"status": None}, prior, overwrite,
                    expected_sha256=expected_sha256)
                if fallback is not None:
                    return fallback
                raise
            time.sleep(BACKOFF_BASE_SEC * attempt)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise
    raise RuntimeError(f"Download failed: {last_err}")


def _fetch_worldbank_population(url: str) -> tuple[str, bytes, int, int]:
    """Fetch and convert World Bank JSON with retry."""
    import csv as _csv
    import io

    last_err: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            r = requests.get(
                url, timeout=TIMEOUT_SEC, headers={"User-Agent": USER_AGENT},
            )
            status = r.status_code
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
                raise ValueError(f"Unexpected World Bank API payload from {url}")
            buf = io.StringIO()
            writer = _csv.writer(buf)
            writer.writerow(["Entity", "Code", "Year", "Population"])
            n = 0
            for row in payload[1]:
                if row.get("value") is None:
                    continue
                writer.writerow([
                    (row.get("country") or {}).get("value"),
                    row.get("countryiso3code"),
                    int(row["date"]),
                    int(row["value"]),
                ])
                n += 1
            return buf.getvalue().encode("utf-8"), n, status, attempt
        except (requests.RequestException, ValueError, KeyError, TypeError) as err:
            last_err = err
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(BACKOFF_BASE_SEC * attempt)
    raise RuntimeError(f"World Bank download failed: {last_err}")


def _atomic_worldbank_csv(target: Path, csv_bytes: bytes,
                          expected_sha256: str | None = None) -> str:
    """Write World Bank CSV bytes to a .part file, verify and atomically replace the target."""
    part_path = _part_path(target)
    try:
        part_path.write_bytes(csv_bytes)
        _validate_csv_schema(part_path)
        return _verify_and_replace(
            part_path, target, expected_sha256=expected_sha256,
        )
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def download_entry(key: str, spec: dict, overwrite: bool, sources: dict) -> dict:
    """Fetch one registry entry; all fetchers honour cache and ``--force``."""
    fetcher = spec.get("fetcher", "owid_csv")
    filename = spec.get("filename") or f"{spec['slug']}.csv"
    target = RAW_DIR / filename
    url = (spec["url"] if fetcher == "worldbank_json"
           else OWID_GRAPHER_BASE.format(slug=spec["slug"]))
    print(f"[01] {key:34s} <- {url}")

    meta = _head_metadata(url)
    prior = sources.get(filename, {})
    expected_sha256 = spec.get("expected_sha256")
    cached = _reusable_record(target, meta, prior, overwrite,
                              expected_sha256=expected_sha256)
    if cached is not None:
        record = cached
    elif fetcher == "worldbank_json":
        csv_bytes, n_rows, status, attempts = _fetch_worldbank_population(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = _atomic_worldbank_csv(target, csv_bytes,
                                       expected_sha256=expected_sha256)
        record = {
            "url": url,
            "download_date_utc": _dt.datetime.now(
                _dt.timezone.utc
            ).isoformat(timespec="seconds"),
            "http_status": status,
            "etag": meta.get("etag"),
            "last_modified": meta.get("last_modified"),
            "sha256": digest,
            "bytes": target.stat().st_size,
            "status": "downloaded",
            "rows": n_rows,
            "attempts": attempts,
        }
    else:
        record = download_csv(
            url, target, overwrite=overwrite, head_meta=meta,
            expected_sha256=expected_sha256,
        )

    record.update({
        "dataset_key": key,
        "fetcher": fetcher,
        "variable": spec["variable"],
        "unit": spec["unit"],
        "publisher": spec["publisher"],
        "distributor": spec["distributor"],
        "role": spec["role"],
        "license": spec["license"],
    })
    sources[filename] = record
    print(f"      {record['status']:22s} {record['bytes']:>9,} bytes "
          f"sha256={record['sha256'][:16]}...")
    return record


def download_all(only: list[str] | None = None, overwrite: bool = False) -> dict:
    """Download every registry dataset (or a subset) and write provenance."""
    selected = only or list(DATASETS)
    unknown = [k for k in selected if k not in DATASETS]
    if unknown:
        raise KeyError(f"Unknown dataset keys: {unknown}. "
                       f"Available: {list(DATASETS)}")

    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8")) \
        if SOURCES_FILE.exists() else {}

    for key in selected:
        download_entry(key, DATASETS[key], overwrite=overwrite, sources=sources)

    sources["_registry_version"] = "1.2.0"
    save_sources(sources)
    print(f"[01] provenance -> {SOURCES_FILE}")
    return sources


def main() -> None:
    """Run the B data acquisition layer: download, hash-verify and register every source."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="re-download every source even if its cache is valid")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of dataset keys to download")
    args = ap.parse_args()
    download_all(only=args.only, overwrite=args.force)


if __name__ == "__main__":
    main()
