#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_download.py — OffGrid-SDG7 data acquisition layer
=====================================
Fetches the raw data required by OffGrid-SDG7 from five independent data channels and writes the data/raw/_SOURCES.json
provenance register (URL, download date, SHA-256, bytes).

Data channels
--------
1. IRENA official statistics extract (2024 edition): on/off-grid split, SDG 7.b.1 per-capita capacity,
   SDG 7.a.1 public finance flows — via a public GitHub mirror (irena.org is blocked in this
   environment; the mirror's About page notes the original source IRENA (2024), Renewable energy
   statistics 2024).
2. IRENA 2021 historical extract: for revision-history meta-science (cross-version cell alignment).
3. OWID Grapher CSVs: population (UN WPP), electrification rate (WB/WHO), solar installations
   (IRENA), LCOE (IRENA) etc. — independent references for cross-source reconciliation.
4. World Bank API: electrification rate, GDP per capita, Gini (penumbra/inequality analyses).
5. UN SDG Global Database API: the official SDG 7.b.1 series (fed by IRENA, published by the UN
Statistics Division) — cross-institution reconciliation.

Engineering conventions
--------
- All downloads retry 3 times with exponential backoff; on failure, never fall back to an old file.
- Downloads write to .part first and atomically replace after a non-empty check.
- Existing files are skipped only when the SHA-256 matches the provenance register (--force re-downloads).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# ---------------------------------------------------------------- source register
SOURCES = [
    # (filename, URL, channel description, required?)
    dict(
        fname="IRENA_Stats_extract_2024_H2.xlsx",
        url="https://raw.githubusercontent.com/AakankshaLanghani/IRENA-Renewable-Energy-Statistics-2024-PowerBI/HEAD/IRENA_Stats_extract_2024%20H2.xlsx",
        channel="IRENA official statistics 2024 extract (public GitHub mirror; About page notes: IRENA (2024), Renewable energy statistics 2024, Abu Dhabi)",
        required=True,
        manual_note="irena.org returns 403 in this network environment, so a public GitHub mirror is used; the file is IRENA's officially published statistics extract, unmodified.",
    ),
    dict(
        fname="irena_offgrid_extract_2024.xlsx",
        url="https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2024/Dec/IRENA_OFGStats_Extract_2024.xlsx",
        channel="IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract (the off-grid capacity authority)",
        required=True,
        manual_note="The off-grid dedicated extract; used to build the renewable off-grid leaf-node capacity panel and reconciled against the official PDF Total rows.",
    ),
    dict(
        fname="irena_elec_2021_01.xlsx",
        url="https://raw.githubusercontent.com/hsl38/IRENA-Renewable-Energy-Statistics-2021/HEAD/irena_renewable_stats_2021/data/irena_elec_2021_01.xlsx",
        channel="IRENA 2021 statistics historical edition (public GitHub mirror; the comparison vintage for revision-history meta-science)",
        required=True,
        manual_note="The 2021 edition snapshot, used for same-cell revision-rate comparison against the 2024 edition.",
    ),
    dict(
        fname="population.csv",
        url="https://ourworldindata.org/grapher/population.csv",
        channel="OWID Grapher — population (UN World Population Prospects)",
        required=True,
    ),
    dict(
        fname="share-of-the-population-with-access-to-electricity.csv",
        url="https://ourworldindata.org/grapher/share-of-the-population-with-access-to-electricity.csv",
        channel="OWID Grapher — electrification rate (World Bank / WHO)",
        required=True,
    ),
    dict(
        fname="number-of-people-with-and-without-electricity-access.csv",
        url="https://ourworldindata.org/grapher/number-of-people-with-and-without-electricity-access.csv",
        channel="OWID Grapher — population with/without electricity (World Bank / WHO)",
        required=True,
    ),
    dict(
        fname="installed-solar-pv-capacity.csv",
        url="https://ourworldindata.org/grapher/installed-solar-pv-capacity.csv",
        channel="OWID Grapher — solar installations (IRENA Renewable Capacity Statistics, cross-source reconciliation reference)",
        required=True,
    ),
    dict(
        fname="installed-global-renewable-energy-capacity-by-technology.csv",
        url="https://ourworldindata.org/grapher/installed-global-renewable-energy-capacity-by-technology.csv",
        channel="OWID Grapher — global renewable installations by technology (IRENA, global context)",
        required=False,
    ),
    dict(
        fname="levelized-cost-of-energy.csv",
        url="https://ourworldindata.org/grapher/levelized-cost-of-energy.csv",
        channel="OWID Grapher — renewable energy LCOE (IRENA, capacity-value economics reference)",
        required=False,
    ),
    dict(
        fname="modern-renewable-prod.csv",
        url="https://ourworldindata.org/grapher/modern-renewable-prod.csv",
        channel="OWID Grapher — renewable generation by source (IRENA, generation/capacity-ratio check)",
        required=False,
    ),
    dict(
        fname="cumulative-installed-wind-energy-capacity-gigawatts.csv",
        url="https://ourworldindata.org/grapher/cumulative-installed-wind-energy-capacity-gigawatts.csv",
        channel="OWID Grapher — wind installations (IRENA construct, cross-source check extension)",
        required=False,
    ),
    dict(
        fname="installed-geothermal-capacity.csv",
        url="https://ourworldindata.org/grapher/installed-geothermal-capacity.csv",
        channel="OWID Grapher — geothermal installations (IRENA construct, cross-source check extension)",
        required=False,
    ),
    dict(
        fname="hydropower-consumption.csv",
        url="https://ourworldindata.org/grapher/hydropower-consumption.csv",
        channel="OWID Grapher — hydro primary energy (energy construct, cross-source reference)",
        required=False,
    ),
    dict(
        fname="gdp-per-capita-worldbank.csv",
        url="https://ourworldindata.org/grapher/gdp-per-capita-worldbank.csv",
        channel="OWID Grapher — GDP per capita (World Bank)",
        required=True,
    ),
    dict(
        fname="countries.geo.json",
        url="https://raw.githubusercontent.com/johan/world.geo.json/master/countries.geo.json",
        channel="World country boundaries GeoJSON (johan/world.geo.json, derived from Natural Earth)",
        required=True,
    ),
]

# World Bank API indicators (REST, key-free)
WB_INDICATORS = [
    ("wb_access_electricity.csv", "EG.ELC.ACCS.ZS", "Access to electricity (% of population)"),
    ("wb_gdp_per_capita.csv", "NY.GDP.PCAP.CD", "GDP per capita (current US$)"),
    ("wb_gini.csv", "SI.POV.GINI", "Gini index"),
    # T&D losses: upgrades the documented 8% constant of conceptual-ladder L4 to country-level empirical calibration
    ("wb_tnd_loss.csv", "EG.ELC.LOSS.ZS",
     "Electric power transmission and distribution losses (% of output)"),
    # Note: the residential electricity price indicator EG.ELC.RASC.ZS has been archived by the World Bank (API returns invalid parameter),
    # so conceptual-ladder L5's 0.10 USD/kWh remains a documented constant (declared in METHOD.md §11).
]
WB_API = "https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=20000"

# UN SDG Global Database API
UN_SDG_API = "https://unstats.un.org/sdgapi/v1/sdg/Indicator/Data?indicator=7.b.1&pageSize={ps}&page={p}"

DOWNLOAD_DATE = dt.date.today().isoformat()


# ---------------------------------------------------------------- utilities
def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file (streamed, constant memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prior_sources() -> dict:
    """Load the previous provenance register from data/raw/_SOURCES.json if present."""
    path = RAW / "_SOURCES.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r.get("fname"): r for r in data.get("sources", [])}


def _cache_ok(path: Path, prior: dict) -> bool:
    """True when the cached file exists and its SHA-256 matches the prior register entry."""
    return bool(
        path.exists() and prior.get("sha256")
        and sha256_of(path) == prior["sha256"]
    )


def fetch(url: str, out: Path, tries: int = 3, timeout: int = 180) -> bool:
    """Download to .part, validate non-empty, then atomically replace."""
    part = out.with_name(out.name + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if part.stat().st_size > 0:
                part.replace(out)
                return True
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"    [retry {attempt + 1}/{tries}] {type(e).__name__}: {str(e)[:90]}")
            time.sleep(2 ** attempt)
        finally:
            part.unlink(missing_ok=True)
    return False


def fetch_json(url: str, tries: int = 3, timeout: int = 120):
    """GET a JSON URL with retries and a browser-like User-Agent; return the parsed payload."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"    [retry {attempt + 1}/{tries}] {type(e).__name__}: {str(e)[:90]}")
            time.sleep(2 ** attempt)
    return None


# ---------------------------------------------------------------- channels
def download_fixed_sources(force: bool) -> list[dict]:
    """Download the fixed-URL files in the SOURCES register."""
    records = []
    prior = _prior_sources()
    for src in SOURCES:
        out = RAW / src["fname"]
        reused = out.exists() and not force and _cache_ok(
            out, prior.get(src["fname"], {}))
        if reused:
            print(f"  [skip] {src['fname']} (hash verified)")
            ok = True
        else:
            print(f"  [get ] {src['fname']}  <-  {src['url'][:72]}...")
            ok = fetch(src["url"], out)
            print(f"         {'OK' if ok else 'FAILED'}  {out.stat().st_size if ok else 0} bytes")
        records.append({
            "fname": src["fname"],
            "url": src["url"],
            "channel": src["channel"],
            "required": src["required"],
            "download_date": (prior.get(src["fname"], {}).get("download_date", DOWNLOAD_DATE)
                              if reused else DOWNLOAD_DATE),
            "sha256": sha256_of(out) if ok else None,
            "bytes": out.stat().st_size if ok else None,
            "status": "ok" if ok else "failed",
            "cache_status": "reused_hash_verified" if reused else "downloaded",
            **({"manual_note": src["manual_note"]} if src.get("manual_note") else {}),
        })
    return records


def ensure_owid_external() -> dict:
    """Verify the bundled OWID archive and extract it when needed."""
    external = RAW.parent / "external"
    archive = external / "owid-datasets.tar.gz"
    target = external / "owid-extract"
    expected = target / "owid-datasets-master" / "datasets"
    if not archive.exists():
        raise FileNotFoundError(f"bundled OWID archive missing: {archive}")
    digest = sha256_of(archive)
    if expected.exists():
        print(f"  [skip] OWID external extract (bundled archive sha256={digest[:12]}...)")
        status = "bundled_archive_verified_existing_extract"
    else:
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as handle:
            members = handle.getmembers()
            root = target.resolve()
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(f"unsafe link in OWID archive: {member.name}")
                destination = (target / member.name).resolve()
                if destination != root and root not in destination.parents:
                    raise ValueError(f"unsafe path in OWID archive: {member.name}")
            handle.extractall(target)
        print(f"  [ok  ] OWID external archive extracted (sha256={digest[:12]}...)")
        status = "bundled_archive_extracted"
    return {
        "fname": "external/owid-datasets.tar.gz",
        "url": "https://github.com/owid/owid-datasets",
        "channel": "OWID datasets fixed archive (multi-version revision history; shipped with the repo for reproducibility)",
        "required": True,
        "download_date": DOWNLOAD_DATE,
        "sha256": digest,
        "bytes": archive.stat().st_size,
        "status": "ok",
        "cache_status": status,
    }


def download_worldbank(force: bool = False) -> list[dict]:
    """World Bank REST API: all countries, all years, one indicator."""
    records = []
    prior = _prior_sources()
    for fname, code, desc in WB_INDICATORS:
        out = RAW / fname
        url = WB_API.format(code=code)
        reused = out.exists() and not force and _cache_ok(out, prior.get(fname, {}))
        if reused:
            print(f"  [skip] {fname} (hash verified)")
            ok = True
        else:
            print(f"  [get ] {fname}  <- World Bank API {code}")
            ok = fetch(url, out)
            print(f"         {'OK' if ok else 'FAILED'}  {out.stat().st_size if ok else 0} bytes")
        records.append({
            "fname": fname,
            "url": url,
            "channel": f"World Bank API — {desc}",
            "required": True,
            "download_date": (prior.get(fname, {}).get("download_date", DOWNLOAD_DATE)
                              if reused else DOWNLOAD_DATE),
            "sha256": sha256_of(out) if ok else None,
            "bytes": out.stat().st_size if ok else None,
            "status": "ok" if ok else "failed",
            "cache_status": "reused_hash_verified" if reused else "downloaded",
        })
    return records


def download_un_sdg(force: bool = False) -> list[dict]:
    """UN SDG Global Database API: paginated pull of SDG 7.b.1 for all regions."""
    fname = "un_sdg_7b1.json"
    out = RAW / fname
    prior = _prior_sources()
    if out.exists() and not force and _cache_ok(out, prior.get(fname, {})):
        print(f"  [skip] {fname} (hash verified)")
        n_records = prior.get(fname, {}).get("records", 0)
        return [{
            "fname": fname,
            "url": "https://unstats.un.org/sdgapi/v1/sdg/Indicator/Data?indicator=7.b.1",
            "channel": "UN SDG Global Database API — SDG 7.b.1 (fed by IRENA: renewable electricity generating capacity per capita, W/capita)",
            "required": True,
            "download_date": prior.get(fname, {}).get("download_date", DOWNLOAD_DATE),
            "sha256": sha256_of(out),
            "bytes": out.stat().st_size,
            "status": "ok",
            "records": n_records,
        }]

    print("  [get ] UN SDG 7.b.1 (paginated pull...)")
    all_rows, page, total_pages = [], 1, 1
    while page <= total_pages:
        j = fetch_json(UN_SDG_API.format(ps=1000, p=page), timeout=180)
        if j is None:
            print(f"    page {page} pull failed")
            break
        total_pages = int(j.get("totalPages", 1))
        all_rows.extend(j.get("data", []))
        print(f"    page {page}/{total_pages}: {len(all_rows)} records so far")
        page += 1
    ok = len(all_rows) > 0
    if ok:
        part = out.with_name(out.name + ".part")
        with open(part, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, ensure_ascii=False)
        part.replace(out)
    print(f"         {'OK' if ok else 'FAILED'}  {len(all_rows)} records")
    return [{
        "fname": fname,
        "url": "https://unstats.un.org/sdgapi/v1/sdg/Indicator/Data?indicator=7.b.1",
        "channel": "UN SDG Global Database API — SDG 7.b.1 (fed by IRENA: renewable electricity generating capacity per capita, W/capita)",
        "required": True,
        "download_date": DOWNLOAD_DATE,
        "sha256": sha256_of(out) if ok else None,
        "bytes": out.stat().st_size if ok else None,
        "status": "ok" if ok else "failed",
        "records": len(all_rows),
    }]


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the A data acquisition layer: download, hash-verify and register every source."""
    ap = argparse.ArgumentParser(description="OffGrid-SDG7 data acquisition layer")
    ap.add_argument("--force", action="store_true", help="force re-download of existing files")
    args = ap.parse_args()

    print("=" * 78)
    print("OffGrid-SDG7 · 01_download — data acquisition starting", DOWNLOAD_DATE)
    print("=" * 78)

    records = []
    print("\n[1/3] Fixed-URL sources (IRENA mirrors / OWID / GeoJSON)")
    records += download_fixed_sources(args.force)
    records.append(ensure_owid_external())
    print("\n[2/3] World Bank API")
    records += download_worldbank(args.force)
    print("\n[3/3] UN SDG API (SDG 7.b.1)")
    records += download_un_sdg(args.force)

    sources_file = RAW / "_SOURCES.json"
    with open(sources_file, "w", encoding="utf-8") as f:
        json.dump({
            "project": "A · off-grid renewable energy statistics cleaning and SDG 7.b.1 accounting",
            "download_date": DOWNLOAD_DATE,
            "tool": "src/01_download.py",
            "note": "irena.org is unreachable in this environment (403); IRENA statistics are fetched via public GitHub "
                    "mirrors; the files themselves are IRENA official publications (see each entry's manual_note). "
                    "World Bank / UN SDG / OWID are official or official-data-hosting public endpoints.",
            "sources": records,
        }, f, ensure_ascii=False, indent=2)

    n_ok = sum(1 for r in records if r["status"] == "ok")
    n_req = sum(1 for r in records if r["required"])
    n_req_ok = sum(1 for r in records if r["required"] and r["status"] == "ok")
    print("\n" + "=" * 78)
    print(f"Done: {n_ok}/{len(records)} files succeeded; required sources ready {n_req_ok}/{n_req}")
    print(f"Provenance register: {sources_file}")
    print("=" * 78)
    return 0 if n_req_ok == n_req else 1


if __name__ == "__main__":
    sys.exit(main())
