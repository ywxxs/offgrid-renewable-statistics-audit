"""01_download.py — data acquisition layer.

Downloads every public data source that is programmatically reachable and
records provenance in ``data/raw/_SOURCES.json``.  The IRENA publication
extracts are downloaded directly from IRENA's media CDN (see _SOURCES.json):
the main website is bot-protected, but the ``-/media/`` endpoints themselves
serve the files.

Sources
-------
* IRENA Off-grid Renewable Energy Statistics 2024 — data extract (.xlsx)
* IRENA Renewable Power Generation Costs 2023/2022 — reports (.pdf, tables)
* IRENA Off-grid Renewable Energy Statistics 2021..2024 — reports (.pdf)
* Our World in Data — UN World Population Prospects (population.csv)
* Natural Earth — 110 m country polygons (choropleth maps)
* World Bank API — GDP per capita, Gini, access to electricity
"""

from __future__ import annotations

import json
import time
import urllib.request
import urllib.error
from typing import Dict

from common import DATA_RAW, ensure_dirs, log

WB_INDICATORS: Dict[str, str] = {
    "gdp_per_capita": "NY.GDP.PCAP.CD",
    "gini": "SI.POV.GINI",
    "access_electricity": "EG.ELC.ACCS.ZS",
    "access_clean_fuels": "EG.CFT.ACCS.ZS",
}


def download(url: str, dest, retries: int = 3, timeout: int = 600) -> bool:
    """Robust download with retries; returns True on success."""
    req = urllib.request.Request(url, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36")})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
            if total > 20_000:
                log(f"downloaded {dest.name} ({total} bytes)")
                return True
            log(f"too small, retry {attempt}: {dest.name} ({total} bytes)")
        except (urllib.error.URLError, TimeoutError) as exc:
            log(f"attempt {attempt} failed for {dest.name}: {exc}")
            time.sleep(2 * attempt)
    return False


def fetch_worldbank(indicator_code: str, out_name: str) -> bool:
    """Fetch a World Bank indicator for all countries, all years (JSON API)."""
    url = (f"https://api.worldbank.org/v2/country/all/indicator/{indicator_code}"
           f"?format=json&per_page=20000")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        data = json.loads(raw)
        if not isinstance(data, list) or len(data) < 2 or data[1] is None:
            log(f"WB {indicator_code}: no data")
            return False
        rows = []
        for rec in data[1]:
            rows.append({
                "iso3": rec.get("countryiso3code"),
                "country": rec.get("country", {}).get("value"),
                "year": int(rec.get("date", 0)) if rec.get("date") else None,
                "value": rec.get("value"),
            })
        out = DATA_RAW / out_name
        out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        log(f"WB {indicator_code}: {len(rows)} records -> {out_name}")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"WB {indicator_code} FAILED: {exc}")
        return False


def main() -> int:
    """Run the C download stage (VIIRS composites, World Bank and NASA POWER caches)."""
    ensure_dirs()
    ledger_path = DATA_RAW / "_SOURCES.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}

    # --- static files -------------------------------------------------------
    static = [
        ("https://ourworldindata.org/grapher/population.csv?tab=chart",
         "owid_population.csv"),
        ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
         "geojson/ne_110m_admin_0_countries.geojson",
         "ne_110m_admin_0_countries.geojson"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2024/Dec/"
         "IRENA_OFGStats_Extract_2024.xlsx", "irena_offgrid_extract_2024.xlsx"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2024/Dec/"
         "Off-grid_Renewable_Energy_Statistics_2024.pdf",
         "irena_offgrid_statistics_2024.pdf"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2023/Dec/"
         "Off-grid_Renewable_Energy_Statistics_2023.pdf",
         "irena_offgrid_statistics_2023.pdf"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2022/Dec/"
         "IRENA_Off-grid_Renewable_Energy_Statistics_2022.pdf",
         "irena_offgrid_statistics_2022.pdf"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2021/Dec/"
         "Off-grid_Renewable_Energy_Statistics_2021.pdf",
         "irena_offgrid_statistics_2021.pdf"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2024/Sep/"
         "IRENA_Renewable_power_generation_costs_in_2023.xlsx",
         "irena_renewable_power_generation_costs_2023.pdf"),
        ("https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2023/Aug/"
         "IRENA_Renewable_power_generation_costs_in_2022.xlsx",
         "irena_renewable_power_generation_costs_2022.pdf"),
    ]
    for url, name in static:
        dest = DATA_RAW / name
        if dest.exists() and dest.stat().st_size > 20_000:
            log(f"already present: {name}")
        elif download(url, dest):
            ledger[name] = {"url": url, "bytes": dest.stat().st_size}
            ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    # --- World Bank API ----------------------------------------------------
    for key, code in WB_INDICATORS.items():
        out_name = f"wb_{key}.json"
        if not (DATA_RAW / out_name).exists():
            if fetch_worldbank(code, out_name):
                ledger[out_name] = {
                    "url": f"https://api.worldbank.org/v2/country/all/indicator/{code}",
                    "indicator": code,
                }
                ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
        else:
            log(f"already present: {out_name}")
        time.sleep(0.5)
    log("download layer complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
