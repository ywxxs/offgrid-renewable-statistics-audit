#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
24_spi_covariate.py — the World Bank Statistical Performance Indicators (SPI) as a revision-magnitude covariate
====================================================================

Motivation
----
H1 of the revision meta-science chapter tried GDP only (p = 0.155, not significant): income is not the
theoretical independent variable for statistical capacity. The World Bank Statistical Performance Indicators (SPI) directly measure
a country's statistical-system capacity (data, methods, use; 2016+) and are a more apt covariate for
"who revises most". If SPI is significant while GDP is not, country differences in revision magnitude have statistical-capacity
evidence; if neither is significant, revision magnitude is driven mainly by reporting practice rather than statistical capacity.

Method
----
1. Download SPI.INDEX from the World Bank API (cached at data/raw/wb_spi.csv, SHA-256 recorded);
2. take 2020 (the same year as H1's GDP);
3. OLS: rel_abs_mean ~ SPI, against rel_abs_mean ~ log GDP (H1 replication) and
   rel_abs_mean ~ SPI + log GDP (joint);
4. report coefficients, p, n and direction.

Outputs
----
data/raw/wb_spi.csv
tables/revision_spi_tests.csv
tables/revision_spi_summary.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SPI_URL = ("https://api.worldbank.org/v2/country/all/indicator/SPI.INDEX"
           "?format=json&per_page=20000")
SPI_RAW = cm.RAW / "wb_spi.csv"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_spi(force: bool = False) -> pd.DataFrame:
    """Download (or reuse) the World Bank Statistical Performance Indicators."""
    if SPI_RAW.exists() and not force:
        return pd.read_csv(SPI_RAW)
    last_exc = None
    for attempt in range(3):
        try:
            r = requests.get(SPI_URL, timeout=180,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            payload = r.json()
            rows = payload[1] or []
            df = pd.DataFrame([{
                "iso3": row["country"]["id"],
                "country": row["country"]["value"],
                "year": int(row["date"]),
                "spi": row["value"],
            } for row in rows])
            df.to_csv(SPI_RAW, index=False)
            print(f"  downloaded SPI: {len(df)} rows, SHA-256 {sha256_of(SPI_RAW)[:16]}...")
            return df
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"SPI download failed: {last_exc}")


def main() -> int:
    """Run the SPI-covariate stage (revision magnitude versus statistical capacity)."""
    print("=" * 78)
    print("OffGrid-SDG7 · 24_spi_covariate — statistical performance (SPI) and revision magnitude")
    print("=" * 78)

    spi = download_spi()
    spi2020 = spi[(spi["year"] == 2020) & spi["spi"].notna()]
    print(f"  SPI 2020 available: {len(spi2020)} countries")

    summary_df = pd.read_csv(cm.TABLES / "revision_country.csv")
    wb = pd.read_parquet(cm.PROCESSED / "wb_gdp.parquet")
    d = (summary_df.dropna(subset=["rel_abs_mean"])
         .merge(spi2020[["iso3", "spi"]], on="iso3", how="left")
         .merge(wb[wb["year"] == 2020][["iso3", "gdp_pc_usd"]],
                on="iso3", how="left"))
    d["log_gdp"] = np.log(d["gdp_pc_usd"].clip(lower=100))
    d = d.dropna(subset=["spi"])
    print(f"  merged revision magnitude + SPI + GDP: {len(d)} countries")

    rows = []
    m1 = smf.ols("rel_abs_mean ~ spi", data=d).fit()
    rows.append({"model": "H1a: SPI → relative revision magnitude",
                 "coef": round(float(m1.params["spi"]), 6),
                 "p_value": float(m1.pvalues["spi"]),
                 "n": int(m1.nobs),
                 "verdict": "supported (stronger statistical capacity, fewer revisions)"
                 if m1.pvalues["spi"] < 0.05 and m1.params["spi"] < 0
                 else ("opposite direction" if m1.pvalues["spi"] < 0.05 else "not significant (p≥0.05)")})
    m2 = smf.ols("rel_abs_mean ~ log_gdp", data=d).fit()
    rows.append({"model": "H1b: log GDP → relative revision magnitude (H1 replication, same subsample)",
                 "coef": round(float(m2.params["log_gdp"]), 6),
                 "p_value": float(m2.pvalues["log_gdp"]),
                 "n": int(m2.nobs),
                 "verdict": "supported" if m2.pvalues["log_gdp"] < 0.05 else "not significant (p≥0.05)"})
    m3 = smf.ols("rel_abs_mean ~ spi + log_gdp", data=d).fit()
    rows.append({"model": "H1c: SPI + log GDP (joint)",
                 "coef": round(float(m3.params["spi"]), 6),
                 "p_value": float(m3.pvalues["spi"]),
                 "n": int(m3.nobs),
                 "verdict": "SPI conditionally significant" if m3.pvalues["spi"] < 0.05 else "SPI conditionally not significant"})
    out = pd.DataFrame(rows)
    out.to_csv(cm.TABLES / "revision_spi_tests.csv", index=False)
    for _, r in out.iterrows():
        print(f"  {r['model']}: coefficient {r['coef']:+.5f}, p={r['p_value']:.4g}, "
              f"n={r['n']} → {r['verdict']}")

    summary = {
        "module": "24_spi_covariate",
        "source": "World Bank API SPI.INDEX (2020), cached wb_spi.csv",
        "sha256": sha256_of(SPI_RAW),
        "download_date": dt.date.today().isoformat(),
        "n_countries": int(len(d)),
        "tests": out.to_dict("records"),
        "interpretation": (
            "SPI measures statistical capacity directly; GDP is only a proxy. "
            "If SPI explains revision magnitude while GDP does not, country "
            "revision differences carry a statistical-capacity signature; if "
            "neither does, revision practice is driven by reporting "
            "conventions rather than capacity."),
    }
    (cm.TABLES / "revision_spi_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    cm.write_sidecar(
        "revision_spi_summary.json",
        ["SPI.INDEX downloaded from the World Bank API (cached + SHA-256)",
         "merged with the country revision magnitudes of module 07 (2020 cross-section)",
         "OLS: SPI / log GDP / joint, three specifications"],
        "Statistical performance (SPI) and country revision magnitude",
        ["wb_spi.csv", "revision_country.csv", "wb_gdp.parquet"],
        ["revision_spi_tests.csv", "revision_spi_summary.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
