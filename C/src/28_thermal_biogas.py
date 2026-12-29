
"""28_thermal_biogas.py — The flows the portfolio never touched: thermal & biogas.

IRENA's off-grid extract carries four flows the electricity-only analysis
ignored: THECAP (solar thermal capacity, MW), THEACC (people served by solar
cookers), BIOACC (people using biogas / ethanol for cooking), BIOPROD (biogas
production, 1,000 m3). Cooking beneficiaries are 44% of the off-grid
beneficiary total (122.4M of 283.3M in 2023) yet had zero coverage in the
portfolio. This module quantifies them and connects to SDG 7.1.2 (clean
cooking).

Outputs
  tables/thermal_biogas_world_year.csv
  tables/thermal_biogas_country_2023.csv
  tables/thermal_biogas_summary.json
  figures/fig33_cooking_beneficiaries.png/.svg
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import FIG, TAB, load_authoritative_beneficiaries

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "irena_offgrid_extract_2024.xlsx"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def main() -> None:
    """Run the thermal and biogas scope stage."""
    raw = pd.read_excel(RAW, sheet_name="data")
    raw = raw.rename(columns={"Country": "country", "ISO Code": "iso3",
                              "Region": "region", "Technology": "technology",
                              "DataType": "dtype", "Value": "value", "Year": "year"})

    # world by flow type x year
    flows = {
        "THECAP": "solar_cookers_capacity_mw",
        "THEACC": "solar_cookers_beneficiaries_thousand",
        "BIOACC": "cooking_beneficiaries_thousand",  # biogas + ethanol cooking
        "BIOPROD": "biogas_production_1000m3",
    }
    world = {}
    for dt, col in flows.items():
        sub = raw[(raw["dtype"] == dt) & (raw["Unit"].notna())]
        unit = sub["Unit"].iloc[0] if len(sub) else ""
        world[col] = sub.groupby("year")["value"].sum()
    wy = pd.DataFrame(world).reset_index()
    wy.to_csv(TAB / "thermal_biogas_world_year.csv", index=False)

    # country-level 2023
    c23 = raw[raw["year"] == 2023]
    cook = (c23[c23["dtype"].isin(["THEACC", "BIOACC"])]
            .groupby(["iso3", "country", "dtype"])["value"].sum()
            .unstack(fill_value=0.0).reset_index())
    cook.columns = ["iso3", "country", "solar_cookers_thousand", "biogas_ethanol_thousand"]
    cook["total_cooking_thousand"] = (cook["solar_cookers_thousand"]
                                      + cook["biogas_ethanol_thousand"])
    cook = cook.sort_values("total_cooking_thousand", ascending=False)
    cook.to_csv(TAB / "thermal_biogas_country_2023.csv", index=False)

    # electricity beneficiaries for the coupling statement (2023)
    elec_panel = load_authoritative_beneficiaries()
    elec23 = float(elec_panel[elec_panel["year"] == 2023]
                   ["beneficiaries_thousand"].sum()) / 1000.0
    cook23 = float(cook["total_cooking_thousand"].sum()) / 1000.0
    biogas_prod_2023 = float(world["biogas_production_1000m3"].get(2023, float("nan")))
    solar_cook_cap_2023 = float(world["solar_cookers_capacity_mw"].get(2023, float("nan")))

    top = cook.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=200)
    ax.barh(top["country"], top["biogas_ethanol_thousand"] / 1000.0,
            color="#E8A33D", label="biogas / ethanol cooking")
    ax.barh(top["country"], top["solar_cookers_thousand"] / 1000.0,
            left=top["biogas_ethanol_thousand"] / 1000.0,
            color="#10B981", label="solar cookers")
    ax.set_xlabel("million people using off-grid clean cooking (2023)")
    ax.set_title("The forgotten half: off-grid cooking beneficiaries, top-12 countries")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig33_cooking_beneficiaries.png")
    fig.savefig(FIG / "fig33_cooking_beneficiaries.svg")
    plt.close(fig)

    summary = {
        "module": "28_thermal_biogas",
        "world_2023": {
            "cooking_beneficiaries_million": round(cook23, 1),
            "electricity_beneficiaries_million": round(elec23, 1),
            "cooking_share_of_offgrid_beneficiaries_pct": round(
                cook23 / (cook23 + elec23) * 100, 1),
            "solar_cookers_capacity_mw": round(solar_cook_cap_2023, 1),
            "biogas_production_1000m3": round(biogas_prod_2023, 1),
        },
        "top12_cooking_2023": [
            {"country": r["country"],
             "total_million": round(r["total_cooking_thousand"] / 1000, 2)}
            for _, r in cook.head(12).iterrows()
        ],
        "sdg712_link": ("cooking beneficiaries are a large share of the off-grid "
                        "total; SDG 7.1.2 (clean cooking) coverage in the portfolio "
                        "was zero before this module"),
    }
    with open(TAB / "thermal_biogas_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
