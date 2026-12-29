
"""27_beneficiaries_frontier.py — Beneficiaries per MW: the access-conversion frontier.

Bridges SDG 7.1.1 (people served) and 7.b.1 (capacity): for each country and
year, how many people does one MW of off-grid capacity serve? Uses the
corrected (electricity-only) beneficiaries panel and the corrected capacity
panel. Decomposes the world ratio's drift into a technology-mix effect and a
within-technology effect, and flags the IRENA-2025 household-size caveat.

Outputs
  tables/beneficiaries_frontier_country_year.csv
  tables/beneficiaries_frontier_summary.json
  tables/beneficiaries_frontier_decomposition.csv
  figures/fig32_beneficiaries_frontier.png/.svg
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, TAB, load_authoritative_beneficiaries, load_authoritative_capacity

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# beneficiaries technology label -> capacity family
BEN_TECH_MAP = {
    "Number of people using solar lights (<11 W)": "lights",
    "Number of people using SHS (11-50 W)": "shs",
    "Number of people using SHS (>50 W)": "shs",
    "Number of connected to solar mini-grids (Tier 1)": "minigrid",
    "Number of connected to solar mini-grids (Tier 2+)": "minigrid",
    "Number of people connected to hydropower": "hydro",
    "Number of people using biogas electricity": "biogas",
}


def norm_tech(s: str) -> str:
    """Map a raw technology label to the beneficiary taxonomy."""
    for k, v in BEN_TECH_MAP.items():
        if s.strip() == k:
            return v
    for k, v in BEN_TECH_MAP.items():
        if k.replace("connected to", "connected") in s or k in s:
            return v
    if "mini-grid" in s.lower() or "minigrid" in s.lower():
        return "minigrid"
    if "SHS" in s:
        return "shs"
    if "light" in s.lower():
        return "lights"
    if "hydropower" in s.lower():
        return "hydro"
    if "biogas" in s.lower():
        return "biogas"
    return "other"


def load_panels():
    """Load the beneficiaries and capacity panels."""
    ben = load_authoritative_beneficiaries()
    cap = load_authoritative_capacity()
    ben["family"] = ben["technology"].map(norm_tech)
    return ben, cap


def main() -> None:
    """Run the beneficiaries-frontier stage."""
    ben, cap = load_panels()

    b_cy = (ben.groupby(["iso3", "country", "year"])["beneficiaries_thousand"]
            .sum().reset_index())
    c_cy = (cap.groupby(["iso3", "country", "year"])["capacity_mw"].sum().reset_index())
    df = b_cy.merge(c_cy, on=["iso3", "country", "year"], how="outer")
    df = df[(df["capacity_mw"] > 0.5) & df["beneficiaries_thousand"].notna()].copy()
    df["people_per_mw"] = df["beneficiaries_thousand"] * 1000.0 / df["capacity_mw"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["people_per_mw"])
    # physical ceiling: a pico light (~5 W) serving 2 people = 400k people/MW;
    # anything above cannot correspond to any real product
    PICO_CEILING = 400_000.0
    df["implausible_ratio"] = df["people_per_mw"] > PICO_CEILING
    df.to_csv(TAB / "beneficiaries_frontier_country_year.csv", index=False)
    n_implausible = int(df["implausible_ratio"].sum())

    # world ratio by year (aggregate, not mean of ratios)
    w = (df.groupby("year")[["beneficiaries_thousand", "capacity_mw"]].sum())
    w["people_per_mw"] = w["beneficiaries_thousand"] * 1000.0 / w["capacity_mw"]

    # decomposition: world ratio drift = mix effect + within-tech effect
    b_tech = (ben.groupby(["year", "family"])["beneficiaries_thousand"].sum()
              .unstack(fill_value=0.0))
    c_tech = (cap.groupby(["year", "family"])["capacity_mw"].sum().unstack(fill_value=0.0))
    fams = sorted(set(b_tech.columns) & set(c_tech.columns))
    rows = []
    for y0, y1 in [(2010, 2015), (2015, 2020), (2020, 2023)]:
        if y0 not in b_tech.index or y1 not in b_tech.index:
            continue
        r0 = (b_tech.loc[y0, fams] * 1000) / c_tech.loc[y0, fams].replace(0, np.nan)
        r1 = (b_tech.loc[y1, fams] * 1000) / c_tech.loc[y1, fams].replace(0, np.nan)
        s0 = c_tech.loc[y0, fams] / c_tech.loc[y0, fams].sum()
        s1 = c_tech.loc[y1, fams] / c_tech.loc[y1, fams].sum()
        # shift-share: within = sum(s0 * dr); mix = sum(ds * r0); interaction rest
        within = float(np.nansum(s0 * (r1 - r0)))
        mix = float(np.nansum((s1 - s0) * r0))
        total = float(w.loc[y1, "people_per_mw"] - w.loc[y0, "people_per_mw"])
        rows.append({"period": f"{y0}-{y1}", "total_change_ppm": round(total, 1),
                     "within_tech_effect": round(within, 1),
                     "mix_effect": round(mix, 1),
                     "interaction": round(total - within - mix, 1)})
    dec = pd.DataFrame(rows)
    dec.to_csv(TAB / "beneficiaries_frontier_decomposition.csv", index=False)

    # 2023 frontier (implausible-ratio cells are audit items, not the frontier)
    f23 = df[(df["year"] == 2023) & (~df["implausible_ratio"])] \
        .sort_values("people_per_mw", ascending=False)
    frontier = f23.head(15)[["country", "beneficiaries_thousand", "capacity_mw",
                             "people_per_mw"]].round(1)

    summary = {
        "module": "27_beneficiaries_frontier",
        "implausible_ratio_cells": {
            "count": n_implausible,
            "share_pct": round(n_implausible / len(df) * 100, 2),
            "note": ("people/MW above the pico physical ceiling (~400k/MW): "
                     "beneficiary counts that cannot correspond to any real "
                     "product - audit list, excluded from the frontier"),
        },
        "world_people_per_mw": {int(y): round(float(v), 0)
                                for y, v in w["people_per_mw"].items()
                                if y in (2000, 2010, 2015, 2020, 2023)},
        "frontier_2023_top5": frontier.head(5).to_dict("records"),
        "laggards_2023_bottom5": f23.tail(5)[["country", "people_per_mw"]] \
            .round(0).to_dict("records"),
        "decomposition": dec.to_dict("records"),
        "caveat": ("IRENA 2025 switched beneficiary estimation to a multi-year "
                   "average household size; the 2024-vintage ratios below use the "
                   "older within-vintage household assumptions, so cross-vintage "
                   "ratio changes conflate method and reality."),
    }
    with open(TAB / "beneficiaries_frontier_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # figure: world ratio evolution + 2023 frontier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200,
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    ax1.plot(w.index, w["people_per_mw"], "o-", ms=3, lw=1.6, color="#2D7FF9")
    ax1.set_xlabel("year")
    ax1.set_ylabel("people served per MW (world aggregate)")
    ax1.set_title("Access conversion: beneficiaries per MW, 2000-2023")
    ax1.spines[["top", "right"]].set_visible(False)

    t = f23.head(12).iloc[::-1]
    ax2.barh(t["country"], t["people_per_mw"], color="#10B981")
    ax2.set_xlabel("people per MW (2023)")
    ax2.set_title("Conversion frontier: top-12 countries")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig32_beneficiaries_frontier.png")
    fig.savefig(FIG / "fig32_beneficiaries_frontier.svg")
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
