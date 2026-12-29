"""21_evidence_chain.py — table-driven evidence chain and scientific boundaries."""

from __future__ import annotations

import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

from common import DOCS, FIG, TAB, ensure_dirs, load_authoritative_capacity, log, save_figure


def _read_csv(name):
    """Read a result table."""
    return pd.read_csv(TAB / name)


def build_evidence() -> dict:
    """Build the claim-to-table evidence chain."""
    cap = load_authoritative_capacity()
    revision = _read_csv("revision_global_summary.csv").iloc[0]
    correlation = _read_csv("claimed_vs_survey_correlation.csv").iloc[0]
    flags = _read_csv("physical_impossible_flags.csv")
    association = _read_csv("association_partial_linear_result.csv").iloc[0]
    forecast = _read_csv("forecast_to_2030.csv")
    selection = json.loads((TAB / "forecast_model_selection.json").read_text(encoding="utf-8"))
    milp = _read_csv("island_microgrid_milp.csv")
    reliable = _read_csv("reliable_capacity_summary.csv")
    viirs = json.loads((TAB / "viirs_validation_summary.json").read_text(encoding="utf-8"))
    viirs_corr = viirs["correlations"]["offgrid_capacity"]
    low_battery = milp[milp["storage_capex_usd_kwh"] == 280.0]
    pv_share = float(low_battery["pv_share_of_generation"].median()) if len(low_battery) else float("nan")
    evening_4h = reliable[(reliable["load_scenario"] == "evening_peak") &
                          (reliable["storage_duration_h"] == 4.0)]
    reliable_credit = float(evening_4h["capacity_credit_pct"].median())
    latest_year = int(cap["year"].max())
    world_latest = float(cap[cap["year"] == latest_year]["capacity_mw"].sum())
    world_2030 = float(forecast["fc_2030"].sum())
    theta = float(association["adjusted_association_log_growth"])
    ci = json.loads(str(association["ci95"]))
    nodes = [
        ("Measurement", f"{len(cap):,} rows\n{cap['iso3'].nunique()} countries\n{latest_year}: {world_latest/1000:.2f} GW",
         "ELECCAP only\nrenewable leaves", "offgrid_renewable_capacity_panel.parquet", "#64748B"),
        ("Revision", f"{revision['share_revised']*100:.1f}% revised\n{revision['share_revised_10pct']*100:.1f}% >10%",
         "descriptive revision audit", "revision_global_summary.csv", "#3C5488"),
        ("Survey comparison", f"rho = {correlation['spearman_rho']:.2f}\nsurvey only",
         "cannot separate grid/off-grid", "claimed_vs_survey_correlation.csv", "#00A087"),
        ("Physical audit", f"{len(flags)} flags",
         "audit items, not proof of error", "physical_impossible_flags.csv", "#7E6148"),
        ("Association", f"theta = {theta:.3f}\nCI [{ci[0]:.3f}, {ci[1]:.3f}]",
         "baseline group; not causal", "association_partial_linear_result.csv", "#F39B7F"),
        ("Forecast", f"{world_latest/1000:.2f} -> {world_2030/1000:.2f} GW",
         f"TFT: {selection['tft_status']}", "forecast_to_2030.csv", "#DC0000"),
        ("Storage scenarios", f"$280/kWh MILP\nmedian PV share {pv_share*100:.1f}%",
         "conditional engineering case", "island_microgrid_milp.csv", "#4DBBD5"),
        ("Reliable capacity", f"{reliable['iso3'].nunique()} countries\n4 h median credit {reliable_credit:.1f}%",
         "NASA POWER + synthetic load", "reliable_capacity_summary.csv", "#7E6148"),
        ("VIIRS observation", f"{viirs['years'][0]}-{viirs['years'][-1]}\nrho = {viirs_corr['spearman_rho']:.3f}",
         "independent proxy; not truth", "viirs_validation_panel.csv", "#6A51A3"),
    ]
    answer = (
        "The corrected measurement panel is the sole authority. Retirement and uncertainty are "
        "reported as scenarios; forecasting uses rolling origins and simple baselines first. "
        "Hourly reliable-capacity credits use real modelled resource but synthetic load scenarios. "
        "VIIRS adds a verified real observational proxy with explicit confounding boundaries. "
        "Associations are not causal effects, and storage results are conditional on explicit "
        "physical and cost assumptions."
    )
    negatives = (
        f"TFT status: {selection['tft_status']}. The survey comparison cannot distinguish "
        "grid from off-grid and is not independent validation. The VIIRS module uses verified "
        "real rasters but remains a confounded observational proxy, not ground truth or causal "
        "evidence. Same-system capture lists do not identify a lower bound. No global-first or "
        "universal cost-superiority claim is made."
    )
    return {"nodes": nodes, "answer": answer, "negatives": negatives}


def make_figure(evidence: dict) -> None:
    """Render the evidence-chain figure."""
    nodes = evidence["nodes"]
    fig, ax = plt.subplots(figsize=(len(nodes) * 2.2 + 0.5, 4.8))
    ax.set_xlim(0, len(nodes) * 2.2 + 0.3)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    for i, (title, number, foot, source, color) in enumerate(nodes):
        x = 0.25 + i * 2.2
        box = FancyBboxPatch((x, 2.5), 1.9, 2.3, boxstyle="round,pad=0.08",
                             fc=color, ec="none", alpha=0.92)
        ax.add_patch(box)
        ax.text(x + 0.95, 4.40, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color="white")
        ax.text(x + 0.95, 3.65, number, ha="center", va="center", fontsize=8.6,
                color="white", fontweight="bold", linespacing=1.3)
        ax.text(x + 0.95, 3.08, textwrap.fill(foot, width=30), ha="center", va="top",
                fontsize=6.4, color="#334155", linespacing=1.2)
        ax.text(x + 0.95, 2.56, textwrap.fill(source, width=26), ha="center", va="bottom",
                fontsize=4.9, color="#334155")
        if i < len(nodes) - 1:
            ax.annotate("", xy=(x + 2.12, 3.65), xytext=(x + 1.92, 3.65),
                        arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.6))
    ans = FancyBboxPatch((0.25, 0.95), len(nodes) * 2.2 - 0.5, 0.95,
                         boxstyle="round,pad=0.08", fc="#0F172A", ec="none")
    ax.add_patch(ans)
    ax.text(0.5, 1.42, evidence["answer"], ha="left", va="center", fontsize=7.8,
            color="white", linespacing=1.5)
    neg = FancyBboxPatch((0.25, 0.15), len(nodes) * 2.2 - 0.5, 0.62,
                         boxstyle="round,pad=0.08", fc="#FEF2F2", ec="none")
    ax.add_patch(neg)
    ax.text(0.5, 0.46, evidence["negatives"], ha="left", va="center", fontsize=7.1,
            color="#991B1B", linespacing=1.45)
    fig.suptitle("Corrected measurement to conditional decisions: the C evidence chain",
                 fontsize=13, fontweight="bold", y=0.985)
    save_figure(fig, "fig_evidence_chain",
                "Figure 20 | Table-driven evidence chain from the authoritative measurement "
                "panel through forecasts, storage and reliable-capacity scenarios to a "
                "separate VIIRS observational check. Every number is read from a result "
                "table; scientific boundaries are stated explicitly.")


def write_doc(evidence: dict) -> None:
    """Write EVIDENCE_CHAIN.md."""
    blocks = []
    for title, number, foot, source, _ in evidence["nodes"]:
        source_path = (f"data/processed/{source}" if source.endswith(".parquet")
                       else f"tables/{source}")
        blocks.append(f"### {title}\n\n* **Number**: {number.replace(chr(10), ' / ')}\n"
                      f"* **Boundary**: {foot}\n* **Source table**: `{source_path}`\n")
    body = f"""# Corrected evidence chain and scientific boundaries

## One-line answer

{evidence['answer']}

## Evidence nodes

{chr(10).join(blocks)}

## Negative results and non-claims

{evidence['negatives']}

Generated by `src/21_evidence_chain.py`; all numbers are read from `tables/`.
"""
    (DOCS / "EVIDENCE_CHAIN.md").write_text(body, encoding="utf-8")


def main() -> int:
    """Run the evidence-chain stage."""
    ensure_dirs()
    evidence = build_evidence()
    make_figure(evidence)
    write_doc(evidence)
    log("evidence-chain figure and document written from result tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
