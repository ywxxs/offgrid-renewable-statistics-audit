"""LLM-assisted narrative layer with a deterministic, scope-safe fallback.

The model may quote only statistics collected from ``tables/``.  The fallback
uses the same statistics and explicitly distinguishes global renewable
generation from reporting-country solar, wind and geothermal capacity.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DOCS_DIR, FIGURES_DIR, LATEST_YEAR, TABLES_DIR  # noqa: E402

PROMPT_HEADLINE = (
    "You are writing a caption for a scientific data figure. Using ONLY the "
    "numbers and scope labels provided, output one Chinese sentence (50-80 "
    "characters) that states the headline finding and its uncertainty. Do "
    "not call reporting-country capacity global capacity, do not claim that "
    "countries are equal because intervals include zero, and do not add "
    "facts, units or country names that are not given.\n\nSTATS:\n{stats}\n\n"
    "Chinese headline:"
)
PROMPT_ABSTRACT = (
    "Using ONLY the numbers and scope labels provided, write ONE English "
    "sentence (max 40 words) for a data-quality report. State the global "
    "renewable-generation headline, distinguish reporting-country capacity "
    "from global capacity, and give the most important uncertainty caveat. "
    "Do not claim that unresolved ranks are equal.\n\nSTATS:\n{stats}\n\n"
    "English sentence:"
)


def pd_read(path: Path):
    """Read a CSV or parquet path into a DataFrame."""
    import pandas as pd

    return pd.read_csv(path)


def collect_stats() -> dict:
    """Pull only scope-labelled, computed statistics from result tables."""
    summary = json.loads((TABLES_DIR / "global_summary.json")
                         .read_text(encoding="utf-8"))
    assumptions = json.loads((TABLES_DIR / "uncertainty_assumptions.json")
                             .read_text(encoding="utf-8"))
    verdict = json.loads((TABLES_DIR / "top5_rank_conclusion.json")
                         .read_text(encoding="utf-8"))
    sensitivity = pd_read(TABLES_DIR / "uncertainty_sensitivity.csv")
    world = pd_read(TABLES_DIR / "percapita_world_ci_series.csv")
    pc = pd_read(TABLES_DIR / "percapita_capacity_with_ci.csv")
    rec = pd_read(TABLES_DIR / "reconciliation_generation_overview.csv")
    eu = rec[rec["left_series"] == "Europe (Ember)"] if len(rec) else rec
    central = sensitivity[sensitivity["scenario"] == assumptions["default_scenario"]]
    last = world.iloc[-1]
    return {
        "year": LATEST_YEAR,
        "renewable_share_pct": round(summary["renewable_share_2024_pct"], 1),
        "renewable_share_2000_pct": round(summary["renewable_share_2000_pct"], 1),
        "capacity_scope": summary["capacity_scope"],
        "reporting_country_solar_pv_capacity_gw": round(
            summary["reporting_country_capacity_2024_gw_by_tech"]["solar_pv"]),
        "reporting_country_wind_capacity_gw": round(
            summary["reporting_country_capacity_2024_gw_by_tech"]["wind"]),
        "reporting_country_geothermal_capacity_gw": round(
            summary["reporting_country_capacity_2024_gw_by_tech"]["geothermal"], 1),
        "uncertainty_status": assumptions["status"],
        "default_scenario": assumptions["default_scenario"],
        "median_country_ci_rel_halfwidth_pct": (
            round(float(central.iloc[0]["median_country_ci_rel_halfwidth_pct"]), 2)
            if len(central) else None
        ),
        "top5_conclusion": verdict["conclusion"],
        "top5_n_pairs": verdict["n_pairs"],
        "top5_n_familywise_significant": verdict[
            "n_significant_bonferroni_top5"
        ],
        "population_coverage_pct": round(
            float(last["population_coverage_pct"]), 1),
        "fixed_country_set_size": int(last["fixed_country_set_size"]),
        "rank1": pc.nsmallest(1, "rank").iloc[0]["iso3"] if len(pc) else "n/a",
        "europe_ember_vs_ei_pct": round(eu["mean_rel_diff_pct"].iloc[0], 1)
        if len(eu) else None,
    }


def _call_llm(prompt: str) -> str | None:
    """Call an OpenAI-compatible chat endpoint, or return None."""
    base, key = os.environ.get("IRENA_B_LLM_BASE_URL"), os.environ.get("IRENA_B_LLM_KEY")
    model = os.environ.get("IRENA_B_LLM_MODEL", "gpt-4o-mini")
    if not base or not key:
        return None
    try:
        import requests

        r = requests.post(
            f"{base.rstrip('/')}/chat/completions",
            json={"model": model,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.2},
            headers={"Authorization": f"Bearer {key}"}, timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as err:  # noqa: BLE001 - any API failure must fall back
        print(f"[llm] API call failed ({type(err).__name__}); using fallback")
        return None


def _top5_text(stats: dict) -> str:
    """Render the Top-5 rank-separation conclusion as text."""
    if stats["top5_conclusion"] == (
        "no_top5_pairwise_difference_resolved_at_familywise_5pct"
    ):
        return "No Top-5 pairwise difference is resolvable yet (not equality between countries)"
    return "At least one Top-5 pair is distinguishable at the 5% familywise error rate"


def fallback_headline(stats: dict) -> str:
    """Deterministic headline when no LLM is configured."""
    return (
        f"In {stats['year']} renewables supplied {stats['renewable_share_pct']}% of world electricity; "
        f"reporting-country solar PV reached {stats['reporting_country_solar_pv_capacity_gw']} GW and "
        f"wind {stats['reporting_country_wind_capacity_gw']} GW, "
        f"{_top5_text(stats)}."
    )


def fallback_abstract(stats: dict) -> str:
    """Deterministic abstract when no LLM is configured."""
    return (
        f"In {stats['year']} renewables supplied {stats['renewable_share_pct']}% "
        f"of world electricity; capacity-population matched reporters represent "
        f"{stats['population_coverage_pct']}% of world population, and "
        f"unresolved Top-5 ranks do not establish equality."
    )


def main() -> None:
    """Run the summary generation (LLM if configured, deterministic fallback otherwise)."""
    stats = collect_stats()
    headline, abstract = None, None
    if os.environ.get("IRENA_B_LLM_BASE_URL"):
        headline = _call_llm(PROMPT_HEADLINE.format(stats=json.dumps(stats,
                                                                     ensure_ascii=False)))
        abstract = _call_llm(PROMPT_ABSTRACT.format(stats=json.dumps(stats)))
    if headline is None:
        headline = fallback_headline(stats)
    if abstract is None:
        abstract = fallback_abstract(stats)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    body = [
        "# AI-Assisted Summary (B-layer, light AI for science)",
        "",
        f"> {headline}",
        "",
        f"> {abstract}",
        "",
        "Generated by `src/llm_summary.py` in "
        f"{'API' if os.environ.get('IRENA_B_LLM_BASE_URL') else 'deterministic fallback'} "
        "mode. The prompt embeds only computed, scope-labelled statistics from "
        "`tables/`; the fallback is reproducible without an API key.",
        "",
        "## Statistics the summary is allowed to quote",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| renewable share of world electricity, {stats['year']} | {stats['renewable_share_pct']}% |",
        f"| renewable share, 2000 | {stats['renewable_share_2000_pct']}% |",
        f"| reporting-country solar PV capacity, {stats['year']} | {stats['reporting_country_solar_pv_capacity_gw']} GW |",
        f"| reporting-country wind capacity, {stats['year']} | {stats['reporting_country_wind_capacity_gw']} GW |",
        f"| reporting-country geothermal capacity, {stats['year']} | {stats['reporting_country_geothermal_capacity_gw']} GW |",
        f"| capacity geographic scope | {stats['capacity_scope']['geographic_scope']} |",
        f"| capacity technologies | {', '.join(stats['capacity_scope']['technologies'])} |",
        f"| complete global renewable capacity reported? | {stats['capacity_scope']['complete_global_renewable_capacity']} |",
        f"| uncertainty status | {stats['uncertainty_status']} |",
        f"| default uncertainty scenario | {stats['default_scenario']} |",
        f"| median country CI relative half-width | {stats['median_country_ci_rel_halfwidth_pct']}% |",
        f"| Top-5 paired conclusion | {stats['top5_conclusion']} |",
        f"| Top-5 familywise-significant pairs | {stats['top5_n_familywise_significant']} / {stats['top5_n_pairs']} |",
        f"| reporting-country population coverage | {stats['population_coverage_pct']}% |",
        f"| strict fixed-country panel | {stats['fixed_country_set_size']} countries |",
        f"| per-capita point-estimate rank 1 | {stats['rank1']} |",
        f"| Europe Ember-vs-EI mean difference | {stats['europe_ember_vs_ei_pct']}% (scope/vintage candidate) |",
        "",
    ]
    (DOCS_DIR / "AI_SUMMARY.md").write_text("\n".join(body), encoding="utf-8")

    captions = json.loads((FIGURES_DIR / "_captions.json")
                          .read_text(encoding="utf-8"))
    captions["headline"] = headline
    captions["abstract"] = abstract
    (FIGURES_DIR / "_captions.json").write_text(
        json.dumps(captions, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("[llm] headline:", headline)
    print("[llm] docs/AI_SUMMARY.md, figures/_captions.json updated")


if __name__ == "__main__":
    main()
