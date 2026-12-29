"""Tests for scenario uncertainty, paired ranks, scope and DQI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import dqi as dqi_mod
import uncertainty as unc


def _pop_table():
    return pd.DataFrame({
        "iso3": ["DEU"], "entity": ["Germany"],
        "region": ["Europe & Central Asia"], "year": [2024],
        "population_fused": [84_000_000.0], "sigma_pop_abs": [200_000.0],
    })


def _cap_table():
    return pd.DataFrame({
        "iso3": ["DEU"] * 3, "entity": ["Germany"] * 3,
        "region": ["Europe & Central Asia"] * 3, "year": [2024] * 3,
        "technology": ["solar_pv", "wind", "geothermal"],
        "capacity_mw": [90_000.0, 70_000.0, 0.0],
    })


def _zero_assumptions(**overrides):
    values = {key: 0.0 for key in unc.UNCERTAINTY_SCENARIOS["central"]}
    values.update(overrides)
    return values


def _world_inputs():
    cap_rows = []
    pop_rows = []
    for year in range(unc.FIRST_YEAR, unc.LATEST_YEAR + 1):
        for tech, value in (("solar_pv", 600.0), ("wind", 300.0),
                            ("geothermal", 100.0)):
            cap_rows.append({
                "iso3": "AAA", "entity": "Country A",
                "region": "Europe & Central Asia", "year": year,
                "technology": tech, "capacity_mw": value,
            })
        pop_rows.append({
            "iso3": "AAA", "entity": "Country A",
            "region": "Europe & Central Asia", "year": year,
            "population_fused": 1_000_000.0, "sigma_pop_abs": 1_000.0,
        })
        pop_rows.append({
            "iso3": "", "entity": "World", "region": "(aggregate)",
            "year": year, "population_fused": 2_000_000.0,
            "sigma_pop_abs": 2_000.0,
        })
    # A partial reporter contributes reported capacity to the world numerator
    # but is not a complete three-technology reporter or fixed-panel member.
    cap_rows.append({
        "iso3": "BBB", "entity": "Country B",
        "region": "Europe & Central Asia", "year": unc.LATEST_YEAR,
        "technology": "solar_pv", "capacity_mw": 500.0,
    })
    pop_rows.append({
        "iso3": "BBB", "entity": "Country B",
        "region": "Europe & Central Asia", "year": unc.LATEST_YEAR,
        "population_fused": 500_000.0, "sigma_pop_abs": 500.0,
    })
    return pd.DataFrame(cap_rows), pd.DataFrame(pop_rows)


def test_mc_percapita_requires_all_three_technologies():
    cap = _cap_table()
    out = unc.mc_percapita_capacity(cap, _pop_table(), n_draws=500, seed=1)
    assert len(out) == 1
    row = out.iloc[0]
    # (90,000 + 70,000 + 0) MW * 1e6 / 84e6 = 1904.7619 W/person.
    assert row["w_per_capita"] == pytest.approx(1904.7619048, rel=1e-8)
    assert row["ci_low"] < row["w_per_capita"] < row["ci_high"]
    assert 0.5 < row["ci_rel_pct"] < 10.0

    incomplete = cap[cap["technology"] != "geothermal"]
    assert unc.mc_percapita_capacity(
        incomplete, _pop_table(), n_draws=100, seed=1
    ).empty


def test_mc_is_seed_reproducible():
    a = unc.mc_percapita_capacity(
        _cap_table(), _pop_table(), n_draws=500, seed=1
    )
    b = unc.mc_percapita_capacity(
        _cap_table(), _pop_table(), n_draws=500, seed=1
    )
    c = unc.mc_percapita_capacity(
        _cap_table(), _pop_table(), n_draws=500, seed=2
    )
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["ci_low"], c["ci_low"])
    assert a["w_per_capita"].equals(c["w_per_capita"])


def test_scenario_widths_are_ordered():
    widths = {}
    for scenario in ("low", "central", "high"):
        out = unc.mc_percapita_capacity(
            _cap_table(), _pop_table(), scenario=scenario,
            n_draws=1000, seed=4,
        )
        widths[scenario] = float(out.iloc[0]["ci_rel_pct"])
    assert widths["low"] < widths["central"] < widths["high"]


def test_common_shocks_are_preserved_across_countries():
    cap = pd.concat([
        _cap_table(),
        _cap_table().assign(iso3="FRA", entity="France",
                            capacity_mw=[45_000.0, 35_000.0, 0.0]),
    ], ignore_index=True)
    pop = pd.concat([
        _pop_table().assign(sigma_pop_abs=0.0),
        _pop_table().assign(iso3="FRA", entity="France",
                            population_fused=68_000_000.0,
                            sigma_pop_abs=0.0),
    ], ignore_index=True)
    assumptions = _zero_assumptions(
        capacity_reporting_region_common_rel_sigma=0.20,
        population_global_common_rel_sigma=0.10,
        classification_version_rel_sigma=0.10,
    )
    _, draws = unc.mc_percapita_capacity(
        cap, pop, scenario=assumptions, n_draws=1000, seed=7,
        return_draws=True,
    )
    point = np.array([160_000.0 * 1e6 / 84_000_000.0,
                      80_000.0 * 1e6 / 68_000_000.0])
    point = point[np.argsort(-point)]
    shared_multiplier = draws / point
    assert np.allclose(shared_multiplier[:, 0], shared_multiplier[:, 1])


def test_pairwise_rank_test_uses_paired_differences_not_ci_overlap():
    ranked = pd.DataFrame({
        "iso3": list("ABCDEF"),
        "w_per_capita": [100.0, 99.0, 50.0, 40.0, 30.0, 20.0],
        "rank": [1, 2, 3, 4, 5, 6],
    })
    noise = np.linspace(-1.0, 1.0, 1000)
    draws = np.column_stack([
        100.0 + noise,
        99.0 + noise,
        50.0 + np.linspace(-2.0, 2.0, 1000),
        np.full(1000, 40.0),
        np.full(1000, 30.0),
        np.full(1000, 20.0),
    ])
    # Marginal intervals overlap, but the paired A-B difference is always +1.
    a_low, a_high = np.percentile(draws[:, 0], [2.5, 97.5])
    b_low, b_high = np.percentile(draws[:, 1], [2.5, 97.5])
    assert max(a_low, b_low) < min(a_high, b_high)
    pairs = unc.pairwise_rank_comparisons(ranked, draws)
    assert len(pairs) == 15
    ab = pairs[(pairs["iso3_hi"] == "A") & (pairs["iso3_lo"] == "B")].iloc[0]
    assert bool(ab["significant_95"]) is True
    assert bool(ab["top5_significant_bonferroni"]) is True
    verdict = unc.top5_rank_conclusion(ranked, pairs)
    assert verdict["n_pairs"] == 10
    assert verdict["conclusion"] == (
        "at_least_one_top5_pairwise_difference_resolved_at_familywise_5pct"
    )


def test_top5_conclusion_does_not_claim_equality():
    ranked = pd.DataFrame({
        "iso3": list("ABCDE"), "w_per_capita": [100, 99, 98, 97, 96],
        "rank": [1, 2, 3, 4, 5],
    })
    pairs = pd.DataFrame({
        "rank_hi": [1, 1, 2], "rank_lo": [2, 3, 3],
        "iso3_hi": ["A", "A", "B"], "iso3_lo": ["B", "C", "C"],
        "point_diff_w_per_capita": [1.0, 2.0, 1.0],
        "significant_95": [False, False, False],
        "top5_ci_low": [-0.1, -0.2, -0.1],
        "top5_ci_high": [2.1, 2.2, 2.1],
        "top5_significant_bonferroni": [False, False, False],
    })
    verdict = unc.top5_rank_conclusion(ranked, pairs)
    assert verdict["conclusion"] == (
        "no_top5_pairwise_difference_resolved_at_familywise_5pct"
    )
    assert "not proof of equality" in verdict["interpretation"]


def test_fixed_country_set_requires_every_year_technology_and_population():
    cap_rows = []
    pop_rows = []
    for iso3 in ("AAA", "BBB", "CCC"):
        for year in range(unc.FIRST_YEAR, unc.LATEST_YEAR + 1):
            for tech in unc.CAPACITY_TECHS:
                if iso3 == "BBB" and year == 2010 and tech == "geothermal":
                    continue
                cap_rows.append({
                    "iso3": iso3, "entity": iso3, "region": "R",
                    "year": year, "technology": tech, "capacity_mw": 1.0,
                })
            if iso3 == "CCC" and year == 2010:
                continue
            pop_rows.append({
                "iso3": iso3, "entity": iso3, "region": "R",
                "year": year, "population_fused": 100.0,
                "sigma_pop_abs": 1.0,
            })
    fixed = unc.fixed_country_set(pd.DataFrame(cap_rows), pd.DataFrame(pop_rows))
    assert fixed == ["AAA"]


def test_world_series_keeps_numerator_denominator_and_coverage_explicit():
    cap, pop = _world_inputs()
    out = unc.mc_world_percapita_series(
        cap, pop, n_draws=500, seed=3
    )
    row = out[out["year"] == unc.LATEST_YEAR].iloc[0]
    assert row["capacity_reporting_countries"] == 2
    assert row["matched_reporting_countries"] == 2
    assert row["n_reporters_all_three_technologies"] == 1
    assert row["matched_reporting_country_capacity_mw"] == 1500.0
    assert row["reporting_country_population"] == 1_500_000.0
    assert row["global_population"] == 2_000_000.0
    assert row["population_coverage_pct"] == 75.0
    assert row["reporting_country_w_per_capita"] == pytest.approx(1000.0)
    assert row["reported_capacity_per_global_person"] == pytest.approx(750.0)
    assert row["fixed_country_set_size"] == 1
    assert row["fixed_country_set_capacity_mw"] == 1000.0
    assert row["fixed_country_set_population"] == 1_000_000.0
    assert row["fixed_country_set_w_per_capita"] == pytest.approx(1000.0)
    assert row["fixed_country_set_reported_capacity_per_global_person"] == (
        pytest.approx(500.0)
    )
    assert "global_renewable_capacity_per_capita" not in out.columns


def test_scenario_sensitivity_reports_predeclared_cases():
    cap, pop = _world_inputs()
    out = unc.uncertainty_sensitivity(cap, pop, n_draws=300, seed=5)
    assert list(out["scenario"]) == ["low", "central", "high"]
    assert out.iloc[0]["median_country_ci_rel_halfwidth_pct"] < (
        out.iloc[2]["median_country_ci_rel_halfwidth_pct"]
    )
    assert out.iloc[0]["reported_capacity_global_ci_rel_halfwidth_pct_2024"] < (
        out.iloc[2]["reported_capacity_global_ci_rel_halfwidth_pct_2024"]
    )
    assert set(out["top5_conclusion"]) <= {
        "no_top5_pairwise_difference_resolved_at_familywise_5pct",
        "at_least_one_top5_pairwise_difference_resolved_at_familywise_5pct",
        "insufficient_countries_for_top5_test",
    }


def test_monte_carlo_interval_coverage_against_synthetic_truth():
    """Check the interval engine under its own generating model.

    This is a synthetic coverage check, not empirical calibration of the
    real-world capacity-reporting assumptions.
    """
    scenario = _zero_assumptions(
        capacity_reporting_independent_rel_sigma=0.03,
        population_independent_rel_sigma_floor=0.01,
    )
    rng = np.random.default_rng(123)
    covered = 0
    replicates = 400
    true_w_per_capita = 1000.0
    for rep in range(replicates):
        cap_mult = np.exp(rng.normal(-0.5 * 0.03 ** 2, 0.03))
        pop_mult = np.exp(rng.normal(-0.5 * 0.01 ** 2, 0.01))
        true_cap_mw = 1000.0
        true_pop = 1_000_000.0
        cap = pd.DataFrame({
            "iso3": ["AAA"] * 3, "entity": ["Country A"] * 3,
            "region": ["R"] * 3, "year": [2024] * 3,
            "technology": list(unc.CAPACITY_TECHS),
            "capacity_mw": np.array([600.0, 300.0, 100.0])
                            * true_cap_mw / 1000.0 * cap_mult,
        })
        pop = pd.DataFrame({
            "iso3": ["AAA"], "entity": ["Country A"], "region": ["R"],
            "year": [2024], "population_fused": [true_pop * pop_mult],
            "sigma_pop_abs": [true_pop * 0.01],
        })
        out = unc.mc_percapita_capacity(
            cap, pop, scenario=scenario, n_draws=500, seed=1000 + rep,
        )
        covered += bool(out.iloc[0]["ci_low"] <= true_w_per_capita
                        <= out.iloc[0]["ci_high"])
    coverage = covered / replicates
    assert 0.88 <= coverage <= 0.99


def test_dqi_pca_does_not_validate_weights_when_loading_is_concentrated():
    rng = np.random.default_rng(8)
    n = 200
    comps = pd.DataFrame({
        "iso3": [f"C{i:03d}" for i in range(n)],
        "completeness": rng.uniform(0.4, 0.6, n),
        "cross_source": rng.uniform(0.2, 0.8, n),
        "anomaly": rng.uniform(0.4, 0.6, n),
        "volatility": rng.uniform(0.4, 0.6, n),
        "timeliness": rng.uniform(0.4, 0.6, n),
    })
    out = dqi_mod.pca_diagnostic(comps)
    assert out["pc1_max_abs_loading"] > 0.8
    assert out["verdict"] == "pc1_below_80pct_but_loading_concentrated"


def test_dqi_sigmoid_and_bounds():
    comps = pd.DataFrame({
        "iso3": ["A", "B"],
        "completeness": [1.0, 0.5], "cross_source": [1.0, 0.5],
        "anomaly": [1.0, 0.5], "volatility": [1.0, 0.5],
        "timeliness": [1.0, 0.5],
    })
    out = dqi_mod.dqi(comps)
    assert 0 <= out["dqi"].min() and out["dqi"].max() <= 100
    assert out.loc[0, "dqi"] > out.loc[1, "dqi"]
    assert out.loc[0, "dqi"] == pytest.approx(
        100 / (1 + np.exp(-2 * (1.0 - 0.5))))
