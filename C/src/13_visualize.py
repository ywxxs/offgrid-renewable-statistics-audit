"""13_visualize.py — figures generated from authoritative result tables."""

from __future__ import annotations

import json

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    DATA_RAW,
    FIG,
    PALETTE,
    TAB,
    ensure_dirs,
    load_authoritative_beneficiaries,
    load_authoritative_capacity,
    load_country_year_master,
    log,
    save_figure,
    setup_style,
)

mpl.use("Agg")


def load_all():
    """Load every table the C figures need."""
    return {
        "cap": load_authoritative_capacity(),
        "ben": load_authoritative_beneficiaries(),
        "dqi": pd.read_csv(TAB / "dqi_scores.csv"),
        "sdg": pd.read_csv(TAB / "renewable_capacity_per_capita.csv"),
        "model": pd.read_csv(TAB / "model_accuracy_summary.csv"),
        "selection": json.loads((TAB / "forecast_model_selection.json").read_text(encoding="utf-8")),
        "fc": pd.read_csv(TAB / "forecast_to_2030.csv"),
        "an": pd.read_csv(TAB / "anomaly_detector_evaluation.csv"),
        "imp": pd.read_csv(TAB / "imputation_holdout_evaluation.csv"),
        "rev": pd.read_csv(TAB / "revision_sigma_by_country.csv"),
        "tests": pd.read_csv(TAB / "revision_meta_science_tests.csv"),
        "storage": pd.read_csv(TAB / "storage_lcoe_comparison.csv"),
        "demand": pd.read_csv(TAB / "storage_demand_by_tech_region.csv"),
        "bev_grid": pd.read_csv(TAB / "conditional_storage_summary.csv"),
        "path": pd.read_csv(TAB / "storage_pathway_map.csv"),
        "gap": pd.read_csv(TAB / "claimed_offgrid_growth_vs_survey_access_change.csv"),
        "gap_corr": pd.read_csv(TAB / "claimed_vs_survey_correlation.csv").iloc[0],
        "eff": pd.read_csv(TAB / "irradiance_adjusted_energy_index.csv"),
        "flags": pd.read_csv(TAB / "physical_impossible_flags.csv"),
        "association": pd.read_csv(TAB / "association_two_period_result.csv").iloc[0],
        "sprint": pd.read_csv(TAB / "sdg7_sprint_scenarios.csv"),
        "gpath": pd.read_csv(TAB / "sdg7_sprint_global_pathway.csv"),
    }


def fig_capacity_evolution(D):
    """Figure: capacity evolution (stock, additions, shares)."""
    cap = D["cap"]
    yearly = cap.groupby(["year", "tech_group"])["capacity_mw"].sum() / 1000
    piv = yearly.unstack("tech_group").fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    piv.plot.area(ax=ax, color=PALETTE[:len(piv.columns)], linewidth=0.6)
    ax.set_xlabel("Year")
    ax.set_ylabel("Off-grid renewable electricity capacity (GW)")
    ax.set_title("Authoritative off-grid renewable electricity stock, 2000-2023")
    ax.legend(title="Technology group", fontsize=7, loc="upper left")
    save_figure(fig, "fig01_capacity_evolution",
                "Figure 1 | Authoritative electricity-only, renewable, leaf-node off-grid capacity. "
                "Parent/child overlaps and cooking capacity are excluded.")


def fig_model_comparison(D):
    """Figure: forecast model comparison (MAPE and RMSE bars)."""
    m = D["model"].sort_values("median_MAPE_pct")
    selected = set(D["selection"]["headline_models"])
    colors = [PALETTE[0] if name in selected else PALETTE[7] for name in m["model"]]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(m))
    ax.bar(x, m["median_MAPE_pct"], color=colors, label="median MAPE")
    ax.bar(x, m["mean_MAPE_pct"], color=PALETTE[1], alpha=0.35, label="mean MAPE")
    ax.set_xticks(x)
    ax.set_xticklabels(m["model"], rotation=15)
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Rolling-origin backtest: simple baselines first")
    ax.legend(fontsize=8)
    save_figure(fig, "fig02_model_accuracy",
                "Figure 2 | Rolling-origin accuracy across multiple origins and horizons. "
                "Blue models are in the production ensemble; grey TFT rows are diagnostic "
                "and excluded unless they beat the best simple baseline by 5%.")


def fig_forecast_ci(D):
    """Figure: forecast paths with conformal intervals."""
    fc = D["fc"]
    top = fc.nlargest(12, "fc_2030")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(top))
    lo = np.maximum(top["fc_2030"] - top["ci_low_2030"], 0)
    hi = np.maximum(top["ci_high_2030"] - top["fc_2030"], 0)
    ax.errorbar(x, top["fc_2030"], yerr=np.vstack([lo, hi]), fmt="o", capsize=3,
                color=PALETTE[0], ms=5, label="2030 forecast with 90% backtest radius")
    ax.scatter(x, top["capacity_2023_mw"], marker="s", s=30, color=PALETTE[6],
               zorder=3, label="2023 actual")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(top["iso3"], rotation=45)
    ax.set_ylabel("Off-grid renewable electricity capacity (MW, log scale)")
    ax.set_title("Selected-model forecast to 2030")
    ax.legend(fontsize=8, loc="upper left")
    save_figure(fig, "fig03_forecast_2030",
                "Figure 3 | Forecasts use the authoritative panel and the rolling-origin "
                "selected model set. Bands are leakage-safe split-conformal intervals "
                "calibrated on earlier origins by horizon and size regime; coverage is "
                "reported separately and is not guaranteed under distribution shift.")


def fig_anomaly(D):
    """Figure: anomaly scores versus injected faults."""
    an = D["an"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (track, sub) in zip(axes, an.groupby("track")):
        sub = sub.sort_values("roc_auc", ascending=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["roc_auc"], color=PALETTE[2])
        ax.set_yticks(y)
        ax.set_yticklabels(sub["detector"], fontsize=8)
        ax.axvline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xlim(0, 1)
        ax.set_title(track.replace("_", " "), fontsize=9)
        ax.set_xlabel("Forward ROC-AUC")
    fig.suptitle("Anomaly diagnostics: fit <=2018, test 2019-2023", fontsize=10)
    fig.tight_layout()
    save_figure(fig, "fig04_anomaly_detectors",
                "Figure 4 | Forward anomaly evaluation. Features are past-only; scalers, "
                "imputers and detectors are fit on <=2018 and scored on 2019-2023.")


def fig_revision(D):
    """Figure: top-15 revision sigma by country."""
    rev = D["rev"].nlargest(15, "sigma")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(np.arange(len(rev)), rev["sigma"], color=PALETTE[3])
    ax.set_yticks(np.arange(len(rev)))
    ax.set_yticklabels(rev["iso3"])
    ax.invert_yaxis()
    ax.set_xlabel("Revision sigma (log revision-rate SD, 2021-2024 vintages)")
    ax.set_title("Countries with the most revision volatility")
    save_figure(fig, "fig05_revision_sigma",
                "Figure 5 | Per-country revision volatility across adjacent IRENA vintages. "
                "This is a descriptive audit metric, not a calibrated error probability.")


def fig_revision_gdp(D):
    """Figure: revision sigma versus GDP."""
    rev = D["rev"]
    tests = D["tests"]
    master = load_country_year_master()
    gdp = master[master["year"] == 2020].set_index("iso3")["gdp_per_capita"]
    df = rev.merge(gdp.rename("gdp_per_capita"), left_on="iso3", right_index=True, how="left")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(np.log10(df["gdp_per_capita"].clip(lower=1)), df["sigma"],
               s=14, alpha=0.6, color=PALETTE[0])
    coef = tests.loc[tests["test"] == "revision_sigma_vs_gdp_ols"]
    if len(coef):
        b, p = float(coef["coef_log_gdp"].iloc[0]), float(coef["p_log_gdp"].iloc[0])
        ax.text(0.05, 0.93, f"OLS slope = {b:.3f} (p = {p:.3f})",
                transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("log10 GDP per capita (2020 baseline, USD)")
    ax.set_ylabel("Revision sigma")
    ax.set_title("Revision volatility vs baseline income")
    save_figure(fig, "fig06_revision_vs_gdp",
                "Figure 6 | Descriptive association between revision volatility and 2020 "
                "baseline GDP per capita. No causal interpretation is made.")


def fig_dqi_map(D):
    """Figure: DQI map."""
    import map_china
    dqi = D["dqi"]
    world = gpd.read_file(DATA_RAW / "ne_110m_admin_0_countries.geojson")
    world = map_china.replace_china(world, iso_col="ISO_A3")
    merged = world.merge(dqi, left_on="ISO_A3", right_on="iso3", how="left")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    merged.plot(column="dqi", ax=ax, legend=True, cmap="RdYlGn",
                missing_kwds={"color": "#f2f2f2"},
                legend_kwds={"label": "Descriptive DQI (0-100)", "shrink": 0.6})
    map_china.ten_dash(ax)
    ax.set_axis_off()
    ax.set_title("Descriptive data-quality audit score (not a probability)")
    save_figure(fig, "fig07_dqi_map",
                "Figure 7 | Descriptive DQI for audit prioritisation. It is not a calibrated "
                "probability of reliability and is not used as a causal weight.")


def fig_sdg7_ci(D):
    """Figure: SDG 7.b.1 per-capita capacity with intervals."""
    sdg = D["sdg"]
    metric = "offgrid_renewable_capacity_w_per_capita"
    latest = sdg[sdg["year"] == 2023].dropna(subset=[metric])
    top = latest.nlargest(15, metric)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(top))
    ax.errorbar(top[metric], y,
                xerr=[top[metric] - top["offgrid_renewable_capacity_ci_low"],
                      top["offgrid_renewable_capacity_ci_high"] - top[metric]],
                fmt="o", capsize=3, color=PALETTE[0])
    ax.set_yticks(y)
    ax.set_yticklabels(top["iso3"])
    ax.invert_yaxis()
    ax.set_xlabel("Off-grid renewable capacity (W per capita)")
    ax.set_title("Off-grid renewable capacity per capita with scenario intervals")
    save_figure(fig, "fig08_sdg7_b1_ci",
                "Figure 8 | Off-grid renewable electricity capacity per capita. "
                "MW/person is converted to W/person with 1e6. Intervals propagate "
                "explicitly uncalibrated capacity scenarios and population error.")


def fig_storage_pathway(D):
    """Figure: storage demand pathway."""
    path = D["path"]
    lcos = path.groupby("technology")["lcos_usd_kwh"].first()
    span = {"Li-ion LFP": (2, 8), "Lead-acid": (2, 8), "VRFB flow": (2, 24),
            "LAES": (24, 168), "THES packed-bed": (24, 720)}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for i, (tech, (d0, d1)) in enumerate(span.items()):
        ax.barh(lcos[tech], d1 - d0, left=d0, height=0.55,
                color=PALETTE[i % len(PALETTE)], alpha=0.85, label=tech)
        ax.text((d0 + d1) / 2, lcos[tech] + 0.012, f"{lcos[tech]:.3f}",
                ha="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_xlabel("Discharge duration (h)")
    ax.set_ylabel("Conditional LCOS (USD/kWh discharged)")
    ax.set_title("Storage pathway scenarios with corrected RTE and replacements")
    ax.legend(fontsize=7, loc="lower left")
    save_figure(fig, "fig09_storage_pathway",
                "Figure 9 | Conditional LCOS by storage technology and duration. "
                "RTE is charge efficiency times discharge efficiency; charging cost, "
                "O&M and replacements are included.")


def fig_breakeven(D):
    """Figure: storage versus diesel breakeven grid."""
    grid = D["bev_grid"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, h in zip(axes, [6, 24]):
        sub = grid[(grid["autonomy_h"] == h) &
                   (grid["diesel_logistics_usd_kwh"] == 0.05) &
                   (grid["diesel_base_lcoe_usd_kwh"] == 0.55)]
        piv = sub.pivot(index="pv_lcoe_usd_kwh", columns="diesel_base_lcoe_usd_kwh",
                        values="share_cheaper")
        if piv.empty:
            ax.text(0.5, 0.5, "no scenario", ha="center", va="center")
            continue
        im = ax.imshow(piv.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in piv.columns], fontsize=7)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:.3f}" for r in piv.index], fontsize=7)
        ax.set_xlabel("Diesel base LCOE (USD/kWh)")
        ax.set_ylabel("Off-grid PV LCOE (USD/kWh)")
        ax.set_title(f"{h} h autonomy; logistics $0.05/kWh", fontsize=9)
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.suptitle("Conditional share of scenario cells where PV+storage is cheaper", fontsize=10)
    fig.tight_layout()
    save_figure(fig, "fig10_breakeven_diesel",
                "Figure 10 | Conditional crossover across off-grid PV cost, storage autonomy, "
                "diesel price and logistics. Values are shares of scenario cells, not "
                "empirical country win rates.")


def fig_storage_demand(D):
    """Figure: storage demand by duration."""
    demand = D["demand"]
    piv = demand.pivot_table(index="region", columns="tech_group", values="storage_gwh",
                             aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    piv.plot(kind="bar", stacked=True, ax=ax, color=PALETTE[:len(piv.columns)], width=0.65)
    ax.set_ylabel("Storage-demand screening scenario (GWh)")
    ax.set_title("Off-grid storage demand scenario by region and technology")
    ax.legend(title="Technology", fontsize=7)
    save_figure(fig, "fig11_storage_demand",
                f"Figure 11 | Storage-demand screening scenario for the authoritative fleet; "
                f"total={demand['storage_gwh'].sum():.1f} GWh. This is not observed storage capacity.")


def fig_gap(D):
    """Figure: beneficiaries versus access gap."""
    gap = D["gap"].dropna(subset=["beneficiaries_log_growth", "access_delta_per_year"])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.scatter(gap["beneficiaries_log_growth"],
               np.log1p(gap["access_delta_per_year"].clip(lower=0)),
               s=16, alpha=0.65, color=PALETTE[0])
    rho = D["gap_corr"]["spearman_rho"]
    ax.text(0.05, 0.93, f"Spearman rho = {rho:.2f} (n = {len(gap)})",
            transform=ax.transAxes, fontsize=8)
    for _, r in gap.nlargest(4, "growth_access_gap_z").iterrows():
        ax.annotate(r["iso3"], (r["beneficiaries_log_growth"],
                                np.log1p(max(r["access_delta_per_year"], 0))),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Claimed off-grid beneficiary growth (annualised log)")
    ax.set_ylabel("Survey-measured access gain (log 1+p.p./yr)")
    ax.set_title("Claimed off-grid growth vs survey access change")
    save_figure(fig, "fig12_claimed_vs_observed",
                "Figure 12 | This survey comparison does not run VIIRS. World Bank survey access "
                "includes grid and off-grid electrification, so it cannot validate off-grid "
                "deployment; the real satellite pipeline is reported separately in module 34.")


def fig_energy_index(D):
    """Figure: energy index versus GHI."""
    eff = D["eff"].dropna(subset=["ghi_kwh_m2_yr"])
    metric = "irradiance_adjusted_energy_index_mw"
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter(eff["capacity_mw"], eff[metric], s=16, alpha=0.6, color=PALETTE[0])
    lim = [0, max(eff["capacity_mw"].max(), eff[metric].max())]
    ax.plot(lim, lim, ls="--", color="grey", lw=0.9)
    ax.set_xlabel("Nameplate off-grid solar stock (MW, 2023)")
    ax.set_ylabel("Irradiance-adjusted energy index (MW)")
    ax.set_title("Nameplate vs irradiance-normalised energy index")
    save_figure(fig, "fig13_nameplate_vs_energy_index",
                "Figure 13 | Irradiance-normalised energy-yield index. It is not reliable "
                "capacity, ELCC or an hourly capacity-value measure.")


def fig_sprint(D):
    """Figure: SDG sprint trajectories."""
    g, sprint = D["gpath"], D["sprint"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    years = [c for c in g.columns if c.startswith("fc_")]
    for i, (_, row) in enumerate(g.iterrows()):
        axes[0].plot([int(y[3:]) for y in years], row[years].values,
                     marker="o", ms=3, color=PALETTE[i], label=row["scenario"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Global off-grid capacity (MW, log scale)")
    axes[0].set_xlabel("Year")
    axes[0].set_title("Conditional growth scenarios to 2030")
    axes[0].legend(fontsize=8)
    central = sprint[sprint["scenario"] == "central"].nlargest(12, "fc_2030")
    axes[1].barh(np.arange(len(central)), central["prob_double_by_2030"], color=PALETTE[2])
    axes[1].set_yticks(np.arange(len(central)))
    axes[1].set_yticklabels(central["iso3"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Scenario P(double 2023-2030)")
    axes[1].set_title("Conditional doubling probabilities")
    fig.tight_layout()
    save_figure(fig, "fig14_sdg7_sprint",
                "Figure 14 | Conditional CAGR scenarios with bootstrap dispersion. "
                "Probabilities are scenario outputs, not calibrated forecast probabilities.")


def fig_physical(D):
    """Figure: physical-constraint flags."""
    flags, eff = D["flags"], D["eff"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    if len(flags):
        counts = flags["check"].value_counts()
        axes[0].barh(np.arange(len(counts)), counts.values, color=PALETTE[3])
        axes[0].set_yticks(np.arange(len(counts)))
        axes[0].set_yticklabels([c[:42] for c in counts.index], fontsize=7)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("audit flags")
    axes[0].set_title("Physical plausibility audit flags")
    eff = eff.dropna(subset=["cf_theoretical"])
    axes[1].hist(eff["cf_theoretical"], bins=24, color=PALETTE[0])
    axes[1].set_xlabel("Theoretical PV capacity factor from GHI")
    axes[1].set_ylabel("countries")
    axes[1].set_title("PV capacity-factor screening distribution")
    fig.tight_layout()
    save_figure(fig, "fig15_physical",
                "Figure 15 | Physical plausibility audit flags and theoretical PV "
                "capacity-factor screening. Flags are audit items, not proof of fraud or error.")


def fig_imputation(D):
    """Figure: imputation sensitivity."""
    imp = D["imp"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})
    x = np.arange(len(imp))
    w = 0.38
    axes[0].bar(x - w / 2, imp["MAE_MW"], width=w, color=PALETTE[0],
                label="MAE")
    axes[0].bar(x + w / 2, imp["RMSE_MW"], width=w, color=PALETTE[1],
                label="RMSE")
    for xi, (mae, rmse) in enumerate(zip(imp["MAE_MW"], imp["RMSE_MW"])):
        axes[0].text(xi - w / 2, mae + 4, f"{mae:.1f}", ha="center",
                     fontsize=6.0, color=PALETTE[0])
        axes[0].text(xi + w / 2, rmse + 4, f"{rmse:.0f}", ha="center",
                     fontsize=6.0, color=PALETTE[1])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["linear\ninterpolation", "MICE-lite\n(RF chained)",
                             "KNN\n(k=5, dist-wtd)"], fontsize=6.6)
    axes[0].set_ylabel("masked-cell error (MW)")
    axes[0].legend(fontsize=6.4, frameon=False)
    axes[0].text(0.03, 0.95, "linear interpolation wins by ~20x:\nseries are "
                 "smooth; ML imputers overshoot\nat structural breaks",
                 transform=axes[0].transAxes, fontsize=6.0, va="top",
                 color=PALETTE[5])
    axes[0].text(-0.13, 1.07, "a", transform=axes[0].transAxes, fontsize=10,
                 fontweight="bold", va="bottom", ha="left")

    axes[1].bar(x, imp["MAPE_pct"], color=PALETTE[0])
    axes[1].set_yscale("log")
    for xi, v in enumerate(imp["MAPE_pct"]):
        axes[1].text(xi, v * 1.15, f"{v:,.0f}%", ha="center", fontsize=6.2,
                     color=PALETTE[0])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["linear", "MICE-lite", "KNN"], fontsize=6.6)
    axes[1].set_ylabel("MAPE (%, log scale)")
    axes[1].text(0.03, 0.55, "MAPE dominated by near-zero\nmasked cells; "
                 "scale-free error is\nnot meaningful here",
                 transform=axes[1].transAxes, fontsize=6.0, va="top",
                 color=PALETTE[5])
    axes[1].text(-0.13, 1.07, "b", transform=axes[1].transAxes, fontsize=10,
                 fontweight="bold", va="bottom", ha="left")

    fig.tight_layout()
    save_figure(fig, "fig16_imputation",
                "Figure 16 | Retrospective masked-cell imputation error "
                "(n=441 masked cells). (a) MAE and RMSE: linear interpolation "
                "beats MICE-lite and KNN by ~20x because off-grid capacity "
                "series are smooth and monotone; ML imputers overshoot at "
                "structural breaks. (b) MAPE on a log scale is dominated by "
                "near-zero cells and is not a meaningful ranking criterion "
                "here. This is not a forward forecasting test; imputed values "
                "are not used as forecast features.")


def main() -> int:
    """Run the C visualisation suite."""
    ensure_dirs()
    setup_style()
    D = load_all()
    for fn in [fig_capacity_evolution, fig_model_comparison, fig_forecast_ci, fig_anomaly,
               fig_revision, fig_revision_gdp, fig_dqi_map, fig_sdg7_ci,
               fig_storage_pathway, fig_breakeven, fig_storage_demand, fig_gap,
               fig_energy_index, fig_sprint, fig_physical, fig_imputation]:
        fn(D)
        log(f"{fn.__name__} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
