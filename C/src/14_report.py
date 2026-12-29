"""14_report.py — assemble docs/RESULTS.md from computed result tables."""

from __future__ import annotations

import json

import pandas as pd

from common import DOCS, FIG, TAB, ensure_dirs, load_authoritative_capacity, log


def main() -> int:
    """Generate RESULTS.md from the result tables."""
    ensure_dirs()
    captions = json.loads((FIG / "_CAPTIONS.json").read_text(encoding="utf-8")) \
        if (FIG / "_CAPTIONS.json").exists() else {}

    def T(name):
        """Path of a result table."""
        path = TAB / name
        return pd.read_csv(path) if path.exists() else None

    def num(value, digits=3):
        """Format a number for the report (n/a on failure)."""
        try:
            return f"{float(value):.{digits}f}"
        except Exception:
            return "n/a"

    cap = load_authoritative_capacity()
    latest_year = int(cap["year"].max())
    world_latest = float(cap[cap["year"] == latest_year]["capacity_mw"].sum())
    parts = ["# Results summary (auto-generated from authoritative tables)\n"]
    parts.append(
        f"Authoritative panel: {len(cap):,} rows, {cap['iso3'].nunique()} countries, "
        f"{int(cap['year'].min())}-{latest_year}. It contains only ELECCAP, renewable, "
        f"off-grid electricity leaf technologies. The {latest_year} world total is "
        f"**{world_latest:,.1f} MW**.\n")

    sdg = T("renewable_capacity_per_capita.csv")
    if sdg is not None:
        latest = sdg[sdg["year"] == latest_year]
        parts.append("## 1. Renewable capacity per capita\n")
        parts.append(
            f"* Off-grid renewable capacity: median **"
            f"{num(latest['offgrid_renewable_capacity_w_per_capita'].median())} W/person**; "
            f"total renewable capacity: median **"
            f"{num(latest['total_renewable_capacity_w_per_capita'].median())} W/person**.\n"
            "* MW/person is converted to W/person with `1e6`. Intervals propagate "
            "explicitly uncalibrated capacity scenarios and 1.5% population error; "
            "they are not calibrated confidence intervals.\n")

    selection = json.loads((TAB / "forecast_model_selection.json").read_text(encoding="utf-8"))
    model = T("model_accuracy_summary.csv")
    parts.append("## 2. Rolling-origin forecasting\n")
    parts.append(f"* Production model set: `{', '.join(selection['headline_models'])}`.\n")
    parts.append(f"* TFT status: **{selection['tft_status']}**.\n")
    if model is not None:
        parts.append("| model | median MAPE (%) | mean MAPE (%) | median RMSE (MW) |\n"
                     "|---|---|---|---|\n")
        for _, row in model.iterrows():
            parts.append(f"| {row['model']} | {num(row['median_MAPE_pct'], 1)} | "
                         f"{num(row['mean_MAPE_pct'], 1)} | {num(row['median_RMSE_MW'], 2)} |\n")
    fc = T("forecast_to_2030.csv")
    if fc is not None:
        parts.append(f"* Selected-model global 2030 sum: **{fc['fc_2030'].sum():,.1f} MW**. "
                     "This is a conditional point forecast. Country conformal intervals are "
                     "not aggregated because cross-country forecast-error correlation is not "
                     "identified; no aggregate interval is attached to this sum.\n")
    conformal_cov = T("conformal_coverage.csv")
    if conformal_cov is not None and not conformal_cov.empty:
        weighted = (conformal_cov["n_covered"].sum() /
                    conformal_cov["n_scores"].sum())
        parts.append(
            f"* Walk-forward split-conformal coverage across horizon/size regimes: "
            f"**{weighted:.1%}** on {int(conformal_cov['n_scores'].sum())} scores; "
            "calibration uses earlier origins only.\n")

    anomaly = T("anomaly_detector_evaluation.csv")
    if anomaly is not None:
        parts.append("## 3. Forward anomaly diagnostics (negative result)\n")
        parts.append("Fit window <=2018; evaluation window 2019-2023. Features are past-only.\n\n")
        parts.append("| track | detector | precision | recall | ROC-AUC |\n"
                     "|---|---|---|---|---|\n")
        for _, row in anomaly.iterrows():
            parts.append(f"| {row['track']} | {row['detector']} | {num(row['precision'])} | "
                         f"{num(row['recall'])} | {num(row['roc_auc'])} |\n")
        parts.append(
            "\nAll detectors flag nearly the whole evaluation window (recall 1.000 with "
            "precision 0.002-0.026), so the high ROC-AUC reflects extreme class imbalance, "
            "not usable detection. This module is reported as a negative result: fixed-threshold "
            "anomaly scores do not identify revision events in this panel and are not used "
            "downstream. The revision early-warning module (19) replaces this approach.\n")

    storage = T("storage_lcoe_comparison.csv")
    if storage is not None:
        parts.append("## 4. Conditional storage economics\n")
        parts.append("| technology | LCOS (USD/kWh) | charge eff. | discharge eff. | RTE | replacement (yr) |\n"
                     "|---|---|---|---|---|---|\n")
        for _, row in storage.iterrows():
            parts.append(f"| {row['technology']} | {num(row['lcos_usd_kwh'])} | "
                         f"{num(row['charge_efficiency'])} | {num(row['discharge_efficiency'])} | "
                         f"{num(row['rte'])} | {num(row['replacement_interval_years'], 1)} |\n")
        parts.append("LCOS includes charging cost, O&M and replacements. Crossover tables are "
                     "conditional scenario grids; no universal country cost-superiority claim is made.\n")

    milp = T("island_microgrid_milp.csv")
    if milp is not None:
        parts.append("## 5. Physical MILP scenarios\n")
        parts.append(
            f"* {len(milp)} conditional island scenarios; maximum SOC capacity violation "
            f"`{milp['soc_capacity_violation_max_kwh'].max():.3e}` kWh; maximum energy-balance "
            f"residual `{milp['energy_balance_max_abs_kwh'].max():.3e}` kWh.\n"
            "* The model uses separate charge/discharge efficiencies, non-negative SOC, "
            "cyclic energy conservation, charging cost, battery replacements, O&M, off-grid "
            "PV capex and diesel logistics.\n")

    association = T("association_partial_linear_result.csv")
    if association is not None:
        row = association.iloc[0]
        parts.append("## 6. Baseline-group association (not causal)\n")
        parts.append(
            f"* Cross-fitted adjusted association: **{num(row['adjusted_association_log_growth'])}** "
            f"(sampling SE {num(row['se_sampling'])}; 95% CI {row['ci95']}).\n"
            "* Treatment is a 2010 low-access baseline characteristic, not a policy. "
            "GDP and population are 2010 baseline values. No causal effect is identified.\n")

    gap = T("claimed_vs_survey_correlation.csv")
    if gap is not None:
        row = gap.iloc[0]
        parts.append("## 7. Claimed off-grid growth vs survey access change\n")
        parts.append(
            f"* Spearman rho = **{num(row['spearman_rho'])}** (n={int(row['n_countries'])}).\n"
            "* This survey comparison does not run VIIRS and cannot validate off-grid "
            "deployment or distinguish supply modes. The satellite pipeline is reported "
            "separately by `34_viirs_validation.py`.\n")

    stock = json.loads((TAB / "stock_flow_summary.json").read_text(encoding="utf-8"))
    parts.append("## 8. Retirement scenarios\n")
    parts.append(
        f"* Reported {latest_year} stock: **{stock['stock_flow_2023_scenarios']['reported_gw']} GW**; "
        f"functioning-stock scenarios: "
        f"**{stock['stock_flow_2023_scenarios']['functioning_regular_scenario_gw']}-"
        f"{stock['stock_flow_2023_scenarios']['functioning_early_scenario_gw']} GW**.\n"
        "* Weibull parameters are scenario extrapolations, not estimated service lives. "
        "Missing years are carried forward and negative revisions are separated from additions.\n")

    active_path = TAB / "active_capacity_summary.json"
    if active_path.exists():
        active = json.loads(active_path.read_text(encoding="utf-8"))
        world = active["world"]
        parts.append("## 9. Active-capacity partial identification\n")
        parts.append(
            f"* Conditional 2023 functioning-capacity bounds: "
            f"**{world['functioning_lower_mw']/1000:.3f}-{world['functioning_upper_mw']/1000:.3f} GW** "
            f"around reported stock {world['reported_mw']/1000:.3f} GW.\n"
            f"* Parameter status: `{active['parameter_status']}`. Bounds are conditional on "
            "the stated Weibull grids and reporting-revision envelope, not externally calibrated "
            "service-life estimates.\n")

    mse = json.loads((TAB / "mse_summary.json").read_text(encoding="utf-8"))
    parts.append("## 10. Capture overlap and conditional partial identification\n")
    parts.append(
        f"* 2021/2024 same-system overlap: n1={mse['pooled']['n1_2021']}, "
        f"n2={mse['pooled']['n2_2024']}, n11={mse['pooled']['n11_both']}.\n"
        "* Capture independence is not credible; Lincoln-Petersen values are independence "
        "scenarios, not identifiable lower bounds.\n")
    pi = mse.get("partial_identification", {}).get("pooled", {})
    if pi:
        lo, hi = pi.get("n_population_lower"), pi.get("n_population_upper")
        if pd.notna(lo) and pd.notna(hi):
            parts.append(
                f"* Dependence-aware conditional population bounds under the stated capture "
                f"assumptions: **{int(lo):,}-{int(hi):,}** country-years.\n")
        else:
            parts.append(
                "* The stated capture/dependence assumptions admit no feasible population; "
                "this is a model-restriction result, not an estimate of zero undercount.\n")

    reliable = T("reliable_capacity_summary.csv")
    if reliable is not None and not reliable.empty:
        evening_4h = reliable[(reliable["load_scenario"] == "evening_peak") &
                              (reliable["storage_duration_h"] == 4.0)]
        parts.append("## 11. Hourly resource-load reliable-capacity scenarios\n")
        parts.append(
            f"* {reliable['iso3'].nunique()} countries and {len(reliable)} resource/load/storage "
            f"scenarios; median 4 h evening-peak capacity credit = "
            f"**{num(evening_4h['capacity_credit_pct'].median(), 1)}%**.\n"
            "* NASA POWER hourly GHI is modelled resource; load shapes are synthetic. "
            "The metric is an ELCC-like screening scenario, not empirical national ELCC.\n")

    sens_path = TAB / "technology_sensitivity_summary.json"
    if sens_path.exists():
        sens = json.loads(sens_path.read_text(encoding="utf-8"))
        metrics = {row["metric"]: row for row in sens["metric_sensitivity"]}
        concentration = sens["biofuels_concentration"]
        parts.append("## 12. Leave-one-technology-out sensitivity\n")
        parts.append(
            f"* The 'Other solid biofuels (electricity)' family is "
            f"**{sens['biofuels_share_of_2023_world']*100:.1f}%** of the 2023 reported "
            f"world stock ({sens['world_2023_without_biofuels_mw']:,.0f} vs "
            f"{sens['world_2023_with_biofuels_mw']:,.0f} MW); its top-5 countries hold "
            f"**{concentration['top5_share']*100:.1f}%** of the family.\n"
            f"* Without the family, the functioning-stock bounds fall from "
            f"**{metrics['functioning_lower_mw']['with_biofuels']/1000:.2f}-"
            f"{metrics['functioning_upper_mw']['with_biofuels']/1000:.2f} GW** to "
            f"**{metrics['functioning_lower_mw']['without_biofuels']/1000:.2f}-"
            f"{metrics['functioning_upper_mw']['without_biofuels']/1000:.2f} GW**, and the "
            f"2030 baseline forecast from **{metrics['forecast_2030_mw']['with_biofuels']:,.0f}** "
            f"to **{metrics['forecast_2030_mw']['without_biofuels']:,.0f} MW**.\n"
            "* Headline off-grid totals, rankings and forecasts are materially dependent on "
            "one technology family. Both views are reported; neither is a revised official "
            "estimate. See `tables/technology_sensitivity_summary.json` and "
            "`tables/technology_loo_ranking.csv`.\n")

    sigma_path = TAB / "vintage_sigma_summary.json"
    if sigma_path.exists():
        sigma = json.loads(sigma_path.read_text(encoding="utf-8"))
        parts.append("## 13. Empirical vintage dispersion\n")
        parts.append(
            f"* Across the four official PDF vintages, the share of identical "
            f"cells that change between adjacent vintages is "
            f"**{sigma['changed_share_by_pair'].get('2021->2022', float('nan')):.0%}** "
            f"(2021->2022), **{sigma['changed_share_by_pair'].get('2022->2023', float('nan')):.0%}** "
            f"(2022->2023) and **{sigma['changed_share_by_pair'].get('2023->2024', float('nan')):.0%}** "
            f"(2023->2024).\n"
            f"* Among changed cells, the median robust log-ratio sigma is "
            f"**{sigma['pooled_median_robust_sigma_changed_cells']:.2f}**, one to two "
            f"orders of magnitude above the 0.01 shared-vintage assumption used in A.\n"
            "* Most cells are carried forward unchanged; revision uncertainty is "
            "dominated by idiosyncratic country revision, not by the shared-vintage "
            "common term. This is a consistency check, not a recalibration; the 2021 "
            "PDF is the Spanish edition and part of its dispersion is extraction noise.\n")

    viirs_path = TAB / "viirs_validation_summary.json"
    if viirs_path.exists():
        viirs = json.loads(viirs_path.read_text(encoding="utf-8"))
        corr = viirs["correlations"]["offgrid_capacity"]
        parts.append("## 14. VIIRS independent observational check\n")
        parts.append(
            f"* Verified real annual composites: {', '.join(map(str, viirs['years']))}; "
            f"{viirs['countries_in_zonal_table']} countries in the zonal table and "
            f"{viirs['countries_with_complete_viirs_pair']} complete country pairs.\n"
            f"* Descriptive Spearman rho between VIIRS log-change and off-grid capacity "
            f"log-change: **{num(corr['spearman_rho'])}** "
            f"(n={int(corr['n_countries'])}).\n"
            "* VIIRS is an independent observational proxy with confounding and measurement "
            "error, not ground truth. The comparison cannot separate grid from off-grid "
            "drivers and is not causal validation.\n")

    pathway_path = TAB / "active_pathway_summary.json"
    if pathway_path.exists():
        pathway = json.loads(pathway_path.read_text(encoding="utf-8"))
        w = pathway["world"]
        parts.append("## 16. Functioning-capacity pathway to 2030\n")
        parts.append(
            f"* The 2030 gross forecast is **{w['gross_2030_mw']:,.0f} MW**; under the "
            f"regular retirement scenario the functioning stock is "
            f"**{w['functioning_2030_regular_mw']:,.0f} MW** "
            f"({w['functioning_share_of_gross_2030_regular']*100:.0f}% of gross), and under "
            f"the early-loss scenario **{w['functioning_2030_early_mw']:,.0f} MW** "
            f"({w['functioning_share_of_gross_2030_early']*100:.0f}%).\n"
            f"* The scenario envelope (gross conformal band propagated through the same "
            f"convolution) is **{w['functioning_2030_envelope_mw'][0]:,.0f}-"
            f"{w['functioning_2030_envelope_mw'][1]:,.0f} MW**.\n"
            "* The pathway is a compound scenario (forecast x retirement), conditional on "
            "both; the envelope is not a probability interval. See "
            "`tables/active_pathway_country_year.csv`.\n")

    subnat_path = TAB / "viirs_subnational_summary.json"
    if subnat_path.exists():
        subnat = json.loads(subnat_path.read_text(encoding="utf-8"))
        g = subnat["within_country_light_gini_vs_offgrid_density"]
        parts.append("## 17. VIIRS subnational (admin-1) analysis\n")
        parts.append(
            f"* {subnat['n_admin1_units']} admin-1 units across {subnat['n_countries']} "
            f"off-grid countries (2021 and 2023 composites).\n"
            f"* Within-country admin-1 light Gini vs national off-grid density: Spearman "
            f"rho = **{g['spearman_rho']}** (p = {g['p_value']}, n = {g['n']}).\n"
            "* The design remains ecological: capacity is a country-level treatment and "
            "the analysis cannot identify within-country deployment effects.\n")

    parts.append("## 18. Figures\n")
    for _, caption in sorted(captions.items()):
        parts.append(f"* {caption}")
    parts.append("\n## Scientific limitations\n")
    parts.append(
        "* Single-source capacity statistics; no independent operational-capacity census.\n"
        "* Retirement and uncertainty parameters are scenarios, not externally calibrated estimates.\n"
        "* No observed national hourly load or fleet-dispatch validation; module 33 is an "
        "ELCC-like scenario, not empirical national ELCC.\n"
        "* Survey access cannot separate grid from off-grid; the survey comparison is not "
        "independent validation. The separate VIIRS module uses verified real rasters but "
        "remains a confounded observational check, not ground truth or causal evidence.\n"
        "* Headline totals depend materially on the biofuels family; leave-one-technology-out "
        "results are reported but do not remove the dependence.\n"
        "* The IRENA 2021 generic statistics were obtained from a public mirror (irena.org "
        "returned 403); mirror-vs-official reconciliation is reported separately and revision "
        "claims are conditional on that check.\n"
        "* Baseline-group associations are not policy causal effects.\n")
    (DOCS / "RESULTS.md").write_text("\n".join(parts), encoding="utf-8")
    log(f"report written: {DOCS / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
