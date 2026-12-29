# Caption summary (OffGrid-SDG7)

**fig01_offgrid_capacity_stacked**
Figure 1 | Global off-grid renewable installed capacity stacked by technology, 2000–2023. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract (authoritative panel).

**fig02_capacity_vs_access_divergence**
Figure 2 | Divergence of off-grid installations (left) and electrification rate (right): installations keep growing while the electrification rate climbs slowly. Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank/WHO electrification rate (OWID-hosted).

**fig03_sdg7b1_heatmap**
Figure 3 | Off-grid per-capita installed capacity heatmap (log scale), 2005–2023. Source: IRENA Off-grid Renewable Energy Statistics 2024 + UN WPP population.

**fig04_data_coverage_heatmap**
Figure 4 | Off-grid data coverage (missingness as evidence): reporting start and missingness patterns differ by country, but this alone cannot prove a missingness mechanism. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.

**fig05_dqi_choropleth**
Figure 5 | Descriptive data quality audit score (DQI, 0–100; not a reliability probability), 2022. Source: this study's computation (IRENA 2024 + UN SDG + revision history + five-layer validation).

**fig06_revision_map**
Figure 6 | IRENA 2021→2024 off-grid installed capacity relative revision magnitude (|Δ|/max, mean). Source: 2024 authoritative off-grid panel vs 2021 generic mirror.

**fig07_reconciliation_residual_map**
Figure 7 | Log residuals of IRENA detail recomputation against official UN SDG 7.b.1 values (mean). Source: IRENA 2024; UN SDG Global Database.

**fig08_nameplate_vs_energy_index**
Figure 8 | Nameplate per capita vs the irradiation-normalised energy output index. The index is not reliable capacity or ELCC. Source: IRENA 2024; PV-GIS TMY (EU JRC).

**fig09_penumbra_missing_vs_gdp**
Figure 9 | Off-grid reporting missingness vs GDP per capita: the direction contradicts intuition and is consistent with later reporting onset in high-income countries, but this alone cannot prove the mechanism. Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank.

**fig10_volatility_map**
Figure 10 | Log coefficient of variation of off-grid installations. High volatility can come from real deployment, scope changes or revisions, and cannot by itself be read as unreliable data. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.

**fig11_inequality_scatter**
Figure 11 | Per-capita installations × off-grid share × inequality index (colour = OEI). Source: IRENA Off-grid Renewable Energy Statistics 2024 (off-grid) + generic IRENA 2024 (total renewable); World Bank Gini; electrification rate.

**fig12_sdg7_ranking_with_ci**
Figure 12 | Off-grid renewable capacity top 25 with marginal 95% CIs. Ranking significance must consult the shared-shock pairwise difference intervals in sdg7_pairwise_covariance.csv; marginal-interval overlap must not be used to infer it.

**fig13_rupture_timeline**
Figure 13 | Off-grid installation time series with PELT-detected breakpoints (red dashed, Chow p < 0.05). Candidate breakpoints can come from deployment pulses, statistical revisions or method changes; the mechanism is unidentified. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.

**fig14_marginal_contribution**
Figure 14 | Regional descriptive associations between per-capita renewable installations and the electrification rate in the unsaturated-country sample. Cross-sectional OLS cannot be interpreted as a causal marginal contribution. Source: IRENA 2024 + World Bank.

**fig15_conceptual_ladder**
Figure 15 | Conceptual ladder: left = nameplate to irradiance-normalised energy index; right = generation to available electricity. L2 is not reliable capacity. Source: IRENA 2024.

**fig16_benford**
Figure 16 | Off-grid capacity leading digits vs Benford's law: the overall deviation is significant (affected by lower-bound truncation and mixed magnitudes; forensic conclusions need cautious reading). Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.

**fig17_source_correlation**
Figure 17 | UN 7.b.1 metadata states that the indicator is fed by IRENA; UN and IRENA detail correlate at ~0.9999, and the published column correlates lower without changing the provenance judgement. "Independent corroboration" is pseudo-independence. Source: this study.

**fig18_revision_distribution**
Figure 18 | Country distribution of IRENA 2021→2024 revision magnitude. Source: 2024 authoritative off-grid panel vs 2021 generic mirror, aligned cell by cell.

**fig19_population_sigma**
Figure 19 | Distribution of the multi-source population fusion σ (log10 axis) against country size: the median is far below the old constant assumption of 0.5%. Source: RePipeline (UN WPP vs WDI multi-source fusion).

**fig20_ember_irena_reconciliation**
Figure 20 | Candidate cross-source check: Ember vs IRENA generation (log-log, coloured by technology). Source: Ember; IRENA 2024.

**fig21_multivintage_revision**
Figure 21 | Four-channel revision history comparison: median revision rate (left) and >5% revision density (right, benchmarked against the Hoesly–Smith one-year 70% baseline). Source: IRENA 2021/2024; Ember archive/vintage; BP.

**fig22_lineage_audit**
Figure 22 | Provenance audit criteria (log-residual σ bars): same-progeny copies, same-institution different vintages and independent measurements must be distinguished. Statistical signatures can only corroborate; they cannot prove provenance independence alone. Source: this study.

**fig23_global_target_gap**
Figure 23 | 2022 reporting-country renewable capacity → 2030 historical-growth bootstrap (with CI) vs the COP28 target. The reporting-country scope is not a complete global total; a baseline pathway is not proof that the target is unreachable.

**fig24_revision_forecast**
Figure 24 | Revision early-warning model: calibration curve (left) and risk-score distribution (right). Source: this study (RF 5-fold CV AUC 0.566; best tuned 0.575).

**fig25_fusion_lineage**
Figure 25 | 95% CI relative widths before and after the provenance correction: naive pseudo-independent control vs provenance-aware estimate. Source: this study.

**fig26_global_timeseries**
Figure 26 | Reporting-country renewable capacity CI time series (2000–2022 observed + 2030 historical-growth bootstrap) vs the COP28 target. Source: this study.

**fig27_public_flows**  
Figure 27 | Public investment flows to renewables, 2000-2024. (a) Annual commitments in constant 2023 MUSD; (b) technology mix; (c) country concentration (top-5 share 54%, HHI 0.082). Source: IRENA PXWeb API PUBFIN_2026_H2; this study.
