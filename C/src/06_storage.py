"""06_storage.py — physically consistent, conditional storage economics.

RTE is the product of separate charge and discharge efficiencies.  LCOS
includes charging cost, O&M and degradation/cycle/calendar replacements.
PV-plus-storage results are conditional screening scenarios, not evidence that
a technology is cheaper in every country.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    DATA_RAW,
    ensure_dirs,
    load_authoritative_capacity,
    log,
    save_table,
)

DISCOUNT_RATE = 0.07
PLANT_LIFE_YEARS = 25
CHARGING_COST_USD_KWH = 0.03

STORAGE_TECHS = {
    "Li-ion LFP": dict(capex=280, charge_efficiency=0.96, discharge_efficiency=0.96,
                       cycles_per_year=300, cycles_life=8000, calendar_life_years=15,
                       annual_degradation=0.02, opex_kwh_yr=4.0),
    "Lead-acid": dict(capex=150, charge_efficiency=0.90, discharge_efficiency=0.90,
                      cycles_per_year=150, cycles_life=1500, calendar_life_years=6,
                      annual_degradation=0.05, opex_kwh_yr=5.0),
    "VRFB flow": dict(capex=420, charge_efficiency=0.90, discharge_efficiency=0.90,
                      cycles_per_year=330, cycles_life=14000, calendar_life_years=20,
                      annual_degradation=0.01, opex_kwh_yr=6.0),
    "LAES": dict(capex=550, charge_efficiency=0.75, discharge_efficiency=0.75,
                 cycles_per_year=200, cycles_life=10000, calendar_life_years=30,
                 annual_degradation=0.01, opex_kwh_yr=3.0),
    "THES packed-bed": dict(capex=45, charge_efficiency=0.75, discharge_efficiency=0.75,
                            cycles_per_year=100, cycles_life=10000, calendar_life_years=30,
                            annual_degradation=0.005, opex_kwh_yr=2.0),
}
for _p in STORAGE_TECHS.values():
    _p["rte"] = _p["charge_efficiency"] * _p["discharge_efficiency"]

DIESEL_LCOE_RANGE = (0.40, 0.90)
DIESEL_LCOE_MID = 0.55
DIESEL_LOGISTICS_USD_KWH = 0.05
OFFGRID_PV_LCOE_SCENARIOS = (0.10, 0.15, 0.20, 0.30)
AUTONOMY_HOURS = {
    "Solar energy": 6.0,
    "Wind energy": 8.0,
    "Hydropower (excl. Pumped Storage)": 2.0,
    "Bioenergy": 4.0,
}


def replacement_interval_years(p: dict) -> float:
    """Years between battery replacements from cycle life and cycles per year."""
    cycle_years = p["cycles_life"] / max(p["cycles_per_year"], 1)
    degradation = p.get("annual_degradation", 0.0)
    degradation_years = (np.log(0.80) / np.log(1 - degradation)
                         if degradation > 0 else np.inf)
    return float(min(p["calendar_life_years"], cycle_years, degradation_years))


def lcos(capex_per_kwh: float, charge_efficiency: float,
         discharge_efficiency: float, cycles_per_year: float,
         opex_kwh_yr: float, charging_cost_usd_kwh: float = CHARGING_COST_USD_KWH,
         r: float = DISCOUNT_RATE, life_years: int = PLANT_LIFE_YEARS,
         replacement_interval: float | None = None,
         annual_degradation: float = 0.0) -> float:
    """Levelized cost per discharged AC kWh, including replacements and charging."""
    rte = charge_efficiency * discharge_efficiency
    if not (0 < rte <= 1):
        raise ValueError("charge/discharge efficiencies must imply 0 < RTE <= 1")
    if replacement_interval is None:
        replacement_interval = life_years
    replacement_interval = max(float(replacement_interval), 0.5)
    disc = np.array([(1 + r) ** (-(t + 0.5)) for t in range(life_years)])
    pv_capex = 0.0
    replacement_year = 0.0
    while replacement_year < life_years:
        pv_capex += capex_per_kwh * (1 + r) ** (-replacement_year)
        replacement_year += replacement_interval
    pv_opex = opex_kwh_yr * disc.sum()
    pv_charging = charging_cost_usd_kwh * cycles_per_year / rte * disc.sum()
    pv_energy = cycles_per_year * disc.sum()
    return float((pv_capex + pv_opex + pv_charging) / pv_energy)


def storage_lcos(name: str, charging_cost: float = CHARGING_COST_USD_KWH) -> float:
    """Levelised cost of storage for one technology at a given charging cost."""
    p = STORAGE_TECHS[name]
    return lcos(p["capex"], p["charge_efficiency"], p["discharge_efficiency"],
                p["cycles_per_year"], p["opex_kwh_yr"], charging_cost,
                replacement_interval=replacement_interval_years(p),
                annual_degradation=p["annual_degradation"])


def hybrid_system_lcoe(pv_lcoe: float, storage_kwh: float, storage_tech: str,
                       energy_delivered_mwh: float, cycles_per_year: float | None = None,
                       charging_cost: float = CHARGING_COST_USD_KWH) -> float:
    """Conditional system LCOE = PV cost + storage LCOS cost per delivered kWh."""
    if energy_delivered_mwh <= 0:
        return np.nan
    p = STORAGE_TECHS[storage_tech]
    cycles = p["cycles_per_year"] if cycles_per_year is None else cycles_per_year
    storage_cost_per_kwh = storage_lcos(storage_tech, charging_cost=charging_cost)
    pv_annual = pv_lcoe * energy_delivered_mwh * 1000
    storage_annual = storage_cost_per_kwh * storage_kwh * cycles
    return float((pv_annual + storage_annual) / (energy_delivered_mwh * 1000))


def storage_demand_by_tech_region(cap: pd.DataFrame) -> pd.DataFrame:
    """Engineering screening scenario, not observed storage capacity."""
    latest = cap[cap["year"] == cap["year"].max()]
    rows = []
    for (region, tech), grp in latest.groupby(["region", "tech_group"]):
        capacity_mw = float(grp["capacity_mw"].sum())
        hours = AUTONOMY_HOURS.get(tech, 6.0)
        credit = {"Solar energy": 0.7, "Wind energy": 0.4,
                  "Hydropower (excl. Pumped Storage)": 0.9,
                  "Bioenergy": 0.85}.get(tech, 0.7)
        rows.append({"region": region, "tech_group": tech,
                     "capacity_mw": capacity_mw, "autonomy_hours": hours,
                     "capacity_credit": credit,
                     "storage_gwh": capacity_mw * hours * credit / 1000,
                     "status": "screening_scenario"})
    return pd.DataFrame(rows)


def _ghi_by_country() -> pd.Series:
    """Load the country-level GHI table."""
    path = DATA_RAW / "ghi_by_country.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    return pd.read_csv(path).set_index("iso3")["ghi_kwh_m2_yr"]


def conditional_crossover(cap: pd.DataFrame) -> pd.DataFrame:
    """Country-sensitive conditional scenarios with explicit crossover variables."""
    latest = cap[cap["year"] == cap["year"].max()]
    solar = latest[latest["tech_group"] == "Solar energy"]
    ghi = _ghi_by_country()
    rows = []
    for (iso3, country, region), grp in solar.groupby(["iso3", "country", "region"]):
        capacity_mw = float(grp["capacity_mw"].sum())
        if capacity_mw <= 0:
            continue
        ghi_value = float(ghi.get(iso3, ghi.median() if len(ghi) else 1800.0))
        pv_cf = float(np.clip(0.85 * ghi_value * 0.85 / 8760, 0.03, 0.30))
        energy_mwh = capacity_mw * 8760 * pv_cf
        for autonomy in (6.0, 12.0, 24.0):
            storage_kwh = capacity_mw * 1000 * autonomy * 0.7
            for pv_lcoe in OFFGRID_PV_LCOE_SCENARIOS:
                system_lcoe = hybrid_system_lcoe(
                    pv_lcoe, storage_kwh, "Li-ion LFP", energy_mwh,
                    charging_cost=CHARGING_COST_USD_KWH)
                for diesel_base in (0.40, 0.55, 0.90):
                    for logistics in (0.0, DIESEL_LOGISTICS_USD_KWH, 0.15):
                        diesel_delivered = diesel_base + logistics
                        rows.append({
                            "iso3": iso3, "country": country, "region": region,
                            "solar_capacity_mw": capacity_mw,
                            "ghi_kwh_m2_yr": ghi_value, "pv_capacity_factor": pv_cf,
                            "autonomy_h": autonomy, "storage_kwh": storage_kwh,
                            "pv_lcoe_usd_kwh": pv_lcoe,
                            "charging_cost_usd_kwh": CHARGING_COST_USD_KWH,
                            "system_lcoe_usd_kwh": system_lcoe,
                            "diesel_base_lcoe_usd_kwh": diesel_base,
                            "diesel_logistics_usd_kwh": logistics,
                            "diesel_delivered_lcoe_usd_kwh": diesel_delivered,
                            "crossover_margin_usd_kwh": diesel_delivered - system_lcoe,
                            "cheaper_under_assumptions": bool(system_lcoe < diesel_delivered),
                            "evidence_status": "conditional_scenario_not_country_estimate",
                        })
    return pd.DataFrame(rows)


def diesel_breakeven(cap: pd.DataFrame) -> pd.DataFrame:
    """Compatibility table: one explicitly conditional crossover per country."""
    scenarios = conditional_crossover(cap)
    base = scenarios[(scenarios["autonomy_h"] == 6.0) &
                     (scenarios["pv_lcoe_usd_kwh"] == 0.15) &
                     (scenarios["diesel_base_lcoe_usd_kwh"] == 0.40) &
                     (scenarios["diesel_logistics_usd_kwh"] == DIESEL_LOGISTICS_USD_KWH)].copy()
    base = base.rename(columns={"system_lcoe_usd_kwh": "system_lcoe",
                                "diesel_delivered_lcoe_usd_kwh": "diesel_lcoe_mid",
                                "cheaper_under_assumptions": "pv_cheaper"})
    base["breakeven_usd_kwh"] = base["diesel_lcoe_mid"] - base["system_lcoe"]
    return base


def pathway_table() -> pd.DataFrame:
    """Build the storage-demand pathway table."""
    rows = []
    for name, p in STORAGE_TECHS.items():
        u = storage_lcos(name)
        for duration_h in [2, 4, 8, 24, 72, 168, 720]:
            rows.append({"technology": name, "duration_h": duration_h,
                         "capex_usd_kw": p["capex"] * duration_h,
                         "lcos_usd_kwh": u,
                         "charge_efficiency": p["charge_efficiency"],
                         "discharge_efficiency": p["discharge_efficiency"],
                         "rte": p["rte"],
                         "replacement_interval_years": replacement_interval_years(p),
                         "status": "conditional_parameter_scenario"})
    return pd.DataFrame(rows)


def main() -> int:
    """Run the storage economics stage."""
    ensure_dirs()
    cap = load_authoritative_capacity()
    rows = []
    for name, p in STORAGE_TECHS.items():
        rows.append({"technology": name, **p,
                     "lcos_usd_kwh": storage_lcos(name),
                     "replacement_interval_years": replacement_interval_years(p),
                     "charging_cost_usd_kwh": CHARGING_COST_USD_KWH,
                     "status": "conditional_parameter_scenario"})
    lcos_df = pd.DataFrame(rows).sort_values("lcos_usd_kwh")
    save_table(lcos_df, "storage_lcoe_comparison.csv",
               "LCOS includes separate charge/discharge efficiencies, charging cost, "
               "O&M and degradation/cycle/calendar replacements. Parameters are scenarios.")

    demand = storage_demand_by_tech_region(cap)
    save_table(demand, "storage_demand_by_tech_region.csv",
               "Storage-demand screening scenario for the authoritative 2023 fleet; "
               "not observed storage capacity.")
    scenarios = conditional_crossover(cap)
    save_table(scenarios, "conditional_storage_scenarios.csv",
               "Country-sensitive conditional PV/storage/diesel scenarios. "
               "No row is an empirical country cost estimate.")
    summary = (scenarios.groupby(["autonomy_h", "pv_lcoe_usd_kwh",
                                  "diesel_base_lcoe_usd_kwh", "diesel_logistics_usd_kwh"])
               .agg(n_countries=("iso3", "nunique"),
                    n_cheaper=("cheaper_under_assumptions", "sum"),
                    share_cheaper=("cheaper_under_assumptions", "mean"),
                    median_system_lcoe=("system_lcoe_usd_kwh", "median"))
               .reset_index())
    save_table(summary, "conditional_storage_summary.csv",
               "Conditional crossover summary; share_cheaper is assumption-dependent.")
    bev = diesel_breakeven(cap)
    save_table(bev, "lcoe_breakeven_vs_diesel.csv",
               "One conditional crossover per solar country; not an empirical cost ranking.")
    save_table(pathway_table(), "storage_pathway_map.csv",
               "Storage pathway scenario map with corrected RTE and replacement-aware LCOS.")
    log(f"conditional scenarios: {len(scenarios)} rows; "
        f"base conditional cheaper share={bev['pv_cheaper'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
