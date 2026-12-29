"""17_storage_uncertainty.py — conditional storage scenarios and physical MILP.

The MILP uses separate charge/discharge efficiencies, explicit non-negative
SOC, cyclic energy conservation, charging cost, battery replacements, O&M,
off-grid PV capex and diesel logistics.  Outputs are conditional engineering
scenarios, not empirical country cost rankings.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from common import DATA_RAW, ensure_dirs, load_authoritative_capacity, log, save_table

DIESEL_EMISSION_TCO2_PER_MWH = 0.8
DIESEL_LCOE_SCENARIOS = (0.40, 0.55, 0.90)
DISCOUNT_RATE = 0.07
PLANT_LIFE = 25
OFFGRID_PV_LCOE_SCENARIOS = (0.10, 0.15, 0.20, 0.30)
OFFGRID_PV_CAPEX_USD_KW = 1800.0
PV_OM_RATE = 0.02
ETA_CHARGE = 0.96
ETA_DISCHARGE = 0.96
BATTERY_OM_USD_KWH_YR = 4.0
CHARGING_COST_USD_KWH = 0.03
DIESEL_LOGISTICS_SCENARIOS = (0.0, 0.05, 0.15)

N_HOUSEHOLDS = 500
LOAD_KW_PER_HOUSEHOLD_PEAK = 1.2
HOURS = 72


def synthetic_load():
    """Synthetic evening-peak load shape (8760 hours)."""
    t = np.arange(HOURS)
    daily = 0.35 + 0.65 * np.exp(-((t % 24 - 19) ** 2) / 18) \
        + 0.35 * np.exp(-((t % 24 - 8) ** 2) / 12)
    seasonal = 0.85 + 0.15 * np.sin(2 * np.pi * t / HOURS)
    base = LOAD_KW_PER_HOUSEHOLD_PEAK * N_HOUSEHOLDS * 0.28
    return base * daily * seasonal


def pv_profile(ghi_year: float = 1950.0):
    """PV output profile from annual GHI."""
    t = np.arange(HOURS)
    day = t % 24
    bell = np.where((day >= 6) & (day <= 18),
                    np.sin(np.pi * (day - 6) / 12), 0.0) ** 1.3
    return np.clip(bell * (ghi_year / 2000.0), 0, 0.95)


LOAD = synthetic_load()
PV_PROF = pv_profile()


def _crf(r: float, years: int) -> float:
    """Capital recovery factor."""
    return r / (1 - (1 + r) ** (-years))


def _battery_replacement_interval(storage_capex: float) -> float:
    """Battery replacement interval from cycle life."""
    cycle_years = 8000 / 300
    degradation_years = np.log(0.80) / np.log(1 - 0.02)
    return float(min(15.0, cycle_years, degradation_years))


def _annualized_battery_capex(storage_capex: float) -> float:
    """Annualised battery capex including replacements."""
    interval = _battery_replacement_interval(storage_capex)
    pv = 0.0
    year = 0.0
    while year < PLANT_LIFE:
        pv += storage_capex * (1 + DISCOUNT_RATE) ** (-year)
        year += interval
    return float(pv * _crf(DISCOUNT_RATE, PLANT_LIFE))


def scenario_breakeven() -> pd.DataFrame:
    """Representative conditional crossover grid across physical/cost drivers."""
    storage = importlib.import_module("06_storage")
    rows = []
    for ghi in (1200.0, 1800.0, 2400.0):
        pv_cf = float(np.clip(0.85 * ghi * 0.85 / 8760, 0.03, 0.30))
        energy_mwh = 1000.0 * 8760 * pv_cf  # normalized to 1 MW PV
        for autonomy in (6.0, 12.0, 24.0):
            storage_kwh = 1000.0 * autonomy * 0.7
            for pv_lcoe in OFFGRID_PV_LCOE_SCENARIOS:
                for capex in (196.0, 280.0, 364.0):
                    for charging in (0.0, 0.03, 0.08):
                        p = dict(storage.STORAGE_TECHS["Li-ion LFP"])
                        p["capex"] = capex
                        lcos = storage.lcos(
                            capex, p["charge_efficiency"], p["discharge_efficiency"],
                            p["cycles_per_year"], p["opex_kwh_yr"], charging,
                            replacement_interval=storage.replacement_interval_years(p),
                            annual_degradation=p["annual_degradation"])
                        system_lcoe = pv_lcoe + lcos * storage_kwh * p["cycles_per_year"] / (
                            energy_mwh * 1000)
                        for diesel in DIESEL_LCOE_SCENARIOS:
                            for logistics in DIESEL_LOGISTICS_SCENARIOS:
                                delivered = diesel + logistics
                                rows.append({
                                    "ghi_kwh_m2_yr": ghi, "pv_capacity_factor": pv_cf,
                                    "autonomy_h": autonomy, "pv_lcoe_usd_kwh": pv_lcoe,
                                    "storage_capex_usd_kwh": capex,
                                    "charging_cost_usd_kwh": charging,
                                    "storage_lcos_usd_kwh": lcos,
                                    "system_lcoe_usd_kwh": system_lcoe,
                                    "diesel_base_lcoe_usd_kwh": diesel,
                                    "diesel_logistics_usd_kwh": logistics,
                                    "diesel_delivered_lcoe_usd_kwh": delivered,
                                    "crossover_margin_usd_kwh": delivered - system_lcoe,
                                    "cheaper_under_assumptions": bool(system_lcoe < delivered),
                                    "evidence_status": "conditional_scenario",
                                })
    return pd.DataFrame(rows)


def carbon_overlay(df: pd.DataFrame) -> pd.DataFrame:
    """Carbon-emission overlay at the central scenario."""
    base = df[(df["ghi_kwh_m2_yr"] == 1800.0) & (df["autonomy_h"] == 6.0) &
              (df["pv_lcoe_usd_kwh"] == 0.15) & (df["storage_capex_usd_kwh"] == 280.0) &
              (df["charging_cost_usd_kwh"] == 0.03) &
              (df["diesel_base_lcoe_usd_kwh"] == 0.55) &
              (df["diesel_logistics_usd_kwh"] == 0.05)]
    system_lcoe = float(base["system_lcoe_usd_kwh"].iloc[0])
    rows = []
    for price in (0, 25, 50, 100):
        delivered = 0.55 + 0.05 + price * DIESEL_EMISSION_TCO2_PER_MWH / 1000
        rows.append({"carbon_price_usd_t": price,
                     "effective_diesel_lcoe": delivered,
                     "conditional_system_lcoe": system_lcoe,
                     "cheaper_under_assumptions": bool(system_lcoe < delivered)})
    return pd.DataFrame(rows)


def milp_island_sizing(diesel_lcoe: float = 0.55,
                       storage_capex: float = 280.0,
                       ghi_year: float = 1950.0,
                       diesel_logistics: float = 0.05,
                       charging_cost: float = CHARGING_COST_USD_KWH) -> dict:
    """Annualised-cost MILP with explicit SOC and separate efficiencies."""
    n = HOURS
    CH, DCH, DIE, S, Y, SOC = 2, 2 + n, 2 + 2 * n, 2 + 3 * n, 2 + 4 * n, 2 + 5 * n
    nv = 2 + 6 * n
    M_g = 2000.0
    pv_prof = pv_profile(ghi_year)
    replicate = 365.0 / (n / 24)
    crf = _crf(DISCOUNT_RATE, PLANT_LIFE)
    battery_annual_capex = _annualized_battery_capex(storage_capex)

    c = np.zeros(nv)
    c[0] = OFFGRID_PV_CAPEX_USD_KW * (crf + PV_OM_RATE)
    c[1] = battery_annual_capex + BATTERY_OM_USD_KWH_YR
    c[CH:CH + n] = charging_cost * replicate
    c[DIE:DIE + n] = (diesel_lcoe + diesel_logistics) * replicate
    c[S:S + n] = 5.0 * replicate

    constraints = []
    # AC energy balance: PV + discharged AC + diesel + unserved = load + AC charge.
    a = np.zeros((n, nv))
    for t in range(n):
        a[t, 0] = pv_prof[t]
        a[t, DCH + t] = ETA_DISCHARGE
        a[t, DIE + t] = 1.0
        a[t, S + t] = 1.0
        a[t, CH + t] = -1.0
    constraints.append(LinearConstraint(a, LOAD, LOAD))

    # SOC recursion with cyclic boundary: soc_t = soc_{t-1} + eta_c*c - d/eta_d.
    soc_rows = np.zeros((n, nv))
    for t in range(n):
        soc_rows[t, SOC + t] = 1.0
        soc_rows[t, CH + t] = -ETA_CHARGE
        soc_rows[t, DCH + t] = 1.0 / ETA_DISCHARGE
        if t == 0:
            soc_rows[t, SOC + n - 1] = -1.0
        else:
            soc_rows[t, SOC + t - 1] = -1.0
    constraints.append(LinearConstraint(soc_rows, 0, 0))

    # 0 <= SOC_t <= battery capacity.
    soc_cap = np.zeros((n, nv))
    for t in range(n):
        soc_cap[t, SOC + t] = 1.0
        soc_cap[t, 1] = -1.0
    constraints.append(LinearConstraint(soc_cap, -np.inf, 0))

    # C/2 charge and discharge limits.
    rate = np.zeros((2 * n, nv))
    for t in range(n):
        rate[t, CH + t] = 1.0
        rate[t, 1] = -0.5
        rate[n + t, DCH + t] = 1.0
        rate[n + t, 1] = -0.5
    constraints.append(LinearConstraint(rate, -np.inf, 0))

    # Diesel gated by binary.
    gate = np.zeros((n, nv))
    for t in range(n):
        gate[t, DIE + t] = 1.0
        gate[t, Y + t] = -M_g
    constraints.append(LinearConstraint(gate, -np.inf, 0))

    total_unserved = np.zeros(nv)
    total_unserved[S:S + n] = 1.0
    constraints.append(LinearConstraint(total_unserved, 0, 0.02 * LOAD.sum()))

    lb = np.zeros(nv)
    ub = np.concatenate([[5000, 20000], np.full(4 * n, M_g), np.ones(n), np.full(n, 20000)])
    integrality = np.concatenate([[0, 0], np.zeros(5 * n), np.ones(n)])
    res = milp(c=c, constraints=constraints, integrality=integrality,
               bounds=Bounds(lb, ub))
    if not res.success:
        return {"status": "infeasible", "message": res.message}
    x = res.x
    pv_kw, bat_kwh = x[0], x[1]
    charge, discharge, diesel, unserved, soc = x[CH:CH + n], x[DCH:DCH + n], x[DIE:DIE + n], x[S:S + n], x[SOC:SOC + n]
    balance = pv_prof * pv_kw + ETA_DISCHARGE * discharge + diesel + unserved - LOAD - charge
    soc_rhs = np.concatenate([[soc[-1]], soc[:-1]]) + ETA_CHARGE * charge - discharge / ETA_DISCHARGE
    diesel_mwh = diesel.sum() / 1000
    unserved_kwh = unserved.sum()
    served_annual_mwh = (LOAD.sum() - unserved_kwh) / 1000 * replicate
    pv_annual_mwh = float(np.sum(pv_prof * pv_kw) / 1000 * replicate)
    return {
        "status": "optimal", "pv_kw": float(pv_kw), "battery_kwh": float(bat_kwh),
        "storage_hours_of_peak_load": float(bat_kwh / LOAD.max()),
        "diesel_gen_mwh_annual": float(diesel_mwh * replicate),
        "LPSP": float(unserved_kwh / LOAD.sum()),
        "served_mwh_annual": float(served_annual_mwh),
        "annualised_cost_usd": float(res.fun),
        "system_lcoe_usd_kwh": float(res.fun / max(served_annual_mwh * 1000, 1)),
        "pv_share_of_generation": float(pv_annual_mwh / max(pv_annual_mwh + diesel_mwh * replicate, 1e-9)),
        "storage_kwh_per_pv_kw": float(bat_kwh / max(pv_kw, 1e-9)),
        "eta_charge": ETA_CHARGE, "eta_discharge": ETA_DISCHARGE,
        "round_trip_efficiency": ETA_CHARGE * ETA_DISCHARGE,
        "charging_cost_usd_kwh": charging_cost,
        "diesel_logistics_usd_kwh": diesel_logistics,
        "battery_replacement_interval_years": _battery_replacement_interval(storage_capex),
        "battery_annualized_capex_usd_kwh_yr": battery_annual_capex,
        "soc_min_kwh": float(soc.min()), "soc_max_kwh": float(soc.max()),
        "soc_capacity_violation_max_kwh": float(max(soc.max() - bat_kwh, 0)),
        "energy_balance_max_abs_kwh": float(np.max(np.abs(balance))),
        "soc_recursion_max_abs_kwh": float(np.max(np.abs(soc - soc_rhs))),
    }


def main() -> int:
    """Run the storage-uncertainty stage."""
    ensure_dirs()
    load_authoritative_capacity()  # validate the authority before any scenario
    grid = scenario_breakeven()
    save_table(grid, "breakeven_crossover.csv",
               "Conditional crossover grid across GHI, autonomy, off-grid PV cost, "
               "battery capex, charging cost, diesel price and logistics.")
    diesel_summary = (grid.groupby(["diesel_base_lcoe_usd_kwh", "diesel_logistics_usd_kwh"])
                      .agg(n_scenarios=("cheaper_under_assumptions", "size"),
                           n_cheaper=("cheaper_under_assumptions", "sum"),
                           share_cheaper=("cheaper_under_assumptions", "mean"))
                      .reset_index())
    save_table(diesel_summary, "breakeven_by_diesel_scenario.csv",
               "Conditional share of scenario cells where PV+storage is cheaper; not countries.")
    pv_summary = (grid.groupby(["autonomy_h", "pv_lcoe_usd_kwh", "diesel_base_lcoe_usd_kwh",
                                "diesel_logistics_usd_kwh"])
                  .agg(n_scenarios=("cheaper_under_assumptions", "size"),
                       n_cheaper=("cheaper_under_assumptions", "sum"),
                       share_cheaper=("cheaper_under_assumptions", "mean"))
                  .reset_index())
    save_table(pv_summary, "breakeven_by_pv_cost.csv",
               "Conditional crossover by off-grid PV LCOE, autonomy, diesel and logistics.")
    save_table(carbon_overlay(grid), "breakeven_carbon_overlay.csv",
               "Conditional carbon-price overlay on one explicit scenario.")

    rows = []
    for storage_capex in (1200.0, 280.0):
        for ghi in (1200.0, 1950.0, 2400.0):
            for diesel in (0.40, 0.90):
                for logistics in (0.0, 0.10):
                    out = milp_island_sizing(diesel, storage_capex, ghi, logistics)
                    out.update({"ghi_kwh_m2_yr": ghi,
                                "storage_capex_usd_kwh": storage_capex,
                                "diesel_base_lcoe_usd_kwh": diesel,
                                "scenario": f"battery={storage_capex}/GHI={ghi}/diesel={diesel}/logistics={logistics}",
                                "evidence_status": "conditional_engineering_scenario"})
                    rows.append(out)
    milp_df = pd.DataFrame(rows)
    save_table(milp_df, "island_microgrid_milp.csv",
               "Physical MILP scenarios with non-negative SOC, separate efficiencies, "
               "charging cost, replacements, O&M, off-grid PV capex and diesel logistics.")
    log(f"MILP scenarios={len(milp_df)}; max SOC violation="
        f"{milp_df['soc_capacity_violation_max_kwh'].max():.3e}; max balance residual="
        f"{milp_df['energy_balance_max_abs_kwh'].max():.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
