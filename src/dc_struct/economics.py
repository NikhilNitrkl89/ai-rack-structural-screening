"""Apples-to-Apples Techno-Economic DCF / NPV per MW Model & SALib Sobol Sensitivity.

Compares legacy data center structural + liquid-cooling retrofits (R0–R5) against
greenfield AI liquid-cooled data center construction on a normalized per-MW basis:
- Monthly discounted cash flow (DCF) over a 12-year evaluation horizon
- Explicit Time-to-Revenue Advantage (Delta_T = T_greenfield - T_retrofit)
- Apples-to-apples MEP / liquid-cooling upgrade CapEx included in retrofit baseline
- Legacy PUE overhead energy penalty vs. greenfield liquid-cooled PUE
- Lost rack capacity / derating penalty (R0)
- Monte Carlo Latin Hypercube Sampling (LHS) and SALib Sobol variance decomposition
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EconomicParams:
    horizon_years: int = 12
    wacc_annual: float = 0.10                 # 10% baseline discount rate
    lease_rate_usd_kw_mo: float = 204.0       # Mid-2026 U.S. wholesale colo avg (~$204/kW/mo)
    opex_nonpower_usd_kw_mo: float = 26.0     # Staffing, maintenance, insurance, property tax
    elec_rate_usd_kwh: float = 0.085          # Industrial power rate for PUE overhead delta
    # Greenfield AI liquid-cooled baseline (Turner & Townsend 2026-27: $14-16M/MW)
    greenfield_capex_m_per_mw: float = 15.0
    greenfield_schedule_months: float = 30.0  # Permitting + utility interconnection + build
    greenfield_pue: float = 1.18
    # Legacy retrofit shared baseline (existing shell + existing grid interconnect)
    retrofit_mep_capex_m_per_mw: float = 6.5  # Liquid cooling (CDUs, loops, chillers) + busway/UPS delta
    retrofit_mep_schedule_months: float = 8.0 # Base MEP fit-out duration (overlaps partially with struct)
    retrofit_pue_penalty: float = 0.08        # Legacy facility PUE = 1.26 vs 1.18 greenfield
    # Option-specific structural inputs
    struct_capex_usd_per_kw: float = 73.0     # e.g., R3 ~$9.5k / 130 kW = $73/kW ($0.073M/MW)
    struct_schedule_months: float = 2.0       # Incremental structural critical-path months
    deployable_fraction: float = 1.0          # 1.0 = full MW deployed; <1.0 = derated (R0)
    # Refresh / rack weight growth penalty (future structural re-work probability/cost)
    future_refresh_penalty_m_per_mw: float = 0.0


def _npv_monthly_dcf(
    total_capex_m: float,
    schedule_months: float,
    deployed_mw: float,
    lease_usd_kw_mo: float,
    opex_nonpower_usd_kw_mo: float,
    pue: float,
    elec_usd_kwh: float,
    wacc_annual: float,
    horizon_years: int,
    refresh_capex_yr6_m: float = 0.0,
) -> float:
    """Compute NPV ($M) for a 1.0 MW target facility slot using monthly discounting."""
    n_months = horizon_years * 12
    r_m = (1.0 + wacc_annual) ** (1.0 / 12.0) - 1.0
    t_build = max(1, int(round(schedule_months)))

    # Spread CapEx evenly across construction/retrofit window (S-curve approximation)
    cf = np.zeros(n_months + 1, dtype=float)
    capex_per_mo = total_capex_m / t_build
    for m in range(1, min(t_build, n_months) + 1):
        cf[m] -= capex_per_mo

    # Monthly operating net cash flow once online (deployed_mw * 1000 kW)
    # Operator pays non-power OpEx + PUE overhead electricity [(PUE - 1) * IT_kW * 730 h * rate]
    # (IT server electricity is passed through to tenant in wholesale colocation leases)
    deployed_kw = deployed_mw * 1000.0
    monthly_rev_m = (deployed_kw * lease_usd_kw_mo) / 1.0e6
    monthly_nonpower_m = (deployed_kw * opex_nonpower_usd_kw_mo) / 1.0e6
    monthly_pue_power_m = (deployed_kw * (pue - 1.0) * 730.0 * elec_usd_kwh) / 1.0e6
    net_monthly_m = monthly_rev_m - monthly_nonpower_m - monthly_pue_power_m

    for m in range(t_build + 1, n_months + 1):
        cf[m] += net_monthly_m

    # Optional mid-life (Year 6) refresh structural penalty if rack weights outgrow floor
    yr6_mo = min(n_months, t_build + 60)
    if refresh_capex_yr6_m > 0.0 and yr6_mo <= n_months:
        cf[yr6_mo] -= refresh_capex_yr6_m

    months = np.arange(n_months + 1, dtype=float)
    discount_factors = (1.0 + r_m) ** (-months)
    return float(np.sum(cf * discount_factors))


def evaluate_npv_comparison(params: EconomicParams) -> dict[str, float]:
    """Return NPV ($M per target MW) for Greenfield, Retrofit, and Delta_NPV (Retrofit - Greenfield)."""
    npv_green = _npv_monthly_dcf(
        total_capex_m=params.greenfield_capex_m_per_mw,
        schedule_months=params.greenfield_schedule_months,
        deployed_mw=1.0,
        lease_usd_kw_mo=params.lease_rate_usd_kw_mo,
        opex_nonpower_usd_kw_mo=params.opex_nonpower_usd_kw_mo,
        pue=params.greenfield_pue,
        elec_usd_kwh=params.elec_rate_usd_kwh,
        wacc_annual=params.wacc_annual,
        horizon_years=params.horizon_years,
    )

    # Retrofit total CapEx per target MW:
    # Structural CapEx scales with target slots; MEP scales 70% with deployed MW + 30% fixed hall plant
    struct_capex_m = params.struct_capex_usd_per_kw / 1000.0
    mep_capex_m = params.retrofit_mep_capex_m_per_mw * (0.30 + 0.70 * params.deployable_fraction)
    # Critical-path schedule: structural work partially overlaps MEP procurement (50% overlap)
    retrofit_sched = params.retrofit_mep_schedule_months + 0.5 * params.struct_schedule_months

    npv_retro = _npv_monthly_dcf(
        total_capex_m=mep_capex_m + struct_capex_m,
        schedule_months=retrofit_sched,
        deployed_mw=params.deployable_fraction,
        lease_usd_kw_mo=params.lease_rate_usd_kw_mo,
        opex_nonpower_usd_kw_mo=params.opex_nonpower_usd_kw_mo,
        pue=params.greenfield_pue + params.retrofit_pue_penalty,
        elec_usd_kwh=params.elec_rate_usd_kwh,
        wacc_annual=params.wacc_annual,
        horizon_years=params.horizon_years,
        refresh_capex_yr6_m=params.future_refresh_penalty_m_per_mw,
    )

    return {
        "npv_greenfield_m_per_mw": npv_green,
        "npv_retrofit_m_per_mw": npv_retro,
        "delta_npv_m_per_mw": npv_retro - npv_green,
        "retrofit_total_capex_m_per_mw": mep_capex_m + struct_capex_m,
        "retrofit_schedule_months": retrofit_sched,
        "time_to_revenue_adv_months": params.greenfield_schedule_months - retrofit_sched,
    }
