"""CISCA Raised Access Floor Panel, Rolling Load, & Pedestal Buckling Screening.

Provides analytical screening checks calibrated to CISCA / Tate ConCore product
performance tiers (1250, 1500, 2000, 2500 lb design ratings) alongside AISC 360
hollow-tube pedestal axial buckling + seismic shear-moment interaction and
baseplate adhesive vs. mechanical anchor checks.

Detailed 3D contact/stress distributions for panels, pedestals, and load-spreader
plinths are further refined via CalculiX/Gmsh FEA in Step 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import G_ACCEL, LB_TO_N


@dataclass(frozen=True)
class RaisedFloorTier:
    name: str
    concentrated_design_kn: float     # CISCA design load (permanent set <= 0.010 in)
    ultimate_load_kn: float           # Minimum ultimate concentrated load (SF >= 2.0)
    rolling_10_pass_kn: float         # CISCA 10-pass rolling wheel rating
    rolling_10000_pass_kn: float      # CISCA 10,000-pass rolling wheel rating
    pedestal_axial_rated_kn: float    # Manufacturer tested pedestal axial load
    pedestal_od_mm: float = 25.4      # Typical 1 in OD steel tube (or 31.75 mm heavy duty)
    pedestal_wall_mm: float = 2.0     # Tube wall thickness (mm)
    pedestal_fy_mpa: float = 250.0    # Cold-formed steel yield strength (MPa)
    pedestal_es_mpa: float = 200_000.0


# Published Tate ConCore bolted-stringer reference tiers (Step 1 literature anchors)
CONCORE_1250 = RaisedFloorTier(
    name="ConCore 1250 (Legacy Standard)",
    concentrated_design_kn=1250.0 * LB_TO_N / 1000.0,   # 5.56 kN
    ultimate_load_kn=2500.0 * LB_TO_N / 1000.0,         # 11.12 kN
    rolling_10_pass_kn=1000.0 * LB_TO_N / 1000.0,       # 4.45 kN
    rolling_10000_pass_kn=800.0 * LB_TO_N / 1000.0,     # 3.56 kN
    pedestal_axial_rated_kn=5000.0 * LB_TO_N / 1000.0,  # 22.24 kN
    pedestal_od_mm=22.2,                                 # 7/8 in tube
    pedestal_wall_mm=1.65,
)

CONCORE_2000 = RaisedFloorTier(
    name="ConCore 2000 (Heavy Data Center)",
    concentrated_design_kn=2000.0 * LB_TO_N / 1000.0,   # 8.90 kN
    ultimate_load_kn=4000.0 * LB_TO_N / 1000.0,         # 17.79 kN
    rolling_10_pass_kn=1500.0 * LB_TO_N / 1000.0,       # 6.67 kN
    rolling_10000_pass_kn=1200.0 * LB_TO_N / 1000.0,    # 5.34 kN
    pedestal_axial_rated_kn=6000.0 * LB_TO_N / 1000.0,  # 26.69 kN
    pedestal_od_mm=25.4,                                 # 1 in heavy tube
    pedestal_wall_mm=2.11,
)

CONCORE_2500 = RaisedFloorTier(
    name="ConCore 2500 (Extra Heavy Duty)",
    concentrated_design_kn=2500.0 * LB_TO_N / 1000.0,   # 11.12 kN
    ultimate_load_kn=5000.0 * LB_TO_N / 1000.0,         # 22.24 kN
    rolling_10_pass_kn=2000.0 * LB_TO_N / 1000.0,       # 8.90 kN
    rolling_10000_pass_kn=1500.0 * LB_TO_N / 1000.0,    # 6.67 kN
    pedestal_axial_rated_kn=6000.0 * LB_TO_N / 1000.0,  # 26.69 kN
    pedestal_od_mm=28.6,
    pedestal_wall_mm=2.41,
)


@dataclass(frozen=True)
class AccessFloorScreeningResult:
    tier_name: str
    rack_mass_kg: float
    p_foot_service_kn: float
    p_caster_rolling_kn: float
    dcr_panel_static: float
    dcr_panel_rolling_10: float
    dcr_panel_rolling_10000: float
    pedestal_phi_pn_kn: float
    pedestal_slenderness_kl_r: float
    dcr_pedestal_axial: float
    dcr_pedestal_combined: float
    governing_mode: str
    passes_static: bool
    passes_rolling_10: bool


def pedestal_aisc_buckling_capacity(
    od_mm: float,
    wall_mm: float,
    height_mm: float,
    fy_mpa: float = 250.0,
    es_mpa: float = 200_000.0,
    k_eff: float = 1.2,
    phi_c: float = 0.90,
) -> tuple[float, float, float]:
    """AISC 360-22 Chapter E (Eq. E3-2 / E3-3) circular hollow tube pedestal buckling.

    Returns:
        (phi_pn_kn, kl_r, phi_mn_knm)
    """
    id_mm = od_mm - 2.0 * wall_mm
    if id_mm <= 0 or height_mm <= 0:
        raise ValueError("Invalid pedestal tube geometry.")

    area = 0.25 * math.pi * (od_mm**2 - id_mm**2)
    ix = (math.pi / 64.0) * (od_mm**4 - id_mm**4)
    r_g = math.sqrt(ix / area)
    kl_r = (k_eff * height_mm) / r_g

    fe_mpa = (math.pi**2 * es_mpa) / (kl_r**2)
    if (fy_mpa / fe_mpa) <= 2.25:
        fcr_mpa = (0.658 ** (fy_mpa / fe_mpa)) * fy_mpa
    else:
        fcr_mpa = 0.877 * fe_mpa

    phi_pn_kn = phi_c * fcr_mpa * area / 1000.0
    # Plastic section modulus Z of hollow circular tube
    z_mm3 = (od_mm**3 - id_mm**3) / 6.0
    phi_mn_knm = 0.90 * fy_mpa * z_mm3 / 1.0e6
    return phi_pn_kn, kl_r, phi_mn_knm


def screen_access_floor(
    tier: RaisedFloorTier,
    rack_mass_kg: float,
    pedestal_height_mm: float = 600.0,
    n_feet_per_panel_max: float = 1.0,
    pedestal_tributary_feet: float = 2.0,
    rolling_uneven_factor: float = 0.35,
    lateral_shear_per_pedestal_kn: float = 0.0,
    k_eff: float = 1.2,
    lrfd_load_factor: float = 1.6,
    plinth_load_spread_factor: float = 1.0,
) -> AccessFloorScreeningResult:
    """Analytical screening of a raised access floor under static, rolling, and seismic loads.

    Args:
        tier: RaisedFloorTier product specification.
        rack_mass_kg: Total rack operating mass (kg).
        pedestal_height_mm: Clear finished floor height (mm).
        n_feet_per_panel_max: Worst-case rack feet bearing on a single 600x600 mm panel
            (1.0 for standard 600x1200 mm rack aligned with grid; up to 2.0 if straddling!).
        pedestal_tributary_feet: Worst-case number of rack feet tributary to a single shared
            pedestal between adjacent racks in a dense row (typically 1.5–2.0).
        rolling_uneven_factor: Fraction of total rack weight carried by the heaviest caster
            on a slightly uneven floor during installation (0.33–0.40; 3-point bearing).
        lateral_shear_per_pedestal_kn: Factored seismic lateral shear carried by one pedestal (kN).
        k_eff: Effective buckling length factor (1.0 braced/bolted stringer, 1.2–2.0 unbraced).
        lrfd_load_factor: Gravity LRFD load factor on pedestal steel check.
        plinth_load_spread_factor: Factor <= 1.0 representing point-load reduction from a
            surface load-spreading plinth (1.0 = no plinth).
    """
    w_kn = rack_mass_kg * G_ACCEL / 1000.0
    p_foot_service = 0.25 * w_kn * plinth_load_spread_factor
    p_panel_demand = p_foot_service * n_feet_per_panel_max
    p_caster_rolling = w_kn * rolling_uneven_factor

    # CISCA ratings are service/working loads (with built-in >=2.0 ultimate SF)
    dcr_panel_static = p_panel_demand / tier.concentrated_design_kn
    dcr_roll_10 = p_caster_rolling / tier.rolling_10_pass_kn
    dcr_roll_10k = p_caster_rolling / tier.rolling_10000_pass_kn

    # Pedestal buckling & seismic cantilever/frame moment check (AISC 360 H1-1)
    phi_pn_aisc, kl_r, phi_mn_knm = pedestal_aisc_buckling_capacity(
        od_mm=tier.pedestal_od_mm,
        wall_mm=tier.pedestal_wall_mm,
        height_mm=pedestal_height_mm,
        fy_mpa=tier.pedestal_fy_mpa,
        es_mpa=tier.pedestal_es_mpa,
        k_eff=k_eff,
    )
    # Cap pedestal design strength by lesser of AISC tube buckling and manufacturer tested rating
    phi_pn_eff = min(phi_pn_aisc, 0.90 * tier.pedestal_axial_rated_kn)
    p_ped_u = lrfd_load_factor * (0.25 * w_kn) * pedestal_tributary_feet
    dcr_ped_axial = p_ped_u / phi_pn_eff

    # Combined axial + bending (H1-1a / H1-1b) for unbraced/semi-rigid pedestal under lateral shear
    m_ped_u_knm = lateral_shear_per_pedestal_kn * (0.5 * pedestal_height_mm / 1000.0)
    if dcr_ped_axial >= 0.2:
        dcr_ped_comb = dcr_ped_axial + (8.0 / 9.0) * (m_ped_u_knm / phi_mn_knm)
    else:
        dcr_ped_comb = 0.5 * dcr_ped_axial + (m_ped_u_knm / phi_mn_knm)

    modes = {
        "panel_concentrated_static": dcr_panel_static,
        "panel_rolling_10_pass": dcr_roll_10,
        "pedestal_combined_buckling": dcr_ped_comb,
    }
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]

    return AccessFloorScreeningResult(
        tier_name=tier.name,
        rack_mass_kg=rack_mass_kg,
        p_foot_service_kn=p_foot_service,
        p_caster_rolling_kn=p_caster_rolling,
        dcr_panel_static=dcr_panel_static,
        dcr_panel_rolling_10=dcr_roll_10,
        dcr_panel_rolling_10000=dcr_roll_10k,
        pedestal_phi_pn_kn=phi_pn_eff,
        pedestal_slenderness_kl_r=kl_r,
        dcr_pedestal_axial=dcr_ped_axial,
        dcr_pedestal_combined=dcr_ped_comb,
        governing_mode=gov_mode,
        passes_static=(dcr_panel_static <= 1.0) and (dcr_ped_comb <= 1.0),
        passes_rolling_10=(dcr_roll_10 <= 1.0),
    )
