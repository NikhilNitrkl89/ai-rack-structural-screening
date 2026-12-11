"""ACI 360R / Westergaard Analytical Slab-on-Ground (SOG) Concentrated Load Checks.

Implements classic Westergaard interior and edge flexural tensile stress equations
for plain (unreinforced / shrinkage-reinforced) concrete slabs on elastic Winkler
subgrades (Archetype A1: Raised Floor on Slab-on-Grade), alongside concrete
modulus of rupture f_r (ACI 318-19 §19.2.3) and ACI 360 safety factor checks.

All inputs and outputs are in SI units (mm, kN, MPa, MPa/m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .aci318_punching import PunchingShearResult, check_two_way_punching_shear


@dataclass(frozen=True)
class SogCheckResult:
    p_service_kn: float
    h_mm: float
    fc_mpa: float
    ec_mpa: float
    k_s_mpam: float
    radius_rel_stiffness_mm: float
    contact_radius_a_mm: float
    effective_radius_b_mm: float
    sigma_interior_mpa: float
    sigma_edge_mpa: float
    fr_mpa: float
    allowable_stress_mpa: float
    safety_factor_req: float
    dcr_interior_flexure: float
    dcr_edge_flexure: float
    punching: PunchingShearResult
    passes_interior: bool
    passes_edge: bool


def check_slab_on_grade_point_load(
    p_service_kn: float,
    contact_area_mm2: float,
    h_mm: float,
    fc_mpa: float = 28.0,
    k_s_mpam: float = 27.14,  # 100 pci = 27.14 MPa/m
    nu: float = 0.15,
    safety_factor: float = 1.7,
    load_factor_punching: float = 1.6,
    ec_mpa_override: float | None = None,
) -> SogCheckResult:
    """Evaluate ACI 360R / Westergaard flexural stress and punching shear on a ground slab.

    Args:
        p_service_kn: Unfactored (service) concentrated point load P (kN) — e.g., pedestal
            baseplate or rack foot load. (Westergaard/PCA SOG design uses working stress
            against f_r / FS.)
        contact_area_mm2: Loaded bearing area (mm^2), e.g., 100x100 mm pedestal baseplate.
        h_mm: Slab-on-grade thickness (mm).
        fc_mpa: Concrete compressive strength f'_c (MPa).
        k_s_mpam: Modulus of subgrade reaction k_s (MPa/m = 10^-3 N/mm^3).
        nu: Concrete Poisson's ratio (standard 0.15).
        safety_factor: ACI 360R required working-stress safety factor (typically 1.7–2.0).
        load_factor_punching: LRFD load factor for two-way punching shear verification.
        ec_mpa_override: Optional explicit concrete Young's modulus E_c (MPa);
            defaults to ACI 318-19 §19.2.2.1.b (4700 * sqrt(fc_mpa)).
    """
    if p_service_kn < 0 or contact_area_mm2 <= 0 or h_mm <= 0 or fc_mpa <= 0 or k_s_mpam <= 0:
        raise ValueError("Invalid slab-on-grade inputs.")

    ec_mpa = ec_mpa_override if ec_mpa_override is not None else 4700.0 * math.sqrt(fc_mpa)
    k_n_mm3 = k_s_mpam / 1000.0  # MPa/m = N/mm^2 per 1000 mm -> N/mm^3

    # Radius of relative stiffness l (mm)
    ell = ((ec_mpa * (h_mm**3)) / (12.0 * (1.0 - nu**2) * k_n_mm3)) ** 0.25

    # Equivalent contact radius a and Westergaard adjusted radius b (mm)
    a = math.sqrt(contact_area_mm2 / math.pi)
    if a < 1.724 * h_mm:
        b = math.sqrt(1.6 * a**2 + h_mm**2) - 0.675 * h_mm
    else:
        b = a

    p_n = p_service_kn * 1000.0

    # Westergaard (1926 / 1948) interior maximum tensile bending stress (MPa)
    sigma_i = (3.0 * (1.0 + nu) * p_n / (2.0 * math.pi * h_mm**2)) * (
        math.log(ell / b) + 0.6159
    )

    # Westergaard / ACI 360R edge tensile stress (free edge without dowel load transfer)
    sigma_e = (0.572 * p_n / (h_mm**2)) * (4.0 * math.log10(ell / b) + 0.359)

    # Modulus of rupture f_r = 0.62 * lambda * sqrt(f'_c) [ACI 318-19 §19.2.3.1]
    fr_mpa = 0.62 * math.sqrt(fc_mpa)
    allowable = fr_mpa / safety_factor

    dcr_i = sigma_i / allowable
    dcr_e = sigma_e / allowable

    # Two-way punching shear check (effective depth d ~ 0.75*h for plain/mid-depth mesh SOG)
    c_eq = math.sqrt(contact_area_mm2)
    punching = check_two_way_punching_shear(
        vu_kn=load_factor_punching * p_service_kn,
        c1_mm=c_eq,
        c2_mm=c_eq,
        d_mm=0.75 * h_mm,
        fc_mpa=fc_mpa,
        location="interior",
    )

    return SogCheckResult(
        p_service_kn=p_service_kn,
        h_mm=h_mm,
        fc_mpa=fc_mpa,
        ec_mpa=ec_mpa,
        k_s_mpam=k_s_mpam,
        radius_rel_stiffness_mm=ell,
        contact_radius_a_mm=a,
        effective_radius_b_mm=b,
        sigma_interior_mpa=sigma_i,
        sigma_edge_mpa=sigma_e,
        fr_mpa=fr_mpa,
        allowable_stress_mpa=allowable,
        safety_factor_req=safety_factor,
        dcr_interior_flexure=dcr_i,
        dcr_edge_flexure=dcr_e,
        punching=punching,
        passes_interior=(dcr_i <= 1.0) and punching.passes,
        passes_edge=(dcr_e <= 1.0) and punching.passes,
    )
