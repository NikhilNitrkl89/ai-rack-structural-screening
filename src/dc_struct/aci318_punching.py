"""ACI 318-19 Chapter 22 (§22.6) Two-Way Punching Shear Checks.

Implements nominal and design two-way shear strength of nonprestressed concrete
slabs and footings without shear reinforcement, including:
- Size-effect modification factor lambda_s (§22.5.5.1.3, Table 22.6.5.2)
- Three governing concrete shear stress equations (a), (b), (c) (Table 22.6.5.2)
- Interior, edge, and corner rectangular critical sections (§22.6.4.1)
- Eccentric shear transfer for unbalanced moment M_sc (§8.4.4.2, §22.6.5)

All inputs and outputs are in SI units (mm, N, kN, MPa, kN·m).
Empirical root-stress terms use exact US->SI conversion (`SQRT_PSI_TO_MPA = 0.083035`),
matching ACI 318-19 US Customary identically and ACI 318M-19 rounded `0.083` within 0.04%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .units import SQRT_PSI_TO_MPA

LocationType = Literal["interior", "edge", "corner"]

ALPHA_S_MAP: dict[LocationType, float] = {
    "interior": 40.0,
    "edge": 30.0,
    "corner": 20.0,
}

# ACI 318-19 §22.5.3.1 upper limit: sqrt(fc') <= 100 psi^0.5 (8.303 MPa^0.5)
MAX_SQRT_FC_MPA = 100.0 * SQRT_PSI_TO_MPA


@dataclass(frozen=True)
class PunchingShearResult:
    location: LocationType
    c1_mm: float
    c2_mm: float
    d_mm: float
    b1_mm: float
    b2_mm: float
    b_o_mm: float
    beta: float
    alpha_s: float
    lambda_s: float
    vc_a_mpa: float
    vc_b_mpa: float
    vc_c_mpa: float
    vc_mpa: float
    governing_eq: str
    phi: float
    vc_kn: float
    phi_vc_kn: float
    vu_direct_mpa: float
    gamma_v: float
    jc_mm4: float
    vu_moment_mpa: float
    vu_max_mpa: float
    phi_vc_mpa: float
    dcr: float
    passes: bool


def size_effect_factor_lambda_s(d_mm: float) -> float:
    """ACI 318-19 §22.5.5.1.3 size-effect factor lambda_s <= 1.0.

    US: sqrt(2 / (1 + d/10)) with d in inches.
    SI: sqrt(2 / (1 + d/254)) exact, or ACI 318M sqrt(2 / (1 + d/250)).
    Uses exact 254.0 mm (= 10 in) so d <= 254 mm yields lambda_s = 1.0,
    matching ACI 318-19 US Customary identically (within <0.5% of 250 mm).
    """
    if d_mm <= 0:
        raise ValueError("Effective depth d_mm must be positive.")
    return min(1.0, math.sqrt(2.0 / (1.0 + d_mm / 254.0)))


def check_two_way_punching_shear(
    vu_kn: float,
    c1_mm: float,
    c2_mm: float,
    d_mm: float,
    fc_mpa: float,
    location: LocationType = "interior",
    msc_knm: float = 0.0,
    lam: float = 1.0,
    phi: float = 0.75,
    apply_size_effect: bool = True,
) -> PunchingShearResult:
    """Evaluate ACI 318-19 §22.6 two-way punching shear (no shear reinforcement).

    Args:
        vu_kn: Factored shear force V_u (kN).
        c1_mm: Loaded area dimension parallel to moment direction M_sc (mm).
            For edge columns, c1 is perpendicular to the free edge.
        c2_mm: Loaded area dimension perpendicular to moment direction (mm).
            For edge columns, c2 is parallel to the free edge.
        d_mm: Average effective slab depth d (mm).
        fc_mpa: Specified concrete compressive strength f'_c (MPa).
        location: "interior", "edge", or "corner".
        msc_knm: Factored unbalanced moment M_sc transferred at connection (kN·m).
            Note: eccentric moment stress calculation currently implements exact
            interior rectangular critical section (§8.4.4.2).
        lam: Lightweight concrete modification factor (1.0 normal-weight, 0.75 all-lightweight).
        phi: Strength reduction factor for shear (0.75 per Table 21.2.1).
        apply_size_effect: True for ACI 318-19 (§22.6.5.2 includes lambda_s);
            set False only when comparing against legacy ACI 318-14.
    """
    if c1_mm <= 0 or c2_mm <= 0 or d_mm <= 0 or fc_mpa <= 0:
        raise ValueError("Geometric dimensions and concrete strength must be positive.")
    if location not in ALPHA_S_MAP:
        raise ValueError(f"Unsupported location: {location}")

    if location == "interior":
        b1 = c1_mm + d_mm
        b2 = c2_mm + d_mm
        b_o = 2.0 * (b1 + b2)
    elif location == "edge":
        b1 = c1_mm + 0.5 * d_mm
        b2 = c2_mm + d_mm
        b_o = 2.0 * b1 + b2
    else:  # corner
        b1 = c1_mm + 0.5 * d_mm
        b2 = c2_mm + 0.5 * d_mm
        b_o = b1 + b2

    beta = max(c1_mm, c2_mm) / min(c1_mm, c2_mm)
    alpha_s = ALPHA_S_MAP[location]
    lam_s = size_effect_factor_lambda_s(d_mm) if apply_size_effect else 1.0

    sqrt_fc = min(math.sqrt(fc_mpa), MAX_SQRT_FC_MPA)

    # ACI 318-19 Table 22.6.5.2 (a), (b), (c)
    vc_a = 4.0 * SQRT_PSI_TO_MPA * lam_s * lam * sqrt_fc
    vc_b = (2.0 + 4.0 / beta) * SQRT_PSI_TO_MPA * lam_s * lam * sqrt_fc
    vc_c = (2.0 + alpha_s * d_mm / b_o) * SQRT_PSI_TO_MPA * lam_s * lam * sqrt_fc

    eq_map = {"(a) 4*ls*l*sqrt(fc)": vc_a, "(b) (2+4/beta)": vc_b, "(c) (2+as*d/bo)": vc_c}
    governing_eq = min(eq_map, key=eq_map.get)  # type: ignore[arg-type]
    vc_mpa = eq_map[governing_eq]

    vc_kn = vc_mpa * b_o * d_mm / 1000.0
    phi_vc_kn = phi * vc_kn
    phi_vc_mpa = phi * vc_mpa

    vu_direct_mpa = (vu_kn * 1000.0) / (b_o * d_mm)

    gamma_v = 0.0
    jc_mm4 = 0.0
    vu_moment_mpa = 0.0
    if abs(msc_knm) > 0.0:
        if location != "interior":
            raise NotImplementedError(
                "Eccentric moment transfer M_sc is implemented for interior critical sections."
            )
        gamma_f = 1.0 / (1.0 + (2.0 / 3.0) * math.sqrt(b1 / b2))
        gamma_v = 1.0 - gamma_f
        # ACI 318-19 Commentary R8.4.4.2.3 interior rectangular critical section J_c
        jc_mm4 = (
            (d_mm * b1**3) / 6.0
            + (b1 * d_mm**3) / 6.0
            + (d_mm * b2 * b1**2) / 2.0
        )
        c_ab = 0.5 * b1
        vu_moment_mpa = (gamma_v * abs(msc_knm) * 1.0e6 * c_ab) / jc_mm4

    vu_max_mpa = vu_direct_mpa + vu_moment_mpa
    dcr = vu_max_mpa / phi_vc_mpa if phi_vc_mpa > 0 else float("inf")

    return PunchingShearResult(
        location=location,
        c1_mm=c1_mm,
        c2_mm=c2_mm,
        d_mm=d_mm,
        b1_mm=b1,
        b2_mm=b2,
        b_o_mm=b_o,
        beta=beta,
        alpha_s=alpha_s,
        lambda_s=lam_s,
        vc_a_mpa=vc_a,
        vc_b_mpa=vc_b,
        vc_c_mpa=vc_c,
        vc_mpa=vc_mpa,
        governing_eq=governing_eq,
        phi=phi,
        vc_kn=vc_kn,
        phi_vc_kn=phi_vc_kn,
        vu_direct_mpa=vu_direct_mpa,
        gamma_v=gamma_v,
        jc_mm4=jc_mm4,
        vu_moment_mpa=vu_moment_mpa,
        vu_max_mpa=vu_max_mpa,
        phi_vc_mpa=phi_vc_mpa,
        dcr=dcr,
        passes=dcr <= 1.0,
    )
