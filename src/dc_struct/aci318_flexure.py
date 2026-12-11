"""ACI 318-19 Chapter 22 (§22.2) & Chapter 7/8 RC Slab Flexural Strength.

Implements Whitney rectangular stress block flexural capacity for singly
reinforced concrete slab strips (per unit width or custom width), including:
- beta_1 per Table 22.2.2.4.3
- Net tensile strain epsilon_t and phi per Table 21.2.2 (ACI 318-19 updated
  tension-controlled limit epsilon_t >= epsilon_ty + 0.003)
- Minimum shrinkage/temperature reinforcement check per §24.4.3.2 / §7.6.1.1
"""

from __future__ import annotations

from dataclasses import dataclass

ES_MPA = 200_000.0  # Steel modulus of elasticity (MPa)
EPSILON_CU = 0.003  # Maximum concrete compression strain (§22.2.2.1)


@dataclass(frozen=True)
class SlabFlexureResult:
    b_mm: float
    h_mm: float
    d_mm: float
    as_mm2: float
    rho: float
    rho_min: float
    meets_min_steel: bool
    beta_1: float
    a_mm: float
    c_mm: float
    epsilon_ty: float
    epsilon_t: float
    phi: float
    mn_knm: float
    phi_mn_knm: float
    mu_knm: float
    dcr: float
    passes: bool


def beta_1_aci318(fc_mpa: float) -> float:
    """ACI 318-19 Table 22.2.2.4.3 stress block depth factor beta_1."""
    fc_28 = 27.579029  # 4000 psi exact
    step_7 = 6.894757  # 1000 psi exact
    if fc_mpa <= fc_28:
        return 0.85
    val = 0.85 - 0.05 * ((fc_mpa - fc_28) / step_7)
    return max(0.65, min(0.85, val))


def phi_flexure_aci318_19(epsilon_t: float, fy_mpa: float) -> float:
    """ACI 318-19 Table 21.2.2 strength reduction factor phi for flexure (tied/slab)."""
    eps_ty = fy_mpa / ES_MPA
    eps_tc = eps_ty + 0.003
    if epsilon_t >= eps_tc:
        return 0.90
    if epsilon_t <= eps_ty:
        return 0.65
    return 0.65 + 0.25 * (epsilon_t - eps_ty) / 0.003


def check_slab_flexure(
    mu_knm: float,
    b_mm: float,
    h_mm: float,
    d_mm: float,
    as_mm2: float,
    fc_mpa: float,
    fy_mpa: float = 420.0,
) -> SlabFlexureResult:
    """Evaluate ACI 318-19 flexural capacity of a singly reinforced concrete slab strip.

    Args:
        mu_knm: Factored bending moment demand M_u over strip width b_mm (kN·m).
        b_mm: Strip width (typically 1000 mm for per-meter check).
        h_mm: Overall slab thickness (mm).
        d_mm: Effective depth to centroid of tension reinforcement (mm).
        as_mm2: Area of tension steel within width b_mm (mm^2).
        fc_mpa: Concrete compressive strength f'_c (MPa).
        fy_mpa: Steel yield strength f_y (MPa).
    """
    if b_mm <= 0 or h_mm <= 0 or d_mm <= 0 or as_mm2 <= 0 or fc_mpa <= 0 or fy_mpa <= 0:
        raise ValueError("All geometric and material parameters must be positive.")

    beta_1 = beta_1_aci318(fc_mpa)
    a_mm = (as_mm2 * fy_mpa) / (0.85 * fc_mpa * b_mm)
    c_mm = a_mm / beta_1
    epsilon_ty = fy_mpa / ES_MPA
    epsilon_t = EPSILON_CU * (d_mm - c_mm) / c_mm
    phi = phi_flexure_aci318_19(epsilon_t, fy_mpa)

    mn_nmm = as_mm2 * fy_mpa * (d_mm - 0.5 * a_mm)
    mn_knm = mn_nmm / 1.0e6
    phi_mn_knm = phi * mn_knm

    # ACI 318-19 §7.6.1.1 / §24.4.3.2 minimum reinforcement for deformed bars
    rho = as_mm2 / (b_mm * h_mm)
    rho_min = max(0.0014, 0.0018 * 420.0 / fy_mpa) if fy_mpa > 420.0 else 0.0018
    meets_min_steel = rho >= rho_min

    dcr = abs(mu_knm) / phi_mn_knm if phi_mn_knm > 0 else float("inf")

    return SlabFlexureResult(
        b_mm=b_mm,
        h_mm=h_mm,
        d_mm=d_mm,
        as_mm2=as_mm2,
        rho=rho,
        rho_min=rho_min,
        meets_min_steel=meets_min_steel,
        beta_1=beta_1,
        a_mm=a_mm,
        c_mm=c_mm,
        epsilon_ty=epsilon_ty,
        epsilon_t=epsilon_t,
        phi=phi,
        mn_knm=mn_knm,
        phi_mn_knm=phi_mn_knm,
        mu_knm=abs(mu_knm),
        dcr=dcr,
        passes=(dcr <= 1.0) and meets_min_steel,
    )
