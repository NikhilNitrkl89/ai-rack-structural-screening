"""ASCE 7-22 Chapter 13 Nonstructural Component Seismic Demand & Overturning.

Implements:
- Eq. 13.3-1: F_p = 0.4 * S_DS * I_p * W_p * (H_f / R_mu) * (C_AR / R_po)
- Eq. 13.3-2 / 13.3-3: Upper bound 1.6*S_DS*I_p*W_p and lower bound 0.3*S_DS*I_p*W_p
- Eq. 13.3-4 / 13.3-5: Height amplification factor H_f (known or unknown T_a)
- Eq. 13.3-6: Structure ductility reduction factor R_mu = max(1.3, sqrt(1.1*R/(I_e*Omega_0)))
  (with R_mu = 1.0 at/below grade plane per §13.3.1.2)
- ASCE 7-22 §2.3.6 LRFD seismic load combinations including E_v = 0.2*S_DS*D and
  nonstructural overstrength factor Omega_0p for non-ductile concrete anchorage
- Rack overturning reactions (compression & tension/uplift at 4-foot or rail bases)
- Side-by-side legacy ASCE 7-16 Eq. 13.3-1 comparison helper
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import G_ACCEL


@dataclass(frozen=True)
class SeismicForceResult:
    s_ds: float
    z_over_h: float
    i_p: float
    w_p_kn: float
    h_f: float
    r_mu: float
    c_ar: float
    r_po: float
    omega_0p: float
    fp_raw_kn: float
    fp_min_kn: float
    fp_max_kn: float
    fp_kn: float
    fp_over_wp: float
    fp_overstrength_kn: float
    ev_kn: float
    bound_status: str  # "min_governed", "within_bounds", "max_governed"


@dataclass(frozen=True)
class RackOverturningResult:
    mass_kg: float
    weight_kn: float
    fp_kn: float
    fp_overstrength_kn: float
    # Seismic load combos (per rack, governing direction = narrowest footprint dim)
    governing_width_mm: float
    cg_height_mm: float
    # Maximum compression per foot (4 feet total; 2 feet on compression edge)
    p_foot_gravity_lrfd_kn: float       # 1.2D + 1.6L -> 1.4D or 1.2D+1.6L_eq
    p_foot_seismic_comp_kn: float       # (1.2 + 0.2*S_DS)*D + E_h
    # Maximum uplift tension on tension-side anchor group (2 feet / edge total & per foot)
    t_edge_nominal_kn: float            # (0.9 - 0.2*S_DS)*D vs E_h
    t_edge_overstrength_kn: float       # (0.9 - 0.2*S_DS)*D vs Omega_0p*E_h (ACI 318 Ch. 17)
    t_foot_overstrength_kn: float       # per tension-side corner foot (half of tension edge)
    v_total_overstrength_kn: float      # total base shear with Omega_0p
    v_foot_overstrength_kn: float       # shear per corner anchor group (1/4 of total)


def height_factor_hf(z_over_h: float, t_a_sec: float | None = None) -> float:
    """ASCE 7-22 §13.3.1.1 Eq. 13.3-4 (T_a known) and Eq. 13.3-5 (T_a unknown)."""
    if z_over_h <= 0.0:
        return 1.0
    zh = min(1.0, z_over_h)
    if t_a_sec is None:
        # Eq. 13.3-5
        return 1.0 + 2.5 * zh
    if t_a_sec <= 0.0:
        raise ValueError("Fundamental period t_a_sec must be positive.")
    a1 = min(1.0 / t_a_sec, 2.5)
    a2 = max(1.0 - (0.4 / t_a_sec) ** 2, 0.0)
    # Eq. 13.3-4
    return 1.0 + a1 * zh + a2 * (zh**10)


def structure_ductility_rmu(
    z_over_h: float,
    r_building: float | None = None,
    i_e: float = 1.0,
    omega_0: float = 2.5,
) -> float:
    """ASCE 7-22 §13.3.1.2 Eq. 13.3-6 structure ductility reduction factor R_mu.

    At or below grade plane (z/h <= 0): R_mu = 1.0.
    Above grade plane: R_mu = max(1.3, sqrt(1.1 * R / (I_e * Omega_0))) when
    building SFRS parameters are known, or conservative default 1.3 when unknown.
    """
    if z_over_h <= 0.0:
        return 1.0
    if r_building is None:
        return 1.3
    if r_building <= 0 or i_e <= 0 or omega_0 <= 0:
        raise ValueError("SFRS parameters R, I_e, Omega_0 must be positive.")
    return max(1.3, math.sqrt((1.1 * r_building) / (i_e * omega_0)))


def compute_asce7_22_fp(
    w_p_kn: float,
    s_ds: float,
    z_over_h: float,
    c_ar: float,
    r_po: float,
    i_p: float = 1.0,
    omega_0p: float = 2.0,
    t_a_sec: float | None = None,
    r_building: float | None = None,
    i_e: float = 1.0,
    omega_0_building: float = 2.5,
) -> SeismicForceResult:
    """Compute ASCE 7-22 Chapter 13 horizontal seismic design force F_p (kN)."""
    if w_p_kn < 0 or s_ds < 0 or c_ar <= 0 or r_po <= 0 or i_p <= 0:
        raise ValueError("Invalid seismic input parameters.")

    h_f = height_factor_hf(z_over_h, t_a_sec)
    r_mu = structure_ductility_rmu(z_over_h, r_building, i_e, omega_0_building)

    fp_raw = 0.4 * s_ds * i_p * w_p_kn * (h_f / r_mu) * (c_ar / r_po)
    fp_min = 0.3 * s_ds * i_p * w_p_kn
    fp_max = 1.6 * s_ds * i_p * w_p_kn

    if fp_raw < fp_min:
        fp = fp_min
        status = "min_governed"
    elif fp_raw > fp_max:
        fp = fp_max
        status = "max_governed"
    else:
        fp = fp_raw
        status = "within_bounds"

    # ASCE 7-22 §13.4.2.1: overstrength seismic force for non-ductile concrete anchorage
    # Need not exceed Omega_0p * F_p (and max cap per §13.3.1 where applicable)
    fp_os = omega_0p * fp
    ev = 0.2 * s_ds * w_p_kn

    return SeismicForceResult(
        s_ds=s_ds,
        z_over_h=z_over_h,
        i_p=i_p,
        w_p_kn=w_p_kn,
        h_f=h_f,
        r_mu=r_mu,
        c_ar=c_ar,
        r_po=r_po,
        omega_0p=omega_0p,
        fp_raw_kn=fp_raw,
        fp_min_kn=fp_min,
        fp_max_kn=fp_max,
        fp_kn=fp,
        fp_over_wp=(fp / w_p_kn) if w_p_kn > 0 else 0.0,
        fp_overstrength_kn=fp_os,
        ev_kn=ev,
        bound_status=status,
    )


def compute_asce7_16_fp(
    w_p_kn: float,
    s_ds: float,
    z_over_h: float,
    a_p: float,
    r_p: float,
    i_p: float = 1.0,
) -> float:
    """Legacy ASCE 7-16 Eq. 13.3-1 horizontal seismic force F_p (kN) for comparison."""
    zh = max(0.0, min(1.0, z_over_h))
    fp_raw = (0.4 * a_p * s_ds * w_p_kn / (r_p / i_p)) * (1.0 + 2.0 * zh)
    fp_min = 0.3 * s_ds * i_p * w_p_kn
    fp_max = 1.6 * s_ds * i_p * w_p_kn
    return max(fp_min, min(fp_max, fp_raw))


def compute_rack_overturning(
    mass_kg: float,
    width_mm: float,
    depth_mm: float,
    cg_height_mm: float,
    s_ds: float,
    z_over_h: float,
    c_ar: float = 1.0,
    r_po: float = 2.0,
    i_p: float = 1.0,
    omega_0p: float = 2.0,
    t_a_sec: float | None = None,
    r_building: float | None = None,
    foot_inset_mm: float = 40.0,
    live_load_factor: float = 1.6,
) -> RackOverturningResult:
    """Compute governing gravity & seismic overturning reactions for a 4-foot AI rack.

    Assumes overturning occurs about the narrower base footprint dimension
    (lever arm = min(width, depth) - 2*foot_inset), with 2 feet on the
    compression edge and 2 feet/anchors on the tension edge.
    """
    w_kn = mass_kg * G_ACCEL / 1000.0
    seis = compute_asce7_22_fp(
        w_p_kn=w_kn,
        s_ds=s_ds,
        z_over_h=z_over_h,
        c_ar=c_ar,
        r_po=r_po,
        i_p=i_p,
        omega_0p=omega_0p,
        t_a_sec=t_a_sec,
        r_building=r_building,
    )

    b_eff = min(width_mm, depth_mm) - 2.0 * foot_inset_mm
    if b_eff <= 0:
        raise ValueError("Effective foot spacing must be positive.")

    # Gravity LRFD per foot (equipment treated as live load 1.6L for floor elements,
    # and dead/operating weight W_p in seismic combos per ASCE 7 §2.3.6)
    p_foot_grav = (live_load_factor * w_kn) / 4.0

    # Seismic compression combo: (1.2 + 0.2*S_DS)*W_p + F_p overturning
    w_comp = (1.2 + 0.2 * s_ds) * w_kn
    # Reaction on compression edge (2 feet): W_comp/2 + F_p * h_cg / b_eff
    r_comp_edge = 0.5 * w_comp + (seis.fp_kn * cg_height_mm) / b_eff
    p_foot_seis_comp = 0.5 * r_comp_edge

    # Seismic uplift/overturning combo: (0.9 - 0.2*S_DS)*W_p resisting F_p * h_cg
    w_uplift = max(0.0, (0.9 - 0.2 * s_ds) * w_kn)
    m_resist = w_uplift * (0.5 * b_eff)

    t_edge_nom = max(0.0, (seis.fp_kn * cg_height_mm - m_resist) / b_eff)
    t_edge_os = max(0.0, (seis.fp_overstrength_kn * cg_height_mm - m_resist) / b_eff)

    return RackOverturningResult(
        mass_kg=mass_kg,
        weight_kn=w_kn,
        fp_kn=seis.fp_kn,
        fp_overstrength_kn=seis.fp_overstrength_kn,
        governing_width_mm=b_eff,
        cg_height_mm=cg_height_mm,
        p_foot_gravity_lrfd_kn=p_foot_grav,
        p_foot_seismic_comp_kn=p_foot_seis_comp,
        t_edge_nominal_kn=t_edge_nom,
        t_edge_overstrength_kn=t_edge_os,
        t_foot_overstrength_kn=0.5 * t_edge_os,
        v_total_overstrength_kn=seis.fp_overstrength_kn,
        v_foot_overstrength_kn=0.25 * seis.fp_overstrength_kn,
    )
