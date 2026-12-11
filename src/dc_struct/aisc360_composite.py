"""AISC 360-22 Chapter I Composite Steel Beam on Metal Deck Checks (Archetype A2b).

Implements positive flexural design strength (phi_b * M_n) of composite W-shape
steel beams supporting concrete slabs over formed steel deck (perpendicular ribs):
- Effective slab width b_eff (§I3.1a)
- Steel headed stud anchor nominal shear strength Q_n (Eq. I8-1, Table I8.2a R_g, R_p)
- Full and partial composite action plastic stress distribution (§I3.2a) with
  exact PNA location (in concrete slab, steel top flange, or steel web)
- Lower-bound transformed moment of inertia I_LB for live-load deflection (L/360)
- Web shear capacity phi_v * V_n (§G2.1)

All internal calculations in SI units (mm, N, kN, MPa, kN·m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WShapeSection:
    name: str
    d_mm: float      # Overall depth d
    bf_mm: float     # Flange width b_f
    tf_mm: float     # Flange thickness t_f
    tw_mm: float     # Web thickness t_w
    area_mm2: float  # Gross cross-sectional area A_s
    ix_mm4: float    # Strong-axis moment of inertia I_x
    zx_mm3: float    # Plastic section modulus Z_x
    fy_mpa: float = 345.0  # ASTM A992 (50 ksi = 344.74 MPa)
    es_mpa: float = 200_000.0


@dataclass(frozen=True)
class CompositeBeamSpec:
    steel: WShapeSection
    span_mm: float            # Simply supported beam span L (mm)
    beam_spacing_mm: float    # Center-to-center beam spacing s (mm)
    h_r_mm: float             # Metal deck rib height h_r (mm), e.g., 76.2 mm (3 in)
    t_c_mm: float             # Concrete thickness ABOVE top of deck ribs (mm), e.g., 82.5–115 mm
    fc_mpa: float = 27.6      # Concrete compressive strength f'_c (MPa)
    wc_kg_m3: float = 2320.0  # Concrete unit weight (normal ~2320, lightweight ~1840 kg/m^3)
    n_studs_half_span: int = 16   # Number of shear studs between max moment and zero moment
    stud_dia_mm: float = 19.05    # 3/4 in = 19.05 mm
    stud_fu_mpa: float = 448.0    # 65 ksi = 448.16 MPa
    r_g: float = 1.0              # AISC Table I8.2a group factor (1.0 for 1/rib, 0.85 for 2/rib)
    r_p: float = 0.75             # AISC Table I8.2a position factor (0.75 strong, 0.60 weak)
    phi_b: float = 0.90           # AISC 360-22 §I3.2a


@dataclass(frozen=True)
class CompositeBeamResult:
    b_eff_mm: float
    qn_single_kn: float
    sum_qn_kn: float
    c_concrete_max_kn: float
    c_steel_max_kn: float
    c_governing_kn: float
    composite_ratio: float
    pna_location: str
    a_concrete_mm: float
    mn_knm: float
    phi_mn_knm: float
    phi_vn_kn: float
    i_lb_mm4: float
    mu_knm: float
    vu_kn: float
    dcr_flexure: float
    dcr_shear: float
    passes: bool


def concrete_modulus_ec_mpa(fc_mpa: float, wc_kg_m3: float = 2320.0) -> float:
    """AISC 360-22 / ACI 318 concrete modulus E_c (MPa): 0.043 * w_c^1.5 * sqrt(f'_c)."""
    return 0.043 * (wc_kg_m3**1.5) * math.sqrt(fc_mpa)


def check_composite_beam(
    spec: CompositeBeamSpec,
    mu_knm: float,
    vu_kn: float = 0.0,
) -> CompositeBeamResult:
    """Evaluate AISC 360-22 Chapter I composite beam flexural & shear capacity."""
    st = spec.steel
    b_eff = min(spec.span_mm / 4.0, spec.beam_spacing_mm)

    # Stud shear strength Q_n (AISC 360-22 Eq. I8-1)
    a_sa = 0.25 * math.pi * (spec.stud_dia_mm**2)
    ec_mpa = concrete_modulus_ec_mpa(spec.fc_mpa, spec.wc_kg_m3)
    qn_conc_n = 0.5 * a_sa * math.sqrt(spec.fc_mpa * ec_mpa)
    qn_steel_n = spec.r_g * spec.r_p * a_sa * spec.stud_fu_mpa
    qn_single_kn = min(qn_conc_n, qn_steel_n) / 1000.0
    sum_qn_kn = spec.n_studs_half_span * qn_single_kn

    # Maximum horizontal compression force C (kN)
    c_conc_max = (0.85 * spec.fc_mpa * b_eff * spec.t_c_mm) / 1000.0
    c_steel_max = (st.area_mm2 * st.fy_mpa) / 1000.0
    c_gov = min(c_conc_max, c_steel_max, sum_qn_kn)
    comp_ratio = c_gov / min(c_conc_max, c_steel_max)

    # Concrete stress block depth a (mm) measured from top of slab
    a_conc = (c_gov * 1000.0) / (0.85 * spec.fc_mpa * b_eff)
    y_total_slab = spec.h_r_mm + spec.t_c_mm
    y_c_from_top_steel = y_total_slab - 0.5 * a_conc  # distance from top of steel to C resultant

    # Plastic neutral axis (PNA) & plastic moment M_n
    if c_gov >= c_steel_max - 1e-6:
        # PNA in concrete slab: entire steel section in tension
        pna_loc = "concrete_slab"
        # Lever arm from centroid of steel (d/2 below top of steel) to concrete compression centroid
        mn_knm = c_gov * (0.5 * st.d_mm + y_c_from_top_steel) / 1000.0
    else:
        # Part of steel section is in compression: C_s = (P_y - C) / 2
        c_s_kn = 0.5 * (c_steel_max - c_gov)
        p_flange_kn = (st.bf_mm * st.tf_mm * st.fy_mpa) / 1000.0

        if c_s_kn <= p_flange_kn:
            # PNA in top flange at depth y_pna below top of steel
            pna_loc = "steel_top_flange"
            y_pna = (c_s_kn * 1000.0) / (st.bf_mm * st.fy_mpa)
            # Take moments about top of steel:
            # Tension in entire steel = P_y at d/2 below top of steel (clockwise)
            # Subtract 2 * C_s at centroid y_pna/2 below top of steel (switches top strip from T to C)
            # Add C_gov at y_c_from_top_steel above top of steel
            mn_knm = (
                c_steel_max * (0.5 * st.d_mm)
                - 2.0 * c_s_kn * (0.5 * y_pna)
                + c_gov * y_c_from_top_steel
            ) / 1000.0
        else:
            # PNA in steel web (approximate fillet-free I-section equilibrium)
            pna_loc = "steel_web"
            c_web_kn = c_s_kn - p_flange_kn
            y_web = (c_web_kn * 1000.0) / (st.tw_mm * st.fy_mpa)
            y_pna = st.tf_mm + y_web
            # Moment of 2*C_s about top of steel
            m_cs_about_top = 2.0 * (
                p_flange_kn * (0.5 * st.tf_mm)
                + c_web_kn * (st.tf_mm + 0.5 * y_web)
            )
            mn_knm = (
                c_steel_max * (0.5 * st.d_mm)
                - m_cs_about_top
                + c_gov * y_c_from_top_steel
            ) / 1000.0

    phi_mn_knm = spec.phi_b * mn_knm

    # Lower-bound moment of inertia I_LB (AISC 360 Commentary C-I3.2)
    y_ena = (
        (st.area_mm2 * (0.5 * st.d_mm) + (c_gov * 1000.0 / st.fy_mpa) * (-y_c_from_top_steel))
        / (st.area_mm2 + (c_gov * 1000.0 / st.fy_mpa))
    )
    # y_ena is measured downward from top of steel; convert to distance from steel centroid
    a_c_eq = (c_gov * 1000.0) / st.fy_mpa
    i_lb = (
        st.ix_mm4
        + st.area_mm2 * ((0.5 * st.d_mm - y_ena) ** 2)
        + a_c_eq * ((y_c_from_top_steel + y_ena) ** 2)
    )

    # Steel web shear capacity (§G2.1, rolled W-shape C_v1 = 1.0, phi_v = 1.0 for h/tw <= 2.24*sqrt(E/Fy))
    phi_vn_kn = 1.0 * 0.6 * st.fy_mpa * (st.d_mm * st.tw_mm) / 1000.0

    dcr_flex = abs(mu_knm) / phi_mn_knm if phi_mn_knm > 0 else float("inf")
    dcr_shear = abs(vu_kn) / phi_vn_kn if phi_vn_kn > 0 else float("inf")

    return CompositeBeamResult(
        b_eff_mm=b_eff,
        qn_single_kn=qn_single_kn,
        sum_qn_kn=sum_qn_kn,
        c_concrete_max_kn=c_conc_max,
        c_steel_max_kn=c_steel_max,
        c_governing_kn=c_gov,
        composite_ratio=comp_ratio,
        pna_location=pna_loc,
        a_concrete_mm=a_conc,
        mn_knm=mn_knm,
        phi_mn_knm=phi_mn_knm,
        phi_vn_kn=phi_vn_kn,
        i_lb_mm4=i_lb,
        mu_knm=abs(mu_knm),
        vu_kn=abs(vu_kn),
        dcr_flexure=dcr_flex,
        dcr_shear=dcr_shear,
        passes=(dcr_flex <= 1.0) and (dcr_shear <= 1.0),
    )
