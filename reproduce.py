"""Generate the numerical results, tables, and vector figures in the ASCE manuscript."""

from dataclasses import replace
import csv
from math import hypot, pi, sqrt
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

SUPPLEMENT = Path(__file__).resolve().parent
SOURCE = SUPPLEMENT / "src"
if not SOURCE.exists():
    SOURCE = SUPPLEMENT.parents[2] / "src"
sys.path.insert(0, str(SOURCE))

from dc_struct.access_floor import CONCORE_1250, CONCORE_2000
from dc_struct.aci318_flexure import check_slab_flexure
from dc_struct.aci318_punching import check_two_way_punching_shear
from dc_struct.aci360_sog import check_slab_on_grade_point_load
from dc_struct.aisc360_composite import CompositeBeamSpec, WShapeSection, check_composite_beam
from dc_struct.asce7_seismic import compute_asce7_22_fp
from dc_struct.economics import EconomicParams, evaluate_npv_comparison
from dc_struct.units import G_ACCEL, IN2_TO_MM2, IN_TO_MM, KSI_TO_MPA

MASS = 1700.0
HEAVY_MASS = 2400.0
FRAME_MASS = 120.0
PANEL_MASS_ALLOWANCE = 50.0
FRAME_HEIGHT = 0.6
CG_ABOVE_RACK_BASE = 1.05
WHEEL_SHARE = 0.35
MEP_LOAD = 0.75
IT_AREA = 6 * 0.6 * 3.0
RC_BAY = 7.5
RC_COLUMN = 0.650
RC_DROP_WIDTH = 2.5
BEAM_SPAN = 9.0
BEAM_SPACING = 3.0
BEAM_DEAD = 4.5
W16X31 = WShapeSection(
    "W16x31", 15.9 * IN_TO_MM, 5.53 * IN_TO_MM, 0.440 * IN_TO_MM,
    0.275 * IN_TO_MM, 9.13 * IN2_TO_MM2, 375.0 * IN_TO_MM**4,
    54.0 * IN_TO_MM**3, 50.0 * KSI_TO_MPA,
)
COMPOSITE = CompositeBeamSpec(
    W16X31, BEAM_SPAN * 1000, BEAM_SPACING * 1000, 76.2, 89.0,
    n_studs_half_span=20, r_g=1.0, r_p=0.75,
)
LOWER_COMPOSITE = replace(COMPOSITE, r_g=0.85, r_p=0.60)

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


def weight(mass_kg):
    return mass_kg * G_ACCEL / 1000


def bay_load(mass_kg):
    return (5 * weight(mass_kg) + weight(1200.0)) / IT_AREA


def seismic(weight_kn, sds, above_grade, car, rpo, importance):
    component_ip, building_ie = importance
    return compute_asce7_22_fp(
        w_p_kn=weight_kn, s_ds=sds, z_over_h=0.6 if above_grade else 0.0,
        c_ar=car, r_po=rpo, i_p=component_ip, i_e=building_ie,
        t_a_sec=0.75, r_building=8.0, omega_0_building=3.0,
    ).fp_kn


def frame_demands(mass_kg, sds, importance):
    rack_weight = weight(mass_kg)
    frame_weight = weight(FRAME_MASS)
    # The computers row and the stiff-platform row have the same coefficients.
    # Include supported equipment in the platform weight and apply each share
    # of its horizontal force at the corresponding center of mass.
    rack_force = seismic(rack_weight, sds, True, 1.0, 1.5, importance)
    frame_force = seismic(frame_weight, sds, True, 1.0, 1.5, importance)
    force = rack_force + frame_force
    moment = rack_force * (CG_ABOVE_RACK_BASE + FRAME_HEIGHT) + frame_force * FRAME_HEIGHT / 2
    # 100/30 corner envelope with both axes of overturning resolved as axial couples.
    overturning_reaction = moment / (2 * 0.6) + 0.30 * moment / (2 * 1.2)
    gravity = rack_weight + frame_weight
    omega = 2.0  # Table 13.6-1 for the assumed overstrength anchorage path.
    uplift = max(0.0, omega * overturning_reaction - (0.9 - 0.2 * sds) * gravity / 4)
    compression = max((1.2 + 0.2 * sds) * gravity / 4 + omega * overturning_reaction,
                      (1.6 * rack_weight + 1.2 * frame_weight) / 4)
    return {
        "rack_force_kn": rack_force, "frame_force_kn": frame_force,
        "unamplified_base_moment_knm": moment, "corner_uplift_kn": uplift,
        "corner_compression_kn": compression,
        "equal_share_anchor_shear_kn": omega * hypot(force, 0.30 * force) / 4,
        "total_anchor_shear_kn": omega * hypot(force, 0.30 * force),
    }


def concrete_checks(mass_kg):
    rack_weight = weight(mass_kg)
    sog = check_slab_on_grade_point_load(
        0.5 * rack_weight, contact_area_mm2=100**2, h_mm=150, fc_mpa=28.0,
        k_s_mpam=27.14, safety_factor=1.7,
    )
    wu = 1.2 * 6.5 + 1.6 * (bay_load(mass_kg) + MEP_LOAD)
    inside = check_two_way_punching_shear(
        wu * (RC_BAY**2 - (RC_COLUMN + 0.335)**2),
        RC_COLUMN * 1000, RC_COLUMN * 1000, 335.0, 35.0,
    )
    outside = check_two_way_punching_shear(
        wu * (RC_BAY**2 - (RC_DROP_WIDTH + 0.212)**2),
        RC_DROP_WIDTH * 1000, RC_DROP_WIDTH * 1000, 212.0, 35.0,
    )
    # Regular interior strip and uniform gravity only. See cited ACI 318-14 DDM.
    moment = 0.35 * 0.60 * 2 * wu * (RC_BAY - RC_COLUMN)**2 / 8
    flexure = check_slab_flexure(moment, 1000.0, 250.0, 212.0, 1110.0, 35.0)
    return sog, inside, outside, flexure


def beam_checks(mass_kg):
    line_load = (1.2 * BEAM_DEAD + 1.6 * (bay_load(mass_kg) + MEP_LOAD)) * BEAM_SPACING
    demand = line_load * BEAM_SPAN**2 / 8
    shear = line_load * BEAM_SPAN / 2
    return check_composite_beam(COMPOSITE, demand, shear), check_composite_beam(LOWER_COMPOSITE, demand, shear)


def break_even_mep(lead_months):
    params = EconomicParams(greenfield_schedule_months=9 + lead_months)
    low = evaluate_npv_comparison(params)["delta_npv_m_per_mw"]
    high = evaluate_npv_comparison(replace(params, retrofit_mep_capex_m_per_mw=7.5))["delta_npv_m_per_mw"]
    return params.retrofit_mep_capex_m_per_mw + low / (low - high)


def screening_row(mass_kg):
    mass_weight = weight(mass_kg)
    sog, inside, outside, flex = concrete_checks(mass_kg)
    beam, lower = beam_checks(mass_kg)
    return {
        "rack_mass_kg": mass_kg,
        "footprint_kpa": mass_weight / 0.72,
        "rack_cdu_bay_average_kpa": bay_load(mass_kg),
        "bay_load_with_mep_kpa": bay_load(mass_kg) + MEP_LOAD,
        "equal_gravity_foot_kn": mass_weight / 4,
        "heavy_caster_kn": WHEEL_SHARE * mass_weight,
        "concore1250_rolling_ratio": WHEEL_SHARE * mass_weight / CONCORE_1250.rolling_10_pass_kn,
        "concore2000_rolling_ratio": WHEEL_SHARE * mass_weight / CONCORE_2000.rolling_10_pass_kn,
        "sog_interior_ratio": sog.dcr_interior_flexure, "sog_edge_ratio": sog.dcr_edge_flexure,
        "rc_inside_drop_ratio": inside.dcr, "rc_outside_drop_ratio": outside.dcr,
        "rc_positive_strip_ratio": flex.dcr,
        "composite_demand_knm": beam.mu_knm, "composite_lower_ratio": lower.dcr_flexure,
        "composite_reference_ratio": beam.dcr_flexure,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_load_paths(figures):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.55), layout="constrained")
    steel = "#173e61"
    floor = "#4d555d"
    concrete = "#dfe3e7"
    orange = "#a24719"

    def panel(ax, x, width):
        ax.add_patch(Rectangle((x, 2.1), width, 0.20, color=floor))

    def line(ax, x, y, width=1.4, color=floor):
        ax.plot(x, y, linewidth=width, color=color, solid_capstyle="butt")

    def leader(ax, label, xy, xytext, color=floor):
        ax.annotate(label, xy=xy, xytext=xytext, color=color, fontsize=8.5, va="center",
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": .8})

    def force(ax, tip, tail):
        ax.annotate("", xy=tip, xytext=tail,
                    arrowprops={"arrowstyle": "-|>", "color": orange, "linewidth": 1.5,
                                "mutation_scale": 12, "shrinkA": 0, "shrinkB": 0})

    for ax, title in zip(axes, ("(a) Rack on the installation route",
                                "(b) Rack on a separate support frame")):
        ax.set(xlim=(0, 10), ylim=(0, 8.7))
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.add_patch(Rectangle((0.35, 0.42), 9.3, 0.55, facecolor=concrete,
                               edgecolor=floor, linewidth=1))
        ax.add_patch(Rectangle((2.45, 2.9), 3.05, 4.75, facecolor="#eef3f7",
                               edgecolor=steel, linewidth=1.4))
        ax.text(3.98, 6.65, "Rack", color=steel, fontweight="bold", ha="center", fontsize=9)
        for shelf in (3.38, 3.90, 4.42, 4.94, 5.46, 5.98):
            line(ax, (2.78, 5.16), (shelf, shelf), width=0.6, color="#8c9fb0")

    route, fixed = axes
    route.text(5.0, 0.69, "Supporting slab", va="center", ha="center", fontsize=8.5)
    fixed.text(7.45, 0.69, "Supporting slab", va="center", ha="center", fontsize=8.5)
    for x in (0.35, 3.48, 6.61):
        panel(route, x, 3.04)
    for x in (0.42, 3.44, 6.56, 9.55):
        line(route, (x, x), (0.97, 2.10), width=2.7)
        line(route, (x - .17, x + .17), (1.00, 1.00))
    for x in (2.82, 5.02):
        line(route, (x, x), (2.65, 2.90), color=steel)
        route.add_patch(Circle((x, 2.56), 0.26, facecolor="white", edgecolor=steel, linewidth=1.4))
    force(route, (5.02, 2.31), (5.02, 3.15))
    leader(route, "Heaviest caster", (5.18, 2.58), (6.05, 3.56), orange)
    leader(route, "Access-floor panel", (7.65, 2.21), (6.05, 2.83))
    leader(route, "Pedestal", (6.56, 1.48), (7.18, 1.53))

    for x, width in ((0.35, 2.02), (2.88, 2.20), (5.59, 4.06)):
        panel(fixed, x, width)
    for x in (0.42, 3.46, 5.66, 9.55):
        line(fixed, (x, x), (0.97, 2.10), width=2.0)
    fixed.add_patch(Rectangle((2.35, 2.55), 3.25, 0.32, color=steel))
    for x in (2.62, 5.33):
        line(fixed, (x, x), (1.03, 2.70), width=5, color=steel)
        line(fixed, (x - .32, x + .32), (1.04, 1.04), width=3, color=steel)
        for offset in (-.23, .23):
            line(fixed, (x + offset, x + offset), (0.71, 1.10), width=1.1, color=steel)
    force(fixed, (3.98, 2.90), (3.98, 3.75))
    force(fixed, (6.63, 6.08), (5.10, 6.08))
    fixed.text(5.84, 6.45, "Seismic force", color=orange, fontsize=8.5, ha="left")
    leader(fixed, "Frame top beam", (5.50, 2.72), (6.0, 3.56), steel)
    leader(fixed, "Frame leg", (5.33, 1.83), (6.1, 2.83), steel)
    leader(fixed, "Baseplate\nand anchors", (5.53, 1.01), (6.35, 1.60), steel)

    fig.savefig(figures / "fig-01-load-paths.pdf")
    plt.close(fig)


def make_figures(figures, rows, economics):
    draw_load_paths(figures)
    fig, (rolling, beam) = plt.subplots(1, 2, figsize=(6.7, 3.35), layout="constrained")
    for ax, series, ylabel in (
        (rolling, (("concore1250_rolling_ratio", "ConCore 1250"),
                   ("concore2000_rolling_ratio", "ConCore 2000")), "Wheel demand / rating"),
        (beam, (("composite_lower_ratio", "Paired studs, unfavorable"),
                ("composite_reference_ratio", "Single stud, favorable")), "Beam flexural demand / strength"),
    ):
        for (key, label), style in zip(series, ["-", "--"]):
            ax.plot([row["rack_mass_kg"] / 1000 for row in rows], [row[key] for row in rows],
                    style, color="#173e61", linewidth=2, label=label)
        ax.set(xlabel="Rack operating mass (t)", ylabel=ylabel, xlim=(0.5, 3), ylim=(0, 2.5))
        ax.axhline(1.0, color="0.35", linestyle=":", linewidth=1)
        ax.grid(axis="y", color="0.88")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    rolling.set_title("(a) Installation, 35% wheel share", loc="left", fontsize=10)
    beam.set_title("(b) In-service, elevated deck", loc="left", fontsize=10)
    fig.savefig(figures / "fig-02-screening.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.3), layout="constrained")
    x = [row["retrofit_lead_months"] for row in economics]
    y = [row["break_even_mep_million_per_target_mw"] for row in economics]
    ax.fill_between(x, 4, y, alpha=0.12, color="#173e61")
    ax.plot(x, y, color="#173e61", linewidth=2, label="Equal 12-year present value")
    ax.scatter([21], [6.5], color="#173e61", s=36)
    ax.annotate("Base case", (21, 6.5), xytext=(9, 2), textcoords="offset points")
    ax.text(2, 17.6, "Greenfield advantage")
    ax.text(2, 9.0, "Retrofit advantage")
    ax.set(xlim=(0, 36), ylim=(4, 19), xlabel="Retrofit time-to-revenue advantage (months)",
           ylabel="Retrofit MEP cost ($M per target MW)")
    ax.grid(axis="y", color="0.86")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.savefig(figures / "fig-03-break-even.pdf")
    plt.close(fig)


def write_latex(path, mass_rows, seismic_rows, economics):
    first, last = mass_rows
    normal, critical = seismic_rows
    common, lower = beam_checks(MASS)
    demand_heavy, lower_heavy = beam_checks(HEAVY_MASS)
    existing_dead_moment = 1.2 * BEAM_DEAD * BEAM_SPACING * BEAM_SPAN**2 / 8
    added_moment = demand_heavy.mu_knm - existing_dead_moment
    added_shear = added_moment * 4 / BEAM_SPAN
    panel_1250 = CONCORE_1250.rolling_10_pass_kn * 1000
    crossing_low = (lower.phi_mn_knm - beam_checks(0)[0].mu_knm) / (
        (common.mu_knm - beam_checks(0)[0].mu_knm) / MASS
    )
    crossing_ref = (common.phi_mn_knm - beam_checks(0)[0].mu_knm) / (
        (common.mu_knm - beam_checks(0)[0].mu_knm) / MASS
    )
    pier = check_two_way_punching_shear(normal["corner_compression_kn"], 100, 100, 212, 35)
    macros = {
        "RackFootprint": (first["footprint_kpa"], 2), "RackBay": (first["rack_cdu_bay_average_kpa"], 2),
        "RackBayTotal": (first["bay_load_with_mep_kpa"], 2), "RackFoot": (first["equal_gravity_foot_kn"], 2),
        "RackWheel": (first["heavy_caster_kn"], 2), "WheelLimit": (panel_1250 / (WHEEL_SHARE * G_ACCEL), 0),
        "WheelLight": (panel_1250 / (0.25 * G_ACCEL), 0), "WheelHeavy": (panel_1250 / (0.40 * G_ACCEL), 0),
        "SogInterior": (first["sog_interior_ratio"], 2), "SogEdge": (first["sog_edge_ratio"], 2),
        "RcInside": (first["rc_inside_drop_ratio"], 3), "RcOutside": (first["rc_outside_drop_ratio"], 3),
        "RcFlex": (first["rc_positive_strip_ratio"], 3), "RcInsideUpper": (last["rc_inside_drop_ratio"], 3),
        "RcOuterUpper": (last["rc_outside_drop_ratio"], 3),
        "BeamDemand": (common.mu_knm, 1), "BeamReference": (common.phi_mn_knm, 1),
        "BeamLower": (lower.phi_mn_knm, 1), "BeamCrossReference": (crossing_ref, 0),
        "BeamCrossLower": (crossing_low, 0), "BeamHeavyDemand": (demand_heavy.mu_knm, 1),
        "BeamExistingDead": (existing_dead_moment, 1),
        "BeamMinimumShare": ((demand_heavy.mu_knm - lower_heavy.phi_mn_knm) / added_moment * 100, 1),
        "BeamSisterDemand": (0.5 * added_moment, 1), "BeamSisterReaction": (0.5 * added_shear, 1),
        "FrameMoment": (normal["unamplified_base_moment_knm"], 2), "FrameTension": (normal["corner_uplift_kn"], 2),
        "FrameCompression": (normal["corner_compression_kn"], 2), "FrameLocalStrength": (pier.phi_vc_kn, 1),
        "FrameLocalRatio": (pier.dcr, 3), "FrameCriticalTension": (critical["corner_uplift_kn"], 2),
        "EconomicBaseDelta": (evaluate_npv_comparison(EconomicParams())["delta_npv_m_per_mw"], 2),
        "EconomicEqual": (economics[0]["break_even_mep_million_per_target_mw"], 2),
        "EconomicSix": (economics[6]["break_even_mep_million_per_target_mw"], 2),
        "EconomicTwentyOne": (economics[21]["break_even_mep_million_per_target_mw"], 2),
    }
    row_fields = ("floor_at_grade_kn", "floor_elevated_kn", "rack_force_kn", "total_anchor_shear_kn",
                  "corner_uplift_kn", "corner_compression_kn")
    rows = [
        " & ".join([label, factors, *(f"{row[key]:.2f}" for key in row_fields)]) + r" \\"
        for label, factors, row in (("II", "1.0 / 1.0", normal), ("IV", "1.5 / 1.5", critical))
    ]
    definitions = "".join(f"\\newcommand{{\\{name}}}{{{value:,.{digits}f}}}\n"
                          for name, (value, digits) in macros.items())
    path.write_text(definitions + "\\newcommand{\\SeismicRows}{%\n" + "\n".join(rows) + "\n}\n")


def main():
    output = SUPPLEMENT / "generated" if SOURCE.parent == SUPPLEMENT else SUPPLEMENT.parent
    for folder in ("figures", "tables"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    data = SUPPLEMENT / "results"
    data.mkdir(exist_ok=True)
    rows = [screening_row(float(mass)) for mass in np.arange(500, 3001, 50)]
    focus_rows = [row for row in rows if row["rack_mass_kg"] in {MASS, 3000}]
    seismic_rows = []
    for label, importance in (
        ("II; stiff-support case", (1.0, 1.0)),
        ("IV; assumed essential rack, stiff-support case", (1.5, 1.5)),
    ):
        floor_weight = weight(MASS + PANEL_MASS_ALLOWANCE)
        seismic_rows.append({
            "case": label, "sds": 1.0, "ip": importance[0], "ie": importance[1],
            "floor_at_grade_kn": seismic(floor_weight, 1.0, False, 2.2, 1.5, importance),
            "floor_elevated_kn": seismic(floor_weight, 1.0, True, 2.8, 1.5, importance),
            **frame_demands(MASS, 1.0, importance),
        })
    economics = [
        {"retrofit_lead_months": month, "break_even_mep_million_per_target_mw": break_even_mep(month)}
        for month in range(37)
    ]
    write_csv(data / "gravity_screen.csv", rows)
    write_csv(data / "seismic_worked_example.csv", seismic_rows)
    write_csv(data / "break_even.csv", economics)
    write_latex(output / "tables" / "metrics.tex", focus_rows, seismic_rows, economics)
    make_figures(output / "figures", rows, economics)


if __name__ == "__main__":
    main()
