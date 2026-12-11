"""Exact unit conversion constants between US Customary and SI units.

Internal computational convention across `dc_struct`:
- Length: mm
- Force: N (or kN where explicitly suffixed `_kn`)
- Stress / Modulus: MPa (N/mm^2)
- Moment: N·mm (or kN·m where explicitly suffixed `_knm`)
- Distributed pressure: kPa (kN/m^2)
- Mass: kg
- Gravity: 9.80665 m/s^2
"""

from __future__ import annotations

import math

G_ACCEL = 9.80665  # m/s^2

# Length
IN_TO_MM = 25.4
MM_TO_IN = 1.0 / IN_TO_MM
FT_TO_MM = 304.8
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

# Area
IN2_TO_MM2 = IN_TO_MM**2
MM2_TO_IN2 = 1.0 / IN2_TO_MM2
FT2_TO_M2 = FT_TO_M**2

# Force
LB_TO_N = 4.4482216152605
N_TO_LB = 1.0 / LB_TO_N
KIP_TO_N = 4448.2216152605
KIP_TO_KN = 4.4482216152605
KN_TO_KIP = 1.0 / KIP_TO_KN
KG_TO_N = G_ACCEL
KG_TO_KN = G_ACCEL / 1000.0
LB_TO_KG = 0.45359237
KG_TO_LB = 1.0 / LB_TO_KG

# Stress & Pressure
PSI_TO_MPA = LB_TO_N / IN2_TO_MM2  # 0.006894757293168361
MPA_TO_PSI = 1.0 / PSI_TO_MPA      # 145.03773773020923
KSI_TO_MPA = 1000.0 * PSI_TO_MPA
MPA_TO_KSI = 1.0 / KSI_TO_MPA
PSF_TO_KPA = (LB_TO_N / 1000.0) / FT2_TO_M2  # 0.04788025898033584
KPA_TO_PSF = 1.0 / PSF_TO_KPA

# Subgrade modulus (pci -> MPa/m = N/mm^3 * 1000)
PCI_TO_MPAM = PSI_TO_MPA / (IN_TO_MM / 1000.0)  # 0.2714471375263134 MPa/m
MPAM_TO_PCI = 1.0 / PCI_TO_MPAM

# Moment
KIP_FT_TO_KN_M = KIP_TO_KN * FT_TO_M  # 1.3558179483314004
KN_M_TO_KIP_FT = 1.0 / KIP_FT_TO_KN_M
KIP_IN_TO_N_MM = KIP_TO_N * IN_TO_MM
N_MM_TO_KIP_IN = 1.0 / KIP_IN_TO_N_MM

# Exact empirical root-stress conversion factors (eliminates SI vs US rounding drift)
# 1 * sqrt(psi) [in psi] = SQRT_PSI_TO_MPA * sqrt(MPa) [in MPa]
SQRT_PSI_TO_MPA = math.sqrt(PSI_TO_MPA)  # 0.08303467524575719 (~ 1/12 = 0.08333)

# Concrete breakout k_c conversion:
# N_b [lb] = k_c_us * sqrt(fc [psi]) * (hef [in])^1.5
# => N_b [N] = k_c_us * KC_US_TO_SI * sqrt(fc [MPa]) * (hef [mm])^1.5
KC_US_TO_SI = LB_TO_N * math.sqrt(MPA_TO_PSI) / (IN_TO_MM**1.5)  # 0.41848058...
# Note: 17 * 0.41848 = 7.114 (ACI 318M uses 7); 24 * 0.41848 = 10.044 (ACI 318M uses 10)
