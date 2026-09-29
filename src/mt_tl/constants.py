"""
Role: Physical constants and unit conversions for the magnetotelluric package.
Description: Holds the free space permeability used throughout the induction
calculations and the factors that convert between SI and the units reported in
geomagnetism and geoelectric hazard work. Every routine in this package works
internally in SI, so conversion happens only at an input or an output boundary.
Author: Dennies Bor
"""

import math

MU0 = 4.0e-7 * math.pi
"""Permeability of free space in H/m. The layered earth is assumed nonmagnetic."""

NT_PER_TESLA = 1.0e9
"""Nanotesla per tesla. Observatory magnetograms are published in nT."""

MV_PER_KM_PER_V_PER_M = 1.0e6
"""Millivolt per kilometre for each volt per metre. Geoelectric fields are
reported in mV/km in the geomagnetically induced current literature."""

SKIN_DEPTH_COEFFICIENT = math.sqrt(1.0 / (math.pi * MU0))
"""Coefficient in delta = C * sqrt(rho * T) for rho in ohm m and T in seconds,
giving delta in metres. The value is 503.29 m and is derived here rather than
typed as a rounded constant."""
