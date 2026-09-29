"""
Role: Package entry point for the magnetotelluric transmission line code.
Description: Re exports the objects a script needs to build a layered earth,
evaluate its surface impedance, continue fields downward, and convert a magnetic
series into a geoelectric field.
Author: Dennies Bor
"""

from mt_tl.constants import MU0
from mt_tl.fields import current_density_profile, field_profile
from mt_tl.impedance import (
    apparent_resistivity,
    c_response,
    impedance_phase,
    intrinsic_impedance,
    reflection_coefficient,
    response_table,
    skin_depth,
    surface_impedance,
    surface_impedance_matrix,
    wavenumber,
)
from mt_tl.model import (
    ILLUSTRATIVE_MODELS,
    LayeredEarth,
    half_space,
    two_layer,
)
from mt_tl.synthetic import StormParameters, synthetic_storm
from mt_tl.timeseries import amplitude_spectrum, geoelectric_field

__all__ = [
    "MU0",
    "ILLUSTRATIVE_MODELS",
    "LayeredEarth",
    "StormParameters",
    "amplitude_spectrum",
    "apparent_resistivity",
    "c_response",
    "current_density_profile",
    "field_profile",
    "geoelectric_field",
    "half_space",
    "impedance_phase",
    "intrinsic_impedance",
    "reflection_coefficient",
    "response_table",
    "skin_depth",
    "surface_impedance",
    "surface_impedance_matrix",
    "synthetic_storm",
    "two_layer",
    "wavenumber",
]
