"""
Role: Electric and magnetic field profiles inside a layered earth.
Description: Continues the surface plane wave solution downward through the
layer stack at a single period. Inside each layer the field is written with the
reflection coefficient referred to the base of that layer, so both exponentials
carry a non positive real exponent and neither term overflows. The profile is
what the skin depth argument looks like when the medium is not uniform.
Author: Dennies Bor
"""

import numpy as np

from mt_tl.impedance import (
    angular_frequency,
    intrinsic_impedance,
    surface_impedance,
    wavenumber,
)
from mt_tl.logging_config import get_logger
from mt_tl.model import LayeredEarth

log = get_logger(__name__)


def _sub_model(model: LayeredEarth, first_layer: int) -> LayeredEarth:
    return LayeredEarth(
        resistivities=model.resistivities[first_layer:],
        thicknesses=model.thicknesses[first_layer:],
    )


def impedance_at_interfaces(model: LayeredEarth, period: float) -> np.ndarray:
    """Impedance at the top of every layer, in ohm, shallowest first."""
    return np.array([
        surface_impedance(_sub_model(model, n), np.array([period]))[0]
        for n in range(model.n_layers)
    ])


def field_profile(model: LayeredEarth, period: float, depth: np.ndarray,
                  surface_h: complex = 1.0 + 0.0j) -> dict[str, np.ndarray]:
    """Electric and magnetic field at the requested depths for one period.

    surface_h fixes the normalisation and defaults to a unit magnetic field in
    A/m, so the returned electric field in V/m is numerically the impedance
    scaled by the field ratio. Returned arrays are complex and share the shape of
    depth. Both field components are continuous across every interface, so the
    profile is continuous even where resistivity jumps. Impedance is evaluated
    from the local reflection coefficient, independently of the field amplitude,
    and remains defined when both fields underflow or surface_h is zero.
    """
    depth = np.atleast_1d(np.asarray(depth, dtype=float))
    if np.any(~np.isfinite(depth)) or np.any(depth < 0.0):
        raise ValueError("depth must be finite and nonnegative, measured downward from the surface")
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError("period must be finite and strictly positive")
    if not np.isfinite(surface_h):
        raise ValueError("surface_h must be finite")

    omega = angular_frequency(np.array([period]))[0]
    tops = model.interface_depths
    z_interface = impedance_at_interfaces(model, period)

    e = np.zeros(depth.shape, dtype=complex)
    h = np.zeros(depth.shape, dtype=complex)
    impedance = np.empty(depth.shape, dtype=complex)

    e_top = z_interface[0] * surface_h
    h_top = surface_h

    for n in range(model.n_layers):
        top = tops[n]
        bottom = tops[n + 1] if n < model.n_layers - 1 else np.inf
        inside = (depth >= top) & (depth < bottom) if np.isfinite(bottom) else (depth >= top)

        eta = intrinsic_impedance(np.array([omega]), model.resistivities[n])[0]
        k = wavenumber(np.array([omega]), model.resistivities[n])[0]

        if n < model.n_layers - 1:
            thickness = model.thicknesses[n]
            z_below = z_interface[n + 1]
            r_base = (z_below - eta) / (z_below + eta)
            two_way = np.exp(-2.0 * k * thickness)
        else:
            thickness = np.inf
            r_base = 0.0 + 0.0j
            two_way = 0.0 + 0.0j

        denominator = 1.0 + r_base * two_way

        if np.any(inside):
            zeta = depth[inside] - top
            down = np.exp(-k * zeta)
            if r_base == 0.0:
                up = np.zeros_like(down)
            else:
                up = r_base * np.exp(-k * (2.0 * thickness - zeta))
            e[inside] = e_top * (down + up) / denominator
            h[inside] = (e_top / eta) * (down - up) / denominator
            reflected = r_base * np.exp(-2.0 * k * (thickness - zeta)) if n < model.n_layers - 1 else 0j
            impedance[inside] = eta * (1.0 + reflected) / (1.0 - reflected)

        if n < model.n_layers - 1:
            zeta = model.thicknesses[n]
            down = np.exp(-k * zeta)
            up = r_base * np.exp(-k * zeta)
            e_next = e_top * (down + up) / denominator
            h_next = (e_top / eta) * (down - up) / denominator
            e_top, h_top = e_next, h_next

    return {
        "depth": depth,
        "electric": e,
        "magnetic": h,
        "impedance": impedance,
    }


def current_density_profile(model: LayeredEarth, period: float,
                            depth: np.ndarray) -> np.ndarray:
    """Induced current density J_x = sigma E_x in A/m^2 at the requested depths.

    Current density is discontinuous at an interface even though the electric
    field is not, because conductivity jumps. Its maximum does not in general
    occur at the depth given by the real part of the C response.
    """
    profile = field_profile(model, period, depth)
    sigma = 1.0 / model.resistivity_at(profile["depth"])
    return sigma * profile["electric"]
