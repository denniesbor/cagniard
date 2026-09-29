"""
Role: Surface impedance of a layered earth.
Description: Implements the plane wave induction response of a one dimensional
earth in the quasi static limit with the exp(+i omega t) convention. Two
independent routes to the same surface impedance are provided. The recursion of
Wait is the scalar transmission line form. The propagation matrix accumulates a
product of two by two layer matrices. Agreement between them is the verification
used by scripts/run_validation.py. Derived responses follow: apparent
resistivity, impedance phase, and the C response of Schmucker and Weidelt.
Author: Dennies Bor
"""

import numpy as np

from mt_tl.constants import MU0, SKIN_DEPTH_COEFFICIENT
from mt_tl.logging_config import get_logger
from mt_tl.model import LayeredEarth

log = get_logger(__name__)

_EXP_FLOOR = -700.0
"""Real part of an exponent below which exp underflows to zero in float64. The
decaying exponentials are clipped at this value so a very thick layer returns a
clean zero rather than an underflow warning."""


def angular_frequency(period: np.ndarray) -> np.ndarray:
    """Angular frequency in rad/s for a period in seconds."""
    period = np.asarray(period, dtype=float)
    if np.any(period <= 0.0):
        raise ValueError("period must be strictly positive; the static limit is a separate case")
    return 2.0 * np.pi / period


def wavenumber(omega: np.ndarray, resistivity: float) -> np.ndarray:
    """Complex propagation constant k = sqrt(i omega mu0 / rho), in 1/m.

    The principal branch of the square root places k in the first quadrant, so
    the real part is positive and exp(-k z) decays with depth. That choice is
    what makes the downgoing wave the physical one under exp(+i omega t).
    """
    omega = np.asarray(omega, dtype=float)
    return np.sqrt(1j * omega * MU0 / resistivity)


def intrinsic_impedance(omega: np.ndarray, resistivity: float) -> np.ndarray:
    """Characteristic impedance eta = sqrt(i omega mu0 rho) of a uniform medium, in ohm.

    This is the ratio E_x / H_y carried by a single downgoing wave, and it is the
    surface impedance of a half space of the same resistivity.
    """
    omega = np.asarray(omega, dtype=float)
    return np.sqrt(1j * omega * MU0 * resistivity)


def skin_depth(resistivity: float | np.ndarray,
               period: float | np.ndarray) -> np.ndarray:
    """Depth at which plane wave amplitude falls to 1/e of its surface value, in metres."""
    resistivity = np.asarray(resistivity, dtype=float)
    period = np.asarray(period, dtype=float)
    if np.any(resistivity <= 0.0) or np.any(period <= 0.0):
        raise ValueError("resistivity and period must be strictly positive")
    return SKIN_DEPTH_COEFFICIENT * np.sqrt(resistivity * period)


def _stable_tanh(z: np.ndarray) -> np.ndarray:
    """tanh for complex argument, saturated where the real part is large.

    numpy returns 1 for a large real argument, but the clip keeps the value exact
    and avoids an overflow warning inside the ufunc for arguments beyond float64
    range.
    """
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    big = z.real > 30.0
    out[big] = 1.0 + 0.0j
    out[~big] = np.tanh(z[~big])
    return out


def surface_impedance(model: LayeredEarth, period: np.ndarray) -> np.ndarray:
    """Surface impedance Z_1 in ohm by the recursion of Wait.

    The recursion starts at the terminating half space, where no upgoing wave
    exists and the impedance is the intrinsic impedance, then steps upward
    through each bounded layer with

        Z_n = eta_n (Z_{n+1} + eta_n tanh(k_n h_n)) / (eta_n + Z_{n+1} tanh(k_n h_n)).

    The returned value is E_x / H_y at the surface, with H_y in A/m.
    """
    period = np.atleast_1d(np.asarray(period, dtype=float))
    omega = angular_frequency(period)

    rho = model.resistivities
    thick = model.thicknesses

    z = intrinsic_impedance(omega, rho[-1])
    for n in range(model.n_layers - 2, -1, -1):
        eta = intrinsic_impedance(omega, rho[n])
        k = wavenumber(omega, rho[n])
        t = _stable_tanh(k * thick[n])
        z = eta * (z + eta * t) / (eta + z * t)
    return z


def _layer_matrix(k: np.ndarray, eta: np.ndarray, thickness: float) -> np.ndarray:
    """Two by two matrix mapping (E, H) at the top of a layer to its bottom.

    The array is shaped (n_frequency, 2, 2). Entries follow from the general
    solution inside a uniform layer and are exact, not a thin layer expansion.
    """
    kh = k * thickness
    ch = np.cosh(kh)
    sh = np.sinh(kh)
    m = np.zeros(kh.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = ch
    m[..., 0, 1] = -eta * sh
    m[..., 1, 0] = -sh / eta
    m[..., 1, 1] = ch
    return m


def surface_impedance_matrix(model: LayeredEarth, period: np.ndarray) -> np.ndarray:
    """Surface impedance in ohm by an accumulated product of layer matrices.

    This route shares the layer physics with surface_impedance but not its
    arithmetic. It exists so the recursion can be checked against a formulation
    that does not reuse its own previous result. It is the less stable of the two
    for a layer many skin depths thick, because cosh and sinh of a large argument
    both overflow, so it is a verification tool and not the production path.
    """
    period = np.atleast_1d(np.asarray(period, dtype=float))
    omega = angular_frequency(period)
    rho = model.resistivities
    thick = model.thicknesses

    total = np.zeros(omega.shape + (2, 2), dtype=complex)
    total[..., 0, 0] = 1.0
    total[..., 1, 1] = 1.0

    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(model.n_layers - 1):
            eta = intrinsic_impedance(omega, rho[n])
            k = wavenumber(omega, rho[n])
            total = _layer_matrix(k, eta, thick[n]) @ total

        eta_base = intrinsic_impedance(omega, rho[-1])
        # At the top of the basement the only wave is downgoing, so E = eta H.
        # Solve the accumulated system for the surface ratio with H at the
        # surface set to one.
        a, b = total[..., 0, 0], total[..., 0, 1]
        c, d = total[..., 1, 0], total[..., 1, 1]
        numerator = eta_base * d - b
        denominator = a - eta_base * c
        z = numerator / denominator
    return z


def reflection_coefficient(model: LayeredEarth, period: np.ndarray,
                           layer: int) -> np.ndarray:
    """Reflection coefficient at the base of a bounded layer, looking downward.

    R = (Z_below - eta_layer) / (Z_below + eta_layer). It is zero when the layer
    sits on a half space of its own resistivity and approaches minus one at a
    boundary with a much better conductor below.
    """
    if layer < 0 or layer >= model.n_layers - 1:
        raise ValueError(f"layer {layer} is not a bounded layer of this model")
    period = np.atleast_1d(np.asarray(period, dtype=float))
    omega = angular_frequency(period)
    sub = LayeredEarth(
        resistivities=model.resistivities[layer + 1:],
        thicknesses=model.thicknesses[layer + 1:],
    )
    z_below = surface_impedance(sub, period)
    eta = intrinsic_impedance(omega, model.resistivities[layer])
    return (z_below - eta) / (z_below + eta)


def apparent_resistivity(z: np.ndarray, period: np.ndarray) -> np.ndarray:
    """Cagniard apparent resistivity |Z|^2 / (omega mu0), in ohm m.

    For a uniform half space this returns the true resistivity at every period.
    """
    omega = angular_frequency(period)
    return np.abs(z) ** 2 / (omega * MU0)


def impedance_phase(z: np.ndarray) -> np.ndarray:
    """Phase of the impedance in degrees. A uniform half space gives 45 degrees."""
    return np.degrees(np.angle(z))


def c_response(z: np.ndarray, period: np.ndarray) -> np.ndarray:
    """C response of Schmucker and Weidelt, C = Z / (i omega mu0), in metres.

    The real part is the depth of the centre of the in phase induced current
    distribution, so it reads directly as the depth a period is sampling.
    """
    omega = angular_frequency(period)
    return z / (1j * omega * MU0)


def response_table(model: LayeredEarth, period: np.ndarray) -> dict[str, np.ndarray]:
    """Every scalar response of one model on one period grid."""
    period = np.atleast_1d(np.asarray(period, dtype=float))
    z = surface_impedance(model, period)
    return {
        "period": period,
        "impedance": z,
        "apparent_resistivity": apparent_resistivity(z, period),
        "phase_degrees": impedance_phase(z),
        "c_response": c_response(z, period),
    }
