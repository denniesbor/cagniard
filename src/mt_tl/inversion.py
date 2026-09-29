"""
Role: Fit a layered model to a measured magnetotelluric response.
Description: Fits a one dimensional resistivity profile to a complex impedance
by regularised nonlinear least squares. Layer boundaries are fixed and log
spaced. Resistivity varies, with a penalty on differences between adjacent
log resistivities. The search selects the smoothest candidate that reaches
the target misfit. Fixed boundaries reduce the number of free parameters but
do not remove nonuniqueness or establish recovery of the true profile.
Author: Dennies Bor
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from mt_tl.constants import MU0
from mt_tl.impedance import apparent_resistivity, impedance_phase, surface_impedance
from mt_tl.logging_config import get_logger
from mt_tl.model import LayeredEarth

log = get_logger(__name__)

LOG_RHO_ERROR_FLOOR = 0.02
"""Smallest standard error assumed for log10 apparent resistivity."""

PHASE_ERROR_FLOOR_DEG = 0.5
"""Smallest standard error assumed for impedance phase, in degrees."""

REGULARISATION_WEIGHTS = np.logspace(1.5, -1.5, 13)
"""Roughness weights tried in turn, smoothest first."""


@dataclass(frozen=True)
class InversionResult:
    """A fitted profile and the quality of its fit.

    rms is the root mean square of the weighted residual. A value of one means
    the model fits the data to the size of the reported errors, which is the
    target. A value below one indicates residuals smaller than the assumed
    error scale. It does not by itself demonstrate that noise was fitted.
    """

    model: LayeredEarth
    rms: float
    regularisation: float
    n_data: int
    converged: bool
    roughness: float


def layer_boundaries(top_m: float = 300.0, bottom_m: float = 400.0e3,
                     n_layers: int = 16) -> np.ndarray:
    """Fixed log spaced layer thicknesses in metres, shallowest first.

    The returned array has n_layers minus one entries, because the deepest layer
    is the terminating half space and has no thickness.
    """
    if n_layers < 2:
        raise ValueError("a layered model needs at least two layers")
    depths = np.logspace(np.log10(top_m), np.log10(bottom_m), n_layers)
    return np.diff(np.concatenate([[0.0], depths]))[:-1]


def response_errors(impedance: np.ndarray, variance: np.ndarray,
                    periods: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard errors on log10 apparent resistivity and on phase in degrees.

    The EMTF archive reports the variance of the complex impedance, E|dZ|^2, and
    its documentation states that the real and imaginary parts each carry half
    of it. For a circular error, the modulus and the phase times the modulus are
    the parts along and across the impedance, so each has standard error
    sqrt(variance / 2). Apparent resistivity goes as the square of the modulus.
    """
    sigma = np.sqrt(variance / 2.0)
    relative = sigma / np.abs(impedance)
    log_rho_error = 2.0 * relative / np.log(10.0)
    phase_error = np.degrees(relative)
    return log_rho_error, phase_error


def _residuals(log_rho: np.ndarray, thicknesses: np.ndarray, periods: np.ndarray,
               log_rho_observed: np.ndarray, phase_observed: np.ndarray,
               log_rho_error: np.ndarray, phase_error: np.ndarray,
               regularisation: float) -> np.ndarray:
    model = LayeredEarth(resistivities=10.0 ** log_rho, thicknesses=thicknesses)
    z = surface_impedance(model, periods)
    predicted_log_rho = np.log10(apparent_resistivity(z, periods))
    predicted_phase = impedance_phase(z)

    data = np.concatenate([
        (log_rho_observed - predicted_log_rho) / log_rho_error,
        (phase_observed - predicted_phase) / phase_error,
    ])
    smoothness = regularisation * np.diff(log_rho)
    return np.concatenate([data, smoothness])


def fit_layered_model(periods: np.ndarray, impedance: np.ndarray,
                      variance: np.ndarray, thicknesses: np.ndarray | None = None,
                      target_rms: float = 1.0,
                      regularisations: np.ndarray | None = None,
                      bounds_log_rho: tuple[float, float] = (-1.0, 5.0)
                      ) -> InversionResult:
    """Fit a layered profile to one scalar impedance response.

    impedance and variance are the observed complex impedance in ohm and its
    reported variance, both on the given period grid. The search over
    regularisation returns the smoothest profile whose weighted misfit is at or
    below target_rms. If no weight reaches that misfit, the best fitting profile
    is returned instead and its rms says so, rather than a model being presented
    as adequate when it is not.
    """
    periods = np.asarray(periods, dtype=float)
    impedance = np.asarray(impedance, dtype=complex)
    variance = np.asarray(variance, dtype=float)

    if thicknesses is None:
        thicknesses = layer_boundaries()
    n_layers = thicknesses.size + 1

    log_rho_observed = np.log10(apparent_resistivity(impedance, periods))
    phase_observed = impedance_phase(impedance)
    log_rho_error, phase_error = response_errors(impedance, variance, periods)

    # A floor on the assumed error stops one very precise band from dominating
    # the fit and forcing structure that the rest of the data does not support.
    log_rho_error = np.maximum(log_rho_error, LOG_RHO_ERROR_FLOOR)
    phase_error = np.maximum(phase_error, PHASE_ERROR_FLOOR_DEG)

    n_data = 2 * periods.size
    if regularisations is None:
        regularisations = REGULARISATION_WEIGHTS

    start = np.full(n_layers, np.log10(np.clip(
        10.0 ** np.median(log_rho_observed), 1.0, 1.0e4)))

    best_any: InversionResult | None = None
    for weight in regularisations:
        solution = least_squares(
            _residuals, start, method="trf",
            bounds=(np.full(n_layers, bounds_log_rho[0]),
                    np.full(n_layers, bounds_log_rho[1])),
            args=(thicknesses, periods, log_rho_observed, phase_observed,
                  log_rho_error, phase_error, weight),
            max_nfev=400, xtol=1e-10, ftol=1e-10,
        )
        residual = _residuals(solution.x, thicknesses, periods, log_rho_observed,
                              phase_observed, log_rho_error, phase_error, 0.0)
        rms = float(np.sqrt(np.mean(residual ** 2)))
        result = InversionResult(
            model=LayeredEarth(resistivities=10.0 ** solution.x,
                               thicknesses=thicknesses,
                               name="fitted"),
            rms=rms,
            regularisation=float(weight),
            n_data=n_data,
            converged=bool(solution.success),
            roughness=float(np.sqrt(np.mean(np.diff(solution.x) ** 2))),
        )
        if best_any is None or result.rms < best_any.rms:
            best_any = result
        if rms <= target_rms:
            break
        start = solution.x

    if not best_any.converged:
        solution = least_squares(
            _residuals, np.log10(best_any.model.resistivities), method="trf",
            bounds=(np.full(n_layers, bounds_log_rho[0]),
                    np.full(n_layers, bounds_log_rho[1])),
            args=(thicknesses, periods, log_rho_observed, phase_observed,
                  log_rho_error, phase_error, best_any.regularisation),
            max_nfev=3000, xtol=1e-10, ftol=1e-10, x_scale="jac",
        )
        residual = _residuals(solution.x, thicknesses, periods, log_rho_observed,
                              phase_observed, log_rho_error, phase_error, 0.0)
        best_any = InversionResult(
            model=LayeredEarth(resistivities=10.0 ** solution.x,
                               thicknesses=thicknesses, name="fitted"),
            rms=float(np.sqrt(np.mean(residual ** 2))),
            regularisation=best_any.regularisation, n_data=n_data,
            converged=bool(solution.success),
            roughness=float(np.sqrt(np.mean(np.diff(solution.x) ** 2))),
        )
    return best_any


def tensor_misfit(site_impedance: np.ndarray, site_variance: np.ndarray,
                  periods: np.ndarray, model: LayeredEarth) -> dict[str, float]:
    """How well a layered model reproduces each off diagonal entry separately.

    A layered Earth predicts Zyx equals minus Zxy, so one curve is compared
    against two measurements. The returned normalised misfits are the quantity a
    one dimensional model cannot reduce by any choice of resistivity, and the
    gap between them is the structure the scalar theory discards.
    """
    z_model = surface_impedance(model, periods)
    zxy = site_impedance[1]
    zyx = site_impedance[2]
    sigma_xy = np.sqrt(site_variance[1])
    sigma_yx = np.sqrt(site_variance[2])

    def normalised(observed, predicted, sigma):
        return float(np.sqrt(np.mean((np.abs(observed - predicted) / sigma) ** 2)))

    def relative(observed, predicted):
        return float(np.median(np.abs(observed - predicted) / np.abs(observed)))

    return {
        "rms_zxy": normalised(zxy, z_model, sigma_xy),
        "rms_zyx": normalised(zyx, -z_model, sigma_yx),
        "relative_zxy": relative(zxy, z_model),
        "relative_zyx": relative(zyx, -z_model),
    }
