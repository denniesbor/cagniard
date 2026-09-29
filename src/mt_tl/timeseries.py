"""
Role: Time domain geoelectric field from a magnetic time series.
Description: Applies the surface impedance as a frequency domain transfer
function to a recorded or synthetic magnetic variation and returns the
horizontal electric field. The transform convention here matches the exp(+i
omega t) convention of the analytic derivation, which is the convention the
inverse real transform of numpy already uses, so no conjugation is applied. The
zero frequency response is set to zero because a static field induces nothing.
Author: Dennies Bor
"""

import numpy as np
from scipy.signal.windows import tukey

from mt_tl.constants import MU0, MV_PER_KM_PER_V_PER_M, NT_PER_TESLA
from mt_tl.impedance import surface_impedance
from mt_tl.logging_config import get_logger
from mt_tl.model import LayeredEarth

log = get_logger(__name__)


def impedance_on_fft_grid(model: LayeredEarth, n_samples: int,
                          sample_interval: float) -> np.ndarray:
    """Surface impedance sampled on the non negative frequencies of an rfft.

    The zero frequency entry is set to zero rather than evaluated. The impedance
    of every one dimensional model tends to zero as the period grows without
    bound, so this is the limit of the expression and not a substitution for a
    value that could not be computed.
    """
    if sample_interval <= 0.0:
        raise ValueError("sample_interval must be strictly positive")
    frequency = np.fft.rfftfreq(n_samples, d=sample_interval)
    z = np.zeros(frequency.shape, dtype=complex)
    positive = frequency > 0.0
    z[positive] = surface_impedance(model, 1.0 / frequency[positive])
    return z


def geoelectric_field(model: LayeredEarth, magnetic_nt: np.ndarray,
                      sample_interval: float, taper_fraction: float = 0.05,
                      pad_factor: int = 2) -> dict[str, np.ndarray]:
    """Horizontal electric field in mV/km from a magnetic series in nT.

    magnetic_nt is the horizontal magnetic flux density component orthogonal to
    the electric field being computed, given in nT at a uniform sample interval
    in seconds. The mean is removed before the transform because a constant
    offset carries no induction and would otherwise leak across the spectrum.
    taper_fraction is the Tukey window fraction applied to suppress the
    discontinuity between the first and last sample. pad_factor extends the
    record with zeros so the circular convolution of the transform does not wrap
    the response of the end of the record onto its start.

    The returned electric field is trimmed back to the length of the input. The
    taper attenuates the first and last taper_fraction/2 of the record, so those
    edges are reported in the edge_weight array rather than silently trusted.
    """
    magnetic_nt = np.asarray(magnetic_nt, dtype=float)
    if magnetic_nt.ndim != 1:
        raise ValueError("magnetic_nt must be a one dimensional series")
    if not np.all(np.isfinite(magnetic_nt)):
        raise ValueError("magnetic_nt contains a gap; fill or trim it before calling")
    if not 0.0 <= taper_fraction < 1.0:
        raise ValueError("taper_fraction must lie in [0, 1)")
    if pad_factor < 1:
        raise ValueError("pad_factor must be at least one")

    n = magnetic_nt.size
    mean = float(np.mean(magnetic_nt))
    centred = magnetic_nt - mean

    window = tukey(n, alpha=taper_fraction) if taper_fraction > 0.0 else np.ones(n)
    tapered = centred * window

    n_padded = int(pad_factor) * n
    padded = np.zeros(n_padded)
    padded[:n] = tapered

    b_tesla = padded / NT_PER_TESLA
    h_field = b_tesla / MU0

    spectrum = np.fft.rfft(h_field)
    z = impedance_on_fft_grid(model, n_padded, sample_interval)
    e_volt_per_metre = np.fft.irfft(spectrum * z, n=n_padded)[:n]

    log.info("geoelectric field for %s: %d samples at %.3g s",
             model.name or "unnamed model", n, sample_interval)

    return {
        "time": np.arange(n) * sample_interval,
        "magnetic_nt": magnetic_nt,
        "electric_mv_per_km": e_volt_per_metre * MV_PER_KM_PER_V_PER_M,
        "edge_weight": window,
        "removed_mean_nt": mean,
    }


def amplitude_spectrum(series: np.ndarray, sample_interval: float) -> dict[str, np.ndarray]:
    """Single sided amplitude spectrum of a real series, with its frequency axis."""
    series = np.asarray(series, dtype=float)
    n = series.size
    frequency = np.fft.rfftfreq(n, d=sample_interval)
    amplitude = np.abs(np.fft.rfft(series - series.mean())) * 2.0 / n
    return {"frequency": frequency, "amplitude": amplitude}
