"""
Role: Synthetic magnetic disturbance used to exercise the time domain path.
Description: Builds a horizontal magnetic component with the shapes a
geomagnetic storm contributes: a sudden commencement step, a main phase
depression with exponential recovery, substorm pulses, and coloured background
noise. The series is synthetic and reproducible from its seed. It is not a
recorded magnetogram and must not be presented as an observation of any event.
Author: Dennies Bor
"""

from dataclasses import dataclass

import numpy as np

from mt_tl.logging_config import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class StormParameters:
    """Amplitudes and time scales of the synthetic disturbance.

    Every field is an explicit input to the generator. No quantity here is read
    from a measurement, and the defaults are chosen to place the series in the
    amplitude range of a strong storm rather than to reproduce one.
    """

    duration_s: float = 4.0 * 3600.0
    sample_interval_s: float = 1.0
    commencement_time_s: float = 1800.0
    commencement_amplitude_nt: float = 45.0
    commencement_rise_s: float = 90.0
    main_phase_amplitude_nt: float = -280.0
    main_phase_onset_s: float = 3600.0
    main_phase_decay_s: float = 5400.0
    substorm_times_s: tuple[float, ...] = (5400.0, 8100.0, 10800.0)
    substorm_amplitudes_nt: tuple[float, ...] = (-320.0, 410.0, -230.0)
    substorm_widths_s: tuple[float, ...] = (240.0, 150.0, 420.0)
    noise_rms_nt: float = 4.0
    noise_spectral_slope: float = -1.0
    seed: int = 20260914


def _coloured_noise(n: int, sample_interval: float, rms: float, slope: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Noise whose amplitude spectrum follows frequency raised to slope."""
    frequency = np.fft.rfftfreq(n, d=sample_interval)
    phase = rng.uniform(0.0, 2.0 * np.pi, frequency.size)
    amplitude = np.zeros(frequency.size)
    positive = frequency > 0.0
    amplitude[positive] = frequency[positive] ** slope
    spectrum = amplitude * np.exp(1j * phase)
    series = np.fft.irfft(spectrum, n=n)
    scale = np.std(series)
    if scale == 0.0:
        raise RuntimeError("noise realisation collapsed to zero variance")
    return series * (rms / scale)


def synthetic_storm(parameters: StormParameters | None = None) -> dict[str, np.ndarray]:
    """Magnetic series in nT and its time axis in seconds.

    The returned dictionary separates the contributing terms so a figure can show
    which part of the disturbance drives which part of the electric field.
    """
    p = parameters or StormParameters()
    n = int(round(p.duration_s / p.sample_interval_s))
    t = np.arange(n) * p.sample_interval_s
    rng = np.random.default_rng(p.seed)

    commencement = p.commencement_amplitude_nt * 0.5 * (
        1.0 + np.tanh((t - p.commencement_time_s) / p.commencement_rise_s)
    )

    after_onset = t >= p.main_phase_onset_s
    main_phase = np.zeros(n)
    main_phase[after_onset] = p.main_phase_amplitude_nt * (
        1.0 - np.exp(-(t[after_onset] - p.main_phase_onset_s) / p.main_phase_decay_s)
    )

    if not (len(p.substorm_times_s) == len(p.substorm_amplitudes_nt) == len(p.substorm_widths_s)):
        raise ValueError("substorm times, amplitudes, and widths must have equal length")
    substorms = np.zeros(n)
    for centre, amplitude, width in zip(p.substorm_times_s, p.substorm_amplitudes_nt,
                                        p.substorm_widths_s):
        substorms += amplitude * np.exp(-0.5 * ((t - centre) / width) ** 2)

    noise = _coloured_noise(n, p.sample_interval_s, p.noise_rms_nt,
                            p.noise_spectral_slope, rng)

    total = commencement + main_phase + substorms + noise
    log.info("synthetic storm: %d samples, range %.1f to %.1f nT",
             n, total.min(), total.max())

    return {
        "time": t,
        "magnetic_nt": total,
        "commencement_nt": commencement,
        "main_phase_nt": main_phase,
        "substorms_nt": substorms,
        "noise_nt": noise,
        "sample_interval_s": p.sample_interval_s,
    }
