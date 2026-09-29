"""
Role: Tests for the band limiting and drive logic of the archive study.
Description: The study compares two ground responses under one band limited
drive, so the band limiting decides what is being compared. These tests pin the
properties that matter: nothing passes outside the band, the recorded storm is
not tested below what its sample interval can resolve, and a site with too
little testable band is refused rather than scored.
Author: Dennies Bor
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))


def _load_study_module():
    spec = importlib.util.spec_from_file_location(
        "run_emtf_study", REPOSITORY / "scripts" / "run_emtf_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load_study_module()


def test_band_window_is_zero_outside_the_band_and_one_well_inside():
    dt, n = 10.0, 2 ** 14
    window = study.band_window(n, dt, 100.0, 5000.0)
    frequency = np.fft.rfftfreq(n, d=dt)
    period = np.divide(1.0, frequency, out=np.full_like(frequency, np.inf),
                       where=frequency > 0)
    assert window[0] == 0.0
    assert np.all(window[period < 100.0] == 0.0)
    assert np.all(window[(period > 5000.0) & np.isfinite(period)] == 0.0)
    assert np.all(window[(period > 200.0) & (period < 2500.0)] == 1.0)


def test_band_limiting_removes_a_tone_outside_the_band():
    dt, n = 10.0, 2 ** 14
    t = np.arange(n) * dt
    out_of_band = np.sin(2.0 * np.pi * t / 40.0)
    in_band = np.sin(2.0 * np.pi * t / 1000.0)
    filtered = study.band_limited(out_of_band + in_band, dt, 100.0, 5000.0)
    assert np.std(filtered - in_band) < 0.02 * np.std(in_band)


def test_recorded_storm_is_not_tested_below_what_its_sampling_resolves():
    from mt_tl.emtf import MeasuredSite
    from mt_tl.impedance import surface_impedance
    from mt_tl.model import ILLUSTRATIVE_MODELS

    periods = np.logspace(1, 4, 25)
    z = surface_impedance(ILLUSTRATIVE_MODELS["four_layer"], periods)
    tensor = np.zeros((4, periods.size), dtype=complex)
    tensor[1], tensor[2] = z, -z
    site = MeasuredSite(name="synthetic", latitude=40.0, longitude=-100.0,
                        periods=periods, impedance=tensor,
                        variance=np.full((4, periods.size), (0.01 * np.abs(z)) ** 2),
                        rating=5, source="synthetic")
    mask = np.ones(periods.size, dtype=bool)

    t = np.arange(2880) * 60.0
    drive = 100.0 * np.sin(2.0 * np.pi * t / 1800.0)
    result = study.storm_field_error(site, mask, ILLUSTRATIVE_MODELS["four_layer"],
                                     drive, drive, 60.0)
    assert result["storm_band_min_s"] == pytest.approx(150.0)
    # A layered site scored against its own model has no ground error to find,
    # but the result is not zero. The tensor is known only at its sampled
    # periods and bezpy interpolates between them, while the layered model is
    # exact everywhere, so a floor of a few tenths of a per cent remains. That
    # floor is the resolution of the study, and it is measured and reported by
    # scripts/run_validation.py rather than asserted to be zero here.
    assert result["storm_peak_relative_error"] < 1e-2


def test_site_with_too_little_testable_band_is_refused():
    from mt_tl.emtf import MeasuredSite
    from mt_tl.model import half_space

    periods = np.logspace(1, np.log10(300.0), 10)
    tensor = np.zeros((4, periods.size), dtype=complex)
    tensor[1], tensor[2] = 1e-3 + 1e-3j, -(1e-3 + 1e-3j)
    site = MeasuredSite(name="short", latitude=40.0, longitude=-100.0,
                        periods=periods, impedance=tensor,
                        variance=np.full((4, periods.size), 1e-12),
                        rating=5, source="synthetic")
    drive = np.zeros(2880)
    with pytest.raises(ValueError, match="too little"):
        study.storm_field_error(site, np.ones(periods.size, dtype=bool),
                                half_space(100.0), drive, drive, 60.0)

def test_short_period_site_remains_in_mt_analysis_when_storm_is_ineligible():
    from mt_tl.emtf import MeasuredSite
    from mt_tl.impedance import surface_impedance
    from mt_tl.model import half_space

    periods = np.geomspace(12.0, 500.0, 20)
    z = surface_impedance(half_space(100.0), periods)
    tensor = np.zeros((4, len(periods)), dtype=complex)
    tensor[1], tensor[2] = z, -z
    site = MeasuredSite(name='SHORT', latitude=40.0, longitude=-100.0,
                        periods=periods, impedance=tensor,
                        variance=np.full(tensor.shape, 1e-12), rating=1, source='synthetic')
    row = study.fit_site((site, 1.0, np.zeros(2880), np.zeros(2880), 60.0))
    assert row['site'] == 'SHORT'
    assert row['n_bands'] == 20
    assert np.isfinite(row['peak_relative_error'])
    assert np.isfinite(row['fit_rms'])
    assert not row['storm_usable']
    assert np.isnan(row['storm_peak_relative_error'])
    assert np.isnan(row['storm_waveform_relative_error'])


def _layered_site(sign: float = 1.0):
    from mt_tl.emtf import MeasuredSite
    from mt_tl.impedance import surface_impedance
    from mt_tl.model import ILLUSTRATIVE_MODELS

    model = ILLUSTRATIVE_MODELS["four_layer"]
    periods = np.logspace(1, 4, 26)
    z = surface_impedance(model, periods)
    tensor = np.zeros((4, periods.size), dtype=complex)
    tensor[1], tensor[2] = sign * z, -sign * z
    site = MeasuredSite(name="layered", latitude=40.0, longitude=-100.0,
                        periods=periods, impedance=tensor,
                        variance=np.full((4, periods.size), (0.01 * np.abs(z)) ** 2),
                        rating=5, source="constructed")
    return site, np.ones(periods.size, dtype=bool), model


def test_a_layered_tensor_has_no_reduction_or_misfit_term():
    site, mask, model = _layered_site()
    result = study.electric_field_error(site, mask, model)
    assert result["reduction_vector_error"] < 1e-12
    assert result["misfit_vector_error"] < 1e-12
    assert result["processing_vector_error"] < 0.05
    assert np.isclose(result["vector_relative_error"], result["processing_vector_error"])


def test_a_reversed_field_is_caught_by_the_vector_error_but_not_the_magnitude():
    """The magnitude of E is blind to its direction, which a line integral is not."""
    site, mask, model = _layered_site(sign=-1.0)
    result = study.electric_field_error(site, mask, model)
    assert result["waveform_relative_error"] < 0.05
    assert result["peak_relative_error"] < 0.05
    assert result["vector_relative_error"] > 1.9


def test_the_padded_input_carries_nothing_outside_the_band():
    """The tensor is continued beyond its periods, so nothing outside may reach it."""
    rng = np.random.default_rng(3)
    bx, by = rng.standard_normal(2880), rng.standard_normal(2880)
    freqs, spectrum_x, spectrum_y, n0 = study.padded_spectra(bx, by, 60.0, 150.0, 5000.0)
    outside = (freqs < 1.0 / 5000.0) | (freqs > 1.0 / 150.0)
    assert n0 == 2880 and freqs.size == 2 ** 13 // 2 + 1
    assert np.all(spectrum_x[outside] == 0.0) and np.all(spectrum_y[outside] == 0.0)


def test_the_projection_is_the_antisymmetric_part_of_the_tensor():
    rng = np.random.default_rng(4)
    tensor = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
    part = study.antisymmetric(tensor)
    assert np.allclose(part[1], -part[2]) and np.allclose(part[[0, 3]], 0.0)
    assert np.allclose(part[1], 0.5 * (tensor[1] - tensor[2]))
