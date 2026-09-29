"""
Role: Behavioural tests for the magnetotelluric package.
Description: Each test states a property that must hold for any correct
implementation rather than pinning the output of the current one. The closed
form results for a uniform half space, the invariances of the layer recursion,
and the agreement between the two numerical routes are the properties a
regression would break first.
Author: Dennies Bor
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mt_tl.constants import MU0, MV_PER_KM_PER_V_PER_M, NT_PER_TESLA
from mt_tl.fields import field_profile
from mt_tl.impedance import (
    apparent_resistivity,
    c_response,
    impedance_phase,
    intrinsic_impedance,
    reflection_coefficient,
    skin_depth,
    surface_impedance,
    surface_impedance_matrix,
    wavenumber,
)
from mt_tl.model import ILLUSTRATIVE_MODELS, LayeredEarth, half_space, two_layer
from mt_tl.synthetic import StormParameters, synthetic_storm
from mt_tl.timeseries import geoelectric_field

PERIODS = np.logspace(0, 4, 61)


def test_model_rejects_mismatched_thickness_count():
    with pytest.raises(ValueError, match="one entry fewer"):
        LayeredEarth(resistivities=np.array([10.0, 100.0]),
                     thicknesses=np.array([1.0e3, 2.0e3]))


def test_model_rejects_non_positive_resistivity():
    with pytest.raises(ValueError, match="strictly positive"):
        LayeredEarth(resistivities=np.array([0.0]), thicknesses=np.array([]))


def test_model_rejects_negative_depth_lookup():
    with pytest.raises(ValueError, match="downward"):
        half_space(100.0).resistivity_at(np.array([-1.0]))


def test_period_must_be_positive():
    with pytest.raises(ValueError, match="strictly positive"):
        surface_impedance(half_space(100.0), np.array([0.0]))


def test_wavenumber_decays_downward():
    k = wavenumber(2.0 * np.pi / PERIODS, 100.0)
    assert np.all(k.real > 0.0)
    assert np.allclose(k.real, k.imag)


def test_half_space_returns_its_own_resistivity_and_phase():
    rho = 240.0
    z = surface_impedance(half_space(rho), PERIODS)
    assert np.allclose(apparent_resistivity(z, PERIODS), rho, rtol=1e-13)
    assert np.allclose(impedance_phase(z), 45.0, atol=1e-11)


def test_half_space_c_response_is_half_the_skin_depth():
    rho = 60.0
    c = c_response(surface_impedance(half_space(rho), PERIODS), PERIODS)
    delta = skin_depth(rho, PERIODS)
    assert np.allclose(c.real, delta / 2.0, rtol=1e-13)
    assert np.allclose(c.imag, -delta / 2.0, rtol=1e-13)


def test_recursion_matches_accumulated_layer_matrices():
    for model in ILLUSTRATIVE_MODELS.values():
        recursion = surface_impedance(model, PERIODS)
        matrices = surface_impedance_matrix(model, PERIODS)
        assert np.allclose(recursion, matrices, rtol=1e-11)


def test_splitting_a_uniform_layer_leaves_the_response_unchanged():
    reference = surface_impedance(half_space(75.0), PERIODS)
    split = LayeredEarth(resistivities=np.full(4, 75.0),
                         thicknesses=np.array([1.0e3, 7.0e3, 40.0e3]))
    assert np.allclose(surface_impedance(split, PERIODS), reference, rtol=1e-12)


def test_vanishing_layer_reduces_to_the_half_space_below():
    reference = surface_impedance(half_space(100.0), PERIODS)
    thin = two_layer(2.0, 1.0e-5, 100.0)
    assert np.allclose(surface_impedance(thin, PERIODS), reference, rtol=1e-7)


def test_reflection_coefficient_vanishes_for_a_matched_boundary():
    matched = two_layer(100.0, 10.0e3, 100.0)
    assert np.allclose(reflection_coefficient(matched, PERIODS, 0), 0.0, atol=1e-14)


def test_reflection_coefficient_tends_to_minus_one_above_a_good_conductor():
    contrast = two_layer(3000.0, 10.0e3, 0.03)
    r = reflection_coefficient(contrast, np.array([3000.0]), 0)[0]
    assert r.real < -0.99
    assert abs(r) <= 1.0 + 1e-12


def test_apparent_resistivity_lies_between_the_layer_resistivities():
    model = two_layer(10.0, 5.0e3, 1000.0)
    rho_a = apparent_resistivity(surface_impedance(model, PERIODS), PERIODS)
    assert rho_a.min() > 0.0
    assert rho_a.max() < 1000.0


def test_field_profile_reproduces_the_analytic_half_space_decay():
    rho, period = 100.0, 300.0
    delta = float(skin_depth(rho, period))
    depth = np.linspace(0.0, 4.0 * delta, 200)
    profile = field_profile(half_space(rho), period, depth)
    ratio = profile["electric"] / profile["electric"][0]
    assert np.allclose(ratio, np.exp(-(1.0 + 1.0j) * depth / delta), atol=1e-13)


def test_field_profile_is_continuous_across_an_interface():
    model = ILLUSTRATIVE_MODELS["four_layer"]
    boundary = model.interface_depths[2]
    above = field_profile(model, 200.0, np.array([boundary - 1.0e-4]))
    below = field_profile(model, 200.0, np.array([boundary + 1.0e-4]))
    assert above["electric"][0] == pytest.approx(below["electric"][0], rel=1e-7)
    assert above["magnetic"][0] == pytest.approx(below["magnetic"][0], rel=1e-7)


def test_surface_impedance_of_the_profile_matches_the_recursion():
    model = ILLUSTRATIVE_MODELS["four_layer"]
    profile = field_profile(model, 500.0, np.array([0.0]))
    direct = surface_impedance(model, np.array([500.0]))[0]
    assert profile["impedance"][0] == pytest.approx(direct, rel=1e-12)


def test_driven_sinusoid_returns_the_analytic_amplitude_and_phase():
    model = ILLUSTRATIVE_MODELS["four_layer"]
    period, samples_per_cycle = 300.0, 64
    dt = period / samples_per_cycle
    n = 96 * samples_per_cycle
    t = np.arange(n) * dt
    b_nt = 100.0 * np.sin(2.0 * np.pi * t / period)
    e = geoelectric_field(model, b_nt, dt, taper_fraction=0.2)["electric_mv_per_km"]

    window = slice(30 * samples_per_cycle, 60 * samples_per_cycle)
    projection = 2.0 * np.mean(e[window] * np.exp(-2.0j * np.pi * t[window] / period))
    z = surface_impedance(model, np.array([period]))[0]
    expected = np.abs(z) * (100.0 / NT_PER_TESLA / MU0) * MV_PER_KM_PER_V_PER_M

    assert np.abs(projection) == pytest.approx(expected, rel=1e-7)
    measured_phase = np.angle(projection) + 0.5 * np.pi
    assert np.angle(np.exp(1j * (measured_phase - np.angle(z)))) == pytest.approx(0.0, abs=1e-7)


def test_time_domain_rejects_a_gap():
    series = np.zeros(64)
    series[10] = np.nan
    with pytest.raises(ValueError, match="gap"):
        geoelectric_field(half_space(100.0), series, 1.0)


def test_resistive_ground_gives_a_larger_field_than_conductive_ground():
    storm = synthetic_storm(StormParameters(duration_s=3600.0))
    peaks = {}
    for rho in (10.0, 1000.0):
        e = geoelectric_field(half_space(rho), storm["magnetic_nt"],
                              storm["sample_interval_s"])["electric_mv_per_km"]
        peaks[rho] = np.abs(e).max()
    assert peaks[1000.0] > peaks[10.0]


def test_synthetic_storm_is_reproducible_from_its_seed():
    first = synthetic_storm(StormParameters(duration_s=1800.0))["magnetic_nt"]
    second = synthetic_storm(StormParameters(duration_s=1800.0))["magnetic_nt"]
    assert np.array_equal(first, second)


def test_intrinsic_impedance_scales_as_the_square_root_of_resistivity():
    omega = 2.0 * np.pi / np.array([100.0])
    assert intrinsic_impedance(omega, 400.0)[0] == pytest.approx(
        2.0 * intrinsic_impedance(omega, 100.0)[0], rel=1e-13)


def test_impedance_matches_bezpy_site1d():
    """Cross validation against an independent published implementation.

    bezpy returns the tensor in mV/km/nT in the order xx, xy, yx, yy, so the
    off diagonal entry converts to ohm by a factor of 1e3 times the permeability
    of free space.
    """
    bezpy_mt = pytest.importorskip("bezpy.mt")
    to_ohm = 1.0e3 * MU0
    for model in ILLUSTRATIVE_MODELS.values():
        site = bezpy_mt.Site1d(name="crosscheck",
                               thicknesses=list(model.thicknesses),
                               resistivities=list(model.resistivities))
        external = np.asarray(site.calcZ(1.0 / PERIODS)).reshape(4, -1)[1] * to_ohm
        assert np.allclose(external, surface_impedance(model, PERIODS), rtol=1e-11)


def test_bezpy_agrees_that_a_layered_earth_has_no_diagonal_impedance():
    bezpy_mt = pytest.importorskip("bezpy.mt")
    model = ILLUSTRATIVE_MODELS["four_layer"]
    site = bezpy_mt.Site1d(name="crosscheck",
                           thicknesses=list(model.thicknesses),
                           resistivities=list(model.resistivities))
    tensor = np.asarray(site.calcZ(1.0 / PERIODS)).reshape(4, -1)
    assert np.allclose(tensor[0], 0.0)
    assert np.allclose(tensor[3], 0.0)
    assert np.allclose(tensor[1], -tensor[2])


def test_time_series_matches_bezpy_convolve_fft():
    """The whole frequency domain path, not only the impedance.

    bezpy pads to the next power of two above twice the record, so a record that
    is itself a power of two is padded by four. The taper and the mean removal
    are disabled here because bezpy applies neither, which isolates the transfer
    function from the windowing choices.
    """
    bezpy_mt = pytest.importorskip("bezpy.mt")
    n_samples = 2 ** 12
    storm = synthetic_storm(StormParameters(duration_s=float(n_samples),
                                            sample_interval_s=1.0))
    magnetic = storm["magnetic_nt"] - storm["magnetic_nt"].mean()

    for model in ILLUSTRATIVE_MODELS.values():
        site = bezpy_mt.Site1d(name="crosscheck",
                               thicknesses=list(model.thicknesses),
                               resistivities=list(model.resistivities))
        external, _ = site.convolve_fft(np.zeros_like(magnetic), magnetic, dt=1.0)
        internal = geoelectric_field(model, magnetic, 1.0, taper_fraction=0.0,
                                     pad_factor=4)["electric_mv_per_km"]
        assert np.max(np.abs(internal - external)) < 1e-11 * np.max(np.abs(external))
