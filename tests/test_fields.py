"""
Role: Verify depth impedance independently of attenuated field amplitudes.
Description: Check analytic impedances below opaque layers, the local field
ratio at moderate depths, and rejection of nonfinite physical inputs.
Author: Dennies Bor
"""

import numpy as np
import pytest

from mt_tl.fields import field_profile
from mt_tl.impedance import surface_impedance
from mt_tl.model import LayeredEarth, half_space


def test_half_space_impedance_survives_field_underflow():
    model = half_space(100.)
    result = field_profile(model, 1., np.array([1.e8]))
    assert result['electric'][0] == result['magnetic'][0] == 0
    np.testing.assert_allclose(result['impedance'], surface_impedance(model, [1.]), rtol=1e-14)


def test_impedance_below_an_opaque_layer_uses_the_underlying_medium():
    model = LayeredEarth(np.array([1., 1000.]), np.array([1.e8]))
    result = field_profile(model, 1., np.array([1.e8, 2.e8]))
    np.testing.assert_array_equal(result['electric'], 0)
    np.testing.assert_array_equal(result['magnetic'], 0)
    np.testing.assert_allclose(result['impedance'], surface_impedance(half_space(1000.), [1.])[0], rtol=1e-14)


def test_local_impedance_matches_field_ratio_before_underflow():
    model = LayeredEarth(np.array([10., 100., 1000.]), np.array([1000., 10000.]))
    depth = np.array([0., 500., 1000., 5000., 11000., 50000.])
    result = field_profile(model, 100., depth)
    np.testing.assert_allclose(result['impedance'], result['electric'] / result['magnetic'], rtol=1e-13)


def test_impedance_does_not_depend_on_zero_drive_amplitude():
    model = half_space(100.)
    result = field_profile(model, 10., np.array([0., 1000.]), surface_h=0j)
    np.testing.assert_allclose(result['impedance'], surface_impedance(model, [10.])[0], rtol=1e-14)


@pytest.mark.parametrize('depth', [np.nan, np.inf, -np.inf, -1.])
def test_invalid_depth_is_rejected(depth):
    with pytest.raises(ValueError, match='depth must be finite and nonnegative'):
        field_profile(half_space(100.), 1., np.array([depth]))


@pytest.mark.parametrize('period', [np.nan, np.inf, 0., -1.])
def test_invalid_period_is_rejected(period):
    with pytest.raises(ValueError, match='period must be finite and strictly positive'):
        field_profile(half_space(100.), period, np.array([0.]))
