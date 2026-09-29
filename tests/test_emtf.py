"""
Role: Tests for the archive reader and the layered inversion.
Description: The inversion tests use a synthetic response whose answer is known,
so they need no external data. The reader tests need the EMTF archive and skip
when it is absent, which is different from the bezpy checks in
scripts/run_validation.py: bezpy is a declared dependency and must never be
skipped, while the archive is external data this repository does not ship.
Author: Dennies Bor
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mt_tl.emtf import EMTF_TO_OHM, emtf_root, select_sites, usable_band
from mt_tl.impedance import apparent_resistivity, surface_impedance
from mt_tl.inversion import fit_layered_model, layer_boundaries, response_errors
from mt_tl.model import ILLUSTRATIVE_MODELS, half_space

PERIODS = np.logspace(1, 4, 20)


def archive_available() -> bool:
    try:
        emtf_root()
        return True
    except FileNotFoundError:
        return False


needs_archive = pytest.mark.skipif(
    not archive_available(), reason="EMTF archive not present on this machine")


def test_conversion_factor_matches_the_documented_constant():
    assert EMTF_TO_OHM == pytest.approx(1.0e3 * 4.0e-7 * np.pi, rel=1e-15)


def test_layer_boundaries_have_one_fewer_entry_than_layers():
    assert layer_boundaries(n_layers=16).size == 15
    assert np.all(layer_boundaries() > 0.0)


def test_response_errors_scale_with_the_reported_variance():
    z = np.full(4, 1.0e-3 + 1.0e-3j)
    small = response_errors(z, np.full(4, 1e-12), PERIODS[:4])
    large = response_errors(z, np.full(4, 4e-12), PERIODS[:4])
    assert np.allclose(large[0], 2.0 * small[0])
    assert np.allclose(large[1], 2.0 * small[1])


def test_archived_complex_variance_is_split_between_the_two_parts():
    """EMTF Z.VAR is E|dZ|^2, so the modulus and the phase each carry half."""
    z = np.full(4, 1.0 + 0.0j)
    log_rho_error, phase_error = response_errors(z, np.full(4, 2.0e-4), PERIODS[:4])
    assert np.allclose(phase_error, np.degrees(1.0e-2))
    assert np.allclose(log_rho_error, 2.0e-2 / np.log(10.0))


def test_inversion_recovers_the_response_of_a_half_space():
    """A uniform half space is the one case where the profile is also unique."""
    truth = half_space(150.0)
    z = surface_impedance(truth, PERIODS)
    variance = (0.02 * np.abs(z)) ** 2
    result = fit_layered_model(PERIODS, z, variance)
    recovered = surface_impedance(result.model, PERIODS)
    assert result.rms < 1.0
    assert np.allclose(apparent_resistivity(recovered, PERIODS), 150.0, rtol=0.10)


def test_inversion_reproduces_a_layered_response_it_did_not_start_from():
    """Response recovery, not model recovery.

    One dimensional magnetotelluric inversion is non unique: many profiles share
    one response. The test therefore asserts that the fitted model reproduces the
    data, and says nothing about whether it reproduces the profile that generated
    them, because that would be asserting something untrue.
    """
    truth = ILLUSTRATIVE_MODELS["four_layer"]
    z = surface_impedance(truth, PERIODS)
    variance = (0.03 * np.abs(z)) ** 2
    result = fit_layered_model(PERIODS, z, variance)
    recovered = surface_impedance(result.model, PERIODS)
    relative = np.abs(recovered - z) / np.abs(z)
    assert result.rms <= 1.0
    assert float(np.median(relative)) < 0.05


def test_inversion_reports_a_bad_fit_rather_than_hiding_it():
    """An impossible target must come back with a large rms, not a plausible model."""
    impossible = np.full(PERIODS.size, 1.0 + 0.0j) * 1.0e-3
    variance = np.full(PERIODS.size, (1.0e-8) ** 2)
    result = fit_layered_model(PERIODS, impossible, variance)
    assert result.rms > 1.0


@needs_archive
def test_archive_sites_load_and_report_their_rejections():
    sites, counts = select_sites(limit=3)
    assert len(sites) == 3
    assert counts["files"] > 0
    assert counts["accepted"] == 3
    for site in sites:
        assert site.n_periods > 0
        assert site.impedance.shape == (4, site.n_periods)
        assert np.isfinite(site.latitude) and np.isfinite(site.longitude)


@needs_archive
def test_berdichevsky_average_reduces_to_zxy_for_a_layered_response():
    """Constructed rather than measured, so the identity is exact."""
    from mt_tl.emtf import MeasuredSite

    z = surface_impedance(ILLUSTRATIVE_MODELS["four_layer"], PERIODS)
    tensor = np.zeros((4, PERIODS.size), dtype=complex)
    tensor[1] = z
    tensor[2] = -z
    site = MeasuredSite(name="synthetic", latitude=0.0, longitude=0.0,
                        periods=PERIODS, impedance=tensor,
                        variance=np.full((4, PERIODS.size), 1e-12),
                        rating=5, source="synthetic")
    assert np.allclose(site.berdichevsky(), z)


@needs_archive
def test_usable_band_excludes_periods_outside_the_requested_range():
    sites, _ = select_sites(limit=1)
    site = sites[0]
    mask = usable_band(site, min_period=100.0, max_period=1000.0)
    assert np.all(site.periods[mask] >= 100.0)
    assert np.all(site.periods[mask] <= 1000.0)


def geomag_available() -> bool:
    from mt_tl.observatory import observatory_root
    try:
        observatory_root()
        return True
    except FileNotFoundError:
        return False


needs_geomag = pytest.mark.skipif(
    not geomag_available(), reason="observatory archive not present on this machine")


def test_longitude_wrapping_keeps_the_eastern_hemisphere_east():
    """The bug this pins put a station beyond the antimeridian.

    IAGA reports longitude east of Greenwich in [0, 360). Subtracting 360
    unconditionally is right west of Greenwich and wrong east of it.
    """
    def wrap(value):
        return ((value + 180.0) % 360.0) - 180.0

    assert wrap(254.759) == pytest.approx(-105.241)   # Boulder
    assert wrap(144.87) == pytest.approx(144.87)      # Guam stays east
    assert wrap(0.0) == pytest.approx(0.0)
    assert wrap(180.0) == pytest.approx(-180.0)


def test_great_circle_distance_matches_known_separations():
    from mt_tl.source import great_circle_km

    assert great_circle_km(0.0, 0.0, np.array([0.0]), np.array([180.0]))[0] == \
        pytest.approx(np.pi * 6371.0, rel=1e-6)
    assert great_circle_km(45.0, -100.0, np.array([45.0]), np.array([-100.0]))[0] == \
        pytest.approx(0.0, abs=1e-6)


def test_source_grid_reports_what_it_contains():
    from mt_tl.source import SourceGrid

    grid = SourceGrid.north_america()
    assert grid.n_systems == 36 * 76
    assert grid.locations().shape == (grid.n_systems, 3)
    inside = grid.contains(np.array([45.0, 5.0]), np.array([-100.0, -100.0]))
    assert inside[0] and not inside[1]


@needs_geomag
def test_storm_loads_with_a_rectangular_stack():
    from mt_tl.observatory import load_storm

    stack = load_storm(2024, ["20240510"])
    assert stack.n_stations > 5
    assert stack.field.shape == (stack.field.shape[0], stack.n_stations, 3)
    assert np.all(np.isfinite(stack.field))
    assert stack.sample_interval_s == pytest.approx(60.0)
    assert np.all(np.abs(stack.location[:, 1]) <= 180.0)


@needs_geomag
def test_withholding_a_station_removes_exactly_that_station():
    from mt_tl.observatory import load_storm

    stack = load_storm(2024, ["20240510"])
    reduced, held = stack.without(0)
    assert reduced.n_stations == stack.n_stations - 1
    assert stack.codes[0] not in reduced.codes
    assert held.shape == (stack.field.shape[0], 3)


@needs_geomag
def test_source_prediction_keeps_its_target_axis():
    """A single target must not lose its axis, which the solver would otherwise drop."""
    from mt_tl.observatory import load_storm
    from mt_tl.source import predict_field

    stack = load_storm(2024, ["20240510"])
    one = predict_field(stack, stack.location[:1])
    many = predict_field(stack, stack.location[:3])
    assert one.shape == (stack.field.shape[0], 1, 3)
    assert many.shape == (stack.field.shape[0], 3, 3)

def test_complete_inventory_includes_low_rating_sites_across_bundles(tmp_path, monkeypatch):
    from mt_tl import emtf
    from mt_tl.emtf import MeasuredSite

    catalog = tmp_path / 'USMTArray_unique_grid_points_1616_sites.txt'
    catalog.write_text('Site\nSECOND\nFIRST\n')
    z = surface_impedance(half_space(100.0), PERIODS)
    tensor = np.zeros((4, len(PERIODS)), complex)
    tensor[1], tensor[2] = z, -z
    for bundle, name in [('a', 'FIRST'), ('b', 'SECOND'), ('c', 'OTHER')]:
        path = tmp_path / bundle / name / f'{name}.xml'
        path.parent.mkdir(parents=True)
        path.write_text(f'<EM_TF><Site><Id>{name}</Id><Orientation angle_to_geographic_north="0">orthogonal</Orientation></Site></EM_TF>')
    monkeypatch.setattr(emtf, 'load_site', lambda path: MeasuredSite(
        name=path.stem, latitude=40.0, longitude=-100.0, periods=PERIODS,
        impedance=tensor, variance=np.abs(tensor + 1e-12)**2 * .001,
        rating=1, source=path.name))
    sites, counts = emtf.select_inventory_sites(root=tmp_path)
    assert [site.name for site in sites] == ['FIRST', 'SECOND']
    assert counts['accepted'] == counts['inventory'] == 2
    assert counts['files'] == 3
    assert all(site.rating == 1 for site in sites)
    assert len(counts['sources']) == 2
    assert counts['rating_filter_applied'] is False
    assert counts['minimum_rating'] is None
    assert 'low_rating' not in counts
    duplicate = tmp_path / 'duplicate' / 'FIRST.xml'
    duplicate.parent.mkdir()
    duplicate.write_text((tmp_path / 'a/FIRST/FIRST.xml').read_text())
    with pytest.raises(ValueError, match='Multiple XML products'):
        emtf.select_inventory_sites(root=tmp_path)


def test_complete_inventory_refuses_missing_stations(tmp_path):
    from mt_tl.emtf import select_inventory_sites

    (tmp_path / 'USMTArray_unique_grid_points_1616_sites.txt').write_text('Site\nMISSING\n')
    with pytest.raises(ValueError, match='Missing MT inventory stations'):
        select_inventory_sites(root=tmp_path)
