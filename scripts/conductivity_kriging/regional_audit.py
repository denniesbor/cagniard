"""
Role: Verify the saved regional predictions and their exclusion sets.
Description: Recompute prediction means, covariances, errors, and coverage
for every target and validate the regional membership independently.
Author: Dennies Bor
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from kriging import earth_coordinates, predict_profile
from models import ROOT, response
from regional import RESULTS, digest
from run import DATA, OUT, write_json


def audit() -> None:
    provenance = json.loads((RESULTS / 'computation_provenance.json').read_text())
    for name, expected in provenance['input_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Computational input changed: {name}')
    for name, expected in provenance['output_sha256'].items():
        if digest(RESULTS / name) != expected:
            raise ValueError(f'Computed output changed: {name}')
    sites = pd.read_csv(DATA / 'network_sites.csv')
    validation = pd.read_csv(RESULTS / 'validation.csv')
    membership = pd.read_csv(RESULTS / 'membership.csv')
    config = json.loads((RESULTS / 'configuration.json').read_text())
    native = np.load(DATA / 'native_observations.npz')
    local = np.load(OUT / 'local_profiles.npz')
    predictions = np.load(RESULTS / 'predictions.npz')
    np.testing.assert_array_equal(local['sites'], sites.site)
    coordinates = earth_coordinates(sites[['latitude', 'longitude']])
    distance = 2*6371*np.arcsin(np.clip(cdist(coordinates, coordinates)/(2*6371), 0, 1))
    baseline = pd.read_csv(OUT / 'validation.csv')
    baseline = baseline[baseline.propagate_inversion_uncertainty & baseline.buffer_km.eq(0)].set_index('site')
    total = 0
    for region in config['regions']:
        name = region['region']
        lat, lon = np.deg2rad(sites[['latitude', 'longitude']].to_numpy()).T
        centre_lat, centre_lon = np.deg2rad([region['centre_latitude'], region['centre_longitude']])
        haversine = np.sin((lat-centre_lat)/2)**2 + np.cos(lat)*np.cos(centre_lat)*np.sin((lon-centre_lon)/2)**2
        radial = 2*config['earth_radius_km']*np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
        actual = set(sites.site[radial <= region['radius_km']])
        assert actual == set(region['withheld_sites'])
        assert actual == set(validation.loc[validation.region.eq(name), 'site'])
        assert actual == set(membership.loc[membership.region.eq(name), 'site'])
        assert len(region['examples']) == len(set(region['examples'])) == config['examples_per_region'] == 10
        assert set(region['examples']) <= actual
        held = np.flatnonzero(sites.site.isin(actual).to_numpy())
        used = []
        for row in validation[validation.region.eq(name)].itertuples():
            i = int(np.flatnonzero(sites.site.eq(row.site).to_numpy())[0])
            key = f'{name}__{row.site}'
            train = predictions[key + '__training_indices']
            used.extend(train.tolist())
            np.testing.assert_allclose(radial[i], row.distance_from_centre_km, atol=1e-9)
            np.testing.assert_allclose(region['radius_km']-radial[i], row.distance_inside_gap_km, atol=1e-9)
            assert len(train) == len(np.unique(train)) == 24
            assert not np.isin(train, held).any()
            assert distance[np.ix_(train, held)].min() > 1.
            allowed = np.flatnonzero(distance[:, held].min(axis=1) > 1.)
            expected_train = allowed[np.argsort(distance[i, allowed])[:24]]
            np.testing.assert_array_equal(train, expected_train)
            mean, covariance, parameters = predict_profile(
                coordinates[train], local['mean_log10_sigma'][train],
                local['covariance_log10_sigma'][train], coordinates[i], True)
            np.testing.assert_allclose(mean, predictions[key + '__mean'], rtol=1e-12)
            np.testing.assert_allclose(covariance, predictions[key + '__covariance'], rtol=1e-12, atol=1e-12)
            assert np.linalg.eigvalsh(covariance).min() > 0
            assert parameters['length_km'] == row.length_km
            periods = native[row.site + '__periods']
            tensor = native[row.site + '__impedance']
            scalar = .5*(tensor[1] - tensor[2])
            central = response(mean, periods)
            full = np.zeros_like(tensor)
            full[1], full[2] = central, -central
            scalar_error = np.linalg.norm(central - scalar)/np.linalg.norm(scalar)
            tensor_error = np.linalg.norm(full - tensor)/np.linalg.norm(tensor)
            np.testing.assert_allclose([scalar_error, tensor_error, distance[i, train].min()],
                                       [row.scalar_relative_error, row.tensor_relative_error, row.nearest_km], rtol=1e-12)
            for quantity in ('real', 'imag', 'rho', 'phase'):
                interval = predictions[key + '__' + quantity + '_interval']
                assert interval.shape == (3, len(periods))
                assert np.isfinite(interval).all()
                assert (np.diff(interval, axis=0) >= 0).all()
            low = np.r_[predictions[key + '__real_interval'][0], predictions[key + '__imag_interval'][0]]
            high = np.r_[predictions[key + '__real_interval'][2], predictions[key + '__imag_interval'][2]]
            observed = np.r_[scalar.real, scalar.imag]
            coverage = np.mean((observed >= low) & (observed <= high))
            np.testing.assert_allclose(coverage, row.scalar_interval_coverage, atol=1e-14)
            reference = baseline.loc[row.site]
            np.testing.assert_allclose([row.loo_scalar_error, row.loo_tensor_error, row.loo_coverage, row.loo_nearest_km],
                                       [reference.scalar_relative_error, reference.tensor_relative_error,
                                        reference.scalar_interval_coverage, reference.nearest_km], rtol=1e-12)
            total += 1
        indices, counts = np.unique(used, return_counts=True)
        assert set(region['training_sites']) == set(sites.site.iloc[indices])
        training = pd.read_csv(RESULTS / 'training_sites.csv')
        training = training[training.region.eq(name)].set_index('site')
        assert set(training.index) == set(region['training_sites'])
        np.testing.assert_array_equal(training.loc[sites.site.iloc[indices], 'predictions_using_site'], counts)
    assert total == len(validation) == len(membership)
    write_json(RESULTS / 'verification.json', dict(
        verified_predictions=total, regions=len(config['regions']), examples_per_region=10,
        checks=['Input and computation hashes', 'All sites within the distance gap evaluated',
                'Complete regional exclusion and 1 km proximity guard', '24 nearest eligible profiles',
                'Recomputed kriging means and covariances', 'Positive conditional covariance',
                'Recomputed scalar and tensor errors', 'Finite ordered response ranges',
                'Recomputed response coverage', 'Matched single-site baselines', 'Actual training sites and use counts'],
    ))
    print(f'Verified all {total} regional predictions and their complete exclusion sets', flush=True)


if __name__ == '__main__':
    audit()
