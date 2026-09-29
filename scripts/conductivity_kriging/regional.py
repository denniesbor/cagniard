"""
Role: Test conductivity kriging across regions with all MT sites withheld.
Description: Equal-radius geographic gaps exclude sites across administrative
borders. Predictions use retained profiles from the full USGS inventory.
Author: Dennies Bor
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from cartopy.geodesic import Geodesic
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon

from kriging import earth_coordinates, predict_profile, training_indices
from models import ROOT, MU0, gaussian_draws, response
from run import DATA, DRAWS, HERE, OUT, write_json

REGION_CENTRES = {
    'Mid-Atlantic': (37.5, -79.0),
    'Central Plains': (38.5, -98.5),
    'Pacific Northwest': (47.0, -120.0),
    'Southern Rockies': (38.5, -106.0),
    'Central Texas': (31.0, -99.0),
    'Northern New England': (45.0, -69.5),
}
REGIONS = tuple(REGION_CENTRES)
GAP_RADIUS_KM = 200.
EARTH_RADIUS_KM = 6371.
RESULTS = OUT / 'regional_withholding'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def region_slug(name: str) -> str:
    return name.lower().replace(' ', '_').replace('-', '_')


def distances_from_centre(latlon: np.ndarray, centre: tuple[float, float]) -> np.ndarray:
    """Great-circle distances on the sphere used for neighbour selection."""
    points = earth_coordinates(latlon)
    origin = earth_coordinates(np.asarray([centre]))
    chord = cdist(points, origin)[:, 0]
    return 2*EARTH_RADIUS_KM*np.arcsin(np.clip(chord/(2*EARTH_RADIUS_KM), 0, 1))


def region_geometries(regions: list[dict]) -> dict:
    """Draw spherical distance circles, independent of administrative outlines."""
    geodesic = Geodesic(radius=EARTH_RADIUS_KM*1000, flattening=0)
    return {r['region']: Polygon(geodesic.circle(
        r['centre_longitude'], r['centre_latitude'], r['radius_km']*1000,
        n_samples=361)) for r in regions}


def regional_training_mask(distances: np.ndarray, held: np.ndarray,
                           eligible: np.ndarray) -> np.ndarray:
    """Remove the full region and records within 1 km of any withheld site."""
    if len(held) == 0:
        raise ValueError('A region must contain at least one withheld site')
    keep = eligible.copy()
    keep[held] = False
    keep &= distances[:, held].min(axis=1) > 1.
    if keep.sum() < 24:
        raise ValueError('Fewer than 24 profiles remain outside the region')
    return keep


def geographic_examples(coordinates: np.ndarray, held: np.ndarray,
                        count: int = 10) -> np.ndarray:
    """Select a central site, then maximize distance to the selected sites."""
    if len(held) < count:
        raise ValueError(f'Region has fewer than {count} sites')
    points = coordinates[held]
    selected = [int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = cdist(points, points)
    while len(selected) < count:
        separation = distance[:, selected].min(axis=1)
        separation[selected] = -np.inf
        selected.append(int(np.argmax(separation)))
    return held[np.asarray(selected)]


def verify_inputs() -> dict:
    previous = json.loads((OUT / 'provenance.json').read_text())
    for name in ('models.py', 'kriging.py', 'run.py'):
        if digest(HERE / name) != previous['study_sources'][name]:
            raise ValueError(f'Numerical method differs from the baseline: {name}')
    for name, expected in previous['input_files'].items():
        if digest(DATA / name) != expected:
            raise ValueError(f'Input differs from the baseline: {name}')
    paths = [DATA / n for n in previous['input_files']]
    paths += [OUT / n for n in ('local_profiles.npz', 'local_fits.csv', 'validation.csv',
                                'configuration.json')]
    paths += [HERE / n for n in ('models.py', 'kriging.py', 'run.py', 'regional.py')]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def run_regional() -> None:
    RESULTS.mkdir(exist_ok=True)
    input_hashes = verify_inputs()
    sites = pd.read_csv(DATA / 'network_sites.csv')
    fitted = pd.read_csv(OUT / 'local_fits.csv')
    local = np.load(OUT / 'local_profiles.npz')
    measurements = np.load(DATA / 'native_observations.npz')
    if not np.array_equal(sites.site, local['sites']) or not np.array_equal(sites.site, fitted.site):
        raise ValueError('Station order differs between cached inputs')
    coordinates = earth_coordinates(sites[['latitude', 'longitude']])
    distances = 2 * 6371 * np.arcsin(np.clip(cdist(coordinates, coordinates) / (2 * 6371), 0, 1))
    eligible = fitted.converged.to_numpy() & np.isfinite(local['mean_log10_sigma']).all(axis=1)
    means, covariances = local['mean_log10_sigma'], local['covariance_log10_sigma']
    baseline = pd.read_csv(OUT / 'validation.csv')
    baseline = baseline[baseline.propagate_inversion_uncertainty]
    nearest = baseline[baseline.buffer_km.eq(0)].set_index('site')
    gap = baseline[baseline.buffer_km.eq(150)].set_index('site')
    rng = np.random.default_rng(24092026)
    initial_state = rng.bit_generator.state
    outputs, rows, membership, regions, training_records = {}, [], [], [], []
    for region in REGIONS:
        radial_distance = distances_from_centre(
            sites[['latitude', 'longitude']].to_numpy(), REGION_CENTRES[region])
        mask = radial_distance <= GAP_RADIUS_KM
        held = np.flatnonzero(mask)
        keep = regional_training_mask(distances, held, eligible)
        examples = geographic_examples(coordinates, held)
        example_letters = {int(index): chr(97 + k) for k, index in enumerate(examples)}
        regions.append(dict(region=region,
                            centre_latitude=REGION_CENTRES[region][0],
                            centre_longitude=REGION_CENTRES[region][1],
                            radius_km=GAP_RADIUS_KM,
                            withheld_sites=sites.site.iloc[held].tolist(),
                            examples=sites.site.iloc[examples].tolist(),
                            retained_count=int(keep.sum()),
                            additional_proximity_exclusions=sites.site[eligible & ~mask & ~keep].tolist()))
        used_indices = []
        for i in held:
            name = sites.site.iloc[i]
            train = training_indices(distances, int(i), 0., keep)
            if len(train) != 24 or np.isin(train, held).any():
                raise ValueError(f'Invalid regional training set: {region}, {name}')
            used_indices.extend(train.tolist())
            mean, covariance, parameters = predict_profile(
                coordinates[train], means[train], covariances[train], coordinates[i], True)
            periods = measurements[name + '__periods']
            tensor = measurements[name + '__impedance']
            scalar = .5 * (tensor[1] - tensor[2])
            central = response(mean, periods)
            draws = gaussian_draws(mean, covariance, DRAWS, rng)
            simulated = response(draws, periods)
            key = f'{region}__{name}'
            outputs[key + '__mean'] = mean
            outputs[key + '__covariance'] = covariance
            outputs[key + '__training_indices'] = train
            for suffix, values in (('real', simulated.real), ('imag', simulated.imag),
                                   ('rho', abs(simulated)**2 / (2*np.pi/periods*MU0)),
                                   ('phase', np.angle(simulated, deg=True))):
                outputs[key + '__' + suffix + '_interval'] = np.quantile(values, [.025, .5, .975], axis=0)
            lower = np.r_[outputs[key + '__real_interval'][0], outputs[key + '__imag_interval'][0]]
            upper = np.r_[outputs[key + '__real_interval'][2], outputs[key + '__imag_interval'][2]]
            observed = np.r_[scalar.real, scalar.imag]
            full = np.zeros_like(tensor)
            full[1], full[2] = central, -central
            rows.append(dict(
                region=region, site=name, n_periods=len(periods),
                distance_from_centre_km=float(radial_distance[i]),
                distance_inside_gap_km=float(GAP_RADIUS_KM-radial_distance[i]),
                nearest_km=float(distances[i, train].min()),
                furthest_neighbour_km=float(distances[i, train].max()),
                scalar_relative_error=float(np.linalg.norm(central - scalar) / np.linalg.norm(scalar)),
                tensor_relative_error=float(np.linalg.norm(full - tensor) / np.linalg.norm(tensor)),
                scalar_interval_coverage=float(np.mean((observed >= lower) & (observed <= upper))),
                loo_scalar_error=float(nearest.loc[name, 'scalar_relative_error']),
                loo_tensor_error=float(nearest.loc[name, 'tensor_relative_error']),
                loo_coverage=float(nearest.loc[name, 'scalar_interval_coverage']),
                loo_nearest_km=float(nearest.loc[name, 'nearest_km']),
                gap150_scalar_error=float(gap.loc[name, 'scalar_relative_error']),
                **parameters,
            ))
            membership.append(dict(region=region, site=name, latitude=float(sites.latitude.iloc[i]),
                                   longitude=float(sites.longitude.iloc[i]),
                                   distance_from_centre_km=float(radial_distance[i]),
                                   example_row=example_letters.get(int(i), '')))
        unique, counts = np.unique(used_indices, return_counts=True)
        regions[-1]['training_sites'] = sites.site.iloc[unique].tolist()
        for index, count in zip(unique, counts):
            training_records.append(dict(region=region, site=sites.site.iloc[index],
                                         latitude=float(sites.latitude.iloc[index]),
                                         longitude=float(sites.longitude.iloc[index]),
                                         predictions_using_site=int(count)))
        print(f'{region}: predicted all {len(held)} withheld sites from outside the region', flush=True)
    validation = pd.DataFrame(rows)
    validation.to_csv(RESULTS / 'validation.csv', index=False)
    pd.DataFrame(membership).to_csv(RESULTS / 'membership.csv', index=False)
    pd.DataFrame(training_records).to_csv(RESULTS / 'training_sites.csv', index=False)
    np.savez_compressed(RESULTS / 'predictions.npz', **outputs)
    write_json(RESULTS / 'configuration.json', dict(
        regions=regions, network_sites=len(sites), neighbours=24, conditional_draws=DRAWS,
        examples_per_region=10,
        gap_radius_km=GAP_RADIUS_KM, earth_radius_km=EARTH_RADIUS_KM,
        boundaries='Great-circle distance <= 200 km from each listed geographic centre',
        boundary_interpretation='Administrative and geological boundaries do not enter gap membership or kriging',
        exclusion='All sites inside each distance gap, plus records within 1 km of any withheld site',
        evaluation='Every withheld site, with native measured periods',
        example_selection='Central site, then maximum separation from selected sites, using coordinates only',
        physical_model='Existing ten-layer model and uncertainty-aware multivariate ordinary kriging',
        spatial_fit='Retained profiles only, separately at each target',
        conditional_generator_initial_state=initial_state,
    ))
    write_json(RESULTS / 'computation_provenance.json', dict(
        input_sha256=input_hashes,
        packages={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pandas', 'shapely', 'cartopy')},
        output_sha256={name: digest(RESULTS / name) for name in ('validation.csv', 'membership.csv', 'training_sites.csv', 'predictions.npz', 'configuration.json')},
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'predict', 'report'), default='all')
    args = parser.parse_args()
    if args.stage in ('all', 'predict'):
        run_regional()
    if args.stage in ('all', 'report'):
        from regional_reporting import report
        report()


if __name__ == '__main__':
    main()
