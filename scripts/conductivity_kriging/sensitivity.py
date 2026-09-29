"""
Role: Sensitivity of the regional kriging results to their fixed choices.
Description: Repeats the regional withholding predictions while varying one
choice at a time: the process nugget, the mixture of sample and smooth depth
covariance, the floor on depth standard deviations, the candidate correlation
lengths, whether inversion variance is removed from the sample covariance,
whether inversion covariance is propagated, and the local prior. It adds two
simple predictors as baselines: the fitted profile of the nearest retained site,
and the mean of the 24 retained profiles. The predictor is reimplemented here
with its constants exposed, because kriging.py is hashed by the regional
pipeline and must not change. The unmodified setting must reproduce the stored
regional predictions before any variant is reported. Results go to
results/regional_withholding/sensitivity.csv and sensitivity.json.
Author: Dennies Bor
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

from kriging import correlation, earth_coordinates, training_indices
from models import DEPTH_M, MU0, N_LAYERS, gaussian_draws, response
from regional import (GAP_RADIUS_KM, REGION_CENTRES, REGIONS, distances_from_centre,
                      regional_training_mask)
from run import DATA, DRAWS, OUT

RESULTS = OUT / 'regional_withholding'
SEED = 29092026

BASELINE = dict(nugget=0.1, mix=0.5, sd_floor=0.2, diag_sd=0.05,
                lengths=(50., 100., 200., 400.), propagate=True, deconvolve=False)

VARIANTS = {
    'baseline': {},
    'nugget 0.05': dict(nugget=0.05),
    'nugget 0.2': dict(nugget=0.2),
    'sample covariance only': dict(mix=1.0),
    'smooth covariance only': dict(mix=0.0),
    'standard deviation floor 0.1': dict(sd_floor=0.1),
    'standard deviation floor 0.4': dict(sd_floor=0.4),
    'correlation length 100 km only': dict(lengths=(100.,)),
    'correlation length 400 km only': dict(lengths=(400.,)),
    'inversion variance removed from sample covariance': dict(deconvolve=True),
    'inversion covariance not propagated': dict(propagate=False),
}

PRIOR_VARIANTS = {
    'prior adjacent sd 0.5': (0.5, 2.0),
    'prior adjacent sd 1.5': (1.5, 2.0),
}


def predict(coordinates, means, covariances, target, *, nugget, mix, sd_floor,
            diag_sd, lengths, propagate, deconvolve):
    """kriging.predict_profile with its constants as arguments."""
    n, layers = means.shape
    distance = cdist(coordinates, coordinates)
    cross_distance = cdist(coordinates, np.atleast_2d(target))[:, 0]
    observed_cov = np.atleast_2d(np.cov(means, rowvar=False))
    if deconvolve:
        observed_cov = observed_cov - np.mean(covariances, axis=0)
        values, vectors = np.linalg.eigh(0.5 * (observed_cov + observed_cov.T))
        observed_cov = (vectors * np.maximum(values, 0.0)) @ vectors.T
    z = np.log1p(DEPTH_M / 1000)
    vertical = np.exp(-abs(z[:, None] - z[None, :]))
    scales = np.sqrt(np.maximum(np.diag(observed_cov), sd_floor ** 2))
    depth_cov = mix * observed_cov + (1 - mix) * vertical * scales[:, None] * scales[None, :]
    depth_cov += np.eye(layers) * diag_sd ** 2
    noise = block_diag(*covariances) if propagate else np.zeros((n * layers, n * layers))
    design = np.tile(np.eye(layers), (n, 1))
    values = means.reshape(-1)
    best = None
    for length in lengths:
        spatial = correlation(distance, length)
        spatial_cross = correlation(cross_distance, length)
        spatial.flat[::n + 1] += nugget
        matrix = np.kron(spatial, depth_cov) + noise
        factor = cho_factor(matrix, lower=True, check_finite=False)
        solved = cho_solve(factor, np.column_stack([design, values]), check_finite=False)
        q = design.T @ solved[:, :layers]
        qfactor = cho_factor(q, lower=True, check_finite=False)
        intercept = cho_solve(qfactor, design.T @ solved[:, -1], check_finite=False)
        residual = values - design @ intercept
        alpha = solved[:, -1] - solved[:, :layers] @ intercept
        score = (2 * np.log(np.diag(factor[0])).sum() + 2 * np.log(np.diag(qfactor[0])).sum()
                 + residual @ alpha)
        if best is None or score < best[0]:
            best = (score, factor, solved[:, :layers], qfactor, intercept, alpha, spatial_cross)
    _, factor, ki_design, qfactor, intercept, alpha, spatial_cross = best
    cross = np.kron(spatial_cross[None, :], depth_cov)
    mean = intercept + cross @ alpha
    mean_factor = np.eye(layers) - cross @ ki_design
    covariance = (1 + nugget) * depth_cov - cross @ cho_solve(factor, cross.T, check_finite=False)
    covariance += mean_factor @ cho_solve(qfactor, mean_factor.T, check_finite=False)
    return mean, 0.5 * (covariance + covariance.T)


def infer_with_prior(periods, tensor, variance, adjacent_sd, reference_sd):
    """models.infer_profile with the prior standard deviations as arguments."""
    d = np.diff(np.eye(N_LAYERS), axis=0)
    root = np.linalg.cholesky(d.T @ d / adjacent_sd ** 2
                              + np.eye(N_LAYERS) / reference_sd ** 2).T
    scalar = .5 * (tensor[1] - tensor[2])
    error = np.maximum(np.sqrt(.125 * (variance[1] + variance[2])), .05 * np.abs(scalar))

    def residual(m):
        delta = (response(m, periods) - scalar) / error
        return np.r_[delta.real, delta.imag, root @ (m + 2.)]

    initial = -np.log10(np.median(abs(scalar) ** 2 / (2 * np.pi / periods * MU0)))
    best = None
    for start in (initial, -2.):
        fit = least_squares(residual, np.full(N_LAYERS, start), max_nfev=180,
                            ftol=1e-8, xtol=1e-8, gtol=1e-8)
        if best is None or fit.cost < best.cost:
            best = fit
    covariance = cho_solve(cho_factor(best.jac.T @ best.jac, lower=True), np.eye(N_LAYERS))
    return best.x, covariance, bool(best.success)


def _refit(args):
    name, periods, tensor, variance, adjacent_sd, reference_sd = args
    return name, infer_with_prior(periods, tensor, variance, adjacent_sd, reference_sd)


def _metrics(profile, covariance, periods, tensor, rng):
    scalar = .5 * (tensor[1] - tensor[2])
    central = response(profile, periods)
    full = np.zeros_like(tensor)
    full[1], full[2] = central, -central
    rho_pred = abs(central) ** 2 / (2 * np.pi / periods * MU0)
    rho_obs = abs(scalar) ** 2 / (2 * np.pi / periods * MU0)
    out = dict(scalar_error=float(np.linalg.norm(central - scalar) / np.linalg.norm(scalar)),
               tensor_error=float(np.linalg.norm(full - tensor) / np.linalg.norm(tensor)),
               max_rho_factor=float(np.max(np.maximum(rho_pred / rho_obs, rho_obs / rho_pred))))
    if covariance is not None:
        simulated = response(gaussian_draws(profile, covariance, DRAWS, rng), periods)
        lower = np.r_[np.quantile(simulated.real, .025, axis=0), np.quantile(simulated.imag, .025, axis=0)]
        upper = np.r_[np.quantile(simulated.real, .975, axis=0), np.quantile(simulated.imag, .975, axis=0)]
        observed = np.r_[scalar.real, scalar.imag]
        out['coverage'] = float(np.mean((observed >= lower) & (observed <= upper)))
    return out


def regional_targets(sites, eligible, distances, coordinates):
    targets = []
    for region in REGIONS:
        radial = distances_from_centre(sites[['latitude', 'longitude']].to_numpy(),
                                       REGION_CENTRES[region])
        held = np.flatnonzero(radial <= GAP_RADIUS_KM)
        keep = regional_training_mask(distances, held, eligible)
        for i in held:
            targets.append((region, int(i), training_indices(distances, int(i), 0., keep)))
    return targets


def evaluate(name, options, means, covariances, targets, sites, coordinates, measurements,
             stored=None):
    settings = dict(BASELINE, **options)
    rng = np.random.default_rng(SEED)
    rows, worst = [], 0.0
    for region, i, train in targets:
        site = sites.site.iloc[i]
        mean, covariance = predict(coordinates[train], means[train], covariances[train],
                                   coordinates[i], **settings)
        if stored is not None:
            worst = max(worst, float(np.max(abs(mean - stored[f'{region}__{site}__mean']))))
        rows.append(dict(setting=name, region=region, site=site,
                         **_metrics(mean, covariance, measurements[site + '__periods'],
                                    measurements[site + '__impedance'], rng)))
    return rows, worst


def baselines(means, targets, sites, measurements):
    rows = []
    for region, i, train in targets:
        site = sites.site.iloc[i]
        periods, tensor = measurements[site + '__periods'], measurements[site + '__impedance']
        rows.append(dict(setting='nearest retained profile', region=region, site=site,
                         **_metrics(means[train[0]], None, periods, tensor, None)))
        rows.append(dict(setting='mean of retained profiles', region=region, site=site,
                         **_metrics(means[train].mean(axis=0), None, periods, tensor, None)))
    return rows


def summarise(frame):
    summary = []
    for name, group in frame.groupby('setting', sort=False):
        entry = dict(setting=name, targets=len(group),
                     median_scalar_error=float(group.scalar_error.median()),
                     median_tensor_error=float(group.tensor_error.median()),
                     targets_with_factor_100=int((group.max_rho_factor >= 100).sum()))
        if 'coverage' in group and group.coverage.notna().all():
            by_region = group.groupby('region').coverage.mean()
            entry.update(mean_coverage=float(group.coverage.mean()),
                         regional_coverage_low=float(by_region.min()),
                         regional_coverage_high=float(by_region.max()))
        summary.append(entry)
    return summary


def main() -> None:
    sites = pd.read_csv(DATA / 'network_sites.csv')
    fitted = pd.read_csv(OUT / 'local_fits.csv')
    local = np.load(OUT / 'local_profiles.npz')
    measurements = np.load(DATA / 'native_observations.npz')
    stored = np.load(RESULTS / 'predictions.npz')
    coordinates = earth_coordinates(sites[['latitude', 'longitude']])
    distances = 2 * 6371 * np.arcsin(np.clip(cdist(coordinates, coordinates) / (2 * 6371), 0, 1))
    eligible = fitted.converged.to_numpy() & np.isfinite(local['mean_log10_sigma']).all(axis=1)
    means, covariances = local['mean_log10_sigma'], local['covariance_log10_sigma']
    targets = regional_targets(sites, eligible, distances, coordinates)

    rows = []
    for name, options in VARIANTS.items():
        result, worst = evaluate(name, options, means, covariances, targets, sites, coordinates,
                                 measurements, stored if name == 'baseline' else None)
        if name == 'baseline' and worst > 1e-8:
            raise RuntimeError(f'Reimplemented predictor departs from stored means by {worst}')
        rows += result
        print(f'{name}: done', flush=True)
    rows += baselines(means, targets, sites, measurements)

    names = sites.site.tolist()
    for name, (adjacent_sd, reference_sd) in PRIOR_VARIANTS.items():
        jobs = [(n, measurements[n + '__periods'], measurements[n + '__impedance'],
                 measurements[n + '__variance'], adjacent_sd, reference_sd) for n in names]
        with ProcessPoolExecutor(max_workers=6) as pool:
            refit = dict(pool.map(_refit, jobs, chunksize=16))
        prior_means = np.array([refit[n][0] for n in names])
        prior_covs = np.array([refit[n][1] for n in names])
        result, _ = evaluate(name, {}, prior_means, prior_covs, targets, sites, coordinates,
                             measurements)
        rows += result
        print(f'{name}: done', flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / 'sensitivity.csv', index=False)
    summary = summarise(frame)
    (RESULTS / 'sensitivity.json').write_text(json.dumps(dict(
        seed=SEED, draws=DRAWS, baseline_settings={k: list(v) if isinstance(v, tuple) else v
                                                   for k, v in BASELINE.items()},
        reproduction='baseline means equal stored regional predictions within 1e-8',
        summary=summary), indent=2) + '\n')
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()
