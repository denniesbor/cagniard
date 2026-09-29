"""
Role: Diagnose the largest regional discrepancies and the influence of the local prior.
Description: Classifies every regional target whose predicted apparent
resistivity differs from the measured projection by a factor of 100 or more, by
the number of periods involved, whether those periods are isolated or form a
band, the direction of the error, the measurement uncertainty there, and
whether the local fit to the target's own data already disagreed. It also
reports, layer by layer, how far the local inversion narrows the prior, and how
much of the spread of fitted profiles between sites is itself inversion
variance, which the spatial model then counts a second time. Reads saved
results only. Writes results/regional_withholding/extremes.json.
Author: Dennies Bor
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models import INTERFACES_M, PRIOR_PRECISION
from run import DATA, OUT

RESULTS = OUT / 'regional_withholding'
FACTOR = 100.0


def longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def extremes(discrepancies: pd.DataFrame, measurements) -> dict:
    cases = []
    for (region, site), group in discrepancies.groupby(['region', 'site']):
        group = group.sort_values('period_s')
        failing = group.rho_factor.to_numpy() >= FACTOR
        if not failing.any():
            continue
        periods = measurements[site + '__periods']
        tensor = measurements[site + '__impedance']
        variance = measurements[site + '__variance']
        scalar = .5 * (tensor[1] - tensor[2])
        # Standard error of each part of s, half the complex variance.
        relative = np.sqrt(.125 * (variance[1] + variance[2])) / np.abs(scalar)
        index = [int(np.argmin(abs(periods - p))) for p in group.period_s[failing]]
        cases.append(dict(
            region=region, site=site, periods=int(len(group)),
            failing_periods=int(failing.sum()), longest_failing_run=longest_run(failing),
            failing_period_range_s=[float(group.period_s[failing].min()),
                                    float(group.period_s[failing].max())],
            overpredicted=int((group.rho_ratio[failing] > 1).sum()),
            underpredicted=int((group.rho_ratio[failing] < 1).sum()),
            max_factor=float(group.rho_factor.max()),
            local_fit_factor_at_failing_median=float(group.local_rho_factor[failing].median()),
            local_fit_factor_at_failing_max=float(group.local_rho_factor[failing].max()),
            local_fit_also_100_at_failing=int((group.local_rho_factor[failing] >= FACTOR).sum()),
            measurement_relative_error_at_failing_median=float(np.median(relative[index])),
        ))
    all_failing = discrepancies.rho_factor >= FACTOR
    return dict(
        factor=FACTOR,
        targets=int(discrepancies.groupby(['region', 'site']).ngroups),
        site_periods=int(len(discrepancies)),
        failing_site_periods=int(all_failing.sum()),
        failing_where_local_fit_also_fails=int((all_failing & (discrepancies.local_rho_factor >= FACTOR)).sum()),
        local_fit_failing_site_periods=int((discrepancies.local_rho_factor >= FACTOR).sum()),
        failing_overpredicted=int((all_failing & (discrepancies.rho_ratio > 1)).sum()),
        failing_underpredicted=int((all_failing & (discrepancies.rho_ratio < 1)).sum()),
        sites=len(cases),
        sites_isolated_single_period=int(sum(c['longest_failing_run'] == 1 for c in cases)),
        sites_with_band_of_three_or_more=int(sum(c['longest_failing_run'] >= 3 for c in cases)),
        cases=cases,
    )


def prior_influence(local) -> dict:
    prior = np.linalg.inv(PRIOR_PRECISION)
    covariances = local['covariance_log10_sigma']
    means = local['mean_log10_sigma']
    finite = np.isfinite(means).all(axis=1)
    posterior_var = np.array([np.diag(c) for c in covariances[finite]])
    ratio = posterior_var / np.diag(prior)[None, :]
    spread = np.var(means[finite], axis=0, ddof=1)
    inversion = posterior_var.mean(axis=0)
    tops = np.r_[0., INTERFACES_M] / 1000
    return dict(
        layer_top_km=tops.tolist(),
        prior_sd=np.sqrt(np.diag(prior)).tolist(),
        median_posterior_to_prior_variance=np.median(ratio, axis=0).tolist(),
        sites_with_ratio_above_half=[int(v) for v in (ratio > 0.5).sum(axis=0)],
        spread_of_fitted_profiles_variance=spread.tolist(),
        mean_inversion_variance=inversion.tolist(),
        inversion_share_of_spread=(inversion / spread).tolist(),
        sites=int(finite.sum()),
    )


def main() -> None:
    discrepancies = pd.read_csv(RESULTS / 'response_discrepancies.csv')
    measurements = np.load(DATA / 'native_observations.npz')
    local = np.load(OUT / 'local_profiles.npz')
    result = dict(extremes=extremes(discrepancies, measurements),
                  prior_influence=prior_influence(local))
    (RESULTS / 'extremes.json').write_text(json.dumps(result, indent=2) + '\n')
    e, p = result['extremes'], result['prior_influence']
    print(f"targets {e['targets']}, failing site periods {e['failing_site_periods']} of {e['site_periods']}")
    print(f"  also failing in the local fit: {e['failing_where_local_fit_also_fails']}")
    print(f"  over / under predicted: {e['failing_overpredicted']} / {e['failing_underpredicted']}")
    print(f"  sites {e['sites']}: isolated single period {e['sites_isolated_single_period']}, "
          f"band of 3+ {e['sites_with_band_of_three_or_more']}")
    for c in e['cases']:
        print(f"  {c['region']:22s} {c['site']:6s} {c['failing_periods']:2d}/{c['periods']:2d} "
              f"run {c['longest_failing_run']:2d} {c['failing_period_range_s'][0]:7.1f}-{c['failing_period_range_s'][1]:7.1f} s "
              f"over {c['overpredicted']:2d} under {c['underpredicted']:2d} "
              f"local median {c['local_fit_factor_at_failing_median']:9.3g} "
              f"meas rel err {c['measurement_relative_error_at_failing_median']:.3f}")
    print('layer top km, posterior/prior variance, inversion share of spread')
    for t, r, s in zip(p['layer_top_km'], p['median_posterior_to_prior_variance'],
                       p['inversion_share_of_spread']):
        print(f"  {t:6.1f}  {r:.3f}  {s:.3f}")


if __name__ == '__main__':
    main()
