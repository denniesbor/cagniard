"""
Role: Summarize conductivity interpolation against withheld MT responses.
Description: Read saved predictions and verify response errors with the core
layered solver. Report multiplicative apparent resistivity discrepancies
separately from normalized complex errors and inferred conductivity.
Author: Dennies Bor
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from mt_tl.impedance import surface_impedance
from mt_tl.model import LayeredEarth


def load_kriging_results(repository: Path) -> dict:
    """Load verified regional results and recompute native-period ratios."""
    study = repository / 'scripts/conductivity_kriging'
    results = study / 'results'
    regional = results / 'regional_withholding'
    provenance = json.loads((regional / 'computation_provenance.json').read_text())
    for base, entries in [(repository, provenance['input_sha256']),
                          (regional, provenance['output_sha256'])]:
        for name, expected in entries.items():
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Conductivity study input or result changed: {name}')
    validation = pd.read_csv(regional / 'validation.csv')
    baseline = pd.read_csv(results / 'validation.csv')
    baseline = baseline[baseline.propagate_inversion_uncertainty]
    configuration = json.loads((regional / 'configuration.json').read_text())
    method = json.loads((results / 'configuration.json').read_text())
    records = []
    covered, components = 0, 0
    with np.load(study / 'data/native_observations.npz') as observed, \
            np.load(results / 'local_profiles.npz') as local, \
            np.load(regional / 'predictions.npz') as predictions:
        site_index = {name: i for i, name in enumerate(local['sites'])}
        thickness = np.diff(np.r_[0., local['interfaces_m']])
        for row in validation.itertuples():
            periods = observed[row.site + '__periods']
            tensor = observed[row.site + '__impedance']
            scalar = .5 * (tensor[1] - tensor[2])
            # Coverage is the share of real and imaginary parts inside their
            # intervals, so each site contributes two components per period.
            count = row.scalar_interval_coverage * 2 * len(periods)
            if abs(count - round(count)) > 1e-6:
                raise ValueError(f'Coverage at {row.site} is not a count of components')
            covered += int(round(count))
            components += 2 * len(periods)
            mean = predictions[f'{row.region}__{row.site}__mean']
            local_mean = local['mean_log10_sigma'][site_index[row.site]]
            predicted = surface_impedance(LayeredEarth(10.**(-mean), thickness), periods)
            fitted = surface_impedance(LayeredEarth(10.**(-local_mean), thickness), periods)
            np.testing.assert_allclose(np.linalg.norm(predicted-scalar)/np.linalg.norm(scalar),
                                       row.scalar_relative_error, rtol=1e-10, atol=1e-12)
            ratio = (np.abs(predicted)/np.abs(scalar))**2
            local_ratio = (np.abs(fitted)/np.abs(scalar))**2
            factor = np.maximum(ratio, 1/ratio)
            local_factor = np.maximum(local_ratio, 1/local_ratio)
            if not np.all(np.isfinite(factor)):
                raise ValueError(f'Non-finite apparent resistivity ratio at {row.site}')
            for i, period in enumerate(periods):
                records.append(dict(region=row.region, site=row.site, period_s=float(period),
                                    rho_ratio=float(ratio[i]), rho_factor=float(factor[i]),
                                    local_rho_factor=float(local_factor[i])))
    factors = pd.DataFrame(records)
    maxima = factors.groupby(['region', 'site'], sort=False)[['rho_factor', 'local_rho_factor']].max().reset_index()
    single = baseline[baseline.buffer_km.eq(0)]
    gap = baseline[baseline.buffer_km.eq(150)]
    hundred_sites = int(maxima.rho_factor.ge(100).sum())
    values = {
        'krigeSites': str(len(single)),
        'krigeTargets': str(len(validation)),
        'krigeRegions': str(len(configuration['regions'])),
        'krigeRadius': f"{configuration['gap_radius_km']:g}",
        'krigeLayers': str(method['layers']),
        'krigeNeighbours': str(method['neighbours']),
        'krigeDraws': str(method['conditional_draws']),
        'krigeSingleScalar': f'{100*single.scalar_relative_error.median():.1f}',
        'krigeSingleTensor': f'{100*single.tensor_relative_error.median():.1f}',
        'krigeSingleDistance': f'{single.nearest_km.median():.1f}',
        'krigeGapScalar': f'{100*gap.scalar_relative_error.median():.1f}',
        'krigeGapTensor': f'{100*gap.tensor_relative_error.median():.1f}',
        'krigeGapDistance': f'{gap.nearest_km.median():.1f}',
        'krigeRegionalScalar': f'{100*validation.scalar_relative_error.median():.1f}',
        'krigeRegionalTensor': f'{100*validation.tensor_relative_error.median():.1f}',
        'krigeRegionalDistance': f'{validation.nearest_km.median():.1f}',
        'krigeMatchedScalar': f'{100*validation.loo_scalar_error.median():.1f}',
        'krigeMatchedTensor': f'{100*validation.loo_tensor_error.median():.1f}',
        'krigeMatchedDistance': f'{validation.loo_nearest_km.median():.1f}',
        'krigeHundredSites': str(hundred_sites),
        'krigeHundredPeriods': str(int(factors.rho_factor.ge(100).sum())),
        'krigePeriods': str(len(factors)),
        'krigeWorstScalar': f'{100*validation.scalar_relative_error.max():.0f}',
        'krigeCoverageLow': f'{100*validation.groupby("region").scalar_interval_coverage.mean().min():.1f}',
        'krigeCoverageHigh': f'{100*validation.groupby("region").scalar_interval_coverage.mean().max():.1f}',
        'krigeCoverageSiteMean': f'{100*validation.scalar_interval_coverage.mean():.1f}',
        'krigeCoverageCovered': str(covered),
        'krigeCoverageComponents': str(components),
        'krigeCoveragePooled': f'{100*covered/components:.1f}',
        'krigeCoverageFullSites': str(int(validation.scalar_interval_coverage.eq(1).sum())),
        'krigeCoverageEmptySites': str(int(validation.scalar_interval_coverage.eq(0).sum())),
    }
    return dict(values=values, validation=validation, factors=factors, maxima=maxima,
                configuration=configuration, method=method)
