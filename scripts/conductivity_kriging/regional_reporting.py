"""
Role: Report regional withholding of conductivity observations.
Description: Combine maps, complete regional metrics, and regional site figures
using predictions saved by the regional validation calculation.
Author: Dennies Bor
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import cartopy.crs as ccrs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from cartopy.mpl.gridliner import Gridliner
import numpy as np
import pandas as pd

from profile_figures import profile_comparison
from regional import RESULTS, REGIONS, digest, region_geometries, region_slug
from run import DATA, OUT, HERE, write_json
from mt_tl.plotting import PALETTE, setup_map, use_paper_style
from mt_tl.kriging_results import load_kriging_results
from mt_tl.figures import figure_kriging_performance


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=160)
    plt.close(fig)


def maps(sites: pd.DataFrame, membership: pd.DataFrame, configuration: dict,
         predictions: dict) -> None:
    geometries = region_geometries(configuration['regions'])
    fig = plt.figure(figsize=(8., 6.6), layout='constrained')
    fig.set_layout_engine('none')
    grid = fig.add_gridspec(3, 2, left=.068, right=.982, bottom=.097, top=.955,
                          wspace=.15, hspace=.25)
    allocation = grid[0, 0].get_position(fig)
    aspect = allocation.width*fig.get_figwidth()/(allocation.height*fig.get_figheight())
    projections, training, half_width = {}, {}, 0.
    for region in configuration['regions']:
        name = region['region']
        latitude, longitude = region['centre_latitude'], region['centre_longitude']
        projection = ccrs.LambertConformal(central_longitude=longitude,
                                          central_latitude=latitude,
                                          standard_parallels=(latitude-5, latitude+5))
        projections[name] = projection
        indices = np.unique(np.concatenate([
            predictions[f"{name}__{site}__training_indices"] for site in region['withheld_sites']]))
        if set(sites.site.iloc[indices]) != set(region['training_sites']):
            raise ValueError(f'Training sites differ from the saved predictions for {name}')
        training[name] = indices
        lonlat = np.vstack([sites[['longitude', 'latitude']].iloc[indices].to_numpy(),
                           np.asarray(geometries[name].exterior.coords)])
        points = projection.transform_points(ccrs.PlateCarree(), lonlat[:, 0], lonlat[:, 1])
        half_width = max(half_width, float(abs(points[:, 0]).max()),
                         float(abs(points[:, 1]).max())*aspect)
    half_width *= 1.06
    half_height = half_width/aspect
    for index, region in enumerate(configuration['regions']):
        name = region['region']
        shape = geometries[name]
        west, south, east, north = shape.bounds
        ax = fig.add_subplot(grid[index//2, index%2], projection=projections[name])
        setup_map(ax, (west-1, east+1, south-1, north+1))
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_height, half_height)
        for artist in ax.get_children():
            if isinstance(artist, Gridliner):
                artist.xlocator = MaxNLocator(nbins=4)
                artist.ylocator = MaxNLocator(nbins=3)
                artist.xlabel_style = {'size': 10}
                artist.ylabel_style = {'size': 10}
        ax.add_geometries([shape], ccrs.PlateCarree(), facecolor=PALETTE['vermillion'],
                          edgecolor=PALETTE['vermillion'], alpha=.13, zorder=2)
        group = membership[membership.region.eq(name)]
        used = training[name]
        other = ~sites.site.isin(group.site) & ~sites.index.isin(used)
        ax.scatter(sites.longitude[other], sites.latitude[other], s=7,
                   color=PALETTE['ink'], alpha=.23, transform=ccrs.PlateCarree(), zorder=3)
        ax.scatter(sites.longitude.iloc[used], sites.latitude.iloc[used], s=13,
                   color=PALETTE['green'], transform=ccrs.PlateCarree(), zorder=4)
        ax.scatter(group.longitude, group.latitude, s=17,
                   color=PALETTE['vermillion'], transform=ccrs.PlateCarree(), zorder=5)
        examples = group[group.example_row.notna() & group.example_row.ne('')]
        ax.scatter(examples.longitude, examples.latitude, s=28, facecolor='white',
                   edgecolor=PALETTE['blue'], linewidth=.8, transform=ccrs.PlateCarree(), zorder=6)
        for row in examples.itertuples():
            ax.annotate(row.example_row, (row.longitude, row.latitude),
                        xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                        xytext=(4, 3), textcoords='offset points', fontsize=10,
                        color=PALETTE['blue'], fontweight='bold', zorder=7)
        ax.set_title(f'({chr(97+index)}) {name}: {len(group)} withheld',
                     loc='left', fontsize=12, pad=7)
    handles = [Line2D([], [], ls='none', marker='o', color=PALETTE['ink'], alpha=.35,
                      ms=3, label='Other sites'),
               Line2D([], [], ls='none', marker='o', color=PALETTE['green'],
                      ms=4, label='Used for prediction'),
               Line2D([], [], ls='none', marker='o', color=PALETTE['vermillion'],
                      ms=4, label='Withheld sites'),
               Line2D([], [], ls='none', marker='o', color=PALETTE['blue'], mfc='white',
                      ms=7, label='Examples (a–j)')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .012),
               ncol=4, fontsize=10, frameon=False, columnspacing=1.5)
    fig.canvas.draw()
    boxes = np.array([[ax.get_position().width, ax.get_position().height] for ax in fig.axes])
    np.testing.assert_allclose(boxes, np.broadcast_to(boxes[0], boxes.shape), rtol=1e-10)
    save(fig, RESULTS / 'figures/withheld_regions')


def report() -> None:
    use_paper_style()
    provenance = json.loads((RESULTS / 'computation_provenance.json').read_text())
    for name, expected in provenance['output_sha256'].items():
        if digest(RESULTS / name) != expected:
            raise ValueError(f'Regional output changed after computation: {name}')
    configuration = json.loads((RESULTS / 'configuration.json').read_text())
    validation = pd.read_csv(RESULTS / 'validation.csv')
    membership = pd.read_csv(RESULTS / 'membership.csv')
    sites = pd.read_csv(DATA / 'network_sites.csv')
    local = np.load(OUT / 'local_profiles.npz')
    predictions = np.load(RESULTS / 'predictions.npz')
    measurements = np.load(DATA / 'native_observations.npz')
    results = load_kriging_results(HERE.parents[1])
    values = results["values"]
    results["factors"].to_csv(RESULTS / "response_discrepancies.csv", index=False)
    figure_kriging_performance(RESULTS / "figures", results)
    maps(sites, membership, configuration, predictions)
    records, sections = [], []
    for region in configuration['regions']:
        name = region['region']
        frame = validation[validation.region.eq(name)]
        record = dict(region=name, sites=len(frame),
                      loo_nearest_km=frame.loo_nearest_km.median(),
                      regional_nearest_km=frame.nearest_km.median(),
                      loo_scalar_error=frame.loo_scalar_error.median(),
                      regional_scalar_error=frame.scalar_relative_error.median(),
                      gap150_scalar_error=frame.gap150_scalar_error.median(),
                      loo_tensor_error=frame.loo_tensor_error.median(),
                      regional_tensor_error=frame.tensor_relative_error.median(),
                      regional_error_q10=frame.scalar_relative_error.quantile(.1),
                      regional_error_q90=frame.scalar_relative_error.quantile(.9),
                      loo_coverage=frame.loo_coverage.mean(),
                      regional_coverage=frame.scalar_interval_coverage.mean(),
                      fraction_error_increased=(frame.scalar_relative_error > frame.loo_scalar_error).mean())
        records.append(record)
        names = region['examples']
        keys = [f'{name}__{site}' for site in names]
        display_name = {'Central Texas': 'Texas', 'Northern New England': 'New England'}.get(name, name)
        fig = profile_comparison(names, predictions, local, sites, measurements, keys,
                                 display_name, withheld_count=len(frame))
        save(fig, RESULTS / 'figures' / f'profiles_{region_slug(name)}')
        example_rows = ['| Row | Site | Latitude (degrees N) | Longitude (degrees E) | Nearest retained site (km) | Impedance prediction error (%) |',
                        '| --- | --- | --- | --- | --- | --- |']
        indexed = membership[membership.region.eq(name)].set_index('site')
        scores = frame.set_index('site')
        for i, site in enumerate(names):
            location, score = indexed.loc[site], scores.loc[site]
            example_rows.append(f'| {chr(97+i)} | {site} | {location.latitude:.5f} | {location.longitude:.5f} | {score.nearest_km:.1f} | {score.scalar_relative_error*100:.1f} |')
        unusual = []
        for site in names:
            tensor = measurements[site + '__impedance']
            phase = np.angle(.5*(tensor[1] - tensor[2]), deg=True)
            if np.any((phase < 0) | (phase > 90)):
                unusual.append(site)
        phase_note = ''
        if unusual:
            phase_note = ('Phases of the measured (Z_xy - Z_yx)/2 extend outside 0 to 90 degrees at '
                          + ', '.join(unusual)
                          + '. These values are retained in the shared phase axis. '
                            'The local layered fit also departs from these observations, '
                            'so the discrepancy cannot be assigned entirely to spatial interpolation.\n\n')
        sections.append(f'''### {name}

All {len(frame)} sites within {region['radius_km']:g} km of {region['centre_latitude']:g} degrees N, {abs(region['centre_longitude']):g} degrees W are withheld in the same experiment. The median distance to the nearest retained site increases from {record['loo_nearest_km']:.1f} to {record['regional_nearest_km']:.1f} km. The median impedance prediction error is {record['regional_scalar_error']*100:.1f}%, compared with {record['loo_scalar_error']*100:.1f}% when the same targets are withheld individually. The 10th to 90th percentiles of regional error are {record['regional_error_q10']*100:.1f}% to {record['regional_error_q90']*100:.1f}%.

{phase_note}![Ten examples from {name}](figures/profiles_{region_slug(name)}.png)

**{name} conductivity and MT response.** Rows (a) through (j) correspond to the map labels and coordinates below. Blue uses profiles outside the entire region. Black dashed curves use the withheld site's own data for a diagnostic local fit. Orange circles show apparent resistivity and phase calculated from the measured (Z_xy - Z_yx)/2. Each column shares axis limits, with units stated once per column and period labels on the bottom row. The figure is 8 inches wide and 9 inches high.

{chr(10).join(example_rows)}
''')
    figure_paths = [RESULTS / 'figures/withheld_regions.pdf',
                    RESULTS / 'figures/fig_kriging_performance.pdf']
    figure_paths += [RESULTS / 'figures' / f'profiles_{region_slug(name)}.pdf' for name in REGIONS]
    subprocess.run(['pdfunite', *(str(p) for p in figure_paths),
                    str(RESULTS / 'regional_figures.pdf')], check=True)
    summary = pd.DataFrame(records)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    table = ['| Region | Sites | Median nearest retained distance (km), single / region | Median impedance error (%), single / region | Median error across all tensor entries (%), single / region | Regional band coverage (%) |',
             '| --- | --- | --- | --- | --- | --- |']
    for r in records:
        table.append(f"| {r['region']} | {r['sites']} | {r['loo_nearest_km']:.1f} / {r['regional_nearest_km']:.1f} | {100*r['loo_scalar_error']:.1f} / {100*r['regional_scalar_error']:.1f} | {100*r['loo_tensor_error']:.1f} / {100*r['regional_tensor_error']:.1f} | {100*r['regional_coverage']:.1f} |")
    text = f'''# Predicting conductivity across regions without MT observations

[View the two summary figures and six appendix figures](regional_figures.pdf).

## Conclusion

Kriging provides a spatial estimate of conductivity inferred from neighbouring MT observations, but its response predictions can fail substantially at individual sites and periods. In these experiments, predicted apparent resistivity differs from that calculated using the measured (Z_xy - Z_yx)/2 by a factor of at least 100 at one or more native periods at {values["krigeHundredSites"]} of {values["krigeTargets"]} withheld sites. This describes errors in the predicted MT response. It does not measure error relative to true subsurface conductivity, which is not observed. The results support kriging as a conditional approximation whose reliability must be checked in the region and period range of interest.

## Regional validation

The calculation uses the full USGS MT inventory of {len(sites):,} sites as its available dataset. Six separate experiments withhold every site within {configuration['gap_radius_km']:g} km of a fixed geographic centre in the Mid-Atlantic, Central Plains, Pacific Northwest, Southern Rockies, Central Texas, and Northern New England. Together these experiments evaluate {len(validation)} target sites. Each experiment removes one region at a time. The regions sample different parts of the contiguous United States and do not form an exhaustive national partition.

Gap membership uses great-circle distance on a sphere of radius {configuration['earth_radius_km']:g} km, consistent with the neighbour-distance calculation. Centre coordinates are fixed before evaluating prediction errors and listed with each region below. State boundaries do not enter gap membership, neighbour selection, or spatial covariance. All sites outside the gap remain eligible regardless of state, subject to convergence and the proximity exclusion. The common radius standardizes the geometric size of the missing-data area. It is an experimental scale and is not inferred as a geological correlation length. Coastlines and the availability of observations outside the United States still affect spatial support.

For each target, the calculation uses the nearest 24 eligible sites outside the entire exclusion region. Records within 1 km of any withheld site are also excluded. The same region remains absent for every target predicted within it. One thousand conductivity profiles are drawn separately from each target's conditional Gaussian approximation and propagated through the existing ten-layer forward model. They are marginal predictions at individual locations, rather than joint spatial realizations across the whole region.

The local conductivity inversions, layer interfaces, priors, and candidate spatial lengths are the same as in the [single-site study](../REPORT.md). Each site's local inversion depends only on its own measurements and the fixed prior. Withheld profiles are excluded from estimation of the spatial mean, covariance, and correlation length. The withheld tensors are used to score completed predictions, and their local fits are shown only as diagnostic references.

## Performance across all withheld sites

Across these {len(validation)} targets, the median impedance prediction error is {100*validation.scalar_relative_error.median():.1f}% under regional withholding and {100*validation.loo_scalar_error.median():.1f}% under single-site withholding. The two medians compare the same target sites. The median error across all tensor entries is {100*validation.tensor_relative_error.median():.1f}% and {100*validation.loo_tensor_error.median():.1f}%, respectively. Regional withholding raises impedance prediction error at {100*(validation.scalar_relative_error > validation.loo_scalar_error).mean():.1f}% of these targets.

{chr(10).join(table)}

Impedance prediction error is the complex norm of the predicted layered impedance minus (Z_xy - Z_yx)/2, divided by the norm of that measured projection over all usable periods. The separate tensor comparison uses all four measured entries with the same norm convention. A layered model imposes zero diagonal entries and opposite off-diagonal entries, even when its fitted impedance is close to (Z_xy - Z_yx)/2. Errors in the predicted response do not directly measure errors in subsurface conductivity, which is inferred rather than observed.

Band coverage is the fraction of real and imaginary parts of the measured (Z_xy - Z_yx)/2 inside their marginal central 95% simulated response ranges, averaged equally over sites. Target measurement noise is not added to those ranges. Coverage therefore assesses agreement of response bands without measurement noise with noisy observations and does not establish calibrated 95% predictive intervals. The numerical summary also retains the existing 150 km exclusion results for these same targets.

![Regional exclusions and selected examples](figures/withheld_regions.png)

**Geographic exclusions.** All six maps have equal frames and the same projected width and height, with enough extent to show every retained site used in a prediction. Orange circles enclose the 200 km gaps, and orange points are all withheld sites. Green points are the union of retained sites actually used for predictions in that gap. Grey points show other observations. Blue outlines identify the ten displayed examples, labeled (a) through (j). Each prediction uses the nearest 24 eligible retained sites. Example selection uses coordinates alone: first the site nearest the region's mean site position, then the site most distant from those already selected. Prediction errors do not enter this selection. Every withheld site contributes to the statistics.

## Typical errors and large discrepancies

![Regional response errors and apparent resistivity discrepancies](figures/fig_kriging_performance.png)

**Response prediction at all withheld sites.** The left panel compares the same targets under individual and regional withholding. Each curve gives the fraction of sites with complex impedance prediction error at or below the horizontal-axis value. The right panel uses, for each site, the largest apparent resistivity discrepancy across its native periods. The discrepancy is the larger of predicted/measured apparent resistivity and its reciprocal. The local fit uses the target observations and is a diagnostic reference. All sites and all extreme values are included.

Apparent resistivity is proportional to the square of impedance amplitude at a fixed period. A factor of 100 in apparent resistivity therefore corresponds to a factor of 10 in impedance amplitude, not to a 100% normalized complex error. The threshold of 100 is exceeded or reached in {values['krigeHundredPeriods']} of {values['krigePeriods']} site-period comparisons, distributed over {values['krigeHundredSites']} sites. These period samples are correlated and are not independent trials. The largest impedance prediction error is {values['krigeWorstScalar']}%. The full distribution is more informative than its median alone.

The local fit also has large discrepancies at some sites. Those cases include inadequacy of the layered approximation or the fitted profile as well as spatial prediction error. At other sites the local fit closely reproduces the observed response while the kriging prediction does not. The appendix retains the individual curves needed to distinguish these situations.

## Interpretation and limits

These calculations provide an exploratory evaluation of conductivity interpolation. They do not establish that kriging is the best estimator, since alternative estimators have not been evaluated under the same conditions.

These experiments measure how the same model behaves when a contiguous area has no MT observations. Changes in error reflect both the loss of nearby data and regional differences in the measured response. The nearest retained distance and the paired single-site results should therefore accompany comparisons between regions.

Nearby targets share retained observations and are spatially dependent. The number of withheld sites therefore exceeds the number of independent regional experiments. Six selected regions do not establish performance everywhere in the United States. The distance gaps define missing-data scenarios without introducing geological boundaries. Agreement with the measured (Z_xy - Z_yx)/2 does not establish the true conductivity profile or validate the isotropic tensor approximation. The uncertainty model remains a local Gaussian approximation followed by spatial kriging.

## Verification

The numerical suite includes a regional exclusion test that alters every withheld profile and nearly colocated record, then confirms that the prediction remains unchanged. `regional_audit.py` recomputes all regional means, covariance matrices, errors for the impedance projection and all tensor entries, and coverage of response bands. It verifies complete distance-gap membership, the 1 km exclusion guard, the 24 retained neighbours, and the paired single-site baseline values. Its machine-readable result is saved in `verification.json`.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/conductivity_kriging/regional.py` from the repository root. Use `--stage report` to regenerate figures without repeating predictions. `membership.csv` lists every withheld site and the ten examples per region. `training_sites.csv` lists all retained sites used in each region and how many target predictions use each one. `validation.csv` records all target metrics and the matching single-site and 150 km comparisons. `predictions.npz` stores conditional profiles, full covariance matrices, response ranges, and the exact retained-site indices for every prediction. `computation_provenance.json` records the computational input and output hashes. Vector PDFs and PNG previews are in `figures/`. `response_discrepancies.csv` records every native-period apparent resistivity ratio and its counterpart from the local fit. `regional_figures.pdf` combines the two main figures and the six regional comparison figures and requires `pdfunite` to regenerate.

## Appendix: Conductivity profiles and MT responses

The first column compares inferred conductivity profiles. Grey shading gives marginal 95% ranges of the local inverse approximation. Blue shading gives marginal 95% ranges of the spatial conductivity approximation. The half space below 320 km is truncated at 500 km for display. A local fit is an observationally constrained reference with a non-unique depth profile.

The second and third columns compare apparent resistivity and phase at the site's native periods. Blue shading contains the central 95% of the simulated responses. The blue line is the response of the mean log-conductivity profile, which need not equal the mean response under a nonlinear forward model. The black dashed line is the response of the local fit. Orange circles show apparent resistivity and phase calculated from the measured (Z_xy - Z_yx)/2. All ten sites in a figure share column scales.

{chr(10).join(sections)}

'''
    (RESULTS / 'REPORT.md').write_text(text)
    write_json(RESULTS / 'figure_provenance.json', dict(
        sources={p.name: digest(p) for p in (HERE / 'profile_figures.py', HERE / 'regional_reporting.py')},
        profile_dimensions_inches=[8, 9], profile_layout=[10, 3],
        combined_pdf_sha256=digest(RESULTS / 'regional_figures.pdf'),
        figure_sha256={p.name: digest(p) for p in sorted((RESULTS / 'figures').glob('*'))},
    ))
    print(f'Regional report, two summary figures, and six appendix comparisons written to {RESULTS}', flush=True)


if __name__ == '__main__':
    report()
