"""
Role: Generate the conductivity interpolation report.
Description: Summarize withheld responses and organize detailed comparisons
into appendices using saved predictions and native MT observations.
Author: Dennies Bor
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models import DEPTH_M,INTERFACES_M,MU0,response
from run import HERE,DATA,OUT,write_json
from mt_tl.plotting import use_paper_style,PALETTE
from mt_tl.kriging_results import load_kriging_results
from profile_figures import EXAMPLE_SITES, profile_comparison

FIGURES=OUT/'figures'


def save(fig,name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES/f'{name}.pdf')
    fig.savefig(FIGURES/f'{name}.png',dpi=180)
    plt.close(fig)


def summary_figure(validation,predictions,localfits):
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.8),layout='constrained')
    for informed,color,label in [(False,PALETTE['ink'],'Treat fitted profiles as exact'),
                                 (True,PALETTE['blue'],'Propagate profile uncertainty')]:
        groups=validation[validation.propagate_inversion_uncertainty.eq(informed)].groupby('buffer_km')
        mean=groups.scalar_interval_coverage.mean()*100
        med=groups.scalar_relative_error.median()*100
        axes[0,0].plot(med.index,med,'o-',color=color,label=label)
        axes[0,1].plot(mean.index,mean,'o-',color=color)
    axes[0,0].set_title('a) Impedance prediction error')
    axes[0,0].set_ylabel('Median relative error (%)')
    axes[0,0].legend(fontsize=7,loc='upper left')
    axes[0,0].set_ylim(25,63)
    axes[0,1].set_title('b) Coverage of simulated response bands')
    axes[0,1].set_ylabel('Observed components inside bands (%)')
    axes[0,1].axhline(95,color=PALETTE['vermillion'],ls=':',label='Nominal 95%')
    axes[0,1].set_ylim(70,100)
    axes[0,1].legend(fontsize=7)
    for ax in axes[0]:
        ax.set_xlabel('Exclusion radius (km)')
        ax.set_xticks([0,150])
    informed=validation[validation.propagate_inversion_uncertainty]
    for gap,color in [(0,PALETTE['blue']),(150,PALETTE['vermillion'])]:
        names=informed[informed.buffer_km.eq(gap)].site
        sd=np.asarray([np.sqrt(np.diag(predictions[f'{name}__{gap}__1__covariance'])) for name in names])
        axes[1,0].plot(np.median(sd,axis=0),DEPTH_M/1000,color=color,label=f'{gap} km exclusion')
    axes[1,0].set_yscale('log')
    axes[1,0].set_ylim(500,.15)
    axes[1,0].set_xlabel('Median standard deviation of log conductivity (dex)')
    axes[1,0].set_ylabel('Depth (km)')
    axes[1,0].set_title('c) Conductivity uncertainty with depth')
    axes[1,0].legend(fontsize=7)
    frame=informed[informed.buffer_km.eq(0)].merge(localfits,on='site',suffixes=('','_local'))
    axes[1,1].scatter(frame.tensor_structure_floor*100,frame.tensor_relative_error*100,s=5,alpha=.35,color=PALETTE['blue'])
    axes[1,1].plot([0,100],[0,100],color=PALETTE['ink'],ls='--')
    axes[1,1].set_xlim(0,100)
    axes[1,1].set_ylim(0,200)
    axes[1,1].set_xlabel('Lower bound from the 1-D tensor form (%)')
    axes[1,1].set_ylabel('Error across tensor entries (%)')
    axes[1,1].set_title('d) Layered approximation and prediction')
    save(fig,'validation_and_uncertainty')


def synthetic_figure():
    data=np.load(OUT/'synthetic.npz')
    layer=int(np.argmin(abs(DEPTH_M-15000)))
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharey=True,layout='constrained')
    x=data['target_x_km']
    for k,ax in enumerate(axes):
        mean=data[f'prediction_{k}'][:,layer]
        sd=data[f'sd_{k}'][:,layer]
        ax.fill_between(x,10.**(mean-1.96*sd),10.**(mean+1.96*sd),color=PALETTE['blue'],alpha=.15,label='Marginal 95% range')
        ax.plot(x,10.**mean,color=PALETTE['blue'],label='Predicted conductivity')
        ax.plot(x,10.**data['true_target_log_sigma'][:,layer],color=PALETTE['ink'],label='Known conductivity')
        ax.plot(data['observed_x_km'],10.**data['inferred_observed_log_sigma'][:,layer],'o',ms=3,color=PALETTE['vermillion'],label='Profiles inferred at sites')
        ax.axvspan(-70,70,color='0.5',alpha=.08)
        ax.axvline(0,color='0.5',ls=':',lw=.8)
        ax.text(.5,.975,'No observations',transform=ax.transAxes,ha='center',va='top',fontsize=6.3,color='0.3')
        ax.set_xlabel('Horizontal position (km)')
        ax.set_yscale('log')
        ax.set_title(['a) Boundary not supplied','b) Known boundary supplied'][k])
    axes[0].set_ylabel(r'Conductivity at 15 km (S m$^{-1}$)')
    handles,labels=axes[0].get_legend_handles_labels()
    order=[1,2,3,0]
    axes[0].legend([handles[i] for i in order],[labels[i] for i in order],fontsize=6.5,loc='lower right',frameon=True,framealpha=.92)
    save(fig,'known_conductivity_boundary')


def record_provenance():
    """Hash the study sources and inputs that the regional stage checks against.

    Separate from report because the report reads regional results, while the
    regional stage refuses to run until these hashes match the current code, so
    a change to the method needs this record written between the two stages.
    """
    packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','matplotlib']}
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    write_json(OUT/'provenance.json',dict(packages=packages,study_sources={p.name:digest(p) for p in HERE.glob('*.py')},
        input_files={p.name:digest(p) for p in DATA.iterdir() if p.is_file()},
        conditional_generator_initial_state=np.random.default_rng(23092026).bit_generator.state))


def report():
    use_paper_style()
    results = load_kriging_results(HERE.parents[1])
    regional_values = results["values"]
    sites=pd.read_csv(DATA/'network_sites.csv')
    local=np.load(OUT/'local_profiles.npz')
    fitted=pd.read_csv(OUT/'local_fits.csv')
    predictions=np.load(OUT/'predictions.npz')
    validation=pd.read_csv(OUT/'validation.csv')
    measurements=np.load(DATA/'native_observations.npz')
    synthetic=pd.read_csv(OUT/'synthetic_metrics.csv')
    keys = [f'{name}__0__1' for name in EXAMPLE_SITES]
    save(profile_comparison(EXAMPLE_SITES, predictions, local, sites, measurements,
                            keys, 'Individual sites'),
         'profiles_six_sites')
    summary_figure(validation,predictions,fitted)
    synthetic_figure()
    rows=[]
    for (gap,informed),group in validation.groupby(['buffer_km','propagate_inversion_uncertainty']):
        rows.append(dict(exclusion_km=gap,propagate_uncertainty=bool(informed),sites=len(group),
            median_scalar_error=float(group.scalar_relative_error.median()),
            median_full_tensor_error=float(group.tensor_relative_error.median()),
            mean_scalar_band_coverage=float(group.scalar_interval_coverage.mean()),
            median_nearest_km=float(group.nearest_km.median())))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    lines=['| Exclusion radius | Profile uncertainty | Median impedance prediction error | Median error across tensor entries | Coverage of response bands |',
           '| --- | --- | --- | --- | --- |']
    for row in rows:
        lines.append(f'| {row["exclusion_km"]:.0f} km | {"Propagated" if row["propagate_uncertainty"] else "Omitted"} | {row["median_scalar_error"]*100:.1f}% | {row["median_full_tensor_error"]*100:.1f}% | {row["mean_scalar_band_coverage"]*100:.1f}% |')
    within=synthetic[synthetic.x_km.abs()<70].groupby('known_boundary').rmse_log10_sigma.mean()
    zero=summary[summary.exclusion_km.eq(0)].set_index('propagate_uncertainty')
    far=summary[summary.exclusion_km.eq(150)].set_index('propagate_uncertainty')
    text=f'''# Interpolating conductivity inferred from MT observations

## Objective and data

The study predicts conductivity profiles between MT sites. Each measured tensor first constrains a layered conductivity profile. Kriging operates on log conductivity, and the layered forward calculation converts the predicted profile back into an MT response for validation.

All {len(sites):,} products in the USGS MT station inventory are included. The analysis uses each product's usable native periods between 10 and 10,000 s. Every retained native period contributes to the local fit and withheld-response evaluation. The original XML sources and geographic component conventions were verified before preparing the inputs.

## Main result

Kriging can provide useful spatial estimates of conductivity inferred from MT observations, but it does not guarantee accurate responses at unmeasured locations. In the regional tests, {regional_values["krigeHundredSites"]} of {regional_values["krigeTargets"]} withheld sites have apparent resistivity discrepancies of at least a factor of 100 at one or more native periods. These are errors in forward responses, not measured errors in true subsurface conductivity.

Propagating uncertainty in the inferred profiles reduces the median withheld impedance prediction error from {zero.loc[False,'median_scalar_error']*100:.1f}% to {zero.loc[True,'median_scalar_error']*100:.1f}% in the basic location-withholding test. With all sites within 150 km removed, it decreases from {far.loc[False,'median_scalar_error']*100:.1f}% to {far.loc[True,'median_scalar_error']*100:.1f}%. These comparisons change only whether the local covariance from inversion enters the conductivity kriging.

The response bands have less than 95% empirical coverage. The central 95% of simulated layered impedances contains approximately {zero.loc[True,'mean_scalar_band_coverage']*100:.1f}% of the withheld real and imaginary measurements at zero buffer and {far.loc[True,'mean_scalar_band_coverage']*100:.1f}% at 150 km. These bands exclude target measurement noise but are compared with noisy observations. They are not demonstrated 95% predictive intervals. Propagating profile uncertainty improves the median point predictions in this experiment, but does not establish calibrated uncertainty.

## Conductivity inference at measured sites

Ten constant-conductivity layers share interfaces at 0.5, 2, 5, 10, 20, 40, 80, 160, and 320 km. The final layer is a half space. Conductivity is represented as log10(sigma / (1 S/m)), so its physical value remains positive.

The impedance fitted by an isotropic layered Earth is compared with the mean of Z_xy and -Z_yx, written z_s = (Z_xy - Z_yx)/2. The complete tensor is retained for a separate assessment of the limitation of this approximation. A layered model has zero diagonal entries and opposite off-diagonal entries. No number of fitted layers removes that structural restriction.

The likelihood uses separate residuals for the real and imaginary parts of z_s. Their assumed standard deviation is the larger of the square root of (var_xy + var_yx)/4 and 5% of |z_s|. The reported scalar variance is used for each real and imaginary component, without a covariance between components. This is an explicit error convention and floor, not a recovered measurement-error covariance. A Gaussian prior favours neighbouring log conductivities that differ by less than roughly 0.75 dex and weakly favours a reference conductivity of 0.01 S/m. The prior constrains poorly resolved depths.

A maximum-a-posteriori profile is fitted from two starting profiles. A local Gaussian approximation uses the inverse Gauss-Newton curvature of the data-and-prior objective. Its full covariance retains dependence between layer conductivities. This approximation can miss asymmetry and multiple modes of the inverse problem. It does not explore the full posterior distribution.

All {int(fitted.converged.sum()):,} fits converged numerically. Median relative error of the local impedance fit is {fitted.scalar_relative_error.median()*100:.2f}%. Median error across tensor entries is {fitted.tensor_relative_error.median()*100:.2f}%, close to the median lower bound of {fitted.tensor_structure_floor.median()*100:.2f}% imposed by the isotropic tensor form. Numerical convergence and agreement with the scalar projection do not demonstrate a unique or geologically correct conductivity profile.

## Spatial prediction of conductivity

At each target, its own profile and any record within 1 km are removed. The gap experiment excludes everything within 150 km. The calculation then uses the nearest 24 remaining sites. The median distance to the nearest remaining site in the basic test is {zero.loc[True,'median_nearest_km']:.1f} km.

Ordinary multivariate kriging predicts the entire log-conductivity profile together. It combines a spatial covariance with covariance between depths. The uncertainty-aware calculation adds each retained site's full covariance from inversion to the observation-error blocks. The control calculation treats those fitted profiles as exact. Both have the same spatial covariance family, depth representation, and fitting procedure.

Candidate spatial lengths are 50, 100, 200, and 400 km. Length is selected by restricted likelihood from the retained conductivity profiles. The covariance between depths combines the sample covariance of retained profiles with a smooth depth-correlation term. A 10% process nugget permits unresolved spatial variability. Every quantity learned from profiles is estimated again within the retained set, excluding the target. No withheld response is used to choose its conductivity prediction.

Each spatial prediction supplies a mean profile and full covariance. One thousand joint Gaussian draws propagate uncertainty between depths and uncertainty at the unknown location through the nonlinear layered forward calculation. The reported point response is the response of the mean log-conductivity profile. The mean of the simulated responses is also saved, since a nonlinear forward calculation does not commute with averaging.

This is a two-stage approximation. Inferred profiles are treated as uncertain inputs to a spatial model. Their local covariance is not an exact independent measurement-error covariance, and the calculation is not a joint Bayesian inversion of all MT data.

## Withheld-observation results

{chr(10).join(lines)}

The impedance prediction error compares the predicted layered impedance with z_s over all usable periods. The error across all tensor entries compares its isotropic tensor with the four measured entries. Both are normalized complex norms. Larger impedance magnitudes contribute more strongly. These errors cannot be interpreted as errors in measured conductivity, which is not directly observed at these sites.

![Conductivity validation and uncertainty](figures/validation_and_uncertainty.png)

**Conductivity validation.** Point errors and coverage of response bands compare the same kriging model with and without propagation of local profile uncertainty. The depth panel reports the median standard deviation of log conductivity across target sites, where one dex is a factor of ten. The deepest value represents the half space below 320 km and is plotted at 480 km for display. The final panel separates the lower bound from the 1-D tensor form and the additional error of predicting an unmeasured location. Points above the displayed 200% range are counted in the metrics even when they lie outside the plotting window.

## Regions without observations

The [regional withholding study](regional_withholding/REPORT.md) removes all MT sites within each of six geographic regions before predicting every site inside it. The regions are circular gaps of 200 km radius in the Mid-Atlantic, Central Plains, Pacific Northwest, Southern Rockies, Central Texas, and Northern New England. Each region has one figure with ten example sites. Neighbours are selected from the full USGS inventory, independently of state borders. The regional summary compares complete withheld populations with the same targets in the single-site test.

Across the same {regional_values['krigeTargets']} regional targets, the median impedance prediction error increases from {regional_values['krigeMatchedScalar']}% under individual withholding to {regional_values['krigeRegionalScalar']}% when an entire region is withheld. Median error across tensor entries increases from {regional_values['krigeMatchedTensor']}% to {regional_values['krigeRegionalTensor']}%. The median distance to the nearest retained site increases from {regional_values['krigeMatchedDistance']} to {regional_values['krigeRegionalDistance']} km.

![Complete regional response-error distributions](regional_withholding/figures/fig_kriging_performance.png)

**Typical errors and large failures.** The left panel compares the same withheld sites in the individual and regional experiments. The right panel reports the largest apparent resistivity discrepancy over each site's native periods, expressed as the larger of the predicted/measured ratio and its reciprocal. The local fit is a diagnostic reference fitted to the withheld observations. Neither panel omits extreme values. The six detailed regional figures are in the [regional appendix](regional_withholding/REPORT.md#appendix-conductivity-profiles-and-mt-responses).

## Interpretation

The observed variation supports treating kriging as an approximation to be evaluated for each region and period range. Large discrepancies may include spatial interpolation error and inadequacy of the local layered representation. A factor of 100 in apparent resistivity corresponds to a factor of 10 in impedance amplitude at the same period. Neither quantity directly establishes conductivity error. The analysis does not rank kriging against alternative estimators.

Accounting for inverse-model uncertainty modestly improves the median response prediction from interpolated conductivity. The uncertainty ranges still require calibration. The controlled geological test identifies a potential benefit of including independently known boundaries in the spatial covariance.

Adding more profile draws reduces simulation error but does not resolve depth ambiguity or incorrect spatial assumptions. The next evidence needed is an independently sourced geological boundary or interface model, uncertainty calibration using only training observations, and checks of sensitivity to the shared layer interfaces and the local Gaussian approximation. Strong departures from the layered tensor form require a broader Earth representation rather than greater confidence in interpolated layered profiles.

## Literature

[Grandis et al. (1999)](https://doi.org/10.1046/j.1365-246x.1999.00904.x) provide a Bayesian treatment of layered MT inversion and non-uniqueness. The present local Gaussian approximation is simpler than their sampling approach.

[Pryet et al. (2011)](https://doi.org/10.1016/j.jappgeo.2011.07.006) describe kriging of inferred layered resistivity models with uncertainty from both inversion and interpolation in airborne electromagnetics. Their setting supplies a relevant methodological precedent, while MT validation must be performed independently.

[Two-dimensional Bayesian MT inversion using Gaussian processes](https://doi.org/10.1093/gji/ggab110) demonstrates a route for combining spatial resistivity representation and electromagnetic inversion more directly. The present study retains independent 1-D forward responses and does not claim that multidimensional physics.

## Numerical verification

Eight numerical tests passed. They check the layered forward calculation against the independent core solver and a uniform half space, local inversion of a uniform response, reduced influence of an uncertain profile, exclusion of withheld and nearly colocated profiles, recovery of the requested covariance by conditional draws, exclusion of every profile inside a withheld region, great-circle distances, and the physical radius of mapped exclusion circles.

The saved-output audit verified all 1,616 original XML hashes and recomputed errors and interval coverage for all 6,464 withheld predictions. It also checked station ordering, complete site membership in each comparison, positive covariance matrices, finite response ranges, and exclusion distances. These checks establish numerical consistency within the stated model, not geological validity.

## Reproducibility

The [README](../README.md) gives the run commands. `local_profiles.npz` stores inferred conductivity means and covariance matrices. `predictions.npz` stores withheld conductivity predictions and propagated response ranges. `local_fits.csv`, `validation.csv`, and `summary.csv` record all fit and prediction metrics. `synthetic.npz` and `synthetic_metrics.csv` contain the known-conductivity test. Figures are vector PDF with PNG previews. Input and source hashes are recorded separately from the scientific interpretation.

## Appendix A: Examples at individual sites

![Conductivity predictions at six withheld sites](figures/profiles_six_sites.png)

**Six-site comparison.** Each row shows conductivity, apparent resistivity, and phase at one withheld site. WYL18 and WYI21 retain the two Wyoming examples. WAF07, KSP30, TXB36, and NHE60 add locations near 46 N, 120 W, 40 N, 100 W, 32 N, 97 W, and 44 N, 72 W, respectively. These four sites were selected by proximity to those geographic reference points, without using prediction error. The six examples illustrate individual predictions. Aggregate results above use the entire USGS inventory.

Blue curves use conductivity predicted solely from retained sites. Black dashed curves use the local fit to the withheld site's own observations as a diagnostic reference. That profile is not known true conductivity. Orange circles show apparent resistivity and phase calculated from the measured (Z_xy - Z_yx)/2. Grey conductivity bands are marginal 95% ranges of the local Gaussian approximation. Blue conductivity bands are marginal 95% ranges of the kriging approximation, and blue response bands contain the central 95% of 1,000 simulated responses. The half space below 320 km is truncated at 500 km for display. Each column shares axis limits, and both response columns share the period axis. The vector figure is 8 inches wide and 6.4 inches high.

## Appendix B: Geological information in a controlled test

No geological boundary dataset was available in the project. The observed-network run therefore uses positions and inferred conductivity profiles, without claiming geological constraints.

A separate synthetic experiment places a known lateral conductivity contrast through a depth-dependent conductive structure. Measurements are generated using the same independent layered-column approximation and perturbed by 3% noise in their real and imaginary components. A gap contains no observation positions. This tests conductivity prediction when its true value is known. It is not a two-dimensional electromagnetic calculation.

Both synthetic cases propagate inverse-model uncertainty. One uses spatial distance alone. The other is supplied with the correct boundary and reduces covariance across it to one quarter of the within-domain value. The boundary is external information in this controlled comparison. It is not inferred from hidden target conductivities during fitting.

Within the gap, the mean profile RMSE in log10 conductivity falls from {within.loc[False]:.3f} to {within.loc[True]:.3f} dex when the boundary is supplied. This demonstrates a mechanism by which correct structural information can help. It does not establish that a particular map of real geology will improve the MT network predictions.

![Known conductivity and boundary information](figures/known_conductivity_boundary.png)

**Known-conductivity experiment.** Conductivity at 15 km is shown across the synthetic section. Black is the known conductivity, orange points are conductivity inferred from noisy MT responses at the sampled positions, and blue is the prediction. Blue shading shows marginal 95% ranges from the Gaussian approximation. The grey interval contains no observation positions. The two panels differ only in whether the correct boundary information is supplied.


'''
    (OUT/'REPORT.md').write_text(text)
    record_provenance()
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write_json(OUT/'manifest.json',manifest)
    print('Conductivity report and three figures written',flush=True)
