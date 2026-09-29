"""
Role: Infer, interpolate, and validate conductivity at USGS MT sites.
Description: Runs local inversions, spatial withholding, conditional draws, and reporting.
Author: Dennies Bor
"""
from pathlib import Path
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from models import infer_profile,response,gaussian_draws,DEPTH_M,INTERFACES_M,N_LAYERS,MU0
from kriging import predict_profile,earth_coordinates,training_indices

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=HERE/'results'
DRAWS=1000


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def fit_one(item):
    name,periods,tensor,variance=item
    mean,cov,record=infer_profile(periods,tensor,variance)
    return name,mean,cov,record


def fit_all():
    sites=pd.read_csv(DATA/'network_sites.csv')
    measurements=np.load(DATA/'native_observations.npz')
    jobs=[(name,measurements[name+'__periods'],measurements[name+'__impedance'],measurements[name+'__variance']) for name in sites.site]
    means,covs,rows=[],[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k,(name,mean,cov,record) in enumerate(pool.map(fit_one,jobs,chunksize=4)):
            means.append(mean)
            covs.append(cov)
            rows.append(dict(site=name,**record))
            if (k+1)%100==0:
                print(f'Layered profiles fitted: {k+1}/{len(sites)}',flush=True)
    np.savez_compressed(OUT/'local_profiles.npz',sites=sites.site.to_numpy(dtype=str),mean_log10_sigma=np.asarray(means),
                        covariance_log10_sigma=np.asarray(covs),depth_m=DEPTH_M,interfaces_m=INTERFACES_M)
    pd.DataFrame(rows).to_csv(OUT/'local_fits.csv',index=False)
    write_json(OUT/'configuration.json',dict(n_sites=len(sites),layers=N_LAYERS,interfaces_m=INTERFACES_M.tolist(),
        conductivity_unit='S/m',inferred_quantity='log10 conductivity',prior_mean_log10_sigma=-2,
        prior_adjacent_difference_sd=.75,prior_independent_sd=2.,error_model='Independent scalar real and imaginary errors',
        error_sd='max(sqrt((var_xy+var_yx)/8),0.05*abs((Zxy-Zyx)/2))',uncertainty='Local Gaussian approximation at the MAP',
        kriging='Multivariate ordinary kriging of conductivity with full within-profile covariance',
        spatial_lengths_km=[50,100,200,400],nugget_variance_ratio=.1,neighbours=24,conditional_draws=DRAWS,
        buffer_radii_km=[0,150],minimum_proximity_exclusion_km=1,geology_used_for_observed_network=False))
    print('All network profiles fitted',flush=True)


def validate():
    sites=pd.read_csv(DATA/'network_sites.csv')
    fitted=np.load(OUT/'local_profiles.npz')
    stats=pd.read_csv(OUT/'local_fits.csv')
    measurements=np.load(DATA/'native_observations.npz')
    if not np.array_equal(sites.site.to_numpy(),fitted['sites']) or not np.array_equal(sites.site.to_numpy(),stats.site.to_numpy()):
        raise ValueError('Station order differs between measurements and fitted profiles')
    xyz=earth_coordinates(sites[['latitude','longitude']])
    chord=cdist(xyz,xyz)
    distances=2*6371*np.arcsin(np.clip(chord/(2*6371),0,1))
    means,covs=fitted['mean_log10_sigma'],fitted['covariance_log10_sigma']
    eligible=stats.converged.to_numpy()&np.isfinite(means).all(axis=1)
    outputs={}
    records=[]
    rng=np.random.default_rng(23092026)
    for buffer in (0.,150.):
        for i,name in enumerate(sites.site):
            train=training_indices(distances,i,buffer,eligible)
            periods=measurements[name+'__periods']
            observed=measurements[name+'__impedance']
            scalar=.5*(observed[1]-observed[2])
            for propagate in (False,True):
                mean,cov,parameters=predict_profile(xyz[train],means[train],covs[train],xyz[i],propagate)
                draws=gaussian_draws(mean,cov,DRAWS,rng)
                responses=response(draws,periods)
                central=response(mean,periods)
                expected=responses.mean(axis=0)
                predicted=np.zeros_like(observed)
                predicted[1],predicted[2]=central,-central
                local=response(means[i],periods)
                empirical=np.concatenate([responses.real,responses.imag],axis=1)
                reference=np.r_[scalar.real,scalar.imag]
                lower,upper=np.quantile(empirical,[.025,.975],axis=0)
                key=f'{name}__{int(buffer)}__{int(propagate)}'
                outputs[key+'__mean']=mean
                outputs[key+'__covariance']=cov
                outputs[key+'__real_interval']=np.quantile(responses.real,[.025,.5,.975],axis=0)
                outputs[key+'__imag_interval']=np.quantile(responses.imag,[.025,.5,.975],axis=0)
                outputs[key+'__rho_interval']=np.quantile(abs(responses)**2/(2*np.pi/periods*MU0),[.025,.5,.975],axis=0)
                outputs[key+'__phase_interval']=np.quantile(np.angle(responses,deg=True),[.025,.5,.975],axis=0)
                records.append(dict(site=name,buffer_km=buffer,propagate_inversion_uncertainty=propagate,
                    nearest_km=float(distances[i,train].min()),furthest_neighbour_km=float(distances[i,train].max()),
                    scalar_relative_error=float(np.linalg.norm(central-scalar)/np.linalg.norm(scalar)),
                    tensor_relative_error=float(np.linalg.norm(predicted-observed)/np.linalg.norm(observed)),
                    local_fit_relative_error=float(np.linalg.norm(local-scalar)/np.linalg.norm(scalar)),
                    mean_response_relative_error=float(np.linalg.norm(expected-scalar)/np.linalg.norm(scalar)),
                    scalar_interval_coverage=float(np.mean((reference>=lower)&(reference<=upper))),
                    mean_log_sigma_sd=float(np.sqrt(np.diag(cov)).mean()),
                    local_fit_rms=float(stats.scalar_rms.iloc[i]),**parameters))
            if (i+1)%100==0:
                print(f'Conductivity predictions: radius={buffer:g} km, {i+1}/{len(sites)}',flush=True)
        pd.DataFrame(records).to_csv(OUT/'validation.csv',index=False)
        np.savez_compressed(OUT/'predictions.npz',**outputs)
    print('Conductivity interpolation and withheld MT checks complete',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','prepare','fit','validate','synthetic','provenance','report'],default='all')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage in ('all','prepare'):
        from inputs import prepare
        prepare()
    if args.stage in ('all','fit'):
        fit_all()
    if args.stage in ('all','validate'):
        validate()
    if args.stage in ('all','synthetic'):
        from synthetic import run_synthetic
        run_synthetic()
    if args.stage in ('all','provenance'):
        from reporting import record_provenance
        record_provenance()
    if args.stage in ('all','report'):
        from reporting import report
        report()


if __name__=='__main__':
    main()
