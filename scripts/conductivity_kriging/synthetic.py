"""
Role: Evaluate interpolation against known synthetic conductivity.
Description: Compares predictions with and without the supplied conductivity boundary.
Author: Dennies Bor
"""
import numpy as np
import pandas as pd
from models import response,infer_profile,DEPTH_M,N_LAYERS
from kriging import predict_profile
from run import OUT,write_json


def truth(x):
    x=np.atleast_1d(x)
    logdepth=np.log(DEPTH_M)
    body=np.exp(-.5*((logdepth-np.log(20000.))/.9)**2)
    return -3.+.2*np.cos(x[:,None]/150.)+((x>0)*1.8)[:,None]*body[None,:]


def run_synthetic():
    rng=np.random.default_rng(34931)
    observed_x=np.r_[np.arange(-210.,-49.,35.),np.arange(70.,211.,35.)]
    target_x=np.arange(-200.,201.,5.)
    periods=np.geomspace(12.,8000.,26)
    true_observed=truth(observed_x)
    impedance=response(true_observed,periods)
    means,covariances=[],[]
    for z in impedance:
        noise=.03*abs(z)
        observed=z+noise*(rng.normal(size=len(z))+1j*rng.normal(size=len(z)))
        tensor=np.zeros((4,len(z)),complex)
        tensor[1],tensor[2]=observed,-observed
        variance=np.tile(noise**2,(4,1))
        m,c,_=infer_profile(periods,tensor,variance)
        means.append(m)
        covariances.append(c)
    means,covariances=np.asarray(means),np.asarray(covariances)
    xyz=np.column_stack([observed_x,np.zeros(len(observed_x))])
    arrays=dict(observed_x_km=observed_x,target_x_km=target_x,true_observed_log_sigma=true_observed,
                true_target_log_sigma=truth(target_x),inferred_observed_log_sigma=means,depth_m=DEPTH_M)
    rows=[]
    for geology in (False,True):
        predictions,sd=[],[]
        for i,x in enumerate(target_x):
            domains=(observed_x>0).astype(int) if geology else None
            mean,cov,pars=predict_profile(xyz,means,covariances,[x,0.],True,domains,int(x>0))
            predictions.append(mean)
            sd.append(np.sqrt(np.diag(cov)))
            actual=truth(x)[0]
            rows.append(dict(x_km=x,known_boundary=geology,rmse_log10_sigma=float(np.sqrt(np.mean((mean-actual)**2))),
                             coverage95=float(np.mean(abs(mean-actual)<=1.96*np.sqrt(np.diag(cov))))))
        arrays[f'prediction_{int(geology)}']=np.asarray(predictions)
        arrays[f'sd_{int(geology)}']=np.asarray(sd)
    np.savez_compressed(OUT/'synthetic.npz',**arrays)
    pd.DataFrame(rows).to_csv(OUT/'synthetic_metrics.csv',index=False)
    write_json(OUT/'synthetic_configuration.json',dict(
        conductivity='Known smooth depth anomaly with a lateral boundary at x=0 km',
        source_model='Independent 1-D layered responses at each location, not a 2-D electromagnetic solution',
        observation_noise='3% complex scalar real/imaginary components',observed_x_km=observed_x.tolist(),
        geological_information='Exact boundary supplied only in the controlled boundary-informed case',
        between_domain_covariance_fraction=.25))
    print('Known-conductivity and geological-boundary experiment complete',flush=True)
