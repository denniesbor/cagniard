"""
Role: Spatial prediction of inferred conductivity profiles.
Description: Uses spatial covariance and uncertainty in the retained local inversions.
Author: Dennies Bor
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,block_diag
from scipy.spatial.distance import cdist
from models import DEPTH_M,N_LAYERS


def earth_coordinates(latlon):
    lat,lon=np.deg2rad(np.asarray(latlon)).T
    return 6371*np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def correlation(distance,length):
    r=np.sqrt(3)*distance/length
    return (1+r)*np.exp(-r)


def predict_profile(coordinates,means,covariances,target,propagate=True,domains=None,target_domain=None):
    """Ordinary multivariate kriging, fitted using retained conductivity profiles.

    Inversion covariance is an approximate error model for each inferred
    profile. This two-stage approximation is not a joint MT posterior.
    """
    n,layers=means.shape
    if n<4 or layers!=N_LAYERS:
        raise ValueError('At least four complete profiles are required')
    distance=cdist(coordinates,coordinates)
    cross_distance=cdist(coordinates,np.atleast_2d(target))[:,0]
    observed_cov=np.atleast_2d(np.cov(means,rowvar=False))
    z=np.log1p(DEPTH_M/1000)
    vertical=np.exp(-abs(z[:,None]-z[None,:]))
    scales=np.sqrt(np.maximum(np.diag(observed_cov),.2**2))
    depth_cov=.5*observed_cov+.5*vertical*scales[:,None]*scales[None,:]
    depth_cov+=np.eye(layers)*.05**2
    noise=block_diag(*covariances) if propagate else np.zeros((n*layers,n*layers))
    design=np.tile(np.eye(layers),(n,1))
    values=means.reshape(-1)
    best=None
    for length in (50.,100.,200.,400.):
        spatial=correlation(distance,length)
        spatial_cross=correlation(cross_distance,length)
        if domains is not None:
            spatial*=.25+.75*(np.asarray(domains)[:,None]==np.asarray(domains)[None,:])
            spatial_cross*=.25+.75*(np.asarray(domains)==target_domain)
        spatial.flat[::n+1]+=.1
        matrix=np.kron(spatial,depth_cov)+noise
        factor=cho_factor(matrix,lower=True,check_finite=False)
        solved=cho_solve(factor,np.column_stack([design,values]),check_finite=False)
        q=design.T@solved[:,:layers]
        qfactor=cho_factor(q,lower=True,check_finite=False)
        intercept=cho_solve(qfactor,design.T@solved[:,-1],check_finite=False)
        residual=values-design@intercept
        alpha=solved[:,-1]-solved[:,:layers]@intercept
        score=2*np.log(np.diag(factor[0])).sum()+2*np.log(np.diag(qfactor[0])).sum()+residual@alpha
        if best is None or score<best[0]:
            best=(score,length,factor,solved[:,:layers],qfactor,intercept,alpha,spatial_cross)
    score,length,factor,ki_design,qfactor,intercept,alpha,spatial_cross=best
    cross=np.kron(spatial_cross[None,:],depth_cov)
    mean=intercept+cross@alpha
    mean_factor=np.eye(layers)-cross@ki_design
    covariance=1.1*depth_cov-cross@cho_solve(factor,cross.T,check_finite=False)
    covariance+=mean_factor@cho_solve(qfactor,mean_factor.T,check_finite=False)
    covariance=.5*(covariance+covariance.T)
    return mean,covariance,dict(length_km=length,n_train=n)


def training_indices(distances,target,buffer_km,eligible,neighbours=24):
    retained=np.flatnonzero(eligible&(distances[target]>max(1.,buffer_km)))
    return retained[np.argsort(distances[target,retained])[:neighbours]]
