"""
Role: Layered conductivity inference and Gaussian uncertainty.
Description: Evaluates layered responses and fits conductivity on fixed depth interfaces.
Author: Dennies Bor
"""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import cho_factor,cho_solve

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from mt_tl.constants import MU0

INTERFACES_M=np.array([500.,2000.,5000.,10000.,20000.,40000.,80000.,160000.,320000.])
THICKNESS_M=np.diff(np.r_[0.,INTERFACES_M])
DEPTH_M=np.r_[INTERFACES_M[0]/2,(INTERFACES_M[:-1]+INTERFACES_M[1:])/2,480000.]
N_LAYERS=len(INTERFACES_M)+1
D=np.diff(np.eye(N_LAYERS),axis=0)
PRIOR_PRECISION=D.T@D/(.75**2)+np.eye(N_LAYERS)/(2.**2)
PRIOR_ROOT=np.linalg.cholesky(PRIOR_PRECISION).T


def response(log_sigma,periods):
    """Surface E/H impedance for scalar or batched log10 conductivity profiles."""
    m=np.atleast_2d(log_sigma)
    rho=10.**(-m)
    omega=2*np.pi/np.asarray(periods)[None,:]
    z=np.sqrt(1j*omega*MU0*rho[:,-1,None])
    for k in range(N_LAYERS-2,-1,-1):
        eta=np.sqrt(1j*omega*MU0*rho[:,k,None])
        kh=np.sqrt(1j*omega*MU0/rho[:,k,None])*THICKNESS_M[k]
        t=np.tanh(kh)
        z=eta*(z+eta*t)/(eta+z*t)
    return z[0] if np.asarray(log_sigma).ndim==1 else z


def infer_profile(periods,tensor,variance):
    """MAP profile and local Gaussian approximation under a stated error model."""
    scalar=.5*(tensor[1]-tensor[2])
    scalar_variance=.25*(variance[1]+variance[2])
    # The archived variance is that of the complex value, so each part carries half.
    error=np.maximum(np.sqrt(scalar_variance/2),.05*np.abs(scalar))
    if not np.isfinite(error).all() or np.any(error<=0):
        raise ValueError('Finite positive response uncertainty required')
    def residual(m):
        delta=(response(m,periods)-scalar)/error
        return np.r_[delta.real,delta.imag,PRIOR_ROOT@(m+2.)]
    apparent_rho=abs(scalar)**2/(2*np.pi/periods*MU0)
    initial=-np.log10(np.median(apparent_rho))
    best=None
    for start in (initial,-2.):
        fit=least_squares(residual,np.full(N_LAYERS,start),max_nfev=180,
                          ftol=1e-8,xtol=1e-8,gtol=1e-8)
        if best is None or fit.cost<best.cost:
            best=fit
    m=best.x
    covariance=cho_solve(cho_factor(best.jac.T@best.jac,lower=True),np.eye(N_LAYERS))
    fitted=response(m,periods)
    projection=np.zeros_like(tensor)
    projection[1],projection[2]=scalar,-scalar
    model_tensor=np.zeros_like(tensor)
    model_tensor[1],model_tensor[2]=fitted,-fitted
    return m,covariance,dict(converged=bool(best.success),objective=float(2*best.cost),
        scalar_rms=float(np.sqrt(np.mean(best.fun[:2*len(periods)]**2))),
        scalar_relative_error=float(np.linalg.norm(fitted-scalar)/np.linalg.norm(scalar)),
        tensor_relative_error=float(np.linalg.norm(model_tensor-tensor)/np.linalg.norm(tensor)),
        tensor_structure_floor=float(np.linalg.norm(projection-tensor)/np.linalg.norm(tensor)),
        n_periods=len(periods),n_evaluations=int(best.nfev))


def gaussian_draws(mean,covariance,n,rng):
    eig,vectors=np.linalg.eigh(.5*(covariance+covariance.T))
    if eig.min() < -1e-8:
        raise ValueError(f'Indefinite profile covariance: {eig.min()}')
    factor=vectors*np.sqrt(np.maximum(eig,0))[None,:]
    return mean+rng.normal(size=(n,len(mean)))@factor.T
