"""
Role: Verify conductivity inference and spatial prediction.
Description: Checks layered responses, covariance, exclusions, and spatial distances.
Author: Dennies Bor
"""
import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist

from models import response,infer_profile,N_LAYERS,THICKNESS_M,gaussian_draws,MU0
from kriging import predict_profile,training_indices
from mt_tl.model import LayeredEarth
from mt_tl.impedance import surface_impedance


def test_conductivity_recursion_matches_existing_solver():
    rng=np.random.default_rng(41)
    m=rng.uniform(-4.,0.,(5,N_LAYERS))
    periods=np.geomspace(10.,10000.,31)
    actual=response(m,periods)
    for i in range(len(m)):
        expected=surface_impedance(LayeredEarth(10.**(-m[i]),THICKNESS_M),periods)
        assert_allclose(actual[i],expected,rtol=1e-13)
    assert_allclose(response(np.full(N_LAYERS,-2.),periods),np.sqrt(1j*2*np.pi/periods*MU0*100.),rtol=1e-13)


def test_inversion_reproduces_halfspace_response():
    periods=np.geomspace(10.,10000.,26)
    true=response(np.full(N_LAYERS,-2.),periods)
    tensor=np.zeros((4,len(periods)),dtype=complex)
    tensor[1],tensor[2]=true,-true
    variance=np.full(tensor.shape,.00001**2)
    mean,cov,diagnostics=infer_profile(periods,tensor,variance)
    assert diagnostics['converged']
    assert diagnostics['scalar_relative_error']<1e-6
    assert np.linalg.eigvalsh(cov).min()>0


def test_kriging_downweights_an_uncertain_profile():
    xyz=np.column_stack([np.arange(8)*35.,np.zeros(8)])
    mean=np.full((8,N_LAYERS),-2.)
    mean[3]=1.
    cov=np.tile(np.eye(N_LAYERS)*.01,(8,1,1))
    cov[3]=np.eye(N_LAYERS)*100.
    naive,_,_=predict_profile(xyz,mean,cov,np.array([110.,0.]),False)
    informed,informed_cov,_=predict_profile(xyz,mean,cov,np.array([110.,0.]),True)
    assert np.linalg.norm(informed+2)<np.linalg.norm(naive+2)
    assert np.linalg.eigvalsh(informed_cov).min()>0


def test_withheld_site_and_colocated_profile_cannot_enter_prediction():
    xyz=np.column_stack([np.arange(10)*35.,np.zeros(10)])
    xyz[1]=xyz[0]+.05
    distances=cdist(xyz,xyz)
    mean=np.full((10,N_LAYERS),-2.)
    mean+=np.arange(10)[:,None]*.05
    cov=np.tile(np.eye(N_LAYERS)*.05,(10,1,1))
    train=training_indices(distances,0,0.,np.ones(10,dtype=bool))
    assert 0 not in train and 1 not in train
    first,first_cov,pars=predict_profile(xyz[train],mean[train],cov[train],xyz[0])
    mean[:2]+=100.
    cov[:2]*=100.
    second,second_cov,other=predict_profile(xyz[train],mean[train],cov[train],xyz[0])
    assert_allclose(first,second,atol=1e-12)
    assert_allclose(first_cov,second_cov,atol=1e-12)
    assert pars==other
    far=training_indices(distances,4,100.,np.ones(10,dtype=bool))
    assert (distances[4,far]>100).all()


def test_profile_draws_preserve_cross_depth_covariance():
    rng=np.random.default_rng(98)
    covariance=np.full((N_LAYERS,N_LAYERS),.2)+np.eye(N_LAYERS)*.3
    draws=gaussian_draws(np.zeros(N_LAYERS),covariance,60000,rng)
    assert_allclose(np.cov(draws,rowvar=False),covariance,atol=.012)
    assert (10.**draws>0).all()


def test_entire_region_and_near_duplicates_cannot_influence_prediction():
    from regional import regional_training_mask
    coordinates = np.column_stack([np.arange(60)*35., np.zeros(60)])
    held = np.arange(20, 30)
    coordinates[50] = coordinates[22] + .05
    distances = cdist(coordinates, coordinates)
    keep = regional_training_mask(distances, held, np.ones(60, dtype=bool))
    assert not keep[held].any()
    assert not keep[50]
    means = np.full((60, N_LAYERS), -2.) + np.arange(60)[:, None]*.005
    covariance = np.tile(np.eye(N_LAYERS)*.05, (60, 1, 1))
    train = training_indices(distances, 25, 0., keep)
    assert len(train) == 24
    before, before_cov, before_parameters = predict_profile(
        coordinates[train], means[train], covariance[train], coordinates[25])
    means[~keep] += 100
    covariance[~keep] *= 100
    after, after_cov, after_parameters = predict_profile(
        coordinates[train], means[train], covariance[train], coordinates[25])
    assert_allclose(before, after, atol=1e-12)
    assert_allclose(before_cov, after_cov, atol=1e-12)
    assert before_parameters == after_parameters



def test_geographic_gap_distance_crosses_the_longitude_wrap():
    from regional import distances_from_centre
    points = np.array([[0., -179.9], [0., 179.0], [1., 179.9]])
    distance = distances_from_centre(points, (0., 179.9))
    assert_allclose(distance, np.deg2rad([.2, .9, 1.])*6371., atol=1e-9)
    assert (distance <= 50.).tolist() == [True, False, False]


def test_mapped_gap_boundary_matches_the_withholding_radius():
    from regional import distances_from_centre, region_geometries
    record = dict(region='test', centre_latitude=37.5, centre_longitude=-79., radius_km=200.)
    circle = region_geometries([record])['test']
    lonlat = np.asarray(circle.exterior.coords)
    distances = distances_from_centre(lonlat[:, ::-1], (37.5, -79.))
    assert_allclose(distances, 200., atol=1e-9)
