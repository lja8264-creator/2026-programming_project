"""Near-static motion must retain a swept proof without sample-step inflation."""
from types import SimpleNamespace
import numpy as np
from morai_common.collision import collision_mask
from morai_common.continuous_collision import continuous_collision_mask


def scene(y=1.3):
    cfg=SimpleNamespace(front=3.5,rear=1.2,half_width=1.05,margin=.1,step=.5,
                        continuous_polygon_sweep=True)
    poly=np.array([[0.,y],[2.,y],[2.,y+1.],[0.,y+1.]])
    obj=dict(polygon=poly,center=np.r_[poly.mean(axis=0),0.],size=np.array([2.,1.,1.]),
             yaw=0.,velocity=np.zeros(2),velocity_uncertainty=0.,turn_rate=0.,extra_padding=0.)
    return cfg,obj,np.array([[0.,0.],[.5,0.],[1.,0.]]),np.zeros(3)


def test_numerical_drift_does_not_invent_half_metre_body_padding():
    cfg,obj,xy,yaw=scene()
    assert not collision_mask(xy,yaw,[obj],cfg).any()
    drifting=dict(obj,velocity=np.array([2.7e-7,-9.4e-8]),velocity_uncertainty=1.7e-6)
    assert not collision_mask(xy,yaw,[drifting],cfg,times=np.array([0.,2.,4.]),time_uncertainty=.25).any()
    assert drifting['velocity_uncertainty']==1.7e-6


def test_near_static_displacement_and_growth_are_not_discarded():
    cfg,obj,xy,yaw=scene(y=1.1502)
    moving=dict(obj,velocity=np.array([0.,-5e-5]),velocity_uncertainty=2e-5,turn_rate=1e-5)
    times=np.array([0.,2.,4.]);uncertainty=.5
    growth=np.linalg.norm(moving['velocity'])+moving['velocity_uncertainty']+abs(moving['turn_rate'])*np.linalg.norm(moving['size'][:2])/2
    envelope=dict(obj,extra_padding=(times.max()+uncertainty)*growth)
    expected=continuous_collision_mask(xy,yaw,[envelope],cfg)
    actual=collision_mask(xy,yaw,[moving],cfg,times,uncertainty)
    assert expected.any() and np.array_equal(expected,actual)


def test_actual_contact_remains_blocked_with_numerical_motion():
    cfg,obj,xy,yaw=scene(y=1.)
    obj['velocity_uncertainty']=1e-6
    assert collision_mask(xy,yaw,[obj],cfg).any()


def test_measured_small_uncertainty_uses_full_displacement_envelope():
    cfg,obj,xy,yaw=scene()
    moving=dict(obj,velocity=np.array([.001,0.]),velocity_uncertainty=.000535)
    times=np.array([0.,2.,4.]);reserve=.25
    envelope=dict(obj,extra_padding=4.25*(.001+.000535))
    assert np.array_equal(collision_mask(xy,yaw,[moving],cfg,times,reserve),
                          continuous_collision_mask(xy,yaw,[envelope],cfg))
    assert not collision_mask(xy,yaw,[moving],cfg,times,reserve).any()


def test_present_query_does_not_invent_future_occupancy_but_prediction_blocks():
    cfg,obj,xy,yaw=scene(y=2.)
    moving=dict(obj,velocity=np.array([0.,-1.]))
    assert not collision_mask(xy,yaw,[moving],cfg).any()
    assert collision_mask(xy,yaw,[moving],cfg,np.array([0.,1.,2.])).any()
