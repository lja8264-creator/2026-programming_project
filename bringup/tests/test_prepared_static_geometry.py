"""Snapshot geometry reuse preserves contacts and does not cache occupancy proof."""
from dataclasses import replace
import numpy as np
import pytest
from morai_common.continuous_collision import prepare_static_obstacles,continuous_collision_mask,_hull
from morai_common.safety import VehicleEnvelope
from morai_common.collision import collision_mask

@pytest.mark.parametrize('seed',[2,41,196])
def test_prepared_geometry_matches_plain_sweeps_and_new_padding(seed):
    rng=np.random.default_rng(seed);cfg=VehicleEnvelope(continuous_polygon_sweep=True)
    for _ in range(8):
        xy=np.cumsum(rng.normal(size=(12,2))*.3,axis=0);yaw=np.cumsum(rng.normal(size=12)*.12)
        objects=[dict(id=i,polygon=_hull(rng.normal(size=(8,2))*.3+rng.uniform(-3,3,2)),size=np.array([.1,1.,2.]),velocity=[0.,0.],extra_padding=.02) for i in range(7)]
        prepared=prepare_static_obstacles(objects)
        expected=continuous_collision_mask(xy,yaw,objects,cfg,True)
        actual=continuous_collision_mask(xy,yaw,prepared,cfg,True)
        for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
        for i in range(len(objects)):
            assert objects[i]['polygon'].flags.writeable
            prepared[i]['extra_padding']=.6;objects[i]['extra_padding']=.6
        np.testing.assert_array_equal(continuous_collision_mask(xy,yaw,prepared,cfg),continuous_collision_mask(xy,yaw,objects,cfg))
        prepared[0]['polygon']=prepared[0]['polygon']+20.
        objects[0]['polygon']=objects[0]['polygon']+20.
        np.testing.assert_array_equal(continuous_collision_mask(xy,yaw,prepared,cfg),continuous_collision_mask(xy,yaw,objects,cfg))


def test_dynamic_and_invalid_occupancy_still_takes_current_checks():
    cfg=VehicleEnvelope(continuous_polygon_sweep=True);x=np.arange(0.,20.,.25);xy=np.c_[x,np.zeros(len(x))];yaw=x*0.
    poly=np.array([[9.,-.5],[11.,-.5],[11.,.5],[9.,.5]])
    static=dict(center=np.array([10.,0.,1.]),size=np.array([2.,1.,2.]),yaw=0.,polygon=poly)
    moving=dict(static,velocity=np.array([0.,1.]),velocity_uncertainty=.2)
    for objects in ([static],[static,moving]):
        for times in (None,x/5.):
            np.testing.assert_array_equal(collision_mask(xy,yaw,objects,cfg,times),collision_mask(xy,yaw,prepare_static_obstacles(objects),cfg,times))
    with pytest.raises(ValueError):prepare_static_obstacles([dict(static,polygon=np.array([[float('nan'),0.]]))])


def test_bounded_sweep_distances_and_prepared_candidate_context_are_exact():
    from morai_common.continuous_collision import _sweep_distances2
    from morai_navigation.candidate_collision import candidate_obstacle_hits,prepare_candidate_collision_context
    from morai_navigation.lattice_inspection import InspectionConfig
    rng=np.random.default_rng(123)
    for _ in range(30):
        pts=rng.uniform(-4.,4.,(24,8,2))
        ang=np.linspace(0.,2*np.pi,10,endpoint=False)
        poly=np.c_[np.cos(ang),np.sin(ang)]*rng.uniform(.3,2.,2)
        thresh2=rng.uniform(0.,.4,24)**2+1e-18
        np.testing.assert_array_equal(_sweep_distances2(pts,poly)<=thresh2,
                                      _sweep_distances2(pts,poly,max_distance2=thresh2)<=thresh2)
    cfg=InspectionConfig(step=.25,continuous_polygon_sweep=True)
    pose=np.array([0.,0.,0.,4.])
    obstacles=[dict(id=k,center=np.array([dx,dy,.5]),size=np.array([.8,.6,1.2]),yaw=.1,
                    polygon=np.array([[dx-.4,dy-.3],[dx+.4,dy-.3],[dx+.4,dy+.3],[dx-.4,dy+.3]]),
                    velocity=np.zeros(2),velocity_uncertainty=.3,extra_padding=.15)
               for k,(dx,dy) in enumerate([(1.2,1.55),(-1.35,0.),(8.,0.),(15.,25.),(-20.,-18.)])]
    ctx=prepare_candidate_collision_context(pose,obstacles,cfg)
    assert ctx is not None
    for turn in (-.08,0.,.08):
        s=np.arange(0.,12.25,.25)
        yaw=turn*s/3.
        xy=np.c_[s,turn*s*s/6.]
        expected=candidate_obstacle_hits(xy,yaw,pose,obstacles,cfg,return_mask=True)
        actual=candidate_obstacle_hits(xy,yaw,pose,obstacles,cfg,return_mask=True,prepared_context=ctx)
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)
