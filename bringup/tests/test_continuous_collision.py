"""Independent geometric references for the static continuous sweep kernel."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from morai_common.continuous_collision import (
    _convex_polygon, _distance2, _hull, _sweep_distances2, continuous_collision_mask,
)


def config():
    return SimpleNamespace(front=3.5, rear=1.2, half_width=1.05, margin=.25, step=.25)


def obstacle(polygon, **fields):
    polygon=np.asarray(polygon,float)
    return dict(polygon=polygon,center=np.r_[polygon.mean(axis=0),1.],
                size=np.array([1.,1.,2.]),yaw=0.,**fields)


@pytest.mark.parametrize('offset',[0.,1000.,100000.])
def test_batched_eight_point_hull_distance_matches_explicit_hull_reference(offset):
    rng=np.random.default_rng(627)
    for _ in range(8):
        points=rng.normal(size=(16,8,2))*2.+offset
        polygon=_hull(rng.normal(size=(7,2))*.4+np.array([4.,0.])+offset)
        expected=np.array([_distance2(_hull(p),polygon) for p in points])
        actual=_sweep_distances2(points,polygon)
        assert np.allclose(actual,expected,rtol=1e-8,atol=1e-9)


@pytest.mark.parametrize('polygon',[
    np.array([[5.,0.]]), np.array([[5.,-1.],[5.,1.]]),
    np.array([[5.,-1.],[5.,1.],[5.,1.]])])
def test_degenerate_static_support_matches_explicit_reference(polygon):
    rng=np.random.default_rng(51);points=rng.normal(size=(12,8,2))
    expected=np.array([_distance2(_hull(p),polygon) for p in points])
    assert np.allclose(_sweep_distances2(points,polygon),expected,atol=1e-10)


def test_star_order_cannot_be_mistaken_for_an_ordered_convex_polygon():
    angles=np.arange(5)*4*math.pi/5
    star=np.c_[np.cos(angles),np.sin(angles)]
    convex=_convex_polygon(star)
    assert np.array_equal(convex,_hull(star))


@pytest.mark.parametrize('close_ring',[False,True])
def test_repeated_vertices_cannot_hide_self_intersecting_star_turns(close_ring):
    angles=np.arange(5)*4*math.pi/5
    star=np.c_[np.cos(angles),np.sin(angles)]
    duplicated=np.repeat(star,2,axis=0)
    if close_ring:duplicated=np.r_[duplicated,duplicated[:2]]
    convex=_convex_polygon(duplicated);hull=_hull(star)
    assert np.array_equal(convex,hull)
    # The wrong star boundary is much farther away than its true convex hull
    # at an exterior edge midpoint, which can otherwise miss padded contact.
    edge=hull[1]-hull[0];outward=np.array([edge[1],-edge[0]])/np.linalg.norm(edge)
    center=(hull[0]+hull[1])/2+.02*outward
    square=center+np.array([[-.001,-.001],[.001,-.001],[.001,.001],[-.001,.001]])
    points=np.repeat(square,2,axis=0)[None,:,:]
    expected=_distance2(square,hull)
    assert _sweep_distances2(points,convex)[0]==pytest.approx(expected,abs=1e-12)


@pytest.mark.parametrize('angle',[.3,1.7,math.pi])
def test_shortest_linear_pose_sweep_covers_every_densely_sampled_padded_body(angle):
    cfg=config();xy=np.array([[0.,0.],[.4,.2]]);yaw=np.array([0.,angle])
    rng=np.random.default_rng(104)
    for fraction in np.linspace(0.,1.,17):
        heading=angle*fraction;c,s=math.cos(heading),math.sin(heading)
        # A point just inside each random padded body edge must be retained.
        local=np.array([rng.uniform(-cfg.rear-cfg.margin,cfg.front+cfg.margin),
                        cfg.half_width+cfg.margin-.00001])
        point=xy[0]*(1-fraction)+xy[1]*fraction+local@np.array([[c,s],[-s,c]])
        poly=point+np.array([[-.001,-.001],[.001,-.001],[.001,.001],[-.001,.001]])
        ob=obstacle(poly)
        # Keep this reference free of extra/minimum-width uncertainty buffers.
        ob['size']=np.array([1.,1.,2.])
        mask=continuous_collision_mask(xy,yaw,[ob],cfg)
        assert mask[0],(angle,fraction,point)


def test_far_polygon_broad_phase_cannot_change_ordered_hits():
    xy=np.array([[0.,0.],[.25,0.],[.5,0.]])
    near=obstacle([[1.,-.5],[2.,-.5],[2.,.5],[1.,.5]])
    far=obstacle([[100.,100.],[101.,100.],[101.,101.],[100.,101.]])
    mask,hits=continuous_collision_mask(xy,np.zeros(3),[far,near],config(),True)
    assert hits.tolist()==[False,True] and mask.all()


@pytest.mark.parametrize('fields',[dict(velocity=np.array([.001,0.])),
    dict(velocity_uncertainty=.001),dict(turn_rate=.001),dict(polygon=None)])
def test_static_only_kernel_rejects_accidental_dynamic_or_unmeasured_input(fields):
    ob=obstacle([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    ob.update(fields)
    with pytest.raises(ValueError,match='static observed polygons'):
        continuous_collision_mask(np.zeros((1,2)),np.zeros(1),[ob],config())


def test_empty_trajectory_preserves_shapes_and_per_obstacle_order():
    mask,hits=continuous_collision_mask(np.empty((0,2)),np.empty(0),[{}],config(),True)
    assert mask.shape==(0,) and hits.tolist()==[False]
