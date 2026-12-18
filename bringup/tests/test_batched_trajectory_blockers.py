"""Batch evidence equals individual checks, including moving/uncertain objects."""
from dataclasses import replace
import numpy as np
import pytest
from morai_common.collision import trajectory_collides,trajectory_collision_obstacles
from morai_navigation.lattice_inspection import InspectionConfig

@pytest.mark.parametrize('continuous',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
@pytest.mark.parametrize('seed',[2,19,83])
def test_batched_blockers_match_independent_predictions(continuous,fixed,seed):
    rng=np.random.default_rng(seed)
    cfg=replace(InspectionConfig(),continuous_polygon_sweep=continuous,fixed_cruise_speed=fixed,cruise_mps=50/3.6)
    x=np.arange(0.,45.,.25);xy=np.c_[x,1.5*np.sin(x/15)];yaw=np.arctan2(np.gradient(xy[:,1]),np.gradient(x))
    objects=[]
    for i in range(18):
        center=np.array([rng.uniform(-3,48),rng.uniform(-8,8),1.]);size=np.array([rng.uniform(.5,4),rng.uniform(.5,3),2.])
        o=dict(id=i,center=center,size=size,yaw=0.,velocity=np.array([0.,rng.uniform(-3,3)]) if i%3 else np.zeros(2),velocity_uncertainty=.2 if i%4==0 else 0.,turn_rate=.03 if i%5==0 else 0.)
        if i%2:o['polygon']=center[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*size[:2]/2
        objects.append(o)
    expected=np.array([trajectory_collides(xy,yaw,[o],cfg,8.) for o in objects])
    np.testing.assert_array_equal(trajectory_collision_obstacles(xy,yaw,objects,cfg,8.),expected)
    assert trajectory_collision_obstacles(xy,yaw,[],cfg,8.).shape==(0,)
