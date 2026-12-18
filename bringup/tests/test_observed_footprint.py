import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from morai_navigation.lattice_core import observed_footprint,collides,LatticeConfig


def test_diagonal_side_curb_does_not_fill_empty_space_around_ego():
    rotation=Rotation.from_euler('z',65,degrees=True)
    object_rotation=Rotation.from_euler('z',-30,degrees=True)
    support=object_rotation.apply(np.array([[x,y,z] for x in (-4.,4.) for y in (-.535,.535) for z in (-.1,.1)]))+[0.,-5.438,-.3]
    world=rotation.apply(support)+[51.,1167.,0.]
    axis=rotation.apply(object_rotation.apply([1.,0.,0.]))
    ob=observed_footprint(world,axis)
    lo,hi=world.min(axis=0),world.max(axis=0)
    aabb={'center':(lo+hi)/2,'size':hi-lo,'yaw':0.}
    xy=np.array([[51.,1167.]]);yaw=np.array([math.radians(65)])
    assert collides(xy,yaw,[aabb],LatticeConfig())
    assert not collides(xy,yaw,[ob],LatticeConfig())
    assert np.allclose(ob['size'],[8.,1.07,.2])


def test_full_rotation_footprint_encloses_all_support_and_still_blocks_front():
    rotation=Rotation.from_euler('xyz',[12.,-8.,65.],degrees=True)
    support=np.array([[x,y,z] for x in (-2.,2.) for y in (-1.,1.) for z in (-.6,.6)])
    points=rotation.apply(support)+[2.,0.,1.]
    ob=observed_footprint(points,rotation.apply([1.,0.,0.]))
    yaw=ob['yaw'];c,s=math.cos(yaw),math.sin(yaw)
    local=(points[:,:2]-ob['center'][:2])@np.array([[c,-s],[s,c]])
    assert np.all(np.abs(local)<=ob['size'][:2]/2+1e-9)
    assert collides(np.array([[0.,0.]]),np.array([0.]),[ob],LatticeConfig())


def test_invalid_axis_fails_closed():
    with pytest.raises(ValueError):observed_footprint([[0,0,0],[1,1,1]],[0,0,1])


def test_convex_observed_outline_does_not_fill_empty_box_corners():
    ob=observed_footprint([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]], [1.,0.,0.])
    cfg=LatticeConfig(front=.2,rear=.2,half_width=.2,margin=0.,step=0.)
    box={k:v for k,v in ob.items() if k!='polygon'}
    assert collides(np.array([[1.8,1.8]]),np.array([0.]),[box],cfg)
    assert not collides(np.array([[1.8,1.8]]),np.array([0.]),[ob],cfg)
    assert collides(np.array([[.6,.6]]),np.array([0.]),[ob],cfg)
