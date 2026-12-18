"""Manual candidate colors separate current danger from newly swept occupancy."""
import math
import numpy as np
import pytest
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_common.collision import collides


def scene(x,y,length,width,angle=0.,ident=7):
    c,s=math.cos(angle),math.sin(angle);axes=np.array([[c,-s],[s,c]])
    origin=np.array([12.,-5.]);center=origin+np.array([x,y])@axes.T
    pose=np.r_[origin,angle,0.]
    obj=dict(id=ident,center=np.r_[center,1.],size=np.array([length,width,1.5]),yaw=angle)
    return pose,obj


@pytest.mark.parametrize('angle',[0.,.7,-math.pi/2])
def test_leaving_initial_rear_overlap_keeps_empty_forward_candidates_yellow(angle):
    pose,obj=scene(-1.8,0.,1.,.5,angle)
    r=inspect_candidates(pose,[obj])
    assert r['current_occupancy_warning'] and r['current_occupancy_obstacle_ids']==[7]
    assert r['selected_index']==3 and all(p['state']=='YELLOW' for p in r['paths'])
    assert all(not p['blocking_obstacle_ids'] for p in r['paths'])
    # This is an advisory color policy. The independent full-body check still
    # reports the actual current overlap; it has not been weakened globally.
    assert collides(pose[None,:2],pose[None,2],[obj],InspectionConfig())


@pytest.mark.parametrize('angle',[0.,.7,-math.pi/2])
def test_side_overlap_only_blocks_candidates_entering_more_of_the_object(angle):
    # The object genuinely overlaps the margin-padded body (edge y=1.25),
    # rather than touching only the former sample-step approximation.
    pose,obj=scene(3.,1.5,1.,.5,angle)
    r=inspect_candidates(pose,[obj]);assert r['current_occupancy_warning']
    assert all(p['state']=='YELLOW' for p in r['paths'] if p['offset_m']<=0)
    assert all(p['state']=='RED' and p['blocking_obstacle_ids']==[7] for p in r['paths'] if p['offset_m']>0)


def test_initial_front_overlap_is_not_dropped_when_forward_travel_enters_more_of_it():
    pose,obj=scene(4.2,0.,2.,1.)
    r=inspect_candidates(pose,[obj])
    assert r['current_occupancy_warning'] and all(p['state']=='RED' for p in r['paths'])
    assert r['selected_index'] is None


def test_fully_initial_occupancy_is_a_current_warning_not_a_new_path_collision():
    pose,obj=scene(1.5,0.,1.,1.)
    r=inspect_candidates(pose,[obj])
    assert r['current_occupancy_obstacle_ids']==[7] and all(p['state']=='YELLOW' for p in r['paths'])
    assert collides(pose[None,:2],pose[None,2],[obj],InspectionConfig())


def test_new_forward_obstacle_remains_detected_independently_of_a_rear_warning():
    pose,rear=scene(-1.8,0.,1.,.5);_,side=scene(20.,3.5,4.,1.8,ident=8)
    r=inspect_candidates(pose,[rear,side]);assert r['current_occupancy_obstacle_ids']==[7]
    assert r['paths'][3]['state']=='YELLOW'
    assert any(p['state']=='RED' and p['blocking_obstacle_ids']==[8] for p in r['paths'])
    assert all(7 not in p['blocking_obstacle_ids'] for p in r['paths'])


def test_observed_polygon_and_uncertainty_survive_initial_footprint_clipping():
    pose,obj=scene(3.,1.5,1.,.5)
    xy=obj['center'][:2];obj['polygon']=xy+np.array([[-.5,-.25],[.5,-.25],[.5,.25],[-.5,.25]])
    obj['extra_padding']=.05
    r=inspect_candidates(pose,[obj]);assert r['current_occupancy_warning']
    assert r['paths'][3]['state']=='YELLOW'
    assert all(p['state']=='RED' for p in r['paths'] if p['offset_m']>0.)
