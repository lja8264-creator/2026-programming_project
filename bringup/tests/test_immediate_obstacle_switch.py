"""A clear alternative wins over braking on a newly obstructed commitment."""
import numpy as np
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates,resample_curve
from morai_navigation.lattice_geometry import frenet_curve
from morai_navigation.local_route_core import LocalRouteSelector


class WideRoad:
    def contains(self,body,yaw):return bool((abs(body[:,:,1])<8.).all())


def make_selector():
    ref=np.c_[np.arange(0.,200.25,.25),np.zeros(801)]
    cfg=InspectionConfig();e=LocalRouteSelector(ref,WideRoad(),cfg,avoidance_distance_enabled=True,
        obstacle_follow_gap_m=2.5,fixed_cruise_speed=True)
    samples=np.arange(0.,100.25,.25);xy=frenet_curve(samples,np.c_[samples,np.zeros(len(samples))],
        np.zeros(len(samples)),0.,0.,2.6,16.)
    xy,yaw,_=resample_curve(xy,.25)
    e.active=dict(xy=xy,yaw=yaw,offset=2.6,end_station=100.)
    e.mode='FOLLOW_LOCAL';e.pass_station=27.;e.immediate_obstructed_path_switch_enabled=True
    return e,np.array([30.,2.6,0.,3.])


def update(e,pose,objects):
    r=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    return r,e.update(r,pose,objects,1001.,1)


def test_new_obstruction_switches_in_same_update_instead_of_using_braking_prefix():
    e,pose=make_selector()
    obj=dict(id=2,center=np.array([55.,2.6,1.]),size=np.array([3.,1.,1.5]),yaw=0.)
    r,x=update(e,pose,[obj])
    assert x['path']is not None and x['speed_mps']>0.
    assert r['blocked_path_switch']['accepted']
    assert x['reason'].startswith('IMMEDIATE_CLEAR_CANDIDATE_SWITCH')
    assert not x['path'].get('braking_prefix') and x['path']['offset']!=2.6
    assert e.validate(x['path'],pose,[obj])==(True,'VALIDATED')
    assert sum(p['state']=='BLUE'for p in r['paths'])==1


def test_clear_active_path_is_not_reselected_on_color_flicker():
    e,pose=make_selector();r,x=update(e,pose,[])
    assert 'blocked_path_switch'not in r
    assert x['path'].get('retained') and x['path']['offset']==2.6


def test_blocked_global_and_blocked_active_select_a_different_side_without_stop():
    e,pose=make_selector()
    front=dict(id=1,center=np.array([45.,0.,1.]),size=np.array([4.,1.8,1.5]),yaw=0.)
    local=dict(id=2,center=np.array([55.,2.6,1.]),size=np.array([3.,1.,1.5]),yaw=0.)
    r,x=update(e,pose,[front,local])
    assert r['global_path_safety']['blocked']
    assert r['blocked_path_switch']['accepted']
    assert x['path']is not None and x['path']['offset']<0 and x['speed_mps']>0.
    assert not x['path'].get('braking_prefix')
    assert e.validate(x['path'],pose,[front,local])==(True,'VALIDATED')


def test_no_clear_alternative_does_not_force_an_occupied_path():
    e,pose=make_selector()
    wall=dict(id=9,center=np.array([42.,0.,1.]),size=np.array([3.,40.,2.]),yaw=0.)
    r,x=update(e,pose,[wall])
    assert not r['blocked_path_switch']['accepted']
    assert x['path']is None or x['path'].get('braking_prefix')


def test_normal_global_updates_are_not_reported_as_obstacle_switches():
    e,pose=make_selector();e.active=e.global_window(30.,35.);e.pass_station=None
    pose[1]=0.;r,x=update(e,pose,[])
    assert x['path'].get('global_follow') and x['speed_mps']>0.
    assert 'blocked_path_switch'not in r
    assert not x['reason'].startswith('IMMEDIATE_CLEAR_CANDIDATE_SWITCH')
