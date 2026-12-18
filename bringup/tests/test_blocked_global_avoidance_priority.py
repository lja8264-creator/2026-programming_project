"""A safe zero-offset braking remainder cannot suppress real avoidance search."""
import copy,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.collision import trajectory_collides
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings

ROOT=Path(__file__).resolve().parents[1]


class Road:
    def contains(self,p,y):return bool((np.abs(p[:,:,1])<7.).all())


def scene():
    ref=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    e=LocalRouteSelector(ref,Road(),cfg,fixed_cruise_speed=True)
    initial=np.zeros(4);r=inspect_candidates(initial,[],cfg,ref,reference_source='GLOBAL_PATH')
    old=e.update(r,initial,[],0.,0)['path'];assert old['raw_global']
    pose=np.array([10.,0.,0.,6.]);obstacle=dict(id=1,center=np.array([44.,0.,1.]),size=np.array([4.,1.8,1.]),yaw=0.)
    e.pass_station=e.obstacle_end(obstacle,10.);e.mode='FOLLOW_LOCAL'
    return e,pose,[obstacle]


def test_blocked_global_searches_valid_offset_before_held_zero_return_prefix():
    e,pose,objects=scene();r=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    held=e.committed(pose,objects,10.,35.)
    assert held is not None and held['window_limited'] and held['offset']==0.
    assert e.validate(held,pose,objects)==(True,'VALIDATED')
    output=e.update(r,pose,objects,1.,1)
    assert r['global_path_safety']['blocked']
    assert output['state']=='FOLLOW_LOCAL' and abs(output['path']['offset'])>.1
    assert not output['path'].get('braking_prefix') and e.validate(output['path'],pose,objects)==(True,'VALIDATED')


def test_partial_advisory_zero_target_is_not_a_new_avoidance():
    e,_,_=scene();e.pass_station=None;e.mode='FOLLOW_GLOBAL'
    pose=np.array([2.,0.,0.,6.]);objects=[dict(id=1,center=np.array([41.5,0.,1.]),size=np.array([4.,1.8,1.]),yaw=0.)]
    # Stage1 used a still-fresh earlier state. Its zero-target world window
    # ends before the now-blocked raw GLOBAL window computed from latestpose.
    r=inspect_candidates(np.zeros(4),objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    assert e.validate(dict(xy=r['paths'][3]['xy'],yaw=r['paths'][3]['yaw'],global_follow=True),pose,objects)[0]
    output=e.update(r,pose,objects,1.,1)
    assert r['global_path_safety']['blocked']
    assert output['path'] is not None and abs(output['path']['offset'])>.1


def test_no_executable_offset_uses_explicit_finite_braking_remainder_not_fake_avoidance():
    e,pose,objects=scene();e.pass_station=None;e.maneuver_settings=ManeuverSettings(enabled=False)
    class NarrowRoad:
        def contains(self,p,y):return bool((np.abs(p[:,:,1])<1.3).all())
    e.road=NarrowRoad()
    r=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    colors=[p['state'] for p in r['paths']];blocked=[p['obstacle_blocked'] for p in r['paths']]
    assert colors[3]=='RED'
    output=e.update(r,pose,objects,1.,1)
    assert [p['state'] for p in r['paths']]==colors and [p['obstacle_blocked'] for p in r['paths']]==blocked
    assert r['selected_index'] is None
    assert not any(p['execution_reason']=='VALIDATED_ACTIVE_PATH' for p in r['paths'])
    assert output['path'] is not None and output['path']['braking_prefix'] and output['path']['window_limited']
    assert output['state']=='FOLLOW_GLOBAL' and output['reason'].startswith('BRAKING_PREFIX:')
    assert e.pass_station is None and not output['terminal']
    assert 0.<output['speed_mps']<=e.finite_prefix_speed(output['path'],pose,30/3.6)


def test_collision_in_old_prefix_still_stops_when_offsets_are_unsafe():
    e,pose,objects=scene();e.maneuver_settings=ManeuverSettings(enabled=False)
    objects.append(dict(id=2,center=np.array([24.,0.,1.]),size=np.array([4.,40.,1.]),yaw=0.))
    r=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH');output=e.update(r,pose,objects,1.,1)
    assert output['path'] is None and output['speed_mps']==0.


def attrs(v):
    if isinstance(v,dict):return SimpleNamespace(**{k:attrs(x) for k,x in v.items()})
    if isinstance(v,list):return [attrs(x) for x in v]
    return v


def test_recorded_npc_scene_prefers_full_checked_refinement_to_zero_global_remainder():
    capture=ROOT/'verification/stage2_recovered_morai_stop_0.json'
    if not capture.exists():pytest.skip('Recorded NPC snapshot unavailable')
    m=json.loads(capture.read_text())['messages'];state=m['state'];q=state['pose']['orientation']
    pose=np.array([state['pose']['position']['x'],state['pose']['position']['y'],
        math.atan2(2*(q['w']*q['z']+q['x']*q['y']),1-2*(q['y']**2+q['z']**2)),state['twist']['linear']['x']])
    ref=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in m['route']['poses']])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05,fixed_cruise_speed=True)
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),m['route']['link_ids'])
    message=attrs(m['objects']);objects,_=decode_occupancy(message,stamp_seconds(message.header.stamp),'mgeo_local',1)
    source=m['last_valid_candidate'];xy=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in source['poses']])
    q=np.array([[p['pose']['orientation'][a] for a in ('x','y','z','w')] for p in source['poses']]);yaw=np.unwrap(np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2)))
    station,_,_,_=projection(ref,pose);end,lat,_,_=projection(ref,np.r_[xy[-1],yaw[-1],0.],station,forward_window=100.)
    assert abs(lat)<1e-8 and xy[-1,1]==pytest.approx(1421.8745827963821)
    e=LocalRouteSelector(ref,road,cfg,fixed_cruise_speed=True)
    e.active=dict(xy=xy,yaw=yaw,offset=0.,global_follow=True,raw_global=True,end_station=end,window_limited=True)
    global_path=e.global_window(station,35.);blockers=[o for o in objects if trajectory_collides(global_path['xy'],global_path['yaw'],[o],cfg,pose[3])]
    e.pass_station=max(e.obstacle_end(o,station) for o in blockers);e.mode='FOLLOW_LOCAL'
    held=e.committed(pose,objects,station,35.);assert held is not None and e.validate(held,pose,objects)[0]
    r=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH');output=e.update(r,pose,objects,0.,1)
    assert r['global_path_safety']['blocked'] and output['state']=='FOLLOW_LOCAL'
    assert output['path']['offset']==pytest.approx(3.1)
    assert e.validate(output['path'],pose,objects)==(True,'VALIDATED')


def test_nonzero_offset_label_on_straight_braking_prefix_cannot_suppress_avoidance():
    e,pose,objects=scene()
    # A truncated old lateral proposal can still carry its original target
    # offset while its surviving prefix is practically straight.
    e.active=dict(xy=np.c_[np.arange(9.75,30.01,.25),np.zeros(82)],
        yaw=np.zeros(82),offset=2.6,end_station=30.,global_follow=False,
        window_limited=True,braking_prefix=True)
    report=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    output=e.update(report,pose,objects,1.,1)
    assert output['path'] is not None
    assert not output['path'].get('braking_prefix')
    assert np.max(np.abs(output['path']['xy'][:,1]))>1.
    assert e.validate(output['path'],pose,objects)==(True,'VALIDATED')


def test_replacement_avoidance_is_followed_with_runtime_pursuit_settings():
    from morai_navigation.follower_core import Follower
    from morai_common.collision import collides
    e,pose,objects=scene()
    e.active=dict(xy=np.c_[np.arange(9.75,30.01,.25),np.zeros(82)],
        yaw=np.zeros(82),offset=2.6,end_station=30.,global_follow=False,
        window_limited=True,braking_prefix=True)
    report=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    output=e.update(report,pose,objects,1.,1);path=output['path']
    route=np.c_[path['xy'],np.zeros(len(path['xy'])),np.ones(len(path['xy']))]
    follower=Follower(route,30.,sign=1.,terminal=False,curvature_lookahead=True,
        steering_rate_per_second=2.,lookahead_base_m=2.,lookahead_time_s=.55,
        minimum_lookahead_time_s=1.2,maximum_lookahead_m=12.,
        turn_preview_angle=.35,minimum_lookahead=1.5)
    for tick in range(180):
        _,steer,stop=follower.command(pose,1,.05,1.+tick*.05)
        assert not stop,follower.reason
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        assert not collides(pose[None,:2],pose[None,2],objects,e.cfg)
        if pose[0]>39.:break
    assert abs(pose[1])>2.3
