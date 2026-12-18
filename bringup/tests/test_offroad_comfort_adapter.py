"""Comfort exclusions cannot change execution validation or hard occupancy."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import importlib.util

import numpy as np
import pytest
from geometry_msgs.msg import Point,Vector3
from rclpy.time import Time
from vehicle_state_interface_msgs.msg import TrackedObstacle
from morai_common.occupancy import decode_occupancy
from morai_common.safety import VehicleEnvelope,braking_envelope
from morai_navigation.offroad_comfort_filter import OffroadComfortFilter
from morai_navigation.execution_obstacle_bridge import ExecutionObstacleBridge
from morai_navigation.planning_occupancy import occupancy_message
import morai_navigation.local_path_executor as module
from test_local_path_executor import executor
from test_executor_nominal_governor import feedback


ROOT=Path(__file__).resolve().parents[1]


class FilterSpy:
    def __init__(self):self.calls=[]
    def filter(self,objects,xy,yaw,pose,envelope):
        self.calls.append(objects)
        return [o for o in objects if o['id']!=8],dict(excluded_ids=[8])


def roadside_objects(n):
    for ident,x in ((8,10.),(9,20.)):
        item=TrackedObstacle();item.id=ident;item.source_id=ident
        item.pose.position=Point(x=x,y=6.,z=1.);item.pose.orientation.w=1.
        item.size=Vector3(x=2.,y=.5,z=2.);item.last_observed_stamp=copy.deepcopy(n.objects.header.stamp)
        item.occupied_footprint=[Point(x=a,y=b)for a,b in
            ((x-1,5.75),(x+1,5.75),(x+1,6.25),(x-1,6.25))]
        n.objects.objects.append(item)


def test_only_nominal_model_sees_filtered_list_original_body_check_and_source_remain_complete(executor,monkeypatch):
    n=executor;feedback(n);roadside_objects(n);original=copy.deepcopy(n.objects)
    n.offroad_comfort_enabled=True;n.offroad_comfort_filter=FilterSpy()
    validator=n.validator.validate;validated=[];nominal=[]
    def check(path,pose,objects):
        validated.append([o['id']for o in objects]);return validator(path,pose,objects)
    def governor(pose,objects,*args,**kwargs):
        nominal.append([o['id']for o in objects]);return dict(target_speed_mps=2.)
    monkeypatch.setattr(n.validator,'validate',check)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor)
    n.tick()
    assert n.output.msg.valid and n.output.msg.target_speed_mps==2.
    assert validated==[[8,9]] and nominal==[[9]] and n.objects==original
    audit=json.loads(n.status_pub.msg.data)['offroad_comfort_filter']
    assert audit['excluded_ids']==[8] and audit['hard_guardian']=='UNCHANGED_ALL_OBJECTS'
    assert audit['hard_guard_preview']=='UNCHANGED_ALL_OBJECTS'
    assert audit['obstacle_stamp_s']==n.objects.header.stamp.sec+n.objects.header.stamp.nanosec/1e9
    assert n.count_publishers('/vehicle/control_cmd')==0


def test_full_body_collision_is_checked_before_any_comfort_filter(executor,monkeypatch):
    from test_validated_geometry_hold import obstruction
    n=executor;feedback(n);obstruction(n)
    n.offroad_comfort_enabled=True;n.offroad_comfort_filter=FilterSpy()
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:pytest.fail('Collision was bypassed'))
    n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION' in n.output.msg.status
    assert not n.offroad_comfort_filter.calls


@pytest.mark.parametrize('fault',['obstacle_age','state_age','map','frame','invalid','route'])
def test_enabled_filter_cannot_rescue_invalid_or_unmatched_inputs(executor,monkeypatch,fault):
    n=executor;feedback(n);roadside_objects(n)
    n.offroad_comfort_enabled=True;n.offroad_comfort_filter=FilterSpy()
    if fault=='obstacle_age':n.objects.header.stamp.sec-=2
    if fault=='state_age':n.state.header.stamp.sec-=2
    if fault=='map':n.objects.map_id+=1
    if fault=='frame':n.objects.header.frame_id='other'
    if fault=='invalid':n.objects.valid=False
    if fault=='route':n.candidate.route_header.stamp.nanosec+=1
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:pytest.fail('Input validity was bypassed'))
    n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid and not n.offroad_comfort_filter.calls


def test_disabled_filter_preserves_the_complete_nominal_input(executor,monkeypatch):
    n=executor;feedback(n);roadside_objects(n);n.offroad_comfort_enabled=False
    n.offroad_comfort_filter=FilterSpy();seen=[]
    def governor(pose,objects,*args,**kwargs):
        seen.extend(o['id']for o in objects);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
    assert n.output.msg.valid and seen==[8,9] and not n.offroad_comfort_filter.calls


@pytest.mark.parametrize('kind',['coasting','unverified_motion','association_uncertainty_m'])
def test_source_safety_metadata_reaches_only_the_comfort_copy(executor,monkeypatch,kind):
    n=executor;feedback(n);roadside_objects(n);item=n.objects.objects[0]
    if kind=='coasting':item.coasting=True;expected=True
    elif kind=='unverified_motion':
        item.motion_verified=False;item.velocity.x=.8;expected=True
    else:item.uncertainty_m=.4;expected=.4
    original=copy.deepcopy(n.objects);n.offroad_comfort_enabled=True;n.offroad_comfort_filter=FilterSpy()
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:dict(target_speed_mps=2.))
    n.tick()
    assert n.output.msg.valid and n.objects==original
    observed=n.offroad_comfort_filter.calls[0][0]
    assert observed[kind]==expected
    if kind=='unverified_motion':
        # The shared decoder zeroes unverified velocity. The source tag must
        # still prevent a nonzero raw motion estimate from becoming static.
        np.testing.assert_array_equal(observed['velocity'],[0.,0.])


def mapped_barrier():
    return dict(idx='mapped_barrier',name='concrete_barrier',width=2.,
        points=[[-10.,6.,0.],[40.,6.,0.]])


def decoded(n):
    return decode_occupancy(n.objects,n.get_clock().now().nanoseconds/1e9,n.frame,n.state.map_id)[0]


@pytest.mark.parametrize('kind',['coasting','unverified_motion','association_uncertainty_m'])
def test_real_filter_retains_incomplete_or_uncertain_source_even_when_map_would_match(executor,monkeypatch,kind):
    n=executor;feedback(n);roadside_objects(n);n.offroad_comfort_enabled=True
    n.offroad_comfort_filter=OffroadComfortFilter(n.rows,[mapped_barrier()],.25)
    clean,audit=n.offroad_comfort_filter.filter(decoded(n),*n.geometry,[0.,0.,0.,3.8],n.nominal_envelope)
    assert clean==[] and audit['excluded_count']==2  # Establish a genuinely eligible baseline.
    item=n.objects.objects[0]
    if kind=='coasting':item.coasting=True
    elif kind=='unverified_motion':item.velocity.x=.8;item.motion_verified=False
    else:item.uncertainty_m=1.1
    original=copy.deepcopy(n.objects);seen=[]
    def governor(pose,objects,*args,**kwargs):
        seen.extend(o['id']for o in objects);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
    assert n.output.msg.valid and seen==[8] and n.objects==original
    audit=json.loads(n.status_pub.msg.data)['offroad_comfort_filter']
    assert audit['excluded_count']==1
    assert next(o for o in audit['objects']if o['id']==8)['excluded'] is False


def test_uncertain_junction_pavement_prevents_adapter_exclusion_despite_capsule_gap(executor,monkeypatch):
    n=executor;feedback(n);roadside_objects(n);n.offroad_comfort_enabled=True
    ordinary=OffroadComfortFilter(n.rows,[mapped_barrier()],.25)
    clean,_=ordinary.filter(decoded(n),*n.geometry,[0.,0.,0.,3.8],n.nominal_envelope)
    assert clean==[]
    # Both observations are >2m from every centreline, but inside the
    # junction component's pavement-uncertainty bounds. The route itself is
    # the unchanged valid straight road, so this tests the comfort adapter.
    junction=dict(idx='junction',link_type='1',from_node_idx='j0',to_node_idx='j1',
        points=[[0.,0.,0.],[0.,10.,0.],[20.,10.,0.]],width_start=3.5,width_end=3.5)
    n.offroad_comfort_filter=OffroadComfortFilter(n.rows+[junction],[mapped_barrier()],.25)
    seen=[]
    def governor(pose,objects,*args,**kwargs):
        seen.extend(o['id']for o in objects);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
    assert n.output.msg.valid and seen==[8,9]
    audit=json.loads(n.status_pub.msg.data)['offroad_comfort_filter']
    assert audit['excluded_count']==0
    assert all(o['reason']=='JUNCTION_DOMAIN_UNCERTAIN'for o in audit['objects'])


@pytest.mark.parametrize('kind',['coasting','unverified_motion','association_uncertainty_m'])
def test_tracked_fallback_roundtrip_preserves_comfort_evidence_and_hard_geometry(executor,monkeypatch,kind):
    """Exercise the actual upstream publisher; executor-only tags are insufficient."""
    n=executor;feedback(n);roadside_objects(n);n.offroad_comfort_enabled=True
    n.offroad_comfort_filter=OffroadComfortFilter(n.rows,[mapped_barrier()],.25)
    clean,_=n.offroad_comfort_filter.filter(decoded(n),*n.geometry,[0.,0.,0.,3.8],n.nominal_envelope)
    assert clean==[]
    item=n.objects.objects[0]
    if kind=='coasting':item.coasting=True
    elif kind=='unverified_motion':item.motion_verified=False;item.velocity.x=.8
    else:item.uncertainty_m=1.1
    source=copy.deepcopy(n.objects);original=copy.deepcopy(source)
    before=decoded(n)
    def hard(objects):
        return braking_envelope([0.,0.,0.,3.8],objects,n.nominal_envelope,3.,.1,.5,.35,2.,1.5)
    hard_before=hard(before)
    output=[];upstream=ExecutionObstacleBridge()
    upstream.pub=SimpleNamespace(publish=output.append)
    try:
        upstream.on_state(n.state);upstream.on_obstacles(source);upstream.tick()
        assert len(output)==1 and output[0].valid and upstream.cached_source=='TRACKED_OCCUPANCY'
        encoded=next(o for o in output[0].objects if o.source_id==8)
        if kind=='coasting':assert encoded.coasting
        elif kind=='unverified_motion':assert not encoded.motion_verified and encoded.velocity.x==.8
        else:assert encoded.uncertainty_m==1.1
        assert source==original and output[0].header.stamp==source.header.stamp
        n.on_objects(output[0]);assert hard(decoded(n))==hard_before
        seen=[]
        def governor(pose,objects,*args,**kwargs):
            seen.extend(o['source_id']for o in objects);return dict(target_speed_mps=2.)
        monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
        assert n.output.msg.valid and seen==[8]
        assert n.count_publishers('/vehicle/control_cmd')==0
    finally:upstream.destroy_node()


@pytest.mark.parametrize('map_available',[True,False])
def test_false_preflight_skips_full_filter_but_retains_every_object_with_explicit_audit(executor,monkeypatch,map_available):
    n=executor;feedback(n);roadside_objects(n);original=copy.deepcopy(n.objects)
    n.offroad_comfort_enabled=True
    n.offroad_comfort_filter=OffroadComfortFilter(n.rows if map_available else [],[],.25)
    objects=decoded(n)
    assert n.offroad_comfort_filter.possible_static_match(objects) is False
    retained,audit=n.offroad_comfort_filter.filter(objects,*n.geometry,[0.,0.,0.,3.8],n.nominal_envelope)
    assert len(retained)==len(objects) and audit['excluded_count']==0
    monkeypatch.setattr(n.offroad_comfort_filter,'filter',lambda *a,**k:pytest.fail('Unnecessary full geometry filter'))
    seen=[]
    def governor(pose,items,*args,**kwargs):
        seen.extend(o['id']for o in items);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
    assert n.output.msg.valid and seen==[8,9] and n.objects==original
    audit=json.loads(n.status_pub.msg.data)['offroad_comfort_filter']
    assert audit['fast_no_match'] and audit['excluded_count']==0 and audit['available'] is map_available
    assert audit['reason']==('NO_POSSIBLE_STATIC_MAP_MATCH'if map_available else'ROAD_MAP_UNAVAILABLE')
    assert audit['processing_ms']>=0.


def test_positive_preflight_still_requires_the_complete_filter(executor,monkeypatch):
    n=executor;feedback(n);roadside_objects(n);n.offroad_comfort_enabled=True
    n.offroad_comfort_filter=OffroadComfortFilter(n.rows,[mapped_barrier()],.25)
    assert n.offroad_comfort_filter.possible_static_match(decoded(n)) is True
    original=n.offroad_comfort_filter.filter;calls=[]
    def full(*args):calls.append(True);return original(*args)
    monkeypatch.setattr(n.offroad_comfort_filter,'filter',full)
    seen=[]
    def governor(pose,items,*args,**kwargs):
        seen.extend(o['id']for o in items);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor);n.tick()
    assert n.output.msg.valid and calls==[True] and seen==[]
    audit=json.loads(n.status_pub.msg.data)['offroad_comfort_filter']
    assert audit['excluded_count']==2 and not audit.get('fast_no_match')


def test_actual_eighteen_object_scene_uses_fast_retain_without_full_filter(executor,monkeypatch):
    files=[ROOT/'verification/road_wall_readonly_audit_20261101.json',
        ROOT/'verification/corner_acceleration_response2_20261101_inputs.jsonl',
        ROOT/'verification/corner_acceleration_response2_20261101.jsonl']
    loader=ROOT/'tools/replay_offroad_comfort_filter.py'
    if not loader.exists()or not all(p.exists()for p in files):
        pytest.skip('Recorded verification inputs are not distributed with source-only checkout')
    spec=importlib.util.spec_from_file_location('offroad_adapter_scene',loader)
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    evidence,_,checked,objects,pose,xy,yaw,_=replay.load_scene(*files)
    assert len(objects)==18
    n=executor;monkeypatch.setattr(n,'get_clock',lambda:SimpleNamespace(now=lambda:Time(seconds=checked)))
    n.offroad_comfort_enabled=True
    n.on_objects(occupancy_message(objects,Time(seconds=evidence['provenance']['obstacle_stamp']).to_msg(),n.frame,1,checked))
    maps=ROOT/'src/morai_navigation/maps/katri'
    n.offroad_comfort_filter=OffroadComfortFilter(json.loads((maps/'link_set.json').read_text()),
        json.loads((maps/'object_set.json').read_text()),.25)
    current=decoded(n);assert n.offroad_comfort_filter.possible_static_match(current) is False
    retained,audit=n.offroad_comfort_filter.filter(current,xy,yaw,pose,n.nominal_envelope)
    assert len(retained)==18 and audit['excluded_count']==0
    monkeypatch.setattr(n.offroad_comfort_filter,'filter',lambda *a,**k:pytest.fail('Actual no-match scene repeated full geometry'))
    seen=[]
    def governor(pose,items,*args,**kwargs):
        seen.extend(o['source_id']for o in items);return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',governor)
    # Use the same ROS-clock float conversion as the adapter's freshness gate;
    # converting the recorded decimal to nanoseconds may round by one ULP.
    # Inject current feedback after expensive recorded-scene/map preparation.
    feedback(n,speed=float(pose[3]))
    now=n.get_clock().now().nanoseconds/1e9
    n.guard_feedback.update(stamp_s=now,state_stamp_s=now)
    result=n.nominal_speed_limit(pose,current,3.6,now,path=dict(xy=xy,yaw=yaw))
    assert result is not None,(n.nominal_guard_reason,n.nominal_guard_feedback_audit)
    assert result['target_speed_mps']==2. and seen==[o['source_id']for o in current]
    assert n.offroad_comfort_audit['fast_no_match'] and n.offroad_comfort_audit['input_count']==18


def test_actual_recorded_corner_wall_and_hard_emergency_are_unchanged():
    data=json.loads((ROOT/'tests/fixtures/latch_corner_20261101.json').read_text())
    objects=[]
    for source in data['objects']:
        obj=copy.deepcopy(source)
        for key in ('center','size','polygon','velocity'):
            if obj.get(key)is not None:obj[key]=np.asarray(obj[key],float)
        objects.append(obj)
    before=copy.deepcopy(objects);pose=np.asarray(data['pose']+[data['speed_mps']])
    envelope=VehicleEnvelope(**data['vehicle_envelope']);policy=data['braking_policy']
    def hard():
        return braking_envelope(pose,objects,envelope,data['requested_speed_mps'],
            data['measured_curvature'],data['braking_result']['sensor_age_s'],
            policy['safety_reaction_s'],policy['safety_deceleration_mps2'],policy['safety_clearance_m'])
    assert hard()==data['braking_result'] and hard()['emergency']
    maps=ROOT/'src/morai_navigation/maps/katri'
    filter_=OffroadComfortFilter(json.loads((maps/'link_set.json').read_text()),
        json.loads((maps/'object_set.json').read_text()),.25)
    distance=np.arange(0.,20.25,.25)
    xy=pose[:2]+distance[:,None]*[math.cos(pose[2]),math.sin(pose[2])]
    comfort,audit=filter_.filter(objects,xy,np.full(len(xy),pose[2]),pose,envelope)
    # This actual wall must not be relabeled as a safely excluded structure.
    assert [o['id']for o in comfort]==[o['id']for o in objects]
    assert hard()==data['braking_result']
    for old,new in zip(before,objects):
        for key in ('center','size','polygon','velocity'):np.testing.assert_array_equal(old[key],new[key])
