"""Slow preview caps must not authorize an old scene or reset path selection."""
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Point,PoseStamped,Vector3
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,TrackedObstacle,TrackedObstacles

import morai_navigation.lattice_route_planner as planner_module
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from morai_navigation.guard_speed_preview import guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings
from morai_common.safety import VehicleEnvelope


class Capture:
    def publish(self,message):self.message=message


@pytest.fixture
def node():
    rclpy.init(args=['--ros-args','-p','fixed_cruise_speed:=true','-p','guard_preview_enabled:=true'])
    n=LatticeRoutePlanner();n.output=Capture();n.control_occupancy=Capture()
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
    state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;state.twist.linear.x=3.;n.on_state(state)
    objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True;n.on_obstacles(objects)
    n.map_rows=[dict(idx='a',points=[[float(x),0.,0.] for x in range(-20,201)],width_start=7.,width_end=7.)]
    route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=1;route.link_ids=['a']
    for x in np.arange(0.,150.,.25):
        point=PoseStamped();point.pose.position.x=float(x);point.pose.orientation.w=1.;route.poses.append(point)
    n.on_route(route)
    yield n,state,objects,route
    n.destroy_node();rclpy.shutdown()


def add_wall(objects):
    item=TrackedObstacle();item.id=9;item.pose.position=Point(x=8.,z=1.);item.pose.orientation.w=1.
    item.size=Vector3(x=2.,y=4.,z=2.);item.last_observed_stamp=objects.header.stamp
    item.occupied_footprint=[Point(x=x,y=y) for x,y in [(7.,-2.),(9.,-2.),(9.,2.),(7.,2.)]]
    objects.objects=[item]


def test_slow_alternative_preparation_drains_new_inputs_before_authorizing(node,monkeypatch):
    n,state,objects,route=node
    n.candidate_handoff_enabled=True;n.guard_preview_enabled=False
    n.cfg.polyline_local_paths=True;n.cfg.distance_candidate_selection_enabled=True
    n.on_route(copy.deepcopy(route))
    state.header.stamp=n.get_clock().now().to_msg();objects.header=copy.deepcopy(state.header)
    item=TrackedObstacle();item.id=11;item.pose.position=Point(x=8.5,z=1.);item.pose.orientation.w=1.
    item.size=Vector3(x=2.,y=.15,z=1.5);item.last_observed_stamp=objects.header.stamp
    item.occupied_footprint=[Point(x=x,y=y)for x,y in [(7.5,-.075),(9.5,-.075),(9.5,.075),(7.5,.075)]]
    objects.objects=[item];n.on_state(state);n.on_obstacles(objects)
    original=n.checked_alternatives;newest={};bundles=[]
    class BundleOutput:
        def publish(self,msg):bundles.append(msg)
    n.candidates_pub=BundleOutput()
    def delayed(*args):
        proposals=original(*args);assert proposals
        time.sleep(.35)
        fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg()
        current=copy.deepcopy(objects);current.header=copy.deepcopy(fresh.header)
        for obj in current.objects:obj.last_observed_stamp=current.header.stamp
        n.input_mailbox.put('state',fresh);n.input_mailbox.put('objects',current)
        newest['stamp']=current.header.stamp
        return proposals
    monkeypatch.setattr(n,'checked_alternatives',delayed);n.tick()
    assert n.output.message.valid and not n.output.message.blocked,n.output.message.status
    assert n.output.message.obstacle_stamp==newest['stamp']
    assert bundles and len(bundles[-1].plans)>=2
    assert all(plan.obstacle_stamp==objects.header.stamp for plan in bundles[-1].plans[1:])


@pytest.mark.parametrize('arrival',['clear','obstacle','entry','invalid','missing','new_route','map'])
def test_slow_preview_rechecks_latest_inputs_without_reselecting(monkeypatch,node,arrival):
    n,state,objects,route=node;old_stamp=copy.deepcopy(objects.header.stamp)
    calls=dict(selection=0,preview=0);original=n.selector.update;fresh_messages={}
    def selection(*args):calls['selection']+=1;return original(*args)
    n.selector.update=selection
    def slow_preview(*args,**kwargs):
        calls['preview']+=1;time.sleep(.35)
        if arrival!='missing':
            fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg();fresh.pose.position.x=1.2
            current=copy.deepcopy(objects);current.header.stamp=copy.deepcopy(fresh.header.stamp)
            if arrival=='obstacle':add_wall(current)
            if arrival=='entry':
                fresh.pose.orientation.z=math.sin(.3/2);fresh.pose.orientation.w=math.cos(.3/2)
            if arrival=='invalid':current.valid=False;current.status='recorded invalid scan'
            if arrival=='map':fresh.map_id=2
            n.input_mailbox.put('state',fresh);n.input_mailbox.put('objects',current)
            fresh_messages.update(state=fresh,objects=current)
            if arrival=='new_route':n.input_mailbox.put('route',copy.deepcopy(route))
        return dict(speed_limit_mps=5.,reason='GUARD_PREVIEW_LIMIT',samples=[],processing_ms=350.)
    monkeypatch.setattr(planner_module,'guard_speed_preview',slow_preview)
    n.tick()
    assert calls==dict(selection=1,preview=1)
    if arrival=='clear':
        assert n.output.message.valid and not n.output.message.blocked
        assert n.output.message.target_speed_mps==5.
        assert n.output.message.poses[0].pose.position.x>=1.
        assert n.output.message.obstacle_stamp==fresh_messages['objects'].header.stamp
        assert n.control_occupancy.message.header.stamp==fresh_messages['objects'].header.stamp
        report=n.last_report['guard_speed_preview']
        assert report['input_obstacle_stamp_s']==old_stamp.sec+old_stamp.nanosec/1e9
        assert report['input_obstacle_stamp_s']<report['revalidated_obstacle_stamp_s']
        assert report['input_state_stamp_s']<report['revalidated_state_stamp_s']
        assert n.last_report['guard_preview_revalidated_latest_inputs']
    else:
        assert n.output.message.blocked and not n.output.message.valid and not n.output.message.poses
        reason=n.last_report['execution_reason']
        expected={'obstacle':'POST_PREVIEW_RECHECK: FULL_BODY_COLLISION','invalid':'Canonical obstacle input invalid',
            'entry':'POST_PREVIEW_RECHECK: ENTRY_MISMATCH','missing':'Vehicle state stale',
            'new_route':'ROUTE_CHANGED_DURING_CALCULATION','map':'ROUTE_CHANGED_DURING_CALCULATION'}[arrival]
        assert expected in reason
        if arrival in ('obstacle','entry'):
            assert n.output.message.obstacle_stamp==fresh_messages['objects'].header.stamp
            assert n.output.message.obstacle_stamp!=old_stamp


def test_fresh_pose_cannot_hide_obstacles_that_expired_during_preview(monkeypatch,node):
    n,state,objects,route=node
    def slow(*args,**kwargs):
        time.sleep(.55)
        fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg();n.input_mailbox.put('state',fresh)
        return dict(speed_limit_mps=5.,samples=[])
    monkeypatch.setattr(planner_module,'guard_speed_preview',slow)
    n.tick()
    assert not n.output.message.valid and 'stale' in n.last_report['execution_reason'].lower()


@pytest.mark.parametrize('current_input',['clear','wall','invalid'])
def test_aged_classification_uses_received_fresh_scene_before_selection_without_recoloring_stage1(monkeypatch,node,current_input):
    import morai_navigation.lattice_inspector as inspection
    n,state,objects,route=node;original=inspection.inspect_candidates;fresh_messages={}
    def slow_classification(*args,**kwargs):
        result=original(*args,**kwargs);time.sleep(.55)
        fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg();fresh.pose.position.x=1.2
        current=copy.deepcopy(objects);current.header.stamp=copy.deepcopy(fresh.header.stamp)
        if current_input=='wall':add_wall(current)
        if current_input=='invalid':current.valid=False;current.status='new invalid occupancy'
        n.input_mailbox.put('state',fresh);n.input_mailbox.put('objects',current)
        fresh_messages.update(state=fresh,objects=current,advisory=[p['state'] for p in result['paths']])
        return result
    monkeypatch.setattr(inspection,'inspect_candidates',slow_classification)
    n.tick()
    assert n.last_report['planning_snapshot_aged']
    assert [p['state'] for p in n.last_report['advisory_candidates']]==fresh_messages['advisory']
    if current_input=='clear':
        assert n.output.message.valid and not n.output.message.blocked
        assert n.output.message.obstacle_stamp==fresh_messages['objects'].header.stamp
        safety=n.last_report['global_path_safety']
        assert safety['input_obstacle_stamp_s']>n.last_report['classification_inputs']['effective_obstacle_stamp_s']
    else:
        assert n.output.message.blocked and n.output.message.target_speed_mps==0.


def test_revalidation_recomputes_the_same_known_prefix_cap_at_the_new_pose(monkeypatch,node):
    n,state,objects,route=node;original=n.selector.update
    def finite(*args):
        execution=original(*args);path=execution['path']
        execution['path']=dict(path,xy=path['xy'][:41],yaw=path['yaw'][:41],end_station=10.,window_limited=True)
        return execution
    n.selector.update=finite
    def slow(*args,**kwargs):
        time.sleep(.35)
        fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg();fresh.pose.position.x=1.2
        current=copy.deepcopy(objects);current.header.stamp=copy.deepcopy(fresh.header.stamp)
        n.input_mailbox.put('state',fresh);n.input_mailbox.put('objects',current)
        return dict(speed_limit_mps=5.,samples=[])
    monkeypatch.setattr(planner_module,'guard_speed_preview',slow)
    n.tick()
    assert n.output.message.valid
    expected=math.sqrt(4*(10.-1.2-n.cfg.front-3.*n.selector.prefix_reaction))
    assert n.output.message.target_speed_mps==pytest.approx(expected)


@pytest.mark.parametrize('mode,only,expected_calls,expected_speed',[
    ('FOLLOW_GLOBAL',True,0,30./3.6),('FOLLOW_GLOBAL',False,1,4.),
    ('FOLLOW_LOCAL',True,1,4.),('RETURN_GLOBAL',True,1,4.)])
def test_maneuvers_only_gate_preserves_global_thirty_and_previews_active_maneuvers(monkeypatch,node,mode,only,expected_calls,expected_speed):
    n,state,objects,route=node;n.guard_preview_maneuvers_only=only
    if mode!='FOLLOW_GLOBAL':
        lateral=1.3 if mode=='FOLLOW_LOCAL' else 0.
        n.state.pose.position.y=lateral
        xy=np.c_[np.arange(0.,35.25,.25),np.full(141,lateral)]
        n.selector.active=dict(xy=xy,yaw=np.zeros(len(xy)),offset=lateral,end_station=35.,global_follow=mode=='RETURN_GLOBAL')
        n.selector.mode='FOLLOW_LOCAL';n.selector.pass_station=100. if mode=='FOLLOW_LOCAL' else 0.
    calls=[]
    def cap(*args,**kwargs):calls.append(1);return dict(speed_limit_mps=4.,samples=[])
    monkeypatch.setattr(planner_module,'guard_speed_preview',cap)
    n.tick()
    assert n.output.message.valid and n.last_report['execution_state']==mode
    assert len(calls)==expected_calls and n.output.message.target_speed_mps==pytest.approx(expected_speed)


def test_exact_recorded_latch_preview_caps_speed_without_a_zero_deadlock():
    root=Path(__file__).resolve().parents[1];event_path=root/'verification/steering30_latch_exact.json'
    history=root/'verification/steering30_resume_paths.jsonl'
    if not event_path.exists() or not history.exists():pytest.skip('Exact runtime replay fixtures unavailable')
    event=json.loads(event_path.read_text());plan=None
    for line in history.open():
        row=json.loads(line)
        if row['kind']=='plan' and row.get('valid') and row.get('poses') and row['wall']<=event['captured_at']:plan=row
    assert plan is not None
    poses=np.array(plan['poses']);objects=event['objects']
    for obj in objects:
        for key in ('center','size','polygon','velocity'):
            if obj.get(key) is not None:obj[key]=np.asarray(obj[key],float)
    result=guard_speed_preview(poses[:,:2],poses[:,2],np.array(event['pose']+[event['speed_mps']]),objects,
        VehicleEnvelope(**event['vehicle_envelope']),event['requested_speed_mps'],event['braking_result']['sensor_age_s'],
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True,acceleration_mps2=2.,steering_rate_per_second=2.),
        measured_curvature=event['measured_curvature'],commanded_curvature=event['commanded_curvature'])
    assert 0.<result['speed_limit_mps']<event['speed_mps']
    assert result['speed_limit_mps']==pytest.approx(4.3548552472713205)
    assert all(sample['entry_limit_mps']>0. for sample in result['samples'])
