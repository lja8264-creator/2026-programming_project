"""A newer queued input may rescue one initial stale batch, never bad data."""
import copy
import json
import time

import pytest
from rclpy.time import Time
from geometry_msgs.msg import Point, Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from test_local_path_executor import executor


class Clock:
    def __init__(self):self.ns=1_000_000_000_000
    def now(self):return Time(nanoseconds=self.ns)
    def advance(self,seconds):self.ns+=int(seconds*1e9)


def prepare(node,monkeypatch,stale='objects'):
    clock=Clock();monkeypatch.setattr(node,'get_clock',lambda:clock)
    state=copy.deepcopy(node.state);state.header.stamp=clock.now().to_msg();node.on_state(state)
    objects=copy.deepcopy(node.objects);objects.header.stamp=clock.now().to_msg();node.on_objects(objects)
    source=copy.deepcopy(node.candidate);source.header.stamp=clock.now().to_msg()
    source.obstacle_stamp=objects.header.stamp;node.on_candidate(source)
    if stale in ('state','both'):node.state.header.stamp=Time(nanoseconds=clock.ns-310_000_000).to_msg()
    if stale in ('objects','both'):node.objects.header.stamp=Time(nanoseconds=clock.ns-510_000_000).to_msg()
    if stale=='receive':node.objects_rx=time.monotonic()-1.
    return clock,source


def incoming(node,clock,fault=None):
    state=copy.deepcopy(node.state);state.header.stamp=clock.now().to_msg()
    objects=copy.deepcopy(node.objects);objects.header.stamp=clock.now().to_msg()
    if fault=='collision':
        ob=TrackedObstacle();ob.id=7;ob.pose.position=Point(x=10.,z=1.);ob.pose.orientation.w=1.
        ob.size=Vector3(x=2.,y=1.,z=2.);ob.last_observed_stamp=objects.header.stamp
        ob.occupied_footprint=[Point(x=x,y=y) for x,y in [(9.,-.5),(11.,-.5),(11.,.5),(9.,.5)]]
        objects.objects=[ob]
    if fault=='map':state.map_id+=1;objects.map_id+=1
    if fault=='frame':objects.header.frame_id='other'
    if fault=='invalid':objects.valid=False
    if fault=='same_stamp':objects.header.stamp=copy.deepcopy(node.objects.header.stamp)
    if fault=='future':objects.header.stamp=Time(nanoseconds=clock.ns+1_000_000_000).to_msg()
    received=time.monotonic()-1. if fault=='old_receive' else time.monotonic()
    if fault!='only_objects':node.input_mailbox.put('state',state,received)
    if fault!='only_state':node.input_mailbox.put('objects',objects,received)


def after_first_drain(node,callback,monkeypatch):
    original=node.drain_sensor_inputs;calls=[]
    def drain():
        result=original();calls.append(result)
        if len(calls)==1:callback()
        return result
    monkeypatch.setattr(node,'drain_sensor_inputs',drain)
    return calls


@pytest.mark.parametrize('stale',['state','objects','both','receive'])
def test_newer_queued_input_full_revalidates_without_publishing_a_stop(executor,monkeypatch,stale):
    node=executor;clock,source=prepare(node,monkeypatch,stale);origin=copy.deepcopy(source.header.stamp)
    def newer():
        clock.advance(.01);incoming(node,clock)
    after_first_drain(node,newer,monkeypatch)
    original=node.validator.validate;validated=[]
    def checked(*args):validated.append(args);return original(*args)
    monkeypatch.setattr(node.validator,'validate',checked)
    node.tick();status=json.loads(node.status_pub.msg.data)
    assert node.output.msg.valid and not node.output.msg.blocked and len(validated)==1
    assert status['validation_attempts']==2 and status['input_refresh_retry']['initial_failure_reason']
    assert node.candidate is source and source.header.stamp==origin
    assert node.output.msg.obstacle_stamp==node.objects.header.stamp
    assert node.count_publishers('/vehicle/control_cmd')==0


@pytest.mark.parametrize('fault',['none','only_state','same_stamp','old_receive','future','collision','map','frame','invalid'])
def test_refresh_cannot_turn_missing_or_unsafe_input_into_permission(executor,monkeypatch,fault):
    node=executor;clock,_=prepare(node,monkeypatch)
    after_first_drain(node,lambda:None if fault=='none' else incoming(node,clock,fault),monkeypatch)
    node.tick()
    assert node.output.msg.blocked and not node.output.msg.valid and not node.output.msg.poses
    if fault=='collision':assert 'FULL_BODY_COLLISION' in node.output.msg.status
    if fault=='map':assert node.candidate is None and 'VEHICLE_MAP_CHANGED' in node.output.msg.status


def test_both_stale_requires_both_genuinely_newer_inputs(executor,monkeypatch):
    node=executor;clock,_=prepare(node,monkeypatch,'both')
    after_first_drain(node,lambda:incoming(node,clock,'only_objects'),monkeypatch)
    node.tick();assert node.output.msg.blocked


def test_receiving_same_header_again_does_not_earn_an_initial_retry(executor,monkeypatch):
    node=executor;clock,_=prepare(node,monkeypatch,'receive')
    after_first_drain(node,lambda:incoming(node,clock),monkeypatch)
    node.tick();assert node.output.msg.blocked
    assert json.loads(node.status_pub.msg.data)['validation_attempts']==1


@pytest.mark.parametrize('fault',['frame','invalid','polygon','state_nan','future_stamp','zero_stamp'])
def test_invalid_old_batch_does_not_receive_freshness_only_retry(executor,monkeypatch,fault):
    node=executor;clock,_=prepare(node,monkeypatch)
    if fault=='frame':node.objects.header.frame_id='other'
    if fault=='invalid':node.objects.valid=False
    if fault=='polygon':
        incoming(node,clock,'collision');node.drain_sensor_inputs()
        node.objects.header.stamp=Time(nanoseconds=clock.ns-510_000_000).to_msg()
        node.objects.objects[0].last_observed_stamp=node.objects.header.stamp
        node.objects.objects[0].occupied_footprint[0].x=float('nan')
    if fault=='state_nan':node.state.pose.position.x=float('nan')
    if fault=='future_stamp':node.objects.header.stamp=Time(nanoseconds=clock.ns+1_000_000_000).to_msg()
    if fault=='zero_stamp':node.objects.header.stamp=Time(nanoseconds=0).to_msg()
    drains=after_first_drain(node,lambda:incoming(node,clock),monkeypatch)
    node.tick();assert node.output.msg.blocked and len(drains)==1
    assert json.loads(node.status_pub.msg.data)['validation_attempts']==1


def test_initial_retry_and_final_age_crossing_share_one_two_attempt_budget(executor,monkeypatch):
    node=executor;clock,_=prepare(node,monkeypatch)
    after_first_drain(node,lambda:incoming(node,clock),monkeypatch)
    original=node.validator.validate;calls=[]
    def checked(*args):
        result=original(*args);calls.append(result);clock.advance(.51);incoming(node,clock);return result
    monkeypatch.setattr(node.validator,'validate',checked)
    node.tick();status=json.loads(node.status_pub.msg.data)
    assert len(calls)==1 and status['validation_attempts']==2 and node.output.msg.blocked
    assert 'INPUT_AGED_DURING_EXECUTION_RECHECK' in node.output.msg.status


@pytest.mark.parametrize('change',['route','finish'])
def test_route_or_hard_stop_change_during_refresh_cannot_publish_old_path(executor,monkeypatch,change):
    node=executor;clock,_=prepare(node,monkeypatch)
    after_first_drain(node,lambda:incoming(node,clock),monkeypatch)
    original=node.refresh_aged_inputs
    def refresh(*args):
        if change=='route':
            route=copy.deepcopy(node.route);route.header.stamp.nanosec+=1;node.on_route(route)
        else:node.clear_candidate('FINISHED')
        return original(*args)
    monkeypatch.setattr(node,'refresh_aged_inputs',refresh)
    node.tick();assert node.output.msg.blocked and not node.output.msg.poses
    if change=='finish':assert node.output.msg.status=='FINISHED' and node.output.msg.terminal
