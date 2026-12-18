"""First-trigger diagnostics must preserve the independent emergency guard.

Only safety() is invoked; drive_enabled is false and no UDP send occurs.
"""
import copy
import math

import pytest
import rclpy
import numpy as np
from geometry_msgs.msg import Point, Vector3
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, TrackedObstacle, TrackedObstacles, VehicleControl
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
from morai_common.safety import VehicleEnvelope,braking_envelope


@pytest.fixture
def bridge():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=false','-p','safety_enabled:=true'])
    node=VehicleCommandBridge()
    node.send=lambda *args,**kwargs:pytest.fail('Diagnostics must not send UDP commands')
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=node.get_clock().now().to_msg()
    state.map_id=1;state.status=CmdAndPoseVel.VALID;state.pose.orientation.w=1.;state.twist.linear.x=30/3.6
    node.on_state(state)
    obstacles=TrackedObstacles();obstacles.header=copy.deepcopy(state.header);obstacles.map_id=1;obstacles.valid=True;obstacles.status='OK'
    obstacle=TrackedObstacle();obstacle.id=3;obstacle.source_id=47;obstacle.pose.position=Point(x=12.,z=1.)
    obstacle.pose.orientation.w=1.;obstacle.size=Vector3(x=4.,y=1.8,z=1.5);obstacle.last_observed_stamp=copy.deepcopy(state.header.stamp)
    obstacle.occupied_footprint=[Point(x=x,y=y) for x,y in [(10.,-.9),(14.,-.9),(14.,.9),(10.,.9)]]
    obstacles.objects=[obstacle];node.on_obstacles(obstacles)
    command=VehicleControl();command.header=copy.deepcopy(state.header);command.map_id=1;command.active=True
    command.stop=False;command.target_speed_mps=30/3.6;command.steering_tire_angle=.2;node.on_command(command)
    try:yield node
    finally:node.destroy_node();rclpy.shutdown()


def test_trigger_records_original_reason_and_is_not_overwritten_by_later_callbacks(bridge):
    result=bridge.safety(bridge.command);event=copy.deepcopy(bridge.safety_latch_event)
    assert result['emergency_latched'] and result['emergency']
    assert result['reason']=='EMERGENCY_LATCH: manual reset required'
    assert event['reason']=='EMERGENCY_BRAKE'
    assert event['trigger']=='INSUFFICIENT_BRAKING_DISTANCE'
    assert event['blocking_obstacle_ids']==[47] and event['object_ids']==[47]
    assert event['measured_curvature']==0.
    assert event['commanded_curvature']==pytest.approx(math.tan(.2)/2.7)
    assert event['braking_result']['sensor_age_s']>=0.
    assert event['state_stamp']>0 and event['obstacle_stamp']>0 and event['command_stamp']>0
    assert event['frame_id']==event['obstacle_frame_id']=='mgeo_local'
    assert event['obstacle_stamp_ns']==bridge.tracked.header.stamp.sec*10**9+bridge.tracked.header.stamp.nanosec
    # Exact first-emergency geometry can be replayed without later live input.
    objects=[]
    for obj in event['objects']:
        replay=dict(obj)
        for key in ('center','size','polygon','velocity'):
            if replay[key] is not None:replay[key]=np.asarray(replay[key])
        objects.append(replay)
    replay=braking_envelope(event['pose']+[event['speed_mps']],objects,VehicleEnvelope(**event['vehicle_envelope']),
        event['requested_speed_mps'],event['measured_curvature'],event['braking_result']['sensor_age_s'],
        event['braking_policy']['safety_reaction_s'],event['braking_policy']['safety_deceleration_mps2'],event['braking_policy']['safety_clearance_m'])
    assert replay==event['braking_result']
    bridge.state.twist.linear.x=0.;bridge.command.steering_tire_angle=-.3
    bridge.tracked.objects[0].occupied_footprint[0].x=999.
    bridge.tracked.objects[0].pose.position.x=99.;bridge.tracked.objects=[]
    clear=bridge.safety(bridge.command)
    assert not clear['emergency'] and clear['emergency_latched']
    assert bridge.safety_latch_event==event
    assert clear['latch_trigger']['speed_mps']==30/3.6
    assert 'objects' not in clear['latch_trigger']  # Full geometry is logged once.
    bridge.tracked.valid=False
    invalid=bridge.safety(bridge.command)
    assert not invalid['input_valid'] and invalid['emergency_latched']
    assert invalid['latch_trigger']==clear['latch_trigger']


def test_trigger_diagnostics_cannot_suppress_emergency_if_evidence_capture_fails(bridge,monkeypatch):
    def fail(*args):raise ValueError('deliberately failed diagnostic')
    monkeypatch.setattr('morai_vehicle_interface.vehicle_command_bridge.safety_latch_evidence',fail)
    result=bridge.safety(bridge.command)
    assert bridge.safety_latched and result['emergency'] and result['speed_cap_mps']==0.
    assert result['latch_trigger']['diagnostic_error']=='deliberately failed diagnostic'


def test_reset_policy_and_inactive_command_policy_are_unchanged(bridge):
    bridge.command.active=False
    result=bridge.safety(bridge.command)
    assert result['emergency'] and not result['emergency_latched']
    assert bridge.safety_latch_event is None
    bridge.command.active=True;bridge.safety(bridge.command)
    assert not bridge.reset_safety(Trigger.Request(),Trigger.Response()).success
    bridge.state.twist.linear.x=0.;bridge.tracked.objects=[];bridge.command.active=False
    bridge.safety(bridge.command)
    assert bridge.reset_safety(Trigger.Request(),Trigger.Response()).success
    assert not bridge.safety_latched
    assert bridge.safety_latch_event is not None  # Last evidence remains inspectable.


def test_commanded_steering_does_not_replace_measured_motion_guard(bridge):
    bridge.command.steering_tire_angle=0.
    straight=bridge.safety(bridge.command)['latch_trigger']['braking_result']
    bridge.safety_latched=False;bridge.command.steering_tire_angle=.5
    turning=bridge.safety(bridge.command)['latch_trigger']['braking_result']
    assert straight['clearance_m']==turning['clearance_m']
    assert straight['emergency']==turning['emergency']
    assert bridge.safety_latch_event['envelope_curvature']==0.


def test_normal_status_exposes_fresh_original_state_time_and_measured_curvature(bridge):
    bridge.command.active=False;bridge.curvature=-.12;bridge.command.steering_tire_angle=-.2
    result=bridge.safety(bridge.command)
    assert result['map_id']==bridge.state.map_id
    assert result['stamp_s']>=result['state_stamp_s']
    assert result['state_stamp_s']==bridge.state.header.stamp.sec+bridge.state.header.stamp.nanosec/1e9
    assert result['measured_curvature']==-.12
    assert result['commanded_curvature']==pytest.approx(math.tan(-.2)/2.7)
    # A current status publication does not disguise an old state sample.
    bridge.state.header.stamp.sec-=2
    invalid=bridge.safety(bridge.command)
    assert not invalid['input_valid']
    assert invalid['stamp_s']-invalid['state_stamp_s']>1.9
    assert invalid['measured_curvature']==-.12
