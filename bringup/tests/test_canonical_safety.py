"""Canonical perception geometry and independent control supervision regressions.

ROS tests run on the test domain; UDP commands go to a private loopback sink.
"""
import copy
import math
import socket
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import (
    CmdAndPoseVel, TrackedObstacle, TrackedObstacles, VehicleControl,
)

from morai_common.collision import collides, trajectory_collides
from morai_common.occupancy import decode_occupancy
from morai_common.safety import VehicleEnvelope, braking_envelope
from morai_lidar_perception.canonical_occupancy import occupied_geometry
from morai_lidar_perception.map_obstacle_view import MapObstacleView
from morai_lidar_perception.obstacle_tracking import ObstacleTracker
from morai_navigation.lattice_core import LatticeConfig, driving_plan
from morai_navigation.lattice_road import LatticeRoad
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge, control_packet
from test_lattice_planner import reference, rows, obstacle


def measurement(x=25., y=0., partial=False):
    size=np.array([1.54,1.2,.4] if partial else [4.,1.8,1.5])
    center=np.array([x,y,.71 if partial else .95])
    points=np.array([[a,b,c] for a in (-size[0]/2,size[0]/2)
                     for b in (-size[1]/2,size[1]/2) for c in (-size[2]/2,size[2]/2)])+center
    return dict(id=0,source_id=0,center=center,size=size,yaw=0.,
                support_points=points,observed_box=(center.copy(),size.copy(),0.),
                structure=False,surface_only=False,partial_observation=partial)


def canonical(tracks, when=100.):
    view=MapObstacleView.__new__(MapObstacleView)
    view.frame='mgeo_local';view.map_id=1
    output=[];view.canonical_pub=SimpleNamespace(publish=output.append)
    view.publish_canonical(tracks, Time(sec=int(when),nanosec=round((when-int(when))*1e9)))
    return output[-1]


def obstacle_message(stamp, x=25., y=0.):
    message=TrackedObstacles();message.header.frame_id='mgeo_local';message.header.stamp=stamp
    message.map_id=1;message.valid=True;message.status='OK'
    item=TrackedObstacle();item.id=1;item.pose.orientation.w=1.
    item.pose.position=Point(x=x,y=y,z=1.);item.size=Vector3(x=4.,y=1.8,z=1.5)
    item.last_observed_stamp=stamp
    item.occupied_footprint=[Point(x=a,y=b,z=.25) for a,b in [(x-2,y-.9),(x+2,y-.9),(x+2,y+.9),(x-2,y+.9)]]
    message.objects=[item];return message


def test_first_scan_is_used_for_control_before_display_confirmation():
    tracker=ObstacleTracker(min_hits=2)
    assert tracker.update([measurement()],100.)==[]
    message=canonical([tracker.display_item(t,100.) for t in tracker.tracks.values()])
    assert message.valid and len(message.objects)==1
    assert message.objects[0].id==1 and message.objects[0].observed_points


def test_partial_front_observation_never_authorizes_a_lane_change_through_it():
    # Incident-sized observation: only 1.54 x 1.20 x .40 m was returned.
    tracker=ObstacleTracker();tracker.update([measurement(4.59,.39,True)],100.)
    track=tracker.display_item(tracker.tracks[1],100.)
    _,size,_,poly,uncertainty,_,_,partial=occupied_geometry(track)
    assert partial and uncertainty>=.5 and np.allclose(size,[1.54,1.2,.4])
    assert np.ptp(poly[:,0])>size[0]
    obs,_=decode_occupancy(canonical([track]),100.,'mgeo_local',1)
    result=driving_plan(reference(),[0.,0.,0.,0.],obs,LatticeRoad(rows(),['a']))
    assert result['blocked'] and all(p['obstacle_blocked'] for p in result['paths'])
    guard=braking_envelope([0.,0.,0.,0.],obs,VehicleEnvelope(),30/3.6)
    assert guard['emergency'] and guard['speed_cap_mps']==0.


@pytest.mark.parametrize('distance',[24.,28.])
def test_tracked_front_occupancy_marks_center_red_and_finds_free_neighbor(distance):
    tracker=ObstacleTracker(max_age=.8)
    for i in range(35):tracker.update([measurement(distance)],100.+i*.1)
    when=103.4;track=tracker.display_item(tracker.tracks[1],when)
    message=canonical([track],when)
    obs,_=decode_occupancy(message,when,'mgeo_local',1)
    result=driving_plan(reference(),[5.,0.,0.,0.],obs,LatticeRoad(rows(),['a']))
    assert not result['blocked'],[(p['offset'],p['reason']) for p in result['paths']]
    assert result['selected']['offset']>3.
    assert any(p['offset']==0. and p['obstacle_blocked'] for p in result['paths'])
    assert not trajectory_collides(result['selected']['xy'],result['selected']['yaw'],obs,LatticeConfig(),0.)


def test_display_suppression_cannot_hide_real_objects_from_control():
    tracker=ObstacleTracker();m=measurement();m['display_suppressed']=True
    tracker.update([m],100.)
    assert len(canonical(list(tracker.tracks.values())).objects)==1
    tracker.tracks[1]['ground_only']=True
    assert not canonical(list(tracker.tracks.values())).objects


@pytest.mark.parametrize('fault',['invalid','frame','map','stale','duplicate','quaternion','nan_polygon'])
def test_canonical_faults_are_rejected_instead_of_becoming_an_empty_road(fault):
    msg=obstacle_message(Time(sec=100))
    if fault=='invalid':msg.valid=False
    if fault=='frame':msg.header.frame_id='base_link'
    if fault=='map':msg.map_id=2
    if fault=='stale':msg.header.stamp.sec-=2
    if fault=='duplicate':msg.objects.append(copy.deepcopy(msg.objects[0]))
    if fault=='quaternion':msg.objects[0].pose.orientation.w=0.
    if fault=='nan_polygon':msg.objects[0].occupied_footprint[0].x=float('nan')
    with pytest.raises(ValueError):decode_occupancy(msg,100.,'mgeo_local',1)


def test_crossing_obstacle_is_checked_at_arrival_time():
    xy=np.column_stack([np.arange(0.,20.,.1),np.zeros(200)]);yaw=np.zeros(200)
    cfg=LatticeConfig(cruise_mps=2.)
    crossing=dict(obstacle(x=10.,y=-8.),velocity=np.array([0.,2.]))
    assert not collides(xy,yaw,[crossing],cfg)
    assert trajectory_collides(xy,yaw,[crossing],cfg,2.)
    away=dict(crossing,velocity=np.array([0.,-2.]))
    assert not trajectory_collides(xy,yaw,[away],cfg,2.)


def test_clear_environment_limit_does_not_depend_on_previous_zero_command():
    result=braking_envelope([0.,0.,0.,0.],[],VehicleEnvelope(),0.)
    assert result['speed_cap_mps']==0. and math.isinf(result['safe_speed_limit_mps'])
    side=braking_envelope([0.,0.,0.,30/3.6],[obstacle(x=15.,y=3.5)],VehicleEnvelope(),30/3.6)
    assert not side['emergency'] and side['speed_cap_mps']==30/3.6


def test_braking_limit_uses_current_motion_even_when_selected_path_turns_away():
    result=braking_envelope([0.,0.,0.,30/3.6],[obstacle(x=12.)],VehicleEnvelope(),30/3.6,curvature=0.)
    assert result['emergency'] and result['safe_speed_limit_mps']<30/3.6
    far=braking_envelope([0.,0.,0.,2.],[obstacle(x=25.)],VehicleEnvelope(),30/3.6)
    assert not far['emergency'] and 0<far['speed_cap_mps']<30/3.6


def test_packet_steering_range_matches_the_geometry_used_by_planning():
    envelope=VehicleEnvelope()
    assert envelope.route_curvature_limit==pytest.approx(math.tan(math.radians(36.25))/2.7)
    data=control_packet(3.,math.radians(36.25),False,245,steer_sign=1)
    fields=struct.unpack_from('<BBBfffff',data,len(b'#MoraiCtrlCmd$')+16)
    assert fields[-1]==pytest.approx(1.)


def test_independent_bridge_brakes_a_faulty_active_planner_and_requires_reset():
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.settimeout(1.)
    port=sink.getsockname()[1];assert port!=9093
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','safety_enabled:=true','-p',f'command_port:={port}'])
    bridge=VehicleCommandBridge()
    try:
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=bridge.get_clock().now().to_msg()
        state.status=CmdAndPoseVel.VALID;state.status_packet_length=245;state.map_id=1
        state.pose.orientation.w=1.;state.twist.linear.x=30/3.6;bridge.on_state(state)
        bridge.on_obstacles(obstacle_message(state.header.stamp,x=12.))
        command=VehicleControl();command.header=state.header;command.map_id=1
        command.active=True;command.stop=False;command.target_speed_mps=30/3.6
        bridge.on_command(command);bridge.tick()
        packet=sink.recvfrom(4096)[0]
        assert packet[32]==1 and struct.unpack_from('<f',packet,33)[0]==0.
        assert bridge.safety_latched and not bridge.active
        assert not bridge.reset_safety(Trigger.Request(),Trigger.Response()).success
        state.twist.linear.x=0.;bridge.on_state(state);bridge.tick()
        assert bridge.safety_latched  # Stopping alone must not start driving again.
        command.active=False;bridge.on_command(command);bridge.tick()
        assert bridge.reset_safety(Trigger.Request(),Trigger.Response()).success
        assert not bridge.safety_latched
        bridge.tracked.valid=False;command.active=True;bridge.on_command(command);bridge.tick()
        assert not bridge.active and not bridge.last_safety['input_valid']
    finally:bridge.destroy_node();rclpy.shutdown();sink.close()


def test_controller_uses_environment_limit_and_stops_for_stale_safety_feedback():
    from test_lattice_controller import setup_node,local
    node,route=setup_node(30.,True)
    try:
        node.safety_enabled=True
        node.on_safety(String(data='{"input_valid":true,"emergency":false,"emergency_latched":false,"safe_speed_limit_mps":8.333333333,"speed_cap_mps":0.0}'))
        msg=local(node,route);msg.target_speed_mps=30/3.6;node.on_local(msg);node.tick()
        assert node.active and node.command_speed>0.
        node.safety_rx-=1.;node.tick();assert not node.active and node.data_hold.deadline
        node.on_safety(String(data='{"input_valid":true,"emergency_latched":true}'))
        assert not node.start(Trigger.Request(),Trigger.Response()).success
        assert 'SAFETY LATCH' in node.reason
    finally:node.destroy_node();rclpy.shutdown()
