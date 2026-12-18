"""Camera/LiDAR-only trial geometry and separate UDP command watchdog."""
import copy
import json
import math
import socket
import time

import pytest
import rclpy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, LidarObstacle, LidarObstacles, VehicleControl

from morai_camera.tunnel_core import TrialConfig, evaluate
from morai_camera.tunnel_trial import TunnelActuator


def stamp(message, now):
    message.header.stamp.sec = int(now)
    message.header.stamp.nanosec = int((now-int(now))*1e9)


def inputs(now=1000.):
    lane = dict(status='detected', stamp=dict(sec=int(now), nanosec=int((now-int(now))*1e9)),
        frame_id='Camera-1', coordinate_system='bev_pixels', image_width=640, image_height=480,
        bev=dict(camera_id=1, origin='camera_ground_projection', ground_reference='saved_sensor_origin_horizontal_plane',
                 near_m=.8, far_m=5., width_m=5.6))
    for key, x in [('left', 190.), ('right', 440.), ('center', 315.)]:
        lane[key] = dict(coefficients=[0., 0., x], y_min=8, y_max=477)
    lidar = LidarObstacles(); stamp(lidar, now); lidar.header.frame_id='base_link'
    lidar.valid=True; lidar.status='OK'; lidar.input_point_count=15000
    state = CmdAndPoseVel(); stamp(state, now); state.child_frame_id='base_link'
    state.status=1; state.status_packet_length=245; state.map_id=1
    return lane, lidar, state


def obstacle(lidar, x, y=0.):
    ob=LidarObstacle(); ob.center.x=float(x); ob.center.y=float(y); ob.center.z=.5
    ob.size.x=ob.size.y=ob.size.z=1.; ob.orientation.w=1.; ob.point_count=50
    lidar.objects.append(ob)


def test_aligned_lane_needs_no_global_pose_or_route():
    lane,lidar,state=inputs(); state.pose.position.x=float('nan')
    result=evaluate(lane,lidar,state,1000.,TrialConfig())
    assert result['ready'] and result['speed_mps']==pytest.approx(40/3.6)
    assert result['angle']>0  # Center left of camera axis means left steering.


def test_camera_right_of_axis_steers_right():
    lane,lidar,state=inputs()
    for key in ('left','right','center'):lane[key]['coefficients'][2]+=40
    assert evaluate(lane,lidar,state,1000.,TrialConfig())['angle']<0


@pytest.mark.parametrize('kind', ['held','estimated','not found','WAITING'])
def test_predicted_or_missing_lane_cannot_drive(kind):
    lane,lidar,state=inputs();lane['status']=kind
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


@pytest.mark.parametrize('sensor', ['camera','lidar','state'])
def test_source_age_cannot_be_replaced_by_callback_time(sensor):
    lane,lidar,state=inputs()
    if sensor=='camera':lane['stamp']['sec']-=1
    elif sensor=='lidar':lidar.header.stamp.sec-=1
    else:state.header.stamp.sec-=1
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


def test_invalid_empty_lidar_is_not_a_clear_road():
    lane,lidar,state=inputs();lidar.valid=False
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


@pytest.mark.parametrize('x,y,blocked', [(4.,0.,True),(-10.,0.,False),(10.,6.,False)])
def test_lidar_stops_for_braking_corridor_obstacle(x,y,blocked):
    lane,lidar,state=inputs();obstacle(lidar,x,y)
    result=evaluate(lane,lidar,state,1000.,TrialConfig())
    assert result['ready'] is not blocked
    if blocked:assert result['reason']=='LIDAR_OBSTACLE_STOP'


@pytest.mark.parametrize('fault', ['nan','crossed','narrow','lookahead','wrong_frame'])
def test_invalid_lane_geometry_fails_closed(fault):
    lane,lidar,state=inputs()
    if fault=='nan':lane['center']['coefficients'][0]=float('nan')
    elif fault=='crossed':lane['left']['coefficients'][2]=500.
    elif fault=='narrow':lane['right']['coefficients'][2]=220.
    elif fault=='lookahead':
        for key in ('left','right','center'):lane[key]['y_min']=350
    else:lane['frame_id']='another_camera'
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


def test_low_surface_flag_does_not_hide_an_obstacle():
    lane,lidar,state=inputs();obstacle(lidar,4.)
    lidar.objects[0].low_surface_candidate=True
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


def test_distant_obstacle_caps_target_before_hard_stop():
    lane,lidar,state=inputs();obstacle(lidar,25.)
    result=evaluate(lane,lidar,state,1000.,TrialConfig())
    assert result['ready'] and 0 < result['speed_mps'] < 40/3.6
    assert result['speed_limit_reason']=='LIDAR_BRAKING_DISTANCE'
    state.twist.linear.x=40/3.6
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']


def test_larger_than_requested_simulator_speed_is_rejected():
    lane,lidar,state=inputs();state.twist.linear.x=20.
    assert not evaluate(lane,lidar,state,1000.,TrialConfig())['ready']
    with pytest.raises(ValueError):TrialConfig(speed_kmh=41.).validate()


def test_separate_actuator_brakes_on_timeout_and_requires_inactive_restart():
    # Explicitly use an ephemeral UDP sink; never the simulator command port.
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.settimeout(.5)
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p',f'command_port:={sink.getsockname()[1]}'])
    node=TunnelActuator();node.count_publishers=lambda topic:1
    try:
        def refresh(active):
            now=node.get_clock().now().nanoseconds/1e9
            lane,lidar,state=inputs(now)
            node.on_lane(String(data=json.dumps(lane)));node.on_lidar(lidar);node.on_state(state)
            command=VehicleControl();stamp(command,now);command.header.frame_id='base_link';command.map_id=1
            command.active=active;command.stop=not active;command.target_speed_mps=1. if active else 0.
            node.on_command(command);node.last_time=time.monotonic()-.05
        refresh(True);node.tick()
        command_type_offset=len(b'#MoraiCtrlCmd$')+4+12+2
        assert sink.recv(1024)[command_type_offset]==2
        node.command_rx-=1.;node.tick()
        assert sink.recv(1024)[command_type_offset]==1 and node.fault_latched
        refresh(True);node.tick()
        assert sink.recv(1024)[command_type_offset]==1
        refresh(False);node.tick()
        assert sink.recv(1024)[command_type_offset]==1 and not node.fault_latched
        refresh(True);node.tick()
        assert sink.recv(1024)[command_type_offset]==2
        topics={entry[0] for entry in node.get_topic_names_and_types()}
        assert '/planning/route' not in topics and '/mgeo/global_path' not in topics
    finally:
        node.destroy_node();rclpy.shutdown();sink.close()
