"""Route/pose/image associations feed a bound FSM constraint, no car commands."""
import json
import time
from copy import deepcopy
import numpy as np
import pytest,rclpy
from rclpy.time import Time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan
from morai_navigation.traffic_light_fsm_node import TrafficLightFsmNode
from test_traffic_stop_map import map_scene,detection_at

class Capture:
    def publish(self,msg):self.msg=msg

@pytest.fixture
def fsm_node(tmp_path):
    m=map_scene()
    for name,rows in [('link',list(m.links.values())),('node',list(m.nodes.values())),('traffic_light',list(m.signals.values()))]:
        (tmp_path/(name+'_set.json')).write_text(json.dumps(rows))
    rclpy.init(args=['--ros-args','-p',f'map_path:={tmp_path}'])
    n=TrafficLightFsmNode();n.output=Capture()
    state=CmdAndPoseVel();state.header.frame_id=n.frame;state.header.stamp=n.get_clock().now().to_msg()
    state.child_frame_id='base_link';state.status=state.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
    route=RoutePlan();route.header=deepcopy(state.header);route.map_id=1;route.link_ids=['cross']
    for x in np.arange(0.,120.25,.25):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    now=n.get_clock().now().nanoseconds
    for offset in [-60_000_000,-20_000_000]:
        odom=Odometry();odom.header.frame_id=n.frame;odom.header.stamp=Time(nanoseconds=now+offset).to_msg()
        odom.child_frame_id=n.base;odom.pose.pose.orientation.w=1.;n.poses.add_pose(odom)
    n.test_stamp=Time(nanoseconds=now-40_000_000).to_msg()
    yield n
    n.destroy_node();rclpy.shutdown()


def red_message(n):
    uv=n.camera.project(n.map.signals['ours']['point'],np.zeros(3),[0,0,0,1])
    return dict(stamp=dict(sec=n.test_stamp.sec,nanosec=n.test_stamp.nanosec),frame_id='camera_link',width=640,height=480,
        detections=[detection_at(uv,'red')])


def test_mapped_camera_red_enters_approach_and_binds_route(fsm_node):
    n=fsm_node;n.on_detections(String(data=json.dumps(red_message(n))));n.tick()
    out=json.loads(n.output.msg.data)
    assert out['input_valid'] and out['state']=='APPROACH_RED'
    assert out['target']['node_id']=='stop' and out['distance_to_stop_line_m']==60.
    assert out['route_stamp']==[n.route.header.stamp.sec,n.route.header.stamp.nanosec]
    assert out['association']['matches'][0]['signal_id']=='ours'
    assert n.count_publishers('/vehicle/control_cmd')==0

@pytest.mark.parametrize('fault',['map','pose_gap','calibration','stale'])
def test_bad_inputs_cannot_grant_green_permission(fsm_node,fault):
    n=fsm_node;value=red_message(n);value['detections'][0]['class_id']=2;value['detections'][0]['name']='green'
    if fault=='map':n.state.map_id=2
    if fault=='pose_gap':n.poses.clear()
    if fault=='calibration':value['width']=1280
    if fault=='stale':value['stamp']['sec']-=2
    n.on_detections(String(data=json.dumps(value)));n.tick();out=json.loads(n.output.msg.data)
    assert out['state']!='PROCEED'
    if fault=='map':assert not out['input_valid'] and out['stop']


def test_bootstrap_mid_route_does_not_stop_at_a_line_already_passed(fsm_node):
    n=fsm_node;n.state.pose.position.x=90.;n.tick()
    out=json.loads(n.output.msg.data)
    assert out['input_valid'] and out['state']=='CRUISE'
    assert out['speed_limit_mps']>0 and not out['stop']
