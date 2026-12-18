"""Automatic goal following remains opt-in and rejects stale/misaligned routes."""
import time
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan
from morai_navigation.path_tracker import PathTracker


@pytest.mark.parametrize('drive,auto,expected',[(False,False,False),(False,True,False),(True,False,False),(True,True,True)])
def test_auto_start_requires_both_explicit_options(drive,auto,expected):
    rclpy.init(args=['--ros-args','-p',f'drive_enabled:={str(drive).lower()}','-p',f'auto_start:={str(auto).lower()}'])
    node=PathTracker()
    try:
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=node.get_clock().now().to_msg()
        state.child_frame_id='base_link';state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.
        node.on_state(state)
        route=RoutePlan();route.header=state.header;route.map_id=1
        for x in range(11):
            p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
        node.on_route(route)
        assert node.active is expected and node.started is expected
        route.poses=[];node.on_route(route)
        assert not node.active and node.route is None
    finally:node.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('fault',['stale_route','wrong_map','off_route','stale_state'])
def test_auto_start_blocked_without_discarding_valid_route(fault):
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','auto_start:=true'])
    node=PathTracker()
    try:
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=node.get_clock().now().to_msg()
        state.child_frame_id='base_link';state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.
        if fault=='off_route':state.pose.position.y=10.
        node.on_state(state)
        route=RoutePlan();route.header.frame_id='mgeo_local';route.header.stamp=node.get_clock().now().to_msg();route.map_id=2 if fault=='wrong_map' else 1
        for x in range(11):
            p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
        if fault=='stale_route':route.header.stamp.sec-=3
        if fault=='stale_state':node.rx=time.monotonic()-5
        node.on_route(route)
        assert not node.active and not node.started
        assert node.route is not None
        assert 'auto start blocked' in node.reason
    finally:node.destroy_node();rclpy.shutdown()
