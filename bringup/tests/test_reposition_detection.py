"""Telemetry motion must not be measured against a planner's processing clock."""
import time
from types import SimpleNamespace
import numpy as np
import pytest,rclpy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from vehicle_state_interface_msgs.msg import RoutePlan
from geometry_msgs.msg import PoseStamped
from morai_navigation.lattice_route_planner import LatticeRoutePlanner


def state(stamp,x,speed,map_id=1):
    msg=CmdAndPoseVel();msg.header.frame_id='mgeo_local'
    msg.header.stamp.sec=int(stamp);msg.header.stamp.nanosec=int(round((stamp-int(stamp))*1e9))
    msg.status=CmdAndPoseVel.VALID;msg.map_id=map_id;msg.pose.orientation.w=1.
    msg.pose.position.x=float(x);msg.twist.linear.x=float(speed)
    return msg


@pytest.fixture
def node():
    rclpy.init();n=LatticeRoutePlanner()
    n.map_rows=[dict(idx='a',points=[[-10.,0.,0.],[110.,0.,0.]],width_start=8.,width_end=8.)]
    route=RoutePlan();route.header.frame_id='mgeo_local';route.map_id=1;route.link_ids=['a']
    for x in np.arange(0.,100.5,.5):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    try:yield n
    finally:n.destroy_node();rclpy.shutdown()


def test_normal_travel_uses_telemetry_interval_instead_of_tick_wall_time(node):
    node.on_state(state(100.,0.,8.));route=node.route;selector=node.selector
    # A tick began with a delayed input. The next drained input covers .3s of
    # telemetry although only .03s has passed on the tick's processing clock.
    node.last_pose=(np.array([0.,0.,0.,8.]),time.monotonic()-.03)
    node.on_state(state(100.3,2.4,8.))
    assert node.route is route and node.selector is selector
    assert node.reference is not None and node.route_error is None


def test_coalesced_deceleration_keeps_route_using_previous_speed(node):
    node.on_state(state(100.,0.,8.));route=node.route
    node.last_pose=(np.array([0.,0.,0.,8.]),time.monotonic()-.1)
    node.on_state(state(100.5,3.2,0.))
    assert node.route is route and node.reference is not None


def test_pose_jump_preserves_destination_and_rebuilds_only_local_selector(node):
    node.on_state(state(100.,0.,8.))
    route=node.route;reference=node.reference.copy();selector=node.selector
    node.last_pose=(np.array([0.,0.,0.,8.]),time.monotonic()-.1)
    node.on_state(state(100.1,20.,8.))
    assert node.route is route and node.route_error is None
    np.testing.assert_array_equal(node.reference,reference)
    assert node.selector is not None and node.selector is not selector
    assert node.progress is None and node.previous is None and node.last_pose is None
    assert node.pose_recovery_stamp==pytest.approx(100.1)


def test_delayed_old_state_cannot_falsely_clear_current_mission(node):
    node.on_state(state(100.3,2.4,8.));route=node.route;current=node.state
    node.last_pose=(np.array([2.4,0.,0.,8.]),time.monotonic()-.01)
    node.on_state(state(100.,0.,8.))
    assert node.route is route
    assert node.state is current  # Do not roll current execution state backward.


def test_invalid_pose_is_not_evidence_of_a_vehicle_reposition(node):
    node.on_state(state(100.,25.,8.));route=node.route
    node.last_pose=(np.array([25.,0.,0.,8.]),time.monotonic()-.01)
    invalid=state(100.1,0.,0.);invalid.status=0
    node.on_state(invalid)
    assert node.route is route
    # Invalid data still reaches the ordinary freshness/validity stop checks.
    assert node.state.status!=CmdAndPoseVel.VALID


def test_map_change_retains_existing_route_invalidation(node):
    node.on_state(state(100.,0.,0.));node.on_state(state(100.1,0.,0.,map_id=2))
    assert node.route is None and node.reference is None
