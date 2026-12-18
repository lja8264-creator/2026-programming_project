import time
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan
from morai_navigation.path_tracker import PathTracker


def setup_node(speed=3.,fixed=False):
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','auto_start:=true','-p','lattice_enabled:=true','-p',f'max_speed_kmh:={speed}','-p',f'fixed_speed:={str(fixed).lower()}'])
    n=PathTracker();s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp=n.get_clock().now().to_msg()
    s.child_frame_id='base_link';s.status=CmdAndPoseVel.VALID;s.map_id=1;s.pose.orientation.w=1.;n.on_state(s)
    route=RoutePlan();route.header.frame_id='mgeo_local';route.header.stamp=n.get_clock().now().to_msg();route.map_id=1
    for x in range(21):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    return n,route


def local(n,route):
    m=LocalPlan();m.header.frame_id='mgeo_local';m.header.stamp=n.get_clock().now().to_msg()
    m.route_header=route.header;m.obstacle_stamp=m.header.stamp;m.map_id=1
    m.poses=route.poses;m.valid=True;m.blocked=False;m.target_speed_mps=.5;m.status='FOLLOW'
    return m


def test_waits_for_lattice_before_auto_start_then_stops_on_blocked_and_no_auto_resume():
    n,route=setup_node()
    try:
        assert not n.active
        m=local(n,route);n.on_local(m);n.tick();assert n.active
        m.blocked=True;m.status='BLOCKED';n.on_local(m);n.tick();assert not n.active
        assert n.last_stop_reason=='BLOCKED'
        m.blocked=False;n.on_local(m);n.tick();assert not n.active
        assert n.last_stop_reason=='BLOCKED'
    finally:n.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('fault',['stale_plan','stale_obstacle','old_route','wrong_map','invalid'])
def test_unsafe_local_result_never_activates(fault):
    n,route=setup_node()
    try:
        m=local(n,route)
        if fault=='stale_plan':m.header=Header(frame_id='mgeo_local');m.header.stamp=n.get_clock().now().to_msg();m.header.stamp.sec-=3
        if fault=='stale_obstacle':
            from builtin_interfaces.msg import Time
            m.obstacle_stamp=Time(sec=m.header.stamp.sec-3)
        if fault=='old_route':m.route_header=Header(frame_id='mgeo_local')
        if fault=='wrong_map':m.map_id=2
        if fault=='invalid':m.valid=False
        n.on_local(m);n.tick();assert not n.active
        assert not n.start(Trigger.Request(),Trigger.Response()).success
    finally:n.destroy_node();rclpy.shutdown()


def test_delayed_older_plan_cannot_replace_newer_snapshot():
    import copy
    n,route=setup_node()
    try:
        current=local(n,route);n.on_local(current);n.tick();assert n.active
        delayed=copy.deepcopy(current);delayed.header.stamp.sec-=1
        delayed.blocked=True;delayed.status='old blocked result'
        n.on_local(delayed)
        assert n.local is current
        invalid=copy.deepcopy(current);invalid.header.stamp.nanosec+=1
        invalid.valid=False;invalid.status='current invalid scan'
        n.on_local(invalid);n.tick()
        assert not n.active
        assert n.last_stop_reason=='current invalid scan'
    finally:n.destroy_node();rclpy.shutdown()


def test_active_auto_mission_holds_for_brief_stale_data_then_revalidates():
    n,route=setup_node()
    try:
        n.on_local(local(n,route));n.tick();assert n.active
        stale=local(n,route)
        from copy import deepcopy
        stale.obstacle_stamp=deepcopy(stale.obstacle_stamp);stale.obstacle_stamp.sec-=2
        n.on_local(stale);n.tick()
        assert not n.active and n.data_hold.deadline
        n.on_local(local(n,route));n.tick();assert not n.active
        n.data_hold.since-=.31
        n.on_local(local(n,route));n.tick();assert n.active
        stale=local(n,route)
        from copy import deepcopy
        stale.obstacle_stamp=deepcopy(stale.obstacle_stamp);stale.obstacle_stamp.sec-=2
        n.on_local(stale);n.tick();assert n.data_hold.deadline
        blocked=local(n,route);blocked.blocked=True;blocked.status='BLOCKED'
        n.on_local(blocked);n.tick();assert not n.data_hold.deadline
        n.on_local(local(n,route));n.tick();assert not n.active
    finally:n.destroy_node();rclpy.shutdown()


def test_auto_mission_waits_for_wall_and_resumes_only_after_safe_new_scans():
    n,route=setup_node()
    try:
        n.on_local(local(n,route));n.tick();assert n.active
        blocked=local(n,route);blocked.blocked=True;blocked.status='BLOCKED: collision'
        n.on_local(blocked);n.tick();assert not n.active and n.obstacle_hold.deadline
        n.on_local(local(n,route));n.tick();assert not n.active
        n.obstacle_hold.since-=.31
        n.on_local(local(n,route));n.tick();assert n.active
        n.on_local(blocked);n.tick()  # Older message cannot replace the latest.
        n.stop(Trigger.Request(),Trigger.Response())
        n.on_local(local(n,route));n.tick();assert not n.active
        assert not n.obstacle_hold.deadline
    finally:n.destroy_node();rclpy.shutdown()


def test_fixed_forty_ignores_steering_slowdown_but_keeps_stop_and_goal_cap():
    n,route=setup_node(40.,True)
    try:
        n.state.twist.linear.x=40./3.6
        m=local(n,route);m.target_speed_mps=40./3.6
        for p in m.poses:p.pose.position.y=.01*p.pose.position.x**2
        n.on_local(m);n.tick()
        assert n.active and abs(n.command_speed-40.)<1e-6
        m=local(n,route);m.target_speed_mps=10./3.6
        n.on_local(m);n.tick();assert abs(n.command_speed-10.)<1e-6
        m.blocked=True;m.status='BLOCKED: collision';n.on_local(m);n.tick()
        assert not n.active and n.command_speed==0.
    finally:n.destroy_node();rclpy.shutdown()


def test_initial_blockage_keeps_requested_auto_mission_waiting():
    n,route=setup_node()
    try:
        m=local(n,route);m.blocked=True;m.status='BLOCKED: collision'
        n.on_local(m);n.tick()
        assert not n.active and n.started and n.obstacle_hold.deadline
        assert not n.auto_pending_until
        n.on_local(local(n,route));n.tick();assert not n.active
        n.obstacle_hold.since-=.31
        n.on_local(local(n,route));n.tick();assert n.active
    finally:n.destroy_node();rclpy.shutdown()


def test_brief_pose_gap_during_obstacle_wait_does_not_abandon_mission():
    n,route=setup_node()
    try:
        blocked=local(n,route);blocked.blocked=True;blocked.status='BLOCKED: collision'
        n.on_local(blocked);n.tick();assert n.obstacle_hold.deadline
        gap=local(n,route);gap.valid=False;gap.status='STOP: Pose gap at scan time'
        n.on_local(gap);n.tick()
        assert not n.active and n.data_hold.deadline
        blocked=local(n,route);blocked.blocked=True;blocked.status='BLOCKED: collision'
        n.on_local(blocked);n.tick();assert n.obstacle_hold.deadline
        n.on_local(local(n,route));n.tick();assert not n.active
        n.obstacle_hold.since-=.31
        n.on_local(local(n,route));n.tick();assert n.active
    finally:n.destroy_node();rclpy.shutdown()


def test_explicit_stop_reason_without_sensor_stamp_is_not_misreported_as_data_stale():
    from builtin_interfaces.msg import Time
    n,route=setup_node()
    try:
        n.on_local(local(n,route));n.tick();assert n.active
        msg=local(n,route);msg.poses=[];msg.obstacle_stamp=Time();msg.valid=False;msg.blocked=True
        msg.status='BLOCKED: NO_EXECUTABLE_PATH: STEERING_LIMIT';n.on_local(msg);n.tick()
        assert not n.active and n.reason==msg.status
        assert n.obstacle_hold.deadline and not n.data_hold.deadline
        msg.status='FINISHED';msg.valid=True;msg.terminal=True;n.on_local(msg);n.tick()
        assert n.reason=='FINISHED' and not n.active
        assert not n.data_hold.deadline and not n.obstacle_hold.deadline
    finally:n.destroy_node();rclpy.shutdown()
