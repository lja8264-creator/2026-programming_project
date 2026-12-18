"""Planning latency or braking must not erase a valid destination mission."""
import copy
import time
import numpy as np
import rclpy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from vehicle_state_interface_msgs.msg import RoutePlan
from geometry_msgs.msg import PoseStamped
from morai_navigation.lattice_route_planner import LatticeRoutePlanner,telemetry_repositioned


def state(x,stamp,speed):
    m=CmdAndPoseVel();m.header.frame_id='mgeo_local';m.map_id=1;m.status=m.VALID;m.pose.position.x=float(x)
    m.header.stamp.sec=int(stamp);m.header.stamp.nanosec=int((stamp-int(stamp))*1e9)
    m.twist.linear.x=float(speed);m.pose.orientation.w=1.;return m


def test_normal_braking_over_coalesced_interval_is_not_a_teleport():
    old=state(0.,100.,8.3);stopped=state(5.,101.,0.)
    assert not telemetry_repositioned(old,stopped,30/3.6)
    # The old test used newest speed and the planning tick: max(2,0*1+1)
    # falsely classified this physically plausible braking travel as a jump.
    assert 5.>max(2.,stopped.twist.linear.x*1.+1.)


def test_actual_jump_still_rejects_even_at_reported_high_speed():
    assert telemetry_repositioned(state(0.,100.,8.3),state(30.,100.1,8.3),30/3.6)


def test_invalid_reordered_or_changed_map_samples_do_not_invent_a_teleport():
    old=state(20.,100.,5.);stale=state(0.,100.1,0.);stale.status=stale.STALE
    assert not telemetry_repositioned(old,stale,30/3.6)
    assert not telemetry_repositioned(old,state(0.,99.9,0.),30/3.6)
    changed=state(100.,100.1,0.);changed.map_id=2
    assert not telemetry_repositioned(old,changed,30/3.6)


def test_node_keeps_global_reference_when_old_planning_pose_lags_braking():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        n.on_state(state(0.,100.,8.3));n.last_pose=(np.array([0.,0.,0.,8.3]),time.monotonic()-1.)
        n.map_rows=[dict(idx='a',points=[[-10.,0.,0.],[100.,0.,0.]],width_start=8.,width_end=8.)]
        marker=RoutePlan();marker.header.frame_id='mgeo_local';marker.map_id=1;marker.link_ids=['a']
        for x in range(81):
            p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;marker.poses.append(p)
        n.on_route(marker)
        n.on_state(state(5.,101.,0.))
        assert n.route is marker and n.reference is not None
        n.on_state(state(30.,101.1,0.))
        assert n.route is marker and n.reference is not None and n.route_error is None
    finally:n.destroy_node();rclpy.shutdown()


def test_future_invalid_or_valid_packet_cannot_poison_timestamp_recovery():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        now=n.get_clock().now().nanoseconds/1e9
        n.on_state(state(0.,now-.1,0.))
        for index,invalid in enumerate((True,False)):
            future=state(0.,now+3600.,0.)
            if invalid:future.status=future.STALE
            n.on_state(future)
            normal=state(.01,now+index*.01,0.);n.on_state(normal)
            assert n.state is normal and n.telemetry_state is normal
    finally:n.destroy_node();rclpy.shutdown()


def test_clock_rollback_accepts_fresh_stopped_state_without_reusing_future_ordering():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        now=n.get_clock().now().nanoseconds/1e9
        previous=state(0.,now+10.,0.);n.state=previous;n.telemetry_state=previous
        current=state(0.,now,0.);n.on_state(current)
        assert n.state is current and n.telemetry_state is current
    finally:n.destroy_node();rclpy.shutdown()
