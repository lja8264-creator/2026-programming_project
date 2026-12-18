"""Manual start can enroll transient recovery; preview/manual stop cannot."""
from copy import deepcopy
import rclpy
from std_srvs.srv import Trigger
from test_lattice_controller import setup_node,local


def test_explicitly_started_mission_recovers_fresh_data_without_auto_start():
    n,route=setup_node()
    try:
        n.auto_start=False;n.auto_pending_until=0.;n.resume_started_mission=True
        n.on_local(local(n,route));n.tick();assert not n.active and not n.started
        assert n.start(Trigger.Request(),Trigger.Response()).success
        assert n.active and n.started
        stale=local(n,route);stale.obstacle_stamp=deepcopy(stale.obstacle_stamp);stale.obstacle_stamp.sec-=2
        n.on_local(stale);n.tick();assert not n.active and n.data_hold.deadline
        n.on_local(local(n,route));n.tick();assert not n.active
        n.data_hold.since-=.31;n.on_local(local(n,route));n.tick();assert n.active
        n.stop(Trigger.Request(),Trigger.Response());assert not n.started
        for _ in range(5):n.on_local(local(n,route));n.tick()
        assert not n.active and not n.data_hold.deadline and not n.obstacle_hold.deadline
    finally:n.destroy_node();rclpy.shutdown()


def test_disabled_policy_keeps_manual_mission_stopped_after_stale_input():
    n,route=setup_node()
    try:
        n.auto_start=False;n.auto_pending_until=0.;n.resume_started_mission=False
        n.on_local(local(n,route));assert n.start(Trigger.Request(),Trigger.Response()).success
        stale=local(n,route);stale.obstacle_stamp=deepcopy(stale.obstacle_stamp);stale.obstacle_stamp.sec-=2
        n.on_local(stale);n.tick()
        n.on_local(local(n,route));n.tick()
        assert not n.active and not n.data_hold.deadline
    finally:n.destroy_node();rclpy.shutdown()



def test_approved_lane_change_survives_long_stale_wait_but_manual_stop_cancels():
    import json
    from std_msgs.msg import String
    n,route=setup_node()
    try:
        n.auto_start=False;n.auto_pending_until=0.;n.resume_started_mission=True
        n.on_local(local(n,route));assert n.start(Trigger.Request(),Trigger.Response()).success
        r=n.route_stamp
        n.on_execution_status(String(data=json.dumps(dict(active_path_valid=True,
            merge_candidate_tag='ACCIDENT_LANE_CHANGE',route_ns=r[0]*10**9+r[1],result_ns=n.get_clock().now().nanoseconds))))
        stale=local(n,route);stale.obstacle_stamp=deepcopy(stale.obstacle_stamp);stale.obstacle_stamp.sec-=2
        n.on_local(stale);n.tick()
        assert not n.active and n.obstacle_hold.deadline==float('inf')
        n.last_accident_result=None;n.tick()
        assert not n.active and n.obstacle_hold.deadline==float('inf')
        n.on_local(local(n,route));n.tick();assert not n.active
        n.obstacle_hold.since-=.31;n.on_local(local(n,route));n.tick();assert n.active
        n.stop(Trigger.Request(),Trigger.Response())
        assert not n.started and not n.obstacle_hold.deadline
    finally:n.destroy_node();rclpy.shutdown()


def test_explicit_start_in_rear_gap_wait_enrolls_without_issuing_motion():
    import json
    from std_msgs.msg import String
    n,route=setup_node()
    try:
        n.auto_start=False;n.auto_pending_until=0.;n.resume_started_mission=True
        blocked=local(n,route);blocked.valid=False;blocked.blocked=True
        blocked.status='BLOCKED: MERGE: REAR_CORRIDOR_OVERLAP'
        n.on_local(blocked)
        n.on_execution_status(String(data=json.dumps(dict(active_path_valid=False,waiting_for_accident_gap=True,
            route_ns=n.route_stamp[0]*10**9+n.route_stamp[1],result_ns=n.get_clock().now().nanoseconds))))
        response=n.start(Trigger.Request(),Trigger.Response())
        assert response.success and n.started and not n.active and n.command_speed==0.
        n.tick();assert not n.active
        n.on_local(local(n,route));n.tick();assert not n.active
        n.obstacle_hold.since-=.31;n.on_local(local(n,route));n.tick()
        assert n.active
    finally:n.destroy_node();rclpy.shutdown()
