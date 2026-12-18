"""Only an already-active, low-speed, finished terminal path may coast to zero."""
import pytest,rclpy
from std_srvs.srv import Trigger
from test_lattice_controller import setup_node,local

def tick(n):
    n.state.header.stamp=n.get_clock().now().to_msg()
    n.tick()

class Capture:
    def publish(self,m):self.msg=m

def terminal():
    n,route=setup_node(60.,True)
    n.terminal_pid_stop=True;n.safety_enabled=True;n.ready_safety=lambda:60.
    n.publisher=Capture();n.state.pose.position.x=18.;n.state.twist.linear.x=.8
    m=local(n,route);m.terminal=True;m.target_speed_mps=1.;n.on_local(m);tick(n)
    assert n.active
    n.state.pose.position.x=19.5;tick(n)
    return n,route

def test_terminal_stop_uses_zero_speed_pid_then_brake_hold():
    n,_=terminal()
    try:
        assert n.goal_braking and n.publisher.msg.active and not n.publisher.msg.stop
        assert n.publisher.msg.target_speed_mps==0
        n.state.twist.linear.x=.4;tick(n)
        assert n.publisher.msg.active and n.publisher.msg.target_speed_mps==0
        n.state.twist.linear.x=.1;tick(n)
        assert n.publisher.msg.stop and not n.active and n.goal_braking is None
    finally:n.destroy_node();rclpy.shutdown()

@pytest.mark.parametrize('reason',['Safety input missing/stale','SAFETY: insufficient braking space'])
def test_independent_guard_failure_cancels_nominal_terminal_braking(reason):
    n,_=terminal()
    try:
        def invalid():raise ValueError(reason)
        n.ready_safety=invalid;tick(n)
        assert n.publisher.msg.stop and not n.active and n.goal_braking is None
    finally:n.destroy_node();rclpy.shutdown()

def test_manual_stop_and_timeout_do_not_rearm():
    n,_=terminal()
    try:
        n.goal_braking['deadline']=0.;tick(n)
        assert n.publisher.msg.stop and not n.active
        n.stop(Trigger.Request(),Trigger.Response());tick(n)
        assert not n.active and n.goal_braking is None
    finally:n.destroy_node();rclpy.shutdown()

def test_fresh_route_bound_finished_marker_only_allows_zero_pid_authority():
    from copy import deepcopy
    n,route=setup_node(60.,True)
    try:
        n.terminal_pid_stop=True;n.safety_enabled=True;n.ready_safety=lambda:60.
        n.publisher=Capture();n.state.pose.position.x=18.;n.state.twist.linear.x=.8
        m=local(n,route);m.terminal=True;m.target_speed_mps=1.;n.on_local(m);tick(n);assert n.active
        n.state.pose.position.x=19.5
        done=deepcopy(m);done.header.stamp=n.get_clock().now().to_msg();done.valid=True;done.blocked=True;done.status='FINISHED';done.poses=[];done.target_speed_mps=0.
        n.on_local(done);tick(n)
        assert n.goal_braking and n.publisher.msg.active and n.publisher.msg.target_speed_mps==0
        assert not n.publisher.msg.stop
    finally:n.destroy_node();rclpy.shutdown()
