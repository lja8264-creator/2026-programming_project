"""Only fresh, valid, same-map measured curvature informs speed prediction."""
import json,time
import pytest
import rclpy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_navigation.lattice_route_planner import LatticeRoutePlanner


@pytest.fixture
def node():
    rclpy.init();n=LatticeRoutePlanner();n.state=CmdAndPoseVel();n.state.twist.linear.x=3.
    try:yield n
    finally:n.destroy_node();rclpy.shutdown()


def feedback(node,**changes):
    now=node.get_clock().now().nanoseconds/1e9
    fields=dict(stamp_s=now,state_stamp_s=now,input_valid=True,map_id=1,measured_curvature=-.117442)
    fields.update(changes);node.on_guard_feedback(String(data=json.dumps(fields)))
    return now


def test_fresh_measured_curvature_is_used_without_publishing_actuator_commands(node):
    now=feedback(node)
    assert node.measured_guard_curvature(now,1)==pytest.approx(-.117442)
    assert node.count_publishers('/vehicle/control_cmd')==0


@pytest.mark.parametrize('change',[{'input_valid':False},{'input_valid':'false'},{'map_id':2},{'map_id':True},{'stamp_s':0.},{'state_stamp_s':0.},
                                   {'measured_curvature':None},{'measured_curvature':True},{'measured_curvature':float('nan')}])
def test_invalid_stale_or_wrong_map_feedback_is_not_reused(node,change):
    now=feedback(node,**change)
    assert node.measured_guard_curvature(now,1) is None


def test_receive_timeout_future_stamp_and_invalid_json_reject_feedback(node):
    now=feedback(node);node.guard_feedback_rx=time.monotonic()-1.
    assert node.measured_guard_curvature(now,1) is None
    feedback(node,stamp_s=now+1.)
    assert node.measured_guard_curvature(now,1) is None
    node.on_guard_feedback(String(data='broken'))
    assert node.guard_feedback is None


def test_stopped_zero_curvature_fallback_is_not_treated_as_measured_tracking_error(node):
    now=feedback(node,measured_curvature=0.);node.state.twist.linear.x=.1
    assert node.measured_guard_curvature(now,1) is None
