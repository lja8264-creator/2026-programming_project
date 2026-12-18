"""Real ROS parameter overrides must reach planner policy, not just the launch."""
from pathlib import Path
import json
import pytest
import rclpy
from rosidl_runtime_py.set_message import set_message_fields
from vehicle_state_interface_msgs.msg import RoutePlan
from morai_navigation.lattice_route_planner import LatticeRoutePlanner


@pytest.mark.parametrize('fixed',[False,True])
def test_runtime_policy_override_reaches_inspection_and_route_selector(fixed):
    args=['--ros-args','-p','fixed_cruise_speed:='+str(fixed).lower(),
          '-p','continuous_polygon_sweep:=false']
    rclpy.init(args=args);node=None
    try:
        node=LatticeRoutePlanner()
        assert node.cfg.fixed_cruise_speed is fixed
        assert node.cfg.continuous_polygon_sweep is False
        snapshot=Path(__file__).resolve().parents[1]/'tests/fixtures/runtime_cruise_route.json'
        data=json.loads(snapshot.read_text())
        route=RoutePlan();set_message_fields(route,data);node.on_route(route)
        assert node.selector is not None
        assert node.selector.fixed_cruise_speed is fixed
        assert node.selector.cfg.fixed_cruise_speed is fixed
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
