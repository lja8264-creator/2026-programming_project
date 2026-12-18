"""Intentional traffic holds must not become sticky command failures."""
import json
from copy import deepcopy
import pytest,rclpy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl,RoutePlan
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge

class Capture:
    def publish(self,msg):self.msg=msg

@pytest.fixture
def bridge():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','traffic_light_fsm_enabled:=true'])
    n=VehicleCommandBridge();n.safe_command_pub=Capture();sent=[]
    n.send=lambda speed=0.,angle=0.,stop=True:sent.append(dict(speed=speed,stop=stop))
    n.safety=lambda command:dict(input_valid=True,reason='CLEAR',emergency=False,emergency_latched=False,safe_speed_limit_mps=8.,speed_cap_mps=8.)
    s=CmdAndPoseVel();s.header.frame_id=n.cfg['frame_id'];s.header.stamp=n.get_clock().now().to_msg()
    s.status=s.VALID;s.status_packet_length=245;s.map_id=1;s.pose.orientation.w=1.;n.on_state(s)
    route=RoutePlan();route.header=deepcopy(s.header);route.map_id=1;n.on_traffic_route(route)
    c=VehicleControl();c.header=deepcopy(s.header);c.map_id=1;c.active=True;c.stop=True;c.target_speed_mps=0.;n.on_command(c)
    n.active=True;n.active_map=1
    yield n,sent
    n.destroy_node();rclpy.shutdown()


def report(n,state='STOPPED_RED',cap=0.):
    now=n.get_clock().now().nanoseconds/1e9;r=n.traffic_route
    value=dict(stamp=now,state_stamp=now,route_stamp=[r.header.stamp.sec,r.header.stamp.nanosec],map_id=1,
        frame_id=n.cfg['frame_id'],input_valid=True,stop=cap==0.,speed_limit_mps=cap,state=state)
    n.on_traffic_constraint(String(data=json.dumps(value)))


def test_green_constraint_before_controller_release_does_not_latch_stop(bridge):
    n,sent=bridge;report(n);n.tick()
    assert n.active and not n.blocked and sent[-1]['stop']
    report(n,'PROCEED',8.);n.tick() # Controller still carries its preceding red-stop packet.
    assert n.active and not n.blocked and sent[-1]['stop']
    n.command.stop=False;n.command.target_speed_mps=1.;n.tick()
    assert n.active and not n.blocked and not sent[-1]['stop'] and sent[-1]['speed']==1.


def test_stop_packet_before_zero_constraint_is_a_safe_approach_hold(bridge):
    n,sent=bridge;report(n,'APPROACH_RED',.2);n.tick()
    assert n.active and not n.blocked and sent[-1]['stop']


def test_safety_block_and_manual_disengagement_are_not_cleared(bridge):
    n,sent=bridge;report(n);n.tick();n.blocked=True;n.tick()
    assert n.blocked and not n.active
    n.command.active=False;n.tick()
    assert not n.active and n.traffic_pause_key is None


def test_guard_emergency_keeps_sticky_safety_authority(bridge):
    n,sent=bridge;report(n);n.tick()
    n.safety=lambda command:dict(input_valid=True,reason='EMERGENCY',emergency=True,emergency_latched=True,safe_speed_limit_mps=0.,speed_cap_mps=0.)
    n.tick();assert n.blocked and not n.active and n.traffic_pause_key is None


def test_new_route_cannot_reuse_old_hold_context(bridge):
    n,sent=bridge;report(n);n.tick();assert n.traffic_pause_key
    route=deepcopy(n.traffic_route);route.header.stamp.nanosec+=1;n.on_traffic_route(route)
    assert n.traffic_pause_key is None and not n.traffic_hold_allowed()
