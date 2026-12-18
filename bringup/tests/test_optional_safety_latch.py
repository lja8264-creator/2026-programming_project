"""Simulation can require a new start without also requiring a latch reset."""
import copy
import pytest
import rclpy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl,TrackedObstacles
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
from test_bridge_safety_recovery import wall


@pytest.fixture
def unlatched_bridge():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','safety_enabled:=true','-p','safety_latch_enabled:=false'])
    n=VehicleCommandBridge();sent=[];n.send=lambda speed=0.,angle=0.,stop=True,**kw:sent.append((speed,stop))
    s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp=n.get_clock().now().to_msg()
    s.status=s.VALID;s.status_packet_length=245;s.map_id=1;s.pose.orientation.w=1.;s.twist.linear.x=8.
    n.on_state(s)
    obstacles=TrackedObstacles();obstacles.header=copy.deepcopy(s.header);obstacles.map_id=1;obstacles.valid=True
    wall(obstacles,12.,0.,width=2.,length=4.);n.on_obstacles(obstacles)
    c=VehicleControl();c.header=copy.deepcopy(s.header);c.map_id=1;c.active=True;c.stop=False;c.target_speed_mps=8.;n.on_command(c)
    try:yield n,sent
    finally:n.destroy_node();rclpy.shutdown()


def test_no_latch_still_emergency_brakes_and_requires_new_start_intent(unlatched_bridge):
    n,sent=unlatched_bridge
    report=n.safety(n.command)
    assert report['emergency'] and not report['emergency_latched'] and not report['safety_latch_enabled']
    n.tick();assert sent[-1]==(0.,True) and n.blocked and not n.active
    # Repeated unsafe input cannot send a motion command.
    n.tick();assert sent[-1]==(0.,True) and not n.safety_latched
    n.tracked.objects=[];n.state.twist.linear.x=0.
    n.tick();assert not n.active and n.blocked # no unsolicited restart
    n.command.active=False;n.command.stop=True;n.command.target_speed_mps=0.;n.tick()
    assert not n.blocked and not n.active
    n.command.active=True;n.command.stop=False;n.command.target_speed_mps=1.;n.tick()
    assert n.active and sent[-1]==(1.,False) # no /safety/reset required


def test_no_latch_does_not_disable_stale_sensor_stop(unlatched_bridge):
    n,sent=unlatched_bridge;n.tracked.header.stamp.sec-=2
    n.tick()
    assert not n.last_safety['input_valid'] and sent[-1]==(0.,True) and not n.active
