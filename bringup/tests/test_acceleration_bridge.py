"""Wire-level control mode separation and unchanged guardian stop authority."""
import math
import struct
import time
from types import SimpleNamespace

import pytest
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge,control_packet
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl


def fields(packet):
    return struct.unpack_from('<BBBfffff',packet,len(b'#MoraiCtrlCmd$')+16)


@pytest.mark.parametrize('layout',[181,245])
@pytest.mark.parametrize('acceleration',[-1.,0.,1.])
def test_type3_uses_signed_si_acceleration_and_never_both_pedals(layout,acceleration):
    packet=control_packet(8.,.2,False,layout,acceleration_mps2=acceleration)
    mode,gear,kind,speed,a,throttle,brake,steer=fields(packet)
    assert (mode,gear,kind)==(2,4,3)
    assert speed==0. and a==pytest.approx(acceleration)
    assert throttle==brake==0.
    assert steer==pytest.approx(-.2/math.radians(36.25))


@pytest.mark.parametrize('layout',[181,245])
def test_stop_overrides_acceleration_and_keeps_full_brake(layout):
    packet=control_packet(8.,.2,True,layout,hold_steering_on_stop=True,acceleration_mps2=1.)
    assert fields(packet)[:7]==(2,4,1,0.,0.,0.,1.)
    assert fields(packet)[-1]!=0.


def test_legacy_velocity_wire_format_unchanged():
    assert fields(control_packet(3.,0.,False,181))[:7]==pytest.approx((2,4,2,10.8,0.,0.,0.))


@pytest.mark.parametrize('acceleration',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_acceleration_never_produces_packet(acceleration):
    with pytest.raises(ValueError):control_packet(3.,0.,False,181,acceleration_mps2=acceleration)


def test_real_send_uses_latest_speed_error_and_has_no_restart_integrator():
    packets=[];state=CmdAndPoseVel();state.map_id=1;state.twist.linear.x=4.
    node=SimpleNamespace(layout=181,state=state,active=True,last_sent_angle=0.,
        cfg=dict(hold_steering_on_stop=True,steer_sign=-1,max_steer_deg=36.25,steering_command_limit=1.,
            sim_ip='127.0.0.1',command_port=9093,longitudinal_control_mode='acceleration',
            longitudinal_speed_gain=1.,longitudinal_max_accel_mps2=1.,longitudinal_max_decel_mps2=1.),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1793516181000000000)),
        sock=SimpleNamespace(sendto=lambda packet,address:packets.append(packet)),
        get_logger=lambda:SimpleNamespace(error=lambda message:None))
    VehicleCommandBridge.send(node,3.,.2,False)
    assert fields(packets[-1])[2:7]==(3,0.,-1.,0.,0.)
    assert node.last_sent_acceleration==-1.
    VehicleCommandBridge.send(node,0.,.2,True)
    assert fields(packets[-1])[2:7]==(1,0.,0.,0.,1.)
    assert node.last_sent_acceleration is None
    state.twist.linear.x=.5
    VehicleCommandBridge.send(node,1.,.2,False)
    assert fields(packets[-1])[2:7]==(3,0.,.5,0.,0.)
    state.twist.linear.x=1.2
    VehicleCommandBridge.send(node,1.,.2,False)
    assert fields(packets[-1])[4]==pytest.approx(-.2)

    state.twist.linear.x=float('nan')
    count=len(packets)
    with pytest.raises(ValueError):VehicleCommandBridge.send(node,1.,.2,False)
    assert len(packets)==count


@pytest.mark.parametrize('actual',[float('nan'),float('inf'),-float('inf')])
def test_disabled_guardian_still_stops_instead_of_accelerating_on_nonfinite_speed(actual):
    """Exercise real tick/send/encoding with captured packets, without ROS/UDP."""
    packets=[];safe_commands=[]
    state=CmdAndPoseVel();state.status=CmdAndPoseVel.VALID;state.status_packet_length=181
    state.map_id=1;state.header.frame_id='mgeo_local';state.twist.linear.x=actual
    command=VehicleControl();command.map_id=1;command.header.frame_id='mgeo_local'
    command.target_speed_mps=1.;command.active=True;command.stop=False
    node=SimpleNamespace(state=state,command=command,state_rx=time.monotonic(),command_rx=time.monotonic(),
        layout=181,active=True,active_map=1,blocked=False,brake_until=0.,last_sent_angle=.1,
        cfg=dict(drive_enabled=True,safety_enabled=False,max_speed_kmh=30.,stale_timeout=.3,frame_id='mgeo_local',
            hold_steering_on_stop=True,steer_sign=-1,max_steer_deg=36.25,steering_command_limit=1.,
            sim_ip='127.0.0.1',command_port=34567,longitudinal_control_mode='acceleration',
            longitudinal_speed_gain=1.,longitudinal_max_accel_mps2=1.,longitudinal_max_decel_mps2=1.),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1793516181000000000)),
        sock=SimpleNamespace(sendto=lambda packet,address:packets.append(packet)),
        safety_pub=SimpleNamespace(publish=lambda msg:None),
        safe_command_pub=SimpleNamespace(publish=safe_commands.append),recent=lambda stamp:True,
        motion_diagnostics=lambda msg:{},get_logger=lambda:SimpleNamespace(warning=lambda msg:None,error=lambda msg:None))
    node.safety=lambda msg:VehicleCommandBridge.safety(node,msg)
    node.send=lambda *args,**kwargs:VehicleCommandBridge.send(node,*args,**kwargs)
    VehicleCommandBridge.tick(node)
    assert len(packets)==1 and fields(packets[0])[:7]==(2,4,1,0.,0.,0.,1.)
    assert not node.active and node.blocked and node.last_sent_acceleration is None
    assert len(safe_commands)==1 and not safe_commands[0].active and safe_commands[0].stop
    assert safe_commands[0].target_speed_mps==0.


def test_pid_adapter_source_clock_and_stop_reset():
    from morai_vehicle_interface.longitudinal_control import SpeedPID
    packets=[];state=CmdAndPoseVel();state.header.stamp.sec=1;state.twist.linear.x=4.8
    node=SimpleNamespace(layout=181,state=state,last_sent_angle=0.,speed_pid=SpeedPID(),
        cfg=dict(hold_steering_on_stop=True,steer_sign=-1,max_steer_deg=36.25,steering_command_limit=1.,
            sim_ip='127.0.0.1',command_port=12345,longitudinal_control_mode='acceleration',longitudinal_pid_enabled=True),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1000000000)),
        sock=SimpleNamespace(sendto=lambda packet,address:packets.append(packet)))
    VehicleCommandBridge.send(node,5.,.1,False)
    state.header.stamp.nanosec=100000000
    VehicleCommandBridge.send(node,5.,.1,False)
    assert node.speed_pid.integral>0
    before=node.speed_pid.integral
    VehicleCommandBridge.send(node,5.,.1,False)
    assert node.speed_pid.integral==before
    assert fields(packets[-1])[2]==3
    VehicleCommandBridge.send(node,0.,.1,True)
    assert fields(packets[-1])[2:7]==(1,0.,0.,0.,1.)
    assert node.speed_pid.last_stamp is None and node.speed_pid.integral==0


def test_highway_response_uses_validated_mode_and_preserves_braking_packets():
    from morai_vehicle_interface.longitudinal_control import SpeedPID
    packets=[];state=CmdAndPoseVel();state.header.stamp.sec=1;state.twist.linear.x=20.
    node=SimpleNamespace(layout=181,state=state,last_sent_angle=0.,speed_pid=SpeedPID(max_accel=2.),
        road_speed=SimpleNamespace(highway=False),
        cfg=dict(hold_steering_on_stop=True,steer_sign=-1,max_steer_deg=36.25,steering_command_limit=1.,
            sim_ip='127.0.0.1',command_port=12345,longitudinal_control_mode='acceleration',longitudinal_pid_enabled=True,
            speed_pid_kp=1.2,speed_pid_highway_response_enabled=True,speed_pid_highway_kp=1.8),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=1000000000)),
        sock=SimpleNamespace(sendto=lambda packet,address:packets.append(packet)))
    VehicleCommandBridge.send(node,20.,0.,False)
    assert node.speed_pid.kp==1.2 and not node.speed_pid.acceleration_feedforward
    node.road_speed.highway=True;state.header.stamp.nanosec=50000000
    VehicleCommandBridge.send(node,20.2,0.,False)
    assert node.speed_pid.kp==1.8 and node.speed_pid.acceleration_feedforward
    assert 0.<fields(packets[-1])[4]<=2.
    state.header.stamp.nanosec=100000000
    VehicleCommandBridge.send(node,19.,0.,False)
    assert fields(packets[-1])[4]<=0.
    node.road_speed.highway=False;state.header.stamp.nanosec=150000000
    VehicleCommandBridge.send(node,20.4,0.,False)
    assert node.speed_pid.kp==1.2 and node.speed_pid.target_acceleration==0.
    VehicleCommandBridge.send(node,0.,0.,True)
    assert fields(packets[-1])[2:7]==(1,0.,0.,0.,1.)


@pytest.mark.parametrize('angle,highway,expected',[
    (-.25, False, 1.), (.25, False, 1.), (.05, False, 4.), (.25, True, 4.),
])
@pytest.mark.parametrize('pid_enabled',[False, True])
def test_tight_turn_limits_only_positive_udp_acceleration(angle, highway, expected, pid_enabled):
    from morai_vehicle_interface.longitudinal_control import SpeedPID

    packets = []
    state = CmdAndPoseVel()
    state.header.stamp.sec = 1
    state.twist.linear.x = 2.
    node = SimpleNamespace(
        layout=181, state=state, last_sent_angle=0.,
        road_speed=SimpleNamespace(highway=highway),
        speed_pid=SpeedPID(max_accel=4., max_decel=3.8) if pid_enabled else None,
        cfg=dict(longitudinal_control_mode='acceleration', longitudinal_pid_enabled=pid_enabled,
                 longitudinal_speed_gain=3.2, longitudinal_max_accel_mps2=4.,
                 longitudinal_max_decel_mps2=3.8, tight_turn_acceleration_mps2=1.,
                 wheelbase=2.7, max_steer_deg=36.25, steering_command_limit=1.,
                 hold_steering_on_stop=False, steer_sign=-1, sim_ip='127.0.0.1', command_port=9093),
        parking_lease_held=lambda:False,
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10**9)),
        sock=SimpleNamespace(sendto=lambda packet,address:packets.append(packet)),
    )
    VehicleCommandBridge.send(node, 10., angle, False)
    assert fields(packets[-1])[4] == pytest.approx(expected)
    state.header.stamp.nanosec = 100_000_000
    VehicleCommandBridge.send(node, 0., angle, False)
    assert fields(packets[-1])[4] < -1.
