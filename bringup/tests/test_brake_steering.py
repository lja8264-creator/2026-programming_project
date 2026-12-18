"""Optional steering retention changes neither braking nor safety latches."""
import math
import struct
import time
from types import SimpleNamespace

import pytest
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge, control_packet
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, VehicleControl
from std_srvs.srv import Trigger


def fields(packet):
    return struct.unpack_from('<BBBfffff', packet, len(b'#MoraiCtrlCmd$') + 16)


def bridge(hold=True, layout=245):
    packets = []
    node = SimpleNamespace(
        cfg=dict(hold_steering_on_stop=hold, steer_sign=-1, max_steer_deg=36.25,
                 steering_command_limit=.8, sim_ip='127.0.0.1', command_port=9093),
        layout=layout, last_sent_angle=0., last_sent_stamp=None,last_sent_map_id=None,state=None,active=True,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1793250000000000000)),
        sock=SimpleNamespace(sendto=lambda packet, address: packets.append(packet)),
        get_logger=lambda: SimpleNamespace(error=lambda message: None))
    return node, packets


@pytest.mark.parametrize('layout', [181, 245])
@pytest.mark.parametrize('hold', [False, True])
def test_brake_packet_preserves_full_brake_and_zero_speed(layout, hold):
    packet = control_packet(9., math.radians(60.), True, layout,
                            steering_command_limit=.8, hold_steering_on_stop=hold)
    mode, gear, command, speed, acceleration, _, brake, steering = fields(packet)
    assert (mode, gear, command) == (2, 4, 1)
    assert speed == acceleration == 0. and brake == 1.
    assert steering == pytest.approx(-.8 if hold else 0.)


def test_unknown_initial_steering_is_zero_even_when_retention_enabled():
    node, packets = bridge()
    VehicleCommandBridge.send(node, angle=1., stop=True)
    assert fields(packets[-1])[-1] == 0. and node.last_sent_angle == 0.


@pytest.mark.parametrize('hold', [False, True])
def test_brake_uses_last_successful_saturated_angle_and_ignores_new_requested_angle(hold):
    node, packets = bridge(hold)
    VehicleCommandBridge.send(node, 2., math.radians(80.), False)
    assert node.last_sent_angle == pytest.approx(math.radians(36.25) * .8)
    VehicleCommandBridge.send(node, angle=-1., stop=True)
    assert fields(packets[-1])[-1] == pytest.approx(-.8 if hold else 0.)
    assert fields(packets[-1])[3:7] == (0., 0., 0., 1.)


def test_failed_send_cannot_change_remembered_actuator_angle():
    node, packets = bridge()
    VehicleCommandBridge.send(node, 2., .2, False)
    previous_stamp=node.last_sent_stamp;previous_map=node.last_sent_map_id
    def failed(packet, address):raise OSError('test transport failure')
    node.sock.sendto = failed
    VehicleCommandBridge.send(node, 2., -.5, False)
    assert node.last_sent_angle == .2 and not node.active
    assert node.last_sent_stamp==previous_stamp and node.last_sent_map_id==previous_map
    node.sock.sendto = lambda packet, address: packets.append(packet)
    VehicleCommandBridge.send(node)
    assert fields(packets[-1])[-1] == pytest.approx(-.2 / math.radians(36.25))


@pytest.mark.parametrize('emergency', [False, True])
def test_guarded_stop_retains_sent_steering_but_never_accelerates_or_releases_latch(emergency):
    node, packets = bridge()
    node.cfg.update(drive_enabled=True, stale_timeout=.3, frame_id='mgeo_local', max_speed_kmh=30.)
    state = CmdAndPoseVel(); state.status = CmdAndPoseVel.VALID
    state.status_packet_length = 245; state.header.frame_id = 'mgeo_local'; state.map_id = 1
    command = VehicleControl(); command.header = state.header; command.map_id = 1
    command.active = True; command.target_speed_mps = 3.
    node.state = state; node.command = command
    node.state_rx = node.command_rx = time.monotonic()
    node.active_map = 1; node.blocked = False
    node.recent = lambda stamp: True
    node.last_safety = dict(input_valid=emergency, emergency=emergency, emergency_latched=emergency,
                            reason='EMERGENCY_LATCH' if emergency else 'STALE', speed_cap_mps=0.)
    node.safety = lambda msg: node.last_safety
    node.safety_pub = node.safe_command_pub = SimpleNamespace(publish=lambda msg: None)
    node.get_logger = lambda: SimpleNamespace(warning=lambda message: None)
    node.send = lambda *args: VehicleCommandBridge.send(node, *args)
    node.safety_latched = emergency
    VehicleCommandBridge.send(node, 2., .2, False)
    VehicleCommandBridge.tick(node)
    assert not node.active and node.blocked
    assert fields(packets[-1])[2:7] == (1, 0., 0., 0., 1.)
    assert fields(packets[-1])[-1] == pytest.approx(-.2 / math.radians(36.25))
    assert node.safety_latched == emergency
    command.active = False
    assert not VehicleCommandBridge.reset_safety(node, Trigger.Request(), Trigger.Response()).success
