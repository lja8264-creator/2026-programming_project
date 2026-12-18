"""A simulator-verified lead moving away along the path gets its own stopping distance.

Static, unmatched, ambiguous, crossing or slow objects keep the unchanged
stationary-obstacle braking envelope.
"""
import copy
import math
import struct

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, VehicleControl, TrackedObstacle, TrackedObstacles
from morai_common.safety import VehicleEnvelope, braking_envelope
from morai_merge.live_sources import encode_sources
from morai_merge.simulator_objects import parse_objects
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge

ENV = VehicleEnvelope(front=3.5, rear=1.2, half_width=1.0, margin=.1, continuous_polygon_sweep=True)


def car(x0, x1, y=0., half=.9, **extra):
    return dict(id=7, center=np.array([(x0+x1)/2, y, 1.]), size=np.array([x1-x0, 2*half, 1.5]), yaw=0.,
                polygon=np.array([[x0, y-half], [x1, y-half], [x1, y+half], [x0, y+half]]),
                velocity=np.zeros(2), velocity_uncertainty=0., turn_rate=0., extra_padding=0., **extra)


def lead(vx, vy=0., sigma=.2):
    return dict(lead_motion=dict(id=1, velocity=[vx, vy], uncertainty=sigma, deceleration=6.))


def envelope(obstacle, speed=4.5, requested=5.5):
    return braking_envelope([0., 0., 0., speed], [obstacle], ENV, requested, 0., .25, .35, 3.8, 1.)


def test_moving_lead_credits_its_stopping_distance():
    static = envelope(car(10., 14.))
    moving = envelope(car(10., 14., **lead(4.5)))
    credit = (4.5-.3)**2/(2*6.)
    assert moving['clearance_m'] == pytest.approx(static['clearance_m']+credit, abs=.11)
    assert moving['safe_speed_limit_mps'] > static['safe_speed_limit_mps']+.5


@pytest.mark.parametrize('obstacle', [
    car(10., 14., **lead(.7)),            # too slow once uncertainty is removed
    car(10., 14., **lead(4.5, vy=2.)),    # cutting across the path
    car(10., 14., **lead(-4.5)),          # oncoming
    car(5.5, 9.5, **lead(4.5)),           # closer than the minimum credited gap
    car(10., 14.),                        # no verified motion at all
])
def test_unqualified_objects_keep_the_stationary_envelope(obstacle):
    plain = {k: v for k, v in obstacle.items() if k != 'lead_motion'}
    assert envelope(obstacle) == envelope(plain)


# --- bridge: real MORAI object packets through the relay -------------------

def packet(x, vx, stamp, vehicle_id=3):
    raw = bytearray(2160); raw[:14] = b'#MoraiObjInfo$'; struct.pack_into('<I', raw, 14, 2128)
    sec = int(stamp); struct.pack_into('<II', raw, 30, sec, round((stamp-sec)*1e9)); raw[-2:] = b'\r\n'
    # 4.0 x 2.0 m vehicle, rear axle reference: body spans [x-0.7, x+3.3].
    struct.pack_into('<hh16f', raw, 38, vehicle_id, 1, x, 0., 0., 0., 4., 2., 1.5, .8, 2.5, .7,
                     vx*3.6, 0., 0., 0., 0., 0.)
    raw[38+68:38+72] = b'main'
    return bytes(raw)


def truth_message(node, rear, vx):
    now_ns = node.get_clock().now().nanoseconds
    frames = []
    for k, back in enumerate((.10, .05, 0.)):
        receipt = now_ns-int(back*1e9)
        frames.append(parse_objects(packet(rear+.7-vx*back, vx, 1000.+k*.05), receipt))
    return String(data=encode_sources(frames, [1, 0], 1, 'mgeo_local', [0., 0., 0., 0.], now_ns-10**9))


def lidar(message, x0, x1, half=.9):
    item = TrackedObstacle(); item.id = 1; item.source_id = 47
    item.pose.position = Point(x=(x0+x1)/2, y=0., z=1.); item.pose.orientation.w = 1.
    item.size = Vector3(x=x1-x0, y=2*half, z=1.5)
    item.last_observed_stamp = copy.deepcopy(message.header.stamp)
    item.occupied_footprint = [Point(x=a, y=b) for a, b in [(x0, -half), (x1, -half), (x1, half), (x0, half)]]
    message.objects = [item]


@pytest.fixture
def bridge():
    rclpy.init(args=['--ros-args', '-p', 'drive_enabled:=true', '-p', 'safety_enabled:=true',
                     '-p', 'moving_lead_relief_enabled:=true', '-p', 'safety_deceleration_mps2:=3.8',
                     '-p', 'safety_clearance_m:=1.0', '-p', 'half_width:=1.0'])
    n = VehicleCommandBridge()
    n.send = lambda *a, **k: None
    try:
        yield n
    finally:
        n.destroy_node(); rclpy.shutdown()


def check(n, lidar_span, truth=None):
    state = CmdAndPoseVel(); state.header.frame_id = 'mgeo_local'; state.header.stamp = n.get_clock().now().to_msg()
    state.map_id = 1; state.status = CmdAndPoseVel.VALID; state.pose.orientation.w = 1.; state.twist.linear.x = 4.5
    n.on_state(state)
    objects = TrackedObstacles(); objects.header = copy.deepcopy(state.header); objects.map_id = 1; objects.valid = True
    lidar(objects, *lidar_span); n.on_obstacles(objects)
    n.truth_msg = None
    if truth is not None:
        n.on_truth_frames(truth_message(n, *truth))
    command = VehicleControl(); command.header = copy.deepcopy(state.header); command.map_id = 1
    command.target_speed_mps = 5.5; command.active = False; command.stop = False
    return n.safety(command)


def test_bridge_matches_moving_simulator_vehicle_and_relaxes_only_that_lead(bridge):
    static = check(bridge, (8.4, 11.))
    assert static['moving_lead']['reason'] == 'NO_SIMULATOR_TRUTH'
    moving = check(bridge, (8.4, 11.), truth=(8.3, 4.5))
    assert moving['moving_lead']['matched'] and moving['moving_lead']['matched'][0]['truth_id'] == 0x40000003
    assert moving['clearance_m'] > static['clearance_m']+.8
    assert moving['speed_cap_mps'] >= static['speed_cap_mps']


def test_bridge_keeps_stationary_envelope_for_stopped_or_unmatched_vehicles(bridge):
    static = check(bridge, (8.4, 11.))
    stopped = check(bridge, (8.4, 11.), truth=(8.3, 0.))
    assert not stopped['moving_lead']['matched'] and stopped['clearance_m'] == static['clearance_m']
    # A merged LiDAR hull longer than the simulator vehicle is not that vehicle.
    merged = check(bridge, (8.4, 16.))
    merged_truth = check(bridge, (8.4, 16.), truth=(8.3, 4.5))
    assert not merged_truth['moving_lead']['matched'] and merged_truth['clearance_m'] == merged['clearance_m']
