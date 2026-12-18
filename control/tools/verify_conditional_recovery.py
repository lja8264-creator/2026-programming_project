#!/usr/bin/env python3
"""Real ROS/DDS recovery integration against a private UDP sink, never MORAI.

Run after sourcing Jazzy and this workspace's install/setup.bash. The original
incident evidence is seeded deliberately; subsequent inputs, tracker commands,
safety feedback and Trigger requests travel through real ROS publishers and
services. This checks integration, not simulated vehicle dynamics or driving.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import socket
import struct
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Point, PoseStamped, Vector3
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import (
    CmdAndPoseVel, LocalPlan, RoutePlan, TrackedObstacle, TrackedObstacles,
    VehicleControl,
)
from morai_navigation.path_tracker import PathTracker
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge


ROOT = Path(__file__).resolve().parents[1]
FRAME = 'mgeo_local'


class Scenario:
    def __init__(self, scene, enabled=True, target=1., longitudinal_mode='velocity',near_miss=False):
        if os.environ.get('ROS_DOMAIN_ID') != '193' or os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST':
            raise RuntimeError('Run the isolated harness in domain 193/LOCALHOST; refusing another domain')
        self.scene = scene
        if longitudinal_mode not in ('velocity','acceleration'):
            raise ValueError('Unknown longitudinal mode')
        self.longitudinal_mode = longitudinal_mode
        self.target = target
        self.phase = 'boot'
        self.samples = []
        self.packets = []
        self.states = []
        self.safety_samples = []
        self.publish_inputs = True
        self.show_obstacles = False
        self.sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sink.bind(('127.0.0.1', 0))
        self.sink.setblocking(False)
        self.port = self.sink.getsockname()[1]
        if self.port == 9093:
            self.sink.close()
            raise RuntimeError('Refusing MORAI command port 9093')
        rclpy.init(args=['--ros-args', '-p', 'drive_enabled:=true', '-p', 'auto_start:=true',
            '-p', 'safety_enabled:=true', '-p', 'lattice_enabled:=true',
            '-p', 'auto_safety_recovery:='+str(enabled).lower(),
            '-p', 'recover_clearance_near_miss:='+str(near_miss).lower(),
            '-p', 'safety_recovery_probe_speed_mps:='+str(target),
            '-p', 'longitudinal_control_mode:='+longitudinal_mode,
            '-p', 'continuous_polygon_sweep:=true', '-p', 'hold_steering_on_stop:=true',
            '-p', 'sim_ip:=127.0.0.1', '-p', 'command_port:='+str(self.port)])
        self.tracker = PathTracker()
        self.bridge = VehicleCommandBridge()
        assert self.bridge.cfg['command_port'] == self.port != 9093
        assert self.bridge.cfg['sim_ip'] == '127.0.0.1'
        assert self.bridge.cfg['longitudinal_control_mode'] == longitudinal_mode
        self.io = Node('isolated_recovery_inputs')
        self.executor = SingleThreadedExecutor()
        for node in (self.io, self.tracker, self.bridge):
            self.executor.add_node(node)
        self.state_pub = self.io.create_publisher(CmdAndPoseVel, '/vehicle/state', 10)
        self.objects_pub = self.io.create_publisher(TrackedObstacles, '/perception/planning_obstacles', 10)
        self.local_pub = self.io.create_publisher(LocalPlan, '/planning/local_plan', 10)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.route_pub = self.io.create_publisher(RoutePlan, '/planning/route', qos)
        self.io.create_subscription(VehicleControl, '/vehicle/control_cmd', self.capture_command, 100)
        self.io.create_subscription(String, '/navigation/controller_status', self.capture_status, qos)
        self.io.create_subscription(String, '/safety/status', self.capture_safety, 100)
        self.stop_client = self.io.create_client(Trigger, '/mgeo/stop')
        self.start_client = self.io.create_client(Trigger, '/mgeo/start')
        self.recover_client = self.io.create_client(Trigger, '/safety/recover')
        self.route = RoutePlan()
        self.route.header.frame_id = FRAME
        self.route.header.stamp = self.io.get_clock().now().to_msg()
        self.route.map_id = 1
        x, y, yaw = scene['pose']
        for index in range(201):
            pose = PoseStamped()
            pose.pose.position.x = x+.25*index*math.cos(yaw)
            pose.pose.position.y = y+.25*index*math.sin(yaw)
            pose.pose.orientation.z = math.sin(yaw/2)
            pose.pose.orientation.w = math.cos(yaw/2)
            self.route.poses.append(pose)
        self.next_publish = 0.

    def capture_command(self, msg):
        self.samples.append(dict(t=time.monotonic(), phase=self.phase, active=msg.active,
            stop=msg.stop, target_mps=msg.target_speed_mps, angle_rad=msg.steering_tire_angle))

    def capture_status(self, msg):
        try:
            value = json.loads(msg.data)
            self.states.append(dict(t=time.monotonic(), phase=self.phase,
                recovery=value.get('safety_recovery_state'), active=value.get('active'), reason=value.get('reason')))
        except ValueError:
            pass

    def capture_safety(self, msg):
        try:
            value = json.loads(msg.data)
            self.safety_samples.append(dict(t=time.monotonic(), phase=self.phase,
                latched=value.get('emergency_latched'), input_valid=value.get('input_valid'),
                recovery_count=value.get('recovery_count'), reason=value.get('reason'),
                safe_limit_mps=value.get('safe_speed_limit_mps'),
                approved_target_mps=(value.get('last_recovery') or {}).get('target_speed_mps')))
        except ValueError:
            pass

    def inputs(self):
        stamp = self.io.get_clock().now().to_msg()
        state = CmdAndPoseVel()
        state.header.frame_id = FRAME
        state.header.stamp = copy.deepcopy(stamp)
        state.child_frame_id = 'base_link'
        state.status = CmdAndPoseVel.VALID
        state.status_packet_length = 181
        state.map_id = 1
        x, y, yaw = self.scene['pose']
        state.pose.position.x, state.pose.position.y = x, y
        state.pose.orientation.z = math.sin(yaw/2)
        state.pose.orientation.w = math.cos(yaw/2)
        objects = TrackedObstacles()
        objects.header = copy.deepcopy(state.header)
        objects.map_id = 1
        objects.valid = True
        if self.show_obstacles:
            for entry in self.scene['objects']:
                item = TrackedObstacle()
                item.id, item.source_id = entry['id'], entry['source_id']
                item.pose.position = Point(**dict(zip(('x', 'y', 'z'), entry['center'])))
                item.pose.orientation.z = math.sin(entry['yaw']/2)
                item.pose.orientation.w = math.cos(entry['yaw']/2)
                item.size = Vector3(**dict(zip(('x', 'y', 'z'), entry['size'])))
                item.last_observed_stamp = copy.deepcopy(stamp)
                item.occupied_footprint = [Point(x=float(p[0]), y=float(p[1])) for p in entry['polygon']]
                objects.objects.append(item)
        plan = LocalPlan()
        plan.header = copy.deepcopy(state.header)
        plan.route_header = copy.deepcopy(self.route.header)
        plan.obstacle_stamp = copy.deepcopy(stamp)
        plan.map_id = 1
        plan.valid, plan.blocked, plan.terminal = True, False, False
        plan.target_speed_mps = self.target
        plan.status = 'ISOLATED_SYNTHETIC_STRAIGHT_PATH'
        plan.poses = copy.deepcopy(self.route.poses[:141])
        self.state_pub.publish(state)
        self.objects_pub.publish(objects)
        self.local_pub.publish(plan)

    def pump(self, seconds, until=None):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            now = time.monotonic()
            if self.publish_inputs and now >= self.next_publish:
                self.inputs()
                self.next_publish = now+.05
            self.executor.spin_once(timeout_sec=.005)
            while True:
                try:
                    data, _ = self.sink.recvfrom(4096)
                except BlockingIOError:
                    break
                if data.startswith(b'#MoraiCtrlCmd$'):
                    _, _, mode, kmh, acceleration, pedal, brake, steering = struct.unpack_from('<BBBfffff', data, len(b'#MoraiCtrlCmd$')+4+12)
                    self.packets.append(dict(t=time.monotonic(), phase=self.phase, mode=mode, speed_kmh=kmh,
                        acceleration_mps2=acceleration, accel_pedal=pedal, brake=brake, steering=steering))
            if until is not None and until():
                return True
        return bool(until and until())

    def boot(self):
        # Give discovery time without publishing a route that can become old.
        self.pump(.25)
        self.route.header.stamp = self.io.get_clock().now().to_msg()
        self.route_pub.publish(self.route)
        assert self.pump(2., lambda: self.tracker.active and self.bridge.active), (
            'Synthetic mission did not activate: '+self.tracker.reason)

    def latch(self):
        # The exact historic emergency is separately tested by the unit replay.
        # Retiming its immutable evidence seeds this integration's stopped state;
        # no assertion is made that a stationary fixture triggered a new event.
        now = self.io.get_clock().now().nanoseconds/1e9
        stamp = now-.5
        event = dict(captured_at=now-.4, reason='EMERGENCY_BRAKE',
            trigger='INSUFFICIENT_BRAKING_DISTANCE', state_stamp=stamp, obstacle_stamp=stamp, command_stamp=stamp,
            state_stamp_ns=int(stamp*1e9), obstacle_stamp_ns=int(stamp*1e9),
            frame_id=FRAME, obstacle_frame_id=FRAME, map_id=1,
            speed_mps=self.scene['speed_mps'], requested_speed_mps=self.scene['requested_speed_mps'],
            measured_curvature=self.scene['measured_curvature'],
            braking_result=copy.deepcopy(self.scene['braking_result']))
        self.bridge.safety_latch_event = event
        self.bridge.safety_latched = True
        self.bridge.last_sent_angle = math.atan(self.scene['measured_curvature']*self.bridge.cfg['wheelbase'])
        self.show_obstacles = True
        self.phase = 'latched'
        assert self.pump(.4, lambda: not self.tracker.active and self.tracker.safety_status
            and self.tracker.safety_status.get('emergency_latched')), 'Tracker did not receive the seeded latch through DDS'
        return event

    def call(self, client):
        assert self.pump(1., client.service_is_ready), 'Private integration service unavailable'
        future = client.call_async(Trigger.Request())
        assert self.pump(2., future.done), 'Private integration service timed out'
        return future.result()

    def result(self):
        return dict(port=self.port, longitudinal_mode=self.longitudinal_mode, tracker_active=self.tracker.active,
            final_plan_target_mps=self.target,
            tracker_state=self.tracker.recovery_state, latch=self.bridge.safety_latched,
            recovery_count=self.bridge.safety_recovery_count,
            last_recovery=self.bridge.last_safety_recovery,
            commands=self.samples, udp=self.packets, statuses=self.states, safety=self.safety_samples)

    def close(self):
        # Destruction may send stop packets, still only to our asserted sink.
        for node in (self.tracker, self.bridge, self.io):
            self.executor.remove_node(node)
            node.destroy_node()
        self.executor.shutdown()
        rclpy.shutdown()
        self.sink.close()


def run_case(name, scene, longitudinal_mode='velocity'):
    enabled = name != 'disabled_default_policy'
    case = Scenario(scene, enabled=enabled, target=30/3.6 if name == 'dangerous_cruise' else 1.,
        longitudinal_mode=longitudinal_mode,near_miss=name=='cleared_near_miss')
    try:
        case.boot()
        event=case.latch()
        if name=='cleared_near_miss':
            event['trigger']='CLEARANCE_ENVELOPE'
            event['braking_result'].update(clearance_m=1.2,safe_speed_limit_mps=0.)
            case.show_obstacles=False
        if name in ('explicit_start_after_stop', 'fresh_goal_after_stop'):
            assert case.call(case.stop_client).success
            case.phase = 'manual_stopped'
            case.pump(.4)
            assert not case.tracker.active and not case.tracker.recovery_armed
            assert case.bridge.safety_latched and case.bridge.safety_recovery_count == 0
            if name == 'explicit_start_after_stop':
                requested = case.call(case.start_client)
                assert requested.success, requested.message
                assert 'independently validated safety recovery' in requested.message
            else:
                case.route = copy.deepcopy(case.route)
                case.route.header.stamp = case.io.get_clock().now().to_msg()
                case.route_pub.publish(case.route)
                assert case.pump(1., lambda: case.tracker.recovery_armed), case.tracker.reason
            # New explicit intent can arm the check, but never activates the
            # vehicle before the bridge independently grants recovery.
            assert not case.tracker.active and case.bridge.safety_latched
            assert case.bridge.safety_recovery_count == 0
            case.phase = 'new_intent_queued'
            assert case.pump(3., lambda: case.bridge.safety_recovery_count == 1 and case.tracker.active), case.tracker.recovery_state
            case.phase = 'resumed'
            case.pump(.3)
            assert not case.bridge.safety_latched
            assert any(not s['active'] and s['stop'] and s['target_mps'] > 0
                for s in case.samples if s['phase'] == 'new_intent_queued')
            assert not any(s['active'] for s in case.samples if s['phase'] == 'manual_stopped')
        elif name in ('fresh_low_speed','cleared_near_miss'):
            assert case.pump(3., lambda: case.bridge.safety_recovery_count == 1 and case.tracker.active), case.tracker.recovery_state
            case.phase = 'resumed'
            # A subsequent planner update must not immediately exceed the
            # smaller speed whose held/event/probe curves were approved.
            case.target = 30/3.6
            case.pump(1.3)
            assert not case.bridge.safety_latched
            assert any(not s['active'] and s['stop'] and s['target_mps'] > 0 for s in case.samples if s['phase'] == 'latched')
            approved = case.bridge.last_safety_recovery['target_speed_mps']
            resumed = [s for s in case.samples if s['phase'] == 'resumed' and s['active']]
            assert resumed and max(s['target_mps'] for s in resumed) <= approved+1e-9
            assert max(s['target_mps'] for s in resumed) >= .95*approved, 'Acceleration never reached the ceiling under test'
            resumed_packets=[p for p in case.packets if p['phase']=='resumed']
            if longitudinal_mode=='acceleration':
                assert any(p['mode']==3 and p['acceleration_mps2']>0 and p['speed_kmh']==0 and p['brake']==0
                    for p in resumed_packets)
            else:
                assert any(p['mode']==2 and p['speed_kmh']>0 and p['brake']==0 for p in resumed_packets)
        elif name == 'manual_stop':
            assert case.call(case.stop_client).success
            case.phase = 'manual_stopped'
            case.pump(1.5)
            assert not case.tracker.active and not case.tracker.recovery_armed
            assert case.bridge.safety_latched and case.bridge.safety_recovery_count == 0
            assert not any(s['active'] for s in case.samples if s['phase'] == 'manual_stopped')
        elif name == 'dropped_inputs':
            case.publish_inputs = False
            case.pump(.7)
            denied = case.call(case.recover_client)
            assert not denied.success, denied.message
            case.pump(.5)
            assert not case.tracker.active and case.bridge.safety_latched
            assert case.bridge.safety_recovery_count == 0
        elif name == 'dangerous_cruise':
            case.pump(1.3)
            denied = case.call(case.recover_client)
            assert not denied.success and 'insufficient braking space' in denied.message, denied.message
            assert not case.tracker.active and case.bridge.safety_latched
            assert case.bridge.safety_recovery_count == 0
        else:
            case.pump(1.5)
            assert not case.tracker.auto_safety_recovery and not case.bridge.cfg['auto_safety_recovery']
            assert not case.tracker.active and case.bridge.safety_latched
            assert case.bridge.safety_recovery_count == 0
        # Every explicit stop/latch packet retains the original mode-1 full
        # brake contract, independently of the optional normal driving mode.
        assert any(p['mode']==1 and p['brake']==1 for p in case.packets if p['phase']=='latched')
        normal_mode=3 if longitudinal_mode=='acceleration' else 2
        for packet in case.packets:
            assert packet['mode'] in (1,normal_mode)
            assert packet['accel_pedal']==0
            if packet['mode']==1:
                assert packet['speed_kmh']==0 and packet['acceleration_mps2']==0 and packet['brake']==1
            else:
                assert packet['brake']==0
                if normal_mode==3:assert packet['speed_kmh']==0 and -1.<=packet['acceleration_mps2']<=1.
                else:assert packet['acceleration_mps2']==0
        value = case.result()
        value['passed'] = True
        if name in ('dropped_inputs', 'dangerous_cruise'):
            value['denial'] = denied.message
        return value
    except Exception as error:
        error.integration_state = case.result()
        raise
    finally:
        case.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'verification/conditional_recovery_ros_integration_20261101.json')
    parser.add_argument('--longitudinal-mode',choices=('velocity','acceleration'),default='velocity')
    args = parser.parse_args()
    # Set isolation only when executing, never when importing helpers/tests.
    # Deliberately not configurable: this tool cannot join MORAI domain 13.
    os.environ['ROS_DOMAIN_ID'] = '193'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    scene = json.loads((ROOT/'tests/fixtures/latch_corner_20261101.json').read_text())
    report = dict(domain=193, localhost_only=True, real_morai=False,longitudinal_mode=args.longitudinal_mode,
        fixture='tests/fixtures/latch_corner_20261101.json',
        limitations=['Seeded, retimed recorded latch; original moving emergency replay is a separate unit test.',
            'Synthetic stationary vehicle and straight local path; no MORAI dynamics, lane change or full route validation.'], cases={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in ('disabled_default_policy', 'fresh_low_speed', 'manual_stop',
                 'explicit_start_after_stop', 'fresh_goal_after_stop',
                 'dropped_inputs', 'dangerous_cruise','cleared_near_miss'):
        try:
            report['cases'][name] = run_case(name, scene,args.longitudinal_mode)
            print(name+': PASS', flush=True)
        except Exception as error:
            report['cases'][name] = dict(passed=False, error=repr(error),
                evidence=getattr(error, 'integration_state', None))
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            raise
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    print('Private ROS integration passed; result: '+str(args.output), flush=True)


if __name__ == '__main__':
    main()
