"""Independent controller and watchdog actuator for a simulator-only lane trial."""
import json
import math
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, LidarObstacles, VehicleControl

from morai_vehicle_interface.vehicle_command_bridge import control_packet
from .tunnel_core import TrialConfig, evaluate, require_fresh, stamp_seconds


class Inputs(Node):
    def __init__(self, name):
        super().__init__(name)
        self.cfg = TrialConfig(speed_kmh=self.declare_parameter('speed_kmh', 40.).value)
        self.cfg.validate()
        self.lane = self.lidar = self.state = None
        self.receipts = {}
        self.create_subscription(String, '/perception/lane_detection', self.on_lane, 1)
        self.create_subscription(LidarObstacles, '/perception/lidar_obstacles', self.on_lidar, 1)
        self.create_subscription(CmdAndPoseVel, '/vehicle/state', self.on_state, 1)

    def on_lane(self, msg):
        try:
            self.lane = json.loads(msg.data)
        except (ValueError, TypeError):
            self.lane = None
        self.receipts['lane'] = time.monotonic()

    def on_lidar(self, msg):
        self.lidar = msg; self.receipts['lidar'] = time.monotonic()

    def on_state(self, msg):
        self.state = msg; self.receipts['state'] = time.monotonic()

    def assessment(self, angle=None):
        for key, limit in [('lane', .3), ('lidar', .4), ('state', .3)]:
            if not 0 <= time.monotonic()-self.receipts.get(key, -1e9) <= limit:
                return dict(ready=False, reason=key.upper()+'_RECEIPT_STALE', angle=0., speed_mps=0.)
        return evaluate(self.lane, self.lidar, self.state,
                        self.get_clock().now().nanoseconds/1e9, self.cfg, angle_override=angle)


class TunnelController(Inputs):
    def __init__(self):
        super().__init__('tunnel_lane_controller')
        self.max_distance = self.declare_parameter('max_distance_m', 150.).value
        self.max_duration = self.declare_parameter('max_duration_s', 30.).value
        if not (0 < self.max_distance <= 150 and 0 < self.max_duration <= 30):
            raise ValueError('Invalid bounded trial length')
        self.show = self.declare_parameter('show_window', True).value
        self.pub = self.create_publisher(VehicleControl, '/tunnel_test/control_cmd', 1)
        self.diag = self.create_publisher(String, '/tunnel_test/status', 10)
        self.create_service(Trigger, '/tunnel_test/start', self.start_service)
        self.create_service(Trigger, '/tunnel_test/stop', self.stop_service)
        self.active = False; self.reason = 'DISARMED'; self.distance = 0.
        self.started = 0.; self.previous_time = time.monotonic()
        self.angle = self.target = 0.; self.stable = 0; self.last_camera_stamp = None
        self.active_map = None; self.last_lateral = None
        self.actuator_status = {}
        self.actuator_rx = 0.
        self.create_subscription(String, '/tunnel_test/actuator_status', self.on_actuator, 1)
        self.create_timer(.05, self.tick)
        self.log = None
        log_path = self.declare_parameter('log_path', '').value
        if log_path:
            path = Path(log_path); path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open('a', buffering=1)
        if self.show:
            cv2.namedWindow('Tunnel trial - S start / SPACE stop / Q quit', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Tunnel trial - S start / SPACE stop / Q quit', 800, 350)

    def on_actuator(self, msg):
        try:self.actuator_status = json.loads(msg.data); self.actuator_rx = time.monotonic()
        except ValueError:self.actuator_status = {}

    def stop(self, reason):
        self.active = False; self.reason = reason; self.target = self.angle = 0.

    def start(self):
        check = self.assessment()
        if not check['ready'] or self.stable < 5:
            return False, 'Not ready: '+check['reason']+'; need five fresh lane frames'
        if abs(self.state.twist.linear.x) > .1:
            return False, 'Start requires a stopped vehicle'
        if (time.monotonic()-self.actuator_rx > .3 or self.actuator_status.get('ready') is not True):
            return False, 'Actuator not ready'
        if self.actuator_status.get('drive_enabled') is not True:
            return False, 'PREVIEW ONLY: simulator command output is disabled'
        self.active = True; self.reason = 'RUNNING'; self.distance = 0.
        self.started = time.monotonic(); self.active_map = self.state.map_id
        self.last_lateral = check['lateral_m']; self.target = 0.
        return True, 'Camera + LiDAR trial started; global routes disconnected'

    def start_service(self, req, response):
        response.success, response.message = self.start(); return response

    def stop_service(self, req, response):
        self.stop('MANUAL_STOP'); response.success = True; response.message = 'Stopped'; return response

    def tick(self):
        mono = time.monotonic(); dt = min(.1, max(0., mono-self.previous_time)); self.previous_time = mono
        check = self.assessment(self.angle)
        source = check.get('camera_stamp')
        if source is not None and source != self.last_camera_stamp:
            self.stable = self.stable+1 if check['ready'] else 0
            self.last_camera_stamp = source
        if not check['ready']:self.stable = 0
        if self.active:
            self.distance += max(0., self.state.twist.linear.x)*dt if self.state is not None else 0.
            if not check['ready']:self.stop(check['reason'])
            elif self.state.map_id != self.active_map:self.stop('SIM_SCENE_CHANGED')
            elif self.distance >= self.max_distance or mono-self.started >= self.max_duration:self.stop('TRIAL_FINISHED')
            elif time.monotonic()-self.actuator_rx > .3 or not self.actuator_status.get('ready'):
                self.stop('ACTUATOR_STOP')
            elif self.last_lateral is not None and abs(check['lateral_m']-self.last_lateral) > .3:
                self.stop('LANE_JUMP')
            else:
                self.last_lateral = check['lateral_m']
                change = math.radians(12)*dt
                self.angle += float(np.clip(check['angle']-self.angle, -change, change))
                self.target = min(check['speed_mps'], self.target+1.*dt)
        command = VehicleControl(); command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = 'base_link'; command.map_id = self.state.map_id if self.state is not None else -1
        command.active = self.active; command.stop = not self.active
        command.target_speed_mps = self.target if self.active else 0.
        command.steering_tire_angle = self.angle if self.active else 0.
        self.pub.publish(command)
        status = dict(check, mode='CAMERA_LIDAR_ONLY', global_path_enabled=False, active=self.active,
                      reason=self.reason if self.active or self.reason != 'DISARMED' else check['reason'],
                      target_kmh=command.target_speed_mps*3.6, ceiling_kmh=self.cfg.speed_kmh,
                      distance_m=self.distance, elapsed_s=mono-self.started if self.started else 0.,
                      angle_deg=math.degrees(command.steering_tire_angle), ready_frames=self.stable)
        status['stamp_s'] = self.get_clock().now().nanoseconds/1e9
        self.diag.publish(String(data=json.dumps(status)))
        if self.log:self.log.write(json.dumps(status)+'\n')
        if self.show:self.display(status)

    def display(self, status):
        canvas = np.zeros((350, 800, 3), np.uint8)
        color = (0, 220, 0) if status['ready'] else (0, 180, 255)
        lines = ['CAMERA + LiDAR ONLY | GLOBAL PATH OFF',
                 ('RUNNING' if self.active else 'STOPPED')+' | '+status['reason'],
                 f"Target {status['target_kmh']:.1f} / {self.cfg.speed_kmh:.0f} km/h | actual {status.get('measured_speed_mps', 0)*3.6:.1f}",
                 f"Distance {self.distance:.1f} / {self.max_distance:.0f} m | {status['elapsed_s']:.1f} s",
                 f"Lane offset {status.get('lateral_m', 0):+.2f} m | steer {status['angle_deg']:+.2f} deg",
                 f"LiDAR clearance {status.get('clearance_m')} m | fresh lane frames {self.stable}",
                 'CLICK THIS WINDOW: S start | SPACE stop | Q quit']
        for i, line in enumerate(lines):cv2.putText(canvas, line, (15, 33+i*43), cv2.FONT_HERSHEY_SIMPLEX, .61, color if i<2 else (230,230,230), 1, cv2.LINE_AA)
        name = 'Tunnel trial - S start / SPACE stop / Q quit'; cv2.imshow(name, canvas)
        key = cv2.waitKey(1)&255
        if key == ord('s'):
            ok, message = self.start()
            if not ok:self.reason = message; self.get_logger().warning(message)
        elif key == ord(' '):self.stop('MANUAL_STOP')
        elif key in (ord('q'), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)<1:
            self.stop('CLOSED'); self.context.try_shutdown()

    def destroy_node(self):
        self.stop('SHUTDOWN')
        if self.log:self.log.close()
        if self.show:cv2.destroyAllWindows()
        return super().destroy_node()


class TunnelActuator(Inputs):
    """Separate process: stale/crashed controller cannot leave a velocity intent live."""
    def __init__(self):
        super().__init__('tunnel_watchdog_actuator')
        self.drive = self.declare_parameter('drive_enabled', False).value
        host = self.declare_parameter('sim_ip', '127.0.0.1').value
        port = self.declare_parameter('command_port', 9093).value
        if host != '127.0.0.1' or not 1 <= port <= 65535:
            raise ValueError('This trial supports the local simulator only')
        self.address = (host, port); self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command = None; self.command_rx = 0.; self.layout = None
        self.fault_latched = False; self.motion_session = False
        self.last_speed = 0.; self.last_time = time.monotonic()
        self.create_subscription(VehicleControl, '/tunnel_test/control_cmd', self.on_command, 1)
        self.diag = self.create_publisher(String, '/tunnel_test/actuator_status', 10)
        self.create_timer(.05, self.tick)

    def on_state(self, msg):
        super().on_state(msg)
        if msg.status == 1 and msg.status_packet_length in (181,245):self.layout = msg.status_packet_length

    def on_command(self, msg):
        self.command = msg; self.command_rx = time.monotonic()

    def send(self, speed=0., angle=0., stop=True):
        if self.drive and self.layout in (181,245):
            self.socket.sendto(control_packet(speed, angle, stop, self.layout), self.address)

    def tick(self):
        mono = time.monotonic(); dt = min(.1, max(0., mono-self.last_time)); self.last_time = mono
        command = self.command; check = self.assessment(command.steering_tire_angle if command is not None else None)
        permitted = False
        reason = check['reason']
        try:
            if not check['ready']:raise ValueError(reason)
            if command is None or mono-self.command_rx > .15:raise ValueError('COMMAND_TIMEOUT')
            require_fresh(stamp_seconds(command.header.stamp), self.get_clock().now().nanoseconds/1e9, .15, 'COMMAND')
            if (self.count_publishers('/tunnel_test/control_cmd') != 1 or command.header.frame_id != 'base_link'
                    or command.map_id != self.state.map_id):raise ValueError('COMMAND_OWNER_OR_SCENE')
            speed, angle = command.target_speed_mps, command.steering_tire_angle
            if (not math.isfinite(speed) or not math.isfinite(angle) or not 0 <= speed <= check['speed_mps']+.01
                    or abs(angle) > math.radians(self.cfg.max_angle_deg)):
                raise ValueError('COMMAND_LIMIT')
            if command.active and not command.stop:
                if self.fault_latched:raise ValueError('ACTUATOR_LATCHED_RESTART_REQUIRED')
                speed = min(speed, self.last_speed+1.*dt)
                self.send(speed, angle, False); self.last_speed = speed; permitted = True
                self.motion_session = True; reason = 'DRIVING'
            else:
                reason = 'DISARMED'; self.motion_session = False
                if abs(self.state.twist.linear.x)<.1:self.fault_latched = False
        except (ValueError, OSError) as error:reason = str(error)
        if not permitted and self.motion_session:self.fault_latched = True
        if not permitted:self.send(); self.last_speed = 0.
        self.diag.publish(String(data=json.dumps(dict(ready=check['ready'] and not self.fault_latched and reason in ('DISARMED','DRIVING'), reason=reason,
                  sending_motion=permitted and self.drive, drive_enabled=self.drive,
                  target_kmh=self.last_speed*3.6, input_reason=check['reason']))))

    def destroy_node(self):
        try:
            for _ in range(5):self.send()
        finally:self.socket.close()
        return super().destroy_node()


def run(kind, args=None):
    rclpy.init(args=args); node = None
    try:
        node = kind(); rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


def controller_main(args=None):run(TunnelController, args)
def actuator_main(args=None):run(TunnelActuator, args)
