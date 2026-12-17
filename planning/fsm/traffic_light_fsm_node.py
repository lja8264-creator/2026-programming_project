"""Route/map/camera traffic FSM -> speed ceiling, never vehicle commands."""
import json
import math
import time
import socket
from dataclasses import asdict
from pathlib import Path
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_ros import TransformException
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan
from morai_common.occupancy import stamp_seconds
from .common import parameter, fresh_state, run
from .scan_obstacle_buffer import ScanObstacleBuffer
from .traffic_stop_map import TrafficStopMap, route_progress
from .traffic_signal_projection import CameraCalibration, associate_signal
from .traffic_light_fsm import TrafficLightFSM, TrafficFsmSettings
from .simulator_signal import parse_traffic_status, simulator_permission


from morai_common.road_speed import RoadSpeedClient


class TrafficLightFsmNode(Node):
    def __init__(self):
        super().__init__('traffic_light_fsm')
        self.frame = parameter(self, 'frame_id', 'mgeo_local')
        self.base = parameter(self, 'base_frame', 'base_link')
        self.camera_frame = parameter(self, 'camera_frame', 'camera_link')
        self.cruise = float(parameter(self, 'max_speed_kmh', 50.))/3.6
        self.road_speed=RoadSpeedClient(self,self.cruise*3.6)
        self.rear = float(parameter(self, 'rear', 1.))
        self.settings = TrafficFsmSettings(**{name: parameter(self, name, value) for name, value in asdict(TrafficFsmSettings()).items()})
        self.fsm = TrafficLightFSM(self.settings)
        self.signal_source=parameter(self,'signal_source','camera')
        if self.signal_source not in ('camera','simulator_udp'):raise ValueError('Invalid signal source')
        self.three_lamp_left=parameter(self,'simulator_three_lamp_left_on_green',False)
        self.simulator_status=None;self.simulator_status_rx=None;self.traffic_socket=None
        self.camera = CameraCalibration(tuple(parameter(self, 'camera_xyz_m', [3.589, .006, .444])),
            tuple(parameter(self, 'camera_rpy_deg', [0., 0., 0.])), int(parameter(self, 'camera_width', 640)),
            int(parameter(self, 'camera_height', 480)), float(parameter(self, 'camera_horizontal_fov_deg', 90.)))
        self.camera.validate()
        self.confidence = float(parameter(self, 'minimum_confidence', .5))
        self.height_uncertainty = float(parameter(self, 'signal_height_uncertainty_m', 1.5))
        self.left_on_green = bool(parameter(self, 'left_turn_on_green', False))
        # Confirmed left arrow survives detector arrow/green flicker this long.
        self.arrow_hold_s = float(parameter(self, 'left_arrow_hold_s', .60))
        if not math.isfinite(self.height_uncertainty) or not 0 <= self.height_uncertainty <= 1.5:
            raise ValueError('Invalid map signal altitude uncertainty')
        if not 0 < self.confidence < 1 or not 0 < self.cruise <= 60/3.6:raise ValueError('Invalid traffic settings')
        root = Path(parameter(self, 'map_path', ''))
        self.map = TrafficStopMap(*[json.loads((root/(key+'_set.json')).read_text()) for key in ('link', 'node', 'traffic_light')])
        self.state = None;self.rx = 0.;self.route = None;self.reference = None
        self.targets = [];self.index = 0;self.progress = None;self.route_error = None
        self.detections = None;self.detected_rx = 0.;self.last_detection_key = None
        self.last_arrow_go_at = None
        self.association = dict(reason='WAITING_FOR_DETECTIONS', matches=[])
        self.poses = ScanObstacleBuffer(self.frame, self.base)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.last_reported_state = None
        self.output = self.create_publisher(String, '/behavior/traffic_light_constraint', 1)
        self.create_subscription(RoutePlan, '/planning/route', self.on_route, qos)
        self.create_subscription(CmdAndPoseVel, '/vehicle/state', self.on_state, 10)
        self.create_subscription(Odometry, '/localization/kinematic_state', self.poses.add_pose, 50)
        self.create_subscription(String, '/camera/traffic_detections', self.on_detections, 1)
        if self.signal_source=='simulator_udp':
            port=parameter(self,'simulator_traffic_port',7502)
            if not 1<=port<=65535:raise ValueError('Invalid simulator traffic port')
            self.traffic_socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            try:self.traffic_socket.bind(('127.0.0.1',port))
            except OSError:
                self.traffic_socket.close();raise
            self.traffic_socket.setblocking(False)
            self.create_timer(.01,self.receive_simulator_status)
        self.create_timer(.05, self.tick)

    def on_state(self, msg):
        if self.state is not None and msg.map_id != self.state.map_id:
            self.route = None;self.targets = [];self.poses.clear();self.detections = None
            self.fsm = TrafficLightFSM(self.settings)
            self.simulator_status=None;self.simulator_status_rx=None
        self.state = msg;self.rx = time.monotonic()

    def on_route(self, msg):
        self.route = msg;self.reference = None;self.targets = [];self.index = 0;self.progress = None
        self.detections = None;self.last_detection_key = None;self.fsm = TrafficLightFSM(self.settings)
        self.route_error = None
        self.simulator_status=None;self.simulator_status_rx=None
        try:
            if msg.header.frame_id != self.frame or msg.map_id < 0:raise ValueError('Route frame/map mismatch')
            self.reference = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses], float)
            self.targets = self.map.route_targets(self.reference, msg.link_ids)
        except (ValueError, KeyError, IndexError) as error:self.route_error = str(error)

    def on_detections(self, msg):
        try:
            value = json.loads(msg.data)
            stamp = value['stamp'];key = (int(stamp['sec']), int(stamp['nanosec']))
            if key[0] <= 0 or not 0 <= key[1] < 10**9:raise ValueError('Invalid detection time')
            if self.detections is not None:
                old = self.detections['stamp']
                if key <= (old['sec'], old['nanosec']):return
            if value['frame_id'] != self.camera_frame or value['width'] != self.camera.width or value['height'] != self.camera.height:
                raise ValueError('Camera calibration/frame mismatch')
            if (not isinstance(value['detections'], list) or len(value['detections']) > 50
                    or not all(isinstance(x, dict) for x in value['detections'])):
                raise ValueError('Invalid traffic detections')
            self.detections = value;self.detected_rx = time.monotonic()
        except (ValueError, KeyError, TypeError):
            self.detections = None
            self.association = dict(reason='INVALID_DETECTIONS', matches=[])

    def receive_simulator_status(self):
        for _ in range(100):
            try:packet,peer=self.traffic_socket.recvfrom(4096)
            except BlockingIOError:break
            if peer[0]!='127.0.0.1':continue
            try:value=parse_traffic_status(packet)
            except (ValueError,UnicodeError):continue
            self.simulator_status=value
            self.simulator_status_rx=time.monotonic()
            self.simulator_status_stamp=self.get_clock().now().nanoseconds/1e9

    def observe_simulator_target(self,target,now):
        value=self.simulator_status
        if (value is None or self.simulator_status_rx is None
                or not 0<=time.monotonic()-self.simulator_status_rx<=self.settings.signal_timeout_s
                or not 0<=now-self.simulator_status_stamp<=self.settings.signal_timeout_s):
            self.association=dict(reason='SIMULATOR_SIGNAL_STALE',matches=[])
            self.fsm.observe('UNKNOWN',now,now);return
        if value['signal_id'] not in target.signal_ids:
            self.association=dict(reason='SIMULATOR_SIGNAL_ID_MISMATCH',matches=[],received_id=value['signal_id'])
            # An unrelated head is no new observation of our route signal.
            # Preserve its confirmation and original timestamp; update() still
            # expires that evidence after signal_timeout_s. Never renew a green
            # permission using another head's packets.
            return
        color,reason=simulator_permission(value,target.maneuver,self.three_lamp_left)
        self.association=dict(reason='MATCHED_SIMULATOR_SIGNAL',permission_reason=reason,
            source='simulator_udp',simulator_status=value.copy(),matches=[])
        self.fsm.observe(color,self.simulator_status_stamp,now,debounce_red=reason=='SIMULATOR_RED')

    def observe_target(self, target, now):
        if target.maneuver=='unknown':
            self.association=dict(reason='TERMINAL_ROUTE_MANEUVER_UNRESOLVED',matches=[])
            self.fsm.observe('UNKNOWN',now,now);return
        if self.signal_source=='simulator_udp':
            self.observe_simulator_target(target,now);return
        data = self.detections
        if data is None:return
        stamp = data['stamp'];key = (stamp['sec'], stamp['nanosec']);t = key[0]+key[1]/1e9
        if key == self.last_detection_key or not 0 <= now-t <= self.settings.signal_timeout_s:
            return
        if time.monotonic()-self.detected_rx > self.settings.signal_timeout_s:return
        if any(a < t < b for a, b in self.poses.gaps):return
        try:
            tf = self.poses.buffer.lookup_transform(self.frame, self.base, Time(seconds=key[0], nanoseconds=key[1]))
        except TransformException:
            if abs(now-t) <= .15:
                tf = self.poses.buffer.lookup_transform(self.frame, self.base, Time())
            else:
                raise
        p = tf.transform.translation;q = tf.transform.rotation
        color, self.association = associate_signal(data['detections'], target.signal_ids, self.map.all_signals,
            self.camera, np.array([p.x, p.y, p.z]), [q.x, q.y, q.z, q.w], target.maneuver, self.confidence, self.height_uncertainty,
            left_on_green=self.left_on_green)
        perm = self.association.get('permission_reason')
        obs_cls = set(self.association.get('observed_classes', []))
        if color == 'GO' and perm == 'LEFT_ARROW_CONFIRMED':
            self.last_arrow_go_at = t
        elif obs_cls & {'red', 'yellow', 'red_yellow'}:
            self.last_arrow_go_at = None
        # Hold confirmed green/left-arrow across brief 1-3 frame YOLO arrow/detection flickers
        # as long as no red/yellow lamp is lit.
        if color == 'UNKNOWN' and self.fsm.green_ready and self.fsm.color == 'GO':
            self.last_detection_key = key
            return
        if (color == 'STOP' and perm == 'WAIT_LEFT_ARROW' and not (obs_cls & {'red', 'yellow', 'red_yellow'})
                and self.last_arrow_go_at is not None and 0. <= t-self.last_arrow_go_at <= self.arrow_hold_s):
            color = 'GO'
            self.association = dict(self.association, permission_reason='LEFT_ARROW_HELD')
        self.fsm.observe(color, t, now, debounce_red=(color == 'STOP'));self.last_detection_key = key

    def tick(self):
        if self.road_speed.enabled:self.cruise=self.road_speed.speed(self.state)/3.6
        now = self.get_clock().now().nanoseconds/1e9
        route_stamp = [] if self.route is None else [self.route.header.stamp.sec, self.route.header.stamp.nanosec]
        payload = dict(stamp=now, frame_id=self.frame, map_id=self.route.map_id if self.route else -1,
            route_stamp=route_stamp, state_stamp=stamp_seconds(self.state.header.stamp) if self.state else 0.,
            input_valid=False, state='WAIT_INPUT', speed_limit_mps=0., stop=True,signal_source=self.signal_source)
        try:
            pose = fresh_state(self, self.state, self.rx, self.frame)
            if self.route is None or self.reference is None or self.route_error:
                raise ValueError(self.route_error or 'WAIT_ROUTE')
            if self.state.map_id != self.route.map_id:raise ValueError('Route map changed')
            initial_progress = self.progress is None
            self.progress = route_progress(self.reference, pose, self.progress)
            if initial_progress:
                # A restarted behavior node must not demand a stop at a line
                # the whole vehicle had already passed before it started.
                while (self.index < len(self.targets) and
                       self.progress > self.targets[self.index].station_m+self.rear+1.):
                    self.index += 1
            while self.index < len(self.targets):
                target = self.targets[self.index]
                if self.fsm.crossing and self.progress > target.station_m+self.rear+1.:
                    self.index += 1;self.fsm.set_target(None);continue
                break
            if self.index >= len(self.targets):
                result = dict(state='CRUISE', speed_limit_mps=self.cruise, stop=False)
            else:
                target = self.targets[self.index]
                changed = self.fsm.target != target.key
                self.fsm.set_target(target.key)
                if changed:
                    self.last_detection_key = None
                    self.last_arrow_go_at = None
                try:self.observe_target(target, now)
                except (ValueError, TransformException) as error:
                    self.association = dict(reason='WAIT_SCAN_POSE: '+str(error), matches=[])
                distance = target.station_m-self.progress
                result = self.fsm.update(distance, pose[3], now, self.cruise)
                result.update(target=asdict(target), distance_to_stop_line_m=distance,
                    signal=self.fsm.color, association=self.association)
            payload.update(result, input_valid=True)
        except (ValueError, KeyError, TypeError) as error:payload['reason'] = str(error)
        self.output.publish(String(data=json.dumps(payload, allow_nan=False)))
        association=payload.get('association',{})
        report_key=(payload['state'],payload.get('target',{}).get('key'),
            tuple(association.get('observed_classes',[])),association.get('permission_reason'),payload.get('reason'))
        if report_key != self.last_reported_state:
            self.get_logger().info('TRAFFIC_FSM '+json.dumps(payload, allow_nan=False))
            self.last_reported_state = report_key


    def destroy_node(self):
        if self.traffic_socket is not None:self.traffic_socket.close()
        return super().destroy_node()


def main(args=None):run(TrafficLightFsmNode, args)

if __name__ == '__main__':main()
