"""RViz compositor: semantic body estimates plus unchanged other LiDAR markers.

Display only. Never publishes canonical/perception obstacles or vehicle control.
When fusion is absent/stale the original obstacle display is restored.
"""
import copy
from collections import deque
import fcntl
import json
import math
import os
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import TrackedObstacles
from visualization_msgs.msg import Marker, MarkerArray

from .vehicle_shape import box_corners


def stamp_ns(stamp):
    return stamp.sec*1_000_000_000+stamp.nanosec


def body_markers(obj):
    """Estimated dashed envelope and actual returns have separate namespaces."""
    key = int(obj['camera_track_id']) if obj['camera_track_id'] is not None else int(obj['source_id'])
    base = Marker();base.header.frame_id = 'mgeo_local'
    base.header.stamp.sec, base.header.stamp.nanosec = divmod(int(obj['stamp_ns']), 1_000_000_000)
    base.id = key;base.action = Marker.ADD;base.pose.orientation.w = 1.
    base.lifetime.nanosec = 600_000_000
    fill = copy.deepcopy(base);fill.ns = 'camera_vehicle_estimated_body';fill.type = Marker.CUBE
    fill.pose.position.x, fill.pose.position.y, fill.pose.position.z = map(float, obj['center'])
    yaw = obj['yaw'];fill.pose.orientation.z = math.sin(yaw/2);fill.pose.orientation.w = math.cos(yaw/2)
    fill.scale.x, fill.scale.y, fill.scale.z = map(float, obj['size'])
    fill.color.r = .2;fill.color.g = .85;fill.color.b = .5;fill.color.a = .12
    line = copy.deepcopy(base);line.ns = 'camera_vehicle_inferred_edges';line.type = Marker.LINE_LIST
    line.scale.x = .055;line.color.r = .25;line.color.g = 1.;line.color.b = .35;line.color.a = .95
    corners = box_corners(np.asarray(obj['center']), np.asarray(obj['size']), yaw)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    for a, b in edges:
        length = np.linalg.norm(corners[b]-corners[a])
        for start in np.arange(0., length, .36):
            for distance in (start, min(start+.22, length)):
                p = corners[a]+(corners[b]-corners[a])*distance/max(length, .001)
                line.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
    observed = copy.deepcopy(base);observed.ns = 'camera_vehicle_observed_returns';observed.type = Marker.POINTS
    observed.scale.x = observed.scale.y = .075
    observed.color.g = 1.;observed.color.b = 1.;observed.color.a = 1.
    observed.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in obj['observed_points']]
    text = copy.deepcopy(base);text.ns = 'camera_vehicle_estimation_label';text.type = Marker.TEXT_VIEW_FACING
    text.pose.position.x, text.pose.position.y, text.pose.position.z = map(float, obj['center'])
    text.pose.position.z += obj['size'][2]/2+.55;text.scale.z = .4
    text.color.r = .7;text.color.g = 1.;text.color.b = .7;text.color.a = 1.
    length, width, height = obj['size']
    text.text = f'{obj["label"]} C{key} EST {length:.1f}x{width:.1f}x{height:.1f}m'
    if obj.get('shape_mode') == 'partial':
        # Do not draw a solid class-size body for sparse, never-seen vehicles.
        # The grey wire is the measured fragment only, not a small full car.
        line.ns = 'camera_vehicle_partial_extent'
        line.color.r = line.color.g = line.color.b = .7;line.color.a = .6
        text.text = f'{obj["label"]} C{key} PARTIAL {obj.get("unique_support_count", len(obj["observed_points"]))} pts\nbody size / heading unknown'
        text.color.r = .85;text.color.g = .9;text.color.b = 1.
        return [line, observed, text]
    if obj.get('shape_mode') == 'tracked_footprint':
        text.text = f'{obj["label"]} C{key} TRACKED footprint {length:.1f}x{width:.1f}m\nheight estimated'
    return [fill, line, observed, text]


class ObstacleDisplay(Node):
    def __init__(self):
        super().__init__('camera_lidar_obstacle_display')
        self.raw = {};self.raw_rx = 0.
        self.fused = [];self.fused_stamp = 0
        self.fusion_history = deque(maxlen=24)
        self.raw_stamp = 0
        self.canonical = deque(maxlen=3000)
        self.last_report = None
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(MarkerArray, '/map_scene/obstacles_display', latch)
        self.status_pub = self.create_publisher(String, '/map_scene/obstacles_display_status', 1)
        self.create_subscription(MarkerArray, '/map_scene/obstacles', self.on_raw, latch)
        self.create_subscription(String, '/perception/camera_lidar_objects', self.on_fused, 2)
        self.create_subscription(TrackedObstacles, '/perception/planning_obstacles', self.on_canonical, latch)
        self.create_timer(.1, self.publish)

    def on_raw(self, msg):
        self.raw_rx = time.monotonic()
        observed_stamps = [stamp_ns(marker.header.stamp) for marker in msg.markers if marker.action == Marker.ADD]
        if observed_stamps:
            self.raw_stamp = max(observed_stamps)
        for marker in msg.markers:
            key = (marker.ns, marker.id)
            if marker.action == Marker.DELETEALL:
                self.raw.clear()
                if not observed_stamps:
                    self.raw_stamp = 0
            elif marker.action == Marker.DELETE:
                self.raw.pop(key, None)
            elif marker.action == Marker.ADD:
                self.raw[key] = marker

    def on_fused(self, msg):
        try:
            result = json.loads(msg.data)
            self.fused = result.get('rviz_objects', []) if result.get('valid') else []
            self.fused_stamp = int(result.get('lidar_stamp_ns', 0))
            self.fused = [obj for obj in self.fused if obj['frame_id'] == 'mgeo_local'
                          and obj['stamp_ns'] == self.fused_stamp
                          and np.isfinite([*obj['center'], *obj['size'], obj['yaw']]).all()
                          and all(value > 0 for value in obj['size'])]
            if result.get('valid'):
                if self.fusion_history and self.fused_stamp < self.fusion_history[-1][0]:
                    self.fusion_history.clear()
                self.fusion_history.append((self.fused_stamp, self.fused))
            else:
                self.fusion_history.clear()
        except (TypeError, KeyError, ValueError):
            self.fused = [];self.fused_stamp = 0
            self.fusion_history.clear()

    def on_canonical(self, msg):
        if not msg.valid:
            return
        for obj in msg.objects:
            self.canonical.append((stamp_ns(obj.last_observed_stamp), obj.source_id, obj.id))

    def canonical_id(self, obj):
        # Canonical message timestamps are reconstructed from float seconds
        # in the legacy node; allow sub-microsecond rounding, not a new scan.
        matches = [(abs(stamp-obj['stamp_ns']), identifier) for stamp, source, identifier in self.canonical
                   if source == obj['source_id'] and abs(stamp-obj['stamp_ns']) <= 1000]
        return min(matches)[1] if matches else obj.get('canonical_track_id')

    def compose(self, now_ns):
        # The canonical/RViz node can trail raw LiDAR fusion by several scans.
        # Use the SAME source scan as its raw display, not the newest camera
        # estimate over an older orange box. This also resolves scan-local IDs.
        matching = [(abs(stamp-self.raw_stamp), stamp, objects) for stamp, objects in self.fusion_history
                    if abs(stamp-self.raw_stamp) <= 1000]
        _, selected_stamp, selected = min(matching, key=lambda item: item[0]) if matching else (0, 0, [])
        fresh = selected_stamp > 0 and 0 <= (now_ns-selected_stamp)/1e9 <= .9
        bodies = selected if fresh else []
        canonical_ids = {identifier for obj in bodies if (identifier := self.canonical_id(obj)) is not None}
        clear = Marker();clear.action = Marker.DELETEALL
        output = [clear];suppressed = 0
        raw = self.raw.values() if time.monotonic()-self.raw_rx <= 1.2 else []
        for marker in raw:
            replaced = marker.ns in ('tracked_obstacles', 'track_ids') and marker.id//10 in canonical_ids
            if not replaced and marker.ns == 'tracked_obstacles' and marker.type == Marker.CUBE:
                # Fallback only for same-stamp, nearly identical measured
                # centers; never hide adjacent vehicles using a broad radius.
                center = np.array([marker.pose.position.x, marker.pose.position.y, marker.pose.position.z])
                replaced = any(abs(stamp_ns(marker.header.stamp)-obj['stamp_ns']) <= 1000
                    and np.linalg.norm(center-np.asarray(obj['observed_center'])) < .35 for obj in bodies)
            if replaced:
                suppressed += 1
            else:
                output.append(copy.deepcopy(marker))
        for obj in bodies:
            output.extend(body_markers(obj))
        report = dict(estimated_vehicles=len(bodies), raw_markers=len(self.raw),
                      replaced_raw_markers=suppressed, fusion_fresh=bool(fresh and bodies),
                      raw_fallback=not bool(bodies), planning_unchanged=True,
                      raw_stamp_ns=self.raw_stamp, displayed_fusion_stamp_ns=selected_stamp if bodies else 0,
                      partial_vehicles=sum(obj.get('shape_mode') == 'partial' for obj in bodies),
                      tracked_footprints=sum(obj.get('shape_mode') == 'tracked_footprint' for obj in bodies))
        return MarkerArray(markers=output), report

    def publish(self):
        message, report = self.compose(self.get_clock().now().nanoseconds)
        self.pub.publish(message)
        self.status_pub.publish(String(data=json.dumps(report)))
        token = (report['estimated_vehicles'], report['raw_fallback'])
        if token != self.last_report:
            self.get_logger().info('RViz '+json.dumps(report))
            self.last_report = token


def main():
    # A current-session standalone compositor can survive a main-stack
    # restart. A per-domain singleton prevents two display publishers.
    lock = open('/tmp/morai_obstacle_display_'+os.environ.get('ROS_DOMAIN_ID', '0')+'.lock', 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('RViz obstacle compositor already running', flush=True)
        return
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.append(True))
    node = ObstacleDisplay()
    try:
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        clear = Marker();clear.action = Marker.DELETEALL
        node.pub.publish(MarkerArray(markers=[clear]))
        node.destroy_node();rclpy.shutdown();lock.close()


if __name__ == '__main__':
    main()
