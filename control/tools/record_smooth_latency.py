#!/usr/bin/env python3
"""Read-only scan-age and stage-latency recorder; no publishers or services.

Example: python3 tools/record_smooth_latency.py --seconds 120 --name smooth_latency
Source timestamps are never changed. PointCloud2 data is not decoded or saved.
"""
import argparse
from collections import OrderedDict, defaultdict
import json
import math
import os
from pathlib import Path
import time


def stamp_ns(stamp):
    return int(stamp.sec) * 10**9 + int(stamp.nanosec)


def diagnostic_level(value):
    # ROS DiagnosticStatus uses a byte/char field on this Python binding.
    return value[0] if isinstance(value, (bytes, bytearray)) and len(value) == 1 else int(value)


def diagnostic_value(value):
    if value in ('True', 'False'):return value == 'True'
    if value == 'None':return None
    try:
        number = float(value)
        return number if math.isfinite(number) else value
    except ValueError:return value


class LatencyHistory:
    """Bounded timestamp matching plus lightweight aggregate measurements."""
    def __init__(self, limit=256):
        self.limit = limit
        self.latest = {}
        self.last_valid = {}
        self.last_valid_stamp = {}
        self.first_received = defaultdict(OrderedDict)
        self.counts = defaultdict(int)
        self.samples = defaultdict(lambda: defaultdict(list))

    def receive(self, key, stamp, monotonic, ros_now, metadata=None):
        previous = self.latest.get(key)
        row = dict(topic=key, receive_monotonic_s=monotonic, receive_ros_s=ros_now,
                   stamp_ns=stamp, stamp_s=stamp / 1e9 if stamp else None,
                   stamp_age_s=ros_now - stamp / 1e9 if stamp else None,
                   receive_gap_s=monotonic - previous['receive_monotonic_s'] if previous else None,
                   stamp_gap_s=(stamp - previous['stamp_ns']) / 1e9 if previous and stamp and previous['stamp_ns'] else None)
        row.update(metadata or {})
        cache = self.first_received[key]
        row['first_receive_for_stamp'] = bool(stamp and stamp not in cache)
        if row['first_receive_for_stamp']:
            cache[stamp] = monotonic
            while len(cache) > self.limit:cache.popitem(last=False)
        # Match the original scan time, never merely the latest upstream frame.
        row['matched_upstream_receive_delay_s'] = {
            upstream: monotonic - history[stamp]
            for upstream, history in self.first_received.items()
            if upstream != key and stamp and stamp in history
            and upstream in {'detector': ('cloud',), 'canonical': ('cloud', 'detector'),
                            'current': ('cloud', 'detector', 'canonical')}.get(key, ())}
        self.latest[key] = row; self.counts[key] += 1
        for field in ('stamp_age_s', 'receive_gap_s', 'stamp_gap_s'):
            if row[field] is not None:self.samples[key][field].append(row[field])
        # Invalid heartbeat timestamps must not make delivery look fresh.
        # Track valid source scans separately, including gaps between new scans.
        if row.get('valid') is not None:
            label='valid' if row['valid'] else 'invalid'
            if row['stamp_age_s'] is not None:self.samples[key][label+'_stamp_age_s'].append(row['stamp_age_s'])
            if row['valid'] and stamp and stamp>self.last_valid_stamp.get(key,0):
                previous_valid=self.last_valid.get(key)
                if previous_valid is not None:self.samples[key]['valid_scan_receive_gap_s'].append(monotonic-previous_valid)
                self.last_valid[key]=monotonic
                self.last_valid_stamp[key]=stamp
        for upstream, delay in row['matched_upstream_receive_delay_s'].items():
            self.samples[key]['matched_' + upstream + '_delay_s'].append(delay)
        return row

    def snapshot(self, monotonic, ros_now):
        return {key: dict(receive_age_s=monotonic - row['receive_monotonic_s'],
                          stamp_age_s=ros_now - row['stamp_ns'] / 1e9 if row['stamp_ns'] else None,
                          stamp_ns=row['stamp_ns'], valid=row.get('valid'), status=row.get('status'),
                          diagnostics=row.get('diagnostics')) for key, row in self.latest.items()}

    def summary(self):
        result = {}
        for key, fields in self.samples.items():
            result[key] = dict(messages=self.counts[key], metrics={})
            for field, values in fields.items():
                ordered = sorted(values)
                def percentile(fraction):return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]
                result[key]['metrics'][field] = dict(min=min(values), median=percentile(.5),
                    p95=percentile(.95), max=max(values), over_half_second=sum(value > .5 for value in values))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=120.)
    parser.add_argument('--name', default='smooth_latency')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'verification')
    parser.add_argument('--domain', type=int, default=13)
    parser.add_argument('--snapshot-period', type=float, default=.2)
    args = parser.parse_args()
    if args.seconds <= 0 or args.snapshot_period <= 0:parser.error('durations must be positive')
    if Path(args.name).name != args.name:parser.error('--name must be a filename prefix')
    os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel, LidarObstacles, TrackedObstacles

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (args.name + '.jsonl')
    summary_path = args.output_dir / (args.name + '_summary.json')
    rclpy.init(args=[]); node = rclpy.create_node('smooth_latency_recorder')
    history = LatencyHistory(); started = time.monotonic(); flushed = started
    stream = output.open('w', buffering=1024 * 1024)
    def write(kind, row):
        stream.write(json.dumps(dict(kind=kind, elapsed_s=time.monotonic() - started,
                                    wall=time.time(), **row), allow_nan=False) + '\n')
    def receive(key, msg):
        monotonic = time.monotonic(); ros_now = node.get_clock().now().nanoseconds / 1e9
        stamp = stamp_ns(msg.header.stamp) if hasattr(msg, 'header') else 0
        metadata = {}
        if isinstance(msg, DiagnosticArray):
            metadata['diagnostics'] = [dict(name=item.name, level=diagnostic_level(item.level), message=item.message,
                values={value.key: diagnostic_value(value.value) for value in item.values}) for item in msg.status]
        elif isinstance(msg, String):
            try:payload = json.loads(msg.data)
            except ValueError:payload = dict(message=msg.data)
            if isinstance(payload, dict):
                metadata['status'] = {field: payload[field] for field in (
                    'message', 'active', 'data_hold', 'obstacle_wait', 'last_stop_reason',
                    'reason', 'input_valid', 'emergency', 'emergency_latched', 'sensor_age_s',
                    'state_stamp_s', 'stamp_s', 'processing_ms', 'candidate_age_s',
                    'active_path_valid', 'search_status', 'retained_while_replanning',
                    'active_target_speed_mps','last_emitted_steer','corner_speed_hold','corner_hold_context',
                    'status','kernel_dropped_packets','metadata_errors','expired_scans','superseded_scans',
                    'scans','receive_buffer_bytes','assembly','timestamp_basis','scan_age_s',
                    'source_stamp_s','published_at_s','source_age_s','bridge_processing_ms',
                    'raw_callback_to_publish_ms','source') if field in payload}
        else:
            metadata.update(frame_id=msg.header.frame_id)
            if hasattr(msg, 'valid'):metadata.update(valid=bool(msg.valid), status=msg.status, objects=len(msg.objects))
            if isinstance(msg, PointCloud2):metadata.update(points=int(msg.width) * int(msg.height), bytes=len(msg.data))
            if isinstance(msg, LidarObstacles):metadata.update(input_points=msg.input_point_count, filtered_points=msg.filtered_point_count)
            if isinstance(msg, CmdAndPoseVel):
                speed = float(msg.twist.linear.x)
                metadata.update(status=int(msg.status), speed_mps=speed if math.isfinite(speed) else None)
        write('receive', history.receive(key, stamp, monotonic, ros_now, metadata))
    latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    topics = [
        ('cloud', '/velodyne_points', PointCloud2),
        ('detector', '/perception/lidar_obstacles', LidarObstacles),
        ('canonical', '/perception/planning_obstacles', TrackedObstacles),
        ('current', '/safety/current_obstacles', TrackedObstacles),
        ('state', '/vehicle/state', CmdAndPoseVel),
        ('vehicle_diagnostics', '/vehicle/status', DiagnosticArray),
        ('lidar_diagnostics', '/lidar/status', DiagnosticArray),
        ('transport', '/lidar/transport_status', String),
        ('occupancy_timing', '/safety/occupancy_timing', String),
        ('map_diagnostics', '/map_scene/status', DiagnosticArray),
        ('controller', '/navigation/controller_status', String),
        ('execution', '/planning/execution_status', String),
        ('safety', '/safety/status', String)]
    for key, topic, kind in topics:
        node.create_subscription(kind, topic, lambda msg, key=key: receive(key, msg), latest)
    def snapshot():
        write('snapshot', dict(topics=history.snapshot(time.monotonic(), node.get_clock().now().nanoseconds / 1e9)))
    node.create_timer(args.snapshot_period, snapshot)
    write('metadata', dict(read_only=True, domain=args.domain, thresholds_modified=False,
        topics={key: topic for key, topic, _ in topics}, timestamp_matching='exact original header nanoseconds',
        note='All timing is observed at this subscriber; receive delay includes its scheduling. No cloud data decoded or saved.'))
    print(f'Read-only latency recording: {output}', flush=True)
    try:
        while rclpy.ok() and time.monotonic() - started < args.seconds:
            rclpy.spin_once(node, timeout_sec=.02)
            if time.monotonic() - flushed >= .25:
                stream.flush(); flushed = time.monotonic()
    except (KeyboardInterrupt, ExternalShutdownException):pass
    finally:
        summary = dict(read_only=True, elapsed_s=time.monotonic() - started, output=str(output), topics=history.summary())
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        stream.close(); node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        print(f'Latency summary: {summary_path}', flush=True)


if __name__ == '__main__':main()
