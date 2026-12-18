#!/usr/bin/env python3
"""Capture one exact cloud with pose/TF evidence for later offline profiling.

Read-only subscriptions only. This tool performs no cloud decoding, detection,
profiling, parameter changes, or vehicle commands while the simulator runs.
"""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=4.)
    parser.add_argument('--name',default='cruise30_live_lidar')
    parser.add_argument('--domain',type=int,default=13)
    parser.add_argument('--output-dir',type=Path,default=root/'verification')
    args=parser.parse_args()
    if args.seconds<2.:parser.error('--seconds must allow at least2s for pose coverage')
    if Path(args.name).name!=args.name:parser.error('--name must be a filename prefix')
    os.environ['ROS_DOMAIN_ID']=str(args.domain)
    os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from rclpy.serialization import serialize_message
    from diagnostic_msgs.msg import DiagnosticArray
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from tf2_msgs.msg import TFMessage
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from rosidl_runtime_py.convert import message_to_ordereddict

    args.output_dir.mkdir(parents=True,exist_ok=True)
    output=args.output_dir/args.name
    rclpy.init(args=[]);node=rclpy.create_node('one_cloud_profile_evidence')
    started=time.monotonic();poses=deque(maxlen=1000);states=deque(maxlen=1000)
    transforms={};diagnostics={};cloud={}
    def timestamp(stamp):return int(stamp.sec)*10**9+int(stamp.nanosec)
    def odometry(msg):
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        poses.append(dict(stamp_ns=timestamp(msg.header.stamp),frame=msg.header.frame_id,
            child=msg.child_frame_id,position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w]))
    def state(msg):
        states.append(dict(stamp_ns=timestamp(msg.header.stamp),speed_mps=msg.twist.linear.x,status=int(msg.status)))
    def static_tf(msg):
        for transform in msg.transforms:transforms[transform.child_frame_id]=message_to_ordereddict(transform)
    def status(key,msg):diagnostics[key]=message_to_ordereddict(msg)
    def scan(msg):
        if cloud or time.monotonic()-started<1.:return
        cloud.update(cdr=serialize_message(msg),stamp_ns=timestamp(msg.header.stamp),
            frame=msg.header.frame_id,points=int(msg.width)*int(msg.height),
            receive_ros_ns=node.get_clock().now().nanoseconds,receive_unix=time.time())
    latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(PointCloud2,'/velodyne_points',scan,latest)
    node.create_subscription(Odometry,'/localization/kinematic_state',odometry,latest)
    node.create_subscription(CmdAndPoseVel,'/vehicle/state',state,latest)
    node.create_subscription(TFMessage,'/tf_static',static_tf,latch)
    node.create_subscription(DiagnosticArray,'/lidar/status',lambda msg:status('lidar',msg),latest)
    node.create_subscription(DiagnosticArray,'/map_scene/status',lambda msg:status('map',msg),latest)
    try:
        while rclpy.ok() and time.monotonic()-started<args.seconds:rclpy.spin_once(node,timeout_sec=.02)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        cdr=cloud.pop('cdr',None)
        if cdr is not None:output.with_suffix('.cdr').write_bytes(cdr)
        config=root/'src/morai_lidar_perception/config/lidar.yaml'
        report=dict(read_only=True,cloud=cloud,cdr_file=str(output.with_suffix('.cdr')) if cdr else None,
            odometry=list(poses),states=list(states),static_transforms=transforms,diagnostics=diagnostics,
            source_config_file=str(config),source_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            note='Exact serialized scan; static TF and surrounding poses captured independently. Source config hash is provenance, not a claim of queried runtime parameters. No cloud data decoded or heavy profiling performed.')
        # ROS diagnostic byte fields are represented as bytes by conversion.
        output.with_suffix('.json').write_text(json.dumps(report,indent=2,default=lambda value:list(value) if isinstance(value,(bytes,bytearray)) else str(value))+'\n')
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        print(json.dumps(dict(output=str(output),points=cloud.get('points'),poses=len(poses),states=len(states))),flush=True)


if __name__=='__main__':main()
