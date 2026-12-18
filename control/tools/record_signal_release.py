#!/usr/bin/env python3
"""Read-only synchronized evidence for signal permission and vehicle movement."""
import argparse
import json
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=45.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('record_signal_release')
    latest = {}; rows = []; images = []; previous = None
    bridge = CvBridge()

    def controller(message):
        nonlocal previous
        control = json.loads(message.data)
        traffic = control.get('traffic_light_constraint') or {}
        association = traffic.get('association') or {}
        classes = tuple(sorted({m['name'] for m in association.get('matches', [])}))
        key = (traffic.get('state'), classes, association.get('permission_reason'), control.get('active'))
        row = dict(wall=time.time(), message=control.get('message'), active=control.get('active'),
                   target_mps=control.get('active_target_speed_mps'), speed_mps=latest.get('speed'),
                   traffic=traffic, safety_reason=(control.get('safety') or {}).get('reason'))
        rows.append(row)
        if key != previous:
            print(json.dumps(dict(state=key, message=row['message'], speed_mps=row['speed_mps'])), flush=True)
            if 'image' in latest:
                image = latest['image']
                path = args.output.with_name(args.output.stem+f'_phase_{len(images):03d}.png')
                cv2.imwrite(str(path), bridge.imgmsg_to_cv2(image, 'bgr8'))
                images.append(dict(path=str(path), stamp=dict(sec=image.header.stamp.sec,
                    nanosec=image.header.stamp.nanosec), row_index=len(rows)-1))
            previous = key

    subscriptions = [
        node.create_subscription(Image, '/camera/image_raw', lambda m: latest.update(image=m), qos_profile_sensor_data),
        node.create_subscription(CmdAndPoseVel, '/vehicle/state', lambda m: latest.update(speed=m.twist.linear.x), 10),
        node.create_subscription(String, '/navigation/controller_status', controller, 10),
    ]
    try:
        end = time.monotonic()+args.seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
    finally:
        args.output.write_text(json.dumps(dict(read_only=True, rows=rows, images=images), indent=2))
        print(json.dumps(dict(output=str(args.output), samples=len(rows),
            max_speed_kmh=max((row['speed_mps'] or 0. for row in rows), default=0.)*3.6)), flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
