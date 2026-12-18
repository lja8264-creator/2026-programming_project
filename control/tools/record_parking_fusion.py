#!/usr/bin/env python3
"""Record native-clock camera, pose and detector evidence; no command outputs."""
import argparse
from pathlib import Path
import json
import hashlib
import time
import cv2
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seconds',type=float,default=120.)
    p.add_argument('--cameras',nargs='+',default=['left','right'])
    args=p.parse_args()
    if not 0<args.seconds<=600 or any(c not in ('left','right','rear_mount','front_original') for c in args.cameras):
        p.error('Bound duration to 600 seconds and exclude camera 5')
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((Path(__file__).resolve().parents[1]/'config/auto_parking.json').read_text())
    sensor=Path(config['sensor_file']).read_bytes()
    (args.output/'sensor.json').write_bytes(sensor)
    (args.output/'metadata.json').write_text(json.dumps(dict(sensor_file=config['sensor_file'],
        sensor_sha256=hashlib.sha256(sensor).hexdigest(),camera_reference_ground_plane=config.get('camera_reference_ground_plane'),
        pose_topic='/localization/source_kinematic_state',image_stamp_basis='MORAI_PACKET_SOURCE_EPOCH_SEC_NSEC',
        vehicle_commands=False),indent=2))
    rclpy.init();node=rclpy.create_node('parking_fusion_recorder');bridge=CvBridge()
    records=(args.output/'observations.jsonl').open('w');seen={};counts={};size=0
    def log(kind,data):
        records.write(json.dumps(dict(kind=kind,received_sec=node.get_clock().now().nanoseconds/1e9,data=data),allow_nan=False)+'\n')
    def pose(m):
        pos=m.pose.pose.position;q=m.pose.pose.orientation
        log('source_pose',dict(stamp_sec=m.header.stamp.sec+m.header.stamp.nanosec/1e9,
            frame=m.header.frame_id,child_frame=m.child_frame_id,position=[pos.x,pos.y,pos.z],
            quaternion=[q.x,q.y,q.z,q.w],speed_mps=m.twist.twist.linear.x))
    def image(name,m):
        nonlocal size
        stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9
        if stamp-seen.get(name,0)<.07:return
        seen[name]=stamp;filename=f'{name}_{m.header.stamp.sec}_{m.header.stamp.nanosec:09d}.jpg'
        ok,data=cv2.imencode('.jpg',bridge.imgmsg_to_cv2(m,'bgr8'),[cv2.IMWRITE_JPEG_QUALITY,92])
        if ok:
            (args.output/filename).write_bytes(data.tobytes());size+=len(data);counts[name]=counts.get(name,0)+1
            log('image',dict(camera=name,file=filename,stamp_sec=stamp));records.flush()
    node.create_subscription(Odometry,'/localization/source_kinematic_state',pose,100)
    for name in args.cameras:
        node.create_subscription(Image,f'/parking/camera/{name}/image_raw',lambda m,name=name:image(name,m),qos_profile_sensor_data)
    for topic in ('/parking/camera_timing','/parking/slots'):
        node.create_subscription(String,topic,lambda m,topic=topic:log(topic,json.loads(m.data)),20)
    started=time.monotonic()
    print('Recording synchronized real observations:',args.output,flush=True)
    try:
        while time.monotonic()-started<args.seconds and size<250*1024**2:
            rclpy.spin_once(node,timeout_sec=.1)
    except KeyboardInterrupt:pass
    finally:
        records.close();(args.output/'summary.json').write_text(json.dumps(dict(frames=counts,bytes=size,duration_sec=time.monotonic()-started),indent=2))
        node.destroy_node();rclpy.shutdown();print('Captured',counts,flush=True)


if __name__=='__main__':main()
