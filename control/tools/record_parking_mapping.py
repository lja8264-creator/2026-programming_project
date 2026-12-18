#!/usr/bin/env python3
"""Bounded read-only collection of camera images, pose and calibration context."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import time
import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--duration',type=float,default=180.)
parser.add_argument('--output')
args=parser.parse_args()
if not 0<args.duration<=600:raise SystemExit('Duration must be <=600 seconds')
root=Path(args.output) if args.output else Path(__file__).resolve().parents[1]/'verification'/('parking_mapping_'+datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S'))
root.mkdir(parents=True,exist_ok=False)
rclpy.init();node=rclpy.create_node('parking_mapping_recorder');bridge=CvBridge();seen={};counts={};records=(root/'observations.jsonl').open('w');written=0
started=time.monotonic();last_report=started

def log(kind,data):
 records.write(json.dumps(dict(kind=kind,received_sec=node.get_clock().now().nanoseconds/1e9,data=data),allow_nan=False)+'\n')

def state(msg):
 now=time.monotonic()
 if now-seen.get('state',0)<.1:return
 seen['state']=now;p=msg.pose.position;q=msg.pose.orientation
 log('vehicle_state',dict(stamp_sec=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,frame=msg.header.frame_id,map_id=msg.map_id,status=msg.status,position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w],speed_mps=msg.twist.linear.x))

def camera(name,msg):
 global written
 now=time.monotonic()
 if now-seen.get(name,0)<.5:return
 seen[name]=now
 try:
  image=bridge.imgmsg_to_cv2(msg,'bgr8');stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
  filename=f'{name}_{msg.header.stamp.sec}_{msg.header.stamp.nanosec:09d}.jpg'
  ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80])
  if ok:
   (root/filename).write_bytes(encoded.tobytes());written+=len(encoded);counts[name]=counts.get(name,0)+1
   log('image',dict(camera=name,file=filename,stamp_sec=stamp,frame=msg.header.frame_id))
 except Exception as error:log('image_error',str(error))

node.create_subscription(CmdAndPoseVel,'/vehicle/state',state,10)
for name in ('front_original','front','right','left','rear_mount'):
 node.create_subscription(Image,f'/parking/camera/{name}/image_raw',lambda m,name=name:camera(name,m),qos_profile_sensor_data)
for topic in ('/parking/slots','/parking/mission_status'):
 node.create_subscription(String,topic,lambda m,topic=topic:log(topic,json.loads(m.data)),1)
print('Recording read-only parking observations:',root,flush=True)
try:
 while time.monotonic()-started<args.duration and written<250*1024*1024:
  rclpy.spin_once(node,timeout_sec=.1)
  if time.monotonic()-last_report>=5:
   records.flush();print('frames',counts,'MB',round(written/1024**2,1),flush=True);last_report=time.monotonic()
except KeyboardInterrupt:pass
finally:
 records.close();(root/'summary.json').write_text(json.dumps(dict(frames=counts,bytes=written,duration_sec=time.monotonic()-started),indent=2))
 node.destroy_node();rclpy.shutdown()
