#!/usr/bin/env python3
"""Read-only latency/deletion capture from the running scene; no commands."""
import os,time,json,collections,argparse
os.environ.setdefault('ROS_DOMAIN_ID','13')
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray,Marker
from vehicle_state_interface_msgs.msg import LidarObstacles
p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=20);p.add_argument('--output',default='verification/flicker_current.json');args=p.parse_args()
rclpy.init();n=rclpy.create_node('obstacle_latency_audit');states=collections.Counter();raw=[];dets=[];proc=[];deletes=collections.Counter();ids=set();latest={};started=time.monotonic()
def active():return time.monotonic()-started>3

def cloud(m):
    if active():raw.append(time.monotonic())
def obs(m):
    if active():dets.append((m.valid,m.status,len(m.objects)))
def scene(m):
    if active():states[m.status[0].message]+=1;latest.update({v.key:v.value for v in m.status[0].values})
def lidar(m):
    if active():proc.append({v.key:v.value for v in m.status[0].values})
def marks(m):
    if not active():return
    for x in m.markers:
        if x.action==Marker.DELETEALL:deletes['all']+=1
        elif x.action==Marker.DELETE:deletes['single']+=1
        elif x.type!=Marker.TEXT_VIEW_FACING:ids.add((x.ns,x.id,x.type))
subs=[n.create_subscription(PointCloud2,'/velodyne_points',cloud,rclpy.qos.qos_profile_sensor_data),n.create_subscription(LidarObstacles,'/perception/lidar_obstacles',obs,10),n.create_subscription(DiagnosticArray,'/map_scene/status',scene,10),n.create_subscription(DiagnosticArray,'/lidar/status',lidar,10),n.create_subscription(MarkerArray,'/map_scene/obstacles',marks,10)]
while time.monotonic()-started<args.seconds+3:rclpy.spin_once(n,timeout_sec=.02)
report={'sample_seconds':args.seconds,'states':dict(states),'raw_hz':len(raw)/args.seconds,'detection_hz':len(dets)/args.seconds,'max_raw_gap':max((b-a for a,b in zip(raw,raw[1:])),default=0),'detection_statuses':dict(collections.Counter(str(x) for x in dets)),'deletes':dict(deletes),'unique_shapes':len(ids),'latest_scene':latest,'last_lidar':proc[-1] if proc else {}}
print(json.dumps(report,indent=2));open(args.output,'w').write(json.dumps(report,indent=2));n.destroy_node();rclpy.shutdown()
