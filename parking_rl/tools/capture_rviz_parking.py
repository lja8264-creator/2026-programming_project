#!/usr/bin/env python3
"""Read the exact parking MarkerArray consumed by RViz. Never commands vehicles."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from visualization_msgs.msg import MarkerArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles
from std_msgs.msg import String


def marker_dict(m):
    p=m.pose.position;q=m.pose.orientation
    return dict(frame=m.header.frame_id,stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,
                ns=m.ns,id=m.id,type=m.type,action=m.action,
                position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w],
                scale=[m.scale.x,m.scale.y,m.scale.z],color=[m.color.r,m.color.g,m.color.b,m.color.a],
                points=[[p.x,p.y,p.z] for p in m.points])


def inputs_ready(samples,counts,now,with_obstacles):
    """End collection on fresh, synchronized real input, not a fixed sleep."""
    state=samples.get('/vehicle/state',{});tel=samples.get('/vehicle/parking_telemetry',{})
    if not samples.get('/parking/paint_map'):return False
    if counts.get('/vehicle/state',0)<2 or counts.get('/vehicle/parking_telemetry',0)<2:return False
    if state.get('status')!=1 or state.get('map_id')!=1 or state.get('frame')!='mgeo_local':return False
    if abs(state.get('speed_mps',float('inf')))>.025:return False
    if tel.get('map_id')!=1 or tel.get('frame_id')!='mgeo_local' or tel.get('packet_length')!=245 or tel.get('gear') not in (1,2,4):return False
    stamps=[state.get('stamp',float('-inf')),tel.get('stamp_sec',float('-inf'))]
    if any(not 0<=now-t<=.2 for t in stamps) or abs(stamps[0]-stamps[1])>.1:return False
    if with_obstacles:
        obs=samples.get('/safety/current_obstacles',{})
        if not obs.get('valid') or not 0<=now-obs.get('stamp',float('-inf'))<=.2:return False
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seconds',type=float,default=5.)
    parser.add_argument('--output',default='rear_parking/reports/rviz_parking_snapshot.json')
    parser.add_argument('--with-obstacles',action='store_true',help='Capture validated canonical occupancy for target/path screening')
    parser.add_argument('--until-ready',action='store_true',help='Return as soon as required measured inputs are fresh; seconds is the timeout')
    a=parser.parse_args()
    rclpy.init();node=Node('rear_parking_rviz_reader');samples={};counts={};subs=[]
    def record(name,msg):
        counts[name]=counts.get(name,0)+1
        if isinstance(msg,MarkerArray):samples[name]=[marker_dict(m) for m in msg.markers]
        elif isinstance(msg,TrackedObstacles):
            from morai_common.occupancy import decode_occupancy
            now=node.get_clock().now().nanoseconds/1e9
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            try:
                objects,_=decode_occupancy(msg,now,'mgeo_local',1,max_age=.4)
                samples[name]=dict(valid=True,stamp=stamp,frame=msg.header.frame_id,map_id=msg.map_id,
                    objects=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in obj.items()} for obj in objects])
            except ValueError as exc:samples[name]=dict(valid=False,stamp=stamp,error=str(exc))
        elif isinstance(msg,String):
            try:samples[name]=json.loads(msg.data)
            except ValueError:pass
        else:
            p=msg.pose.position;q=msg.pose.orientation
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            samples[name]=dict(frame=msg.header.frame_id,status=msg.status,stamp=stamp,
                    age_s=node.get_clock().now().nanoseconds/1e9-stamp,
                    position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w],speed_mps=msg.twist.linear.x,map_id=msg.map_id)
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for name in ('/parking/paint_map','/map_scene/vehicle'):
        subs.append(node.create_subscription(MarkerArray,name,lambda m,name=name:record(name,m),latch))
    for name,typ in (('/vehicle/state',CmdAndPoseVel),('/vehicle/parking_telemetry',String),('/parking/mission_status',String)):
        subs.append(node.create_subscription(typ,name,lambda m,name=name:record(name,m),QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)))
    if a.with_obstacles:
        subs.append(node.create_subscription(TrackedObstacles,'/safety/current_obstacles',lambda m:record('/safety/current_obstacles',m),QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)))
    started=time.monotonic();deadline=started+a.seconds;ready=False
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.05)
        if a.until_ready and inputs_ready(samples,counts,node.get_clock().now().nanoseconds/1e9,a.with_obstacles):
            ready=True;break
    captured=node.get_clock().now().nanoseconds/1e9
    for key in ('/vehicle/state','/safety/current_obstacles'):
        if key in samples:samples[key]['age_s']=captured-samples[key]['stamp']
    report=dict(vehicle_commands_sent=False,captured_ros_s=captured,counts=counts,topics=samples,
                collection_seconds=time.monotonic()-started,until_ready=a.until_ready,ready=ready if a.until_ready else None)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=a.output,counts=counts,paint_groups=[dict(ns=m['ns'],points=len(m['points']),scale=m['scale']) for m in samples.get('/parking/paint_map',[])]),indent=2))
    node.destroy_node();rclpy.shutdown()
    if a.until_ready and not ready:raise SystemExit('Required fresh parking inputs did not arrive before capture timeout')


if __name__=='__main__':main()
