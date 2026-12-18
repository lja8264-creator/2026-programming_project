#!/usr/bin/env python3
"""Bounded read-only trace of actual motion, steering and speed constraints."""
import argparse,json,time,math
from pathlib import Path
import rclpy
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl,RoutePlan,LocalPlan
from nav_msgs.msg import Path as RosPath
from visualization_msgs.msg import MarkerArray


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=300.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 0<args.seconds<=600:parser.error('seconds must be in (0,600]')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=rclpy.create_node('record_lattice_control');latest={};subscriptions=[]
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    def state(m):
        p=m.pose.position;q=m.pose.orientation
        latest['state']=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,
            x=p.x,y=p.y,yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),speed_mps=m.twist.linear.x,status=m.status)
    def command(m):latest['command']=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,
        target_speed_mps=m.target_speed_mps,steering_rad=m.steering_tire_angle,stop=m.stop,active=m.active)
    subscriptions.append(node.create_subscription(CmdAndPoseVel,'/vehicle/state',state,qos))
    subscriptions.append(node.create_subscription(VehicleControl,'/vehicle/control_cmd',command,qos))
    def execution_path(m):latest['execution_path']=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,points=len(m.poses),received_at=time.time())
    def execution_plan(m):latest['execution_plan']=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,points=len(m.poses),valid=m.valid,blocked=m.blocked,status=m.status)
    def candidates(m):
        paths=[v for v in m.markers if v.ns=='lattice_candidates'and v.action==v.ADD]
        latest['candidate_display']=dict(received_at=time.time(),path_count=len(paths),blue_count=sum(v.color.b>.5 and v.color.r<.3 for v in paths))
    subscriptions.append(node.create_subscription(RosPath,'/planning/local_path',execution_path,qos))
    subscriptions.append(node.create_subscription(LocalPlan,'/planning/local_plan',execution_plan,qos))
    subscriptions.append(node.create_subscription(MarkerArray,'/planning/lattice_candidates',candidates,qos))
    for topic,key,fields in [('/navigation/controller_status','controller',['message','active','started','corner_speed_hold','corner_hold_context','speed_hold_ceiling_mps','speed_limit_sources','traffic_light_constraint']),
            ('/planning/execution_status','executor',['reason','active_path_valid','curve_speed_preview','road_curve_preview','selected_tracking_curve_preview','narrow_global','narrow_global_check','narrow_global_enabled']),
            ('/planning/selection_status','planner',['execution_state','selection_reason','target_speed_mps'])]:
        def update(m,key=key,fields=fields):
            try:
                d=json.loads(m.data);latest[key]={k:d.get(k)for k in fields}
            except ValueError:pass
        subscriptions.append(node.create_subscription(String,topic,update,qos))
    with args.output.open('a')as stream:
        def route(m):
            stream.write(json.dumps(dict(type='route',time=time.time(),stamp=[m.header.stamp.sec,m.header.stamp.nanosec],
                link_ids=list(m.link_ids),xy=[[p.pose.position.x,p.pose.position.y]for p in m.poses]))+'\n');stream.flush()
        subscriptions.append(node.create_subscription(RoutePlan,'/planning/route',route,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)))
        def sample():stream.write(json.dumps(dict(type='sample',time=time.time(),**latest))+'\n');stream.flush()
        timer=node.create_timer(.1,sample);end=time.monotonic()+args.seconds
        try:
            while rclpy.ok()and time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
        finally:
            node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
