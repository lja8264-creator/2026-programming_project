#!/usr/bin/env python3
"""Read existing ROS topics only. Does not bind MORAI UDP or send commands."""
import argparse
import json
import os
from pathlib import Path
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import CmdAndPoseVel


def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=8.)
    p.add_argument('--output',default='rear_parking/reports/live_interfaces.json');a=p.parse_args()
    rclpy.init();node=Node('rear_parking_read_only_inspector');samples={};counts={}
    def record(name,msg):
        counts[name]=counts.get(name,0)+1
        if isinstance(msg,String):
            try:samples[name]=json.loads(msg.data)
            except ValueError:samples[name]={'unparsed':True}
        else:
            pose=msg.pose.pose if isinstance(msg,Odometry) else msg.pose
            twist=msg.twist.twist if isinstance(msg,Odometry) else msg.twist
            samples[name]=dict(stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
                    age_s=node.get_clock().now().nanoseconds/1e9-(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9),
                    frame=msg.header.frame_id,pose=[pose.position.x,pose.position.y,pose.position.z],
                    quaternion=[pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w],
                    speed_mps=twist.linear.x,status=getattr(msg,'status',None),
                    status_packet_length=getattr(msg,'status_packet_length',None))
    subscriptions=[]
    for name,typ in [('/vehicle/state',CmdAndPoseVel),('/vehicle/parking_telemetry',String),
                     ('/localization/source_kinematic_state',Odometry),('/parking/slots',String)]:
        subscriptions.append(node.create_subscription(typ,name,lambda msg,name=name:record(name,msg),10))
    deadline=time.monotonic()+a.seconds
    while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.1)
    report=dict(ros_domain=os.getenv('ROS_DOMAIN_ID','0'),duration_s=a.seconds,
                counts=counts,latest=samples,topics=node.get_topic_names_and_types(),vehicle_commands_sent=False)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(counts=counts,telemetry=samples.get('/vehicle/parking_telemetry'),output=a.output),indent=2))
    node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
