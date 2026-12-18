#!/usr/bin/env python3
"""Verify scan-time map placement and invalidation in isolated domain93."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

os.environ['ROS_DOMAIN_ID']='93'
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from rclpy.qos import QoSProfile,DurabilityPolicy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
from visualization_msgs.msg import Marker,MarkerArray

WS=Path(__file__).resolve().parents[1]


def stamp(header,ns):
    header.stamp.sec=ns//1000000000;header.stamp.nanosec=ns%1000000000


def main():
    rclpy.init(args=[]);n=rclpy.create_node('map_scene_probe')
    exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
    log=tempfile.TemporaryFile(mode='w+');proc=subprocess.Popen([str(exe),'--ros-args','-p','tracking_enabled:=false','-p','suppress_low_surfaces:=false'],stdout=log,stderr=subprocess.STDOUT)
    odom_pub=n.create_publisher(Odometry,'/localization/kinematic_state',10)
    state_pub=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10)
    object_pub=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
    seen={};q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',lambda m:seen.update(markers=m),q),
          n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(status=m.status[0].message),10)]
    base=n.get_clock().now().nanoseconds;pose_feed=True;valid=True;map_id=1
    def feed():
        now=n.get_clock().now().nanoseconds
        if pose_feed:
            s=CmdAndPoseVel();s.header.frame_id='mgeo_local';stamp(s.header,now)
            s.child_frame_id='base_link';s.status=CmdAndPoseVel.VALID;s.map_id=map_id;state_pub.publish(s)
            o=Odometry();o.header.frame_id='mgeo_local';stamp(o.header,now);o.child_frame_id='base_link'
            o.pose.pose.position.x=100.+2.*(now-base)/1e9;o.pose.pose.position.y=200.;o.pose.pose.position.z=3.
            o.pose.pose.orientation.z=o.pose.pose.orientation.w=math.sqrt(.5);odom_pub.publish(o)
        array=LidarObstacles();array.header.frame_id='base_link';stamp(array.header,now-80000000)
        array.valid=valid;array.status='OK' if valid else 'GROUND_UNCERTAIN'
        if valid:
            obj=LidarObstacle();obj.center.x=2.;obj.center.z=1.;obj.size.x=1.;obj.size.y=2.;obj.size.z=3.
            obj.support_points=[Point(x=2.+x,y=y,z=1.+z) for x in (-.5,.5) for y in (-1.,1.) for z in (-1.5,1.5)]
            array.objects=[obj]
        object_pub.publish(array)
    timer=n.create_timer(.02,feed)
    def wait(pred):
        end=time.monotonic()+8
        while time.monotonic()<end and not pred():
            assert proc.poll() is None,'Map scene executable exited'
            rclpy.spin_once(n,timeout_sec=.02)
        assert pred(),str(seen.get('status'))
    def boxes():
        return [m for m in seen.get('markers',MarkerArray()).markers if m.action==Marker.ADD and m.type==Marker.CUBE]
    result={}
    try:
        wait(lambda:bool(boxes()))
        box=boxes()[0];ns=box.header.stamp.sec*1000000000+box.header.stamp.nanosec
        expected_x=100.+2.*(ns-base)/1e9
        assert abs(box.pose.position.x-expected_x)<.005
        assert abs(box.pose.position.y-202.)<.005 and abs(box.pose.position.z-4.)<.005
        assert abs(box.pose.orientation.z)<1e-6
        assert abs(box.scale.x-2.)<1e-5 and abs(box.scale.y-1.)<1e-5 and abs(box.scale.z-3.)<1e-5
        valid=False
        wait(lambda:'LIDAR INVALID' in seen.get('status','') and not boxes())
        valid=True;wait(lambda:bool(boxes()))
        pose_feed=False
        wait(lambda:'VEHICLE STALE' in seen.get('status','') and not boxes())
        pose_feed=True;wait(lambda:bool(boxes()))
        map_id=2
        wait(lambda:'MAP CHANGED' in seen.get('status','') and not boxes())
        result={'domain':93,'synthetic_only':True,'scan_time_pose_interpolated':True,
                'position_and_heading_transformed':True,'observed_shape_refit_in_map_frame':True,
                'invalid_lidar_clears_boxes':True,'stale_vehicle_clears_boxes':True,
                'map_change_clears_boxes':True,'vehicle_commands_sent':False}
    finally:
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=3)
        timer.cancel();n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
        (WS/'verification/map_scene_test.log').write_text(output)
        if not result:print(output[-12000:])
        assert proc.returncode==0 and 'Traceback' not in output,output[-12000:]
    (WS/'verification/map_scene_test.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
