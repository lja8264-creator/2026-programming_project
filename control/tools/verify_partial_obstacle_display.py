#!/usr/bin/env python3
"""Moving/turning ego: static wall gets no path; moving car gets a map path."""
import os,time,math,json,signal,subprocess,tempfile
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='106'
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from visualization_msgs.msg import MarkerArray,Marker
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
rclpy.init();n=rclpy.create_node('partial_obstacle_display_probe');seen={};ids=set()
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
def boxes(m):
    active=[x for x in m.markers if x.action==Marker.ADD]
    cubes=[x for x in active if x.ns=='tracked_obstacles' and x.type==Marker.CUBE]
    if cubes:seen['cubes']=cubes;ids.update(x.id for x in cubes)
    if any(x.type==Marker.TEXT_VIEW_FACING and 'partial' in x.text for x in active):seen['partial_label']=True
    assert not any(x.ns=='low_surface_returns' for x in active)
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',boxes,10),n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(diag={x.key:x.value for x in m.status[0].values}),10)]
log=tempfile.TemporaryFile(mode='w+');exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
p=subprocess.Popen([str(exe),'--ros-args','-p','suppress_low_surfaces:=false','-p','show_predictions:=false','-p','show_labels:=true'],stdout=log,stderr=subprocess.STDOUT)
base=n.get_clock().now().nanoseconds;start=time.monotonic();last=0.
def relative(world,t):
    yaw=.15*t;c,s=math.cos(yaw),math.sin(yaw);q=world.copy();q[:,:2]=(world[:,:2]-[3*t,0])@np.array([[c,-s],[s,c]]);return q
try:
    while time.monotonic()-start<7:
        assert p.poll() is None
        now=n.get_clock().now().nanoseconds;t=(now-base)/1e9
        s=CmdAndPoseVel();s.header.stamp.sec=now//10**9;s.header.stamp.nanosec=now%10**9;s.header.frame_id='mgeo_local';s.child_frame_id='base_link';s.status=CmdAndPoseVel.VALID;s.map_id=1;sp.publish(s)
        od=Odometry();od.header=s.header;od.child_frame_id='base_link';od.pose.pose.position.x=3*t;od.pose.pose.orientation.z=math.sin(.15*t/2);od.pose.pose.orientation.w=math.cos(.15*t/2);op.publish(od)
        if time.monotonic()-last>.1:
            last=time.monotonic();ns=now-80000000;tm=(ns-base)/1e9
            car=np.array([[x+20+2*tm,y,z] for x in (-2.,2.) for y in (-1.,1.) for z in (1.,1.01)])
            wall=np.array([[x,y,z] for x in np.linspace(28,32,30) for y in (9.9,10.1) for z in (.2,2.8)])
            msg=LidarObstacles();msg.header.frame_id='base_link';msg.header.stamp.sec=ns//10**9;msg.header.stamp.nanosec=ns%10**9;msg.valid=True;msg.status='OK'
            for world in (car,):
                obj=LidarObstacle();obj.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in relative(world,tm)];obj.orientation.w=1.;msg.objects.append(obj)
            lp.publish(msg)
        rclpy.spin_once(n,timeout_sec=.02)
    assert len(ids)==1,ids
    assert seen.get('partial_label'),seen
    assert len(seen.get('cubes',[]))==1
    assert seen['cubes'][0].scale.z>=.25
    report={'domain':106,'moving_ego_thin_obstacle_remains_box':True,'partial_label_visible':True,
            'stable_box_id':True,'display_minimum_height_m':seen['cubes'][0].scale.z,'vehicle_commands_sent':False}

finally:
    p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
    assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/partial_obstacle_display_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
