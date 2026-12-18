#!/usr/bin/env python3
"""Moving ego, changing/split wall observations: stable single map wall, no cuboid."""
import os,time,math,json,signal,subprocess,tempfile
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='104'
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from visualization_msgs.msg import MarkerArray,Marker
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
rclpy.init();n=rclpy.create_node('static_wall_display_probe');seen={};ids=set()
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
samples=[]
def boxes(m):
    if time.monotonic()-start<2:return
    active=[x for x in m.markers if x.action==Marker.ADD]
    lines=[x for x in active if x.ns=='structure_outlines']
    if lines:
        assert len(lines)==1,len(lines)
        assert len(lines[0].points)==8
        samples.append(float(np.mean([q.y for q in lines[0].points])))
        ids.add(lines[0].id)
    assert not any(x.ns=='tracked_obstacles' and x.type==Marker.CUBE for x in active)
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',boxes,10),n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(diag={x.key:x.value for x in m.status[0].values}),10)]
log=tempfile.TemporaryFile(mode='w+');exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
p=subprocess.Popen([str(exe),'--ros-args','-p','suppress_low_surfaces:=false','-p','hide_offroute_structures:=false','-p','show_predictions:=false'],stdout=log,stderr=subprocess.STDOUT)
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
            rng=np.random.default_rng(int(tm*10)%10000)
            parts=[(8.,14.),(11.,17.)] if tm<3 else [(10.,13.)]
            worlds=[]
            for lo,hi in parts:
                wall=np.array([[x,5.,z] for x in np.linspace(lo,hi,35) for z in (.2,1.2,2.8)])
                wall[:,1]+=rng.normal(0,.02,len(wall))
                worlds.append(wall)
            msg=LidarObstacles();msg.header.frame_id='base_link';msg.header.stamp.sec=ns//10**9;msg.header.stamp.nanosec=ns%10**9;msg.valid=True;msg.status='OK'
            for world in worlds:
                obj=LidarObstacle();obj.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in relative(world,tm)];obj.orientation.w=1.;msg.objects.append(obj)
            lp.publish(msg)
        rclpy.spin_once(n,timeout_sec=.02)
    assert len(ids)==1,ids
    assert len(samples)>15,len(samples)
    assert np.std(samples)<.06,np.std(samples)
    assert abs(np.mean(samples)-5.)<.06,np.mean(samples)
    report={'domain':104,'moving_and_turning_ego':True,'split_wall_observations_merged':True,
            'partial_observation_keeps_wall_representation':True,'stable_wall_marker_id':True,
            'no_fallback_cuboid':True,'wall_lateral_std_m':float(np.std(samples)),
            'vehicle_commands_sent':False}

finally:
    p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
    assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/static_wall_display_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
