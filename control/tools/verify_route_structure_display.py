#!/usr/bin/env python3
"""Isolated actual-node test of route-aware structure visibility; no controls."""
import os,time,json,signal,subprocess,tempfile
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='103'
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Point,PoseStamped
from nav_msgs.msg import Odometry
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacles,LidarObstacle,RoutePlan
from visualization_msgs.msg import MarkerArray,Marker
rclpy.init();n=rclpy.create_node('route_structure_visibility_probe');seen={}
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
rp=n.create_publisher(RoutePlan,'/planning/route',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
def cb(m):seen['active']=[x for x in m.markers if x.action==Marker.ADD];seen['deleted']=any(x.action==Marker.DELETE for x in m.markers)
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',cb,10),n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(diag={v.key:v.value for v in m.status[0].values}),10)]
exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view';log=tempfile.TemporaryFile(mode='w+')
p=subprocess.Popen([str(exe),'--ros-args','-p','suppress_low_surfaces:=false','-p','show_labels:=false','-p','hide_offroute_structures:=true'],stdout=log,stderr=subprocess.STDOUT)
def feed():
 now=n.get_clock().now().to_msg();s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp=now;s.child_frame_id='base_link';s.map_id=1;s.status=CmdAndPoseVel.VALID;sp.publish(s)
 o=Odometry();o.header=s.header;o.child_frame_id='base_link';o.pose.pose.orientation.w=1.;op.publish(o)
 m=LidarObstacles();m.header.frame_id='base_link';ns=n.get_clock().now().nanoseconds-80000000;m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9;m.valid=True;m.status='OK'
 for cx,cy,length,width in ((0.,0.,8.,.5),(0.,8.,8.,.5),(10.,8.,4.,1.8)):
  ob=LidarObstacle();ob.support_points=[Point(x=cx+x,y=cy+y,z=z) for x in (-length/2,length/2) for y in (-width/2,width/2) for z in (.2,2.)];m.objects.append(ob)
 lp.publish(m)
def wait_until(test,seconds=8):
 end=time.monotonic()+seconds;last=0.
 while time.monotonic()<end:
  assert p.poll() is None
  if time.monotonic()-last>.08:feed();last=time.monotonic()
  rclpy.spin_once(n,timeout_sec=.02)
  if test():return
 raise AssertionError(str(seen.get('diag')))
try:
 wait_until(lambda:len(seen.get('active',[]))==3)
 route=RoutePlan();route.header.frame_id='mgeo_local';route.map_id=1
 for x in (-20.,20.):q=PoseStamped();q.pose.position.x=x;route.poses.append(q)
 rp.publish(route)
 wait_until(lambda:seen.get('diag',{}).get('hidden_offroute_structures')=='1' and len(seen.get('active',[]))==2)
 assert any(x.ns=='structure_outlines' for x in seen['active'])
 assert any(x.ns=='tracked_obstacles' for x in seen['active'])
 route.poses=[];rp.publish(route)
 wait_until(lambda:seen.get('diag',{}).get('hidden_offroute_structures')=='0' and len(seen.get('active',[]))==3)
 report={'domain':103,'no_route_shows_all':True,'offroute_structure_hidden':True,'route_blocking_wall_visible':True,'offroute_vehicle_visible':True,'cleared_route_restores_structures':True,'vehicle_commands_sent':False}
finally:
 p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close();assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/route_structure_display_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
