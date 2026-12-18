#!/usr/bin/env python3
"""Independent producer/process: stop/creep/restart under 350ms scene work."""
import os,time,json,signal,subprocess,tempfile
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='102'
import rclpy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from visualization_msgs.msg import MarkerArray,Marker
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
rclpy.init();n=rclpy.create_node('stop_start_visibility_probe')
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
start=time.monotonic();base=n.get_clock().now().nanoseconds;history=[];states=[];send_times=[]
def markers(m):
 if time.monotonic()-start>2:history.append(m)
def diag(m):
 if time.monotonic()-start>2:states.append(m.status[0].message)
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',markers,10),n.create_subscription(DiagnosticArray,'/map_scene/status',diag,10)]
child='''import time
from morai_lidar_perception.map_obstacle_view import MapObstacleView,main
original=MapObstacleView.measurements
def slow(self,*args):
    time.sleep(.35)
    return original(self,*args)
MapObstacleView.measurements=slow
main()
'''
log=tempfile.TemporaryFile(mode='w+')
p=subprocess.Popen(['python3','-c',child,'--ros-args','-p','track_max_age:=0.9','-p','show_predictions:=false','-p','suppress_low_surfaces:=false'],stdout=log,stderr=subprocess.STDOUT)
def position(t):
 if t<1:return 0.
 if t<3:return .2*(t-1)
 if t<4:return .4
 return .4+.1*(t-4)**2
last_state=last_cloud=0.
try:
 while time.monotonic()-start<7:
  assert p.poll() is None,'map process exited'
  tick=time.monotonic();now=n.get_clock().now().nanoseconds;t=(now-base)/1e9
  if tick-last_state>.02:
   last_state=tick;send_times.append(tick)
   s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp.sec=now//10**9;s.header.stamp.nanosec=now%10**9;s.child_frame_id='base_link';s.status=CmdAndPoseVel.VALID;s.map_id=1;sp.publish(s)
   od=Odometry();od.header=s.header;od.child_frame_id='base_link';od.pose.pose.position.x=position(t);od.pose.pose.orientation.w=1.;op.publish(od)
  if tick-last_cloud>.1:
   last_cloud=tick;stamp=now-80000000;tm=(stamp-base)/1e9;m=LidarObstacles();m.header.frame_id='base_link';m.header.stamp.sec=stamp//10**9;m.header.stamp.nanosec=stamp%10**9;m.valid=True;m.status='OK'
   obj=LidarObstacle();obj.orientation.w=1.;obj.support_points=[Point(x=float(x-position(tm)),y=float(y),z=float(z)) for x in (8,12) for y in (-1,1) for z in (.2,1.7)];m.objects=[obj];lp.publish(m)
  rclpy.spin_once(n,timeout_sec=.005)
 gap=max(b-a for a,b in zip(send_times,send_times[1:]));assert gap<.15,('producer starved',gap)
 assert len(history)>8,(len(history),states)
 assert not any(x.action==Marker.DELETEALL for h in history for x in h.markers),states
 ids={x.id for h in history for x in h.markers if x.action==Marker.ADD and x.ns=='tracked_obstacles'}
 assert len(ids)==1,ids
 assert all(s=='OK' or s.startswith('COASTING: POSE/TIME ALIGNMENT:') for s in states),states
 report={'domain':102,'ego_stop_creep_restart':True,'artificial_scene_work_seconds':.35,'producer_max_gap_seconds':gap,'no_global_deletion':True,'same_box_id':True,'vehicle_state_remains_fresh':True,'vehicle_commands_sent':False}
finally:
 p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
 assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/stop_start_visibility_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
