#!/usr/bin/env python3
"""Installed map view: bounded dropout display, preserved ID, expiry, fault clear."""
import os,time,signal,subprocess,tempfile,json
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='97'
import rclpy
from ament_index_python.packages import get_package_prefix
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
from visualization_msgs.msg import MarkerArray,Marker

rclpy.init();n=rclpy.create_node('dropout_probe');seen={};history=[]
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
def boxes(m):
    active=[x.id for x in m.markers if x.action==Marker.ADD and x.type!=Marker.TEXT_VIEW_FACING]
    history.append((time.monotonic(),active,any(x.action==Marker.DELETEALL for x in m.markers)))
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',boxes,10),n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(status=m.status[0].message),10)]
log=tempfile.TemporaryFile(mode='w+');exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
p=subprocess.Popen([str(exe),'--ros-args','-p','track_max_age:=0.9','-p','display_max_age:=0.8','-p','suppress_low_surfaces:=false'],stdout=log,stderr=subprocess.STDOUT)
last_send=0.
def feed(send=True,fault=False):
    global last_send
    stamp=n.get_clock().now().to_msg();s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp=stamp;s.child_frame_id='base_link';s.map_id=2 if fault else 1;s.status=CmdAndPoseVel.VALID;sp.publish(s)
    o=Odometry();o.header=s.header;o.child_frame_id='base_link';o.pose.pose.orientation.w=1.;op.publish(o)
    if send and time.monotonic()-last_send>.1:
        last_send=time.monotonic();m=LidarObstacles();m.header=s.header;m.header.frame_id='base_link';m.valid=True;m.status='OK'
        ns=n.get_clock().now().nanoseconds-70000000;m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9
        ob=LidarObstacle();ob.orientation.w=1.;ob.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x in (8,12) for y in (-1,1) for z in (.2,1.7)];m.objects=[ob];lp.publish(m)
def run(duration,send=True,fault=False):
    end=time.monotonic()+duration
    while time.monotonic()<end:
        assert p.poll() is None,'map view exited';feed(send,fault);rclpy.spin_once(n,timeout_sec=.02)
try:
    run(2.5);assert history and history[-1][1],seen
    ident=history[-1][1];start=time.monotonic();before=len(history)
    run(.59,False)
    assert seen['status'].startswith('COASTING:'),seen
    assert history[-1][1]==ident and not any(h[2] for h in history[before:])
    run(.4);assert history[-1][1]==ident,history[-1]
    run(1.1,False);assert history[-1][2] and not history[-1][1]
    run(.5);assert history[-1][1] and history[-1][1]!=ident
    run(.15,True,True);assert seen['status'].startswith('MAP CHANGED') and history[-1][2]
    report=dict(short_dropout_no_delete=True,identity_preserved=True,long_dropout_clears=True,map_fault_clears_immediately=True,vehicle_commands_sent=False)
finally:
    p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
    assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/flicker_recovery_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
