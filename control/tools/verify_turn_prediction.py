#!/usr/bin/env python3
"""Installed map node: curved purple prediction line, stable ID; no controls."""
import os,time,math,json,signal,subprocess,tempfile
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='99'
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from visualization_msgs.msg import MarkerArray,Marker
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
rclpy.init();n=rclpy.create_node('turn_prediction_probe');seen={};identifiers=set()
sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10);lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
def boxes(m):
    lines=[x for x in m.markers if x.action==Marker.ADD and x.ns=='obstacle_predictions' and x.type==Marker.LINE_STRIP]
    if lines:seen['line']=lines[0];identifiers.add(lines[0].id)
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',boxes,10),n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(diag={x.key:x.value for x in m.status[0].values}),10)]
log=tempfile.TemporaryFile(mode='w+');exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
p=subprocess.Popen([str(exe),'--ros-args','-p','suppress_low_surfaces:=false','-p','show_predictions:=true'],stdout=log,stderr=subprocess.STDOUT)
start=time.monotonic();last=0.;last_yaw=0.
try:
    while time.monotonic()-start<7:
        assert p.poll() is None
        now=n.get_clock().now().to_msg();s=CmdAndPoseVel();s.header.stamp=now;s.header.frame_id='mgeo_local';s.child_frame_id='base_link';s.status=CmdAndPoseVel.VALID;s.map_id=1;sp.publish(s)
        od=Odometry();od.header=s.header;od.child_frame_id='base_link';od.pose.pose.orientation.w=1.;op.publish(od)
        if time.monotonic()-last>.1:
            last=time.monotonic();t=last-start;theta=.3*t;last_yaw=theta
            center=np.array([10+10*math.sin(theta),10+10*(1-math.cos(theta)),0.])
            points=np.array([[x,y,z] for x in (-2.,2.) for y in (-1.,1.) for z in (.2,1.7)])
            c,si=math.cos(theta),math.sin(theta);points[:,:2]=points[:,:2]@np.array([[c,si],[-si,c]])+center[:2]
            ob=LidarObstacle();ob.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in points];ob.orientation.w=1.
            msg=LidarObstacles();msg.header.frame_id='base_link';ns=n.get_clock().now().nanoseconds-70000000;msg.header.stamp.sec=ns//10**9;msg.header.stamp.nanosec=ns%10**9;msg.valid=True;msg.status='OK';msg.objects=[ob];lp.publish(msg)
        rclpy.spin_once(n,timeout_sec=.02)
    assert len(identifiers)==1,(identifiers,seen.get('diag'))
    line=seen['line'];points=np.array([[q.x,q.y,q.z] for q in line.points]);delta=points[-1,:2]-points[0,:2]
    tangent=np.array([math.cos(last_yaw),math.sin(last_yaw)])
    cross=float(tangent[0]*delta[1]-tangent[1]*delta[0])
    assert cross>.03,(cross,points.tolist(),seen.get('diag'))
    assert seen['diag']['turning_tracks']=='1',seen['diag']
    assert line.color.r>.8 and line.color.b>.8 and line.color.g<.5
    report={'domain':99,'stable_prediction_marker_id':True,'coordinated_turn_detected':True,'curved_line_cross_track_m':cross,'purple_line_visible_in_markers':True,'vehicle_commands_sent':False}
finally:
    p.send_signal(signal.SIGINT);p.wait(timeout=5);n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
    assert p.returncode==0 and 'Traceback' not in output,output
ws=Path(__file__).resolve().parents[1];(ws/'verification/turn_prediction_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
