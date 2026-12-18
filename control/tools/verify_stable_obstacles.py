#!/usr/bin/env python3
"""Default map-view regression: stable IDs/boxes, wall outlines, sidewalk display mask."""
import json,math,os,signal,subprocess,tempfile,time
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='95'
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile,DurabilityPolicy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacle,LidarObstacles
from visualization_msgs.msg import Marker,MarkerArray
WS=Path(__file__).resolve().parents[1]


def main():
    rclpy.init(args=[]);n=rclpy.create_node('stable_boxes_probe');seen={};history=[]
    temporary=tempfile.TemporaryDirectory(prefix='road-mask-check-');folder=Path(temporary.name)
    (folder/'link_set.json').write_text(json.dumps([{'idx':'road','width_start':3.5,'points':[[float(x),200.,0.] for x in range(100,141)]}]))
    log=tempfile.TemporaryFile(mode='w+');exe=Path(get_package_prefix('morai_lidar_perception'))/'lib/morai_lidar_perception/map_obstacle_view'
    proc=subprocess.Popen([str(exe),'--ros-args','-p',f'map_path:={folder}'],stdout=log,stderr=subprocess.STDOUT)
    sp=n.create_publisher(CmdAndPoseVel,'/vehicle/state',10);op=n.create_publisher(Odometry,'/localization/kinematic_state',10)
    lp=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
    def markers(msg):
        active=[m for m in msg.markers if m.action==Marker.ADD];seen['markers']=active
        for m in active:
            if m.type==Marker.CUBE and abs(m.pose.position.x-110.)<1 and abs(m.pose.position.y-200.)<1:
                history.append((m.id,m.pose.position.x,2*math.atan2(m.pose.orientation.z,m.pose.orientation.w)))
    subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',markers,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)),
          n.create_subscription(DiagnosticArray,'/map_scene/status',lambda m:seen.update(diag={v.key:v.value for v in m.status[0].values}),10)]
    sample=0;last_objects=0.
    def set_stamp(header,ns):header.stamp.sec=ns//1000000000;header.stamp.nanosec=ns%1000000000
    def make(points,ident,low=False):
        o=LidarObstacle();o.id=ident;o.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in points]
        o.size.x=o.size.y=o.size.z=1.;o.orientation.w=1.;o.low_surface_candidate=low;return o
    def rect(cx,cy,l,w,z0,z1,yaw=0.):
        points=np.array([[x,y,z] for x in (-l/2,l/2) for y in (-w/2,w/2) for z in (z0,z1)],float)
        c,s=math.cos(yaw),math.sin(yaw);points[:,:2]=points[:,:2]@np.array([[c,s],[-s,c]])+[cx,cy];return points
    def feed():
        nonlocal sample,last_objects
        now=n.get_clock().now().nanoseconds
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';set_stamp(state.header,now)
        state.child_frame_id='base_link';state.status=CmdAndPoseVel.VALID;state.map_id=1;sp.publish(state)
        odom=Odometry();odom.header=state.header;odom.child_frame_id='base_link'
        odom.pose.pose.position.x=100.;odom.pose.pose.position.y=200.;odom.pose.pose.orientation.w=1.;op.publish(odom)
        if time.monotonic()-last_objects<.1:return
        last_objects=time.monotonic();sample+=1
        sign=1 if sample%2 else -1
        array=LidarObstacles();array.header.frame_id='base_link';set_stamp(array.header,now-80000000);array.valid=True;array.status='OK'
        wall=np.vstack([np.column_stack([np.linspace(25,31,50),np.zeros(50),np.linspace(.1,2.,50)]),
                        np.column_stack([np.full(50,25.),np.linspace(0,6,50),np.linspace(.1,2.,50)])])
        array.objects=[make(rect(10+sign*.2,0,4,2,.2,1.7,sign*math.radians(8)),0),
                       make(rect(15,5,4,1,.2,.25),1,True),make(rect(20,0,4,1,.2,.25),2,True),make(wall,3),make(rect(5,-3,.3,.25,.2,2.2),4)]
        lp.publish(array)
    timer=n.create_timer(.02,feed)
    try:
        end=time.monotonic()+6
        while time.monotonic()<end:
            assert proc.poll() is None
            rclpy.spin_once(n,timeout_sec=.02)
        active=seen.get('markers',[])
        cubes=[m for m in active if m.type==Marker.CUBE];lines=[m for m in active if m.type==Marker.LINE_LIST]
        assert len(cubes)==2,(len(cubes),seen)
        cylinders=[m for m in active if m.type==Marker.CYLINDER]
        assert len(cylinders)==1 and cylinders[0].pose.orientation.w==1.
        assert abs(cylinders[0].scale.x-cylinders[0].scale.y)<1e-6
        assert len(lines)==1 and len(lines[0].points)>=16
        assert seen['diag']['hidden_low_surface_candidates']=='1'
        assert len(history)>15
        assert len({item[0] for item in history})==1
        values=np.array([[x,yaw] for _,x,yaw in history[10:]])
        assert values[:,0].std()<.15
        assert np.degrees(values[:,1]).std()<4.
        report={'domain':95,'stable_car_id':True,'filtered_position_std_m':float(values[:,0].std()),
                'raw_position_std_m':.2,'filtered_yaw_std_deg':float(np.degrees(values[:,1]).std()),
                'raw_yaw_std_deg':8.,'wall_rendered_as_lines':True,'thin_pillar_rendered_without_yaw':True,'offroad_low_surface_hidden':True,
                'onroad_low_obstacle_retained':True,'vehicle_commands_sent':False}
    finally:
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=3)
        timer.cancel();n.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close();temporary.cleanup()
        (WS/'verification/stable_obstacle_test.log').write_text(output)
        assert proc.returncode==0 and 'Traceback' not in output,output[-10000:]
    (WS/'verification/stable_obstacle_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
