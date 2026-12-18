#!/usr/bin/env python3
"""Exercise vector map, Dijkstra, LiDAR view and opt-in auto-follow in domain107.

No packets are sent to the simulator command port. Launch arguments select
private test ports; both normal preview and opt-in driving are verified.
"""
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import time

# Must be set before creating a ROS context. Never use the live domain here.
os.environ['ROS_DOMAIN_ID']='107'
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2,PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan, VehicleControl,LidarObstacles
from visualization_msgs.msg import MarkerArray

WS=Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1',0));return s.getsockname()[1]


def phase(drive):
    status_port=free_port()
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    sink_port=sink.getsockname()[1]
    assert sink_port!=9093
    test_directory=tempfile.TemporaryDirectory(prefix='morai-migration-check-')
    log=tempfile.TemporaryFile(mode='w+')
    args=['ros2','launch','morai_bringup','map_obstacles.launch.py','rviz:=false','start_driver:=false','auto_start:=true','lattice_enabled:=false',
          f'status_port:={status_port}',f'command_port:={sink_port}',
          f'drive_enabled:={str(drive).lower()}',f'save_path:={test_directory.name}/last_plan.json']
    proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    node=rclpy.create_node('integrated_navigation_probe')
    seen={};samples=[]
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    def store(key):return lambda msg:seen.__setitem__(key,msg)
    subs=[node.create_subscription(CmdAndPoseVel,'/vehicle/state',store('state'),10),
          node.create_subscription(Odometry,'/localization/kinematic_state',store('odom'),10),
          node.create_subscription(RoutePlan,'/planning/route',store('route'),qos),
          node.create_subscription(RosPath,'/mgeo/planned_path',store('path'),qos),
          node.create_subscription(VehicleControl,'/vehicle/control_cmd',store('control'),10),
          node.create_subscription(MarkerArray,'/mgeo/lane_boundaries',store('map'),qos),
          node.create_subscription(MarkerArray,'/morai_demo/markers',store('markers'),qos),
          node.create_subscription(MarkerArray,'/map_scene/obstacles',store('obstacles'),qos),
          node.create_subscription(LidarObstacles,'/perception/lidar_obstacles',store('lidar'),10)]
    cloud_pub=node.create_publisher(PointCloud2,'/velodyne_points',qos_profile_sensor_data)
    goal_pub=node.create_publisher(PoseStamped,'/goal_pose',10)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    saved=json.loads((Path(get_package_share_directory('morai_navigation'))/'routes/previous_plan.json').read_text())
    points=np.array(saved['points'],float)
    yaw=math.atan2(points[1,1]-points[0,1],points[1,0]-points[0,0])
    current=[float(points[0,0]),float(points[0,1]),yaw]
    stamp=0;feed=True;map_id=1
    x,y=np.meshgrid(np.linspace(4,20,50),np.linspace(-6,6,35))
    ground=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,-.5),np.zeros(x.size)])
    rng=np.random.default_rng(17)
    box=rng.uniform((8.,2.,.1,0.),(9.,3.,1.5,0.),(100,4))
    cloud=np.vstack([ground,box]).astype(np.float32)
    def send_status():
        nonlocal stamp
        if not feed:return
        stamp+=1
        packet=bytearray(245);packet[:11]=b'#MoraiInfo$'
        struct.pack_into('<I',packet,11,216);struct.pack_into('<Q',packet,27,stamp)
        struct.pack_into('<f',packet,37,0.);struct.pack_into('<i',packet,41,map_id)
        struct.pack_into('<6f',packet,77,current[0],current[1],0.,0.,0.,math.degrees(current[2]))
        packet[-2:]=b'\r\n';sender.sendto(packet,('127.0.0.1',status_port))
    def send_cloud():
        h=Header();h.frame_id='base_link';ns=node.get_clock().now().nanoseconds-80000000
        h.stamp.sec=ns//10**9;h.stamp.nanosec=ns%10**9
        fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,k in enumerate(('x','y','z','time'))]
        cloud_pub.publish(point_cloud2.create_cloud(h,fields,cloud))
    timer=node.create_timer(.02,send_status);cloud_timer=node.create_timer(.1,send_cloud)
    def drain():
        while True:
            try:data,_=sink.recvfrom(4096);samples.append(data)
            except BlockingIOError:return
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            if proc.poll() is not None:raise AssertionError('Launch exited unexpectedly')
            rclpy.spin_once(node,timeout_sec=.02);drain()
    def wait(pred,timeout=18):
        end=time.monotonic()+timeout
        while time.monotonic()<end and not pred():spin(.05)
        assert pred(), 'Timed out; seen='+str(list(seen))
    def call(name):
        client=node.create_client(Trigger,name)
        wait(client.service_is_ready)
        future=client.call_async(Trigger.Request());wait(future.done)
        response=future.result();node.destroy_client(client);return response
    result={}
    try:
        wait(lambda:all(k in seen for k in ('state','odom','map','route','control','markers','obstacles','lidar')) and seen['lidar'].valid and bool(seen['lidar'].objects))
        assert seen['state'].status==CmdAndPoseVel.VALID
        assert seen['state'].header.frame_id=='mgeo_local'
        assert seen['state'].status_packet_length==245
        assert len(seen['map'].markers)>100
        assert not samples,'UDP before any route'
        wait(lambda:goal_pub.get_subscription_count()>0)
        goal=PoseStamped();goal.header.frame_id='mgeo_local';goal.header.stamp=node.get_clock().now().to_msg()
        target=saved['goal'];goal.pose.position.x=float(target[0]);goal.pose.position.y=float(target[1])
        goal.pose.orientation.z=math.sin(float(target[2])/2);goal.pose.orientation.w=math.cos(float(target[2])/2)
        goal_pub.publish(goal)
        wait(lambda:len(seen['route'].poses)>5)
        wait(lambda:not seen['control'].stop)
        route=seen['route'];assert route.map_id==1 and route.link_ids
        assert len(seen['path'].poses)==len(route.poses)
        assert any(m.id==0 and m.type==0 for m in seen['markers'].markers)
        if drive:
            wait(lambda:seen['control'].active)
            assert seen['control'].active,'Goal did not automatically activate tracker'
            wait(lambda:len(samples)>2)
            assert any(data[32]==2 for data in samples),'No velocity-mode command'
            for data in samples:
                assert data.startswith(b'#MoraiCtrlCmd$')
                speed=struct.unpack_from('<f',data,33)[0]
                assert 0<=speed<=3.001
            feed=False
            wait(lambda:any(data[32]==1 for data in samples))
            wait(lambda:seen['state'].status==CmdAndPoseVel.STALE)
            assert not seen['control'].active
            before=len(samples);feed=True;spin(1.4)
            assert not seen['control'].active,'Unexpected restart after stale state'
            assert not any(data[32]==2 for data in samples[before:]),'Unexpected velocity commands after stale'
        else:
            assert not seen['control'].active and not samples
            response=call('/mgeo/start');assert not response.success
            spin(.3);assert not samples
        map_id=2
        wait(lambda:seen['state'].status==CmdAndPoseVel.MAP_CHANGED)
        wait(lambda:not seen['route'].poses)
        result={'drive_enabled':drive,'map_boundaries':len(seen['map'].markers),
                'planned_links':len(route.link_ids),'planned_points':len(route.poses),
                'lidar_obstacles_visible':True,'synthetic_lidar_objects':len(seen['lidar'].objects),
                'map_change_cleared_route':True,'automatic_goal_start':drive,'preview_sends_no_udp':not drive,
                'udp_sink_packets':len(samples),'no_simulator_commands':True}
    finally:
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        timer.cancel();cloud_timer.cancel();node.destroy_node();sender.close();sink.close()
        log.seek(0);output=log.read();log.close();test_directory.cleanup()
        if not result:print(output[-20000:])
        (WS/'verification').mkdir(exist_ok=True)
        (WS/'verification'/('integrated_drive_sink.log' if drive else 'integrated_preview.log')).write_text(output)
        assert 'Traceback' not in output, output[-10000:]
        assert proc.returncode == 0, 'Launch shutdown failed: '+str(proc.returncode)
    return result


if __name__=='__main__':
    rclpy.init(args=[])
    try:
        report={'domain':107,'synthetic_input_only':True,'phases':[phase(False),phase(True)]}
        (WS/'verification/integrated_navigation_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    finally:rclpy.shutdown()
