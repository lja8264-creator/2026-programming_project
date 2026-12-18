#!/usr/bin/env python3
"""Isolated synthetic ROS closed-loop parking; never actuates MORAI."""
import os
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--unmarked",action="store_true")
parser.add_argument("--handover",action="store_true",help="Include synthetic road-end to gate connector")
options=parser.parse_args()
if options.handover:options.unmarked=True
if os.environ.get('ROS_DOMAIN_ID') in (None,'','13'):
    raise SystemExit('Set an isolated ROS_DOMAIN_ID, e.g. 189. Live domain 13 is forbidden.')
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
os.environ.pop('ROS_STATIC_PEERS',None)
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PointStamped,PoseStamped
from rclpy.qos import QoSProfile,DurabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String,Header
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan
from morai_camera.parking_core import load_cameras
from morai_camera.parking_grid import rotation
from morai_camera.parking_planner import integrate
from morai_camera.parking_mission_node import ParkingMissionNode

workspace=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='parking_ros_validation_') as directory:
    root=Path(directory)
    sensor=dict(cameraList=[dict(m_SensorUniqueID=8,pos=dict(x=0,y=0,z=1),rot=dict(roll=0,pitch=35,yaw=180),
        cc=dict(cameraType=0,lensDistortion=[0,0,0],cameraResWidth=640,cameraResHeight=480,
        focalLengthpixel=320,principalPoint=dict(x=320,y=240)))],Lidar3DList=[dict(
        pos=dict(x=0,y=0,z=1),rot=dict(roll=0,pitch=0,yaw=0))])
    sensor_path=root/'sensor.json';sensor_path.write_text(json.dumps(sensor))
    config=json.loads((workspace/'config/auto_parking.json').read_text())
    config.update(sensor_file=str(sensor_path),entrance_file=str(root/'entrance.json'),
        calibration_file=str(root/'none.json'),navigate_to_entrance=False,
        parking_space_mode='observed_free_space' if options.unmarked else 'marked',
        mobile_search=False,minimum_interior_progress_m=0.)
    config_path=root/'config.json';config_path.write_text(json.dumps(config))
    camera=load_cameras(sensor_path)['rear_mount'];sensor_hash=hashlib.sha256(sensor_path.read_bytes()).hexdigest()
    world_slot=np.array([[-8.6,-1.5],[-3.,-1.5],[-3.,1.5],[-8.6,1.5]])
    rclpy.init();node=ParkingMissionNode(config_path,False,0);probe=rclpy.create_node('synthetic_parking_world')
    executor=SingleThreadedExecutor();executor.add_node(node);executor.add_node(probe)
    state_pub=probe.create_publisher(CmdAndPoseVel,'/vehicle/state',1)
    telemetry_pub=probe.create_publisher(String,'/vehicle/parking_telemetry',1)
    cloud_pub=probe.create_publisher(PointCloud2,'/velodyne_points',qos_profile_sensor_data)
    slots_pub=probe.create_publisher(String,'/parking/slots',1)
    entrance_pub=probe.create_publisher(PoseStamped if options.handover else PointStamped,
        '/parking/entrance_pose' if options.handover else '/parking/entrance',1)
    route_pub=probe.create_publisher(RoutePlan,'/planning/route',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    route_sent=False
    statuses=[];commands=[]
    probe.create_subscription(String,'/parking/mission_status',lambda m:statuses.append(json.loads(m.data)),1)
    probe.create_subscription(String,'/parking/control_preview',lambda m:commands.append(json.loads(m.data)),1)
    pose=np.zeros(3);speed=0.;gear=1;entry_sent=False;last_state=last_cloud=0.;last_integrated=time.monotonic()
    started=time.monotonic();failure=None
    try:
        while time.monotonic()-started<(90 if options.handover else 65 if options.unmarked else 35):
            monotonic=time.monotonic();dt=min(.05,monotonic-last_integrated);last_integrated=monotonic
            command=commands[-1]['command'] if commands else None
            if command is not None:
                gear=command['gear'];speed=0. if command['stop'] else command['speed_mps']*(1 if gear==4 else -1)
                pose=integrate(pose,command['steering_rad'],speed*dt,2.7)[-1]
            now=probe.get_clock().now();stamp=now.nanoseconds*1e-9
            if monotonic-last_state>.03:
                state=CmdAndPoseVel();state.header=Header(stamp=now.to_msg(),frame_id='mgeo_local')
                state.pose.position.x=float(pose[0]);state.pose.position.y=float(pose[1]);state.pose.orientation.z=math.sin(pose[2]/2);state.pose.orientation.w=math.cos(pose[2]/2)
                state.twist.linear.x=float(speed);state.map_id=1;state.status=state.VALID;state.status_packet_length=245;state_pub.publish(state)
                telemetry_pub.publish(String(data=json.dumps(dict(stamp_sec=stamp,map_id=1,frame_id='mgeo_local',gear=gear,
                    wheelbase_m=2.7,width_m=1.82,front_overhang_m=.88,rear_overhang_m=.89))))
                last_state=monotonic
            if monotonic-last_cloud>.1:
                angles=np.linspace(-np.pi,np.pi,1440,endpoint=False)
                points=np.column_stack((12*np.cos(angles),12*np.sin(angles),np.full(1440,-1.4))).astype(np.float32)
                cloud_pub.publish(point_cloud2.create_cloud_xyz32(Header(stamp=now.to_msg(),frame_id='velodyne'),points))
                local=(world_slot-pose[:2])@rotation(pose[2]);xyz=np.column_stack((local,np.full(4,-.4)))
                optical=(xyz-camera.position)@camera.optical_to_vehicle;pixels=optical@camera.intrinsic.T;pixels=pixels[:,:2]/pixels[:,2:]
                visible=(optical[:,2]>0).all() and (pixels[:,0]>0).all() and (pixels[:,0]<640).all() and (pixels[:,1]>0).all() and (pixels[:,1]<480).all()
                slots=[] if not visible else [dict(id='rear_mount:synthetic',camera='rear_mount',state='MARKING_CONFIRMED',
                    extent_complete=True,input_stamp_sec=stamp,polygon_image_px=pixels.tolist(),observed_edges=[True]*4)]
                slots_pub.publish(String(data=json.dumps(dict(sensor_sha256=sensor_hash,slots=[] if options.unmarked else slots))))
                last_cloud=monotonic
            executor.spin_once(timeout_sec=.003)
            if node.state is not None and not entry_sent and entrance_pub.get_subscription_count()>0:
                entry=PoseStamped() if options.handover else PointStamped()
                entry.header=Header(stamp=now.to_msg(),frame_id='mgeo_local')
                if options.handover:entry.pose.position.x=2.;entry.pose.orientation.w=1.
                entrance_pub.publish(entry);entry_sent=True
            if options.handover and node.mission.entrance is not None and not route_sent:
                node.route_request_time=stamp
                route=RoutePlan();route.header=Header(stamp=now.to_msg(),frame_id='mgeo_local');route.map_id=1
                for x in np.linspace(0,1,11):
                    item=PoseStamped();item.header=route.header;item.pose.position.x=float(x);item.pose.orientation.w=1.;route.poses.append(item)
                route_pub.publish(route);route_sent=True
            if statuses and statuses[-1]['mode']=='PARKED':break
        modes=list(dict.fromkeys(s['mode'] for s in statuses))
        success=bool(statuses and statuses[-1]['mode']=='PARKED' and node.sender is None
            and (not options.handover or 'ENTRY_CONNECTOR' in modes))
        result=dict(success=success,domain=int(os.environ['ROS_DOMAIN_ID']),world='synthetic LiDAR-only empty lot' if options.unmarked else 'synthetic measured-ground and camera observations',
            vehicle_packets_sent=0,modes=modes,final_pose=pose.tolist(),elapsed_sec=time.monotonic()-started,
            last_status=None if not statuses else statuses[-1],control_intents=len(commands))
        output=workspace/'verification/auto_parking';output.mkdir(parents=True,exist_ok=True)
        (output/('synthetic_handover_end_to_end.json' if options.handover else 'synthetic_unmarked_end_to_end.json' if options.unmarked else 'synthetic_end_to_end.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
        if not success:failure='Synthetic ROS mission did not reach PARKED'
    finally:
        executor.shutdown();node.destroy_node();probe.destroy_node();rclpy.shutdown()
    if failure:raise SystemExit(failure)
