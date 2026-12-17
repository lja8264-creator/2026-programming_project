"""RViz entrance -> geofence -> observed free bay -> reverse parking.

Preview by default: the only final UDP sender is created with --drive. The
existing guarded road bridge must send to loopback proxy port 19093, not the
simulator, so road and parking commands cannot compete.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict,replace
import json
import math
import os
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from geometry_msgs.msg import Point,PointStamped,PoseStamped
from nav_msgs.msg import OccupancyGrid,Path as RosPath
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rcl_interfaces.srv import GetParameters
from visualization_msgs.msg import Marker,MarkerArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan

from .parking_grid import ParkingVehicle,fit_ground,observed_grid,rotation
from .parking_planner import hybrid_parking,wrap,ParkingFollower,ParkingPath
from .parking_search import FreeSpaceSearch
from .parking_corridor import ParkingCorridor
from .parking_bays import MappedParkingAreas,TracedParkingBays
from .parking_entry import EntryHandover,forward_entry_path,road_goal,entry_horizon,entry_crossed
from ament_index_python.packages import get_package_share_directory
from morai_common.traffic_constraint import traffic_constraint_limit
from .parking_mission_core import ParkingMission,CameraParkingCalibration,SensorPresetCalibration,calibrated_free_slots,projected_parking_markings
from .parking_transport import parking_packet,valid_road_packet
from .parking_core import CAMERA_NAMES
from .parking_trajectory import complete_parking_path


class ParkingMissionNode(Node):
    def __init__(self,config_file,drive=False,proxy_port=19093,command_port=9093):
        super().__init__('parking_mission')
        self.cfg=json.loads(Path(config_file).read_text())
        self.restore_camera_status=None
        recovery_file=os.environ.get('PARKING_RESTORE_CAMERA_TARGET')
        if recovery_file:
            recovery=json.loads(Path(recovery_file).read_text())
            self.restore_camera_status=recovery[-1] if isinstance(recovery,list) else recovery
        self.excluded_cameras={CAMERA_NAMES[i] for i in self.cfg.get('parking_excluded_camera_ids',[5]) if i in CAMERA_NAMES}
        self.selection_rejections=[]
        self.auto_search_pending=self.cfg.get('auto_search_inside_lot',False)
        self.frame=self.cfg['frame_id'];self.drive=bool(drive)
        self.vehicle=ParkingVehicle(**self.cfg['vehicle']);self.vehicle.validate()
        steer_fraction=float(self.cfg.get('planning_steer_fraction',.85))
        if not .6<=steer_fraction<=1.:raise ValueError('Invalid planning steering reserve')
        self.planning_vehicle=replace(self.vehicle,max_steer=self.vehicle.max_steer*steer_fraction)
        self.mission=ParkingMission(self.vehicle,self.cfg['entrance_radius_m'],self.cfg.get('parking_max_speed_kmh',1.8)/3.6)
        if os.environ.get('PARKING_REJOIN_ACTOR'):
            from .parking_rejoin import RecoveryActor
            self.mission.recovery_actor=RecoveryActor(os.environ['PARKING_REJOIN_ACTOR'],self.vehicle)
        self.search=FreeSpaceSearch(self.vehicle,self.cfg.get('search',{}))
        self.search_path=None;self.search_follower=None;self.search_blocked_since=None
        self.search_scan_time=0.;self.free_candidates=[]
        self.marking_display_status=dict(projected=0,eligible=0,rejections=[])
        self.unmarked=self.cfg.get('parking_space_mode','marked')=='observed_free_space'
        self.mobile_search=self.cfg.get('mobile_search',False)
        self.mapped_bays=None;self.traced_bays=None
        if self.cfg.get('parking_space_mode') in ('traced_bays','camera_markings'):
            self.traced_bays=TracedParkingBays(self.cfg.get('traced_layout_file',str(Path(__file__).resolve().parents[3]/'config/topdown_parking_lines.json')),self.frame)
        if self.cfg.get('parking_space_mode')=='mapped_markings':
            map_folder=Path(self.cfg.get('road_map_path') or (Path(get_package_share_directory('morai_navigation'))/'maps/katri'))
            self.mapped_bays=MappedParkingAreas(map_folder/'parking_space_set.json',self.cfg.get('parking_map_id',1),self.frame)
        self.corridor=ParkingCorridor(Path(__file__).resolve().parents[3]/'config/topdown_parking_lines.json') if self.cfg.get('follow_parking_corridor',False) else None
        self.entry=EntryHandover(self.cfg.get('entry_handover',{}))
        self.entry_path=None;self.entry_follower=None;self.entry_future=None
        self.entry_epoch=None;self.entry_retry=0.;self.entry_started=None
        self.goal_stop_future=None;self.goal_stop_confirmed=False
        self.start_reason='WAIT_NEW_ENTRANCE';self.start_attempts=0;self.road_authorized=False
        self.road_follower=None;self.road_path=None;self.road_route_stamp=[]
        self.traffic_constraint=None;self.traffic_received=0.
        self.calibration=self.load_calibration()
        for name in self.excluded_cameras:self.calibration.entries.pop(name,None)
        self.entrance_file=Path(self.cfg['entrance_file']).expanduser()
        self.state=None;self.telemetry=None;self.slots={};self.history=deque(maxlen=500)
        self.state_pose_valid=False
        self.cloud=None;self.cloud_key=None;self.grid=None;self.plane=None;self.grid_reason='WAIT_LIDAR'
        self.proxy_packet=None;self.proxy_seen=0.;self.last_sent=None;self.last_layout=None;self.last_gear=4
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='parking-hybrid-a-star')
        self.future=None;self.plan_epoch=None;self.last_attempt=0.;self.last_state_stamp=None
        self.retry_after=0.;self.route_request_time=None;self.start_pending=None
        self.pending_goal=None;self.start_deadline=0.;self.next_start=0.
        self.road_stop_pending=False
        if self.cfg.get('dedicated_parking_stack',False) and not self.cfg.get('use_parking_road_follower',False):
            raise ValueError('Dedicated parking stack requires the single parking road follower')
        self.failed_slots={};self.bridge_verified=not drive or self.cfg.get('dedicated_parking_stack',False);self.bridge_check=None;self.bridge_check_started=0.
        self.status_reason='WAIT_ENTRANCE_POINT';self.last_status=0.;self.last_grid_build=0.
        self.saved_entrance=None
        if self.cfg.get('resume_saved_entrance',False) and self.entrance_file.exists():
            self.saved_entrance=json.loads(self.entrance_file.read_text())
        self.proxy=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.proxy.bind(('127.0.0.1',proxy_port));self.proxy.setblocking(False)
        self.sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM) if drive else None
        self.destination=('127.0.0.1',command_port)
        sensor=json.loads(Path(self.cfg['sensor_file']).read_text())['Lidar3DList'][0]
        self.sensor_position=np.array([float(sensor['pos'][k]) for k in ('x','y','z')])
        if any(abs(float(sensor['rot'][k]))>1e-5 for k in ('roll','pitch','yaw')):
            raise ValueError('Parking LiDAR mount rotation must be configured explicitly')
        sensor_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,10)
        self.create_subscription(String,'/vehicle/parking_telemetry',self.on_telemetry,1)
        self.create_subscription(String,'/parking/slots',self.on_slots,1)
        self.create_subscription(PointCloud2,'/velodyne_points',self.on_cloud,sensor_qos)
        self.create_subscription(PointStamped,'/parking/entrance',self.on_entrance,1)
        self.create_subscription(PoseStamped,'/parking/entrance_pose',self.on_entrance_pose,1)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,latch)
        self.create_subscription(String,'/navigation/planner_status',self.on_road_status,latch)
        self.create_subscription(String,'/behavior/traffic_light_constraint',self.on_road_traffic,1)
        self.publisher=self.create_publisher(String,'/parking/mission_status',1)
        self.mode_pub=self.create_publisher(String,'/parking/mode',1)
        self.command_pub=self.create_publisher(String,'/parking/control_preview',1)
        self.grid_pub=self.create_publisher(OccupancyGrid,'/parking/local_grid',sensor_qos)
        self.markers_pub=self.create_publisher(MarkerArray,'/parking/mission_markers',latch)
        self.path_pub=self.create_publisher(RosPath,'/parking/path',latch)
        self.corridor_pub=self.create_publisher(RosPath,'/parking/search_corridor',latch)
        if self.corridor is not None:
            reference=RosPath();reference.header.frame_id=self.frame;reference.header.stamp=self.get_clock().now().to_msg()
            for x,y,yaw in self.corridor.poses:
                item=PoseStamped();item.header=reference.header;item.pose.position.x=float(x);item.pose.position.y=float(y)
                item.pose.orientation.z=math.sin(yaw/2);item.pose.orientation.w=math.cos(yaw/2);reference.poses.append(item)
            self.corridor_pub.publish(reference)
        self.road_goal=self.create_publisher(PoseStamped,'/goal_pose',1)
        self.road_start=self.create_client(Trigger,'/mgeo/start')
        self.road_stop=self.create_client(Trigger,'/mgeo/stop')
        self.bridge_parameters=self.create_client(GetParameters,'/vehicle_command_bridge/get_parameters')
        self.create_service(Trigger,'/parking/cancel',self.cancel)
        self.create_service(Trigger,'/parking/reset',self.reset)
        self.create_service(Trigger,'/parking/resume_inside',self.resume_inside)
        self.create_service(Trigger,'/parking/reload_calibration',self.reload_calibration)
        self.create_timer(.05,self.tick)
        self.get_logger().info(f'Parking mission drive={drive}; guarded road proxy=127.0.0.1:{proxy_port}; entrance=/parking/entrance')

    def reset_search(self):
        self.search.reset();self.search_path=None;self.search_follower=None
        if self.mapped_bays is not None:self.mapped_bays.reset()
        if self.traced_bays is not None:self.traced_bays.reset()
        if self.corridor is not None:self.corridor.reset()
        self.search_blocked_since=None;self.free_candidates=[];self.search_scan_time=0.
        self.entry.route=None;self.entry.goal=None;self.entry_path=None;self.entry_follower=None
        self.road_authorized=False
        if self.entry_future is not None:self.entry_future.cancel()
        self.entry_future=None;self.entry_started=None;self.entry_retry=0.

    def load_calibration(self):
        measured=CameraParkingCalibration(self.cfg.get('calibration_file'))
        return (SensorPresetCalibration(self.cfg['sensor_file'],measured)
                if self.cfg.get('use_simulator_sensor_preset',False) else measured)

    @staticmethod
    def stamp(header):return header.stamp.sec+header.stamp.nanosec*1e-9

    def on_state(self,msg):
        stamp=self.stamp(msg.header)
        if self.state is not None and stamp<=self.stamp(self.state.header):return
        self.state=msg
        q=msg.pose.orientation;p=msg.pose.position
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
        self.state_pose_valid=(np.isfinite([p.x,p.y,yaw,msg.twist.linear.x,norm]).all() and .99<=norm<=1.01)
        if self.history and self.history[-1][2]!=msg.map_id:
            self.history.clear();self.grid=None
            if self.mission.phase!='NORMAL':self.mission.cancel()
        if msg.status==msg.VALID and self.state_pose_valid and msg.header.frame_id==self.frame:
            self.history.append((stamp,np.array([p.x,p.y,yaw]),msg.map_id))
        if self.saved_entrance is not None:
            entry=self.saved_entrance;self.saved_entrance=None
            if entry['map_id']==msg.map_id and entry['frame_id']==self.frame:
                self.mission.set_entrance(entry['xy'],entry['map_id'],entry['frame_id'],entry.get('yaw'))
                if self.cfg.get('navigate_to_entrance',True):self.queue_road_goal(entry['xy'],entry.get('yaw'))

    def on_telemetry(self,msg):
        try:
            data=json.loads(msg.data)
            if data['gear'] not in (1,2,3,4,5) or not math.isfinite(data['stamp_sec']):return
            geometry=[data[k] for k in ('wheelbase_m','width_m','front_overhang_m','rear_overhang_m')]
            if not all(math.isfinite(v) and 0<v<10 for v in geometry):return
            self.telemetry=data
        except (ValueError,KeyError,TypeError):return

    def on_slots(self,msg):
        try:
            self.slots=json.loads(msg.data)
            self.slots['slots']=[s for s in self.slots.get('slots',[]) if s.get('camera') not in self.excluded_cameras]
        except (ValueError,TypeError):self.slots={}

    def on_cloud(self,msg):self.cloud=msg

    def on_road_traffic(self,msg):
        try:self.traffic_constraint=json.loads(msg.data);self.traffic_received=time.monotonic()
        except (ValueError,TypeError):self.traffic_constraint=None

    def on_road_status(self,msg):
        try:self.status_reason=json.loads(msg.data).get('message','ROAD_STATUS_UNAVAILABLE')
        except (ValueError,TypeError):return

    def pose_at(self,stamp):
        if not self.history:raise ValueError('WAIT_POSE_HISTORY')
        rows=list(self.history);times=np.array([r[0] for r in rows]);index=int(np.searchsorted(times,stamp))
        if index<len(rows) and rows[index][0]==stamp:
            return rows[index][1].copy()
        if 0<index<len(rows):
            a,b=rows[index-1],rows[index]
            if b[0]-a[0]>.2 or a[2]!=b[2]:raise ValueError('POSE_HISTORY_GAP')
            fraction=(stamp-a[0])/(b[0]-a[0]);pose=a[1]+fraction*(b[1]-a[1]);pose[2]=a[1][2]+fraction*wrap(b[1][2]-a[1][2]);return pose
        nearest=rows[0] if index==0 else rows[-1]
        if abs(nearest[0]-stamp)>.1:raise ValueError('WAIT_TIME_ALIGNED_POSE')
        return nearest[1].copy()

    def on_entrance(self,msg):
        if self.mission.phase not in ('NORMAL','CANCELLED','PARKED'):
            self.status_reason='CANCEL_CURRENT_PARKING_BEFORE_NEW_ENTRANCE';return
        try:
            if self.state is None or self.state.status!=self.state.VALID:raise ValueError('WAIT_VEHICLE_STATE_BEFORE_SETTING_ENTRANCE')
            if abs(self.state.twist.linear.x)>.1:raise ValueError('STOP_BEFORE_SETTING_PARKING_ENTRANCE')
            if msg.header.frame_id!=self.frame:raise ValueError('ENTRANCE_FRAME_MUST_BE_'+self.frame)
            xy=[msg.point.x,msg.point.y]
            if self.mission.phase not in ('NORMAL','CANCELLED','PARKED'):self.mission.cancel()
            self.mission.set_entrance(xy,self.state.map_id,self.frame)
            self.reset_search();self.entry.goal=np.r_[xy,0.];self.clear_path()
            data=dict(xy=xy,map_id=self.state.map_id,frame_id=self.frame,source='RViz Publish Point')
            self.entrance_file.parent.mkdir(parents=True,exist_ok=True)
            temporary=self.entrance_file.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2));temporary.replace(self.entrance_file)
            if self.cfg.get('navigate_to_entrance',True):
                self.queue_road_goal(xy)
            self.get_logger().info(f'Parking entrance saved: {xy}, map={self.state.map_id}')
        except (ValueError,OSError) as error:self.status_reason=str(error);self.get_logger().warning(str(error))

    def on_entrance_pose(self,msg):
        if self.mission.phase not in ('NORMAL','CANCELLED','PARKED'):
            self.status_reason='CANCEL_CURRENT_PARKING_BEFORE_NEW_ENTRANCE';return
        if self.state is None or self.state.status!=self.state.VALID or abs(self.state.twist.linear.x)>.1:
            self.status_reason='STOP_BEFORE_SETTING_PARKING_ENTRANCE';return
        q=msg.pose.orientation
        norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
        if msg.header.frame_id!=self.frame or not .99<=norm<=1.01:
            self.status_reason='INVALID_ENTRANCE_POSE';return
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        xy=[msg.pose.position.x,msg.pose.position.y]
        try:
            if self.mission.phase not in ('NORMAL','CANCELLED','PARKED'):self.mission.cancel()
            self.mission.set_entrance(xy,self.state.map_id,self.frame,yaw)
            self.reset_search();self.entry.goal=np.r_[xy,yaw];self.clear_path()
            data=dict(xy=xy,yaw=yaw,map_id=self.state.map_id,frame_id=self.frame,source='RViz entrance pose')
            self.entrance_file.parent.mkdir(parents=True,exist_ok=True)
            temporary=self.entrance_file.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2));temporary.replace(self.entrance_file)
            current=self.pose_at(self.stamp(self.state.header))
            if entry_crossed(current,xy,yaw,self.entry.cfg['inside_m']):
                self.mission.phase='ENTRY_BRAKE';self.mission.stopped_since=None
                self.mission.reason='ALREADY_INSIDE_PARKING_ENTRY';self.road_stop_pending=True
            elif self.cfg.get('navigate_to_entrance',True):self.queue_road_goal(xy,yaw)
        except (ValueError,OSError) as error:self.status_reason=str(error)

    def queue_road_goal(self,xy,yaw=None):
        self.start_pending=None;self.route_request_time=None
        self.goal_stop_confirmed=False;self.goal_stop_future=None
        self.entry.route=None;self.start_reason='STOPPING_BEFORE_NEW_ROUTE';self.start_attempts=0;self.road_authorized=False
        self.entry.goal=np.r_[xy,yaw if yaw is not None else 0.]
        goal=PoseStamped();goal.header.frame_id=self.frame;goal.pose.orientation.w=1.
        try:
            if yaw is not None:
                q=self.state.pose.orientation
                current_yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
                map_path=Path(self.cfg.get('road_map_path') or (Path(get_package_share_directory('morai_navigation'))/'maps/katri'))
                target=road_goal(xy,current_yaw,map_path/'link_set.json',self.entry.cfg['max_gap_m'],
                    [self.state.pose.position.x,self.state.pose.position.y,current_yaw,self.state.twist.linear.x])
            else:target=np.r_[xy,0.]
            goal.pose.position.x=float(target[0]);goal.pose.position.y=float(target[1])
            goal.pose.orientation.z=math.sin(target[2]/2);goal.pose.orientation.w=math.cos(target[2]/2)
            self.pending_goal=goal
        except (ValueError,OSError) as error:
            self.pending_goal=None;self.start_reason=str(error);self.status_reason=str(error)

    def on_route(self,msg):
        if self.route_request_time is None or self.mission.entrance is None or not msg.poses:return
        if (self.stamp(msg.header)<self.route_request_time or msg.map_id!=self.mission.entrance['map_id'] or
                msg.header.frame_id!=self.frame):return
        poses=[]
        for item in msg.poses:
            p=item.pose.position;q=item.pose.orientation
            poses.append([p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
        if not self.entry.set_route(poses,self.mission.entrance['xy']):
            self.start_reason='ROAD_END_TOO_FAR_FROM_ENTRANCE';return
        if self.cfg.get('use_parking_road_follower',False):
            self.road_path=ParkingPath(np.array(poses),np.ones(len(poses),int),0.)
            self.road_follower=ParkingFollower(self.road_path,self.vehicle,8./3.6)
            self.road_route_stamp=[msg.header.stamp.sec,msg.header.stamp.nanosec]
            self.mission.phase='ROAD_APPROACH';self.mission.reason='FOLLOW_GLOBAL_ROAD_PATH'
            self.road_stop_pending=True;self.start_pending=None;self.start_reason='GLOBAL_ROAD_PATH_READY'
            self.publish_poses(self.road_path.poses)
            return
        if self.drive:
            self.start_pending=True;self.start_reason='WAIT_ROAD_CONTROLLER_READY'
            self.start_deadline=self.get_clock().now().nanoseconds*1e-9+45.

    def update_road_request(self,valid,now):
        # Explicit stop acknowledgement prevents the old active mission from
        # rejecting a replacement goal. Keep the proxy braked until a new start.
        if self.pending_goal is not None:
            # The dedicated stack owns the only sender and has no legacy
            # path_tracker /mgeo/stop service. Its own brake command plus fresh
            # standstill feedback is the acknowledgement in this mode.
            if getattr(self,'cfg',{}).get('dedicated_parking_stack',False):
                if not (valid and self.bridge_verified and abs(self.state.twist.linear.x)<.05):
                    self.start_reason='WAIT_PARKING_STANDSTILL';return
                self.goal_stop_confirmed=True
            if not self.goal_stop_confirmed:
                if self.goal_stop_future is None and self.road_stop.service_is_ready():
                    self.goal_stop_future=self.road_stop.call_async(Trigger.Request())
                elif self.goal_stop_future is not None and self.goal_stop_future.done():
                    response=self.goal_stop_future.result();self.goal_stop_future=None
                    self.goal_stop_confirmed=bool(response and response.success)
                    if not self.goal_stop_confirmed:self.start_reason='WAIT_ROAD_STOP_ACK'
                return
            if valid and self.road_goal.get_subscription_count()>0 and abs(self.state.twist.linear.x)<.05:
                self.pending_goal.header.stamp=self.get_clock().now().to_msg();self.route_request_time=now
                self.road_goal.publish(self.pending_goal);self.pending_goal=None
                self.start_reason='WAIT_NEW_ROAD_ROUTE'
        if self.start_pending is True and now>=self.next_start and self.mission.phase=='NORMAL':
            if now>self.start_deadline:
                self.start_pending=None;self.start_reason='ROAD_START_TIMEOUT: '+self.start_reason
            elif self.bridge_verified and valid and self.road_start.service_is_ready():
                self.start_pending=self.road_start.call_async(Trigger.Request());self.start_attempts+=1
        elif self.start_pending not in (None,True) and self.start_pending.done():
            response=self.start_pending.result()
            self.start_reason=response.message if response else 'ROAD_START_NO_RESPONSE'
            self.road_authorized=bool(response and response.success)
            self.start_pending=None if self.road_authorized else True
            self.next_start=now+.5

    def cancel(self,req,res):
        self.mission.cancel();self.road_authorized=False;self.road_stop_pending=True;self.reset_search();self.clear_path();res.success=True;res.message='Parking cancelled; remains braked until reset';return res

    def resume_inside(self,req,res):
        """Explicit stopped-vehicle recovery inside the selected parking lot."""
        try:
            now=self.get_clock().now().nanoseconds*1e-9
            if (self.state is None or self.state.status!=self.state.VALID or
                    not 0<=now-self.stamp(self.state.header)<=.3):raise ValueError('WAIT_FRESH_VEHICLE_STATE')
            if abs(self.state.twist.linear.x)>.05:raise ValueError('STOP_BEFORE_RESUMING_PARKING')
            if self.drive and not self.bridge_verified:raise ValueError('WAIT_VERIFIED_PROXY')
            pose=self.pose_at(self.stamp(self.state.header))
            if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):raise ValueError('WAIT_FRESH_PARKING_GRID')
            recovery_target=None
            if self.restore_camera_status is not None:
                recovery_target=self.traced_bays.restore_camera_target(self.restore_camera_status,self.vehicle,pose,now)
                if recovery_target is None:raise ValueError('PREVIOUS_CAMERA_TARGET_RESTORE_REJECTED')
                if self.corridor is not None:self.corridor.allow_existing_overlap(self.grid,recovery_target,pose,self.vehicle)
            if self.corridor is not None and self.traced_bays is not None:
                # A verified mapped aisle establishes that we are inside; a
                # stale entrance click must not prevent in-lot exploration.
                nearest=self.corridor.locate(pose)
                recovering_bay=recovery_target is not None and self.corridor.target_alignment_zone(recovery_target,pose)
                if (self.state.map_id!=self.cfg.get('parking_map_id',1) or
                        (np.linalg.norm(self.corridor.xy[nearest]-pose[:2])>3. and not recovering_bay) or
                        not self.corridor.maneuver_grid(self.grid,recovery_target).pose_clear(pose,self.vehicle)):
                    raise ValueError('VEHICLE_NOT_ON_VERIFIED_PARKING_AISLE')
                origin=self.corridor.poses[0]
                entry=dict(xy=origin[:2],yaw=float(origin[2]),map_id=self.state.map_id,frame_id=self.frame)
            else:entry=json.loads(self.entrance_file.read_text())
            if (entry['map_id'],entry['frame_id'])!=(self.state.map_id,self.frame):raise ValueError('ENTRANCE_MAP_MISMATCH')
            if entry.get('yaw') is None:raise ValueError('DIRECTED_ENTRANCE_REQUIRED')
            forward=np.array([math.cos(entry['yaw']),math.sin(entry['yaw'])])
            delta=pose[:2]-entry['xy']
            if self.traced_bays is None and not self.cfg.get('minimum_interior_progress_m',8.)<=float(delta@forward)<=self.search.cfg['radius_m']:
                raise ValueError('VEHICLE_NOT_INSIDE_PARKING_LOT')
            if np.linalg.norm(delta)>self.search.cfg['radius_m']:raise ValueError('OUTSIDE_PARKING_SEARCH_RANGE')
            if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):raise ValueError('WAIT_FRESH_PARKING_GRID')
            self.mission.cancel();self.mission.set_entrance(entry['xy'],entry['map_id'],self.frame,entry['yaw'])
            self.reset_search();self.search.update(pose,now)
            if self.corridor is not None:self.corridor.index=self.corridor.locate(pose)
            self.mission.phase='SEARCH';self.mission.search_since=now;self.mission.reason='RESUMED_INTERIOR_SEARCH'
            if recovery_target is not None:self.mission.target=recovery_target;self.restore_camera_status=None
            self.pending_goal=None;self.start_pending=None;self.road_stop_pending=True;self.clear_path()
            res.success=True;res.message='Interior search resumed; only approved standard angled bays are selectable'
        except (ValueError,OSError,KeyError,TypeError) as error:res.success=False;res.message=str(error)
        return res

    def reset(self,req,res):
        try:
            if self.state is None:raise ValueError('WAIT_VEHICLE_STATE')
            self.mission.reset(self.state.twist.linear.x);self.reset_search();self.clear_path();res.success=True;res.message='Road mode restored; leave entry radius before automatic rearm'
        except ValueError as error:res.success=False;res.message=str(error)
        return res

    def reload_calibration(self,req,res):
        try:
            if self.mission.phase=='FOLLOW':raise ValueError('Cannot replace calibration during parking motion')
            self.calibration=self.load_calibration()
            res.success=bool(self.calibration.entries);res.message='Calibration loaded' if res.success else 'Calibration profile missing'
        except (ValueError,KeyError) as error:res.success=False;res.message=str(error)
        return res

    def build_grid(self,now):
        msg=self.cloud
        if msg is None:raise ValueError('WAIT_LIDAR_POINTS')
        stamp=self.stamp(msg.header)
        if not 0<=now-stamp<=.5:raise ValueError('WAIT_FRESH_LIDAR')
        if stamp==self.cloud_key:return
        if msg.header.frame_id not in ('velodyne','base_link'):raise ValueError('LIDAR_FRAME_NOT_CONFIGURED')
        records=point_cloud2.read_points_numpy(msg,field_names=('x','y','z'),skip_nans=True)
        points=np.asarray(records,dtype=float).reshape(-1,3)
        if len(points)>100000:raise ValueError('LIDAR_POINT_LIMIT')
        if msg.header.frame_id=='velodyne':points=points+self.sensor_position
        if not np.isfinite(points).all():raise ValueError('NONFINITE_LIDAR')
        plane=fit_ground(points,self.vehicle);height=points[:,2]-points[:,:2]@plane[:2]-plane[2]
        body=(points[:,0]>-self.vehicle.rear-.1)&(points[:,0]<self.vehicle.front+.1)&(np.abs(points[:,1])<self.vehicle.half_width+.1)
        ground=points[(np.abs(height)<.12)&~body]
        obstacles=points[((height>.15)&(height<2.7)|(height<-.25))&~body]
        pose=self.pose_at(stamp)
        observation_cfg=self.cfg.get('parking_grid',{})
        grid=observed_grid(ground,obstacles,pose,self.sensor_position[:2],self.vehicle,stamp,self.state.map_id,self.frame,
            resolution=observation_cfg.get('resolution_m',.2),
            obstacle_padding_m=observation_cfg.get('obstacle_padding_m',.2),
            occlusion_clearance_m=observation_cfg.get('occlusion_clearance_m',.3),
            obstacle_ray_carving=observation_cfg.get('obstacle_ray_carving',False))
        grid.ground_plane=plane
        self.grid=grid;self.plane=plane;self.cloud_key=stamp;self.grid_reason='OBSERVED_GRID_VALID'
        message=OccupancyGrid();message.header=msg.header;message.header.frame_id=self.frame
        message.info.resolution=grid.resolution;message.info.width=grid.data.shape[1];message.info.height=grid.data.shape[0]
        message.info.origin.position.x=grid.origin[0];message.info.origin.position.y=grid.origin[1];message.info.origin.orientation.w=1.
        message.data=grid.data.ravel().tolist();self.grid_pub.publish(message)

    def drain_proxy(self):
        for _ in range(100):
            try:packet,_=self.proxy.recvfrom(512)
            except BlockingIOError:break
            if valid_road_packet(packet):self.proxy_packet=packet;self.proxy_seen=time.monotonic()

    def tick(self):
        now=self.get_clock().now().nanoseconds*1e-9;self.drain_proxy();state=self.state
        pose=None;intent=None;valid=False
        if state is not None:
            valid=(self.state_pose_valid and state.status==state.VALID and state.header.frame_id==self.frame and
                0<=now-self.stamp(state.header)<=.3 and state.status_packet_length in (181,245))
            if valid:
                pose=self.pose_at(self.stamp(state.header));self.last_layout=state.status_packet_length
                previous_phase=self.mission.phase
                self.mission.observe(pose,state.twist.linear.x,self.stamp(state.header),state.map_id,self.frame,now)
                if previous_phase=='NORMAL' and self.mission.phase=='ENTRY_BRAKE':self.road_stop_pending=True
                if (self.mission.phase in ('NORMAL','ROAD_APPROACH') and self.pending_goal is None and self.entry.ready(pose)):
                    self.mission.phase='ENTRY_HANDOVER_BRAKE';self.mission.reason='ROAD_END_HANDOVER_STOP'
                    self.entry_started=now;self.road_stop_pending=True;self.start_pending=None
                if now-self.last_grid_build>=.15:
                    self.last_grid_build=now
                    try:self.build_grid(now)
                    except (ValueError,TypeError) as error:self.grid_reason=str(error)
        telemetry=self.telemetry
        telemetry_valid=(valid and telemetry is not None and telemetry['map_id']==state.map_id and
                         telemetry['frame_id']==self.frame and 0<=now-telemetry['stamp_sec']<=.3)
        if telemetry_valid:self.last_gear=telemetry['gear'] if telemetry['gear'] in (1,2,3,4) else 4
        if (getattr(self,'auto_search_pending',False) and self.mission.phase=='NORMAL' and
                self.mission.entrance is None and telemetry_valid and self.corridor is not None and
                self.grid is not None and self.grid.fresh(now,state.map_id,self.frame) and abs(state.twist.linear.x)<.05):
            nearest=self.corridor.locate(pose)
            if self.corridor.station[nearest]>=8.:
                response=self.resume_inside(Trigger.Request(),Trigger.Response())
                if response.success:self.auto_search_pending=False
        if self.mission.phase!='NORMAL':
            intent=self.mission.stop(self.last_gear,'WAIT_FRESH_VEHICLE_STATE')
            if valid and telemetry_valid:
                actual=[telemetry['wheelbase_m'],telemetry['width_m']/2,
                        telemetry['wheelbase_m']+telemetry['front_overhang_m'],telemetry['rear_overhang_m']]
                configured=[self.vehicle.wheelbase,self.vehicle.half_width,self.vehicle.front,self.vehicle.rear]
                if max(abs(a-b) for a,b in zip(actual,configured))>.12:
                    self.mission.reason='VEHICLE_GEOMETRY_MISMATCH'
                    intent=self.mission.stop(self.last_gear)
                else:
                    if self.mission.phase=='ROAD_APPROACH':
                        intent=self.road_approach_command(pose,state.twist.linear.x,now)
                    elif self.mission.phase in ('ENTRY_HANDOVER_BRAKE','ENTRY_CONNECTOR'):
                        intent=self.entry_command(pose,state.twist.linear.x,now)
                    else:
                        self.advance_search(pose,now)
                        intent=self.mission.command(pose,state.twist.linear.x,self.last_gear,self.parking_grid(),now,state.map_id,self.frame)
                    if (self.unmarked or self.mobile_search) and self.mission.phase=='FOLLOW' and not self.search.inside(self.vehicle.footprint(pose)):
                        self.mission.cancel();self.mission.reason='OUTSIDE_PARKING_SEARCH_AREA'
                        intent=self.mission.stop(self.last_gear)
                    if (self.unmarked or self.mobile_search) and self.mission.phase=='SEARCH':
                        intent=self.explore(pose,state.twist.linear.x,now)
            if intent is not None and intent['gear']!=self.last_gear and (not valid or abs(state.twist.linear.x)>.05):
                intent=self.mission.stop(self.last_gear,'GEAR_CHANGE_REQUIRES_STANDSTILL')
        if self.drive and not self.bridge_verified:
            self.status_reason='VERIFY_GUARDED_ROAD_PROXY_PORT'
            if self.bridge_check is None and self.bridge_parameters.service_is_ready():
                request=GetParameters.Request();request.names=['command_port'];self.bridge_check=self.bridge_parameters.call_async(request)
                self.bridge_check_started=time.monotonic()
            elif self.bridge_check is not None and self.bridge_check.done():
                response=self.bridge_check.result()
                self.bridge_verified=bool(response and response.values and response.values[0].integer_value==self.proxy.getsockname()[1])
                if not self.bridge_verified:self.status_reason='ROAD_BRIDGE_MUST_TARGET_PROXY_NOT_MORAI'
                self.bridge_check=None
            elif self.bridge_check is not None and time.monotonic()-self.bridge_check_started>3.:
                self.bridge_check.cancel();self.bridge_check=None
                self.status_reason='RETRY_PROXY_PARAMETER_VERIFICATION'
        if self.drive and self.bridge_verified:
            if self.mission.phase=='NORMAL':
                if self.pending_goal is not None or not self.road_authorized:
                    if self.last_layout is not None:self.sender.sendto(parking_packet(0.,0.,self.last_gear,True,self.last_layout),self.destination)
                elif valid and time.monotonic()-self.proxy_seen<=.3 and self.proxy_packet is not None:
                    self.sender.sendto(self.proxy_packet,self.destination);self.last_sent='GUARDED_ROAD'
                elif self.last_sent=='GUARDED_ROAD' and self.last_layout is not None:
                    self.sender.sendto(parking_packet(0.,0.,self.last_gear,True,self.last_layout),self.destination)
            elif intent is not None and self.last_layout is not None:
                self.sender.sendto(parking_packet(intent['speed_mps'],intent['steering_rad'],intent['gear'],intent['stop'],self.last_layout,speed_limit_mps=8./3.6 if self.mission.phase in ('ROAD_APPROACH','ENTRY_CONNECTOR','SEARCH') else 5./3.6),self.destination)
                self.last_sent='PARKING'
        if self.road_stop_pending and self.road_stop.service_is_ready():
            self.road_stop.call_async(Trigger.Request());self.road_stop_pending=False;self.start_pending=None
        self.update_road_request(valid,now)
        command=dict(stamp_sec=now,mode=self.mission.phase,drive_enabled=self.drive,command=intent)
        self.command_pub.publish(String(data=json.dumps(command,allow_nan=False)))
        status=dict(command,reason=self.mission.reason,grid_reason=self.grid_reason,frame_id=self.frame,
            vehicle_state_valid=bool(valid),gear_feedback_valid=bool(telemetry_valid),
            parking_grid_fresh=bool(valid and self.grid is not None and self.grid.fresh(now,state.map_id,self.frame)),
            control_owner='ROAD_PROXY' if self.mission.phase=='NORMAL' else 'PARKING',
            proxy_configuration_verified=self.bridge_verified if self.drive else None,
            entrance=None if self.mission.entrance is None else dict(self.mission.entrance,xy=self.mission.entrance['xy'].tolist()),
            calibration_cameras=list(self.calibration.entries),ground_plane=None if self.plane is None else self.plane.tolist(),
            calibration_source='MORAI_SENSOR_PRESET_AND_MEASURED_LIDAR_PLANE' if isinstance(self.calibration,SensorPresetCalibration) else 'HELD_OUT_POINT_VALIDATED_PROFILE',
            selected_slot=None if self.mission.target is None else self.mission.target['id'],
            selected_slot_source=None if self.mission.target is None else self.mission.target.get('source'),
            road_status=self.status_reason,start_status=self.start_reason,start_attempts=self.start_attempts,
            road_endpoint=None if self.entry.route is None else self.entry.route[-1].tolist(),
            entry_connector_target=None if self.entry.goal is None else self.entry.goal.tolist(),search=dict(self.search.status(),strategy='CAMERA_MARKINGS_AND_VISUAL_OCCUPANCY' if self.cfg.get('parking_space_mode')=='camera_markings' else 'TRACED_STANDARD_ANGLED_SEARCH' if self.traced_bays is not None else 'CAMERA_BAYS_IN_MAPPED_AREAS' if self.mapped_bays is not None else 'MARKED_BAY_SEARCH' if not self.unmarked else 'OBSERVED_FREE_SPACE') if (self.unmarked or self.mobile_search) else None,
            parking_marking_display=self.marking_display_status,parking_space_mode=self.cfg.get('parking_space_mode','marked'),geometry=asdict(self.vehicle))
        self.publisher.publish(String(data=json.dumps(status,allow_nan=False)))
        self.mode_pub.publish(String(data=json.dumps(dict(stamp_sec=now,mode=self.mission.phase,parking_active=self.mission.phase!='NORMAL'))))
        if now-self.last_status>.5:self.last_status=now;self.render(now)

    def road_approach_command(self,pose,speed,now):
        if self.road_path is None or self.road_follower is None:return self.mission.stop(self.last_gear,'WAIT_GLOBAL_ROAD_PATH')
        cap,signal=traffic_constraint_limit(self.traffic_constraint,now,time.monotonic()-self.traffic_received,
            self.road_route_stamp,self.state.map_id,self.frame,15./3.6)
        if cap<=0:
            self.mission.reason='ROAD_TRAFFIC: '+signal;return self.mission.stop(self.last_gear)
        if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):
            self.mission.reason='ROAD_WAIT_FRESH_GRID';return self.mission.stop(self.last_gear)
        poses=entry_horizon(self.road_path.poses[self.road_follower.index:],max(4.,abs(speed)*.5+speed*speed/2+1.))
        if not self.grid.sweep_clear(np.vstack((pose,poses)),self.vehicle):
            self.mission.reason='ROAD_OBSERVED_PATH_BLOCKED';return self.mission.stop(self.last_gear)
        result=self.road_follower.command(pose,speed,self.last_gear,now)
        curvature=abs(math.tan(result['steering_rad'])/self.vehicle.wheelbase)
        result['speed_mps']=min(result['speed_mps'],cap,8./3.6,math.sqrt(1.2/max(curvature,1e-6)))
        self.mission.reason='ROAD_APPROACH: '+result['reason'];return result

    def entry_command(self,pose,speed,now):
        if self.entry_started is not None and now-self.entry_started>60.:
            self.mission.phase='FAULT';self.mission.reason='ENTRY_CONNECTOR_TIMEOUT'
            return self.mission.stop(self.last_gear)
        if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):
            self.mission.reason='ENTRY_WAIT_FRESH_GRID';return self.mission.stop(self.last_gear)
        entrance=self.mission.entrance
        yaw=entrance.get('yaw')
        if yaw is not None and entry_crossed(pose,entrance['xy'],yaw,self.entry.cfg['inside_m']):
            self.mission.reason='ENTRY_CROSSED_STOPPING'
            if abs(speed)<.05:
                self.mission.phase='ENTRY_BRAKE';self.mission.stopped_since=None
                self.entry_path=None;self.entry_follower=None;self.clear_path()
            return self.mission.stop(self.last_gear)
        if self.mission.phase=='ENTRY_HANDOVER_BRAKE':
            if abs(speed)>.05:return self.mission.stop(self.last_gear,'ENTRY_WAIT_STANDSTILL')
            if self.entry_future is not None and self.entry_future.done():
                try:path=self.entry_future.result()
                except Exception as error:path=None;self.status_reason='ENTRY_PLANNER_ERROR: '+str(error)
                self.entry_future=None
                if (path is not None and self.entry_epoch==self.mission.plan_epoch and
                        np.linalg.norm(path.poses[0,:2]-pose[:2])<.2 and self.grid.sweep_clear(entry_horizon(path.poses),self.vehicle)):
                    self.entry_path=path;self.entry_follower=ParkingFollower(path,self.vehicle,self.entry.cfg['speed_mps'])
                    self.mission.phase='ENTRY_CONNECTOR';self.mission.reason='FOLLOW_OBSERVED_ENTRY_CONNECTOR'
                    self.publish_poses(path.poses)
                else:self.mission.reason='NO_OBSERVED_DRIVABLE_ENTRY_CONNECTOR'
                self.entry_retry=now+.5
            if self.entry_path is None:
                if self.entry_future is None and now>=self.entry_retry:
                    entrance=self.mission.entrance
                    yaw=entrance.get('yaw')
                    if yaw is None:yaw=math.atan2(entrance['xy'][1]-pose[1],entrance['xy'][0]-pose[0])
                    self.entry_epoch=self.mission.plan_epoch
                    self.entry_future=self.pool.submit(forward_entry_path,pose.copy(),entrance['xy'].copy(),yaw,
                        self.grid,self.vehicle,self.entry.cfg['max_gap_m'],self.entry.cfg['inside_m'],3.)
                    self.mission.reason='PLANNING_OBSERVED_ENTRY_CONNECTOR'
                return self.mission.stop(self.last_gear)
        path=self.entry_path
        if path is None:return self.mission.stop(self.last_gear,'WAIT_ENTRY_PATH')
        remaining=entry_horizon(path.poses[self.entry_follower.index:],max(3.,abs(speed)*.5+speed*speed/2+1.))
        if not self.grid.sweep_clear(np.vstack((pose,remaining)),self.vehicle):
            self.entry_path=None;self.entry_follower=None;self.mission.phase='ENTRY_HANDOVER_BRAKE'
            self.mission.reason='ENTRY_CONNECTOR_BLOCKED';return self.mission.stop(self.last_gear)
        goal=path.poses[-1]
        if np.linalg.norm(pose[:2]-goal[:2])<.2 and abs(wrap(pose[2]-goal[2]))<math.radians(12):
            self.mission.reason='ENTRY_CROSSED_STOPPING'
            if abs(speed)<.05:
                self.mission.phase='ENTRY_BRAKE';self.mission.stopped_since=None
                self.entry_path=None;self.entry_follower=None;self.clear_path()
            return self.mission.stop(self.last_gear)
        result=self.entry_follower.command(pose,speed,self.last_gear,now)
        result['speed_mps']=min(result['speed_mps'],self.entry.cfg['speed_mps'],math.sqrt(1.2/max(abs(math.tan(result['steering_rad'])/self.vehicle.wheelbase),1e-6)))
        self.mission.reason='ENTRY_CONNECTOR: '+result['reason']
        return result

    def advance_search(self,pose,now):
        if self.future is not None and self.future.done():
            if self.plan_epoch!=self.mission.plan_epoch or self.mission.phase!='PLANNING':
                self.future=None
                return
            try:path=self.future.result()
            except Exception as error:path=None;self.status_reason='PLANNER_ERROR: '+str(error)
            if path is not None and self.unmarked and (self.grid is None or not self.search.sweep_clear(path.poses,self.grid)):path=None
            if self.grid is not None and self.grid.fresh(now,self.state.map_id,self.frame):
                if self.mission.accept_plan(path,self.plan_epoch,pose,self.parking_grid()):self.publish_path()
            elif self.mission.phase=='PLANNING':self.mission.phase='SEARCH';self.mission.reason='WAIT_FRESH_PARKING_GRID'
            self.future=None;self.retry_after=now+1.
        if self.mission.phase!='SEARCH' or self.future is not None or now<self.retry_after:return
        if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):
            self.mission.reason='WAIT_FRESH_PARKING_GRID';return
        # Once selected, geometry and goal stay fixed even when the camera or
        # LiDAR no longer sees every line, or our own body enters the bay.
        # Fresh occupancy still gates every new motion; unknown never frees.
        if self.mission.target is not None:
            self.submit_parking_plan(self.mission.target,pose,now)
            return
        if self.unmarked or self.mobile_search:
            if self.search.update(pose,now):
                self.mission.phase='SEARCH_EXHAUSTED';self.mission.reason=self.search.exhausted;return
        if self.unmarked:
            if now-self.search_scan_time>=.3:
                self.search_scan_time=now
                self.free_candidates=self.search.candidates(self.grid,now)
            candidates=[c for c in self.free_candidates if 0<=now-c['observed_stamp']<=.5
                        and self.grid.polygon_clear(c['corners'])]
            reasons=[]
        elif self.cfg.get('parking_space_mode')=='camera_markings':
            observed,errors=projected_parking_markings(self.slots,self.calibration,self.pose_at,
                getattr(self.grid,'ground_plane',None),now)
            candidates,reasons=self.traced_bays.camera_targets(observed,self.vehicle,pose,now)
            reasons+=errors
            self.selection_rejections=reasons
            self.free_candidates=candidates
        elif self.traced_bays is not None:
            candidates=self.traced_bays.candidates(self.grid,pose,self.vehicle,now);reasons=[]
            self.free_candidates=candidates
        else:
            if not self.calibration.entries:
                self.mission.reason='WAIT_CAMERA_CALIBRATION';return
            candidates,reasons=calibrated_free_slots(self.slots,self.calibration,self.pose_at,self.grid,self.vehicle,now)
            if self.mapped_bays is not None:
                candidates=self.mapped_bays.filter_candidates(candidates,self.state.map_id,self.frame)
            self.free_candidates=candidates
        candidates=[c for c in candidates if now>=self.failed_slots.get(c['id'],0.)]
        if self.mobile_search and not self.unmarked and self.traced_bays is None:
            # Wait until the vehicle and the entire marked bay are inside the
            # lot, beyond the configured entrance exclusion band.
            entrance=self.mission.entrance
            minimum=self.cfg.get('minimum_interior_progress_m',0.)
            if entrance is not None and entrance.get('yaw') is not None:
                forward=np.array([math.cos(entrance['yaw']),math.sin(entrance['yaw'])])
                progress=float((pose[:2]-entrance['xy'])@forward)
                if progress<minimum:
                    self.mission.reason='DRIVE_DEEPER_INTO_PARKING_LOT';return
                candidates=[c for c in candidates if np.min((c['corners']-entrance['xy'])@forward)>=minimum]
            candidates=[c for c in candidates if self.search.inside(c['corners'])]
        if not candidates:self.mission.reason='SEARCH: '+(', '.join(reasons) or ('NO_CONFIRMED_FREE_SPACE' if self.unmarked else 'NO_FRESH_COMPLETE_SLOT'));return
        # Stop exploration before snapshotting a parking plan.
        if abs(self.state.twist.linear.x)>.05:
            self.search_path=None;self.search_follower=None
            self.mission.reason='STOP_TO_EVALUATE_FREE_SPACE';return
        self.search_path=None;self.search_follower=None
        self.submit_parking_plan(candidates[0],pose,now)

    def submit_parking_plan(self,candidate,pose,now):
        if (self.corridor is not None and self.cfg.get('parking_space_mode')=='camera_markings' and
                not candidate.get('approach_complete') and not self.corridor.target_alignment_zone(candidate,pose) and
                not self.corridor.target_approach_ready(candidate,pose)):
            self.mission.target=candidate
            self.mission.reason='APPROACHING_TARGET_AISLE'
            return
        candidate['approach_complete']=True
        self.search_path=None;self.search_follower=None
        if abs(self.state.twist.linear.x)>.05:
            self.mission.reason='STOP_TO_REPLAN_SAME_SLOT';return
        if (np.linalg.norm(pose[:2]-candidate['goal'][:2])<=.15 and
                abs(wrap(pose[2]-candidate['goal'][2]))<math.radians(4) and
                all(cv2.pointPolygonTest(candidate['corners'].astype(np.float32),tuple(p),False)>=0
                    for p in self.vehicle.body_footprint(pose))):
            self.mission.target=candidate;self.mission.phase='FINALIZE';self.mission.reason='WAIT_PARK_GEAR_ACK'
            return
        if self.corridor is not None:self.corridor.allow_existing_overlap(self.grid,candidate,pose,self.vehicle)
        self.plan_epoch=self.mission.begin_plan(candidate)
        if self.plan_epoch is None:return
        self.mission.reason='PLANNING_COMPLETE_PARKING_MANEUVER'
        self.future=self.pool.submit(complete_parking_path,pose.copy(),candidate,self.parking_grid(),
                                     self.planning_vehicle,self.corridor,max_seconds=12.)

    def parking_grid(self):
        grid=self.grid
        corridor=getattr(self,'corridor',None)
        if grid is not None and corridor is not None:
            return corridor.maneuver_grid(grid,self.mission.target)
        return grid

    def make_search_path(self,pose,grid,preferred_yaw=None):
        if self.corridor is not None:
            grid=self.corridor.maneuver_grid(grid)
            recovery=self.corridor.aisle_recovery(pose,grid,self.planning_vehicle)
            if recovery is not None:return recovery
            path=self.corridor.window(pose,grid,self.planning_vehicle,allow_adjust=abs(self.state.twist.linear.x)<.05)
            return path if path is not None and self.search.sweep_clear(path.poses,grid) else None
        return self.search.exploration_path(pose,grid,preferred_yaw)

    def explore(self,pose,speed,now):
        """Short forward arcs in freshly observed space, with bounded waiting."""
        if self.mission.target is not None and self.mission.reason!='APPROACHING_TARGET_AISLE':
            return self.mission.stop(self.last_gear,'HOLD_LOCKED_PARKING_SLOT')
        if self.search.exhausted:
            self.mission.phase='SEARCH_EXHAUSTED'
            self.mission.reason=self.search.exhausted
            return self.mission.stop(self.last_gear)
        if self.mission.reason=='STOP_TO_EVALUATE_FREE_SPACE':
            return self.mission.stop(self.last_gear)
        if self.grid is None or not self.grid.fresh(now,self.state.map_id,self.frame):
            self.mission.reason='WAIT_FRESH_PARKING_GRID'
            return self.mission.stop(self.last_gear)
        if self.search_path is None:
            if abs(speed)>.05:return self.mission.stop(self.last_gear,'STOP_BEFORE_SEARCH_REPLAN')
            self.search_path=self.make_search_path(pose,self.grid,
                self.mission.entrance.get('yaw') if self.mobile_search and self.cfg.get('interior_search_direction')=='straight' and self.mission.entrance else None)
            if self.search_path is None:
                if self.search_blocked_since is None:self.search_blocked_since=now
                self.mission.reason='WAIT_OBSERVED_SEARCH_PATH'
                return self.mission.stop(self.last_gear)
            self.search_blocked_since=None
            self.search_follower=ParkingFollower(self.search_path,self.vehicle,min(self.search.cfg['speed_mps'],.7) if np.any(self.search_path.directions<0) else self.search.cfg['speed_mps'])
            self.publish_poses(self.search_path.poses)
        if (self.mobile_search and np.all(self.search_path.directions>0) and np.linalg.norm(self.search_path.poses[-1,:2]-pose[:2])<(4. if self.corridor is not None else 3.)):
            preferred=self.mission.entrance.get('yaw') if self.cfg.get('interior_search_direction')=='straight' and self.mission.entrance else None
            next_path=self.make_search_path(pose,self.grid,preferred)
            if next_path is not None:
                self.search_path=next_path
                self.search_follower=ParkingFollower(next_path,self.vehicle,self.search.cfg['speed_mps'])
                self.publish_poses(next_path.poses)
        remaining=self.search_path.poses[self.search_follower.index:]
        if not self.search.sweep_clear(np.vstack((pose,remaining)),self.grid):
            self.search_path=None;self.search_follower=None
            self.mission.reason='SEARCH_PATH_BLOCKED'
            return self.mission.stop(self.last_gear)
        endpoint=self.search_path.poses[-1]
        if np.linalg.norm(endpoint[:2]-pose[:2])<.2:
            if abs(speed)<.05:
                if self.corridor is not None and np.any(self.search_path.directions<0):self.corridor.index=self.corridor.locate(pose)
                self.search_path=None;self.search_follower=None
            self.mission.reason='SEARCH_WAYPOINT_STOP'
            return self.mission.stop(self.last_gear)
        result=self.search_follower.command(pose,speed,self.last_gear,now)
        result['speed_mps']=min(result['speed_mps'],self.search.cfg['speed_mps'],math.sqrt(1.2/max(abs(math.tan(result['steering_rad'])/self.vehicle.wheelbase),1e-6)))
        self.mission.reason='PARKING_SEARCH: '+result['reason']
        return result

    def publish_poses(self,poses):
        message=RosPath();message.header.frame_id=self.frame;message.header.stamp=self.get_clock().now().to_msg()
        for x,y,yaw in poses:
            pose=PoseStamped();pose.header=message.header;pose.pose.position.x=float(x);pose.pose.position.y=float(y)
            pose.pose.orientation.z=math.sin(yaw/2);pose.pose.orientation.w=math.cos(yaw/2);message.poses.append(pose)
        self.path_pub.publish(message)

    def publish_path(self):
        self.publish_poses(self.mission.path.poses)

    def clear_path(self):
        message=RosPath();message.header.frame_id=self.frame;message.header.stamp=self.get_clock().now().to_msg()
        self.path_pub.publish(message)

    def render(self,now):
        result=MarkerArray();delete=Marker();delete.action=Marker.DELETEALL;result.markers.append(delete)
        def marker(kind,identifier,color):
            m=Marker();m.header.frame_id=self.frame;m.header.stamp=self.get_clock().now().to_msg();m.ns='parking_mission';m.id=identifier;m.type=kind;m.action=Marker.ADD
            m.pose.orientation.w=1.;m.color.r,m.color.g,m.color.b,m.color.a=color;return m
        if self.mission.entrance is not None:
            e=self.mission.entrance['xy'];m=marker(Marker.CYLINDER,1,(.1,.8,1.,.35));m.pose.position.x=e[0];m.pose.position.y=e[1];m.scale.x=m.scale.y=self.mission.radius*2;m.scale.z=.1;result.markers.append(m)
            if self.mission.entrance.get('yaw') is not None:
                arrow=marker(Marker.ARROW,4,(.1,.8,1.,1.));arrow.pose.position.x=float(e[0]);arrow.pose.position.y=float(e[1])
                arrow.pose.orientation.z=math.sin(self.mission.entrance['yaw']/2);arrow.pose.orientation.w=math.cos(self.mission.entrance['yaw']/2)
                arrow.scale.x=3.;arrow.scale.y=.3;arrow.scale.z=.3;result.markers.append(arrow)
            text=marker(Marker.TEXT_VIEW_FACING,2,(1.,1.,1.,1.));text.pose.position.x=e[0];text.pose.position.y=e[1];text.pose.position.z=3.;text.scale.z=1.
            text.text=f"PARKING {'DRIVE' if self.drive else 'PREVIEW'}\n{self.mission.phase}\n{self.mission.reason}"
            if self.mission.phase=='NORMAL' and self.status_reason!='WAIT_ENTRANCE_POINT':text.text+='\n'+self.status_reason[:110]
            result.markers.append(text)
        if self.mission.target is not None:
            m=marker(Marker.LINE_STRIP,3,(1.,.2,1.,1.));m.scale.x=.15
            for x,y in np.vstack((self.mission.target['corners'],self.mission.target['corners'][0])):m.points.append(Point(x=float(x),y=float(y),z=.2))
            result.markers.append(m)
        if self.unmarked or self.mobile_search:
            displayed=self.free_candidates
            observed=[];display_reasons=[]
            if (self.cfg.get('show_live_parking_markings',False) and self.state is not None and self.grid is not None and
                    self.grid.fresh(now,self.state.map_id,self.frame)):
                observed,display_reasons=projected_parking_markings(self.slots,self.calibration,self.pose_at,
                    getattr(self.grid,'ground_plane',None),now)
                if self.cfg.get('parking_space_mode')=='camera_markings':
                    current=self.pose_at(self.stamp(self.state.header))
                    displayed,_=self.traced_bays.camera_targets(observed,self.vehicle,current,now)
                elif self.mapped_bays is not None:
                    eligible,_=calibrated_free_slots(self.slots,self.calibration,self.pose_at,self.grid,self.vehicle,now)
                    displayed=self.mapped_bays.filter_candidates(eligible,self.state.map_id,self.frame)
            eligible_ids={c.get('camera_observation_id',c['id']) for c in displayed}
            self.marking_display_status=dict(projected=len(observed),eligible=len(eligible_ids),rejections=display_reasons,
                selection_rejections=getattr(self,'selection_rejections',[]))
            for index,candidate in enumerate(observed):
                eligible=candidate['id'] in eligible_ids
                color=(.2,1.,.3,.95) if eligible else (1.,.65,.1,.95)
                m=marker(Marker.LINE_LIST,2000+index,color);m.ns='observed_parking_markings';m.scale.x=.1
                corners=candidate['corners']
                for edge,visible in enumerate(candidate['observed_edges']):
                    if visible:
                        for x,y in (corners[edge],corners[(edge+1)%4]):
                            m.points.append(Point(x=float(x),y=float(y),z=.16))
                if self.cfg.get('show_live_parking_markings',True):result.markers.append(m)
            for index,candidate in enumerate(displayed):
                m=marker(Marker.LINE_STRIP,100+index,(.2,1.,.3,.9));m.scale.x=.09
                for x,y in np.vstack((candidate['corners'],candidate['corners'][0])):
                    m.points.append(Point(x=float(x),y=float(y),z=.17))
                result.markers.append(m)
            if self.search.origin is not None:
                m=marker(Marker.LINE_STRIP,90,(.2,.7,1.,.6));m.scale.x=.06
                for angle in np.linspace(0,2*math.pi,65):
                    xy=self.search.origin[:2]+self.search.cfg['radius_m']*np.array([math.cos(angle),math.sin(angle)])
                    m.points.append(Point(x=float(xy[0]),y=float(xy[1]),z=.08))
                result.markers.append(m)
        self.markers_pub.publish(result)

    def destroy_node(self):
        if self.sender is not None:
            if self.last_layout is not None and (self.last_sent is not None or self.mission.phase!='NORMAL'):
                for _ in range(3):self.sender.sendto(parking_packet(0.,0.,self.last_gear,True,self.last_layout),self.destination)
            self.sender.close()
        self.proxy.close();self.pool.shutdown(wait=False,cancel_futures=True)
        return super().destroy_node()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--drive',action='store_true')
    parser.add_argument('--proxy-port',type=int,default=19093);parser.add_argument('--command-port',type=int,default=9093)
    options,ros_args=parser.parse_known_args();rclpy.init(args=ros_args);node=None
    try:
        node=ParkingMissionNode(options.config,options.drive,options.proxy_port,options.command_port);rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
