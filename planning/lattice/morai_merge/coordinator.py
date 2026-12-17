"""Single candidate writer between lattice proposals and the unchanged executor."""
from morai_common.obstacle_age import age_limit, receive_expired

import copy,json,math,pickle,time,threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
from collections import deque
import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from sensor_msgs_py.point_cloud2 import read_points_numpy
from tf2_ros import Buffer,TransformListener,TransformException
from rclpy.time import Time
from rclpy.serialization import serialize_message,deserialize_message
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
from vehicle_state_interface_msgs.msg import LocalPlan,LidarObstacles,TrackedObstacles,CmdAndPoseVel,RoutePlan
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from morai_common.occupancy import stamp_seconds,decode_occupancy
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.scan_obstacle_buffer import ScanObstacleBuffer
from morai_navigation.speed_profile import local_speed_limit,finite_prefix_speed_limit
from morai_navigation.checked_collision_prefix import checked_collision_prefix
from morai_navigation.plan_contract import GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS
from .node import MergeAdvisorNode


# Reference worker PROCESS (2026-12-17). On a worker thread the 0.3-4 s reference/road build shared
# the GIL with the tick and the sensor callbacks: 13 of 15 merge commits in drive_044212 hit
# 'MERGE_EXECUTION_REFRESH: Vehicle state stale' 0.1-1.5 s after the commit and braked. The map rows
# go to the worker once (initializer); each job sends the route as ROS bytes and the rest pickled.
_WORKER_ROWS=None


def _reference_worker_init(rows):
    global _WORKER_ROWS
    _WORKER_ROWS=rows


def _reference_worker_ready():
    return _WORKER_ROWS is not None


def _reference_job_process(route_bytes,packed):
    route=deserialize_message(route_bytes,RoutePlan)
    path,section,pose,objects,road,cfg,target_speed,now,generation,rear_yield,use_rows,adjacent=pickle.loads(packed)
    result=_reference_job(route,path,section,pose,objects,road,cfg,target_speed,now,generation,rear_yield,
                          _WORKER_ROWS if use_rows else None,adjacent)
    result.pop('road_route',None)    # identity is checked in the coordinator against the submitted route
    return result


def _reference_job(route,path,section,pose,objects,road,cfg,target_speed,now,generation,rear_yield,rows,adjacent):
    """build_reference plus the merged-link road for it, both on the reference worker thread.

    The coordinator tick used to build that LatticeRoad itself when the result arrived (0.15-0.6 s on
    a highway route), which delayed the merge candidate past the executor's 0.48 s deadline
    (MERGE_COORDINATOR_HEARTBEAT_STALE -> stop at every merge commit, drive_214206)."""
    result=build_reference(route,path,section,pose,objects,road,cfg,target_speed,now,generation,rear_yield)
    data=result['data']
    if rows and not data['merge_key'].startswith('avoidance:'):
        merged_links=list(dict.fromkeys(list(route.link_ids)+list(data['links'])))
        result['road']=LatticeRoad(rows,merged_links,adjacent,cache_static_geometry=True)
        result['road_route']=route
    return result
from .geometry import angle_delta
from .connector import connector,crop_committed,body_entered_lane,tracking_margin
from .coverage import pose_at,lane_visibility
from .rolling_wait import lane_end_speed_limit
from .execution_fusion import execution_occupancy
from .candidate_display import candidate_markers
from .merge_motion import MergeMotionValidator,motion_proxy_ids
from .merge_follow import merge_follow_target,observe_rear_lane_speed
from morai_common.road_speed import RoadSpeedClient,HIGHWAY_CRUISE_KMH
from morai_navigation.latest_inputs import LatestInputs
from morai_navigation.common import fresh_state
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from .execution_context import mark_scope
from .execution_bundle import pack_bundle
from .live_sources import encode_sources,approach_occupancy
from .rear_yield import RearCorridorYield
from .accident_lane import AccidentLane
from .simulator_objects import simulator_scene
from .reference_update import build_reference
from .geometry import Line
from pathlib import Path
from .avoidance_reference import AvoidanceRouter,completed_lane_change,validate_reference
from .obstacle_end_reference import build_obstacle_end_reference
from morai_navigation.committed_reference import reference_packet


def simulator_input_wait(reason):
    return isinstance(reason,str)and reason.startswith(('WAIT_SIMULATOR_','WAIT_POST_ROUTE_SIMULATOR_',
        'WAIT_FRESH_ROUTE_BOUND_SIMULATOR_','WAIT_ADVANCING_SIMULATOR_','INVALID_MORAI_OBJECT',
        'NONFINITE_MORAI_OBJECT','INVALID_SIMULATOR_','UNVERIFIED_SIMULATOR_','SIMULATOR_',
        'INVALID_SENSOR_TIMESTAMP'))


class MergeCoordinator(MergeAdvisorNode):
    def __init__(self):
        super().__init__()
        def param(k,v):return self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value
        self.max_speed=float(param('max_speed_kmh',60.))/3.6
        self.retain_ordinary_geometry=param('retain_ordinary_lattice_geometry',False)
        if not 0<self.max_speed<=60./3.6:raise ValueError('Invalid merge cruise')
        self.road_speed=RoadSpeedClient(self,self.max_speed*3.6)
        if self.road_speed.enabled:self.map.downstream_preview=500.
        self.local_horizon=float(param('merge_local_horizon_m',100.))
        if not 35.<=self.local_horizon<=100.:raise ValueError('Invalid merge local horizon')
        self.dynamic_merge=bool(param('merge_dynamic_policy_enabled',False))
        self.rear_policy_enabled=bool(param('merge_rear_corridor_yield_enabled',False))
        self.reference_updates_enabled=bool(param('merge_global_reference_enabled',False))
        self.avoidance_reference_enabled=bool(param('avoidance_global_replan_enabled',False))
        self.avoidance_obstacle_end_rejoin=bool(param('avoidance_obstacle_end_rejoin_enabled',False))
        if self.avoidance_reference_enabled and not self.reference_updates_enabled:
            raise ValueError('Avoidance reference updates require committed reference transport')
        self.avoidance_router=AvoidanceRouter(Path(self.get_parameter('map_path').value))
        self.avoidance_future=None;self.avoidance_owner=None;self.avoidance_retry_at=0.
        self.avoidance_reference_audit=dict(enabled=self.avoidance_reference_enabled,state='IDLE')
        self.reference_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='merge_reference')if self.reference_updates_enabled else None
        self.reference_future=None;self.reference_owner=None;self.reference_active=None;self.reference_line=None
        self.reference_generation=0;self.reference_error=None;self.reference_retry_at=0.
        self.reference_ack_lock=threading.Lock();self.reference_acks=deque(maxlen=24)
        self.completed_reference_merges=set()
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.reference_update_pub=self.create_publisher(String,'/planning/committed_reference',latch)
        self.execution_path_color_authority=bool(param('execution_path_color_authority',False))
        self.ramp_speed_matching_enabled=bool(param('merge_ramp_speed_matching_enabled',False))
        self.rear_yield=RearCorridorYield(float(param('merge_rear_prediction_horizon_s',1.5)),
            speed_match_on_ramp=self.ramp_speed_matching_enabled);self.rear_policy_audit=None
        self.follow_gap=float(param('merge_follow_gap_m',3.))
        if not .5<=self.follow_gap<=10.:raise ValueError('Invalid merge following gap')
        self.follow_section=None;self.follow_reference=None;self.follow_report=None
        self.completed_follow_release=None
        self.rear_match_mps=0.;self.rear_speed_info=None
        self.highway_demand_pub=self.create_publisher(String,'/merge_advisor/highway_merge_demand',1)
        self.adjacent=bool(param('allow_lane_changes',True))
        self.reference_process_enabled=bool(param('merge_reference_process_enabled',False))
        self.reference_process_pool=None;self.reference_route=None
        if self.reference_updates_enabled and self.reference_process_enabled:self._start_reference_process()
        self.coverage_source=param('coverage_source','morai_rays')
        if self.coverage_source not in ('morai_rays','lidar_ground','external'):raise ValueError('Invalid merge coverage source')
        self.ray_frames=deque(maxlen=5);self.ray_cache=None;self.ray_cache_stamp=None
        self.simulator_enabled=bool(param('simulator_objects_enabled',False))
        self.accident_observe_s = float(param('accident_observe_s', 30.))
        self.accident_enabled = bool(param('single_accident_lane_enabled', False))
        self.accident_pool = ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn')) if self.accident_enabled else None
        self.accident = None
        self.simulator_feed=None;self.simulator_transform=None;self.simulator_transform_at=0.
        self.simulator_transform_future=None;self.simulator_transform_query_at=0.
        self.simulator_publisher_gid=None;self.simulator_transform_query_gid=None
        self.simulator_route_ns=0;self.simulator_audit=dict(enabled=self.simulator_enabled)
        self.support_buffer=None
        if self.simulator_enabled:
            from .simulator_objects import ObjectReceiver
            port=int(param('simulator_object_port',7505));peer_port=int(param('simulator_object_peer_port',7605))
            if not 1<=port<=65535 or not 1<=peer_port<=65535:raise ValueError('Invalid simulator object port')
            self.simulator_feed=ObjectReceiver(port=port,peer_port=peer_port)
            self.simulator_transform_client=self.create_client(GetParameters,'/vehicle_state_publisher/get_parameters')
            self.simulator_pub=self.create_publisher(String,'/merge_advisor/simulator_objects',1)
            self.lidar_coverage_pub=self.create_publisher(String,'/merge_advisor/lidar_coverage',1)
            # Drain immediately before building a scene. A timer in the same
            # callback group can be starved by planning and leave fresh UDP
            # packets unread while the scene is declared stale.
            self.support_buffer=ScanObstacleBuffer(self.frame,cache_geometry=True)
            self.create_subscription(Odometry,'/localization/kinematic_state',self.support_buffer.add_pose,256)
        self.ray_max_range=float(param('ray_max_range_m',100.))
        self.mount_buffer=None
        self.cfg=InspectionConfig(**{k:param(k,v)for k,v in dict(front=3.5,rear=1.2,half_width=1.05,
            wheelbase=2.7,max_steer_deg=36.25,steering_command_limit=1.,margin=.25,step=.25,max_curvature=.13,
            continuous_polygon_sweep=True,global_entry_distance_m=.5,global_entry_heading_rad=.25).items()})
        self.cfg.cruise_mps=self.max_speed;self.cfg.validate()
        self.policy=replace(self.policy,front_m=self.cfg.front,rear_m=self.cfg.rear,
            ego_half_width_m=self.cfg.half_width,lane_margin_m=self.cfg.margin)
        self.normal_policy=self.policy;self.normal_follow_gap=self.follow_gap
        self.normal_local_horizon=self.local_horizon;self.road_highway=False
        self.base=None;self.base_rx=0.;self.validator=None;self.committed=None;self.merge_in_progress=False
        self.merge_zone_active=False
        self.ordinary_transport_audit=None
        self.accel_clear_since=None;self.accel_scan=None;self.accel_scans=0;self.accel_seen_at=None
        self.admission_audit=None
        self.history=deque(maxlen=160);self.raw_history=deque(maxlen=16)
        self.ground=None;self.ground_rx=0.;self.raw=None;self.raw_rx=0.
        self.roi=None;self.roi_future=None;self.roi_query_at=0.
        self.roi_client=self.create_client(GetParameters,'/lidar_obstacle_detector/get_parameters')
        q=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sim_replay = None
        if param('sim_accident_replay', False):
            if not (self.simulator_enabled and self.accident_enabled):
                raise ValueError('MORAI accident replay requires the simulator accident scenario')
            from .sim_curve_replay import SimCurveReplay
            self.sim_replay = SimCurveReplay(self, q)
        self.create_subscription(LocalPlan,'/planning/lattice_plan_candidate',self.on_base,q)
        self.create_subscription(PointCloud2,'/lidar/ground_points',self.on_ground,q)
        self.create_subscription(LidarObstacles,'/perception/lidar_obstacles',self.on_raw,q)
        if self.coverage_source=='morai_rays':
            self.mount_buffer=Buffer();self.mount_listener=TransformListener(self.mount_buffer,self)
            try:
                from velodyne_msgs.msg import VelodyneScan
                self.create_subscription(VelodyneScan,'/velodyne_packets',lambda m:self.ray_frames.append(m),1)
            except ImportError:self.get_logger().warning('MORAI ray message type unavailable; merge coverage withheld')
        self.output=self.create_publisher(LocalPlan,'/planning/local_plan_candidate',1)
        self.execution_obstacles_pub=self.create_publisher(TrackedObstacles,'/merge_advisor/execution_obstacles',1)
        self.execution_bundle_pub=self.create_publisher(String,'/merge_advisor/execution_bundle',1)
        self.candidate_markers_pub=self.create_publisher(MarkerArray,'/merge_advisor/candidate_paths',1)
        self.candidate_status_pub=self.create_publisher(String,'/merge_advisor/local_candidates',1)
        self.control_status=self.create_publisher(String,'/merge_advisor/execution_status',1)
        self.canonical_relay_pub=self.create_publisher(TrackedObstacles,'/merge_advisor/canonical_obstacles',q)
        self.truth_relay_pub=self.create_publisher(String,'/merge_advisor/raw_object_frames',q)
        self.merge_inputs=LatestInputs(pose_history=512,history_keys=('pose','raw'))
        # Keep input callbacks and the lock-protected UDP relay independent
        # of geometry work. Route updates are applied by the planning thread.
        self.merge_sensor_group=MutuallyExclusiveCallbackGroup()
        route_subs=[s for s in self.subscriptions if s.topic_name=='/planning/route']
        if len(route_subs)==1:
            self.destroy_subscription(route_subs[0])
            self.create_subscription(RoutePlan,'/planning/route',lambda m:self.merge_inputs.put('route',m),
                QoSProfile(depth=5,durability=DurabilityPolicy.TRANSIENT_LOCAL),callback_group=self.merge_sensor_group)
        for topic,key in [('/vehicle/state','state'),('/safety/current_obstacles','objects'),
                          ('/planning/lattice_plan_candidate','base'),('/perception/lidar_obstacles','raw')]+(
                          [('/localization/kinematic_state','pose')]if self.support_buffer is not None else []):
            previous=[s for s in self.subscriptions if s.topic_name==topic]
            if len(previous)!=1:raise RuntimeError('Expected one coordinator input subscription: '+topic)
            self.destroy_subscription(previous[0])
            kind={'state':CmdAndPoseVel,'objects':TrackedObstacles,'base':LocalPlan,'raw':LidarObstacles,'pose':Odometry}[key]
            callback={'state':self.queue_merge_state,'objects':self.queue_merge_objects,'base':self.queue_merge_base,
                      'raw':self.queue_merge_raw,'pose':self.queue_merge_pose}[key]
            self.create_subscription(kind,topic,callback,q,callback_group=self.merge_sensor_group)
        self.coverage_pub=self.create_publisher(String,'/perception/merge_coverage',1)
        if self.reference_updates_enabled:
            for topic,consumer in [('/planning/committed_reference_planner_status','planner'),
                    ('/planning/committed_reference_executor_status','executor')]:
                self.create_subscription(String,topic,lambda m,c=consumer:self.on_reference_ack(m,c),latch)
        if self.simulator_feed is not None:
            self._start_simulator_relay()
        self.get_logger().info('Merge candidate mux enabled; final authority remains local_path_executor')

    def _start_simulator_relay(self):
        self.create_timer(.05, self.relay_live_sources, callback_group=self.merge_sensor_group)

    def _start_reference_process(self):
        rows=list(self.map.rows.values())if self.map.rows else None
        self.reference_process_pool=ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'),
            initializer=_reference_worker_init,initargs=(rows,))
        self.reference_process_pool.submit(_reference_worker_ready)   # spawn + imports now, not at the first merge

    def on_route(self,m):
        if getattr(self, 'sim_replay', None) is not None:
            self.sim_replay.reset()
        if self.avoidance_future is not None:self.avoidance_future.cancel()
        self.avoidance_future=None;self.avoidance_owner=None;self.avoidance_retry_at=0.
        self.avoidance_reference_audit=dict(enabled=self.avoidance_reference_enabled,state='IDLE')
        if self.reference_future is not None:self.reference_future.cancel()
        self.reference_future=None;self.reference_owner=None;self.reference_active=None;self.reference_line=None
        self.reference_generation=0;self.reference_error=None;self.reference_retry_at=0.
        self.completed_reference_merges.clear()
        with self.reference_ack_lock:self.reference_acks.clear()
        self.accident = None
        super().on_route(m)
        self.rear_yield.reset();self.rear_policy_audit=None
        self.committed=None;self.merge_in_progress=False;self.base=None;self.validator=None
        self.follow_section=None;self.follow_reference=None;self.follow_report=None
        self.completed_follow_release=None
        self.rear_match_mps=0.;self.rear_speed_info=None
        self.merge_zone_active=False
        self.accel_clear_since=None;self.accel_scan=None;self.accel_scans=0;self.accel_seen_at=None
        if getattr(self,'simulator_enabled',False):
            self.simulator_route_ns=self.get_clock().now().nanoseconds
            self.simulator_feed.reset_route()
        if self.advisor is not None:
            self.advisor.merge_only_motion_policy=self.dynamic_merge
            try:
                road=LatticeRoad(list(self.map.rows.values()),list(m.link_ids),self.adjacent,cache_static_geometry=True)
                self.validator=LocalRouteSelector(self.advisor.route.points[:,:2],road,self.cfg)
                if self.accident_enabled and self.dynamic_merge and self.simulator_enabled and self.adjacent:
                    observation = self.accident_observe_s if self.sim_replay is None else 0.
                    self.accident = AccidentLane(self.validator, self.advisor.route, self.map, m.link_ids,
                                                 self.rear_yield.horizon, observation, executor=self.accident_pool)
                    self.accident.clock_ns = lambda: self.get_clock().now().nanoseconds
                if self.dynamic_merge:self.validator=MergeMotionValidator(self.validator)
            except ValueError as e:self.route_error='MERGE_ROAD: '+str(e);self.advisor=None

    def on_reference_ack(self,msg,consumer):
        try:
            value=json.loads(msg.data)
            if not isinstance(value,dict):return
            with self.reference_ack_lock:self.reference_acks.append((consumer,time.monotonic(),value))
        except (ValueError,TypeError):return

    def motion_reference(self):
        return self.reference_line if self.reference_updates_enabled else None

    def reference_ready(self,c,*,allow_recent_planner_ack=False):
        if not self.reference_updates_enabled:return True
        ident=c.get('reference_id')
        if ident is None or not self._bound_base(self.get_clock().now().nanoseconds/1e9):return False
        key=[self.base.header.stamp.sec,self.base.header.stamp.nanosec]
        with self.reference_ack_lock:acks=list(self.reference_acks)
        matching=[(who,v)for who,t,v in acks if time.monotonic()-t<=.8
            and v.get('reference_id')==ident and v.get('route')==self.route_key]
        return (any(who=='executor'and v.get('state')=='APPLIED'for who,v in matching)
            and any(who=='planner'and v.get('state')=='READY'
                    and (allow_recent_planner_ack or v.get('plan_stamp')==key) for who,v in matching))

    def update_committed_reference(self,now,msg):
        if not self.reference_updates_enabled:return
        c=self.committed
        if self.reference_future is not None and self.reference_future.done():
            future=self.reference_future;owner=self.reference_owner
            self.reference_future=None;self.reference_owner=None
            if c is not owner:return
            try:
                result=future.result();data=result['data']
                c['reference_id']=data['id'];self.reference_active=data
                self.reference_line=Line(data['xy'])
                self.reference_generation=data['generation'];self.reference_error=None
                base=self.validator.base if isinstance(self.validator,MergeMotionValidator)else self.validator
                if not data['merge_key'].startswith('avoidance:') and self.map.rows:
                    if result.get('road') is not None and (result.get('road_route') is self.route
                            or ('road_route' not in result and self.reference_route is self.route)):
                        base.road=result['road']        # built on the worker for this very route
                    else:                               # route replaced meanwhile: as before, here
                        merged_links=list(dict.fromkeys(list(self.route.link_ids)+list(data['links'])))
                        base.road=LatticeRoad(list(self.map.rows.values()),merged_links,self.adjacent,cache_static_geometry=True)
                base.reference=data['xy'];base.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(data['xy'],axis=0),axis=1))]
                self.reference_update_pub.publish(String(data=result['raw']))
            except (ValueError,TypeError,KeyError,OSError)as error:
                self.reference_error=str(error);self.reference_retry_at=now+.5
            except RuntimeError as error:      # BrokenProcessPool: restart the worker, retry later
                self.reference_error='REFERENCE_WORKER: '+str(error);self.reference_retry_at=now+.5
                if self.reference_process_pool is not None:
                    self.reference_process_pool.shutdown(wait=False,cancel_futures=True);self._start_reference_process()
        if (c is None or c.get('reference_id')or self.reference_future is not None
                or now<self.reference_retry_at or not msg.valid or msg.blocked or self.latest_scene is None):return
        scene=self.latest_scene
        self.reference_owner=c
        # The route message is never modified in place (a new route replaces it whole), so the worker
        # reads it directly: deepcopy of a highway route cost 0.17-0.36 s on this thread.
        self.reference_route=self.route
        if self.reference_process_pool is not None:
            # Pickled now, on this thread: the pool's feeder thread would pickle later, after the tick
            # may have changed these objects. The worker owns its copies (no deepcopy needed).
            packed=pickle.dumps((c['path'],c['section'],scene['pose'],scene['objects'],self.validator.road,self.cfg,
                float(msg.target_speed_mps),now,self.reference_generation+1,self.rear_policy_enabled,
                bool(self.map.rows),self.adjacent),protocol=pickle.HIGHEST_PROTOCOL)
            self.reference_future=self.reference_process_pool.submit(_reference_job_process,
                bytes(serialize_message(self.route)),packed)
            return
        self.reference_future=self.reference_pool.submit(_reference_job,self.route,
            copy.deepcopy(c['path']),c['section'],scene['pose'].copy(),copy.deepcopy(scene['objects']),
            self.validator.road,copy.deepcopy(self.cfg),float(msg.target_speed_mps),now,
            self.reference_generation+1,self.rear_policy_enabled,
            list(self.map.rows.values())if self.map.rows else None,self.adjacent)

    def on_state(self,m):
        super().on_state(m)
        if not hasattr(self,'history'):return
        t=stamp_seconds(m.header.stamp);p=m.pose.position;q=m.pose.orientation
        if m.status!=m.VALID or m.header.frame_id!=self.frame:return
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
        if self.history and (m.map_id!=self.history[-1][2]or t<self.history[-1][0]):self.history.clear()
        if not self.history or t>self.history[-1][0]:self.history.append((t,[p.x,p.y,yaw,p.z],m.map_id))

    def avoidance_reference_source(self,msg,reference,pose):
        if not msg.valid or msg.blocked or msg.route_header!=self.route.header:return False
        if not self.avoidance_obstacle_end_rejoin:return msg.status=='FOLLOW_LOCAL'
        if len(msg.poses)<3 or msg.status not in ('FOLLOW_LOCAL','FOLLOW_GLOBAL','RETURN_GLOBAL',
                'RETURN_GLOBAL_GLOBAL_REFERENCE','RETURN_GLOBAL_SMOOTH'):return False
        if msg.status=='FOLLOW_LOCAL':return True
        # A zero-offset local connector is sometimes named FOLLOW_GLOBAL even
        # though its world entry still differs from the global centerline.
        # Gate by the actual geometry, not that status string alone.
        xy=np.array([[p.pose.position.x,p.pose.position.y]for p in msg.poses])
        line=Line(reference)
        at=line.project(pose[:2],heading=pose[2],unique=True)
        if at.distance>.3:return True
        forward=max(150.,float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())+5.)
        for point in xy[::max(1,len(xy)//12)]:
            if line.project(point,previous=at.station,forward=forward,unique=True).distance>.3:return True
        return False

    @staticmethod
    def _avoidance_through_toll(msg):
        try:
            from morai_common.toll_zone import shared_zone
            zone=shared_zone()
        except Exception:
            return False
        if zone is None:return False
        return any(zone.inside(p.pose.position.x,p.pose.position.y) for p in msg.poses[::2])

    def update_avoidance_reference(self,now,msg,report):
        if not self.avoidance_reference_enabled:return
        ordinary=self._ordinary_transport(report)
        if not ordinary or self.reference_future is not None:
            if self.avoidance_future is not None:self.avoidance_future.cancel()
            self.avoidance_future=None;self.avoidance_owner=None
            return
        try:
            pose=np.asarray(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
            if self.route is None or self.validator is None or self.state.map_id!=self.route.map_id:return
            if receive_expired(self,self.objects_rx,self.object_timeout):return
            objects,_=decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
            base=self.validator.base if isinstance(self.validator,MergeMotionValidator)else self.validator
            if self.avoidance_future is not None:
                if not self.avoidance_future.done():return
                future=self.avoidance_future;owner=self.avoidance_owner
                self.avoidance_future=None;self.avoidance_owner=None
                if owner is not self.route:return
                result=future.result();data=result['data']
                if data['generation']!=self.reference_generation+1:raise ValueError('AVOIDANCE_REFERENCE_SUPERSEDED')
                if self.avoidance_obstacle_end_rejoin:
                    if not self.avoidance_reference_source(msg,base.reference,pose):
                        raise ValueError('AVOIDANCE_SOURCE_NO_LONGER_ACTIVE')
                    current=np.array([[p.pose.position.x,p.pose.position.y]for p in msg.poses])
                    proposed=data['xy']
                    start=int(np.argmin(np.linalg.norm(proposed-pose[:2],axis=1)))
                    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(proposed[start:],axis=0),axis=1))]
                    near=proposed[start:][arc<=max(3.,abs(pose[3])*.3)]
                    if len(current)<3 or np.max(np.min(np.linalg.norm(near[:,None,:]-current[None,:,:],axis=2),axis=1))>.3:
                        raise ValueError('AVOIDANCE_SOURCE_PATH_CHANGED')
                if self._avoidance_through_toll(msg):raise ValueError('AVOIDANCE_SKIPPED_TOLL_GATE')
                # Recheck against the scene received after the background solve.
                validate_reference(data,pose,objects,base.road,self.cfg)
                # Bind the update to this completed recheck, not the earlier
                # worker submission (which can precede a pose recovery).
                committed_at=self.get_clock().now().nanoseconds/1e9
                result['raw']=reference_packet(self.route,data['prefix'],data['resume_station'],data['generation'],
                    data['merge_key'],data['links'],committed_at)
                data=dict(data,commit_stamp=committed_at,id=json.loads(result['raw'])['id'])
                self.reference_active=data;self.reference_line=Line(data['xy'])
                self.reference_generation=data['generation']
                base.reference=data['xy'];base.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(data['xy'],axis=0),axis=1))]
                self.reference_update_pub.publish(String(data=result['raw']))
                self.avoidance_reference_audit=dict(enabled=True,state='PUBLISHED',lane=result['lane'],
                    generation=self.reference_generation,reference_id=data['id'])
                if self.avoidance_obstacle_end_rejoin:
                    self.avoidance_reference_audit.update({k:result[k]for k in
                        ('blocker_ids','obstacle_end_station_m','body_clear_station_m',
                         'rejoin_start_station_m','rejoin_end_station_m','resume_station_m')})
                    self.avoidance_reference_audit['continuation_conditioned']=result.get('continuation_conditioned',False)
                return
            if now<self.avoidance_retry_at or not self.avoidance_reference_source(msg,base.reference,pose):return
            if self._avoidance_through_toll(msg):
                # Toll booths are not obstacles to detour around: keep the lane
                # center through the booth gap instead of freezing an offset path.
                self.avoidance_reference_audit=dict(enabled=True,state='SKIPPED',reason='TOLL_GATE')
                return
            if self.avoidance_obstacle_end_rejoin and self.reference_active is not None:
                ident=self.reference_active['id']
                with self.reference_ack_lock:acks=list(self.reference_acks)
                if not any(who=='planner'and v.get('reference_id')==ident and v.get('state')=='READY'
                    and v.get('route')==self.route_key for who,_,v in acks):return
            self.avoidance_owner=self.route
            if self.avoidance_obstacle_end_rejoin:
                if len(msg.poses)<3:return
                xy=np.array([[p.pose.position.x,p.pose.position.y]for p in msg.poses])
                yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
                self.avoidance_future=self.reference_pool.submit(build_obstacle_end_reference,
                    self.route,dict(xy=xy,yaw=yaw),pose.copy(),copy.deepcopy(objects),
                    base.road,copy.deepcopy(self.cfg),now,self.reference_generation+1)
                lane='OBSTACLE_END_REJOIN'
            else:
                lane=completed_lane_change(self.map.rows,base.reference,pose,base.road.allowed_links)
                if lane is None:return
                self.avoidance_future=self.reference_pool.submit(self.avoidance_router.build,self.route,
                    lane,pose.copy(),copy.deepcopy(objects),base.road,copy.deepcopy(self.cfg),now,self.reference_generation+1)
            self.avoidance_reference_audit=dict(enabled=True,state='BUILDING',lane=lane)
        except (ValueError,KeyError,TypeError,OSError)as error:
            self.avoidance_retry_at=now+(.2 if self.avoidance_obstacle_end_rejoin else 1.)
            self.avoidance_reference_audit=dict(enabled=True,state='REJECTED',reason=str(error))

    def queue_merge_state(self,msg):self.merge_inputs.put('state',msg)
    def queue_merge_objects(self,msg):
        self.merge_inputs.put('objects',msg)
        self.canonical_relay_pub.publish(msg)
    def queue_merge_base(self,msg):self.merge_inputs.put('base',msg)
    def queue_merge_raw(self,msg):self.merge_inputs.put('raw',msg)
    def queue_merge_pose(self,msg):self.merge_inputs.put('pose',msg)

    def relay_live_sources(self):
        # This short sensor callback runs while the geometry timer is busy.
        # Original UDP bytes and kernel receipt times remain unchanged.
        self.simulator_feed.receive()
        frames,fault,advancing,_=self.simulator_feed.snapshot()
        transform=self.simulator_transform;route=self.route;key=self.route_key;bound=self.simulator_route_ns
        now=self.get_clock().now().nanoseconds/1e9
        if (fault or advancing<2 or transform is None or route is None or route.map_id<0
                or not key or not frames or not -.05<=now-frames[-1].receipt_ns/1e9<=.5):return
        # Route changes are applied in the geometry callback. Drop a
        # mixed snapshot if that callback rebound the feed during this relay.
        if route is not self.route or key != [route.header.stamp.sec, route.header.stamp.nanosec]:
            return
        route_epoch = bound
        bound=max(bound,route.header.stamp.sec*10**9+route.header.stamp.nanosec)
        # Freshness belongs to the newest observation. Select historical
        # baselines relative to that observation, as the coordinator does.
        frames=[f for f in frames if f.receipt_ns>bound]
        if len(frames)<2:return
        data = encode_sources(frames, key, route.map_id, self.frame, transform, bound)
        if route is self.route and route_epoch == self.simulator_route_ns and transform is self.simulator_transform:
            self.truth_relay_pub.publish(String(data=data))

    def _drain_merge_inputs(self):
        for _,key,msg,received in self.merge_inputs.take():
            if key=='route':self.on_route(msg)
            elif key=='state':self.on_state(msg);self.state_rx=received
            elif key=='objects':
                self.on_objects(msg)
                if self.objects is msg:self.objects_rx=received
            elif key=='base':self.on_base(msg);self.base_rx=received
            elif key=='raw':self.on_raw(msg)
            elif self.support_buffer is not None:self.support_buffer.add_pose(msg)

    def on_base(self,m):self.base=m;self.base_rx=time.monotonic()
    def on_ground(self,m):self.ground=m;self.ground_rx=time.monotonic()
    def on_raw(self,m):
        self.raw=m;self.raw_rx=time.monotonic();self.raw_history.append(m)

    def _update_roi(self):
        now=time.monotonic()
        if self.roi_future is not None and self.roi_future.done():
            try:
                values=self.roi_future.result().values
                v=[float(x.double_value if x.type==3 else x.integer_value)for x in values]
                self.roi=tuple(v)if len(v)==4 and all(math.isfinite(x)for x in v)else None
            except Exception:self.roi=None
            self.roi_future=None
        if self.roi_future is None and now-self.roi_query_at>5. and self.roi_client.service_is_ready():
            r=GetParameters.Request();r.names=['x_min','x_max','y_min','y_max']
            self.roi_future=self.roi_client.call_async(r);self.roi_query_at=now

    def _observe_coverage(self):
        if self.coverage_source=='external':return
        if self.simulator_enabled:
            # This optical coverage is diagnostic only in simulator mode.
            # Do not delay the control-source callbacks with an unused ray scan.
            if self.lidar_coverage_pub.get_subscription_count()==0:return
            at=time.monotonic()
            if at-getattr(self,'lidar_diagnostic_at',0.)<1.:return
            self.lidar_diagnostic_at=at
        self._update_roi();now=self.get_clock().now().nanoseconds/1e9
        result=dict(valid=False,occluded=True,stamp_s=now,frame_id=self.frame,
                    map_id=self.route.map_id if self.route else -1,route_stamp=self.route_key,
                    target_link='',front_m=0.,rear_m=0.,reason='WAIT_LIDAR_COVERAGE')
        try:
            if self.advisor is None or self.state is None or self.ground is None or self.raw is None or self.roi is None:
                raise ValueError('WAIT_LIDAR_COVERAGE')
            gs=stamp_seconds(self.ground.header.stamp);rs=stamp_seconds(self.raw.header.stamp)
            if (self.ground.header.frame_id!='base_link' or self.raw.header.frame_id!='base_link'
                    or not self.raw.valid or abs(gs-rs)>.001 or not 0<=now-gs<=self.coverage_timeout
                    or time.monotonic()-self.ground_rx>.3 or time.monotonic()-self.raw_rx>.3):
                raise ValueError('GROUND_OR_DETECTOR_STALE')
            s=self.state;p=s.pose.position;q=s.pose.orientation
            if s.map_id!=self.route.map_id or not 0<=now-stamp_seconds(s.header.stamp)<=self.state_timeout:
                raise ValueError('COVERAGE_STATE_STALE_OR_MISMATCH')
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
            pose=np.array([p.x,p.y,yaw])
            try:route_at=self.advisor.route.project(pose[:2],previous=self.advisor.progress,unique=True).station
            except ValueError as err:
                if str(err)!='Ambiguous centreline projection':raise
                try:route_at=self.advisor.route.project(pose[:2],previous=self.advisor.progress,heading=pose[2],unique=True).station
                except ValueError as err2:
                    if str(err2)!='Ambiguous centreline projection':raise
                    route_at=self.advisor.route.project(pose[:2],previous=self.advisor.progress,heading=pose[2],unique=False).station
            sections=[x for x in self.advisor.sections if x.end_s+2.>=route_at]
            if not sections:raise ValueError('NO_TARGET_SECTION')
            section=sections[0];result['target_link']=section.target_link
            scan_pose=pose_at([(t,p)for t,p,mid in self.history if mid==s.map_id],gs)
            objects,_=decode_occupancy(self.objects,now,self.frame,s.map_id,age_limit(self))
            if abs(stamp_seconds(self.objects.header.stamp)-gs)>.2:raise ValueError('COVERAGE_SCAN_MISMATCH')
            if self.coverage_source=='morai_rays':
                from .ray_coverage import MoraiRays,ray_visibility
                candidates=[f for f in self.ray_frames if f.packets
                    and stamp_seconds(f.packets[0].stamp)-1e-6<=gs<=stamp_seconds(f.packets[-1].stamp)+1e-6]
                if not candidates:raise ValueError('WAIT_COMPLETE_MORAI_RAY_FRAME')
                frame=candidates[-1]
                if self.ray_cache_stamp!=gs:
                    self.ray_cache=MoraiRays([(bytes(p.data),p.stamp.sec*10**9+p.stamp.nanosec)for p in frame.packets],self.ray_max_range)
                    self.ray_cache_stamp=gs
                if not self.ray_cache.start_stamp_s-1e-6<=gs<=self.ray_cache.stamp_s+1e-6:
                    raise ValueError('MORAI_RAY_STAMP_MISMATCH')
                transform=self.mount_buffer.lookup_transform('base_link',frame.header.frame_id,Time())
                origin=transform.transform.translation;q=transform.transform.rotation
                rotation=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                v=ray_visibility(section.target,pose,scan_pose,self.ray_cache,self.roi,
                    [o['polygon']for o in objects],[origin.x,origin.y,origin.z],rotation,width=section.width)
            else:
                ground=read_points_numpy(self.ground,field_names=('x','y','z'),skip_nans=True)
                v=lane_visibility(section.target,pose,scan_pose,ground,self.roi,
                                  [o['polygon']for o in objects],width=section.width)
            result.update(v,stamp_s=gs,reason='OBSERVED_LANE_EXTENT')
        except (ValueError,TypeError,AttributeError,IndexError,TransformException)as e:result['reason']=str(e)
        message=String(data=json.dumps(result,allow_nan=False))
        if self.simulator_enabled:self.lidar_coverage_pub.publish(message)
        else:self.on_coverage(message);self.coverage_pub.publish(message)

    def _update_simulator_transform(self):
        if not self.simulator_enabled:return
        now=time.monotonic()
        publishers=self.get_publishers_info_by_topic('/vehicle/state')
        expected=[p for p in publishers if p.node_name=='vehicle_state_publisher'and p.node_namespace=='/']
        gid=tuple(expected[0].endpoint_gid)if len(expected)==len(publishers)==1 else None
        if gid!=self.simulator_publisher_gid:
            self.simulator_transform=None;self.simulator_publisher_gid=gid
            self.simulator_feed.reset_route();self.simulator_route_ns=self.get_clock().now().nanoseconds
        if (self.simulator_transform_future is not None and not self.simulator_transform_future.done()
                and (now-self.simulator_transform_query_at>3. or gid!=self.simulator_transform_query_gid)):
            self.simulator_transform_client.remove_pending_request(self.simulator_transform_future)
            self.simulator_transform_future.cancel();self.simulator_transform_future=None
        if self.simulator_transform_future is not None and self.simulator_transform_future.done():
            try:
                values=self.simulator_transform_future.result().values
                if gid is None or gid!=self.simulator_transform_query_gid:
                    raise ValueError('SIMULATOR_TRANSFORM_PUBLISHER_CHANGED')
                if len(values)!=5 or values[4].type!=4 or values[4].string_value!=self.frame:
                    raise ValueError('SIMULATOR_TRANSFORM_FRAME_MISMATCH')
                transform=tuple(float(v.double_value if v.type==3 else v.integer_value)for v in values[:4])
                if not all(v.type in (2,3)for v in values[:4])or not all(math.isfinite(v)for v in transform):
                    raise ValueError('INVALID_SIMULATOR_TRANSFORM')
                if self.simulator_transform is not None and self.simulator_transform!=transform:
                    self.simulator_feed.reset_route();self.simulator_route_ns=self.get_clock().now().nanoseconds
                self.simulator_transform=transform;self.simulator_transform_at=now
            except (ValueError,TypeError,AttributeError):self.simulator_transform=None
            self.simulator_transform_future=None
        if (gid is not None and self.simulator_transform_future is None and now-self.simulator_transform_query_at>5.
                and self.simulator_transform_client.service_is_ready()):
            r=GetParameters.Request();r.names=['offset_x','offset_y','offset_z','yaw_offset_deg','frame_id']
            self.simulator_transform_future=self.simulator_transform_client.call_async(r)
            self.simulator_transform_query_at=now;self.simulator_transform_query_gid=gid

    def _supplement_scene(self,pose,decoded,objects,section,coverage,now):
        if section is None and self.dynamic_merge:section=self.follow_section
        if not self.simulator_enabled or section is None:
            self.execution_scene_message=self.objects
            return decoded,objects,coverage
        from .simulator_objects import simulator_scene,enumeration_coverage,fuse_gap_objects
        feed=self.simulator_feed
        audit=dict(enabled=True,source='SIMULATOR_NEAREST20_ENUMERATION',valid=False,
            received=feed.received,invalid=feed.invalid,duplicates=feed.duplicates,kernel_drops=feed.drops)
        try:
            # The queried parameters are read-only for this publisher lifetime.
            # A missed poll is not a changed transform; a changed publisher GID
            # invalidates the cache in _update_simulator_transform instead.
            if self.simulator_transform is None:
                raise ValueError('WAIT_SIMULATOR_COORDINATE_TRANSFORM')
            frames,fault,advancing,error=feed.snapshot()
            if fault or advancing<2:raise ValueError(error or 'WAIT_ADVANCING_SIMULATOR_OBJECTS')
            candidates=[f for f in frames if f.receipt_ns>self.simulator_route_ns
                and 0<=now-f.receipt_ns/1e9<=.3]
            # Object Info already uses the simulator WORLD frame, transformed
            # by publisher-bound read-only map offsets. It needs current valid
            # map state, not an interpolated ego pose at its receipt time.
            chosen=candidates[-1]if candidates else None
            if chosen is None:raise ValueError('WAIT_FRESH_ROUTE_BOUND_SIMULATOR_OBJECTS')
            previous=[f for f in frames
                if f.receipt_ns>self.simulator_route_ns and .015<=(chosen.source_ns-f.source_ns)/1e9<=.3]
            truth,truth_gap=simulator_scene(chosen,now,self.simulator_transform,previous)
            if self.dynamic_merge:objects=self._observed_gap_support(decoded,objects,now)
            associated=fuse_gap_objects(objects,truth_gap)
            # Simulator-only mode: the nearest-20 enumeration supplies traffic
            # kinematics/completeness. LiDAR still supplies mandatory collision
            # occupancy, including every unmatched/partial observation. Do not
            # invent motion for a sparse vehicle surface or roadside structure.
            fused=truth_gap
            horizon=self.policy.change_time_s+self.policy.response_s
            physical_horizon=0. if self.dynamic_merge else horizon
            execution,collision_scene=execution_occupancy(self.objects,truth,truth_gap,now,
                prediction_horizon_s=physical_horizon,lidar_max_age=age_limit(self,self.object_timeout),
                motion_tracks=objects if self.dynamic_merge else None)
            if self.dynamic_merge:
                self.ramp_execution_scene_message=execution;ramp_scene=collision_scene
                if isinstance(self.validator,MergeMotionValidator):
                    self.validator.directional_ids=motion_proxy_ids(execution.status)
            else:
                self.ramp_execution_scene_message,ramp_scene=execution_occupancy(self.objects,truth,truth_gap,now,
                    prediction_horizon_s=horizon,static_simulator=True,lidar_max_age=age_limit(self,self.object_timeout))
            self.ramp_collision_scene=ramp_scene
            coverage=enumeration_coverage(chosen,section.target,pose,now)
            coverage.update(frame_id=self.frame,map_id=self.route.map_id,route_stamp=self.route_key,
                target_link=section.target_link,state_stamp_s=stamp_seconds(self.state.header.stamp))
            audit.update(valid=True,object_count=len(chosen.records),saturated=coverage['saturated'],
                stamp_s=chosen.receipt_ns/1e9,source_stamp_s=chosen.source_ns/1e9,
                bound_pose=[float(pose[0]),float(pose[1]),float(pose[2]),self.state.pose.position.z],
                pose_binding='CURRENT_VALIDATED_MAP_STATE',state_stamp_s=stamp_seconds(self.state.header.stamp),
                coordinate_transform=list(self.simulator_transform),
                reason=coverage['reason'],verified_motion_count=sum(o['motion_verified']for o in truth_gap),
                lidar_gap_tracks=len(objects),matched_lidar_tracks=len(objects)+len(truth_gap)-len(associated),
                gap_source='SIMULATOR_NEAREST20_ENUMERATION',lidar_role='UNCHANGED_COLLISION_OCCUPANCY',
                prediction_horizon_s=horizon,predicted_corridor_count=sum(o['id']>=0x60000000 for o in collision_scene),
                velocity_conventions=[o['velocity_frame']for o in truth],
                objects=[dict(id=r['id'],kind=r['kind'],link=r['link'],
                    position=list(r['position']),velocity_mps=list(r['velocity']),heading_deg=r['heading_deg'],
                    size=list(r['size']),overhang=list(r['overhang']),acceleration=list(r['acceleration']))for r in chosen.records])
            self.simulator_audit=audit
            self.simulator_pub.publish(String(data=json.dumps(audit,allow_nan=False)))
            self.on_coverage(String(data=json.dumps(coverage,allow_nan=False)))
            self.coverage_pub.publish(String(data=json.dumps(coverage,allow_nan=False)))
            self.execution_scene_message=execution
            return collision_scene,fused,coverage
        except ValueError as error:
            audit['reason']=str(error);self.simulator_audit=audit
            self.simulator_pub.publish(String(data=json.dumps(audit,allow_nan=False)))
            self.coverage_pub.publish(String(data=json.dumps(dict(valid=False,occluded=True,
                source=audit['source'],stamp_s=now,frame_id=self.frame,map_id=self.route.map_id,
                route_stamp=self.route_key,target_link=section.target_link,front_m=0.,rear_m=0.,reason=str(error)))))
            raise

    def _observed_gap_support(self,decoded,objects,now):
        # Execution occupancy intentionally serializes occupied polygons only.
        # Read the original support through the unchanged scan decoder, joined
        # by exact stamp + raw source ID + geometry. Do not alter that occupancy.
        if self.support_buffer is None or self.objects is None:return objects
        candidates=list(self.raw_history)+([self.raw]if self.raw is not None else [])
        scan=next((m for m in reversed(candidates)if m.header.stamp==self.objects.header.stamp),None)
        if scan is None:return objects
        try:
            raw=self.support_buffer.decode(scan,now,self.object_timeout)
            by_source={o['source_id']:o for o in raw}
            if len(by_source)!=len(raw):return objects
            by_id={o['id']:o for o in decoded};out=[]
            stamp=stamp_seconds(scan.header.stamp)
            for obj in objects:
                canonical=by_id[obj['id']];support=by_source.get(canonical['source_id'])
                if (support is None or abs(canonical['last_observed']-stamp)>1e-6
                        or np.linalg.norm(canonical['center'][:2]-support['center'][:2])>.35):
                    out.append(obj);continue
                points=np.asarray(support.get('support',[]),float)
                if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
                    out.append(obj);continue
                out.append(dict(obj,observed_points=points[:,:2],observation_stamp_s=stamp))
            return out
        except (ValueError,TypeError,KeyError,TransformException):return objects

    def _bound_base(self,now):
        m=self.base
        return (m is not None and self.route is not None and m.route_header==self.route.header
                and m.map_id==self.route.map_id and m.header.frame_id==self.frame
                and 0<=now-stamp_seconds(m.header.stamp)<=.8 and time.monotonic()-self.base_rx<=.8)

    @staticmethod
    def _no_near_merge(report):
        st=report.get('state')
        return (st=='NO_MERGE_AHEAD'
                or (st=='APPROACH_MERGE' and float(report.get('distance_to_start_m') or 0.)>45.))

    def _retain_ordinary_base(self,report,now):
        # Forward geometry, never renew its generation or sensor evidence.
        # The independent executor may retain only its own previously checked
        # curve and must recheck it against this tick's current occupancy.
        if (not self.retain_ordinary_geometry or not self._no_near_merge(report)
                or self.merge_zone_active or self.committed is not None or self.follow_section is not None):return False
        m=self.base
        if (m is None or self.route is None or m.route_header!=self.route.header
                or m.map_id!=self.route.map_id or m.header.frame_id!=self.frame
                or not m.valid or m.blocked or len(m.poses)<3
                or m.status.removesuffix(':BRAKING_PREFIX')not in
                    ('FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL','RETURN_GLOBAL_GLOBAL_REFERENCE','RETURN_GLOBAL_SMOOTH')
                or stamp_seconds(m.header.stamp)<=0 or now<stamp_seconds(m.header.stamp)
                or not math.isfinite(m.target_speed_mps) or not 0<m.target_speed_mps<=self.max_speed+.001):return False
        try:
            fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout)
            if self.state.map_id!=self.route.map_id or receive_expired(self,self.objects_rx,self.object_timeout):return False
            decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
        except (ValueError,TypeError,AttributeError):return False
        return True

    def _ordinary_transport(self,report):
        return (self.retain_ordinary_geometry and self._no_near_merge(report)
                and not self.merge_zone_active and self.committed is None and self.follow_section is None)

    def _missing_execution_scene(self,report,now):
        # Before departure, unavailable supplemental data may only retain a
        # fresh canonical scene for the bounded ramp path. During a committed
        # merge both sources remain mandatory; never retain an old fused scene.
        if self.committed is None and simulator_input_wait(report.get('reason')):
            try:
                if self.route is None or receive_expired(self,self.objects_rx,self.object_timeout):
                    raise ValueError('WAIT_FRESH_OCCUPANCY')
                decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
                return self.objects
            except (ValueError,TypeError,AttributeError):pass
        invalid=TrackedObstacles();invalid.header.frame_id=self.frame
        invalid.header.stamp=self.get_clock().now().to_msg()
        if self.route:invalid.map_id=self.route.map_id
        invalid.valid=False;invalid.status='MERGE_INPUT_UNAVAILABLE: '+str(report.get('reason'))
        return invalid

    def _blocked(self,reason,now):
        m=LocalPlan();m.header.frame_id=self.frame;m.header.stamp=self.get_clock().now().to_msg()
        if self.route:m.route_header=self.route.header;m.map_id=self.route.map_id
        if self.objects:m.obstacle_stamp=self.objects.header.stamp
        m.valid=False;m.blocked=True;m.status='MERGE: '+reason
        return m

    def _normal(self,report,now):
        if self._ordinary_transport(report):
            # Geometry/fusion work may outlive the input batch drained at the
            # start of this tick. Consume arrivals BEFORE testing expiry. Use
            # the new clock too: the newest sample can postdate the old clock.
            self._drain_merge_inputs()
            now=self.get_clock().now().nanoseconds/1e9
            self.ordinary_transport_audit=dict(refreshed_before_forward=True,
                base_age_s=now-stamp_seconds(self.base.header.stamp)if self.base is not None else None,
                state_age_s=now-stamp_seconds(self.state.header.stamp)if self.state is not None else None,
                obstacle_age_s=now-stamp_seconds(self.objects.header.stamp)if self.objects is not None else None)
        if self.dynamic_merge and self.follow_section is not None:
            follow=self._follow_plan(now)
            if follow is not None:return follow
        pending_limit=None
        if report.get('state')=='WAIT_INPUT' and self.merge_zone_active:
            # A supplemental simulator-input wait with no lateral commitment
            # does not revoke a fresh, already validated global ramp path.
            # It never grants a merge, and the mapped lane end still bounds it.
            try:
                if (self.committed is not None or not simulator_input_wait(report.get('reason'))
                        or not self._bound_base(now)or not self.base.valid or self.base.blocked
                        or self.base.status!='FOLLOW_GLOBAL' or self.advisor is None
                        or self.state is None or self.state.status!=self.state.VALID
                        or self.state.header.frame_id!=self.frame or self.state.map_id!=self.route.map_id
                        or not 0<=now-stamp_seconds(self.state.header.stamp)<=self.state_timeout
                        or time.monotonic()-self.state_rx>self.state_timeout
                        or receive_expired(self,self.objects_rx,self.object_timeout)):
                    raise ValueError('MERGE_INPUT_UNAVAILABLE')
                decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
                p=self.state.pose.position;q=self.state.pose.orientation
                yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
                pose=np.array([p.x,p.y,yaw,self.state.twist.linear.x])
                # Keep the ordinary progress/teleport checks alive while GT is
                # unavailable. Explicitly missing coverage can never approve a
                # maneuver; this call only advances ramp progress/end bounds.
                scan=(self.objects.header.stamp.sec,self.objects.header.stamp.nanosec)
                missing=self.advisor.update(pose,[],None,scan,now)
                if not missing.get('section'):raise ValueError('NO_BOUNDED_RAMP_SECTION')
                pending_limit=lane_end_speed_limit(missing['distance_to_wait_end_m'],self.policy)
            except (ValueError,TypeError,AttributeError,StopIteration):
                return self._blocked('MERGE_INPUT_UNAVAILABLE',now)
        rear_wait=bool(self.rear_policy_enabled and self.dynamic_merge and self.rear_policy_audit is not None)
        waiting=(rear_wait or pending_limit is not None or report.get('rolling_wait',{}).get('active')or report.get('merge_allowed'))
        if waiting and self.merge_zone_active and self.committed is None:
            ramp=self._ramp_wait_path(now)
            if ramp is not None:m=ramp
            else:return self._blocked('NO_VALIDATED_RAMP_WAIT_PATH',now)
        else:
            if not self._bound_base(now)and not self._retain_ordinary_base(report,now):
                return self._blocked('WAIT_LATTICE_CANDIDATE',now)
            # Only scalar speed and status are edited on this mux output.
            m=copy.copy(self.base)
        # Preserve the original proposal timestamp; a mux cannot renew stale
        # lattice geometry merely by forwarding it again.
        if pending_limit is not None:
            m.target_speed_mps=min(m.target_speed_mps,pending_limit)
            if m.target_speed_mps<=1e-6:return self._blocked('WAIT_AT_ACCELERATION_LANE_END',now)
        elif rear_wait:
            if self.ramp_speed_matching_enabled and self.rear_policy_audit.get('reason')!='WAIT_REAR_OBSERVATION':
                desired=float(self.rear_policy_audit.get('target_speed_mps') or self._effective_cruise_mps())
                m.target_speed_mps=min(self._effective_cruise_mps(),max(m.target_speed_mps,desired) if not self.rear_policy_audit.get('pace_for_passer') else min(m.target_speed_mps,desired))
                if m.target_speed_mps<=1e-6:return self._blocked('WAIT_AT_ACCELERATION_LANE_END',now)
            else:
                # Admission waits hold one speed, without staircase reductions or
                # front-car headway control. Real path/road/end limits still apply.
                held=self.rear_policy_audit.get('hold_speed_mps')
                if held is None and self.latest_scene is not None:held=float(self.latest_scene['pose'][3])
                if held is not None:m.target_speed_mps=min(m.target_speed_mps,max(0.,held))
        elif report.get('section')and report.get('distance_to_start_m',1.)<=.5 and report.get('recommended_speed_mps')is not None:
            # Gap readiness alone is not an executable lateral trajectory. If
            # its connector was rejected, keep using the ramp's own speed.
            cap=(lane_end_speed_limit(report['distance_to_wait_end_m'],self.policy)
                if report.get('merge_allowed')else report['recommended_speed_mps'])
            m.target_speed_mps=min(m.target_speed_mps,max(0.,cap))
            if m.target_speed_mps<=1e-6:return self._blocked('WAIT_AT_ACCELERATION_LANE_END',now)
        return m

    def _accident_approach_message(self, result, driver, now, occupancy):
        path, speed = result
        if path is None:
            return self._blocked(driver.reason, now), occupancy
        msg = self._pack(path, speed)
        msg.status = 'ACCIDENT_APPROACH_PREFIX' if path.get('braking_prefix') else 'ACCIDENT_APPROACH'
        return msg, occupancy

    def accident_plan(self, report, ordinary):
        driver = self.accident
        if driver is None:
            return None
        if self.merge_zone_active or self.committed or self.follow_section or self.road_highway or self.reference_active:
            driver.reset()
            return None
        if driver.blocker is None and not self._no_near_merge(report):
            return None
        self._drain_merge_inputs()
        self.simulator_feed.receive()
        now = self.get_clock().now().nanoseconds/1e9
        try:
            pose = np.asarray(fresh_state(self, self.state, self.state_rx, self.frame, self.state_timeout))
            if self.objects is None or self.state.map_id != self.route.map_id or report.get('state') == 'WAIT_INPUT':
                raise ValueError('ACCIDENT_ROUTE_OR_INPUT_UNAVAILABLE')
            if (driver.phase == 'APPROACH_ACCIDENT' and driver.anchor is not None and driver.path is None
                    and not getattr(driver, 'staging_scan', None)  # finish a budgeted launch-station search first
                    and (not driver.observation or now-stamp_seconds(self.objects.header.stamp) > .5)):
                station = driver.line.project(pose[:2], unique=True).station
                remaining = driver.anchor-station
                if not driver.can_check_entry(remaining, pose[3]):
                    source = None
                    if now-stamp_seconds(self.objects.header.stamp) > .5:
                        frames, fault, advancing, _ = self.simulator_feed.snapshot()
                        if frames and not fault and advancing >= 2 and self.simulator_transform is not None:
                            source = dict(frames=frames, transform=self.simulator_transform, route=list(self.route_key),
                                          map_id=self.route.map_id, frame=self.frame, bound_since_ns=self.simulator_route_ns)
                    scene, decoded = approach_occupancy(self.objects, now, self.route, self.frame, source)
                    result = driver.straight_approach(pose, decoded, station, remaining)
                    return self._accident_approach_message(result, driver, now, scene)
                driver.phase = 'WAIT_FOR_GAP'
            frames, fault, advancing, error = self.simulator_feed.snapshot()
            # The UDP relay runs concurrently. Read the clock AFTER freezing
            # its frames: a newly received frame can otherwise be newer than
            # `now`, and be mislabeled stale because its computed age is negative.
            now = self.get_clock().now().nanoseconds/1e9
            decoded, _ = decode_occupancy(self.objects, now, self.frame, self.route.map_id, max(.65, age_limit(self, self.object_timeout) or .65))
            if fault or advancing < 2 or not frames or self.simulator_transform is None:
                raise ValueError(error or 'ACCIDENT_NO_TRAFFIC_HISTORY')
            latest = frames[-1]
            previous = [f for f in frames if f.receipt_ns > self.simulator_route_ns
                        and .015 <= (latest.source_ns-f.source_ns)/1e9 <= .3]
            if not previous:
                raise ValueError('ACCIDENT_NO_ROUTE_BOUND_HISTORY')
            vehicles = {0x40000000+(r['id'] & 0xffff) for r in latest.records if r['kind'] == 1}
            if not vehicles and driver.blocker is None:
                return None
            truth, tracks = simulator_scene(latest, now, self.simulator_transform, previous, accident_props=True)
            verified = [o for o, t in zip(truth, tracks) if o['id'] in vehicles and t['motion_verified']]
            near_ids = {o['id'] for o in truth if o['id'] in vehicles and float(np.linalg.norm(o['center'][:2] - pose[:2])) <= 42.}
            driver.unverified_ids = [int(t['id']) for t in tracks if t['id'] in near_ids and not t['motion_verified']]
            max_dist = max((float(np.linalg.norm(o['center'][:2] - pose[:2])) for o in truth), default=0.)
            driver.enumeration_saturated = len(latest.records) >= 20 and max_dist < 42.
            complete = not driver.enumeration_saturated and not driver.unverified_ids
            stationary = [o for o in verified if np.linalg.norm(o['velocity']) < .1]
            if driver.observation:
                watch = driver.observation
                watch.update(latest.source_ns, verified, complete,
                             lambda slow: driver.detect(pose, slow) if driver.path is None else None)
                if watch.lead is None and watch.released and not driver.departed and (driver.path is None
                        or np.linalg.norm(pose[:2] - driver.path['xy'][0]) <= .25):
                    driver.reset()
                    return None
                if watch.released and driver.path is not None:
                    driver.gone = watch.misses >= 3
                blocker = watch.lead if watch.visible else driver.blocker
                if driver.blocker is None and blocker is not None:
                    # Own the stop decision even if fusion fails on this frame.
                    driver.blocker = blocker
                    driver.phase = 'APPROACH_ACCIDENT'
            else:
                blocker = driver.blocker or (driver.detect(pose, stationary) if stationary else None)
            if blocker is None:
                return None
            execution, objects = execution_occupancy(self.objects, truth, tracks, now,
                motion_tracks=self._gap_objects(decoded, now), accident_id=blocker['id'])
            if driver.observation and driver.observation.visible:
                # Use the very same fused footprint and uncertainty that the
                # executor receives; the observer owns identity and time only.
                driver.blocker = next(o for o in objects if o['id'] == blocker['id'])
                if driver.path is None and driver.anchor_center is not None and np.linalg.norm(
                        driver.blocker['center'][:2] - driver.anchor_center) > .5:
                    driver.anchor = driver.preview = None
                if driver.phase == 'NORMAL_DRIVING':
                    driver.phase = 'APPROACH_ACCIDENT'
            stopped_ids = {o['id'] for o in stationary}
            stationary = [o for o in objects if o['id'] in stopped_ids]
            lattice_return = None
            if (ordinary.status in ('RETURN_GLOBAL', GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS)
                    and self._bound_base(now) and self.base.header == ordinary.header
                    and ordinary.route_header == self.route.header and ordinary.valid and not ordinary.blocked
                    and 0 < ordinary.target_speed_mps <= self.max_speed+.001):
                lattice_return = self._base_path(ordinary)
                if lattice_return is not None:
                    lattice_return.update(speed_mps=ordinary.target_speed_mps,
                                          global_follow=ordinary.status == GLOBAL_RETURN_STATUS,
                                          smooth_return=ordinary.status == SMOOTH_RETURN_STATUS,
                                          swept_rejoin=ordinary.status == SMOOTH_RETURN_STATUS)
                    # Use the entire proposed return for rear traffic admission.
                    lattice_return['transition_m'] = float(np.linalg.norm(np.diff(lattice_return['xy'], axis=0), axis=1).sum())
            replay = getattr(self, 'sim_replay', None)
            if replay is not None:
                from .sim_curve_replay import recorded_layout
                driver.replay_staging = (self.route.map_id == 1 and blocker['id'] == 0x40000003
                                         and recorded_layout(objects))
            tracking_replay = replay is not None and replay.path is not None and not replay.past_accident
            if tracking_replay:
                # The simulator is already tracking one world curve. Rebuilding an
                # entry connector from a sideways moving ego can fail and starve
                # the tracker of a fresh plan even when that curve is still valid.
                if not replay.departed:
                    driver.phase = 'WAIT_FOR_GAP'
                    driver.gap_clear(replay.path, pose, objects, tracks, complete, now)
                else:
                    driver.phase = 'LANE_CHANGE'
                    driver.update_passer(pose, tracks, complete)
                replay.update(driver, pose, objects, complete)
                if not replay.past_accident:
                    driver.reason = replay.hold_reason or replay.end_reason or 'SIM_REPLAY_TRACKING_CURVE'
                    return self._blocked(driver.reason, now), execution
            result = driver.update(pose, objects, stationary, complete, now, traffic_tracks=tracks,
                                   approach_objects=decoded, lattice_return=lattice_return)
            if replay is not None and not tracking_replay:
                replay.update(driver, pose, objects, complete)
            if result is None:
                return None
            if driver.phase == 'APPROACH_ACCIDENT':
                return self._accident_approach_message(result, driver, now, self.objects)
            following = driver.passer_follow is not None and driver.phase in ('LANE_CHANGE', 'PASS_ACCIDENT')
            mark_scope(execution, self.route_key, following, driver.entry_gap,
                       rear_yield=driver.motion.rear_yield_admission, accident_id=blocker['id'],
                       transition_end=driver.motion.accident_endpoint)
            path, speed = result
            if path is None:
                return self._blocked(driver.reason, now), execution
            msg = self._pack(path, speed)
            msg.status = 'ACCIDENT_RETURN' if driver.phase == 'RETURN_TO_GLOBAL_PATH' else 'ACCIDENT_LANE_CHANGE'
            return msg, execution
        except (ValueError, KeyError, IndexError, TypeError) as error:
            driver.stable_gap(False)
            if driver.blocker is None:
                return None
            driver.reason = str(error)
            return self._blocked('ACCIDENT: ' + driver.reason, now), self.objects

    def _ramp_wait_path(self,now):
        try:
            if self.advisor is None or self.validator is None or self.state is None:return None
            s=self.state;p=s.pose.position;q=s.pose.orientation
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
            pose=np.array([p.x,p.y,yaw,s.twist.linear.x])
            try:
                at=self.advisor.route.project(pose[:2],unique=True)
            except ValueError as error:
                if str(error) != 'Ambiguous centreline projection':
                    raise
                at=self.advisor.route.project(pose[:2],heading=yaw,unique=True)
                if at.distance > 1.5:
                    return None
            section=next(x for x in self.advisor.sections if x.start_s-.5<=at.station<=x.end_s)
            end=self.advisor.wait_ends[section.key]
            if self.rear_policy_enabled and self.dynamic_merge:
                # Continue the actual ramp/global geometry through its native
                # join. The former provisional waiting endpoint is not a wall.
                # Full road/body/time-aligned checks still bound this prefix;
                # rear motion checks stay enabled until entry is admitted.
                end=min(self.advisor.route.length,section.end_s+30.)
                self.validator.rear_wait_ramp=True
                self.validator.rear_yield_admission=False
            if end-at.station<1.:return None
            points=self.advisor.route.slice(max(0.,at.station-.25),end,step=self.cfg.step)
            directions=np.gradient(points[:,:2],axis=0)
            path=dict(xy=points[:,:2],yaw=np.unwrap(np.arctan2(directions[:,1],directions[:,0])),
                      global_follow=True,terminal=False)
            objects=(self.ramp_collision_scene if self.latest_scene is not None and self.ramp_collision_scene is not None
                     else decode_occupancy(self.objects,now,self.frame,s.map_id,age_limit(self,self.object_timeout))[0])
            _,path=self._tracking_prefix(path,pose,objects,self.advisor.route,end-at.station,
                minimum_length=3.,ramp_bound=True)
            wait_policy=(replace(self.policy,deceleration_mps2=2.,response_s=.35)
                if self.rear_policy_enabled else self.policy)
            ramp_ceil=self._effective_cruise_mps() if self.ramp_speed_matching_enabled else self.max_speed
            speed=min(ramp_ceil,lane_end_speed_limit(end-at.station,wait_policy),
                self.validator.finite_prefix_speed(path,pose,ramp_ceil)if self.rear_policy_enabled else
                finite_prefix_speed_limit(path['xy'],pose,ramp_ceil,self.cfg.front,.85,1.5))
            if speed<=1e-6:return None
            self.wait_candidate_path=path
            msg=self._pack(path,speed)
            if self.dynamic_merge:msg.status='MERGE_KEEP_LANE'
            return msg
        except (ValueError,TypeError,AttributeError,KeyError,StopIteration):return None

    def _base_path(self, message=None):
        m = self.base if message is None else message
        if m is None or not m.valid or m.blocked or len(m.poses)<3:return None
        xy=np.array([[p.pose.position.x,p.pose.position.y]for p in m.poses]);yaw=[]
        for p in m.poses:
            q=p.pose.orientation;yaw.append(math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
        return dict(xy=xy,yaw=np.unwrap(yaw),global_follow=m.status=='FOLLOW_GLOBAL')

    def _merge_prefix(self,path,pose,objects,minimum_length=20.):
        # The original validator checks present occupancy along the entire
        # path as well as future occupancy. Keep that check: publish a checked
        # finite prefix behind the moving front car, extending the same frozen
        # world curve on subsequent observations. Never erase its old footprint.
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
        horizon=self._execution_horizon(pose)
        if arc[-1]>horizon:
            count=int(np.searchsorted(arc,horizon,side='right'))
            path=dict(path,xy=path['xy'][:count],yaw=path['yaw'][:count],terminal=False,window_limited=True)
        if isinstance(self.validator,MergeMotionValidator)and self.validator.enabled:
            self.validator.future_cruise_mps=(self.max_speed if not path.get('global_follow')
                or self.follow_section is not None else None)
            gap=(self.last_report or {}).get('gap')if minimum_length>=20. else None
            speed=self._merge_speed(path,pose,gap)
            for _ in range(3):
                self.validator.target_mps=speed
                valid,why=self.validator.validate(path,pose,objects)
                if valid:return dict(path,merge_speed_cap_mps=speed)
                if why not in ('FULL_BODY_COLLISION','MERGE_PREDICTED_BODY_COLLISION'):raise ValueError(why)
                prefix=self.validator.checked_prefix(path,pose,objects)
                if prefix is None:break
                length=float(np.linalg.norm(np.diff(prefix['xy'],axis=0),axis=1).sum())
                if length<minimum_length:break
                self.prefix_audit=dict(model='MERGE_TIME_ALIGNED_PREFIX',accepted=True,prefix_length_m=length)
                speed=min(speed,self._merge_speed(prefix,pose,gap));path=prefix
            raise ValueError('NO_TIME_ALIGNED_LOCAL_PREFIX')
        valid,why=self.validator.validate(path,pose,objects)
        if valid:return path
        if why!='FULL_BODY_COLLISION':raise ValueError(why)
        prefix,_,audit=checked_collision_prefix(path,pose,objects,self.cfg,self.validator.validate,
            lambda p,q,limit:finite_prefix_speed_limit(p['xy'],q,limit,self.cfg.front,.85,1.5),
            self.max_speed,allow_prediction=True)
        self.prefix_audit=audit
        if prefix is not None and audit['prefix_length_m']>=minimum_length:return prefix
        raise ValueError('NO_VALIDATED_LOCAL_PREFIX: '+audit['reason'])

    def _effective_cruise_mps(self):
        ceiling=self.road_speed.ceiling_kmh/3.6 if self.road_speed.enabled else self.max_speed
        return min(ceiling,max(self.max_speed,self.rear_match_mps))

    def _update_rear_speed_matching(self,scene,now):
        if not self.dynamic_merge or scene is None:
            if not self.merge_zone_active and self.committed is None and self.follow_section is None:
                self.rear_match_mps=0.;self.rear_speed_info=None
            return
        section=(self.committed['section']if self.committed is not None else
            self.follow_section if self.follow_section is not None else scene.get('section'))
        if section is None or (not self.merge_zone_active and self.committed is None and self.follow_section is None):
            self.rear_match_mps=0.;self.rear_speed_info=None;return
        ref=self.follow_reference if (self.follow_section is not None and self.follow_reference is not None)else section.target
        try:
            info=observe_rear_lane_speed(ref,scene['pose'],scene['gap_objects'],
                front_m=self.cfg.front,rear_m=self.cfg.rear,width=section.width)
        except ValueError:
            # Ego projection ambiguous this tick: no rear-speed evidence.
            info=dict(has_rear=False,rear_id=None,rear_gap_m=None,rear_speed_mps=None,recommended_speed_mps=0.)
        self.rear_speed_info=info
        if info['has_rear']:
            ceiling=self.road_speed.ceiling_kmh/3.6 if self.road_speed.enabled else self.max_speed
            self.rear_match_mps=min(ceiling,max(self.rear_match_mps*.96,info['recommended_speed_mps']))
        else:
            self.rear_match_mps=max(0.,self.rear_match_mps-.25)
        eff=self._effective_cruise_mps()
        if self.road_speed.enabled and eff>self.max_speed+.2 and self.state is not None:
            self.highway_demand_pub.publish(String(data=json.dumps(dict(
                stamp_s=now,map_id=int(self.state.map_id),frame_id=self.frame,
                rear_speed_mps=info.get('rear_speed_mps'),required_cruise_kmh=eff*3.6),allow_nan=False)))

    def _execution_horizon(self,pose):
        if not self.dynamic_merge or (self.follow_section is None and self.committed is None and not self.merge_zone_active):
            return self.local_horizon
        eff=self._effective_cruise_mps()
        v_now=max(0.,float(pose[3]))
        high_mode=bool(self.road_highway or eff>18.)
        if high_mode and v_now<24.0 and self.follow_section is None:
            # Keep merge search nimble (<50ms) at ramp speeds while retaining >110 km/h finite-prefix headroom (245m+)
            return min(450.,max(245.,v_now*13.5+45.))
        speed=max(v_now,eff,(self.follow_report or {}).get('target_speed_mps',eff))
        return min(450. if high_mode else 240.,max(self.local_horizon,speed*speed/(2*1.2)+.85*speed+self.cfg.front+15.))

    def _merge_speed(self,path,pose,gap):
        eff=self._effective_cruise_mps()
        lat_acc=3.6 if self.dynamic_merge else 2.5
        speed=local_speed_limit(path['xy'],eff*3.6,path.get('terminal',False),
            deceleration=2.0,lateral_acceleration=lat_acc,front_buffer=self.cfg.front)/3.6
        if not path.get('terminal'):
            speed=(self.validator.finite_prefix_speed(path,pose,speed)if self.rear_policy_enabled
                and self.validator.rear_wait_ramp else finite_prefix_speed_limit(path['xy'],pose,speed,self.cfg.front,.85,2.0))
        if gap:
            if gap.get('front')is not None:
                speed=min(speed,gap.get('merge_speed_cap_mps',eff))
            else:
                speed=min(speed,max(eff,gap.get('merge_speed_cap_mps',eff)))
        if self.follow_report:speed=min(speed,self.follow_report['target_speed_mps'])
        if 'merge_speed_cap_mps'in path:
            speed=min(speed,max(path['merge_speed_cap_mps'],min(speed,eff))if self.rear_match_mps>self.max_speed else path['merge_speed_cap_mps'])
        return speed

    def release_completed_follow(self,now):
        """Return an acknowledged global path to canonical occupancy after a merge.

        Run before supplemental scene construction. Missing simulator history
        must not prevent an already completed handoff to ordinary global driving.
        The current canonical scan and the candidate still pass full validation.
        """
        section=self.follow_section
        base=self.base
        status_base=(base.status.removesuffix(':BRAKING_PREFIX')
                     if base is not None and isinstance(base.status,str) else '')
        fast_highway_handoff=bool(self.road_highway or status_base in (
            'FOLLOW_LOCAL','RETURN_GLOBAL','RETURN_GLOBAL_GLOBAL_REFERENCE','RETURN_GLOBAL_SMOOTH'))
        if (not self.dynamic_merge or not self.reference_updates_enabled or section is None
                or self.committed is not None or self.advisor is None or self.validator is None
                or section.key not in self.completed_reference_merges
                or self.reference_active is None or self.follow_reference is not self.reference_line
                or not self.reference_ready({'reference_id':self.reference_active['id']},
                                            allow_recent_planner_ack=fast_highway_handoff)):
            return False
        if base is None or not base.valid or base.blocked:
            return False
        if (status_base not in ('FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL',
                                'RETURN_GLOBAL_GLOBAL_REFERENCE','RETURN_GLOBAL_SMOOTH')
                or not math.isfinite(base.target_speed_mps)or not 0<base.target_speed_mps<=self.max_speed+.001):
            return False
        try:
            pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
            if self.state.map_id!=self.route.map_id:return False
            at=self.advisor.route.project(pose[:2],previous=self.advisor.progress,
                forward=max(25.,abs(pose[3])*2.+5.),unique=True)
            if at.station<section.end_s+2. and not fast_highway_handoff:return False
            if any(s.key not in self.completed_reference_merges and s.start_s-.5<=at.station<=s.end_s
                   for s in self.advisor.sections):return False
            if self.objects is None or receive_expired(self,self.objects_rx,self.object_timeout):return False
            objects,_=decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
            path=self._base_path()
            if path is None:return False
            begin=max(0,int(np.argmin(np.linalg.norm(path['xy']-pose[:2],axis=1)))-1)
            path=dict(path,xy=path['xy'][begin:],yaw=path['yaw'][begin:],global_follow=(status_base=='FOLLOW_GLOBAL'))
            validator=self.validator.base if isinstance(self.validator,MergeMotionValidator)else self.validator
            saved_cfg=validator.cfg
            try:
                if fast_highway_handoff:
                    validator.cfg=replace(saved_cfg,margin=min(saved_cfg.margin,.10))
                ok,_=validator.validate(path,pose,objects,
                    tracking_entry_limits=(1.0,0.4) if fast_highway_handoff else None)
            finally:
                validator.cfg=saved_cfg
            if not ok:return False
        except (ValueError,TypeError,AttributeError,KeyError):return False
        self.follow_section=None;self.follow_reference=None;self.follow_report=None
        self.rear_yield.reset();self.rear_policy_audit=None
        if isinstance(self.validator,MergeMotionValidator):
            self.validator.enabled=False;self.validator.following=False
            self.validator.rear_yield_admission=False;self.validator.rear_wait_ramp=False
            self.validator.committed_tracking=False;self.validator.future_cruise_mps=None
        self.completed_follow_release=dict(reason='GLOBAL_HANDOFF_VALIDATED',section_key=section.key,
            reference_id=self.reference_active['id'],released_at_s=now,
            source_generation_stamp_s=stamp_seconds(base.header.stamp),
            canonical_obstacle_stamp_s=stamp_seconds(self.objects.header.stamp))
        return True

    def _follow_plan(self,now):
        scene=self.latest_scene
        if scene is None:return self._blocked('WAIT_MERGE_FOLLOW_INPUT',now)
        pose=scene['pose'];section=self.follow_section
        reference=self.follow_reference or section.target
        try:at=reference.project(pose[:2],unique=True)
        except ValueError as err:
            if str(err)!='Ambiguous centreline projection':raise
            try:at=reference.project(pose[:2],heading=pose[2],unique=True)
            except ValueError as err2:
                if str(err2)!='Ambiguous centreline projection':raise
                at=reference.project(pose[:2],heading=pose[2],unique=False)
        if abs(at.lateral)>section.width/2+.5:
            self.follow_section=None;self.follow_reference=None;self.follow_report=None;return None
        eff=self._effective_cruise_mps()
        self.follow_report=merge_follow_target(reference,pose,scene['gap_objects'],eff,
            gap_m=self.follow_gap,front_m=self.cfg.front,rear_m=self.cfg.rear,width=section.width,ceiling_mps=eff)
        speed=self.follow_report['target_speed_mps']
        if speed<=.05:return self._blocked('MERGE_FOLLOW_GAP_HOLD',now)
        source=reference if self.reference_updates_enabled and self.reference_active is not None else self.advisor.route
        try:progress=source.project(pose[:2],unique=True).station
        except ValueError as err:
            if str(err)!='Ambiguous centreline projection':raise
            try:progress=source.project(pose[:2],heading=pose[2],unique=True).station
            except ValueError as err2:
                if str(err2)!='Ambiguous centreline projection':raise
                progress=source.project(pose[:2],heading=pose[2],unique=False).station
        at_route_end=bool(self.advisor is not None and self.advisor.route is not None
            and float(np.linalg.norm(source.xy[-1]-self.advisor.route.xy[-1]))<=2.)
        if not at_route_end and source.length-progress<60.:
            if self._bound_base(now):
                self.follow_section=None;self.follow_reference=None;self.follow_report=None
                return deserialize_message(serialize_message(self.base),type(self.base))
            if self.advisor is not None and self.advisor.route is not None:
                source=self.advisor.route;at_route_end=True
                try:progress=source.project(pose[:2],unique=True).station
                except ValueError as err:
                    if str(err)!='Ambiguous centreline projection':raise
                    try:progress=source.project(pose[:2],heading=pose[2],unique=True).station
                    except ValueError as err2:
                        if str(err2)!='Ambiguous centreline projection':raise
                        progress=source.project(pose[:2],heading=pose[2],unique=False).station
        end=min(source.length,progress+self._execution_horizon(pose))
        if end-progress<1.5:
            return deserialize_message(serialize_message(self.base),type(self.base))if self._bound_base(now)else self._blocked('WAIT_DESTINATION_PLAN',now)
        points=source.slice(max(0.,progress-.25),end,step=self.cfg.step);directions=np.gradient(points[:,:2],axis=0)
        path=dict(xy=points[:,:2],yaw=np.unwrap(np.arctan2(directions[:,1],directions[:,0])),global_follow=True,
            terminal=bool(end>=source.length-1e-6 and at_route_end))
        base_path=self._base_path()
        if (self.reference_updates_enabled and self.reference_active is not None and base_path is not None
                and self.reference_ready({'reference_id':self.reference_active['id']})and self.base.status=='FOLLOW_GLOBAL'):
            path=dict(base_path,terminal=bool(self.base.terminal))
            path['merge_speed_cap_mps']=self.base.target_speed_mps
        self.validator.target_mps=speed
        try:_,path=self._tracking_prefix(path,pose,scene['objects'],source,source.length-progress,minimum_length=3.)
        except ValueError as error:return self._blocked('MERGE_FOLLOW: '+str(error),now)
        msg=self._pack(path,self._merge_speed(path,pose,None));msg.status='MERGE_FOLLOW_GLOBAL';return msg

    def _pack(self,path,speed):
        m=LocalPlan();m.header.frame_id=self.frame;m.header.stamp=self.get_clock().now().to_msg()
        m.route_header=self.route.header;m.map_id=self.route.map_id;m.obstacle_stamp=self.objects.header.stamp
        m.poses=self._path_poses(path,m.header);m.valid=True;m.blocked=False
        m.terminal=bool(path.get('terminal'));m.target_speed_mps=float(speed);m.status='FOLLOW_LOCAL'
        return m

    def _tracking_prefix(self,path,pose,objects,reference,remaining,minimum_length=20.,ramp_bound=False):
        old_prefix=None
        try:old_prefix=self._merge_prefix(path,pose,objects,minimum_length=minimum_length)
        except ValueError as error:
            if not self.dynamic_merge or str(error)!='ENTRY_MISMATCH':raise
        if not self.dynamic_merge:return path,old_prefix
        now=self.get_clock().now().nanoseconds/1e9
        age=max(0.,min(.3,now-(self.last_report or {}).get('state_stamp_s',now)))
        self.tracking_audit=tracking_margin(path,pose,prediction_s=.2+age)
        if old_prefix is not None and not self.tracking_audit['refresh']:return path,old_prefix
        if (old_prefix is not None and self.rear_policy_enabled and self.committed is not None
                and not ramp_bound):
            # Once committed, a small tracking error belongs to the follower.
            # Re-anchoring a long connector to every transient heading can
            # bend back out of the lane even though the frozen curve is valid.
            self.tracking_audit['retained_world_curve']=True
            return path,old_prefix
        reason='ENTRY_MISMATCH'if old_prefix is None else 'PREEMPTIVE_TRACKING_REFRESH'
        try:
            recovered=connector(reference,pose,remaining,
                duration_s=self.policy.change_time_s+self.policy.response_s,step=self.cfg.step,
                goal=None if ramp_bound else self.advisor.route.points[-1,:2],allow_aligned=True,
                horizon_m=450. if self.road_highway else 240.,
                acceleration_mps2=min(2.,self.policy.gap_wait_acceleration_mps2)if self.dynamic_merge and not ramp_bound else 0.,
                cruise_mps=self._effective_cruise_mps())
            if ramp_bound:
                keep=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(recovered['xy'],axis=0),axis=1))]<=remaining
                recovered=dict(recovered,xy=recovered['xy'][keep],yaw=recovered['yaw'][keep],terminal=False)
            prefix=self._merge_prefix(recovered,pose,objects,minimum_length=minimum_length)
        except ValueError as error:
            self.recovery_audit=dict(reason=reason,validated=False,rejection=str(error),retained_valid_path=old_prefix is not None)
            if old_prefix is not None:return path,old_prefix
            raise
        self.recovery_audit=dict(reason=reason,validated=True,retained_valid_path=False)
        return recovered,prefix

    def _committed_prefix(self,c,pose,objects,progress):
        if isinstance(self.validator,MergeMotionValidator):
            self.validator.committed_tracking=self.rear_policy_enabled
        remaining=c['section'].end_s-progress.station
        if self.dynamic_merge and c['departed']:
            # A continuation after real lane entry may finish on the checked
            # mainline beyond the merge node. This never starts a late merge.
            target=c['section'].target;at=target.project(pose[:2])
            remaining=max(remaining,target.length-at.station)
            goal=target.project(self.advisor.route.points[-1,:2])
            if goal.distance<=.25:remaining=min(remaining,goal.station-at.station)
        path,prefix=self._tracking_prefix(crop_committed(c['path'],pose),pose,objects,c['section'].target,remaining)
        if self.recovery_audit and self.recovery_audit.get('validated'):
            c['path']=path
            self.recovery_audit.update(target_link=c['section'].target_link,body_entered=bool(c['departed']))
        return prefix

    @staticmethod
    def _path_poses(path,header):
        from geometry_msgs.msg import PoseStamped
        poses=[]
        for xy,yaw in zip(path['xy'],path['yaw']):
            p=PoseStamped();p.header=header;p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1])
            p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2);poses.append(p)
        return poses

    def _acceleration_scene_ready(self,report,scene):
        gap=report.get('gap')or {};coverage=scene.get('coverage')if scene is not None else None
        return bool(self.dynamic_merge and scene is not None and self.validator is not None
            and self.merge_zone_active and isinstance(coverage,dict)and coverage.get('valid')is True
            and coverage.get('occluded')is False and gap.get('reason')in ('GAP_UNSAFE','TARGET_LANE_OVERLAP')
            and self.advisor.progress-scene['section'].start_s>=self.policy.minimum_acceleration_distance_m
            and not gap.get('uncertain_ids')and gap.get('traffic')
            and all(a.get('verified')for a in gap['traffic']))

    TRANSIENT_INPUT_REASONS=('MERGE_INPUT_UNAVAILABLE','LIVE_MERGE_TRUTH_STALE','LIVE_MERGE_MOTION_HISTORY_MISSING',
                             'Vehicle state stale','Canonical obstacle input stale','Raw obstacle input stale','INPUT_AGED')

    def _transient_input_hold(self,m):
        """Keep the last good plan through a short input-latency blip at speed.

        The held plan keeps its original stamp, so the executor still expires
        it after candidate_timeout (1 s) and re-checks it against its own
        current state and obstacles every cycle meanwhile."""
        mono=time.monotonic()
        if m.valid and not m.blocked:
            self._last_good_output=(m,mono);return m
        last=getattr(self,'_last_good_output',None)
        if (m.blocked and any(r in m.status for r in self.TRANSIENT_INPUT_REASONS) and last is not None
                and mono-last[1]<=1. and self.route is not None and last[0].route_header==self.route.header
                and self.state is not None and float(self.state.twist.linear.x)>8.):
            self.transient_hold_audit=dict(reason=m.status,held_age_s=mono-last[1])
            return last[0]
        return m

    def _rear_admission(self,report,scene,now):
        if not(self.rear_policy_enabled and self.dynamic_merge and self.merge_zone_active
                and scene is not None and scene['section']is not None):return report
        if self.reference_updates_enabled and scene['section'].key in self.completed_reference_merges:return report
        eff=self._effective_cruise_mps()
        if self.committed is None:
            audit=self.rear_yield.update(scene['section'],scene['pose'],scene['objects'],scene['gap_objects'],
                scene.get('coverage'),self.merge_candidate_path,now,self.cfg,replace(self.policy,cruise_mps=eff),
                distance_to_end_m=report.get('distance_to_end_m'))
        else:
            audit=dict(self.rear_yield.audit or {},active=True,admission_locked=True,
                admission_clear=True,reason='COMMITTED_ACCELERATING_MERGE',front_distance_following=False,
                target_speed_mps=eff)
        self.rear_policy_audit=audit
        report=dict(report,gap=dict(report.get('gap')or {},safe=audit['admission_clear'],
            reason=audit['reason'],merge_speed_cap_mps=eff,speed_matched=True),
            merge_allowed=bool(audit['admission_clear']),
            rolling_wait=dict(active=not audit['admission_clear'],action='KEEP_RAMP_SPEED',
                speed_cap_mps=audit.get('hold_speed_mps'),forecast_only=True))
        self.last_report=report
        self.last_intent=dict(self.last_intent or {},valid=bool(audit['admission_clear']))
        self.validator.target_mps=eff
        self.validator.rear_yield_admission=bool(audit['admission_clear'])
        return report

    def _checked_acceleration_entry(self,path,prefix,pose,objects,gap,remaining_transition=None):
        speed=self._merge_speed(prefix,pose,gap)
        transition=path['transition_m']if remaining_transition is None else remaining_transition
        length=float(np.linalg.norm(np.diff(prefix['xy'],axis=0),axis=1).sum())
        if length<transition+self.cfg.front+self.cfg.rear+1.:raise ValueError('WAIT_COMPLETE_LATERAL_PATH')
        if speed<max(.3,.85*pose[3]):raise ValueError('WAIT_ROLLING_MERGE_SPEED')
        self.validator.target_mps=speed
        if not self.validator.entry_gap_clear(prefix,pose,objects,transition,self.policy.minimum_gap_m):
            raise ValueError('PREDICTED_ENTRY_GAP_TOO_SMALL')
        return dict(accepted=True,model='CHECKED_ACCELERATING_MERGE',target_speed_mps=speed,
            acceleration_mps2=min(2.,self.policy.gap_wait_acceleration_mps2),
            transition_m=transition,checked_prefix_m=length,coarse_gap_reason=gap.get('reason'))

    def _refresh_execution_occupancy(self,previous):
        # Path search is slower than scene fusion. The proposed world curve
        # remains frozen; the final executor must check it against observations
        # received DURING that search, not a scene already aged by that work.
        if not self.dynamic_merge:return previous
        canonical=previous is self.objects
        self._drain_merge_inputs()
        if canonical:
            # The approach before the mapped merge zone uses the ordinary
            # canonical scene, but path-search time must not age that scene
            # either. Preserve the actual sensor timestamp on the newer scan.
            return self.objects
        if not (self.simulator_enabled and previous.valid
                and previous.status.startswith('MERGE_OCCUPANCY_UNION')and self.latest_scene is not None):
            return previous
        self.simulator_feed.receive()
        # UDP burst decoding can also outlive a state sample.
        self._drain_merge_inputs()
        now=self.get_clock().now().nanoseconds/1e9
        try:
            pose=np.asarray(fresh_state(self,self.state,self.state_rx,self.frame))
            if self.state.map_id!=self.route.map_id:raise ValueError('VEHICLE_MAP_CHANGED')
            if receive_expired(self,self.objects_rx,self.object_timeout):raise ValueError('WAIT_FRESH_OCCUPANCY')
            decoded,_=decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self,self.object_timeout))
            section=self.latest_scene['section']or self.follow_section
            if section is None:return self.objects
            self._supplement_scene(pose,decoded,self._gap_objects(decoded,now),section,None,now)
            return self.execution_scene_message
        except (ValueError,TypeError,KeyError)as error:
            if str(error)=='Vehicle state stale' and self.state is not None:
                self.get_logger().warning(
                    'MERGE_EXECUTION_REFRESH: Vehicle state stale stamp_age=%.3fs rx_age=%.3fs' %
                    (now-stamp_seconds(self.state.header.stamp),time.monotonic()-self.state_rx),
                    throttle_duration_sec=1.)
            invalid=TrackedObstacles();invalid.header.frame_id=self.frame
            invalid.header.stamp=self.get_clock().now().to_msg();invalid.map_id=self.route.map_id
            invalid.valid=False;invalid.status='MERGE_EXECUTION_REFRESH: '+str(error)
            return invalid

    def _stage(self,name):
        # Diagnostic only: per-stage wall time of this tick (2026-12-16 stutter).
        t=time.monotonic();self.stage_ms[name]=round(self.stage_ms.get(name,0.)+(t-self._stage_t)*1000.,1);self._stage_t=t

    def tick(self):
        self._stage_t=time.monotonic();self.stage_ms={};self.advisor_stage_ms={}
        if getattr(self, 'sim_replay', None) is not None:
            self.sim_replay.override = None
        self._drain_merge_inputs()
        if self.simulator_feed is not None:self.relay_live_sources()
        if self.road_speed.enabled:
            self.max_speed=self.road_speed.speed(self.state)/3.6
            highway=self.road_speed.highway
            if highway!=self.road_highway:
                self.road_highway=highway
                self.policy=(replace(self.normal_policy,cruise_mps=HIGHWAY_CRUISE_KMH/3.6,
                    maximum_mainline_speed_mps=max(self.normal_policy.maximum_mainline_speed_mps,110./3.6+5.))
                    if highway else self.normal_policy)
                self.follow_gap=23. if highway else self.normal_follow_gap
                self.local_horizon=450. if highway else self.normal_local_horizon
                self.cfg.step=.5 if highway else .25
                self.cfg.cruise_mps=self.max_speed
                if self.validator is not None:
                    self.validator.cfg.cruise_mps=self.max_speed;self.validator.cfg.step=self.cfg.step
                if self.advisor is not None:self.advisor.policy=self.policy;self.advisor.invalidate();self.advisor.rolling_wait.reset()
        tick_started=time.monotonic();self.prefix_audit=None;self.recovery_audit=None;self.tracking_audit=None
        self.ordinary_transport_audit=None
        self.admission_audit=None
        self.execution_scene_message=None
        self.ramp_execution_scene_message=None;self.ramp_collision_scene=None
        self.wait_candidate_path=None;self.merge_candidate_path=None
        self.follow_report=None
        self.rear_policy_audit=None
        self.release_completed_follow(self.get_clock().now().nanoseconds/1e9)
        self._stage('inputs')
        self._update_simulator_transform();self._observe_coverage();self._stage('transform_coverage')
        super().tick();self._stage('advisor')
        if (self.reference_updates_enabled and isinstance(self.last_report,dict)
                and (self.last_report.get('section') or {}).get('key') in self.completed_reference_merges):
            self.last_report=dict(self.last_report,state='NO_MERGE_AHEAD',merge_allowed=False,
                reason=None,section=None,rolling_wait=dict(active=False),recommended_speed_mps=None)
            self.last_intent=dict(self.last_intent or {},valid=False)
            if self.latest_scene is not None and getattr(self.latest_scene.get('section'),'key',None) in self.completed_reference_merges:
                self.latest_scene=dict(self.latest_scene,section=None)
        if self.simulator_enabled and self.latest_scene is None:
            feed=self.simulator_feed
            self.simulator_audit=dict(enabled=True,valid=False,reason=(self.last_report or {}).get('reason'),
                source='SIMULATOR_NEAREST20_ENUMERATION',received=feed.received,invalid=feed.invalid,
                duplicates=feed.duplicates,kernel_drops=feed.drops,stream_error=feed.error,
                last_receipt_s=feed.frames[-1].receipt_ns/1e9 if feed.frames else None)
            self.simulator_pub.publish(String(data=json.dumps(self.simulator_audit,allow_nan=False)))
        report=self.last_report or {};scene=self.latest_scene
        now=self.get_clock().now().nanoseconds/1e9
        if self.advisor is not None and self.state is not None:
            try:
                p=self.state.pose.position
                at=self.advisor.route.project([p.x,p.y],unique=True)
                if at.distance<=7.:
                    self.merge_zone_active=any(s.key not in self.completed_reference_merges and s.start_s-.5<=at.station<=s.end_s for s in self.advisor.sections)
                else:
                    self.merge_zone_active=False
            except ValueError:pass
        self._update_rear_speed_matching(scene,now)
        eff_cruise=self._effective_cruise_mps()
        phase='WAIT_GAP_ROLLING'if report.get('rolling_wait',{}).get('active')else 'LATTICE';reason=None
        if isinstance(self.validator,MergeMotionValidator):
            self.validator.enabled=bool(self.merge_zone_active or self.committed is not None or self.follow_section is not None)
            # Highway merges use the saved 2026-12-14 validator behaviour.
            self.validator.highway_mode=bool(self.road_highway)
            self.validator.target_mps=min(eff_cruise,report.get('gap',{}).get('merge_speed_cap_mps',eff_cruise))
            self.validator.following=self.follow_section is not None;self.validator.follow_gap_m=self.follow_gap
            self.validator.rear_yield_admission=bool(self.rear_policy_enabled
                and (self.committed is not None or self.follow_section is not None))
            self.validator.rear_wait_ramp=False
            self.validator.committed_tracking=False
        if report.get('state')in ('WAIT_AT_END','BRAKE_FOR_END'):phase=report['state']
        if report.get('state')=='WAIT_INPUT'and simulator_input_wait(report.get('reason')):
            phase='WAIT_GAP_INPUT_ON_RAMP'
        preview_error=None
        if (scene is not None and self.merge_zone_active and scene['section']is not None and self.committed is None
                and scene['section'].key not in self.completed_reference_merges):
            try:
                dur=self.policy.change_time_s+self.policy.response_s
                cand_rem=float(report['distance_to_end_m'])
                if self.dynamic_merge and self.ramp_speed_matching_enabled:
                    # Converging highway acceleration lanes continue seamlessly into downstream_route_lane;
                    # allow a smooth road-checked connector across the join node instead of stranding at WAIT_AT_END!
                    cand_rem=max(cand_rem,min(95.,max(28.,float(scene['pose'][3])*dur+8.)))
                self.merge_candidate_path=connector(scene['section'].target,scene['pose'],cand_rem,
                    duration_s=dur,step=self.cfg.step,
                    goal=self.advisor.route.points[-1,:2],horizon_m=450. if self.road_highway else 240.,
                    acceleration_mps2=min(2.,self.policy.gap_wait_acceleration_mps2)if self.dynamic_merge else 0.,
                    cruise_mps=self._effective_cruise_mps())
            except ValueError as error:preview_error=str(error)
        report=self._rear_admission(report,scene,now)
        if self.rear_policy_audit and not self.rear_policy_audit['admission_clear']:phase='WAIT_REAR_CORRIDOR_KEEP_SPEED'
        try:
            if self.dynamic_merge and scene is not None and self.follow_section is not None:
                self.follow_report=merge_follow_target(self.follow_reference or self.follow_section.target,scene['pose'],scene['gap_objects'],
                    eff_cruise,gap_m=self.follow_gap,front_m=self.cfg.front,rear_m=self.cfg.rear,width=self.follow_section.width,ceiling_mps=eff_cruise)
                self.validator.target_mps=self.follow_report['target_speed_mps']
            acceleration_prefix=None
            acceleration_ready=(self.committed is None and not self.rear_policy_audit
                and self._acceleration_scene_ready(report,scene))
            if acceleration_ready and self.merge_candidate_path is not None:
                try:
                    acceleration_prefix=self._merge_prefix(self.merge_candidate_path,scene['pose'],scene['objects'])
                    self.admission_audit=self._checked_acceleration_entry(self.merge_candidate_path,
                        acceleration_prefix,scene['pose'],scene['objects'],report['gap'])
                    scan=scene['scan']
                    if (self.accel_seen_at is not None and now-self.accel_seen_at>.5
                            or self.accel_scan is not None and scan<self.accel_scan):
                        self.accel_clear_since=None;self.accel_scan=None;self.accel_scans=0
                    if self.accel_clear_since is None:self.accel_clear_since=now
                    if self.accel_scan is None or scan>self.accel_scan:self.accel_scan=scan;self.accel_scans+=1
                    self.accel_seen_at=now
                    acceleration_ready=(self.accel_scans>=self.policy.confirm_scans
                        and now-self.accel_clear_since>=self.policy.confirm_s)
                except ValueError as error:
                    self.admission_audit=dict(accepted=False,model='CHECKED_ACCELERATING_MERGE',reason=str(error))
                    acceleration_ready=False
            else:acceleration_ready=False
            if not acceleration_ready and not(self.admission_audit or {}).get('accepted'):
                self.accel_clear_since=None;self.accel_scan=None;self.accel_scans=0;self.accel_seen_at=None
            if (self.committed is None and ((self.last_intent or {}).get('valid')or acceleration_ready)
                    and (scene is None or scene['section']is None or scene['section'].key not in self.completed_reference_merges)):
                if self.validator is None or scene is None:raise ValueError('WAIT_MERGE_VALIDATOR')
                section=scene['section']
                if section.target_link not in self.validator.road.allowed_links:
                    raise ValueError('TARGET_LANE_NOT_PERMITTED_BY_EXISTING_ROAD')
                if self.merge_candidate_path is None:raise ValueError(preview_error or 'NO_MERGE_CANDIDATE')
                path=self.merge_candidate_path
                try:
                    prefix=acceleration_prefix if acceleration_ready else self._merge_prefix(path,scene['pose'],scene['objects'])
                    if self.dynamic_merge:
                        length=float(np.linalg.norm(np.diff(prefix['xy'],axis=0),axis=1).sum())
                        if length<path['transition_m']+self.cfg.front+self.cfg.rear+1.:
                            raise ValueError('WAIT_COMPLETE_LATERAL_PATH')
                        minimum=(max(.1,scene['pose'][3])if self.rear_policy_enabled else .85*scene['pose'][3])
                        if self._merge_speed(prefix,scene['pose'],report.get('gap'))<minimum:
                            raise ValueError('WAIT_ROLLING_MERGE_SPEED')
                    if not self.dynamic_merge and self._merge_speed(prefix,scene['pose'],report.get('gap'))<.8*scene['pose'][3]:
                        raise ValueError('WAIT_LONGER_FRONT_GAP_FOR_ROLLING_MERGE')
                except ValueError as error:raise ValueError('CONNECTOR_REJECTED: '+str(error))
                self.committed=dict(path=path,section=section,start_pose=scene['pose'].copy(),departed=False,
                                    lateral_goal_station=path['merge_target_station'],
                                    start_lateral=section.target.project(scene['pose'][:2]).lateral)
                if self.reference_updates_enabled:
                    self.follow_section=None;self.follow_reference=None;self.follow_report=None
                    self.validator.following=False
                self.merge_in_progress=True
            if self.committed is not None:
                phase='MERGING'
                if scene is None or self.validator is None:raise ValueError('MERGE_INPUT_UNAVAILABLE')
                c=self.committed;pose=scene['pose'];objects=scene['objects']
                progress=self.advisor.route.project(pose[:2],previous=self.advisor.progress)
                lateral=c['section'].target.project(pose[:2]).lateral
                c['departed']=c['departed']or (body_entered_lane(c['section'].target,pose,c['section'].width,self.cfg)
                    if self.dynamic_merge else abs(lateral-c['start_lateral'])>.35)
                lateral_complete=(abs(lateral)<.4 and abs(angle_delta(pose[2],c['section'].target.project(pose[:2]).heading))<math.radians(8.)
                    and c['section'].target.project(pose[:2]).station>=c['lateral_goal_station']-.5)
                if self.dynamic_merge and abs(lateral)<.4 and(not self.rear_policy_enabled or lateral_complete):
                    eff_follow=self._effective_cruise_mps()
                    self.follow_section=c['section']
                    self.follow_report=merge_follow_target(c['section'].target,pose,scene['gap_objects'],eff_follow,
                        gap_m=self.follow_gap,front_m=self.cfg.front,rear_m=self.cfg.rear,width=c['section'].width,ceiling_mps=eff_follow)
                    self.validator.target_mps=self.follow_report['target_speed_mps']
                    self.validator.following=True
                base_path=self._base_path()
                global_ready=(progress.station>=c['section'].end_s+2. and progress.distance<.4
                    and abs(angle_delta(pose[2],progress.heading))<math.radians(8.))
                if self.reference_updates_enabled and self.reference_active is not None and c.get('reference_id'):
                    updated=self.reference_line.project(pose[:2])
                    global_ready=(lateral_complete and updated.distance<.4
                        and abs(angle_delta(pose[2],updated.heading))<math.radians(8.))
                target_at=c['section'].target.project(pose[:2])
                if (c['departed'] and c['section'].target.length-target_at.station<50.
                        and self.advisor.route.length-progress.station>60.):
                    self.committed=None;self.merge_in_progress=False;phase='RETURNED_GLOBAL'
                    if self.reference_updates_enabled:self.completed_reference_merges.add(c['section'].key)
                    if self._bound_base(now):
                        self.follow_section=None;self.follow_reference=None;self.follow_report=None
                        m=self._normal(report,now)
                    else:
                        self.follow_section=c['section'];self.follow_reference=self.advisor.route
                        m=self._follow_plan(now)
                elif self.dynamic_merge and global_ready and self.follow_section is not None and self.reference_ready(c):
                    self.follow_reference=(self.reference_line if self.reference_updates_enabled else self.advisor.route)
                    m=self._follow_plan(now)
                    if not self.reference_updates_enabled or m is not None and m.valid and not m.blocked:
                        self.committed=None;self.merge_in_progress=False;phase='RETURNED_GLOBAL'
                        if self.reference_updates_enabled:self.completed_reference_merges.add(c['section'].key)
                    else:
                        phase='WAIT_VALIDATED_REFERENCE_HANDOFF'
                        path=self._committed_prefix(c,pose,objects,progress)
                        m=self._pack(path,self._merge_speed(path,pose,report.get('gap')));m.status='MERGE_LOCAL_FOLLOW'
                elif (not self.dynamic_merge and progress.station>=c['section'].end_s+2. and progress.distance<.4
                        and abs(angle_delta(pose[2],progress.heading))<math.radians(8.)
                        and self._bound_base(now)and base_path is not None
                        and self.validator.validate(base_path,pose,objects)[0]):
                    self.committed=None;self.merge_in_progress=False;phase='RETURNED_GLOBAL'
                    m=self._normal(report,now)
                else:
                    gap=report.get('gap')
                    # Commitment never switches back to the ramp, including
                    # before the body crosses the target lane boundary. Dynamic
                    # merges recheck this same maneuver against timed occupancy;
                    # a failed check retains commitment and blocks below.
                    if (not self.dynamic_merge and progress.station<c['section'].end_s
                            and (not gap or not gap.get('safe'))):
                        raise ValueError('MERGE_GAP_OR_VISIBILITY_LOST')
                    try:path=self._committed_prefix(c,pose,objects,progress)
                    except ValueError as error:raise ValueError('COMMITTED_RECHECK: '+str(error))
                    speed=self._merge_speed(path,pose,gap)
                    if speed<=1e-6:
                        if progress.station>=c['section'].end_s-2. and progress.distance<.8 and abs(angle_delta(pose[2],progress.heading))<math.radians(15.):
                            self.committed=None;self.merge_in_progress=False;phase='RETURNED_GLOBAL'
                            if self.reference_updates_enabled:self.completed_reference_merges.add(c['section'].key)
                            m=self._normal(report,now)
                        else:
                            raise ValueError('MERGE_FINITE_PATH_LIMIT')
                    else:
                        m=self._pack(path,speed)
                        if self.dynamic_merge:m.status='MERGE_LOCAL_FOLLOW'if self.follow_report else 'MERGE_LOCAL'
            else:m=self._normal(report,now)
        except (ValueError,KeyError,TypeError,IndexError)as e:
            reason=str(e)
            # Once a lateral maneuver exists, a failure commands a stop on
            # that maneuver. It never silently snaps back to the ramp path.
            if self.committed is not None or self.follow_section is not None:
                m = self._blocked(reason, now)
            else:
                m = self._normal(report, now)
        execution=(self._missing_execution_scene(report,now)if scene is None else
                   self.execution_scene_message if self.committed is not None or self.follow_section is not None else
                   self.ramp_execution_scene_message if self.merge_zone_active and self.ramp_execution_scene_message is not None else self.objects)
        execution=self._refresh_execution_occupancy(execution)
        if m.status=='MERGE: WAIT_LATTICE_CANDIDATE' and self._ordinary_transport(report):
            # Occupancy refresh also drains the proposal mailbox. Do not send
            # a pre-refresh WAIT after a new usable proposal has arrived.
            m=self._normal(report,self.get_clock().now().nanoseconds/1e9)
            execution=self.objects
            self.ordinary_transport_audit['late_refresh_retry']=True
        if self.dynamic_merge and execution.valid and scene is not None and (
                self.merge_zone_active or self.committed is not None or self.follow_section is not None):
            if execution is self.objects:execution=deserialize_message(serialize_message(execution),type(execution))
            mark_scope(execution,self.route_key,self.follow_section is not None,self.follow_gap,
                rear_yield=bool(self.rear_policy_enabled and (self.committed is not None or self.follow_section is not None)),
                rear_wait=bool(self.rear_policy_enabled and self.committed is None and self.merge_zone_active))
        self._stage('merge_logic')
        accident_result = self.accident_plan(report, m)
        self._stage('accident')
        if accident_result is not None:
            m, execution = accident_result
            phase, reason = self.accident.phase, self.accident.reason
        else:
            m=self._transient_input_hold(m)
        self.execution_obstacles_pub.publish(execution)
        self.output.publish(m)
        self.execution_bundle_pub.publish(String(data=pack_bundle(m,execution)))
        self.update_committed_reference(now,m)
        self.update_avoidance_reference(self.get_clock().now().nanoseconds/1e9,m,report if accident_result is None else {})
        self._stage('publish_references')
        candidates=[]
        if self.merge_zone_active and scene is not None:
            local=self.committed is not None
            merge_path=(dict(xy=np.array([[p.pose.position.x,p.pose.position.y]for p in m.poses]))
                if local and m.valid and len(m.poses)>=3 else self.committed['path']if local else self.merge_candidate_path)
            candidates=[dict(index=0,name='KEEP_LANE',path=self.wait_candidate_path,selected=not local,
                valid=bool(not local and m.valid and not m.blocked),reason='CHECKED_LOCAL_PREFIX'if m.valid else m.status),
                dict(index=1,name='MERGE',path=merge_path,selected=local,
                valid=bool(local and m.valid and not m.blocked),
                reason=reason or preview_error or ('SELECTED_LOCAL_PATH'if local else
                    report.get('gap',{}).get('reason','WAIT_FRESH_GAP')))]
        if accident_result is not None and self.accident.preview is not None:
            path = self.accident.path if self.accident.path is not None else self.accident.preview
            name = 'ACCIDENT_RETURN' if phase == 'RETURN_TO_GLOBAL_PATH' else 'ACCIDENT_LANE_CHANGE'
            candidates = [dict(index=0, name=name, path=path,
                selected=self.accident.path is not None, valid=bool(self.accident.path is not None
                and m.valid and not m.blocked), reason=reason)]
            candidate = candidates[0]
            driver = self.accident
            state = {'WAIT_FOR_GAP':'GAP_SEARCH', 'APPROACH_ACCIDENT':'PREPARE_LANE_CHANGE',
                     'LANE_CHANGE':('EXECUTE_LANE_CHANGE' if driver.departed else 'READY_TO_EXECUTE'),
                     'PASS_ACCIDENT':'LANE_CHANGE_COMPLETE'}.get(phase,phase)
            if driver.departed and not candidate['valid']:
                state = 'ABORT_STOP'
            candidate.update(candidate_id=f'{self.route_key[0]}.{self.route_key[1]}/{driver.generation}',
                assessment='SAFE' if candidate['valid'] else 'BLOCKED',
                state=state, unverified_ids=driver.unverified_ids, enumeration_saturated=driver.enumeration_saturated,
                transition_m=path.get('transition_m'),
                center_first_collision_distance_m=path.get('center_first_collision_distance_m'),
                proposed_speed_mps=m.target_speed_mps, t1_ns=driver.safe_ns,
                t2_ns=driver.approved_ns, motion_check=driver.motion.risk,
                rear_check=driver.rear_yield.audit)
        corridors=[o for o in scene['objects']if o['id']>=0x60000000]if scene is not None else []
        display=candidate_markers(m.header,candidates,corridors,
            self.state.pose.position.z+.3 if self.state is not None else .3,
            rear_corridors=self.accident.rear_yield.corridors if accident_result is not None and phase == 'WAIT_FOR_GAP' else self.rear_yield.corridors if self.rear_policy_enabled and self.committed is None
                and self.merge_zone_active and self.rear_policy_audit is not None else (),
            selected_blue=not self.execution_path_color_authority)
        from morai_common.marker_updates import incremental_markers
        self._display_keys=incremental_markers(display,getattr(self,"_display_keys",None))
        self.candidate_markers_pub.publish(display)
        self.candidate_status_pub.publish(String(data=json.dumps(dict(stamp_s=now,route_stamp=self.route_key,
            plan_stamp_ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec,
            prediction_horizon_s=self.policy.change_time_s+self.policy.response_s,
            predicted_corridor_ids=[o['id']for o in corridors],
            candidates=[{k:v for k,v in c.items()if k!='path'}for c in candidates]),allow_nan=False)))
        self.control_status.publish(String(data=json.dumps(dict(stamp_s=now,phase=phase,reason=reason,
            committed=self.committed is not None,route_stamp=self.route_key,target_speed_mps=m.target_speed_mps,
            valid=m.valid and not m.blocked,final_validator='local_path_executor',prefix=self.prefix_audit,
            merge_only_motion_policy=self.dynamic_merge,following=self.follow_report,recovery=self.recovery_audit,
            tracking=self.tracking_audit,
            accident_lane=(dict(fsm_state=self.accident.fsm_state,
                observed_stop_s=self.accident.observation.elapsed if self.accident.observation else None,
                missing_frames=self.accident.observation.misses if self.accident.observation else None,
                blocker_id=int(self.accident.blocker['id']) if self.accident.blocker else None,
                published_plan_status=m.status,
                target_lane=self.accident.target_id, distance_m=self.accident.distance,
                start_stamp_s=self.accident.change_started, staging_station_m=self.accident.anchor,
                stop_station_m=self.accident.stop_station(), wait_gap_m=self.accident.wait_gap,
                curve_trials=self.accident.curve_trials,
                entry_fit=self.accident.entry_job.audit,
                staging_curve_clear=self.accident.staging_valid, return_check=self.accident.return_reason,
                rear_admission=self.accident.rear_yield.audit, path_check=self.accident.path_reason,
                path_risk=self.accident.motion.risk,
                passing_vehicle=self.accident.passer_follow,
                replay_wait=getattr(getattr(self,'sim_replay',None),'hold_reason',None))
                if accident_result is not None else None),
            ordinary_lattice_transport=self.ordinary_transport_audit,
            avoidance_global_reference=self.avoidance_reference_audit,
            completed_follow_release=self.completed_follow_release,
            committed_reference=dict(enabled=self.reference_updates_enabled,generation=self.reference_generation,
                reference_id=self.reference_active['id']if self.reference_active else None,
                waiting_for_consumers=bool(self.committed is not None and not self.reference_ready(self.committed)),
                error=self.reference_error),
            acceleration_admission=self.admission_audit,
            merge_candidate_available=self.merge_candidate_path is not None,
            merge_candidate_error=preview_error,
            rear_corridor_policy=self.rear_policy_audit,
            road_mode='HIGHWAY'if self.road_highway else 'NORMAL',cruise_mps=self.max_speed,
            canonical_input_age_s=now-stamp_seconds(self.objects.header.stamp)if self.objects is not None else None,
            processing_ms=(time.monotonic()-tick_started)*1000.,
            stage_ms=dict(self.stage_ms,**{'advisor.'+k:v for k,v in self.advisor_stage_ms.items()})),allow_nan=False)))

    def destroy_node(self):
        if getattr(self,'accident_pool',None) is not None:self.accident_pool.shutdown(wait=False,cancel_futures=True)
        if getattr(self, 'sim_replay', None) is not None:
            self.sim_replay.sock.close()
        if self.reference_pool is not None:self.reference_pool.shutdown(wait=False,cancel_futures=True)
        if getattr(self,'reference_process_pool',None) is not None:
            self.reference_process_pool.shutdown(wait=False,cancel_futures=True)
        if self.simulator_feed is not None:self.simulator_feed.close()
        return super().destroy_node()


def main(args=None):
    from morai_navigation.common import run
    run(MergeCoordinator,args,threads=2)
