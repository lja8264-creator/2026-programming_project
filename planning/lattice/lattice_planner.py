"""Raw scan-time obstacles + current state + global route -> validated local plan."""
import json,math,time
from threading import RLock
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from collections import deque,Counter
from dataclasses import replace
from pathlib import Path
import numpy as np
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point,PoseStamped,PoseArray
from nav_msgs.msg import Path as RosPath,Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from rclpy.duration import Duration
from rclpy.time import Time as RosTime
from tf2_ros import Buffer,TransformException,ExtrapolationException
from visualization_msgs.msg import Marker,MarkerArray
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LidarObstacles,LocalPlan,TrackedObstacles
from .common import parameter,fresh_state,run
from .lattice_core import driving_plan,LatticeConfig,preview_candidates,observed_footprint,collides,vehicle_samples,route_hazard,rebase_maneuver
from .lattice_road import LatticeRoad
from .speed_profile import local_speed_limit
from .planner_core import Planner
from .lane_behavior import LaneBehavior
from .decision_diagnostics import decision_status
from morai_common.occupancy import decode_occupancy


def seconds(stamp):return stamp.sec+stamp.nanosec/1e9


def input_callback(method):
    def locked(self,*args):
        with self.input_lock:return method(self,*args)
    return locked


class LatticePlanner(Node):
    def __init__(self):
        super().__init__('lattice_planner')
        self.input_lock=RLock();self.planning_group=MutuallyExclusiveCallbackGroup()
        self.frame=parameter(self,'frame_id','mgeo_local');self.base=parameter(self,'vehicle_frame','base_link')
        folder=parameter(self,'map_path','') or str(Path(get_package_share_directory('morai_navigation'))/'maps/katri')
        self.map_folder=Path(folder)
        self.rows=json.loads((self.map_folder/'link_set.json').read_text())
        self.behavior_enabled=parameter(self,'lane_behavior_enabled',True)
        self.behavior_gain=parameter(self,'lane_change_min_gain_s',2.)
        self.behavior_cost=parameter(self,'lane_change_cost_s',2.)
        self.return_to_global=parameter(self,'return_to_global_enabled',True)
        self.return_clear_time=parameter(self,'return_to_global_clear_s',0.)
        self.require_tracks=parameter(self,'require_tracked_obstacles',False)
        self.tracked=None;self.tracked_rx=0.
        self.lane_router=None;self.lane_behavior=None;self.behavior_mission=None
        self.behavior_revision=-1;self.behavior_road=None;self.waypoints=None
        self.allow_adjacent=parameter(self,'allow_lane_changes',True)
        self.speed=parameter(self,'max_speed_kmh',30.)
        self.fixed_speed=parameter(self,'fixed_speed',False)
        if not math.isfinite(self.speed) or not 0<self.speed<=40.:raise ValueError('MORAI simulation speed must be <=40km/h')
        self.cfg=LatticeConfig(horizon=25.,front=parameter(self,'front',3.5),rear=parameter(self,'rear',1.2),half_width=parameter(self,'half_width',1.05),wheelbase=parameter(self,'wheelbase',2.7),max_steer_deg=parameter(self,'max_steer_deg',36.25),
                               steering_command_limit=parameter(self,'steering_command_limit',1.),cruise_mps=self.speed/3.6)
        self.cfg.route_curvature_limit  # Validate vehicle geometry at startup.
        self.route=None;self.road=None;self.reference=None;self.route_error='WAIT ROUTE'
        self.state=None;self.state_rx=0.;self.obstacles=None;self.obstacle_rx=0.
        self.obstacle_history=deque(maxlen=4);self.obstacle_key=None
        self.progress=None;self.offset=0.;self.committed=None;self.avoiding=False;self.buffer=Buffer(cache_time=Duration(seconds=3.))
        self.candidate_paths=[]
        self.last_odom=None;self.pose_gaps=[]
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.output=self.create_publisher(LocalPlan,'/planning/local_plan',10)
        self.path_pub=self.create_publisher(RosPath,'/planning/local_path',10)
        self.markers=self.create_publisher(MarkerArray,'/planning/lattice_candidates',latch)
        self.behavior_pub=self.create_publisher(String,'/planning/behavior_status',latch)
        self.behavior_path_pub=self.create_publisher(RosPath,'/planning/behavior_reference',latch)
        self.decision_pub=self.create_publisher(String,'/planning/decision_status',latch)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,latch)
        self.create_subscription(PoseArray,'/mgeo/waypoints',self.on_waypoints,latch)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,10)
        self.create_subscription(Odometry,'/localization/kinematic_state',self.on_odom,1)
        # Control consumes the latest scan, not retransmissions of lost scans.
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LidarObstacles,'/perception/lidar_obstacles',self.on_obstacles,latest)
        self.create_subscription(TrackedObstacles,'/perception/planning_obstacles',self.on_tracked,latest)
        self.create_timer(.1,self.tick,callback_group=self.planning_group)

    @input_callback
    def on_state(self,msg):
        if self.state is not None and self.state.map_id!=msg.map_id:
            self.buffer.clear();self.last_odom=None;self.pose_gaps=[];self.progress=None;self.committed=None;self.avoiding=False;self.obstacle_history.clear();self.obstacle_key=None
        self.state=msg;self.state_rx=time.monotonic()
    @input_callback
    def on_obstacles(self,msg):self.obstacles=msg;self.obstacle_rx=time.monotonic()

    @input_callback
    def on_tracked(self,msg):self.tracked=msg;self.tracked_rx=time.monotonic()

    @input_callback
    def on_waypoints(self,msg):self.waypoints=msg

    @input_callback
    def on_route(self,msg):
        self.route=msg;self.reference=None;self.road=None;self.progress=None;self.offset=0.;self.committed=None
        self.route_error='WAIT ROUTE';self.avoiding=False
        self.candidate_paths=[]
        try:
            if not msg.poses:return
            if msg.header.frame_id!=self.frame or msg.map_id<0:raise ValueError('Route frame/map invalid')
            xy=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses],float)
            if len(xy)<5 or not np.isfinite(xy).all() or np.any(np.linalg.norm(np.diff(xy,axis=0),axis=1)<1e-5):raise ValueError('Invalid route')
            self.road=LatticeRoad(self.rows,msg.link_ids,self.allow_adjacent);self.reference=xy
        except ValueError as error:self.route_error=str(error)

    @input_callback
    def on_odom(self,msg):
        if msg.header.frame_id!=self.frame or msg.child_frame_id!=self.base:return
        t=seconds(msg.header.stamp)
        if self.last_odom is not None:
            if t<self.last_odom:
                self.buffer.clear();self.pose_gaps=[];self.obstacle_history.clear();self.obstacle_key=None
            elif t-self.last_odom>.3:self.pose_gaps.append((self.last_odom,t))
        self.last_odom=t;self.pose_gaps=[(a,b) for a,b in self.pose_gaps if t-b<3]
        from geometry_msgs.msg import TransformStamped
        tf=TransformStamped();tf.header=msg.header;tf.child_frame_id=self.base
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
        if norm<1e-6 or not np.isfinite([p.x,p.y,p.z,q.x,q.y,q.z,q.w]).all():return
        tf.transform.translation.x=p.x;tf.transform.translation.y=p.y;tf.transform.translation.z=p.z
        tf.transform.rotation.x=q.x/norm;tf.transform.rotation.y=q.y/norm;tf.transform.rotation.z=q.z/norm;tf.transform.rotation.w=q.w/norm
        self.buffer.set_transform(tf,'vehicle_odometry')

    def world_obstacles(self,msg):
        t=seconds(msg.header.stamp)
        with self.input_lock:gaps=list(self.pose_gaps)
        if any(a<t<b for a,b in gaps):raise ValueError('Pose gap at scan time')
        tf=self.buffer.lookup_transform(self.frame,self.base,RosTime.from_msg(msg.header.stamp))
        q=tf.transform.rotation;p=tf.transform.translation
        # Transform scan-time support and its measured axis together. A map-axis
        # AABB would fill empty corners of diagonal objects near the vehicle.
        from scipy.spatial.transform import Rotation
        rotation=Rotation.from_quat([q.x,q.y,q.z,q.w]);objects=[]
        for obj in msg.objects:
            if not all(math.isfinite(v) for v in (obj.center.x,obj.center.y,obj.center.z,obj.size.x,obj.size.y,obj.size.z)) or min(obj.size.x,obj.size.y,obj.size.z)<0:raise ValueError('Invalid obstacle geometry')
            if obj.center.z-obj.size.z/2>2.1 or obj.center.z+obj.size.z/2<-.6:continue
            oq=obj.orientation
            norm=np.linalg.norm([oq.x,oq.y,oq.z,oq.w])
            if not math.isfinite(norm) or norm<1e-6:raise ValueError('Invalid obstacle rotation')
            object_rotation=Rotation.from_quat([oq.x,oq.y,oq.z,oq.w])
            if len(obj.support_points)>=2:
                observed=np.array([[v.x,v.y,v.z] for v in obj.support_points],float)
            else:
                observed=np.array([[x,y,z] for x in (-obj.size.x/2,obj.size.x/2) for y in (-obj.size.y/2,obj.size.y/2) for z in (-obj.size.z/2,obj.size.z/2)])
                observed=object_rotation.apply(observed)+[obj.center.x,obj.center.y,obj.center.z]
            if not np.isfinite(observed).all():raise ValueError('Nonfinite obstacle support')
            world=rotation.apply(observed)+[p.x,p.y,p.z]
            axis=rotation.apply(object_rotation.apply([1.,0.,0.]))
            objects.append(observed_footprint(world,axis))
        return objects

    def update_obstacle_snapshot(self,msg,now):
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec)
        with self.input_lock:
            current_key=self.obstacle_key
            map_id=self.state.map_id if self.state is not None else None
        if key!=current_key:
            try:observations=self.world_obstacles(msg)
            except ExtrapolationException:
                with self.input_lock:
                    pending=(self.last_odom is not None and 0<seconds(msg.header.stamp)-self.last_odom<=.1)
                    if not (pending and self.obstacle_history and 0<=now-self.obstacle_history[-1][0]<=.5):raise
            else:
                with self.input_lock:
                    if map_id!=(self.state.map_id if self.state is not None else None):raise ValueError('Map changed')
                    self.obstacle_history.append((seconds(msg.header.stamp),observations));self.obstacle_key=key
        with self.input_lock:return self.obstacle_key

    def observation_snapshot(self,msg,received,now):
        if msg is None or not msg.valid:raise ValueError('Obstacle input invalid/missing')
        if msg.header.frame_id!=self.base:raise ValueError('Obstacle frame mismatch')
        if time.monotonic()-received>.5 or not 0<=now-seconds(msg.header.stamp)<=.5:raise ValueError('Obstacle input stale')
        if len(msg.objects)>100:raise ValueError('Obstacle overload')
        if self.require_tracks:
            with self.input_lock:tracked,rx,state=self.tracked,self.tracked_rx,self.state
            if tracked is None or time.monotonic()-rx>.5:raise ValueError('Canonical obstacle input missing/stale')
            objects,key=decode_occupancy(tracked,now,self.frame,state.map_id)
            z=state.pose.position.z
            objects=[ob for ob in objects if ob['center'][2]-ob['size'][2]/2<=z+2.1 and ob['center'][2]+ob['size'][2]/2>=z+.1]
            return key,objects
        key=self.update_obstacle_snapshot(msg,now)
        if key is None:raise ValueError('Map changed')
        with self.input_lock:
            while self.obstacle_history and now-self.obstacle_history[0][0]>.6:self.obstacle_history.popleft()
            histories=list(self.obstacle_history)
        unique={}
        for _,observations in histories:
            for ob in observations:
                signature=tuple(np.round(np.r_[ob['center'][:2],ob['size'][:2],ob['yaw']]/.25).astype(int))
                previous=unique.get(signature)
                if previous is not None and 'support' in previous and 'support' in ob:
                    angle=ob['yaw'];ob=observed_footprint(np.vstack([previous['support'],ob['support']]),[math.cos(angle),math.sin(angle),0.])
                unique[signature]=ob
        if len(unique)>200:raise ValueError('Obstacle memory overload')
        return key,list(unique.values())

    def choose_behavior(self,route,reference,road,pose,obstacles):
        if not self.behavior_enabled or not (self.map_folder/'node_set.json').exists():return reference,road,None,False
        if self.lane_router is None:
            self.lane_router=Planner(self.map_folder/'link_set.json',allow_lane_changes=self.allow_adjacent)
        with self.input_lock:waypoints=self.waypoints
        anchors=None
        if waypoints is None or waypoints.header.frame_id!=route.header.frame_id or waypoints.header.stamp!=route.header.stamp:raise ValueError('Waiting for matching mission waypoints')
        if not waypoints.poses:raise ValueError('Mission waypoint list is empty')
        if waypoints is not None and waypoints.header.frame_id==route.header.frame_id and waypoints.header.stamp==route.header.stamp:
            anchors=[]
            for p in waypoints.poses:
                q=p.orientation;norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
                if norm<1e-6 or not np.isfinite([p.position.x,p.position.y,q.x,q.y,q.z,q.w]).all():raise ValueError('Invalid behavior waypoint')
                yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
                anchors.append((p.position.x,p.position.y,yaw))
        context=(id(route),tuple(anchors) if anchors else None)
        if self.behavior_mission!=context:
            self.lane_behavior=LaneBehavior(self.lane_router,self.speed,self.cfg.horizon,self.behavior_gain,self.behavior_cost,
                                           return_to_global=self.return_to_global,return_clear_time=self.return_clear_time)
            self.lane_behavior.reset(reference,route.link_ids,anchors);self.behavior_mission=context;self.behavior_revision=-1
        behavior_reference=self.lane_behavior.decision.reference if self.lane_behavior.decision is not None else reference
        requested=route_hazard(behavior_reference,pose,obstacles,self.cfg)
        decision=self.lane_behavior.update(pose,obstacles,time.monotonic(),avoidance_requested=requested)
        with self.input_lock:
            if route is not self.route:raise ValueError('Route changed during lane selection')
        return self.apply_behavior(route,decision)

    def apply_behavior(self,route,decision):
        changed=decision.revision!=self.behavior_revision
        if changed:
            self.behavior_road=LatticeRoad(self.rows,set(route.link_ids)|set(decision.links),self.allow_adjacent)
            self.behavior_revision=decision.revision
            self.behavior_pub.publish(String(data=json.dumps({'mode':decision.mode,'target_lane':decision.lane,
                'origin_lane':decision.origin,'reason':decision.reason,'candidates':decision.candidates,
                'route_change':decision.route_change,
                'return_blocked':self.lane_behavior.return_blocked,'return_reason':self.lane_behavior.return_reason,
                'route_stamp':[route.header.stamp.sec,route.header.stamp.nanosec],
                'eta_basis':'distance and occupied corridor; verified motion used in trajectory collision checks'})))
            path=RosPath();path.header.frame_id=self.frame;path.header.stamp=self.get_clock().now().to_msg()
            yaw=np.arctan2(np.gradient(decision.reference[:,1]),np.gradient(decision.reference[:,0]))
            for xy,angle in zip(decision.reference,yaw):
                p=PoseStamped();p.header=path.header;p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1]);p.pose.orientation.z=math.sin(angle/2);p.pose.orientation.w=math.cos(angle/2);path.poses.append(p)
            self.behavior_path_pub.publish(path)
        return decision.reference,self.behavior_road,decision,changed

    def tick(self):
        with self.input_lock:
            state,state_rx=self.state,self.state_rx
            route,reference,road,route_error=self.route,self.reference,self.road,self.route_error
            msg,obstacle_rx=self.obstacles,self.obstacle_rx
            progress,offset,committed,avoiding=self.progress,self.offset,self.committed,self.avoiding
            old_candidates=list(self.candidate_paths)
        now=self.get_clock().now();output=LocalPlan();output.header.frame_id=self.frame;output.header.stamp=now.to_msg()
        if route is not None:output.route_header=route.header;output.map_id=route.map_id
        if msg is not None:output.obstacle_stamp=msg.header.stamp
        paths=[];pose=None;selected=None;decision=None;inputs_ready=False
        try:
            pose=fresh_state(self,state,state_rx,self.frame)
            if reference is None or road is None:raise ValueError(route_error)
            if state.map_id!=route.map_id:raise ValueError('Map changed')
            key,obstacles=self.observation_snapshot(msg,obstacle_rx,now.nanoseconds/1e9)
            inputs_ready=True
            output.obstacle_stamp=Time(sec=key[0],nanosec=key[1])
            previous_decision=self.lane_behavior.decision if self.lane_behavior is not None else None
            reference,road,decision,changed_reference=self.choose_behavior(route,reference,road,pose,obstacles)
            plan_cfg=replace(self.cfg,target_limit=.75,step=.1) if decision is not None else self.cfg
            if changed_reference:
                completed=previous_decision is not None and previous_decision.changing and not decision.changing
                proposals=[] if completed else ([committed] if committed is not None and committed.get('maneuver_committed') else [])
                if decision.changing:proposals+=old_candidates
                committed=rebase_maneuver(proposals,reference,pose,obstacles,road,plan_cfg)
                progress=None;offset=committed['offset'] if committed is not None else 0.;avoiding=committed is not None
                with self.input_lock:
                    if route is not self.route:return
                    self.progress=None;self.offset=offset;self.committed=committed;self.avoiding=avoiding
            changing=decision is not None and decision.changing
            if changing:plan_cfg=replace(plan_cfg,transition=max(16.,min(25.,abs(pose[3])*3.)),cruise_mps=min(self.speed,15.)/3.6)
            result=driving_plan(reference,pose,obstacles,road,plan_cfg,progress,offset,committed,avoiding,force_change=changing)
            if (result['blocked'] and decision is not None and not changing
                    and any(p.get('obstacle_blocked',False) for p in result['paths'])
                    and any(p['valid'] and not p.get('selectable',True) for p in result['paths'])):
                # Feed proven local infeasibility back into lane selection.
                # A finite traffic-delay estimate is not permission to wait in
                # a blocked lane while a goal-connected neighbor is drivable.
                try:
                    alternate=self.lane_behavior.update(pose,obstacles,time.monotonic(),current_lane_blocked=True)
                except ValueError:
                    alternate=None
                if alternate is not None and alternate.changing:
                    proposals=[committed]+result['paths']
                    reference,road,decision,_=self.apply_behavior(route,alternate)
                    committed=rebase_maneuver(proposals,reference,pose,obstacles,road,plan_cfg)
                    changing=True;progress=None;offset=committed['offset'] if committed is not None else 0.;avoiding=committed is not None
                    plan_cfg=replace(plan_cfg,transition=max(16.,min(25.,abs(pose[3])*3.)),cruise_mps=min(self.speed,15.)/3.6)
                    result=driving_plan(reference,pose,obstacles,road,plan_cfg,None,offset,committed,avoiding,force_change=True)
            if result['blocked'] and changing:
                fallback=self.lane_behavior.reject_before_entry(pose,time.monotonic())
                if fallback is not None:
                    reference,road,decision,_=self.apply_behavior(route,fallback)
                    changing=False;progress=None;offset=0.;committed=None;avoiding=False
                    result=driving_plan(reference,pose,obstacles,road,plan_cfg,None,0.,None,False)

            with self.input_lock:
                if route is not self.route or self.state.map_id!=route.map_id:return
                self.avoiding=result['avoidance_active'];self.progress=result['station']
                self.candidate_paths=result['paths']
            paths=result['paths']
            if result['finished']:output.status='FINISHED';output.valid=True;output.terminal=True
            elif result['blocked']:
                reasons=Counter(p['reason'] for p in paths)
                detail=', '.join(f'{reason} ({count})' for reason,count in reasons.items()) or result.get('block_reason','no feasible candidate')
                output.status='BLOCKED: '+detail
                if any(p['valid'] and not p.get('selectable',True) for p in paths):output.status='BLOCKED: selected goal-connected lane unavailable'
                if 'ego footprint outside mapped lane' in reasons:
                    output.status+=f"; heading error {result['heading_error_deg']:.1f}deg, lateral {result['lateral_m']:.2f}m"
                output.valid=True
            else:
                chosen=result['selected']
                with self.input_lock:
                    live_state,live_rx=self.state,self.state_rx
                    live_objects,live_obstacle_rx=self.obstacles,self.obstacle_rx
                inputs_ready=False
                live_pose=fresh_state(self,live_state,live_rx,self.frame)
                checked_at=self.get_clock().now()
                live_key,live_obstacles=self.observation_snapshot(live_objects,live_obstacle_rx,checked_at.nanoseconds/1e9)
                inputs_ready=True
                check_cfg=replace(plan_cfg,step=.1) if chosen.get('slow_recovery') else plan_cfg
                from morai_common.collision import trajectory_collides
                path_collision=trajectory_collides(chosen['xy'],chosen['yaw'],live_obstacles,check_cfg,live_pose[3])
                for candidate in paths:
                    if trajectory_collides(candidate['xy'],candidate['yaw'],live_obstacles,check_cfg,live_pose[3]):
                        candidate.update(obstacle_blocked=True,valid=False,reason='collision')
                ego_collision=collides(np.array([live_pose[:2]]),np.array([live_pose[2]]),live_obstacles,check_cfg)
                ego_offroad=not road.contains(vehicle_samples(np.array([live_pose[:2]]),np.array([live_pose[2]]),check_cfg,0.),np.array([live_pose[2]]))
                entry_gap=float(np.min(np.linalg.norm(chosen['xy']-live_pose[:2],axis=1)))
                changed=path_collision or ego_collision or ego_offroad or entry_gap>.5
                if changed:
                    reasons=[]
                    if path_collision:reasons.append('trajectory collision')
                    if ego_collision:reasons.append('ego collision')
                    if ego_offroad:reasons.append('ego offroad')
                    if entry_gap>.5:reasons.append(f'entry gap {entry_gap:.2f}m')
                    output.status='BLOCKED: path changed during calculation: '+', '.join(reasons);output.valid=True
                else:
                    with self.input_lock:
                        if route is not self.route or self.state.map_id!=route.map_id:return
                        self.offset=chosen['offset'];self.committed=chosen
                    selected=chosen;pose=live_pose
                    output.header.stamp=checked_at.to_msg();output.obstacle_stamp=Time(sec=live_key[0],nanosec=live_key[1])
                    output.valid=True;output.blocked=False;output.terminal=bool(result['terminal'])
                if selected is not None:
                    recovering_alignment=chosen.get('alignment_recovery',False)
                    continuing=chosen.get('continued_validated',False)
                    cruise=min(self.speed,5.) if chosen.get('slow_recovery') or recovering_alignment else self.speed
                    route_change=decision is not None and decision.route_change
                    if self.avoiding or changing or route_change:cruise=min(cruise,15.)
                    if continuing or chosen.get('retained') or chosen.get('committed_hold'):
                        length=float(np.linalg.norm(np.diff(chosen['xy'],axis=0),axis=1).sum())
                        cruise=min(cruise,15.,math.sqrt(4.*length)*3.6)
                    # 30km/h is the straight-road cruise target. The physical
                    # curvature/braking envelope applies to every scene, even
                    # when the user's fixed cruise profile is selected.
                    output.target_speed_mps=local_speed_limit(chosen['xy'],cruise,bool(result['terminal']))/3.6
                    output.status='SLOW_AVOID' if chosen.get('slow_recovery') else ('RECENTER' if result.get('recovering') else 'AVOID') if self.avoiding else 'FOLLOW'
                    if changing and not chosen.get('slow_recovery'):output.status='CHANGE_LANE'
                    if decision is not None and decision.mode=='RETURNING' and not chosen.get('slow_recovery'):output.status='RETURN_GLOBAL'
                    if route_change and not self.avoiding:output.status='FOLLOW_GLOBAL_CHANGE'
                    if recovering_alignment:output.status='RECENTER_GLOBAL'
                    if continuing:output.status='CONTINUE_LOCAL'
                    for xy,yaw in zip(chosen['xy'],chosen['yaw']):
                        p=PoseStamped();p.header=output.header;p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1]);p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2);output.poses.append(p)
        except (ValueError,TransformException) as error:
            if not inputs_ready and self.lane_behavior is not None:self.lane_behavior.observation_unavailable()
            output.status='STOP: '+str(error)
        # A diagnostic preview must never populate the executable LocalPlan.
        if not paths and reference is None and pose is not None:
            paths=preview_candidates(pose,self.cfg)
        with self.input_lock:
            if route is not self.route:return
        self.output.publish(output)
        diagnostics=decision_status(output.status,output.valid,output.blocked,paths,decision.mode if decision is not None else None)
        diagnostics.update(map_id=output.map_id,route_stamp=[output.route_header.stamp.sec,output.route_header.stamp.nanosec],
                           obstacle_source='tracked_occupancy' if self.require_tracks else 'raw_scan',
                           target_speed_kmh=output.target_speed_mps*3.6,
                           obstacle_age_s=self.get_clock().now().nanoseconds/1e9-seconds(output.obstacle_stamp) if seconds(output.obstacle_stamp)>0 else None)
        self.decision_pub.publish(String(data=json.dumps(diagnostics)))
        path=RosPath();path.header=output.header;path.poses=output.poses if self.avoiding else [];self.path_pub.publish(path)
        array=MarkerArray();clear=Marker();clear.header=output.header;clear.action=Marker.DELETEALL;array.markers.append(clear)
        for i,candidate in enumerate(paths):
            m=Marker();m.header=output.header;m.ns='lattice_preview' if candidate.get('preview') else 'lattice';m.id=i;m.type=Marker.LINE_STRIP;m.action=Marker.ADD;m.pose.orientation.w=1.;m.scale.x=.13
            if candidate.get('preview') and candidate.get('obstacle_blocked'):m.color.r=.9;m.color.g=.1;m.color.b=.1
            elif candidate.get('preview'):m.color.r=.6;m.color.g=.6;m.color.b=.6
            elif candidate is selected:m.color.r=.1;m.color.g=.4;m.color.b=1.;m.scale.x=.24
            elif candidate['valid']:m.color.r=.6;m.color.g=.6;m.color.b=.6
            elif candidate.get('obstacle_blocked'):m.color.r=.9;m.color.g=.1;m.color.b=.1
            else:m.color.r=1.;m.color.g=.6;m.color.b=.1
            m.color.a=.9
            height=(self.state.pose.position.z if self.state is not None else 0.)+.3
            m.points=[Point(x=float(x),y=float(y),z=float(height)) for x,y in candidate['xy']];array.markers.append(m)
            if not candidate.get('preview') or candidate.get('obstacle_blocked'):
                reason=Marker();reason.header=output.header;reason.ns='lattice_reason';reason.id=i
                reason.type=Marker.TEXT_VIEW_FACING;reason.action=Marker.ADD;reason.pose.orientation.w=1.
                x,y=candidate['xy'][int((len(candidate['xy'])-1)*.7)]
                reason.pose.position=Point(x=float(x),y=float(y),z=float(height+.5))
                reason.scale.z=.3;reason.color=m.color
                why='SELECTED' if candidate is selected else 'AVAILABLE' if candidate['valid'] else candidate['reason'].upper()
                if candidate.get('obstacle_blocked') and why not in ('COLLISION','OBSTACLE OVERLAPS EGO FOOTPRINT'):why='OBSTACLE + '+why
                reason.text=f'{i}: {why}';array.markers.append(reason)
        if pose is not None:
            label=Marker();label.header=output.header;label.ns='lattice_status';label.id=0;label.type=Marker.TEXT_VIEW_FACING;label.action=Marker.ADD;label.pose.orientation.w=1.
            label.pose.position=Point(x=float(pose[0]),y=float(pose[1]),z=float(self.state.pose.position.z+1.5))
            label.scale.z=.5;label.color.r=label.color.g=label.color.b=label.color.a=1.
            label.text='PREVIEW ONLY: set a goal' if self.reference is None else output.status.replace('; ','\n')
            if decision is not None:label.text+='\n'+decision.mode
            array.markers.append(label)
        self.markers.publish(array)


def main(args=None):run(LatticePlanner,args,threads=2)
