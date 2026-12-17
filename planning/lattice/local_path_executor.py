"""Fast, independently validated execution of a bounded world-frame local path.

Slow planner data errors do not invalidate a still-safe trajectory. This node
never reuses stale sensor data: each outgoing plan gets full geometry, road and
motion collision checks on fresh state/occupancy. No vehicle command publisher.
"""
from morai_common.obstacle_age import age_limit, age_stop_enabled, receive_expired, retain_observation

import json,math,time,hashlib
from copy import copy
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from dataclasses import replace
from morai_common.collision import trajectory_collides
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from std_msgs.msg import String
from nav_msgs.msg import Path as RosPath
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan,TrackedObstacles
from morai_common.occupancy import stamp_seconds,decode_occupancy
from morai_common.safety import VehicleEnvelope
from .common import parameter,fresh_state,run
from .lattice_inspection import InspectionConfig
from .lattice_road import LatticeRoad
from .local_route_core import LocalRouteSelector
from .speed_profile import route_speed_limit,finite_prefix_speed_limit,terminal_speed_limit
from .plan_contract import global_reference, braking_prefix, path_status,smooth_return
from .smooth_return import return_speed_limit
from .latest_inputs import LatestInputs
from .moving_guard_profile import moving_guard_limit
from .nominal_speed_governor import nominal_speed_ceiling
from .offroad_comfort_filter import OffroadComfortFilter
from .checked_collision_prefix import checked_collision_prefix,checked_forward_remainder
from .curve_speed_preview import CurveSpeedSettings,curve_speed_preview,selected_tight_curve_preview
from .tight_bend_widening import _protected_points


def transient_search_failure(status):
    reason=status.removeprefix('BLOCKED: ')
    # Source adapters wrap the same timing failure; do not revoke geometry
    # because its spelling changed on the way through an occupancy adapter.
    prefixes=('Canonical obstacle input invalid: ', 'Raw obstacle input invalid: ')
    while True:
        prefix=next((p for p in prefixes if reason.startswith(p)),None)
        if prefix is None:break
        reason=reason[len(prefix):]
    return reason in ('OBSTACLE_INPUT_UNAVAILABLE','INPUT_AGED_DURING_EXECUTION_CHECK',
                      'INPUT_AGED_DURING_EXECUTION_RECHECK',
                      'Vehicle state stale','Canonical obstacle input stale','Raw obstacle input stale',
                      'Tracked obstacle input missing/stale','Vehicle state missing or invalid',
                      'LIDAR STALE','STALE_LIDAR','STALE_AFTER_PROCESSING','DESKEW_POSE_GAP')



def candidate_search_failure(status):
    """Recognize a failed search, never an explicit revocation of a mission.

    A finite lattice search can fail while its previously committed world
    curve remains usable. Its occupancy evidence must reach the independent
    executor before that curve can be considered again.
    """
    reason=status.removeprefix('BLOCKED: ')
    if reason=='ALL_CANDIDATES_OBSTRUCTED':return True
    if reason in ('POST_PREVIEW_RECHECK: ENTRY_MISMATCH','LATEST_INPUT_RECHECK: ENTRY_MISMATCH'):return True
    prefix='NO_EXECUTABLE_PATH: '
    known={'NO_PATH','DISCONNECTED_PATH','STEERING_LIMIT','ENTRY_MISMATCH',
           'CURRENT_BODY_OCCUPIED','FULL_BODY_COLLISION','MAPPED_ROAD_UNAVAILABLE',
           'OUTSIDE_MAPPED_ROAD','CURRENT_BODY_OUTSIDE_ROAD','AVOIDANCE_ROAD_TRACKING_MARGIN'}
    return reason.startswith(prefix) and set(reason[len(prefix):].split(','))<=known


from morai_common.road_speed import RoadSpeedClient


class LocalPathExecutor(Node):
    def __init__(self):
        super().__init__('local_path_executor')
        self.frame=parameter(self,'frame_id','mgeo_local')
        self.obstacle_age_stop_enabled=parameter(self,'obstacle_age_stop_enabled',True)
        self.period=parameter(self,'update_period_s',.05)
        self.candidate_timeout=parameter(self,'candidate_timeout_s',.8)
        self.retain_validated_geometry=parameter(self,'retain_validated_geometry',False)
        # Re-window a plain FOLLOW_GLOBAL candidate from the current station so a
        # slow planner cycle (2-3 s under CPU load) cannot shrink the path and
        # force an end-of-path slowdown. Same validation as any candidate.
        self.global_follow_extension=parameter(self,'global_follow_extension',False)
        self.return_tail_extension=parameter(self,'return_tail_extension',False)
        # Lead-vehicle following: extend a planner braking prefix along its lane
        # so every executor tick re-cuts it at the lead's CURRENT position and
        # re-derives the follow speed, instead of the slow planner snapshot.
        self.live_lead_follow=parameter(self,'live_lead_follow_enabled',False)
        self.live_lead_follow_extension_m=float(parameter(self,'live_lead_follow_extension_m',30.))
        # Tight bends that are NOT intersection turns (no turn signal on the link):
        # cap speed with a lower lateral acceleration. Intersection turns keep
        # the existing curve policy. 0 disables.
        self.bend_lateral_accel=parameter(self,'unprotected_bend_lateral_acceleration_mps2',0.)
        self.bend_curvature=parameter(self,'unprotected_bend_curvature_threshold',.05)
        # Half-window of the heading difference: 5 m rejects link-join kinks
        # while a sustained ramp/bend keeps its curvature.
        self.bend_half_window=float(parameter(self,'unprotected_bend_half_window_m',1.5))
        self.bend_mask=None;self.bend_curv=None;self.bend_arc=None;self.bend_index=None
        self.collision_prefix_enabled=parameter(self,'collision_prefix_enabled',False)
        self.obstacle_follow_gap_m=parameter(self,'obstacle_follow_gap_m',0.)
        self.moving_guard_profile_enabled=parameter(self,'moving_guard_profile_enabled',False)
        self.guard_profiles={};self.guard_profile_caps={};self.moving_guard_profile_reason='DISABLED'
        self.last_moving_output=None;self.moving_guard_identity=None
        self.nominal_guard_enabled=parameter(self,'nominal_guard_enabled',False)
        self.nominal_guard_reserve=parameter(self,'nominal_guard_sensor_age_reserve_s',.5)
        if not math.isfinite(self.nominal_guard_reserve) or not 0<=self.nominal_guard_reserve<=.5:
            raise ValueError('Invalid nominal guard age reserve')
        self.guard_feedback=None;self.guard_feedback_rx=0.;self.nominal_guard_reason='NOT_EVALUATED'
        self.nominal_guard_feedback_audit=None
        self.nominal_cap_carry_enabled=parameter(self,'nominal_cap_carry_enabled',False)
        self.last_nominal_ceiling=None
        if not .02<=self.period<=.2 or not self.period<self.candidate_timeout<=1.:raise ValueError('Invalid execution timing')
        self.cfg=InspectionConfig(**{k:parameter(self,k,v) for k,v in dict(avoidance_continuity_enabled=False,avoidance_road_margin_m=0.,current_body_road_tolerance_m=0.,smooth_global_return_enabled=False,return_lateral_acceleration_mps2=1.5,return_curvature_ratio=.98,front=3.5,rear=1.2,half_width=1.05,
            wheelbase=2.7,max_steer_deg=36.25,steering_command_limit=1.,margin=.25,step=.25,max_curvature=.13,continuous_polygon_sweep=True,global_entry_distance_m=.5,global_entry_heading_rad=.25).items()})
        self.speed=parameter(self,'max_speed_kmh',30.);self.cfg.cruise_mps=self.speed/3.6;self.cfg.validate()
        self.road_speed=RoadSpeedClient(self,self.speed)
        self.cfg.fixed_cruise_speed=parameter(self,'fixed_cruise_speed',False)
        self.curve_preview_enabled=parameter(self,'curve_speed_preview_enabled',False)
        self.curve_reference_only=parameter(self,'curve_reference_only',True)
        self.smooth_terminal_stop=parameter(self,'smooth_terminal_stop_enabled',False)
        self.terminal_response_s=parameter(self,'terminal_response_s',.5)
        if not math.isfinite(self.terminal_response_s) or self.terminal_response_s<=0:raise ValueError('Invalid terminal response')
        self.curve_settings=CurveSpeedSettings(**{k:parameter(self,'curve_'+k,v)
            for k,v in CurveSpeedSettings().__dict__.items()})
        self.curve_settings.validate()
        emergency_deceleration=parameter(self,'safety_deceleration_mps2',2.)
        planning_deceleration=parameter(self,'planning_deceleration_mps2',emergency_deceleration)
        if not math.isfinite(planning_deceleration) or not 0<planning_deceleration<=emergency_deceleration:
            raise ValueError('Invalid planning deceleration')
        self.nominal_reaction=parameter(self,'safety_reaction_s',.35)
        self.nominal_clearance=parameter(self,'safety_clearance_m',1.5)
        if not all(math.isfinite(v) and v>0 for v in (self.nominal_reaction,self.nominal_clearance)):
            raise ValueError('Invalid nominal braking policy')
        self.prefix_braking=(self.nominal_reaction+.5,planning_deceleration)
        self.nominal_envelope=VehicleEnvelope(**{k:getattr(self.cfg,k) for k in
            ('front','rear','half_width','wheelbase','max_steer_deg','steering_command_limit','margin','continuous_polygon_sweep')})
        folder=parameter(self,'map_path','');self.rows=json.loads((Path(folder)/'link_set.json').read_text())
        self.offroad_comfort_enabled=parameter(self,'offroad_comfort_filter_enabled',False)
        self.offroad_comfort_margin=parameter(self,'offroad_comfort_map_margin_m',self.cfg.margin)
        if not math.isfinite(self.offroad_comfort_margin) or self.offroad_comfort_margin<self.cfg.margin:
            raise ValueError('Off-road map margin cannot reduce the vehicle policy margin')
        try:structure_rows=json.loads((Path(folder)/'object_set.json').read_text())
        except (OSError,ValueError):structure_rows=[]
        self.offroad_comfort_filter=OffroadComfortFilter(self.rows,structure_rows,self.offroad_comfort_margin)
        self.offroad_comfort_audit=None
        self.adjacent=parameter(self,'allow_lane_changes',True)
        self.road_geometry_cache_enabled=parameter(self,'road_geometry_cache_enabled',False)
        self.route=None;self.validator=None;self.candidate=None;self.geometry=None;self.candidate_rx=0.;self.hard_stop='WAIT_PLANNING_CANDIDATE'
        self.validated_candidate=None
        self.last_validated=None
        self.rejected_obstacle_stamp=None
        self.state=None;self.state_rx=0.;self.objects=None;self.objects_rx=0.;self.planning_objects=None;self.planning_objects_rx=0.;self.search_status='WAIT'
        self.input_mailbox=LatestInputs();self.sensor_group=ReentrantCallbackGroup()
        self.output=self.create_publisher(LocalPlan,'/planning/local_plan',1)
        self.path_pub=self.create_publisher(RosPath,'/planning/local_path',1)
        self.status_pub=self.create_publisher(String,'/planning/execution_status',1)
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,latch)
        self.create_subscription(LocalPlan,'/planning/local_plan_candidate',self.on_candidate,latest)
        self.create_subscription(String,'/planning/selection_status',self.on_speed_profile,1)
        self.create_subscription(String,'/safety/status',self.on_guard_feedback,1)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.queue_state,1,callback_group=self.sensor_group)
        self.create_subscription(TrackedObstacles,'/safety/current_obstacles',self.queue_objects,latest,callback_group=self.sensor_group)
        self.create_subscription(TrackedObstacles,'/perception/planning_obstacles',self.queue_planning_objects,latest,callback_group=self.sensor_group)
        self.create_timer(self.period,self.tick)

    def on_state(self,msg):
        if self.state is not None and msg.map_id!=self.state.map_id:self.clear_candidate('VEHICLE_MAP_CHANGED')
        self.state=msg;self.state_rx=time.monotonic()
        base_sel=getattr(self.validator,'base',self.validator)
        if (base_sel is not None and getattr(base_sel,'junction_merges',())
                and abs(float(msg.twist.linear.x))<=.45 and len(base_sel.reference)>=3):
            px,py=float(msg.pose.position.x),float(msg.pose.position.y)
            ri=int(np.argmin(np.linalg.norm(base_sel.reference-np.array([px,py]),axis=1)))
            st_s=float(base_sel.arc[ri])
            for jm in base_sel.junction_merges:
                m_st=jm['merge_station'];y_st=jm.get('yield_station',max(0.,m_st-10.))
                if y_st-8.5<=st_s<=min(m_st-1.0,y_st+3.0):
                    base_sel._junction_stop_state[(jm['node'],round(m_st,1))]={'done':True}
    def on_objects(self,msg):
        retained=retain_observation(self,self.objects,msg)
        if retained is not msg:return
        self.objects=msg;self.objects_rx=time.monotonic()

    def on_guard_feedback(self,msg):
        try:
            value=json.loads(msg.data)
            if not isinstance(value,dict):raise ValueError('Invalid guard feedback')
            self.guard_feedback=value;self.guard_feedback_rx=time.monotonic()
        except (ValueError,TypeError):self.guard_feedback=None

    def nominal_speed_limit(self,pose,objects,requested,now,*,path=None):
        self.nominal_guard_reason='DISABLED'
        if not self.nominal_guard_enabled:return None
        feedback=self.guard_feedback
        if abs(pose[3])<=.5:
            self.nominal_guard_reason='LOW_SPEED_UNOBSERVED_CURVATURE';return None
        finite=lambda x:isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
        values=[feedback.get(k) for k in ('stamp_s','state_stamp_s','measured_curvature')] if feedback else []
        self.nominal_guard_feedback_audit=dict(
            receive_age_s=time.monotonic()-self.guard_feedback_rx if feedback else None,
            stamp_age_s=now-feedback['stamp_s'] if feedback and finite(feedback.get('stamp_s')) else None,
            state_age_s=now-feedback['state_stamp_s'] if feedback and finite(feedback.get('state_stamp_s')) else None,
            input_valid=bool(feedback and feedback.get('input_valid') is True),
            map_matches=bool(feedback and type(feedback.get('map_id')) is int and feedback['map_id']==self.state.map_id))
        if (not feedback or feedback.get('input_valid') is not True
                or type(feedback.get('map_id')) is not int or feedback['map_id']!=self.state.map_id
                or not 0<=time.monotonic()-self.guard_feedback_rx<=.3
                or len(values)!=3 or not all(finite(v) for v in values)
                or not 0<=now-values[0]<=.3 or not 0<=now-values[1]<=.3):
            self.nominal_guard_reason='GUARD_FEEDBACK_UNAVAILABLE';return None
        age=now-stamp_seconds(self.objects.header.stamp)
        if not 0<=age<=.5:
            self.nominal_guard_reason='OCCUPANCY_AGED';return None
        comfort_objects=objects
        if self.offroad_comfort_enabled and path is not None:
            filter_started=time.perf_counter()
            # Preserve source flags which the shared geometry decoder does
            # not expose. Copies are only for optional comfort classification;
            # original geometry and control occupancy remain unchanged.
            tagged=[dict(obj,coasting=bool(item.coasting),
                unverified_motion=bool(not item.motion_verified and math.hypot(item.velocity.x,item.velocity.y)>0.),
                association_uncertainty_m=float(item.uncertainty_m))
                for obj,item in zip(objects,self.objects.objects)]
            possible=getattr(self.offroad_comfort_filter,'possible_static_match',None)
            if callable(possible) and not possible(tagged):
                # A full match requires containing the whole unexpanded
                # polygon in a mapped structure capsule. If this necessary
                # condition fails for every object, retain them all cheaply.
                comfort_objects=tagged
                self.offroad_comfort_audit=dict(model='OFFROAD_COMFORT_ONLY',
                    available=self.offroad_comfort_filter.available,input_count=len(tagged),excluded_count=0,
                    map_margin_m=self.offroad_comfort_margin,fast_no_match=True,
                    reason='NO_POSSIBLE_STATIC_MAP_MATCH' if self.offroad_comfort_filter.available else 'ROAD_MAP_UNAVAILABLE',
                    hard_obstacles_unchanged=True,objects=[dict(id=obj['id'],source_id=obj['source_id'],
                        excluded=False,reason='NO_POSSIBLE_STATIC_MAP_MATCH') for obj in tagged])
            else:
                comfort_objects,self.offroad_comfort_audit=self.offroad_comfort_filter.filter(
                    tagged,path['xy'],path['yaw'],pose,self.nominal_envelope)
            self.offroad_comfort_audit.update(processing_ms=(time.perf_counter()-filter_started)*1000.,
                state_stamp_s=stamp_seconds(self.state.header.stamp),
                obstacle_stamp_s=stamp_seconds(self.objects.header.stamp),map_id=self.state.map_id,
                frame_id=self.frame,hard_guardian='UNCHANGED_ALL_OBJECTS',
                hard_guard_preview='UNCHANGED_ALL_OBJECTS')
        result=nominal_speed_ceiling(pose,comfort_objects,self.nominal_envelope,requested,values[2],
            max(age,self.nominal_guard_reserve),reaction=self.nominal_reaction,
            planning_deceleration=self.prefix_braking[1],clearance=self.nominal_clearance)
        self.nominal_guard_reason='FRESH_NOMINAL_SPEED_CEILING'
        return result

    def on_speed_profile(self,msg):
        if not self.moving_guard_profile_enabled:return
        try:
            profile=json.loads(msg.data).get('guard_speed_profile')
            if not isinstance(profile,dict):return
            key=profile.get('candidate_stamp_ns')
            if type(key) is not int or key<=0:return
            self.guard_profiles[key]=profile
            while len(self.guard_profiles)>8:self.guard_profiles.pop(next(iter(self.guard_profiles)))
        except (ValueError,TypeError,AttributeError):return

    def moving_speed_limit(self,source,geometry,pose,now):
        self.moving_guard_profile_reason='DISABLED'
        self.moving_guard_identity=None
        if not self.moving_guard_profile_enabled:return None
        key=source.header.stamp.sec*10**9+source.header.stamp.nanosec
        digest=hashlib.sha256(np.asarray(geometry[0],dtype='<f8').tobytes()).hexdigest()
        identity=(key,digest)
        self.moving_guard_identity=identity
        held=self.guard_profile_caps.get(identity)
        fallback=None if held is None else dict(held_cap_mps=held,speed_limit_mps=held,retained_minimum=True)
        previous=self.last_moving_output
        if fallback is None and previous is not None and previous[0]!=identity:
            fallback=dict(speed_limit_mps=previous[1],pending_profile=True)
        profile=self.guard_profiles.get(key)
        if profile is None:
            self.moving_guard_profile_reason='MISSING_PROFILE';return fallback
        if not 0<=now-key/1e9<=self.candidate_timeout:
            self.moving_guard_profile_reason='EXPIRED_PROFILE_RETAIN_MINIMUM' if held is not None else 'EXPIRED_PROFILE'
            return fallback
        route_key=source.route_header.stamp.sec*10**9+source.route_header.stamp.nanosec
        if (profile.get('route_stamp_ns')!=route_key or type(profile.get('map_id')) is not int or profile.get('map_id')!=source.map_id
                or profile.get('frame_id')!=source.header.frame_id
                or profile.get('route_frame_id')!=source.route_header.frame_id
                or profile.get('geometry_digest')!=digest):
            self.moving_guard_profile_reason='IDENTITY_MISMATCH';return fallback
        if profile.get('unavailable') is True:
            self.moving_guard_profile_reason='PROFILE_UNAVAILABLE_RETAIN_CEILING';return fallback
        if profile.get('no_constraints') is True:
            self.moving_guard_profile_reason='MATCHED_PROFILE_NO_CONSTRAINTS'
            return None if held is None else dict(speed_limit_mps=held,retained_minimum=True)
        try:
            base=np.asarray(profile.get('xy'),float);final=np.asarray(geometry[0],float)
            if base.ndim!=2 or base.shape[1]!=2 or not 3<=len(base)<=1000:raise ValueError('Invalid profile geometry')
            matches=np.flatnonzero(np.all(base==final[0],axis=1))
            if not any(np.array_equal(base[i:i+len(final)],final) for i in matches):
                raise ValueError('Profile is not the source curve')
        except (ValueError,TypeError,IndexError):
            self.moving_guard_profile_reason='PROFILE_GEOMETRY_MISMATCH';return fallback
        result=moving_guard_limit(profile,pose)
        if result is None:
            self.moving_guard_profile_reason='NO_REMAINING_UNAMBIGUOUS_CONSTRAINT';return fallback
        cap=result['speed_limit_mps'] if held is None else min(held,result['speed_limit_mps'])
        self.guard_profile_caps[identity]=cap
        # Keep the current accepted and previous fallback generations, even
        # when newer proposals arrive faster than they can be entered.
        protected={identity}
        if self.last_validated is not None:
            old,old_geometry,_=self.last_validated
            protected.add((old.header.stamp.sec*10**9+old.header.stamp.nanosec,
                hashlib.sha256(np.asarray(old_geometry[0],dtype='<f8').tobytes()).hexdigest()))
        for old in list(self.guard_profile_caps):
            if len(self.guard_profile_caps)<=10:break
            if old not in protected:self.guard_profile_caps.pop(old)
        self.moving_guard_profile_reason='MOVING_ENVELOPE'
        return dict(result,speed_limit_mps=cap,retained_minimum=held is not None and held<result['speed_limit_mps'])

    def queue_state(self,msg):self.input_mailbox.put('state',msg)
    def queue_objects(self,msg):self.input_mailbox.put('objects',msg)
    def queue_planning_objects(self,msg):self.input_mailbox.put('planning_objects',msg)

    def drain_sensor_inputs(self):
        entries=self.input_mailbox.take()
        for _,key,message,received in entries:
            if key=='state':self.on_state(message);self.state_rx=received
            elif key=='objects':
                self.on_objects(message)
                if self.objects is message:self.objects_rx=received
            elif key=='planning_objects':
                retained=retain_observation(self,self.planning_objects,message)
                if retained is message:
                    self.planning_objects=message;self.planning_objects_rx=received
        return bool(entries)

    def refresh_aged_inputs(self,state_stamp,obstacle_stamp,state_aged,obstacles_aged):
        """Only newer, genuinely fresh observations may earn one full retry."""
        if not self.drain_sensor_inputs():return False
        if self.hard_stop:raise ValueError(self.hard_stop)
        now=self.get_clock().now().nanoseconds/1e9
        fresh_state(self,self.state,self.state_rx,self.frame)
        if self.route is None or self.state.map_id!=self.route.map_id:raise ValueError('VEHICLE_MAP_CHANGED')
        if self.objects is None or receive_expired(self,self.objects_rx):raise ValueError('EXECUTION_OBSTACLES_STALE')
        decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self))
        return (not state_aged or stamp_seconds(self.state.header.stamp)>state_stamp) and (
            not obstacles_aged or stamp_seconds(self.objects.header.stamp)>obstacle_stamp)

    def refresh_initial_stale_inputs(self,reason):
        """Use a queued newer batch after an initial freshness-only failure.

        This is the same bounded retry as the post-validation age crossing.
        Checking old geometry at its own original stamp only distinguishes a
        freshness error from malformed data; it never authorizes old inputs.
        """
        if reason not in ('Vehicle state stale','EXECUTION_OBSTACLES_STALE','Canonical obstacle input stale'):
            return None
        state,objects,route=self.state,self.objects,self.route
        if state is None or objects is None or route is None or self.hard_stop:return None
        now=self.get_clock().now().nanoseconds/1e9;received=time.monotonic()
        state_stamp=stamp_seconds(state.header.stamp);obstacle_stamp=stamp_seconds(objects.header.stamp)
        if (state.status!=CmdAndPoseVel.VALID or state.header.frame_id!=self.frame or state.map_id!=route.map_id
                or not 0<state_stamp<=now or not 0<obstacle_stamp<=now):return None
        p,q=state.pose.position,state.pose.orientation
        if (not all(math.isfinite(v) for v in (p.x,p.y,p.z,q.x,q.y,q.z,q.w,state.twist.linear.x))
                or math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)<1e-6):return None
        try:decode_occupancy(objects,obstacle_stamp,self.frame,route.map_id,.5)
        except ValueError:return None
        state_aged=now-state_stamp>.3 or received-self.state_rx>.3
        obstacles_aged=now-obstacle_stamp>.5 or received-self.objects_rx>.5
        if not (state_aged or obstacles_aged):return None
        if not self.refresh_aged_inputs(state_stamp,obstacle_stamp,state_aged,obstacles_aged):return None
        if self.route is not route:raise ValueError('PLANNING_ROUTE_CHANGED')
        return dict(initial_failure_reason=reason,previous_state_stamp_s=state_stamp,
            previous_obstacle_stamp_s=obstacle_stamp,previous_state_age_s=now-state_stamp,
            previous_sensor_age_s=now-obstacle_stamp)

    def clear_candidate(self,reason):
        self.candidate=None;self.geometry=None;self.validated_candidate=None;self.hard_stop=reason
        self.last_validated=None

    def on_route(self,msg):
        self.guard_profiles.clear()
        self.guard_profile_caps.clear()
        self.last_moving_output=None
        self.last_nominal_ceiling=None
        self.route=msg;self.candidate=None;self.geometry=None;self.validator=None;self.hard_stop='WAIT_PLANNING_CANDIDATE'
        self._last_good=None
        self.validated_candidate=None
        self.last_validated=None
        self.rejected_obstacle_stamp=None
        try:
            if msg.header.frame_id!=self.frame or not 3<=len(msg.poses)<=50000:raise ValueError('INVALID_GLOBAL_ROUTE')
            if any(p.header.frame_id and p.header.frame_id!=self.frame for p in msg.poses):raise ValueError('GLOBAL_ROUTE_FRAME_MISMATCH')
            reference=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses])
            lengths=np.linalg.norm(np.diff(reference,axis=0),axis=1)
            if not np.isfinite(reference).all() or np.any(lengths<1e-5) or lengths.max()>3.:raise ValueError('INVALID_GLOBAL_ROUTE')
            self.validator=LocalRouteSelector(reference,LatticeRoad(self.rows,msg.link_ids,self.adjacent,
                cache_static_geometry=self.road_geometry_cache_enabled),self.cfg,prefix_braking=self.prefix_braking,
                obstacle_follow_gap_m=self.obstacle_follow_gap_m)
            self.validator.configure_junction_merges(self.rows,list(msg.link_ids))
            self.bend_mask=None;self.bend_index=None
            if self.bend_lateral_accel>0:
                try:
                    links={r['idx']:r for r in self.rows if 'idx' in r}
                    arc=np.r_[0.,np.cumsum(lengths)]
                    half=self.bend_half_window
                    before=np.maximum(0.,arc-half);after=np.minimum(arc[-1],arc+half)
                    tangent=np.column_stack([np.interp(after,arc,reference[:,j])-np.interp(before,arc,reference[:,j]) for j in (0,1)])
                    heading=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
                    self.bend_curv=np.abs(np.gradient(heading,arc));self.bend_arc=arc;self.bend_ref=reference
                    self.bend_mask=~_protected_points(reference,list(msg.link_ids),links)
                except (KeyError,ValueError) as error:
                    self.bend_mask=None;self.get_logger().warning('unprotected bend cap disabled: '+str(error))
        except (ValueError,KeyError) as error:self.hard_stop=str(error)

    def _merge_tracked_velocities(self,objects,velocity_sources):
        if not velocity_sources:
            return list(objects or ())
        movers=[tr for tr in velocity_sources
                if float(np.hypot(*np.asarray(tr.get('velocity',[0.,0.]),float)[:2]))>=.25]
        if not movers:
            return list(objects or ())
        enriched=[]
        for ob in (objects or ()):
            ov=np.asarray(ob.get('velocity',[0.,0.]),float)[:2]
            if float(np.hypot(ov[0],ov[1]))>=.25:
                enriched.append(ob);continue
            oc=np.asarray(ob['center'],float)[:2]
            poly=ob.get('polygon')
            p_pts=np.asarray(poly,float)[:,:2] if poly is not None and len(poly)>=3 else None
            best_v=None;best_d=2.6
            for tr in movers:
                tc=np.asarray(tr['center'],float)[:2]
                dm=float(np.linalg.norm(tc-oc))
                if p_pts is not None:
                    dm=min(dm,float(np.min(np.linalg.norm(p_pts-tc,axis=1)))+.45)
                if dm<=best_d:
                    best_d=dm;best_v=tr['velocity']
            enriched.append(dict(ob,velocity=best_v) if best_v is not None else ob)
        for tr in movers:
            tc=np.asarray(tr['center'],float)[:2]
            if not any(float(np.linalg.norm(np.asarray(o['center'],float)[:2]-tc))<=1.8 for o in enriched):
                enriched.append(tr)
        return enriched

    def junction_yield_objects(self,objects,now):
        sources=[]
        if (self.route is not None and self.planning_objects is not None
                and getattr(self.planning_objects,'valid',False)):
            try:
                trk,_=decode_occupancy(self.planning_objects,now,self.frame,self.route.map_id,max(1.5,age_limit(self) or 1.5))
                if trk:sources.extend(trk)
            except Exception:
                pass
        return self._merge_tracked_velocities(objects,sources)

    def matches_route(self,msg):
        return (self.route is not None and msg.map_id==self.route.map_id and msg.header.frame_id==self.frame
                and msg.route_header==self.route.header)

    def on_candidate(self,msg):
        if not self.matches_route(msg):return  # A delayed previous mission cannot affect this one.
        self.search_status=msg.status
        if not msg.valid or msg.blocked:
            if transient_search_failure(msg.status):return
            collision_recheck=(self.collision_prefix_enabled and msg.status.removeprefix('BLOCKED: ') in
                ('POST_PREVIEW_RECHECK: FULL_BODY_COLLISION','LATEST_INPUT_RECHECK: FULL_BODY_COLLISION'))
            if candidate_search_failure(msg.status) or collision_recheck:
                rejected=stamp_seconds(msg.obstacle_stamp)
                if math.isfinite(rejected) and rejected>0:
                    self.rejected_obstacle_stamp=max(rejected,self.rejected_obstacle_stamp or rejected)
                    return
            self.clear_candidate(msg.status or 'PLANNER_BLOCKED')
            return
        try:
            if not 3<=len(msg.poses)<=1000:raise ValueError('INVALID_EXECUTION_PATH')
            if any(p.header.frame_id and p.header.frame_id!=self.frame for p in msg.poses):raise ValueError('EXECUTION_PATH_FRAME_MISMATCH')
            xy=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses]);yaw=[]
            for p in msg.poses:
                q=p.pose.orientation;norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
                if not math.isfinite(norm) or not .99<=norm<=1.01:raise ValueError('INVALID_EXECUTION_HEADING')
                yaw.append(math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            # An expired proposal cannot replace geometry already validated by
            # this executor. Its original generation time is never rewritten.
            age=self.get_clock().now().nanoseconds/1e9-stamp_seconds(msg.header.stamp)
            if (self.retain_validated_geometry and stamp_seconds(msg.header.stamp)>0 and self.last_validated is not None
                    and self.matches_route(self.last_validated[0])
                    and self.hard_stop is None and age>self.candidate_timeout):return
            self.geometry=(xy,np.unwrap(yaw));self.candidate=msg;self.candidate_rx=time.monotonic();self.hard_stop=None
            self.validated_candidate=None
        except ValueError as error:self.clear_candidate(str(error))

    def tick(self):
        self.sync_road_speed()
        self._tick(True,time.monotonic())

    def sync_road_speed(self):
        if not self.road_speed.enabled:return
        self.speed=self.road_speed.speed(self.state);self.cfg.cruise_mps=self.speed/3.6
        self.cfg.highway_mode=bool(self.road_speed.highway)
        if self.validator is not None:
            self.validator.cfg.cruise_mps=self.cfg.cruise_mps
            self.validator.cfg.highway_mode=self.cfg.highway_mode

    def decode_execution_objects(self,now):
        return decode_occupancy(self.objects,now,self.frame,self.route.map_id,age_limit(self))

    def prepare_execution_path(self,path,pose,objects,source):
        pass

    def final_execution_recheck(self,msg,path,pose,objects):
        pass

    def execution_diagnostics(self):
        return {}

    def unprotected_bend_cap(self,pose):
        """Entry speed for the next tight non-intersection bend on the route."""
        if self.bend_mask is None or self.bend_lateral_accel<=0:return None
        ref=self.bend_ref;n=len(ref)
        lo,hi=(0,n) if self.bend_index is None else (max(0,self.bend_index-20),min(n,self.bend_index+400))
        k=lo+int(np.argmin(np.linalg.norm(ref[lo:hi]-pose[:2],axis=1)))
        if np.linalg.norm(ref[k]-pose[:2])>5.:k=int(np.argmin(np.linalg.norm(ref-pose[:2],axis=1)))
        self.bend_index=k;s0=self.bend_arc[k]
        ahead=(self.bend_arc>=s0-2.)&(self.bend_arc<=s0+60.)&self.bend_mask&(self.bend_curv>=self.bend_curvature)
        if not ahead.any():return None
        dist=np.maximum(0.,self.bend_arc[ahead]-s0);curv=self.bend_curv[ahead]
        target=np.sqrt(self.bend_lateral_accel/curv)
        v=abs(float(pose[3]));available=np.maximum(0.,dist-self.curve_settings.front_m-v*self.curve_settings.response_s)
        entry=np.sqrt(target**2+2*self.curve_settings.deceleration_mps2*available);i=int(np.argmin(entry))
        return dict(limit_mps=float(entry[i]),bend_target_mps=float(target[i]),curvature=float(curv[i]),distance_m=float(dist[i]))

    def extend_braking_prefix(self,xy,yaw,source):
        """Continue a braking prefix along the reference at its end offset.

        Geometry only: the caller fully validates it and re-cuts it at the
        first collision with current obstacles. Returns None when the prefix
        end is not lane-aligned (e.g. mid lane change) or no route remains.
        """
        base=getattr(self.validator,'base',self.validator)
        ref=getattr(base,'reference',None);arc=getattr(base,'arc',None)
        if ref is None or arc is None or len(xy)<3 or len(source.poses)!=len(xy) or len(ref)<2:return None
        end=np.asarray(xy[-1],float)
        a=ref[:-1];v=ref[1:]-a;l2=np.maximum(np.sum(v*v,axis=1),1e-12)
        t=np.clip(np.sum((end-a)*v,axis=1)/l2,0.,1.);d=np.linalg.norm(a+t[:,None]*v-end,axis=1)
        k=int(np.argmin(d));seg=v[k]/math.sqrt(l2[k]);normal=np.array([-seg[1],seg[0]])
        s_end=float(arc[k]+t[k]*math.sqrt(l2[k]));offset=float((end-(a[k]+t[k]*v[k]))@normal)
        if abs(offset)>4.5:return None
        heading=math.atan2(seg[1],seg[0])
        if abs((float(yaw[-1])-heading+math.pi)%(2*math.pi)-math.pi)>.2:return None
        spacing=float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
        if not .02<spacing<=1.:return None
        length=min(self.live_lead_follow_extension_m,float(arc[-1])-s_end)
        room=1000-len(xy)
        if length<2.*spacing or room<3:return None
        st=s_end+np.arange(1,int(min(length/spacing,room))+1)*spacing
        rx=np.interp(st,arc,ref[:,0]);ry=np.interp(st,arc,ref[:,1])
        tx=np.gradient(rx);ty=np.gradient(ry);tn=np.maximum(np.hypot(tx,ty),1e-9)
        ext=np.column_stack([rx-offset*ty/tn,ry+offset*tx/tn])
        if float(np.linalg.norm(ext[0]-end))>1.:return None
        nxy=np.vstack([xy,ext]);nyaw=np.r_[np.asarray(yaw,float),np.arctan2(np.gradient(ext[:,1]),np.gradient(ext[:,0]))]
        if np.any(np.linalg.norm(np.diff(nxy,axis=0),axis=1)<=1e-6):return None
        template=source.poses[-1];poses=list(source.poses)
        for (x,y),h in zip(ext,nyaw[len(xy):]):
            ps=type(template)();ps.header=template.header
            ps.pose.position.x=float(x);ps.pose.position.y=float(y);ps.pose.position.z=template.pose.position.z
            ps.pose.orientation.z=math.sin(h/2.);ps.pose.orientation.w=math.cos(h/2.);poses.append(ps)
        return nxy,nyaw,poses,dict(applied=True,offset_m=offset,extended_m=float(st[-1]-s_end),source_points=len(xy))

    def extend_global_follow(self,xy,pose,source):
        """Same-length window of the immutable route from the current station.

        Only when the candidate is the unmodified route (within 0.15 m);
        a connector or offset path is never replaced. Returns None otherwise.
        """
        base=getattr(self.validator,'base',self.validator)
        ref=getattr(base,'reference',None);arc=getattr(base,'arc',None)
        if ref is None or arc is None or len(xy)<3 or len(source.poses)!=len(xy) or len(ref)<2:return None
        def station(point):
            a=ref[:-1];v=ref[1:]-a;l2=np.maximum(np.sum(v*v,axis=1),1e-12)
            t=np.clip(np.sum((point-a)*v,axis=1)/l2,0.,1.);d=np.linalg.norm(a+t[:,None]*v-point,axis=1)
            k=int(np.argmin(d));return float(arc[k]+t[k]*math.sqrt(l2[k])),float(d[k])
        s0,d0=station(xy[0])
        if d0>.3:return None
        length=float(np.sum(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
        try:window=base.global_window(s0,length)['xy']
        except (ValueError,IndexError):return None
        deviation=float(np.max(cKDTree(window).query(xy)[0]))
        if deviation>.15:return None
        warc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(window,axis=0),axis=1))]
        j=int(np.argmin(np.linalg.norm(window-pose[:2],axis=1)))
        s_now=s0+float(warc[j])
        if s_now<=s0+.5:return None
        try:new=base.global_window(max(0.,s_now-.5),length)
        except (ValueError,IndexError):return None
        nxy=np.asarray(new['xy'],float);nyaw=np.asarray(new['yaw'],float)
        if len(nxy)!=len(xy):
            # Keep the source's spacing (highway paths are 0.5 m, i.e. ~900
            # poses for 450 m); the follower rejects more than 1000 poses.
            narc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(nxy,axis=0),axis=1))]
            pick=np.unique(np.searchsorted(narc,np.linspace(0.,narc[-1],len(xy))).clip(0,len(nxy)-1))
            nxy=nxy[pick];nyaw=nyaw[pick]
            if len(nxy)<3:return None
        template=source.poses[0];poses=[]
        for (x,y),h in zip(nxy,nyaw):
            ps=type(template)();ps.header=template.header
            ps.pose.position.x=float(x);ps.pose.position.y=float(y);ps.pose.position.z=template.pose.position.z
            ps.pose.orientation.z=math.sin(h/2.);ps.pose.orientation.w=math.cos(h/2.);poses.append(ps)
        return nxy,nyaw,poses,dict(applied=True,deviation_m=deviation,advanced_m=s_now-s0,length_m=length)

    def extend_return_tail(self,xy,yaw,pose,source):
        """Continue a return whose end already lies on the immutable route.

        A finite return window computed before a hand-over shrinks while the
        car drives it; the planner's next plan arrives ~1 s later. Append the
        same route beyond the join by the distance already driven, so the
        look-ahead keeps its original length. The caller validates the whole
        extended path and keeps the original one if any check fails.
        """
        base=getattr(self.validator,'base',self.validator)
        ref=getattr(base,'reference',None);arc=getattr(base,'arc',None)
        if ref is None or arc is None or len(xy)<3 or len(source.poses)!=len(xy) or len(ref)<2:return None
        a=ref[:-1];v=ref[1:]-a;l2=np.maximum(np.sum(v*v,axis=1),1e-12)
        def station(point):
            t=np.clip(np.sum((point-a)*v,axis=1)/l2,0.,1.);d=np.linalg.norm(a+t[:,None]*v-point,axis=1)
            k=int(np.argmin(d));return float(arc[k]+t[k]*math.sqrt(l2[k])),float(d[k]),k
        seg=np.linalg.norm(np.diff(xy,axis=0),axis=1);length=float(seg.sum())
        tail=int(np.searchsorted(np.r_[0.,np.cumsum(seg)],length-2.))
        s_end,d_end,k=station(xy[-1])
        if d_end>.1 or max(station(p)[1] for p in xy[min(tail,len(xy)-2):])>.1:return None
        route_heading=math.atan2(v[k,1],v[k,0])
        if abs(math.atan2(math.sin(yaw[-1]-route_heading),math.cos(yaw[-1]-route_heading)))>.05:return None
        j=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        driven=float(seg[:j].sum());extra=min(driven,float(arc[-1])-s_end)
        if extra<1.:return None
        try:new=base.global_window(s_end,extra)
        except (ValueError,IndexError):return None
        nxy=np.asarray(new['xy'],float)[1:];nyaw=np.asarray(new['yaw'],float)[1:]
        if len(nxy)<1 or len(xy)+len(nxy)>1000:return None
        template=source.poses[-1];poses=list(source.poses)
        for (x,y),h in zip(nxy,nyaw):
            ps=type(template)();ps.header=template.header
            ps.pose.position.x=float(x);ps.pose.position.y=float(y);ps.pose.position.z=template.pose.position.z
            ps.pose.orientation.z=math.sin(h/2.);ps.pose.orientation.w=math.cos(h/2.);poses.append(ps)
        exy=np.vstack((xy,nxy));eyaw=np.unwrap(np.r_[yaw,nyaw])
        return exy,eyaw,poses,dict(applied=True,join_deviation_m=d_end,appended_m=extra,length_m=length)

    def collision_prefix_reason(self,reason):
        return reason=='FULL_BODY_COLLISION'

    LATE_INPUT_REASONS=('INPUT_AGED_DURING_EXECUTION_RECHECK','EXECUTION_OBSTACLES_STALE',
                        'PLANNING_CANDIDATE_STALE','Vehicle state stale')

    def hold_last_validated(self,reason):
        last=getattr(self,'_last_good',None)
        late=(reason in self.LATE_INPUT_REASONS or reason in ('Canonical obstacle input stale','Raw obstacle input stale')
              or (reason.startswith(('Canonical obstacle input invalid: ','Raw obstacle input invalid: '))
                  and 'STALE' in reason))
        if last is None or not late or self.route is None:return None
        # A brief input gap only: never keep driving an old plan for > 1 s.
        if time.monotonic()-getattr(self,'_last_good_t',-1e9)>1.:return None
        src,xy=last
        if (src.terminal or len(xy)<3 or src.map_id!=self.route.map_id
                or src.route_header.stamp!=self.route.header.stamp):return None
        s=self.state
        if s is None:return None
        q=s.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        pose=np.array([s.pose.position.x,s.pose.position.y,yaw,max(0.,float(s.twist.linear.x))])
        if not np.isfinite(pose).all():return None
        d=np.linalg.norm(xy-pose[:2],axis=1)
        if float(d.min())>1.5:return None
        try:cap=finite_prefix_speed_limit(xy,pose,src.target_speed_mps,self.cfg.front,.85,2.)
        except (ValueError,IndexError):return None
        if not math.isfinite(cap) or cap<=.05:return None
        out=LocalPlan();out.header.frame_id=src.header.frame_id;out.header.stamp=self.get_clock().now().to_msg()
        out.route_header=src.route_header;out.obstacle_stamp=src.obstacle_stamp;out.map_id=src.map_id
        out.poses=src.poses;out.valid=True;out.blocked=False;out.terminal=False
        out.target_speed_mps=float(min(src.target_speed_mps,cap));out.status=src.status
        return out

    def checked_execution_prefix(self,path,pose,objects,speed):
        return checked_collision_prefix(path,pose,objects,self.cfg,
            self.validator.validate,self.validator.finite_prefix_speed,speed,
            allow_prediction=getattr(self,'obstacle_follow_gap_m',0.)>0)

    def preferred_obstacle_age_s(self):
        return .5

    def refresh_proactive_inputs(self,state_stamp,obstacle_stamp):
        return False

    def _tick(self,retry_allowed,cycle_started,retry_evidence=None):
        # Route/candidate callbacks and the timer share the default mutually
        # exclusive group. Sensor callbacks only write a locked mailbox; the
        # validation below owns a frozen batch and all execution state.
        self.drain_sensor_inputs()
        started=time.monotonic();stamp=self.get_clock().now().to_msg();now=stamp_seconds(stamp)
        msg=LocalPlan();msg.header.frame_id=self.frame;msg.header.stamp=stamp
        if self.route is not None:msg.route_header=self.route.header;msg.map_id=self.route.map_id
        status={'active_path_valid':False,'search_status':self.search_status,'retained_while_replanning':False}
        self.nominal_guard_reason='NOT_EVALUATED'
        self.nominal_guard_feedback_audit=None
        self.offroad_comfort_audit=None
        status['validation_attempts']=1 if retry_allowed else 2
        if retry_evidence is not None:status['input_refresh_retry']=retry_evidence
        initial_inputs_validated=False
        try:
            if self.hard_stop:raise ValueError(self.hard_stop)
            if self.candidate is None or self.validator is None:raise ValueError('WAIT_PLANNING_CANDIDATE')
            source=self.candidate
            if not self.matches_route(source):raise ValueError('PLANNING_ROUTE_CHANGED')
            age=now-stamp_seconds(source.header.stamp);status['candidate_age_s']=age
            expired=age>self.candidate_timeout or started-self.candidate_rx>self.candidate_timeout
            discarded_pending=False
            if (expired and age>=0 and stamp_seconds(source.header.stamp)>0 and self.retain_validated_geometry
                    and self.last_validated is not None and self.matches_route(self.last_validated[0])
                    and source is not self.last_validated[0] and math.isfinite(source.target_speed_mps)
                    and 0<source.target_speed_mps<=self.speed/3.6+.001):
                # The new proposal can expire between receipt and first use.
                # Restore the last checked curve with its original timestamps;
                # all current sensor/body/road checks below still run anew.
                proposed_obstacles=stamp_seconds(source.obstacle_stamp)
                if not math.isfinite(proposed_obstacles) or proposed_obstacles<=0:raise ValueError('INVALID_PROPOSAL_OBSTACLE_STAMP')
                self.rejected_obstacle_stamp=max(proposed_obstacles,self.rejected_obstacle_stamp or proposed_obstacles)
                status['discarded_pending_candidate_age_s']=age
                self.candidate,self.geometry,self.candidate_rx=self.last_validated
                source=self.candidate
                self.validated_candidate=source
                if not self.matches_route(source):raise ValueError('PLANNING_ROUTE_CHANGED')
                age=now-stamp_seconds(source.header.stamp);status['candidate_age_s']=age
                expired=age>self.candidate_timeout or started-self.candidate_rx>self.candidate_timeout
                discarded_pending=True
            held=expired and self.retain_validated_geometry and (self.validated_candidate is source or discarded_pending)
            if age<0 or stamp_seconds(source.header.stamp)<=0 or expired and not held:raise ValueError('PLANNING_CANDIDATE_STALE')
            if held:status['held_generation_age_s']=age
            pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame))
            if self.state.map_id!=self.route.map_id:
                self.clear_candidate('VEHICLE_MAP_CHANGED');raise ValueError('VEHICLE_MAP_CHANGED')
            if self.objects is None or receive_expired(self,self.objects_rx):raise ValueError('EXECUTION_OBSTACLES_STALE')
            objects,_=self.decode_execution_objects(now)
            tracked_refs=self.junction_yield_objects(objects,now)
            base_sel_ref=getattr(self.validator,'base',self.validator)
            if base_sel_ref is not None:
                base_sel_ref.threat_objects=tracked_refs
            initial_inputs_validated=True
            if self.rejected_obstacle_stamp is not None:
                status['rejected_obstacle_stamp_s']=self.rejected_obstacle_stamp
                if stamp_seconds(self.objects.header.stamp)<self.rejected_obstacle_stamp:
                    raise ValueError('WAIT_REJECTED_SEARCH_OCCUPANCY')
            xy,yaw=self.geometry;ext_poses=None
            if self.global_follow_extension and source.status=='FOLLOW_GLOBAL' and not source.terminal:
                extended=self.extend_global_follow(xy,pose,source)
                if extended is not None:
                    xy,yaw,ext_poses,audit=extended;status['global_follow_extension']=audit
            if (self.return_tail_extension and ext_poses is None and not source.terminal
                    and getattr(self,'merge_candidate_tag',None) is None and not braking_prefix(source.status)
                    and source.status in ('RETURN_GLOBAL','RETURN_GLOBAL_GLOBAL_REFERENCE','RETURN_GLOBAL_SMOOTH')):
                extended=self.extend_return_tail(xy,yaw,pose,source)
                if extended is not None:
                    exy,eyaw,eposes,audit=extended
                    j=int(np.argmin(np.linalg.norm(exy-pose[:2],axis=1)));b=max(0,j-1)
                    trial=dict(xy=exy[b:],yaw=eyaw[b:],global_follow=global_reference(source.status),
                               return_path=source.status=='RETURN_GLOBAL',ordinary_avoidance=False,braking_prefix=False)
                    if self.cfg.smooth_global_return_enabled and smooth_return(source.status):
                        trial.update(smooth_return=True,world_rejoin=True,swept_rejoin=True)
                    ok,why_ext=self.validator.validate(trial,pose,objects)
                    audit['validation']='VALID' if ok else why_ext
                    if ok:xy,yaw,ext_poses=exy,eyaw,eposes
                    status['return_tail_extension']=audit
            live_follow=False;orig_source=source
            if (self.live_lead_follow and self.collision_prefix_enabled and ext_poses is None
                    and braking_prefix(source.status) and not source.terminal):
                extended=self.extend_braking_prefix(xy,yaw,source)
                if extended is not None:
                    exy,eyaw,eposes,audit=extended
                    j=int(np.argmin(np.linalg.norm(exy-pose[:2],axis=1)));b=max(0,j-1)
                    trial=dict(xy=exy[b:],yaw=eyaw[b:],global_follow=global_reference(source.status),
                               ordinary_avoidance=source.status.removesuffix(':BRAKING_PREFIX')=='FOLLOW_LOCAL',braking_prefix=True)
                    ok,why_ext=self.validator.validate(trial,pose,objects)
                    audit['validation']=why_ext if not ok else 'VALID'
                    if ok or why_ext=='FULL_BODY_COLLISION':
                        xy,yaw,ext_poses=exy,eyaw,eposes;live_follow=True
                        # The planner's snapshot cap is stale; current-input
                        # prefix, lead and window limits below bound speed.
                        source=copy(source);source.target_speed_mps=self.speed/3.6
                    status['live_lead_follow']=audit
            i=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));begin=max(0,i-1)
            path=dict(xy=xy[begin:],yaw=yaw[begin:],global_follow=global_reference(source.status),
                      return_path=source.status.removesuffix(':BRAKING_PREFIX')=='RETURN_GLOBAL',
                      ordinary_avoidance=source.status.removesuffix(':BRAKING_PREFIX')=='FOLLOW_LOCAL',
                      braking_prefix=self.collision_prefix_enabled and braking_prefix(source.status))
            if self.cfg.smooth_global_return_enabled and smooth_return(source.status):
                path.update(smooth_return=True,world_rejoin=True,swept_rejoin=True)
            if not math.isfinite(source.target_speed_mps) or not 0<source.target_speed_mps<=max(self.speed,self.road_speed.ceiling_kmh)/3.6+.001:raise ValueError('INVALID_EXECUTION_SPEED')
            source.target_speed_mps=min(source.target_speed_mps,self.speed/3.6)
            self.prepare_execution_path(path,pose,objects,source)
            valid,why=self.validator.validate(path,pose,objects)
            geometry=self.geometry;received=self.candidate_rx;pending=False
            if (not valid and why=='ENTRY_MISMATCH' and self.retain_validated_geometry
                    and self.last_validated is not None and self.last_validated[0] is not orig_source):
                # A new curve is a proposal until the moving car can enter it.
                # The previous curve gets the same complete current-input
                # checks; no other proposal failure can select this fallback.
                status['pending_candidate_age_s']=age
                proposed_obstacles=stamp_seconds(source.obstacle_stamp)
                if not math.isfinite(proposed_obstacles) or proposed_obstacles<=0:raise ValueError('INVALID_PROPOSAL_OBSTACLE_STAMP')
                self.rejected_obstacle_stamp=max(proposed_obstacles,self.rejected_obstacle_stamp or proposed_obstacles)
                status['rejected_obstacle_stamp_s']=self.rejected_obstacle_stamp
                if stamp_seconds(self.objects.header.stamp)<self.rejected_obstacle_stamp:
                    raise ValueError('WAIT_REJECTED_SEARCH_OCCUPANCY')
                source,geometry,received=self.last_validated;live_follow=False;orig_source=source
                if not self.matches_route(source):raise ValueError('PLANNING_ROUTE_CHANGED')
                age=now-stamp_seconds(source.header.stamp)
                if age<0 or stamp_seconds(source.header.stamp)<=0:raise ValueError('PLANNING_CANDIDATE_STALE')
                held=age>self.candidate_timeout or started-received>self.candidate_timeout
                if not math.isfinite(source.target_speed_mps) or not 0<source.target_speed_mps<=self.speed/3.6+.001:raise ValueError('INVALID_EXECUTION_SPEED')
                xy,yaw=geometry;ext_poses=None
                i=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));begin=max(0,i-1)
                path=dict(xy=xy[begin:],yaw=yaw[begin:],global_follow=global_reference(source.status),
                      return_path=source.status.removesuffix(':BRAKING_PREFIX')=='RETURN_GLOBAL',
                      ordinary_avoidance=source.status.removesuffix(':BRAKING_PREFIX')=='FOLLOW_LOCAL',
                      braking_prefix=self.collision_prefix_enabled and braking_prefix(source.status))
                if self.cfg.smooth_global_return_enabled and smooth_return(source.status):
                    path.update(smooth_return=True,world_rejoin=True,swept_rejoin=True)
                self.prepare_execution_path(path,pose,objects,source)
                valid,why=self.validator.validate(path,pose,objects)
                pending=True;status.update(candidate_age_s=age,pending_candidate_reason='ENTRY_MISMATCH')
                if held:status['held_generation_age_s']=age
            forward_evidence=None
            if not valid and why=='FULL_BODY_COLLISION' and self.collision_prefix_enabled:
                forward,forward_audit=checked_forward_remainder(path,pose,objects,self.cfg,self.validator.validate)
                status['checked_forward_remainder']=forward_audit
                if forward is not None:
                    path=forward;begin+=forward_audit['source_start_index'];valid=True
                    forward_evidence=forward_audit
            prefix_evidence=None;prefix_limit=None
            if not valid and self.collision_prefix_reason(why) and self.collision_prefix_enabled:
                prefix,prefix_limit,prefix_evidence=self.checked_execution_prefix(path,pose,objects,source.target_speed_mps)
                status['collision_braking_prefix']=prefix_evidence
                if prefix is not None:path=prefix;valid=True
            if not valid:raise ValueError('EXECUTION_RECHECK: '+why)
            curve_preview=None
            if self.curve_preview_enabled:
                merge_bypass=getattr(self,'merge_candidate_tag',None) in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL')
                reference_preview=curve_speed_preview(self.validator.reference,pose,self.speed/3.6,self.curve_settings)
                # Road turning and a lateral out-and-back maneuver are
                # different constraints. The road-only policy is evaluated
                # against the immutable reference, regardless of the current
                # avoidance phase; selected-path curvature keeps its existing
                # independent geometry/steering limits.
                raw_curve=(reference_preview if self.curve_reference_only and reference_preview['bend_detected']
                    else None if self.curve_reference_only
                    else curve_speed_preview(path['xy'],pose,self.speed/3.6,self.curve_settings))
                hw_gentle=bool(getattr(self.road_speed,'highway',False) and raw_curve is not None
                    and float(raw_curve.get('limiting_curvature') or 0.)<.025)
                curve_preview=None if (merge_bypass or hw_gentle) else raw_curve
                status['curve_speed_preview']=curve_preview
                status['road_curve_preview']=reference_preview
            selected_preview=(selected_tight_curve_preview(path['xy'],path['yaw'],pose,self.speed/3.6,self.curve_settings)
                if self.curve_preview_enabled else None)
            status['selected_tracking_curve_preview']=selected_preview
            smooth_cap=(return_speed_limit(path,pose,self.speed/3.6,self.cfg,self.prefix_braking[1])
                if path.get('smooth_return') and not getattr(self.cfg,'highway_mode',False) else None)
            if smooth_cap is not None:status['smooth_return_speed_limit_mps']=smooth_cap
            curve_cap=min([source.target_speed_mps]+[p['limit_mps'] for p in (curve_preview,selected_preview) if p is not None]
                +([]if smooth_cap is None else[smooth_cap]))
            if curve_cap<source.target_speed_mps:
                    # A slower target changes crossing arrival time as well.
                    if trajectory_collides(path['xy'],path['yaw'],objects,
                            replace(self.cfg,cruise_mps=curve_cap),pose[3]):
                        raise ValueError('CURVE_TARGET_MOTION_COLLISION')
            # A newly visible footprint must affect the speed target without
            # waiting for the slow path search. This is a nominal speed cap;
            # the independent bridge alone owns emergency/latch authority.
            nominal=self.nominal_speed_limit(pose,objects,source.target_speed_mps,
                self.get_clock().now().nanoseconds/1e9,path=path)
            done=self.get_clock().now().to_msg();end=stamp_seconds(done)
            state_stamp=stamp_seconds(self.state.header.stamp);obstacle_stamp=stamp_seconds(self.objects.header.stamp)
            state_age=end-state_stamp;obstacle_age=end-obstacle_stamp
            status.update(checked_state_stamp_s=state_stamp,checked_obstacle_stamp_s=obstacle_stamp,
                          checked_state_age_s=state_age,checked_sensor_age_s=obstacle_age)
            state_limit=max(.3,float(getattr(self,'state_timeout',.3)))
            if state_age>state_limit or (age_stop_enabled(self) and obstacle_age>.5):
                if retry_allowed and self.refresh_aged_inputs(state_stamp,obstacle_stamp,state_age>state_limit,obstacle_age>.5):
                    evidence=dict(previous_state_stamp_s=state_stamp,previous_obstacle_stamp_s=obstacle_stamp,
                        previous_state_age_s=state_age,previous_sensor_age_s=obstacle_age)
                    self._tick(False,cycle_started,evidence)
                    return
                raise ValueError('INPUT_AGED_DURING_EXECUTION_RECHECK')
            if (retry_allowed and obstacle_age>self.preferred_obstacle_age_s()
                    and self.refresh_proactive_inputs(state_stamp,obstacle_stamp)):
                evidence=dict(previous_state_stamp_s=state_stamp,previous_obstacle_stamp_s=obstacle_stamp,
                    previous_state_age_s=state_age,previous_sensor_age_s=obstacle_age,delivery_reserve=True)
                self._tick(False,cycle_started,evidence)
                return
            msg.header.stamp=done;msg.obstacle_stamp=self.objects.header.stamp
            msg.route_header=source.route_header;msg.map_id=source.map_id;msg.poses=(source.poses if ext_poses is None else ext_poses)[begin:begin+len(path['xy'])]
            msg.valid=True;msg.blocked=False;msg.terminal=source.terminal if prefix_limit is None else False
            msg.target_speed_mps=min(source.target_speed_mps,route_speed_limit(path['xy'],self.speed,msg.terminal,
                deceleration=self.prefix_braking[1],front_buffer=self.cfg.front,fixed_cruise_speed=self.cfg.fixed_cruise_speed)/3.6)
            speed_chain={'source':float(source.target_speed_mps),'route':float(msg.target_speed_mps)}
            try:
                _pxy=np.asarray(path['xy'],float);_d=np.linalg.norm(_pxy-np.asarray(pose[:2],float),axis=1);_i=int(np.argmin(_d))
                speed_chain['path_ahead_m']=float(np.sum(np.linalg.norm(np.diff(_pxy[_i:],axis=0),axis=1)))
            except Exception:pass
            status['speed_chain']=speed_chain
            if curve_preview is not None:msg.target_speed_mps=min(msg.target_speed_mps,curve_preview['limit_mps'])
            bend=self.unprotected_bend_cap(pose)
            if bend is not None:
                status['unprotected_bend_preview']=bend
                msg.target_speed_mps=min(msg.target_speed_mps,bend['limit_mps'])
            if selected_preview is not None:msg.target_speed_mps=min(msg.target_speed_mps,selected_preview['limit_mps'])
            if smooth_cap is not None:msg.target_speed_mps=min(msg.target_speed_mps,smooth_cap)
            if prefix_limit is not None:msg.target_speed_mps=min(msg.target_speed_mps,prefix_limit)
            speed_chain['previews']=float(msg.target_speed_mps)
            base_sel=getattr(self.validator,'base',self.validator)
            if (base_sel is not None and getattr(base_sel,'junction_merges',())
                    and not getattr(self.road_speed,'highway',False) and len(base_sel.reference)>=3):
                rxy=base_sel.reference;rarc=base_sel.arc
                rseg=np.diff(rxy,axis=0);rl2=np.maximum(np.sum(rseg*rseg,axis=1),1e-9)
                rt=np.clip(np.sum((pose[:2]-rxy[:-1])*rseg,axis=1)/rl2,0.,1.)
                ri=int(np.argmin(np.linalg.norm(rxy[:-1]+rt[:,None]*rseg-pose[:2],axis=1)))
                ego_route_s=float(rarc[ri]+rt[ri]*math.sqrt(float(rl2[ri])))
                if any(jm.get('yield_station',jm['merge_station']-10.)-40.<=ego_route_s<=jm['merge_station']-.5
                       for jm in base_sel.junction_merges):
                    y_objs=self.junction_yield_objects(objects,end)
                    yielded,y_reason=base_sel._apply_junction_rear_yield(path,pose,objects,ego_route_s,status,threat_objects=y_objs)
                    if y_reason is not None:
                        if yielded is None:
                            raise ValueError('JUNCTION_REAR_YIELD_HOLD')
                        y_spd=base_sel.finite_prefix_speed(yielded,pose,msg.target_speed_mps)
                        if y_spd<=.05:
                            raise ValueError('JUNCTION_REAR_YIELD_HOLD')
                        msg.target_speed_mps=min(msg.target_speed_mps,float(y_spd))
            # 20Hz direct path-corridor lead-vehicle distance governor: smoothly brake
            # or stop behind any car occupying the active trajectory ahead (e.g. inside
            # roundabouts or single-lane entries) even when emergency_braking is off.
            speed_chain['junction']=float(msg.target_speed_mps)
            if objects and len(path['xy'])>=3:
                pxy=np.asarray(path['xy'],float);pyaw=np.asarray(path['yaw'],float)
                pds=np.linalg.norm(np.diff(pxy,axis=0),axis=1);parc=np.r_[0.,np.cumsum(pds)]
                dseg=np.diff(pxy,axis=0);dl2=np.maximum(pds*pds,1e-9)
                ep=np.clip(np.sum((pose[:2]-pxy[:-1])*dseg,axis=1)/dl2,0.,1.)
                ei=int(np.argmin(np.linalg.norm(pxy[:-1]+ep[:,None]*dseg-pose[:2],axis=1)))
                ego_s=float(parc[ei]+ep[ei]*pds[ei])
                corridor_half=max(.85,self.cfg.half_width-.08)
                lead_cap=msg.target_speed_mps
                end_fwd=np.array([math.cos(float(pyaw[-1])),math.sin(float(pyaw[-1]))])
                end_left=np.array([-end_fwd[1],end_fwd[0]])
                last_seg=len(pds)-1
                for ob in objects:
                    oc=np.asarray(ob['center'],float)[:2]
                    if float(np.linalg.norm(oc-pose[:2]))<1.3:continue
                    osz=np.asarray(ob.get('size',[4.5,1.9]),float)[:2]
                    vel=np.asarray(ob.get('velocity',[0.,0.]),float)[:2]
                    v_tot=float(np.hypot(vel[0],vel[1]))
                    if float(max(osz[0],osz[1]))>6.2 and v_tot<.25:continue
                    op=np.clip(np.sum((oc-pxy[:-1])*dseg,axis=1)/dl2,0.,1.)
                    oproj=pxy[:-1]+op[:,None]*dseg
                    odist=np.linalg.norm(oproj-oc,axis=1)
                    oi=int(np.argmin(odist))
                    ob_lat=float(odist[oi])
                    ob_s=float(parc[oi]+op[oi]*pds[oi])
                    if oi==last_seg and op[oi]>=1.-1e-6:
                        ext_s=float((oc-pxy[-1])@end_fwd)
                        if ext_s>0.:
                            ob_s=float(parc[-1])+ext_s
                            ob_lat=abs(float((oc-pxy[-1])@end_left))
                    if ob_s<=ego_s+.5 or ob_s-ego_s>42.:continue
                    ob_half_w=.5*float(min(osz[0],osz[1]))
                    if ob_lat>corridor_half+ob_half_w:continue
                    poly=ob.get('polygon')
                    if poly is not None and len(poly)>=3:
                        pv=np.asarray(poly,float)[:,:2]
                        vp=np.clip(np.sum((pv[:,None,:]-pxy[None,:-1,:])*dseg[None,:,:],axis=2)/dl2[None,:],0.,1.)
                        vd=np.linalg.norm(pxy[None,:-1,:]+vp[:,:,None]*dseg[None,:,:]-pv[:,None,:],axis=2)
                        v_idx=np.argmin(vd,axis=1)
                        v_lat=vd[np.arange(len(pv)),v_idx].copy()
                        vs=parc[v_idx]+vp[np.arange(len(pv)),v_idx]*pds[v_idx]
                        past_end=(v_idx==last_seg)&(vp[np.arange(len(pv)),v_idx]>=1.-1e-6)
                        if np.any(past_end):
                            rel_end=pv[past_end]-pxy[-1]
                            ext_v=rel_end@end_fwd
                            pos_m=ext_v>0.
                            if np.any(pos_m):
                                idx_pe=np.flatnonzero(past_end)[pos_m]
                                vs[idx_pe]=float(parc[-1])+ext_v[pos_m]
                                v_lat[idx_pe]=np.abs(rel_end[pos_m]@end_left)
                        in_corr=v_lat<=corridor_half
                        if not np.any(in_corr):continue
                        front_s=float(np.min(vs[in_corr]))
                    else:
                        front_s=ob_s-.5*float(max(osz[0],osz[1]))
                    gap_m=front_s-ego_s-self.cfg.front
                    hy=float(pyaw[min(len(pyaw)-1,oi)])
                    if v_tot<.25 and tracked_refs:
                        for tr in tracked_refs:
                            tv=np.asarray(tr.get('velocity',[0.,0.]),float)[:2]
                            tv_tot=float(np.hypot(tv[0],tv[1]))
                            if tv_tot<.25:continue
                            tc=np.asarray(tr['center'],float)[:2]
                            dm=float(np.linalg.norm(tc-oc))
                            if poly is not None and len(poly)>=3:
                                dm=min(dm,float(np.min(np.linalg.norm(np.asarray(poly,float)[:,:2]-tc,axis=1)))+.5)
                            if dm<=2.8 and tv_tot>v_tot:
                                vel=tv;v_tot=tv_tot
                    v_along=float(vel[0]*math.cos(hy)+vel[1]*math.sin(hy))
                    if v_tot>.5 and v_along>=.28*v_tot:
                        v_along=max(v_along,.85*v_tot)
                    if gap_m<=2.85 and v_along<1.0:
                        raise ValueError('LEAD_VEHICLE_HOLD_CLEARANCE')
                    avail=max(0.,gap_m-max(3.0,float(getattr(self,'obstacle_follow_gap_m',3.0))))
                    v_lead=max(0.,v_along)
                    # Only apply following cap to same-direction or stopped obstacles in corridor
                    if v_along>=-1.5:
                        c_spd=math.sqrt(max(0.,v_lead*v_lead*.85)+2.*2.4*avail)
                        if avail<=.02 and v_lead<.4:c_spd=0.
                        lead_cap=min(lead_cap,c_spd)
                if lead_cap<=.05:
                    raise ValueError('LEAD_VEHICLE_HOLD_CLEARANCE')
                msg.target_speed_mps=min(msg.target_speed_mps,lead_cap)
            speed_chain['lead']=float(msg.target_speed_mps)
            if nominal is not None:
                before=msg.target_speed_mps
                msg.target_speed_mps=min(before,nominal['target_speed_mps'])
                status['nominal_guard']=dict(nominal,before_mps=before,target_mps=msg.target_speed_mps)
                if msg.target_speed_mps<=1e-6:raise ValueError('NOMINAL_SPEED_NO_BRAKING_SPACE')
            moving=self.moving_speed_limit(source,geometry,pose,end)
            if moving is not None:
                before=msg.target_speed_mps
                msg.target_speed_mps=min(before,moving['speed_limit_mps'])
                status['moving_guard_profile']=dict(moving,before_mps=before,target_mps=msg.target_speed_mps)
                if msg.target_speed_mps<=1e-6:raise ValueError('GUARD_PROFILE_NO_BRAKING_SPACE')
            if msg.terminal and self.cfg.fixed_cruise_speed:
                msg.target_speed_mps=finite_prefix_speed_limit(path['xy'],pose,msg.target_speed_mps,
                    front=0.,reaction=0.,deceleration=self.prefix_braking[1])
                if self.smooth_terminal_stop:
                    msg.target_speed_mps=terminal_speed_limit(path['xy'],pose,msg.target_speed_mps,
                        self.prefix_braking[1],self.terminal_response_s)
            speed_chain['guards']=float(msg.target_speed_mps)
            if not msg.terminal:
                window_limit=self.validator.finite_prefix_speed(path,pose,msg.target_speed_mps)
                if window_limit<=1e-6 and not path.get('braking_prefix') and float(pose[3])>1.0 and len(path['xy'])>=3:
                    window_limit=min(float(msg.target_speed_mps),max(3.0,min(self.speed/3.6,float(pose[3]))))
                msg.target_speed_mps=window_limit
                speed_chain['window']=float(msg.target_speed_mps)
                if msg.target_speed_mps<=1e-6:raise ValueError('EXECUTION_PATH_WINDOW_EXHAUSTED')
            # Optional feedback gaps must not erase a previously applied
            # ceiling on the same route. All mandatory input/path gates above
            # have already passed; this only prevents a speed increase.
            if self.nominal_cap_carry_enabled:
                if nominal is not None:
                    self.last_nominal_ceiling=float(nominal['target_speed_mps'])
                elif self.nominal_guard_reason=='GUARD_FEEDBACK_UNAVAILABLE' and self.last_nominal_ceiling is not None:
                    msg.target_speed_mps=min(msg.target_speed_mps,self.last_nominal_ceiling)
                    status['nominal_cap_carry_mps']=self.last_nominal_ceiling
            self.final_execution_recheck(msg,path,pose,objects)
            msg.status=path_status(source.status,path)
            # Only complete world curves enter the fallback cache. A checked
            # braking prefix does not certify its obstructed parent tail.
            if prefix_limit is None and forward_evidence is None:
                self.validated_candidate=orig_source
                self.last_validated=(orig_source,geometry,received)
            if moving is not None and self.moving_guard_identity is not None and not moving.get('pending_profile'):
                self.last_moving_output=(self.moving_guard_identity,float(msg.target_speed_mps))
            elif moving is None and self.moving_guard_profile_enabled:self.last_moving_output=None
            status.update(active_path_valid=True,reason='VALIDATED_COLLISION_BRAKING_PREFIX' if prefix_limit is not None else 'FRESH_PATH_VALIDATED',sensor_age_s=end-stamp_seconds(self.objects.header.stamp),
                          source_generation_ns=source.header.stamp.sec*10**9+source.header.stamp.nanosec,
                          source_generation_stamp_s=stamp_seconds(source.header.stamp),retained_pending_candidate=pending,
                          retained_while_replanning=discarded_pending or pending or held or transient_search_failure(self.search_status) or candidate_search_failure(self.search_status))
        except ValueError as error:
            if retry_allowed and not initial_inputs_validated:
                try:
                    evidence=self.refresh_initial_stale_inputs(str(error))
                    if evidence is not None:
                        self._tick(False,cycle_started,evidence)
                        return
                except ValueError as refresh_error:error=refresh_error
            msg.valid=False;msg.blocked=True;msg.status='BLOCKED: '+str(error);status['reason']=str(error)
            if self.hard_stop=='FINISHED':msg.valid=True;msg.terminal=True;msg.status='FINISHED'
        status['route_ns']=msg.route_header.stamp.sec*10**9+msg.route_header.stamp.nanosec
        status['result_ns']=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        status['publish_ns']=self.get_clock().now().nanoseconds
        # Late/stale input only (no obstacle finding): keep driving the last
        # fully validated path up to its end instead of commanding a stop.
        # Speed is capped so the car can still stop before that path ends
        # (front reserve + reaction, 2 m/s²). Collisions stay guarded by the
        # independent safety bridge. Any other reason publishes BLOCKED.
        good=msg.valid and not msg.blocked
        held=None
        if not good:
            held=self.hold_last_validated(status.get('reason') or '')
            status['late_input_hold']=None if held is None else dict(speed_mps=float(held.target_speed_mps))
        out=held if held is not None else msg
        if good:self._last_good_t=time.monotonic();self._last_good=(msg,np.array([[q.pose.position.x,q.pose.position.y] for q in msg.poses],float))
        elif held is None:self._last_good=None
        self.output.publish(out)
        path=RosPath();path.header=out.header
        path.poses=out.poses if out.valid and not out.blocked else []
        self.path_pub.publish(path)
        status['moving_guard_profile_reason']=self.moving_guard_profile_reason
        status['nominal_guard_reason']=self.nominal_guard_reason
        status['nominal_guard_feedback']=self.nominal_guard_feedback_audit
        status['offroad_comfort_filter']=self.offroad_comfort_audit
        road_stats=getattr(getattr(self.validator,'road',None),'cache_statistics',None)
        if road_stats is not None:status['road_geometry_cache']=road_stats
        status.update(self.execution_diagnostics())
        status['result_stamp_s']=stamp_seconds(msg.header.stamp)
        status['processing_ms']=(time.monotonic()-cycle_started)*1000.
        status['obstacle_age_stop_enabled']=self.obstacle_age_stop_enabled
        self.status_pub.publish(String(data=json.dumps(status,allow_nan=False)))


def main(args=None):run(LocalPathExecutor,args,threads=2)
