"""Global-referenced lattice display and one executable LocalPlan for the tracker.

No steering/UDP publisher. The existing Pure Pursuit and independent bridge are
the only command path. Full-body checks deliberately differ from manual colors.
"""
from morai_common.sim_tunnel import skip_sim_objects
import json,math,time,hashlib
from copy import deepcopy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from multiprocessing import get_context
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
import numpy as np
from nav_msgs.msg import Path as RosPath
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import LocalPlan,TrackedObstacles,CmdAndPoseVel
from tf2_ros import TransformException
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.continuous_collision import prepare_static_obstacles
from morai_common.obstacle_age import age_limit, age_stop_enabled, receive_expired
from morai_common.safety import VehicleEnvelope
from .common import parameter,fresh_state,run
from .lattice_inspector import LatticeInspector
from .lattice_road import LatticeRoad,road_worker_init,road_worker_ready,build_road_in_worker
from .local_route_core import LocalRouteSelector
from .planning_occupancy import occupancy_message
from .latest_inputs import LatestInputs
from .turn_connector import TurnSettings,bounded_curvature
from .maneuver_connector import ManeuverSettings
from .guard_speed_preview import GuardPreviewSettings,guard_speed_preview
from .pursuit_geometry import PurePursuitSettings
from .plan_contract import path_status
from .global_curve_seed import make_context,load_seed,save_seed,contexts_match
from .speed_profile import route_speed_limit
from .moving_guard_profile import build_guard_profile
from .checked_collision_prefix import checked_collision_prefix,checked_forward_remainder
from .return_confirmation import ReturnConfirmation
from .telemetry_motion import telemetry_repositioned
from morai_common.road_speed import RoadSpeedClient
from .committed_reference import ReferenceInbox,decode_reference,route_key
from .avoidance_lane import completed_lane_change


def guard_profile_payload(geometry,preview,deceleration):
    """An unavailable calculation is never an acknowledgement of clear road."""
    if geometry is None or not isinstance(preview,dict):return {'unavailable':True}
    samples=preview.get('samples');rolled=preview.get('controller_rollout_samples')
    if not isinstance(samples,list) or not isinstance(rolled,list):return {'unavailable':True}
    finite=False
    for sample in samples+rolled:
        if not isinstance(sample,dict) or 'guard_limit_mps' not in sample:return {'unavailable':True}
        limit=sample['guard_limit_mps']
        if limit is None:continue
        if isinstance(limit,bool) or not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit<0:
            return {'unavailable':True}
        finite=True
    if not finite:return {'no_constraints':True}
    profile=build_guard_profile(*geometry,preview,deceleration)
    return {'unavailable':True} if profile is None else dict(profile,no_constraints=False)


class LatticeRoutePlanner(LatticeInspector):
    def __init__(self):
        super().__init__(input_mailbox=LatestInputs())
        self.advisory_only=False;self.selector=None;self.telemetry_state=None;self.pose_recovery_stamp=None
        self.cfg.cruise_mps=parameter(self,'max_speed_kmh',30.)/3.6
        self.road_speed=RoadSpeedClient(self,self.cfg.cruise_mps*3.6)
        self.normal_sampling=(self.cfg.step,self.cfg.maximum_horizon_m,self.cfg.minimum_horizon_m)
        self.allow_adjacent=parameter(self,'allow_lane_changes',True)
        self.road_geometry_cache_enabled=parameter(self,'road_geometry_cache_enabled',False)
        self.maneuver_speed=parameter(self,'maneuver_speed_kmh',10.)
        self.turn_settings=TurnSettings(**{k:parameter(self,'turn_'+k,v) for k,v in TurnSettings().__dict__.items()})
        self.turn_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mgeo_turn_fit') if parameter(self,'turn_async_enabled',True) else None
        self.return_executor=(ThreadPoolExecutor(max_workers=1,thread_name_prefix='world_return')
            if self.cfg.smooth_global_return_enabled else None)
        self.maneuver_settings=ManeuverSettings(**{k:parameter(self,'return_'+k,v) for k,v in ManeuverSettings().__dict__.items()})
        self.guard_preview_enabled=parameter(self,'guard_preview_enabled',True)
        self.collision_prefix_enabled=parameter(self,'collision_prefix_enabled',False)
        self.avoidance_distance_enabled=parameter(self,'avoidance_distance_enabled',False)
        self.avoidance_trigger_min_m=parameter(self,'avoidance_trigger_min_m',0.)
        self.obstacle_follow_gap_m=parameter(self,'obstacle_follow_gap_m',0.)
        self.prioritize_global_return=parameter(self,'prioritize_global_return',False)
        self.smooth_avoidance_enabled=parameter(self,'smooth_avoidance_enabled',False)
        self.swept_rejoin_enabled=parameter(self,'swept_rejoin_enabled',False)
        self.early_avoidance_search_enabled=parameter(self,'early_avoidance_search_enabled',False)
        self.cruise_lane_change_enabled=parameter(self,'cruise_lane_change_enabled',False)
        self.continuous_return_enabled=parameter(self,'continuous_return_enabled',False)
        self.immediate_safe_return_enabled=parameter(self,'immediate_safe_return_enabled',False)
        self.return_monitor=(ReturnConfirmation(lambda:self.get_clock().now().nanoseconds/1e9)
            if parameter(self,'independent_return_confirmation',False) else None)
        self.fast_return_state=None;self.fast_return_objects=None
        if self.return_monitor is not None:
            self.return_group=MutuallyExclusiveCallbackGroup()
            self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_return_state,1,callback_group=self.return_group)
            self.create_subscription(TrackedObstacles,'/safety/current_obstacles',self.on_return_objects,
                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT),callback_group=self.return_group)
            self.create_timer(.05,self.confirm_return_scan,callback_group=self.return_group)
        self.guard_preview_maneuvers_only=parameter(self,'guard_preview_maneuvers_only',False)
        self.guard_preview_sensor_age_reserve=parameter(self,'guard_preview_sensor_age_reserve_s',0.)
        if (not math.isfinite(self.guard_preview_sensor_age_reserve)
                or not 0<=self.guard_preview_sensor_age_reserve<=self.obstacle_timeout):
            raise ValueError('Preview sensor age reserve must fit the sensor freshness limit')
        emergency_deceleration=parameter(self,'safety_deceleration_mps2',2.)
        self.guard_preview_settings=GuardPreviewSettings(
            reaction_s=parameter(self,'safety_reaction_s',.35),deceleration_mps2=emergency_deceleration,
            clearance_m=parameter(self,'safety_clearance_m',1.5),max_samples=parameter(self,'guard_preview_max_samples',6),
            planning_deceleration_mps2=parameter(self,'guard_planning_deceleration_mps2',emergency_deceleration),
            near_samples_m=(tuple(parameter(self,'guard_preview_near_samples_m',[0.5,3.0]))
                if parameter(self,'guard_preview_near_samples_enabled',False) else ()),
            controller_rollout=parameter(self,'guard_preview_controller_rollout',False))
        if parameter(self,'guard_preview_full_controller_rollout',False):
            from dataclasses import replace
            self.guard_preview_settings=replace(self.guard_preview_settings,controller_rollout_full_horizon=True)
        self.guard_preview_settings.validate()
        self.tracking_curvature_speed_profile=parameter(self,'tracking_curvature_speed_profile',False)
        self.road_angle_speed_profile=parameter(self,'road_angle_speed_profile_enabled',False)
        self.tracking_lateral_acceleration=parameter(self,'tracking_lateral_acceleration_mps2',1.5)
        if not math.isfinite(self.tracking_lateral_acceleration) or self.tracking_lateral_acceleration<=0:
            raise ValueError('Invalid tracking lateral acceleration policy')
        self.pursuit_settings=PurePursuitSettings(wheelbase=self.cfg.wheelbase,max_steer_rad=math.radians(self.cfg.max_steer_deg),
            sign=1.,command_limit=self.cfg.steering_command_limit,
            curvature_lookahead=parameter(self,'guard_pursuit_curvature_lookahead',False),
            turn_preview_angle=parameter(self,'guard_pursuit_turn_preview_angle',.5),
            minimum_lookahead=parameter(self,'guard_pursuit_minimum_lookahead_m',1.2),
            acceleration_mps2=parameter(self,'guard_pursuit_acceleration_mps2',1.),
            steering_rate_per_second=parameter(self,'guard_pursuit_steering_rate_per_second',.7),
            lookahead_base_m=parameter(self,'guard_pursuit_lookahead_base_m',2.),
            lookahead_time_s=parameter(self,'guard_pursuit_lookahead_time_s',.8),
            maximum_lookahead_m=parameter(self,'guard_pursuit_maximum_lookahead_m',30.),
            minimum_lookahead_time_s=parameter(self,'guard_pursuit_minimum_lookahead_time_s',0.),
            control_prediction_s=parameter(self,'guard_pursuit_control_prediction_s',0.)) if parameter(self,'guard_controller_preview',False) else None
        self.guard_envelope=VehicleEnvelope(**{k:getattr(self.cfg,k) for k in
            ('front','rear','half_width','wheelbase','max_steer_deg','steering_command_limit','continuous_polygon_sweep')})
        self.guard_feedback=None;self.guard_feedback_rx=0.
        self.create_subscription(String,'/safety/status',self.on_guard_feedback,1,callback_group=self.input_group)
        self.output=self.create_publisher(LocalPlan,'/planning/local_plan',1)
        self.active_pub=self.create_publisher(RosPath,'/planning/local_path',1)
        self.control_occupancy=self.create_publisher(TrackedObstacles,'/planning/control_obstacles',1)
        self.selection_pub=self.create_publisher(String,'/planning/selection_status',1)
        self.alignment_pub=self.create_publisher(String,'/planning/steering_alignment',1)
        self.selection_log_period=parameter(self,'selection_log_period_s',2.)
        if not math.isfinite(self.selection_log_period) or self.selection_log_period<=0:
            raise ValueError('Invalid selection log period')
        self.selection_last_log=0.;self.selection_previous_path='NONE'
        seed_path=parameter(self,'global_curve_seed_path','')
        self.global_seed_path=Path(seed_path).expanduser() if seed_path else None
        self.global_seed_write_period=parameter(self,'global_curve_seed_write_period_s',1.)
        if not math.isfinite(self.global_seed_write_period) or self.global_seed_write_period<=0:
            raise ValueError('Invalid global geometry seed write period')
        self.global_seed_map_digest=(hashlib.sha256(json.dumps(self.map_rows,sort_keys=True,
            separators=(',',':'),allow_nan=False).encode()).hexdigest() if self.global_seed_path is not None else None)
        self.global_seed_context=None;self.global_seed_status='DISABLED' if self.global_seed_path is None else 'WAIT_ROUTE'
        self.global_seed_last_save=0.
        self.global_seed_writer=None;self.global_seed_save=None
        self.committed_reference_enabled=parameter(self,'committed_reference_enabled',False)
        # Build a new committed (merge) reference in the background and keep driving the current
        # reference/selector until it is ready, then switch (2026-12-17: the in-tick rebuild took
        # 1.0-2.2 s at every highway merge, no plan was published and the car braked).
        self.committed_reference_async=parameter(self,'committed_reference_async',False)
        self.reference_pool=(ThreadPoolExecutor(max_workers=1,thread_name_prefix='committed_reference')
            if self.committed_reference_async else None)
        self.reference_job=None;self.reference_mismatch=None;self._last_reference_build_ms=0.
        # 2026-12-17: the thread above still shared the GIL; the merged road (the only slow part,
        # decode/selector/junctions are ~12 ms) is built in a spawn worker process instead.
        self.committed_reference_process=bool(self.committed_reference_async
            and parameter(self,'committed_reference_process',False) and self.map_rows)
        self.road_process_pool=None
        if self.committed_reference_process:self._start_road_process()
        self.avoidance_global_replan_enabled=parameter(self,'avoidance_global_replan_enabled',False)
        self.avoidance_obstacle_end_rejoin_enabled=parameter(self,'avoidance_obstacle_end_rejoin_enabled',False)
        self.immediate_obstructed_path_switch_enabled=parameter(self,'immediate_obstructed_path_switch_enabled',False)
        # Only true when the executor re-extends plain global windows /
        # re-cuts lead-follow prefixes on live inputs (lattice_follow.yaml).
        self.executor_owns_global_window=parameter(self,'executor_owns_global_window',False)
        self.executor_owns_follow_prefix=parameter(self,'executor_owns_follow_prefix',False)
        self.avoidance_lane_only_margin_m=parameter(self,'avoidance_lane_only_margin_m',-1.)
        self.reference_inbox=ReferenceInbox();self.reference_revision=0;self.reference_id=None
        self.reference_update_reason='ORIGINAL_ROUTE'
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.active_reference_pub=self.create_publisher(RosPath,'/planning/active_global_reference',latch)
        self.reference_status_pub=self.create_publisher(String,'/planning/committed_reference_planner_status',latch)
        if self.committed_reference_enabled:
            self.create_subscription(String,'/planning/committed_reference',self.reference_inbox.put,latch,
                callback_group=self.input_group)
        self.get_logger().info('Executable global/local route planning: command output is ONLY path_tracker -> command bridge')

    def tick(self):
        self.drain_inputs()
        self.consume_committed_reference()
        if not self.road_speed.enabled:return super().tick()
        self.cfg.cruise_mps=self.road_speed.speed(self.state)/3.6
        self.cfg.highway_mode=self.road_speed.highway
        self.cfg.step=.5 if self.road_speed.highway else self.normal_sampling[0]
        if self.road_speed.highway:
            self.cfg.maximum_horizon_m=450.
            self.cfg.minimum_horizon_m=450.
        else:
            v_now=abs(float(self.state.twist.linear.x)) if self.state is not None else 0.
            min_h=min(self.normal_sampling[2],max(24.,min(34.,20.+v_now*1.2)))
            max_h=min(self.normal_sampling[1],max(min_h+4.,min(52.,28.+v_now*1.8)))
            self.cfg.minimum_horizon_m=min_h
            self.cfg.maximum_horizon_m=max(min_h,max_h)
        if self.selector is not None:
            for field in ('cruise_mps','highway_mode','step','maximum_horizon_m','minimum_horizon_m'):
                setattr(self.selector.cfg,field,getattr(self.cfg,field))
        super().tick()

    def reference_status(self,state,plan=None,reason=None):
        data=dict(state=state,route=route_key(self.route)if self.route else None,
            reference_id=self.reference_id,generation=self.reference_revision,
            stamp=self.get_clock().now().nanoseconds/1e9,reason=reason)
        if plan is not None:data['plan_stamp']=[plan.header.stamp.sec,plan.header.stamp.nanosec]
        self.reference_status_pub.publish(String(data=json.dumps(data,allow_nan=False)))

    def publish_active_reference(self):
        path=RosPath();path.header.frame_id=self.frame;path.header.stamp=self.get_clock().now().to_msg()
        if self.reference is not None:
            yaw=np.unwrap(np.arctan2(np.gradient(self.reference[:,1]),np.gradient(self.reference[:,0])))
            for xy,angle in zip(self.reference,yaw):
                p=PoseStamped();p.header=path.header;p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1])
                p.pose.orientation.z=math.sin(angle/2);p.pose.orientation.w=math.cos(angle/2);path.poses.append(p)
        self.active_reference_pub.publish(path)

    def _start_road_process(self):
        self.road_process_pool=ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'),
            initializer=road_worker_init,initargs=(self.map_rows,))
        self.road_process_pool.submit(road_worker_ready)   # spawn + imports now, not at the first merge

    def _consume_committed_reference_process(self):
        """Decode now (~10 ms); build a missing merged road in the worker process; switch when ready."""
        job=self.reference_job
        if job is not None:
            raw,route,data,future,rkey,t_submit=job
            if route is not self.route:
                future.cancel();self.reference_job=None;return
            if not future.done():return          # keep following the current reference meanwhile
            self.reference_job=None;t0=time.monotonic()
            try:
                road=future.result()
            except RuntimeError as error:        # BrokenProcessPool: restart; the packet stays queued
                self.reference_update_reason='ROAD_WORKER: '+str(error)
                self.road_process_pool.shutdown(wait=False,cancel_futures=True);self._start_road_process();return
            except ValueError as error:
                self.reference_update_reason=str(error);self.reference_status('REJECTED',reason=str(error))
                self.reference_inbox.discard(raw);return
            self._road_cache()[rkey]=road
            try:
                if data['generation']>self.reference_revision:
                    replacement=self.new_selector(data['xy'],road)
                    replacement.configure_junction_merges(self.map_rows,tuple(data['links']))
                    self._apply_committed_reference(data,replacement)
            finally:
                self._last_committed_reference_ms=round((time.monotonic()-t0)*1000.,2)
                self._last_reference_build_ms=round((time.monotonic()-t_submit)*1000.,2)
            self.reference_inbox.discard(raw);return
        raw=self.reference_inbox.peek()
        if raw is None or self.reference_mismatch==(raw,self.route):return
        self.reference_mismatch=None;t0=time.monotonic()
        try:
            data=decode_reference(raw,self.route,self.selector.road,self.cfg,self.get_clock().now().nanoseconds/1e9,
                minimum_stamp=self.pose_recovery_stamp or 0.)
            if data['generation']<=self.reference_revision:
                self.reference_inbox.discard(raw);return
            new_road=self.selector.road
            if not data['merge_key'].startswith('avoidance:') and self.map_rows:
                merged_links=list(dict.fromkeys(list(self.route_links)+list(data['links'])))
                if set(merged_links)!=set(self.route_links):
                    rkey=(frozenset(merged_links),bool(self.allow_adjacent),bool(self.road_geometry_cache_enabled))
                    new_road=self._road_cache().get(rkey)
                    if new_road is None:
                        self.reference_job=(raw,self.route,data,self.road_process_pool.submit(build_road_in_worker,
                            merged_links,self.allow_adjacent,self.road_geometry_cache_enabled),rkey,t0)
                        return
            replacement=self.new_selector(data['xy'],new_road)
            replacement.configure_junction_merges(self.map_rows,tuple(data['links']))
            self._apply_committed_reference(data,replacement)
        except ValueError as error:
            if str(error)=='REFERENCE_ROUTE_MISMATCH':
                self.reference_mismatch=(raw,self.route);return
            self.reference_update_reason=str(error);self.reference_status('REJECTED',reason=str(error))
        finally:
            self._last_committed_reference_ms=round((time.monotonic()-t0)*1000.,2)
        self.reference_inbox.discard(raw)

    def _road_cache(self):
        cache=getattr(self,'_merged_road_cache',None)
        if cache is None:cache=self._merged_road_cache={}
        return cache

    def _build_committed_reference(self,raw,route,road,now,minimum_stamp,route_links,revision):
        """Decode + new road + new selector for a reference. Touches no live planner state."""
        t0=time.monotonic()
        data=decode_reference(raw,route,road,self.cfg,now,minimum_stamp=minimum_stamp)
        if data['generation']<=revision:return data,None,(time.monotonic()-t0)*1000.
        new_road=road
        if not data['merge_key'].startswith('avoidance:') and self.map_rows:
            merged_links=list(dict.fromkeys(list(route_links)+list(data['links'])))
            if set(merged_links)!=set(route_links):
                cache=getattr(self,'_merged_road_cache',None)
                if cache is None:cache=self._merged_road_cache={}
                rkey=(frozenset(merged_links),bool(self.allow_adjacent),bool(self.road_geometry_cache_enabled))
                if rkey not in cache:
                    cache[rkey]=LatticeRoad(self.map_rows,merged_links,self.allow_adjacent,
                        cache_static_geometry=self.road_geometry_cache_enabled)
                new_road=cache[rkey]
        replacement=self.new_selector(data['xy'],new_road)
        replacement.configure_junction_merges(self.map_rows,tuple(data['links']))
        return data,replacement,(time.monotonic()-t0)*1000.

    def _apply_committed_reference(self,data,replacement):
        if self.selector.turn_job is not None:self.selector.turn_job.close()
        if self.selector.smooth_return_job is not None:self.selector.smooth_return_job.close()
        if self.return_monitor is not None:self.return_monitor.clear()
        self.reference=data['xy'];self.route_links=tuple(data['links']);self.selector=replacement
        self.previous=None;self.progress=None;self.last_pose=None;self.selection_context=None
        self.global_seed_context=None
        self.reference_revision=data['generation'];self.reference_id=data['id']
        self.reference_update_reason=('COMMITTED_AVOIDANCE_REFERENCE' if data['merge_key'].startswith('avoidance:')
            else 'COMMITTED_MERGE_REFERENCE')
        self.publish_active_reference();self.reference_status('APPLIED')

    def _consume_committed_reference_async(self):
        job=self.reference_job
        if job is not None:
            raw,route,future=job
            if route is not self.route:
                future.cancel();self.reference_job=None;return
            if not future.done():return          # keep following the current reference meanwhile
            self.reference_job=None;t0=time.monotonic()
            try:
                data,replacement,build_ms=future.result();self._last_reference_build_ms=round(build_ms,2)
                if replacement is not None and data['generation']>self.reference_revision:
                    self._apply_committed_reference(data,replacement)
            except ValueError as error:
                if str(error)=='REFERENCE_ROUTE_MISMATCH':
                    self.reference_mismatch=(raw,route);return
                self.reference_update_reason=str(error);self.reference_status('REJECTED',reason=str(error))
            finally:
                self._last_committed_reference_ms=round((time.monotonic()-t0)*1000.,2)
            self.reference_inbox.discard(raw);return
        raw=self.reference_inbox.peek()
        if raw is None or self.reference_mismatch==(raw,self.route):return
        self.reference_mismatch=None
        self.reference_job=(raw,self.route,self.reference_pool.submit(self._build_committed_reference,
            raw,self.route,self.selector.road,self.get_clock().now().nanoseconds/1e9,
            self.pose_recovery_stamp or 0.,tuple(self.route_links),self.reference_revision))

    def consume_committed_reference(self):
        self._last_committed_reference_ms=0.
        if not self.committed_reference_enabled or self.route is None or self.selector is None:return
        if getattr(self,'committed_reference_process',False):
            self._last_reference_build_ms=0.;return self._consume_committed_reference_process()
        if getattr(self,'committed_reference_async',False):
            self._last_reference_build_ms=0.;return self._consume_committed_reference_async()
        raw=self.reference_inbox.peek()
        if raw is None:return
        t0=time.monotonic()
        try:
            data=decode_reference(raw,self.route,self.selector.road,self.cfg,
                self.get_clock().now().nanoseconds/1e9,minimum_stamp=self.pose_recovery_stamp or 0.)
            if data['generation']<=self.reference_revision:
                self.reference_inbox.discard(raw);return
            new_road=self.selector.road
            if not data['merge_key'].startswith('avoidance:') and self.map_rows:
                merged_links=list(dict.fromkeys(list(self.route_links)+list(data['links'])))
                if set(merged_links)!=set(self.route_links):
                    cache=getattr(self,'_merged_road_cache',None)
                    if cache is None:cache=self._merged_road_cache={}
                    rkey=(frozenset(merged_links),bool(self.allow_adjacent),bool(self.road_geometry_cache_enabled))
                    if rkey not in cache:
                        cache[rkey]=LatticeRoad(self.map_rows,merged_links,self.allow_adjacent,
                            cache_static_geometry=self.road_geometry_cache_enabled)
                    new_road=cache[rkey]
            replacement=self.new_selector(data['xy'],new_road)
            if self.selector.turn_job is not None:self.selector.turn_job.close()
            if self.selector.smooth_return_job is not None:self.selector.smooth_return_job.close()
            if self.return_monitor is not None:self.return_monitor.clear()
            self.reference=data['xy'];self.route_links=tuple(data['links']);self.selector=replacement
            self.selector.configure_junction_merges(self.map_rows,self.route_links)
            self.previous=None;self.progress=None;self.last_pose=None;self.selection_context=None
            self.global_seed_context=None
            self.reference_revision=data['generation'];self.reference_id=data['id']
            self.reference_update_reason=('COMMITTED_AVOIDANCE_REFERENCE' if data['merge_key'].startswith('avoidance:')
                else 'COMMITTED_MERGE_REFERENCE')
            self.publish_active_reference();self.reference_status('APPLIED')
        except ValueError as error:
            if str(error)=='REFERENCE_ROUTE_MISMATCH':return
            self.reference_update_reason=str(error);self.reference_status('REJECTED',reason=str(error))
        finally:
            self._last_committed_reference_ms=round((time.monotonic()-t0)*1000.,2)
        self.reference_inbox.discard(raw)

    def new_selector(self,reference,road):
        selector=LocalRouteSelector(reference,road,self.cfg,self.maneuver_speed,self.turn_settings,self.maneuver_settings,
            self.turn_executor,(self.guard_preview_settings.reaction_s+self.obstacle_timeout,self.guard_preview_settings.planning_deceleration),
            fixed_cruise_speed=self.cfg.fixed_cruise_speed,enable_global_geometry_seed=self.global_seed_path is not None,
            avoidance_distance_enabled=self.avoidance_distance_enabled,avoidance_trigger_min_m=self.avoidance_trigger_min_m,
            prioritize_global_return=self.prioritize_global_return,smooth_avoidance_enabled=self.smooth_avoidance_enabled,
            swept_rejoin_enabled=self.swept_rejoin_enabled,early_avoidance_search_enabled=self.early_avoidance_search_enabled,
            cruise_lane_change_enabled=self.cruise_lane_change_enabled,continuous_return_enabled=self.continuous_return_enabled,
            immediate_safe_return_enabled=self.immediate_safe_return_enabled,obstacle_follow_gap_m=self.obstacle_follow_gap_m,
            return_executor=self.return_executor)
        selector.external_return_confirmation=self.return_monitor
        selector.avoidance_global_replan_enabled=self.avoidance_global_replan_enabled
        selector.avoidance_obstacle_end_rejoin_enabled=self.avoidance_obstacle_end_rejoin_enabled
        selector.immediate_obstructed_path_switch_enabled=self.immediate_obstructed_path_switch_enabled
        selector.executor_owns_global_window=getattr(self,'executor_owns_global_window',False)
        selector.executor_owns_follow_prefix=getattr(self,'executor_owns_follow_prefix',False)
        lane_margin=getattr(self,'avoidance_lane_only_margin_m',-1.)
        selector.avoidance_lane_only_margin_m=lane_margin if lane_margin>=0. else None
        selector.configure_junction_merges(self.map_rows,self.route_links)
        if self.avoidance_global_replan_enabled:
            rows={r['idx']:r for r in self.map_rows}
            selector.avoidance_lane_change_check=lambda path:completed_lane_change(rows,selector.reference,
                np.r_[path['xy'][-1],path['yaw'][-1],0.],road.allowed_links)is not None
        return selector

    def choose_reference(self,pose,horizon):
        reference,links,source,progress,metadata=super().choose_reference(pose,horizon)
        if self.reference_id is not None and source=='GLOBAL_PATH':
            metadata=dict(metadata,basis=self.reference_update_reason,reference_id=self.reference_id,
                generation=self.reference_revision)
        return reference,links,source,progress,metadata

    def on_guard_feedback(self,msg):
        try:
            feedback=json.loads(msg.data)
            if not isinstance(feedback,dict):raise ValueError('Invalid guard feedback')
            self.guard_feedback=feedback;self.guard_feedback_rx=time.monotonic()
        except (ValueError,TypeError):self.guard_feedback=None

    def measured_guard_curvature(self,now,map_id):
        feedback=self.guard_feedback
        # The guardian deliberately substitutes zero below 0.5m/s; that value
        # is not an observed curvature error to carry into future turns.
        if (self.state is None or abs(self.state.twist.linear.x)<=.5 or feedback is None
                or time.monotonic()-self.guard_feedback_rx>self.state_timeout):return None
        stamp=feedback.get('stamp_s');state_stamp=feedback.get('state_stamp_s');k=feedback.get('measured_curvature')
        values=(stamp,state_stamp,k)
        if (feedback.get('input_valid') is not True or type(feedback.get('map_id')) is not int or feedback.get('map_id')!=map_id
                or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values)
                or not 0<=now-stamp<=self.state_timeout or not 0<=now-state_stamp<=self.state_timeout):return None
        return float(k)

    def commanded_guard_curvature(self,now,map_id):
        feedback=self.guard_feedback
        if (feedback is None or time.monotonic()-self.guard_feedback_rx>self.state_timeout
                or feedback.get('input_valid') is not True or type(feedback.get('map_id')) is not int or feedback.get('map_id')!=map_id
                or type(feedback.get('sent_map_id')) is not int or feedback.get('sent_map_id')!=map_id):return None
        values=[feedback.get(k) for k in ('stamp_s','state_stamp_s','sent_curvature','sent_stamp_s')]
        if (not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values)
                or not 0<=now-values[0]<=self.state_timeout or not 0<=now-values[1]<=self.state_timeout
                or not 0<values[3]<=now):return None
        return float(values[2])

    def on_state(self,msg):
        now=self.get_clock().now().nanoseconds/1e9
        previous=self.state
        if (previous is not None and previous.status==previous.VALID and stamp_seconds(previous.header.stamp)<=now+self.state_timeout
                and msg.map_id==previous.map_id and msg.header.frame_id==previous.header.frame_id
                and stamp_seconds(msg.header.stamp)<stamp_seconds(previous.header.stamp)):
            return  # A delayed packet must not roll the frozen planning state back.
        if (stamp_seconds(msg.header.stamp)<=now+self.state_timeout
                and telemetry_repositioned(self.telemetry_state,msg,self.cfg.cruise_mps)):
            # A discontinuity invalidates pose-dependent proposals, not the
            # user's immutable destination route or its waypoint order.
            if self.route is not None:self.on_route(self.route)
            self.previous=None;self.progress=None;self.last_pose=None;self.selection_context=None
            self.raw=None;self.objects=None;self.effective_obstacle_stamp=None;self.scan_buffer.clear()
            self.pose_recovery_stamp=stamp_seconds(msg.header.stamp)
            self.get_logger().warning('Pose changed: destination route retained; refreshing local plan')
        if (msg.status==msg.VALID and stamp_seconds(msg.header.stamp)<=now+self.state_timeout
                and (self.telemetry_state is None or stamp_seconds(self.telemetry_state.header.stamp)>now+self.state_timeout
                     or stamp_seconds(msg.header.stamp)>stamp_seconds(self.telemetry_state.header.stamp))):
            self.telemetry_state=msg
        super().on_state(msg)

    def obstacle_snapshot(self,now):
        objects,source,warning=super().obstacle_snapshot(now)
        barrier=getattr(self,'pose_recovery_stamp',None)
        if barrier is not None and stamp_seconds(self.effective_obstacle_stamp)<barrier:
            raise ValueError('WAIT_FRESH_OCCUPANCY_AFTER_POSE_CHANGE')
        return ([] if skip_sim_objects(self.state) else objects),source,warning

    def on_return_state(self,msg):self.fast_return_state=(msg,time.monotonic())

    def on_return_objects(self,msg):self.fast_return_objects=(msg,time.monotonic())

    def confirm_return_scan(self):
        now=self.get_clock().now().nanoseconds/1e9
        try:
            if self.fast_return_state is None or self.fast_return_objects is None:raise ValueError('Missing inputs')
            state,received=self.fast_return_state;occupancy,seen=self.fast_return_objects
            pose=np.asarray(fresh_state(self,state,received,self.frame))
            if receive_expired(self,seen):raise ValueError('Stale occupancy')
            objects,key=decode_occupancy(occupancy,now,self.frame,state.map_id,age_limit(self))
            owner=self.return_monitor.owner
            if owner is not self.selector or self.route is None or state.map_id!=self.route.map_id:
                raise ValueError('Return route changed')
            self.return_monitor.observe(pose,objects,now,key)
        except (ValueError,KeyError,IndexError):self.return_monitor.invalidate(now)

    def on_route(self,msg):
        self.reference_revision=0;self.reference_id=None;self.reference_update_reason='ORIGINAL_ROUTE'
        self.reference_job=None;self.reference_mismatch=None   # a pending build belongs to the old route
        self.pose_recovery_stamp=None
        if getattr(self,'return_monitor',None) is not None:self.return_monitor.clear()
        previous_seed=None
        if (self.global_seed_path is not None and self.selector is not None
                and self.selector.mode=='FOLLOW_GLOBAL' and self.selector.active is not None
                and self.selector.active.get('global_follow') and self.global_seed_context is not None):
            previous_seed=dict(context=self.global_seed_context,xy=self.selector.active['xy'].copy(),
                               yaw=self.selector.active['yaw'].copy())
        if self.selector is not None and self.selector.turn_job is not None:self.selector.turn_job.close()
        if self.selector is not None and self.selector.smooth_return_job is not None:self.selector.smooth_return_job.close()
        super().on_route(msg);self.selector=None
        self.selection_previous_path='NONE'
        self.global_seed_context=None
        if self.reference is not None:
            try:
                road=LatticeRoad(self.map_rows,self.route_links,self.allow_adjacent,
                                 cache_static_geometry=self.road_geometry_cache_enabled)
                self.selector=self.new_selector(self.reference,road)
            except (ValueError,KeyError) as error:self.route_error='Road geometry: '+str(error)
            if self.selector is not None and self.global_seed_path is not None:
                try:
                    self.global_seed_context=make_context(self.frame,int(msg.map_id),self.global_seed_map_digest,
                        self.reference,route_links=list(msg.link_ids))
                    if previous_seed is not None and contexts_match(previous_seed['context'],self.global_seed_context):
                        seed=previous_seed;self.global_seed_status='MEMORY_GEOMETRY_ONLY'
                    else:seed,self.global_seed_status=load_seed(self.global_seed_path,self.global_seed_context)
                    if seed is not None:self.selector.set_global_geometry_seed(seed,self.global_seed_context)
                except (ValueError,TypeError,KeyError,OSError) as error:
                    self.global_seed_status='SEED_IGNORED: '+str(error)
        self.publish_active_reference()

    def save_global_geometry_seed(self,execution,msg):
        """Save only timeless geometry, after the checked path was published.

        A cache write never grants driving permission or releases a stop. On
        reuse, the new route and newest inputs must independently validate it.
        """
        if self.global_seed_save is not None and self.global_seed_save.done():
            try:
                self.global_seed_save.result()
                self.global_seed_status='GLOBAL_GEOMETRY_SAVED_WITHOUT_SENSOR_DATA'
            except (OSError,ValueError,TypeError,KeyError) as error:
                reason='SEED_SAVE_FAILED: '+str(error)
                if self.global_seed_status!=reason:self.get_logger().warning(reason)
                self.global_seed_status=reason
            self.global_seed_save=None
        if (self.global_seed_path is None or self.global_seed_context is None or self.global_seed_save is not None
                or not msg.valid or msg.blocked or execution['state']!='FOLLOW_GLOBAL'
                or execution['path'] is None or not execution['path'].get('global_follow') or execution['path'].get('braking_prefix')
                or time.monotonic()-self.global_seed_last_save<self.global_seed_write_period):return
        self.global_seed_last_save=time.monotonic()
        if self.global_seed_writer is None:
            self.global_seed_writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='global_geometry_cache')
        geometry=dict(xy=execution['path']['xy'].copy(),yaw=execution['path']['yaw'].copy())
        self.global_seed_save=self.global_seed_writer.submit(save_seed,self.global_seed_path,geometry,deepcopy(self.global_seed_context))
        self.global_seed_status='GLOBAL_GEOMETRY_SAVE_PENDING'

    def apply_tracking_speed_profile(self,execution):
        # Fixed cruise keeps the conservative Stage1 motion forecasts. The
        # executable speed may still anticipate bends using the existing
        # distance-based policy, independently of advisory candidate colors.
        if not self.tracking_curvature_speed_profile or execution['path'] is None:return None
        if getattr(self,'road_angle_speed_profile',False) and execution['state']=='FOLLOW_GLOBAL':return None
        before=execution['speed_mps']
        is_hw=bool(getattr(getattr(self,'road_speed',None),'highway',False) or getattr(self.cfg,'highway_mode',False))
        eff_lat_accel=max(self.tracking_lateral_acceleration,2.8) if is_hw else self.tracking_lateral_acceleration
        pxy=np.asarray(execution['path']['xy'],float)
        if is_hw and len(pxy)>=7:
            parc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pxy,axis=0),axis=1))]
            if parc[-1]>16.:
                offsets_s=np.linspace(-9.,9.,13)
                weights=np.exp(-.5*(offsets_s/4.5)**2);weights/=weights.sum()
                s_grid=np.clip(parc[:,None]+offsets_s[None,:],0.,parc[-1])
                pxy=np.column_stack([np.interp(s_grid,parc,pxy[:,0])@weights,
                                     np.interp(s_grid,parc,pxy[:,1])@weights])
        cap=route_speed_limit(pxy,self.cfg.cruise_mps*3.6,
            execution['terminal'],deceleration=self.guard_preview_settings.planning_deceleration,
            lateral_acceleration=eff_lat_accel,front_buffer=self.cfg.front,
            fixed_cruise_speed=False)/3.6
        execution['speed_mps']=min(before,cap)
        return dict(enabled=True,source='HIGHWAY_SMOOTH_CURVATURE_PROFILE' if is_hw else 'EXISTING_DISTANCE_BASED_CURVATURE_PROFILE',
            before_mps=before,limit_mps=cap,target_mps=execution['speed_mps'],
            lateral_acceleration_mps2=eff_lat_accel,
            deceleration_mps2=self.guard_preview_settings.planning_deceleration)

    def retain_checked_collision_prefix(self,execution,path,pose,objects):
        if not getattr(self,'collision_prefix_enabled',False):return None
        forward,forward_evidence=checked_forward_remainder(path,pose,objects,self.cfg,self.selector.validate)
        execution['forward_remainder']=forward_evidence
        if forward is not None:
            execution['reason']='CHECKED_FORWARD_REMAINDER: discard proven past-only hit after checked current entry'
            return forward
        prefix,speed,evidence=checked_collision_prefix(path,pose,objects,self.cfg,
            self.selector.validate,self.selector.finite_prefix_speed,execution['speed_mps'],
            allow_prediction=getattr(self,'obstacle_follow_gap_m',0.)>0)
        execution['collision_prefix']=evidence
        if prefix is not None:
            execution.update(speed_mps=speed,terminal=False,
                reason='CHECKED_COLLISION_PREFIX: follow validated braking remainder while replanning')
        return prefix

    def match_executor_curvature(self,execution,path):
        """Publish only curvature the executor's recheck will accept.

        The executor derives its curvature policy from the wire status alone.
        A curve the selector validated under the route (physical steering)
        limit, but labelled FOLLOW_LOCAL, would be rejected there with
        STEERING_LIMIT on every tick while the selector keeps holding it.
        Label such a curve RETURN_GLOBAL on the wire (same route limit the
        selector used); otherwise drop the held curve so a fresh search runs.
        """
        execution.pop('wire_state',None)
        state=execution['state'];status=path_status(state,path)
        if bounded_curvature(path['xy'],path['yaw'],self.selector.executor_curvature_limit(status)):return
        audit=dict(published_state=state,status=status)
        if state=='FOLLOW_LOCAL':
            alt=path_status('RETURN_GLOBAL',path)
            if bounded_curvature(path['xy'],path['yaw'],self.selector.executor_curvature_limit(alt)):
                execution['wire_state']='RETURN_GLOBAL';audit.update(wire_status=alt,action='RELABEL')
                execution['executor_curvature_match']=audit
                self.get_logger().info('EXECUTOR_CURVATURE_MATCH %s'%json.dumps(audit),throttle_duration_sec=1.)
                return
        self.selector.active=None
        execution['executor_curvature_match']=dict(audit,action='DROP_HELD')
        self.get_logger().warning('EXECUTOR_CURVATURE_MATCH %s'%json.dumps(execution['executor_curvature_match']),throttle_duration_sec=1.)
        raise ValueError('LATEST_INPUT_RECHECK: EXECUTOR_STEERING_LIMIT')

    def revalidate_after_preview(self,execution,planned_route):
        """Authorize the same world curve using inputs received during preview.

        This never repeats path selection or preview. The preview remains an
        advisory cap on its original snapshot; fresh full checks and the live
        guardian authorize the current scene independently.
        """
        self.drain_inputs()
        if self.route is not planned_route or self.selector is None:
            raise ValueError('ROUTE_CHANGED_DURING_CALCULATION')
        now=self.get_clock().now().nanoseconds/1e9
        pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
        if self.state.map_id!=self.route.map_id:raise ValueError('VEHICLE_MAP_CHANGED_DURING_PREVIEW')
        objects,source,_=self.obstacle_snapshot(now)
        z=self.state.pose.position.z
        objects=self.filter_height_objects(objects,pose,z)
        occupancy=occupancy_message(objects,self.effective_obstacle_stamp,self.frame,self.state.map_id,now)
        checked,_=decode_occupancy(occupancy,now,self.frame,self.state.map_id,age_limit(self,self.obstacle_timeout))
        if checked:checked=prepare_static_obstacles(checked)
        path=execution['path'];i=int(np.argmin(np.linalg.norm(path['xy']-pose[:2],axis=1)))
        path=dict(path,xy=path['xy'][max(0,i-1):],yaw=path['yaw'][max(0,i-1):])
        valid,why=self.selector.validate(path,pose,checked)
        if not valid:
            if why=='ENTRY_MISMATCH':
                reanchored=self.selector.reanchor_local_path(execution['path'],pose,checked)
                if reanchored is not None:
                    path=reanchored;self.selector.active=reanchored;valid=True
            elif why=='FULL_BODY_COLLISION':
                prefix=self.retain_checked_collision_prefix(execution,path,pose,checked)
                if prefix is not None:
                    path=prefix;valid=True
            if not valid:raise ValueError('POST_PREVIEW_RECHECK: '+why)
        execution['path']=path
        self.match_executor_curvature(execution,path)
        if path.get('window_limited'):
            execution['speed_mps']=self.selector.window_speed(path,pose,execution['speed_mps'],execution['state'],execution['terminal'])
            if execution['speed_mps']<=1e-6:raise ValueError('FINITE_PATH_BRAKING_LIMIT')
        return occupancy,source

    def publish(self,result,stamp,objects,road_check,error=None):
        execution_started=time.monotonic()
        planned_route=self.route
        # Preserve stage1 classification before the execution adapter replaces
        # a selected display slot with its independently checked world curve.
        advisory=[dict(index=p['index'],state=p['state'],transition_m=p.get('transition_m'),
            first_collision_distance_m=p.get('first_collision_distance_m'),
            blocking_obstacle_ids=list(p['blocking_obstacle_ids'])) for p in result.get('paths',[])] if result is not None else []
        if result is not None:result['advisory_candidates']=advisory
        msg=LocalPlan();msg.header.frame_id=self.frame;msg.header.stamp=stamp
        if self.route is not None:msg.route_header=self.route.header;msg.map_id=self.route.map_id
        if self.effective_obstacle_stamp is not None:msg.obstacle_stamp=self.effective_obstacle_stamp
        execution=dict(path=None,state='STOPPED',reason=error or 'WAIT_VALID_GLOBAL_PATH',speed_mps=0.,terminal=False)
        occupancy=TrackedObstacles();occupancy.header=msg.header;occupancy.map_id=self.state.map_id if self.state else -1
        finished=False;active=RosPath();active.header=msg.header
        preview_geometry=None;preview=None
        try:
            self.drain_inputs()
            if self.route is not planned_route:raise ValueError('ROUTE_CHANGED_DURING_CALCULATION')
            now=self.get_clock().now().nanoseconds/1e9
            pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
            # Classification may have aged during Stage1 geometry work even
            # though new observations arrived in the mailbox. Keep its color
            # evidence frozen; choose/authorize the executable curve on the
            # freshly drained scene rather than rejecting the old snapshot
            # before the existing latest-input checks can run.
            selection_objects,selection_source,_=self.obstacle_snapshot(now)
            z=self.state.pose.position.z
            selection_objects=self.filter_height_objects(selection_objects,pose,z)
            occupancy=occupancy_message(selection_objects,self.effective_obstacle_stamp,self.frame,self.state.map_id,now)
            checked,key=decode_occupancy(occupancy,now,self.frame,self.state.map_id,age_limit(self,self.obstacle_timeout))
            # Keep original sensor IDs in planning/debug, even though transport
            # IDs are unique indices for the guardian's serialization contract.
            for decoded,original in zip(checked,selection_objects):decoded['id']=original.get('id',decoded['id'])
            if checked:checked=prepare_static_obstacles(checked)
            if self.route is None or self.selector is None or self.route.map_id!=self.state.map_id:raise ValueError(self.route_error or 'WAIT_VALID_GLOBAL_PATH')
            if np.linalg.norm(self.selector.reference[-1]-pose[:2])<.65:
                finished=True;execution.update(state='FINISHED',reason='Destination reached',terminal=True)
            elif result is None or not result.get('input_valid') or result['reference']['source']!='GLOBAL_PATH':raise ValueError(error or 'VALID_GLOBAL_REFERENCE_REQUIRED')
            else:
                selection_state_stamp=stamp_seconds(self.state.header.stamp)
                selection_obstacle_stamp=stamp_seconds(self.effective_obstacle_stamp)
                result['selection_input_source']=selection_source
                tracked_threats=None
                if (self.objects is not None and getattr(self.objects,'valid',False)
                        and not receive_expired(self,self.objects_rx,self.obstacle_timeout)):
                    try:
                        tracked_threats,_=decode_occupancy(self.objects,now,self.frame,self.state.map_id,
                            age_limit(self,self.obstacle_timeout))
                    except ValueError:
                        tracked_threats=None
                self.selector.threat_objects=[] if skip_sim_objects(self.state) else tracked_threats
                selector_started=time.monotonic()
                execution=self.selector.update(result,pose,checked,now,key)
                result['geometry_selection_ms']=(time.monotonic()-selector_started)*1000.
                if execution.get('reason')=='ALL_CANDIDATES_OBSTRUCTED':
                    self.get_logger().warning('ALL_CANDIDATES_OBSTRUCTED ego=(%.1f,%.1f,%.1fm/s) blockers=%s'%(
                        pose[0],pose[1],pose[3],json.dumps(execution.get('blockers'))),throttle_duration_sec=1.)
                if result.get('global_path_safety') is not None:
                    result['global_path_safety'].update(input_state_stamp_s=selection_state_stamp,
                        input_obstacle_stamp_s=selection_obstacle_stamp,evaluated_at_s=now)
            # The slow search used a frozen snapshot. Only execute after a
            # complete full-body/road/entry check against the newest inputs.
            self.drain_inputs()
            if self.route is not planned_route or self.selector is None:raise ValueError('ROUTE_CHANGED_DURING_CALCULATION')
            done=self.get_clock().now().to_msg();now=stamp_seconds(done)
            latest_pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
            latest_objects,latest_source,_=self.obstacle_snapshot(now)
            z=self.state.pose.position.z
            latest_objects=self.filter_height_objects(latest_objects,latest_pose,z)
            occupancy=occupancy_message(latest_objects,self.effective_obstacle_stamp,self.frame,self.state.map_id,now)
            checked,_=decode_occupancy(occupancy,now,self.frame,self.state.map_id,age_limit(self,self.obstacle_timeout))
            if checked:checked=prepare_static_obstacles(checked)
            if (self.objects is not None and getattr(self.objects,'valid',False)
                    and not receive_expired(self,self.objects_rx,self.obstacle_timeout)):
                try:
                    self.selector.threat_objects,_=decode_occupancy(self.objects,now,self.frame,self.state.map_id,
                        age_limit(self,self.obstacle_timeout))
                except ValueError:
                    pass
            if skip_sim_objects(self.state):self.selector.threat_objects=[]
            if execution['path'] is not None:
                p=execution['path'];i=int(np.argmin(np.linalg.norm(p['xy']-latest_pose[:2],axis=1)))
                p=dict(p,xy=p['xy'][max(0,i-1):],yaw=p['yaw'][max(0,i-1):])
                valid,why=self.selector.validate(p,latest_pose,checked)
                if not valid:
                    if why=='ENTRY_MISMATCH':
                        reanchored=self.selector.reanchor_local_path(execution['path'],latest_pose,checked)
                        if reanchored is not None:
                            p=reanchored;self.selector.active=reanchored;valid=True
                    elif why=='FULL_BODY_COLLISION':
                        prefix=self.retain_checked_collision_prefix(execution,p,latest_pose,checked)
                        if prefix is not None:p=prefix;valid=True
                    if not valid:raise ValueError('LATEST_INPUT_RECHECK: '+why)
                execution['path']=p
                self.match_executor_curvature(execution,p)
                if p.get('window_limited'):
                    execution['speed_mps']=self.selector.window_speed(p,latest_pose,execution['speed_mps'],execution['state'],execution['terminal'])
                    if execution['speed_mps']<=1e-6:raise ValueError('FINITE_PATH_BRAKING_LIMIT')
                profile=self.apply_tracking_speed_profile(execution)
                if result is not None and profile is not None:result['tracking_speed_profile']=profile
                if self.guard_preview_enabled and (not self.guard_preview_maneuvers_only or execution['state'] in ('FOLLOW_LOCAL','RETURN_GLOBAL')):
                    preview_now=self.get_clock().now().nanoseconds/1e9
                    preview_state_stamp=stamp_seconds(self.state.header.stamp)
                    preview_obstacle_stamp=stamp_seconds(self.effective_obstacle_stamp)
                    input_sensor_age=preview_now-preview_obstacle_stamp
                    modeled_sensor_age=max(input_sensor_age,self.guard_preview_sensor_age_reserve)
                    preview_geometry=(p['xy'].copy(),latest_pose.copy())
                    preview=guard_speed_preview(p['xy'],p['yaw'],latest_pose,checked,self.guard_envelope,
                        execution['speed_mps'],modeled_sensor_age,self.guard_preview_settings,
                        measured_curvature=self.measured_guard_curvature(preview_now,self.state.map_id),
                        pursuit_settings=self.pursuit_settings,
                        commanded_curvature=self.commanded_guard_curvature(preview_now,self.state.map_id) if self.pursuit_settings is not None else None)
                    execution['speed_mps']=min(execution['speed_mps'],preview['speed_limit_mps'])
                    preview.update(input_state_stamp_s=preview_state_stamp,input_obstacle_stamp_s=preview_obstacle_stamp,
                                   input_evaluated_at_s=preview_now,input_sensor_age_s=input_sensor_age,
                                   modeled_sensor_age_s=modeled_sensor_age,sensor_age_reserve_s=self.guard_preview_sensor_age_reserve)
                    if result is not None:result['guard_speed_preview']=preview
                    occupancy,latest_source=self.revalidate_after_preview(execution,planned_route)
                    p=execution['path']
                    latest_profile=self.apply_tracking_speed_profile(execution)
                    if result is not None and latest_profile is not None:result['tracking_speed_profile_rechecked']=latest_profile
                    preview.update(revalidated_state_stamp_s=stamp_seconds(self.state.header.stamp),
                                   revalidated_obstacle_stamp_s=stamp_seconds(self.effective_obstacle_stamp))
                    if result is not None:result['guard_preview_revalidated_latest_inputs']=True
                    if execution['speed_mps']<=1e-6:
                        # A proposal is not an executable path or permission to
                        # move. An explicit start must request braked alignment
                        # from the independent bridge, which rechecks occupancy.
                        if abs(latest_pose[3])<.05 and self.pursuit_settings is not None:
                            k=preview['nominal_curvature_at_vehicle']
                            aligned=guard_speed_preview(p['xy'],p['yaw'],latest_pose,checked,self.guard_envelope,
                                .6,modeled_sensor_age,self.guard_preview_settings,pursuit_settings=self.pursuit_settings,
                                commanded_curvature=k)
                            if aligned['speed_limit_mps']>.1:
                                self.alignment_pub.publish(String(data=json.dumps(dict(
                                    stamp=stamp_seconds(self.state.header.stamp),frame_id=self.frame,map_id=self.state.map_id,
                                    route_stamp=[self.route.header.stamp.sec,self.route.header.stamp.nanosec],
                                    pose=latest_pose[:3].tolist(),angle_rad=math.atan(k*self.cfg.wheelbase)))))
                        # A collision-free map curve can still be untrackable
                        # under the actual controller. Fit geometry rather than
                        # clearing the preview or relaxing the guardian.
                        if result is not None and p.get('global_follow') and not result.get('global_path_safety',{}).get('blocked',True):
                            requested=self.selector.request_controller_curve()
                            if result is not None:result['controller_curve_requested']=requested
                        raise ValueError('GUARD_PREVIEW_NO_BRAKING_SPACE')
                if result is not None:
                    index=result.get('selected_index')
                    if isinstance(index,int) and 0<=index<len(result['paths']):
                        result['paths'][index].update(xy=p['xy'],yaw=p['yaw'])
            msg.obstacle_stamp=self.effective_obstacle_stamp
            if result is not None:
                result['execution_obstacle_source']=latest_source
                result['execution_revalidated_latest_inputs']=True
            self.drain_inputs()
            if self.route is not planned_route or self.selector is None:
                raise ValueError('ROUTE_CHANGED_DURING_CALCULATION')
            done=self.get_clock().now().to_msg()
            if stamp_seconds(done)-stamp_seconds(self.state.header.stamp)>self.state_timeout or (age_stop_enabled(self) and stamp_seconds(done)-stamp_seconds(self.effective_obstacle_stamp)>self.obstacle_timeout):
                raise ValueError('INPUT_AGED_DURING_EXECUTION_CHECK')
            stamp=done;msg.header.stamp=done;active.header=msg.header
            msg.valid=True;msg.blocked=execution['path'] is None;msg.terminal=bool(execution['terminal']);msg.target_speed_mps=float(execution['speed_mps'])
            if execution['path'] is not None:
                p=execution['path'];active=self.path_message(p['xy'],p['yaw'],stamp);msg.poses=active.poses
        except (ValueError,TransformException) as failure:
            finished=False
            # Rejected-proposal occupancy barriers need the original stamp
            # actually used by the failed latest-input check, not its earlier
            # classification snapshot. No observation is made fresher here.
            if self.effective_obstacle_stamp is not None:msg.obstacle_stamp=self.effective_obstacle_stamp
            execution.update(path=None,state='STOPPED',reason=str(failure),speed_mps=0.);msg.valid=False;msg.blocked=True
        msg.status='FINISHED' if finished else ('BLOCKED: '+execution['reason'] if msg.blocked else path_status(execution.get('wire_state',execution['state']),execution['path']))
        if not occupancy.valid:occupancy.status=execution['reason']
        self.control_occupancy.publish(occupancy)
        moving_profile=None
        if msg.valid and not msg.blocked and msg.poses:
            try:
                moving_profile=guard_profile_payload(preview_geometry,preview,self.guard_preview_settings.planning_deceleration)
                xy=np.asarray([[p.pose.position.x,p.pose.position.y] for p in msg.poses],dtype='<f8')
                moving_profile.update(candidate_stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                        route_stamp_ns=msg.route_header.stamp.sec*10**9+msg.route_header.stamp.nanosec,
                        map_id=msg.map_id,frame_id=msg.header.frame_id,route_frame_id=msg.route_header.frame_id,
                        geometry_digest=hashlib.sha256(xy.tobytes()).hexdigest(),
                        input_state_stamp_s=preview.get('input_state_stamp_s') if preview else None,
                        input_obstacle_stamp_s=preview.get('input_obstacle_stamp_s') if preview else None)
            except (ValueError,TypeError,KeyError):
                # A speed hint grants no authority and must not revoke an
                # independently validated path if diagnostic packing fails.
                moving_profile=None
        # Deliver the freshly checked path before JSON diagnostics, stdout and
        # RViz work. The executor accepts profile/candidate in either order;
        # a late optional speed hint never grants execution authority.
        self.output.publish(msg);self.active_pub.publish(active)
        tracking={'FOLLOW_GLOBAL':'GLOBAL','FOLLOW_LOCAL':'LOCAL','RETURN_GLOBAL':'RETURN'}.get(execution['state'],'NONE')
        previous=self.selection_previous_path
        trace=dict(source_node=self.get_name(),source_executable='lattice_route_planner',
            tracking_curvature_speed_profile=self.tracking_curvature_speed_profile,
            published_plan_status=msg.status,
            executed_transition_m=(execution['path'].get('transition_m') if execution['path'] is not None
                                   and msg.valid and not msg.blocked else None),
            tracking_path=tracking,execution_state=execution['state'],selection_reason=execution['reason'],
            global_path_safety=result.get('global_path_safety') if result is not None else None,
            advisory_candidates=advisory,advisory_red_count=sum(p['state']=='RED' for p in advisory),
            advisory_blue_count=sum(p['state']=='BLUE' for p in advisory),selected_index=result.get('selected_index') if result is not None else None,
            selected_executable_blue_count=sum(p['state']=='BLUE' and p.get('execution_valid') is True
                for p in result.get('paths',[])) if result is not None and msg.valid and not msg.blocked else 0,
            planner_stop_requested=bool(msg.blocked or finished),
            planner_stop_source='lattice_route_planner' if msg.blocked or finished else None,
            target_speed_mps=float(msg.target_speed_mps),active_path_valid=bool(msg.valid and not msg.blocked),
            committed_reference_id=self.reference_id,committed_reference_generation=self.reference_revision,
            selection_transition=bool(tracking!='NONE' and tracking!=previous),previous_tracking_path=previous,
            state_stamp_s=stamp_seconds(self.state.header.stamp) if self.state is not None else None,
            obstacle_stamp_s=stamp_seconds(msg.obstacle_stamp),published_at_s=stamp_seconds(msg.header.stamp),
            global_geometry_cache_status=self.global_seed_status,
            turn_worker=result.get('turn_worker') if result is not None else None,
            guard_speed_preview=preview,guard_speed_profile=moving_profile,
            collision_prefix=execution.get('collision_prefix'),
            forward_remainder=execution.get('forward_remainder'),
            obstacle_interaction=result.get('obstacle_interaction') if result is not None else None,
            blocked_path_switch=result.get('blocked_path_switch') if result is not None else None,
            lane_change_profile=result.get('lane_change_profile') if result is not None else None,
            decision_timing=dict(committed_reference_ms=getattr(self,'_last_committed_reference_ms',0.),
                committed_reference_build_ms=getattr(self,'_last_reference_build_ms',0.),
                classification_ms=round(result.get('processing_ms') or 0.,2),
                geometry_selection_ms=round(result.get('geometry_selection_ms') or 0.,2),
                highway_search=result.get('highway_search_timing'),
                guard_preview_ms=preview.get('processing_ms') if preview else None) if result is not None else None,
            priority_global_return=result.get('priority_global_return') if result is not None else None,
            swept_global_rejoin=result.get('swept_global_rejoin') if result is not None else None,
            smooth_global_return=result.get('smooth_global_return') if result is not None else None,
            avoidance_continuation=result.get('avoidance_continuation') if result is not None else None,
            unexecuted_avoidance=result.get('unexecuted_avoidance') if result is not None else None,
            return_guard_pass_station_m=self.selector.pass_station if self.selector is not None else None,
            junction_rear_yield=result.get('junction_rear_yield') if result is not None else None,
            junction_lead_follow=result.get('junction_lead_follow') if result is not None else None,
            junction_follow_without_stop=result.get('junction_follow_without_stop') if result is not None else None,
            junction_lead_reject=result.get('junction_lead_reject') if result is not None else None,
            fsm_stop_input=None,fsm_connection='Traffic-light constraints are enforced downstream by path_tracker when traffic_light_fsm_enabled; this planner does not grant a signal permission')
        if tracking!='NONE':self.selection_previous_path=tracking
        self.selection_pub.publish(String(data=json.dumps(trace,allow_nan=False)))
        if self.reference_id is not None:
            self.reference_status('READY'if msg.valid and not msg.blocked else 'WAIT_VALID_PLAN',plan=msg,
                reason=execution.get('reason'))
        if time.monotonic()-self.selection_last_log>=self.selection_log_period:
            log_keys=('tracking_path','execution_state','selection_reason','executed_transition_m',
                      'advisory_red_count','selected_index','planner_stop_requested','target_speed_mps',
                      'active_path_valid','decision_timing')
            self.get_logger().info('STAGE2_SELECTION '+json.dumps({k:trace[k] for k in log_keys},allow_nan=False))
            self.selection_last_log=time.monotonic()
        if result is not None:
            result['stage2_selection']=trace
            result['execution_processing_ms']=(time.monotonic()-execution_started)*1000.
            result['total_processing_ms']=result.get('processing_ms',0.)+result['execution_processing_ms']
            result['execution_obstacle_age_s']=stamp_seconds(self.get_clock().now().to_msg())-stamp_seconds(self.effective_obstacle_stamp) if self.effective_obstacle_stamp is not None else None
            result['execution_state']=execution['state'];result['execution_reason']=execution['reason'];result['execution_blocked']=msg.blocked
            result['execution_target_speed_mps']=msg.target_speed_mps
            if msg.blocked:
                result['selected_index']=None;result['safe_path_exists']=False
                for p in result['paths']:p['state']='RED' if p['obstacle_blocked'] else 'YELLOW'
                result['status']='FINISHED' if finished else ('NO_SAFE_PATH' if result['paths'] and all(p['obstacle_blocked'] for p in result['paths']) else 'EXECUTION_BLOCKED')
        # Do not hold a checked control path behind RViz marker construction.
        self.save_global_geometry_seed(execution,msg)
        super().publish(result,stamp,objects,road_check,error)
        if result is not None:self.previous=result['selected_index']

    def destroy_node(self):
        if self.selector is not None and self.selector.turn_job is not None:self.selector.turn_job.close()
        if self.selector is not None and self.selector.smooth_return_job is not None:self.selector.smooth_return_job.close()
        if self.turn_executor is not None:self.turn_executor.shutdown(wait=False,cancel_futures=True)
        if self.return_executor is not None:self.return_executor.shutdown(wait=False,cancel_futures=True)
        if self.global_seed_writer is not None:self.global_seed_writer.shutdown(wait=False,cancel_futures=True)
        if getattr(self,'road_process_pool',None) is not None:self.road_process_pool.shutdown(wait=False,cancel_futures=True)
        return super().destroy_node()


def main(args=None):run(LatticeRoutePlanner,args,threads=2)
