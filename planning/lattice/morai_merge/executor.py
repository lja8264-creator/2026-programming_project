"""Local executor with scoped merge motion policy and source heartbeat.

Ordinary candidates keep original validation. Merge-tagged candidates retain
body/road/geometry/freshness checks and use time-aligned moving-actor checks.
"""
from morai_common.obstacle_age import age_limit, receive_expired, retain_observation

import copy,time,threading,json
import numpy as np
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from vehicle_state_interface_msgs.msg import LocalPlan,TrackedObstacles
from std_msgs.msg import String
from morai_navigation.local_path_executor import LocalPathExecutor
from morai_navigation.common import parameter,run
from .merge_motion import MergeMotionValidator,ForeignLaneIndex
from morai_navigation.curve_speed_preview import curve_speed_preview,selected_tight_curve_preview
from morai_navigation.speed_profile import route_speed_limit,finite_prefix_speed_limit,terminal_speed_limit
from .execution_context import read_scope,decode_execution
from .execution_bundle import unpack_bundle
from morai_navigation.common import fresh_state
from morai_navigation.plan_contract import GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS
from morai_common.occupancy import stamp_seconds
from morai_navigation.latest_inputs import LatestInputs
from morai_common.occupancy import decode_occupancy
from .live_sources import decode_sources,source_matches,fuse_sources,approach_occupancy,approach_decode_age
from .execution_prefix import checked_merge_prefix
from morai_navigation.committed_reference import ReferenceInbox,decode_reference,route_key


APPROACH_TAGS = ('ACCIDENT_APPROACH', 'ACCIDENT_APPROACH_PREFIX')


class MergePathExecutor(LocalPathExecutor):
    def __init__(self):
        self._merge_lock=threading.RLock()
        self._merge_mailbox_lock=threading.Lock();self._merge_pending=None
        self.merge_candidate_tag=None;self.merge_candidate_following=False;self.merge_scene_scope=None
        super().__init__()
        self.committed_reference_enabled=bool(parameter(self,'committed_reference_enabled',False))
        self.reference_inbox=ReferenceInbox();self.reference_revision=0;self.reference_id=None
        self.reference_ack_at=0.
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.reference_status_pub=self.create_publisher(String,'/planning/committed_reference_executor_status',latch)
        if self.committed_reference_enabled:
            self.create_subscription(String,'/planning/committed_reference',self.reference_inbox.put,latch,
                callback_group=self.sensor_group)
        self.merge_receive_timeout=float(parameter(self,'merge_receive_timeout_s',.48))
        if not .1<=self.merge_receive_timeout<=3.0:raise ValueError('Invalid merge receive deadline')
        self.merge_received_at=None
        self.accident_scope_source=None
        # Validation timers must not starve candidate reception in the default
        # mutually exclusive group. Only queue here; execution state is still
        # changed by the serialized timer, just like the existing sensor inbox.
        subscriptions=[s for s in self.subscriptions if s.topic_name=='/planning/local_plan_candidate']
        if len(subscriptions)!=1:raise RuntimeError('Expected one merge candidate subscription')
        self.destroy_subscription(subscriptions[0])
        self.merge_candidate_subscription=self.create_subscription(LocalPlan,'/planning/local_plan_candidate',
            self.queue_merge_candidate,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT),
            callback_group=self.sensor_group)
        # Live authority is the atomic bundle. Keep direct on_candidate/on_objects
        # methods for offline replay; separate diagnostic DDS topics cannot race
        # this one frozen plan/scene pair into the validation cycle.
        self.destroy_subscription(self.merge_candidate_subscription)
        obstacle_subs=[s for s in self.subscriptions if s.topic_name in
            ('/safety/current_obstacles','/merge_advisor/execution_obstacles')]
        if len(obstacle_subs)!=1:raise RuntimeError('Expected one merge obstacle input')
        self.destroy_subscription(obstacle_subs[0])
        self.bundle_subscription=self.create_subscription(String,'/merge_advisor/execution_bundle',
            self.queue_execution_bundle,1,callback_group=self.sensor_group)
        self._bundle_pending=None;self.bundle_error=None;self.bundle_generation=None
        self._latest_bundle_rx = 0.
        self._wake_mode = None
        self._execution_guard = self.create_guard_condition(self._run_pending_transition)
        self.live_inputs=LatestInputs();self.live_canonical=None;self.live_canonical_rx=0.
        self.live_truth=None;self.live_truth_rx=0.;self.live_source_error=None
        self.live_scene_active=False;self.live_scene_signature=None
        self.ordinary_wait_audit=None
        q=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(TrackedObstacles,'/merge_advisor/canonical_obstacles',
            lambda m:self.live_inputs.put('canonical',m),q,callback_group=self.sensor_group)
        self.create_subscription(String,'/merge_advisor/raw_object_frames',
            lambda m:self.live_inputs.put('truth',m),q,callback_group=self.sensor_group)

    def on_route(self,msg):
        with self._merge_lock:
            self.reference_revision=0;self.reference_id=None
            self.reference_ack_at=0.
            self.merge_received_at=None
            self.accident_scope_source=None
            self.merge_candidate_tag=None;self.merge_candidate_following=False;self.merge_scene_scope=None
            self.bundle_error=None;self.bundle_generation=None
            self.live_canonical=None;self.live_truth=None;self.live_scene_active=False;self.live_scene_signature=None
            self.live_source_error=None
            self.ordinary_wait_audit=None
            if hasattr(self,'live_inputs'):self.live_inputs.take()
            with self._merge_mailbox_lock:self._merge_pending=None
            with self._merge_mailbox_lock:
                self._bundle_pending = None
                self._wake_mode = None
                self._latest_bundle_rx = time.monotonic()
            super().on_route(msg)
            if self.validator is not None:
                self.validator=MergeMotionValidator(self.validator)

    def consume_committed_reference(self):
        if not self.committed_reference_enabled or self.route is None or self.validator is None:return
        raw=self.reference_inbox.peek()
        if raw is None:return
        try:
            data=decode_reference(raw,self.route,self.validator.road,self.cfg,
                self.get_clock().now().nanoseconds/1e9)
            if data['generation']<=self.reference_revision:
                self.reference_inbox.discard(raw);return
            base=self.validator.base
            rows=getattr(self,'rows',None) or getattr(self,'map_rows',None)
            allow_adjacent=getattr(self,'adjacent',getattr(self,'allow_adjacent',True))
            if not data['merge_key'].startswith('avoidance:') and rows:
                from morai_navigation.lattice_road import LatticeRoad
                merged_links=list(dict.fromkeys(list(self.route.link_ids)+list(data['links'])))
                cache_enabled=bool(getattr(self,'road_geometry_cache_enabled',True))
                cache=getattr(self,'_merged_road_cache',None)
                if cache is None:cache=self._merged_road_cache={}
                rkey=(frozenset(merged_links),bool(allow_adjacent),cache_enabled)
                if rkey not in cache:
                    cache[rkey]=LatticeRoad(rows,merged_links,allow_adjacent,
                        cache_static_geometry=cache_enabled)
                base.road=cache[rkey]
            base.reference=data['xy'];base.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(data['xy'],axis=0),axis=1))]
            if rows:base.configure_junction_merges(rows,list(data['links']))
            self.reference_revision=data['generation'];self.reference_id=data['id']
            self.reference_status_pub.publish(String(data=json.dumps(dict(state='APPLIED',
                reference_id=self.reference_id,generation=self.reference_revision,route=route_key(self.route)))))
        except ValueError as error:
            if str(error)=='REFERENCE_ROUTE_MISMATCH':return
            self.reference_status_pub.publish(String(data=json.dumps(dict(state='REJECTED',
                reference_id=None,generation=self.reference_revision,route=route_key(self.route),reason=str(error)))))
        self.reference_inbox.discard(raw)

    def on_candidate(self,msg):
        with self._merge_lock:
            self._accept_merge_candidate(msg,time.monotonic())

    def queue_merge_candidate(self,msg):
        with self._merge_mailbox_lock:self._merge_pending=(msg,time.monotonic())

    def queue_execution_bundle(self,msg):
        received = time.monotonic()
        error = None
        try:
            plan, objects = unpack_bundle(msg.data)
            pending = (plan, objects, received)
            mode = (plan.status if plan.valid and not plan.blocked and
                    plan.status in ('ACCIDENT_LANE_CHANGE', 'ACCIDENT_RETURN') else None)
        except ValueError as exc:
            pending, mode, error = None, None, str(exc)
        with self._merge_mailbox_lock:
            if received < self._latest_bundle_rx:
                return
            self._latest_bundle_rx = received
            wake = self._wake_mode != mode
            self._wake_mode = mode
            self._bundle_pending, self.bundle_error = pending, error
        if wake:
            self._execution_guard.trigger()

    def _run_pending_transition(self):
        # Same serialized executor callback and final checks as the timer.
        with self._merge_mailbox_lock:
            pending = self._bundle_pending is not None or self.bundle_error is not None
        if pending:
            self.tick()

    def _accept_merge_candidate(self,msg,received_at):
        if self.matches_route(msg):
            self.merge_received_at=received_at
            # Bind motion interpretation to this proposal even if a later
            # refresh reports a transient input error. Never reuse its geometry
            # or timestamp as a substitute for a fresh observation.
            self.accident_scope_source=(self.objects if self.objects is not None
                and ' accident_vehicle_id=' in self.objects.status else None)
        self.ordinary_wait_audit=None
        if (self.matches_route(msg) and msg.blocked and not msg.valid
                and msg.status=='MERGE: WAIT_LATTICE_CANDIDATE'
                and self.retain_validated_geometry and self.last_validated is not None
                and self.matches_route(self.last_validated[0])
                and self.merge_candidate_tag is None and self.merge_scene_scope is None
                and isinstance(self.validator,MergeMotionValidator) and not self.validator.enabled
                and self.objects is not None and self.objects.valid
                and not any(token.startswith(('merge_scope=','merge_rear_yield=','merge_rear_wait='))
                    for token in self.objects.status.split())):
            now=self.get_clock().now().nanoseconds/1e9
            try:
                scope=read_scope(self.objects,now,[self.route.header.stamp.sec,self.route.header.stamp.nanosec],
                    self.frame,self.route.map_id)
                if scope is None:
                    # This WAIT carries no new trajectory and revokes no
                    # mission. Keep the checked ordinary world geometry, then
                    # run every current state/occupancy/road/finite-end check.
                    if self.candidate is not None and self.candidate is not self.last_validated[0]:
                        evidence=stamp_seconds(self.candidate.obstacle_stamp)
                        if not np.isfinite(evidence) or evidence<=0:raise ValueError('INVALID_PROPOSAL_OBSTACLE_STAMP')
                        self.rejected_obstacle_stamp=max(evidence,self.rejected_obstacle_stamp or evidence)
                    self.candidate,self.geometry,self.candidate_rx=self.last_validated
                    self.validated_candidate=self.candidate
                    self.search_status=msg.status
                    self.ordinary_wait_audit=dict(reason=msg.status,
                        geometry_generation_s=stamp_seconds(self.candidate.header.stamp))
                    return
            except (ValueError,TypeError,KeyError):pass
        if self.matches_route(msg)and isinstance(self.validator,MergeMotionValidator):
            modes={'MERGE_LOCAL':'FOLLOW_LOCAL','MERGE_LOCAL_FOLLOW':'FOLLOW_LOCAL',
                # KEEP_LANE is the unchanged global route slice (ramp wait):
                # check it with the route steering limit like the planner's
                # global path, never the 0.13/m avoidance limit (19:36 stop on
                # a 0.163/m map seam 117 m ahead). No global extension.
                'MERGE_KEEP_LANE':GLOBAL_RETURN_STATUS,'MERGE_FOLLOW_GLOBAL':'FOLLOW_GLOBAL'}
            modes.update(ACCIDENT_APPROACH='FOLLOW_GLOBAL', ACCIDENT_APPROACH_PREFIX='FOLLOW_GLOBAL:BRAKING_PREFIX', ACCIDENT_LANE_CHANGE='FOLLOW_LOCAL', ACCIDENT_RETURN='RETURN_GLOBAL')
            handoff = (self.merge_candidate_tag == 'ACCIDENT_LANE_CHANGE' and msg.valid and not msg.blocked
                       and msg.status in ('RETURN_GLOBAL', GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS))
            if (handoff or (msg.status in APPROACH_TAGS and self.merge_candidate_tag not in APPROACH_TAGS)
                    or (msg.status in ('ACCIDENT_LANE_CHANGE', 'ACCIDENT_RETURN') and msg.status != self.merge_candidate_tag)):
                self.last_validated = self.validated_candidate = None
            if (msg.status in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW')
                    and self.merge_candidate_tag not in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW')):
                # The lane-change commitment supersedes a previously checked
                # ramp/global curve. ENTRY_MISMATCH fallback must never select
                # that old lane after lateral entry has been authorized.
                self.last_validated=None;self.validated_candidate=None
            self.merge_candidate_tag=msg.status if msg.status in modes else None
            self.merge_candidate_following=msg.status in ('MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL')
            self.validator.enabled=msg.status in modes
            self.validator.target_mps=msg.target_speed_mps
            self.validator.following=msg.status in ('MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL')
            if msg.status in modes:
                msg=copy.copy(msg);msg.status=modes[msg.status]
        super().on_candidate(msg)

    def _sync_execution_context(self,now):
        scope=None
        if self.objects is not None and self.route is not None:
            scope=read_scope(self.objects,now,[self.route.header.stamp.sec,self.route.header.stamp.nanosec],
                self.frame,self.route.map_id,age_limit(self))
        self.merge_scene_scope=scope
        if isinstance(self.validator,MergeMotionValidator):
            self.validator.enabled=bool(self.merge_candidate_tag or scope is not None)
            self.validator.following=bool(self.merge_candidate_following or scope is not None and scope['following'])
            self.validator.follow_gap_m=max(23. if self.road_speed.highway else 1.2,scope['gap_m']if scope else 0.)
            self.validator.accident_endpoint = scope.get('transition_end') if scope else None
            self.validator.highway_mode=bool(getattr(self.road_speed,'highway',False))
            self.validator.rear_yield_admission=bool((scope and scope.get('rear_yield'))
                or self.merge_candidate_tag in ('ACCIDENT_LANE_CHANGE','ACCIDENT_RETURN'))
            self.validator.rear_wait_ramp=bool(scope and scope.get('rear_wait')and not self.validator.following)
            self.validator.committed_tracking=bool((scope and scope.get('rear_yield')
                and self.merge_candidate_tag in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW'))
                or self.merge_candidate_tag in ('ACCIDENT_LANE_CHANGE','ACCIDENT_RETURN'))
            self.validator.future_cruise_mps=(self.speed/3.6 if self.merge_candidate_tag in
                ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL')else None)

            if self.merge_candidate_tag in ('ACCIDENT_LANE_CHANGE', 'ACCIDENT_RETURN'):
                if scope is None or 'accident_id' not in scope:
                    if self.objects is not None and not self.objects.valid:
                        raise ValueError(self.objects.status or 'INVALID_EXECUTION_OBSERVATIONS')
                    # A valid but aged scope can only be recovered with a newer
                    # complete pair and a full recheck. Preserve the stale reason
                    # so the existing bounded retry can consume that pair.
                    if self.objects is not None:
                        stamp = stamp_seconds(self.objects.header.stamp)
                        limit = age_limit(self)
                        if limit is not None and now-stamp > limit:
                            raise ValueError('Canonical obstacle input stale')
                    raise ValueError('ACCIDENT_EXECUTION_SCOPE_MISSING')
                self.validator.future_cruise_mps = min(max(self.candidate.target_speed_mps, 32./3.6), self.speed/3.6)

    def junction_yield_objects(self,objects,now):
        self.drain_live_sources()
        base=super().junction_yield_objects(objects,now)
        sources=[]
        if (self.route is not None and self.live_canonical is not None
                and getattr(self.live_canonical,'valid',False)):
            try:
                trk,_=decode_occupancy(self.live_canonical,now,self.frame,self.route.map_id,max(1.5,age_limit(self) or 1.5))
                if trk:sources.extend(trk)
            except Exception:
                pass
        if self.route is not None and source_matches(self.live_truth,now,self.route,self.frame):
            try:
                from .simulator_objects import simulator_scene
                latest=self.live_truth['frames'][-1]
                prev=[f for f in self.live_truth['frames'][:-1] if .015<=(latest.source_ns-f.source_ns)/1e9<=.3]
                if prev:
                    truth,_=simulator_scene(latest,now,self.live_truth['transform'],prev)
                    if truth:sources.extend(truth)
            except Exception:
                pass
        return self._merge_tracked_velocities(base,sources)

    def decode_execution_objects(self,now):
        self._sync_execution_context(now)
        if self.live_scene_active and not source_matches(self.live_truth,now,self.route,self.frame):
            # Fall back to canonical lidar occupancy instead of stopping the merge.
            pass
        max_age = approach_decode_age(self.objects, now) if self.merge_candidate_tag in APPROACH_TAGS else age_limit(self)
        return decode_execution(self.objects,now,self.frame,self.route.map_id,max_age)

    def drain_live_sources(self):
        for _,key,msg,received in self.live_inputs.take():
            if key=='canonical':
                if self.live_canonical is None or stamp_seconds(msg.header.stamp)>=stamp_seconds(self.live_canonical.header.stamp):
                    retained=retain_observation(self,self.live_canonical,msg)
                    if retained is not msg:continue
                    self.live_canonical=msg;self.live_canonical_rx=received
            else:
                try:
                    truth=decode_sources(msg.data)
                    if self.route is not None and truth['route']!=[self.route.header.stamp.sec,self.route.header.stamp.nanosec]:continue
                    if self.live_truth is None or truth['frames'][-1].receipt_ns>=self.live_truth['frames'][-1].receipt_ns:
                        self.live_truth=truth;self.live_truth_rx=received
                except ValueError as error:self.live_truth=None;self.live_source_error=str(error)

    def refresh_live_scene(self):
        self.drain_live_sources()
        canonical=self.live_canonical
        if self.route is None or self.objects is None or canonical is None:return False
        if canonical.map_id!=self.route.map_id or canonical.header.frame_id!=self.frame:return False
        if stamp_seconds(canonical.header.stamp)<stamp_seconds(self.objects.header.stamp):return False
        now=self.get_clock().now().nanoseconds/1e9
        source=self.accident_scope_source if self.accident_scope_source is not None else self.objects
        scope=read_scope(source,stamp_seconds(source.header.stamp),
            [self.route.header.stamp.sec,self.route.header.stamp.nanosec],self.frame,self.route.map_id)
        needs_truth=bool(scope is not None or self.merge_candidate_tag and self.merge_candidate_tag not in APPROACH_TAGS)
        approach = self.merge_candidate_tag in APPROACH_TAGS
        delayed = approach and now-stamp_seconds(canonical.header.stamp) > .5
        signature=(id(canonical),id(self.live_truth) if needs_truth or delayed else None, delayed, tuple(self.bundle_generation or ()))
        if signature==self.live_scene_signature:return False
        if receive_expired(self,self.live_canonical_rx):return False
        if not canonical.valid:
            self.on_objects(canonical);self.objects_rx=self.live_canonical_rx
            self.live_scene_active=False
            self.live_scene_signature=signature;self.live_source_error='LIVE_CANONICAL_INVALID'
            return True
        try:
            if approach:
                scene, _ = approach_occupancy(canonical,now,self.route,self.frame,self.live_truth)
            elif needs_truth:
                if not source_matches(self.live_truth,now,self.route,self.frame):return False
                if scope is None:scope=dict(following=self.merge_candidate_following,
                    gap_m=23. if self.road_speed.highway else 1.4)
                scene=fuse_sources(canonical,self.live_truth,now,self.route,self.frame,scope,lidar_max_age=age_limit(self))
            else:
                decode_occupancy(canonical,now,self.frame,self.route.map_id,age_limit(self))
                scene=canonical
        except ValueError as error:
            self.live_source_error=str(error)
            if delayed:
                self.on_objects(canonical);self.objects_rx=self.live_canonical_rx
                self.live_scene_active=False;self.live_scene_signature=signature
                return True
            if needs_truth and source_matches(self.live_truth,now,self.route,self.frame):
                invalid=TrackedObstacles();invalid.header=copy.deepcopy(canonical.header)
                invalid.map_id=canonical.map_id;invalid.valid=False
                invalid.status='LIVE_MERGE_FUSION: '+str(error)
                self.on_objects(invalid);self.objects_rx=self.live_canonical_rx
                self.live_scene_active=False;self.live_scene_signature=signature
                return True
            return False
        self.on_objects(scene);self.objects_rx=self.live_canonical_rx
        self.live_scene_active=needs_truth;self.live_scene_signature=signature;self.live_source_error=None
        return True

    def fresh_source_heartbeat(self):
        if (self.route is None or self.live_canonical is None or not self.live_canonical.valid
                or self.live_source_error is not None):return False
        now=self.get_clock().now().nanoseconds/1e9
        return bool(self.candidate is not None and self.geometry is not None and self.hard_stop is None
            and time.monotonic()-self.live_truth_rx<=.5 and time.monotonic()-self.live_canonical_rx<=.6
            and self.live_canonical.map_id==self.route.map_id and self.live_canonical.header.frame_id==self.frame
            and -.05<=now-stamp_seconds(self.live_canonical.header.stamp)<=.6
            and source_matches(self.live_truth,now,self.route,self.frame))

    def prepare_execution_path(self,path,pose,objects,source):
        if not isinstance(self.validator,MergeMotionValidator)or not self.validator.enabled:return
        if self.merge_candidate_tag in ('ACCIDENT_LANE_CHANGE','ACCIDENT_RETURN') and self.validator.accident_endpoint is None:
            # Older scoped bundles have no transition marker. Check their entire path.
            self.validator.accident_endpoint = path['xy'][-1]
        path['ordinary_avoidance']=False
        path['accident_staging_endpoint'] = self.merge_candidate_tag == 'ACCIDENT_APPROACH' and path['global_follow']
        limit=source.target_speed_mps
        if self.validator.accident_endpoint is not None:
            from .accident_entry import entry_speed_limit
            limit=entry_speed_limit(path,self.cfg,limit,pose=pose)
        if self.curve_preview_enabled and self.merge_candidate_tag not in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL'):
            road=curve_speed_preview(self.validator.reference,pose,self.speed/3.6,self.curve_settings)
            selected=selected_tight_curve_preview(path['xy'],path['yaw'],pose,self.speed/3.6,self.curve_settings)
            limit=min(limit,selected['limit_mps'])
            if not self.curve_reference_only:
                cp=curve_speed_preview(path['xy'],pose,self.speed/3.6,self.curve_settings)
                if not (getattr(self.road_speed,'highway',False) and float(cp.get('limiting_curvature') or 0.)<.025):
                    limit=min(limit,cp['limit_mps'])
            elif road['bend_detected'] and not (getattr(self.road_speed,'highway',False) and float(road.get('limiting_curvature') or 0.)<.025):
                limit=min(limit,road['limit_mps'])
        elif self.curve_preview_enabled:
            selected=selected_tight_curve_preview(path['xy'],path['yaw'],pose,self.speed/3.6,self.curve_settings)
            limit=min(limit,selected['limit_mps'])
        limit=min(limit,route_speed_limit(path['xy'],self.speed,source.terminal,
            deceleration=self.prefix_braking[1],front_buffer=self.cfg.front,fixed_cruise_speed=self.cfg.fixed_cruise_speed)/3.6)
        if source.terminal and self.cfg.fixed_cruise_speed:
            limit=finite_prefix_speed_limit(path['xy'],pose,limit,0.,0.,self.prefix_braking[1])
            if self.smooth_terminal_stop:limit=terminal_speed_limit(path['xy'],pose,limit,self.prefix_braking[1],self.terminal_response_s)
        elif not source.terminal:
            limit=self.validator.finite_prefix_speed(path,pose,limit)
            if limit<=1e-6:limit=min(self.speed/3.6,5.0)
        if limit<=1e-6:raise ValueError('MERGE_NO_CHECKED_EXECUTION_SPEED')
        source.target_speed_mps=limit;self.validator.target_mps=limit
        if self.validator.accident_endpoint is not None:self.validator.future_cruise_mps=min(max(limit,32./3.6),self.speed/3.6)

    def final_execution_recheck(self,msg,path,pose,objects):
        if not isinstance(self.validator,MergeMotionValidator)or not self.validator.enabled:return
        if abs(self.validator.target_mps-msg.target_speed_mps)<=1e-9:return
        self.validator.target_mps=msg.target_speed_mps
        if self.validator.accident_endpoint is not None:self.validator.future_cruise_mps=min(max(msg.target_speed_mps,32./3.6),self.speed/3.6)
        valid,why=self.validator.validate(path,pose,objects)
        if not valid:raise ValueError('MERGE_FINAL_SPEED_RECHECK: '+why)

    def collision_prefix_reason(self,reason):
        if self.merge_candidate_tag in ('ACCIDENT_LANE_CHANGE', 'ACCIDENT_RETURN'):
            # A newly unsafe lateral curve cannot become an approved short lane change.
            return False
        if isinstance(self.validator,MergeMotionValidator)and self.validator.enabled:
            return reason in ('FULL_BODY_COLLISION','MERGE_PREDICTED_BODY_COLLISION')
        return super().collision_prefix_reason(reason)

    def checked_execution_prefix(self,path,pose,objects,speed):
        if isinstance(self.validator,MergeMotionValidator)and self.validator.enabled:
            return checked_merge_prefix(path,pose,objects,self.validator,speed)
        return super().checked_execution_prefix(path,pose,objects,speed)

    def execution_diagnostics(self):
        if self.reference_id is not None and time.monotonic()-self.reference_ack_at>=.2:
            self.reference_status_pub.publish(String(data=json.dumps(dict(state='APPLIED',reference_id=self.reference_id,
                generation=self.reference_revision,route=route_key(self.route)))))
            self.reference_ack_at=time.monotonic()
        return dict(merge_motion_enabled=bool(isinstance(self.validator,MergeMotionValidator)and self.validator.enabled),
            waiting_for_accident_gap=bool(self.accident_scope_source is not None and self.hard_stop in
                ('MERGE: REAR_CORRIDOR_OVERLAP','MERGE: WAIT_REAR_BODY_TO_PASS','MERGE: TRAFFIC_OBSERVATION_INCOMPLETE')),
            final_motion_risk=self.validator.risk if isinstance(self.validator,MergeMotionValidator) else None,
            ordinary_path_replanning_wait=self.ordinary_wait_audit,
            committed_reference_id=self.reference_id,committed_reference_generation=self.reference_revision,
            committed_curve_tracking=bool(isinstance(self.validator,MergeMotionValidator)and self.validator.committed_tracking),
            rear_yield_admission=bool(isinstance(self.validator,MergeMotionValidator)and self.validator.rear_yield_admission),
            merge_candidate_tag=self.merge_candidate_tag,merge_scene_scope=self.merge_scene_scope,
            merge_bundle_generation=self.bundle_generation,merge_bundle_error=self.bundle_error,
            live_scene_active=self.live_scene_active,live_source_error=self.live_source_error,
            live_truth_stamp_s=self.live_truth['frames'][-1].receipt_ns/1e9 if self.live_truth else None,
            merge_obstacle_stamp_s=(self.objects.header.stamp.sec+self.objects.header.stamp.nanosec/1e9)if self.objects is not None else None,
            merge_state_stamp_s=(self.state.header.stamp.sec+self.state.header.stamp.nanosec/1e9)if self.state is not None else None)

    def preferred_obstacle_age_s(self):
        # Spend the one allowed refresh while a newer complete scene is queued,
        # leaving delivery time before the unchanged controller's .6s deadline.
        return .2

    def drain_execution_bundle(self):
        with self._merge_mailbox_lock:bundle=self._bundle_pending;self._bundle_pending=None
        if bundle is None:return False
        plan,objects,received=bundle
        if not self.matches_route(plan):return False
        self.on_objects(objects);self.objects_rx=received
        self._accept_merge_candidate(plan,received)
        self.bundle_generation=[plan.header.stamp.sec,plan.header.stamp.nanosec]
        self.live_scene_signature=None;self.live_scene_active=False
        return True

    def refresh_proactive_inputs(self,state_stamp,obstacle_stamp):
        # A newer simulator packet with the SAME LiDAR stamp does not buy
        # delivery time. Do not spend the sole retry recertifying that older
        # scan; keep the current frozen scene and consume the packet next tick.
        with self.live_inputs.lock:
            pending=self.live_inputs.latest.get('canonical')
            canonical=pending[2]if pending is not None else self.live_canonical
        if (canonical is not None and (not canonical.valid or stamp_seconds(canonical.header.stamp)>obstacle_stamp)
                and self.refresh_live_scene()):return True
        with self._merge_mailbox_lock:
            bundle=self._bundle_pending
            if bundle is None:return False
            plan,objects,received=bundle
            if not self.matches_route(plan)or stamp_seconds(objects.header.stamp)<=obstacle_stamp:return False
            self._bundle_pending=None
        self.on_objects(objects);self.objects_rx=received
        self._accept_merge_candidate(plan,received)
        self.bundle_generation=[plan.header.stamp.sec,plan.header.stamp.nanosec]
        self.live_scene_signature=None;self.live_scene_active=False
        return True

    def refresh_aged_inputs(self,state_stamp,obstacle_stamp,state_aged,obstacles_aged):
        # The base retry drains the state mailbox only: obstacles now arrive
        # exclusively in the atomic bundle. Consume a newer complete pair and
        # rerun the entire validation, without extending either deadline.
        updated=self.drain_execution_bundle()
        updated=self.drain_sensor_inputs()or updated
        updated=self.refresh_live_scene()or updated
        if not updated:return False
        if self.bundle_error:raise ValueError(self.bundle_error)
        if self.hard_stop:raise ValueError(self.hard_stop)
        now=self.get_clock().now().nanoseconds/1e9
        fresh_state(self,self.state,self.state_rx,self.frame)
        if self.route is None or self.state.map_id!=self.route.map_id:raise ValueError('VEHICLE_MAP_CHANGED')
        if self.objects is None or receive_expired(self,self.objects_rx):raise ValueError('EXECUTION_OBSTACLES_STALE')
        self.decode_execution_objects(now)
        return (not state_aged or stamp_seconds(self.state.header.stamp)>state_stamp)and(
            not obstacles_aged or stamp_seconds(self.objects.header.stamp)>obstacle_stamp)

    def tick(self):
        with self._merge_lock:
            self.drain_sensor_inputs()
            self.consume_committed_reference()
            self.sync_road_speed()
            self.drain_execution_bundle()
            with self._merge_mailbox_lock:pending=self._merge_pending;self._merge_pending=None
            if pending is not None:self._accept_merge_candidate(*pending)
            if (self.road_speed.enabled and self.merge_candidate_tag in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL')
                    and self.candidate is not None and np.isfinite(self.candidate.target_speed_mps)
                    and self.candidate.target_speed_mps*3.6>self.speed):
                self.speed=min(self.road_speed.ceiling_kmh,self.candidate.target_speed_mps*3.6)
                self.cfg.cruise_mps=self.speed/3.6
                if self.validator is not None:self.validator.cfg.cruise_mps=self.cfg.cruise_mps
            self.refresh_live_scene()
            if self.bundle_error:self.clear_candidate(self.bundle_error)
            elif ((self.merge_received_at is None or time.monotonic()-self.merge_received_at>self.merge_receive_timeout)
                    and not self.fresh_source_heartbeat()):
                self.clear_candidate('MERGE_COORDINATOR_HEARTBEAT_STALE')
            orig_curve_preview=self.curve_preview_enabled
            if self.merge_candidate_tag in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL'):
                # Avoid urban 1.0 m/s^2 ramp-curve slowdown during highway merge acceleration;
                # prepare_execution_path still enforces selected_tight_curve_preview (6.2 m/s^2).
                self.curve_preview_enabled=False
            try:
                super().tick()
            finally:
                self.curve_preview_enabled=orig_curve_preview


def main(args=None):run(MergePathExecutor,args,threads=1)
