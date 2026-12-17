"""MGeo route -> Pure Pursuit command; activation requires an explicit service."""
from morai_common.obstacle_age import age_stop_enabled

import json
import math
import time
from copy import deepcopy

import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan, VehicleControl, LocalPlan

from .common import fresh_state, parameter, run
from .follower_core import Follower,local_pursuit_limits
from .speed_profile import SpeedProfile
from .data_hold import DataHold
from .speed_limit_hold import SpeedLimitHold
from .corner_speed_hold import CornerSpeedHold
from .traffic_constraint import traffic_constraint_limit
from .telemetry_motion import telemetry_repositioned
from morai_common.road_speed import RoadSpeedClient


def recoverable_safety_event(event,near_miss=False):
    if not isinstance(event,dict):return False
    if event.get('trigger')=='INSUFFICIENT_BRAKING_DISTANCE':return True
    original=event.get('braking_result')
    distance=original.get('clearance_m') if isinstance(original,dict) else None
    return bool(near_miss and event.get('trigger')=='CLEARANCE_ENVELOPE' and isinstance(original,dict)
        and original.get('emergency') is True and isinstance(distance,(int,float))
        and not isinstance(distance,bool) and math.isfinite(distance) and distance>0)


class PathTracker(Node):
    def __init__(self):
        super().__init__('path_tracker')
        self.obstacle_age_stop_enabled=parameter(self,'obstacle_age_stop_enabled',True)
        self.frame=parameter(self,'frame_id','mgeo_local')
        self.drive_enabled=parameter(self,'drive_enabled',False)
        self.auto_start=parameter(self,'auto_start',False)
        self.resume_started_mission=parameter(self,'resume_started_mission',False)
        self.lattice_enabled=parameter(self,'lattice_enabled',False)
        self.safety_enabled=parameter(self,'safety_enabled',False)
        self.auto_safety_recovery=parameter(self,'auto_safety_recovery',False)
        self.recover_clearance_near_miss=parameter(self,'recover_clearance_near_miss',False)
        self.recovery_hold=DataHold(parameter(self,'safety_recovery_clear_s',1.),3)
        self.recovery_limit=parameter(self,'safety_recovery_max_per_route',1)
        if not isinstance(self.recovery_limit,int) or isinstance(self.recovery_limit,bool) or self.recovery_limit<1:
            raise ValueError('Invalid safety recovery limit')
        self.recovery_timeout=parameter(self,'safety_recovery_rpc_timeout_s',2.)
        if not math.isfinite(self.recovery_timeout) or self.recovery_timeout<=0:
            raise ValueError('Invalid safety recovery RPC timeout')
        self.recovery_armed=False;self.recovery_successes=0;self.recovery_future=None
        self.recovery_route=None;self.recovery_resume_pending=False;self.recovery_probe=None
        self.recovery_observed_at=None;self.recovery_requested_at=None
        self.recovery_requested_speed=None;self.recovery_requested_event=None
        self.recovery_speed_ceiling=None;self.recovery_resumed_at=None
        self.recovery_event=None;self.recovery_state='DISABLED' if not self.auto_safety_recovery else 'WAIT_MISSION'
        self.recovery_last_response=None
        self.safety_status=None;self.safety_rx=0.
        self.traffic_enabled=parameter(self,'traffic_light_fsm_enabled',False)
        self.traffic_constraint=None;self.traffic_rx=0.;self.traffic_reason='DISABLED'
        self.local=None;self.local_rx=0.;self.local_key=None;self.local_follower=None
        self.auto_pending_until=0.
        self.speed=parameter(self,'max_speed_kmh',30.0)
        self.road_speed=RoadSpeedClient(self,self.speed)
        self.recovery_probe_speed=parameter(self,'safety_recovery_probe_speed_mps',min(1.,self.speed/3.6))
        if not math.isfinite(self.recovery_probe_speed) or not 0<self.recovery_probe_speed<=self.speed/3.6:
            raise ValueError('Invalid recovery probe speed')
        self.fixed_speed=parameter(self,'fixed_speed',False)
        self.command_speed_rise=parameter(self,'command_speed_rise_mps2',3.2 if self.fixed_speed else 1.5)
        self.highway_command_speed_rise=parameter(self,'highway_command_speed_rise_mps2',self.command_speed_rise)
        self.terminal_pid_stop=parameter(self,'terminal_pid_stop_enabled',False)
        self.goal_braking=None
        if not math.isfinite(self.command_speed_rise) or not 0<self.command_speed_rise<=5.:
            raise ValueError('Invalid target-speed rise rate')
        if not math.isfinite(self.highway_command_speed_rise) or not 0<self.highway_command_speed_rise<=5.:
            raise ValueError('Invalid highway target-speed rise rate')
        self.corner=parameter(self,'corner_speed_kmh',3.0)
        self.wheelbase=parameter(self,'wheelbase',2.7)
        self.max_steer=parameter(self,'max_steer_deg',36.25)
        self.steering_limit=parameter(self,'steering_command_limit',1.)
        self.curvature_lookahead=parameter(self,'curvature_lookahead',False)
        self.lookahead_policy={k:parameter(self,k,v)for k,v in [('lookahead_base_m',2.),('lookahead_time_s',.8),('maximum_lookahead_m',30.),('minimum_lookahead_time_s',0.),('control_prediction_s',0.)]}
        self.turn_preview_angle=parameter(self,'turn_preview_angle',.5)
        self.minimum_lookahead=parameter(self,'minimum_lookahead_m',1.2)
        self.steering_rate_per_second=parameter(self,'steering_rate_per_second',.7)
        if not math.isfinite(self.steering_rate_per_second) or self.steering_rate_per_second<=0:
            raise ValueError('Invalid steering rate')
        self.hold_steering_on_stop=parameter(self,'hold_steering_on_stop',False)
        self.last_emitted_steer=0.
        self.last_filtered_steer=0.
        self.last_course_bias=0.
        self.last_course_anchor=None
        release_s=parameter(self,'speed_limit_release_s',0.)
        release_scans=parameter(self,'speed_limit_release_scans',3)
        if not math.isfinite(release_s) or release_s<0:raise ValueError('Invalid speed-limit release window')
        self.speed_limit_hold=SpeedLimitHold(release_s,release_scans) if release_s else None
        self.speed_hold_requested=None
        self.corner_hold_enabled=parameter(self,'corner_speed_hold_enabled',False)
        self.corner_lateral_accel=parameter(self,'corner_hold_lateral_acceleration_mps2',1.5)
        self.corner_angle_speed_profile=parameter(self,'corner_angle_speed_profile_enabled',False)
        self.corner_tracking_lateral_accel=parameter(self,'corner_tracking_lateral_acceleration_mps2',4.5)
        if not math.isfinite(self.corner_tracking_lateral_accel) or self.corner_tracking_lateral_accel<=0:
            raise ValueError('Invalid corner tracking acceleration limit')
        if not math.isfinite(self.corner_lateral_accel) or self.corner_lateral_accel<=0:
            raise ValueError('Invalid corner lateral acceleration policy')
        corner_rise=parameter(self,'corner_speed_release_accel_mps2',1.)
        self.corner_hold=CornerSpeedHold(release_s or .3,release_scans,increase_rate_mps2=corner_rise) if self.corner_hold_enabled else None
        self.corner_finite_clearance_recovery_enabled=parameter(self,'corner_finite_clearance_recovery_enabled',False)
        self.corner_low_speed_ramp_enabled=parameter(self,'corner_low_speed_ramp_enabled',False)
        self.corner_recovery_reaction=parameter(self,'safety_reaction_s',.35)
        if not math.isfinite(self.corner_recovery_reaction) or self.corner_recovery_reaction<=0:
            raise ValueError('Invalid corner recovery reaction time')
        self.corner_hold_context=None
        if not 0<self.steering_limit<=1:raise ValueError('Invalid normalized steering limit')
        if not all(math.isfinite(x) and x>0 for x in (self.speed,self.corner,self.wheelbase,self.max_steer)):
            raise ValueError('Vehicle and speed parameters must be positive and finite')
        if not self.corner<=self.speed<=60:raise ValueError('Expected corner <= max speed <=60km/h')
        self.state=None;self.rx=0.;self.route=None;self.follower=None;self.profile=None
        self.telemetry_state=None;self.pose_recovery_stamp=None
        self.active=False;self.started=False;self.command_speed=0.;self.last=time.monotonic()
        self.reason='WAIT ROUTE';self.route_stamp=None;self.last_stop_reason='';self.data_hold=DataHold();self.obstacle_hold=DataHold()
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher=self.create_publisher(VehicleControl,'/vehicle/control_cmd',10)
        self.target_pub=self.create_publisher(PoseStamped,'/planning/lookahead',10)
        self.status_pub=self.create_publisher(String,'/navigation/controller_status',qos)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,1)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,qos)
        # Destination change while driving (global_planner /mgeo/redirect_goal): the route whose stamp the notice
        # names continues the started mission through the automatic-start path instead of ending it.
        self.redirect_stamps=[];self.route_continues=False
        self.create_subscription(String,'/navigation/route_redirect',self.on_redirect,qos)
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.last_accident_result = None
        self.last_accident_wait = None
        self.accident_wait_route = None
        self.create_subscription(LocalPlan,'/planning/local_plan',self.on_local,latest)
        if self.lattice_enabled:
            self.create_subscription(String,'/planning/execution_status',self.on_execution_status,latest)
        self.create_subscription(String,'/safety/status',self.on_safety,10)
        if self.traffic_enabled:
            self.create_subscription(String,'/behavior/traffic_light_constraint',self.on_traffic_constraint,1)
        self.create_service(Trigger,'/mgeo/start',self.start)
        self.create_service(Trigger,'/mgeo/stop',self.stop)
        self.create_service(Trigger,'/mgeo/status',self.status_service)
        self.alignment_future=None;self.alignment_pending=False
        self.alignment_client=self.create_client(Trigger,'/safety/align_steering')
        self.alignment_cancel_client=self.create_client(Trigger,'/safety/cancel_alignment')
        self.recovery_client=self.create_client(Trigger,'/safety/recover')
        self.create_timer(.05,self.tick)

    def on_traffic_constraint(self,msg):
        try:
            value=json.loads(msg.data)
            if not isinstance(value,dict):raise ValueError('Invalid traffic constraint')
            self.traffic_constraint=value;self.traffic_rx=time.monotonic()
        except (ValueError,TypeError):self.traffic_constraint=None

    def traffic_speed_limit(self):
        if not self.traffic_enabled:return self.speed/3.6
        route_stamp=[] if self.route is None else [self.route.header.stamp.sec,self.route.header.stamp.nanosec]
        cap,self.traffic_reason=traffic_constraint_limit(self.traffic_constraint,
            self.get_clock().now().nanoseconds/1e9,time.monotonic()-self.traffic_rx,
            route_stamp,self.route.map_id if self.route else -1,self.frame,self.road_speed.ceiling_kmh/3.6)
        return min(cap,self.speed/3.6)

    def on_state(self,msg):
        now=self.get_clock().now().nanoseconds/1e9
        def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec/1e9
        previous=self.state
        if (previous is not None and previous.status==previous.VALID and stamp(previous)<=now+.3
                and msg.map_id==previous.map_id and msg.header.frame_id==previous.header.frame_id
                and stamp(msg)<stamp(previous)):
            return
        configured_kmh=max(self.speed,self.road_speed.ceiling_kmh) if self.road_speed.enabled else self.speed
        if (self.lattice_enabled and self.route is not None and stamp(msg)<=now+.3
                and telemetry_repositioned(self.telemetry_state,msg,configured_kmh/3.6)):
            self.cancel_steering_alignment();self.cancel_recovery()
            self.local_follower=None;self.local_key=None;self.command_speed=0.
            self.last_course_anchor=None
            self.pose_recovery_stamp=stamp(msg)
            # Keep active/started intent and actual steering memory. The
            # ordinary blocked-plan hold will brake and confirm fresh scans.
        if (msg.status==msg.VALID and stamp(msg)<=now+.3 and
                (self.telemetry_state is None or stamp(self.telemetry_state)>now+.3
                 or stamp(msg)>stamp(self.telemetry_state))):self.telemetry_state=msg
        self.state=msg;self.rx=time.monotonic()

    def make_follower(self):
        xy=np.array([[p.pose.position.x,p.pose.position.y] for p in self.route.poses],float)
        data=np.column_stack([xy,np.zeros(len(xy)),np.full(len(xy),self.route.map_id)])
        # The bridge applies the simulator steering sign; tracker stays in ROS SI convention.
        self.follower=Follower(data,self.speed,self.wheelbase,self.max_steer,sign=1,command_limit=self.steering_limit,
            steering_rate_per_second=self.steering_rate_per_second,**self.lookahead_policy)
        self.profile=SpeedProfile(xy,self.speed,self.corner,deceleration=.5)

    def on_redirect(self,msg):
        try:stamp=[int(v) for v in json.loads(msg.data)['route_stamp']]
        except (ValueError,KeyError,TypeError):return
        self.redirect_stamps=(self.redirect_stamps+[stamp])[-4:]
        # notice after its route: continue now
        if stamp==self.route_stamp and self.route_continues and self.route is not None and not self.active:
            self.continue_redirected_mission()

    def continue_redirected_mission(self):
        """Re-arm the mission on the redirected route exactly as an automatic start does."""
        self.route_continues=False
        if not (self.drive_enabled and self.lattice_enabled):return
        self.started=True
        self.auto_pending_until=time.monotonic()+8.
        try:self.activate_or_recover();self.auto_pending_until=0.;self.alignment_pending=False
        except ValueError as error:self.reason='REDIRECT: waiting for the new local plan: '+str(error)

    def on_route(self,msg):
        # a started mission continues only on a route announced by /navigation/route_redirect
        mission_live=bool(self.started or self.active);self.route_continues=False
        self.goal_braking=None
        self.pose_recovery_stamp=None
        self.cancel_steering_alignment()
        if self.speed_limit_hold is not None:self.speed_limit_hold.reset()
        if self.corner_hold is not None:self.corner_hold.reset()
        self.corner_hold_context=None
        self.cancel_recovery();self.recovery_successes=0
        self.data_hold.cancel();self.obstacle_hold.cancel()
        self.active=False;self.started=False;self.command_speed=0.;self.follower=None;self.last_filtered_steer=0.
        self.last_course_bias=0.;self.last_course_anchor=None
        self.route=None;self.local=None;self.local_follower=None;self.local_key=None;self.auto_pending_until=0.
        self.route_stamp=[msg.header.stamp.sec,msg.header.stamp.nanosec]
        try:
            if not msg.poses:
                self.reason='WAIT ROUTE';return
            if msg.header.frame_id!=self.frame or msg.map_id<0:
                raise ValueError('Route frame or map identifier invalid')
            xy=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses],float)
            if len(xy)<5 or not np.isfinite(xy).all():raise ValueError('Invalid route points')
            distance=np.linalg.norm(np.diff(xy,axis=0),axis=1)
            if np.any(distance<1e-5) or distance.max()>3 or distance.sum()<2:
                raise ValueError('Route has duplicate/disconnected points or is too short')
            self.route=msg;self.make_follower();self.reason='READY: preview, manual start required'
            self.route_continues=mission_live
            if mission_live and self.route_stamp in self.redirect_stamps:
                self.continue_redirected_mission();return
            if self.auto_start and self.drive_enabled:
                try:
                    age=self.get_clock().now().nanoseconds/1e9-(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9)
                    if not -.5<=age<=3.:raise ValueError('Automatic start requires a newly generated route (<=3s)')
                    if self.lattice_enabled:self.auto_pending_until=time.monotonic()+8.-max(0.,age)
                    self.activate_or_recover();self.auto_pending_until=0.;self.alignment_pending=False
                except ValueError as error:
                    self.reason='READY: auto start blocked: '+str(error)
        except ValueError as error:
            self.route=None;self.reason=str(error)

    def on_execution_status(self,msg):
        # This diagnostic can only preserve an existing wait. It cannot arm
        # driving or supply geometry, speed, occupancy or brake authority.
        try:
            d=json.loads(msg.data)
            self.last_accident_wait=((int(d['route_ns']),int(d['result_ns']))
                                     if d.get('waiting_for_accident_gap') else None)
            if not d.get('active_path_valid'):return
            if d.get('merge_candidate_tag') not in ('ACCIDENT_LANE_CHANGE','ACCIDENT_RETURN'):
                self.last_accident_result=None
                return
            self.last_accident_result=(int(d['route_ns']),int(d['result_ns']))
        except (ValueError,TypeError,KeyError,AttributeError):
            self.last_accident_result=None

    def recent_accident_result(self, result):
        if not result or not self.route_stamp:return False
        route=self.route_stamp[0]*10**9+self.route_stamp[1]
        return (route==result[0] and
                0<=self.get_clock().now().nanoseconds-result[1]<=500_000_000)

    def on_local(self,msg):
        if self.local is not None:
            old=self.local.header.stamp;new=msg.header.stamp
            if (new.sec,new.nanosec)<(old.sec,old.nanosec):return
        self.local=msg;self.local_rx=time.monotonic()
        self.plan_received_ns=self.get_clock().now().nanoseconds

    def on_safety(self,msg):
        try:
            value=json.loads(msg.data)
            if not isinstance(value,dict):raise ValueError('Invalid safety status')
            self.safety_status=value;self.safety_rx=time.monotonic()
        except (ValueError,TypeError):self.safety_status=None

    def ready_safety(self):
        eff_max=(self.road_speed.ceiling_kmh if (self.road_speed.enabled and self.local is not None
            and math.isfinite(self.local.target_speed_mps)and self.local.target_speed_mps*3.6>self.speed)
            else self.speed)
        if not self.safety_enabled:return eff_max
        value=self.safety_status
        if value is None or time.monotonic()-self.safety_rx>.3:raise ValueError('Safety feedback missing/stale')
        if value.get('emergency_latched'):raise ValueError('SAFETY LATCH: stop and reset required')
        if not value.get('input_valid'):raise ValueError('Safety input missing/stale')
        if value.get('emergency'):raise ValueError('SAFETY: insufficient braking space')
        limit=value.get('safe_speed_limit_mps')
        if not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit<0:raise ValueError('Safety limit invalid')
        return min(eff_max,limit*3.6)

    def ready_local(self):
        msg=self.local;now=self.get_clock().now().nanoseconds/1e9
        barrier=getattr(self,'pose_recovery_stamp',None)
        if barrier is not None and (msg is None or
                msg.header.stamp.sec+msg.header.stamp.nanosec/1e9<barrier or
                msg.obstacle_stamp.sec+msg.obstacle_stamp.nanosec/1e9<barrier):
            raise ValueError('BLOCKED: WAIT_FRESH_PLAN_AFTER_POSE_CHANGE')
        if msg is None:raise ValueError('WAIT LATTICE')
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        obstacle=msg.obstacle_stamp.sec+msg.obstacle_stamp.nanosec/1e9
        if (msg.header.frame_id!=self.frame or msg.map_id!=self.route.map_id
                or [msg.route_header.stamp.sec,msg.route_header.stamp.nanosec]!=self.route_stamp):raise ValueError('Lattice route/map mismatch')
        # A stop result need not carry drivable geometry or an obstacle stamp.
        # Preserve its actual reason (including FINISHED) rather than treating
        # every explicit stop as a missing-data interruption/restart cycle.
        if (self.terminal_pid_stop and self.safety_enabled and self.active and msg.valid and msg.blocked
                and msg.status=='FINISHED' and msg.terminal and self.local_follower is not None
                and self.local_follower.terminal and self.state is not None
                and time.monotonic()-self.local_rx<=.5 and 0<=now-stamp<=.5
                and abs(self.state.twist.linear.x)<=1.0):
            p=self.state.pose.position
            if np.linalg.norm(self.local_follower.xy[-1]-[p.x,p.y])<.8:
                self.local_follower.done=True
                return self.local_follower,0.
        if not msg.valid or msg.blocked:raise ValueError(msg.status or 'Lattice blocked')
        if (time.monotonic()-self.local_rx>1.5 or not 0<=now-stamp<=1.5
                or not (0<obstacle<=now) or (age_stop_enabled(self) and now-obstacle>1.5)):raise ValueError('Lattice/obstacle input stale')
        if not math.isfinite(msg.target_speed_mps) or not 0<msg.target_speed_mps<=self.road_speed.ceiling_kmh/3.6+.001:raise ValueError('Lattice speed invalid')
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec)
        if self.local_key!=key:
            if not 3<=len(msg.poses)<=1000:raise ValueError('Invalid local path length')
            xy=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses],float)
            distance=np.linalg.norm(np.diff(xy,axis=0),axis=1)
            if not np.isfinite(xy).all() or np.any(distance<1e-5) or distance.max()>1.5:raise ValueError('Invalid local path geometry')
            terminal=bool(msg.terminal and self.route is not None and self.route.poses
                and math.hypot(float(xy[-1,0])-self.route.poses[-1].pose.position.x,
                               float(xy[-1,1])-self.route.poses[-1].pose.position.y)<=2.0)
            previous=self.local_follower
            if (previous is not None and previous.terminal == terminal
                    and previous.speed == self.speed and np.array_equal(previous.xy, xy)):
                self.local_key = key
                eff_speed_kmh=(min(self.road_speed.ceiling_kmh,max(self.speed,msg.target_speed_mps*3.6))
                    if self.road_speed.enabled else self.speed)
                return previous, min(eff_speed_kmh, msg.target_speed_mps*3.6)
            preview,minimum=local_pursuit_limits(msg.status,msg.target_speed_mps,self.turn_preview_angle,self.minimum_lookahead)
            self.local_follower=Follower(np.column_stack([xy,np.zeros(len(xy)),np.full(len(xy),msg.map_id)]),self.speed,self.wheelbase,self.max_steer,sign=1,command_limit=self.steering_limit,
                curvature_lookahead=self.curvature_lookahead,turn_preview_angle=preview,minimum_lookahead=minimum,terminal=terminal,
                steering_rate_per_second=self.steering_rate_per_second,lane_change=msg.status!='FOLLOW_GLOBAL',**self.lookahead_policy)
            self.local_follower.steer=self.last_emitted_steer
            self.local_follower.filtered_steer=self.last_filtered_steer
            self.local_follower.course_bias=self.last_course_bias
            self.local_follower.course_anchor=self.last_course_anchor
            if previous is not None:
                if previous.filtered_steer is not None:
                    self.local_follower.filtered_steer=previous.filtered_steer
                self.local_follower.course_bias=previous.course_bias
                self.local_follower.course_anchor=previous.course_anchor
                # A refreshed geometry is not a restart of motion supervision.
                self.local_follower.last_position=previous.last_position
                self.local_follower.last_motion_stamp=previous.last_motion_stamp
                self.local_follower.last_speed=previous.last_speed
                self.local_follower.fault=previous.fault
                # The fast executor often republishes the same path with a
                # cropped prefix. Rebase progress only on verified identical
                # segments; a genuinely changed path gets a fresh projection.
                matches=np.flatnonzero(np.linalg.norm(previous.xy-xy[0],axis=1)<1e-6)
                for begin in matches:
                    count=min(len(xy),len(previous.xy)-begin)
                    if (count>=2 and np.allclose(xy[:count],previous.xy[begin:begin+count],rtol=0.,atol=1e-6)
                            and previous.arc[begin]<=previous.progress<=previous.arc[begin+count-1]):
                        self.local_follower.started=previous.started
                        self.local_follower.progress=previous.progress-previous.arc[begin]
                        break
            self.local_key=key
        eff_speed_kmh=(min(self.road_speed.ceiling_kmh,max(self.speed,msg.target_speed_mps*3.6))
            if self.road_speed.enabled else self.speed)
        return self.local_follower,min(eff_speed_kmh,msg.target_speed_mps*3.6)

    def values(self):
        pose=fresh_state(self,self.state,self.rx,self.frame)
        if self.route is None or self.state.map_id!=self.route.map_id:
            raise ValueError('Route missing or map changed')
        return np.array(pose,float)

    def activate(self):
        if not self.drive_enabled:raise ValueError('Preview only: restart with drive_enabled:=true')
        pose=self.values()
        self.ready_safety()
        if self.lattice_enabled:follower,_=self.ready_local()
        else:self.make_follower();follower=self.follower
        # Validate entry without spending an extra steering-rate step. Only a
        # published active command advances the actuator's steering memory.
        steer=follower.steer;filtered_steer=follower.filtered_steer
        stamp=self.state.header.stamp
        _,_,stop=follower.command(pose,self.state.map_id,.05,stamp.sec+stamp.nanosec/1e9)
        follower.steer=steer;follower.filtered_steer=filtered_steer
        if stop:raise ValueError(follower.reason)
        self.active=True;self.started=True;self.data_hold.cancel();self.obstacle_hold.cancel()
        self.recovery_armed=True
        self.last_stop_reason=''
        self.command_speed=max(0.,min(self.speed,pose[3]*3.6))
        self.reason='ACTIVE: MGeo route following'

    def start(self,req,res):
        self.goal_braking=None
        self.cancel_recovery()
        if self.speed_limit_hold is not None:self.speed_limit_hold.reset()
        if self.corner_hold is not None:self.corner_hold.reset()
        self.corner_hold_context=None
        try:
            # Explicit restart may clear a motion fault after repositioning.
            self.local_follower=None;self.local_key=None
            self.recovery_successes=0
            self.activate_or_recover();res.success=True
        except ValueError as error:
            self.active=False;self.command_speed=0.;self.reason=str(error);res.success=False
            if (self.drive_enabled and self.lattice_enabled and self.resume_started_mission
                    and self.route is not None and not (self.safety_status or {}).get('emergency_latched')
                    and (self.reason=='BLOCKED' or self.reason.startswith('BLOCKED:')
                         or self.reason in ('WAIT LATTICE','Lattice/obstacle input stale'))):
                # Acknowledge enrollment while temporarily blocked so ego
                # departs immediately the instant a validated path opens.
                self.started=True
                self.accident_wait_route=list(self.route_stamp)
                self.obstacle_hold.deadline=float('inf')
                self.obstacle_hold.interrupted(time.monotonic(),False)
                self.reason='WAIT: mission armed, waiting for a validated safe path'
                res.success=True
            elif self.drive_enabled and self.route is None and self.auto_start:
                self.reason='ARMED: waiting for 2D Goal Pose in RViz'
                res.success=True
            elif (self.drive_enabled and self.lattice_enabled and not (self.safety_status or {}).get('emergency_latched')
                    and ('GUARD_PREVIEW_NO_BRAKING_SPACE' in str(error) or str(error)=='SAFETY: insufficient braking space')
                    and self.state is not None and abs(self.state.twist.linear.x)<.05
                    and self.alignment_client.service_is_ready()):
                self.alignment_future=self.alignment_client.call_async(Trigger.Request());self.alignment_pending=True
                self.auto_pending_until=time.monotonic()+5.
                self.reason='ALIGN_STEERING: brakes held, waiting for checked steering';res.success=True
        res.message=self.reason;return res

    def activate_or_recover(self):
        """An explicit mission may queue recovery, never drive through a latch.

        This is called only by start/new-goal intent, not by ordinary preview
        ticks. In particular a manual stop does not rearm itself afterwards.
        """
        try:
            self.activate();return
        except ValueError as error:
            # A latch masked by another wait (e.g. a fresh plan after a pose
            # change) must still arm recovery, or the mission never departs.
            if not (str(error).startswith('SAFETY LATCH:') or (self.safety_status or {}).get('emergency_latched')):raise
        value=self.safety_status or {};event=value.get('latch_trigger') or {}
        if not (self.auto_safety_recovery and self.drive_enabled
                and self.safety_enabled and self.lattice_enabled
                and isinstance(event,dict) and value.get('emergency_latched')
                and value.get('input_valid') and not value.get('emergency')
                and 0<=time.monotonic()-self.safety_rx<=.3
                and recoverable_safety_event(event,self.recover_clearance_near_miss)
                and event.get('reason')=='EMERGENCY_BRAKE' and not event.get('diagnostic_error')):
            raise ValueError('SAFETY LATCH: conditional recovery unavailable')
        pose=self.values()
        if abs(pose[3])>=.1:raise ValueError('Conditional recovery requires a stopped vehicle')
        self.ready_local()
        self.active=False;self.command_speed=0.;self.started=True;self.recovery_armed=True
        self.recovery_state='WAIT_SAFE_STOP';self.reason='Waiting for independently validated safety recovery'

    def stop(self,req,res):
        self.goal_braking=None
        self.cancel_steering_alignment()
        self.cancel_recovery()
        if self.speed_limit_hold is not None:self.speed_limit_hold.reset()
        if self.corner_hold is not None:self.corner_hold.reset()
        self.corner_hold_context=None
        self.data_hold.cancel();self.obstacle_hold.cancel()
        self.active=False;self.started=False;self.command_speed=0.;self.auto_pending_until=0.;self.reason='Stopped by user'
        res.success=True;res.message=self.reason;return res

    def cancel_steering_alignment(self):
        if hasattr(self,'alignment_cancel_client') and self.alignment_cancel_client.service_is_ready():
            self.alignment_cancel_client.call_async(Trigger.Request())
        self.alignment_pending=False;self.alignment_future=None

    def update_steering_alignment(self):
        if not self.alignment_pending:return
        if not self.auto_pending_until or time.monotonic()>self.auto_pending_until:
            self.cancel_steering_alignment();return
        future=self.alignment_future
        if future is not None and future.done():
            response=future.result();self.alignment_future=None
            if response is None or not response.success:
                self.auto_pending_until=0.;self.reason='Steering alignment rejected: '+(response.message if response else 'no response')
                self.cancel_steering_alignment();return
        value=self.safety_status or {};now=self.get_clock().now().nanoseconds/1e9
        k=value.get('sent_curvature');stamp=value.get('sent_stamp_s')
        if (value.get('input_valid') is True and self.state is not None and value.get('sent_map_id')==self.state.map_id
                and time.monotonic()-self.safety_rx<=.3 and isinstance(k,(int,float)) and math.isfinite(k)
                and isinstance(stamp,(int,float)) and 0<=now-stamp<=.2):
            self.last_emitted_steer=float(np.clip(math.atan(k*self.wheelbase)/math.radians(self.max_steer),-self.steering_limit,self.steering_limit))

    def cancel_recovery(self):
        self.recovery_armed=False;self.recovery_hold.cancel();self.recovery_probe=None
        if self.recovery_future is not None:self.recovery_future.cancel()
        self.recovery_future=None;self.recovery_route=None;self.recovery_resume_pending=False
        self.recovery_event=None
        self.recovery_observed_at=None;self.recovery_requested_at=None;self.recovery_requested_speed=None;self.recovery_requested_event=None
        self.recovery_speed_ceiling=None;self.recovery_resumed_at=None
        self.recovery_state='DISABLED' if not self.auto_safety_recovery else 'DISARMED'

    def prepare_safety_recovery(self,now):
        """Prepare inactive intent; the bridge independently authorizes reset.

        A fresh global/local path alone cannot clear a latch. No actuator
        memory is advanced by this preview, and a user stop/new route cancels
        pending recovery before another tick can reactivate the mission.
        """
        self.recovery_probe=None
        if not (self.auto_safety_recovery and self.drive_enabled
                and self.safety_enabled and self.lattice_enabled and self.started and self.recovery_armed):
            self.recovery_hold.cancel();self.recovery_observed_at=None;return
        route=tuple(self.route_stamp or ())
        if self.recovery_future is not None:
            if self.recovery_route!=route:
                self.cancel_recovery();return
            if self.recovery_future.done():
                try:
                    response=self.recovery_future.result();accepted=response.success
                    self.recovery_last_response=response.message
                except Exception as error:
                    accepted=False;self.recovery_last_response=str(error)
                self.recovery_future=None;self.recovery_hold.cancel()
                if accepted:
                    self.recovery_successes+=1;self.recovery_resume_pending=True
                else:self.recovery_state='BRIDGE_REJECTED'
            elif now-self.recovery_requested_at>self.recovery_timeout:
                # Cancellation cannot undo a server-side result. Disarm this
                # mission so a late reset can never cause an automatic start.
                self.cancel_recovery();self.recovery_state='RPC_TIMEOUT_DISARMED';return
        if self.recovery_resume_pending:
            if now-self.recovery_requested_at>self.recovery_timeout:
                self.cancel_recovery();self.recovery_state='RESTART_TIMEOUT_DISARMED';return
            approved=(self.safety_status or {}).get('last_recovery') or {}
            if not isinstance(approved,dict):
                self.recovery_state='WAIT_BRIDGE_RESTART_EVIDENCE';return
            speed=approved.get('target_speed_mps')
            if (not isinstance(speed,(int,float)) or isinstance(speed,bool) or not math.isfinite(speed)
                    or speed<=0 or self.recovery_requested_event is None or approved.get('event_stamp_s')!=self.recovery_requested_event
                    or self.recovery_requested_speed is None):
                self.recovery_state='WAIT_BRIDGE_RESTART_EVIDENCE';return
            self.recovery_speed_ceiling=min(speed,self.recovery_requested_speed)*3.6
            try:self.activate()
            except ValueError:
                self.recovery_state='WAIT_FRESH_RESTART';return
            self.recovery_resumed_at=now
            self.recovery_resume_pending=False;self.recovery_state='RESUMED';return
        value=self.safety_status or {}
        if not value.get('emergency_latched'):return
        if self.recovery_successes>=self.recovery_limit:
            self.recovery_hold.cancel();self.recovery_state='RECOVERY_LIMIT_REACHED';return
        event=value.get('latch_trigger') or {}
        if not isinstance(event,dict):
            self.recovery_hold.cancel();self.recovery_observed_at=None;self.recovery_state='WAIT_ORIGINAL_EVIDENCE';return
        allowed_trigger=recoverable_safety_event(event,self.recover_clearance_near_miss)
        if (self.active or now-self.safety_rx>.3 or not value.get('input_valid') or value.get('emergency')
                or not allowed_trigger or event.get('reason')!='EMERGENCY_BRAKE'
                or event.get('diagnostic_error')):
            self.recovery_hold.cancel();self.recovery_observed_at=None;self.recovery_state='WAIT_SAFE_STOP';return
        try:
            pose=self.values()
            if abs(pose[3])>=.1:raise ValueError('Vehicle is moving')
            if event.get('map_id')!=self.state.map_id or not isinstance(event.get('obstacle_stamp_ns'),int) or event['obstacle_stamp_ns']<=0:
                raise ValueError('Invalid original emergency evidence')
            follower,cap=self.ready_local()
            scan=self.local.obstacle_stamp.sec*10**9+self.local.obstacle_stamp.nanosec
            if scan<=event.get('obstacle_stamp_ns',0):raise ValueError('No newer observation')
            # Probe a copy: inactive steering intent is not a sent actuator.
            preview=deepcopy(follower);preview.steer=self.last_emitted_steer
            stamp=self.state.header.stamp
            _,steer,stop=preview.command(pose,self.state.map_id,.05,stamp.sec+stamp.nanosec/1e9)
            if stop:raise ValueError(preview.reason)
            speed=min(cap,self.speed,self.recovery_probe_speed*3.6)/3.6
            if not math.isfinite(speed) or speed<=0:raise ValueError('No positive restart target')
        except ValueError as error:
            self.recovery_hold.cancel();self.recovery_observed_at=None;self.recovery_state='WAIT_VALID_RESTART: '+str(error);return
        key=(event.get('state_stamp_ns'),event.get('map_id'),route)
        if self.recovery_event!=key:
            self.recovery_hold.cancel();self.recovery_event=key
        if self.recovery_observed_at is not None and not 0<=now-self.recovery_observed_at<=.3:
            self.recovery_hold.cancel()
        self.recovery_observed_at=now
        self.recovery_probe=(speed,steer*math.radians(self.max_steer))
        if self.recovery_future is not None:
            self.recovery_state='REQUESTED';return
        if not self.recovery_hold.deadline:self.recovery_hold.deadline=float('inf')
        self.recovery_state='VERIFYING_RESTART'
        if self.recovery_hold.ready(now,scan) and self.recovery_client.service_is_ready():
            self.recovery_route=route
            self.recovery_requested_at=now;self.recovery_requested_speed=speed
            self.recovery_requested_event=event.get('captured_at')
            self.recovery_future=self.recovery_client.call_async(Trigger.Request())
            self.recovery_state='REQUESTED'

    def corner_speed_limit(self,requested,follower,pose,steer,now,scan):
        if self.corner_hold is None:return requested
        heading=np.unwrap(np.arctan2(np.gradient(follower.xy[:,1]),np.gradient(follower.xy[:,0])))
        # Check far enough ahead for the proposed speed increase, rather than
        # letting a low held speed shorten proof of the next bend.
        window=max(2.,2.+max(abs(pose[3]),requested)*.8)+3.5
        ahead=(follower.arc>=follower.progress)&(follower.arc<=follower.progress+window)
        angles=heading[ahead]
        planned_curvature=np.abs(np.gradient(heading,follower.arc))
        future_k=float(planned_curvature[ahead].max()) if ahead.any() else float('inf')
        if not math.isfinite(future_k):
            # Missing geometry must not manufacture a zero ceiling that can
            # poison a later valid corner episode.
            raise ValueError('Corner preview geometry unavailable')
        span=float(np.ptp(angles)) if len(angles)>1 else 0.
        heading_error=abs((pose[2]-float(np.interp(follower.progress,follower.arc,heading))+math.pi)%(2*math.pi)-math.pi)
        aligned=heading_error<=math.radians(8.)
        commanded=math.tan(steer*math.radians(self.max_steer))/self.wheelbase
        threshold=self.corner_lateral_accel/(self.speed/3.6)**2
        feedback=self.safety_status or {};clock=self.get_clock().now().nanoseconds/1e9
        finite=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
        values=[feedback.get(k) for k in ('stamp_s','state_stamp_s','measured_curvature')]
        fresh=(feedback.get('input_valid') is True and type(feedback.get('map_id')) is int and feedback.get('map_id')==self.state.map_id
            and 0<=now-self.safety_rx<=.3 and all(finite(v) for v in values)
            and 0<=clock-values[0]<=.3 and 0<=clock-values[1]<=.3)
        measured=float(values[2]) if fresh else None
        # Below .5m/s the bridge substitutes zero curvature. Exit evidence
        # then comes from actual heading + sufficient straight path + command,
        # never from treating that substituted zero as a measured unwind.
        observed_turn=bool(fresh and abs(pose[3])>.5 and abs(measured)>threshold)
        turning=bool(span>self.turn_preview_angle or abs(commanded)>threshold or observed_turn)
        enough=follower.arc[-1]-follower.progress>=window
        straight=bool(span<=self.turn_preview_angle and future_k<=threshold and abs(commanded)<=threshold and aligned and enough)
        release=bool(fresh and straight and (abs(pose[3])<=.5 or abs(measured)<=threshold))
        if getattr(self,'corner_angle_speed_profile',False):
            release=bool(release and getattr(follower,'cross_track',float('inf'))<=.25)
        hard_limit=feedback.get('safe_speed_limit_mps')
        normal=(fresh and feedback.get('emergency') is False and feedback.get('emergency_latched') is False
            and finite(hard_limit) and hard_limit>=0.)
        curvature=max(future_k,abs(commanded),abs(measured) if measured is not None else float('inf'))
        curvature_limit=math.sqrt(self.corner_lateral_accel/max(curvature,1e-6))
        current_curvature=max(abs(commanded),abs(measured) if measured is not None else float('inf'))
        current_limit=math.sqrt(self.corner_lateral_accel/max(current_curvature,1e-6))
        angle_profile=getattr(self,'corner_angle_speed_profile',False)
        immediate_request=(min(requested,hard_limit) if angle_profile else min(requested,hard_limit,current_limit)) if normal else requested
        ramp_limit=min(immediate_request,curvature_limit) if normal and not angle_profile else immediate_request
        if angle_profile and normal and current_curvature>=.08:
            # Include actual tight steering even while an exit error prevents
            # speed recovery. The old comfort cap remains off on mild bends.
            tracking_limit=math.sqrt(getattr(self,'corner_tracking_lateral_accel',4.5)/max(current_curvature,1e-6))
            immediate_request=min(immediate_request,tracking_limit)
            ramp_limit=min(ramp_limit,tracking_limit)
        held=self.corner_hold.status
        held_cap=held.get('cap_mps')
        active_episode=held.get('state') in ('TURN_HOLD','TURN_RAMP') and finite(held_cap)
        unbounded_clearance=(feedback.get('reason')=='CLEAR' and 'clearance_m' in feedback
            and feedback['clearance_m'] is None)
        finite_recovery=False;finite_headroom=None;finite_reserve=None
        # Optional finite-clearance increases keep an additional speed reserve
        # for one reaction/sensor interval. This only tightens the increase
        # ceiling; the independent guardian and immediate reductions remain.
        if getattr(self,'corner_finite_clearance_recovery_enabled',False) and normal:
            clearance=feedback.get('clearance_m');age=feedback.get('sensor_age_s')
            reaction=getattr(self,'corner_recovery_reaction',.35);rate=self.corner_hold.increase_rate_mps2
            if (feedback.get('reason') in ('CLEAR','FOLLOWING_DISTANCE_LIMIT')
                    and finite(clearance) and clearance>0 and finite(age) and 0<=age<=.5
                    and finite(reaction) and reaction>0 and finite(rate) and rate>0):
                finite_reserve=reaction+age
                finite_headroom=hard_limit-rate*finite_reserve
                if finite(finite_headroom) and finite_headroom>0:
                    ramp_limit=min(ramp_limit,finite_headroom);finite_recovery=True
        # Bounded recovery still requires fresh normal feedback, an aligned
        # sufficient path window and no actual overspeed at the proposed cap.
        # A ceiling below the curvature-observation threshold cannot require
        # motion above that threshold to recover. Fresh sent steering plus the
        # already checked path and independent braking headroom permit only a
        # small bounded ramp; do not mistake substituted zero for an unwind.
        sent=feedback.get('sent_curvature');sent_stamp=feedback.get('sent_stamp_s')
        checked_profile=bool(angle_profile and normal and feedback.get('reason')=='DISABLED'
            and aligned and enough and getattr(follower,'cross_track',float('inf'))<=.25)
        low_speed_ramp=bool(getattr(self,'corner_low_speed_ramp_enabled',False) and normal and active_episode
            and held_cap<=.5 and abs(pose[3])<=.5 and aligned and enough
            and finite(sent) and finite(sent_stamp) and 0<=clock-sent_stamp<=.3
            and abs(sent-commanded)<=.01 and (unbounded_clearance or finite_recovery or checked_profile))
        if low_speed_ramp:ramp_limit=min(ramp_limit,.75)
        # With the optional bridge governor disabled, CLEAR/clearance evidence
        # is intentionally absent. The upstream checked angle profile still
        # owns a fresh speed ceiling. Permit its recovery through a mild bend
        # only after heading/position and actual steering have settled.
        profile_recovery=bool(checked_profile and (low_speed_ramp or
            abs(pose[3])>.5 and measured is not None and abs(commanded-measured)<=.025))
        if profile_recovery and not low_speed_ramp:
            # The validated distance-based profile already anticipates the
            # upcoming bend. A single peak anywhere in the preview window
            # must not lock the entire roundabout to a previous crawl cap.
            tracking_limit=math.sqrt(getattr(self,'corner_tracking_lateral_accel',4.5)/max(current_curvature,1e-6))
            ramp_limit=min(ramp_limit,tracking_limit)
        ramp_ready=bool(normal and active_episode and ramp_limit>held_cap and aligned and enough and (abs(pose[3])>.5 or low_speed_ramp) and abs(pose[3])<=ramp_limit
            and (unbounded_clearance or finite_recovery or profile_recovery))
        # Upcoming curvature restricts an increase; the existing distance-based
        # speed profile still schedules deceleration before the bend. Do not
        # replace that profile with the minimum speed of the entire window.
        hold_request=ramp_limit if ramp_ready else immediate_request
        value=self.corner_hold.update(hold_request,now,scan,turning,release,ramp_ready=ramp_ready)
        self.corner_hold_context=dict(future_heading_span_rad=span,future_path_max_curvature=future_k if math.isfinite(future_k) else None,commanded_curvature=commanded,
            measured_curvature=measured,curvature_threshold=threshold,feedback_fresh=bool(fresh),
            sufficient_path_window=bool(enough),heading_aligned=bool(aligned),turning=turning,release_ready=release,
            ramp_ready=ramp_ready,ramp_limit_mps=ramp_limit,curvature_limit_mps=curvature_limit,
            finite_clearance_recovery=bool(finite_recovery),finite_clearance_headroom_mps=finite_headroom,
            finite_clearance_reserve_s=finite_reserve,low_speed_ramp=low_speed_ramp,
            checked_profile_recovery=profile_recovery,tracking_error_m=getattr(follower,'cross_track',None),
            heading_error_rad=heading_error,computed_at_s=clock)
        return value

    def status_service(self,req,res):
        res.success=True;res.message=self.status_text();return res

    def status_text(self):
        return json.dumps({'source_node':'path_tracker','message':self.reason,'active':self.active,'started':self.started,'last_stop_reason':self.last_stop_reason,'data_hold':bool(self.data_hold.deadline),'obstacle_wait':bool(self.obstacle_hold.deadline),
                           'command_trace':getattr(self,'trace_command',None),
                           'active_target_speed_mps':self.command_speed/3.6 if self.active else 0.,
                           'speed_limit_sources':getattr(self,'speed_limit_sources',None),
                           'controller_inhibited':not self.active,'fsm_stop_input':(self.traffic_reason if self.traffic_enabled else None),
                           'traffic_light_constraint':self.traffic_constraint if self.traffic_enabled else None,
                           'safety_recovery_state':self.recovery_state,'safety_recovery_count':self.recovery_successes,
                           'safety_recovery_last_response':self.recovery_last_response,
                           'restart_speed_ceiling_kmh':self.recovery_speed_ceiling,
                           'corner_speed_hold':self.corner_hold.status if self.corner_hold is not None else None,
                           'corner_hold_context':self.corner_hold_context,
                           'speed_hold_requested_mps':self.speed_hold_requested,
                           'speed_hold_ceiling_mps':self.speed_limit_hold.held_mps if self.speed_limit_hold is not None else None,
                           'fixed_speed':self.fixed_speed,'max_speed_kmh':self.speed,'drive_enabled':self.drive_enabled,'auto_start':self.auto_start,'lattice_enabled':self.lattice_enabled,
                           'hold_steering_on_stop':self.hold_steering_on_stop,'last_emitted_steer':self.last_emitted_steer,
                           'steering_rate_per_second':self.steering_rate_per_second,
                           'safety':self.safety_status,'route_stamp':self.route_stamp})

    def tick(self):
        cruise=self.road_speed.speed(self.state)if self.road_speed.enabled else self.speed
        if cruise!=self.speed:
            self.speed=cruise
            for follower in (self.follower,self.local_follower):
                if follower is not None:follower.speed=cruise
            if self.follower is not None:self.profile=SpeedProfile(self.follower.xy,cruise,self.corner,deceleration=.5)
        self.speed_limit_sources={}
        self.update_steering_alignment()
        self.prepare_safety_recovery(time.monotonic())
        was_active=self.active
        if self.active or not self.started or not self.obstacle_hold.deadline:
            self.accident_wait_route=None
        now=time.monotonic();dt=min(.2,max(.001,now-self.last));self.last=now
        speed=0.;angle=0.;stop=True
        if self.auto_pending_until:
            if time.monotonic()>self.auto_pending_until:
                self.auto_pending_until=0.;self.reason='Automatic start timed out: local plan not ready'
            else:
                try:self.activate_or_recover();self.auto_pending_until=0.;self.alignment_pending=False
                except ValueError as error:
                    reason=str(error)
                    if ((reason=='BLOCKED' or reason.startswith('BLOCKED:'))
                            and not (self.auto_safety_recovery and (self.safety_status or {}).get('emergency_latched'))):
                        # A newly requested auto mission can begin with a car
                        # blocking it. Keep the obstacle wait armed, rather than
                        # silently abandoning the mission after one second.
                        self.obstacle_hold.deadline=float('inf')
                        self.accident_wait_route=list(self.route_stamp)
                        self.auto_pending_until=0.;self.started=True
                    self.reason='WAIT AUTO START: '+reason
        if self.route is not None and self.follower is not None:
            try:
                pose=self.values()
                if self.goal_braking is not None and self.active:
                    follower=self.goal_braking['follower'];cap=0.
                elif self.lattice_enabled:follower,cap=self.ready_local()
                else:follower=self.follower;cap=self.profile.at(follower.progress)
                safety_cap=self.ready_safety()
                self.speed_limit_sources.update(plan_mps=cap/3.6,safety_mps=safety_cap/3.6)
                cap=min(cap,safety_cap)
                if self.recovery_speed_ceiling is not None:
                    # Start with the target actually checked by the bridge,
                    # even if a newly published plan asks for cruise speed.
                    # Normal independent supervision takes over only after
                    # fresh post-resume feedback and observed forward motion.
                    if (self.active and self.recovery_resumed_at is not None
                            and now-self.recovery_resumed_at>=self.recovery_hold.clear_s
                            and self.safety_rx>self.recovery_resumed_at and pose[3]>.1):
                        self.recovery_speed_ceiling=None
                    else:cap=min(cap,self.recovery_speed_ceiling)
                follower.steer=self.last_emitted_steer
                if follower.filtered_steer is None:follower.filtered_steer=self.last_filtered_steer
                if follower.course_anchor is None and self.last_course_anchor is not None:
                    follower.course_bias=self.last_course_bias
                    follower.course_anchor=self.last_course_anchor
                stamp=self.state.header.stamp
                speed,steer,stop=follower.command(pose,self.state.map_id,dt,stamp.sec+stamp.nanosec/1e9)
                if follower.filtered_steer is not None:self.last_filtered_steer=follower.filtered_steer
                self.last_course_bias=follower.course_bias
                self.last_course_anchor=follower.course_anchor
                terminal_braking=bool(self.terminal_pid_stop and self.safety_enabled and self.active
                    and follower.terminal and follower.done and follower.reason=='FINISHED'
                    and .15<abs(pose[3])<=1.0
                    and (self.goal_braking is None or now<self.goal_braking['deadline']))
                if terminal_braking:
                    if self.goal_braking is None:self.goal_braking=dict(follower=follower,deadline=now+3.)
                    # The route endpoint has been reached at walking speed.
                    # Keep only zero-speed PID authority; fresh state, live
                    # guardian and traffic checks still run on every tick.
                    speed=0.;steer=self.last_emitted_steer;stop=False
                elif stop:self.goal_braking=None
                if stop:
                    if follower.done and follower.reason=='FINISHED':
                        self.started=False
                        self.cancel_recovery()
                    self.data_hold.cancel();self.obstacle_hold.cancel()
                    if self.speed_limit_hold is not None:self.speed_limit_hold.interrupted()
                hold=self.obstacle_hold if self.obstacle_hold.deadline else self.data_hold
                if not stop and hold.waiting(now):
                    stamp=self.local.obstacle_stamp if age_stop_enabled(self) else self.local.header.stamp
                    immediate_merge=bool(self.obstacle_hold.deadline and self.local is not None
                        and self.local.valid and not self.local.blocked
                        and (self.recent_accident_result(self.last_accident_result)
                             or (self.pose_recovery_stamp is None
                                 and self.local.status in ('MERGE_LOCAL','MERGE_LOCAL_FOLLOW','MERGE_FOLLOW_GLOBAL',
                                                           'FOLLOW_LOCAL','RETURN_GLOBAL','RETURN_GLOBAL_SMOOTH',
                                                           'RETURN_GLOBAL_GLOBAL_REFERENCE','FOLLOW_GLOBAL'))))
                    if immediate_merge or hold.ready(now,(stamp.sec,stamp.nanosec)):
                        self.activate()
                    else:
                        speed=0.;steer=0.;stop=True
                        self.reason='HOLD: waiting for fresh safe plans (0.3s, >=2 scans)'
                if not stop:
                    speed=0. if terminal_braking else (cap if self.fixed_speed and follower.reason!='ALIGN_STEERING' else min(speed,cap))
                    angle=steer*math.radians(self.max_steer)
                    if self.active:
                        highway_active=bool(getattr(self.road_speed,'highway',False))
                        if self.speed_limit_hold is not None and speed>0 and follower.reason=='TRACK':
                            stamp=self.local.obstacle_stamp if self.lattice_enabled else self.state.header.stamp
                            desired_mps=speed/3.6
                            self.speed_hold_requested=desired_mps
                            held_mps=self.speed_limit_hold.update(desired_mps,now,(stamp.sec,stamp.nanosec))
                            if highway_active and desired_mps>pose[3] and held_mps<pose[3]:
                                # Do not brake below actual highway speed while confirming a cleared obstacle release.
                                held_mps=min(desired_mps,max(held_mps,pose[3]))
                            speed=held_mps*3.6
                        if speed>0 and follower.reason=='TRACK' and self.corner_hold is not None:
                            stamp=self.local.obstacle_stamp if self.lattice_enabled else self.state.header.stamp
                            speed=self.corner_speed_limit(speed/3.6,follower,pose,steer,now,(stamp.sec,stamp.nanosec))*3.6
                        self.speed_limit_sources['after_holds_mps']=speed/3.6
                        rise=(self.highway_command_speed_rise if highway_active else self.command_speed_rise)
                        if pose[3]<.6 and speed>=5.4:
                            self.command_speed=max(self.command_speed,min(speed,9.0))
                        if speed>self.command_speed:
                            base_cmd=(max(self.command_speed,min(speed,max(0.,pose[3])*3.6))
                                      if highway_active and pose[3]>2.0 else self.command_speed)
                            speed=min(speed,base_cmd+dt*rise*3.6)
                        elif (highway_active and speed>=32.0
                              and (self.safety_status or {}).get('emergency') is not True
                              and (self.safety_status or {}).get('emergency_latched') is not True):
                            speed=max(speed,self.command_speed-dt*2.2*3.6)
                        # Traffic is an independent final ceiling, after fixed
                        # cruise, curve caps and release ramps. A traffic wait
                        # keeps the mission armed; manual/safety stops remain
                        # under their existing authority.
                        traffic_cap=self.traffic_speed_limit()
                        self.speed_limit_sources.update(acceleration_ramp_mps=speed/3.6,traffic_mps=traffic_cap)
                        speed=min(speed,traffic_cap*3.6)
                        self.speed_limit_sources['final_mps']=speed/3.6
                        if self.traffic_enabled and traffic_cap<=1e-6:stop=True
                        self.command_speed=speed
                    elif self.traffic_enabled:
                        traffic_cap=self.traffic_speed_limit()
                        speed=min(speed,traffic_cap*3.6)
                        if traffic_cap<=1e-6:stop=True
                    self.reason=('ACTIVE' if self.active else 'PREVIEW')+f': {follower.reason}, target={speed:.2f}km/h'
                    if self.traffic_enabled:self.reason+='; TRAFFIC: '+self.traffic_reason
                else:
                    self.active=False;self.command_speed=0.
                    if not (self.data_hold.deadline or self.obstacle_hold.deadline):self.reason=follower.reason
                target=PoseStamped();target.header.frame_id=self.frame
                target.header.stamp=self.get_clock().now().to_msg()
                target.pose.position.x=float(follower.target[0])
                target.pose.position.y=float(follower.target[1]);target.pose.orientation.w=1.
                self.target_pub.publish(target)
            except ValueError as error:
                if self.speed_limit_hold is not None:self.speed_limit_hold.interrupted()
                reason=str(error)
                retryable=reason in ('Safety feedback missing/stale','Safety input missing/stale','Lattice/obstacle input stale','STOP: Obstacle input stale',
                                     'Vehicle state stale','STOP: Vehicle state stale','STOP: Pose gap at scan time')
                if reason in ('Vehicle state missing or invalid','STOP: Vehicle state missing or invalid'):
                    retryable=self.state is not None and self.state.status==CmdAndPoseVel.STALE
                # Explicit /mgeo/start enrolls this mission as well. Initial
                # preview and manual stop both leave started=False; neither
                # can arm a restart. No latch reset is introduced here.
                automatic=(self.auto_start or self.resume_started_mission and self.started) and self.drive_enabled and self.lattice_enabled
                blocked=reason=='BLOCKED' or reason.startswith('BLOCKED:')
                # A non-latched guardian emergency (e.g. stopped mid-turn, the
                # straight stationary projection meets the curb) must not end an
                # automatic mission: keep the wait armed; activation still needs
                # the guardian to report no emergency.
                safety_wait=bool(automatic and reason=='SAFETY: insufficient braking space'
                    and not (self.safety_status or {}).get('emergency_latched'))
                if automatic and (blocked or safety_wait) and (was_active or self.started or self.obstacle_hold.deadline or self.data_hold.waiting(now)):
                    if self.started and self.recent_accident_result(self.last_accident_result):
                        self.accident_wait_route=list(self.route_stamp)
                    self.data_hold.cancel()
                    self.obstacle_hold.deadline=float('inf')
                    self.obstacle_hold.since=None;self.obstacle_hold.scan=None;self.obstacle_hold.scans=0
                elif (automatic and retryable and (self.obstacle_hold.deadline or (self.started and
                      ((was_active or self.data_hold.deadline)
                       and self.recent_accident_result(self.last_accident_result))))):
                    # Keep yield/obstacle wait armed across intermittent 1-frame stale inputs;
                    # never downgrade an indefinite yield-line hold into a 1s expiring data_hold!
                    if self.started and self.recent_accident_result(self.last_accident_result):
                        self.accident_wait_route=list(self.route_stamp)
                    self.data_hold.cancel()
                    self.obstacle_hold.deadline=float('inf')
                    self.obstacle_hold.interrupted(now,False)
                elif automatic and retryable:
                    was_waiting=bool(self.obstacle_hold.deadline)
                    self.obstacle_hold.cancel()
                    self.data_hold.interrupted(now,was_active or was_waiting)
                else:self.data_hold.cancel();self.obstacle_hold.cancel()
                self.active=False;self.command_speed=0.;self.goal_braking=None;self.reason=reason
                if (safety_wait and self.obstacle_hold.deadline and not self.alignment_pending
                        and self.state is not None and abs(self.state.twist.linear.x)<.05
                        and now>=getattr(self,'auto_align_next',0.) and self.alignment_client.service_is_ready()):
                    # Same checked brake-held steering alignment as an explicit start.
                    self.auto_align_next=now+3.
                    self.alignment_future=self.alignment_client.call_async(Trigger.Request());self.alignment_pending=True
                    self.auto_pending_until=time.monotonic()+5.
                    self.reason='ALIGN_STEERING: brakes held, waiting for checked steering'
        if was_active and not self.active:
            self.last_stop_reason=self.reason
            self.get_logger().warning('Driving stopped: '+self.reason)
        msg=VehicleControl();msg.header.frame_id=self.frame;msg.header.stamp=self.get_clock().now().to_msg()
        msg.map_id=self.route.map_id if self.route is not None else -1
        if stop or not self.active:
            angle=self.last_emitted_steer*math.radians(self.max_steer) if self.hold_steering_on_stop else 0.
        msg.target_speed_mps=float(speed/3.6);msg.steering_tire_angle=float(angle)
        msg.stop=stop;msg.active=self.active
        if self.recovery_probe is not None and not self.active:
            msg.target_speed_mps,msg.steering_tire_angle=self.recovery_probe
            msg.active=False;msg.stop=True  # Intent only; the latched bridge cannot actuate it.
        self.publisher.publish(msg)
        self.trace_command = dict(stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            plan_ns=(self.local.header.stamp.sec*10**9+self.local.header.stamp.nanosec if self.local else None),
            received_ns=getattr(self,'plan_received_ns',None), stop=msg.stop, active=msg.active,
            target_mps=msg.target_speed_mps, steer_rad=msg.steering_tire_angle, map_id=msg.map_id)
        self.last_emitted_steer=float(np.clip(angle/math.radians(self.max_steer),-self.steering_limit,self.steering_limit))
        for follower in (self.follower,self.local_follower):
            if follower is not None:follower.steer=self.last_emitted_steer
        self.status_pub.publish(String(data=self.status_text()))

    def destroy_node(self):
        msg=VehicleControl();msg.header.frame_id=self.frame;msg.header.stamp=self.get_clock().now().to_msg()
        if self.context.ok():
            self.publisher.publish(msg)  # bridge also monitors command timeout
        return super().destroy_node()


def main(args=None):
    run(PathTracker,args)
