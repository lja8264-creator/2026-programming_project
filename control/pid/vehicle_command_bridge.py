"""Opt-in ROS command -> MORAI UDP; preview never sends simulator commands."""
import math
import socket
import struct
import time
import json
from pathlib import Path
from collections import deque
import numpy as np
from dataclasses import asdict,replace as dc_replace

import rclpy

CURVATURE_WINDOW_S=.3
CURVATURE_WINDOW_MIN_S=.15
CURVATURE_WINDOW_MAX_S=.6
from morai_common.executor import spin as morai_spin
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, VehicleControl, TrackedObstacles, RoutePlan, LocalPlan
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.safety import VehicleEnvelope,braking_envelope,arrival_times,anticipatory_braking_cap,path_sweep
from morai_common.collision import collision_mask
from morai_common.body_clearance import observed_body_clearance
from morai_common.traffic_constraint import traffic_constraint_limit
from morai_common.steering_alignment import checked_alignment
from .longitudinal_control import acceleration_command,SpeedPID
from morai_common.road_speed import RoadSpeedClient


def load_safety_latch_event(path):
    """Restore evidence as a latch only; the file grants no driving permission."""
    try:event=json.loads(Path(path).expanduser().read_text())
    except (OSError,UnicodeError,json.JSONDecodeError) as error:
        raise ValueError('Cannot restore safety latch: '+str(error)) from error
    finite=lambda value:isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    if (not isinstance(event,dict) or event.get('reason')!='EMERGENCY_BRAKE'
            or event.get('trigger') not in ('INSUFFICIENT_BRAKING_DISTANCE','CLEARANCE_ENVELOPE')
            or not isinstance(event.get('frame_id'),str) or not event['frame_id']
            or not isinstance(event.get('obstacle_frame_id'),str) or not event['obstacle_frame_id']
            or type(event.get('map_id')) is not int or event['map_id']<0
            or any(not finite(event.get(key)) or event[key]<=0
                   for key in ('captured_at','state_stamp','obstacle_stamp','command_stamp'))
            or any(not finite(event.get(key)) or event[key]<0 for key in ('speed_mps','requested_speed_mps'))
            or not finite(event.get('measured_curvature'))
            or not isinstance(event.get('pose'),list) or len(event['pose'])!=3 or not all(finite(v) for v in event['pose'])):
        raise ValueError('Cannot restore safety latch: incomplete event evidence')
    original=event.get('braking_result')
    if (not isinstance(original,dict) or original.get('emergency') is not True
            or any(not finite(original.get(key)) or original[key]<0
                   for key in ('clearance_m','required_stopping_m','safe_speed_limit_mps','sensor_age_s'))):
        raise ValueError('Cannot restore safety latch: incomplete braking evidence')
    return event


def highway_speed_control(result, highway, maximum):
    """MORAI highway experiment: report predicted limits as diagnostics only."""
    if not highway:
        return result
    return dict(result, emergency=False, reason='MORAI_HIGHWAY_SPEED_OVERRIDE',
                highway_braking_demand=result['emergency'],
                predicted_speed_cap_mps=result['speed_cap_mps'],
                speed_cap_mps=maximum, safe_speed_limit_mps=maximum,
                highway_floor_mps=60./3.6)


def drive_target(command, safety, maximum):
    if command.stop or command.target_speed_mps <= 0.:
        return 0.
    return min(max(command.target_speed_mps, safety.get('highway_floor_mps', 0.)),
               maximum, safety['speed_cap_mps'])


def safety_latch_evidence(state, command, tracked, objects, result, curvature, now, cfg, envelope, path=None):
    """Copy the first emergency's evidence before the latch masks its reason.

    Diagnostic only: the measured-motion envelope, latch and reset policy are
    unchanged. Geometry is copied so subsequent callbacks cannot rewrite it.
    """
    p=state.pose.position;q=state.pose.orientation
    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
    measured=float(np.clip(curvature,-envelope.route_curvature_limit,envelope.route_curvature_limit))
    distance=result['clearance_m'];blocking=[]
    if distance is not None:
        # Continuous collisions are charged to a segment's earlier sample.
        # A lone footprint at that distance can therefore miss the object
        # which actually triggered the envelope. Rebuild the same original
        # 0.1m grid through that segment's endpoint (bounded by the horizon).
        speed=max(0.,state.twist.linear.x);requested=max(0.,command.target_speed_mps)
        delay=cfg['safety_reaction_s']+max(0.,result['sensor_age_s']);limit=max(speed,requested)
        horizon=max(10.,limit*limit/(2*cfg['safety_deceleration_mps2'])+delay*limit+cfg['safety_clearance_m']+3.)
        swept=(path_sweep([p.x,p.y,yaw],path,horizon) if result.get('envelope_source')=='LOCAL_PATH' and path is not None else None)
        if swept is not None:point,angle,station=swept
        else:
            station=np.r_[np.arange(0.,horizon,.1),horizon]
            local=(np.column_stack([station,np.zeros(len(station))]) if abs(measured)<1e-5 else
                   np.column_stack([np.sin(measured*station)/measured,(1.-np.cos(measured*station))/measured]))
            c,s=math.cos(yaw),math.sin(yaw)
            point=local@np.array([[c,s],[-s,c]])+np.array([p.x,p.y]);angle=yaw+measured*station
        first=int(np.argmin(np.abs(station-float(distance))))
        last=min(first+int(envelope.continuous_polygon_sweep),len(station)-1)
        station=station[:last+1];point=point[:last+1];angle=angle[:last+1]
        arrival=arrival_times(station,speed,max(requested,speed,.3))
        _,present=collision_mask(point,angle,objects,envelope,return_obstacles=True)
        _,predicted=collision_mask(point,angle,objects,envelope,arrival,return_obstacles=True)
        blocking=[int(obj.get('source_id',obj['id'])) for obj,hit in zip(objects,present|predicted) if hit]
    return dict(captured_at=float(now),reason=result['reason'],
        trigger='CLEARANCE_ENVELOPE' if distance is not None and distance<=cfg['safety_clearance_m'] else 'INSUFFICIENT_BRAKING_DISTANCE',
        state_stamp=stamp_seconds(state.header.stamp),obstacle_stamp=stamp_seconds(tracked.header.stamp),
        command_stamp=stamp_seconds(command.header.stamp),frame_id=state.header.frame_id,obstacle_frame_id=tracked.header.frame_id,map_id=int(state.map_id),
        state_stamp_ns=state.header.stamp.sec*10**9+state.header.stamp.nanosec,
        obstacle_stamp_ns=tracked.header.stamp.sec*10**9+tracked.header.stamp.nanosec,
        command_stamp_ns=command.header.stamp.sec*10**9+command.header.stamp.nanosec,
        pose=[float(p.x),float(p.y),float(yaw)],speed_mps=float(state.twist.linear.x),
        requested_speed_mps=float(command.target_speed_mps),steering_tire_angle=float(command.steering_tire_angle),
        measured_curvature=float(curvature),envelope_curvature=measured,
        commanded_curvature=math.tan(command.steering_tire_angle)/cfg['wheelbase'],
        braking_result=dict(result),blocking_obstacle_ids=blocking,
        vehicle_envelope=asdict(envelope),braking_policy={key:cfg[key] for key in ('safety_reaction_s','safety_deceleration_mps2','safety_clearance_m')},
        object_ids=[int(o.get('source_id',o['id'])) for o in objects],
        objects=[dict(id=int(o['id']),source_id=int(o.get('source_id',o['id'])),
                      center=np.asarray(o['center']).tolist(),size=np.asarray(o['size']).tolist(),
                      yaw=float(o['yaw']),extra_padding=float(o.get('extra_padding',0.)),
                      polygon=None if o.get('polygon') is None else np.asarray(o['polygon']).tolist(),
                      velocity=np.asarray(o.get('velocity',[0.,0.])).tolist(),
                      velocity_uncertainty=float(o.get('velocity_uncertainty',0.)),turn_rate=float(o.get('turn_rate',0.)),
                      last_observed=o.get('last_observed'),partial=bool(o.get('partial',False)),surface_only=bool(o.get('surface_only',False))) for o in objects])


def control_packet(speed_mps, angle_rad, stop, packet_length, steer_sign=-1,
                   max_steer_deg=36.25,steering_command_limit=1.,hold_steering_on_stop=False,*,
                   acceleration_mps2=None):
    """MORAI type2 velocity or opt-in type3 signed acceleration; type1 full stop."""
    if not all(math.isfinite(x) for x in (speed_mps, angle_rad, max_steer_deg)):
        raise ValueError('Nonfinite command')
    if max_steer_deg <= 0 or packet_length not in (181, 245):
        raise ValueError('Unknown layout or invalid steering limit')
    if not 0<steering_command_limit<=1:raise ValueError('Invalid normalized steering limit')
    steering = max(-steering_command_limit, min(steering_command_limit, steer_sign*angle_rad/math.radians(max_steer_deg)))
    if acceleration_mps2 is not None and not math.isfinite(acceleration_mps2):
        raise ValueError('Nonfinite acceleration command')
    command_type=1 if stop else 2 if acceleration_mps2 is None else 3
    payload = struct.pack('<BBBfffff', 2, 4, command_type,
                          max(0.,speed_mps*3.6) if command_type==2 else 0.,
                          acceleration_mps2 if command_type==3 else 0.,
                          0., 1. if stop else 0., steering if not stop or hold_steering_on_stop else 0.)
    if packet_length == 245:
        payload += struct.pack('<f', 0.)
    return b'#MoraiCtrlCmd$' + struct.pack('<I', len(payload)) + bytes(12) + payload + b'\r\n'


class VehicleCommandBridge(Node):
    def __init__(self):
        super().__init__('vehicle_command_bridge')
        defaults = {'drive_enabled': False, 'sim_ip': '127.0.0.1', 'command_port': 9093,
                    'max_speed_kmh': 30.0, 'max_steer_deg': 36.25, 'steer_sign': -1,
                    'stale_timeout': .3, 'frame_id': 'mgeo_local',
                    'hold_steering_on_stop':False,'traffic_light_fsm_enabled':False,
                    'longitudinal_control_mode':'velocity','longitudinal_speed_gain':1.,
                    'anticipatory_braking_enabled':False,'anticipatory_braking_deceleration_mps2':1.2,
                    'anticipatory_braking_preview_s':.25,'anticipatory_braking_speed_reserve_mps':.5,
                    'longitudinal_pid_enabled':False,'speed_pid_deceleration_feedforward':False,'speed_pid_kp':1.2,'speed_pid_ki':.25,'speed_pid_kd':.08,
                    'speed_pid_integral_limit':.35,'speed_pid_derivative_tau':.15,
                    'speed_pid_highway_response_enabled':False,'speed_pid_highway_kp':1.8,
                    'longitudinal_max_accel_mps2':1.,'longitudinal_max_decel_mps2':1.,
                    'safety_enabled':False,'safety_latch_enabled':True,'auto_safety_recovery':False,'recover_clearance_near_miss':False,'safety_latch_restore_path':'',
                    'continuous_polygon_sweep':False,'wheelbase':2.7,'front':3.5,'rear':1.2,'half_width':1.05,
                    'steering_command_limit':1.,'safety_reaction_s':.35,'safety_deceleration_mps2':2.,'safety_clearance_m':1.5}
        self.cfg = {key: self.declare_parameter(key, value, ParameterDescriptor(read_only=True)).value
                    for key, value in defaults.items()}
        self.road_speed=RoadSpeedClient(self,self.cfg['max_speed_kmh'])
        if not math.isfinite(self.cfg['speed_pid_highway_kp']) or not 0<self.cfg['speed_pid_highway_kp']<=3.:
            raise ValueError('Invalid highway speed PID gain')
        if not 1 <= self.cfg['command_port'] <= 65535:
            raise ValueError('Invalid command port')
        for key in ('max_speed_kmh', 'max_steer_deg', 'stale_timeout','front','rear','half_width','safety_reaction_s','safety_deceleration_mps2','safety_clearance_m'):
            if not math.isfinite(self.cfg[key]) or self.cfg[key] <= 0:
                raise ValueError('Invalid ' + key)
        if self.cfg['max_speed_kmh'] > 60 or self.cfg['steer_sign'] not in (-1, 1):
            raise ValueError('MORAI simulation speed limit must be <=60km/h; steering sign must be -1 or 1')
        if self.cfg['longitudinal_control_mode'] not in ('velocity','acceleration'):
            raise ValueError('Unknown longitudinal control mode')
        acceleration_command(0.,0.,gain=self.cfg['longitudinal_speed_gain'],
            max_accel=self.cfg['longitudinal_max_accel_mps2'],max_decel=self.cfg['longitudinal_max_decel_mps2'])
        if (self.cfg['longitudinal_control_mode']=='acceleration' and (self.cfg['longitudinal_max_accel_mps2']>4.
                or self.cfg['longitudinal_max_decel_mps2']>self.cfg['safety_deceleration_mps2'])):
            raise ValueError('Nominal acceleration exceeds configured driving/braking policy')
        self.speed_pid=(SpeedPID(self.cfg['speed_pid_kp'],self.cfg['speed_pid_ki'],self.cfg['speed_pid_kd'],
            self.cfg['speed_pid_integral_limit'],self.cfg['speed_pid_derivative_tau'],
            self.cfg['longitudinal_max_accel_mps2'],self.cfg['longitudinal_max_decel_mps2'],
            deceleration_feedforward=self.cfg['speed_pid_deceleration_feedforward'])
            if self.cfg['longitudinal_pid_enabled'] else None)
        if self.speed_pid is not None and self.cfg['longitudinal_control_mode']!='acceleration':
            raise ValueError('Speed PID requires MORAI acceleration mode')
        if not (0<self.cfg['anticipatory_braking_deceleration_mps2']<=self.cfg['safety_deceleration_mps2']
                and 0<=self.cfg['anticipatory_braking_preview_s']<=.5
                and 0<=self.cfg['anticipatory_braking_speed_reserve_mps']<=1.):raise ValueError('Invalid anticipatory braking settings')
        self.curvature_rate=0.;self.last_curvature_sample=None;self.yaw_history=deque()
        self.last_sent_acceleration=None
        self.traffic_route=None;self.traffic_constraint=None;self.traffic_rx=0.;self.traffic_pause_key=None
        self.state = self.command = None
        self.state_rx = self.command_rx = 0.
        self.active = False
        self.blocked = False
        self.brake_until = 0.
        self.active_map = None
        self.layout = None
        self.alignment_proposal=None;self.alignment=None
        self.alignment_route=None
        self.last_sent_angle=0.
        self.last_sent_stamp=None;self.last_sent_map_id=None
        self.last_sent_speed=None;self.last_sent_stop=None
        self.tracked=None;self.tracked_rx=0.;self.safety_latched=False;self.curvature=0.;self.last_pose=None;self.last_safety=None
        self.safety_latch_event=None
        self.safety_recovery_count=0;self.last_safety_recovery=None
        if self.cfg['safety_latch_restore_path']:
            if not self.cfg['safety_latch_enabled']:
                raise ValueError('Cannot restore a safety latch when safety_latch_enabled is false')
            if not self.cfg['safety_enabled']:
                raise ValueError('Cannot restore safety latch while safety is disabled')
            self.safety_latch_event=load_safety_latch_event(self.cfg['safety_latch_restore_path'])
            self.safety_latched=True
            self.get_logger().warning('Restored original safety latch; fresh restart authorization is still required')
        self.envelope=VehicleEnvelope(front=self.cfg['front'],rear=self.cfg['rear'],half_width=self.cfg['half_width'],
                                      margin=float(self.cfg.get('envelope_margin_m',.10)),
                                      wheelbase=self.cfg['wheelbase'],max_steer_deg=self.cfg['max_steer_deg'],steering_command_limit=self.cfg['steering_command_limit'],
                                      continuous_polygon_sweep=self.cfg['continuous_polygon_sweep'])
        self.envelope.route_curvature_limit
        try:
            from morai_common.toll_zone import TollZone
            self.toll=TollZone();self.get_logger().info(f'Toll plaza armed: {len(self.toll.entries)} entries')
        except Exception as error:
            self.toll=None;self.get_logger().warning(f'Toll plaza handling disabled: {error}')
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.create_subscription(CmdAndPoseVel, '/vehicle/state', self.on_state, 1)
        self.create_subscription(VehicleControl, '/vehicle/control_cmd', self.on_command, 1)
        self.create_subscription(TrackedObstacles,'/perception/planning_obstacles',self.on_obstacles,1)
        self.gnss_tunnel=False;self.gnss_tunnel_rx=-1e9
        self.create_subscription(String,'/localization/gnss_status',self.on_gnss_status,10)
        self.tunnel_lane=False;self.tunnel_lane_rx=-1e9
        self.create_subscription(String,'/tunnel_lane/status',self.on_tunnel_lane,10)
        self.local_plan=None;self.local_plan_rx=0.
        self.create_subscription(LocalPlan,'/planning/local_plan',self.on_local_plan,1)
        if self.cfg['traffic_light_fsm_enabled']:
            self.create_subscription(String,'/behavior/traffic_light_constraint',self.on_traffic_constraint,1)
            self.create_subscription(RoutePlan,'/planning/route',self.on_traffic_route,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.safety_pub=self.create_publisher(String,'/safety/status' if self.cfg['drive_enabled'] else '~/preview_safety_status',10)
        self.safe_command_pub=self.create_publisher(VehicleControl,'/safety/safe_control_cmd' if self.cfg['drive_enabled'] else '~/preview_safe_control_cmd',10)
        self.create_subscription(String,'/planning/steering_alignment',self.on_alignment_proposal,1)
        self.create_subscription(RoutePlan,'/planning/route',self.on_alignment_route,
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(Trigger,'/safety/align_steering',self.request_alignment)
        self.create_service(Trigger,'/safety/cancel_alignment',self.cancel_alignment)
        self.create_service(Trigger,'/safety/reset',self.reset_safety)
        self.create_service(Trigger,'/safety/recover',self.recover_safety)
        self.create_timer(.05, self.tick)
        self.get_logger().info('UDP command bridge: drive_enabled=' + str(self.cfg['drive_enabled']))

    def on_alignment_proposal(self,msg):
        try:self.alignment_proposal=json.loads(msg.data)
        except (ValueError,TypeError):self.alignment_proposal=None

    def on_alignment_route(self,msg):
        key=(msg.map_id,msg.header.frame_id,msg.header.stamp.sec,msg.header.stamp.nanosec)
        if key!=self.alignment_route:self.alignment=None
        self.alignment_route=key

    def cancel_alignment(self,req,res):
        self.alignment=None;res.success=True;res.message='Steering alignment canceled';return res

    def alignment_pose(self):
        s=self.state;q=s.pose.orientation;p=s.pose.position
        return np.array([p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),s.twist.linear.x])

    def on_gnss_status(self,msg):
        try:d=json.loads(msg.data)
        except ValueError:return
        self.gnss_tunnel=bool(d.get('in_denied_zone')) or str(d.get('status','')).split(':')[0] in ('DR_TUNNEL','DR_EXIT_WAIT_GNSS')
        self.gnss_tunnel_rx=time.monotonic()

    def on_tunnel_lane(self,msg):
        try:d=json.loads(msg.data)
        except ValueError:return
        a=d.get('authority')
        self.tunnel_lane=('TUNNEL' if bool(d.get('in_tunnel')) and a in ('LANE','FALLBACK')
            else 'APPROACH' if a=='APPROACH' else None)
        self.tunnel_lane_rx=time.monotonic()
    def tunnel_lane_active(self):
        # Operator-directed: once the camera drives the tunnel, hold 50 km/h and never brake
        # (the tunnel lidar scene has fixed phantom objects across the lane at the same spots
        # every run). Requires a fresh mux report (2 Hz) and a fresh GNSS-denied status.
        now=time.monotonic()
        if not self.tunnel_lane or now-self.tunnel_lane_rx>1.5:return False
        # APPROACH: the mux's last ~55 m before the tunnel entrance (GNSS still valid).
        return self.tunnel_lane=='APPROACH' or (self.gnss_tunnel and now-self.gnss_tunnel_rx<=1.)
    def obstacle_max_age(self):
        # Operator-approved: inside the GNSS-denied tunnel the lidar obstacle scene arrives
        # 0.4-0.6 s old; accept up to 0.8 s there (braking distance already adds the age).
        tunnel=self.gnss_tunnel and time.monotonic()-self.gnss_tunnel_rx<=1.
        return .8 if tunnel else .5

    def alignment_clear(self,angle):
        result=self.safety(None)
        if not result['input_valid'] or self.safety_latched:raise ValueError('Alignment safety inputs unavailable or latched')
        now=self.get_clock().now().nanoseconds/1e9
        objects,_=decode_occupancy(self.tracked,now,self.cfg['frame_id'],self.state.map_id,max_age=self.obstacle_max_age())
        z=self.state.pose.position.z
        objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=z+2.1 and o['center'][2]+o['size'][2]/2>=z+.1]
        result=braking_envelope(self.alignment_pose(),objects,self.envelope,.6,
            math.tan(angle)/self.cfg['wheelbase'],now-stamp_seconds(self.tracked.header.stamp),
            self.cfg['safety_reaction_s'],self.cfg['safety_deceleration_mps2'],self.cfg['safety_clearance_m'])
        if result['emergency'] or result['safe_speed_limit_mps']<.1:raise ValueError('Aligned arc has insufficient clearance')

    def request_alignment(self,req,res):
        try:
            if (not self.cfg['drive_enabled'] or not self.cfg['safety_enabled'] or self.state is None or self.command is None
                    or self.command.active or not self.command.stop or self.command.target_speed_mps>1e-6
                    or time.monotonic()-self.command_rx>self.cfg['stale_timeout']
                    or not self.recent(self.command.header.stamp)
                    or self.command.header.frame_id!=self.cfg['frame_id'] or self.command.map_id!=self.state.map_id):
                raise ValueError('Alignment requires a fresh inactive stopped command')
            route=self.alignment_route
            if route is None or route[:2]!=(self.state.map_id,self.cfg['frame_id']):raise ValueError('Alignment route unavailable')
            now=self.get_clock().now().nanoseconds/1e9
            angle=checked_alignment(self.alignment_proposal,now,self.cfg['frame_id'],self.state.map_id,
                list(route[2:]),self.alignment_pose(),math.radians(self.cfg['max_steer_deg'])*self.cfg['steering_command_limit'])
            self.alignment_clear(angle)
            self.alignment=dict(angle=angle,deadline=time.monotonic()+5.,settled_at=None,route=route)
            res.success=True;res.message='Braked steering alignment requested; no motion authorized'
        except (ValueError,TypeError,KeyError) as error:res.success=False;res.message=str(error)
        return res

    def on_traffic_route(self,msg):
        if self.traffic_route is None or msg.header!=self.traffic_route.header or msg.map_id!=self.traffic_route.map_id:
            self.traffic_pause_key=None
        self.traffic_route=msg

    def on_traffic_constraint(self,msg):
        try:
            self.traffic_constraint=json.loads(msg.data);self.traffic_rx=time.monotonic()
        except (ValueError,TypeError):self.traffic_constraint=None

    def traffic_hold_allowed(self):
        if not self.cfg.get('traffic_light_fsm_enabled',False) or self.traffic_route is None:return False
        route=self.traffic_route
        if self.command is None or route.map_id!=self.command.map_id or route.header.frame_id!=self.command.header.frame_id:return False
        key=(route.header.stamp.sec,route.header.stamp.nanosec,route.map_id)
        if self.traffic_pause_key==key:return True  # Hold braking through the red/green message-order race.
        cap,reason=traffic_constraint_limit(self.traffic_constraint,self.get_clock().now().nanoseconds/1e9,
            time.monotonic()-self.traffic_rx,[route.header.stamp.sec,route.header.stamp.nanosec],
            route.map_id,self.cfg['frame_id'],self.road_speed.ceiling_kmh/3.6)
        allowed=(not reason.startswith('FSM_INPUT_INVALID') and
            (reason.startswith('APPROACH_') or reason.startswith('STOPPED_') or reason=='PROCEED'))
        if allowed:self.traffic_pause_key=key
        return allowed

    def on_state(self, msg):
        if self.state is not None and msg.map_id!=self.state.map_id and self.speed_pid is not None:self.speed_pid.reset()
        self.state, self.state_rx = msg, time.monotonic()
        if msg.status==CmdAndPoseVel.VALID and msg.status_packet_length in (181,245):self.layout=msg.status_packet_length
        q=msg.pose.orientation;p=msg.pose.position;t=stamp_seconds(msg.header.stamp)
        if msg.status!=CmdAndPoseVel.VALID or not all(math.isfinite(v) for v in (p.x,p.y,q.x,q.y,q.z,q.w,msg.twist.linear.x)):
            self.last_pose=None;self.curvature=0.;return
        if abs(msg.twist.linear.x)<.5:self.curvature=0.
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
        # Measured curvature from the yaw change over a ~0.3 s window. A
        # single-message yaw difference (state ~32 Hz, GNSS heading steps of
        # 2-3 deg) produced curvature spikes ~60% above the real turn and a
        # false INSUFFICIENT_BRAKING_DISTANCE latch (2026-12-15 22:41:04).
        history=self.yaw_history
        if self.last_pose is not None:
            old_t,x,y,old_yaw,map_id=self.last_pose;dt=t-old_t
            if map_id!=msg.map_id or math.hypot(p.x-x,p.y-y)>max(2.,abs(msg.twist.linear.x)*max(dt,0.)+1.):
                self.curvature=0.;history.clear()
        if abs(msg.twist.linear.x)<=.5 or (history and t-history[-1][0]>.3):history.clear()
        if abs(msg.twist.linear.x)>.5 and (not history or t>history[-1][0]):
            unwrapped=yaw if not history else history[-1][2]+(yaw-history[-1][1]+math.pi)%(2*math.pi)-math.pi
            history.append((t,yaw,unwrapped,abs(msg.twist.linear.x)))
            while history and t-history[0][0]>CURVATURE_WINDOW_MAX_S:history.popleft()
            base=None
            for sample in reversed(history):
                if t-sample[0]>=CURVATURE_WINDOW_S:base=sample;break
            if base is None and history and t-history[0][0]>=CURVATURE_WINDOW_MIN_S:base=history[0]
            if base is not None:
                speed=sum(sample[3] for sample in history if sample[0]>=base[0])/sum(1 for sample in history if sample[0]>=base[0])
                self.curvature=(unwrapped-base[2])/(t-base[0])/max(speed,.5)
        previous=getattr(self,'last_curvature_sample',None)
        if previous is not None and .01<=t-previous[0]<=.3 and previous[2]==msg.map_id and abs(msg.twist.linear.x)>.5:
            raw=(self.curvature-previous[1])/(t-previous[0])
            self.curvature_rate=.5*getattr(self,'curvature_rate',0.)+.5*float(np.clip(raw,-.2,.2))
        elif previous is None or t!=previous[0] or abs(msg.twist.linear.x)<=.5:self.curvature_rate=0.
        if previous is None or t>previous[0]:self.last_curvature_sample=(t,self.curvature,msg.map_id)
        self.last_pose=(t,p.x,p.y,yaw,msg.map_id)

    def on_obstacles(self,msg):self.tracked=msg;self.tracked_rx=time.monotonic()

    def on_local_plan(self,msg):
        try:xy=np.array([[q.pose.position.x,q.pose.position.y] for q in msg.poses],float)
        except Exception:return
        # A blocked tick publishes an empty plan. Keep the last real path (it
        # still expires after 1 s in followed_path) instead of falling back to
        # the steering arc the moment the executor stops.
        if len(xy)<2:return
        self.local_plan=(msg.header.frame_id,int(msg.map_id),xy);self.local_plan_rx=time.monotonic()

    def followed_path(self,state):
        """The local path the tracker is driving, if fresh and in this frame/map."""
        plan=self.local_plan
        if plan is None or time.monotonic()-self.local_plan_rx>1.:return None
        frame,map_id,xy=plan
        if frame!=self.cfg['frame_id'] or (map_id>=0 and map_id!=state.map_id) or len(xy)<2:return None
        return xy

    def motion_diagnostics(self,command):
        """Timestamp the measured curvature used by the independent guardian."""
        angle=command.steering_tire_angle if command is not None else None
        return dict(source_node='vehicle_command_bridge',stamp_s=self.get_clock().now().nanoseconds/1e9,
                    state_stamp_s=stamp_seconds(self.state.header.stamp) if self.state is not None else None,
                    obstacle_stamp_s=stamp_seconds(self.tracked.header.stamp) if getattr(self,'tracked',None) is not None else None,
                    map_id=int(self.state.map_id) if self.state is not None else None,
                    measured_curvature=float(self.curvature) if math.isfinite(self.curvature) else None,
                    sent_curvature=math.tan(self.last_sent_angle)/self.cfg['wheelbase'] if getattr(self,'last_sent_stamp',None) is not None else None,
                    sent_stamp_s=getattr(self,'last_sent_stamp',None),sent_map_id=getattr(self,'last_sent_map_id',None),
                    sent_target_speed_mps=getattr(self,'last_sent_speed',None),
                    sent_stop=getattr(self,'last_sent_stop',None),
                    longitudinal_mode=self.cfg.get('longitudinal_control_mode','velocity'),
                    speed_pid=getattr(self,'speed_pid',None).diagnostics if getattr(self,'speed_pid',None) is not None else None,
                    sent_acceleration_mps2=getattr(self,'last_sent_acceleration',None),
                    commanded_curvature=math.tan(angle)/self.cfg['wheelbase'] if angle is not None and math.isfinite(angle) else None)

    def safety(self,command):
        if not self.cfg['safety_enabled']:return dict(input_valid=True,reason='DISABLED',emergency=False,emergency_latched=False,
            safe_speed_limit_mps=self.cfg['max_speed_kmh']/3.6,speed_cap_mps=command.target_speed_mps if command else 0.,**self.motion_diagnostics(command))
        try:
            state=self.state;now=self.get_clock().now().nanoseconds/1e9
            if (state is None or state.status!=CmdAndPoseVel.VALID or not self.recent(state.header.stamp)
                    or time.monotonic()-self.state_rx>self.cfg['stale_timeout']):raise ValueError('Vehicle state missing/stale')
            if state.header.frame_id!=self.cfg['frame_id'] or state.map_id<0:raise ValueError('Vehicle state frame/map invalid')
            tunnel_lane=self.tunnel_lane_active()
            try:
                if self.tracked is None or time.monotonic()-self.tracked_rx>.5:raise ValueError('Canonical obstacle input missing/stale')
                objects,_=decode_occupancy(self.tracked,now,self.cfg['frame_id'],state.map_id,max_age=self.obstacle_max_age())
            except ValueError:
                if not tunnel_lane:raise
                objects=[]
            z=state.pose.position.z
            objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=z+2.1 and o['center'][2]+o['size'][2]/2>=z+.1]
            # A partially observed slab under 10 cm tall is road surface seen
            # on a grade (ramp pitch), not a body: it never latches a stop.
            objects=[o for o in objects if not (o.get('partial') and o['size'][2]<self.cfg.get('flat_partial_max_height_m',.1))]
            q=state.pose.orientation;p=state.pose.position;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
            if not .99<=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<=1.01:raise ValueError('Vehicle rotation invalid')
            curvature=self.curvature;requested=command.target_speed_mps if command is not None else 0.
            alignment=getattr(self,'alignment',None)
            # Only a settled, explicitly requested braked alignment can bridge
            # the low-speed interval where yaw-rate curvature is unobservable.
            # This uses sent steering, never claims measured wheel telemetry.
            aligned=bool(alignment and time.monotonic()<alignment['deadline']
                and alignment['route']==self.alignment_route and alignment['settled_at'] is not None
                and time.monotonic()-alignment['settled_at']>=.5 and abs(state.twist.linear.x)<.5
                and self.last_sent_stamp is not None and 0<=now-self.last_sent_stamp<=.2
                and (command is None or not command.active or abs(command.steering_tire_angle-self.last_sent_angle)<.15))
            if aligned:
                curvature=math.tan(self.last_sent_angle)/self.cfg['wheelbase'];requested=min(requested,.6)
            path=None if aligned else self.followed_path(state)
            toll=getattr(self,'toll',None)
            in_toll=bool(toll is not None and toll.margin_active(p.x,p.y,yaw))
            # Mapped booth entrance is 2.23 m: IONIQ ~2.0 m with mirrors, 5 cm margin.
            env=dc_replace(self.envelope,half_width=min(self.envelope.half_width,1.0),margin=min(self.envelope.margin,.05)) if in_toll else self.envelope
            if path is not None and not in_toll and getattr(getattr(self,'road_speed',None),'highway',False):
                env=dc_replace(env,highway_motion=True)
            result=braking_envelope([p.x,p.y,yaw,state.twist.linear.x],objects,env,
                requested,curvature,now-stamp_seconds(self.tracked.header.stamp),
                self.cfg['safety_reaction_s'],self.cfg['safety_deceleration_mps2'],self.cfg['safety_clearance_m'],path=path)
            if result.get('envelope_source')!='LOCAL_PATH' and command is not None and command.active and not command.stop and command.target_speed_mps>0.:
                result=dict(result,emergency=False,speed_cap_mps=requested,safe_speed_limit_mps=float('inf'),
                    clearance_m=None,reason='CLEAR_LOCAL_PATH_ONLY')
            # Highway mode (outside the toll plaza, which releases highway mode
            # 130 m before entry): emergency braking/latch is disabled.
            highway_mode=bool(not in_toll and getattr(getattr(self,'road_speed',None),'highway',False))
            highway_override=bool(highway_mode and not self.safety_latched
                and command is not None and command.active and not command.stop
                and command.target_speed_mps>0.)
            result=highway_speed_control(result,highway_override,self.cfg['max_speed_kmh']/3.6)
            if highway_mode and result['emergency']:
                result=dict(result,emergency=False,highway_emergency_suppressed=result['reason'])
            tunnel_override=bool(tunnel_lane and not self.safety_latched
                and command is not None and command.active and not command.stop and command.target_speed_mps>0.)
            if tunnel_override:
                result=dict(result,emergency=False,reason='TUNNEL_LANE_SPEED_OVERRIDE',
                    tunnel_braking_demand=result['emergency'],tunnel_predicted_reason=result.get('reason'),
                    predicted_speed_cap_mps=result['speed_cap_mps'],
                    speed_cap_mps=self.cfg['max_speed_kmh']/3.6,safe_speed_limit_mps=self.cfg['max_speed_kmh']/3.6)
            if aligned:result['safe_speed_limit_mps']=min(result['safe_speed_limit_mps'],.6)
            if result['emergency'] and command is not None and command.active and self.cfg['safety_latch_enabled']:
                first_trigger=not self.safety_latched
                self.safety_latched=True
                if first_trigger:
                    try:
                        self.safety_latch_event=safety_latch_evidence(state,command,self.tracked,objects,result,self.curvature,now,self.cfg,env,path=path)
                    except Exception as error:
                        # Evidence must never prevent or release an emergency.
                        self.safety_latch_event=dict(captured_at=now,reason=result['reason'],diagnostic_error=str(error))
                    self.get_logger().warning('Safety latch trigger: '+json.dumps(self.safety_latch_event))
            if not highway_override and not tunnel_override and result.get('envelope_source')=='LOCAL_PATH' and self.cfg.get('anticipatory_braking_enabled',False) and not result['emergency']:
                soft=anticipatory_braking_cap([p.x,p.y,yaw,state.twist.linear.x],objects,env,
                    requested,curvature,now-stamp_seconds(self.tracked.header.stamp),
                    reaction=self.cfg['safety_reaction_s'],deceleration=self.cfg['anticipatory_braking_deceleration_mps2'],
                    clearance=self.cfg['safety_clearance_m'],curvature_rate=self.curvature_rate,
                    preview_s=self.cfg['anticipatory_braking_preview_s'],speed_reserve=self.cfg['anticipatory_braking_speed_reserve_mps'],path=path)
                result['anticipatory_braking']=soft
                result['speed_cap_mps']=min(result['speed_cap_mps'],soft['speed_cap_mps'])
            if toll is not None:
                toll_cap=toll.speed_cap(p.x,p.y,yaw)
                if math.isfinite(toll_cap):result['speed_cap_mps']=min(result['speed_cap_mps'],toll_cap)
                result['toll']=dict(margin_active=in_toll,speed_cap_mps=toll_cap if math.isfinite(toll_cap) else None)
            result['steering_alignment_ready']=aligned
            result['safety_latch_enabled']=self.cfg['safety_latch_enabled']
            result.update(input_valid=True,emergency_latched=self.safety_latched)
            result['safe_speed_limit_mps']=min(result['safe_speed_limit_mps'],self.cfg['max_speed_kmh']/3.6)
            if self.safety_latched:result.update(reason='EMERGENCY_LATCH: manual reset required',speed_cap_mps=0.)
        except ValueError as error:
            result={'input_valid':False,'reason':str(error),'emergency':False,'emergency_latched':self.safety_latched,'safe_speed_limit_mps':0.,'speed_cap_mps':0.}
        if self.safety_latched and self.safety_latch_event is not None:
            result['latch_trigger']={key:value for key,value in self.safety_latch_event.items() if key!='objects'}
        result.update(self.motion_diagnostics(command))
        result['auto_recovery_enabled']=bool(self.cfg.get('auto_safety_recovery',False))
        result['recovery_count']=getattr(self,'safety_recovery_count',0)
        if getattr(self,'last_safety_recovery',None) is not None:result['last_recovery']=dict(self.last_safety_recovery)
        self.last_safety=result;return result

    def reset_safety(self,request,response):
        result=self.last_safety
        allowed=(result is not None and result['input_valid'] and not result['emergency'] and self.state is not None
                 and abs(self.state.twist.linear.x)<.1 and (self.command is None or not self.command.active))
        if allowed:self.safety_latched=False;self.blocked=False
        response.success=bool(allowed);response.message='Safety latch reset' if allowed else 'Stop with fresh inputs and clear braking space before reset'
        return response

    def recover_safety(self,request,response):
        """Opt-in check of an inactive, stopped prospective restart command.

        This service neither sends UDP nor publishes a vehicle command. The
        caller owns mission/manual-stop permission and stable fresh-path
        confirmation. Every restart hypothesis uses the requested speed,
        rather than mistaking a stopped zero-curvature CLEAR for clearance.
        The discrete steering cases are conservative supplements, not a
        certificate for all possible actuator trajectories between them.
        """
        response.success=False
        try:
            if not self.cfg.get('auto_safety_recovery',False):raise ValueError('Automatic safety recovery is disabled')
            if not self.cfg['drive_enabled'] or not self.cfg['safety_enabled']:raise ValueError('Recovery requires enabled simulation driving and safety')
            if not self.safety_latched:raise ValueError('No safety latch to recover')
            event=self.safety_latch_event
            near_miss=(self.cfg.get('recover_clearance_near_miss',False) and isinstance(event,dict)
                and event.get('trigger')=='CLEARANCE_ENVELOPE')
            if (not isinstance(event,dict) or event.get('diagnostic_error') is not None
                    or event.get('reason')!='EMERGENCY_BRAKE' or not (event.get('trigger')=='INSUFFICIENT_BRAKING_DISTANCE' or near_miss)):
                raise ValueError('This safety event requires manual reset')
            finite=lambda value:isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
            original=event.get('braking_result')
            if not isinstance(original,dict):raise ValueError('Incomplete original braking evidence requires manual reset')
            distance=original.get('clearance_m')
            if (original.get('emergency') is not True or not finite(distance) or distance<=(0. if near_miss else self.cfg['safety_clearance_m'])
                    or not finite(event.get('captured_at')) or event['captured_at']<=0):
                raise ValueError('Contact or incomplete safety evidence requires manual reset')
            # Automatic recovery is narrower than the operator reset. Keep
            # the original event's actual motion and source-time evidence;
            # a partially populated diagnostic cannot grant this permission.
            if (any(not finite(event.get(key)) or not 0<event[key]<=event['captured_at']
                    for key in ('state_stamp','obstacle_stamp','command_stamp'))
                    or any(not finite(event.get(key)) or event[key]<0 or (not near_miss and event[key]==0)
                           for key in ('speed_mps','requested_speed_mps'))
                    or not finite(original.get('required_stopping_m')) or original['required_stopping_m']<=distance
                    or not finite(original.get('safe_speed_limit_mps')) or original['safe_speed_limit_mps']<0
                    or not finite(original.get('sensor_age_s')) or original['sensor_age_s']<0):
                raise ValueError('Incomplete original motion or timestamp evidence requires manual reset')
            state=self.state;probe=self.command;tracked=self.tracked
            now=self.get_clock().now().nanoseconds/1e9;received=time.monotonic()
            if (state is None or probe is None or tracked is None or state.status!=CmdAndPoseVel.VALID
                    or not self.recent(state.header.stamp) or not self.recent(probe.header.stamp)
                    or not 0<=received-self.state_rx<=self.cfg['stale_timeout']
                    or not 0<=received-self.command_rx<=self.cfg['stale_timeout']
                    or not 0<=received-self.tracked_rx<=.5):
                raise ValueError('Recovery inputs are missing or stale')
            if (state.header.frame_id!=self.cfg['frame_id'] or probe.header.frame_id!=self.cfg['frame_id']
                    or state.map_id<0 or probe.map_id!=state.map_id or event.get('map_id')!=state.map_id
                    or event.get('frame_id')!=self.cfg['frame_id'] or event.get('obstacle_frame_id')!=self.cfg['frame_id']):
                raise ValueError('Recovery frame or map mismatch')
            if (not event['captured_at']<now or stamp_seconds(probe.header.stamp)<=event['captured_at']
                    or not finite(event.get('state_stamp')) or stamp_seconds(state.header.stamp)<=event['state_stamp']
                    or not finite(event.get('obstacle_stamp')) or stamp_seconds(tracked.header.stamp)<=event['obstacle_stamp']):
                raise ValueError('Recovery requires observations and intent newer than the safety event')
            if not finite(state.twist.linear.x) or abs(state.twist.linear.x)>=.1:raise ValueError('Recovery requires a stopped vehicle')
            if probe.active or not probe.stop:raise ValueError('Recovery intent must remain inactive and stopped')
            speed=probe.target_speed_mps;angle=probe.steering_tire_angle
            maximum=math.radians(self.cfg['max_steer_deg'])*self.cfg['steering_command_limit']
            if (not finite(speed) or not 0<speed<=self.cfg['max_speed_kmh']/3.6
                    or not finite(angle) or abs(angle)>maximum
                    or not finite(self.last_sent_angle) or abs(self.last_sent_angle)>maximum
                    or self.last_sent_map_id!=state.map_id or self.last_sent_stamp is None
                    or not finite(self.last_sent_stamp) or not 0<=now-self.last_sent_stamp<=self.cfg['stale_timeout']):
                raise ValueError('Recovery speed or steering intent is invalid or stale')
            q=state.pose.orientation;p=state.pose.position
            if (not all(finite(v) for v in (p.x,p.y,p.z,q.x,q.y,q.z,q.w))
                    or not .99<=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<=1.01):
                raise ValueError('Recovery vehicle pose is invalid')
            current=self.safety(probe)
            if not current['input_valid'] or current['emergency']:raise ValueError('Current safety input or clearance is not safe for recovery')
            objects,_=decode_occupancy(tracked,now,self.cfg['frame_id'],state.map_id,max_age=self.obstacle_max_age())
            objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=p.z+2.1 and o['center'][2]+o['size'][2]/2>=p.z+.1]
            original_curve=event.get('measured_curvature')
            if not finite(original_curve):raise ValueError('Original braking curvature is missing')
            values=[0.,math.tan(angle)/self.cfg['wheelbase'],math.tan(self.last_sent_angle)/self.cfg['wheelbase'],
                    float(np.clip(original_curve,-self.envelope.route_curvature_limit,self.envelope.route_curvature_limit))]
            curves=sorted(set(values));curves=sorted(set(curves+[(a+b)/2 for a,b in zip(curves,curves[1:])]))
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
            body_gap=observed_body_clearance([p.x,p.y,yaw],objects,self.envelope) if near_miss else None
            if near_miss and body_gap<2.:raise ValueError('Near-miss recovery requires at least 2m observed body clearance')
            age=now-stamp_seconds(tracked.header.stamp);checks=[]
            for curvature in curves:
                result=braking_envelope([p.x,p.y,yaw,speed],objects,self.envelope,speed,curvature,age,
                    self.cfg['safety_reaction_s'],self.cfg['safety_deceleration_mps2'],self.cfg['safety_clearance_m'])
                limit=result['safe_speed_limit_mps']
                checks.append(dict(curvature=curvature,safe_limit_mps=float(limit) if math.isfinite(limit) else None,
                    clearance_m=result['clearance_m']))
                # No use of the guardian's emergency overspeed tolerance: the
                # entire prospective target must fit every checked envelope.
                if result['emergency'] or limit<speed:raise ValueError('Prospective restart has insufficient braking space')
            end=self.get_clock().now().nanoseconds/1e9;finished=time.monotonic()
            if (self.state is not state or self.command is not probe or self.tracked is not tracked
                    or not 0<=end-stamp_seconds(state.header.stamp)<=self.cfg['stale_timeout']
                    or not 0<=end-stamp_seconds(probe.header.stamp)<=self.cfg['stale_timeout']
                    or not 0<=end-stamp_seconds(tracked.header.stamp)<=.5
                    or not 0<=finished-self.state_rx<=self.cfg['stale_timeout']
                    or not 0<=finished-self.command_rx<=self.cfg['stale_timeout']
                    or not 0<=finished-self.tracked_rx<=.5):
                raise ValueError('Recovery inputs aged during validation')
            self.safety_latched=False;self.blocked=False
            self.safety_recovery_count+=1
            self.last_safety_recovery=dict(stamp_s=end,event_stamp_s=event['captured_at'],
                intent_stamp_s=stamp_seconds(probe.header.stamp),state_stamp_s=stamp_seconds(state.header.stamp),
                obstacle_stamp_s=stamp_seconds(tracked.header.stamp),target_speed_mps=float(speed),checks=checks,near_miss=bool(near_miss),
                observed_body_gap_m=body_gap if body_gap is not None and math.isfinite(body_gap) else None)
            response.success=True;response.message='Conditional safety recovery validated; restart permission remains with the tracker'
        except ValueError as error:response.message=str(error)
        return response

    def on_command(self, msg):
        self.command, self.command_rx = msg, time.monotonic()

    def recent(self, stamp):
        sec = stamp.sec + stamp.nanosec / 1e9
        return sec > 0 and abs(self.get_clock().now().nanoseconds/1e9-sec) <= self.cfg['stale_timeout']

    def parking_lease_held(self):
        """True while the RL parking runner holds its exclusive UDP 9093 lease (flock)."""
        import fcntl
        try:
            if getattr(self, '_lease_file', None) is None:
                self._lease_file = open('/tmp/morai_parking_udp_9093.lock', 'a+')
            fcntl.flock(self._lease_file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(self._lease_file, fcntl.LOCK_UN)
            held = False
        except BlockingIOError:
            held = True
        except OSError:
            held = False
        if held != getattr(self, '_lease_logged', False):
            self._lease_logged = held
            self.get_logger().warning('Parking controller holds UDP 9093: bridge silent' if held
                                      else 'Parking lease released: bridge sending again')
        return held

    def send(self, speed=0., angle=0., stop=True,*,alignment=False):
        if stop and getattr(self,'speed_pid',None) is not None:self.speed_pid.reset()
        if self.layout not in (181, 245):
            return
        try:
            if stop and not alignment:angle=self.last_sent_angle if self.cfg['hold_steering_on_stop'] else 0.
            acceleration=None
            if not stop and self.cfg.get('longitudinal_control_mode','velocity')=='acceleration':
                # tick() has already verified current state/command/map and
                # independent guardian. Never integrate a hidden speed error
                # across a stop or switch back to the simulator velocity loop.
                actual=self.state.twist.linear.x
                if not math.isfinite(actual):raise ValueError('Nonfinite measured speed')
                if self.cfg.get('longitudinal_pid_enabled',False):
                    highway=bool(self.cfg.get('speed_pid_highway_response_enabled',False)
                        and getattr(getattr(self,'road_speed',None),'highway',False))
                    self.speed_pid.kp=(self.cfg['speed_pid_highway_kp'] if highway else
                        self.cfg.get('speed_pid_kp',self.speed_pid.kp))
                    self.speed_pid.acceleration_feedforward=highway
                    prev_target=self.speed_pid.last_target
                    acceleration=self.speed_pid.update(speed,max(0.,actual),stamp_seconds(self.state.header.stamp))
                    steady_cruise=(prev_target is not None and speed>=prev_target-.01
                        and speed>=max(5.0,self.cfg['max_speed_kmh']/3.6-.4))
                    if steady_cruise and 0.<actual-speed<=1.0 and acceleration<0.:
                        acceleration=max(-.25,acceleration)
                    self.speed_pid.diagnostics['response_profile']='HIGHWAY'if highway else 'NORMAL'
                else:
                    acceleration=acceleration_command(speed,max(0.,actual),
                        gain=self.cfg['longitudinal_speed_gain'],max_accel=self.cfg['longitudinal_max_accel_mps2'],
                        max_decel=self.cfg['longitudinal_max_decel_mps2'])
            data = control_packet(speed, angle, stop, self.layout,
                                  self.cfg['steer_sign'], self.cfg['max_steer_deg'],self.cfg['steering_command_limit'],self.cfg['hold_steering_on_stop'] or alignment,
                                  acceleration_mps2=acceleration)
            if self.parking_lease_held():
                return   # RL parking controller owns UDP 9093 (it has its own fail-safe sender)
            self.sock.sendto(data, (self.cfg['sim_ip'], self.cfg['command_port']))
            limit=math.radians(self.cfg['max_steer_deg'])*self.cfg['steering_command_limit']
            self.last_sent_angle=max(-limit,min(limit,angle))
            self.last_sent_stamp=self.get_clock().now().nanoseconds/1e9
            self.last_sent_map_id=self.state.map_id if self.state is not None else None
            self.last_sent_speed=0. if stop else max(0.,float(speed))
            self.last_sent_stop=bool(stop)
            self.last_sent_acceleration=acceleration
        except OSError as error:
            if getattr(self,'speed_pid',None) is not None:self.speed_pid.reset()
            self.get_logger().error('UDP send failed: ' + str(error))
            self.active = False

    def tick(self):
        if getattr(self,'road_speed',None)is not None and self.road_speed.enabled:self.cfg['max_speed_kmh']=self.road_speed.speed(self.state)
        safety=self.safety(self.command)
        self.safety_pub.publish(String(data=json.dumps(safety)))
        if not self.cfg['drive_enabled']:
            return
        now = time.monotonic()
        s, c = self.state, self.command
        valid = (s is not None and c is not None
                 and s.status == CmdAndPoseVel.VALID
                 and s.status_packet_length in (181, 245)
                 and now-self.state_rx <= self.cfg['stale_timeout']
                 and now-self.command_rx <= self.cfg['stale_timeout']
                 and self.recent(s.header.stamp) and self.recent(c.header.stamp)
                 and s.header.frame_id == c.header.frame_id == self.cfg['frame_id']
                 and s.map_id == c.map_id
                 and (not self.active or s.map_id == self.active_map)
                 and math.isfinite(s.twist.linear.x)
                 and math.isfinite(c.target_speed_mps) and c.target_speed_mps >= 0
                 and math.isfinite(c.steering_tire_angle))
        alignment=getattr(self,'alignment',None)
        if alignment and (now>=alignment['deadline'] or not valid or self.safety_latched
                or alignment['route']!=self.alignment_route or abs(s.twist.linear.x)>=.5):
            self.alignment=None;alignment=None
        if alignment and valid and not c.active and c.stop and abs(s.twist.linear.x)<.05:
            try:
                self.alignment_clear(alignment['angle'])
                step=2.*math.radians(self.cfg['max_steer_deg'])*.05
                angle=float(np.clip(alignment['angle'],self.last_sent_angle-step,self.last_sent_angle+step))
                self.layout=s.status_packet_length;self.active=False
                self.send(0.,angle,True,alignment=True)
                if abs(angle-alignment['angle'])<.005:
                    if alignment['settled_at'] is None:alignment['settled_at']=now
                else:alignment['settled_at']=None
                return
            except ValueError:self.alignment=None
        if valid and (not c.active or not self.cfg.get('safety_latch_enabled', True)):
            self.blocked = False;self.traffic_pause_key=None
        guarded=not safety['input_valid'] or safety['emergency_latched'] or safety['emergency']
        if c is not None:
            safe=VehicleControl();safe.header=c.header;safe.map_id=c.map_id;safe.active=bool(valid and c.active and not guarded and not self.blocked)
            safe.target_speed_mps=drive_target(c,safety,self.cfg['max_speed_kmh']/3.6) if safe.active else 0.;safe.steering_tire_angle=c.steering_tire_angle;safe.stop=c.stop or not safe.active
            self.safe_command_pub.publish(safe)
        if guarded:
            self.traffic_pause_key=None
            if self.active:self.get_logger().warning('Independent safety stop: '+safety['reason'])
            self.active=False
            if c is not None and c.active:self.blocked=True
            self.send();return
        if (self.cfg.get('traffic_light_fsm_enabled',False) and valid and c.active and c.stop and c.target_speed_mps<=1e-6
                and not self.blocked and not guarded and self.traffic_hold_allowed()):
            # A fresh route-bound traffic wait is an intentional armed hold,
            # not a command failure. Keep braking each tick, without clearing
            # any prior safety block or changing manual activation authority.
            self.layout=s.status_packet_length;self.active_map=s.map_id
            self.active=True;self.brake_until=0.;self.send();return
        if valid and c.active and not c.stop and not self.blocked and not guarded:
            self.traffic_pause_key=None
            self.layout = s.status_packet_length
            self.active_map = s.map_id
            self.active = True
            self.brake_until = 0.
            target=drive_target(c,safety,self.cfg['max_speed_kmh']/3.6)
            # An ordinary zero-speed ceiling keeps the mission armed. PID
            # handles the moving phase; brake hold starts only near rest.
            hold=bool(self.cfg.get('anticipatory_braking_enabled',False)
                and c.target_speed_mps>.01 and target<=.01 and abs(s.twist.linear.x)<=.1)
            self.send(target,c.steering_tire_angle,hold)
        else:
            if self.active:
                # A valid inactive command is itself the disengage intent; the
                # next active command is a fresh start. Only a stale/invalid
                # or stop-while-active command needs a new start intent.
                self.blocked = not (valid and not c.active)
                self.active = False
                self.brake_until = now + 1.
                self.get_logger().warning('Stopped: disengaged or stale/invalid state/command')
            if now < self.brake_until:
                self.send()

    def destroy_node(self):
        if self.cfg['drive_enabled'] and (self.active or time.monotonic() < self.brake_until):
            for _ in range(5):
                self.send()
        self.sock.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VehicleCommandBridge()
        morai_spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
