"""Observed-state parking controller and fail-latched trial guards, no ROS I/O."""
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .hierarchy import FrozenRear,HandoffGate
from .model import State,footprint
from .morai_commission import verify_snapshot
from .morai_current_start import validate_cached_plan,approach_planner,setup_only,setup_outside_bay
from .parallel_planner import ParallelPlanner
from .response_reference import ResponseReference,reference_observation


class TrialController:
    def __init__(self,validation_report,trajectory):
        report=json.loads(Path(validation_report).read_text());record=json.loads(Path(trajectory).read_text())
        penalized_pass=(report.get('spec',{}).get('require_zero_paint') is False
            and report.get('deployment_accepted') is True and report.get('physical_connected_success') is True
            and report.get('handed_off') is True and report.get('result',{}).get('reason')=='success'
            and report.get('paint_acceptance')=='penalize_and_report')
        if not (report.get('clean_connected_success') or penalized_pass) or report['status']!='physically_replayed' or not report.get('handed_off') or report.get('result',{}).get('reason')!='success':raise ValueError('Connected physical validation did not pass')
        self.validation=report
        self.spec=report['spec'];self.initial=record['initial'];self.c=record['config']['vehicle'];self.dt=record['config']['simulation']['dt']
        self.speed_cap=float(self.spec.get('speed_cap_mps',.5))
        if not math.isfinite(self.speed_cap) or not 0<self.speed_cap<=.5:raise ValueError('Invalid deployment speed cap')
        if record['config']!=load_config(self.spec['scene_config']) or record['initial']!=record['options']['state']:
            raise ValueError('Physical validation scene or initial state changed')
        verify_snapshot(Path(self.spec['rear_model']).parent)
        if self.dt!=.5:raise ValueError('Policy decision period must match 0.5s')
        self.env=ParkingEnv(record['config']);idx=record['options']['bay_index']
        obs,_=self.env.reset(seed=record['seed'],options=record['options'])
        self.plan=json.loads((Path(validation_report).parent/'plan.json').read_text())
        validate_cached_plan(self.plan,self.env,approach_planner(self.env,self.spec),obs)
        grid=json.loads(Path(self.spec['handoff_grid']).read_text());self.bank=json.loads(Path(self.spec['bank']).read_text())
        if setup_only(self.spec) and grid.get('speed_cap_mps')!=self.speed_cap:raise ValueError('Deployment speed cap differs from tested PPO entry')
        if grid['clean_successes']!=54 or len(grid['cases'])!=54 or any(x['reason']!='success' or x.get('lines')!=0 for x in grid['cases']) or grid['scene_sha256']!=hashlib.sha256(Path(self.spec['scene_config']).read_bytes()).hexdigest() or grid['source_bank_sha256']!=hashlib.sha256(Path(self.spec['bank']).read_bytes()).hexdigest():raise ValueError('Changed handoff evidence')
        self.rear=FrozenRear(self.spec['rear_model'],record['config'])
        if grid['rear_identity']!=self.rear.identity:raise ValueError('Changed rear policy')
        proxy=copy.deepcopy(self.c);proxy['speed_gain']=self.spec['stopping_proxy_gain']
        self.reference=ResponseReference(proxy,self.plan,speed=self.spec['reference_speed_mps'],decision_dt=self.dt,feedback=self.spec['reference_feedback'],handoff=self.bank)
        self.reference.segments[0]['direction']=1;self.gate=HandoffGate(self.bank,self.c)
        self.switched=False;self.hold=0.;self.last_decision=None;self.action=np.zeros(2);self.line_crossings=0;self.line_active=False
        self.origin=np.asarray(self.env.config['layout']['world_origin']);self.world_yaw=self.env.config['layout']['world_yaw']
        self.path=np.array([[s['state']['x'],s['state']['y'],s['state']['yaw']] for s in record['steps']])
        self.phase='initializing'
        self.direct_ppo=report.get('direct_ppo_entry',False)
        self.setup_decisions=0;self.ppo_decisions=0

    def observe(self,state,telemetry,obstacles,now,receipt_ages):
        h=state['header'];stamp=h['stamp']['sec']+h['stamp']['nanosec']/1e9
        ages=[now-stamp,now-telemetry['stamp_sec'],*receipt_ages]
        if not all(math.isfinite(x) and 0<=x<=.3 for x in ages):raise ValueError('STALE_STATE_OR_TELEMETRY')
        if abs(stamp-telemetry['stamp_sec'])>.1:raise ValueError('UNSYNCHRONIZED_STATE_AND_STEERING')
        if state['status']!=1 or state['map_id']!=1 or telemetry['map_id']!=1 or h['frame_id']!='mgeo_local' or telemetry['frame_id']!='mgeo_local':raise ValueError('STATE_MAP_FRAME_INVALID')
        if state['status_packet_length']!=245 or telemetry['packet_length']!=245:raise ValueError('PACKET_LAYOUT_CHANGED')
        p=state['pose']['position'];q=state['pose']['orientation'];speed=state['twist']['linear']['x'];steer=math.radians(telemetry['front_steer_angle_deg_raw'])
        if not np.isfinite([p['x'],p['y'],speed,steer,*q.values()]).all() or not .99<=sum(q[k]**2 for k in ('x','y','z','w'))<=1.01:raise ValueError('NONFINITE_OR_INVALID_POSE')
        for field,expected in [('length_m',self.c['front']+self.c['rear']),('width_m',self.c['width']),('wheelbase_m',self.c['wheelbase'])]:
            if not math.isfinite(telemetry[field]) or abs(telemetry[field]-expected)>.03:raise ValueError('VEHICLE_GEOMETRY_CHANGED')
        from .maneuver_speed import observed_speed_limit
        if abs(speed)>observed_speed_limit(self.env.config) or abs(steer)>self.c['max_steer']+.02:raise ValueError('VEHICLE_LIMIT_EXCEEDED')
        yaw=math.atan2(2*(q['w']*q['z']+q['x']*q['y']),1-2*(q['y']**2+q['z']**2))
        local=(np.array([p['x'],p['y']])-self.origin)@rotation(self.world_yaw)
        gear={4:1,2:-1}.get(telemetry['gear'],0)
        self.env.state=State(*local,wrap(yaw-self.world_yaw),speed,steer,gear)
        self.env.obstacles=[(np.asarray(o['polygon'])-self.origin)@rotation(self.world_yaw) for o in obstacles]
        self.env.obstacle_lower=np.array([p.min(0) for p in self.env.obstacles]).reshape(-1,2)
        self.env.obstacle_upper=np.array([p.max(0) for p in self.env.obstacles]).reshape(-1,2)
        if self.env._outside():raise ValueError('BODY_OUTSIDE_DRIVABLE_MAP')
        if setup_only(self.spec) and not self.switched and not setup_outside_bay(self.env):raise ValueError('SETUP_ENTERED_PARKING_BAY')
        paint_ids=self.env.paint.contact_ids(footprint(self.env.state,self.c))
        if paint_ids and not self.line_active:self.line_crossings+=1
        self.line_active=bool(paint_ids)
        if self.spec.get('control_strategy')=='ppo_only_trial':
            distance_value=None;yaw_error=None
        else:
            # Sparse rear-policy samples may be ~0.5m apart. Measure distance to
            # the continuous segments rather than falsely stopping halfway between.
            start=self.path[:-1,:2];delta=self.path[1:,:2]-start
            fraction=np.clip(np.sum((local-start)*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-12),0.,1.)
            distance=np.linalg.norm(local-(start+fraction[:,None]*delta),axis=1)
            angle_delta=wrap(self.path[1:,2]-self.path[:-1,2])
            expected_yaw=wrap(self.path[:-1,2]+fraction*angle_delta)
            yaw_errors=np.abs(wrap(self.env.state.yaw-expected_yaw))
            # At a crossing/reversal, the spatially closest branch can have a
            # different heading. Require one continuous segment to satisfy BOTH
            # existing limits; do not loosen either limit or mix separate minima.
            near=int(np.maximum(distance/.20,yaw_errors/.16).argmin())
            yaw_error=float(yaw_errors[near])
            if not (self.spec.get('control_strategy')=='ppo_only_trial' or setup_only(self.spec) and self.switched) and (distance[near]>.20 or yaw_error>.16):raise ValueError('TRACKING_DEVIATION')
            distance_value=float(distance[near])
        self.env.estimate=self.env.provider.read(self.env)
        return dict(world_pose=[p['x'],p['y'],yaw],training_state=self.env.state.to_dict(),path_error_m=distance_value,path_yaw_error_rad=yaw_error,wire_gear=telemetry['gear'],sampled_paint_ids=paint_ids,sampled_paint_entries=self.line_crossings)

    def check_start(self):
        s=self.env.state;a=self.initial
        if np.linalg.norm([s.x-a['x'],s.y-a['y']])>.03 or abs(wrap(s.yaw-a['yaw']))>.01 or abs(s.speed)>.025:
            raise ValueError('LIVE_START_CHANGED_REPLAN_REQUIRED')

    def decision(self,now):
        if self.env.state.gear not in (-1,1):return dict(steer=self.env.state.steer,speed=0.,reason='WAIT_DRIVE_GEAR')
        if self.last_decision is not None and now-self.last_decision<self.dt-1e-6:
            return self.command()
        if self.last_decision is not None and now-self.last_decision>self.dt+.3:raise ValueError('POLICY_DECISION_DEADLINE_MISSED')
        obs=self.env.observation()
        if not self.switched and self.gate.update(obs,self.bank['target_id'],self.dt):self.switched=True
        if self.switched:
            self.action=self.rear.predict(obs);self.ppo_decisions+=1
        else:
            self.action=np.zeros(2,np.float32) if self.direct_ppo else self.reference.predict(reference_observation(self.env.estimate,obs))[0]
            self.setup_decisions+=1
        if not np.isfinite(self.action).all():raise ValueError('INVALID_POLICY_ACTION')
        self.phase=('ppo_parking' if setup_only(self.spec) else 'rear_policy') if self.switched else 'wait_ppo_entry' if self.direct_ppo else self.reference.phase
        if self.phase=='terminal_needs_replan':raise ValueError('TERMINAL_ALIGNMENT_OUTSIDE_CERTIFIED_REGION')
        self.last_decision=now
        if self.env.success_geometry():self.hold+=self.dt
        else:self.hold=0.
        if self.switched and self.hold>=self.env.sim['success_hold']:self.phase='success';self.action=np.array([self.env.state.steer/self.c['max_steer'],0.])
        return self.command()

    def command(self):
        speed=float(np.clip(self.action[1]*self.c['max_speed'],-self.speed_cap,self.speed_cap))
        if abs(speed)<self.c.get('speed_deadband_mps',0.):speed=0.
        return dict(steer=float(np.clip(self.action[0]*self.c['max_steer'],-self.c['max_steer'],self.c['max_steer'])),speed=speed,reason=self.phase)
    def close(self):self.env.close();self.rear.close()


class LaunchGuard:
    """Settle steering, verify low-speed motion, then slew to the PPO target.

    This limits an actuator command; it never chooses a driving direction or
    steering angle. Direction mismatch checks remain in the live supervisor.
    """
    def __init__(self,initial_speed=.10,acceleration=.20,steering_mode='settle_before_motion'):
        if not 0<initial_speed<=.1 or not 0<acceleration<=.5:raise ValueError('Invalid launch limits')
        if steering_mode not in ('settle_before_motion','continuous_low_speed'):
            raise ValueError('Unknown launch steering mode')
        self.steering_mode=steering_mode
        self.initial_speed=initial_speed;self.acceleration=acceleration;self.reset()
    def reset(self):
        self.direction=None;self.correct_since=None;self.steer_since=None;self.wait_since=None
        self.last_time=None;self.last_speed=0.;self.verified=False
    def apply(self,command,speed,actual_steer,now):
        result=dict(command)
        if not np.isfinite([speed,actual_steer,now,command['speed'],command['steer']]).all():raise ValueError('NONFINITE_LAUNCH_INPUT')
        target=command['speed']
        if command['stop'] or abs(target)<.01:
            self.reset();return result
        direction=1 if target>0 else -1
        if self.direction!=direction:
            self.reset();self.direction=direction
        dt=0. if self.last_time is None else now-self.last_time
        if dt<0:raise ValueError('NONMONOTONIC_LAUNCH_TIME')
        dt=min(dt,.1);self.last_time=now
        if not self.verified:
            if self.steering_mode=='settle_before_motion':
                if abs(actual_steer-command['steer'])<=.03:
                    self.steer_since=now if self.steer_since is None else self.steer_since
                else:self.steer_since=None
                if self.steer_since is None or now-self.steer_since<.2:
                    self.wait_since=now if self.wait_since is None else self.wait_since
                    if now-self.wait_since>2.:raise ValueError('LAUNCH_STEERING_NOT_SETTLED')
                    result.update(speed=0.,stop=True,reason='WAIT_LAUNCH_STEERING')
                    self.last_speed=0.;return result
            # This target settled successfully. A later PPO steering change
            # needs its own continuous waiting interval, not an expired timer.
            self.wait_since=None
            if speed*direction>=.03:
                self.correct_since=now if self.correct_since is None else self.correct_since
                self.verified=now-self.correct_since>=.2
            else:self.correct_since=None
        limit=self.initial_speed if not self.verified else max(self.initial_speed,abs(self.last_speed)+self.acceleration*dt)
        result['speed']=direction*min(abs(target),limit)
        if abs(result['speed'])+1e-9<abs(target):result['reason']='PPO_LAUNCH_LIMIT' if not self.verified else 'PPO_SPEED_RAMP'
        self.last_speed=result['speed'];return result


class CommandedMotionClock:
    """Count transmitted motion, excluding steering/gear/sensor preparation."""
    def __init__(self):self.elapsed=0.;self.last=None;self.moving=False
    def observe(self,now,moving):
        if not math.isfinite(now) or self.last is not None and now<self.last:
            raise ValueError('NONMONOTONIC_MOTION_CLOCK')
        if self.last is not None and self.moving:self.elapsed+=min(now-self.last,.1)
        self.last=now;self.moving=bool(moving)


class GearGuard:
    def __init__(self,post_ack_dwell_s=0.):
        if not math.isfinite(post_ack_dwell_s) or not 0<=post_ack_dwell_s<=1.:raise ValueError('Invalid post-ack gear dwell')
        self.pending=None;self.since=None;self.stopped_since=None;self.fault=None
        self.post_ack_dwell_s=post_ack_dwell_s;self.settle_until=None;self.settle_gear=None
    def resume_after_observation_stop(self,speed,wire_gear,expected_gear,now):
        """Fresh standstill + real ACK after a sensor-only braking pause.

        Preserve real faults. An old pending timeout is not allowed to count
        missing sensor time after the requested gear is freshly acknowledged.
        """
        if self.fault:raise ValueError(self.fault)
        if not np.isfinite([speed,now]).all() or abs(speed)>.025:
            raise ValueError('GEAR_RECOVERY_NOT_STOPPED')
        if wire_gear not in (1,2,4) or wire_gear!=expected_gear:
            raise ValueError('GEAR_RECOVERY_ACK_MISMATCH')
        if self.pending is not None:
            if wire_gear!=self.pending:raise ValueError('GEAR_RECOVERY_ACK_MISMATCH')
            self.pending=None;self.since=None
            self.settle_until=now+self.post_ack_dwell_s;self.settle_gear=wire_gear
        elif self.settle_gear is not None and wire_gear!=self.settle_gear:
            raise ValueError('GEAR_ACK_LOST')
        self.stopped_since=now

    def apply(self,speed,wire_gear,desired_speed,steer,now):
        if wire_gear not in (1,2,4):raise ValueError('UNKNOWN_GEAR')
        if not np.isfinite([speed,desired_speed,steer,now]).all():raise ValueError('NONFINITE_GEAR_INPUT')
        stopped=abs(speed)<=.025
        self.stopped_since=(now if self.stopped_since is None else self.stopped_since) if stopped else None
        if self.fault:raise ValueError(self.fault)
        if self.pending is not None:
            if now-self.since>1.5:
                self.fault='GEAR_ACK_TIMEOUT';raise ValueError(self.fault)
            if wire_gear==self.pending:
                self.pending=None;self.since=None;self.settle_until=now+self.post_ack_dwell_s;self.settle_gear=wire_gear
            else:return dict(speed=0.,steer=steer,gear=self.pending,stop=True,reason='WAIT_GEAR_ACK')
        if self.settle_until is not None and now<self.settle_until:
            if wire_gear!=self.settle_gear:raise ValueError('GEAR_ACK_LOST')
            return dict(speed=0.,steer=steer,gear=wire_gear,stop=True,reason='GEAR_SETTLING')
        desired=4 if desired_speed>.01 else 2 if desired_speed<-.01 else 4 if wire_gear==1 else wire_gear
        if wire_gear!=desired:
            if not stopped or now-self.stopped_since<.5:return dict(speed=0.,steer=steer,gear=wire_gear,stop=True,reason='BRAKE_BEFORE_SHIFT')
            self.pending=desired;self.since=now
            return dict(speed=0.,steer=steer,gear=desired,stop=True,reason='WAIT_GEAR_ACK')
        return dict(speed=desired_speed,steer=steer,gear=wire_gear,stop=False,reason='READY')


def braking_clear(world_pose,speed,target_speed,actual_steer,target_steer,obstacles,vehicle,sensor_age):
    from morai_common.collision import collision_mask
    envelope=SimpleNamespace(front=vehicle['front'],rear=vehicle['rear'],half_width=vehicle['width']/2,margin=.1,step=.02,continuous_polygon_sweep=True)
    v=max(abs(speed),abs(target_speed));delay=.6+sensor_age
    horizon=max(.25,v*delay+v*v/(2*.5)+.1);station=np.linspace(0.,horizon,25)
    direction=-1 if speed<-.025 or target_speed<-.01 else 1
    times=station/max(v,.1)
    for steer in ((actual_steer,) if abs(actual_steer-target_steer)<1e-6 else (actual_steer,target_steer)):
        k=math.tan(steer)/vehicle['wheelbase'];signed=station*direction
        local=np.column_stack([signed,np.zeros(len(signed))]) if abs(k)<1e-8 else np.column_stack([np.sin(k*signed)/k,(1-np.cos(k*signed))/k])
        xy=local@rotation(world_pose[2]).T+world_pose[:2];yaw=world_pose[2]+k*signed
        if collision_mask(xy,yaw,obstacles,envelope).any() or collision_mask(xy,yaw,obstacles,envelope,times).any():
            raise ValueError('OBSTACLE_IN_CURRENT_OR_BRAKING_SWEEP')
    return dict(clear=True,braking_horizon_m=horizon,sensor_age_s=sensor_age)
