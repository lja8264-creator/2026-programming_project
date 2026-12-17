"""Opt-in offline reset randomization and MORAI guard response surrogate.

No ROS, sockets, routes, teacher actions, or changes to production actuators.
"""
import copy
import math
import numpy as np
from .direct_ppo import DirectParkingEnv
from .env import ParkingEnv
from .geometry import wrap
from .model import Actuator,footprint
from .trial_core import GearGuard,LaunchGuard


class RepeatedShiftPenalty:
    """Charge repeated short D/R legs, measured between acknowledged shifts."""
    def __init__(self, distance_m, max_cost):
        self.distance_m = distance_m
        self.max_cost = max_cost
        self.travel = 0.
        self.has_shifted = False
        self.previous_short = False
        self.total_cost = 0.

    def shift(self, old_wire, new_wire):
        if old_wire == new_wire:
            return
        if {old_wire, new_wire} == {2, 4}:
            short = self.has_shifted and self.travel < self.distance_m
            if short and self.previous_short:
                self.total_cost += self.max_cost * (1. - self.travel / self.distance_m)
            self.has_shifted = True
            self.previous_short = short
        else:
            self.has_shifted = self.previous_short = False
        self.travel = 0.


class GuardedActuator:
    """Same gear/launch guards as live control; ACKs are simulated, not measured."""
    def __init__(self,config,state,rng,randomized=True,wire_gear=None):
        self.base=Actuator(config);self.switches=0;self.now=0.;self.pending=None
        self.wire=wire_gear if wire_gear is not None else (2 if state.gear==-1 else 4)
        if self.wire not in (1,2,4):raise ValueError('Invalid surrogate initial wire gear')
        state.gear={1:0,2:-1,4:1}[self.wire]
        self.guard=GearGuard(post_ack_dwell_s=float(rng.uniform(.8,1.)) if randomized else 1.)
        self.launch=LaunchGuard(initial_speed=float(rng.uniform(.08,.1)) if randomized else .1,
            acceleration=float(rng.uniform(.16,.24)) if randomized else .2)
        self.ack_delay=float(rng.uniform(.02,.08)) if randomized else .04
        self.preparing=False;self.reason='INITIAL';self.origin=state.pose()[:2].copy()
        self.pilot_since=None;self.pilot_done=False
        self.protected_seconds=0.
        self.shift_penalty=None

    def needs_preparation(self,state,target_speed):
        if abs(target_speed)<.01:return False
        desired=2 if target_speed<0 else 4
        return (self.wire!=desired or self.guard.pending is not None or
            self.guard.settle_until is not None and self.now<self.guard.settle_until or
            not self.launch.verified or
            not self.pilot_done and np.linalg.norm(state.pose()[:2]-self.origin)>=.4)

    def update(self,state,target_steer,target_speed,dt):
        self.now+=dt
        if self.pending is not None and self.now>=self.pending[1]:
            new=self.pending[0];self.switches+=int(new!=self.wire)
            if self.shift_penalty is not None:
                self.shift_penalty.shift(self.wire,new)
            self.wire=new;state.gear={1:0,2:-1,4:1}[new];self.pending=None
        pilot=not self.pilot_done and np.linalg.norm(state.pose()[:2]-self.origin)>=.4
        if pilot:
            if self.pilot_since is None:self.pilot_since=self.now;self.launch.reset()
            if self.now-self.pilot_since>1. and abs(state.speed)<.025:self.pilot_done=True;pilot=False
        if pilot:
            out=dict(speed=0.,steer=state.steer,gear=self.wire,stop=True,reason='PILOT_BRAKING')
        else:
            out=self.guard.apply(state.speed,self.wire,target_speed,target_steer,self.now)
            out=self.launch.apply(out,state.speed,state.steer,self.now)
        if out['gear']!=self.wire and self.pending is None:
            if abs(state.speed)>.025:raise ValueError('Surrogate gear request while moving')
            self.pending=(out['gear'],self.now+self.ack_delay)
        self.preparing=bool(out['stop'] and abs(target_speed)>.01)
        self.reason=out['reason']
        if out['stop'] and out['reason'] in ('BRAKE_BEFORE_SHIFT','WAIT_GEAR_ACK',
                'GEAR_SETTLING','WAIT_LAUNCH_STEERING','PILOT_BRAKING'):
            self.protected_seconds+=dt
        speed,steer=self.base.update(state,out['steer'],0. if out['stop'] else out['speed'],dt)
        if self.shift_penalty is not None:
            self.shift_penalty.travel += abs(speed)*dt
        return speed,steer


class GeneralizationParkingEnv(DirectParkingEnv):
    """Continuous starts with physical rejection and guarded command response."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .boundary_clearance import validate
        validate(self.config)
        from .alignment_correction import validate as validate_correction
        validate_correction(self.config)

    def soft_boundary_active(self):
        return self.bay['id'] in self.config.get('boundary_clearance_training',{}).get('target_ids',[])

    def _outside(self):
        if not self.soft_boundary_active():return super()._outside()
        body=footprint(self.state,self.c);x0,x1,y0,y1=self.sim['bounds']
        return bool(np.any(body[:,0]<x0) or np.any(body[:,0]>x1) or np.any(body[:,1]<y0) or np.any(body[:,1]>y1)
                    or self.drivable is not None and not self.drivable.covers(body,margin=0.))

    def _motion_outside(self,body,padding):
        if not self.soft_boundary_active():return super()._motion_outside(body,padding)
        # Keep the conservative inter-sample movement envelope, without adding
        # the optional training clearance to the physical body.
        return self.drivable is not None and not self.drivable.covers(body,padding=padding,margin=0.)

    def reset(self,*,seed=None,options=None):
        explicit=options is not None and 'state' in options
        obs,info=super().reset(seed=seed,options=options)
        rule=dict(self.config['generalization_training'])
        rule.update(rule.get('by_start_kind',{}).get(self.start_kind,{}))
        self.reset_attempts=0;self.reset_fallback=False
        if not explicit:
            anchor=copy.deepcopy(self.initial_state);kind=self.start_kind;index=self.config['layout']['bays'].index(
                next(b for b in self.config['layout']['bays'] if b['id']==self.bay['id']))
            # Fixed evaluation cases never enter this rejection sampler.
            for attempt in range(128):
                self.reset_attempts=attempt+1;state=copy.deepcopy(anchor)
                focused=self.bay['id'] in rule.get('focus_targets',[rule.get('focus_target')])
                distance=float(rule['position_jitter_m'] if focused else rule.get('rehearsal_position_jitter_m',.2))
                angle=math.radians(rule['yaw_jitter_deg'] if focused else rule.get('rehearsal_yaw_jitter_deg',3.))
                state['x']+=float(self.np_random.uniform(-distance,distance))
                state['y']+=float(self.np_random.uniform(-distance,distance))
                state['yaw']=wrap(state['yaw']+float(self.np_random.uniform(-angle,angle)))
                try:
                    obs,info=ParkingEnv.reset(self,options=dict(stage=3,bay_index=index,state=state,start_kind=kind))
                    if focused and rule.get('require_unfinished',False) and self.parking_geometry():continue
                    if focused and rule.get('require_outside_bay',False):
                        from .geometry import intersects,box
                        from .model import footprint
                        if intersects(footprint(self.state,self.c),box(self.bay)):continue
                    break
                except ValueError as exc:
                    if 'Requested start is invalid/colliding/outside' not in str(exc):raise
            else:
                self.reset_fallback=True
                obs,info=ParkingEnv.reset(self,options=dict(stage=3,bay_index=index,state=anchor,start_kind=kind))
        randomized=bool(not explicit or (options or {}).get('randomize_guard',False))
        wire=(options or {}).get('initial_wire_gear')
        if wire is None and not explicit and self.np_random.random()<rule.get('park_start_probability',.25):wire=1
        physical=copy.deepcopy(self.c)
        physical['speed_deadband_mps']=rule.get('live_speed_deadband_mps',self.c.get('speed_deadband_mps',0.))
        self.actuator=GuardedActuator(physical,self.state,self.np_random,randomized,wire)
        self.initial_state=self.state.to_dict();self.estimate=self.provider.read(self)
        self.stop_behavior=None
        if self.config.get('unproductive_stop_training'):
            from .stop_behavior import StopBehavior
            self.stop_behavior=StopBehavior(self.config['unproductive_stop_training'],self.state.pose())
        self.boundary_near_seconds=0.
        self.alignment_correction=None
        if self.config.get('alignment_correction_training'):
            from .alignment_correction import AlignmentCorrection
            self.alignment_correction=AlignmentCorrection(
                self.config['alignment_correction_training'],self.state.pose(),self.goal)
        # Keep the reset's actual P/D/R visible, including in logs and test cases.
        return self.observation(),self.info('running',{})

    def step(self,action):
        _,_,speed=self.command_targets(action);regular_dt=self.sim['dt'];steps=self.steps
        total=0.;terms={};result=None;before=self.elapsed;terminated=truncated=False
        protected_before=self.actuator.protected_seconds
        try:
            if self.actuator.needs_preparation(self.state,speed):
                self.sim['dt']=.04
                for _ in range(250):
                    result=ParkingEnv.step(self,action);obs,reward,terminated,truncated,info=result
                    total+=reward
                    for key,value in info['reward_terms'].items():terms[key]=terms.get(key,0.)+value
                    if terminated or truncated or not self.actuator.preparing:break
                else:raise ValueError('Surrogate preparation exceeded 10 seconds')
            self.sim['dt']=regular_dt
            if not (terminated or truncated):
                result=ParkingEnv.step(self,action);obs,reward,terminated,truncated,info=result;total+=reward
                for key,value in info['reward_terms'].items():terms[key]=terms.get(key,0.)+value
        finally:self.sim['dt']=regular_dt
        self.steps=steps+1;info['episode_step']=self.steps;info['reward_terms']=terms
        info['guarded_step_seconds']=self.elapsed-before
        if self.stop_behavior is not None:
            elapsed=self.elapsed-before;protected=min(elapsed,max(0.,self.actuator.protected_seconds-protected_before))
            cost=self.stop_behavior.update(self.state.pose(),elapsed,
                stationary=abs(self.state.speed)<=self.c['gear_stop_speed'],
                stop_requested=abs(speed)<=self.actuator.base.c.get('speed_deadband_mps',0.),
                eligible=bool(self.estimate.valid and not (terminated or truncated)),
                protected_seconds=protected,success=self.success_geometry())
            terms['unproductive_stop']=cost;total+=cost
            rule=self.stop_behavior.rule
            if rule.get('stall_timeout_s'):
                terms['policy_stall']=0.
                scoped=self.bay['id'] in rule.get('stall_target_ids',[self.bay['id']])
                timeout=rule['stall_timeout_s']
                if self.alignment_correction is not None and self.alignment_correction.active(self.state.pose()):
                    timeout=self.alignment_correction.rule['near_stall_timeout_s']
                if scoped and not (terminated or truncated) and not self.success_geometry() and self.stop_behavior.wait>=timeout:
                    terminated=True;self.done=True
                    info.update(reason='policy_stall',is_success=False)
                    terms['policy_stall']=rule['stall_failure_penalty'];total+=terms['policy_stall']
            info.update(unproductive_stop_seconds=self.stop_behavior.total_seconds,
                longest_unproductive_stop_s=self.stop_behavior.longest,
                protected_stop_seconds=self.actuator.protected_seconds)
        if self.alignment_correction is not None:
            tracker=self.alignment_correction
            valid=bool(self.estimate.valid and (not (terminated or truncated) or info['reason']=='success'))
            bonus=tracker.update(self.state.pose(),eligible=valid)
            terms['alignment_correction']=bonus;total+=bonus
            _,angle,lateral=tracker.measure(self.state.pose())
            info.update(correction_active=bool(valid and tracker.active(self.state.pose())),
                correction_angle_rad=angle,correction_lateral_m=lateral,
                correction_total_bonus=tracker.total_bonus)
        if self.config.get('boundary_clearance_training'):
            from .boundary_clearance import proximity_cost
            clearance=None;cost=0.
            if self.soft_boundary_active():
                rule=self.config['boundary_clearance_training'];clearance=self.drivable.clearance(footprint(self.state,self.c))
                # Charge for real simulated time, including guard preparation,
                # rather than the count of policy decisions.
                seconds=self.elapsed-before
                if clearance<rule['soft_margin_m']:self.boundary_near_seconds+=seconds
                cost=proximity_cost(clearance,seconds,rule)
            terms['boundary_clearance']=cost;total+=cost
            info.update(boundary_clearance_m=clearance,boundary_near_seconds=self.boundary_near_seconds)
        return obs,float(total),terminated,truncated,info

    def info(self,reason,terms):
        info=super().info(reason,terms)
        info.update(reset_attempts=getattr(self,'reset_attempts',0),reset_fallback=getattr(self,'reset_fallback',False))
        return info
