"""Offline bicycle plant with the same gear/launch guards as live MORAI.

This models command gating; it does not certify MORAI dynamics. ACK delay must
come from an explicit calibration record. Collision and success stay in Gym.
"""
import copy
import math
from .model import Actuator
from .trial_core import GearGuard,LaunchGuard
from .direct_live import LiveParkingEnv,live_speed_deadband
from .direct_ppo import DirectParkingEnv


class ExecutionActuator:
    def __init__(self,vehicle,settings):
        self.c=copy.deepcopy(vehicle)
        self.plant=Actuator(self.c)
        self.guard=GearGuard(post_ack_dwell_s=1.)
        self.launch=LaunchGuard(steering_mode=settings.get('steering_mode','settle_before_motion'))
        self.ack_delay=float(settings['gear_ack_delay_s'])
        self.period=float(settings.get('control_period_s',.04))
        self.speed_cap=float(settings.get('speed_cap_mps',self.c['max_speed']))
        if not math.isfinite(self.ack_delay) or not 0<self.ack_delay<=1.5:
            raise ValueError('Invalid calibrated gear ACK delay')
        if not math.isfinite(self.period) or not 0<self.period<=.1:
            raise ValueError('Invalid execution control period')
        if not math.isfinite(self.speed_cap) or not 0<self.speed_cap<=self.c['max_speed']:
            raise ValueError('Invalid execution speed cap')
        self.time=0.;self.next_control=0.;self.command=None
        self.request=None;self.request_age=0.;self.switches=0

    def update(self,state,target_steer,target_speed,dt):
        self.time+=dt
        target_speed=max(-self.speed_cap,min(self.speed_cap,target_speed))
        if abs(target_speed)<self.c.get('speed_deadband_mps',0.):target_speed=0.
        wire={-1:2,0:1,1:4}[state.gear]
        if self.command is None or self.time+1e-9>=self.next_control:
            self.command=self.guard.apply(state.speed,wire,target_speed,target_steer,self.time)
            self.command=self.launch.apply(self.command,state.speed,state.steer,self.time)
            self.next_control=self.time+self.period
        requested=self.command['gear']
        if requested!=wire and abs(state.speed)<=.025:
            if self.request!=requested:self.request=requested;self.request_age=0.
            self.request_age+=dt
            if self.request_age+1e-9>=self.ack_delay:
                state.gear={2:-1,4:1,1:0}[requested]
                self.switches+=1;self.request=None;self.request_age=0.
        else:self.request=None;self.request_age=0.
        speed=0. if self.command['stop'] else self.command['speed']
        return self.plant.update(state,self.command['steer'],speed,dt)


class ExecutionParkingEnv(DirectParkingEnv,LiveParkingEnv):
    def reset(self,**kwargs):
        settings=self.config['execution_model']
        value=float(settings.get('effective_wheelbase_m',self.c['wheelbase']))
        bounds=settings.get('effective_wheelbase_range_m')
        self.effective_wheelbase=value
        result=super().reset(**kwargs)
        if bounds is not None:
            lo,hi=map(float,bounds)
            if not 0<lo<=hi or not math.isfinite(hi):raise ValueError('Invalid effective wheelbase range')
            self.effective_wheelbase=float(self.np_random.uniform(lo,hi))
        if not math.isfinite(self.effective_wheelbase) or self.effective_wheelbase<=0:
            raise ValueError('Invalid effective wheelbase')
        vehicle=copy.deepcopy(self.c);vehicle['speed_deadband_mps']=live_speed_deadband(self.config)
        self.actuator=ExecutionActuator(vehicle,self.config['execution_model'])
        return result

    def kinematic_wheelbase(self):
        return getattr(self,'effective_wheelbase',self.c['wheelbase'])
