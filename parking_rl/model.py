"""Rear axle bicycle model plus separate bounded command-following layer."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .geometry import rectangle, wrap


@dataclass
class State:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    speed: float = 0.
    steer: float = 0.
    gear: int = 1  # +1 drive, -1 reverse, not MORAI wire codes

    def pose(self): return np.array([self.x,self.y,self.yaw])
    def to_dict(self): return asdict(self)


class Actuator:
    def __init__(self, config):
        self.c = config
        self.wait = 0.
        self.switches = 0
        self.longitudinal=None
        if config.get('longitudinal_model','first_order')=='second_order_v1':
            from .longitudinal import SecondOrderLongitudinal
            self.longitudinal=SecondOrderLongitudinal(config)
        elif config.get('longitudinal_model','first_order')!='first_order':raise ValueError('Unknown longitudinal model')

    def update(self, state, target_steer, target_speed, dt):
        c = self.c
        target_steer = np.clip(target_steer,-c['max_steer'],c['max_steer'])
        target_speed = np.clip(target_speed,-c['max_speed'],c['max_speed'])
        if abs(target_speed)<c.get('speed_deadband_mps',0.):target_speed=0.
        rate = np.clip((target_steer-state.steer)/max(c['steer_tau'],dt),-c['steer_rate'],c['steer_rate'])
        state.steer += float(rate)*dt
        desired = 1 if target_speed>0.01 else -1 if target_speed<-.01 else state.gear
        effective = target_speed
        if desired != state.gear:
            effective = 0.
            if abs(state.speed)<=c['gear_stop_speed']:
                self.wait += dt
                if self.wait+1e-9>=c['gear_dwell']:
                    state.gear=desired;self.switches+=1;self.wait=0.
            else: self.wait=0.
        else: self.wait=0.
        # Changing gear never teleports velocity or immediately applies reverse torque.
        accelerating = effective*state.speed>=0 and abs(effective)>abs(state.speed)
        limit = c['acceleration'] if accelerating else c['deceleration']
        if self.longitudinal is None:
            dv = float(np.clip(c['speed_gain']*(effective-state.speed),-limit,limit))*dt
            if abs(dv)>abs(effective-state.speed): dv=effective-state.speed
        else:dv=self.longitudinal.update(state.speed,effective,dt)-state.speed
        old_speed, old_steer = state.speed, state.steer-float(rate)*dt
        state.speed += dv
        if effective==0 and abs(state.speed)<1e-4: state.speed=0.
        return (old_speed+state.speed)/2, (old_steer+state.steer)/2


def integrate(state, speed, steer, dt, wheelbase):
    distance=speed*dt
    curvature=math.tan(steer)/wheelbase
    angle=curvature*distance
    if abs(curvature)<1e-9:
        state.x+=distance*math.cos(state.yaw);state.y+=distance*math.sin(state.yaw)
    else:
        state.x+=(math.sin(state.yaw+angle)-math.sin(state.yaw))/curvature
        state.y+=(-math.cos(state.yaw+angle)+math.cos(state.yaw))/curvature
    state.yaw=wrap(state.yaw+angle)


def footprint(state, config):
    return rectangle(state.x,state.y,state.yaw,config['front'],config['rear'],config['width'])
