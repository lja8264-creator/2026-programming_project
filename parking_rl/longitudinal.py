"""Optional bounded second-order speed response, identified in a separate config.

A simulator velocity-loop surrogate, not a tyre/powertrain physics claim.
Legacy Actuator does not instantiate it unless explicitly selected.
"""
from collections import deque
import math


class SecondOrderLongitudinal:
    def __init__(self,vehicle):
        self.c=vehicle;self.p=vehicle['longitudinal_response']
        if self.p.get('schema')!='second_order_v1':raise ValueError('Unknown longitudinal response schema')
        for key in ('natural_frequency','damping','stop_gain'):
            if not math.isfinite(self.p[key]) or self.p[key]<=0:raise ValueError('Invalid second-order response')
        if not math.isfinite(self.p['delay_s']) or not 0<=self.p['delay_s']<=1.:raise ValueError('Invalid response delay')
        self.max_dt=min(.02,.25/self.p['natural_frequency'],.25/(2*self.p['damping']*self.p['natural_frequency']))
        self.acceleration=0.;self.time=0.;self.history=deque([(-float('inf'),0.)])
    def update(self,speed,target,dt):
        if not math.isfinite(dt) or dt<=0 or not all(math.isfinite(v) for v in (speed,target)):
            raise ValueError('Finite state and positive integration dt required')
        if dt>self.max_dt+1e-10:
            # Same fine integration for CLI experiments and Gym runtime.
            n=math.ceil(dt/self.max_dt)
            for _ in range(n):speed=self.update(speed,target,dt/n)
            return speed
        c=self.c;p=self.p
        target=max(-c['max_speed'],min(c['max_speed'],target))
        if abs(target)<c.get('speed_deadband_mps',0.):target=0.
        self.history.append((self.time,target));when=self.time-p['delay_s']
        while len(self.history)>1 and self.history[1][0]<=when+1e-12:self.history.popleft()
        effective=self.history[0][1]
        # A stop clears propulsion history so delayed old torque cannot restart
        # a stopped vehicle or leak across a stopped gear change.
        if target==0.:
            self.history=deque([(self.time,0.)]);effective=0.
        if effective==0.:
            accel=max(-c['deceleration'],min(c['deceleration'],-p['stop_gain']*speed))
            dv=accel*dt
            if abs(dv)>abs(speed):dv=-speed
            result=speed+dv;self.acceleration=dv/dt
        else:
            wn=p['natural_frequency'];z=p['damping']
            self.acceleration+=(wn*wn*(effective-speed)-2*z*wn*self.acceleration)*dt
            lo,hi=(-c['deceleration'],c['acceleration']) if effective>0 else (-c['acceleration'],c['deceleration'])
            self.acceleration=max(lo,min(hi,self.acceleration))
            result=speed+self.acceleration*dt
        limited=max(-c['max_speed'],min(c['max_speed'],result))
        if limited!=result:self.acceleration=0.
        self.time+=dt
        return limited
