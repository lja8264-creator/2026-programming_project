"""Pure acceleration controllers for the opt-in MORAI acceleration mode.

This does not encode packets, authorize driving, or replace emergency braking.
"""
import math
from numbers import Real


def acceleration_command(target_mps,actual_mps,gain=1.,max_accel=1.,max_decel=1.):
    """Return bounded P-only acceleration in m/s², with no integral memory."""
    values=(target_mps,actual_mps,gain,max_accel,max_decel)
    if any(not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) for v in values):
        raise ValueError('Longitudinal inputs must be finite real numbers')
    target,actual,k,accel,decel=map(float,values)
    if target<0 or actual<0 or k<=0 or accel<=0 or decel<=0:
        raise ValueError('Expected nonnegative speeds and positive gain/acceleration limits')
    return max(-decel,min(accel,k*(target-actual)))


class SpeedPID:
    """Bounded acceleration PID; derivative on measured speed, source-time clock.

    Inputs m/s and ROS seconds; output m/s². Stop/authority resets belong to
    the actuator adapter. Duplicate observations never accumulate I or D.
    """
    def __init__(self,kp=1.2,ki=.25,kd=.08,integral_limit=.35,derivative_tau=.15,max_accel=1.,max_decel=2.,deceleration_feedforward=False,acceleration_feedforward=False):
        values=(kp,ki,kd,integral_limit,derivative_tau,max_accel,max_decel)
        if (any(not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) for v in values)
                or kp<=0 or min(ki,kd)<0 or min(integral_limit,derivative_tau,max_accel,max_decel)<=0):
            raise ValueError('Invalid speed PID settings')
        if not isinstance(deceleration_feedforward,bool):raise ValueError('Invalid PID feedforward flag')
        if not isinstance(acceleration_feedforward,bool):raise ValueError('Invalid PID acceleration feedforward flag')
        self.deceleration_feedforward=deceleration_feedforward
        self.acceleration_feedforward=acceleration_feedforward
        self.kp,self.ki,self.kd=kp,ki,kd
        self.integral_limit=integral_limit;self.derivative_tau=derivative_tau
        self.max_accel,self.max_decel=max_accel,max_decel;self.reset()

    def reset(self):
        self.integral=0.;self.derivative=0.;self.target_deceleration=0.;self.target_acceleration=0.;self.last_stamp=None;self.last_speed=None;self.last_target=None
        self.diagnostics=dict(state='RESET',p=0.,i=0.,d=0.,acceleration_mps2=0.)

    def update(self,target,actual,stamp):
        if any(not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) for v in (target,actual,stamp)) or min(target,actual)<0 or stamp<=0:
            self.reset();raise ValueError('Invalid PID observation')
        dt=0. if self.last_stamp is None else stamp-self.last_stamp
        if dt<0 or dt>.3:
            self.reset();dt=0.
        decelerating_target=bool(self.last_target is not None and target<self.last_target-.02)
        if self.last_target is not None and target<self.last_target-2.0:
            self.integral=0.
        elif decelerating_target and actual>target+.08 and self.integral>0.:
            self.integral=0.
        elif self.last_target is not None and target<self.last_target-.5 and self.integral>0.:
            self.integral*=max(0.,min(1.,target/max(self.last_target,.1)))
        error=target-actual
        if dt>0:
            measured=(actual-self.last_speed)/dt
            alpha=dt/(self.derivative_tau+dt)
            self.derivative+=alpha*(measured-self.derivative)
        if dt>0 and self.deceleration_feedforward:
            target_rate=(target-self.last_target)/dt
            desired=max(-self.max_decel,min(0.,target_rate))
            self.target_deceleration+=dt/(self.derivative_tau+dt)*(desired-self.target_deceleration)
        if not self.acceleration_feedforward or (self.last_target is not None and target<self.last_target):
            self.target_acceleration=0.
        elif dt>0:
            desired=max(0.,min(self.max_accel,(target-self.last_target)/dt))
            self.target_acceleration+=dt/(self.derivative_tau+dt)*(desired-self.target_acceleration)
        # Braking feedforward applies while above target. The optional rising
        # target feedforward stays within the same nominal acceleration bound
        # and is removed immediately on a lower target or profile change.
        ff=self.target_deceleration if self.deceleration_feedforward and actual>=target else 0.
        acceleration_ff=self.target_acceleration if self.acceleration_feedforward and actual<target else 0.
        ff+=acceleration_ff
        p=self.kp*error;d=-self.kd*self.derivative
        candidate=max(-self.integral_limit,min(self.integral_limit,self.integral+self.ki*error*dt))
        raw=p+candidate+d+ff
        if (-self.max_decel<=raw<=self.max_accel or raw>self.max_accel and error<0 or raw<-self.max_decel and error>0):
            self.integral=candidate
        raw=p+self.integral+d+ff
        acceleration=max(-self.max_decel,min(self.max_accel,raw))
        overspeed_tol=.05 if decelerating_target else .30
        if actual>target+overspeed_tol:acceleration=min(0.,acceleration)
        if self.last_stamp is None or dt>0:self.last_speed=actual;self.last_stamp=stamp
        if self.last_stamp is None or dt>0 or self.last_target is None:self.last_target=target
        self.diagnostics=dict(state='TRACK',p=p,i=self.integral,d=d,feedforward=ff,acceleration_feedforward=acceleration_ff,acceleration_mps2=acceleration,
            target_mps=target,measured_mps=actual,source_stamp_s=stamp,dt_s=dt,saturated=raw>self.max_accel or raw<-self.max_decel)
        return acceleration
