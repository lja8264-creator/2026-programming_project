"""Rolling gap search on the ramp. Forecasts are speed advice, never permission.

The ordinary fresh gap check remains the only source of merge approval. A
forecast can suggest waiting for a passing car, but cannot certify unseen space
or bypass the current ramp's obstacle/road checks or the lane-end stop bound.
"""
import math
import numpy as np


def ramp_wait_end(route,section,p):
    """Last ramp station before the padded body enters the target lane."""
    last=section.start_s
    for station in np.arange(section.start_s,section.end_s+.01,1.):
        point=route.at(station);yaw=route.heading(station);c,s=math.cos(yaw),math.sin(yaw)
        corners=np.array([[x,y]for x in (-p.rear_m-p.lane_margin_m,p.front_m+p.lane_margin_m)
            for y in (-p.ego_half_width_m-p.lane_margin_m,p.ego_half_width_m+p.lane_margin_m)])
        world=corners@np.array([[c,s],[-s,c]])+point[:2]
        lateral=[section.target.project(v).lateral for v in world]
        if max(lateral)>=-section.width/2 and min(lateral)<=section.width/2:break
        last=float(station)
    return min(last,section.end_s-20.-p.end_buffer_m)


def lane_end_speed_limit(end,p):
    if end<=p.end_buffer_m+.25:return 0.
    response=p.deceleration_mps2*p.response_s
    return max(0.,math.sqrt(response**2+2*p.deceleration_mps2*max(0.,end-p.end_buffer_m))-response)


def speed_compatibility(front,rear,speed,p):
    # A faster front car pulling away does not require us to speed up. A slow
    # rear car falling away does not impose a ceiling on our forward speed.
    # A rear car already satisfying every TTC/future-gap margin does not
    # require an extra acceleration before entry (e.g. 50 vs 60 km/h far back).
    lower=(max(0.,min(p.cruise_mps,rear['speed_mps'])-p.speed_match_mps)
           if rear and not rear.get('safe',True) else 0.)
    upper=min(p.cruise_mps,front['speed_mps'])+p.speed_match_mps if front else p.cruise_mps+p.speed_match_mps
    cap=min(p.cruise_mps,max(0.,front['speed_mps']))if front else p.cruise_mps
    return bool(lower<=speed<=upper),cap,[lower,upper]


def ramp_motion(speed,target,t,p):
    rate=p.gap_wait_acceleration_mps2 if target>=speed else -p.gap_wait_deceleration_mps2
    duration=min(t,abs(target-speed)/abs(rate))
    reached=max(0.,speed+rate*duration)
    return speed*duration+.5*rate*duration**2+reached*(t-duration),reached


def future_gap(traffic,speed,advance,t,p):
    """Same longitudinal margins applied to the currently observed actors.

    This does not assert future sensor coverage and must never set merge_allowed.
    New actors or changed motion simply replace the forecast on the next scan.
    """
    front=[];rear=[];horizon=p.change_time_s+p.response_s
    for actor in traffic:
        if not actor['verified']:return False
        v=actor['speed_mps'];sigma=actor['sigma_mps']
        lo=actor['lo_m']+(v-sigma)*t-advance
        hi=actor['hi_m']+(v+sigma)*t-advance
        if hi>=-p.rear_m and lo<=p.front_m:return False
        if lo>p.front_m:
            gap=lo-p.front_m;closing=max(0.,speed-v+sigma)
            if gap-closing*horizon<p.minimum_gap_m+p.front_headway_s*speed:return False
            if closing>1e-6 and gap/closing<p.front_ttc_s:return False
            front.append(dict(gap_m=gap,speed_mps=v))
        else:
            gap=-p.rear_m-hi;closing=max(0.,v+sigma-speed)
            if gap-closing*horizon<p.minimum_gap_m+p.rear_headway_s*max(0.,v+sigma):return False
            if closing>1e-6 and gap/closing<p.rear_ttc_s:return False
            rear.append(dict(gap_m=gap,speed_mps=v))
    f=min(front,key=lambda o:o['gap_m'])if front else None
    r=min(rear,key=lambda o:o['gap_m'])if rear else None
    compatible,cap,_=speed_compatibility(f,r,speed,p)
    return compatible and cap>.1


class RollingWait:
    def __init__(self):self.reset()

    def reset(self):
        self.cap=None;self.last_time=None;self.target=None;self.hold_until=0.;self.peak_speed=0.;self.yield_for=None
        self.recovering=False

    def _slot(self,target,speed,end,gap,p,wait_distance=None):
        traffic=gap.get('traffic',[])
        if not traffic or not all(a['verified']for a in traffic):return None
        for i in range(1,int(p.gap_wait_preview_s*2)+1):
            t=i*.5;advance,reached=ramp_motion(speed,target,t,p)
            if wait_distance is not None and advance>max(0.,wait_distance-p.end_buffer_m):break
            room=max(20.,reached*(p.change_time_s+p.response_s))+p.end_buffer_m
            if advance+room>end:break
            if future_gap(traffic,reached,advance,t,p):return t
        return None

    def update(self,gap,speed,end,now,p,wait_distance=None):
        if self.last_time is not None and not 0<=now-self.last_time<=.5:self.reset()
        dt=0. if self.last_time is None else now-self.last_time
        self.peak_speed=max(self.peak_speed,speed)
        reduction=min(p.gap_wait_speed_reduction_mps,.2*self.peak_speed)
        floor=max(.1,self.peak_speed-reduction)
        candidates=[min(speed,p.cruise_mps),p.cruise_mps]
        candidates += [min(p.cruise_mps,max(floor,speed-reduction*f))for f in (1/3,2/3,1.)]
        target=p.cruise_mps;eta=None;held=False
        actor=next((a for a in gap.get('traffic',[])if a['id']==self.yield_for),None)
        continue_yield=bool(actor and actor['verified']and not gap.get('safe')
                            and self.target is not None and actor['speed_mps']>self.target+.5)
        if self.target is not None and (now<self.hold_until or continue_yield):
            eta=self._slot(self.target,speed,end,gap,p,wait_distance)
            if eta is not None or continue_yield:target=self.target;held=True
            if held:
                accelerated=self._slot(p.cruise_mps,speed,end,gap,p,wait_distance)
                if (p.cruise_mps>target+.1 and accelerated is not None
                        and (eta is None or accelerated+.25<eta)):
                    target=p.cruise_mps;eta=accelerated;held=False
        if not held:
            choices=[]
            for candidate in candidates:
                candidate_eta=self._slot(candidate,speed,end,gap,p,wait_distance)
                if candidate_eta is not None:choices.append((candidate_eta,candidate))
            if choices:
                # Previously the first valid keep-speed forecast won even if
                # bounded acceleration opened a safe slot several seconds
                # sooner. Compare the arrival times of every feasible profile.
                eta,target=min(choices,key=lambda choice:choice[0])
            # Let a verified nearby rear/alongside passer go by even when the
            # finite forecast cannot yet identify a complete slot. The floor
            # stays anchored to this wait episode, preventing staircase stops.
            passing=any(a['verified']and a['hi_m']<p.front_m+5.
                and a['speed_mps']>speed+.5 for a in gap.get('traffic',[]))
            if eta is None and passing and speed>.5:target=min(p.cruise_mps,floor)
            if target<speed-.1:
                passers=[a for a in gap.get('traffic',[])if a['verified']
                    and a['hi_m']<p.front_m+5. and a['speed_mps']>target+.5]
                self.yield_for=min(passers,key=lambda a:abs(a['hi_m']))['id']if passers else None
            else:self.yield_for=None
            if self.target is None or abs(target-self.target)>.1:self.hold_until=now+p.gap_wait_plan_hold_s
            self.target=target
        # A transient input hold can leave the car nearly stopped on an empty
        # ramp. Keeping that measured speed forever never matches moving
        # mainline traffic. Recover speed ONLY on the ramp; this advice grants
        # no merge permission and downstream path/obstacle checks still apply.
        recovery=min(.5*p.cruise_mps,lane_end_speed_limit(end if wait_distance is None else wait_distance,p))
        if speed<min(3.,.5*recovery):self.recovering=True
        if speed>=.9*recovery or recovery<=.1:self.recovering=False
        recovering=bool(self.recovering and target<recovery)
        if recovering:
            target=recovery;self.target=target;self.yield_for=None;held=False
            eta=self._slot(target,speed,end,gap,p,wait_distance)
        if self.cap is None:self.cap=max(speed,target)
        else:
            rate=p.gap_wait_acceleration_mps2 if target>=self.cap else p.gap_wait_deceleration_mps2
            self.cap+=max(-rate*dt,min(rate*dt,target-self.cap))
        self.cap=min(p.cruise_mps,max(0.,self.cap));self.last_time=now
        action=('RECOVER_RAMP_SPEED'if recovering else 'YIELD_WHILE_ROLLING'if target<speed-.1
                else 'ACCELERATE_ON_RAMP'if target>speed+.1 else 'KEEP_RAMP_SPEED')
        advance,reached=ramp_motion(speed,target,eta,p)if eta is not None else (None,None)
        return dict(active=True,action=action,target_speed_mps=target,speed_cap_mps=self.cap,
            predicted_gap_after_s=eta,forecast_only=True,held=held,
            forecast_ego_speed_mps=reached,forecast_ego_advance_m=advance,
            planned_acceleration_mps2=(p.gap_wait_acceleration_mps2 if target>speed+.1 else
                -p.gap_wait_deceleration_mps2 if target<speed-.1 else 0.),
            yield_for_id=self.yield_for,
            reason='PREDICTED_GAP'if eta is not None else 'WAIT_FRESH_GAP_ON_RAMP')
