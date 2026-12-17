"""Shared pure target/steering geometry for the follower and its preview.

This module does not advance route progress or steering actuators, choose a
speed, or change stop/fault policy. Callers must reject an untrackable target.
"""
from dataclasses import dataclass
import math

import numpy as np

STEERING_RATE_PER_SECOND=.7


@dataclass(frozen=True)
class PurePursuitSettings:
    wheelbase: float=2.7
    max_steer_rad: float=math.radians(36.25)
    sign: float=1.
    command_limit: float=1.
    curvature_lookahead: bool=False
    turn_preview_angle: float=.5
    minimum_lookahead: float=1.2
    acceleration_mps2: float=1.
    steering_rate_per_second: float=STEERING_RATE_PER_SECOND

    lookahead_base_m: float=2.
    lookahead_time_s: float=.8
    maximum_lookahead_m: float=30.
    minimum_lookahead_time_s: float=0.
    control_prediction_s: float=0.
    lane_change: bool=False

    def __post_init__(self):
        if not math.isfinite(self.control_prediction_s) or not 0<=self.control_prediction_s<=.25:
            raise ValueError('Invalid pursuit control prediction')
        if not math.isfinite(self.minimum_lookahead_time_s) or self.minimum_lookahead_time_s<0:
            raise ValueError('Invalid minimum lookahead time')
        if not math.isfinite(self.steering_rate_per_second) or self.steering_rate_per_second<=0:
            raise ValueError('Invalid steering rate')
        if (not all(math.isfinite(v) and v>0 for v in (self.lookahead_base_m,self.lookahead_time_s,self.maximum_lookahead_m))
                or self.lookahead_base_m>self.maximum_lookahead_m or self.minimum_lookahead>self.maximum_lookahead_m):
            raise ValueError('Invalid pursuit lookahead')


@dataclass(frozen=True)
class PursuitGeometry:
    target: np.ndarray
    tx: float
    desired_steer: float
    lookahead: float
    target_station: float

    @property
    def trackable(self):
        return self.tx>.1


def pursuit_geometry(xy,arc,curvature,progress,pose,settings,*,current_curvature=0.,course_bias=0.):
    """Evaluate the follower's exact target and normalized desired steering.

    ``arc`` and ``progress`` are metres; pose is x/y/yaw/speed in SI units.
    ``curvature`` is the follower's absolute path curvature array, required
    only when curvature_lookahead is enabled. Steering has no rate limiting;
    actuator memory and the tx<=0.1 fault remain the caller's responsibility.
    """
    xy=np.asarray(xy,float);arc=np.asarray(arc,float);pose=np.asarray(pose,float)
    v_abs=abs(float(pose[3]))
    hw_scale=min(1.,max(0.,(v_abs-15.)/9.))
    if math.isfinite(course_bias) and float(pose[3])>=-.05 and abs(course_bias)>1e-9:
        pose=pose.copy()
        cb=float(np.clip(course_bias,-math.radians(3.5),math.radians(3.5)))
        pose[2]=(float(pose[2])+cb+math.pi)%(2*math.pi)-math.pi
    pred_dist=0.
    if settings.control_prediction_s:
        if not math.isfinite(current_curvature):raise ValueError('Invalid current steering curvature')
        # Evaluate the target in the pose at which this command will take effect.
        # This never advances the caller's real progress or collision geometry.
        eff_pred_s=settings.control_prediction_s*(1.-.20*hw_scale)
        distance=min(max(0.,float(pose[3]))*eff_pred_s,
            max(0.,float(arc[-1])-float(progress)-.8))
        pred_dist=float(distance)
        turn=distance*current_curvature
        local=(np.array([distance,0.]) if abs(current_curvature)<1e-9 else
            np.array([math.sin(turn),1.-math.cos(turn)])/current_curvature)
        c,s=math.cos(pose[2]),math.sin(pose[2]);pose=pose.copy()
        pose[:2]+=np.array([c*local[0]-s*local[1],s*local[0]+c*local[1]])
        pose[2]+=turn
        # Keep the path station anchored to the observed projection.
    if settings.lane_change:
        hs_bonus=.012*max(0.,v_abs-10.)**2
        lookahead=min(settings.maximum_lookahead_m,max(2.4+.82*v_abs+hs_bonus,v_abs*.78))
    else:
        hs_bonus=.014*max(0.,v_abs-10.)**2
        lookahead=min(settings.maximum_lookahead_m,settings.lookahead_base_m+v_abs*settings.lookahead_time_s+hs_bonus)
    curve_val=0.
    if settings.curvature_lookahead:
        window=(arc>=progress)&(arc<=progress+lookahead+3.5)
        value=float(np.asarray(curvature)[window].max()) if window.any() else 0.
        cap_end=max(2.,float(arc[-1])-2.0) if float(arc[-1])>10. else float(arc[-1])
        near_win=(arc>=max(0.,min(float(progress),cap_end-2.)-1.))&(arc<=min(cap_end,float(progress)+max(4.,v_abs*.25)))
        curve_val=float(np.median(np.asarray(curvature)[near_win])) if near_win.any() else 0.
        v_on=11. if settings.lane_change else 17.5
        if v_abs>v_on and value<.020:
            hs_curve_blend=min(1.,(v_abs-v_on)/5.)*min(1.,(.020-value)/.008)
            min_curve_la=settings.minimum_lookahead+hs_curve_blend*max(0.,min(lookahead,v_abs*.70)-settings.minimum_lookahead)
        elif value>=.030:
            min_curve_la=max(settings.minimum_lookahead,min(4.2,v_abs*.38))
        else:
            min_curve_la=settings.minimum_lookahead
        lookahead=max(min_curve_la,min(lookahead,settings.turn_preview_angle/max(value,1e-6)))
    if settings.lane_change:
        if v_abs>11. and curve_val<.025:
            lane_floor=min(settings.maximum_lookahead_m,v_abs*.78)*(1.-min(1.,max(0.,(curve_val-.012)/.013)))
            lookahead=max(lookahead,lane_floor)
    elif curve_val<.025:
        time_floor=min(settings.maximum_lookahead_m,v_abs*settings.minimum_lookahead_time_s)*(1.-min(1.,max(0.,(curve_val-.012)/.013)))
        lookahead=max(lookahead,time_floor)
    target_s=min(arc[-1],progress+lookahead)
    target=np.array([np.interp(target_s,arc,xy[:,i]) for i in (0,1)])
    delta=target-pose[:2];c=math.cos(pose[2]);s=math.sin(pose[2])
    tx=c*delta[0]+s*delta[1];ty=-s*delta[0]+c*delta[1]
    desired=0.
    if not tx<=.1:
        chord2=tx*tx+ty*ty
        if target_s>=arc[-1]-1e-3 and v_abs>5.:
            chord2=max(chord2,min(lookahead,max(4.0,v_abs*.45))**2)
        alpha=math.atan2(2*settings.wheelbase*ty,chord2)
        v_hs=11. if settings.lane_change else 17.5
        if v_abs>v_hs and arc[-1]>1.:
            hs_blend=min(1.,(v_abs-v_hs)/6.5)
            corner_release=min(1.,max(0.,(curve_val-.015)/.012))
            eff_hs=hs_blend*(1.-corner_release)
            eff_hw=hw_scale*(1.-corner_release)
            ref_s=min(float(arc[-1]),float(progress)+pred_dist)
            back_t=1.5+(1.5 if settings.lane_change else 2.0)*eff_hw
            fwd_t=2.5+(2.0 if settings.lane_change else 2.5)*eff_hw
            s1=min(float(arc[-1]),ref_s+fwd_t)
            s0=max(0.,min(ref_s-back_t,s1-(back_t+fwd_t)))
            p_ref=np.array([np.interp(ref_s,arc,xy[:,i]) for i in (0,1)])
            dp=np.array([np.interp(s1,arc,xy[:,i])-np.interp(s0,arc,xy[:,i]) for i in (0,1)])
            if np.linalg.norm(dp)>1e-5:
                psi_ref=math.atan2(dp[1],dp[0])
                # Compact actuator-lead feedforward tracks highway bends and S-chicanes without early corner-cutting
                fa_span=2.5+(1.0 if settings.lane_change else 1.0)*eff_hw
                fb_span=2.0+(1.0 if settings.lane_change else 1.5)*eff_hw
                fc_span=6.5+(2.5 if settings.lane_change else 4.0)*eff_hw
                sc=min(float(arc[-1]),ref_s+fc_span)
                sb=(min(sc-2.0,ref_s+fb_span) if sc>=float(arc[-1])-1e-3 and float(arc[-1])>6.0
                    else min(float(arc[-1]),ref_s+fb_span))
                sa=max(0.,min(sb-2.0,ref_s-fa_span))
                if sc-sb>1.5 and sb-sa>1.0:
                    d1=np.array([np.interp(sb,arc,xy[:,i])-np.interp(sa,arc,xy[:,i]) for i in (0,1)])
                    d2=np.array([np.interp(sc,arc,xy[:,i])-np.interp(sb,arc,xy[:,i]) for i in (0,1)])
                    if np.linalg.norm(d1)>1e-4 and np.linalg.norm(d2)>1e-4:
                        h1=math.atan2(d1[1],d1[0]);h2=math.atan2(d2[1],d2[0])
                        dh=(h2-h1+math.pi)%(2*math.pi)-math.pi
                        k_ref=dh/max(2.0,.5*(sc-sa))
                        alpha_ff=math.atan(settings.wheelbase*k_ref)
                        ff_w=eff_hs*(.40 if settings.lane_change else .55)
                        alpha=(1.-ff_w)*alpha+ff_w*alpha_ff
                ey=-math.sin(psi_ref)*(pose[0]-p_ref[0])+math.cos(psi_ref)*(pose[1]-p_ref[1])
                e_psi=(psi_ref-pose[2]+math.pi)%(2*math.pi)-math.pi
                k_ey=(1.05-.15*eff_hw) if settings.lane_change else (1.0-.15*eff_hw)
                k_psi=(.45-.05*eff_hw) if settings.lane_change else (.42-.08*eff_hw)
                alpha+=eff_hs*(math.atan2(-k_ey*ey,v_abs+4.0)+k_psi*e_psi)
            max_alpha=max(.12,min(settings.max_steer_rad,math.atan(settings.wheelbase*9.5/max(v_abs*v_abs,1.))+.09))
            env_limit=settings.max_steer_rad*(1.-eff_hs)+max_alpha*eff_hs
            alpha=float(np.clip(alpha,-env_limit,env_limit))
        desired=float(np.clip(settings.sign*alpha/settings.max_steer_rad,-settings.command_limit,settings.command_limit))
    return PursuitGeometry(target,float(tx),desired,float(lookahead),float(target_s))
