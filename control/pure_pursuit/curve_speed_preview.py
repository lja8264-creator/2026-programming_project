"""Upcoming selected-path bend speed in map-frame SI, without ROS.

A positive bend target is propagated backwards with a nominal deceleration,
front-body and response-delay reserve. Straight cruise and lane changes below
threshold retain cruise; this module neither stops the car nor resets safety.
"""
import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CurveSpeedSettings:
    curvature_threshold: float=.012
    corner_speed_mps: float=20./3.6
    lateral_acceleration_mps2: float=1.
    deceleration_mps2: float=.8
    response_s: float=1.
    front_m: float=3.5
    minimum_heading_change_rad: float=.35
    sustained_turn_rad: float=.30
    turn_context_m: float=12.
    angle_speed_profile: bool=False
    angle_curvature_weighting: bool=False
    angle_severity_exponent: float=1.5
    gentle_curvature: float=.008
    sharp_curvature: float=.04
    tight_curvature_threshold: float=.08
    tight_curve_lateral_acceleration_mps2: float=4.5

    def validate(self):
        if type(self.angle_speed_profile) is not bool:raise ValueError('Invalid angle speed policy')
        if (type(self.angle_curvature_weighting) is not bool
                or not math.isfinite(self.gentle_curvature) or not math.isfinite(self.sharp_curvature)
                or not 0<self.gentle_curvature<self.sharp_curvature):
            raise ValueError('Invalid corner curvature weighting')
        if not all(math.isfinite(v) and v>0 for v in (self.tight_curvature_threshold,self.tight_curve_lateral_acceleration_mps2,self.angle_severity_exponent)):
            raise ValueError('Invalid tight corner speed policy')
        if not all(math.isfinite(v) and v>0 for v in (self.curvature_threshold,self.corner_speed_mps,
            self.lateral_acceleration_mps2,self.deceleration_mps2,self.response_s,self.front_m,
            self.minimum_heading_change_rad,self.sustained_turn_rad,self.turn_context_m)):
            raise ValueError('Invalid curve speed preview policy')


def curve_speed_preview(xy,pose,cruise_mps,settings=None):
    settings=settings or CurveSpeedSettings();settings.validate()
    xy=np.asarray(xy,float);pose=np.asarray(pose,float)
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all()
            or pose.shape!=(4,) or not np.isfinite(pose).all()
            or not math.isfinite(cruise_mps) or cruise_mps<=0):
        raise ValueError('Invalid curve speed preview inputs')
    delta=np.diff(xy,axis=0);length=np.linalg.norm(delta,axis=1)
    if np.any(length<=1e-6):raise ValueError('Invalid curve speed preview geometry')
    arc=np.r_[0.,np.cumsum(length)]
    fraction=np.clip(np.sum((pose[:2]-xy[:-1])*delta,axis=1)/length**2,0.,1.)
    index=int(np.argmin(np.linalg.norm(xy[:-1]+fraction[:,None]*delta-pose[:2],axis=1)))
    progress=arc[index]+fraction[index]*length[index]
    before=np.maximum(0.,arc-1.5);after=np.minimum(arc[-1],arc+1.5)
    tangent=np.column_stack([np.interp(after,arc,xy[:,j])-np.interp(before,arc,xy[:,j]) for j in (0,1)])
    heading=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    curvature=np.abs(np.gradient(heading,arc))
    ahead=arc>=progress
    net_turn=np.abs(np.interp(np.minimum(arc[-1],arc+settings.turn_context_m),arc,heading)
        -np.interp(np.maximum(0.,arc-settings.turn_context_m),arc,heading))
    bends=ahead & (curvature>=settings.curvature_threshold) & (net_turn>=settings.sustained_turn_rad)
    span=float(np.ptp(heading[ahead])) if ahead.any() else 0.
    # A lane change's small out-and-back heading swing is not a road corner.
    if span<settings.minimum_heading_change_rad:bends[:]=False
    audit=dict(model='SELECTED_PATH_BEND_PREVIEW',limit_mps=float(cruise_mps),
        bend_detected=bool(bends.any()),front_reserve_m=settings.front_m,
        heading_span_rad=span,
        sustained_turn_threshold_rad=settings.sustained_turn_rad,
        response_reserve_m=abs(pose[3])*settings.response_s,
        planning_deceleration_mps2=settings.deceleration_mps2)
    if not bends.any():return audit
    distances=np.maximum(0.,arc[bends]-progress)
    if settings.angle_speed_profile:
        # Measure each complete connected road turn, including its already
        # traversed part. Cropping to the remaining angle would accelerate
        # halfway through a right-angle corner. Separate turns never sum.
        active=curvature>=settings.curvature_threshold
        edges=np.diff(np.r_[False,active,False].astype(int))
        angles=np.zeros(len(xy))
        peaks=np.zeros(len(xy))
        for begin,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            angle=abs(float(heading[min(end,len(xy)-1)]-heading[max(0,begin-1)]))
            angles[begin:end]=angle
            peaks[begin:end]=float(curvature[begin:end].max())
        severity=np.clip(angles[bends]/(math.pi/2),0.,1.)**settings.angle_severity_exponent
        if settings.angle_curvature_weighting:
            # A broad road bend can turn through 90 degrees without being a
            # tight corner. Use both turn angle and radius, not angle alone.
            severity*=np.clip((curvature[bends]-settings.gentle_curvature)/
                (settings.sharp_curvature-settings.gentle_curvature),0.,1.)
            audit['curvature_weighted']=True
        bend_limits=cruise_mps-(cruise_mps-min(cruise_mps,settings.corner_speed_mps))*severity
        if settings.angle_curvature_weighting:
            tight=curvature[bends]>=settings.tight_curvature_threshold
            physical=np.sqrt(settings.tight_curve_lateral_acceleration_mps2/np.maximum(curvature[bends],1e-6))
            bend_limits=np.where(tight,np.minimum(bend_limits,physical),bend_limits)
            audit['tight_corner_limit_applied']=bool(tight.any())
        audit['speed_policy']='ROAD_TURN_ANGLE'
        audit['maximum_turn_angle_deg']=float(np.degrees(angles[bends].max()))
    else:
        bend_limits=np.minimum(cruise_mps,np.minimum(settings.corner_speed_mps,
            np.sqrt(settings.lateral_acceleration_mps2/curvature[bends])))
    available=np.maximum(0.,distances-settings.front_m-abs(pose[3])*settings.response_s)
    entry=np.sqrt(bend_limits**2+2*settings.deceleration_mps2*available)
    chosen=int(np.argmin(entry))
    audit.update(limit_mps=float(min(cruise_mps,entry[chosen])),
        first_bend_distance_m=float(distances[0]),limiting_bend_distance_m=float(distances[chosen]),
        bend_target_mps=float(bend_limits[chosen]),limiting_curvature=float(curvature[bends][chosen]))
    return audit


def selected_tight_curve_preview(xy,yaw,pose,cruise_mps,settings):
    """Distance-aware cap for the exact executed curve's very tight parts.

    A fitted GLOBAL connector can turn harder than the immutable reference.
    Mild curvature stays under the angle policy; never apply a remote peak
    to an entire preview window.
    """
    settings.validate();xy=np.asarray(xy,float);yaw=np.unwrap(np.asarray(yaw,float));pose=np.asarray(pose,float)
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or yaw.shape!=(len(xy),) or pose.shape!=(4,)
            or not np.isfinite(xy).all() or not np.isfinite(yaw).all() or not np.isfinite(pose).all()
            or not math.isfinite(cruise_mps) or cruise_mps<=0):raise ValueError('Invalid selected curve geometry')
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(ds<=1e-6):raise ValueError('Invalid selected curve geometry')
    arc=np.r_[0.,np.cumsum(ds)];v=np.diff(xy,axis=0)
    fraction=np.clip(np.sum((pose[:2]-xy[:-1])*v,axis=1)/ds**2,0.,1.)
    nearest=int(np.argmin(np.linalg.norm(xy[:-1]+fraction[:,None]*v-pose[:2],axis=1)))
    progress=float(arc[nearest]+fraction[nearest]*ds[nearest])
    curvature=np.abs(np.diff(yaw)/ds)
    ctx=max(4.,min(settings.turn_context_m,8.))
    net_turn=np.abs(np.interp(np.minimum(arc[-1],arc[:-1]+ctx),arc,yaw)
        -np.interp(np.maximum(0.,arc[:-1]-ctx),arc,yaw))
    min_turn=min(.14,settings.sustained_turn_rad)
    tight=(arc[1:]>=progress)&(curvature>=settings.tight_curvature_threshold)&(net_turn>=min_turn)
    audit=dict(model='EXECUTED_TIGHT_CURVE',limit_mps=float(cruise_mps),bend_detected=bool(tight.any()))
    if not tight.any():return audit
    distance=np.maximum(0.,arc[:-1][tight]-progress)
    target=np.minimum(cruise_mps,np.sqrt(settings.tight_curve_lateral_acceleration_mps2/curvature[tight]))
    available=np.maximum(0.,distance-settings.front_m-abs(pose[3])*settings.response_s)
    entry=np.sqrt(target**2+2*settings.deceleration_mps2*available);i=int(np.argmin(entry))
    audit.update(limit_mps=float(min(cruise_mps,entry[i])),bend_target_mps=float(target[i]),
        limiting_curvature=float(curvature[tight][i]),limiting_bend_distance_m=float(distance[i]))
    return audit
