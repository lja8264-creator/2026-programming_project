"""Camera-1 BEV center curve -> base_link Pure Pursuit, without ROS or maps."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Settings:
    speed_kmh: float = 60.
    wheelbase_m: float = 2.7
    lookahead_min_m: float = 5.
    lookahead_max_m: float = 16.
    lookahead_time_s: float = .5
    lateral_accel_mps2: float = 1.8
    max_steer_deg: float = 25.
    steer_rate_deg_s: float = 45.
    high_speed_steer_rate_deg_s: float = 25.
    steer_filter_tau_s: float = .12
    steer_deadband_deg: float = .1
    target_rise_mps2: float = 2.5
    # Native-HD results may arrive after 0.3s. Drive use additionally requires
    # complete measured ego-motion coverage and a remaining observed segment.
    lane_timeout_s: float = .5
    camera_id: int = 1

    def validate(self):
        if not all(math.isfinite(v) for v in self.__dict__.values()):
            raise ValueError('Nonfinite test setting')
        if not (self.camera_id in (1,5)and 0 < self.speed_kmh <= 60 and 1 < self.wheelbase_m < 4
                and 2 <= self.lookahead_min_m < self.lookahead_max_m <= 20
                and 0 < self.lookahead_time_s <= 2 and 0 < self.lateral_accel_mps2 <= 3
                and 0 < self.max_steer_deg <= 36.25 and 0 < self.steer_rate_deg_s <= 90
                and 0 < self.high_speed_steer_rate_deg_s <= self.steer_rate_deg_s
                and 0 < self.steer_filter_tau_s <= .3 and 0 <= self.steer_deadband_deg <= .3
                and 0 < self.target_rise_mps2 <= 3 and 0 < self.lane_timeout_s <= .5):
            raise ValueError('Invalid test setting')


def fresh(stamp, now, limit, name):
    if not math.isfinite(stamp) or stamp <= 0 or not 0 <= now-stamp <= limit:
        raise ValueError(name+'_STALE')


def camera_pose(sensor_file,camera_id=1):
    sensors=json.loads(Path(sensor_file).read_text())['cameraList']
    rows=[s for s in sensors if s['m_SensorUniqueID']==camera_id]
    if len(rows)!=1:
        raise ValueError(f'CAMERA_{camera_id}_CALIBRATION_REQUIRED')
    sensor=rows[0]
    pose=np.array([float(sensor['pos']['x']),float(sensor['pos']['y']),
                   math.radians(float(sensor['rot']['yaw']))])
    if not np.isfinite(pose).all():
        raise ValueError('INVALID_CAMERA_POSE')
    return pose


def curve(fit, height):
    if not isinstance(fit,dict):raise ValueError('LANE_PAIR_MISSING')
    coef=np.asarray(fit['coefficients'],float)
    lo,hi=float(fit['y_min']),float(fit['y_max'])
    if (coef.shape!=(3,) or not np.isfinite(np.r_[coef,lo,hi]).all()
            or not 0<=lo<hi<height):raise ValueError('INVALID_LANE_CURVE')
    return coef,lo,hi


def center_path(data, pose, now, cfg):
    """Convert observed support only; BEV image bottom is closer, not farther."""
    if not isinstance(data,dict) or data.get('status')!='detected':
        raise ValueError('LANE_PAIR_NOT_DETECTED')
    stamp=data['stamp']['sec']+data['stamp']['nanosec']/1e9
    fresh(stamp,now,cfg.lane_timeout_s,'CAMERA')
    bev=data['bev'];height=data['image_height'];width=data['image_width']
    reference=bev.get('ground_reference')
    if cfg.camera_id==5 and reference=='vehicle_attitude_level_plane':
        plane=np.asarray(bev.get('ground_plane'),float)
        attitude=float(bev.get('attitude_stamp_s',0))
        if (plane.shape!=(3,)or not np.isfinite(plane).all()or np.linalg.norm(plane[:2])>.31
                or not math.isfinite(attitude)or abs(attitude-stamp)>.101):
            raise ValueError('INVALID_CAMERA_GROUND_ATTITUDE')
    elif reference!='saved_sensor_origin_horizontal_plane':raise ValueError('INVALID_CAMERA_GROUND_REFERENCE')
    if (data.get('frame_id')!=f'Camera-{cfg.camera_id}' or data.get('coordinate_system')!='bev_pixels'
            or bev.get('camera_id')!=cfg.camera_id or bev.get('origin')!='camera_ground_projection'
            ):
        raise ValueError(f'CAMERA_{cfg.camera_id}_BEV_REQUIRED')
    near,far,span=[float(bev[k])for k in ('near_m','far_m','width_m')]
    if (not np.isfinite([near,far,span,width,height]).all()
            or not (0<near<far<=30 and 0<span<=12 and 2<=width<=4096 and 2<=height<=4096)):
        raise ValueError('INVALID_BEV_BOUNDS')
    fits=[curve(data[k],height)for k in ('left','right','center')]
    lo=max(f[1]for f in fits);hi=min(f[2]for f in fits)
    if hi-lo<.15*(height-1):raise ValueError('LANE_SUPPORT_TOO_SHORT')
    rows=np.linspace(hi,lo,80)/(height-1)
    left,right,center=[np.polyval(f[0],rows)for f in fits]
    lane_width=(right-left)*span/(width-1)
    if not np.isfinite(np.r_[left,right,center]).all():raise ValueError('INVALID_LANE_PAIR')
    valid=((left>=0)&(right<=width-1)&(center>left)&(center<right)
        &(lane_width>=1.8)&(lane_width<=4.8)
        &(np.abs(center-(left+right)/2)*span/(width-1)<=.25))
    # A noisy distant fit must not revoke a good, continuous near segment.
    # Do not jump across a bad near section or extend past the first bad row.
    stop=len(rows)
    low_width=high_width=lane_width[0]
    for i,okay in enumerate(valid):
        low_width=min(low_width,lane_width[i]);high_width=max(high_width,lane_width[i])
        if not okay or high_width-low_width>1.:stop=i;break
    if stop<8:raise ValueError('INVALID_LANE_PAIR')
    trimmed=stop<len(rows)
    rows,center,lane_width=rows[:stop],center[:stop],lane_width[:stop]
    forward=far-rows*(far-near)
    lateral=(.5-center/(width-1))*span
    c,s=math.cos(pose[2]),math.sin(pose[2])
    xy=np.column_stack((pose[0]+forward*c-lateral*s,pose[1]+forward*s+lateral*c))
    if (not np.isfinite(xy).all() or np.any(np.diff(xy[:,0])<=0)
            or xy[0,0]<.3 or xy[-1,0]-xy[0,0]<.5):
        raise ValueError('LANE_NOT_FORWARD')
    return dict(xy=xy,stamp=stamp,width_m=float(np.median(lane_width)),pair_support_trimmed=trimmed)


def same_lane_profile(previous,current):
    """Pose-dependent metadata may change; a retained real pair never gets retimed."""
    fields=('frame_id','coordinate_system','image_height','image_width')
    if any(previous.get(k)!=current.get(k)for k in fields):return False
    old,new=previous.get('bev',{}),current.get('bev',{})
    keys=set(old)|set(new)
    keys-= {'ground_plane','attitude_stamp_s'}
    if any(old.get(k)!=new.get(k)for k in keys):return False
    old,new=previous.get('roi',{}),current.get('roi',{})
    if old.get('mode')=='calibrated_bev'and new.get('mode')=='calibrated_bev':
        return old.get('config_file')==new.get('config_file')
    return old==new


def pursuit(path, speed_mps, cfg):
    xy=path['xy']
    desired=float(np.clip(cfg.lookahead_min_m+max(0.,speed_mps)*cfg.lookahead_time_s,
                          cfg.lookahead_min_m,cfg.lookahead_max_m))
    # Clamping to observed support is essential: don't extend a missing lane.
    x=float(np.clip(desired,xy[0,0],xy[-1,0]))
    y=float(np.interp(x,xy[:,0],xy[:,1]))
    curvature=2*y/(x*x+y*y)
    angle=math.atan(cfg.wheelbase_m*curvature)
    if abs(angle)>math.radians(cfg.max_steer_deg):raise ValueError('STEERING_LIMIT')
    # Follow curvature across the visible segment, as well as the target arc.
    dx=np.gradient(xy[:,0]);dy=np.gradient(xy[:,1])
    k=np.abs(dx*np.gradient(dy)-dy*np.gradient(dx))/np.maximum((dx*dx+dy*dy)**1.5,1e-9)
    # Derivatives of a bounded physical-coordinate fit are less sensitive to
    # tiny resampling corners than taking two finite differences. Keep the
    # observed support and fall back if a cubic cannot represent the shape.
    model=np.polynomial.Polynomial.fit(xy[:,0],xy[:,1],min(3,len(xy)-1))
    residual=float(np.max(np.abs(model(xy[:,0])-xy[:,1])))
    method='finite_difference'
    if residual<=.05:
        first=model.deriv(1)(xy[:,0]);second=model.deriv(2)(xy[:,0])
        k=np.abs(second)/np.maximum((1.+first*first)**1.5,1e-9)
        method='bounded_polynomial'
    limiting=max(abs(curvature),float(np.percentile(k,95)),1e-6)
    result=dict(angle=angle,target_xy=[x,y],curvature=curvature,
                lateral_m=float(xy[0,1]),lookahead_m=math.hypot(x,y),width_m=path['width_m'],
                observed_far_m=float(xy[-1,0]),pair_support_trimmed=path.get('pair_support_trimmed',False),
                limiting_curvature=limiting,curvature_method=method,curve_fit_residual_m=residual)
    return speed_limits(result,cfg,limiting)


def speed_limits(desired,cfg,limiting_curvature):
    curve=math.sqrt(cfg.lateral_accel_mps2/max(abs(limiting_curvature),1e-6))
    # Match L(v)=L_min+T*v to the CURRENT observed forward extent. The old
    # rule treated a distance in metres as the same numeric speed in m/s,
    # causing a brake pulse every time that extent aged by one control tick.
    visibility=max(0.,(desired['observed_far_m']-cfg.lookahead_min_m)/cfg.lookahead_time_s)
    limits=dict(CRUISE=cfg.speed_kmh/3.6,CURVATURE=curve,OBSERVATION_HORIZON=visibility)
    reason=min(limits,key=limits.get)
    return dict(desired,target_mps=float(limits[reason]),speed_limit_reason=reason,
        speed_caps_mps=limits,filtered_limiting_curvature=float(limiting_curvature))


def assess(data, pose, now, speed_mps, cfg):
    cfg.validate()
    if not math.isfinite(speed_mps) or speed_mps<-.1:raise ValueError('INVALID_SPEED')
    path=center_path(data,pose,now,cfg)
    return path,pursuit(path,max(0.,speed_mps),cfg)


class Slew:
    def __init__(self):self.angle=0.;self.target=0.

    def reset(self):self.angle=0.;self.target=0.

    def update(self, desired, dt, cfg,speed_mps=0.):
        dt=float(np.clip(dt,0.,.1))
        delta=steering_rate(cfg,speed_mps)*dt
        change=desired['angle']-self.angle
        if abs(change)<=math.radians(cfg.steer_deadband_deg):change=0.
        else:change*=dt/(cfg.steer_filter_tau_s+dt)
        self.angle+=float(np.clip(change,-delta,delta))
        self.target=min(desired['target_mps'],self.target+cfg.target_rise_mps2*dt)
        return self.target,self.angle


def steering_rate(cfg,speed_mps):
    blend=float(np.clip((max(0.,speed_mps)*3.6-20.)/40.,0.,1.))
    return math.radians(cfg.steer_rate_deg_s+blend*(cfg.high_speed_steer_rate_deg_s-cfg.steer_rate_deg_s))
