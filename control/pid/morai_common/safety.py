"""Independent measured-motion braking envelope; never trusts a chosen blue line."""
from dataclasses import dataclass
import math
import numpy as np
from .collision import collision_mask


@dataclass
class VehicleEnvelope:
    front: float=3.5
    rear: float=1.2
    half_width: float=1.05
    margin: float=.25
    step: float=.1
    wheelbase: float=2.7
    max_steer_deg: float=36.25
    steering_command_limit: float=1.
    continuous_polygon_sweep: bool=False
    highway_motion: bool=False

    @property
    def route_curvature_limit(self):
        if (not all(math.isfinite(v) for v in (self.wheelbase,self.max_steer_deg,self.steering_command_limit))
                or self.wheelbase<=0 or not 0<self.max_steer_deg<90 or not 0<self.steering_command_limit<=1):
            raise ValueError('Invalid vehicle steering geometry')
        return math.tan(math.radians(self.max_steer_deg)*self.steering_command_limit)/self.wheelbase


def arrival_times(station,speed,target,acceleration=2.):
    station=np.asarray(station,float);speed=max(0.,float(speed));target=max(.3,float(target))
    if speed>=target:return station/max(speed,.3)
    distance=(target*target-speed*speed)/(2*acceleration)
    return np.where(station<=distance,(np.sqrt(speed*speed+2*acceleration*station)-speed)/acceleration,
                    (target-speed)/acceleration+(station-distance)/target)


def _prediction_changes_occupancy(obstacle):
    """Use the collision model's exact XY translation and radius growth rule."""
    velocity=np.asarray(obstacle.get('velocity',[0.,0.]),float)[:2]
    size=np.asarray(obstacle['size'],float)[:2]
    uncertainty=float(obstacle.get('velocity_uncertainty',0.))
    turn=float(obstacle.get('turn_rate',0.))
    # Invalid motion must retain the existing prediction/validation path.
    if not (np.isfinite(velocity).all() and np.isfinite(size).all()
            and math.isfinite(uncertainty) and math.isfinite(turn)):return True
    growth=max(0.,uncertainty)+abs(turn)*float(np.linalg.norm(size))/2
    return bool(np.any(velocity!=0.) or growth!=0.)


def lead_stop_boundary(obstacle, origin, heading, speed, envelope, age):
    if not getattr(envelope, 'highway_motion', False) or not obstacle.get('fresh_vehicle_motion') or speed < 15. or not 0 <= age <= .2:
        return None
    forward = np.array([math.cos(heading), math.sin(heading)])
    velocity = np.asarray(obstacle['velocity'])[:2]
    along = float(velocity @ forward)
    uncertainty = max(1.5, obstacle['velocity_uncertainty'])
    lateral = float(velocity @ [-forward[1], forward[0]])
    if (along - uncertainty <= speed or abs(lateral) > 2.5
            or abs(obstacle.get('turn_rate', 0.)) > .05):
        return None
    rear = float(np.min((obstacle['polygon'] - origin) @ forward))
    gap = rear - envelope.front - envelope.margin - obstacle.get('extra_padding', 0.)
    if gap < max(8., speed * .5):
        return None
    braking = 9.
    lower_speed = max(0., along - uncertainty - braking * age)
    return gap - .5 * braking * age**2 + lower_speed**2 / (2. * braking)


def _braking_collision_mask(xy,yaw,obstacles,envelope,times,station,speed,age):
    fixed = []
    hits = np.zeros(len(xy), dtype=bool)
    for obstacle in obstacles:
        boundary = lead_stop_boundary(obstacle, xy[0], yaw[0], speed, envelope, age)
        if boundary is None:
            fixed.append(obstacle)
            continue
        present = collision_mask(xy, yaw, [obstacle], envelope)
        if present.any():
            hits |= station >= boundary - envelope.step
    hits |= collision_mask(xy,yaw,fixed,envelope)
    predicted=[obstacle for obstacle in obstacles if _prediction_changes_occupancy(obstacle)]
    if predicted:hits|=collision_mask(xy,yaw,predicted,envelope,times)
    return hits


def path_sweep(pose,path_xy,horizon,step=.1,max_offset=1.,max_heading=math.radians(25.),fade_m=15.):
    """Samples of the local path the vehicle is following, from its projection.

    Returns (xy,yaw,station) or None when the vehicle is not on the path
    (lateral > max_offset or heading > max_heading). The current lateral
    offset fades out over fade_m; beyond the path end it continues straight.
    """
    P=np.asarray(path_xy,float)
    if P.ndim!=2 or len(P)<2 or not np.isfinite(P).all():return None
    seg=np.diff(P,axis=0);L=np.linalg.norm(seg,axis=1);ok=L>1e-6
    if not ok.any():return None
    P=np.vstack([P[:1],P[1:][ok]]);seg=np.diff(P,axis=0);L=np.linalg.norm(seg,axis=1)
    arc=np.r_[0.,np.cumsum(L)];xy0=np.asarray(pose[:2],float)
    t=np.clip(np.sum((xy0-P[:-1])*seg,axis=1)/(L*L),0.,1.)
    proj=P[:-1]+t[:,None]*seg;d=np.linalg.norm(proj-xy0,axis=1);i=int(np.argmin(d))
    if d[i]>max_offset:return None
    heading=math.atan2(seg[i,1],seg[i,0])
    if abs(math.atan2(math.sin(pose[2]-heading),math.cos(pose[2]-heading)))>max_heading:return None
    s0=arc[i]+t[i]*L[i]
    station=np.r_[np.arange(0.,horizon,step),horizon];s=s0+station
    inside=np.minimum(s,arc[-1])
    xy=np.column_stack([np.interp(inside,arc,P[:,j]) for j in (0,1)])
    tang=np.unwrap(np.arctan2(seg[:,1],seg[:,0]))
    yaw=np.interp(inside,arc[:-1]+L/2,tang)
    end=np.arctan2(seg[-1,1],seg[-1,0]);over=np.maximum(0.,s-arc[-1])
    xy+=over[:,None]*np.array([math.cos(end),math.sin(end)])
    yaw=np.where(over>0,end,yaw)
    left=np.array([-math.sin(heading),math.cos(heading)]);offset=float(np.dot(xy0-proj[i],left))
    fade=np.clip(1.-station/fade_m,0.,1.)
    xy+=offset*fade[:,None]*np.column_stack([-np.sin(yaw),np.cos(yaw)])
    return xy,yaw,station


def braking_envelope(pose,obstacles,envelope,requested_speed,curvature=0.,sensor_age=0.,reaction=.35,deceleration=2.,clearance=1.5,path=None):
    pose=np.asarray(pose,float);speed=max(0.,float(pose[3]));requested_speed=max(0.,float(requested_speed))
    if not np.isfinite(pose).all() or not all(math.isfinite(v) for v in (speed,requested_speed,curvature,sensor_age)):raise ValueError('Invalid safety state')
    delay=reaction+max(0.,sensor_age);limit=max(speed,requested_speed)
    # At 50 km/h the configured reaction + braking distance can exceed 45m.
    # Never discard an observed obstacle inside that stopping distance.
    horizon=max(10.,limit*limit/(2*deceleration)+delay*limit+clearance+3.)
    # The vehicle drives the local path: sweep that geometry. Only without a
    # usable path (none, stale, or vehicle off it) fall back to the measured arc.
    swept=path_sweep(pose,path,horizon) if path is not None else None
    if swept is not None:
        xy,yaw,station=swept;source='LOCAL_PATH'
    else:
        station=np.r_[np.arange(0.,horizon,.1),horizon];source='MEASURED_ARC'
        k=float(np.clip(curvature,-envelope.route_curvature_limit,envelope.route_curvature_limit))
        if abs(k)<1e-5:local=np.column_stack([station,np.zeros(len(station))])
        else:local=np.column_stack([np.sin(k*station)/k,(1.-np.cos(k*station))/k])
        c,s=math.cos(pose[2]),math.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
        xy=local@rotation.T+pose[:2];yaw=pose[2]+k*station
    times=arrival_times(station,speed,max(requested_speed,speed,.3))
    hits=_braking_collision_mask(xy,yaw,obstacles,envelope,times,station,speed,sensor_age)
    index=np.flatnonzero(hits);distance=float(station[index[0]]) if len(index) else float('inf')
    required=speed*delay+speed*speed/(2*deceleration)+clearance
    if math.isfinite(distance):
        usable=max(0.,distance-clearance)
        cap=max(0.,-deceleration*delay+math.sqrt((deceleration*delay)**2+2*deceleration*usable))
    else:cap=requested_speed
    safe_limit=cap if math.isfinite(distance) else float('inf')
    cap=min(requested_speed,cap)
    emergency=distance<=clearance or (math.isfinite(distance) and speed>safe_limit+.5)
    return {'speed_cap_mps':cap,'safe_speed_limit_mps':safe_limit,'clearance_m':distance if math.isfinite(distance) else None,
            'required_stopping_m':required,'emergency':bool(emergency),'sensor_age_s':sensor_age,
            'reason':'EMERGENCY_BRAKE' if emergency else 'FOLLOWING_DISTANCE_LIMIT' if cap+1e-3<requested_speed else 'CLEAR',
            'envelope_source':source}


def anticipatory_braking_cap(pose,obstacles,envelope,requested_speed,curvature,sensor_age,
                             reaction=.35,deceleration=1.2,clearance=1.,curvature_rate=0.,
                             preview_s=.25,speed_reserve=.5,path=None):
    """Earlier speed-only ceiling. Never exports an emergency or motion grant.

    Current curvature and a bounded measured trend are both checked against all
    occupancy. The independent hard braking envelope is always evaluated first.
    """
    if (not all(math.isfinite(v) for v in (curvature_rate,preview_s,speed_reserve))
            or not 0<=preview_s<=.5 or not 0<=speed_reserve<=1.):
        raise ValueError('Invalid anticipatory braking policy')
    trend=float(np.clip(curvature_rate*preview_s,-.02,.02))
    hypotheses=[float(curvature)]
    predicted=float(np.clip(curvature+trend,-envelope.route_curvature_limit,envelope.route_curvature_limit))
    # Forecast tightening turns only. Extrapolating an unwind as a second
    # constant arc can hit the outer wall of a correctly followed bend. The
    # actual measured arc remains checked every cycle, with all obstacles.
    if (abs(predicted)>abs(curvature)+1e-5
            and (curvature==0. or curvature*predicted>0.)):hypotheses.append(predicted)
    target=requested_speed;limiting=None
    if path is not None and path_sweep(pose,path,5.) is not None:hypotheses=['LOCAL_PATH']
    for k in hypotheses:
        result=braking_envelope(pose,obstacles,envelope,requested_speed,0. if k=='LOCAL_PATH' else k,sensor_age,
            reaction,deceleration,clearance,path=path if k=='LOCAL_PATH' else None)
        if result['clearance_m'] is None:continue
        # Reserve braking headroom against the measured obstacle limit. The
        # requested speed may already be well below it during a gentle start.
        cap=max(0.,result['safe_speed_limit_mps']-speed_reserve)
        if cap<target:target=cap;limiting=dict(curvature=k,clearance_m=result['clearance_m'],limit_mps=result['safe_speed_limit_mps'])
    return dict(speed_cap_mps=float(target),model='ANTICIPATORY_PID_BRAKING',
        curvature_rate=float(curvature_rate),hypotheses=hypotheses,limiting=limiting,
        planning_deceleration_mps2=float(deceleration),speed_reserve_mps=float(speed_reserve))
