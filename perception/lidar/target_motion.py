"""Short-horizon coordinated-turn motion for display and association.

Cartesian velocity is directed; body-axis heading is separately undirected.
This estimates motion from observations, not intended driving routes.
"""
import math
from collections import deque
import numpy as np
from .heading_confidence import complete_footprint
from scipy.spatial import cKDTree


def wrap(angle):
    return (angle+math.pi)%(2*math.pi)-math.pi


def transition(dt,rate):
    f=np.eye(4)
    if abs(rate)<1e-5:
        f[0,2]=f[1,3]=dt
        return f
    angle=rate*dt;c,s=math.cos(angle),math.sin(angle)
    f[:2,2:]=np.array([[s,-(1-c)],[1-c,s]])/rate
    f[2:,2:]=np.array([[c,-s],[s,c]])
    return f


def turn_rate(track):
    return float(track.get('turn_rate',0.)) if track.get('turn_confidence',0.)>=.5 else 0.


def update_turn(track,item,dt):
    speed=float(np.linalg.norm(track['kf'][2:]))
    reliable=(speed>1. and np.max(np.diag(track['cov'])[2:])<2.
              and (not track.get('structure') or track.get('motion_verified'))
              and (not track.get('pillar') or track.get('motion_verified')))
    if not reliable:
        track['turn_confidence']=track.get('turn_confidence',0.)*.6
        track['turn_rate']=track.get('turn_rate',0.)*.6
        track['turn_hint']=False;track['previous_course']=None
        return
    course=math.atan2(track['kf'][3],track['kf'][2]);previous=track.get('previous_course')
    track['previous_course']=course
    body=item['yaw'];old_body=track.get('previous_body_yaw');track['previous_body_yaw']=body
    if previous is None:return
    motion=float(np.clip(wrap(course-previous)/max(dt,.03),-1.2,1.2))
    candidate=motion
    if old_body is not None and complete_footprint(item):
        delta=(body-old_body+math.pi/2)%math.pi-math.pi/2
        body_rate=delta/max(dt,.03)
        if abs(body_rate)<1.2 and abs(body_rate-motion)<.5:candidate=.7*motion+.3*body_rate
    rates=track.setdefault('turn_samples',deque(maxlen=4));rates.append(candidate)
    track['turn_hint']=abs(candidate)>.1
    if len(rates)>=3:
        values=np.asarray(rates);mean=float(np.mean(values))
        coherent=(abs(mean)>.08 and np.count_nonzero(values*mean>0)>=3 and np.std(values)<.35)
        track['turn_confidence']=min(1.,track.get('turn_confidence',0.)+.3) if coherent else track.get('turn_confidence',0.)*.7
        track['turn_rate']=.6*track.get('turn_rate',0.)+.4*mean
        track['turn_hint']=bool(coherent or abs(candidate)>.1)


def update_motion_evidence(track,item,dt,stamp):
    """Classify motion in the scan-time ego-compensated map frame.

    Use a longer temporal baseline: dense surfaces may have virtually zero
    nearest-neighbor displacement per scan despite a moving full vehicle.
    """
    current=item.get('support_points')
    anchor=np.asarray(item.get('motion_center',item['center']),float)[:2]
    history=track.setdefault('motion_observations',deque(maxlen=16))
    support=None if current is None else np.asarray(current)[::max(1,len(current)//256),:2].copy()
    history.append((stamp,anchor.copy(),np.asarray(item['size']).copy(),support))
    while history and stamp-history[0][0]>1.5:history.popleft()
    track['motion_verified']=False;track['motion_reason']='need_temporal_baseline'
    track['static_support_residual']=None;track['moving_support_residual']=None
    if len(history)<4 or stamp-history[0][0]<.4:return
    times=np.array([x[0]-history[0][0] for x in history]);positions=np.array([x[1] for x in history])
    if np.max(np.diff(times))>.6:
        track['motion_reason']='observation_gap';return
    design=np.column_stack([times,np.ones(len(times))])
    coefficients=np.linalg.lstsq(design,positions,rcond=None)[0]
    velocity=coefficients[0];speed=float(np.linalg.norm(velocity))
    net=positions[-1]-positions[0];distance=float(np.linalg.norm(net))
    residual=float(np.sqrt(np.mean(np.sum((positions-design@coefficients)**2,axis=1))))
    path_length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
    uncertainty=math.sqrt(max(0.,float(np.max(np.diag(track['cov'])[:2]))))
    track['world_motion_speed']=speed;track['world_motion_span']=float(times[-1])
    if speed<.30 or distance<max(.20,1.1*uncertainty):
        track['motion_reason']='static_or_insufficient_world_displacement';return
    filter_velocity=track['kf'][2:];filter_speed=float(np.linalg.norm(filter_velocity))
    agreement=float(np.dot(velocity,filter_velocity)/max(speed*filter_speed,1e-6))
    if (filter_speed<.28 or np.max(np.diag(track['cov'])[2:])>4. or agreement<.7
            or residual>max(.15,.2*distance) or path_length>max(.3,2.5*distance)):
        track['motion_reason']='incoherent_world_trajectory';return
    sizes=np.array([x[2] for x in history]);median=np.median(sizes,axis=0)
    xy_scale=np.maximum(median[:2],[.25,.45])
    xy_ratios=sizes[:,:2]/xy_scale
    stable=bool(np.mean((xy_ratios[:,0]>.55)&(xy_ratios[:,0]<1.75)&(xy_ratios[:,1]>.4)&(xy_ratios[:,1]<1.85))>=.65)
    if not stable:
        track['motion_reason']='changing_visible_shape';return
    first=history[0];a=first[3];b=support
    surface_motion=False;static_surface=False;short_fixed=None;short_q85=0.
    ref_prev=next((h[3] for h in reversed(list(history)[:-1])
                   if h[3] is not None and len(h[3])>=4 and stamp-h[0]>=.3),history[-2][3])
    if b is not None and len(b)>=4 and ref_prev is not None and len(ref_prev)>=4:
        d_prev=cKDTree(ref_prev).query(b,k=1)[0]
        short_fixed=float(np.median(d_prev));short_q85=float(np.quantile(d_prev,.85))
        track['short_static_support_residual']=short_fixed
    if a is not None and b is not None and len(a)>=4 and len(b)>=4:
        # Rotation is meaningful only with established turn evidence. Otherwise
        # use translation and retain the trajectory fallback for curved motion.
        displacement=velocity*times[-1]
        tree=cKDTree(a)
        fixed=float(np.median(tree.query(b,k=1)[0]))
        moved=float(np.median(tree.query(b-displacement,k=1)[0]))
        track['static_support_residual']=fixed;track['moving_support_residual']=moved
        surface_motion=(fixed>.015 and moved<max(.25,.18*distance) and fixed-moved>.01 and moved<fixed*.7)
        static_surface=(fixed<.05 and moved>=fixed*.9)
    # A compact object with an observed longitudinal end may be moving along a
    # densely sampled side. Nearest neighbors alone cannot reject that motion.
    compact=False;end_observed=False
    if current is not None and len(current)>=4:
        points=np.asarray(current,float);yaw=item['yaw'];c,si=math.cos(yaw),math.sin(yaw)
        axis=points[:,0]*c+points[:,1]*si
        edge_fraction=max(float(np.mean(axis-axis.min()<.12)),float(np.mean(axis.max()-axis<.12)))
        end_observed=len(current)>=8 and edge_fraction>.12
        full_vehicle=(1.5<median[0]<7.5 and .45<median[1]<3.5 and .5<median[2]<2.5
                      and end_observed and complete_footprint(item))
        non_static_step=(not static_surface and not item.get('ground_only') and not track.get('structure')
                         and (short_fixed is None or short_fixed>=.06 or (end_observed and short_q85>=.08)))
        upright_actor=(.35<=median[0]<=1.8 and .20<=median[1]<=1.5 and .65<=median[2]<=2.5
                       and not item.get('surface_only') and non_static_step)
        partial_vehicle=(1.4<=median[0]<7.5 and .18<=median[1]<3.5
                         and end_observed and non_static_step)
        compact=bool(full_vehicle or upright_actor or partial_vehicle)
    # A long-baseline crop can look like a translated finite patch. If the
    # immediate previous map surface still explains the points and no object
    # end is observed, do not mistake viewport motion for rigid-object motion.
    if surface_motion and not end_observed and short_fixed is not None and short_fixed<.05:
        surface_motion=False;static_surface=True
    if surface_motion or (compact and distance>.28):
        track['motion_verified']=True
        track['motion_reason']='moving_map_support' if surface_motion else 'compact_world_trajectory'
    else:track['motion_reason']='static_surface_match' if static_surface else 'ambiguous_surface_motion'


def prediction_scale(track):
    """Turn cues shorten but never zero the forward prediction."""
    if not track.get('turn_hint') and abs(turn_rate(track))<.08:return 1.
    return max(.32,1./(1.+2*abs(track.get('turn_rate',0.))+.8))


def display_age_limit(track,maximum):
    error=track.get('prediction_error',0.)
    limit=maximum
    # Motion uncertainty must not erase a stationary/unknown obstacle box.
    # Early ghost expiry is reserved for independently verified moving targets
    # and fast highway actors whose frozen coast box (>0.25s) becomes a phantom wall.
    kf=track.get('kf')
    kf_speed=float(np.linalg.norm(kf[2:])) if kf is not None and len(kf)>=4 else 0.
    fast_actor=(not track.get('structure') and not track.get('pillar')
                and (kf_speed>8. or float(track.get('world_motion_speed',0.))>8.)
                and (track.get('motion_verified') or track.get('hits',0)>=3))
    if fast_actor:
        limit=min(limit,.25)
    if track.get('motion_verified'):
        if track.get('turn_confidence',0.)>=.5:limit=min(limit,.55)
        if error>.5:limit=min(limit,max(.25,maximum/(1+2*error)))
    return limit


def forecast(track,horizon=1.5,step=.15,origin=None):
    if not track.get('motion_verified',False) or track.get('structure') or track.get('hits',0)<3:return np.empty((0,3))
    state=track.get('kf')
    if state is None or np.linalg.norm(state[2:])<.30 or np.max(np.diag(track['cov'])[2:])>4.:return np.empty((0,3))
    error=track.get('prediction_error',0.)
    duration=max(.15,horizon*prediction_scale(track)/(1+error))
    center=np.asarray(track['center'] if origin is None else origin,float)
    # Start exactly at the displayed box, using its current directed velocity.
    velocity=np.asarray(track.get('velocity',np.r_[state[2:],0.]))[:2]
    speed=float(np.linalg.norm(velocity));rate=turn_rate(track)
    # A short, observed-motion forecast is not an intended route. Bound both
    # travel and extrapolated heading, and shorten it when velocity covariance
    # permits more than one metre of endpoint error. Do not lengthen a user's
    # requested horizon through a minimum-duration floor.
    sigma=math.sqrt(max(0.,float(np.max(np.diag(track['cov'])[2:]))))
    duration=min(duration,horizon,15./max(speed,.5),1./max(sigma,.01))
    if abs(rate)>.08:duration=min(duration,math.radians(25.)/abs(rate))
    ts=np.linspace(0,duration,max(2,int(math.ceil(duration/step))+1))
    initial=np.r_[center[:2],velocity]
    return np.array([np.r_[(transition(float(t),rate)@initial)[:2],center[2]] for t in ts])


def suppress_duplicate_ghosts(items):
    """Hide only near-identical missed boxes overlapping a fresh track.

    Keep memory/IDs for reassociation; do not merge current detections or mere
    neighbors. This geometric check cannot resolve all occlusions/crossings.
    """
    import cv2
    fresh=[t for t in items if t.get('observation_age',0.)<=.05]
    output=[]
    for old in items:
        duplicate=bool(old.get('shadow_suppressed') and old.get('coasting'))
        if old.get('coasting') and old.get('observation_age',0.)>.05:
            for new in fresh:
                if old['id']==new['id'] or old.get('structure') or new.get('structure'):continue
                a,b=np.maximum(old['size'][:2],.05),np.maximum(new['size'][:2],.05)
                if np.max(np.maximum(a/b,b/a))>1.3:continue
                if np.linalg.norm(old['center'][:2]-new['center'][:2])>1.:continue
                delta=(old['yaw']-new['yaw']+math.pi/2)%math.pi-math.pi/2
                if abs(delta)>math.radians(30):continue
                r1=(tuple(map(float,old['center'][:2])),tuple(map(float,a)),math.degrees(old['yaw']))
                r2=(tuple(map(float,new['center'][:2])),tuple(map(float,b)),math.degrees(new['yaw']))
                _,vertices=cv2.rotatedRectangleIntersection(r1,r2)
                overlap=abs(cv2.contourArea(vertices)) if vertices is not None else 0.
                union=float(np.prod(a)+np.prod(b)-overlap)
                if union>0 and overlap/union>.7:
                    duplicate=True;old['shadow_suppressed']=True;break
        if not duplicate:output.append(old)
    return output
