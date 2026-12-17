"""Bounded, checked avoidance curves that rejoin their destination reference.

The lateral offset is held until the remembered blocker has been passed, then
smoothly returns to zero. This complements fixed-offset lattice samples; it
does not alter their collision, steering, road or input-validity policies.
"""
from dataclasses import dataclass
import math,time
import numpy as np
from scipy.interpolate import BPoly
from morai_common.collision import collides,trajectory_collides
from .lattice_core import projection,vehicle_samples,wrap


@dataclass
class ManeuverSettings:
    enabled: bool=True
    max_solve_s: float=.1
    preferred_road_clearance_m: float=.1

    def validate(self):
        if not math.isfinite(self.max_solve_s) or not 0<self.max_solve_s<=1.:raise ValueError('Invalid maneuver solve budget')
        if not math.isfinite(self.preferred_road_clearance_m) or self.preferred_road_clearance_m<0:raise ValueError('Invalid preferred road clearance')


def _checked(path,pose,objects,road,cfg):
    xy=path['xy'];yaw=path['yaw'];ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if len(xy)<3 or not np.isfinite(xy).all() or not np.isfinite(yaw).all() or np.any(ds<1e-5) or ds.max()>1.:return False
    arc=np.r_[0.,np.cumsum(ds)];limit=min(cfg.max_curvature,cfg.route_curvature_limit)
    if max(np.abs(np.gradient(yaw,arc)).max(),np.abs(np.diff(yaw)/ds).max())>limit:return False
    if np.linalg.norm(xy[0]-pose[:2])>.5 or abs(float(wrap(yaw[0]-pose[2])))>.25:return False
    if road is None or not road.contains(vehicle_samples(xy,yaw,cfg),yaw):return False
    if not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg),pose[None,2]):return False
    if collides(pose[None,:2],pose[None,2],objects,cfg):return False
    return not trajectory_collides(xy,yaw,objects,cfg,pose[3])


def fit_maneuver(reference,pose,objects,road,cfg,station,horizon,pass_station,settings=None,validate=None):
    """Return a fully checked world curve, or None when the bounded search fails.

    pass_station is an absolute global station that already includes the
    blocker's extent, ego rear and requested pass clearance. An absent scan must
    not erase this value. A merge must fit before the reference endpoint.
    """
    settings=settings or ManeuverSettings();settings.validate();started=time.monotonic()
    if not settings.enabled or road is None:return None
    reference=np.asarray(reference,float);pose=np.asarray(pose,float)
    if pose.shape!=(4,) or not np.isfinite(pose).all() or pass_station is None:return None
    if not all(math.isfinite(v) for v in (station,horizon,pass_station)) or horizon<3:return None
    try:station,lateral,heading,arc=projection(reference,pose,station,forward_window=12.)
    except ValueError:return None
    # A full body cannot remain safe by delaying the merge beyond the known
    # route endpoint. Keep the existing goal anchor unchanged.
    remaining=float(arc[-1]-station)
    if remaining<3:return None
    spacing=float(getattr(cfg,'candidate_spacing_m',1.3))
    nominal=round(lateral/spacing)*spacing
    inward=math.copysign(1.,lateral)
    values=[lateral-inward*.25,lateral,lateral-inward*.5,lateral+inward*.25,
            lateral+inward*.5,nominal,nominal-.25,nominal+.25,nominal-.5,nominal+.5]
    values.extend(sorted(getattr(cfg,'offsets',()),key=lambda o:abs(o-lateral)))
    bound=max(abs(lateral)+.5,spacing*(int(getattr(cfg,'candidate_count',7))//2))
    holds=[]
    for value in values:
        if abs(value)<.1 or abs(value)>bound or (cfg.target_limit is not None and abs(value)>cfg.target_limit):continue
        if not any(abs(value-old)<1e-6 for old in holds):holds.append(float(value))
    # Existing transition lengths bound both entry and return dynamics.
    enters=tuple(dict.fromkeys((max(4.,cfg.transition*.375),max(4.,cfg.transition/2),cfg.transition)))
    return_begin=max(float(pass_station)-station,0.)
    tangent=np.gradient(reference,axis=0);angles=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    slope=math.tan(float(wrap(pose[2]-heading)))
    best=None;best_score=None
    for hold in holds:
        for enter in enters:
            start=max(return_begin,enter+cfg.step)
            for duration in (cfg.transition,max(8.,cfg.transition*.75),cfg.transition*1.25):
                if time.monotonic()-started>=settings.max_solve_s:return best
                merge=start+duration
                if merge>remaining:continue
                length=min(remaining,max(float(horizon),merge))
                samples=np.r_[np.arange(0.,length,cfg.step),length]
                positions=np.column_stack([np.interp(station+samples,arc,reference[:,j]) for j in (0,1)])
                yaw_ref=np.interp(station+samples,arc,angles);normal=np.c_[-np.sin(yaw_ref),np.cos(yaw_ref)]
                curve=BPoly.from_derivatives([0.,enter,start,merge],[[lateral,slope,0.],[hold,0.,0.],[hold,0.,0.],[0.,0.,0.]])
                offsets=np.where(samples<merge,curve(np.minimum(samples,merge)),0.)
                xy=positions+offsets[:,None]*normal
                # Preserve the actual pose without inventing a one-cell kink.
                u=np.clip(samples/enter,0.,1.);fade=1.-10*u**3+15*u**4-6*u**5
                xy+=(pose[:2]-xy[0])*fade[:,None]
                yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
                path=dict(xy=xy,yaw=yaw,offset=hold,global_follow=False,end_station=station+length)
                if not _checked(path,pose,objects,road,cfg):continue
                if validate is not None and not validate(path,pose,objects)[0]:continue
                clearance=None;future_clearance=0.
                if hasattr(road,'clearance'):
                    margins=np.asarray(road.clearance(vehicle_samples(xy,yaw,cfg),yaw))
                    clearance=float(margins.min());ahead=samples>=min(cfg.front,length/2)
                    future_clearance=float(margins[ahead].min())
                # Prefer road margin, then continuity. Clearance is a ranking
                # preference; the unchanged contains gate remains decisive.
                score=(max(0.,settings.preferred_road_clearance_m-future_clearance),abs(hold-lateral),merge)
                candidate=dict(xy=xy,yaw=yaw,stations=station+samples,release_station=station+merge,
                    return_start_station=station+start,pass_station=float(pass_station),hold_offset=hold,
                    min_road_clearance_m=clearance,max_deviation_m=float(abs(offsets).max()),kind='avoid_return',
                    entry_distance_m=float(enter),return_duration_m=float(duration))
                if best is None or score<best_score:best=candidate;best_score=score
                if future_clearance>=settings.preferred_road_clearance_m:return best
    return best


def maneuver_prefix(connector,reference,arc,pose,station,horizon,cfg):
    """Crop the committed world curve; extend only beyond its zero-offset join."""
    target=min(float(arc[-1]),station+horizon);stations=connector['stations']
    if target>stations[-1]+cfg.step:
        # The stored curve always includes its merge before extension begins.
        if stations[-1]+1e-6<connector['release_station']:return None
        tail_s=np.linspace(stations[-1],target,int(math.ceil((target-stations[-1])/cfg.step))+1)[1:]
        tail=np.column_stack([np.interp(tail_s,arc,reference[:,j]) for j in (0,1)])
        connector['xy']=np.vstack([connector['xy'],tail]);connector['stations']=np.r_[stations,tail_s]
        xy=connector['xy'];connector['yaw']=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    i=int(np.argmin(np.linalg.norm(connector['xy']-pose[:2],axis=1)))
    end=min(len(connector['xy']),int(np.searchsorted(connector['stations'],target,side='right'))+1);begin=max(0,i-1)
    if end-begin<3:return None
    return dict(xy=connector['xy'][begin:end].copy(),yaw=connector['yaw'][begin:end].copy(),
        offset=float(connector['hold_offset']),end_station=float(connector['stations'][end-1]),global_follow=False,
        maneuver_connector=connector,retained=True)
