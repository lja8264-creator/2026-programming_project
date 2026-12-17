"""Merge-only time-aligned motion checks; static/road/body checks stay intact."""
import math
from dataclasses import replace
import numpy as np
from morai_common.collision import collides,collision_mask
from morai_common.continuous_collision import _sweep_distances2
from morai_common.safety import arrival_times
from .geometry import Line
from .execution_context import proxy_ids as motion_proxy_ids
from .longitudinal_plan import speed_envelope,planned_arrival_times
from morai_navigation.speed_profile import finite_prefix_speed_limit
from morai_navigation.local_route_core import LocalRouteSelector


# The nonterminal follower needs more than 0.65 m of geometry ahead.
# Validate this tail for steering but reserve it in the execution speed cap.
APPROACH_TRACKING_TAIL_M = .8


def merge_arrival_times(arc,speed,target,deceleration=2.):
    speed=max(0.,float(speed));target=max(.3,float(target));arc=np.asarray(arc,float)
    if speed<=target:return arrival_times(arc,speed,target)
    braking=(speed*speed-target*target)/(2*deceleration)
    return np.where(arc<=braking,(speed-np.sqrt(np.maximum(target*target,speed*speed-2*deceleration*arc)))/deceleration,
        (speed-target)/deceleration+np.maximum(0.,arc-braking)/target)


def _following_times(arc,speed,cruise,lead_gap,lead_speed,gap,horizon,deceleration):
    times=[0.];positions=[0.];v=max(0.,float(speed));step=.05
    while times[-1]<horizon+.1:
        t=times[-1];distance=lead_gap+lead_speed*t-positions[-1]
        desired=max(0.,min(cruise,lead_speed+.7*(distance-gap),lead_speed+math.sqrt(4*max(0.,distance-gap))))
        change=np.clip(desired-v,-deceleration*step,2*step);new=max(0.,v+change)
        positions.append(positions[-1]+(v+new)*.5*step);times.append(t+step);v=new
    positions=np.asarray(positions);times=np.asarray(times)
    unique=np.r_[True,np.diff(positions)>1e-9]
    if unique.sum()<2:return np.where(arc<=0.,0.,horizon+1.+arc/.3)
    return np.where(arc<=positions[-1],np.interp(arc,positions[unique],times[unique]),
        times[-1]+np.maximum(0.,arc-positions[-1])/max(v,.3))


def timed_motion_hits(path,pose,objects,cfg,target,*,following=False,gap_m=3.,future_cruise_mps=None,horizon_s=None,transition_end=None,audit=None):
    """Swept ego body in each actor's moving frame, including uncertainty.

    Relative endpoint-corner hulls and the original polygon distance routine
    cover intervals, including a fast actor passing between ego samples.
    Forecast uncertainty grows with each interval's time, never at time zero.
    """
    xy=np.asarray(path['xy']);yaw=np.asarray(path['yaw']);arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    next_index=np.r_[np.arange(1,len(xy)),len(xy)-1]
    front=cfg.front+cfg.margin;rear=cfg.rear+cfg.margin;width=cfg.half_width+cfg.margin
    forward=np.c_[np.cos(yaw),np.sin(yaw)];left=np.c_[-forward[:,1],forward[:,0]]
    corners=xy[:,None,:]+forward[:,None,:]*np.array([front,front,-rear,-rear])[None,:,None]
    corners+=left[:,None,:]*np.array([width,-width,-width,width])[None,:,None]
    angle=np.abs((yaw[next_index]-yaw+math.pi)%(2*math.pi)-math.pi)
    radius=math.hypot(max(front,rear),width);result=np.zeros(len(xy),bool)
    horizon=(float(horizon_s) if horizon_s is not None else max(3.5,max(float(pose[3]),float(target))/2.+.5))
    end_index = None
    if transition_end is not None:
        # Limit long-horizon work to the lateral maneuver. Keep the original
        # braking horizon on the subsequent straight and on cropped prefixes.
        end_index = int(np.argmin(np.linalg.norm(xy - transition_end, axis=1)))
    lead=None
    if following:
        line=Line(xy);ego=line.project(pose[:2]).station
        for ob in objects:
            center=np.mean(ob['polygon'],axis=0);p=line.project(center)
            if abs(p.lateral)>1.75 or p.station<=ego:continue
            tangent=np.array([math.cos(p.heading),math.sin(p.heading)])
            speed=float(np.asarray(ob['velocity'])@tangent)
            if speed<-.5:continue
            distance=min(line.project(v).station for v in ob['polygon'])-ego-cfg.front
            if distance>0 and(lead is None or distance<lead[0]):lead=(distance,max(0.,speed))
    envelopes=([(True,speed_envelope(path,cfg,future_cruise_mps,True)[1])]
        if future_cruise_mps is not None else [(True,None)])
    for fast,envelope,deceleration in [(fast,envelope,2.)for fast,envelope in envelopes]:
        forecast = (float(horizon_s) if horizon_s is not None else min(max(horizon, 2.4), 2.8)) if end_index is not None else horizon
        if audit is not None:
            audit['prediction_horizon_s'] = forecast
        times=(planned_arrival_times(arc,envelope,pose[3],target,forecast,deceleration,lead,gap_m,fast)
            if envelope is not None else _following_times(arc,pose[3],target,lead[0],lead[1],gap_m,forecast,deceleration)
            if lead is not None else merge_arrival_times(arc,pose[3],target,deceleration))
        covered = times <= horizon
        if end_index is not None:
            eta = float(times[end_index])
            if audit is not None:
                audit['completion_eta_s'] = max(audit.get('completion_eta_s', 0.), eta)
            if eta > max(forecast, 7.5):
                result[end_index] = True
                if audit is not None:
                    audit['horizon_incomplete'] = True
            covered |= (np.arange(len(xy)) <= end_index) & (times <= forecast)
        dt=times[next_index]-times
        for ob in objects:
            velocity=np.asarray(ob['velocity']);relative=corners-velocity[None,None,:]*times[:,None,None]
            directional=ob.get('merge_direction_verified',False)
            sigma=min(.18, .45*ob.get('velocity_uncertainty',0.)) if directional else ob.get('velocity_uncertainty',0.)
            if directional and sigma>0.:
                # Bound the speed-error segment at EACH timestamp inside the
                # ego's endpoint rectangle. This retains eight sweep corners
                # and never applies future longitudinal error at time zero.
                direction=velocity/np.linalg.norm(velocity)
                longitudinal=sigma*times*np.abs(forward@direction)
                lateral=.5*sigma*times*np.abs(left@direction)
                relative=relative+forward[:,None,:]*np.array([1.,1.,-1.,-1.])[None,:,None]*longitudinal[:,None,None]
                relative=relative+left[:,None,:]*np.array([1.,-1.,-1.,1.])[None,:,None]*lateral[:,None,None]
            swept=np.concatenate([relative,relative[next_index]],axis=1)
            chord=np.linalg.norm((xy[next_index]-xy)-velocity[None,:]*dt[:,None],axis=1)
            rotation=radius*(1-np.cos(angle/2))+.5*chord*np.tan(angle/4)
            growth=(.02 if directional else sigma)+abs(ob.get('turn_rate',0.))*np.linalg.norm(ob['size'][:2])/2
            clearance=ob.get('extra_padding',0.)+max(0.,.06-np.min(ob['size'][:2])/2)
            clearance=clearance+growth*times[next_index]+rotation+.25*dt*dt
            polygon=ob['polygon']
            lo=polygon.min(axis=0);hi=polygon.max(axis=0)
            nearby=np.all(swept.max(axis=1)+clearance[:,None]>=lo,axis=1)
            nearby&=np.all(swept.min(axis=1)-clearance[:,None]<=hi,axis=1)
            nearby&=covered
            indices=np.flatnonzero(nearby)
            if len(indices):
                thresh2=clearance[indices]**2+1e-18
                distances=_sweep_distances2(swept[indices],polygon,max_distance2=thresh2)
                hits = indices[distances <= thresh2]
                result[hits] = True
                if len(hits) and audit is not None:
                    t = float(times[hits[0]])
                    if t < audit.get('first_risk_s', math.inf):
                        audit.update(first_risk_s=t, obstacle_id=int(ob['id']))
    return result


class ForeignLaneIndex:
    """Mapped lanes the route does not own (crossing / merging traffic lanes).

    in_conflict(pose) is True once the front bumper (corners or centre) lies
    inside one of those lanes: the entry decision has been made and executed,
    so the maneuver is committed until the body leaves them.
    """
    def __init__(self,rows,allowed_links,front=3.5,half_width=1.05):
        self.front=float(front);self.half=float(half_width)
        allowed=set(allowed_links or ())
        a=[];v=[];w=[]
        for r in rows:
            if r.get('lazy_init') or r.get('opp_traffic') or r['idx'] in allowed:continue
            pts=np.asarray(r.get('points') or [],float)
            if pts.ndim!=2 or len(pts)<2:continue
            xy=pts[:,:2];width=min(float(r.get('width_start') or 3.5),float(r.get('width_end') or 3.5))/2
            if not 1.<=width<=5. or not np.isfinite(xy).all():continue
            seg=np.diff(xy,axis=0);ok=np.linalg.norm(seg,axis=1)>1e-6
            a.extend(xy[:-1][ok]);v.extend(seg[ok]);w.extend([width]*int(ok.sum()))
        self.a=np.asarray(a,float).reshape(-1,2);self.v=np.asarray(v,float).reshape(-1,2);self.w=np.asarray(w,float)
        self.tree=None
        if len(self.a):
            from scipy.spatial import cKDTree
            self.l2=np.sum(self.v**2,axis=1);self.tree=cKDTree(self.a+self.v/2)
            self.radius=float(np.max(np.sqrt(self.l2))/2+np.max(self.w))

    def in_conflict(self,pose):
        if self.tree is None:return False
        c,s=math.cos(float(pose[2])),math.sin(float(pose[2]))
        f=np.array([c,s]);l=np.array([-s,c]);base=np.asarray(pose[:2],float)+self.front*f
        for p in (base,base+self.half*l,base-self.half*l):
            idx=self.tree.query_ball_point(p,self.radius)
            if not idx:continue
            idx=np.asarray(idx,int);d=p-self.a[idx]
            t=np.clip(np.sum(d*self.v[idx],axis=1)/self.l2[idx],0.,1.)
            dist=np.linalg.norm(self.a[idx]+t[:,None]*self.v[idx]-p,axis=1)
            if np.any(dist<=self.w[idx]):return True
        return False


class MergeMotionValidator:
    def __init__(self,base):
        self.base=base;self.enabled=False;self.target_mps=60/3.6;self.following=False;self.follow_gap_m=3.
        self.directional_ids=set()
        self.future_cruise_mps=None
        self.rear_yield_admission=False
        self.accident_endpoint = None
        self.risk = {}
        self.rear_wait_ramp=False
        self.committed_tracking=False
        self.foreign_lanes=None       # ForeignLaneIndex; set by the owning node
        self.conflict_committed=False # front bumper already inside a crossing/merging lane
        self.highway_mode=False       # highway merge: saved 2026-12-14 behaviour

    def finite_prefix_speed(self,path,pose,limit):
        if path.get('accident_staging_endpoint') and not path.get('braking_prefix'):
            return finite_prefix_speed_limit(path['xy'],pose,limit,APPROACH_TRACKING_TAIL_M,
                self.base.prefix_reaction,self.base.prefix_deceleration)
        if self.rear_wait_ramp:
            # A rolling ramp continuation has checked road beyond the old
            # provisional waiting line. Use the existing nominal 2m/s² brake
            # capability, retaining the actual checked end and front reserve.
            return finite_prefix_speed_limit(path['xy'],pose,limit,self.cfg.front,.35,2.)
        return self.base.finite_prefix_speed(path,pose,limit)

    def future_moving(self,moving,pose,path=None):
        if self.highway_mode and self.accident_endpoint is None:
            # Saved 2026-12-14 highway merge behaviour.
            if not self.rear_yield_admission:return moving
            forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
            return [ob for ob in moving if float((ob['center'][:2]-pose[:2])@forward)>=0.]
        if not (self.rear_yield_admission or self.committed_tracking or self.conflict_committed):return moving
        if path is not None and len(path['xy'])>=2:
            line=Line(path['xy'])
            ego_s=line.project(pose[:2]).station
            kept=[]
            for ob in moving:
                p=line.project(ob['center'][:2])
                ds=p.station-ego_s
                if ds<=1.2 or (p.distance>2.6 and ds<6.5):
                    continue
                kept.append(ob)
            return kept
        forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
        # Rear swept regions already gate entry while keeping ramp speed.
        # Once committed, do not brake for a hypothetical future rear contact.
        # Every current body, static obstacle and forward moving body remains.
        cutoff = -self.cfg.rear if self.accident_endpoint is not None else 0.
        return [ob for ob in moving if float((ob['center'][:2]-pose[:2])@forward)>=cutoff]
    def __getattr__(self,name):return getattr(self.base,name)
    def validate(self,path,pose,objects):
        self.risk = {}
        if not self.enabled:return self.base.validate(path,pose,objects)
        moving,static=self._parts(objects)
        options = {}
        if isinstance(self.base,LocalRouteSelector):
            if self.committed_tracking:
                options['tracking_entry_limits']=(1.1,.42) if self.accident_endpoint is not None else (1.5,.48)
            elif self.highway_mode and self.accident_endpoint is None and path.get('ordinary_avoidance'):
                options['tracking_entry_limits']=(1.5,.48)
            if self.accident_endpoint is not None:
                from .accident_entry import entry_curvature_limit
                options['curvature_limit_m_inv']=entry_curvature_limit(self.cfg)
        valid,reason=self.base.validate(path,pose,static,**options)
        if not valid:
            if self.accident_endpoint is not None and reason == 'FULL_BODY_COLLISION':
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
                for obj in static:
                    hits = collision_mask(path['xy'],path['yaw'],[obj],self.cfg)
                    indices = np.flatnonzero(hits)
                    if len(indices) and indices[0] < self.risk.get('first_risk_index', math.inf):
                        index = int(indices[0])
                        eta = merge_arrival_times(arc[index:index+1],pose[3],self.target_mps)
                        self.risk.update(obstacle_id=int(obj['id']), first_risk_index=index,
                                         first_risk_s=float(eta[0]))
            return valid,reason
        # This checks one current body, with no unsampled path interval.
        # cfg.step is a path-sampling reserve, not extra physical body width.
        if collides(pose[None,:2],pose[None,2],moving,replace(self.cfg,step=0.)):
            return False,'CURRENT_BODY_OCCUPIED'
        # Entry is decided with full prediction before the bumper reaches a
        # crossing/merging lane. Once inside, the maneuver is committed: rear
        # and side approaching predictions no longer stop it mid-lane. Current
        # body, static and forward moving bodies on the path remain checked.
        # Commit needs motion after the decision (a car waiting with its nose
        # over a turning lane is still deciding); once committed it latches
        # while the bumper stays inside the foreign lane.
        inside=bool(self.foreign_lanes is not None and self.accident_endpoint is None
                    and self.foreign_lanes.in_conflict(pose))
        # DISABLED 2026-12-16: committed at the stop line over a turning lane and
        # ignored a side car while crossing. Keep False until entry is redefined.
        self.conflict_committed=False
        future=self.future_moving(moving,pose,path)
        committed_active = bool(self.rear_yield_admission or self.committed_tracking or self.conflict_committed)
        cfg = self.cfg
        if self.accident_endpoint is not None:
            f_pad = .08 if committed_active else min(.55, .4*self.follow_gap_m)
            r_pad = .08 if committed_active else min(.85, .6*self.follow_gap_m)
            cfg = replace(cfg, front=cfg.front+f_pad, rear=cfg.rear+r_pad)
        eff_horizon = ((1.35 if committed_active else 2.4) if self.accident_endpoint is not None
                       else (None if self.highway_mode else (1.45 if committed_active else None)))
        if future and timed_motion_hits(path,pose,future,cfg,self.target_mps,
                transition_end=self.accident_endpoint,audit=self.risk,
                horizon_s=eff_horizon,
                following=self.following,gap_m=self.follow_gap_m,future_cruise_mps=self.future_cruise_mps).any():
            if self.risk.get('horizon_incomplete') and 'obstacle_id' not in self.risk:
                return False,'ACCIDENT_PREDICTION_HORIZON_INCOMPLETE'
            return False,'MERGE_PREDICTED_BODY_COLLISION'
        return True,'MERGE_TIME_ALIGNED_VALIDATED'

    def checked_prefix(self,path,pose,objects):
        moving,static=self._parts(objects)
        hits=collision_mask(path['xy'],path['yaw'],static,self.cfg)
        future=self.future_moving(moving,pose,path)
        if future:hits|=timed_motion_hits(path,pose,future,self.cfg,self.target_mps,
            following=self.following,gap_m=self.follow_gap_m,future_cruise_mps=self.future_cruise_mps)
        indices=np.flatnonzero(hits)
        if not len(indices)or indices[0]<3:return None
        stop=int(indices[0]);prefix=dict(path,xy=path['xy'][:stop],yaw=path['yaw'][:stop],terminal=False)
        return prefix if self.validate(prefix,pose,objects)[0]else None

    def entry_gap_clear(self,path,pose,objects,transition_m,gap_m,*,horizon_s=None):
        """Extra longitudinal gap during lateral entry, after full validation.

        Keep physical lateral width: inflating all directions would incorrectly
        turn a car in the parallel mainline into a blocker on the ramp itself.
        """
        moving,_=self._parts(objects)
        cfg=replace(self.cfg,front=self.cfg.front+gap_m,rear=self.cfg.rear+gap_m)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
        hits=timed_motion_hits(path,pose,moving,cfg,self.target_mps,
            following=self.following,gap_m=self.follow_gap_m,future_cruise_mps=self.future_cruise_mps,horizon_s=horizon_s)
        return not bool(hits[arc<=transition_m+self.cfg.front+1.].any())

    def _parts(self,objects):
        moving=[];static=[]
        for ob in objects:
            if np.linalg.norm(ob.get('velocity',[0.,0.]))>.1:
                moving.append(dict(ob,merge_direction_verified=ob.get('merge_direction_verified',
                    0x40000000<=ob['id']<0x60000000 or ob['id']in self.directional_ids)))
            else:static.append(ob)
        return moving,static
