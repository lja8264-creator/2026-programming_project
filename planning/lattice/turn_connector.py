"""Bounded, constrained smoothing of a global-route corner, with no ROS/I/O.

Fit a lateral cubic spline in the existing route corridor. Physical curvature
and all nine body samples constrain the fit; callers still run exact collision
and road checks. No road widening or actuator-limit relaxation is performed.
"""
import math,time
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from .lattice_core import projection,vehicle_samples,wrap
from .lattice_inspection import resample_curve


@dataclass(frozen=True)
class TurnSettings:
    enabled: bool=True
    max_deviation_m: float=1.3
    preview_extension_m: float=15.
    knot_spacing_m: float=5.
    road_buffer_m: float=.1
    curvature_ratio: float=.98
    max_iterations: int=30
    retry_s: float=1.
    max_solve_s: float=2.

    def validate(self):
        values=(self.max_deviation_m,self.preview_extension_m,self.knot_spacing_m,self.road_buffer_m,self.curvature_ratio,self.retry_s,self.max_solve_s)
        if not all(math.isfinite(x) and x>0 for x in values) or not .5<=self.curvature_ratio<1. or not 1<=self.max_iterations<=100:
            raise ValueError('Invalid turn connector parameters')


class _FitTimeout(Exception):pass


def _entry_turn(reference_spline,station,length,pose,road,cfg,settings,deadline):
    """Pose-anchored quintic for a stopped car already inside a tight bend."""
    matrix=np.array([[1.,1.,1.],[3.,4.,5.],[6.,12.,20.]])
    origin=np.asarray(pose[:2]);forward=np.array([math.cos(pose[2]),math.sin(pose[2])]);normal=np.array([-forward[1],forward[0]])
    limit=cfg.route_curvature_limit*settings.curvature_ratio
    for merge in (2*settings.knot_spacing_m,3*settings.knot_spacing_m,4*settings.knot_spacing_m):
        if merge>=length-1.:continue
        end=reference_spline(station+merge);v=reference_spline(station+merge,1);a=reference_spline(station+merge,2)
        direction=v/np.linalg.norm(v);end_normal=np.array([-direction[1],direction[0]])
        end_curvature=float(v[0]*a[1]-v[1]*a[0])/float(np.linalg.norm(v)**3)
        if abs(end_curvature)>cfg.max_curvature:continue
        distance=float(np.linalg.norm(end));t=np.linspace(0.,1.,max(80,int(distance*5)))
        near=reference_spline(station+np.linspace(0.,merge,100))
        def geometry(z):
            l0,l1=distance*z[0],distance*z[1]
            v0=forward*l0;v1=direction*l1;a0=normal*l0*l0*z[2];a1=end_normal*l1*l1*end_curvature
            coef=np.vstack([np.zeros(2),v0,a0/2,np.linalg.solve(matrix,np.array([end-v0-a0/2,v1-v0-a0,a1-a0]))])
            xy=t[:,None]**np.arange(6)@coef
            derivative=t[:,None]**np.arange(5)@(coef[1:]*np.arange(1,6)[:,None])
            acceleration=t[:,None]**np.arange(4)@(coef[2:]*(np.arange(2,6)*np.arange(1,5))[:,None])
            speed=np.maximum(np.linalg.norm(derivative,axis=1),1e-9)
            curvature=(derivative[:,0]*acceleration[:,1]-derivative[:,1]*acceleration[:,0])/speed**3
            yaw=np.unwrap(np.arctan2(derivative[:,1],derivative[:,0]))
            deviation=np.linalg.norm(xy[:,None,:]-near[None,:,:],axis=2).min(axis=1)
            return xy+origin,yaw,curvature,speed,deviation
        def check():
            if time.monotonic()>deadline:raise _FitTimeout
        def constraints(z):
            check();xy,yaw,k,speed,deviation=geometry(z)
            return np.r_[limit-np.abs(k),road.clearance(vehicle_samples(xy,yaw,cfg),yaw).ravel()-settings.road_buffer_m,
                         settings.max_deviation_m-deviation,speed-.1]
        def cost(z):
            check();_,_,k,_,deviation=geometry(z)
            return float(np.mean(deviation**2)+.01*np.mean(k**2))
        sign=math.copysign(1.,float(wrap(math.atan2(direction[1],direction[0])-pose[2])))
        result=minimize(cost,[1.,.6,sign*min(.1,limit)],method='SLSQP',bounds=[(.4,1.8),(.4,1.8),(-limit,limit)],
            constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=settings.max_iterations,ftol=1e-5,eps=1e-5))
        if not np.isfinite(result.x).all() or np.min(constraints(result.x))<-.001:continue
        xy,yaw,_,_,deviation=geometry(result.x)
        tail_s=np.linspace(station+merge,station+length,int(math.ceil((length-merge)/cfg.step))+1)[1:]
        full=np.vstack([xy,reference_spline(tail_s)+origin]);source_stations=np.r_[station+t*merge,tail_s]
        source_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(full,axis=0),axis=1))]
        try:points,angles,s=resample_curve(full,cfg.step)
        except ValueError:continue
        if max(np.max(np.abs(np.gradient(angles,s))),np.max(np.abs(np.diff(angles)/np.diff(s))))>cfg.route_curvature_limit:continue
        if not road.contains(vehicle_samples(points,angles,cfg),angles):continue
        return dict(xy=points,yaw=angles,stations=np.interp(s,source_arc,source_stations),release_station=station+merge,
                    max_deviation_m=float(deviation.max()),iterations=int(result.nit),kind='pose_quintic')
    return None


def fit_turn(reference,pose,road,cfg,progress,horizon,settings,*,initial_offset_m=0.):
    settings.validate()
    if not math.isfinite(initial_offset_m) or abs(initial_offset_m)>settings.max_deviation_m:
        raise ValueError('Invalid turn fit initialization')
    if not settings.enabled or not hasattr(road,'clearance'):return None
    station,lateral,heading,arc=projection(reference,pose,progress,forward_window=12.)
    length=min(horizon+settings.preview_extension_m,float(arc[-1]-station))
    if length<5.:return None
    knots=np.linspace(0.,length,max(5,int(math.ceil(length/settings.knot_spacing_m))+1))
    tangent=np.gradient(reference,axis=0);reference_yaw=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    reference_spline=CubicSpline(arc,reference-np.asarray(pose[:2]),axis=0)
    deadline=time.monotonic()+settings.max_solve_s
    near=np.linspace(station,min(arc[-1],station+2*settings.knot_spacing_m),21)
    v=reference_spline(near,1);a=reference_spline(near,2)
    k=(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(np.linalg.norm(v,axis=1)**3,1e-9)
    if np.max(np.abs(k))>cfg.max_curvature:
        if abs(pose[3])<.5:
            try:
                entry=_entry_turn(reference_spline,station,length,pose,road,cfg,settings,deadline)
                if entry is not None:return entry
            except _FitTimeout:return None
        knots=np.unique(np.r_[knots,np.arange(settings.knot_spacing_m/2,min(length,2*settings.knot_spacing_m),settings.knot_spacing_m/2)])
    direction=reference_spline(station,1);acceleration=reference_spline(station,2)
    heading=math.atan2(direction[1],direction[0]);forward=np.array([math.cos(heading),math.sin(heading)])
    normal0=np.array([-forward[1],forward[0]]);gap=-reference_spline(station)
    lateral=float(gap@normal0);tangent_gap=float(gap@forward);speed=float(np.linalg.norm(direction))
    curvature0=float(direction[0]*acceleration[1]-direction[1]*acceleration[0])/max(speed**3,1e-9)
    slope=speed*(1-lateral*curvature0)*math.tan(float(wrap(pose[2]-heading)))
    if abs(slope)>.8:return None
    variables=np.full(len(knots)-2,initial_offset_m);origin=np.asarray(pose[:2]);limit=cfg.route_curvature_limit*settings.curvature_ratio
    def check_budget():
        if time.monotonic()>deadline:raise _FitTimeout
    for step in (max(cfg.step,.5),cfg.step):
        samples=np.linspace(0.,length,int(math.ceil(length/step))+1)
        def geometry(v,at=None):
            at=samples if at is None else at
            positions=reference_spline(station+at)
            # Preserve the complete entry position, including the small
            # tangential gap introduced by smoothing the polyline reference.
            # Forcing just xy[0] otherwise creates an unfixable first-cell kink.
            u=np.clip(at/min(5.,length/2),0.,1.);fade=1-10*u**3+15*u**4-6*u**5
            positions=positions+tangent_gap*fade[:,None]*forward
            derivative=reference_spline(station+at,1)
            angles=np.unwrap(np.arctan2(derivative[:,1],derivative[:,0]));normal=np.column_stack([-np.sin(angles),np.cos(angles)])
            offsets=CubicSpline(knots,np.r_[lateral,v,0.],bc_type=((1,slope),(1,0.)))(at)
            xy=positions+offsets[:,None]*normal;xy[0]=0.
            ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);s=np.r_[0.,ds.cumsum()]
            yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
            curvature=np.gradient(yaw,np.maximum.accumulate(s+np.arange(len(s))*1e-10))
            return xy+origin,yaw,curvature,offsets
        def constraints(v):
            check_budget()
            xy,yaw,curvature,_=geometry(v)
            margins=road.clearance(vehicle_samples(xy,yaw,cfg,0.),yaw)
            intervals=np.diff(yaw)/np.maximum(np.linalg.norm(np.diff(xy,axis=0),axis=1),1e-9)
            return np.r_[limit-np.abs(curvature),limit-np.abs(intervals),margins.ravel()-settings.road_buffer_m]
        def cost(v):
            check_budget()
            _,_,curvature,offsets=geometry(v)
            return float(np.mean(offsets**2)+.2*np.sum(np.diff(v)**2)+.01*np.sum(np.diff(curvature)**2))
        try:
            result=minimize(cost,variables,method='SLSQP',bounds=[(-settings.max_deviation_m,settings.max_deviation_m)]*len(variables),
                constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=settings.max_iterations,ftol=1e-5,eps=1e-5))
        except _FitTimeout:return None
        variables=result.x
        if not np.isfinite(variables).all():return None
        xy,yaw,curvature,offsets=geometry(variables)
        try:
            if np.min(constraints(variables))<-.001:continue
        except _FitTimeout:return None
        dense=np.linspace(0.,length,int(math.ceil(length/cfg.step))+1)
        points,angles,_,offsets=geometry(variables,dense)
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1);s=np.r_[0.,ds.cumsum()]
        if np.any(ds<1e-5) or ds.max()>1.:continue
        if max(np.max(np.abs(np.gradient(angles,s))),np.max(np.abs(np.diff(angles)/ds)))>cfg.route_curvature_limit:continue
        if not road.contains(vehicle_samples(points,angles,cfg,0.),angles):continue
        # A coarse optimization grid can meet the road buffer while dense
        # controller samples lose it near a seam/rapid curvature transition.
        # Refine on cfg.step before returning such a curve; never spend the
        # configured tracking reserve merely by resampling the proposal.
        if np.min(road.clearance(vehicle_samples(points,angles,cfg,0.),angles))<settings.road_buffer_m-.001:continue
        yaw_delta=abs(float(wrap(angles[0]-pose[2])))
        if yaw_delta>.25:continue
        baseline=np.abs(np.gradient(reference_yaw,arc));turns=arc[(arc>=station)&(arc<=station+length)&(baseline>cfg.max_curvature)]
        release=float(turns[-1]+cfg.front+cfg.step) if len(turns) else station+horizon
        return dict(xy=points,yaw=angles,stations=station+dense,release_station=release,
                    max_deviation_m=float(np.max(np.abs(offsets))),iterations=int(result.nit),kind='lateral_spline')
    return None


def bounded_curvature(xy,yaw,limit):
    """Bound both centered derivatives and every possible cropped endpoint."""
    xy=np.asarray(xy,float);yaw=np.asarray(yaw,float)
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or yaw.shape!=(len(xy),)
            or not np.isfinite(xy).all() or not np.isfinite(yaw).all()):return False
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(ds<1e-5) or ds.max()>1.:return False
    arc=np.r_[0.,np.cumsum(ds)];heading=np.unwrap(yaw)
    if limit>=.20:
        step_k=np.max(np.abs(np.diff(heading)/np.maximum(ds,.24)))
        if arc[-1]>.75:
            s0=np.linspace(0.,arc[-1]-.75,max(len(heading),int(math.ceil(arc[-1]/.12))+1))
            grad_k=np.max(np.abs(np.interp(s0+.75,arc,heading)-np.interp(s0,arc,heading))/.75)
        else:
            span=min(len(heading)-1,max(1,int(round(.75/max(float(np.median(ds)),1e-5)))))
            grad_k=np.max(np.abs((heading[span:]-heading[:-span])/np.maximum(arc[span:]-arc[:-span],1e-5)))
        return bool(grad_k<=limit and step_k<=limit*1.12)
    return bool(max(np.max(np.abs(np.gradient(heading,arc))),np.max(np.abs(np.diff(heading)/ds)))<=limit)


def connector_prefix(connector,reference,arc,pose,station,horizon,cfg):
    """Retain the solved world curve and extend only beyond its C1 join."""
    if not bounded_curvature(connector['xy'],connector['yaw'],cfg.route_curvature_limit):return None
    target=min(float(arc[-1]),station+horizon)
    if target>connector['stations'][-1]+cfg.step:
        start=connector['stations'][-1]
        s=np.linspace(start,target,int(math.ceil((target-start)/cfg.step))+1)[1:]
        tail=np.column_stack([np.interp(s,arc,reference[:,j]) for j in (0,1)])
        reference_yaw=np.unwrap(np.arctan2(np.gradient(reference[:,1]),np.gradient(reference[:,0])))
        tail_yaw=np.unwrap(np.r_[connector['yaw'][-1],np.interp(s,arc,reference_yaw)])[1:]
        join=tail[0]-connector['xy'][-1];join_length=float(np.linalg.norm(join))
        join_heading=math.atan2(join[1],join[0])
        if (join_length<1e-5 or max(abs(float(wrap(join_heading-connector['yaw'][-1]))),
                abs(float(wrap(tail_yaw[0]-join_heading))))>cfg.route_curvature_limit*join_length):return None
        xy=np.vstack([connector['xy'],tail]);yaw=np.r_[connector['yaw'],tail_yaw]
        # The fitted headings are part of the committed world geometry. Never
        # differentiate the whole cache again when a future tail is appended.
        # A bad join remains an unaccepted proposal; leave the cache untouched.
        if not bounded_curvature(xy,yaw,cfg.route_curvature_limit):return None
        connector.update(xy=xy,yaw=yaw,stations=np.r_[connector['stations'],s])
    i=int(np.argmin(np.linalg.norm(connector['xy']-pose[:2],axis=1)))
    end=min(len(connector['xy']),int(np.searchsorted(connector['stations'],target,side='right'))+1)
    begin=max(0,i-1)
    if end-begin<3:return None
    return dict(xy=connector['xy'][begin:end].copy(),yaw=connector['yaw'][begin:end].copy(),offset=0.,
                end_station=float(connector['stations'][end-1]),global_follow=True,turn_connector=connector,retained=True)
