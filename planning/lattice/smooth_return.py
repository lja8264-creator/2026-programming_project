"""Geometry proposals and exact curvature speed bounds for a fixed world return.

The worker has no sensor or motion authority. Every result must pass the
caller's fresh body/road/occupancy checks before it can replace a local path.
"""
import time
from dataclasses import replace
import numpy as np
from scipy.interpolate import CubicSpline
from .world_rejoin import world_rejoin_candidates
from .turn_connector import bounded_curvature
from .lattice_core import vehicle_samples


def curvature_samples(xy,yaw):
    xy=np.asarray(xy,float);yaw=np.unwrap(np.asarray(yaw,float))
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if len(ds)<2 or np.any(ds<1e-5)or not np.isfinite(xy).all()or not np.isfinite(yaw).all():
        raise ValueError('Invalid smooth-return geometry')
    arc=np.r_[0.,np.cumsum(ds)];edge=np.abs(np.diff(yaw)/ds)
    k=np.maximum.reduce([np.abs(np.gradient(yaw,arc)),np.r_[edge,0.],np.r_[0.,edge]])
    return arc,k


def return_speed_limit(path,pose,cruise,cfg,deceleration=1.2):
    arc,k=curvature_samples(path['xy'],path['yaw'])
    xy=np.asarray(path['xy']);v=np.diff(xy,axis=0);ds=np.diff(arc)
    u=np.clip(np.sum((np.asarray(pose[:2])-xy[:-1])*v,axis=1)/ds**2,0.,1.)
    i=int(np.argmin(np.linalg.norm(xy[:-1]+u[:,None]*v-pose[:2],axis=1)))
    station=arc[i]+u[i]*ds[i]
    lat_accel=cfg.return_lateral_acceleration_mps2
    if getattr(cfg,'highway_mode',False):
        lat_accel=max(lat_accel,2.8)
        before=np.maximum(0.,arc-3.);after=np.minimum(arc[-1],arc+3.)
        dxy=np.column_stack([np.interp(after,arc,xy[:,j])-np.interp(before,arc,xy[:,j]) for j in (0,1)])
        k=np.abs(np.gradient(np.unwrap(np.arctan2(dxy[:,1],dxy[:,0])),arc))
    speeds=np.minimum(float(cruise),np.sqrt(lat_accel/np.maximum(k,1e-9)))
    reserve=cfg.front+max(0.,float(pose[3]))*.35
    future=arc>=station-1e-6
    if getattr(cfg,'highway_mode',False):
        span=max(45.,float(path.get('transition_m') or 80.)+12.)
        future=future&(arc<=station+span)
    # Both endpoint curvature bounds apply to the interval containing ego.
    entry=min(speeds[i],speeds[min(i+1,len(speeds)-1)])
    if future.any():entry=min(entry,float(np.min(np.sqrt(speeds[future]**2+2*deceleration*np.maximum(0.,arc[future]-station-reserve)))))
    return min(float(cruise),float(entry))


def curvature_limit(cfg):return cfg.route_curvature_limit*cfg.return_curvature_ratio


def _fit(reference,pose,road,cfg,station,horizon,commitment):
    started=time.monotonic();arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(reference,axis=0),axis=1))]
    spline=CubicSpline(arc,reference,axis=0);prefix=None;prefix_yaw=None;start_k=0.
    if commitment is not None:
        xy=commitment['xy'];yaw=commitment['yaw'];pa,pk=curvature_samples(xy,yaw)
        current=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        anchor=int(np.searchsorted(pa,pa[current]+max(5.,min(10.,pose[3]+5.))))
        if anchor<len(xy)-3:
            prefix=xy[:anchor].copy();prefix_yaw=yaw[:anchor].copy()
            pose=np.r_[xy[anchor],yaw[anchor],pose[3]];start_k=float(np.gradient(np.unwrap(yaw),pa)[anchor])
            delta=np.diff(reference,axis=0);length=np.diff(arc)
            u=np.clip(np.sum((pose[:2]-reference[:-1])*delta,axis=1)/length**2,0.,1.)
            i=int(np.argmin(np.linalg.norm(reference[:-1]+u[:,None]*delta-pose[:2],axis=1)))
            station=float(arc[i]+u[i]*length[i])
    length=min(float(horizon),float(arc[-1]-station))
    if length<8. or road is None:return []
    found=[]
    for window_length in dict.fromkeys((length,min(length,35.))):
        samples=np.r_[np.arange(0.,window_length,cfg.step),window_length]
        raw=np.c_[np.interp(station+samples,arc,reference[:,0]),np.interp(station+samples,arc,reference[:,1])]
        window=dict(station=station,samples=samples,xy=raw);used=set()
        for path in world_rejoin_candidates(spline,window,pose,cfg,start_curvature=start_k):
            elapsed=time.monotonic()-started
            if elapsed>.15 or not found and window_length>35. and elapsed>.07:break
            if path['transition_m']in used:continue
            if prefix is not None:path=dict(path,xy=np.vstack([prefix,path['xy']]),yaw=np.r_[prefix_yaw,path['yaw']])
            if not bounded_curvature(path['xy'],path['yaw'],curvature_limit(cfg)):continue
            if not road.contains(vehicle_samples(path['xy'],path['yaw'],cfg,0.),path['yaw']):continue
            path['smooth_return']=True;path['terminal']=path['end_station']>=arc[-1]-.01
            found.append(path);used.add(path['transition_m'])
            if len(found)>=5:break
        if found:break

    return found


class SmoothReturnJob:
    def __init__(self,executor):
        self.executor=executor;self.future=None;self.retry_at=-float('inf');self.audit={}
    def poll(self,reference,pose,road,cfg,station,horizon,now,commitment=None):
        result=None
        if self.future is not None and self.future.done():
            try:result=self.future.result();self.audit['error']=None
            except Exception as error:result=[];self.audit['error']=str(error)
            self.future=None;self.retry_at=now if result else now+.2
            self.audit.update(completed_at=now,proposals=len(result))
        if result is None and self.future is None and now>=self.retry_at:
            frozen=None if commitment is None else {k:v.copy()if isinstance(v,np.ndarray)else v for k,v in commitment.items()}
            args=(np.array(reference,copy=True),np.array(pose,copy=True),road,replace(cfg),float(station),float(horizon),frozen)
            if self.executor is None:
                result=_fit(*args);self.retry_at=now+.2
            else:self.future=self.executor.submit(_fit,*args)
            self.audit.update(submitted_at=now,pending=self.future is not None)
        return result
    def close(self):
        if self.future is not None:self.future.cancel()
