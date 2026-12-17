"""Receding merge speed forecast using the existing geometry and acceleration limits."""
import math
import numpy as np


def speed_envelope(path,cfg,cruise,fast=False):
    xy=np.asarray(path['xy'],float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    if (len(arc)<3 or not np.isfinite(xy).all()or np.any(np.diff(arc)<=1e-6)
            or not math.isfinite(cruise)or not 0<cruise<=110./3.6):raise ValueError('INVALID_MERGE_SPEED_GEOMETRY')
    before=np.maximum(0.,arc-1.5);after=np.minimum(arc[-1],arc+1.5)
    delta=np.c_[np.interp(after,arc,xy[:,0])-np.interp(before,arc,xy[:,0]),
                np.interp(after,arc,xy[:,1])-np.interp(before,arc,xy[:,1])]
    curvature=np.abs(np.gradient(np.unwrap(np.arctan2(delta[:,1],delta[:,0])),arc))
    caps=np.minimum(cruise,np.sqrt(3.6/np.maximum(curvature,1e-6)))
    # The complete path has a finite destination or an actual checked end.
    # Keep its braking reserve; a future straight is never unbounded cruise.
    deceleration=1.8 if fast else 1.5;terminal=bool(path.get('terminal'))
    reserve=0. if terminal or fast else cfg.front
    delay=0. if fast else deceleration*(.5 if terminal else .85)
    caps=np.minimum(caps,np.maximum(0.,np.sqrt(delay*delay+2*deceleration*
        np.maximum(0.,arc[-1]-arc-reserve))-delay))
    for i in range(len(caps)-2,-1,-1):
        caps[i]=min(caps[i],math.sqrt(caps[i+1]**2+2*deceleration*(arc[i+1]-arc[i])))
    caps=np.minimum(caps,np.interp(np.minimum(arc[-1],arc+cfg.front),arc,caps))
    return arc,caps


def planned_arrival_times(arc,caps,speed,target,horizon,deceleration,lead=None,gap_m=3.,fast=False):
    """Apply the present command first, then recompute the same tail speed cap.

    This models the next merge-planner updates after a short lateral bend;
    it does not hold that bend's current scalar target on the whole straight.
    """
    times=[0.];positions=[0.];v=max(0.,float(speed));dt=.05
    sim_horizon=max(float(horizon),10.)
    while times[-1]<sim_horizon+.1:
        t=times[-1];s=positions[-1];desired=float(np.interp(s,arc,caps))
        if not fast and t<.5:desired=min(desired,target)
        if lead is not None:
            distance=lead[0]+lead[1]*t-s
            desired=min(desired,max(0.,min(lead[1]+.7*(distance-gap_m),
                lead[1]+math.sqrt(4*max(0.,distance-gap_m)))))
        new=max(0.,v+max(-deceleration*dt,min((2. if fast else 1.8)*dt,desired-v)))
        positions.append(min(float(arc[-1]),s+(v+new)*.5*dt));times.append(t+dt);v=new
    positions=np.asarray(positions);times=np.asarray(times)
    unique=np.r_[True,np.diff(positions)>1e-9]
    if unique.sum()<2:return np.where(arc<=0.,0.,horizon+1.+arc/.3)
    return np.where(arc<=positions[-1],np.interp(arc,positions[unique],times[unique]),
        times[-1]+np.maximum(0.,arc-positions[-1])/max(v,1.))
