"""Pose-anchored return proposals across a kink in the sampled route.

Geometry only. The caller must validate the entire body sweep, remembered
blockers, mapped road and ordinary local curvature limit before selection.
"""
import math
import numpy as np
from scipy.interpolate import BPoly
from .lattice_inspection import resample_curve
from .lane_change_transition import transition_length


def world_rejoin_candidates(spline,reference,pose,cfg,*,start_curvature=0.):
    station=reference['station'];samples=reference['samples']
    length=float(samples[-1]);pose=np.asarray(pose,float)
    tail=spline(station+samples)
    # Prefer a speed-sized return (>=3 s, 1.5 m/s^2 lateral) so the curvature
    # speed envelope does not force a crawl; shorter lengths remain fallbacks.
    # Every proposal still passes the caller's curvature/road/body checks.
    try:preferred=transition_length(max(0.,float(pose[3]) if len(pose)>3 else 0.),
                                    float(np.linalg.norm(pose[:2]-tail[0])),float(cfg.transition))
    except ValueError:preferred=float(cfg.transition)
    preferred=min(preferred,32.)
    lengths=sorted({float(cfg.transition),preferred,32.,28.,24.,20.,16.,12.,10.,8.},
                   key=lambda value:(abs(value-preferred),-value))
    # A spline is an interpolation proposal, never permission to leave the
    # route corridor. Reject overshoot before the caller's exact road check.
    route_error=np.linalg.norm(tail-reference['xy'],axis=1)
    forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
    normal=np.array([-forward[1],forward[0]])
    for merge in lengths:
        if merge+cfg.front+cfg.rear>length:continue
        after=samples>=merge
        if not after.any() or np.max(route_error[after])>cfg.step:continue
        end=spline(station+merge);direction=spline(station+merge,1)
        acceleration=spline(station+merge,2)
        if not np.isfinite([*end,*direction,*acceleration]).all():continue
        for scale in (1.,.8,1.2):
            curve=BPoly.from_derivatives([0.,merge],
                [[pose[:2],forward*scale,normal*start_curvature*scale**2],
                 [end,direction*scale,acceleration*scale**2]])
            xy=tail.copy();xy[~after]=curve(samples[~after]);xy[0]=pose[:2]
            try:xy,yaw,_=resample_curve(xy,cfg.step)
            except ValueError:continue
            yield dict(xy=xy,yaw=yaw,offset=0.,global_follow=False,
                end_station=station+length,swept_rejoin=True,world_rejoin=True,
                transition_m=merge,rejoin_start_station=station,
                rejoin_end_station=station+merge,entry_tangent_scale=scale)
