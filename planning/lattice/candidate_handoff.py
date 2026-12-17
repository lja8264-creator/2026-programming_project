"""Geometry ranking for local proposals; clearance is a preference, not a gate."""
import numpy as np
from .candidate_display import observed_outline,line_contact_station


def _point_segment_distance(points,starts,ends):
    delta=ends-starts
    gap=points[:,None,:]-starts[None,:,:]
    fraction=np.clip(np.sum(gap*delta,axis=2)/np.maximum(np.sum(delta*delta,axis=1),1e-30),0.,1.)
    return float(np.linalg.norm(gap-fraction[:,:,None]*delta,axis=2).min())


def line_clearance(xy,objects):
    xy=np.asarray(xy,float);nearest=float('inf')
    for obj in objects:
        polygon=observed_outline(obj)
        if line_contact_station(xy,polygon) is not None:return 0.
        nearest=min(nearest,_point_segment_distance(polygon,xy[:-1],xy[1:]),
            _point_segment_distance(xy,polygon,np.roll(polygon,-1,axis=0)))
    return nearest


def ranked_candidates(paths,preferred,objects,clearance_m):
    def key(p):
        clearance=line_clearance(p['xy'],objects) if clearance_m>0 else float('inf')
        p['line_clearance_m']=clearance if np.isfinite(clearance) else None
        return (clearance+1e-9<clearance_m,abs(p['offset_m']-preferred),-min(clearance,clearance_m),p['index'])
    return sorted(paths,key=key)
