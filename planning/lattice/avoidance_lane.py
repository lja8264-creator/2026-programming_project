"""Map-based completion test shared by avoidance commitment and replanning."""
import math
import numpy as np
from .planner_core import wrap
from .lattice_core import projection


def completed_lane_change(rows,reference,pose,allowed):
    """Require a permitted neighbor and actual lane-center/heading alignment."""
    try:_,lateral,_,_=projection(reference,np.asarray(pose))
    except ValueError:return None
    if abs(lateral)<1.5:return None
    def match(row):
        xy=np.asarray(row['points'],float)[:,:2];v=np.diff(xy,axis=0)
        lengths=np.linalg.norm(v,axis=1);good=lengths>1e-6
        a=xy[:-1][good];v=v[good];lengths=lengths[good]
        if not len(v):return None
        t=np.clip(np.sum((pose[:2]-a)*v,axis=1)/lengths**2,0.,1.)
        d=np.linalg.norm(a+t[:,None]*v-pose[:2],axis=1)
        angles=np.abs(wrap(np.arctan2(v[:,1],v[:,0])-pose[2]))
        d[angles>math.radians(8.)]=np.inf;i=int(np.argmin(d))
        return float(d[i])
    near=[]
    for key in allowed:
        row=rows[key]
        if row.get('lazy_init')or row.get('opp_traffic'):continue
        distance=match(row)
        if distance is not None and distance<=.45:near.append((distance,key))
    if not near:return None
    _,target=min(near)
    permitted=any(row.get('can_move_'+side+'_lane')and
        row.get(side+'_lane_change_dst_link_idx')==target
        for key,row in rows.items()if key in allowed and key!=target
        for side in ('left','right'))
    return target if permitted else None

