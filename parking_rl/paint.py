"""Finite-width map paint strips for reward checks, independent of solid obstacles."""
import math
import numpy as np
from .geometry import rectangle,rotation


def entrance_segment(bay):
    if 'polygon' in bay and 'entrance_edge' in bay:
        polygon=np.asarray(bay['polygon'],float);edge=int(bay['entrance_edge'])
        if edge not in range(len(polygon)):raise ValueError('Invalid target entrance edge')
        return polygon[edge],polygon[(edge+1)%len(polygon)]
    center=np.array([bay['x'],bay['y']]);turn=rotation(bay['yaw'])
    return tuple(center+turn@np.array([bay['depth']/2,y]) for y in (-bay['width']/2,bay['width']/2))


def remove_opening(a,b,opening,tolerance):
    """Clip ONLY collinear overlap; a long shared line retains its other portions."""
    if opening is None:return [(a,b)]
    c,d=opening;direction=d-c;length=np.linalg.norm(direction)
    if length<=1e-9:raise ValueError('Degenerate target entrance')
    normal=np.array([-direction[1],direction[0]])/length
    if max(abs((a-c)@normal),abs((b-c)@normal))>tolerance:return [(a,b)]
    segment=b-a;squared=segment@segment
    t=sorted(((c-a)@segment/squared,(d-a)@segment/squared))
    lo=max(0.,t[0]);hi=min(1.,t[1])
    if hi<=lo:return [(a,b)]
    result=[]
    if lo>1e-9:result.append((a,a+lo*segment))
    if hi<1-1e-9:result.append((a+hi*segment,b))
    return result


class PaintLines:
    def __init__(self,config,bay):
        rule=config.get('line_rules',{});reward=config['reward']
        for key in ('line_contact','line_entry'):
            weight=float(reward.get(key,0.))
            if not math.isfinite(weight) or weight>0:raise ValueError(f'{key} must be finite and nonpositive')
        enabled=bool(rule.get('enabled',False))
        self.polygons=np.empty((0,4,2));self.ids=np.empty(0,dtype=int)
        if not enabled:return
        opening=entrance_segment(bay) if rule.get('exclude_target_entrance',True) else None
        tolerance=float(rule.get('entrance_tolerance_m',.08))
        if not math.isfinite(tolerance) or tolerance<0:raise ValueError('Invalid entrance tolerance')
        kinds=set(rule.get('kinds',['parking_paint']));polygons=[];ids=[]
        for index,line in enumerate(config['layout'].get('paint_lines',[])):
            if line['kind'] not in kinds:continue
            points=np.asarray(line['points'],float);width=float(line['width'])
            if points.shape!=(2,2) or not np.isfinite(points).all() or not math.isfinite(width) or width<=0:
                raise ValueError(f'Invalid paint segment {index}')
            a,b=points
            if np.linalg.norm(b-a)<=1e-9:raise ValueError(f'Degenerate paint segment {index}')
            for start,end in remove_opening(a,b,opening,tolerance):
                vector=end-start;length=np.linalg.norm(vector);mid=(start+end)/2
                polygons.append(rectangle(*mid,math.atan2(vector[1],vector[0]),length/2,length/2,width));ids.append(index)
        if polygons:
            self.polygons=np.array(polygons);self.ids=np.array(ids)
        self.lower=self.polygons.min(1);self.upper=self.polygons.max(1)
        edges=self.polygons[:,1:3]-self.polygons[:,:2]
        self.axes=edges/np.linalg.norm(edges,axis=2,keepdims=True)

    def contact_ids(self,body,padding=0.):
        if not len(self.ids):return []
        # Most map lines are far away: broad phase before vectorized rectangle SAT.
        nearby=np.all((self.upper>=body.min(0)-padding)&(self.lower<=body.max(0)+padding),axis=1)
        indices=np.flatnonzero(nearby)
        if not len(indices):return []
        body_edges=body[1:3]-body[:2];body_axes=body_edges/np.linalg.norm(body_edges,axis=1,keepdims=True)
        axes=np.concatenate((self.axes[indices],np.broadcast_to(body_axes,(len(indices),2,2))),axis=1)
        left=np.einsum('kj,nij->nik',body,axes)
        right=np.einsum('nkj,nij->nik',self.polygons[indices],axes)
        separated=(left.max(2)+padding<right.min(2))|(right.max(2)+padding<left.min(2))
        return np.unique(self.ids[indices[~separated.any(1)]]).tolist()
