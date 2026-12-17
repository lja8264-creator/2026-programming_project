"""Present occupancy of each candidate's newly swept area, independent of ego risk.

Pure map-frame metres/radians. Only manual inspection uses this policy; command
supervision keeps the original full-body collision checks, including the start.
"""
import math
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from morai_common.collision import collision_obstacles,collision_mask
from morai_common.continuous_collision import prepare_static_obstacles,_sweep_distances2,_matching_polygon
from .fast_hull import hull_indices


def occupied_polygon(ob):
    size=np.asarray(ob['size'],float)[:2]
    angle=float(ob['yaw']);c,s=math.cos(angle),math.sin(angle)
    axes=np.array([[c,-s],[s,c]])
    padding=max(0.,float(ob.get('extra_padding',0.)))
    if ob.get('polygon') is None:
        half=np.maximum(size/2+padding,.15)
        return np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*half@axes.T+np.asarray(ob['center'])[:2]
    poly=np.asarray(ob['polygon'],float)
    padding+=max(0.,.15-float(size.min())/2)
    if padding>0:
        # Circumscribed buffer: never shrink the uncertainty used by the shared
        # SAT. Axis-aligned padding is exact; other directions overbound <2%.
        angles=np.arange(16)*math.pi/8+math.pi/16
        offsets=padding/math.cos(math.pi/16)*np.column_stack([np.cos(angles),np.sin(angles)])
        poly=(poly[:,None,:]+offsets[None,:,:]).reshape(-1,2)
    try:return poly[hull_indices(poly)]
    except QhullError:
        half=np.maximum(size/2+padding,.15)
        return np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*half@axes.T+np.asarray(ob['center'])[:2]


def clip_outside(poly,axis,limit,sign):
    """Convex Sutherland-Hodgman clipping by one exterior half-plane."""
    result=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        da=sign*(a[axis]-limit);db=sign*(b[axis]-limit)
        inside_a=da>=0.;inside_b=db>=0.
        if inside_a:result.append(a)
        if inside_a!=inside_b:result.append(a+(b-a)*(da/(da-db)))
    result=np.asarray(result,float)
    if len(result)<3:return None
    relative=result-result[0]
    area=abs(np.sum(relative[:,0]*np.roll(relative[:,1],-1)-relative[:,1]*np.roll(relative[:,0],-1)))/2
    return result if area>1e-9 else None


_DYADIC_U=np.linspace(0.,1.,17)
_CORNER_X=np.array([1.,1.,-1.,-1.])
_CORNER_Y=np.array([1.,-1.,-1.,1.])


def _rect_corners(pts,angs,front,rear,width):
    forward=np.column_stack((np.cos(angs),np.sin(angs)))
    left=np.column_stack((-forward[:,1],forward[:,0]))
    long_ext=np.array([front,front,-rear,-rear])
    lat_ext=np.array([width,-width,-width,width])
    return pts[:,None,:]+forward[:,None,:]*long_ext[None,:,None]+left[:,None,:]*lat_ext[None,:,None]


def _batched_pose_hits(pts,angs,cache,pad,front,rear,width):
    corners=_rect_corners(pts,angs,front,rear,width)
    lo=corners.min(axis=1);hi=corners.max(axis=1)
    near=np.flatnonzero((hi[:,0]+pad>=cache.lo[0])&(lo[:,0]-pad<=cache.hi[0])
                        &(hi[:,1]+pad>=cache.lo[1])&(lo[:,1]-pad<=cache.hi[1]))
    if not len(near):return False
    if len(cache.convex)>1:
        ext=(corners[near]-cache.origin)@cache.axes.T
        keep=np.all((ext.max(axis=1)+pad>=cache.projection_lo)&(ext.min(axis=1)-pad<=cache.projection_hi),axis=1)
        near=near[keep]
    if not len(near):return False
    swept=np.concatenate((corners[near],corners[near]),axis=1)
    thresh2=pad*pad+1e-18
    return bool(np.any(_sweep_distances2(swept,cache.convex,max_distance2=thresh2)<=thresh2))


def _batched_segment_mask(t0,t1,a,delta,aa,d_yaw,cache,pad,front,rear,width,radius):
    p0=a[None,:]+t0[:,None]*delta[None,:];p1=a[None,:]+t1[:,None]*delta[None,:]
    a0=aa+t0*d_yaw;a1=aa+t1*d_yaw
    c0=_rect_corners(p0,a0,front,rear,width);c1=_rect_corners(p1,a1,front,rear,width)
    dy=np.abs((a1-a0+math.pi)%(2*math.pi)-math.pi)
    chord=np.linalg.norm(p1-p0,axis=1)
    clearance=radius*(1.-np.cos(dy/2.))+.5*chord*np.tan(dy/4.)+pad
    lo=np.minimum(c0.min(axis=1),c1.min(axis=1));hi=np.maximum(c0.max(axis=1),c1.max(axis=1))
    near=np.flatnonzero((hi[:,0]+clearance>=cache.lo[0])&(lo[:,0]-clearance<=cache.hi[0])
                        &(hi[:,1]+clearance>=cache.lo[1])&(lo[:,1]-clearance<=cache.hi[1]))
    out=np.zeros(len(t0),bool)
    if not len(near):return out
    if len(cache.convex)>1:
        endpoints=np.concatenate((c0[near],c1[near]),axis=1)-cache.origin
        ext=endpoints@cache.axes.T
        keep=np.all((ext.max(axis=1)+clearance[near,None]>=cache.projection_lo)
                    &(ext.min(axis=1)-clearance[near,None]<=cache.projection_hi),axis=1)
        near=near[keep]
    if not len(near):return out
    swept=np.concatenate((c0[near],c1[near]),axis=1)
    thresh2=clearance[near]**2+1e-18
    dists=_sweep_distances2(swept,cache.convex,max_distance2=thresh2)
    out[near[dists<=thresh2]]=True
    return out


def _first_interval_hits(a,b,aa,bb,fragments,cfg,skip_mask=None):
    """Exact depth-20 dyadic subdivision of the first segment, vectorized."""
    out=np.zeros(len(fragments),bool)
    check_idx=np.arange(len(fragments)) if skip_mask is None else np.flatnonzero(~skip_mask)
    if not len(check_idx):return out
    sub_frags=[fragments[i] for i in check_idx]
    a=np.asarray(a,float);b=np.asarray(b,float)
    aa=float(aa);bb=float(bb)
    d_yaw=float((bb-aa+math.pi)%(2*math.pi)-math.pi)
    _,active_mask=collision_mask(np.asarray([a,b]),np.asarray([aa,bb]),sub_frags,cfg,return_obstacles=True)
    if not active_mask.any():return out
    rem_idx=check_idx[np.flatnonzero(active_mask)]
    rem_frags=[fragments[i] for i in rem_idx]
    ep_hits=(collision_mask(a[None],np.asarray([aa]),rem_frags,cfg,return_obstacles=True)[1]
             |collision_mask(b[None],np.asarray([bb]),rem_frags,cfg,return_obstacles=True)[1])
    for local_i in np.flatnonzero(ep_hits):out[rem_idx[local_i]]=True
    unresolved=[int(rem_idx[k]) for k in np.flatnonzero(~ep_hits)]
    if not unresolved:return out
    delta=b-a
    front=cfg.front+cfg.margin;rear=cfg.rear+cfg.margin;width=cfg.half_width+cfg.margin
    radius=math.hypot(max(front,rear),width)
    for j in unresolved:
        ob=fragments[j]
        cache=_matching_polygon(ob)
        if cache is None:
            ob=prepare_static_obstacles([ob])[0];cache=_matching_polygon(ob)
        pad=max(0.,.15-float(np.min(ob['size'][:2]))/2)+max(0.,float(ob.get('extra_padding',0.)))
        t0_arr=np.array([0.]);t1_arr=np.array([1.])
        hit=False
        for level in range(5):
            grid=t0_arr[:,None]+(t1_arr-t0_arr)[:,None]*_DYADIC_U[None,:]
            s0=grid[:,:-1].ravel();s1=grid[:,1:].ravel()
            seg_mask=_batched_segment_mask(s0,s1,a,delta,aa,d_yaw,cache,pad,front,rear,width,radius)
            if not seg_mask.any():break
            if level==4:
                hit=True;break
            bad=np.flatnonzero(seg_mask)
            ep_ts=np.unique(np.r_[s0[bad],s1[bad]])
            ep_ts=ep_ts[(ep_ts>0.)&(ep_ts<1.)]
            if len(ep_ts) and _batched_pose_hits(a[None,:]+ep_ts[:,None]*delta[None,:],aa+ep_ts*d_yaw,cache,pad,front,rear,width):
                hit=True;break
            t0_arr=s0[bad];t1_arr=s1[bad]
        out[j]=hit
    return out


def prepare_candidate_collision_context(pose,objects,cfg):
    """Precompute pose-invariant initial-footprint clipping when sweep is exact."""
    if not getattr(cfg,'continuous_polygon_sweep',False) or any(o.get('polygon') is None for o in objects):
        return None
    prepared_objects=prepare_static_obstacles(objects)
    initial=collision_obstacles(np.asarray(pose)[None,:2],np.asarray(pose)[None,2],prepared_objects,cfg)
    untouched=np.flatnonzero(~initial)
    untouched_objects=[prepared_objects[i] for i in untouched]
    fragments=[];owners=[]
    if initial.any():
        c,s=math.cos(pose[2]),math.sin(pose[2]);axes=np.array([[c,-s],[s,c]])
        origin=np.asarray(pose)[:2];padding=cfg.margin
        boundaries=((0,cfg.front+padding,1.),(0,-cfg.rear-padding,-1.),
                    (1,cfg.half_width+padding,1.),(1,-cfg.half_width-padding,-1.))
        for index in np.flatnonzero(initial):
            ob=prepared_objects[index];poly=(occupied_polygon(ob)-origin)@axes
            for axis,limit,sign in boundaries:
                piece=clip_outside(poly,axis,limit+sign*1e-6,sign)
                if piece is None:continue
                world=piece@axes.T+origin;lo=world.min(axis=0);hi=world.max(axis=0)
                fragments.append(dict(center=np.r_[(lo+hi)/2,ob['center'][2]],
                    size=np.r_[np.maximum(hi-lo,.3),ob['size'][2]],yaw=0.,polygon=world))
                owners.append(int(index))
        if fragments:
            fragments=prepare_static_obstacles(fragments)
    return dict(initial=initial,untouched=untouched,untouched_objects=untouched_objects,
                fragments=fragments,owners=owners,n_objects=len(objects))


def candidate_obstacle_hits(xy,yaw,pose,objects,cfg,return_mask=False,*,prepared_context=None):
    """Return (new swept hits, current-footprint hits) by ORIGINAL object index.

    For an initially touching object, retain every part outside the current
    padded body and test it against this candidate. Never drop the whole object
    or skip a fixed number of forward metres. Leaving a rear overlap can be
    clear; entering more of a front obstacle still blocks the candidate.
    """
    precise=getattr(cfg,'continuous_polygon_sweep',False)
    if prepared_context is not None and precise:
        initial=prepared_context['initial']
        untouched=prepared_context['untouched']
        untouched_objects=prepared_context['untouched_objects']
        fragments=prepared_context['fragments']
        owners=prepared_context['owners']
        hits=np.zeros(prepared_context['n_objects'],bool)
    else:
        initial=collision_obstacles(np.asarray(pose)[None,:2],np.asarray(pose)[None,2],objects,cfg)
        hits=np.zeros(len(objects),bool)
        untouched=np.flatnonzero(~initial)
        untouched_objects=[objects[i] for i in untouched]
        fragments=None;owners=None
    samples=np.zeros(len(xy),bool)
    if len(untouched):samples,hits[untouched]=collision_mask(xy,yaw,untouched_objects,cfg,return_obstacles=True)
    if not initial.any():return (hits,initial,samples) if return_mask else (hits,initial)
    if fragments is None:
        c,s=math.cos(pose[2]),math.sin(pose[2]);axes=np.array([[c,-s],[s,c]])
        origin=np.asarray(pose)[:2];padding=cfg.margin+(0. if precise else cfg.step)
        boundaries=((0,cfg.front+padding,1.),(0,-cfg.rear-padding,-1.),
                    (1,cfg.half_width+padding,1.),(1,-cfg.half_width-padding,-1.))
        fragments=[];owners=[]
        for index in np.flatnonzero(initial):
            ob=objects[index];poly=(occupied_polygon(ob)-origin)@axes
            for axis,limit,sign in boundaries:
                # Shared boundaries have no newly occupied area. Avoid inclusive
                # SAT treating tangency to the old side edge as a new collision.
                piece=clip_outside(poly,axis,limit+sign*1e-6,sign)
                if piece is None:continue
                world=piece@axes.T+origin;lo=world.min(axis=0);hi=world.max(axis=0)
                # Padding is baked into the polygon. A >=0.3m broad-phase extent
                # avoids the shared thin-object buffer expanding a clipped fragment
                # back into the already occupied initial body. SAT uses exact poly.
                fragments.append(dict(center=np.r_[(lo+hi)/2,ob['center'][2]],
                    size=np.r_[np.maximum(hi-lo,.3),ob['size'][2]],yaw=0.,polygon=world))
                owners.append(index)
        if precise and fragments:
            fragments=prepare_static_obstacles(fragments)
    if fragments and len(xy)>1:
        begin=0 if precise else 1
        checked_xy=np.asarray(xy)[begin:];checked_yaw=np.asarray(yaw)[begin:]
        if precise:
            checked_yaw=checked_yaw.copy()
            if np.linalg.norm(checked_xy[0]-np.asarray(pose)[:2])<=1e-7:checked_yaw[0]=pose[2]
            mask,touched=collision_mask(checked_xy[1:],checked_yaw[1:],fragments,cfg,return_obstacles=True)
            samples[1:]|=mask
            for i in np.flatnonzero(touched):hits[owners[i]]=True
            skip=np.array([bool(samples[0] and hits[owners[k]]) for k in range(len(fragments))],bool)
            first_hits=_first_interval_hits(checked_xy[0],checked_xy[1],checked_yaw[0],checked_yaw[1],fragments,cfg,skip_mask=skip)
            if first_hits.any():
                samples[0]=True;touched|=first_hits
                for i in np.flatnonzero(first_hits):hits[owners[i]]=True
        else:
            mask,touched=collision_mask(checked_xy,checked_yaw,fragments,cfg,return_obstacles=True)
            samples[begin:]|=mask
        for i in np.flatnonzero(touched):hits[owners[i]]=True
    return (hits,initial,samples) if return_mask else (hits,initial)
