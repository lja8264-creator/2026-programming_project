"""Continuous, bounded body sweeps against static observed convex polygons.

The vehicle's policy margin and obstacle measurement/minimum-width padding are
preserved. A sample interval is covered geometrically instead of adding its
length to every vehicle axis. Dynamic observations use the caller's legacy
prediction model and must not be passed to this static-only implementation.
"""
import math
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class _PreparedPolygon:
    source: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    convex: np.ndarray
    axes: np.ndarray
    origin: np.ndarray
    projection_lo: np.ndarray
    projection_hi: np.ndarray


def _prepare_polygon_entry(polygon):
    polygon=np.array(polygon,dtype=float,copy=True)
    if polygon.ndim!=2 or polygon.shape[1]!=2 or not len(polygon) or not np.isfinite(polygon).all():
        raise ValueError('Invalid observed polygon')
    convex=_convex_polygon(polygon) if len(polygon)>1 else polygon
    edges=np.roll(convex,-1,axis=0)-convex
    axes=np.column_stack((-edges[:,1],edges[:,0]));lengths=np.linalg.norm(axes,axis=1)
    axes=axes[lengths>0.]/lengths[lengths>0.,None]
    origin=convex.mean(axis=0);projection=(convex-origin)@axes.T
    lo=polygon.min(axis=0);hi=polygon.max(axis=0)
    projection_lo=projection.min(axis=0);projection_hi=projection.max(axis=0)
    for array in (polygon,convex,axes,origin,lo,hi,projection_lo,projection_hi):array.flags.writeable=False
    return polygon,_PreparedPolygon(polygon,lo,hi,convex,axes,origin,projection_lo,projection_hi)


def prepare_static_obstacles(obstacles):
    """Snapshot-local immutable polygon geometry, never cached collision proof."""
    result=[]
    for obstacle in obstacles:
        if obstacle.get('polygon') is None:
            result.append(obstacle);continue
        cached=_matching_polygon(obstacle)
        if cached is not None:
            result.append(obstacle);continue
        polygon,cache=_prepare_polygon_entry(obstacle['polygon'])
        result.append(dict(obstacle,polygon=polygon,_sweep_polygon=cache))
    return result


def _matching_polygon(obstacle):
    cached=obstacle.get('_sweep_polygon')
    if (isinstance(cached,_PreparedPolygon) and obstacle.get('polygon') is cached.source
            and not cached.source.flags.writeable):return cached
    return None


def _hull(points):
    points=np.asarray(points,float)
    order=np.lexsort((points[:,1],points[:,0]));ordered=points[order]
    ordered=ordered[np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]]
    if len(ordered)<=2:return ordered
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for point in ordered:
        while len(lower)>=2 and cross(lower[-2],lower[-1],point)<=0:lower.pop()
        lower.append(point)
    for point in ordered[::-1]:
        while len(upper)>=2 and cross(upper[-2],upper[-1],point)<=0:upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1]+upper[:-1])


def _convex_polygon(points):
    # Zero-length edges hide every turn when each vertex is repeated. Remove
    # consecutive duplicates (including a repeated closing vertex) before the
    # winding check, so a self-intersecting star cannot masquerade as convex.
    points=points[np.r_[True,np.any(points[1:]!=points[:-1],axis=1)]]
    if len(points)>1 and np.array_equal(points[0],points[-1]):points=points[:-1]
    if len(points)<3:return points
    edge=np.roll(points,-1,axis=0)-points
    following=np.roll(edge,-1,axis=0)
    cross=edge[:,0]*following[:,1]-edge[:,1]*following[:,0]
    # Consistent local turns alone also describe star polygons. One winding
    # is required before accepting an already-ordered convex observation.
    turn=float(np.sum(np.arctan2(cross,np.sum(edge*following,axis=1))))
    if (np.all(cross>=0.) or np.all(cross<=0.)) and abs(turn)<=2*math.pi+1e-10:return points
    return _hull(points)


def _vertex_edge_distance2(vertices,polygon):
    if len(polygon)==1:return float(np.min(np.sum((vertices-polygon[0])**2,axis=1)))
    edge=np.roll(polygon,-1,axis=0)-polygon
    norm=np.sum(edge*edge,axis=1);good=norm>0.
    edge=edge[good];start=polygon[good];norm=norm[good]
    delta=vertices[:,None,:]-start[None,:,:]
    fraction=np.clip(np.einsum('nmi,mi->nm',delta,edge)/norm[None,:],0.,1.)
    residual=delta-fraction[:,:,None]*edge[None,:,:]
    return float(np.min(np.sum(residual*residual,axis=2)))


def _distance2(a,b):
    """Exact convex polygon distance, including touching/degenerate support."""
    edges=np.concatenate((np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b))
    axes=np.column_stack((-edges[:,1],edges[:,0]));axes=axes[np.any(axes!=0.,axis=1)]
    if len(axes):
        pa=a@axes.T;pb=b@axes.T
        separated=(pa.max(axis=0)<pb.min(axis=0))|(pb.max(axis=0)<pa.min(axis=0))
        if not separated.any():return 0.
    return min(_vertex_edge_distance2(a,b),_vertex_edge_distance2(b,a))


_PAIR_A,_PAIR_B=np.triu_indices(8,1)


def _sweep_distances2(points,polygon,max_distance2=None):
    """Batch exact distances to hulls of eight points without Python hulls.

    Every hull edge is among the 28 point pairs. Additional chords lie inside
    the hull, so they cannot reduce an outside polygon's distance below its
    true hull distance. Their normal axes are also valid separating axes.
    """
    origin=polygon.mean(axis=0);points=points-origin;polygon=polygon-origin
    other_edge=np.roll(polygon,-1,axis=0)-polygon
    other_axes=np.column_stack((-other_edge[:,1],other_edge[:,0]))
    other_norm2=np.sum(other_edge*other_edge,axis=1)
    a_oth=points@other_axes.T;b_oth=polygon@other_axes.T
    gap_oth=np.maximum(a_oth.min(axis=1)-b_oth.max(axis=0),b_oth.min(axis=0)-a_oth.max(axis=1))
    separated=np.any(gap_oth>0.,axis=1)
    far=np.zeros(len(points),bool)
    if max_distance2 is not None:
        limit2=(np.asarray(max_distance2,float)+1e-12)*(1.+1e-9)
        if limit2.ndim==0:limit2=np.full(len(points),float(limit2))
        pos_oth=np.maximum(0.,gap_oth)
        far|=np.any(pos_oth*pos_oth>limit2[:,None]*other_norm2[None,:],axis=1)
    active=np.flatnonzero(~far)
    distances=np.zeros(len(points))
    if far.any():
        distances[far]=np.inf
    if not len(active):return distances
    p_act=points[active]
    start=p_act[:,_PAIR_A];edge=p_act[:,_PAIR_B]-start
    axes=np.stack((-edge[:,:,1],edge[:,:,0]),axis=2)
    a=np.einsum('npd,nkd->npk',p_act,axes);b=np.einsum('md,nkd->nmk',polygon,axes)
    gap_ch=np.maximum(a.min(axis=1)-b.max(axis=1),b.min(axis=1)-a.max(axis=1))
    sep_act=separated[active]|np.any(gap_ch>0.,axis=1)
    if max_distance2 is not None:
        ch_norm2=np.sum(edge*edge,axis=2)
        pos_ch=np.maximum(0.,gap_ch)
        far_ch=np.any(pos_ch*pos_ch>limit2[active,None]*ch_norm2,axis=1)
        distances[active[far_ch]]=np.inf
        keep_local=np.flatnonzero(sep_act&~far_ch)
    else:
        keep_local=np.flatnonzero(sep_act)
    if not len(keep_local):return distances
    p=p_act[keep_local];sel_global=active[keep_local]
    # Endpoint vertices to measured polygon edges.
    delta=p[:,:,None,:]-polygon[None,None,:,:]
    projection=np.einsum('npmd,md->npm',delta,other_edge)
    fraction=np.divide(projection,other_norm2[None,None,:],out=np.zeros_like(projection),where=other_norm2[None,None,:]>0.)
    residual=delta-np.clip(fraction,0.,1.)[:,:,:,None]*other_edge[None,None,:,:]
    first=np.min(np.sum(residual*residual,axis=3),axis=(1,2))
    # Measured vertices to all potential hull edges (including harmless chords).
    st_k=start[keep_local];ed_k=edge[keep_local]
    delta=polygon[None,:,None,:]-st_k[:,None,:,:]
    norm=np.sum(ed_k*ed_k,axis=2)
    projection=np.einsum('nmkd,nkd->nmk',delta,ed_k)
    fraction=np.divide(projection,norm[:,None,:],out=np.zeros_like(projection),where=norm[:,None,:]>0.)
    residual=delta-np.clip(fraction,0.,1.)[:,:,:,None]*ed_k[:,None,:,:]
    second=np.min(np.sum(residual*residual,axis=3),axis=(1,2))
    distances[sel_global]=np.minimum(first,second)
    return distances


def continuous_collision_mask(xy,yaw,obstacles,cfg,return_obstacles=False):
    """Return per-pose hits; segment i→i+1 is charged to its earlier pose i.

    Endpoint-corner hulls contain all linearly interpolated corner chords.
    Rotation adds at most R*(1-cos(|delta_yaw|/2)); an axle following a circular
    arc adds chord/2*tan(|delta_yaw|/4). Both use the shortest yaw interval,
    bounded by pi. This also covers a linear axle interpolation conservatively.
    """
    xy=np.asarray(xy,float);yaw=np.asarray(yaw,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or yaw.shape!=(len(xy),) or not np.isfinite(xy).all() or not np.isfinite(yaw).all():
        raise ValueError('Invalid continuous trajectory')
    result=np.zeros(len(xy),bool);hits=np.zeros(len(obstacles),bool)
    if not len(xy) or not obstacles:return (result,hits) if return_obstacles else result
    forward=np.column_stack((np.cos(yaw),np.sin(yaw)));left=np.column_stack((-forward[:,1],forward[:,0]))
    front=cfg.front+cfg.margin;rear=cfg.rear+cfg.margin;width=cfg.half_width+cfg.margin
    corners=xy[:,None,:]+forward[:,None,:]*np.array([front,front,-rear,-rear])[None,:,None]
    corners+=left[:,None,:]*np.array([width,-width,-width,width])[None,:,None]
    following=np.r_[np.arange(1,len(xy)),len(xy)-1]
    delta=np.abs((yaw[following]-yaw+math.pi)%(2*math.pi)-math.pi)
    radius=math.hypot(max(front,rear),width)
    chord=np.linalg.norm(xy[following]-xy,axis=1)
    bound=radius*(1.-np.cos(delta/2.))+.5*chord*np.tan(delta/4.)
    lo=np.minimum(corners.min(axis=1),corners[following].min(axis=1))
    hi=np.maximum(corners.max(axis=1),corners[following].max(axis=1))
    swept=np.concatenate((corners,corners[following]),axis=1)
    prepared=[]
    for obstacle in obstacles:
        if (obstacle.get('polygon') is None or np.linalg.norm(obstacle.get('velocity',[0.,0.]))!=0.
                or float(obstacle.get('velocity_uncertainty',0.))!=0. or float(obstacle.get('turn_rate',0.))!=0.):
            raise ValueError('Continuous polygon sweep requires static observed polygons')
        polygon=np.asarray(obstacle['polygon'],float)
        if polygon.ndim!=2 or polygon.shape[1]!=2 or not len(polygon) or not np.isfinite(polygon).all():
            raise ValueError('Invalid observed polygon')
        padding=max(0.,.15-float(np.min(obstacle['size'][:2]))/2)+max(0.,obstacle.get('extra_padding',0.))
        prepared.append((polygon,padding,_matching_polygon(obstacle)))
    # The same original AABB tests, batched across all observations. Only this
    # broad phase is shared; every surviving pair retains the exact original
    # polygon axes and hull-distance proof below.
    poly_lo=np.asarray([cache.lo if cache is not None else p.min(axis=0) for p,_,cache in prepared])
    poly_hi=np.asarray([cache.hi if cache is not None else p.max(axis=0) for p,_,cache in prepared])
    padding=np.asarray([value for _,value,_ in prepared])
    max_bound=float(bound.max())+1e-9
    traj_lo=lo.min(axis=0)-max_bound;traj_hi=hi.max(axis=0)+max_bound
    corridor_candidates=np.flatnonzero(
        (poly_hi[:,0]+padding>=traj_lo[0])&(poly_lo[:,0]-padding<=traj_hi[0])
        &(poly_hi[:,1]+padding>=traj_lo[1])&(poly_lo[:,1]-padding<=traj_hi[1]))
    if not len(corridor_candidates):
        return (result,hits) if return_obstacles else result
    sub_lo=poly_lo[corridor_candidates];sub_hi=poly_hi[corridor_candidates]
    clearances=bound[:,None]+padding[None,corridor_candidates]
    nearby_pairs=np.all(hi[:,None,:]+clearances[:,:,None]>=sub_lo[None,:,:],axis=2)
    nearby_pairs&=np.all(lo[:,None,:]-clearances[:,:,None]<=sub_hi[None,:,:],axis=2)
    for local_j,j in enumerate(corridor_candidates):
        polygon,_,cache=prepared[j]
        clearance=clearances[:,local_j]
        nearby=np.flatnonzero(nearby_pairs[:,local_j])
        if len(nearby)>0 and len(polygon)>1:
            polygon=cache.convex if cache is not None else _convex_polygon(polygon)
            # Reject separated hulls in batches before constructing any hull.
            # All endpoint-corner projections bound their convex hull exactly.
            if cache is None:
                edges=np.roll(polygon,-1,axis=0)-polygon
                axes=np.column_stack((-edges[:,1],edges[:,0]))
                lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>0.]/lengths[lengths>0.,None]
                origin=polygon.mean(axis=0);projected=(polygon-origin)@axes.T
                projection_lo=projected.min(axis=0);projection_hi=projected.max(axis=0)
            else:
                axes=cache.axes;origin=cache.origin
                projection_lo=cache.projection_lo;projection_hi=cache.projection_hi
            endpoints=np.concatenate((corners[nearby],corners[following[nearby]]),axis=1)-origin
            extent=endpoints@axes.T
            overlap=np.all((extent.max(axis=1)+clearance[nearby,None]>=projection_lo)
                           &(extent.min(axis=1)-clearance[nearby,None]<=projection_hi),axis=1)
            nearby=nearby[overlap]
        if len(nearby):
            thresh2=clearance[nearby]**2+1e-18
            distances=_sweep_distances2(swept[nearby],polygon,max_distance2=thresh2)
            colliding=nearby[distances<=thresh2]
            result[colliding]=True;hits[j]=bool(len(colliding))
    return (result,hits) if return_obstacles else result
