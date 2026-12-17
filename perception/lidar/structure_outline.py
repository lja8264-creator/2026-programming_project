"""Extract observed wall segments; no filled rectangle across a building corner."""
import math
import numpy as np


def wall_segments(points, distance=.16, min_span=1., max_lines=4):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<6:return []
    _,indices=np.unique(np.floor(points[:,:2]/.12).astype(int),axis=0,return_index=True)
    remaining=points[indices];rng=np.random.default_rng(19);segments=[]
    for _ in range(max_lines):
        if len(remaining)<6:break
        # Evaluate independent point pairs in one bounded batch. Sampling the
        # second index relative to the first gives distinct endpoints without
        # 50 Python-level RNG/point-distance loops for every wall face.
        first=rng.integers(0,len(remaining),50)
        second=(first+1+rng.integers(0,len(remaining)-1,50))%len(remaining)
        starts=remaining[first,:2];vectors=remaining[second,:2]-starts
        lengths=np.linalg.norm(vectors,axis=1);usable=lengths>=.5
        normals=np.column_stack([-vectors[:,1],vectors[:,0]])/np.maximum(lengths[:,None],1e-12)
        offsets=np.einsum('ij,ij->i',starts,normals)
        masks=np.abs(remaining[:,:2]@normals.T-offsets)<distance
        counts=masks.sum(axis=0);counts[~usable]=0
        candidate=int(np.argmax(counts))
        best=masks[:,candidate] if counts[candidate]>=6 else None
        if best is None:break
        support=remaining[best];center=support[:,:2].mean(axis=0)
        _,vectors=np.linalg.eigh(np.cov((support[:,:2]-center).T));direction=vectors[:,-1]
        projection=(support[:,:2]-center)@direction
        if np.ptp(projection)<min_span:break
        start=center+direction*projection.min();end=center+direction*projection.max()
        # XY deduplication is only for line fitting. Recover vertical support
        # from all observations; otherwise a wall can collapse to a floor line.
        delta=points[:,:2]-center
        along=delta@direction
        normal=np.array([-direction[1],direction[0]])
        full=points[(np.abs(delta@normal)<distance)
                    &(along>=projection.min()-distance)&(along<=projection.max()+distance)]
        if len(full) and np.ptp(full[:,2])>=.35:
            segments.append((start,end,float(full[:,2].min()),float(full[:,2].max())))
        remaining=remaining[~best]
    return segments


def far_flat_sheet(points, min_distance=25., max_thickness=.05, min_extent=1.):
    """Distant horizontal sheet: several rings on one flat surface, no height.

    Vehicle frame. A vehicle or person hit by two or more rings always has
    vertical extent; a >=1 m x 1 m patch thinner than 5 cm at >=25 m is road
    seen through pitch/grade, not an obstacle. Closer patches stay obstacles.
    """
    points=np.asarray(points,float)
    if len(points)<3:return False
    if float(np.min(np.hypot(points[:,0],points[:,1])))<min_distance:return False
    extent=np.ptp(points,axis=0)
    if min(extent[0],extent[1])<min_extent:return False
    # Plane z=a*x+b*y+c tolerates body pitch and road grade (<=10 %), but a
    # vertical face (rings stacked at the same x,y) cannot fit it.
    A=np.column_stack([points[:,0],points[:,1],np.ones(len(points))])
    coef=np.linalg.lstsq(A,points[:,2],rcond=None)[0]
    if math.hypot(coef[0],coef[1])>.1:return False
    return bool(np.max(np.abs(A@coef-points[:,2]))<=max_thickness/2)


def ground_surface_patch(points, ceiling=.1):
    """Extended, nearly planar low surface in the vehicle frame (display only)."""
    points=np.asarray(points,float)
    if len(points)<6 or np.median(points[:,2])>ceiling:return False
    # Small single-ring ground scraps have no stable plane normal: their
    # two smallest eigenvalues are both nearly zero. Test measured thickness
    # before fitting a plane, instead of requiring a 2m footprint.
    extent=np.ptp(points,axis=0)
    if (points[:,2].max()<=ceiling and extent[2]<=.04
            and max(extent[:2])>=.2):return True
    centered=points-points.mean(axis=0)
    values,vectors=np.linalg.eigh(centered.T@centered)
    # Inclined single-ring road fragments are rank-one, so their plane normal
    # is undefined. Use the observed line slope and transverse residual instead.
    axis=vectors[:,-1]
    if (values[1]<=max(values[2],1e-12)*.0025
            and abs(axis[2])<.15 and max(extent[:2])>=.2
            and points[:,2].max()<=ceiling):return True
    normal=vectors[:,0]
    if abs(normal[2])<.95:return False
    if np.quantile(np.abs(centered@normal),.95)>.055:return False
    return bool(np.max(np.ptp(points[:,:2],axis=0))>=2.)
