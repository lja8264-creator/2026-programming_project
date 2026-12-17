"""Bounded geometric LiDAR filtering, constrained ground fitting and clustering."""
from dataclasses import dataclass, field
import math

import numpy as np
import cv2
from scipy.spatial import cKDTree, ConvexHull, QhullError


@dataclass
class Config:
    x_min: float = -35.0
    x_max: float = 35.0
    y_min: float = -20.0
    y_max: float = 20.0
    z_min: float = -2.0
    z_max: float = 3.5
    body_x_min: float = -1.2
    body_x_max: float = 3.5
    body_y_min: float = -1.05
    body_y_max: float = 1.05
    body_z_min: float = -0.5
    body_z_max: float = 2.0
    voxel_size: float = 0.15
    ground_z: float = 0.0
    ground_height_tolerance: float = 0.6
    ground_distance: float = 0.12
    ground_max_tilt_deg: float = 15.0
    min_ground_points: int = 50
    min_ground_ratio: float = 0.1
    ransac_iterations: int = 60
    ground_anchor_enabled: bool = True
    ground_anchor_x_max: float = 10.0
    ground_anchor_half_width: float = 3.5
    min_obstacle_height: float = 0.15
    max_obstacle_height: float = 3.0
    cluster_tolerance: float = 0.6
    cluster_vertical_gap: float = 0.8
    separate_low_surfaces: bool = True
    cluster_xy_only: bool = True
    split_large_clusters: bool = True
    max_box_extent: float = 8.0
    low_surface_max_height: float = 0.35
    low_surface_max_thickness: float = 0.20
    low_surface_min_length: float = 0.4
    adaptive_clustering: bool = False
    adaptive_start_distance: float = 20.0
    adaptive_full_distance: float = 40.0
    far_cluster_tolerance: float = 0.95
    far_vertical_gap: float = 1.4
    far_min_cluster_points: int = 4
    sparse_far_distance: float = 35.0
    sparse_far_min_cluster_points: int = 3
    retain_vertical_pairs: bool = True
    min_cluster_points: int = 6
    max_cluster_points: int = 20000
    max_input_points: int = 200000
    max_processing_points: int = 20000
    max_objects: int = 100
    neighbor_budget: int = 1000000

    def validate(self):
        for name,value in vars(self).items():
            if not math.isfinite(value):raise ValueError(name+' must be finite')
        for prefix in ('x','y','z','body_x','body_y','body_z'):
            if getattr(self,prefix+'_min')>=getattr(self,prefix+'_max'):
                raise ValueError(prefix+' bounds are reversed')
        for name in ('voxel_size','ground_height_tolerance','ground_distance',
                     'ground_max_tilt_deg','cluster_tolerance','cluster_vertical_gap','min_ground_points',
                     'ground_anchor_x_max','ground_anchor_half_width',
                     'ransac_iterations','low_surface_max_height','low_surface_max_thickness','low_surface_min_length','max_box_extent','min_cluster_points','max_cluster_points',
                     'max_input_points','max_processing_points','max_objects','neighbor_budget'):
            if getattr(self,name)<=0:raise ValueError(name+' must be positive')
        if self.ground_anchor_enabled and self.ground_anchor_x_max<=self.body_x_max:raise ValueError('Ground anchor must extend beyond the vehicle front')
        if not 0<self.min_ground_ratio<=1 or not 0<self.ground_max_tilt_deg<45:
            raise ValueError('Invalid ground constraints')
        if not 0<self.min_obstacle_height<self.max_obstacle_height:
            raise ValueError('Invalid obstacle height limits')
        if not 0<self.adaptive_start_distance<self.adaptive_full_distance:
            raise ValueError('Invalid adaptive distance interval')
        if self.adaptive_clustering and (self.far_cluster_tolerance<self.cluster_tolerance or self.far_vertical_gap<self.cluster_vertical_gap
                or not 3<=self.far_min_cluster_points<=self.min_cluster_points):
            raise ValueError('Invalid far clustering limits')
        if self.adaptive_clustering and (self.sparse_far_distance<=self.adaptive_start_distance
                or not 3<=self.sparse_far_min_cluster_points<=self.far_min_cluster_points):
            raise ValueError('Invalid sparse far clustering limits')
        if self.min_cluster_points>self.max_cluster_points:
            raise ValueError('Cluster point limits are reversed')


@dataclass
class Result:
    valid: bool = False
    status: str = 'WAITING'
    input_count: int = 0
    filtered: np.ndarray = field(default_factory=lambda:np.empty((0,3)))
    ground: np.ndarray = field(default_factory=lambda:np.empty((0,3)))
    obstacle_points: np.ndarray = field(default_factory=lambda:np.empty((0,3)))
    objects: list = field(default_factory=list)
    plane: object = None


def plane_distance(points, plane):
    return points[:,0]*plane[0]+points[:,1]*plane[1]+points[:,2]*plane[2]+plane[3]


def voxelize(points, size):
    """One centroid per occupied voxel, without changing input coordinates."""
    if not len(points):return points.copy()
    keys=np.floor(points/size).astype(np.int64)
    # Integer lexsort yields the same x/y/z row ordering as unique(axis=0),
    # without structured-record sorting. Accumulation still follows the
    # original point order, preserving the exact floating-point centroids.
    order=np.lexsort(keys.T[::-1]);ordered=keys[order]
    first=np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]
    inverse=np.empty(len(points),dtype=np.intp);inverse[order]=np.cumsum(first)-1
    counts=np.diff(np.r_[np.flatnonzero(first),len(points)])
    sums=np.zeros((len(counts),3),float)
    np.add.at(sums,inverse,points)
    return sums/counts[:,None]


def _ransac_ground(points, config):
    """RANSAC only near expected ground height, constrained to upward planes."""
    low=points[np.abs(points[:,2]-config.ground_z)<=config.ground_height_tolerance]
    if len(low)<config.min_ground_points:return None
    rng=np.random.default_rng(42);best=None;best_count=0
    cosine=math.cos(math.radians(config.ground_max_tilt_deg))
    # Keep every original RNG draw, candidate, arithmetic order and first-tie
    # winner. Batch only independent candidate geometry/inlier evaluation.
    # Sixteen candidates bound temporary memory even on the maximum cloud.
    for begin in range(0,config.ransac_iterations,16):
        samples=low[np.array([rng.choice(len(low),3,replace=False)
                             for _ in range(min(16,config.ransac_iterations-begin))])]
        normals=np.cross(samples[:,1]-samples[:,0],samples[:,2]-samples[:,0])
        norms=np.array([np.linalg.norm(normal) for normal in normals])
        good=norms>=1e-7
        normals=normals[good]/norms[good,None];samples=samples[good]
        normals[normals[:,2]<0]*=-1
        good=normals[:,2]>=cosine
        normals=normals[good];samples=samples[good]
        offsets=np.array([-float(np.dot(normal,sample[0])) for normal,sample in zip(normals,samples)])
        good=np.abs(-offsets/normals[:,2]-config.ground_z)<=config.ground_height_tolerance
        normals=normals[good];offsets=offsets[good]
        distance=(low[None,:,0]*normals[:,None,0]+low[None,:,1]*normals[:,None,1]
                  +low[None,:,2]*normals[:,None,2]+offsets[:,None])
        masks=np.abs(distance)<=config.ground_distance
        for mask,count in zip(masks,masks.sum(axis=1)):
            if count>best_count:best_count=int(count);best=mask
    if best is None or best_count<max(config.min_ground_points,len(low)*config.min_ground_ratio):
        return None
    support=low[best]
    # Reject tiny horizontal tops instead of treating every flat patch as road.
    if np.any(np.ptp(support[:,:2],axis=0)<2.):return None
    center=support.mean(axis=0);_,vectors=np.linalg.eigh(np.cov((support-center).T))
    normal=vectors[:,0]
    if normal[2]<0:normal=-normal
    d=-float(np.dot(normal,center))
    if normal[2]<cosine or abs(-d/normal[2]-config.ground_z)>config.ground_height_tolerance:
        return None
    return np.r_[normal,d]


def fit_ground(points,config):
    """Prefer a supported nearby road plane over a denser roadside ditch.

    The anchor uses the existing RANSAC constraints and additionally agrees
    with the configured vehicle-reference ground height within ground_distance.
    Raised pallets/tops cannot become an anchor merely by occupying the ROI.
    Occluded or inadequate near support retains the original global fallback.
    """
    legacy=_ransac_ground(points,config)
    # A near ramp can extrapolate to the expected sensor ground height too.
    # Never replace an already reference-consistent global road plane merely
    # because that nearby raised surface offers another plausible plane.
    if (not config.ground_anchor_enabled or legacy is not None
            and abs(-legacy[3]/legacy[2]-config.ground_z)<=config.ground_distance):return legacy
    if config.ground_anchor_enabled:
        nearby=points[(points[:,0]>=config.body_x_max)&(points[:,0]<=config.ground_anchor_x_max)
                      &(np.abs(points[:,1])<=config.ground_anchor_half_width)]
        anchor=_ransac_ground(nearby,config)
        if anchor is not None and abs(-anchor[3]/anchor[2]-config.ground_z)<=config.ground_distance:
            low=points[np.abs(points[:,2]-config.ground_z)<=config.ground_height_tolerance]
            support=int(np.count_nonzero(np.abs(plane_distance(low,anchor))<=config.ground_distance))
            # Near votes cannot certify their own sloped platform as road.
            # Require independent observed support beyond the fitting ROI,
            # under the same existing minimum count and inlier-ratio policy.
            beyond=low[low[:,0]>config.ground_anchor_x_max]
            independent=beyond[np.abs(plane_distance(beyond,anchor))<=config.ground_distance]
            distant=len(independent)
            # A platform can straddle the ROI boundary. Its short extension
            # must not certify a long-range ground extrapolation. Require the
            # independent support to span at least the fitting ROI's baseline.
            independent_span=float(np.ptp(independent[:,0])) if distant>=2 else 0.
            if (support>=max(config.min_ground_points,len(low)*config.min_ground_ratio)
                    and distant>=max(config.min_ground_points,len(beyond)*config.min_ground_ratio)
                    and independent_span>=config.ground_anchor_x_max-config.body_x_max):return anchor
    return legacy




def local_ground_mask(points, plane, config):
    """Follow supported, smoothly connected lower road cells beyond one plane.

    A local surface must connect to confirmed RANSAC road support. Discrete
    curb/obstacle steps are rejected; high returns sharing a road cell remain.
    """
    from collections import deque
    if not len(points):return np.zeros(0,dtype=bool)
    keys=np.floor(points[:,:2]).astype(np.int64)
    order=np.lexsort(keys.T[::-1]);ordered=keys[order]
    first=np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]
    cells=ordered[first]
    inverse=np.empty(len(points),dtype=np.intp);inverse[order]=np.cumsum(first)-1
    counts=np.diff(np.r_[np.flatnonzero(first),len(points)])
    floor=np.full(len(cells),np.inf)
    residual=np.full(len(cells),np.inf)
    np.minimum.at(floor,inverse,points[:,2])
    np.minimum.at(residual,inverse,plane_distance(points,plane))
    supported=counts>=2
    reached=supported & (np.abs(residual)<=config.ground_distance*.5)
    queue=deque(np.flatnonzero(reached).tolist())
    lookup={tuple(key):i for i,key in enumerate(cells)}
    while queue:
        i=queue.popleft()
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            j=lookup.get((cells[i,0]+dx,cells[i,1]+dy))
            if j is None or reached[j] or not supported[j]:continue
            if abs(floor[j]-floor[i])>.035+.06*math.hypot(dx,dy):continue
            reached[j]=True;queue.append(j)
    return reached[inverse] & (points[:,2]-floor[inverse]<=min(.10,config.ground_distance))


def oriented_box(points):
    """Minimum-area XY box, upright Z; X is always the longer footprint axis."""
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid box support points')
    # Recenter first to preserve precision for map coordinates far from zero.
    origin=points[:,:2].mean(axis=0)
    rectangle=cv2.minAreaRect((points[:,:2]-origin).astype(np.float32))
    corners=cv2.boxPoints(rectangle).astype(float)
    edges=np.roll(corners,-1,axis=0)-corners
    index=int(np.argmax(np.linalg.norm(edges,axis=1)))
    vector=edges[index]
    yaw=math.atan2(vector[1],vector[0]) if np.linalg.norm(vector)>1e-7 else 0.
    yaw=(yaw+math.pi/2)%math.pi-math.pi/2
    c,s=math.cos(yaw),math.sin(yaw)
    axes=np.array([[c,-s],[s,c]])
    projected=(points[:,:2]-origin)@axes
    lo,hi=projected.min(axis=0),projected.max(axis=0)
    center_xy=((lo+hi)/2)@axes.T+origin
    zmin,zmax=points[:,2].min(),points[:,2].max()
    center=np.r_[center_xy,(zmin+zmax)/2]
    size=np.r_[hi-lo,zmax-zmin]
    return center,size,np.array([0.,0.,math.sin(yaw/2),math.cos(yaw/2)])


def grid_first_indices(keys):
    """Same integer-row first indices as unique(axis=0), via stable lexsort."""
    if not len(keys):return np.empty(0,dtype=np.intp)
    order=np.lexsort(keys.T[::-1]);ordered=keys[order]
    first=np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]
    return order[first]


def support_vertices(points):
    """Retain real 3D extreme observations, including coplanar/single-ring cases."""
    if len(points)<=8:return points.copy()
    # If the required wall samples already retain every observation, a 3D
    # hull cannot add a point. Preserve exact input order without running Qhull.
    sample=grid_first_indices(np.floor(points[:,:2]/.15).astype(int))
    if len(sample)==len(points):return points.copy()
    try:
        hull=ConvexHull(points,qhull_options='QJ').vertices
        # Retain samples on observed concave walls as well as convex extremes.
        return points[np.unique(np.r_[hull,sample])]
    except QhullError:
        return points.copy()


def box_parts(points, config, box=None):
    center,size,q=oriented_box(points) if box is None else box
    if not config.split_large_clusters or max(size[:2])<=config.max_box_extent:
        return [points]
    # Partition in the structure's own axes, not the rotating vehicle axes.
    yaw=2*math.atan2(q[2],q[3]);c,s=math.cos(yaw),math.sin(yaw)
    axes=np.array([[c,-s],[s,c]])
    projected=(points[:,:2]-center[:2])@axes
    keys=np.floor((projected-projected.min(axis=0))/config.max_box_extent).astype(int)
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    return [points[inverse==i] for i in range(int(inverse.max())+1)
            if np.count_nonzero(inverse==i)>=config.min_cluster_points]


def _component_groups(count, rows, cols, low=None):
    """Exact tall-first connectivity; low returns attach once, never bridge cars."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def labels(mask):
        graph=coo_matrix((np.ones(np.count_nonzero(mask),bool),(rows[mask],cols[mask])),shape=(count,count)).tocsr()
        return connected_components(graph,directed=False,return_labels=True)[1]

    def grouped(indices, owners):
        if not len(indices):return []
        order=indices[np.argsort(owners[indices],kind='stable')]
        return np.split(order,np.flatnonzero(np.diff(owners[order]))+1)

    if low is None:return grouped(np.arange(count),labels(np.ones(len(rows),bool)))
    low=np.asarray(low,bool)
    tall_labels=labels(~low[rows]&~low[cols])
    owners=np.full(count,count+1,dtype=np.int64);owners[~low]=tall_labels[~low]
    cross=~low[rows]&low[cols]
    np.minimum.at(owners,cols[cross],tall_labels[rows[cross]])
    attached=owners<=count
    tall_groups=grouped(np.flatnonzero(attached),owners)
    remaining=low&~attached
    low_labels=labels(remaining[rows]&remaining[cols])
    return tall_groups+grouped(np.flatnonzero(remaining),low_labels)


def clusters(points, config, ground_plane=None):
    if not len(points):return []
    search_points=points[:,:2] if config.cluster_xy_only else points
    heights=plane_distance(points,ground_plane) if ground_plane is not None else None
    low=(heights<=config.low_surface_max_height) if heights is not None else None
    distances=np.linalg.norm(points[:,:2],axis=1)
    scale=np.clip((distances-config.adaptive_start_distance)/(config.adaptive_full_distance-config.adaptive_start_distance),0.,1.) if config.adaptive_clustering else np.zeros(len(points))
    radii=config.cluster_tolerance+scale*(config.far_cluster_tolerance-config.cluster_tolerance)
    vertical_gaps=config.cluster_vertical_gap+scale*(config.far_vertical_gap-config.cluster_vertical_gap)
    tree=cKDTree(search_points);objects=[]
    # Bound adjacency allocation before a batched C-level neighbor search.
    counts=tree.query_ball_point(search_points,radii,return_length=True)
    if int(np.sum(counts))>config.neighbor_budget:raise ValueError('CLUSTER_OVERLOAD')
    # Build adjacency in compiled code. Python lists of every neighbour used
    # to spend an extra scan budget materializing and flattening Python ints.
    # The original per-point allocation guard above and edge rules stay intact.
    adjacency=tree.sparse_distance_matrix(tree,float(radii.max()),output_type='coo_matrix')
    rows,cols=adjacency.row,adjacency.col
    squared=adjacency.data**2
    keep=(squared<=radii[rows]**2)
    keep &= squared<=np.minimum(radii[rows],radii[cols])**2+1e-12
    keep &= np.abs(points[rows,2]-points[cols,2])<=np.minimum(vertical_gaps[rows],vertical_gaps[cols])
    groups=_component_groups(len(points),rows[keep],cols[keep],low if config.separate_low_surfaces else None)
    for indices in groups:
        if len(indices)>config.max_cluster_points:continue
        selected=points[indices]
        if len(indices)<config.min_cluster_points:
            # Keep the original near threshold. Far single-ring returns may
            # have no measurable vertical thickness, so do not demand a full
            # vertical face before declaring a partial obstacle candidate.
            nearest=float(distances[indices].min())
            observed_height=plane_distance(selected,ground_plane) if ground_plane is not None else None
            vertical_pair=(config.retain_vertical_pairs and 2<=len(indices) and observed_height is not None
                           and config.adaptive_clustering and nearest>=config.adaptive_start_distance
                           and np.linalg.norm(np.ptp(selected[:,:2],axis=0))<=2*config.voxel_size
                           and observed_height.min()>=config.min_obstacle_height
                           and np.ptp(observed_height)>=config.low_surface_max_height)
            minimum=(config.sparse_far_min_cluster_points if nearest>=config.sparse_far_distance
                     else config.far_min_cluster_points)
            if (not config.adaptive_clustering or ground_plane is None
                    or len(indices)<minimum and not vertical_pair or nearest<config.adaptive_start_distance):continue
            span_xy=float(np.linalg.norm(np.ptp(selected[:,:2],axis=0)))
            vertical_evidence=np.ptp(observed_height)>=.25
            elevated_ring=np.median(observed_height)>=.6 and span_xy>=.25
            if not vertical_pair and (observed_height.max()<.6 or not (vertical_evidence or elevated_ring)):continue
        initial_box=oriented_box(selected)
        for part in box_parts(selected,config,box=initial_box):
            center,size,orientation=initial_box if part is selected else oriented_box(part)
            low_surface=False
            if ground_plane is not None:
                heights=plane_distance(part,ground_plane)
                low_surface=(heights.max()<=config.low_surface_max_height
                             and np.ptp(heights)<=config.low_surface_max_thickness
                             and size[0]>=config.low_surface_min_length)
            objects.append({'low_surface_candidate':bool(low_surface),'center':center,'size':size,'orientation':orientation,
                            'support_points':support_vertices(part),'point_count':len(part),
                            'distance_m':float(np.linalg.norm(part[:,:2],axis=1).min())})
            if len(objects)>config.max_objects:raise ValueError('TOO_MANY_OBJECTS')
    objects.sort(key=lambda item:item['distance_m'])
    return objects


def detect(points, config):
    points=np.asarray(points,float)
    result=Result(input_count=len(points))
    if points.ndim!=2 or points.shape[1]!=3:
        result.status='INVALID_POINTS';return result
    if len(points)>config.max_input_points:
        result.status='INPUT_OVERLOAD';return result
    points=points[np.isfinite(points).all(axis=1)]
    inside=np.ones(len(points),bool)
    body=np.ones(len(points),bool)
    for axis,index in zip(('x','y','z'),range(3)):
        inside&=(points[:,index]>=getattr(config,axis+'_min'))&(points[:,index]<=getattr(config,axis+'_max'))
        body&=(points[:,index]>=getattr(config,'body_'+axis+'_min'))&(points[:,index]<=getattr(config,'body_'+axis+'_max'))
    result.filtered=voxelize(points[inside&~body],config.voxel_size)
    if len(result.filtered)>config.max_processing_points:
        result.status='PROCESSING_OVERLOAD';return result
    plane=fit_ground(result.filtered,config)
    if plane is None:
        result.status='GROUND_UNCERTAIN';return result
    result.plane=plane
    height=plane_distance(result.filtered,plane)
    local_ground=local_ground_mask(result.filtered,plane,config)
    result.ground=result.filtered[(np.abs(height)<=config.ground_distance)|local_ground]
    result.obstacle_points=result.filtered[(height>=config.min_obstacle_height)&(height<=config.max_obstacle_height)&~local_ground]
    try:result.objects=clusters(result.obstacle_points,config,plane)
    except ValueError as error:
        result.status=str(error);return result
    result.valid=True;result.status='OK'
    return result


def apply_transform(points, translation, quaternion):
    """Apply target<-source rigid transform from a tf2 TransformStamped."""
    x,y,z,w=np.asarray(quaternion,float)
    norm=math.sqrt(x*x+y*y+z*z+w*w)
    if norm<1e-8 or not math.isfinite(norm):raise ValueError('Invalid TF quaternion')
    x,y,z,w=x/norm,y/norm,z/norm,w/norm
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    t=np.asarray(translation,float)
    if not np.isfinite(t).all():raise ValueError('Invalid TF translation')
    return np.asarray(points)@rotation.T+t
