"""Complete parking manoeuvres with goal-backward seeds and bounded smoothing.

Only complete, observed and footprint-checked paths may be executed. There is
no greedy partial-progress fallback. Target geometry is supplied by perception.
"""
import math
import time
import numpy as np
from .parking_planner import ParkingPath,integrate,wrap,hybrid_parking,reverse_connections
from .parking_entry import forward_entry_path
from .parking_grid import ParkingGrid


def smooth_forward_aisle(poses,grid,vehicle,max_seconds=3.):
    """One continuous elastic aisle path, with signed-distance constraints.

    Resolve local curb clearance without generating lateral lattice routes.
    All outputs still pass exact swept-footprint and curvature validation.
    """
    from scipy.optimize import least_squares
    from scipy.interpolate import CubicSpline
    from scipy.sparse import lil_matrix
    from scipy.spatial import cKDTree
    started=time.monotonic();poses=np.asarray(poses)
    station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
    unique=np.r_[True,np.diff(station)>1e-4];poses=poses[unique];station=station[unique]
    sample=np.linspace(0.,station[-1],max(5,math.ceil(station[-1]/.6)+1))
    reference=np.column_stack([np.interp(sample,station,poses[:,k]) for k in (0,1)])
    n=len(reference);ys,xs=np.where(grid.data!=0)
    occupied=grid.origin+(np.column_stack((xs,ys))+.5)*grid.resolution
    if not len(occupied):return poses
    nearby=cKDTree(occupied).query_ball_point(reference,vehicle.front+2.)
    indices=np.unique(np.concatenate([np.asarray(a,int) for a in nearby]))
    if not len(indices):return poses
    occupied=occupied[indices]
    m=vehicle.margin;half_length=(vehicle.front+vehicle.rear)/2+m;half_width=vehicle.half_width+m;center=(vehicle.front-vehicle.rear)/2
    rows=2*n+2*(n-2)+n
    sparsity=lil_matrix((rows,2*n),dtype=int)
    for i in range(n):
        neighbours=range(max(0,i-1),min(n,i+2))
        sparsity[2*i:2*i+2,2*i:2*i+2]=1
        if 0<i<n-1:
            for j in neighbours:sparsity[2*n+2*(i-1):2*n+2*i,2*j:2*j+2]=1
        for j in neighbours:sparsity[2*n+2*(n-2)+i,2*j:2*j+2]=1
    class Deadline(Exception):pass
    def residual(values):
        if time.monotonic()-started>max_seconds:raise Deadline()
        xy=values.reshape(-1,2);d=np.gradient(xy,axis=0);yaw=np.arctan2(d[:,1],d[:,0]);yaw[0]=poses[0,2];yaw[-1]=poses[-1,2]
        c=np.cos(yaw)[:,None];s=np.sin(yaw)[:,None]
        dx=occupied[None,:,0]-xy[:,0,None];dy=occupied[None,:,1]-xy[:,1,None]
        qx=np.abs(c*dx+s*dy-center)-half_length;qy=np.abs(-s*dx+c*dy)-half_width
        signed=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)
        clearance=np.min(signed,axis=1)-grid.resolution*math.sqrt(2)/2
        return np.r_[.08*(xy-reference).ravel(),5.*np.diff(xy,n=2,axis=0).ravel(),8.*np.maximum(0.,.12-clearance)]
    lower=reference-1.;upper=reference+1.
    lower[[0,-1]]=reference[[0,-1]]-1e-9;upper[[0,-1]]=reference[[0,-1]]+1e-9
    try:
        solution=least_squares(residual,reference.ravel(),bounds=(lower.ravel(),upper.ravel()),jac_sparsity=sparsity.tocsr(),max_nfev=35,ftol=1e-4,xtol=1e-4)
        xy=solution.x.reshape(-1,2);t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if np.any(np.diff(t)<1e-5):return None
        start=np.array([math.cos(poses[0,2]),math.sin(poses[0,2])]);end=np.array([math.cos(poses[-1,2]),math.sin(poses[-1,2])])
        spline=CubicSpline(t,xy,bc_type=((1,start),(1,end)),axis=0);dense=np.linspace(0.,t[-1],math.ceil(t[-1]/.08)+1)
        p=spline(dense);d=spline(dense,1);dd=spline(dense,2)
        curvature=np.abs(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.maximum(np.linalg.norm(d,axis=1),1e-6)**3
        if curvature.max()>math.tan(vehicle.max_steer)/vehicle.wheelbase:
            smooth_forward_aisle.last_rejection=('CURVATURE',float(curvature.max()));return None
        result=np.column_stack((p,np.arctan2(d[:,1],d[:,0])))
        if grid.sweep_clear(result,vehicle):return result
        smooth_forward_aisle.last_rejection=('SWEEP',);return None
    except Deadline:smooth_forward_aisle.last_rejection=('DEADLINE',);return None


def backward_entry_seeds(target,grid,vehicle,corridor):
    goal=np.asarray(target['goal'],float);mouth=np.asarray(target['entrance'],float)
    desired=corridor.parking_aisle_heading(target);turn=wrap(desired-goal[2])
    clearance=max(1.5,float(np.linalg.norm(mouth-goal[:2]))-.5)
    # Test the actual swept body to determine when turning can begin. Waiting
    # until the whole rear bumper exits may put the nose against the far curb.
    for extra in (0.,.5,1.,1.5):
        straight=integrate(goal,0.,clearance+extra,vehicle.wheelbase)
        for fraction in (1.,.85,.65):
            steering=math.copysign(vehicle.max_steer*fraction,turn)
            radius=vehicle.wheelbase/abs(math.tan(steering))
            for offset in (0.,.25,.45):
                # Countersteer out into the aisle before aligning with it. A
                # single arc can swing the nose into the opposing curb.
                first=integrate(straight[-1],-steering,offset*radius,vehicle.wheelbase) if offset else np.array([straight[-1]])
                arc=integrate(first[-1],steering,(abs(turn)+offset)*radius,vehicle.wheelbase) if abs(turn)+offset>.01 else np.array([first[-1]])
                egress=np.vstack((goal,straight,first,arc))
                if grid.sweep_clear(egress,vehicle):
                    reverse=egress[::-1].copy()
                    yield ParkingPath(reverse,-np.ones(len(reverse),int),clearance+extra+(abs(turn)+2*offset)*radius)


def _join(prefix,suffix):
    poses=np.vstack((prefix.poses,suffix.poses[1:]))
    directions=np.r_[prefix.directions,suffix.directions[1:]]
    return ParkingPath(poses,directions,prefix.cost+suffix.cost,True)


def smooth_trajectory(path,grid,vehicle,max_seconds=2.):
    """Smooth bicycle controls while preserving gear changes and exact goal.

    Reject any result that breaks the swept-footprint/goal checks. A failed or
    timed-out optimization leaves the fully feasible initial path intact.
    """
    from scipy.optimize import least_squares
    started=time.monotonic();reference=path.poses
    if len(reference)>350:
        cusps=np.flatnonzero(path.directions[1:]!=path.directions[:-1])
        if not len(cusps):return path
        pivot=int(cusps[-1]);directions=path.directions[pivot:].copy();directions[0]=directions[1]
        tail=ParkingPath(reference[pivot:],directions,float(np.linalg.norm(np.diff(reference[pivot:,:2],axis=0),axis=1).sum()))
        prefix=ParkingPath(reference[:pivot+1],path.directions[:pivot+1],path.cost-tail.cost)
        return _join(prefix,smooth_trajectory(tail,grid,vehicle,max_seconds))
    distance=np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1)
    direction=path.directions[1:]
    # Resample separately at gear cusps so direction never changes while moving.
    boundaries=np.r_[0,np.flatnonzero(direction[1:]!=direction[:-1])+1,len(distance)]
    controls=[];lengths=[];signs=[];ref=[]
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        station=np.r_[0.,np.cumsum(distance[lo:hi])]
        if station[-1]<1e-4:continue
        sample=np.linspace(0.,station[-1],max(3,math.ceil(station[-1]/.4)+1))
        yaw=np.unwrap(reference[lo:hi+1,2]);poses=np.column_stack([np.interp(sample,station,reference[lo:hi+1,k]) for k in (0,1)]+[np.interp(sample,station,yaw)])
        ds=np.diff(sample);dyaw=np.diff(poses[:,2]);d=int(direction[lo])
        controls.extend(np.arctan(vehicle.wheelbase*dyaw/(ds*d)))
        lengths.extend(ds);signs.extend([d]*len(ds));ref.extend(poses[1:])
    initial=np.asarray(controls);lengths=np.asarray(lengths);signs=np.asarray(signs);ref=np.asarray(ref)
    if len(initial)<3:return path
    def rollout(steering):
        pose=reference[0].copy();result=[pose.copy()]
        for angle,ds,d in zip(steering,lengths,signs):
            pose=integrate(pose,angle,ds*d,vehicle.wheelbase,step=1.)[-1];result.append(pose)
        return np.array(result)
    class Deadline(Exception):pass
    def residual(steering):
        if time.monotonic()-started>max_seconds:raise Deadline()
        poses=rollout(steering);end=poses[-1]-reference[-1];end[2]=wrap(end[2])
        smooth=np.diff(steering)*(signs[1:]==signs[:-1])
        return np.r_[200.*end[:2],100.*end[2],.12*(poses[1:,:2]-ref[:,:2]).ravel(),.8*smooth,.05*steering]
    try:
        solution=least_squares(residual,np.clip(initial,-vehicle.max_steer+1e-6,vehicle.max_steer-1e-6),
            bounds=(-vehicle.max_steer,vehicle.max_steer),max_nfev=35,ftol=1e-5,xtol=1e-5)
        coarse=rollout(solution.x)
        if np.linalg.norm(coarse[-1,:2]-reference[-1,:2])>.02 or abs(wrap(coarse[-1,2]-reference[-1,2]))>.01:return path
        poses=[reference[0]];directions=[int(signs[0])]
        for angle,ds,d in zip(solution.x,lengths,signs):
            segment=integrate(poses[-1],angle,ds*d,vehicle.wheelbase)
            poses.extend(segment);directions.extend([int(d)]*len(segment))
        result=ParkingPath(np.asarray(poses),np.asarray(directions),path.cost,True)
        return result if grid.sweep_clear(result.poses,vehicle) else path
    except Deadline:return path


def _complete_parking_path(start,target,grid,vehicle,corridor=None,max_seconds=12.):
    """Plan from current pose to the final parked pose before moving."""
    started=time.monotonic();start=np.asarray(start,float);goal=np.asarray(target['goal'],float)
    if not grid.pose_clear(start,vehicle) or not grid.pose_clear(goal,vehicle):return None
    path=None
    for alignment in (1.5,1.,.5):
        for tail,length in reverse_connections(start,goal,vehicle,final_alignment_m=alignment):
            poses=np.vstack((start,tail))
            if grid.sweep_clear(poses,vehicle):
                path=ParkingPath(poses,-np.ones(len(poses),int),length);break
        if path is not None:break
    if path is None and corridor is not None:
        seeds=list(backward_entry_seeds(target,grid,vehicle,corridor))
        seeds.sort(key=lambda p:np.linalg.norm(p.poses[0,:2]-start[:2])+p.cost)
        for suffix in seeds:
            if np.linalg.norm(start[:2]-suffix.poses[0,:2])<.03 and abs(wrap(start[2]-suffix.poses[0,2]))<.01:
                path=suffix;break
            if time.monotonic()-started>max_seconds-2.:break
            prefix=forward_entry_path(start,suffix.poses[0,:2],suffix.poses[0,2],grid,vehicle,max_gap=25.,inside_m=0.)
            if prefix is not None:path=_join(prefix,suffix);break
        if path is None and seeds:
            budget=max(0.,max_seconds-2.-(time.monotonic()-started))
            if budget>.5:
                suffix=seeds[0]
                prefix=hybrid_parking(start,suffix.poses[0],grid,vehicle,max_seconds=budget,goal_direction=1,obstacle_heuristic=True)
                if prefix is not None:path=_join(prefix,suffix)
    if path is None:
        budget=max(0.,max_seconds-2.-(time.monotonic()-started))
        if budget>.5:path=hybrid_parking(start,goal,grid,vehicle,max_seconds=budget,allow_partial=False,obstacle_heuristic=True)
    if path is None:return None
    path=smooth_trajectory(path,grid,vehicle,max_seconds=min(2.,max(.1,max_seconds-(time.monotonic()-started))))
    if (not path.complete or path.directions[-1]!=-1 or
            np.linalg.norm(path.poses[-1,:2]-goal[:2])>.03 or not grid.sweep_clear(path.poses,vehicle)):return None
    return path


def speed_profile(path,vehicle,max_speed=5./3.6):
    distance=np.maximum(np.linalg.norm(np.diff(path.poses[:,:2],axis=0),axis=1),1e-5)
    curvature=np.array([wrap(a) for a in np.diff(path.poses[:,2])])/(distance*path.directions[1:])
    steering=np.arctan(vehicle.wheelbase*curvature)
    cap=np.minimum(max_speed,np.sqrt(.8/np.maximum(abs(curvature),1e-6)))
    if len(steering)>1:
        rate=np.abs(np.diff(steering));same=path.directions[2:]==path.directions[1:-1]
        cap[1:]=np.minimum(cap[1:],np.where(same,.5*distance[1:]/np.maximum(rate,1e-6),max_speed))
    profile=np.r_[cap[0],cap]
    cusps=np.flatnonzero(path.directions[1:]!=path.directions[:-1])
    profile[0]=min(profile[0],.15);profile[-1]=0.
    for i in cusps:profile[i]=0.;profile[i+1]=min(profile[i+1],.15)
    for i in range(1,len(profile)):profile[i]=min(profile[i],math.sqrt(profile[i-1]**2+2*.6*distance[i-1]))
    for i in range(len(profile)-2,-1,-1):profile[i]=min(profile[i],math.sqrt(profile[i+1]**2+2*.8*distance[i]))
    path.speed_profile=profile
    return path


def complete_parking_path(start,target,grid,vehicle,corridor=None,max_seconds=12.):
    """Compute a complete nominal manoeuvre, execute only its observed prefix.

    Unknown cells may occur in the nominal map-only suffix; that suffix never
    authorizes motion. An observation stage is a prefix of the complete route,
    not a greedy movement toward the goal. Fresh sensing gates every metre.
    """
    source=grid
    while hasattr(source,'map_source'):source=source.map_source
    if source.classify(vehicle.footprint(target['goal']))=='OCCUPIED':return None
    if corridor is not None:
        origin=source.origin+np.floor((corridor.boundary.min(0)-3.-source.origin)/source.resolution)*source.resolution
        size=np.ceil((corridor.boundary.max(0)+3.-origin)/source.resolution).astype(int)
        if np.any(size>800):return None
        data=np.zeros((size[1],size[0]),np.int8)
        ys,xs=np.where(source.data==100)
        world=source.origin+(np.column_stack((xs,ys))+.5)*source.resolution
        pixels=np.floor((world-origin)/source.resolution).astype(int)
        good=(pixels[:,0]>=0)&(pixels[:,0]<size[0])&(pixels[:,1]>=0)&(pixels[:,1]<size[1])
        data[pixels[good,1],pixels[good,0]]=100
        geometry=ParkingGrid(data,origin,source.resolution,source.stamp,source.map_id,source.frame)
    else:geometry=ParkingGrid(np.where(source.data<0,0,source.data),source.origin,source.resolution,source.stamp,source.map_id,source.frame)
    if corridor is not None:geometry=corridor.maneuver_grid(geometry,target)
    path=_complete_parking_path(start,target,geometry,vehicle,corridor,max_seconds)
    if path is None:return None
    if grid.sweep_clear(path.poses,vehicle):return speed_profile(path,vehicle)
    end=0
    for i in range(len(path.poses)):
        if not grid.sweep_clear(path.poses[max(0,i-1):i+1],vehicle):break
        end=i+1
    if end<2:return None
    poses=path.poses[:end];length=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum())
    if length<1.5:return None
    prefix=ParkingPath(poses,path.directions[:end],length,False,stage='OBSERVATION_APPROACH')
    return speed_profile(prefix,vehicle,max_speed=.6)
