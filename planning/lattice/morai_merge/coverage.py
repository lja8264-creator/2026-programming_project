"""Conservative visibility extent from actual processed ground samples.

Sensor ROI is a cap, never evidence of clear space. Missing ground support or
an occupied footprint across a sight ray truncates the contiguous lane view.
"""
import math
import numpy as np
from scipy.spatial import cKDTree


def pose_at(history,stamp):
    samples=sorted(history,key=lambda x:x[0])
    for t,pose in samples:
        if abs(t-stamp)<1e-6:return np.asarray(pose,float)
    for (a,p),(b,q)in zip(samples,samples[1:]):
        if a<stamp<b and b-a<=.25:
            p=np.asarray(p,float);q=np.asarray(q,float);u=(stamp-a)/(b-a)
            yaw=p[2]+u*((q[2]-p[2]+math.pi)%(2*math.pi)-math.pi)
            result=[p[0]+u*(q[0]-p[0]),p[1]+u*(q[1]-p[1]),yaw]
            if len(p)>3 and len(q)>3:result.append(p[3]+u*(q[3]-p[3]))
            return np.array(result)
    raise ValueError('Ground scan pose not bracketed by observations')


def _ray_blocked(origin,point,polygons):
    edge=point-origin
    lo=np.minimum(origin,point);hi=np.maximum(origin,point)
    for polygon,lower,upper in polygons:
        if upper[0]<lo[0]or lower[0]>hi[0]or upper[1]<lo[1]or lower[1]>hi[1]:continue
        # Ray crossing polygon edges (including endpoints), not an AABB.
        a=np.asarray(polygon,float);b=np.roll(a,-1,axis=0);v=b-a
        cross=edge[0]*v[:,1]-edge[1]*v[:,0]
        rel=a-origin
        t=np.divide(rel[:,0]*v[:,1]-rel[:,1]*v[:,0],cross,
                    out=np.full(len(a),np.inf),where=np.abs(cross)>1e-9)
        u=np.divide(rel[:,0]*edge[1]-rel[:,1]*edge[0],cross,
                    out=np.full(len(a),np.inf),where=np.abs(cross)>1e-9)
        if np.any((t>0.)&(t<.98)&(u>=0.)&(u<=1.)):return True
    return False


def lane_visibility(target,pose,scan_pose,ground,roi,polygons,*,width=3.5,maximum=150.,step=2.):
    ground=np.asarray(ground,float)
    if ground.ndim!=2 or ground.shape[1]<2 or not np.isfinite(ground).all()or len(ground)<20:
        raise ValueError('Insufficient processed ground samples')
    if len(roi)!=4 or not all(math.isfinite(float(v))for v in roi):raise ValueError('Invalid detector ROI')
    xmin,xmax,ymin,ymax=roi
    if not xmin<0<xmax or not ymin<0<ymax:raise ValueError('Invalid detector ROI bounds')
    at=target.project(pose[:2],unique=True);tree=cKDTree(ground[:,:2])
    polygons=[(np.asarray(p,float),np.min(p,axis=0),np.max(p,axis=0))for p in polygons]
    c,s=math.cos(scan_pose[2]),math.sin(scan_pose[2]);axes=np.array([[c,-s],[s,c]])
    result=[]
    for direction in (1.,-1.):
        visible=0.
        for distance in np.arange(step,maximum+.01,step):
            station=at.station+direction*distance
            if not 0<=station<=target.length:break
            point=target.at(station)[:2];heading=target.heading(station)
            normal=np.array([-math.sin(heading),math.cos(heading)])
            samples=point+np.array([-.35*width,0.,.35*width])[:,None]*normal
            local=(samples-np.asarray(scan_pose[:2]))@axes
            if (np.any(local[:,0]<xmin)or np.any(local[:,0]>xmax)
                    or np.any(local[:,1]<ymin)or np.any(local[:,1]>ymax)):break
            radius=min(1.,.4+.008*float(np.max(np.linalg.norm(local,axis=1))))
            gaps,_=tree.query(local)
            if np.any(gaps>radius):break
            if any(_ray_blocked(np.asarray(scan_pose[:2]),point,polygons)for point in samples):break
            visible=float(distance)
        result.append(visible)
    return dict(valid=True,occluded=False,front_m=result[0],rear_m=result[1],
                source='PROCESSED_GROUND_AND_OCCUPIED_SIGHT_RAYS',roi=list(roi))
