"""Metric convex geometry. Rendering never participates in physics."""
import math
import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def segment_ray_distances(pose,segments,count=16,maximum=12.):
    """Vectorized exact intersections with finite known-map boundary segments."""
    lines=np.asarray(segments,float).reshape(-1,2,2)
    if not len(lines):return np.full(count,maximum)
    edges=lines[:,1]-lines[:,0];q=lines[:,0]-np.asarray(pose[:2])
    angles=np.arange(count)*2*math.pi/count+pose[2];directions=np.column_stack((np.cos(angles),np.sin(angles)))
    determinant=directions[:,0,None]*edges[None,:,1]-directions[:,1,None]*edges[None,:,0]
    safe=np.where(abs(determinant)>1e-10,determinant,1.)
    distance=(q[:,0]*edges[:,1]-q[:,1]*edges[:,0])[None,:]/safe
    fraction=(q[None,:,0]*directions[:,1,None]-q[None,:,1]*directions[:,0,None])/safe
    hit=(abs(determinant)>1e-10)&(distance>=0)&(fraction>=0)&(fraction<=1)
    return np.minimum(maximum,np.where(hit,distance,maximum).min(1))


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rectangle(x, y, yaw, front, rear, width):
    return np.array([[front, width/2], [-rear, width/2],
                     [-rear, -width/2], [front, -width/2]]) @ rotation(yaw).T + [x, y]


def box(item):
    if 'polygon' in item:return np.asarray(item['polygon'],float)
    return rectangle(item['x'], item['y'], item['yaw'], item['depth']/2,
                     item['depth']/2, item['width'])


def intersects(a, b, padding=0.):
    """SAT; padding expands separation intervals, conservatively including touch."""
    for p in (a, b):
        edges = np.roll(p, -1, axis=0) - p
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        ap, bp = a @ axes.T, b @ axes.T
        if np.any((ap.max(0) + padding < bp.min(0)) | (bp.max(0) + padding < ap.min(0))):
            return False
    return True


def contained(poly, bay, margin=0.):
    if 'polygon' in bay:
        boundary=np.asarray(bay['polygon'],float);edges=np.roll(boundary,-1,axis=0)-boundary
        signed_area=np.sum(boundary[:,0]*np.roll(boundary[:,1],-1)-boundary[:,1]*np.roll(boundary[:,0],-1))
        inward=np.column_stack((-edges[:,1],edges[:,0]))*np.sign(signed_area)
        inward/=np.linalg.norm(inward,axis=1)[:,None]
        distances=np.sum((np.asarray(poly)[:,None,:]-boundary[None,:,:])*inward[None,:,:],axis=2)
        return bool(np.all(distances>=margin-1e-9))
    local = (poly - [bay['x'], bay['y']]) @ rotation(bay['yaw'])
    return bool(np.all(np.abs(local) <= [bay['depth']/2-margin, bay['width']/2-margin]))


def ray_distances(pose, polygons, bounds, count=16, maximum=12.):
    """Exact segment/ray intersections, including the configured world boundary."""
    x0, x1, y0, y1 = bounds
    boundary = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    edges = [(a,b-a) for p in [*polygons,boundary] for a,b in zip(p,np.roll(p,-1,axis=0))]
    origin = np.asarray(pose[:2])
    result = []
    for angle in np.arange(count)*2*math.pi/count + pose[2]:
        d = np.array([math.cos(angle),math.sin(angle)])
        distance = maximum
        for a,e in edges:
            det = d[0]*e[1]-d[1]*e[0]
            if abs(det)<1e-10: continue
            q = a-origin
            t = (q[0]*e[1]-q[1]*e[0])/det
            u = (q[0]*d[1]-q[1]*d[0])/det
            if t>=0 and 0<=u<=1: distance=min(distance,t)
        result.append(distance)
    return np.asarray(result)


def paint_ray_distances(pose,polygons,count=16,maximum=12.):
    """Vectorized distances to finite paint strips; these are not solid obstacles."""
    if len(polygons)==0:return np.full(count,maximum)
    p=np.asarray(polygons,float);edges=np.roll(p,-1,axis=1)-p
    q=np.asarray(pose[:2])-p
    crosses=edges[:,:,0]*q[:,:,1]-edges[:,:,1]*q[:,:,0]
    if np.any(np.all(crosses>=-1e-10,axis=1)|np.all(crosses<=1e-10,axis=1)):
        return np.zeros(count)
    starts=p.reshape(-1,2);e=edges.reshape(-1,2);q=starts-np.asarray(pose[:2])
    angles=np.arange(count)*2*math.pi/count+pose[2]
    d=np.column_stack((np.cos(angles),np.sin(angles)))
    det=d[:,0,None]*e[None,:,1]-d[:,1,None]*e[None,:,0]
    safe=np.where(abs(det)>1e-10,det,1.)
    t=(q[:,0]*e[:,1]-q[:,1]*e[:,0])[None,:]/safe
    u=(q[None,:,0]*d[:,1,None]-q[None,:,1]*d[:,0,None])/safe
    hit=(abs(det)>1e-10)&(t>=0)&(u>=0)&(u<=1)
    return np.minimum(maximum,np.where(hit,t,maximum).min(axis=1))
