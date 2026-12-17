"""Observed-surface rectangle fitting; no semantic vehicle-size assumptions."""
import math
import numpy as np
from .detection_core import oriented_box


def fit_observed_box(points,prior_yaw=None):
    points=np.asarray(points,float)
    center,size,q=oriented_box(points)
    initial=2*math.atan2(q[2],q[3])
    # A single face cannot determine a full footprint. Keep the established
    # fitting behavior for degenerate or large structural observations.
    if size[1]<.2 or size[0]>8 or size[1]>4:return center,size,q
    origin=points[:,:2].mean(axis=0);xy=points[:,:2]-origin
    sample=xy[::max(1,len(xy)//512)]
    angles=np.r_[np.arange(-math.pi/2,0,math.pi/90),initial]
    if prior_yaw is not None:angles=np.r_[angles,prior_yaw]
    c,s=np.cos(angles),np.sin(angles)
    u=sample[:,0,None]*c+sample[:,1,None]*s
    v=-sample[:,0,None]*s+sample[:,1,None]*c
    lo_u,hi_u=u.min(axis=0),u.max(axis=0);lo_v,hi_v=v.min(axis=0),v.max(axis=0)
    areas=(hi_u-lo_u)*(hi_v-lo_v);minimum=max(float(size[0]*size[1]),.01)
    # L-shaped visible faces should lie near perpendicular box boundaries.
    residual=np.minimum(np.minimum(u-lo_u,hi_u-u),np.minimum(v-lo_v,hi_v-v))
    scores=np.minimum(residual,.25).mean(axis=0)+.025*np.maximum(0,areas/minimum-1)
    best=int(np.argmin(scores))
    if prior_yaw is not None and scores[-1]<=scores[best]+.008 and areas[-1]<=minimum*1.15:best=len(angles)-1
    yaw=float(angles[best]);c,s=math.cos(yaw),math.sin(yaw);axes=np.array([[c,-s],[s,c]])
    projected=xy@axes;lo,hi=projected.min(axis=0),projected.max(axis=0)
    footprint=hi-lo
    if footprint[1]>footprint[0]:
        yaw+=math.pi/2;axes=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        projected=xy@axes;lo,hi=projected.min(axis=0),projected.max(axis=0)
    center=np.r_[((lo+hi)/2)@axes.T+origin,(points[:,2].min()+points[:,2].max())/2]
    size=np.r_[hi-lo,np.ptp(points[:,2])]
    return center,size,np.array([0.,0.,math.sin(yaw/2),math.cos(yaw/2)])
