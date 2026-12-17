"""One estimated box and explicit uncertain occupied footprint for every consumer."""
import math
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from .box_fitting import fit_observed_box


def estimated_box(track):
    center=track['center'].copy();size=track['size'].copy();yaw=float(track['yaw'])
    cache=track.get('render_cache',{})
    if track.get('coasting') and 'box' in cache and not track.get('structure'):
        old,size,old_yaw,model=cache['box'];center=old+(track['center']-model);yaw=old_yaw+track.get('coast_yaw_delta',0.)
    support=track.get('support_points')
    if support is not None and len(support)>=4 and not track.get('coasting') and not track.get('pillar'):
        observed=track.get('observed_box')
        if observed is None:
            c,s,q=fit_observed_box(support);observed=(c,s,2*math.atan2(q[2],q[3]))
        c,s,angle=observed;error=abs((angle-yaw+math.pi/2)%math.pi-math.pi/2);ratio=s/np.maximum(size,.15)
        if s[1]>.6 and s[0]>2.5 and (track.get('heading_uncertain') or error>math.radians(15) or np.any((ratio<.7)|(ratio>1.35))):
            center,size,yaw=c.copy(),s.copy(),float(angle)
    return center,size,yaw


def occupied_geometry(track):
    center,size,yaw=estimated_box(track);points=track.get('support_points')
    partial=bool(track.get('partial_observation') or track.get('heading_uncertain') or (not track.get('structure') and not track.get('surface_only') and (min(size[:2])<.35 or size[2]<.5)))
    covariance=np.asarray(track.get('cov',np.diag([.25,.25,9.,9.])))
    sigma=math.sqrt(max(0.,float(np.linalg.eigvalsh(covariance[:2,:2]).max())))
    uncertainty=.15+2.*sigma+(.35 if partial else 0.)
    if track.get('structure') or track.get('surface_only'):uncertainty=.15+sigma
    c,s=math.cos(yaw),math.sin(yaw);axes=np.array([[c,-s],[s,c]])
    corners=np.array([[x,y] for x in (-size[0]/2,size[0]/2) for y in (-size[1]/2,size[1]/2)])@axes.T+center[:2]
    base=corners
    if points is not None and len(points)>=2:
        base=np.asarray(points)[:,:2] if track.get('structure') or track.get('surface_only') else np.vstack([corners,np.asarray(points)[:,:2]])
    angle=np.arange(8)*math.pi/4
    offset=uncertainty*np.column_stack([np.cos(angle),np.sin(angle)])
    expanded=(base[:,None,:]+offset[None,:,:]).reshape(-1,2)
    try:polygon=expanded[ConvexHull(expanded).vertices]
    except QhullError:polygon=expanded
    verified=bool(track.get('motion_verified'))
    velocity=np.asarray(track.get('velocity',np.zeros(3))).copy() if verified else np.zeros(3)
    rate=.05 if track.get('motion_state')=='stopped' else .15 if verified else .3
    return center,size,yaw,polygon,uncertainty,velocity,rate,partial
