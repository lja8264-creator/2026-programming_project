"""Small road-certified map-reference conditioning, not execution authority."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .lattice_core import vehicle_samples


def regularize_route(xy,road,cfg,sigma_m=6.,max_deviation_m=.75):
    xy=np.asarray(xy,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
        raise ValueError('Invalid route regularization geometry')
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(lengths<=1e-6) or not all(math.isfinite(x) and x>0 for x in (sigma_m,max_deviation_m)):
        raise ValueError('Invalid route regularization policy')
    audit=dict(accepted=False,reason='KEEP_ORIGINAL',sigma_m=sigma_m,max_deviation_m=max_deviation_m)
    if road is None:return xy.copy(),audit
    arc=np.r_[0.,np.cumsum(lengths)];step=float(np.median(lengths))
    proposed=gaussian_filter1d(xy,sigma_m/step,axis=0,mode='nearest',truncate=3.)
    edge=np.clip(np.minimum(arc,arc[-1]-arc)/8.,0.,1.)
    edge=edge**3*(10.-15.*edge+6.*edge**2)
    trial=xy+(proposed-xy)*edge[:,None];trial[0]=xy[0];trial[-1]=xy[-1]
    deviation=float(np.max(np.linalg.norm(trial-xy,axis=1)))
    if deviation>max_deviation_m:
        audit['reason']='DEVIATION_BOUND';return xy.copy(),audit
    ds=np.linalg.norm(np.diff(trial,axis=0),axis=1)
    if np.any(ds<=1e-6):return xy.copy(),audit
    yaw=np.unwrap(np.arctan2(np.gradient(trial[:,1]),np.gradient(trial[:,0])))
    if not road.contains(vehicle_samples(trial,yaw,cfg,0.),yaw):
        audit['reason']='ROAD_CERTIFICATE_FAILED';return xy.copy(),audit
    audit.update(accepted=True,reason='FULL_BODY_ROAD_CERTIFIED',actual_max_deviation_m=deviation)
    return trial,audit
