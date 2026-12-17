"""Conservative route/observed-footprint overlap for visualization only."""
import numpy as np


def intersects_route(center,size,yaw,points,half_width):
    """Polyline intersects upright OBB expanded by route corridor half-width.

    Test entire segments, not just route vertices or the object's center.
    Square expansion is deliberately conservative near rectangle corners.
    """
    c,s=np.cos(yaw),np.sin(yaw)
    local=(np.asarray(points)[:,:2]-np.asarray(center)[:2])@np.array([[c,-s],[s,c]])
    a=local[:-1];delta=local[1:]-a
    bounds=np.maximum(np.asarray(size)[:2],0)/2+half_width
    lo=np.zeros(len(a));hi=np.ones(len(a));valid=np.ones(len(a),bool)
    for axis in range(2):
        parallel=np.abs(delta[:,axis])<1e-12
        valid &= ~parallel | (np.abs(a[:,axis])<=bounds[axis])
        divisor=np.where(parallel,1.,delta[:,axis])
        t0=(-bounds[axis]-a[:,axis])/divisor
        t1=(bounds[axis]-a[:,axis])/divisor
        lo=np.maximum(lo,np.where(parallel,-np.inf,np.minimum(t0,t1)))
        hi=np.minimum(hi,np.where(parallel,np.inf,np.maximum(t0,t1)))
    return bool(np.any(valid & (lo<=hi)))
