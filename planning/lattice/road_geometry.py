"""Display-only road ribbons from MGeo XYZ centerlines and width metadata."""
import numpy as np


def road_ribbon(points, width_start=3.5, width_end=3.5):
    xyz=np.asarray(points,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<2 or not np.isfinite(xyz).all():
        raise ValueError('Invalid XYZ centerline')
    if not all(np.isfinite(v) and 1.<=v<=10. for v in (width_start,width_end)):
        raise ValueError('Invalid display lane width')
    xyz=xyz[np.r_[True,np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1)>.001]]
    if len(xyz)<2:return np.empty((0,3))
    tangent=np.gradient(xyz[:,:2],axis=0);norm=np.linalg.norm(tangent,axis=1)
    if np.any(norm<1e-8):raise ValueError('Degenerate road tangent')
    normal=np.column_stack([-tangent[:,1],tangent[:,0]])/norm[:,None]
    width=np.linspace(width_start,width_end,len(xyz))
    left=xyz.copy();right=xyz.copy()
    left[:,:2]+=normal*width[:,None]/2;right[:,:2]-=normal*width[:,None]/2
    # Tiny display offset avoids z-fighting; this is not a surveyed road surface.
    left[:,2]-=.04;right[:,2]-=.04
    return np.stack([left[:-1],right[:-1],left[1:],right[:-1],right[1:],left[1:]],axis=1).reshape(-1,3)
