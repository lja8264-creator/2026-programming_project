"""Observed polygon-to-physical-body gap; not a future collision certificate."""
import math
import numpy as np
from .continuous_collision import _convex_polygon,_distance2


def observed_body_clearance(pose,objects,envelope):
    pose=np.asarray(pose,float)
    if pose.shape not in [(3,),(4,)] or not np.isfinite(pose).all():raise ValueError('Invalid body pose')
    f=np.array([math.cos(pose[2]),math.sin(pose[2])]);left=np.array([-f[1],f[0]])
    body=pose[:2]+np.array([envelope.front,envelope.front,-envelope.rear,-envelope.rear])[:,None]*f
    body+=np.array([envelope.half_width,-envelope.half_width,-envelope.half_width,envelope.half_width])[:,None]*left
    minimum=float('inf')
    for item in objects:
        polygon=np.asarray(item.get('polygon'),float);padding=float(item.get('extra_padding',0.))
        if polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all() or not math.isfinite(padding):
            raise ValueError('Invalid observed body geometry')
        distance=math.sqrt(_distance2(body,_convex_polygon(polygon)))
        minimum=min(minimum,max(0.,distance-max(0.,padding)))
    return minimum
