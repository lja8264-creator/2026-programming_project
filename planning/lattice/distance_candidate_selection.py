"""Seven-slot avoidance policy measured from the front bumper in metres."""
import math
import numpy as np
from .candidate_display import observed_outline


def distance_pair(distance_m):
    if not math.isfinite(distance_m) or distance_m<0:raise ValueError('Invalid obstacle distance')
    if distance_m>=3.:return (2,4)
    if distance_m>=2.:return (1,5)
    return (0,6)


def stable_distance_pair(distance_m,previous=None,hysteresis_m=0.):
    """Schmitt thresholds; first observation still uses the exact 2/3m rule."""
    raw=distance_pair(distance_m)
    if previous not in ((2,4),(1,5),(0,6)):return raw
    if previous==(2,4):
        if distance_m>=3.-hysteresis_m:return previous
        return (1,5) if distance_m>=2.-hysteresis_m else (0,6)
    if previous==(0,6):
        if distance_m<2.+hysteresis_m:return previous
        return (1,5) if distance_m<3.+hysteresis_m else (2,4)
    if distance_m>=3.+hysteresis_m:return (2,4)
    if distance_m<2.-hysteresis_m:return (0,6)
    return previous


def distance_groups(distance_m,previous=None,hysteresis_m=0.):
    preferred=stable_distance_pair(distance_m,previous,hysteresis_m)
    if preferred==(2,4):return ((2,4),(1,5),(0,6))
    if preferred==(1,5):return ((1,5),(0,6),(2,4))
    return ((0,6),(1,5),(2,4))


def distance_selection(pose,blockers,front,previous=None,hysteresis_m=0.):
    """Ignore rear-only objects; callers supply only global-route blockers."""
    pose=np.asarray(pose,float)
    forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
    ahead=[]
    for index,obj in enumerate(blockers):
        along=(observed_outline(obj)-pose[:2])@forward
        if float(along.max())<0:continue
        ahead.append((max(0.,float(along.min())-front),int(obj.get('id',index))))
    if not ahead:return dict(active=False,distance_m=None,allowed_indices=[],blocking_obstacle_ids=[])
    distance=min(value for value,_ in ahead)
    groups=distance_groups(distance,previous,hysteresis_m)
    return dict(active=True,distance_m=distance,preferred_indices=list(groups[0]),
        candidate_groups=[list(group) for group in groups],
        allowed_indices=[index for group in groups for index in group],fallback_used=False,
        blocking_obstacle_ids=[ident for value,ident in ahead if abs(value-distance)<1e-6],
        distance_basis='FRONT_BUMPER_TO_BLOCKING_OUTLINE_ALONG_VEHICLE_HEADING',
        raw_preferred_indices=list(distance_pair(distance)),hysteresis_m=hysteresis_m,selected_index=None)
