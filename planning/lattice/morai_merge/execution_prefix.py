"""Finite merge prefixes checked with the same timed occupancy as execution."""
import hashlib
import numpy as np
from morai_common.collision import collision_mask
from .merge_motion import timed_motion_hits


def checked_merge_prefix(path,pose,objects,validator,speed):
    audit=dict(model='MERGE_TIME_ALIGNED_EXECUTION_PREFIX',accepted=False,terminal=False)
    original_target=validator.target_mps
    try:
        xy=np.asarray(path['xy'],float);yaw=np.asarray(path['yaw'],float)
        if (xy.ndim!=2 or xy.shape[1]!=2 or not 3<=len(xy)<=1000
                or yaw.shape!=(len(xy),)or not np.isfinite(xy).all()or not np.isfinite(yaw).all()):
            raise ValueError('INVALID_MERGE_PREFIX_GEOMETRY')
        lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        if np.any(lengths<=1e-6)or np.any(lengths>1.):raise ValueError('DISCONNECTED_MERGE_PREFIX')
        arc=np.r_[0.,np.cumsum(lengths)]
        valid,reason=validator.validate(path,pose,objects)
        audit.update(original_validation_reason=reason,source_point_count=len(xy),source_length_m=float(arc[-1]),
            source_geometry_digest=hashlib.sha256(np.asarray(xy,dtype='<f8').tobytes()).hexdigest())
        if valid or reason not in ('FULL_BODY_COLLISION','MERGE_PREDICTED_BODY_COLLISION'):
            audit['reason']='NOT_FUTURE_MERGE_COLLISION';return None,speed,audit
        moving,static=validator._parts(objects)
        mask=collision_mask(xy,yaw,static,validator.cfg)
        future=validator.future_moving(moving,pose)
        if future:
            mask|=timed_motion_hits(path,pose,future,validator.cfg,validator.target_mps,
                following=validator.following,gap_m=validator.follow_gap_m,
                future_cruise_mps=validator.future_cruise_mps)
        indices=np.flatnonzero(mask)
        if not len(indices):audit['reason']='NO_TIMED_COLLISION_BOUNDARY';return None,speed,audit
        stop=int(indices[0]);audit.update(first_collision_index=stop,first_collision_station_m=float(arc[stop]))
        if stop<3:audit['reason']='INSUFFICIENT_CLEAR_PREFIX';return None,speed,audit
        prefix=dict(path,xy=xy[:stop].copy(),yaw=yaw[:stop].copy(),terminal=False,
            window_limited=True,braking_prefix=True)
        limit=min(float(speed),validator.finite_prefix_speed(prefix,pose,float(speed)))
        if not np.isfinite(limit)or limit<=.05:audit['reason']='NO_PREFIX_BRAKING_SPACE';return None,speed,audit
        # The shorter checked end lowers speed and changes arrival times. The
        # full validator, including every object and road/body check, must pass
        # again at that actual speed before this prefix can be driven.
        validator.target_mps=limit
        valid,reason=validator.validate(prefix,pose,objects)
        audit['prefix_validation_reason']=reason
        if not valid:audit['reason']='SHORTENED_MERGE_RECHECK_FAILED';return None,speed,audit
        audit.update(accepted=True,reason='CHECKED_MERGE_PREFIX',prefix_point_count=stop,
            prefix_length_m=float(arc[stop-1]),target_speed_mps=limit)
        return prefix,limit,audit
    finally:
        validator.target_mps=original_target
