"""Shared Frenet quintic connection, in metres/radians, with no ROS dependency."""
import numpy as np


def candidate_transition(cfg,target,length,index=None):
    """Shorter minimum transition only for the two outer nominal slots."""
    scale=float(getattr(cfg,'outer_candidate_transition_scale',1.))
    if not np.isfinite(scale) or not .75<=scale<=1.:
        raise ValueError('Outer candidate transition scale must be 0.75..1.0')
    if scale==1.:return length
    count=int(getattr(cfg,'candidate_count',0));spacing=float(getattr(cfg,'candidate_spacing_m',0.))
    if count<3 or spacing<=0:return length
    # Refined targets inherit the nearest nominal slot; do not accidentally
    # apply the outer setting to the centre/return path or its small offsets.
    outer=(index in (0,count-1) if index is not None else
           abs(target)>=(count//2-.5)*spacing and abs(target)>1e-9)
    return length*scale if outer else length


def contact_transition_lengths(delta, contact_m, nominal, curvature_limit):
    """Shorter trials, longest first. The bound assumes a straight reference
    and zero endpoint derivatives; callers must check actual world curvature.
    Contact is ego travel to first body contact along the reference.
    """
    if contact_m is None or not 0 < contact_m < nominal or curvature_limit <= 0:
        return ()
    floor = np.sqrt((10 / np.sqrt(3)) * abs(delta) / curvature_limit)
    if floor <= 0 or floor >= nominal:
        return ()
    return tuple(sorted({float(max(floor, length)) for length in
                         (1.5 * contact_m, 1.25 * contact_m, contact_m, floor)
                         if length < nominal - .05}, reverse=True))


def frenet_curve(samples,positions,reference_yaw,lateral,slope,target,transition,initial_curvature=0.):
    a0=lateral;a1=slope*transition
    a2=.5*initial_curvature*transition**2*(1+slope**2)**1.5
    a3,a4,a5=np.linalg.solve(np.array([[1.,1.,1.],[3.,4.,5.],[6.,12.,20.]]),
                            np.array([target-a0-a1-a2,-a1-2*a2,-2*a2]))
    u=np.clip(np.asarray(samples)/transition,0.,1.)
    offset=a0+a1*u+a2*u**2+a3*u**3+a4*u**4+a5*u**5
    normals=np.column_stack([-np.sin(reference_yaw),np.cos(reference_yaw)])
    return positions+normals*offset[:,None]
