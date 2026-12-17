"""Keep execution phase and curvature policy across the existing LocalPlan wire.

The explicit return variant uses the unchanged string status field. Older
executors interpret an unknown variant conservatively as a local curve. The
diagnostic execution_state stays RETURN_GLOBAL in either case.
"""

GLOBAL_RETURN_STATUS='RETURN_GLOBAL_GLOBAL_REFERENCE'
SMOOTH_RETURN_STATUS='RETURN_GLOBAL_SMOOTH'
BRAKING_PREFIX_SUFFIX=':BRAKING_PREFIX'


def path_status(state,path):
    state=state.removesuffix(BRAKING_PREFIX_SUFFIX)
    if state=='RETURN_GLOBAL' and path is not None and path.get('global_follow',False):
        state=GLOBAL_RETURN_STATUS
    if state=='RETURN_GLOBAL' and path is not None and path.get('smooth_return',False):
        state=SMOOTH_RETURN_STATUS
    if path is not None and path.get('braking_prefix',False):
        state+=BRAKING_PREFIX_SUFFIX
    return state


def global_reference(status):
    return status.removesuffix(BRAKING_PREFIX_SUFFIX) in ('FOLLOW_GLOBAL',GLOBAL_RETURN_STATUS)


def smooth_return(status):return status.removesuffix(BRAKING_PREFIX_SUFFIX)==SMOOTH_RETURN_STATUS


def braking_prefix(status):
    return (status.endswith(BRAKING_PREFIX_SUFFIX) and
            status.removesuffix(BRAKING_PREFIX_SUFFIX) in
            ('FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL',GLOBAL_RETURN_STATUS,SMOOTH_RETURN_STATUS))
