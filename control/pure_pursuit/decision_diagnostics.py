"""Expose motion decisions without labelling map/geometry errors as obstacles."""
from collections import Counter


def decision_status(status,valid,blocked,paths,mode=None):
    counts=Counter()
    for p in paths:
        if p.get('preview'):
            counts['preview']+=1
            if p.get('obstacle_blocked'):counts['collision']+=1
        elif p.get('valid'):counts['available']+=1
        elif p.get('obstacle_blocked'):counts['collision']+=1
        else:counts['geometry']+=1
    if status=='FINISHED':scene='ARRIVED'
    elif not valid:scene='STOP_INPUT_OR_ROUTE'
    elif blocked:
        if 'path changed during calculation' in status:scene='STOP_REVALIDATION'
        elif 'GLOBAL_TRAJECTORY' in status:scene='STOP_GLOBAL_TRAJECTORY'
        elif counts['collision']:scene='STOP_NO_SAFE_PATH'
        else:scene='STOP_PLAN_GEOMETRY'
    elif status=='RETURN_GLOBAL':scene='RETURN_GLOBAL'
    elif status=='FOLLOW_GLOBAL_CHANGE':scene='FOLLOW_GLOBAL_CHANGE'
    elif status=='CONTINUE_LOCAL':scene='CONTINUE_LOCAL'
    elif status in ('CHANGE_LANE','AVOID','SLOW_AVOID'):scene='AVOID_OBSTACLE'
    elif status in ('RECENTER','RECENTER_GLOBAL'):scene='RECENTER_GLOBAL'
    elif mode=='KEEP_NEW_LANE':scene='PASS_OBSTACLE'
    else:scene='FOLLOW_GLOBAL'
    return {'scene':scene,'reason':status,'valid':bool(valid),'blocked':bool(blocked),'candidate_counts':dict(counts)}
