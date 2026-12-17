"""Bind merge motion interpretation to the same fresh occupancy packet."""
import math
import numpy as np
from morai_common.occupancy import decode_occupancy


def proxy_ids(status):
    text=next((s.split('=',1)[1]for s in status.split()if s.startswith('merge_proxy_ids=')),'')
    return {int(v)for v in text.split(',')if v.isdigit()}


def mark_scope(message,route_key,following,gap_m,rear_yield=False,rear_wait=False,accident_id=None,transition_end=None):
    message.status+=' merge_scope='+','.join(map(str,[*route_key,int(following),float(gap_m)]))
    if rear_yield:message.status+=' merge_rear_yield=1'
    if rear_wait:message.status+=' merge_rear_wait=1'
    if accident_id is not None:message.status+=f" accident_vehicle_id={int(accident_id)}"
    if transition_end is not None:
        x,y=transition_end
        message.status+=f" accident_transition_end={float(x):.9f},{float(y):.9f}"
    return message


def read_scope(message,now,route_key,frame,map_id,max_age=.5):
    tokens=[s.split('=',1)[1]for s in message.status.split()if s.startswith('merge_scope=')]
    if not tokens:return None
    if len(tokens)!=1:raise ValueError('INVALID_MERGE_EXECUTION_SCOPE')
    try:
        sec,ns,follow,gap=tokens[0].split(',');key=[int(sec),int(ns)];gap=float(gap)
        if follow not in ('0','1')or not .5<=gap<=30. or not 0<=key[1]<10**9:raise ValueError()
    except (ValueError,TypeError):raise ValueError('INVALID_MERGE_EXECUTION_SCOPE')from None
    stamp=message.header.stamp.sec+message.header.stamp.nanosec/1e9
    if (not message.valid or message.header.frame_id!=frame or message.map_id!=map_id
            or key!=list(route_key)or not math.isfinite(stamp)or stamp<=0 or now<stamp
            or (max_age is not None and now-stamp>max_age)):return None
    result=dict(following=follow=='1',gap_m=gap)
    modes=[s.split('=',1)[1]for s in message.status.split()if s.startswith('merge_rear_yield=')]
    if modes:
        if modes!=['1']:raise ValueError('INVALID_MERGE_REAR_YIELD_SCOPE')
        result['rear_yield']=True
    waits=[s.split('=',1)[1]for s in message.status.split()if s.startswith('merge_rear_wait=')]
    if waits:
        if waits!=['1']:raise ValueError('INVALID_MERGE_REAR_WAIT_SCOPE')
        result['rear_wait']=True
    ids=[s.split('=',1)[1] for s in message.status.split() if s.startswith('accident_vehicle_id=')]
    if ids:
        if len(ids)!=1 or not ids[0].isdigit() or not 0x40000000<=int(ids[0])<=0x4000ffff:
            raise ValueError('INVALID_ACCIDENT_VEHICLE_SCOPE')
        result['accident_id']=int(ids[0])
    ends=[s.split('=',1)[1] for s in message.status.split() if s.startswith('accident_transition_end=')]
    if ends:
        if len(ends)!=1 or not ids:raise ValueError('INVALID_ACCIDENT_TRANSITION_END')
        end=tuple(map(float,ends[0].split(',')))
        if len(end)!=2 or not all(map(math.isfinite,end)):raise ValueError('INVALID_ACCIDENT_TRANSITION_END')
        result['transition_end']=end
    return result


def decode_execution(message,now,frame,map_id,max_age=.5):
    objects,key=decode_occupancy(message,now,frame,map_id,max_age)
    identifiers=proxy_ids(message.status)
    rates={};tokens=[s.split('=',1)[1]for s in message.status.split()if s.startswith('merge_clock_rates=')]
    valid_ids={o['id']for o in objects}
    try:
        for row in tokens[-1].split(';')if tokens else []:
            if not row:continue
            identifier,x,y=row.split(',');identifier=int(identifier);rate=np.array([float(x),float(y)])
            if not np.isfinite(rate).all()or np.linalg.norm(rate)>250.:raise ValueError()
            if identifier in valid_ids:rates[identifier]=rate
    except (ValueError,TypeError):raise ValueError('INVALID_MERGE_CLOCK_RATES')from None
    age=now-(message.header.stamp.sec+message.header.stamp.nanosec/1e9)
    for obj in objects:
        obj['merge_direction_verified']=bool(0x40000000<=obj['id']<0x60000000 or obj['id']in identifiers)
        if obj['id']in rates:
            # Packet timestamps advance in wall time under simulator lag;
            # physical velocity is reserved for FUTURE simulation trajectories.
            # Position alignment uses the measured wall-time displacement rate.
            correction=(rates[obj['id']]-obj['velocity'])*age
            obj['polygon']=obj['polygon']+correction
            obj['center']=obj['center']+np.r_[correction,0.]
    return objects,key
