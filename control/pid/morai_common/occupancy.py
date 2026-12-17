"""Validate and decode the canonical obstacle topic without ROS dependencies."""
import math
import numpy as np


def stamp_seconds(stamp):return stamp.sec+stamp.nanosec/1e9


def decode_occupancy(message,now,frame,map_id,max_age=.5):
    stamp=stamp_seconds(message.header.stamp)
    if not message.valid:raise ValueError('Canonical obstacle input invalid: '+message.status)
    if message.header.frame_id!=frame or message.map_id!=map_id:raise ValueError('Canonical obstacle frame/map mismatch')
    if not math.isfinite(stamp) or stamp<=0 or not math.isfinite(now) or now<stamp:
        raise ValueError('Canonical obstacle input stale')
    if max_age is not None and now-stamp>max_age:raise ValueError('Canonical obstacle input stale')
    if len(message.objects)>200:raise ValueError('Canonical obstacle overload')
    objects=[];identifiers=set()
    for item in message.objects:
        if item.id in identifiers:raise ValueError('Duplicate canonical track ID')
        identifiers.add(item.id)
        p=item.pose.position;q=item.pose.orientation
        values=np.array([p.x,p.y,p.z,q.x,q.y,q.z,q.w,item.size.x,item.size.y,item.size.z,item.velocity.x,item.velocity.y,item.uncertainty_m,item.velocity_uncertainty_mps,item.turn_rate_rps])
        polygon=np.array([[v.x,v.y] for v in item.occupied_footprint],float)
        norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
        if (not np.isfinite(values).all() or not .99<=norm<=1.01 or np.min(values[7:10])<0
                or item.uncertainty_m<0 or item.velocity_uncertainty_mps<0
                or not 3<=len(polygon)<=1024 or not np.isfinite(polygon).all()):raise ValueError('Invalid canonical obstacle geometry')
        seen=stamp_seconds(item.last_observed_stamp)
        if not 0<=stamp-seen<=.4:raise ValueError('Canonical observation age invalid')
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
        velocity=np.array([item.velocity.x,item.velocity.y]) if item.motion_verified else np.zeros(2)
        age=now-stamp;polygon=polygon+velocity*age
        c,s=math.cos(yaw),math.sin(yaw);axes=np.array([[c,-s],[s,c]])
        projected=polygon@axes;lo=projected.min(axis=0);hi=projected.max(axis=0)
        rate=max(0.,float(item.velocity_uncertainty_mps));turn=float(item.turn_rate_rps)
        radius=float(np.linalg.norm(hi-lo))/2
        objects.append({'id':int(item.id),'source_id':int(item.source_id),'center':np.r_[((lo+hi)/2)@axes.T,p.z],
                        'size':np.r_[hi-lo,item.size.z],'yaw':yaw,'polygon':polygon,'velocity':velocity,
                        'velocity_uncertainty':rate,'turn_rate':turn,
                        'fresh_vehicle_motion':bool(item.motion_verified and not item.coasting
                            and not item.structure and not item.partial_observation and not item.surface_only
                            and now-seen<=.2 and message.status=='SCAN_TIME_EXECUTION_OCCUPANCY'
                            and 2.8<=item.size.x<=6.5 and 1.1<=item.size.y<=2.6 and .65<=item.size.z<=2.8),
                        'extra_padding':age*(rate+abs(turn)*radius),
                        'partial':bool(item.partial_observation),'surface_only':bool(item.surface_only),'last_observed':seen})
    return objects,(message.header.stamp.sec,message.header.stamp.nanosec)
