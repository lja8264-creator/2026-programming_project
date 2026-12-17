"""Splice one committed merge into the original destination reference."""
import math
import numpy as np
from morai_navigation.committed_reference import reference_packet,decode_reference
from morai_navigation.local_route_core import LocalRouteSelector
from .geometry import Line,angle_delta
from .merge_motion import MergeMotionValidator
from .connector import crop_committed


def build_reference(route,path,section,pose,objects,road,cfg,target_speed,now,generation,rear_yield):
    original=Line([[p.pose.position.x,p.pose.position.y]for p in route.poses])
    xy=np.asarray(path['xy']);yaw=np.asarray(path['yaw'])
    if path.get('terminal')and np.linalg.norm(xy[-1]-original.points[-1,:2])<1e-6:
        prefix=xy.copy();resume=original.length
    else:
        desired=min(original.length,section.end_s+20.)
        i=int(np.argmin(np.linalg.norm(xy-original.at(desired)[:2],axis=1)))
        anchor=xy[i];at=original.project(anchor,unique=True)
        if (at.station<section.end_s+2. or at.distance>.4
                or abs(angle_delta(yaw[i],at.heading))>.15):raise ValueError('WAIT_ALIGNED_REFERENCE_JOIN')
        length=min(20.,original.length-at.station)
        if length<2.:raise ValueError('WAIT_REFERENCE_JOIN_SPACE')
        s=np.linspace(0.,length,int(math.ceil(length/.5))+1);u=s/length
        base=np.array([original.at(at.station+v)[:2]for v in s])
        directions=np.unwrap([original.heading(at.station+v)for v in s])
        fade=1-10*u**3+15*u**4-6*u**5
        slope=math.tan(angle_delta(float(yaw[i]),at.heading))
        offsets=at.lateral*fade+slope*length*(u-6*u**3+8*u**4-3*u**5)
        blend=base+offsets[:,None]*np.c_[-np.sin(directions),np.cos(directions)]
        blend+=(anchor-blend[0])*fade[:,None];blend[-1]=original.at(at.station+length)[:2]
        prefix=np.r_[xy[:i+1],blend[1:]];resume=at.station+length
    angles=np.unwrap(np.arctan2(np.gradient(prefix[:,1]),np.gradient(prefix[:,0])))
    base=LocalRouteSelector(original.points[:,:2],road,cfg)
    validator=MergeMotionValidator(base);validator.enabled=True;validator.target_mps=target_speed
    validator.future_cruise_mps=cfg.cruise_mps;validator.rear_yield_admission=rear_yield
    validator.committed_tracking=rear_yield
    proof=crop_committed(dict(xy=prefix,yaw=angles,global_follow=False),pose)
    valid,reason=validator.validate(proof,pose,objects)
    if not valid:raise ValueError('REFERENCE_JOIN_REJECTED: '+reason)
    links=list(route.link_ids)
    if section.target_link not in links:links.insert(links.index(section.ramp_link)+1,section.target_link)
    raw=reference_packet(route,prefix,resume,generation,section.key,links,now)
    return dict(raw=raw,data=decode_reference(raw,route,road,cfg,now))
