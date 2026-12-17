"""Explicit, stationary-only steering alignment lease; never motion authority."""
import math
import numpy as np


def checked_alignment(proposal,now,frame,map_id,route_stamp,pose,max_angle):
    if not isinstance(proposal,dict):raise ValueError('No checked steering alignment proposal')
    finite=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    stamp=proposal.get('stamp');angle=proposal.get('angle_rad');origin=proposal.get('pose')
    if (not finite(stamp) or not 0<=now-stamp<=.3 or not finite(angle) or abs(angle)>max_angle
            or proposal.get('frame_id')!=frame or type(proposal.get('map_id')) is not int
            or proposal['map_id']!=map_id or proposal.get('route_stamp')!=route_stamp
            or not isinstance(origin,list) or len(origin)!=3 or not all(finite(v) for v in origin)
            or np.linalg.norm(np.asarray(origin[:2])-pose[:2])>.1
            or abs((origin[2]-pose[2]+math.pi)%(2*math.pi)-math.pi)>.05
            or abs(pose[3])>=.05):
        raise ValueError('Steering alignment proposal stale, mismatched or vehicle moving')
    return float(angle)
