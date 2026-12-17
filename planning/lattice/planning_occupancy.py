"""ROS serialization of the exact current occupancy used by local execution."""
import math
import numpy as np
from rclpy.time import Time
from geometry_msgs.msg import Point
from vehicle_state_interface_msgs.msg import TrackedObstacles,TrackedObstacle
from morai_common.occupancy import stamp_seconds
from .candidate_collision import occupied_polygon


def inherit_source_metadata(objects,message):
    """Keep canonical source flags without changing decoded collision geometry.

    Only callers which decoded this exact canonical message may use this. Raw
    scan snapshots must never borrow class/motion flags from another message.
    """
    source={int(item.id):item for item in message.objects}
    if len(source)!=len(message.objects) or len(source)!=len(objects):
        raise ValueError('Canonical metadata identity mismatch')
    result=[]
    for obj in objects:
        item=source.get(obj['id'])
        if item is None or int(item.source_id)!=obj['source_id']:
            raise ValueError('Canonical metadata identity mismatch')
        velocity=np.array([item.velocity.x,item.velocity.y],float)
        uncertainty=float(item.uncertainty_m)
        if not np.isfinite(velocity).all() or not math.isfinite(uncertainty) or uncertainty<0:
            raise ValueError('Invalid canonical metadata')
        result.append(dict(obj,source_velocity=velocity,source_motion_verified=bool(item.motion_verified),
            source_uncertainty_m=uncertainty,coasting=bool(item.coasting),structure=bool(item.structure),
            partial=bool(item.partial_observation),surface_only=bool(item.surface_only),
            support=np.array([[p.x,p.y,p.z]for p in item.observed_points],float).reshape(-1,3)))
    return result


def occupancy_message(objects,stamp,frame,map_id,now):
    msg=TrackedObstacles();msg.header.frame_id=frame;msg.header.stamp=stamp;msg.map_id=map_id;msg.valid=True;msg.status='SCAN_TIME_EXECUTION_OCCUPANCY'
    age=now-stamp_seconds(stamp)
    for ident,obj in enumerate(objects):
        item=TrackedObstacle();item.id=ident;item.source_id=int(obj.get('source_id',obj.get('id',ident)))
        velocity=np.asarray(obj.get('velocity',[0.,0.]),float);size=np.asarray(obj['size']);center=np.asarray(obj['center'])
        rate=float(obj.get('velocity_uncertainty',0.));turn=float(obj.get('turn_rate',0.))
        growth=rate+abs(turn)*float(np.linalg.norm(size[:2]))/2
        source=dict(obj,extra_padding=max(0.,obj.get('extra_padding',0.)-age*growth))
        polygon=occupied_polygon(source)-velocity*age
        item.pose.position=Point(x=float(center[0]-velocity[0]*age),y=float(center[1]-velocity[1]*age),z=float(center[2]))
        item.pose.orientation.z=math.sin(obj['yaw']/2);item.pose.orientation.w=math.cos(obj['yaw']/2)
        item.size.x=float(size[0]);item.size.y=float(size[1]);item.size.z=float(size[2])
        reported=np.asarray(obj.get('source_velocity',velocity),float)
        item.velocity.x=float(reported[0]);item.velocity.y=float(reported[1])
        item.motion_verified=bool(obj.get('source_motion_verified',np.linalg.norm(velocity)>0))
        item.uncertainty_m=float(obj.get('source_uncertainty_m',0.))
        item.coasting=bool(obj.get('coasting',False));item.structure=bool(obj.get('structure',False))
        item.partial_observation=bool(obj.get('partial',False));item.surface_only=bool(obj.get('surface_only',False))
        item.velocity_uncertainty_mps=rate;item.turn_rate_rps=turn
        seen=obj.get('last_observed');item.last_observed_stamp=stamp if seen is None or abs(seen-stamp_seconds(stamp))<1e-6 else Time(seconds=float(seen)).to_msg()
        item.occupied_footprint=[Point(x=float(x),y=float(y)) for x,y in polygon]
        support=obj.get('support')
        if support is not None:
            support=np.asarray(support,float)
            if support.ndim!=2 or support.shape[1]!=3 or not np.isfinite(support).all():
                raise ValueError('Invalid measured occupancy support')
            item.observed_points=[Point(x=float(x),y=float(y),z=float(z))for x,y,z in support]
        msg.objects.append(item)
    return msg
