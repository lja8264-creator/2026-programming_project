"""Bumper-to-occupied-body gap speed target with rear-vehicle speed matching."""
import math
import numpy as np


def project_ego(target, pose):
    try:
        return target.project(pose[:2], unique=True)
    except ValueError as error:
        if str(error) != 'Ambiguous centreline projection':
            raise
        return target.project(pose[:2], heading=pose[2], unique=True)


def observe_rear_lane_speed(target,pose,objects,*,front_m=3.5,rear_m=1.2,width=3.5,lookback_m=95.,margin_mps=2.0):
    """Inspect verified target-lane vehicles behind/alongside ego and compute safe merge speed floor."""
    at=project_ego(target,pose);rear_cars=[]
    for ob in objects:
        if not ob.get('motion_verified')or ob.get('partial')or ob.get('coasting'):continue
        poly=np.asarray(ob['polygon']);center=poly.mean(axis=0)
        try:p=target.project(center,unique=True);stations=[target.project(v,unique=True).station for v in poly]
        except ValueError:continue  # ambiguous projection (lane fold): not a rear target-lane car
        if ob.get('height_m')is not None and abs(ob['height_m']-p.height)>2.5:continue
        normal=np.array([-math.sin(p.heading),math.cos(p.heading)])
        lateral=(poly-center)@normal+p.lateral
        if lateral.min()>width/2+.35 or lateral.max()<-width/2-.35:continue
        hi=max(stations);lo=min(stations)
        if lo>at.station+front_m:continue
        rear_gap=max(0.,at.station-rear_m-hi)
        if rear_gap>lookback_m:continue
        velocity=float(np.asarray(ob['velocity'])@np.array([math.cos(p.heading),math.sin(p.heading)]))
        if velocity<.5:continue
        # Add extra pull-away boost when rear car is close behind (< 22 m)
        proximity_boost=min(2.2,max(0.,(22.-rear_gap)/22.)*2.0)
        desired=velocity+margin_mps+proximity_boost
        rear_cars.append((rear_gap,ob['id'],velocity,desired))
    if not rear_cars:
        return dict(has_rear=False,rear_id=None,rear_gap_m=None,rear_speed_mps=None,recommended_speed_mps=0.)
    # Prioritize the most demanding approaching rear vehicle
    nearest_gap,nearest_id,nearest_v,_=min(rear_cars,key=lambda x:x[0])
    fastest_v=max(x[2]for x in rear_cars)
    recommended=max(x[3]for x in rear_cars)
    return dict(has_rear=True,rear_id=nearest_id,rear_gap_m=nearest_gap,
                rear_speed_mps=max(nearest_v,fastest_v),recommended_speed_mps=recommended)


def merge_follow_target(target,pose,objects,cruise,*,gap_m=3.,front_m=3.5,rear_m=1.2,width=3.5,ceiling_mps=None):
    at=project_ego(target,pose);front=[]
    for ob in objects:
        if not ob.get('motion_verified')or ob.get('partial')or ob.get('coasting'):continue
        poly = np.asarray(ob['polygon'])
        center = poly.mean(axis=0)
        try:
            p = target.project(center, unique=True)
            stations = [target.project(vertex, unique=True).station for vertex in poly]
        except ValueError:
            # Lead classification needs a unique station. The unmodified
            # occupancy still goes through the trajectory collision check.
            continue
        if ob.get('height_m')is not None and abs(ob['height_m']-p.height)>2.5:continue
        normal=np.array([-math.sin(p.heading),math.cos(p.heading)])
        lateral=(poly-center)@normal+p.lateral
        if lateral.min()>width/2 or lateral.max()<-width/2:continue
        if max(stations)<=at.station:continue
        distance=min(stations)-at.station-front_m
        velocity=float(np.asarray(ob['velocity'])@np.array([math.cos(p.heading),math.sin(p.heading)]))
        if velocity<-.5:continue
        front.append((distance,ob['id'],max(0.,velocity)))
    rear_info=observe_rear_lane_speed(target,pose,objects,front_m=front_m,rear_m=rear_m,width=width)
    upper_bound=float(cruise if ceiling_mps is None else max(cruise,ceiling_mps))
    desired_cruise=min(upper_bound,max(float(cruise),rear_info['recommended_speed_mps']))
    if not front:
        return dict(active=True,target_gap_m=gap_m,lead_id=None,
                    rear_id=rear_info['rear_id'],rear_gap_m=rear_info['rear_gap_m'],
                    rear_speed_mps=rear_info['rear_speed_mps'],
                    target_speed_mps=desired_cruise)
    distance,ident,speed=min(front)
    feedback=speed+.7*(distance-gap_m)
    closing_cap=speed+math.sqrt(4.*max(0.,distance-gap_m))
    return dict(active=True,target_gap_m=gap_m,lead_id=ident,gap_m=distance,lead_speed_mps=speed,
        rear_id=rear_info['rear_id'],rear_gap_m=rear_info['rear_gap_m'],rear_speed_mps=rear_info['rear_speed_mps'],
        target_speed_mps=max(0.,min(desired_cruise,feedback,closing_cap)))
