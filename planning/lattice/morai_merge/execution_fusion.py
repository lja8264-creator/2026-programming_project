"""Private merge-executor snapshot: retain lidar and add simulator occupancy.

The original lidar header/observation times and occupied polygons are retained.
The supplemental timestamp is recorded in status and separately TTL-checked.
No controller, lattice algorithm or emergency-brake input is modified.
"""
import copy,math
import numpy as np
from geometry_msgs.msg import Point
from builtin_interfaces.msg import Time
from rclpy.serialization import serialize_message, deserialize_message
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_navigation.candidate_collision import occupied_polygon
from vehicle_state_interface_msgs.msg import TrackedObstacle
from .motion_corridors import motion_corridors
from .simulator_objects import matched_truth
from .execution_context import decode_execution


def execution_occupancy(original,truth,truth_gap,now,*,prediction_horizon_s=0.,static_simulator=False,lidar_max_age=.65,motion_tracks=None,accident_id=None,decode_result=True):
    stamp=stamp_seconds(original.header.stamp);age=now-stamp
    if lidar_max_age is not None and not 0<lidar_max_age<=.8:raise ValueError('INVALID_FUSION_LIDAR_DEADLINE')
    if (not original.valid or stamp<=0 or age<0
            or (lidar_max_age is not None and age>lidar_max_age)):raise ValueError('FUSION_LIDAR_INPUT_STALE')
    if any(not -.05<=now-o['last_observed']<=2.5 for o in truth):raise ValueError('FUSION_SIMULATOR_INPUT_STALE')
    if len(truth)!=len(truth_gap)or any(o['id']!=g['id']for o,g in zip(truth,truth_gap)):
        raise ValueError('FUSION_SIMULATOR_TRACK_MISMATCH')
    corridors,corridor_tracks=motion_corridors(truth,truth_gap,prediction_horizon_s)if prediction_horizon_s else ([],[])
    # A verified stopped MORAI vehicle has a 0.25 m/s numerical floor.
    # Keep the observed drift, position padding and all independent LiDAR
    # uncertainty. Re-evaluate eligibility whenever a fresh frame arrives.
    stopped_id = next((o['id'] for o, track in zip(truth, truth_gap)
                       if o['id'] == accident_id and track['motion_verified']
                       and np.linalg.norm(o['velocity']) < .1
                       and np.linalg.norm(track['observation_velocity']) < .1), None)
    # Independent copy of the received message. Same values as copy.deepcopy
    # (verified on live captures), ~3x cheaper; deepcopy of ~17 footprints was
    # 13 ms per call and starved the coordinator's sensor thread (2026-12-17).
    msg = deserialize_message(serialize_message(original), type(original))
    proxy_count=0;proxy_ids=[];clock_rates={}
    if motion_tracks is not None:
        tracks={o['id']:o for o in motion_tracks}
        for item in msg.objects:
            if item.structure or item.id not in tracks:continue
            match=matched_truth(tracks[item.id],truth_gap,tolerance=1.35)
            if match is None:continue
            item.velocity.x=float(match['velocity'][0]);item.velocity.y=float(match['velocity'][1])
            item.motion_verified=True
            uncertainty = match['velocity_uncertainty_mps']
            if match['id'] == stopped_id:
                uncertainty = max(0., uncertainty-.25)
            item.velocity_uncertainty_mps=max(item.velocity_uncertainty_mps,uncertainty)
            proxy_count+=1;proxy_ids.append(item.id)
            clock_rates[item.id]=np.asarray(match['observation_velocity'])
    existing={o.id for o in msg.objects}
    for ob,gap in zip(truth+corridors,truth_gap+corridor_tracks):
        if ob['id']in existing:raise ValueError('FUSION_ID_COLLISION')
        item=TrackedObstacle();item.id=ob['id'];item.source_id=ob['source_id']
        rate=np.asarray(gap['observation_velocity']);at=copy.deepcopy(ob)
        delta=rate*age;at['polygon']=ob['polygon']-delta;at['center']=ob['center']-np.r_[delta,0.]
        verified=bool(gap['motion_verified']and not static_simulator)
        velocity=ob['velocity']if verified else np.zeros(2)
        sigma=((ob['velocity_uncertainty']if motion_tracks is not None else
            max(ob['velocity_uncertainty'],float(np.linalg.norm(velocity-rate))))if verified else 0.)
        if verified and ob['id'] == stopped_id:
            sigma = max(0., sigma-.25)
        if not verified:at['extra_padding']+=ob['velocity_uncertainty']*max(0.,now-ob['last_observed'])
        item.pose.position=Point(x=float(at['center'][0]),y=float(at['center'][1]),z=float(at['center'][2]))
        item.pose.orientation.z=math.sin(ob['yaw']/2);item.pose.orientation.w=math.cos(ob['yaw']/2)
        item.size.x=float(ob['size'][0]);item.size.y=float(ob['size'][1]);item.size.z=float(ob['size'][2])
        item.velocity.x=float(velocity[0]);item.velocity.y=float(velocity[1]);item.motion_verified=verified
        item.velocity_uncertainty_mps=float(sigma);item.uncertainty_m=float(ob['extra_padding'])
        item.partial_observation=bool(ob['partial'])
        # Use the older source boundary; the exact supplemental receipt remains
        # in status. Never label an estimate as a newer lidar observation.
        # Epoch float -> nanoseconds can round past the original header by a
        # few ns and make a fresh snapshot fail the canonical age check.
        # Clamp in integer nanoseconds, preserving the exact older boundary.
        header_ns=original.header.stamp.sec*10**9+original.header.stamp.nanosec
        ns=min(header_ns,round(ob['last_observed']*1e9));sec,nsec=divmod(ns,10**9)
        item.last_observed_stamp=Time(sec=sec,nanosec=nsec)
        item.occupied_footprint=[Point(x=float(x),y=float(y))for x,y in occupied_polygon(at)]
        msg.objects.append(item);existing.add(item.id)
        clock_rates[item.id]=rate
    simulator_stamp=min([o['last_observed']for o in truth]or[now])
    msg.status=(f'MERGE_OCCUPANCY_UNION lidar={stamp:.9f} simulator={simulator_stamp:.9f}'
                f' prediction_horizon_s={prediction_horizon_s:.3f} corridors={len(corridors)}')
    if motion_tracks is not None:
        msg.status+=f' merge_motion_proxies={proxy_count} merge_proxy_ids='+','.join(map(str,proxy_ids))
    if clock_rates:
        msg.status+=' merge_clock_rates='+';'.join(
            f'{identifier},{rate[0]:.12g},{rate[1]:.12g}'for identifier,rate in sorted(clock_rates.items()))
    if not decode_result:return msg,None
    decoded,_=decode_execution(msg,now,original.header.frame_id,original.map_id,lidar_max_age)
    return msg,decoded
