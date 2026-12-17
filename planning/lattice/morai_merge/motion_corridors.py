"""Finite predicted swept footprints, rebuilt from each fresh object snapshot.

These polygons are predictions, never new measured objects or retained trails.
They are additional collision occupancy; original measurements remain intact.
"""
import copy,math
import numpy as np
from scipy.spatial import ConvexHull


def motion_corridors(objects,tracks,horizon):
    if not math.isfinite(horizon)or not 0.<horizon<=6.:raise ValueError('INVALID_PREDICTION_HORIZON')
    if len(objects)!=len(tracks):raise ValueError('PREDICTION_TRACK_MISMATCH')
    corridors=[];metadata=[]
    for ob,track in zip(objects,tracks):
        if ob['id']!=track['id']:raise ValueError('PREDICTION_TRACK_MISMATCH')
        if not track['motion_verified']:continue
        velocity=np.asarray(ob['velocity'],float)
        if velocity.shape!=(2,)or not np.isfinite(velocity).all():raise ValueError('INVALID_PREDICTION_VELOCITY')
        if np.linalg.norm(velocity)<.1:continue
        start=np.asarray(ob['polygon'],float);end=start+velocity*horizon
        direction=velocity/np.linalg.norm(velocity);normal=np.array([-direction[1],direction[0]])
        observed=np.asarray(track['observation_velocity'],float)
        if observed.shape!=(2,)or not np.isfinite(observed).all():raise ValueError('INVALID_OBSERVATION_VELOCITY')
        # Object Info velocity uses simulation seconds; its position regression
        # uses the packet's wall clock (see verified_motion). Compare directions
        # at the same speed, not two different clock rates. Keep ordinary sensor
        # velocity residuals unchanged and retain the physical speed uncertainty.
        if ob.get('velocity_frame')in ('ENU_VERIFIED','BODY_ROTATED_VERIFIED'):
            observed_speed=float(np.linalg.norm(observed))
            if observed_speed<.1:raise ValueError('INVALID_MOVING_OBSERVATION')
            observed=observed*(float(np.linalg.norm(velocity))/observed_speed)
        residual=velocity-observed
        longitudinal=max(ob['velocity_uncertainty'],abs(float(residual@direction)))
        # Simulator velocity direction is verified against displacement. Speed
        # cadence error is longitudinal; it is not an arbitrary lateral speed.
        # Retain measured lateral disagreement plus 0.05 m/s model noise. The
        # original dynamic actor and its legacy uncertainty remain unchanged in
        # the merge executor, independently of this supplementary swept region.
        lateral=abs(float(residual@normal))+.05
        offsets=np.array([a*direction*longitudinal*horizon+b*normal*lateral*horizon
            for a in (-1.,1.)for b in (-1.,1.)])
        # Future uncertainty starts at zero and grows with prediction time.
        # Applying the horizon-sized error to the CURRENT footprint invents a
        # side intrusion even for a car moving away from the ramp. The hull of
        # the current body and uncertain endpoint covers the entire linearly
        # translating/growing sweep without that fictitious initial expansion.
        support=np.vstack([start,(end[:,None,:]+offsets[None,:,:]).reshape(-1,2)])
        poly=support[ConvexHull(support).vertices]
        lo=poly.min(axis=0);hi=poly.max(axis=0)
        predicted=copy.deepcopy(ob)
        predicted.update(id=0x60000000+(ob['id']&0xffff),center=np.r_[(lo+hi)/2,ob['center'][2]],
            size=np.r_[hi-lo,ob['size'][2]],yaw=0.,polygon=poly,velocity=np.zeros(2),
            velocity_uncertainty=0.,turn_rate=0.,
            extra_padding=ob['extra_padding'],
            partial=False,corridor_of=ob['id'],prediction_horizon_s=horizon)
        predicted['prediction_uncertainty_mps']=[float(longitudinal),float(lateral)]
        corridors.append(predicted)
        metadata.append(dict(id=predicted['id'],motion_verified=False,observation_velocity=np.zeros(2)))
    return corridors,metadata
