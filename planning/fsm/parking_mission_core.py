"""Geofenced parking mission, calibrated slot selection and command intent.

This module has no ROS, network sender, map parking-slot coordinates or ground
truth. Execution requires fresh observed free space and metric calibration.
"""
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from .parking_grid import rotation
from .parking_planner import slot_goals,ParkingFollower,wrap
from .parking_core import load_cameras


class SensorPresetCalibration:
    """Analytical camera rays intersecting the CURRENT measured LiDAR plane.

    This is simulator factory-parameter calibration, not a fabricated measured
    validation profile. Distorted/fisheye cameras are rejected by load_cameras.
    """
    def __init__(self,sensor_file,verified_profile=None):
        self.sensor_hash=hashlib.sha256(Path(sensor_file).read_bytes()).hexdigest()
        self.entries=load_cameras(sensor_file)
        self.verified=verified_profile

    def corners(self,slot,sensor_hash,ground_plane):
        if sensor_hash!=self.sensor_hash or slot['camera'] not in self.entries:
            raise ValueError('CAMERA_SENSOR_PRESET_CHANGED')
        if self.verified is not None and slot['camera'] in self.verified.entries:
            return self.verified.corners(slot,sensor_hash,ground_plane)
        camera=self.entries[slot['camera']];plane=np.asarray(ground_plane,float)
        pixels=np.asarray(slot['polygon_image_px'],float)
        if (plane.shape!=(3,) or pixels.shape!=(4,2) or not np.isfinite(plane).all() or
                not np.isfinite(pixels).all() or np.linalg.norm(plane[:2])>math.tan(math.radians(12))):
            raise ValueError('WAIT_MEASURED_GROUND_PLANE')
        optical=np.column_stack((pixels,np.ones(4)))@np.linalg.inv(camera.intrinsic).T
        rays=optical@camera.optical_to_vehicle.T
        denominator=rays[:,2]-rays[:,:2]@plane[:2]
        numerator=float(camera.position[:2]@plane[:2]+plane[2]-camera.position[2])
        if np.any(denominator>=-.03):raise ValueError('GROUND_RAY_NEAR_HORIZON')
        scale=numerator/denominator
        points=camera.position+rays*scale[:,None]
        if np.any(scale<=0) or np.max(np.linalg.norm(points[:,:2],axis=1))>20:
            raise ValueError('GROUND_RAY_OUT_OF_RANGE')
        return points[:,:2]


class CameraParkingCalibration:
    def __init__(self,path):
        self.entries={};self.sensor_hash=None
        if not path or not Path(path).expanduser().exists():return
        data=json.loads(Path(path).expanduser().read_text())
        if data.get('schema_version')!=1 or data.get('base_frame')!='base_link':
            raise ValueError('Unsupported parking calibration profile')
        self.sensor_hash=data['sensor_sha256']
        for name,item in data['cameras'].items():
            h=np.asarray(item['image_to_vehicle_ground'],float)
            validation=item['validation']
            if (h.shape!=(3,3) or not np.isfinite(h).all() or abs(np.linalg.det(h))<1e-9 or
                    validation.get('held_out_points',0)<4 or not 0<=validation.get('max_error_m',math.inf)<=.1):
                raise ValueError('Unvalidated camera homography: '+name)
            plane=np.asarray(item['ground_plane'],float)
            if plane.shape!=(3,) or not np.isfinite(plane).all():raise ValueError('Missing calibration ground plane')
            self.entries[name]=(h,plane)

    def corners(self,slot,sensor_hash,ground_plane):
        if self.sensor_hash!=sensor_hash or slot['camera'] not in self.entries:
            raise ValueError('WAIT_CAMERA_CALIBRATION')
        p=np.asarray(slot['polygon_image_px'],float)
        if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('INVALID_CAMERA_CORNERS')
        h,reference_plane=self.entries[slot['camera']]
        plane=np.asarray(ground_plane,float)
        if plane.shape!=(3,) or not np.isfinite(plane).all():raise ValueError('WAIT_CURRENT_GROUND_PLANE')
        # A fixed image-to-ground calibration cannot silently survive a slope change.
        corners=np.array([[-10.,-7.,1.],[-10.,7.,1.],[10.,-7.,1.],[10.,7.,1.]])
        if np.max(np.abs(corners@(plane-reference_plane)))>.1:raise ValueError('CALIBRATION_GROUND_PLANE_CHANGED')
        result=cv2.perspectiveTransform(p.reshape(1,4,2),h)[0]
        if not np.isfinite(result).all() or np.max(np.linalg.norm(result,axis=1))>25:
            raise ValueError('CALIBRATION_PROJECTION_OUT_OF_RANGE')
        return result


def fit_camera_calibration(sensor_file,camera,fit_pixels,fit_vehicle,validation_pixels,validation_vehicle,ground_plane):
    """Fit from measured correspondences and validate on independent points."""
    p=np.asarray(fit_pixels,float);q=np.asarray(fit_vehicle,float)
    v=np.asarray(validation_pixels,float);w=np.asarray(validation_vehicle,float)
    plane=np.asarray(ground_plane,float)
    if (p.shape!=q.shape or v.shape!=w.shape or p.ndim!=2 or p.shape[1]!=2 or
            len(p)<6 or len(v)<4 or not all(np.isfinite(a).all() for a in [p,q,v,w])):
        raise ValueError('Need >=6 fit and >=4 independent validation correspondences')
    if plane.shape!=(3,) or not np.isfinite(plane).all():raise ValueError('Need measured reference ground plane')
    if any(np.min(np.linalg.norm(p-point,axis=1))<2 for point in v):
        raise ValueError('Held-out validation points must differ from fit points')
    h,inliers=cv2.findHomography(p,q,cv2.RANSAC,.08)
    if h is None or inliers.sum()<len(p)*.8:raise ValueError('Calibration fit failed')
    predicted=cv2.perspectiveTransform(v.reshape(1,-1,2),h)[0]
    error=np.linalg.norm(predicted-w,axis=1)
    if error.max()>.1:raise ValueError('Calibration validation error exceeds 0.1 m')
    return dict(schema_version=1,base_frame='base_link',
        sensor_sha256=hashlib.sha256(Path(sensor_file).read_bytes()).hexdigest(),
        cameras={camera:dict(image_to_vehicle_ground=h.tolist(),ground_plane=list(ground_plane),validation=dict(
            held_out_points=len(v),max_error_m=float(error.max()),mean_error_m=float(error.mean())))})


def projected_parking_markings(payload,calibration,pose_at,ground_plane,now):
    """Display observed paint independently of parking eligibility.

    Partial/unconfirmed geometry is never promoted to a parking target here.
    Only the observed edges will be drawn by the ROS adapter.
    """
    observations=[];reasons=set()
    for slot in payload.get('slots',[]):
        try:
            stamp=float(slot['input_stamp_sec'])
            if not 0<=now-stamp<=.8:continue
            local=calibration.corners(slot,payload.get('sensor_sha256'),ground_plane)
            pose=pose_at(stamp);corners=local@rotation(pose[2]).T+pose[:2]
            edges=slot['observed_edges']
            if len(edges)!=4:raise ValueError('INVALID_OBSERVED_EDGES')
            observations.append(dict(id=slot['id'],corners=corners,observed_edges=edges,
                confirmed=slot.get('state')=='MARKING_CONFIRMED',complete=bool(slot.get('extent_complete')),
                stamp=stamp,occupancy=slot.get('occupancy'),occupancy_source=slot.get('occupancy_source'),
                evidence_source=slot.get('evidence_source','CURRENT_FRAME_PAINT'),
                temporal_verified=bool(slot.get('temporal_verified')),coverage_fraction=slot.get('coverage_fraction'),
                confidence=slot.get('confidence',0.)))
        except (ValueError,KeyError,TypeError) as error:reasons.add(str(error))
    return observations,sorted(reasons)


def calibrated_free_slots(payload,calibration,pose_at,grid,vehicle,now,camera_only=False):
    candidates=[];reasons=set()
    if not 0<=now-grid.stamp<=.5:return [],['WAIT_FRESH_GRID']
    for slot in payload.get('slots',[]):
        if slot.get('state')!='MARKING_CONFIRMED' or not slot.get('extent_complete'):continue
        stamp=slot['input_stamp_sec']
        if not 0<=now-stamp<=.5:continue
        try:
            local=calibration.corners(slot,payload.get('sensor_sha256'),getattr(grid,'ground_plane',None))
            pose=pose_at(stamp)
            world=local@rotation(pose[2]).T+pose[:2]
            if camera_only:
                if (slot.get('occupancy')!='VISUALLY_CLEAR' or
                        slot.get('occupancy_source') not in ('CAMERA_OBJECT_DETECTOR','CAMERA_TEMPORAL_OBJECT_EVIDENCE') or
                        (slot.get('evidence_source')=='TEMPORAL_OBSERVED_PAINT' and not slot.get('temporal_verified'))):
                    reasons.add('WAIT_CAMERA_CLEAR_SLOT');continue
            else:
                occupancy=grid.classify(world)
                if occupancy!='FREE':reasons.add('SLOT_'+occupancy);continue
            goals=slot_goals(world,slot['observed_edges'],vehicle,pose)
            for goal,entrance in goals:
                if camera_only or grid.pose_clear(goal,vehicle):
                    candidates.append(dict(id=slot['id'],corners=world,goal=goal,entrance=entrance,
                        distance=float(np.linalg.norm(entrance-pose[:2])),observed_stamp=stamp,
                        source='CAMERA_MARKINGS_AND_VISUAL_OCCUPANCY' if camera_only else 'CAMERA_MARKINGS_LIDAR_FREE'))
                else:reasons.add('GOAL_FOOTPRINT_NOT_FREE')
            if not goals:reasons.add('SLOT_TOO_SMALL_FOR_VEHICLE')
        except (ValueError,KeyError) as error:reasons.add(str(error))
    return sorted(candidates,key=lambda c:c['distance']),sorted(reasons)


class ParkingMission:
    def __init__(self,vehicle,entry_radius=3.,max_speed_mps=.5):
        vehicle.validate();self.vehicle=vehicle;self.radius=entry_radius;self.max_speed_mps=max_speed_mps
        self.entrance=None;self.phase='NORMAL';self.reason='WAIT_ENTRANCE_POINT'
        self.target=None;self.path=None;self.follower=None;self.plan_epoch=0
        self.recovery_replans=0
        self.enter_hits=0;self.previous=None;self.stopped_since=None;self.search_since=None
        self.rearm_outside=True;self.gear_ack_since=None;self.blocked_since=None

    def set_entrance(self,xy,map_id,frame,yaw=None):
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or map_id<0 or not frame:raise ValueError('Invalid parking entrance')
        if self.phase not in ('NORMAL','CANCELLED','PARKED'):raise ValueError('Cancel current parking mission before replacing entrance')
        if yaw is not None and not math.isfinite(yaw):raise ValueError('Invalid entrance direction')
        self.entrance=dict(xy=xy.copy(),map_id=int(map_id),frame=frame,yaw=yaw)
        self.gate_armed=False
        self.recovery_replans=0
        self.target=None;self.path=None;self.follower=None
        self.phase='NORMAL';self.reason='DRIVE_TO_ENTRANCE';self.enter_hits=0
        self.previous=None;self.rearm_outside=True;self.plan_epoch+=1

    def cancel(self):
        self.phase='CANCELLED'
        self.reason='PARKING_CANCELLED';self.path=None;self.target=None;self.follower=None;self.plan_epoch+=1

    def reset(self,speed):
        if abs(speed)>.05:raise ValueError('Reset requires a stopped vehicle')
        self.phase='NORMAL';self.reason='WAIT_EXIT_BEFORE_REARM';self.path=None;self.target=None
        self.follower=None;self.rearm_outside=False;self.enter_hits=0;self.plan_epoch+=1

    def stop(self,gear=4,reason=None):
        return dict(speed_mps=0.,steering_rad=0.,gear=gear,stop=True,done=False,reason=reason or self.reason)

    def observe(self,pose,speed,stamp,map_id,frame,now):
        pose=np.asarray(pose,float)
        if not 0<=now-stamp<=.3 or not np.isfinite(pose).all() or not math.isfinite(speed):
            self.reason='WAIT_FRESH_VEHICLE_STATE';return False
        if self.entrance is None:self.reason='WAIT_ENTRANCE_POINT';return False
        if (map_id,frame)!=(self.entrance['map_id'],self.entrance['frame']):
            if self.phase!='NORMAL':self.cancel()
            self.reason='ENTRANCE_MAP_OR_FRAME_MISMATCH';return False
        if self.previous is not None:
            previous,previous_stamp=self.previous
            if stamp<=previous_stamp:return False
            if np.linalg.norm(pose[:2]-previous[:2])>max(2.,abs(speed)*(stamp-previous_stamp)+1.):
                self.cancel();self.reason='VEHICLE_REPOSITIONED';self.previous=(pose.copy(),stamp);return False
        self.previous=(pose.copy(),stamp)
        distance=np.linalg.norm(pose[:2]-self.entrance['xy'])
        if not self.rearm_outside and distance>self.radius+5:self.rearm_outside=True
        if self.phase=='NORMAL' and self.rearm_outside:
            inside=distance<=self.radius
            yaw=self.entrance.get('yaw')
            if yaw is not None:
                forward=np.array([math.cos(yaw),math.sin(yaw)])
                signed=float((pose[:2]-self.entrance['xy'])@forward)
                if signed<-.2 and distance<self.radius+5:self.gate_armed=True
                inside=(inside and self.gate_armed and signed>=0 and
                        abs(wrap(pose[2]-yaw))<math.radians(60))
            self.enter_hits=self.enter_hits+1 if inside else 0
            if self.enter_hits>=2:
                self.phase='ENTRY_BRAKE';self.reason='ENTRANCE_REACHED_STOPPING';self.stopped_since=None
        if self.phase=='ENTRY_BRAKE':
            if abs(speed)<.05:
                if self.stopped_since is None:self.stopped_since=now
                if now-self.stopped_since>=.4:
                    self.phase='SEARCH';self.reason='SEARCHING_VISIBLE_PARKING_SLOTS';self.search_since=now
            else:self.stopped_since=None
        return True

    def begin_plan(self,candidate):
        if self.phase!='SEARCH':return None
        if self.target is not None and self.target['id']!=candidate['id']:return None
        self.phase='PLANNING';self.target=candidate;self.reason='PLANNING_REVERSE_PARKING'
        self.plan_epoch+=1;return self.plan_epoch

    def accept_plan(self,path,epoch,pose,grid):
        if self.phase!='PLANNING' or epoch!=self.plan_epoch:return False
        if path is None:
            self.phase='SEARCH';self.reason='NO_COLLISION_FREE_PARKING_PATH';return False
        if (np.linalg.norm(path.poses[0,:2]-pose[:2])>.3 or
                not grid.sweep_clear(path.poses,self.vehicle) or
                (path.complete and not all(cv2.pointPolygonTest(self.target['corners'].astype(np.float32),tuple(p.astype(float)),True)>=0
                        for p in self.vehicle.footprint(path.poses[-1])))):
            self.phase='SEARCH';self.reason='PARKING_PLAN_RECHECK_FAILED';return False
        self.path=path;self.follower=ParkingFollower(path,self.vehicle,self.max_speed_mps)
        if getattr(self,'recovery_actor',None) is not None:
            from .parking_rejoin import Rejoin
            self.follower.ordered=True
            self.rejoin=Rejoin(path,self.vehicle)
            self.rejoin_time=None
            self.rejoin_final_hold=0.
        self.depth_overshoot=False
        goal=self.target['goal']
        self.last_goal_depth=float((pose[:2]-goal[:2])@np.array([math.cos(goal[2]),math.sin(goal[2])]))
        self.phase='FOLLOW';self.reason='PARKING_PATH_READY';self.blocked_since=None;return True

    def command(self,pose,speed,gear,grid,now,map_id,frame):
        if self.phase=='NORMAL':return None
        if self.phase=='PARKED':return dict(self.stop(1),done=True)
        if self.phase=='FINALIZE':
            if abs(speed)>=.05:return self.stop(gear,'WAIT_FINAL_STANDSTILL')
            if gear==1:self.phase='PARKED';self.reason='PARKED'
            return dict(self.stop(1,'PARKED' if gear==1 else 'WAIT_PARK_GEAR_ACK'),done=gear==1)
        if self.phase!='FOLLOW':return self.stop(gear)
        if grid is None or not grid.fresh(now,map_id,frame):
            self.reason='WAIT_FRESH_PARKING_GRID';return self.stop(gear)
        if self.path.complete:
            goal=self.target['goal'];outward=np.array([math.cos(goal[2]),math.sin(goal[2])])
            depth=float((pose[:2]-goal[:2])@outward)
            previous_depth=getattr(self,'last_goal_depth',depth);self.last_goal_depth=depth
            # Rear axle passed the desired depth while reversing. Brake first,
            # then replan the same bay; the next segment may pull forward.
            if (depth<-.15 and previous_depth>=-.15 and gear==2 and
                    np.linalg.norm(pose[:2]-goal[:2])<2.):
                self.depth_overshoot=True
                self.reason='STOP_PARKING_DEPTH_OVERSHOOT'
                if abs(speed)<.05:
                    self.phase='SEARCH';self.reason='REPLAN_SAME_SLOT_AFTER_OVERSHOOT'
                    self.path=None;self.follower=None;self.plan_epoch+=1
                return self.stop(gear)
        if getattr(self,'depth_overshoot',False):
            self.reason='STOP_PARKING_DEPTH_OVERSHOOT'
            if abs(speed)<.05:
                self.phase='SEARCH';self.reason='REPLAN_SAME_SLOT_AFTER_OVERSHOOT'
                self.path=None;self.follower=None;self.plan_epoch+=1
            return self.stop(gear)
        future=self.path.poses[self.follower.index:]
        station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(future[:,:2],axis=0),axis=1))]
        # Recheck current body and both travel directions on the actual path.
        horizon=future[station<=max(2.,abs(speed)*.5+speed*speed/2+1.)]
        recovery_enabled=getattr(self,'recovery_actor',None) is not None and self.path.complete
        if not grid.sweep_clear(horizon if recovery_enabled else np.vstack((pose,horizon)),self.vehicle):
            self.reason='PARKING_PATH_BLOCKED'
            if self.blocked_since is None:self.blocked_since=now
            if now-self.blocked_since>=3. and abs(speed)<.05:
                self.phase='SEARCH';self.reason='REPLAN_BLOCKED_PARKING_PATH'
                self.path=None;self.follower=None;self.plan_epoch+=1
            return self.stop(gear)
        result=self.follower.command(pose,speed,gear,now);self.reason=result['reason']
        if recovery_enabled:
            dt=0. if self.rejoin_time is None else float(np.clip(now-self.rejoin_time,0.,.5))
            self.rejoin_time=now
            self.rejoin.update(pose,result,grid,dt)
            self.follower.index=self.rejoin.index
            if self.rejoin.recovery:
                if self.rejoin.age>=15.:
                    if abs(speed)<.05:
                        if self.recovery_replans>=1:
                            self.phase='CANCELLED';self.reason='RECOVERY_REPLAN_EXHAUSTED'
                            return self.stop(gear,self.reason)
                        self.recovery_replans+=1
                        self.phase='SEARCH';self.path=None;self.follower=None;self.plan_epoch+=1
                    return self.stop(gear,'REPLAN_RECOVERY_TIMEOUT')
                action=self.recovery_actor(self.rejoin.observation(pose,speed,gear,grid))
                result=self.rejoin.command(action,pose,speed,gear,grid)
                self.reason=result['reason']
                return result
            if self.rejoin.track_threat:
                return self.stop(gear,'PREDICTED_BODY_CONTACT')
            self.rejoin_final_hold=self.rejoin_final_hold+dt if result['done'] and grid.pose_clear(pose,self.vehicle) else 0.
            if result['done'] and self.rejoin_final_hold<.6:
                return self.stop(gear,'HOLD_PARKING_POSE')
        if result['reason']=='TRACKING_ERROR':
            if self.blocked_since is None:self.blocked_since=now
            if now-self.blocked_since>=1. and abs(speed)<.05:
                self.phase='SEARCH';self.reason='REPLAN_TRACKING_ERROR'
                self.path=None;self.follower=None;self.plan_epoch+=1
            return result
        self.blocked_since=None
        if result['done']:
            if not self.path.complete:
                self.phase='SEARCH';self.reason='REPLAN_SAME_SLOT_AFTER_ADJUSTMENT'
                self.path=None;self.follower=None;self.plan_epoch+=1
                return self.stop(gear,self.reason)
            inside=all(cv2.pointPolygonTest(self.target['corners'].astype(np.float32),tuple(p.astype(float)),True)>=0
                       for p in self.vehicle.body_footprint(pose))
            if inside:
                self.phase='FINALIZE';self.reason='WAIT_PARK_GEAR_ACK'
                result=dict(result,done=False,reason=self.reason)
            else:
                self.phase='SEARCH';self.reason='REPLAN_FINAL_ALIGNMENT_SAME_SLOT'
                self.path=None;self.follower=None;self.plan_epoch+=1
                result=self.stop(gear,self.reason)
        return result
