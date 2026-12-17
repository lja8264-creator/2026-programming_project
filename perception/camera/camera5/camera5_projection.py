"""True Camera-5 geometry; reuse only the common ground-homography maths."""
import json
import math
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from morai_camera.lane_projection import LaneProjection
from morai_camera.parking_core import load_cameras


class Camera5Projection(LaneProjection):
    camera_id=5

    def __init__(self,sensor_file,near=.8,far=15.,width=8.,ground_z=0.):
        self.sensor_file=str(Path(sensor_file).resolve())
        rows=[c for c in json.loads(Path(sensor_file).read_text())['cameraList']if c['m_SensorUniqueID']==5]
        if len(rows)!=1:raise ValueError('Exactly one Camera-5 calibration is required')
        self.port=int(rows[0]['cc']['udpConfig']['destinationPort'])
        self.camera=load_cameras(sensor_file)['front']
        if (not np.isfinite([near,far,width,ground_z]).all()or not 0<near<far or width<=0
                or self.camera.position[2]<=ground_z):raise ValueError('Invalid Camera-5 BEV bounds')
        self.near,self.far,self.width,self.ground_z=near,far,width,ground_z
        self.ground_plane=np.array([0.,0.,ground_z])
        self.attitude_stamp=None
        self._shape=None

    def set_attitude(self,roll,pitch,stamp):
        if not np.isfinite([roll,pitch,stamp]).all()or max(abs(roll),abs(pitch))>math.radians(12):
            raise ValueError('Invalid Camera-5 ground attitude')
        # World-level road expressed in the measured vehicle frame. Quantize
        # only 0.02 degrees to avoid re-warping on simulator pose roundoff.
        quantum=math.radians(.02)
        roll,pitch=[round(angle/quantum)*quantum for angle in (roll,pitch)]
        plane=np.array([math.tan(pitch)/math.cos(roll),-math.tan(roll),self.ground_z])
        if not np.array_equal(plane,self.ground_plane):self._shape=None
        self.ground_plane=plane;self.attitude_stamp=float(stamp)

    def prepare(self,height,width):
        if self._shape==(height,width):return
        if height<2 or width<2 or abs(width/height-self.camera.width/self.camera.height)>.01:
            raise ValueError('Camera-5 image aspect ratio does not match calibration')
        forward=np.array([math.cos(self.camera.yaw),math.sin(self.camera.yaw)])
        left=np.array([-forward[1],forward[0]])
        distances=np.array([self.far,self.far,self.near,self.near])
        lateral=np.array([1,-1,-1,1])*self.width/2
        ground=self.camera.position[:2]+distances[:,None]*forward+lateral[:,None]*left
        pixels,valid=self.camera.project(ground,self.ground_plane)
        if not valid.all()or not np.isfinite(pixels).all():raise ValueError('Ground corners behind Camera-5')
        pixels*=[width/self.camera.width,height/self.camera.height]
        self.source=pixels.astype(np.float32)
        dst=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
        self.matrix=cv2.getPerspectiveTransform(self.source,dst)
        self.inverse=cv2.getPerspectiveTransform(dst,self.source)
        self.visible=cv2.warpPerspective(np.full((height,width),255,np.uint8),self.matrix,
            (width,height),flags=cv2.INTER_NEAREST)
        self.roi=cv2.warpPerspective(np.full((height,width),255,np.uint8),self.inverse,
            (width,height),flags=cv2.INTER_NEAREST)
        rows=np.flatnonzero(self.roi.any(axis=1))
        if not len(rows):raise ValueError('No visible Camera-5 ground')
        self.crop_top=int(rows[0]);self._shape=(height,width)

    def metadata(self,height,width):
        result=dict(super().metadata(height,width),camera_id=5)
        if self.attitude_stamp is not None:
            result.update(ground_reference='vehicle_attitude_level_plane',
                ground_plane=self.ground_plane.tolist(),attitude_stamp_s=self.attitude_stamp)
        return result


class AttitudeHistory:
    """Measured roll/pitch at image capture time; no GUI or vehicle commands."""
    def __init__(self):
        self.samples=deque(maxlen=100);self.key=None
        self.audit=dict(accepted=0,rejected=0,last_rejection=None,last_input_stamp_s=None)

    def add(self,stamp,quaternion,key):
        q=np.asarray(quaternion,float)
        self.audit['last_input_stamp_s']=stamp
        def reject(reason):
            self.audit['rejected']+=1;self.audit['last_rejection']=reason
            return False
        if q.shape!=(4,)or not np.isfinite(q).all()or not .99<=q@q<=1.01 or not math.isfinite(stamp)or stamp<=0:
            return reject('INVALID_QUATERNION_OR_TIME')
        x,y,z,w=q
        roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=math.asin(float(np.clip(2*(w*y-z*x),-1.,1.)))
        if max(abs(roll),abs(pitch))>math.radians(12):return reject('ATTITUDE_OUTSIDE_GROUND_MODEL')
        if key!=self.key:self.samples.clear();self.key=key
        if self.samples and stamp<=self.samples[-1][0]:return reject('OLD_POSE')
        if self.samples and stamp-self.samples[-1][0]>.3:self.samples.clear()
        self.samples.append((stamp,np.array([roll,pitch])))
        self.audit['accepted']+=1;self.audit['last_rejection']=None
        return True

    def at(self,stamp,require_bracket=False):
        if not self.samples:raise ValueError('WAIT_CAMERA_ATTITUDE')
        if require_bracket and stamp>self.samples[-1][0]+1e-6:
            raise ValueError('WAIT_CAMERA_ATTITUDE_BRACKET')
        previous=None
        for time,angles in self.samples:
            if time>=stamp:
                if previous is None:
                    if time-stamp<=.1:return angles.copy(),time
                    raise ValueError('CAMERA_ATTITUDE_HISTORY_UNAVAILABLE')
                before,prior=previous
                if time-before>.3:raise ValueError('CAMERA_ATTITUDE_HISTORY_GAP')
                return prior+(angles-prior)*(stamp-before)/(time-before),stamp
            previous=(time,angles)
        time,angles=self.samples[-1]
        if stamp-time<=.1:return angles.copy(),time
        raise ValueError('CAMERA_ATTITUDE_STALE')
