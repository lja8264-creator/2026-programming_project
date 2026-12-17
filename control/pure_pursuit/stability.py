"""Ego-motion alignment and lane filtering; no route or world-map geometry."""
from collections import deque
import math
import numpy as np


def wrapped(angle):return math.atan2(math.sin(angle),math.cos(angle))


def rebase(points,before,after):
    """Move observed points between two measured ego poses, without extending."""
    delta=wrapped(before[2]-after[2]);c,s=math.cos(delta),math.sin(delta)
    ca,sa=math.cos(after[2]),math.sin(after[2])
    translation=np.asarray(before[:2])-np.asarray(after[:2])
    local_translation=np.array([ca*translation[0]+sa*translation[1],-sa*translation[0]+ca*translation[1]])
    return np.asarray(points)@np.array([[c,s],[-s,c]])+local_translation


def forward_only(path):
    points=np.asarray(path['xy']);points=points[points[:,0]>=.3]
    if (len(points)<3 or not np.isfinite(points).all()or np.any(np.diff(points[:,0])<=0)
            or points[-1,0]-points[0,0]<.5):raise ValueError('OBSERVED_LANE_EXHAUSTED')
    return dict(path,xy=points.copy())


class MotionHistory:
    def __init__(self):
        self.samples=deque(maxlen=160);self.key=None;self.generation=0

    def clear(self):self.samples.clear();self.generation+=1

    def add(self,stamp,pose,speed,map_id,frame):
        pose=np.asarray(pose,float)
        if (pose.shape!=(3,)or not np.isfinite(pose).all()or not math.isfinite(stamp)
                or stamp<=0 or not math.isfinite(speed)):return False
        key=(map_id,frame)
        if self.key is not None and key!=self.key:self.clear()
        self.key=key
        if self.samples:
            old,prior,_=self.samples[-1];dt=stamp-old
            if dt<=0:return False
            if (dt>.3 or np.linalg.norm(pose[:2]-prior[:2])>max(2.,abs(speed)*dt+1.)
                    or abs(wrapped(pose[2]-prior[2]))>max(.4,dt*2.+.1)):self.clear()
        self.samples.append((stamp,pose.copy(),speed))
        return True

    def at(self,stamp,max_extrapolation_s=.15):
        if not 0<max_extrapolation_s<=.3:raise ValueError('INVALID_MOTION_PREDICTION_LIMIT')
        if not self.samples:raise ValueError('WAIT_MOTION_HISTORY')
        samples=list(self.samples)
        first,first_pose,first_speed=samples[0]
        if stamp<first:
            if first-stamp<=.1 and abs(first_speed)<=.1:return first_pose.copy()
            raise ValueError('MOTION_HISTORY_UNAVAILABLE')
        # Interpolation needs valid measured samples on both sides.
        for i,(time,pose,speed)in enumerate(samples):
            if abs(stamp-time)<1e-6:return pose.copy()
            if time>stamp and i:
                earlier,previous,_=samples[i-1];dt=time-earlier
                # Match the independently enforced 0.3s vehicle freshness
                # bound. A dropped 20Hz sample must not invalidate a bounded
                # interpolation between two measured, continuous poses.
                if dt>.3:raise ValueError('MOTION_HISTORY_GAP')
                fraction=(stamp-earlier)/dt;result=previous+(pose-previous)*fraction
                result[2]=previous[2]+wrapped(pose[2]-previous[2])*fraction
                return result
        time,pose,speed=samples[-1]
        dt=stamp-time
        if 0<=dt<=max_extrapolation_s:
            # Angular velocity is not measured in CmdAndPoseVel. Derive yaw
            # rate from pose history; never interpret an unmeasured zero as it.
            rate=0.
            if len(samples)>1:
                old,previous,_=samples[-2];gap=time-old
                if gap>.3:raise ValueError('MOTION_HISTORY_GAP')
                rate=wrapped(pose[2]-previous[2])/gap
            elif abs(speed)>.1:raise ValueError('WAIT_MOTION_HISTORY')
            heading=pose[2]+rate*dt*.5
            return pose+np.array([speed*dt*math.cos(heading),speed*dt*math.sin(heading),rate*dt])
        # At start only a stationary vehicle can cover a slightly earlier frame.
        raise ValueError('MOTION_HISTORY_UNAVAILABLE')


class LaneStabilizer:
    def __init__(self,tau=.10):
        self.tau=tau;self.previous=None;self.pose=None;self.last_seen=None;self.key=None;self.audit={}

    def reset(self):
        self.previous=None;self.pose=None;self.last_seen=None;self.key=None;self.audit={}

    def update(self,path,pose,key):
        if key!=self.key:self.reset();self.key=key
        previous=None
        if self.previous is not None:
            try:previous=forward_only(dict(self.previous,xy=rebase(self.previous['xy'],self.pose,pose)))
            except ValueError:pass
        if previous is not None and path['stamp']==self.last_seen:
            self.audit=dict(mode='MOTION_ONLY',source_stamp_s=previous['stamp'])
            return previous
        current=forward_only(path);points=current['xy'].copy();held=False;blend=1.
        if previous is not None:
            old=previous['xy'];overlap=(points[:,0]>=old[0,0])&(points[:,0]<=old[-1,0])
            if overlap.sum()>=8:
                expected=np.interp(points[overlap,0],old[:,0],old[:,1])
                residual=np.abs(points[overlap,1]-expected)
                if np.percentile(residual,75)>.3 or residual.max()>.7:
                    current=previous;held=True
                else:
                    dt=path['stamp']-previous['stamp']
                    if dt<=0:raise ValueError('CAMERA_TIME_REVERSED')
                    blend=dt/(self.tau+dt)
                    # Fade the old-curve correction to zero at both ends of
                    # its measured support. A hard splice creates a false
                    # curvature spike and repeated speed-cap/brake pulses.
                    x=points[overlap,0]
                    edge=np.minimum(x-old[0,0],old[-1,0]-x)
                    ramp=min(2.,(old[-1,0]-old[0,0])/3.)
                    weight=np.clip(edge/ramp,0.,1.)
                    weight=weight*weight*(3.-2.*weight)
                    points[overlap,1]+=(1.-blend)*weight*(expected-points[overlap,1])
                    # Linear resampling of the old curve also introduces tiny
                    # derivative corners. Refit a continuous curve only over
                    # the CURRENT observed support, with a 5cm residual bound.
                    # If it cannot represent that shape, use the current real
                    # observation rather than a stitched, artificial bend.
                    smooth=np.polynomial.Polynomial.fit(points[:,0],points[:,1],3)(points[:,0])
                    if np.max(np.abs(smooth-points[:,1]))<=.05:points[:,1]=smooth
                    else:points=current['xy'].copy()
                    current=dict(current,xy=points)
        self.last_seen=path['stamp'];self.previous=current;self.pose=np.asarray(pose).copy()
        self.audit=dict(mode='OUTLIER_HELD'if held else 'ALIGNED_FILTER',alpha=blend,source_stamp_s=current['stamp'])
        return current


class CurvatureHistory:
    """Reject an isolated distant curvature spike using distinct observations.

    The steering target's current curvature always applies immediately. A
    persistent upcoming bend is accepted on two of three camera frames.
    This changes speed planning only, not the steering geometry or deadline.
    """
    def __init__(self):self.samples=deque(maxlen=3);self.key=None;self.audit={}

    def update(self,stamp,raw,near,key):
        if (key!=self.key or(self.samples and(stamp<self.samples[-1][0]or stamp-self.samples[-1][0]>.5))):
            self.samples.clear();self.key=key
        if not self.samples or stamp!=self.samples[-1][0]:self.samples.append((stamp,float(raw)))
        stable=float(np.median([sample[1]for sample in self.samples]))
        # Release promptly as a curve ends, and never suppress the curvature
        # of the arc the car is being commanded to drive right now.
        selected=max(abs(near),min(float(raw),stable),1e-6)
        self.audit=dict(raw=float(raw),selected=selected,distinct_frames=len(self.samples),
            source_stamp_s=stamp)
        return selected
