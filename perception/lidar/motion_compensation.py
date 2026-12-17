"""Bounded pose interpolation and point-time ego-motion compensation.

Times are ROS host-receipt times in this deployment, not simulator hardware sync.
No extrapolation: missing coverage must delay/reject the scan.
"""
from collections import deque
from threading import RLock
import numpy as np
from scipy.spatial.transform import Rotation


class PoseHistory:
    def __init__(self, duration=3., max_gap=.15):
        self.samples=deque();self.duration=duration;self.max_gap=max_gap
        self.frame=None;self.child=None;self.lock=RLock()

    def add(self, stamp, position, quaternion, frame='mgeo_local', child='base_link'):
        with self.lock:return self._add(stamp,position,quaternion,frame,child)

    def _add(self, stamp, position, quaternion, frame, child):
        p=np.asarray(position,float);q=np.asarray(quaternion,float)
        if not np.isfinite(stamp) or stamp<=0 or p.shape!=(3,) or q.shape!=(4,):return False
        if not np.isfinite(p).all() or not np.isfinite(q).all() or np.linalg.norm(q)<1e-8:return False
        if self.frame!=frame or self.child!=child or (self.samples and stamp<self.samples[-1][0]):
            self.samples.clear()
        self.frame=frame;self.child=child
        if self.samples and stamp==self.samples[-1][0]:return False
        self.samples.append((stamp,p,q/np.linalg.norm(q)))
        while self.samples and stamp-self.samples[0][0]>self.duration:self.samples.popleft()
        return True

    def interpolate(self, times):
        times=np.asarray(times,float)
        with self.lock:samples=list(self.samples)
        if len(samples)<2 or not np.isfinite(times).all():raise ValueError('POSE_COVERAGE')
        ts=np.array([s[0] for s in samples]);origin=ts[0];relative=ts-origin;query=times-origin
        if query.min()<relative[0]-1e-6 or query.max()>relative[-1]+1e-6:raise ValueError('POSE_COVERAGE')
        query=np.clip(query,relative[0],relative[-1]);right=np.clip(np.searchsorted(relative,query,side='right'),1,len(ts)-1)
        # An exactly observed endpoint does not require interpolation across
        # its neighbour's gap. Interior queries still reject the same bound.
        interior=(query-relative[right-1]>1e-6)&(relative[right]-query>1e-6)
        if np.any((relative[right]-relative[right-1]>self.max_gap)&interior):raise ValueError('POSE_GAP')
        positions=np.array([s[1] for s in samples]);quats=np.array([s[2] for s in samples])
        left=right-1
        alpha=(query-relative[left])/(relative[right]-relative[left])
        p=positions[left]*(1-alpha[:,None])+positions[right]*alpha[:,None]
        q0=quats[left];q1=quats[right].copy()
        dots=np.sum(q0*q1,axis=1);q1[dots<0]*=-1;dots=np.clip(abs(dots),0.,1.)
        theta=np.arccos(dots);denom=np.sin(theta)
        w0=1-alpha;w1=alpha.copy();regular=theta>1e-7
        w0[regular]=np.sin((1-alpha[regular])*theta[regular])/denom[regular]
        w1[regular]=np.sin(alpha[regular]*theta[regular])/denom[regular]
        # Exact shortest-arc quaternion SLERP, vectorized for all point times.
        # The coincident-rotation limit is normalized by Rotation.from_quat.
        return p,Rotation.from_quat(q0*w0[:,None]+q1*w1[:,None])

    def deskew(self, points, offsets, stamp):
        offsets=np.asarray(offsets,float);points=np.asarray(points,float)
        if offsets.shape!=(len(points),) or not np.isfinite(offsets).all():raise ValueError('INVALID_POINT_TIMES')
        if not len(points):return points.copy()
        if np.ptp(offsets)>.2 or np.max(np.abs(offsets))>.25:raise ValueError('INVALID_SCAN_DURATION')
        # Points are already in the vehicle frame at their own measurement time.
        times=stamp+offsets
        p,r=self.interpolate(np.r_[times,stamp])
        world=r[:-1].apply(points)+p[:-1]
        return r[-1].inv().apply(world-p[-1])
