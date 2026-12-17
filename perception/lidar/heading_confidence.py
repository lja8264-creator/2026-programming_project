"""Evidence-based undirected body heading and stop/start hysteresis.

Geometric confidence is not semantic vehicle recognition or ground truth.
"""
from collections import deque
import math
import numpy as np
from scipy.spatial import ConvexHull,QhullError


def difference(a,b):
    return (a-b+math.pi/2)%math.pi-math.pi/2


def complete_footprint(item):
    """Require real two-dimensional support, not just an elongated fitted box."""
    p=item.get('support_points');size=item['size']
    if p is None or len(p)<8:return False
    if not (size[0]>2.5 and size[1]>.6 and size[2]>.5 and 1.4<size[0]/size[1]<7):return False
    xy=np.unique(np.asarray(p)[:,:2],axis=0)
    if len(xy)<4:return False
    try:area=ConvexHull(xy).volume
    except QhullError:return False
    return area/max(size[0]*size[1],.01)>.35


class HeadingConfidence:
    def __init__(self):
        self.stopped=False;self.transition_since=None
        self.evidence=deque(maxlen=32);self.trusted=None
        self.confidence=0.;self.last_stamp=None;self.mode='uncertain'

    def update(self,item,stamp,speed,velocity_cov,estimated_yaw,course=None):
        dt=0. if self.last_stamp is None else max(0.,min(.3,stamp-self.last_stamp))
        self.last_stamp=stamp
        wants_change=(speed>.9) if self.stopped else (speed<.3)
        if wants_change:
            if self.transition_since is None:self.transition_since=stamp
            dwell=.3 if self.stopped else .6
            if stamp-self.transition_since>=dwell:
                self.stopped=not self.stopped;self.transition_since=None
        else:self.transition_since=None
        self.mode='stationary_held' if self.stopped and self.trusted is not None else 'uncertain'
        # Keep bad observations as invalid entries: intermittent complete frames
        # must not masquerade as uninterrupted strong evidence.
        good=complete_footprint(item) and velocity_cov<2.
        if course is not None and not self.stopped:
            good=good and abs(difference(item['yaw'],course))<math.radians(20)
        self.evidence.append((stamp,item['yaw'],np.asarray(item['size']).copy(),good))
        while self.evidence and stamp-self.evidence[0][0]>2.5:self.evidence.popleft()
        window=list(self.evidence)[-10:]
        recent=[e for e in window if e[3]]
        consensus=None
        if len(recent)>=8 and len(recent)/len(window)>=.8 and recent[-1][0]-recent[0][0]>=.55:
            angles=np.array([e[1] for e in recent])
            candidate=.5*math.atan2(np.sin(2*angles).mean(),np.cos(2*angles).mean())
            spread=max(abs(difference(a,candidate)) for a in angles)
            sizes=np.array([e[2] for e in recent]);median=np.median(sizes,axis=0)
            if spread<math.radians(10) and np.all(np.ptp(sizes,axis=0)<np.maximum(.2,median*.25)):
                consensus=candidate
        if consensus is not None:
            if self.trusted is None:
                self.trusted=consensus;self.confidence=.8
            elif self.stopped:
                # Correct a previously trusted but wrong axis only after a
                # longer run of complete, consistent geometric observations.
                strong=list(self.evidence)[-16:]
                correction=(len(strong)==16 and strong[-1][0]-strong[0][0]>=1.3
                            and all(e[3] and abs(difference(e[1],consensus))<math.radians(6) for e in strong))
                if correction:
                    step=float(np.clip(difference(consensus,self.trusted),-math.radians(8)*dt,math.radians(8)*dt))
                    self.trusted+=step;self.mode='stationary_correcting'
            else:
                self.trusted+=.25*difference(consensus,self.trusted);self.confidence=.9
        if self.stopped:
            if self.trusted is None:self.mode='uncertain';return estimated_yaw
            if self.mode!='stationary_correcting':self.mode='stationary_held'
            return self.trusted
        self.mode='moving_verified' if self.trusted is not None else 'uncertain'
        return estimated_yaw
