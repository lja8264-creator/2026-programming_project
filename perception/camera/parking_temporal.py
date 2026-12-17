"""Motion-aligned observed paint, not extrapolated parking rectangles.

Each bank lives in the current camera BEV. Only a validated rigid transform
may carry evidence between frames. Unseen edges and interiors are never filled.
"""
import math
import cv2
import numpy as np
from .parking_tracking import paint_support


class TemporalPaintEvidence:
    def __init__(self,ttl=4.,resolution=.04):
        self.ttl=float(ttl);self.resolution=float(resolution);self.reset()

    def reset(self):
        self.stamp=None;self.started=None;self.frames=0;self.travel=0.
        self.paint_time=None;self.clear_time=None;self.block_time=None;self.hits=None
        self.status='WAITING';self.accepted=0
        self.transform=np.eye(3);self.viewpoint_span=0.

    def update(self,paint,visible,blocked,stamp,motion):
        paint=np.asarray(paint,np.uint8);visible=np.asarray(visible,np.uint8);blocked=np.asarray(blocked,np.uint8)
        if paint.ndim!=2 or visible.shape!=paint.shape or blocked.shape!=paint.shape or not math.isfinite(stamp):
            raise ValueError('Invalid temporal camera evidence')
        if self.stamp is not None and stamp==self.stamp:return None
        continuous=self.stamp is not None and 0<stamp-self.stamp<=.45
        reliable=False
        if continuous and motion is not None:
            motion=np.asarray(motion,float)
            if motion.shape==(2,3) and np.isfinite(motion).all():
                a=motion[:,:2];scale=np.linalg.norm(a[:,0]);angle=math.atan2(a[1,0],a[0,0])
                reliable=(.99<=scale<=1.01 and np.linalg.det(a)>0 and
                    np.allclose(a.T@a,np.eye(2),atol=.025) and abs(angle)<=math.radians(15) and
                    np.linalg.norm(motion[:,2])<=50.)
        if self.paint_time is None or self.paint_time.shape!=paint.shape or not reliable:
            was_tracking=self.stamp is not None
            self.reset();self.started=stamp
            self.paint_time=np.full(paint.shape,-np.inf,np.float32)
            self.clear_time=np.full(paint.shape,-np.inf,np.float32)
            self.block_time=np.full(paint.shape,-np.inf,np.float32)
            self.hits=np.zeros(paint.shape,np.uint16)
            self.status='RESET_UNRELIABLE_MOTION' if was_tracking else 'NEW_BANK'
        else:
            size=(paint.shape[1],paint.shape[0]);matrix=motion.astype(np.float32)
            for name in ('paint_time','clear_time','block_time'):
                value=getattr(self,name)
                # Timestamps are relative to the bank start to retain subsecond
                # precision; epoch seconds do not fit in float32 accurately.
                setattr(self,name,cv2.warpAffine(value,matrix,size,flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=-1e6))
            self.hits=cv2.warpAffine(self.hits,matrix,size,flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            self.travel+=float(np.linalg.norm(motion[:2,2]))*self.resolution
            step=np.eye(3);step[:2]=motion;self.transform=step@self.transform
            anchor=np.array([paint.shape[1]/2.,paint.shape[0],1.])
            displacement=float(np.linalg.norm((self.transform@anchor-anchor)[:2]))*self.resolution
            self.viewpoint_span=max(self.viewpoint_span,displacement)
            self.status='ACCUMULATING'
        relative=float(stamp-self.started);current=(paint>0)&(visible>0)&(blocked==0)
        self.accepted=0
        observed=(visible>0)&(blocked==0)
        missed=observed&~current
        self.hits[missed]=np.maximum(self.hits[missed].astype(np.int32)-1,0).astype(np.uint16)
        self.hits[current]=np.minimum(self.hits[current].astype(np.uint32)+1,255).astype(np.uint16)
        self.paint_time[current]=relative;self.clear_time[observed]=relative;self.block_time[blocked>0]=relative
        expired=relative-self.paint_time>self.ttl;self.hits[expired]=0
        self.stamp=stamp;self.frames+=1
        supported=(self.hits>=2)&~expired
        coverage=(relative-self.clear_time<=self.ttl)&(self.clear_time>self.block_time)
        self.supported=supported.astype(np.uint8)*255
        self.coverage=coverage.astype(np.uint8)*255
        return self.supported,self.coverage

    def verify(self,candidate,current_paint):
        """Require four measured edges, repeated images, motion and full view."""
        result=dict(candidate);polygon=np.asarray(candidate['polygon_bev'],float)
        bounded=(np.all(polygon[:,0]>=1) and np.all(polygon[:,0]<self.hits.shape[1]-1) and
            np.all(polygon[:,1]>=1) and np.all(polygon[:,1]<self.hits.shape[0]-1))
        region=np.zeros(self.hits.shape,np.uint8);cv2.fillConvexPoly(region,np.rint(polygon).astype(np.int32),1)
        inside=region>0
        seen_fraction=float(np.mean(self.coverage[inside]>0)) if inside.any() else 0.
        repeated=paint_support(self.supported,polygon,[True]*4,dilated=getattr(self,'support_dilated',None))
        # At least some CURRENT paint must agree. A stored rectangle alone is
        # not a new observation, even while its history is within the TTL.
        current_region=(current_paint>0)&(cv2.dilate(region,np.ones((5,5),np.uint8))>0)
        current_pixels=int(np.count_nonzero(current_region))
        current_edge_support=max(paint_support(current_paint,polygon,[j==i for j in range(4)],
            dilated=getattr(self,'current_dilated',None)) for i in range(4))
        complete=(bool(candidate.get('extent_complete')) and all(candidate['observed_edges']) and
            self.frames>=3 and self.stamp-self.started>=.3 and self.viewpoint_span>=.3 and
            bounded and repeated>=.78 and seen_fraction>=.98 and current_pixels>=20 and current_edge_support>=.25)
        relative=self.stamp-self.started
        occupied=inside&(relative-self.block_time<=self.ttl)&(self.block_time>=self.clear_time)
        occupancy='OCCUPIED' if occupied.any() else 'VISUALLY_CLEAR' if seen_fraction>=.98 else 'UNKNOWN'
        result.update(extent_complete=complete,temporal_verified=complete,
            evidence_source='TEMPORAL_OBSERVED_PAINT',coverage_fraction=seen_fraction,
            accumulated_frames=self.frames,accumulated_travel_m=self.travel,
            viewpoint_span_m=self.viewpoint_span,
            occupancy=occupancy,occupancy_source='CAMERA_TEMPORAL_OBJECT_EVIDENCE',
            confidence=min(float(candidate['confidence']),repeated),
            current_paint_pixels=current_pixels)
        if complete:self.accepted+=1
        return result

    def report(self):
        return dict(status=self.status,frames=self.frames,travel_m=round(self.travel,3),
            viewpoint_span_m=round(self.viewpoint_span,3),
            ttl_s=self.ttl,verified_candidates=self.accepted)
