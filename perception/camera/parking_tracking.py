"""ROS-free, fresh-image-supported parking marking tracking."""
import math
import cv2
import numpy as np


def align_polygon(polygon, reference, observed):
    """Preserve corner/edge correspondence when Hough sides reverse order."""
    polygon=np.asarray(polygon,dtype=float)
    choices=[]
    for reverse in (False,True):
        order=np.arange(4)[::-1] if reverse else np.arange(4)
        for shift in range(4):
            indices=np.roll(order,shift)
            points=polygon[indices]
            edges=[observed[int(i if (j-i)%4==1 else j)] for i,j in zip(indices,np.roll(indices,-1))]
            choices.append((float(np.mean((points-reference)**2)),points,edges))
    _,points,edges=min(choices,key=lambda p:p[0])
    return points,edges


def paint_support(mask,polygon,observed,dilated=None):
    supported=cv2.dilate(mask,np.ones((5,5),np.uint8)) if dilated is None else dilated
    scores=[]
    for i,visible in enumerate(observed):
        if not visible:
            continue
        a,b=polygon[i],polygon[(i+1)%4]
        pts=np.rint(np.linspace(a,b,max(12,round(np.linalg.norm(b-a))))).astype(int)
        if np.any(pts[:,0]<0) or np.any(pts[:,0]>=mask.shape[1]) or np.any(pts[:,1]<0) or np.any(pts[:,1]>=mask.shape[0]):
            return 0.
        scores.append(float(np.mean(supported[pts[:,1],pts[:,0]]>0)))
    return min(scores) if scores else 0.


class GroundMotionTracker:
    """Bounded KLT/RANSAC rigid ground motion; failure disables extrapolation."""
    def __init__(self,max_frame_gap=.45):
        self.max_frame_gap=float(max_frame_gap)
        self.reset()

    def reset(self):
        self.gray=self.mask=self.stamp=None
        self.feature_mask=None
        self.status='NO_PREVIOUS_FRAME'
        self.inliers=0
        self.metrics={}

    def update(self,bev,mask,stamp,feature_mask=None,image_to_bev=None):
        gray=cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)
        previous,previous_mask,previous_stamp=self.gray,self.mask,self.stamp
        previous_features=self.feature_mask
        self.gray,self.mask,self.stamp=gray,mask.copy(),stamp
        self.feature_mask=(cv2.dilate(mask,np.ones((5,5),np.uint8)) if feature_mask is None else feature_mask.copy())
        self.inliers=0
        self.metrics={}
        if previous is None or previous.shape!=gray.shape or not 0 < stamp-previous_stamp <= self.max_frame_gap:
            self.status='NO_CONTINUOUS_FRAME';return None
        features=cv2.goodFeaturesToTrack(previous,maxCorners=100,qualityLevel=.015,minDistance=6,
            mask=previous_features,blockSize=5)
        if features is None or len(features)<8:
            self.status='INSUFFICIENT_PAINT_FEATURES';return None
        current,ok,error=cv2.calcOpticalFlowPyrLK(previous,gray,features,None,winSize=(21,21),maxLevel=2)
        if current is None:
            self.status='FLOW_FAILED';return None
        back,back_ok,_=cv2.calcOpticalFlowPyrLK(gray,previous,current,None,winSize=(21,21),maxLevel=2)
        if back is None:
            self.status='FLOW_FAILED';return None
        keep=(ok.ravel()>0)&(back_ok.ravel()>0)&(error.ravel()<25)&(
            np.linalg.norm(back.reshape(-1,2)-features.reshape(-1,2),axis=1)<.9)
        p=features.reshape(-1,2)[keep];q=current.reshape(-1,2)[keep]
        if image_to_bev is not None and len(p):
            # Flow is measured in original pixels, then fitted in the common
            # metric ground view. Never fit stretched BEV interpolation texture.
            height,width=gray.shape
            rounded=np.rint(q).astype(int)
            valid=(rounded[:,0]>=0)&(rounded[:,0]<width)&(rounded[:,1]>=0)&(rounded[:,1]<height)
            safe=rounded.clip([0,0],[width-1,height-1])
            valid&=self.feature_mask[safe[:,1],safe[:,0]]>0
            if np.count_nonzero(valid)<8:
                self.status='INSUFFICIENT_FLOW';return None
            p=cv2.perspectiveTransform(p[valid].reshape(-1,1,2),image_to_bev).reshape(-1,2)
            q=cv2.perspectiveTransform(q[valid].reshape(-1,1,2),image_to_bev).reshape(-1,2)
        if len(p)<8:
            self.status='INSUFFICIENT_FLOW';return None
        matrix,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=1.5,
                                                  maxIters=300,confidence=.98,refineIters=5)
        if matrix is None or not np.isfinite(matrix).all():
            self.status='MOTION_FIT_FAILED';return None
        good=inliers.ravel()>0;self.inliers=int(good.sum())
        scale=float(np.linalg.norm(matrix[:,0]));angle=math.atan2(matrix[1,0],matrix[0,0])
        spread=cv2.contourArea(cv2.convexHull(p[good])) if self.inliers>=3 else 0.
        self.metrics=dict(inliers=self.inliers,inlier_ratio=float(good.mean()),spread_px2=float(spread),
            scale=scale,angle_deg=math.degrees(angle),translation_px=float(np.linalg.norm(matrix[:,2])))
        if (self.inliers<8 or good.mean()<.65 or spread<400 or not .975<=scale<=1.025 or
                abs(angle)>math.radians(15) or np.linalg.norm(matrix[:,2])>50):
            self.status='UNRELIABLE_MOTION';return None
        # Ground motion has unit scale. Slight fit scale changes come from noise.
        matrix[:,:2]/=scale
        matrix[:,2]=np.median(q[good]-p[good]@matrix[:,:2].T,axis=0)
        residual=np.linalg.norm(p[good]@matrix[:,:2].T+matrix[:,2]-q[good],axis=1)
        if np.percentile(residual,90)>1.8:
            self.status='NONRIGID_MOTION';return None
        self.status='VALID';return matrix


class EvidenceTracker:
    """Smooth matched corners; bridge misses only with validated current paint."""
    def __init__(self,confirmations=3,ttl=.6):
        self.confirmations,self.ttl=confirmations,ttl
        self.next_id=1
        self.reset()

    def reset(self):
        self.tracks=[];self.last_stamp=None

    def update(self,candidates,stamp,now,motion=None,mask=None):
        if not math.isfinite(stamp) or not math.isfinite(now) or now-stamp>self.ttl or stamp-now>.1:
            self.reset();return []
        if self.last_stamp is not None and stamp<self.last_stamp:
            self.reset();return []
        if self.last_stamp is not None and stamp==self.last_stamp:
            return []
        continuous=self.last_stamp is not None and stamp-self.last_stamp<=.45
        if motion is not None:
            motion=np.asarray(motion,dtype=float)
            if not continuous or motion.shape!=(2,3) or not np.isfinite(motion).all():
                motion=None
        previous=[dict(t) for t in self.tracks if stamp-t['last_seen_stamp']<=self.ttl]
        for t in previous:
            t['motion_aligned']=motion is not None and t.get('polygon_stamp')==self.last_stamp
            if t['motion_aligned']:
                t['polygon_bev']=t['polygon_bev']@motion[:,:2].T+motion[:,2]
        used=set();result=[]
        for raw in candidates:
            c=dict(raw);center=c['polygon_bev'].mean(axis=0);match=None
            for j,t in enumerate(previous):
                if j in used:
                    continue
                distance=np.linalg.norm(center-t['polygon_bev'].mean(axis=0))*.04
                size_delta=abs(c['width_m']-t['width_m'])+abs(c['depth_m']-t['depth_m'])
                aligned,edges=align_polygon(c['polygon_bev'],t['polygon_bev'],c['observed_edges'])
                corner_error=float(np.mean(np.linalg.norm(aligned-t['polygon_bev'],axis=1))*.04)
                if distance<.6 and size_delta<.9 and corner_error<.55:
                    cost=distance+corner_error
                    if match is None or cost<match[0]:
                        match=(cost,j,t,aligned,edges)
            smoothed=False
            if match is None:
                track_id,hits=self.next_id,1;self.next_id+=1
            else:
                _,j,t,aligned,edges=match;used.add(j)
                c['polygon_bev']=aligned;c['observed_edges']=edges
                track_id,hits=t['id'],t['observations']+1
                if (t['motion_aligned'] and mask is not None and
                        c.get('extent_complete',True)==t.get('extent_complete',True)):
                    filtered=.45*aligned+.55*t['polygon_bev']
                    if paint_support(mask,filtered,edges)>=.72:
                        c['polygon_bev']=filtered;smoothed=True
            state=('PARTIAL_MARKING' if not c.get('extent_complete',True) else
                   'MARKING_CONFIRMED' if hits>=self.confirmations else 'CANDIDATE')
            result.append(dict(c,id=track_id,observations=hits,last_seen_stamp=stamp,
                last_detection_stamp=stamp,state=state,occupancy=c.get('occupancy','UNKNOWN'),
                polygon_stamp=stamp,
                observation_source='DETECTION',geometry_smoothed=smoothed,prediction_age_sec=0.))
        # No frozen displays: a missing hypothesis must be supported by a new
        # image AND reliable ground motion, for at most ttl since full detection.
        if motion is not None and mask is not None:
            for j,t in enumerate(previous):
                if t.get('evidence_source')=='TEMPORAL_OBSERVED_PAINT':continue
                if j in used or not t['motion_aligned'] or t['state']!='MARKING_CONFIRMED' or stamp-t['last_detection_stamp']>self.ttl:
                    continue
                if paint_support(mask,t['polygon_bev'],t['observed_edges'])<.78:
                    continue
                if any(np.linalg.norm(t['polygon_bev'].mean(axis=0)-c['polygon_bev'].mean(axis=0))*.04<.65 for c in result):
                    continue
                result.append(dict(t,last_seen_stamp=stamp,polygon_stamp=stamp,observation_source='PAINT_RECHECK',
                    prediction_age_sec=stamp-t['last_detection_stamp'],geometry_smoothed=False))
                used.add(j)
        self.tracks=result+[t for j,t in enumerate(previous) if j not in used]
        self.last_stamp=stamp
        return result
