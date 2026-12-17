"""Native-clock pose alignment and observed paint in a fixed metric canvas.

No registered parking geometry, vehicle commands, or missing-edge completion.
"""
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .parking_temporal import TemporalPaintEvidence
from .parking_selection import polygon_overlap


def quaternion_rotation(q):
    x,y,z,w=np.asarray(q,float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def slerp(a,b,t):
    a=np.asarray(a,float);b=np.asarray(b,float);dot=float(a@b)
    if dot<0:b=-b;dot=-dot
    if dot>.9995:
        q=a+t*(b-a);return q/np.linalg.norm(q)
    angle=math.acos(np.clip(dot,-1.,1.))
    return (math.sin((1-t)*angle)*a+math.sin(t*angle)*b)/math.sin(angle)


@dataclass
class AlignedPose:
    stamp: float
    position: np.ndarray
    quaternion: np.ndarray
    frame: str
    generation: int
    bracket_gap: float=0.

    @property
    def rotation(self):return quaternion_rotation(self.quaternion)


class PoseTimeline:
    """Interpolate only genuinely bracketed source poses; never extrapolate."""
    def __init__(self,max_gap=.12):
        self.rows=deque(maxlen=1200);self.max_gap=float(max_gap)
        self.generation=0;self.frame=None;self.error=None

    def add(self,stamp,position,quaternion,frame,speed=0.):
        p=np.asarray(position,float);q=np.asarray(quaternion,float)
        if (not math.isfinite(stamp) or stamp<=0 or p.shape!=(3,) or q.shape!=(4,) or not frame or
                not np.isfinite(p).all() or not np.isfinite(q).all() or not .99<=np.linalg.norm(q)<=1.01 or
                not math.isfinite(speed)):
            self.error='INVALID_SOURCE_POSE';return False
        q=q/np.linalg.norm(q)
        if self.rows:
            last=self.rows[-1];dt=stamp-last.stamp
            if dt==0:return False
            distance=np.linalg.norm(p-last.position)
            angle=2*math.acos(np.clip(abs(float(q@last.quaternion)),-1.,1.))
            discontinuity=(dt<0 or frame!=self.frame or dt>1. or
                distance>max(.35,(abs(speed)+2.)*max(dt,0.)+.15) or angle>max(.25,2.*max(dt,0.)))
            if discontinuity:self.rows.clear();self.generation+=1
        if self.frame is None:self.generation+=1
        self.frame=frame;self.error=None
        self.rows.append(AlignedPose(stamp,p.copy(),q.copy(),frame,self.generation))
        return True

    def at(self,stamp):
        if self.error:raise ValueError(self.error)
        if not self.rows:raise ValueError('WAIT_SOURCE_POSE')
        rows=list(self.rows);times=np.array([p.stamp for p in rows]);i=int(np.searchsorted(times,stamp))
        if i<len(rows) and abs(rows[i].stamp-stamp)<1e-6:
            p=rows[i];return AlignedPose(stamp,p.position.copy(),p.quaternion.copy(),p.frame,p.generation)
        if i==0 or i==len(rows):raise ValueError('WAIT_BRACKETED_SOURCE_POSE')
        a,b=rows[i-1],rows[i];gap=b.stamp-a.stamp
        if gap>self.max_gap:raise ValueError('SOURCE_POSE_GAP')
        f=(stamp-a.stamp)/gap
        return AlignedPose(stamp,a.position+f*(b.position-a.position),slerp(a.quaternion,b.quaternion,f),
            a.frame,a.generation,gap)


class GroundAnchor:
    """Gravity-aligned local ground; attitude changes do not tilt the road.

    The configured body-to-road height is a reference, not a live LiDAR fit.
    World XY paint coordinates remain fixed across local road-height changes.
    """
    def __init__(self,pose,reference_plane):
        a,b,c=np.asarray(reference_plane,float)
        local=np.array([-a,-b,1.])
        self.normal=np.array([0.,0.,1.]) if np.linalg.norm([a,b])<1e-8 else pose.rotation@local
        self.reference_height=float(c);self.offset=0.
        self.generation=pose.generation;self.frame=pose.frame
        self.body_plane(pose)

    def body_plane(self,pose):
        if pose.frame!=self.frame or pose.generation!=self.generation:raise ValueError('POSE_FRAME_CHANGED')
        normal=pose.rotation.T@self.normal
        self.offset=-self.reference_height*normal[2]-self.normal@pose.position
        offset=self.offset+self.normal@pose.position
        if normal[2]<.9:raise ValueError('GROUND_ATTITUDE_UNCERTAIN')
        return np.r_[-normal[:2]/normal[2],-offset/normal[2]]

    def world_xyz(self,xy):
        xy=np.asarray(xy,float)
        z=-(xy@self.normal[:2]+self.offset)/self.normal[2]
        return np.column_stack((xy,z))


def bev_world_matrix(ground,pose,origin,resolution):
    """Current BEV pixels -> fixed world canvas, including pitch/roll."""
    a=np.column_stack((-ground.left,-ground.forward))*ground.resolution
    b=ground.camera.position[:2]+ground.height*ground.resolution*ground.forward+ground.width/2*ground.resolution*ground.left
    r=pose.rotation
    lift=r[:2,:2]+np.outer(r[:2,2],ground.plane[:2])
    offset=pose.position[:2]+r[:2,2]*ground.plane[2]
    return np.column_stack((lift@a/resolution,(lift@b+offset-origin)/resolution))


class WorldPaintEvidence(TemporalPaintEvidence):
    """Absolute pose projections; dropped images do not erase static paint.

    Geometry can survive twelve seconds. Vacancy uses a separate fresh view
    window and never inherits the longer geometry lifetime.
    """
    def __init__(self,ttl=12.,size=800,resolution=.04,occupancy_ttl=1.):
        self.size=int(size);self.occupancy_ttl=float(occupancy_ttl)
        super().__init__(ttl,resolution)

    def reset(self):
        super().reset();self.origin=None;self.first_position=None;self.last_position=None
        self.current_paint=None;self.alignment_score=None;self.rejected_alignment=0
        self.current_visible=None
        self.alignment_raw_score=None;self.alignment_chance_support=None
        self.endpoint_time=None;self.endpoint_seen=None;self.endpoint_background=None
        self._dilation_stamp=None

    def prepare_dilations(self):
        if self._dilation_stamp==self.stamp:return
        self._dilation_stamp=self.stamp
        self.support_dilated=cv2.dilate(self.supported,np.ones((5,5),np.uint8))
        self.current_dilated=cv2.dilate(self.current_paint,np.ones((5,5),np.uint8))
        self.positive_time3=cv2.dilate(self.paint_time,np.ones((3,3),np.uint8))
        self.positive_time5=cv2.dilate(self.paint_time,np.ones((5,5),np.uint8))
        self.support3=cv2.dilate(self.supported,np.ones((3,3),np.uint8))>0

    def prepare(self,pose):
        if self.origin is None:self.origin=pose.position[:2]-self.size*self.resolution/2
        center=self.origin+self.size*self.resolution/2
        shift=np.rint((pose.position[:2]-center)/self.resolution).astype(int)
        if np.max(abs(shift))<self.size//5:return
        self.origin+=shift*self.resolution
        if self.paint_time is not None:
            m=np.array([[1.,0.,-float(shift[0])],[0.,1.,-float(shift[1])]])
            for name in ('paint_time','clear_time','block_time','hits','endpoint_time','endpoint_seen','endpoint_background'):
                value=getattr(self,name);fill=0 if name in ('hits','endpoint_seen','endpoint_background') else -1e6
                setattr(self,name,cv2.warpAffine(value,m,(self.size,self.size),flags=cv2.INTER_NEAREST,borderValue=fill))

    def update_world(self,paint,visible,blocked,stamp,ground,pose,weak_paint=None,endpoint_visible=None):
        if self.stamp is not None and stamp<=self.stamp:return None
        if abs(stamp-pose.stamp)>.001:raise ValueError('IMAGE_POSE_STAMP_MISMATCH')
        self.prepare(pose)
        matrix=bev_world_matrix(ground,pose,self.origin,self.resolution)
        warp=lambda a:cv2.warpAffine(a,matrix,(self.size,self.size),flags=cv2.INTER_NEAREST)
        weak=warp(paint if weak_paint is None else weak_paint)
        reliable=warp(visible if endpoint_visible is None else endpoint_visible)
        paint,visible,blocked=map(warp,(paint,visible,blocked))
        current=(paint>0)&(visible>0)&(blocked==0)
        observed=(visible>0)&(blocked==0)
        if self.paint_time is None:
            self.started=stamp;shape=paint.shape
            self.paint_time=np.full(shape,-np.inf,np.float32);self.clear_time=self.paint_time.copy()
            self.block_time=self.paint_time.copy();self.hits=np.zeros(shape,np.uint16)
            self.endpoint_time=self.paint_time.copy();self.endpoint_seen=np.zeros(shape,np.uint16)
            self.endpoint_background=np.zeros(shape,np.uint16)
            self.first_position=pose.position[:2].copy();self.last_position=self.first_position.copy()
        relative=float(stamp-self.started)
        previous=(self.hits>=2)&(relative-self.paint_time<=self.ttl)&observed
        common=int(previous.sum());self.alignment_score=None
        # Independent pose alignment must still agree with the real current
        # paint. Keep uncertain history as history; do not mint a fresh bay.
        if common>=120:
            aligned_paint=current|((weak>0)&observed)
            dilated=cv2.dilate(aligned_paint.astype(np.uint8),np.ones((7,7),np.uint8))>0
            self.alignment_raw_score=float(np.mean(dilated[previous]))
            nearby=cv2.dilate(previous.astype(np.uint8),np.ones((31,31),np.uint8))>0
            immediate=cv2.dilate(previous.astype(np.uint8),np.ones((9,9),np.uint8))>0
            background=nearby&~immediate&observed
            chance=float(np.mean(dilated[background])) if background.sum()>=120 else float(np.mean(dilated[observed]))
            self.alignment_chance_support=chance
            # Dense asphalt texture is not evidence that two painted lines
            # agree. Require support above the local accidental-match rate.
            self.alignment_score=max(0.,(self.alignment_raw_score-chance)/(1-chance)) if chance<.98 else 0.
            if self.alignment_score<.6:
                self.accepted=0;self.status='POSE_PAINT_ALIGNMENT_UNCERTAIN';self.rejected_alignment+=1
                # Never learn uncertain new paint, but current object evidence
                # must still prevent a remembered bay being called vacant.
                self.block_time[blocked>0]=relative
                self.current_paint=paint;return None
        missed=observed&~current
        self.hits[missed]=np.maximum(self.hits[missed].astype(np.int32)-1,0).astype(np.uint16)
        self.hits[current]=np.minimum(self.hits[current].astype(np.uint32)+1,255).astype(np.uint16)
        self.paint_time[current]=relative;self.clear_time[observed]=relative;self.block_time[blocked>0]=relative
        old_endpoint=relative-self.endpoint_time>self.ttl
        self.endpoint_seen[old_endpoint]=0;self.endpoint_background[old_endpoint]=0
        endpoint_observed=observed&(reliable>0)
        self.endpoint_seen[endpoint_observed]=np.minimum(self.endpoint_seen[endpoint_observed].astype(np.uint32)+1,255)
        self.endpoint_time[endpoint_observed]=relative
        background=endpoint_observed&(weak==0)
        self.endpoint_background[background]=np.minimum(self.endpoint_background[background].astype(np.uint32)+1,255)
        self.endpoint_background[endpoint_observed&(weak>0)]=0
        expired=relative-self.paint_time>self.ttl;self.hits[expired]=0
        self.supported=((self.hits>=2)&~expired).astype(np.uint8)*255
        self.coverage=((relative-self.clear_time<=self.ttl)&(self.clear_time>self.block_time)).astype(np.uint8)*255
        self.travel+=float(np.linalg.norm(pose.position[:2]-self.last_position))
        self.last_position=pose.position[:2].copy();self.viewpoint_span=max(self.viewpoint_span,float(np.linalg.norm(pose.position[:2]-self.first_position)))
        self.stamp=stamp;self.frames+=1;self.accepted=0;self.current_paint=paint;self.current_visible=visible;self.status='WORLD_ACCUMULATING'
        return self.supported,self.coverage

    def open_end_evidence(self,polygon,observed_edges):
        """Three painted sides need two measured tips AND observed clear road
        beyond both tips. Cropped, occluded and weakly continuing lines fail.
        """
        if sum(observed_edges)!=3:return False,None
        missing=observed_edges.index(False)
        if missing not in (1,3):return False,None
        p=np.asarray(polygon,float);relative=self.stamp-self.started
        self.prepare_dilations();paint=self.support3;recent=self.positive_time3
        times=[]
        endpoints=((1,0),(2,3)) if missing==1 else ((0,1),(3,2))
        for tip,inside in endpoints:
            direction=p[tip]-p[inside];direction/=np.linalg.norm(direction)
            normal=np.array([-direction[1],direction[0]])
            # Hough lines can sit on a thick stripe's edge. Locate the actual
            # repeated stripe centre before checking the road beyond its tip;
            # otherwise the background test can run beside a continuing line.
            along=np.arange(-.5,-.119,self.resolution)/self.resolution
            across=np.arange(-.2,.201,self.resolution)/self.resolution
            samples=p[tip]+along[:,None,None]*direction+across[None,:,None]*normal
            samples=np.rint(samples).astype(int)
            valid=(samples[:,:,0]>=0)&(samples[:,:,0]<self.size)&(samples[:,:,1]>=0)&(samples[:,:,1]<self.size)
            stripe=np.zeros(valid.shape,bool)
            stripe[valid]=self.supported[samples[:,:,1][valid],samples[:,:,0][valid]]>0
            if np.mean(stripe.any(axis=1))<.8:return False,None
            centre=float(np.median(np.broadcast_to(across,stripe.shape)[stripe]))
            tip_position=p[tip]+normal*centre
            def band(lo,hi):
                a=tip_position+direction*lo/self.resolution;b=tip_position+direction*hi/self.resolution
                quad=np.array([a+normal*.07/self.resolution,b+normal*.07/self.resolution,
                    b-normal*.07/self.resolution,a-normal*.07/self.resolution])
                if np.any(quad<1) or np.any(quad[:,0]>=self.size-1) or np.any(quad[:,1]>=self.size-1):return None
                lower=np.floor(quad.min(axis=0)).astype(int);upper=np.ceil(quad.max(axis=0)).astype(int)+1
                mask=np.zeros((upper[1]-lower[1],upper[0]-lower[0]),np.uint8)
                cv2.fillConvexPoly(mask,np.rint(quad-lower).astype(np.int32),1)
                yy,xx=np.nonzero(mask)
                return yy+lower[1],xx+lower[0]
            before=band(-.5,-.12);after=band(.2,.65)
            if before is None or after is None or not len(before[0]) or not len(after[0]):return False,None
            if np.mean(paint[before])<.8:return False,None
            visible=(relative-self.endpoint_time[after]<=self.ttl)&(self.endpoint_seen[after]>=2)&(self.endpoint_time[after]>self.block_time[after])
            if np.mean(visible)<.98:return False,None
            clear=visible&(self.endpoint_background[after]>=2)
            if np.mean(clear)<.85:return False,None
            pt=recent[before];pt=pt[np.isfinite(pt)&(pt>=relative-self.ttl)]
            if not len(pt):return False,None
            times.extend((float(np.percentile(pt,20)),float(np.percentile(self.endpoint_time[after][clear],20))))
        return True,self.started+min(times)

    def verify(self,candidate,current_paint=None):
        self.prepare_dilations()
        c=super().verify(candidate,self.current_paint)
        open_verified,endpoint_stamp=self.open_end_evidence(candidate['polygon_bev'],candidate['observed_edges'])
        if open_verified:
            polygon=np.asarray(candidate['polygon_bev']);inside=np.zeros(self.hits.shape,np.uint8)
            cv2.fillConvexPoly(inside,np.rint(polygon).astype(np.int32),1)
            from .parking_tracking import paint_support
            repeated=paint_support(self.supported,polygon,candidate['observed_edges'],dilated=self.support_dilated)
            current=max(paint_support(self.current_paint,polygon,[i==j for i in range(4)],dilated=self.current_dilated) for j in (0,2))
            fully_current=(paint_support(self.current_paint,polygon,candidate['observed_edges'],dilated=self.current_dilated)>=.8 and
                np.mean(self.current_visible[inside>0]>0)>=.98)
            complete=(candidate.get('extent_complete') and self.frames>=3 and self.stamp-self.started>=.3 and
                (self.viewpoint_span>=.3 or fully_current) and repeated>=.78 and c['coverage_fraction']>=.98 and current>=.25 and
                np.count_nonzero((self.current_paint>0)&(inside>0))>=20)
            c.update(extent_complete=bool(complete),temporal_verified=bool(complete),
                open_ends_verified=bool(complete),confidence=min(float(candidate['confidence']),repeated))
            if complete:self.accepted+=1
        recent=self.positive_time5
        edge_times={};polygon=np.asarray(candidate['polygon_bev'])
        for i in range(4):
            a,b=polygon[i],polygon[(i+1)%4]
            pts=np.rint(np.linspace(a,b,max(12,round(np.linalg.norm(b-a))))).astype(int)
            valid=(pts[:,0]>=0)&(pts[:,0]<self.size)&(pts[:,1]>=0)&(pts[:,1]<self.size)
            pts=pts[valid];values=recent[pts[:,1],pts[:,0]]
            values=values[np.isfinite(values)&(values>=self.stamp-self.started-self.ttl)]
            if len(values):edge_times[i]=float(np.percentile(values,20))
        c['geometry_observed_stamp']=self.started+min(edge_times.values()) if len(edge_times)==4 else self.started
        if open_verified:
            painted_times=[edge_times[i] for i in range(4) if candidate['observed_edges'][i] and i in edge_times]
            c['geometry_observed_stamp']=min(endpoint_stamp,self.started+min(painted_times)) if painted_times else endpoint_stamp
        region=np.zeros(self.hits.shape,np.uint8)
        cv2.fillConvexPoly(region,np.rint(candidate['polygon_bev']).astype(np.int32),1)
        inside=region>0;relative=self.stamp-self.started
        fresh=(relative-self.clear_time<=self.occupancy_ttl)&(self.clear_time>self.block_time)
        freshness=float(np.mean(fresh[inside])) if inside.any() else 0.
        if c['occupancy']=='VISUALLY_CLEAR' and freshness<.98:c['occupancy']='UNKNOWN'
        c.update(occupancy_fresh_coverage_fraction=freshness,alignment_source='SOURCE_TIME_VEHICLE_POSE',
            world_corners=(np.asarray(candidate['polygon_bev'])*self.resolution+self.origin).tolist())
        return c

    def local_candidates(self,ground,pose):
        """Search the current metric neighbourhood, not every old painted row."""
        if self.frames<3:return []
        from .parking_core import marking_candidates
        matrix=bev_world_matrix(ground,pose,self.origin,self.resolution)
        inverse=cv2.invertAffineTransform(matrix);size=(ground.width,ground.height)
        paint=cv2.warpAffine(self.supported,inverse,size,flags=cv2.INTER_NEAREST)
        coverage=cv2.warpAffine(self.coverage,inverse,size,flags=cv2.INTER_NEAREST)
        result=marking_candidates(paint,valid_mask=coverage)
        for c in result:c['polygon_bev']=c['polygon_bev']@matrix[:,:2].T+matrix[:,2]
        return result

    def to_body_candidate(self,candidate,ground,pose,anchor):
        c=dict(candidate);world=np.asarray(c['world_corners'])
        body=(anchor.world_xyz(world)-pose.position)@pose.rotation
        c['polygon_bev']=ground.to_pixels(body[:,:2])
        return c

    def report(self):
        return dict(super().report(),coordinate_basis='FIXED_WORLD',alignment_score=self.alignment_score,
            alignment_raw_score=self.alignment_raw_score,alignment_chance_support=self.alignment_chance_support,
            rejected_alignment=self.rejected_alignment,occupancy_ttl_s=self.occupancy_ttl)


def same_side_pair(a,b):
    """Observed parallel sides identify partial views without merging neighbours."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    axis=a[1]-a[0];axis/=np.linalg.norm(axis)
    other=b[1]-b[0];other/=np.linalg.norm(other)
    if abs(axis@other)<math.cos(math.radians(7)):return False
    normal=np.array([-axis[1],axis[0]])
    offsets=lambda p:np.sort([np.mean(p[:2],axis=0)@normal,np.mean(p[2:],axis=0)@normal])
    if np.max(abs(offsets(a)-offsets(b)))>.2:return False
    aa,bb=np.sort(a@axis),np.sort(b@axis)
    return min(aa[-1],bb[-1])-max(aa[0],bb[0])>.25


def consistent_full_polygon(polygon,reference):
    p=np.asarray(polygon,float);r=np.asarray(reference,float)
    choices=[np.roll(p[::-1] if reverse else p,shift,axis=0) for reverse in (False,True) for shift in range(4)]
    aligned=min(choices,key=lambda q:np.mean(np.linalg.norm(q-r,axis=1)))
    center=np.linalg.norm(aligned.mean(0)-r.mean(0))
    sides=np.linalg.norm(np.roll(aligned,-1,axis=0)-aligned,axis=1)
    previous=np.linalg.norm(np.roll(r,-1,axis=0)-r,axis=1)
    compatible=(center<=.35 and np.mean(np.linalg.norm(aligned-r,axis=1))<=.4 and
        np.max(abs(sides[[0,2]]-previous[[0,2]]))<=.5 and
        np.max(abs(sides[[1,3]]-previous[[1,3]]))<=.25)
    return compatible,aligned,float(center)


class WorldSlotTracker:
    """Stable world IDs; no frozen fresh outputs when current paint is absent."""
    def __init__(self,ttl=12.,confirmations=3):
        self.ttl=ttl;self.confirmations=confirmations;self.next_id=1;self.reset()

    def reset(self):self.tracks=[];self.stamp=None

    @staticmethod
    def strict_candidate(candidate):
        # An unseen cap cannot be assumed to be an open entrance. Accept four
        # painted boundaries or independently verified actual side-line tips.
        return dict(candidate,extent_complete=bool(candidate.get('extent_complete')) and
            (all(candidate['observed_edges']) or bool(candidate.get('open_ends_verified'))))

    def reobserved(self,stamp,ground,pose,anchor,bank,paint,visible):
        """Recheck two current sides of a previously measured four-edge bay.

        Full geometry has its own expiry. A partial image cannot renew the
        timestamp of an unseen end cap or assert fresh vacancy.
        """
        if bank.paint_time is None or bank.status not in ('WORLD_ACCUMULATING','POSE_PAINT_ALIGNMENT_UNCERTAIN'):return []
        supported=cv2.dilate(paint,np.ones((5,5),np.uint8))>0;result=[]
        for t in self.tracks:
            c=t.get('full_candidate');geometry_stamp=t.get('geometry_stamp',-math.inf)
            age=stamp-geometry_stamp
            if c is None or not 0<=age<=8. or t['complete_hits']<self.confirmations:continue
            world=t['full_polygon'];body=(anchor.world_xyz(world)-pose.position)@pose.rotation
            polygon=ground.to_pixels(body[:,:2]);scores=[];raw_scores=[];lengths=[]
            for edge in (0,2):
                a,b=polygon[edge],polygon[(edge+1)%4]
                points=np.rint(np.linspace(a,b,max(12,round(np.linalg.norm(b-a))))).astype(int)
                valid=(points[:,0]>=0)&(points[:,0]<paint.shape[1])&(points[:,1]>=0)&(points[:,1]<paint.shape[0])
                points=points[valid]
                if len(points):points=points[visible[points[:,1],points[:,0]]>0]
                lengths.append(len(points)*ground.resolution)
                raw=float(np.mean(supported[points[:,1],points[:,0]])) if len(points) else 0.
                raw_scores.append(raw);normal=np.array([-(b-a)[1],(b-a)[0]])/max(np.linalg.norm(b-a),1e-9)
                background=[]
                for sign in (-1.,1.):
                    offset=np.rint(points+sign*normal*.24/ground.resolution).astype(int)
                    valid=(offset[:,0]>=0)&(offset[:,0]<paint.shape[1])&(offset[:,1]>=0)&(offset[:,1]<paint.shape[0])
                    offset=offset[valid]
                    if len(offset):offset=offset[visible[offset[:,1],offset[:,0]]>0]
                    if len(offset):background.extend(supported[offset[:,1],offset[:,0]].tolist())
                chance=float(np.mean(background)) if len(background)>=10 else .5
                scores.append(max(0.,(raw-chance)/(1-chance)) if chance<.98 else 0.)
            if min(lengths)<.6 or min(raw_scores)<.8 or min(scores)<.7:continue
            pix=(world-bank.origin)/bank.resolution;region=np.zeros(bank.hits.shape,np.uint8)
            cv2.fillConvexPoly(region,np.rint(pix).astype(np.int32),1);inside=region>0
            if not inside.any():continue
            relative=stamp-bank.started
            historical=relative-np.maximum(bank.clear_time,bank.block_time)<=bank.ttl
            coverage=float(np.mean(historical[inside]));fresh=(relative-bank.clear_time<=bank.occupancy_ttl)&(bank.clear_time>bank.block_time)
            occupied=inside&(relative-bank.block_time<=bank.occupancy_ttl)&(bank.block_time>=bank.clear_time)
            freshness=float(np.mean(fresh[inside]))
            occupancy=('OCCUPIED' if occupied.any() else 'UNKNOWN' if bank.status=='POSE_PAINT_ALIGNMENT_UNCERTAIN'
                else 'VISUALLY_CLEAR' if freshness>=.98 else 'UNKNOWN')
            if coverage<.98:continue
            result.append(dict(c,polygon_bev=polygon,world_corners=world.tolist(),extent_complete=True,
                evidence_source='TEMPORAL_OBSERVED_PAINT',temporal_verified=True,
                coverage_fraction=coverage,occupancy=occupancy,occupancy_source='CAMERA_TEMPORAL_OBJECT_EVIDENCE',
                occupancy_fresh_coverage_fraction=freshness,
                observation_source='POSE_PAINT_RECHECK',prediction_age_sec=age,geometry_observed_stamp=geometry_stamp,
                accumulated_frames=bank.frames,viewpoint_span_m=bank.viewpoint_span,
                confidence=min(c['confidence'],min(scores))*(1-.025*age)))
        return result

    def update(self,candidates,stamp,world_polygons):
        if self.stamp is not None and stamp<=self.stamp:return []
        self.stamp=stamp
        previous=[t for t in self.tracks if 0<=stamp-t['stamp']<=self.ttl]
        normalized=[]
        for c,poly in zip(candidates,world_polygons):
            c=self.strict_candidate(c)
            if c['extent_complete'] and c.get('observation_source')!='POSE_PAINT_RECHECK':
                for t in previous:
                    estimate=t.get('anchor') if t.get('anchor') is not None else t.get('estimate')
                    if estimate is not None and t['complete_hits']>=self.confirmations and (
                            polygon_overlap(poly,estimate)>=.35 or same_side_pair(poly,estimate)):
                        if not consistent_full_polygon(poly,estimate)[0]:
                            c=dict(c,extent_complete=False,geometry_conflict=True)
            normalized.append((c,poly))
        ordered=sorted(normalized,key=lambda row:(not row[0].get('extent_complete',True),-row[0]['confidence']))
        chosen=[]
        for c,poly in ordered:
            if any(polygon_overlap(poly,p)>.55 or same_side_pair(poly,p) for _,p in chosen):continue
            chosen.append((c,np.asarray(poly,float)))
        used=set();out=[];next_tracks=[]
        for c,poly in chosen:
            matches=[]
            for j,t in enumerate(previous):
                if j in used:continue
                score=polygon_overlap(poly,t['polygon'])
                if score<.4 and not same_side_pair(poly,t['polygon']):continue
                estimate=t.get('anchor') if t.get('anchor') is not None else t.get('estimate')
                if estimate is not None:
                    if c['extent_complete'] and not consistent_full_polygon(poly,estimate)[0]:continue
                    if not c['extent_complete']:
                        axis=estimate[1]-estimate[0];axis/=np.linalg.norm(axis)
                        interval=poly@axis;known=estimate@axis
                        if interval.min()<known.min()-.3 or interval.max()>known.max()+.3:continue
                matches.append((max(score,.4),j,t))
            matches.sort(key=lambda row:-row[0]);old=None
            if matches and (len(matches)==1 or matches[0][0]-matches[1][0]>=.12):
                _,j,old=matches[0];used.add(j)
            if old is None:
                identifier=self.next_id;self.next_id+=1;hits=0;complete_hits=0
            else:
                identifier=old['id'];hits=old['hits']
                complete_hits=old['complete_hits'] if stamp-old['last_complete']<=1.5 else 0
            hits+=1;complete=bool(c.get('extent_complete',True))
            if complete:complete_hits+=1
            estimate=old.get('estimate') if old else None
            if complete:
                if estimate is None:estimate=poly.copy()
                elif c.get('observation_source')!='POSE_PAINT_RECHECK':
                    _,aligned,residual=consistent_full_polygon(poly,estimate)
                    from .parking_tracking import align_polygon
                    aligned,aligned_edges=align_polygon(poly,estimate,c['observed_edges'])
                    estimate=.85*estimate+.15*aligned
                    transform=cv2.getAffineTransform(poly[:3].astype(np.float32),np.asarray(c['polygon_bev'][:3],np.float32))
                    c=dict(c,polygon_bev=estimate@transform[:,:2].T+transform[:,2],
                        observed_edges=aligned_edges,geometry_smoothed=True,world_measurement_residual_m=residual)
                    poly=estimate.copy()
                    axis=poly[1]-poly[0]
                    c['depth_m']=float((np.linalg.norm(axis)+np.linalg.norm(poly[2]-poly[3]))/2)
                    c['width_m']=float(abs(np.cross(axis,poly[3]-poly[0]))/np.linalg.norm(axis))
            last_complete=stamp if complete else old['last_complete'] if old else -math.inf
            anchor=old.get('anchor') if old else None
            if anchor is None and complete and complete_hits>=self.confirmations:anchor=estimate.copy()
            state='CANDIDATE' if c.get('geometry_conflict') else 'PARTIAL_MARKING' if not complete else 'MARKING_CONFIRMED' if complete_hits>=self.confirmations and c['confidence']>=.72 else 'CANDIDATE'
            out.append(dict(c,id=identifier,observations=hits,state=state,last_seen_stamp=stamp,
                last_detection_stamp=stamp,polygon_stamp=stamp,observation_source='DETECTION',
                geometry_smoothed=c.get('geometry_smoothed',False),prediction_age_sec=c.get('prediction_age_sec',0.),world_corners=poly.tolist()))
            out[-1]['observation_source']=c.get('observation_source','DETECTION')
            kept=old['polygon'] if old and not complete and old['complete_hits'] else poly
            full_candidate=old.get('full_candidate') if old else None
            full_polygon=old.get('full_polygon') if old else None
            geometry_stamp=old.get('geometry_stamp',-math.inf) if old else -math.inf
            if complete and (all(c['observed_edges']) or c.get('open_ends_verified')) and c.get('observation_source')!='POSE_PAINT_RECHECK':
                full_candidate=dict(c);full_polygon=poly.copy();geometry_stamp=c.get('geometry_observed_stamp',stamp)
            next_tracks.append(dict(id=identifier,polygon=kept.copy(),stamp=stamp,hits=hits,
                complete_hits=complete_hits,last_complete=last_complete,
                estimate=estimate,
                anchor=anchor,
                full_candidate=full_candidate,full_polygon=full_polygon,geometry_stamp=geometry_stamp))
        self.tracks=next_tracks+[t for j,t in enumerate(previous) if j not in used]
        return out
