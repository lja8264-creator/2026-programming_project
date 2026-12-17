"""Conservative world slot memory. Geometry is independent of vacancy evidence."""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import rotation, wrap


def pixels_to_world(pixels, intrinsic, optical_to_vehicle, camera_position,
                    aligned_pose, image_stamp, plane=(0.,0.,0.), rectified=True):
    """Rectified pinhole rays intersect z=a*x+b*y+c in the VEHICLE frame.

    aligned_pose is the existing morai_camera PoseTimeline.at(image_stamp) result.
    No latest-pose fallback, missing calibration, or unseen-corner completion.
    Caller must invalidate its tracker when pose generation/frame changes.
    """
    if not rectified: raise ValueError('Rectify distorted pixels before projection')
    if abs(aligned_pose.stamp-image_stamp)>1e-6: raise ValueError('IMAGE_POSE_STAMP_MISMATCH')
    k=np.asarray(intrinsic,float);r=np.asarray(optical_to_vehicle,float)
    origin=np.asarray(camera_position,float);a,b,c=plane
    uv=np.asarray(pixels,float).reshape(-1,2)
    if not all(np.isfinite(v).all() for v in (k,r,origin,uv)):
        raise ValueError('Nonfinite projection input')
    rays=np.column_stack((uv,np.ones(len(uv)))) @ np.linalg.inv(k).T @ r.T
    normal=np.array([-a,-b,1.]);den=rays@normal
    with np.errstate(divide='ignore',invalid='ignore'):
        distance=(c-origin@normal)/den
    if np.any(np.abs(den)<1e-5) or np.any(distance<=0) or np.any(distance>50):
        raise ValueError('RAY_NOT_ON_RELIABLE_GROUND')
    local=origin+distance[:,None]*rays
    return local@aligned_pose.rotation.T+aligned_pose.position


@dataclass
class Detection:
    mean: np.ndarray  # world x,y,desired forward yaw,depth,width; full geometry only
    covariance: np.ndarray  # 5x5 includes measurement + camera/pose uncertainty
    stamp: float
    viewpoint: np.ndarray
    complete: bool = True
    quality: bool = True
    source_id: str = ''


@dataclass
class Track:
    id: int
    mean: np.ndarray
    covariance: np.ndarray
    last_seen: float
    last_full: float
    first_view: np.ndarray
    baseline: float = 0.
    accepted: int = 1
    full: bool = False


class SlotMemory:
    def __init__(self, ttl=5., association_radius=.65):
        self.ttl=ttl;self.radius=association_radius
        self.tracks={};self.next_id=1;self.last_stamp=-math.inf
        self.floor=np.diag([.04**2,.04**2,.02**2,.08**2,.06**2])
        self.context=None

    def set_context(self, frame, generation):
        context=(frame,generation)
        if self.context!=context:
            self.tracks.clear();self.last_stamp=-math.inf;self.context=context

    def update(self, detections, stamp):
        if not math.isfinite(stamp) or stamp<=self.last_stamp: return []
        self.last_stamp=stamp
        valid=[]
        for d in detections:
            z=np.asarray(d.mean,float);cov=np.asarray(d.covariance,float)
            if (abs(d.stamp-stamp)>1e-6 or not d.quality or z.shape!=(5,) or cov.shape!=(5,5)
                or not np.isfinite(z).all() or not np.isfinite(cov).all()
                or not np.allclose(cov,cov.T) or np.min(np.linalg.eigvalsh(cov))<=0
                or min(z[3:])<=0): continue
            # Partial observations cannot define centre/extent; keep these in the
            # existing paint-evidence bank, never fabricate a full Detection.
            if not d.complete: continue
            valid.append(d)
        tracks=list(self.tracks.values());cost=np.full((len(valid),len(tracks)),np.inf)
        for i,d in enumerate(valid):
            for j,t in enumerate(tracks):
                error=np.asarray(d.mean)-t.mean;error[2]=wrap(error[2])
                if np.linalg.norm(error[:2])>self.radius or abs(error[2])>.25 or np.max(abs(error[3:]))>.45: continue
                value=float(error@np.linalg.solve(d.covariance+t.covariance+self.floor,error))
                if value<15.09: cost[i,j]=value
        accepted=[];used=set()
        for i,d in enumerate(valid):
            ranked=np.argsort(cost[i]);j=int(ranked[0]) if len(ranked) else None
            matched=j is not None and math.isfinite(cost[i,j])
            if matched:
                # Both row and column ambiguity reject the entire observation;
                # do not mint a duplicate next to adjacent bays.
                row=np.sort(cost[i]);column=np.sort(cost[:,j])
                if (len(row)>1 and row[1]-row[0]<3.) or (len(column)>1 and column[1]-column[0]<3.) or j in used:
                    continue
                t=tracks[j];used.add(j)
                innovation=np.asarray(d.mean)-t.mean;innovation[2]=wrap(innovation[2])
                # Correlated successive frames: deliberately no 1/N certainty.
                gain=t.covariance@np.linalg.inv(t.covariance+d.covariance+4*self.floor)
                t.mean=t.mean+gain@innovation;t.mean[2]=wrap(t.mean[2])
                residual=np.outer(innovation,innovation)
                t.covariance=.85*t.covariance+.15*(d.covariance+residual)+.01*self.floor
                t.baseline=max(t.baseline,float(np.linalg.norm(np.asarray(d.viewpoint)[:2]-t.first_view[:2])))
                t.last_seen=stamp;t.last_full=stamp;t.accepted+=1;t.full=True
            else:
                # A failed innovation near a known slot is an outlier, not a new ID.
                if any(np.linalg.norm(np.asarray(d.mean)[:2]-t.mean[:2])<self.radius*1.5 for t in tracks):continue
                if any(np.linalg.norm(np.asarray(d.mean)[:2]-self.tracks[k].mean[:2])<self.radius for k in accepted):continue
                t=Track(self.next_id,np.asarray(d.mean,float).copy(),np.asarray(d.covariance,float)+self.floor,
                        stamp,stamp,np.asarray(d.viewpoint,float).copy(),full=True)
                self.tracks[t.id]=t;self.next_id+=1
            accepted.append(t.id)
        return accepted

    def estimate(self, identifier, now, vehicle_pose):
        t=self.tracks[identifier];age=max(0.,now-t.last_full)
        covariance=t.covariance+self.floor+np.diag([.02**2,.02**2,.01**2,0.,0.])*age
        sigma=np.sqrt(np.diag(covariance))
        usable=t.full and t.baseline>=.4 and sigma[:2].max()<.2 and sigma[2]<.1 and sigma[3:].max()<.25
        state=('REOBSERVE' if age>self.ttl or now<t.last_seen else 'USABLE' if usable
               else 'TRACKING' if t.baseline>=.1 else 'CANDIDATE')
        relative=(t.mean[:2]-np.asarray(vehicle_pose[:2]))@rotation(vehicle_pose[2])
        return dict(id=t.id,mean=t.mean.copy(),relative_xy=relative,
                    relative_yaw=wrap(t.mean[2]-vehicle_pose[2]),covariance=covariance,
                    age=age,state=state,valid=state=='USABLE',vacancy='UNKNOWN')

    def save(self, path):
        """Persist geometry only; loading requires reobservation and same map frame."""
        import json
        from pathlib import Path
        from dataclasses import asdict
        rows=[]
        for t in self.tracks.values():
            row=asdict(t)
            rows.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in row.items()})
        Path(path).write_text(json.dumps(dict(context=self.context,tracks=rows),indent=2))

    def load(self, path, frame, generation):
        import json
        from pathlib import Path
        data=json.loads(Path(path).read_text())
        self.set_context(frame,generation)
        if not data['context'] or data['context'][0]!=frame:raise ValueError('MAP_FRAME_MISMATCH')
        for row in data['tracks']:
            for key in ('mean','covariance','first_view'):row[key]=np.array(row[key],float)
            row['full']=False  # disk position remains queryable, never immediately driveable
            t=Track(**row);self.tracks[t.id]=t
        self.next_id=max(self.tracks,default=0)+1
