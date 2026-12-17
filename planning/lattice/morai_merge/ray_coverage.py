"""Observed MORAI 75-packet VLP16 rays, not interpolated ground coverage.

Only this simulator format is accepted. No-return rays are bounded by a range
actually attained by at least three positive returns in that same full frame,
never merely by an enlarged detector ROI. Missing/partial/all-zero scans fail.
"""
import math
import numpy as np
from morai_lidar_perception.morai_burst import BurstAssembler
from .coverage import _ray_blocked

VERTICAL=np.radians([-15,1,-13,3,-11,5,-9,7,-7,9,-5,11,-3,13,-1,15])


class MoraiRays:
    def __init__(self,packets,maximum_range_m=100.):
        if len(packets)!=75 or not 10<=maximum_range_m<=150:raise ValueError('Incomplete MORAI ray frame')
        assembler=BurstAssembler();frame=None
        for data,stamp_ns in packets:frame=assembler.feed(bytes(data),int(stamp_ns))
        if frame is None:raise ValueError('Invalid MORAI ray frame')
        self.stamp_s=frame.packets[-1][1]/1e9
        self.start_stamp_s=frame.packets[0][1]/1e9
        blocks=np.frombuffer(b''.join(p[0][:1200]for p in frame.packets),np.uint8).reshape(900,100)
        raw=blocks[:,4:].reshape(900,32,3)
        distance=(raw[:,:,0].astype(float)+256*raw[:,:,1].astype(float))*.002
        self.ranges=distance.reshape(1800,16)
        positive=distance[distance>0.]
        if len(positive)<100:raise ValueError('Insufficient positive returns to validate ray range')
        self.range_cap=min(maximum_range_m,float(np.partition(positive,-3)[-3]))
        if self.range_cap<10.:raise ValueError('Observed lidar range is too short')
        angle=(blocks[:,2].astype(float)+256*blocks[:,3].astype(float))*.01
        self.angles=np.radians(np.c_[angle,angle+.2].reshape(-1))
        cv=np.cos(VERTICAL);sv=np.sin(VERTICAL)
        self.directions=np.stack([np.cos(self.angles)[:,None]*cv,
            -np.sin(self.angles)[:,None]*cv,np.broadcast_to(sv,(1800,16))],axis=2)
        self.last_failure=None

    def clear(self,point_base,ground_z,origin,rotation):
        self.last_failure=None
        local=(np.asarray(point_base)-origin)@rotation
        angle=(-math.atan2(local[1],local[0]))%(2*math.pi)
        delta=np.abs((self.angles-angle+math.pi)%(2*math.pi)-math.pi)
        i=int(np.argmin(delta))
        if delta[i]>math.radians(.15):
            self.last_failure='NO_AZIMUTH_RAY';return False
        radius=float(np.linalg.norm(local[:2]));needed=radius/np.cos(VERTICAL)
        at=origin+(self.directions[i]*needed[:,None])@rotation.T
        eligible=((at[:,2]>=ground_z+.1)&(at[:,2]<=ground_z+1.3)
                  &(np.linalg.norm(at[:,:2]-np.asarray(point_base[:2]),axis=1)<.75))
        if not eligible.any():
            self.last_failure='NEAR_FIELD_OR_VERTICAL_BLIND_SPOT';return False
        ranges=np.where(self.ranges[i]>0.,self.ranges[i],self.range_cap)
        # This is visibility, not a collision-buffer distance. A ground return
        # half a metre beyond the queried cross-section does not occlude it.
        # 5 cm covers the 2 mm range bins and VLP16 laser-origin offsets.
        result=bool(np.all(np.minimum(ranges[eligible],self.range_cap)>=needed[eligible]+.05))
        if not result:self.last_failure='RAY_RETURN_OR_RANGE_LIMIT'
        return result


def ray_visibility(target,pose,scan_pose,frame,roi,polygons,origin,rotation,*,width=3.5,maximum=150.,step=2.):
    origin=np.asarray(origin,float);rotation=np.asarray(rotation,float)
    if origin.shape!=(3,)or rotation.shape!=(3,3)or not np.isfinite(origin).all()or not np.isfinite(rotation).all():
        raise ValueError('Invalid lidar mount transform')
    if not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-5):raise ValueError('Invalid lidar rotation')
    xmin,xmax,ymin,ymax=map(float,roi)
    if not xmin<0<xmax or not ymin<0<ymax:raise ValueError('Invalid detector ROI')
    scan_pose=np.asarray(scan_pose,float)
    if len(scan_pose)!=4:raise ValueError('Scan pose height is required')
    c,s=math.cos(scan_pose[2]),math.sin(scan_pose[2]);axes=np.array([[c,-s],[s,c]])
    sensor_world=scan_pose[:2]+origin[:2]@axes.T
    prepared=[(np.asarray(p,float),np.min(p,axis=0),np.max(p,axis=0))for p in polygons]
    at=target.project(pose[:2],unique=True);extent=[];limits=[]
    for direction in (1.,-1.):
        visible=0.;limit='TARGET_CENTRELINE_END'
        for distance in np.arange(step,maximum+.01,step):
            station=at.station+direction*distance
            if not 0<=station<=target.length:break
            point=target.at(station);heading=target.heading(station)
            normal=np.array([-math.sin(heading),math.cos(heading)])
            samples=point[:2]+np.array([-.35*width,0.,.35*width])[:,None]*normal
            xy=(samples-scan_pose[:2])@axes
            if np.any((xy[:,0]<xmin)|(xy[:,0]>xmax)|(xy[:,1]<ymin)|(xy[:,1]>ymax)):
                limit='DETECTOR_ROI_LIMIT';break
            valid=True;ground_z=float(point[2]-scan_pose[3])
            for world,local in zip(samples,xy):
                # Already occupied by our own body is not a missing-lidar
                # hole. Current-body occupancy is checked by the executor.
                own=(-1.45<=local[0]<=3.75 and abs(local[1])<=1.3)
                if not own and not frame.clear(np.r_[local,ground_z],ground_z,origin,rotation):
                    valid=False;limit=frame.last_failure;break
                if _ray_blocked(sensor_world,world,prepared):
                    valid=False;limit='OCCUPIED_SIGHT_RAY';break
            if not valid:break
            visible=float(distance)
        extent.append(visible)
        limits.append(limit)
    return dict(valid=True,occluded=False,front_m=extent[0],rear_m=extent[1],
                source='COMPLETE_MORAI_RAYS_AND_OCCUPIED_SIGHT_RAYS',range_cap_m=frame.range_cap,
                source_stamp_s=frame.stamp_s,frame_start_stamp_s=frame.start_stamp_s,roi=list(roi),
                front_limit=limits[0],rear_limit=limits[1])
