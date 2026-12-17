"""Fresh scan-time world occupancy for inspection when display tracking is late."""
import math
from copy import deepcopy
import numpy as np
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer
from scipy.spatial.transform import Rotation
from .lattice_core import observed_footprint
from .scan_motion import ScanMotion
from morai_common.occupancy import stamp_seconds


def toll_zone():
    try:
        from morai_common.toll_zone import shared_zone
        return shared_zone()
    except Exception:
        return None


from morai_common.toll_zone import TOLL_BOOTH_PADDING_M


class ScanObstacleBuffer:
    def __init__(self,frame='mgeo_local',base='base_link',cache_geometry=False):
        self.cache_geometry=bool(cache_geometry)
        self.motion = ScanMotion()
        self.frame=frame;self.base=base;self.buffer=Buffer(cache_time=Duration(seconds=3.));self.last=None;self.gaps=[];self.decoded_key=None;self.decoded_objects=None;self.cache_hits=0;self.cache_misses=0

    def clear(self):
        self.motion.clear()
        self.buffer.clear();self.last=None;self.gaps=[];self.decoded_key=None;self.decoded_objects=None

    def add_pose(self,msg):
        if msg.header.frame_id!=self.frame or msg.child_frame_id!=self.base:return
        t=stamp_seconds(msg.header.stamp);p=msg.pose.pose.position;q=msg.pose.pose.orientation
        if not np.isfinite([p.x,p.y,p.z,q.x,q.y,q.z,q.w]).all():return
        norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
        if norm<1e-6:return
        if self.last is not None:
            if t<self.last:self.clear()
            elif t-self.last>.3:self.gaps.append((self.last,t))
        self.last=t;self.gaps=[gap for gap in self.gaps if t-gap[1]<3.]
        tf=TransformStamped();tf.header=msg.header;tf.child_frame_id=self.base
        tf.transform.translation.x=p.x;tf.transform.translation.y=p.y;tf.transform.translation.z=p.z
        tf.transform.rotation.x=q.x/norm;tf.transform.rotation.y=q.y/norm;tf.transform.rotation.z=q.z/norm;tf.transform.rotation.w=q.w/norm
        self.buffer.set_transform(tf,'inspection_odometry')

    def decode(self,msg,now,max_age=.5):
        t=stamp_seconds(msg.header.stamp)
        if not msg.valid:raise ValueError('Raw obstacle input invalid: '+msg.status)
        if msg.header.frame_id!=self.base:raise ValueError('Raw obstacle frame mismatch')
        if t<=0 or now<t or (max_age is not None and now-t>max_age):raise ValueError('Raw obstacle input stale')
        if len(msg.objects)>100:raise ValueError('Raw obstacle overload')
        if any(a<t<b for a,b in self.gaps):raise ValueError('Pose telemetry gap at scan time')
        tf=self.buffer.lookup_transform(self.frame,self.base,Time.from_msg(msg.header.stamp));q=tf.transform.rotation;p=tf.transform.translation
        if self.cache_geometry:
            # Cache exactly one immutable message + scan-time transform. Freshness,
            # frame, validity, overload, gaps and TF coverage are checked above on
            # EVERY call. Include every input field used by decoding so in-place
            # mutations cannot reuse a certificate. CDR padding is not a stable key.
            # Return independent arrays to each caller.
            signature=tuple((int(o.id),o.center.x,o.center.y,o.center.z,o.size.x,o.size.y,o.size.z,
                o.orientation.x,o.orientation.y,o.orientation.z,o.orientation.w,
                tuple((v.x,v.y,v.z) for v in o.support_points)) for o in msg.objects)
            key=(msg.header.frame_id,msg.header.stamp.sec,msg.header.stamp.nanosec,signature,
                p.x,p.y,p.z,q.x,q.y,q.z,q.w)
            if key==self.decoded_key:
                self.cache_hits+=1;return deepcopy(self.decoded_objects)
            self.cache_misses+=1
        rotation=Rotation.from_quat([q.x,q.y,q.z,q.w]);objects=[]
        for item in msg.objects:
            c=item.center;s=item.size;q=item.orientation
            if not np.isfinite([c.x,c.y,c.z,s.x,s.y,s.z,q.x,q.y,q.z,q.w]).all() or min(s.x,s.y,s.z)<0:raise ValueError('Invalid raw obstacle geometry')
            if q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<1e-8:raise ValueError('Invalid raw obstacle orientation')
            orientation=Rotation.from_quat([q.x,q.y,q.z,q.w])
            if len(item.support_points)>=2:points=np.array([[v.x,v.y,v.z] for v in item.support_points])
            else:
                points=np.array([[x,y,z] for x in (-s.x/2,s.x/2) for y in (-s.y/2,s.y/2) for z in (-s.z/2,s.z/2)])
                points=orientation.apply(points)+[c.x,c.y,c.z]
            if not np.isfinite(points).all():raise ValueError('Nonfinite raw obstacle support')
            world=rotation.apply(points)+[p.x,p.y,p.z]
            ob=observed_footprint(world,rotation.apply(orientation.apply([1.,0.,0.])))
            padding=.35 if min(s.x,s.y)<.35 or s.z<.5 else .15
            zone=toll_zone()
            if zone is not None:
                cx,cy=np.asarray(world)[:,:2].mean(axis=0)
                if zone.booth(float(cx),float(cy)):
                    # occupied_polygon later adds max(0,.15-min(size)/2) for thin
                    # footprints; keep the total booth inflation at the approved value.
                    thin=max(0.,.15-float(np.min(np.asarray(ob['size'],float)[:2]))/2)
                    padding=max(0.,TOLL_BOOTH_PADDING_M-thin)
            ob.update(id=int(item.id),source_id=int(item.id),velocity=np.zeros(2),velocity_uncertainty=0.,
                      extra_padding=padding,partial=s.z<.5)
            objects.append(ob)
        if self.cache_geometry:
            self.decoded_key=key;self.decoded_objects=deepcopy(objects)
        return objects
