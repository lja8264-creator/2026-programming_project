"""Mapped toll plaza (road_type toll_gate links): speed ceiling and narrow-booth envelope margin."""
import json,math
import numpy as np

TOLL_SPEED_MPS=35./3.6       # minimum guaranteed plaza speed requested by the operator
TOLL_APPROACH_DECEL_MPS2=2.  # same as planning_deceleration_mps2
TOLL_HALF_WIDTH_M=1.00       # IONIQ body 1.82 m; ~2.0 m with mirrors (config default 1.05 + margin)
TOLL_MARGIN_M=.05            # booth entrance measured 2.23 m (lidar p1/p99)
TOLL_MARGIN_PREVIEW_M=25.    # braking sweep at 35 km/h reaches ~17 m into the plaza
TOLL_BOOTH_PADDING_M=.10     # operator-approved booth inflation (lidar gap 3.3 m vs 2.1 m envelope)
BOOTH_MIN_LANE_OFFSET_M=1.4  # lanes ~4.5 m apart; booth clusters 1.5-2.2 m off center (far partial corners 1.52+); in-lane cars < ~1.0 m


def default_links_path():
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory('morai_navigation')+'/maps/katri/link_set.json'


class TollZone:
    def __init__(self,path=None):
        rows=json.load(open(path or default_links_path()))
        tolls=[r for r in rows if r.get('road_type')=='toll_gate' and len(r.get('points') or [])>=2]
        self.lines=[np.asarray(r['points'],float)[:,:2] for r in tolls]
        self.boxes=[(xy.min(0),xy.max(0)) for xy in self.lines]
        ends={tuple(np.round(r['points'][-1][:2],1)) for r in tolls}
        self.entries=[]
        for r in tolls:
            a,b=r['points'][0][:2],r['points'][1][:2]
            if tuple(np.round(a,1)) in ends:continue
            self.entries.append((float(a[0]),float(a[1]),math.atan2(b[1]-a[1],b[0]-a[0])))

    def inside(self,x,y,lateral=2.5):
        p=np.array([x,y],float)
        for xy in self.lines:
            a=xy[:-1];v=np.diff(xy,axis=0);l2=np.maximum((v*v).sum(1),1e-12)
            t=((p-a)*v).sum(1)/l2
            ok=(t>=0)&(t<=1)
            if ok.any() and float(np.min(np.linalg.norm(a[ok]+t[ok,None]*v[ok]-p,axis=1)))<=lateral:return True
        return False

    def inside_many(self,points,lateral=2.5):
        """Vectorized inside() for an (N,2) array; same per-point result."""
        P=np.asarray(points,float).reshape(-1,2);out=np.zeros(len(P),bool)
        for xy,(lo,hi) in zip(self.lines,self.boxes):
            # A point farther than `lateral` from a line's bounding box cannot be within `lateral` of it.
            idx=np.flatnonzero(~out&np.all((P>=lo-lateral)&(P<=hi+lateral),axis=1))
            if not len(idx):continue
            a=xy[:-1];v=np.diff(xy,axis=0);l2=np.maximum((v*v).sum(1),1e-12)
            q=P[idx][:,None,:]
            t=((q-a)*v).sum(2)/l2
            d=np.linalg.norm(a+t[...,None]*v-q,axis=2)
            out[idx]=np.any((t>=0)&(t<=1)&(d<=lateral),axis=1)
        return out

    def lane_offset(self,x,y):
        """Distance to the nearest toll-lane centerline segment (inf if beside none)."""
        p=np.array([x,y],float);best=math.inf
        for xy in self.lines:
            a=xy[:-1];v=np.diff(xy,axis=0);l2=np.maximum((v*v).sum(1),1e-12)
            t=((p-a)*v).sum(1)/l2;ok=(t>=0)&(t<=1)
            if ok.any():best=min(best,float(np.min(np.linalg.norm(a[ok]+t[ok,None]*v[ok]-p,axis=1))))
        return best

    def booth(self,x,y):
        """Static booth/island between toll lanes: inside the plaza, >=1.4 m off every lane center."""
        return BOOTH_MIN_LANE_OFFSET_M<=self.lane_offset(x,y)<=2.5

    def distance_before_entry(self,x,y,yaw,lateral=4.):
        best=None
        for ex,ey,h in self.entries:
            if abs((yaw-h+math.pi)%(2*math.pi)-math.pi)>math.radians(30):continue
            dx,dy=ex-x,ey-y;ahead=dx*math.cos(h)+dy*math.sin(h);lat=-dx*math.sin(h)+dy*math.cos(h)
            if ahead>=0 and abs(lat)<=lateral and (best is None or ahead<best):best=ahead
        return best

    def margin_active(self,x,y,yaw):
        if self.inside(x,y):return True
        d=self.distance_before_entry(x,y,yaw)
        return d is not None and d<=TOLL_MARGIN_PREVIEW_M

    def speed_cap(self,x,y,yaw):
        if self.inside(x,y):return TOLL_SPEED_MPS
        d=self.distance_before_entry(x,y,yaw)
        if d is None or d>200.:return math.inf
        return math.sqrt(TOLL_SPEED_MPS**2+2*TOLL_APPROACH_DECEL_MPS2*d)


_shared=None
def shared_zone():
    """Process-wide lazily loaded plaza; None when the map cannot be read."""
    global _shared
    if _shared is None:
        try:_shared=TollZone()
        except Exception:_shared=False
    return _shared or None


def toll_cfg(cfg,pose):
    """Narrow-booth body/margin for a dataclass cfg (half_width, margin) when pose is in the plaza."""
    zone=shared_zone()
    if zone is None or pose is None:return cfg
    try:x,y,yaw=float(pose[0]),float(pose[1]),float(pose[2])
    except (TypeError,ValueError,IndexError):return cfg
    if not zone.margin_active(x,y,yaw):return cfg
    from dataclasses import replace
    return replace(cfg,half_width=min(cfg.half_width,TOLL_HALF_WIDTH_M),margin=min(cfg.margin,TOLL_MARGIN_M))
