"""Route-bound planning geometry updates; never a route or motion command."""
import hashlib,json,math,threading
import numpy as np
from .lattice_core import vehicle_samples
from .turn_connector import bounded_curvature


def route_key(route):return [route.header.stamp.sec,route.header.stamp.nanosec]


def route_xy(route):
    return np.array([[p.pose.position.x,p.pose.position.y]for p in route.poses],float)


def canonical(data):return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(data):return hashlib.sha256(canonical(data).encode()).hexdigest()


def route_digest(route):
    return digest(dict(route=route_key(route),frame=route.header.frame_id,map=route.map_id,
        xy=route_xy(route).tolist(),links=list(route.link_ids)))


def reference_packet(route,prefix,resume_station,generation,merge_key,links,commit_stamp):
    data=dict(version=1,route=route_key(route),route_digest=route_digest(route),
        frame=route.header.frame_id,map_id=route.map_id,prefix=np.asarray(prefix,float).tolist(),
        resume_station=float(resume_station),generation=int(generation),merge_key=str(merge_key),
        links=list(links),commit_stamp=float(commit_stamp),goal=route_xy(route)[-1].tolist())
    data['id']=digest(data)
    return canonical(data)


def decode_reference(raw,route,road,cfg,now,*,minimum_stamp=0.):
    try:
        data=json.loads(raw)
        if not isinstance(data,dict)or data.get('version')!=1:raise ValueError('REFERENCE_VERSION')
        body={k:v for k,v in data.items()if k!='id'}
        if data.get('id')!=digest(body):raise ValueError('REFERENCE_DIGEST')
        if (data['route']!=route_key(route)or data['frame']!=route.header.frame_id
                or data['map_id']!=route.map_id or data['route_digest']!=route_digest(route)):
            raise ValueError('REFERENCE_ROUTE_MISMATCH')
        if type(data['generation'])is not int or data['generation']<1:raise ValueError('REFERENCE_GENERATION')
        stamp=data['commit_stamp']
        if (isinstance(stamp,bool)or not isinstance(stamp,(float,int))or not math.isfinite(stamp)
                or not max(minimum_stamp,sum(a*b for a,b in zip(route_key(route),[1.,1e-9])))<=stamp<=now+.05):
            raise ValueError('REFERENCE_COMMIT_STAMP')
        if not isinstance(data['links'],list)or not data['links']or not set(data['links'])<=road.allowed_links:
            raise ValueError('REFERENCE_UNPERMITTED_LINK')
        original=route_xy(route);goal=np.asarray(data['goal'],float)
        if goal.shape!=(2,)or not np.array_equal(goal,original[-1]):raise ValueError('REFERENCE_DESTINATION_CHANGED')
        prefix=np.asarray(data['prefix'],float)
        if prefix.ndim!=2 or prefix.shape[1]!=2 or not 3<=len(prefix)<=4000 or not np.isfinite(prefix).all():
            raise ValueError('REFERENCE_PREFIX_GEOMETRY')
        lengths=np.linalg.norm(np.diff(original,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)]
        station=data['resume_station']
        if isinstance(station,bool)or not isinstance(station,(float,int))or not math.isfinite(station)or not 0<=station<=arc[-1]+1e-6:
            raise ValueError('REFERENCE_RESUME_STATION')
        end=np.array([np.interp(station,arc,original[:,i])for i in (0,1)])
        if np.linalg.norm(prefix[-1]-end)>1e-5:raise ValueError('REFERENCE_DISCONNECTED_JOIN')
        yaw=np.unwrap(np.arctan2(np.gradient(prefix[:,1]),np.gradient(prefix[:,0])))
        if not bounded_curvature(prefix,yaw,min(cfg.max_curvature,cfg.route_curvature_limit)):
            raise ValueError('REFERENCE_STEERING_LIMIT')
        if not road.contains(vehicle_samples(prefix,yaw,cfg,0.),yaw):raise ValueError('REFERENCE_OUTSIDE_ROAD')
        tail=original[int(np.searchsorted(arc,station,side='right')):]
        if len(tail)and np.linalg.norm(tail[0]-prefix[-1])<1e-5:tail=tail[1:]
        xy=np.r_[prefix,tail]
        ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        if len(xy)>50000 or np.any(ds<1e-5)or ds.max()>3.:raise ValueError('REFERENCE_DISCONNECTED_GEOMETRY')
        if not np.array_equal(xy[-1],original[-1]):raise ValueError('REFERENCE_DESTINATION_CHANGED')
        return dict(data,xy=xy,prefix_yaw=yaw)
    except (KeyError,TypeError,OverflowError,json.JSONDecodeError)as error:
        raise ValueError('INVALID_COMMITTED_REFERENCE')from error


class ReferenceInbox:
    def __init__(self):self.lock=threading.Lock();self.pending=None
    def put(self,msg):
        with self.lock:self.pending=msg.data
    def peek(self):
        with self.lock:return self.pending
    def discard(self,raw):
        with self.lock:
            if self.pending==raw:self.pending=None
