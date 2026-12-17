"""Untrusted GLOBAL world geometry as a fresh constrained-search seed.

No observation stamps, ROS headers, validation state or control authorization
are stored. Every restored curve must pass the current route's complete checks.
"""
import json,math,os,re,tempfile
from pathlib import Path
import numpy as np
from .lattice_core import projection,wrap
from .turn_connector import bounded_curvature,connector_prefix
from .lattice_inspection import resample_curve

MAX_BYTES=1_000_000
MAX_POSES=1000


def _geometry(seed):
    xy=np.asarray(seed['xy'],float);yaw=np.asarray(seed['yaw'],float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not 3<=len(xy)<=MAX_POSES or yaw.shape!=(len(xy),):
        raise ValueError('Invalid geometry shape/count')
    if not np.isfinite(xy).all() or not np.isfinite(yaw).all():raise ValueError('Nonfinite geometry')
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(ds<1e-5) or np.any(ds>1.+1e-9):raise ValueError('Disconnected geometry')
    return dict(xy=xy.copy(),yaw=np.unwrap(yaw).copy())


def _context(context):
    if not isinstance(context,dict) or set(context)!={'frame_id','map_id','map_sha256','goal_xy','goal_tangent','route_links'}:
        raise ValueError('Invalid context fields')
    frame=context['frame_id'];map_id=context['map_id'];digest=context['map_sha256'];links=context['route_links']
    if not isinstance(frame,str) or not frame or len(frame)>128:raise ValueError('Invalid frame')
    if not isinstance(map_id,int) or isinstance(map_id,bool) or map_id<0:raise ValueError('Invalid map id')
    if not isinstance(digest,str) or re.fullmatch('[0-9a-f]{64}',digest) is None:raise ValueError('Invalid map digest')
    if not isinstance(links,(list,tuple)) or not 1<=len(links)<=10000 or any(not isinstance(s,str) or not s or len(s)>256 for s in links):
        raise ValueError('Ordered route link context required')
    goal=np.asarray(context['goal_xy'],float);tangent=np.asarray(context['goal_tangent'],float)
    if goal.shape!=(2,) or tangent.shape!=(2,) or not np.isfinite(goal).all() or not np.isfinite(tangent).all():
        raise ValueError('Invalid goal context')
    if abs(float(np.linalg.norm(tangent))-1.)>1e-8:raise ValueError('Invalid goal tangent')
    return dict(frame_id=frame,map_id=map_id,map_sha256=digest,goal_xy=goal.tolist(),goal_tangent=tangent.tolist(),route_links=list(links))


def make_context(frame_id,map_id,map_sha256,reference,route_links=None):
    reference=np.asarray(reference,float)
    if reference.ndim!=2 or reference.shape[1]!=2 or len(reference)<3 or not np.isfinite(reference).all():
        raise ValueError('Invalid global reference')
    delta=np.diff(reference,axis=0);length=np.linalg.norm(delta,axis=1)
    if np.any(length<1e-5):raise ValueError('Duplicate global reference points')
    return _context(dict(frame_id=frame_id,map_id=map_id,map_sha256=map_sha256,goal_xy=reference[-1].tolist(),
        goal_tangent=(delta[-1]/length[-1]).tolist(),route_links=route_links))


def contexts_match(stored,expected):
    """A passed prefix may disappear; a different future route may not."""
    try:stored=_context(stored);expected=_context(expected)
    except (ValueError,TypeError,KeyError):return False
    old=stored.pop('route_links');new=expected.pop('route_links')
    # Replanning can resample the final segment at a different submillimetre
    # phase. Its derived unit tangent then differs by a few floating-point
    # ulps even with an identical map, goal and ordered remaining route.
    old_tangent=stored.pop('goal_tangent');new_tangent=expected.pop('goal_tangent')
    return (stored==expected and np.allclose(old_tangent,new_tangent,rtol=0.,atol=1e-8)
            and len(new)<=len(old) and old[-len(new):]==new)


def load_seed(path,expected_context):
    try:
        _context(expected_context);path=Path(path)
        if path.stat().st_size>MAX_BYTES:return None,'SEED_TOO_LARGE'
        with path.open('rb') as stream:raw=stream.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:return None,'SEED_TOO_LARGE'
        data=json.loads(raw)
        if (not isinstance(data,dict) or set(data)!={'version','context','poses'}
                or type(data['version']) is not int or data['version']!=1):
            return None,'SEED_SCHEMA_INVALID'
        if not contexts_match(data['context'],expected_context):return None,'SEED_CONTEXT_MISMATCH'
        poses=np.asarray(data['poses'],float)
        if poses.ndim!=2 or poses.shape[1]!=3:return None,'SEED_GEOMETRY_INVALID'
        seed=_geometry(dict(xy=poses[:,:2],yaw=poses[:,2]));seed['context']=_context(data['context'])
        return seed,'SEED_LOADED'
    except FileNotFoundError:return None,'SEED_MISSING'
    except (OSError,ValueError,TypeError,KeyError,OverflowError):return None,'SEED_INVALID'


def save_seed(path,seed,context):
    """Atomically store geometry only; the caller decides when/what to save."""
    geometry=_geometry(seed);context=_context(context)
    data=dict(version=1,context=context,poses=np.c_[geometry['xy'],geometry['yaw']].tolist())
    raw=json.dumps(data,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(raw)>MAX_BYTES:raise ValueError('Seed exceeds byte limit')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='wb',prefix='.'+path.name+'.',dir=path.parent,delete=False) as stream:
            temporary=stream.name;stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path);temporary=None
    finally:
        if temporary is not None:
            try:os.unlink(temporary)
            except FileNotFoundError:pass


def build_global_connector(seed,reference,pose,road,cfg,objects,validate,station,horizon,expected_context,max_deviation_m=1.3):
    """Return newly checked compatible geometry, never stored authorization."""
    try:
        if not contexts_match(seed['context'],expected_context):return None,'SEED_CONTEXT_MISMATCH'
        current=make_context(expected_context['frame_id'],expected_context['map_id'],expected_context['map_sha256'],reference,expected_context['route_links'])
        if current!=_context(expected_context):return None,'SEED_REFERENCE_CONTEXT_MISMATCH'
        geometry=_geometry(seed);xy=geometry['xy'];yaw=geometry['yaw'];pose=np.asarray(pose,float)
        if pose.shape!=(4,) or not np.isfinite(pose).all() or road is None:return None,'SEED_INPUT_INVALID'
        if not math.isfinite(station) or not math.isfinite(horizon) or horizon<=0:return None,'SEED_INPUT_INVALID'
        if not math.isfinite(max_deviation_m) or max_deviation_m<=0:return None,'SEED_INPUT_INVALID'
        # A forged smooth yaw must not conceal a kink in the world XY. The
        # small tangent difference bound allows the original centered heading
        # at a cropped endpoint, while both geometries keep the physical limit.
        ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        dense,derived,dense_arc=resample_curve(xy,cfg.step)
        if not bounded_curvature(xy,yaw,cfg.route_curvature_limit) or not bounded_curvature(dense,derived,cfg.route_curvature_limit):
            return None,'SEED_STEERING_LIMIT'
        supplied=np.interp(dense_arc,np.r_[0.,ds.cumsum()],yaw)
        chord=np.arctan2(np.diff(dense[:,1]),np.diff(dense[:,0]));dense_ds=np.diff(dense_arc)
        tolerance=cfg.route_curvature_limit*dense_ds+1e-6
        if (np.any(np.abs(wrap(chord-supplied[:-1]))>tolerance)
                or np.any(np.abs(wrap(chord-supplied[1:]))>tolerance)):return None,'SEED_XY_YAW_MISMATCH'
        nearest=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        if np.linalg.norm(xy[nearest]-pose[:2])>.5 or abs(float(wrap(yaw[nearest]-pose[2])))>.25:
            return None,'SEED_ENTRY_MISMATCH'
        begin=max(0,nearest-1);xy=xy[begin:].copy();yaw=yaw[begin:].copy()
        if len(xy)<3:return None,'SEED_EXHAUSTED'
        path=dict(xy=xy,yaw=yaw,global_follow=True)
        ok,reason=validate(path,pose,objects)
        if not ok:return None,'SEED_RECHECK: '+reason
        # Keep projection on the current branch. Sequential advancement is
        # bounded by the measured world interval; nearby self-crossings may
        # not jump to a later leg of the same destination route.
        stations=[];deviations=[];previous=float(station);previous_xy=pose[:2]
        _,initial_lateral,_,arc=projection(reference,pose,station,forward_window=12.)
        deviation=max(float(max_deviation_m),abs(initial_lateral)+.5)
        for i,(point,angle) in enumerate(zip(xy,yaw)):
            interval=float(np.linalg.norm(point-previous_xy))
            forward=max(2.*cfg.step,2.*interval)
            mapped,lateral,heading,_=projection(reference,np.r_[point,angle,0.],previous,forward_window=forward)
            allowance=max(2.*cfg.step,interval) if i==0 else 1e-6
            if mapped<previous-allowance or mapped>previous+forward+1e-6 or abs(lateral)>deviation:
                return None,'SEED_ROUTE_BRANCH_MISMATCH'
            stations.append(mapped);deviations.append(abs(lateral));previous=mapped;previous_xy=point
        stations=np.asarray(stations)
        if np.any(np.diff(stations)<-1e-6) or stations[-1]<=station+cfg.step:return None,'SEED_ROUTE_BRANCH_MISMATCH'
        endpoint=np.array([np.interp(stations[-1],arc,np.asarray(reference)[:,j]) for j in (0,1)])
        _,_,heading,_=projection(reference,np.r_[xy[-1],yaw[-1],0.],stations[-1],forward_window=2.*cfg.step)
        if np.linalg.norm(xy[-1]-endpoint)>.35 or abs(float(wrap(yaw[-1]-heading)))>math.radians(8.):
            return None,'SEED_ROUTE_JOIN_MISMATCH'
        if stations[-1]>=arc[-1]-1e-6 and np.linalg.norm(xy[-1]-np.asarray(reference)[-1])>1e-6:
            return None,'SEED_GOAL_ENDPOINT_MISMATCH'
        connector=dict(xy=xy,yaw=yaw,stations=stations,release_station=float(stations[-1]),
            max_deviation_m=float(max(deviations)),kind='validated_global_geometry_seed',geometry_seed=True)
        # Prove a real C1 join before accepting a finite prefix. Then extend
        # transactionally; an unsafe future extension cannot overwrite it.
        join_horizon=min(float(arc[-1]-station),max(horizon,float(stations[-1]-station+2.*cfg.step)))
        trial={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in connector.items()}
        joined=connector_prefix(trial,reference,arc,pose,station,join_horizon,cfg)
        if joined is not None and validate(dict(xy=trial['xy'],yaw=trial['yaw'],global_follow=True),pose,objects)[0]:
            connector=trial
        else:
            join_horizon=min(float(arc[-1]-station),float(stations[-1]-station+2.*cfg.step))
            joined=connector_prefix(connector,reference,arc,pose,station,join_horizon,cfg)
            if joined is None:return None,'SEED_ROUTE_JOIN_UNEXECUTABLE'
            ok,reason=validate(dict(xy=connector['xy'],yaw=connector['yaw'],global_follow=True),pose,objects)
            if not ok:return None,'SEED_JOIN_RECHECK: '+reason
            connector['window_limited']=True
        return connector,'SEED_FRESHLY_VALIDATED'
    except (ValueError,TypeError,KeyError,IndexError,OverflowError):return None,'SEED_INVALID'
