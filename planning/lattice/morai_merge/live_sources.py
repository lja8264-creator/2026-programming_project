"""Route-bound original sensor relay, independent of slow geometry searches."""
import base64,json,math
from .simulator_objects import parse_objects,simulator_scene
from .execution_fusion import execution_occupancy
from .execution_context import mark_scope
from .node import MergeAdvisorNode
from morai_common.occupancy import decode_occupancy,stamp_seconds
from types import SimpleNamespace


def encode_sources(frames,route_key,map_id,frame,transform,bound_since_ns):
    frames=[f for f in frames if f.packet is not None and f.receipt_ns>bound_since_ns]
    if len(frames)>12:
        latest=frames[-1]
        history=[f for f in frames[:-1] if .015<=(latest.source_ns-f.source_ns)/1e9<=.3]
        # Bursts can fill the last twelve slots within one physics update.
        # Carry the same usable baselines as the coordinator when possible.
        frames=history[-11:]+[latest] if history else frames[-12:]
    return json.dumps(dict(schema=1,route=list(route_key),map_id=map_id,frame=frame,
        transform=list(transform),bound_since_ns=bound_since_ns,
        frames=[dict(receipt_ns=f.receipt_ns,packet=base64.b64encode(f.packet).decode('ascii'))for f in frames]),
        separators=(',',':'))


def decode_sources(text):
    try:
        if not isinstance(text,str)or len(text)>100_000:raise ValueError()
        d=json.loads(text)
        if type(d['schema'])is not int or d['schema']!=1 or not isinstance(d['route'],list)or len(d['route'])!=2:raise ValueError()
        if not all(type(v)is int for v in d['route'])or not 0<=d['route'][1]<10**9:raise ValueError()
        if type(d['map_id'])is not int or d['map_id']<0 or not isinstance(d['frame'],str):raise ValueError()
        if type(d['bound_since_ns'])is not int or d['bound_since_ns']<=0:raise ValueError()
        if not isinstance(d['transform'],list)or len(d['transform'])!=4 or not all(type(v)in(float,int)and math.isfinite(v)and abs(v)<1e7 for v in d['transform']):raise ValueError()
        if not 2<=len(d['frames'])<=12:raise ValueError()
        frames=[]
        for item in d['frames']:
            receipt=item['receipt_ns']
            if type(receipt)is not int or receipt<=d['bound_since_ns']:raise ValueError()
            f=parse_objects(base64.b64decode(item['packet'],validate=True),receipt)
            if frames and(f.source_ns<=frames[-1].source_ns or f.receipt_ns<frames[-1].receipt_ns):raise ValueError()
            frames.append(f)
        return dict(d,frames=tuple(frames))
    except Exception as error:raise ValueError('INVALID_LIVE_MERGE_SOURCE')from error


def source_matches(source,now,route,frame):
    return bool(source is not None and source['route']==[route.header.stamp.sec,route.header.stamp.nanosec]
        and source['map_id']==route.map_id and source['frame']==frame
        and source['bound_since_ns']>=route.header.stamp.sec*10**9+route.header.stamp.nanosec
        and -.05<=now-source['frames'][-1].receipt_ns/1e9<=.65)


def fuse_sources(canonical,source,now,route,frame,scope,*,lidar_max_age=.65):
    if not source_matches(source,now,route,frame):raise ValueError('LIVE_MERGE_TRUTH_STALE_OR_ROUTE_MISMATCH')
    decoded,_=decode_occupancy(canonical,now,frame,route.map_id,lidar_max_age)
    latest=source['frames'][-1]
    previous=[f for f in source['frames'][:-1]if .015<=(latest.source_ns-f.source_ns)/1e9<=.3]
    if not previous:raise ValueError('LIVE_MERGE_MOTION_HISTORY_MISSING')
    truth,tracks=simulator_scene(latest,now,source['transform'],previous,accident_props='accident_id' in scope)
    if 'accident_id' in scope:
        acc = next((o for o in truth if o['id'] == scope.get('accident_id')), None)
        ref_xy = acc['center'][:2] if acc is not None else None
        raw_veh = {0x40000000+(r['id'] & 0xffff) for r in latest.records if r['kind']==1}
        vehicle_ids = {o['id'] for o in truth if o['id'] in raw_veh
                       and (ref_xy is None or float((o['center'][0]-ref_xy[0])**2+(o['center'][1]-ref_xy[1])**2)**.5 <= 48.)}
        max_dist = max((float((o['center'][0]-ref_xy[0])**2+(o['center'][1]-ref_xy[1])**2)**.5 for o in truth), default=50.) if ref_xy is not None else 50.
        if (len(latest.records)>=20 and max_dist<45.) or any(t['id'] in vehicle_ids and not t['motion_verified'] for t in tracks):
            raise ValueError('TRAFFIC_OBSERVATION_INCOMPLETE')
    lidar=MergeAdvisorNode._gap_objects(SimpleNamespace(objects=canonical),decoded,now)
    msg,_=execution_occupancy(canonical,truth,tracks,now,motion_tracks=lidar,lidar_max_age=lidar_max_age,
        accident_id=scope.get('accident_id'),decode_result=False)
    mark_scope(msg,source['route'],scope['following'],scope['gap_m'],rear_yield=scope.get('rear_yield',False),
        rear_wait=scope.get('rear_wait',False),accident_id=scope.get('accident_id'),transition_end=scope.get('transition_end'))
    return msg


def approach_occupancy(canonical, now, route, frame, source):
    """Use current full MORAI enumeration to bridge one delayed LiDAR scan on a straight approach."""
    age = now-stamp_seconds(canonical.header.stamp)
    if age <= .5:
        decoded, _ = decode_occupancy(canonical, now, frame, route.map_id, .5)
        return canonical, decoded
    if age > 1. or not source_matches(source, now, route, frame):
        raise ValueError('APPROACH_NO_FRESH_OBSTACLE_SOURCE')
    latest = source['frames'][-1]
    previous = [f for f in source['frames'][:-1] if f.receipt_ns > source['bound_since_ns']
                and .015 <= (latest.source_ns-f.source_ns)/1e9 <= .3]
    if not previous or len(latest.records) >= 20:
        raise ValueError('APPROACH_TRAFFIC_ENUMERATION_INCOMPLETE')
    truth, tracks = simulator_scene(latest, now, source['transform'], previous, accident_props=True)
    if any(not t['motion_verified'] for t in tracks):
        raise ValueError('APPROACH_TRAFFIC_MOTION_UNKNOWN')
    decoded, _ = decode_occupancy(canonical, now, frame, route.map_id, None)
    # Original LiDAR footprints and timestamps remain in the union.
    lidar = MergeAdvisorNode._gap_objects(SimpleNamespace(objects=canonical), decoded, now)
    scene, objects = execution_occupancy(canonical, truth, tracks, now, motion_tracks=lidar, lidar_max_age=None)
    scene.status += f' approach_backup_ns={latest.receipt_ns}'
    return scene, objects


def approach_decode_age(scene, now):
    backup = [word.split('=', 1)[1] for word in scene.status.split() if word.startswith('approach_backup_ns=')]
    if not backup:
        return .5
    if (len(backup) != 1 or not backup[0].isdigit() or not 0 <= now-int(backup[0])/1e9 <= .3
            or not 0 <= now-stamp_seconds(scene.header.stamp) <= 1.):
        raise ValueError('APPROACH_NO_FRESH_OBSTACLE_SOURCE')
    return None
