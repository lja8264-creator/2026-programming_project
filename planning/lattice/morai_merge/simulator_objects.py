"""MORAI 26.R1 nearest-20 Object Info, confined to merge planning.

Protocol: https://help-morai-sim.scrollhelp.site/ko/morai-sim-drive/26.R1/udp-1
The 2160-byte installation uses 20 * 106-byte records, not the older 68-byte
example. This is simulator truth enumeration, never lidar visibility evidence.
"""
from collections import deque
from dataclasses import dataclass
import math
import socket
import struct
import threading
import numpy as np
from morai_common.udp_timing import enable_kernel_timing,kernel_metadata,sensor_timestamp_ns


@dataclass(frozen=True)
class ObjectFrame:
    source_ns: int
    receipt_ns: int
    records: tuple
    packet: bytes | None = None


def parse_objects(packet,receipt_ns):
    if (len(packet)!=2160 or packet[:14]!=b'#MoraiObjInfo$' or packet[-2:]!=b'\r\n'
            or struct.unpack_from('<I',packet,14)[0]!=2128):
        raise ValueError('INVALID_MORAI_OBJECT_LAYOUT')
    source_ns=sensor_timestamp_ns(packet[30:38]);records=[];seen=set()
    for i in range(20):
        raw=packet[38+i*106:38+(i+1)*106]
        if not any(raw):continue
        identifier,kind=struct.unpack_from('<hh',raw)
        values=struct.unpack_from('<16f',raw,4)
        # Padding is the entire zeroed record, not an ID comparison. A placed
        # actor with ID 0 and valid nonzero geometry must remain an obstacle.
        if identifier in seen or kind not in (-1,0,1,2):
            raise ValueError('INVALID_MORAI_OBJECT_ID_OR_TYPE')
        if not all(math.isfinite(v)for v in values):raise ValueError('NONFINITE_MORAI_OBJECT')
        x,y,z,heading,sx,sy,sz,front,wb,rear,vx,vy,vz,ax,ay,az=values
        if (max(abs(x),abs(y),abs(z))>1e7 or abs(heading)>3600
                or not all(0<v<=200 for v in (sx,sy,sz))
                or max(abs(vx),abs(vy),abs(vz))>720
                or max(abs(ax),abs(ay),abs(az))>100):
            raise ValueError('INVALID_MORAI_OBJECT_GEOMETRY_OR_MOTION')
        link=raw[68:].split(b'\0',1)[0].decode('ascii',errors='strict')
        if any(ord(c)<32 for c in link):raise ValueError('INVALID_MORAI_OBJECT_LINK')
        seen.add(identifier)
        records.append(dict(id=identifier,kind=kind,position=(x,y,z),heading_deg=heading,
            size=(sx,sy,sz),overhang=(front,wb,rear),velocity=(vx/3.6,vy/3.6,vz/3.6),
            acceleration=(ax,ay,az),link=link))
    return ObjectFrame(source_ns,int(receipt_ns),tuple(records),bytes(packet))


class ObjectReceiver:
    """Read-only socket; duplicate source stamps cannot refresh a snapshot."""
    def __init__(self,bind_ip='127.0.0.1',port=7505,peer_ip='127.0.0.1',peer_port=7605):
        self.lock=threading.RLock()
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            enable_kernel_timing(self.sock);self.sock.bind((bind_ip,port));self.sock.setblocking(False)
        except Exception:self.sock.close();raise
        self.peer=(peer_ip,peer_port);self.frames=deque(maxlen=20)
        self.last_source_ns=None;self.advancing=0;self.error='WAIT_SIMULATOR_OBJECTS'
        self.received=0;self.invalid=0;self.duplicates=0;self.drops=0;self.clock_fault=False

    def reset_route(self):
        with self.lock:self._reset_route()

    def _reset_route(self):
        self.frames.clear();self.last_source_ns=None;self.advancing=0;self.clock_fault=False
        self.error='WAIT_POST_ROUTE_SIMULATOR_OBJECTS'

    def receive(self):
        with self.lock:self._receive()

    def snapshot(self):
        with self.lock:return tuple(self.frames),self.clock_fault,self.advancing,self.error

    def _receive(self):
        for _ in range(100):
            try:packet,ancillary,flags,peer=self.sock.recvmsg(4096,socket.CMSG_SPACE(16)+socket.CMSG_SPACE(4))
            except BlockingIOError:break
            if peer[0]!=self.peer[0]or (self.peer[1]and peer[1]!=self.peer[1]):continue
            try:
                if flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC):raise ValueError('TRUNCATED_SIMULATOR_OBJECT_PACKET')
                stamp,drops=kernel_metadata(ancillary)
                frame=parse_objects(packet,stamp)
                if drops is not None:self.drops=drops
                if self.last_source_ns is not None and frame.source_ns<self.last_source_ns:
                    self.clock_fault=True;raise ValueError('SIMULATOR_CLOCK_RESET_REQUIRES_NEW_ROUTE')
                if self.clock_fault:raise ValueError('SIMULATOR_CLOCK_RESET_REQUIRES_NEW_ROUTE')
                if frame.source_ns==self.last_source_ns:self.duplicates+=1;continue
                self.last_source_ns=frame.source_ns;self.received+=1;self.advancing+=1
                self.frames.append(frame);self.error=None
            except (ValueError,UnicodeError)as error:
                self.invalid+=1;self.frames.clear();self.advancing=0
                self.error=str(error)

    def close(self):self.sock.close()


def verified_motion(record,frame,previous,_indexed_history=None):
    """Verify the vector frame from a short position history.

    MORAI reports physical simulation velocity, while its Unix packet clock
    continues in wall time during render/physics lag. Use displacement to check
    direction and presence of motion, not to equate those two clock rates.
    The fitted wall-time rate is used only to align observation timestamps.
    """
    raw=np.asarray(record['velocity'][:2]);speed=float(np.linalg.norm(raw))
    zero=np.zeros(2)
    if speed<.1 and previous is None:
        return raw,True,.20,'ENU_STATIC_FIRST_FRAME',zero
    if previous is None:
        return raw,True,.45,'ENU_FIRST_FRAME',raw
    times=[0.];positions=[record['position'][:2]]
    if _indexed_history is not None:
        rkey=(record['id'],record['kind'])
        for minus_dt,lookup in _indexed_history:
            pos=lookup.get(rkey)
            if pos is not None:times.append(minus_dt);positions.append(pos)
    else:
        history=previous if isinstance(previous,(list,tuple))else [previous]
        for old_frame in history:
            dt=(frame.source_ns-old_frame.source_ns)/1e9
            if not .015<=dt<=.45:continue
            old=next((r for r in old_frame.records if r['id']==record['id']and r['kind']==record['kind']),None)
            if old is not None:times.append(-dt);positions.append(old['position'][:2])
    if len(times)<2:
        return raw,True,(.20 if speed<.1 else .45),'ENU_SINGLE_SAMPLE',(zero if speed<.1 else raw)
    times=np.asarray(times);centered=times-times.mean();positions=np.asarray(positions)
    observed=np.sum(centered[:,None]*positions,axis=0)/float(centered@centered)
    # Estimate instantaneous rather than interval-average course on a turn.
    if len(times)>=4 and np.ptp(times)>=.12:
        design=np.c_[np.ones(len(times)),times,times*times]
        fit=np.linalg.lstsq(design,positions,rcond=None)[0]
        residual=np.max(np.linalg.norm(design@fit-positions,axis=1))
        if residual<=.05 and np.linalg.cond(design)<2000:
            observed=fit[1]
    observed_speed=float(np.linalg.norm(observed))
    if speed<.1 and observed_speed<.85:
        return raw,True,.15+observed_speed,'ENU_VERIFIED',observed
    if observed_speed<.1 or speed<.1 or observed_speed>max(5.,3*speed+2.):
        return raw,True,max(.45,abs(speed-observed_speed)),'ENU_FALLBACK',observed
    angle=math.radians(record['heading_deg']);c,s=math.cos(angle),math.sin(angle)
    body=raw@np.array([[c,s],[-s,c]])
    def error(v):return math.acos(float(np.clip(v@observed/(speed*observed_speed),-1.,1.)))
    errors=[error(raw),error(body)];best=int(np.argmin(errors))
    separation=math.acos(float(np.clip(raw@body/(speed*speed),-1.,1.)))
    if min(errors)>math.radians(50.):
        return raw,True,max(.45,abs(speed-observed_speed)),'ENU_TURN_FALLBACK',observed
    sigma=.18+(float(np.linalg.norm(raw-body))if separation<=math.radians(5.)else 0.)
    return (raw if best==0 else body),True,sigma,('ENU_VERIFIED'if best==0 else 'BODY_ROTATED_VERIFIED'),observed


def simulator_scene(frame,now,transform,previous=None,*,accident_props=False):
    """Conservative oriented footprints and SI motion in the vehicle map frame.

    Vehicle positions use the rear-axle reference and coherent overhang data.
    Do not union a second, centre-referenced body at that same position.
    Unresolved non-vehicle boxes use a square. Accident avoidance uses the
    reported oriented size of verified stationary simulator props.
    """
    age=now-frame.receipt_ns/1e9
    if not -.05<=age<=.65:raise ValueError('SIMULATOR_OBJECTS_STALE')
    ox,oy,oz,yaw_offset=transform;angle=math.radians(yaw_offset)
    c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
    indexed_history=None
    if previous is not None:
        history=previous if isinstance(previous,(list,tuple))else [previous]
        indexed_history=[]
        for old_frame in history:
            dt=(frame.source_ns-old_frame.source_ns)/1e9
            if not .015<=dt<=.45:continue
            lookup={}
            for r in old_frame.records:
                rk=(r['id'],r['kind'])
                if rk not in lookup:lookup[rk]=r['position'][:2]
            indexed_history.append((-dt,lookup))
    decoded=[];gap=[]
    for record in frame.records:
        if record['kind']==-1:continue
        sx,sy,sz=record['size'];front,wb,rear=record['overhang']
        if record['kind']==1:
            total=front+wb+rear
            if min(front,wb,rear)<0 or wb<.5:
                raise ValueError('UNVERIFIED_SIMULATOR_VEHICLE_DIMENSIONS')
            if abs(total-sx)<=.5:length,width=sx,sy
            elif abs(total-sy)<=.5:length,width=sy,sx
            else:raise ValueError('UNVERIFIED_SIMULATOR_VEHICLE_DIMENSIONS')
            # Keep both reported total length and axle metadata covered, with
            # their common rear bumper anchored at -rear. The former union of
            # two coordinate conventions invented length behind parked cars.
            ahead=max(length-rear,front+wb);behind=rear;half_width=width/2
        else:ahead=behind=half_width=max(sx,sy)
        yaw=math.radians(record['heading_deg'])+angle
        c,s=math.cos(yaw),math.sin(yaw);axes=np.array([[c,-s],[s,c]])
        velocity,verified,base_sigma,velocity_frame,position_rate=verified_motion(record,frame,previous,indexed_history)
        velocity=velocity@rotation.T;position_rate=position_rate@rotation.T
        acceleration=float(np.linalg.norm(record['acceleration'][:2]))
        position=np.asarray(record['position']);xy=position[:2]@rotation.T+[ox,oy]+position_rate*age
        if (accident_props and record['kind'] == 2 and verified
                and np.linalg.norm(velocity) < .1 and np.linalg.norm(position_rate) < .1):
            # Placed props publish full local dimensions with a world heading.
            # Keep independent LiDAR footprints in the union.
            ahead = behind = sx / 2
            half_width = sy / 2
            # 26.R1.H3 obj_hyundai_ioniq reports full size but its pivot is
            # at the rear axle, just like the vehicle prefab. Its 53 enabled
            # collider bounds in pivot coordinates are [-.956, 3.694] forward
            # and [-1.058, 1.058] lateral (audited original asset). Preserve
            # the larger reported 4.86 x 2.12 body and all uncertainty; only
            # locate it correctly. Do not infer this offset from an actor ID
            # or apply it to other prop sizes/scales.
            if np.allclose((sx, sy, sz), (4.86, 2.12, 1.47), rtol=0., atol=1e-4):
                ahead, behind = sx / 2 + 1.34, sx / 2 - 1.34
            elif np.allclose((sx, sy, sz), (4.69, 2.2, 1.6), rtol=0., atol=1e-4):
                # Catalog 40100012 / obj_hyundai_santafe uses a rear-axle
                # pivot too. All 55 original enabled collider bounds fit
                # [-1.059778, 3.640217] longitudinal and +/-1.096547 lateral.
                # Round OUTWARD, including the model's extra centimetre over
                # its nominal 4.69 m length. No actor ID exception or margin
                # removal: every independent LiDAR observation is retained.
                ahead, behind = 3.65, 1.06
            # A fixed prop reporting zero velocity does not acquire the vehicle
            # velocity-frame ambiguity floor. Keep measured drift, acceleration
            # and the position uncertainty on its complete occupancy polygon.
            if not np.any(velocity) and np.linalg.norm(position_rate) < .001:
                base_sigma = float(np.linalg.norm(position_rate))
        polygon=np.array([[-behind,-half_width],[ahead,-half_width],[ahead,half_width],[-behind,half_width]])@axes.T+xy
        identifier=0x40000000+(record['id']&0xffff)
        uncertainty=.12+.5*acceleration*age*age
        sigma=base_sigma+acceleration*age
        center=np.r_[np.mean(polygon,axis=0),position[2]+oz]
        decoded.append(dict(id=identifier,source_id=record['id']&0xffff,center=center,
            size=np.array([ahead+behind,2*half_width,sz]),yaw=yaw,polygon=polygon,velocity=velocity,
            velocity_uncertainty=sigma,turn_rate=0.,extra_padding=uncertainty,
            partial=not verified,surface_only=False,last_observed=frame.receipt_ns/1e9,
            velocity_frame=velocity_frame))
        gap.append(dict(id=identifier,polygon=polygon,velocity=velocity,uncertainty_m=uncertainty,
            velocity_uncertainty_mps=sigma,height_m=float(center[2]),motion_verified=verified,
            coasting=False,partial=not verified,observation_velocity=position_rate,state_time_s=now))
    return decoded,gap


def enumeration_coverage(frame,target,pose,now,maximum=150.):
    """Nearest-20 source completeness, explicitly distinct from optical range.

    A full list may omit further objects with unknown footprint sizes. Do not
    invent a clear radius from the last returned centre in that case.
    """
    if not -.05<=now-frame.receipt_ns/1e9<=.65:raise ValueError('SIMULATOR_OBJECTS_STALE')
    farthest=max((math.hypot(r['position'][0]-pose[0],r['position'][1]-pose[1]) for r in frame.records),default=0.)
    guaranteed=max(0.,farthest-6.)
    complete=len(frame.records)<20 or guaranteed>=38.
    reach=maximum if len(frame.records)<20 else min(maximum,guaranteed)
    try:
        at=target.project(pose[:2],unique=True)
    except ValueError as error:
        if str(error)!='Ambiguous centreline projection':raise
        # Far from the target lane (e.g. a roundabout ~200 m before the ramp)
        # two lane branches can be equidistant. Disambiguate by heading; if
        # that is impossible, report no coverage instead of failing the whole
        # merge input (which stops ordinary driving). No coverage never clears a gap.
        try:
            at=target.project(pose[:2],heading=float(pose[2]),unique=True)
        except ValueError:
            return dict(valid=False,occluded=True,front_m=0.,rear_m=0.,
                source='SIMULATOR_NEAREST20_ENUMERATION',object_count=len(frame.records),
                saturated=not complete,reason='TARGET_PROJECTION_AMBIGUOUS',
                stamp_s=frame.receipt_ns/1e9,source_stamp_s=frame.source_ns/1e9,
                enumeration_horizon_m=reach)
    return dict(valid=complete,occluded=not complete,
        front_m=min(reach,target.length-at.station)if complete else 0.,
        rear_m=min(reach,at.station)if complete else 0.,
        source='SIMULATOR_NEAREST20_ENUMERATION',object_count=len(frame.records),
        saturated=not complete,reason='COMPLETE_SIMULATOR_ENUMERATION'if complete else 'SIMULATOR_NEAREST20_SATURATED',
        stamp_s=frame.receipt_ns/1e9,source_stamp_s=frame.source_ns/1e9,
        enumeration_horizon_m=reach)


def matched_truth(obj,simulator,tolerance=.95):
    matches=[];center_matches=[]
    for truth in simulator:
        if (not truth.get('motion_verified')or obj.get('height_m')is None
                or abs(float(obj['height_m'])-truth['height_m'])>2.2):continue
        polygon=truth['polygon'];points=np.asarray(obj.get('observed_points',[]),float)
        if not (points.ndim==2 and points.shape[1]==2 and len(points)>=2 and np.isfinite(points).all()):
            points=obj['polygon']
        # A serialized footprint is still a scan-time measurement when raw
        # support was unavailable. Align truth to that timestamp in BOTH cases;
        # comparing an older static scan with current truth invents a stopped
        # duplicate of a moving car.
        if 'observation_stamp_s'in obj and 'state_time_s'in truth:
            dt=float(obj['observation_stamp_s'])-truth['state_time_s']
            if not math.isfinite(dt)or abs(dt)>.65:continue
            polygon=polygon+np.asarray(truth.get('observation_velocity',[0.,0.]))*dt
        a=polygon[0];axes=np.stack([polygon[1]-a,polygon[3]-a])
        lengths=np.linalg.norm(axes,axis=1);axes=axes/lengths[:,None]
        projected=(points-a)@axes.T
        uncertainty=float(truth.get('uncertainty_m',0.))
        if not math.isfinite(uncertainty)or not 0<=uncertainty<=2.5:continue
        margin=tolerance+min(uncertainty,.85)
        if np.all(projected>=-margin)and np.all(projected<=lengths+margin):
            matches.append(truth)
        else:
            c_proj=(np.mean(points,axis=0)-a)@axes.T
            if np.all(c_proj>=-margin)and np.all(c_proj<=lengths+margin):
                center_matches.append(truth)
    if len(matches)==1:return matches[0]
    if not matches and len(center_matches)==1:return center_matches[0]
    return None


def fuse_gap_objects(lidar,simulator):
    """Replace only uniquely matched gap tracks; collision shapes are retained."""
    return [obj for obj in lidar if matched_truth(obj,simulator)is None]+simulator
