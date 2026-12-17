"""Frenet quintic candidates with shared occupied-polygon and motion checks."""
from dataclasses import dataclass,replace
import math
import numpy as np
from morai_common.collision import collides,trajectory_collides
from morai_common.safety import VehicleEnvelope
from .lattice_geometry import frenet_curve,candidate_transition


@dataclass
class LatticeConfig(VehicleEnvelope):
    fixed_cruise_speed: bool=False
    horizon: float = 25.
    transition: float = 16.
    step: float = .25
    road_margin_recovery: float = 5.
    max_curvature: float = .13
    cruise_mps: float = 30./3.6
    lateral_refinement: bool = True
    initial_curvature: float = 0.
    target_limit: object = None
    offsets: tuple = (-5.25,-3.5,-1.75,0.,1.75,3.5,5.25)



def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi


def observed_footprint(points, longitudinal_axis):
    """Enclose measured world support while preserving the measured box axis.

    A world-axis AABB fills empty corners around diagonal walls/curbs and can
    falsely cover the ego vehicle. Projection retains every observed point.
    """
    points=np.asarray(points,float);axis=np.asarray(longitudinal_axis,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('Invalid obstacle support')
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis[:2])<1e-6:
        raise ValueError('Invalid projected obstacle axis')
    yaw=math.atan2(axis[1],axis[0]);c,s=math.cos(yaw),math.sin(yaw)
    axes=np.array([[c,-s],[s,c]])
    origin=points[:,:2].mean(axis=0);uv=(points[:,:2]-origin)@axes
    lo,hi=uv.min(axis=0),uv.max(axis=0)
    zlo,zhi=points[:,2].min(),points[:,2].max()
    result={'center':np.r_[((lo+hi)/2)@axes.T+origin,(zlo+zhi)/2],
            'size':np.r_[hi-lo,zhi-zlo],'yaw':yaw,'support':points}
    from scipy.spatial import ConvexHull,QhullError
    try:
        from .fast_hull import hull_indices
        indices=hull_indices(points[:,:2])
        polygon=points[indices,:2]-origin
        following=np.concatenate((polygon[1:],polygon[:1]),axis=0)
        area=abs(np.sum(polygon[:,0]*following[:,1]-polygon[:,1]*following[:,0]))/2
        if area>1e-6:result['polygon']=points[indices,:2]
    except QhullError:pass
    return result


def vehicle_samples(xy,yaw,cfg,extra=0.):
    forward=np.column_stack([np.cos(yaw),np.sin(yaw)])
    left=np.column_stack([-np.sin(yaw),np.cos(yaw)])
    padding=np.broadcast_to(np.asarray(extra,float),(len(xy),))
    return np.stack([xy+forward*(a+sa*padding)[:,None]+left*(b+sb*padding)[:,None]
                     for a,sa in ((-cfg.rear,-1),(0.,0),(cfg.front,1))
                     for b,sb in ((-cfg.half_width,-1),(0.,0),(cfg.half_width,1))],axis=1)


def projection(reference,pose,progress=None,forward_window=8.):
    v=np.diff(reference,axis=0);length=np.linalg.norm(v,axis=1)
    if len(reference)<3 or np.any(length<1e-5):raise ValueError('Invalid reference geometry')
    arc=np.r_[0.,np.cumsum(length)]
    t=np.clip(np.sum((np.asarray(pose[:2])-reference[:-1])*v,axis=1)/length**2,0,1)
    points=reference[:-1]+t[:,None]*v
    yaw=np.arctan2(v[:,1],v[:,0]);distance=np.linalg.norm(points-pose[:2],axis=1)
    allowed=np.abs(wrap(yaw-pose[2]))<np.pi/3
    if progress is not None:allowed &= (arc[:-1]>=progress-3.)&(arc[:-1]<=progress+forward_window)
    scores=np.where(allowed,distance+.2*np.abs(wrap(yaw-pose[2])),np.inf)
    i=int(np.argmin(scores))
    if not np.isfinite(scores[i]) or distance[i]>5.:raise ValueError('Vehicle not aligned/near reference')
    station=arc[i]+t[i]*length[i]
    normal=np.array([-math.sin(yaw[i]),math.cos(yaw[i])])
    lateral=float((np.asarray(pose[:2])-points[i])@normal)
    return station,lateral,float(yaw[i]),arc


def plan(reference,pose,obstacles,road,cfg=None,progress=None,previous_offset=0.,previous_path=None,road_clearance=None):
    cfg=cfg or LatticeConfig();reference=np.asarray(reference,float);pose=np.asarray(pose,float)
    # Obstacle padding and road clearance are independent constraints. A caller
    # that already uses physical-body road checks must use the same policy for
    # its fallback search, without reducing collision margins.
    road_clearance=cfg.margin if road_clearance is None else float(road_clearance)
    if not math.isfinite(road_clearance) or road_clearance<0:raise ValueError('Invalid road clearance')
    if not np.isfinite(reference).all() or not np.isfinite(pose).all():raise ValueError('Nonfinite input')
    station,d0,heading,arc=projection(reference,pose,progress)
    remaining=arc[-1]-station
    if remaining<.65:
        reached=bool(np.linalg.norm(reference[-1]-pose[:2])<.8)
        return {'blocked':not reached,'finished':reached,'paths':[],'selected':None,'station':station,'terminal':True,'block_reason':'Goal position not reached'}
    horizon=min(cfg.horizon,remaining);terminal=remaining<=cfg.horizon
    outside_road=not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,0.),pose[None,2])
    recovering=not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,road_clearance),pose[None,2])
    ego_collision=collides(pose[None,:2],pose[None,2],obstacles,cfg)
    current_block_reason=('ego footprint outside mapped lane' if outside_road
                          else 'obstacle overlaps ego footprint' if ego_collision else '')
    samples=np.r_[np.arange(0.,horizon,cfg.step),horizon]
    if len(samples)<3:raise ValueError('Local horizon too short')
    positions=np.column_stack([np.interp(station+samples,arc,reference[:,i]) for i in (0,1)])
    tangent=np.gradient(reference,axis=0);angles=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    ref_yaw=np.interp(station+samples,arc,angles)
    normals=np.column_stack([-np.sin(ref_yaw),np.cos(ref_yaw)])
    slope=float(np.clip(math.tan(float(wrap(pose[2]-heading))),-.8,.8))
    # Near the destination rejoin its centerline rather than offset the goal.
    targets=(0.,) if terminal else cfg.offsets
    paths=[];best=None
    def make_candidate(offset,diagnostic=True):
        transition=min(candidate_transition(cfg,offset,cfg.transition),horizon)
        xy=frenet_curve(samples,positions,ref_yaw,d0,slope,offset,transition,cfg.initial_curvature);xy[0]=pose[:2]
        retained=False
        if previous_path is not None and not previous_path.get('global_follow') and abs(offset-previous_offset)<.01:
            old=np.asarray(previous_path['xy'])
            nearest=int(np.argmin(np.linalg.norm(old-pose[:2],axis=1)))
            if (np.linalg.norm(old[nearest]-pose[:2])<=.25
                    and np.sum(np.linalg.norm(np.diff(old[nearest:],axis=0),axis=1))>8.):
                # Keep an already feasible maneuver in world coordinates instead
                # of moving its lateral target another 16m ahead every replan.
                xy=old[max(0,nearest-1):].copy();retained=True
        delta=np.diff(xy,axis=0);length=np.linalg.norm(delta,axis=1)
        yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
        s=np.r_[0.,np.cumsum(length)]
        obstacle_blocked=ego_collision or (diagnostic and trajectory_collides(xy,yaw,obstacles,cfg,pose[3]))
        reason='OK'
        if current_block_reason:reason=current_block_reason
        elif abs(float(wrap(yaw[0]-pose[2])))>.25:reason='start heading'
        elif np.any(length<1e-5):reason='degenerate'
        elif np.max(np.abs(np.gradient(yaw,s)))>min(cfg.max_curvature,cfg.route_curvature_limit):reason='curvature'
        # Require the physical body to stay on-road from the first sample.
        # An already occupied lane-edge pose can gradually gain the desired
        # extra road clearance, instead of being permanently unable to recenter.
        elif not road.contains(vehicle_samples(xy,yaw,cfg,road_clearance*np.clip(s/cfg.road_margin_recovery,0.,1.)),yaw):reason='road boundary' 
        elif obstacle_blocked:reason='collision'
        elif not diagnostic:
            obstacle_blocked=trajectory_collides(xy,yaw,obstacles,cfg,pose[3])
            if obstacle_blocked:reason='collision'
        score=abs(offset)+.4*abs(offset-previous_offset)+2*float(np.mean(np.abs(np.diff(yaw))))
        candidate={'xy':xy,'yaw':yaw,'offset':float(offset),'valid':reason=='OK','reason':reason,'obstacle_blocked':bool(obstacle_blocked),'score':score,'retained':retained}
        return candidate

    for offset in targets:
        candidate=make_candidate(offset)
        # A coarse lateral sample may miss a narrow usable band within the same
        # allowed lane, including small corrections around the central slot.
        # Every trial keeps the same body, collision, curvature and road gates.
        # A terminal path must retain its exact goal instead of refining away.
        if cfg.lateral_refinement and not terminal and candidate['reason'] in ('road boundary','collision') and not current_block_reason:
            sign=math.copysign(1.,offset)
            corrections=(-.25,.25,-.5,.5) if abs(offset)<1e-9 else (-.25,-.5,.25,.5)
            for correction in corrections:
                target=offset+sign*correction
                # A valid but disallowed first refinement must not hide a later
                # valid in-bound trial in the same slot.
                if cfg.target_limit is not None and abs(target)>cfg.target_limit:continue
                refined=make_candidate(target,diagnostic=False)
                if refined['valid']:
                    refined['nominal_offset']=float(offset)
                    candidate=refined
                    break
        paths.append(candidate)
        candidate['selectable']=cfg.target_limit is None or abs(candidate['offset'])<=cfg.target_limit
        if candidate['valid'] and candidate['selectable'] and (best is None or candidate['score']<best['score']):best=candidate
    return {'blocked':best is None,'finished':False,'paths':paths,'selected':best,'station':station,'terminal':bool(terminal),'recovering':bool(recovering),'heading_error_deg':math.degrees(float(wrap(pose[2]-heading))),'lateral_m':d0}


def preview_candidates(pose,cfg=None):
    """Display-only fan in current heading; no map/collision validity implied."""
    cfg=cfg or LatticeConfig();pose=np.asarray(pose,float)
    if len(pose)<3 or not np.isfinite(pose).all():raise ValueError('Invalid preview pose')
    stations=np.r_[np.arange(0.,cfg.horizon,cfg.step),cfg.horizon]
    u=np.clip(stations/cfg.transition,0,1);blend=10*u**3-15*u**4+6*u**5
    forward=np.array([math.cos(pose[2]),math.sin(pose[2])]);left=np.array([-forward[1],forward[0]])
    origin=pose[:2]+stations[:,None]*forward
    return [{'xy':origin+offset*blend[:,None]*left,'offset':float(offset),
             'valid':False,'preview':True,'reason':'NO ROUTE: unvalidated display only'} for offset in cfg.offsets]


def route_hazard(reference,pose,obstacles,cfg=None):
    """A behavior request is based on actual swept-body occupancy of its path."""
    cfg=cfg or LatticeConfig();pose=np.asarray(pose,float);reference=np.asarray(reference,float)
    station,_,_,arc=projection(reference,pose)
    horizon=min(cfg.horizon,arc[-1]-station)
    samples=np.r_[np.arange(0.,horizon,cfg.step),horizon]
    if len(samples)<3:return collides(pose[None,:2],pose[None,2],obstacles,cfg)
    xy=np.column_stack([np.interp(station+samples,arc,reference[:,j]) for j in (0,1)])
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    return collides(pose[None,:2],pose[None,2],obstacles,cfg) or trajectory_collides(xy,yaw,obstacles,cfg,pose[3])


def revalidate_previous(previous,pose,obstacles,road,cfg):
    if previous is None or not previous.get('valid') or previous.get('global_follow'):return None
    if cfg.target_limit is not None and abs(previous['offset'])>cfg.target_limit:return None
    old=np.asarray(previous['xy']);index=int(np.argmin(np.linalg.norm(old-pose[:2],axis=1)))
    if np.linalg.norm(old[index]-pose[:2])>.5 or len(old)-index<4:return None
    # Preserve the world curve rather than adding a sub-sample connector from
    # a few centimetres of tracking error (which invents extreme curvature).
    xy=old[max(0,index-1):].copy()
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(lengths<1e-5) or lengths.sum()<6.:return None
    s=np.r_[0.,np.cumsum(lengths)];yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    if abs(wrap(yaw[0]-pose[2]))>.25 or np.max(np.abs(np.gradient(yaw,s)))>cfg.max_curvature:return None
    if trajectory_collides(xy,yaw,obstacles,cfg,pose[3]) or collides(pose[None,:2],pose[None,2],obstacles,cfg):return None
    if not road.contains(vehicle_samples(xy,yaw,cfg,cfg.margin*np.clip(s/cfg.road_margin_recovery,0,1)),yaw):return None
    if not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,0.),pose[None,2]):return None
    return dict(previous,xy=xy,yaw=yaw,valid=True,selectable=True,obstacle_blocked=False,
                reason='CONTINUE VALIDATED LOCAL PATH',retained=True,continued_validated=True)


def rebase_maneuver(candidates,reference,pose,obstacles,road,cfg):
    """Carry a world curve into a newly selected, goal-connected lane frame."""
    for candidate in candidates:
        if candidate is None or len(candidate.get('xy',[]))<4:continue
        xy=np.asarray(candidate['xy']);yaw=np.asarray(candidate.get('yaw',[]))
        if len(yaw)!=len(xy):continue
        try:
            _,offset,heading,_=projection(reference,[*xy[-1],yaw[-1]],0.,forward_window=cfg.horizon+10.)
        except ValueError:continue
        if abs(offset)>(cfg.target_limit if cfg.target_limit is not None else .75) or abs(wrap(yaw[-1]-heading))>.25:continue
        rebased=dict(candidate,offset=float(offset),valid=True,preview=False,maneuver_committed=True)
        checked=revalidate_previous(rebased,np.asarray(pose),obstacles,road,cfg)
        if checked is not None:return dict(checked,continued_validated=False,committed_hold=True,reason='COMMITTED LOCAL PATH')
    return None


def mark_maneuver(candidate,cfg):
    if 'maneuver_finish_xy' not in candidate:
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(candidate['xy'],axis=0),axis=1))]
        index=min(len(s)-1,int(np.searchsorted(s,min(cfg.transition,s[-1]*.8))))
        candidate['maneuver_finish_xy']=np.asarray(candidate['xy'][index]).copy()
        candidate['maneuver_finish_yaw']=float(candidate['yaw'][index])
    candidate['maneuver_committed']=True


def maneuver_in_progress(previous,pose,lateral,heading):
    if previous is None or not previous.get('maneuver_committed'):return False
    if 'maneuver_finish_xy' not in previous:return True
    angle=previous['maneuver_finish_yaw'];direction=np.array([math.cos(angle),math.sin(angle)])
    passed=float((pose[:2]-previous['maneuver_finish_xy'])@direction)>=-.3
    aligned=abs(lateral-previous['offset'])<.25 and abs(wrap(pose[2]-heading))<math.radians(8.)
    return not (passed and aligned)


def driving_plan(reference,pose,obstacles,road,cfg=None,progress=None,previous_offset=0.,previous_path=None,avoiding=False,force_change=False):
    """Follow the global route normally; activate lattice only for route hazards."""
    cfg=cfg or LatticeConfig();reference=np.asarray(reference,float);pose=np.asarray(pose,float)
    # A new target-lane reference begins alongside the ego. A long detour may
    # pass the original lane again later; do not jump to that closer future leg.
    if force_change and progress is None:progress=0.
    station,d0,heading,arc=projection(reference,pose,progress)
    remaining=arc[-1]-station
    if remaining<.65:
        reached=bool(np.linalg.norm(reference[-1]-pose[:2])<.8)
        return dict(blocked=not reached,finished=reached,paths=[],selected=None,station=station,terminal=True,avoidance_active=False,block_reason='Goal position not reached')
    horizon=min(cfg.horizon,remaining);samples=np.r_[np.arange(0.,horizon,cfg.step),horizon]
    xy=np.column_stack([np.interp(station+samples,arc,reference[:,i]) for i in (0,1)])
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    hazard=collides(pose[None,:2],pose[None,2],obstacles,cfg) or trajectory_collides(xy,yaw,obstacles,cfg,pose[3])
    # Finish an already selected avoidance/rejoin maneuver before returning to
    # the global centerline; otherwise a clear centerline could cut the corner.
    alignment_recovery=(abs(d0)>.5 or (previous_path is not None and previous_path.get('alignment_recovery') and abs(d0)>.2))
    committed=maneuver_in_progress(previous_path,pose,d0,heading)
    if hazard or force_change or committed or alignment_recovery or (avoiding and abs(d0)>.2):
        result=plan(reference,pose,obstacles,road,cfg,progress,previous_offset,previous_path)
        result['avoidance_active']=True
        held=revalidate_previous(previous_path,pose,obstacles,road,cfg) if committed else None
        if held is not None:
            held=dict(held,continued_validated=False,committed_hold=True,reason='COMMITTED LOCAL PATH')
            slot=int(np.argmin([abs(p['offset']-held['offset']) for p in result['paths']]))
            result['paths'][slot]=held;result['selected']=held;result['blocked']=False
        previous_slow=previous_path is not None and previous_path.get('slow_recovery',False)
        heading_error=float(wrap(pose[2]-heading))
        recovery_pose=abs(d0)>.25 or abs(heading_error)>math.radians(2.) or previous_slow
        alternate_available=any(p['valid'] and not p.get('selectable',True) for p in result['paths'])
        if result['blocked'] and not alternate_available and recovery_pose and abs(pose[3])<=(2.5 if previous_slow else 1.5):
            # From a stopped/slow pose near a lane edge, zero initial curvature
            # can keep steering outward too long. Try bounded steering primitives
            # at finer collision sampling, retaining the same 0.25m margin.
            choices=[]
            if previous_path is not None and previous_path.get('slow_recovery'):
                choices.append((previous_path['recovery_transition'],previous_path['recovery_curvature'],(previous_path['offset'],)))
            heading_error=float(wrap(pose[2]-heading))
            correcting=-math.copysign(1.,heading_error) if abs(heading_error)>.03 else 1.
            center=round(d0/.05)*.05
            offsets=tuple(sorted((center+i*.05 for i in range(-10,11) if cfg.target_limit is None or abs(center+i*.05)<=cfg.target_limit),key=lambda x:abs(x-d0)))
            if not offsets:return result
            for length in (6.,8.,10.):
                for curvature in (correcting*.1,correcting*.06,0.,-correcting*.06):
                    choices.append((length,curvature,offsets))
            for length,curvature,targets in choices:
                fine=replace(cfg,step=.1,transition=length,initial_curvature=curvature,offsets=targets,lateral_refinement=False)
                trial=plan(reference,pose,obstacles,road,fine,progress,previous_offset,previous_path)
                if trial['blocked'] or trial['finished']:continue
                chosen=trial['selected'];chosen['slow_recovery']=True
                chosen['recovery_transition']=length;chosen['recovery_curvature']=curvature
                slot=int(np.argmin([abs(p['offset']-chosen['offset']) for p in result['paths']]))
                result['paths'][slot]=chosen;result['selected']=chosen;result['blocked']=False
                result['recovering']=trial['recovering']
                break
        if result['blocked']:
            retained=revalidate_previous(previous_path,pose,obstacles,road,cfg)
            if retained is not None:
                slot=int(np.argmin([abs(p['offset']-retained['offset']) for p in result['paths']]))
                result['paths'][slot]=retained;result['selected']=retained;result['blocked']=False
        if alignment_recovery and not hazard and not force_change and result['selected'] is not None:
            result['selected']['alignment_recovery']=True
        if result['selected'] is not None:mark_maneuver(result['selected'],cfg)
        return result
    # Normal following has its own executable-trajectory checks. Preview fan
    # rejection is never a reason to reject an otherwise valid global path.
    route_curvature=float(np.max(np.abs(np.gradient(yaw,samples))))
    if route_curvature>cfg.route_curvature_limit:
        return dict(blocked=True,finished=False,paths=[],selected=None,station=station,terminal=False,
                    avoidance_active=False,block_reason=f'GLOBAL_TRAJECTORY_CURVATURE: required {route_curvature:.3f}/m, steering limit {cfg.route_curvature_limit:.3f}/m')
    if not road.contains(vehicle_samples(xy,yaw,cfg,0.),yaw):
        return dict(blocked=True,finished=False,paths=[],selected=None,station=station,terminal=False,
                    avoidance_active=False,block_reason='GLOBAL_TRAJECTORY_OUTSIDE_DRIVABLE_AREA')
    normal={'xy':xy,'yaw':yaw,'offset':0.,'valid':True,'reason':'GLOBAL ROUTE','score':0.,'global_follow':True}
    blend=10*np.clip(samples/min(cfg.transition,horizon),0,1)**3-15*np.clip(samples/min(cfg.transition,horizon),0,1)**4+6*np.clip(samples/min(cfg.transition,horizon),0,1)**5
    normals=np.column_stack([-np.sin(yaw),np.cos(yaw)])
    previews=[{'xy':xy+normals*(d0+(offset-d0)*blend)[:,None],
               'offset':float(offset),'valid':False,'preview':True,
               'reason':'DISPLAY ONLY: no route obstacle'} for offset in cfg.offsets]
    for candidate in previews:
        points=candidate['xy'];angles=np.unwrap(np.arctan2(np.gradient(points[:,1]),np.gradient(points[:,0])))
        candidate['yaw']=angles
        candidate['obstacle_blocked']=trajectory_collides(points,angles,obstacles,cfg,pose[3])
        if candidate['obstacle_blocked']:candidate['reason']='COLLISION'
    return dict(blocked=False,finished=False,paths=previews,selected=normal,
                station=station,terminal=bool(remaining<=cfg.horizon),
                recovering=False,avoidance_active=False)
