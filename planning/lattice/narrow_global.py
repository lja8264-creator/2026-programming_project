"""Low-speed static-clearance policy for the immutable global line only."""
import math
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
from morai_common.collision import collides,trajectory_collides
from .lattice_core import vehicle_samples
from .follower_core import Follower
from .checked_collision_prefix import checked_collision_prefix


def feedback_curvature(feedback,now,map_id,receive_age):
    if not isinstance(feedback,dict) or not 0<=receive_age<=.3:return None
    if feedback.get('input_valid')is not True or feedback.get('map_id')!=map_id or feedback.get('sent_map_id')!=map_id:return None
    values=[feedback.get(k)for k in ('stamp_s','state_stamp_s','sent_curvature','sent_stamp_s')]
    if not all(isinstance(v,(int,float))and not isinstance(v,bool)and math.isfinite(v)for v in values):return None
    if not 0<=now-values[0]<=.3 or not 0<=now-values[1]<=.3 or not 0<values[3]<=now:return None
    return float(values[2])


def narrow_entry_allowed(selector,pose,distance,heading_error):
    cfg=selector.cfg;k=getattr(selector,'narrow_initial_curvature',None)
    return (cfg.narrow_global_enabled and selector.pass_station is None and selector.mode!='RETURN_GLOBAL'
        and isinstance(k,(int,float))and math.isfinite(k)and abs(k)<=cfg.route_curvature_limit
        and abs(pose[3])<=max(8.,cfg.narrow_global_speed_mps+.5)
        and distance<=.3 and heading_error<=min(.25,cfg.global_entry_heading_rad))


def check_narrow_global(selector,path,pose,objects,distance,heading_error):
    cfg=selector.cfg;k=getattr(selector,'narrow_initial_curvature',None)
    def reject(reason):
        path['narrow_global_check']=dict(reason=reason,initial_curvature=k,tracking_error_m=float(distance),
            heading_error_rad=float(heading_error),speed_mps=float(pose[3]))
        return None
    if (not path.get('global_follow') or path.get('return_path')
            or not narrow_entry_allowed(selector,pose,distance,heading_error)):return reject('ENTRY_OR_FEEDBACK')
    xy=path['xy'];yaw=path['yaw'];ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    # A GLOBAL label alone cannot authorize a lateral connector with less pad.
    if getattr(selector,'narrow_reference_index',None)is None:
        a=selector.reference[:-1];v=np.diff(selector.reference,axis=0);l2=np.sum(v*v,axis=1)
        if not np.isfinite(a).all()or not np.isfinite(v).all()or np.any(l2<=1e-8):return reject('REFERENCE_INVALID')
        selector.narrow_reference_index=(a,v,l2,cKDTree(a+v/2))
    a,v,l2,tree=selector.narrow_reference_index
    _,index=tree.query(xy,k=min(4,len(a)))
    if index.ndim==1:index=index[:,None]
    t=np.clip(np.sum((xy[:,None,:]-a[index])*v[index],axis=2)/l2[index],0.,1.)
    deviations=np.min(np.linalg.norm(a[index]+t[:,:,None]*v[index]-xy[:,None,:],axis=2),axis=1)
    arc=np.r_[0.,np.cumsum(ds)]
    # A small pose-anchored entry correction may merge into the global line;
    # do not snap the car sideways to an otherwise clear nominal centerline.
    if deviations.max()>.2 or deviations[arc>=arc[-1]-5.].max()>.015:return reject('OFF_REFERENCE')
    dynamic=[o for o in objects if np.linalg.norm(o.get('velocity',[0.,0.]))>1e-6
        or o.get('velocity_uncertainty',0.)>0 or abs(o.get('turn_rate',0.))>1e-6]
    if collides(pose[None,:2],pose[None,2],dynamic,cfg):return reject('MOVING_OR_UNCERTAIN_ACTOR')
    narrow=replace(cfg,margin=cfg.narrow_global_margin_m)
    if collides(pose[None,:2],pose[None,2],objects,narrow):return reject('BODY_CLEARANCE')
    trials=[]
    # Slower feasible motion is preferable to dropping an otherwise usable
    # world path. Every target gets its own motion and controller checks.
    speeds=sorted({min(cfg.narrow_global_speed_mps,v)for v in (2.5,2.,1.5,1.,.75,.5)},reverse=True)
    for speed in speeds:
        motion=replace(narrow,cruise_mps=speed)
        if trajectory_collides(xy,yaw,dynamic,replace(cfg,cruise_mps=speed),pose[3]):
            why='MOVING_OR_UNCERTAIN_ACTOR'
        elif trajectory_collides(xy,yaw,objects,motion,pose[3]):why='BODY_CLEARANCE'
        else:why=_entry_rejection(selector,xy,yaw,pose,objects,path,k,speed,motion)
        trials.append(dict(speed_mps=speed,reason=why or 'VALIDATED'))
        if why is None:
            return dict(policy='ADAPTIVE_STATIC_GLOBAL',margin_m=cfg.narrow_global_margin_m,
                speed_limit_mps=speed,maximum_speed_mps=cfg.narrow_global_speed_mps,
                tracking_error_m=float(distance),heading_error_rad=float(heading_error),
                rollout_s=3.6,actuation_delay_s=.2,speed_trials=trials)
    reject(trials[-1]['reason']);path['narrow_global_check']['speed_trials']=trials
    return None


def _entry_rejection(selector,xy,yaw,pose,objects,path,k,speed,motion):
    cfg=selector.cfg
    for initial in (k-.01,k,k+.01):
        follower=Follower(np.c_[xy,np.zeros((len(xy),2))],speed*3.6,
            wheelbase=cfg.wheelbase,max_steer=cfg.max_steer_deg,sign=1.,terminal=False,
            command_limit=cfg.steering_command_limit,curvature_lookahead=True,
            turn_preview_angle=.35,minimum_lookahead=1.5,steering_rate_per_second=2.,
            lookahead_time_s=.55,maximum_lookahead_m=12.,minimum_lookahead_time_s=.6)
        steer=math.atan(initial*cfg.wheelbase)/math.radians(cfg.max_steer_deg)
        follower.steer=steer;commands=[steer]*2;ego=np.array(pose,copy=True);points=[ego.copy()]
        for i in range(36):
            _,command,stop=follower.command(ego,0,.1,1000.+i*.1)
            if stop:return 'ENTRY_CONTROLLER_STOP'
            commands.append(command);steer=commands.pop(0)
            target=min(speed,selector.finite_prefix_speed(path,ego,speed))
            if target<=.01 and abs(ego[3])<=.01:break
            ego[3]+=np.clip(target-ego[3],-.2,.2)
            curvature=math.tan(steer*math.radians(cfg.max_steer_deg))/cfg.wheelbase
            travel=ego[3]*.1;mid=ego[2]+curvature*travel/2
            ego[:2]+=travel*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=curvature*travel
            points.append(ego.copy())
        points=np.array(points)
        if trajectory_collides(points[:,:2],points[:,2],objects,motion,pose[3]):return 'ENTRY_ROLLOUT_COLLISION'
        if not selector.road.contains(vehicle_samples(points[:,:2],points[:,2],cfg,0.),points[:,2]):return 'ENTRY_ROLLOUT_ROAD'
    return None


def checked_narrow_prefix(selector,path,pose,objects,limit):
    """One clearance and stopping contract for planner and executor prefixes."""
    cfg=selector.cfg
    audit=dict(accepted=False,reason='NOT_ELIGIBLE')
    if not path.get('global_follow')or path.get('return_path')or selector.road is None:return None,0.,audit
    nearest=int(np.argmin(np.linalg.norm(path['xy']-pose[:2],axis=1)))
    distance=float(np.linalg.norm(path['xy'][nearest]-pose[:2]))
    heading=abs(float((path['yaw'][nearest]-pose[2]+math.pi)%(2*math.pi)-math.pi))
    if not narrow_entry_allowed(selector,pose,distance,heading):return None,0.,audit
    dynamic=[o for o in objects if np.linalg.norm(o.get('velocity',[0.,0.]))>1e-6
        or o.get('velocity_uncertainty',0.)>0 or abs(o.get('turn_rate',0.))>1e-6]
    narrow=replace(cfg,margin=cfg.narrow_global_margin_m,cruise_mps=min(limit,cfg.narrow_global_speed_mps))
    if collides(pose[None,:2],pose[None,2],objects,narrow)or collides(pose[None,:2],pose[None,2],dynamic,cfg):
        return None,0.,dict(accepted=False,reason='CURRENT_BODY_OCCUPIED')
    def validate(candidate,ego,scene):
        valid,why=selector.validate(candidate,ego,scene)
        # Only reclassify a comfort-pad failure to let the prefix search run.
        # Final prefix validation still has every body/road/controller check.
        if not valid and why=='CURRENT_BODY_OCCUPIED':return False,'FULL_BODY_COLLISION'
        return valid,why
    prefix,target,audit=checked_collision_prefix(path,pose,objects,narrow,validate,
        selector.finite_prefix_speed,min(limit,cfg.narrow_global_speed_mps),allow_prediction=True)
    if prefix is not None:
        if trajectory_collides(prefix['xy'],prefix['yaw'],dynamic,replace(cfg,cruise_mps=target),pose[3]):
            return None,0.,dict(audit,accepted=False,reason='DYNAMIC_NORMAL_MARGIN')
        target=min(target,prefix.get('narrow_global',{}).get('speed_limit_mps',target))
        prefix['narrow_prefix_speed_mps']=target
    return prefix,target,audit
