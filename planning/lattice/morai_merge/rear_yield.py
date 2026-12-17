"""Rear swept-path admission: keep ramp speed, then accelerate into the lane."""
from dataclasses import replace
import math
import numpy as np
from morai_common.collision import collision_mask
from .motion_corridors import motion_corridors
from .merge_motion import timed_motion_hits


class RearCorridorYield:
    def __init__(self,horizon=1.5,*,speed_match_on_ramp=False):
        if not math.isfinite(horizon)or not .1<=horizon<=3.:raise ValueError('INVALID_REAR_PREDICTION_HORIZON')
        self.horizon=float(horizon);self.speed_match_on_ramp=bool(speed_match_on_ramp);self.reset()

    def reset(self):
        self.wait_for=set();self.hold_speed=None;self.last_time=None
        self.corridors=[];self.audit=None

    def update(self,section,pose,objects,tracks,coverage,path,now,cfg,policy,*,distance_to_end_m=None):
        complete=bool(isinstance(coverage,dict)and coverage.get('valid')is True
            and coverage.get('occluded')is False and coverage.get('rear_m',0.)>=policy.minimum_rear_coverage_m)
        return self.check_lane(section.target, section.width, pose, objects, tracks, complete,
                               path, now, cfg, policy.minimum_gap_m, policy.cruise_mps,
                               distance_to_end_m=distance_to_end_m)

    def check_lane(self, lane, width, pose, objects, tracks, complete, path, now, cfg,
                   pass_clearance, cruise_mps, *, include_alongside=False, record_tracks=False,
                   distance_to_end_m=None):
        if self.last_time is not None and now<self.last_time:
            self.reset()
        self.last_time=now;self.corridors=[]
        ego=lane.project(pose[:2],unique=True);by_id={o['id']:o for o in objects}
        projected={};unknown=[];eligible=[];metadata=[];observations=[]
        for track in tracks:
            obj=by_id.get(track['id'])
            if obj is None:continue
            center=np.mean(obj['polygon'],axis=0);at=lane.project(center,unique=True)
            if abs(at.lateral)>width/2+float(np.linalg.norm(obj['size'][:2]))/2:continue
            stations=[lane.project(p,unique=True).station-ego.station for p in obj['polygon']]
            lo,hi=min(stations),max(stations);projected[obj['id']]=(lo,hi)
            if record_tracks:
                observations.append(dict(id=int(obj['id']),center_m=center.tolist(),
                    velocity_mps=np.asarray(obj['velocity']).tolist(),bumper_stations_from_ego_m=[lo,hi],
                    motion_verified=bool(track.get('motion_verified')),coasting=bool(track.get('coasting')),
                    state_time_s=track.get('state_time_s'),velocity_uncertainty_mps=track.get('velocity_uncertainty_mps')))
            # A rear passer stays latched until its entire body is beyond the
            # ego nose (or ego accelerates past its speed with safe gap).
            lookback=-58. if self.speed_match_on_ramp else -42.
            if hi < lookback:continue
            rear=(lo if include_alongside else hi)<=cfg.front or obj['id']in self.wait_for
            if not rear:continue
            if not track.get('motion_verified')or track.get('partial')or track.get('coasting'):
                unknown.append(obj['id']);continue
            speed=float(np.asarray(obj['velocity'])@np.array([math.cos(at.heading),math.sin(at.heading)]))
            if speed<.1:continue
            eligible.append(obj);metadata.append(track)
        passed=[]
        clear_margin=min(.6, max(0., float(pass_clearance)))
        for identifier in list(self.wait_for):
            location=projected.get(identifier)
            if (location is None and complete or location is not None
                    and location[0]>=cfg.front+clear_margin):
                self.wait_for.remove(identifier);passed.append(identifier)
        blocked=[]
        paired=[(obj,track)for obj,track in zip(eligible,metadata)if obj['id']not in passed]
        eligible=[pair[0]for pair in paired];metadata=[pair[1]for pair in paired]
        rear_speeds=[];rear_details={}
        v_ego=max(0.,float(pose[3]))
        rem_end=float(distance_to_end_m) if (distance_to_end_m is not None and math.isfinite(distance_to_end_m)) else None
        for obj in eligible:
            at_o=lane.project(np.mean(obj['polygon'],axis=0),unique=True)
            v_o=float(np.asarray(obj['velocity'])@np.array([math.cos(at_o.heading),math.sin(at_o.heading)]))
            lo_o,hi_o=projected[obj['id']]
            rear_gap=-(hi_o+cfg.rear)
            rear_details[obj['id']]=(v_o,lo_o,hi_o,rear_gap)
            if v_o>.5:rear_speeds.append(v_o)
        fastest_rear=max(rear_speeds)if rear_speeds else 0.
        effective_cruise=max(float(cruise_mps),min(110./3.6,fastest_rear+2.0))if fastest_rear>0. else float(cruise_mps)
        speed_mismatch_ids=[]
        if eligible and path is not None:
            self.corridors,_=motion_corridors(eligible,metadata,self.horizon)
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
            count=max(3,int(np.searchsorted(arc,path['transition_m']+cfg.front,side='right')))
            end_pt=path['xy'][min(count-1,len(path['xy'])-1)]
            check_cfg=replace(cfg,front=cfg.front+.45,rear=cfg.rear+.65)
            # Never assume instant jump to 110 km/h when checking collision from actual v_ego!
            realistic_target=(min(effective_cruise,max(v_ego,v_ego+2.2*self.horizon))
                if self.speed_match_on_ramp else max(v_ego,effective_cruise))
            fut_cruise=None if self.speed_match_on_ramp else effective_cruise
            for corridor,obj in zip(self.corridors,eligible):
                timed_obj=dict(obj,merge_direction_verified=True)
                hit=timed_motion_hits(path,pose,[timed_obj],check_cfg,realistic_target,
                        horizon_s=self.horizon,transition_end=end_pt,future_cruise_mps=fut_cruise).any()
                if self.speed_match_on_ramp and obj['id'] in rear_details:
                    v_o,lo_o,hi_o,rear_gap=rear_details[obj['id']]
                    dv=v_o-v_ego
                    # 1) Physical overlap alongside ego or right on rear bumper
                    if rear_gap<3.5 and lo_o<cfg.front+2.2:
                        hit=True
                    # 2) Short-range closing TTC guard: block ONLY if a faster rear car is within 38m AND will close within 3.1s
                    elif lo_o<cfg.front+2.0 and dv>1.5 and rear_gap<38.0 and (rear_gap/max(.1,dv))<3.1:
                        hit=True;speed_mismatch_ids.append(obj['id'])
                if hit:
                    blocked.append(obj['id'])
            if self.speed_match_on_ramp:
                # Immediately release any previously latched rear car that is no longer a collision/TTC threat
                for identifier in list(self.wait_for):
                    if identifier not in blocked and identifier in rear_details:
                        v_o,lo_o,hi_o,rear_gap=rear_details[identifier]
                        dv=max(0.,v_o-v_ego)
                        if rear_gap>=6.0 and (dv<=1.5 or (rear_gap/max(.1,dv))>=3.3):
                            self.wait_for.remove(identifier)
            self.wait_for.update(blocked)
        waiting=bool(not complete or unknown or self.wait_for)
        ramp_desired_mps=effective_cruise
        pace_for_passer=False
        if self.speed_match_on_ramp and waiting and complete and not unknown and self.wait_for:
            for wid in self.wait_for:
                if wid not in rear_details:continue
                v_o,lo_o,hi_o,rear_gap=rear_details[wid]
                dv=v_o-v_ego
                # Only hold pace briefly when a much faster car (> +5.5 m/s) is close (< 30m) and actively overtaking
                if dv>5.5 and rear_gap<30.0 and lo_o<cfg.front-.8:
                    pace_cap=max(13.0,min(max(v_ego,15.0),v_o-5.5))
                    ramp_desired_mps=min(ramp_desired_mps,pace_cap)
                    pace_for_passer=True
        if waiting and self.hold_speed is None:
            self.hold_speed=ramp_desired_mps if self.speed_match_on_ramp else max(0.,float(pose[3]))
        elif waiting and self.speed_match_on_ramp:
            self.hold_speed=ramp_desired_mps
        held=self.hold_speed
        if not waiting:self.hold_speed=None
        reason=('WAIT_REAR_OBSERVATION'if not complete or unknown else
            'PACE_FOR_FAST_REAR_PASSER'if pace_for_passer else
            'WAIT_RAMP_SPEED_MATCH'if (self.speed_match_on_ramp and speed_mismatch_ids) else
            'REAR_CORRIDOR_OVERLAP'if blocked else
            'WAIT_REAR_BODY_TO_PASS'if self.wait_for else 'REAR_CLEAR_ACCELERATE')
        self.audit=dict(active=True,admission_clear=not waiting,
            reason=reason,
            wait_for_ids=sorted(self.wait_for),overlap_ids=blocked,unknown_rear_ids=unknown,
            speed_mismatch_ids=speed_mismatch_ids,ramp_accel_building=False,
            pace_for_passer=pace_for_passer,ego_speed_mps=v_ego,
            passed_ids=passed,observed_passed_ids=[i for i in passed if i in projected],hold_speed_mps=held if waiting else None,
            target_speed_mps=ramp_desired_mps if (self.speed_match_on_ramp and complete) else (min(cruise_mps,held)if waiting else effective_cruise),
            rear_speed_mps=fastest_rear if rear_speeds else None,
            prediction_horizon_s=self.horizon,
            front_distance_following=False)
        if record_tracks:self.audit['target_lane_tracks']=observations
        self.audit['prediction_corridors']=[dict(id=int(c['corridor_of']),
            horizon_s=c['prediction_horizon_s'],
            longitudinal_uncertainty_mps=c['prediction_uncertainty_mps'][0],
            lateral_uncertainty_mps=c['prediction_uncertainty_mps'][1])for c in self.corridors]
        return self.audit
