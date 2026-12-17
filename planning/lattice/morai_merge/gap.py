"""Target-lane front/rear assessment. Advisory SI units; no actuator authority."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from .geometry import angle_delta
from .rolling_wait import RollingWait,speed_compatibility,lane_end_speed_limit,ramp_wait_end


@dataclass(frozen=True)
class Policy:
    cruise_mps: float=60./3.6
    minimum_gap_m: float=8.
    front_headway_s: float=1.2
    rear_headway_s: float=1.5
    front_ttc_s: float=2.5
    rear_ttc_s: float=3.
    change_time_s: float=3.
    response_s: float=.5
    speed_match_mps: float=2.
    minimum_acceleration_distance_m: float=15.
    end_buffer_m: float=5.
    deceleration_mps2: float=1.5
    front_m: float=3.5
    rear_m: float=1.2
    ego_half_width_m: float=1.05
    lane_margin_m: float=.25
    maximum_mainline_speed_mps: float=25.
    minimum_front_coverage_m: float=40.
    minimum_rear_coverage_m: float=35.
    confirm_s: float=.3
    confirm_scans: int=3
    gap_wait_preview_s: float=8.
    gap_wait_speed_reduction_mps: float=3.
    gap_wait_deceleration_mps2: float=.6
    gap_wait_acceleration_mps2: float=2.
    gap_wait_plan_hold_s: float=1.

    def validate(self):
        for key,v in asdict(self).items():
            minimum=0. if key in ('minimum_acceleration_distance_m','confirm_s','lane_margin_m','front_headway_s','rear_headway_s')else 1e-12
            if isinstance(v,bool) or not isinstance(v,(float,int))or not math.isfinite(v)or v<minimum:
                raise ValueError('Invalid merge policy: '+key)
        if self.cruise_mps>110./3.6 or type(self.confirm_scans)is not int or self.confirm_scans<1:
            raise ValueError('Invalid cruise or confirmation')
        if (self.gap_wait_preview_s>12. or self.gap_wait_speed_reduction_mps>5.
                or self.gap_wait_deceleration_mps2>self.deceleration_mps2
                or self.gap_wait_acceleration_mps2>3. or self.gap_wait_plan_hold_s>2.):
            raise ValueError('Invalid rolling gap policy')


def assess(section,pose,objects,coverage,policy=None):
    p=policy or Policy();p.validate();pose=np.asarray(pose,float)
    if pose.shape!=(4,)or not np.isfinite(pose).all()or pose[3]<-.05:raise ValueError('Invalid merge pose')
    pose=pose.copy();pose[3]=max(0.,pose[3])
    ego=section.target.project(pose[:3],unique=True);speed=float(pose[3])
    if ego.distance>7. or abs(angle_delta(ego.heading,pose[2]))>math.radians(30.):
        return dict(safe=False,reason='TARGET_PROJECTION_INVALID')
    required_front=max(p.minimum_front_coverage_m,p.front_m+p.minimum_gap_m+
                       speed*(p.front_headway_s+p.change_time_s+p.response_s))
    required_rear=max(p.minimum_rear_coverage_m,p.rear_m+p.minimum_gap_m+
                     p.rear_headway_s*p.maximum_mainline_speed_mps+
                     max(0.,p.maximum_mainline_speed_mps-speed)*max(p.rear_ttc_s,p.change_time_s+p.response_s))
    audit=dict(safe=False,reason='WAIT_COVERAGE',front=None,rear=None,
               required_front_coverage_m=required_front,required_rear_coverage_m=required_rear)
    complete=(isinstance(coverage,dict)and coverage.get('valid')is True and coverage.get('occluded')is False)
    if complete:
        f,r=coverage.get('front_m'),coverage.get('rear_m')
        complete=(isinstance(f,(float,int))and not isinstance(f,bool)and math.isfinite(f)and f>=required_front
                  and isinstance(r,(float,int))and not isinstance(r,bool)and math.isfinite(r)and r>=required_rear)
    if not complete:return audit
    if ego.station<required_rear or section.target.length-ego.station<required_front:
        return dict(audit,reason='TARGET_CENTRELINE_COVERAGE_SHORT')
    horizon=p.change_time_s+p.response_s;front=[];rear=[];unknown=[];overlap=[];traffic=[]
    for obj in objects:
        polygon=np.asarray(obj['polygon'],float);velocity=np.asarray(obj['velocity'],float)
        if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all()
                or velocity.shape!=(2,)or not np.isfinite(velocity).all()):raise ValueError('Invalid merge object')
        c=np.mean(polygon,axis=0);at=section.target.project(c,unique=True)
        height=obj.get('height_m')
        if height is not None and abs(float(height)-at.height)>2.5:continue
        half_width=section.width/2;normal=np.array([-math.sin(at.heading),math.cos(at.heading)])
        tangent=np.array([math.cos(at.heading),math.sin(at.heading)])
        uncertainty=float(obj.get('uncertainty_m',0.))
        sigma=float(obj.get('velocity_uncertainty_mps',0.))
        if not all(math.isfinite(v)and v>=0 for v in (uncertainty,sigma)):raise ValueError('Invalid uncertainty')
        laterals=(polygon-c)@normal+at.lateral
        # Keep footprints that even partially enter the lane; centre-only
        # association would lose wide/straddling vehicles.
        lateral_motion=float(velocity@normal)*horizon
        lateral_min=min(float(laterals.min()),float(laterals.min())+lateral_motion)-uncertainty-sigma*horizon
        lateral_max=max(float(laterals.max()),float(laterals.max())+lateral_motion)+uncertainty+sigma*horizon
        if lateral_min>half_width or lateral_max<-half_width:continue
        projections=[section.target.project(v,unique=True).station for v in polygon]
        lo=min(projections)-uncertainty;hi=max(projections)+uncertainty
        if hi<ego.station-required_rear or lo>ego.station+required_front:continue
        v=float(velocity@tangent)
        verified=bool(obj.get('motion_verified')is True and not obj.get('coasting')and not obj.get('partial')
                      and v>=-.5 and v+sigma<=p.maximum_mainline_speed_mps)
        traffic.append(dict(id=obj['id'],lo_m=lo-ego.station,hi_m=hi-ego.station,
                            speed_mps=v,sigma_mps=sigma,verified=verified))
        if not verified:
            unknown.append(obj['id']);continue
        if hi>=ego.station-p.rear_m and lo<=ego.station+p.front_m:
            overlap.append(obj['id']);continue
        if lo>ego.station+p.front_m:
            distance=lo-ego.station-p.front_m;closing=max(0.,speed-(v-sigma))
            needed=p.minimum_gap_m+p.front_headway_s*speed
            front.append(dict(id=obj['id'],gap_m=distance,speed_mps=v,closing_mps=closing,
                ttc_s=None if closing<=1e-6 else distance/closing,
                predicted_gap_m=distance-closing*horizon,required_gap_m=needed,
                safe=distance-closing*horizon>=needed and (closing<=1e-6 or distance/closing>=p.front_ttc_s)))
        else:
            distance=ego.station-p.rear_m-hi;closing=max(0.,v+sigma-speed)
            needed=p.minimum_gap_m+p.rear_headway_s*max(0.,v+sigma)
            rear.append(dict(id=obj['id'],gap_m=distance,speed_mps=v,closing_mps=closing,
                ttc_s=None if closing<=1e-6 else distance/closing,
                predicted_gap_m=distance-closing*horizon,required_gap_m=needed,
                safe=distance-closing*horizon>=needed and (closing<=1e-6 or distance/closing>=p.rear_ttc_s)))
    front.sort(key=lambda x:x['gap_m']);rear.sort(key=lambda x:x['gap_m'])
    # A more distant fast rear vehicle can be more dangerous than the nearest
    # one. Every in-range target-lane vehicle must pass, not only displayed two.
    safe=not unknown and not overlap and all(o['safe']for o in front+rear)
    speeds=[o['speed_mps']for o in front[:1]+rear[:1]]
    target_speed=min(p.cruise_mps,float(np.median(speeds))if speeds else p.cruise_mps)
    compatible,merge_cap,bounds=speed_compatibility(front[0]if front else None,rear[0]if rear else None,speed,p)
    return dict(audit,safe=safe,reason='SAFE_GAP' if safe else ('UNCERTAIN_TARGET_TRACK' if unknown else
                'TARGET_LANE_OVERLAP' if overlap else 'GAP_UNSAFE'),front=front[0]if front else None,
                rear=rear[0]if rear else None,uncertain_ids=unknown,overlap_ids=overlap,
                checked_ids=[o['id']for o in front+rear],mainline_speed_mps=target_speed,
                speed_matched=compatible,merge_speed_cap_mps=merge_cap,speed_match_bounds_mps=bounds,
                traffic=traffic,speed_match_source='OBSERVED_TARGET_TRAFFIC'if speeds else 'EMPTY_TARGET_LANE')


class MergeAdvisor:
    def __init__(self,route,sections,policy=None):
        self.route=route;self.sections=sections;self.policy=policy or Policy();self.policy.validate()
        self.progress=None;self.section_key=None;self.clear_since=None;self.last_scan=None;self.scans=0
        self.previous_pose=None;self.previous_time=None;self.pose_invalid=False
        self.rolling_wait=RollingWait()
        self.wait_ends={s.key:ramp_wait_end(route,s,self.policy)for s in sections}

    def invalidate(self):self.clear_since=None;self.last_scan=None;self.scans=0

    def update(self,pose,objects,coverage,scan,now,*,allow_departure=False,tracking_reference=None):
        if not math.isfinite(now):raise ValueError('Invalid observation time')
        pose=np.asarray(pose,float)
        if pose.shape!=(4,)or not np.isfinite(pose).all()or pose[3]<-.05:raise ValueError('Invalid merge pose')
        pose=pose.copy();pose[3]=max(0.,pose[3])
        if self.previous_time is not None:
            dt=now-self.previous_time
            max_v=max(pose[3],self.previous_pose[3])
            v_bound=min(35.,max_v+2.5*max(0.,dt))
            batch_slack=.28 if max_v>1. else 0.
            jump=float(np.linalg.norm(pose[:2]-self.previous_pose[:2]))
            if dt<0 or jump>max(5.,v_bound*(max(0.,dt)+batch_slack)+3.):
                self.pose_invalid=True
        if self.pose_invalid:self.invalidate();raise ValueError('POSE_CHANGE_REQUIRES_NEW_ROUTE')
        self.previous_pose=pose.copy();self.previous_time=now
        projection=self.route.project(pose[:2],previous=self.progress,unique=True)
        distance=(tracking_reference.project(pose[:2],unique=True).distance
            if tracking_reference is not None else projection.distance)
        # Ordinary lattice avoidance may leave the global centreline. Its
        # road/body/path checks remain with the planner and final executor.
        # Retain the existing bound only during a committed merge.
        if allow_departure and distance>7.:self.invalidate();raise ValueError('Vehicle outside merge route')
        self.progress=max(self.progress or 0.,projection.station)
        sections=[s for s in self.sections if s.end_s+2.>=self.progress]
        if not sections:self.invalidate();return dict(state='NO_MERGE_AHEAD',merge_allowed=False)
        section=sections[0];p=self.policy;start=section.start_s-self.progress;end=section.end_s-self.progress
        if self.section_key!=section.key:
            self.invalidate();self.rolling_wait.reset();self.section_key=section.key
        report=dict(section=section.report(),distance_to_start_m=max(0.,start),distance_to_end_m=max(0.,end),
                    distance_to_wait_end_m=max(0.,self.wait_ends[section.key]-self.progress),
                    ramp_wait_end_s=self.wait_ends[section.key],
                    merge_allowed=False,advisory_only=True)
        if start>.5:
            self.invalidate();return dict(report,state='APPROACH_MERGE',recommended_speed_mps=min(p.cruise_mps,pose[3]))
        gap=assess(section,pose,objects,coverage,p);report['gap']=gap
        if getattr(self,'merge_only_motion_policy',False):
            # Matching a slow front car's speed is a following task. A safe
            # finite gap can be entered while closing gently towards 3 m.
            gap['speed_matched']=bool(gap.get('safe'))
            lead=gap.get('front')
            if lead:
                excess=lead['gap_m']-p.minimum_gap_m
                gap['merge_speed_cap_mps']=max(0.,min(p.cruise_mps,
                    lead['speed_mps']+.7*excess,lead['speed_mps']+math.sqrt(4.*max(0.,excess))))
        wait_distance=report['distance_to_wait_end_m'];stop_cap=lane_end_speed_limit(wait_distance,p)
        room=max(20.,pose[3]*(p.change_time_s+p.response_s))+p.end_buffer_m
        acceleration_done=self.progress-section.start_s>=p.minimum_acceleration_distance_m
        ready=bool(gap['safe']and gap.get('speed_matched',False)and acceleration_done and end>=room
                   and gap.get('merge_speed_cap_mps',p.cruise_mps)>.1)
        # Only distinct, advancing sensor observations can confirm a gap.
        if not ready:self.invalidate()
        else:
            if self.last_scan is not None and (scan<self.last_scan or now-self.last_scan_time>.5):self.invalidate()
            if self.clear_since is None:self.clear_since=now
            if self.last_scan is None or scan>self.last_scan:
                self.last_scan=scan;self.last_scan_time=now;self.scans+=1
        confirmed=bool(ready and self.scans>=p.confirm_scans and now-self.clear_since>=p.confirm_s)
        state=('MERGE_READY'if confirmed else 'CONFIRM_GAP'if ready else 'WAIT_AT_END'if wait_distance<=p.end_buffer_m+.25
               else 'BRAKE_FOR_END'if wait_distance<room else 'ACCELERATE_IN_LANE'if not acceleration_done
               else 'MATCH_MAINLINE_SPEED'if gap['safe']and not gap.get('speed_matched',False)
               else 'WAIT_PERCEPTION'if gap['reason']in ('WAIT_COVERAGE','TARGET_CENTRELINE_COVERAGE_SHORT','UNCERTAIN_TARGET_TRACK')
               else 'ROLLING_WAIT')
        if confirmed:
            self.rolling_wait.reset();wait=dict(active=False)
            recommended=min(p.cruise_mps,gap.get('merge_speed_cap_mps',p.cruise_mps),stop_cap)
        else:
            wait=self.rolling_wait.update(gap,pose[3],end,now,p,wait_distance)
            recommended=min(wait['speed_cap_mps'],stop_cap)
            wait['lane_end_limited']=bool(stop_cap<wait['speed_cap_mps'])
        return dict(report,state=state,merge_allowed=confirmed,recommended_speed_mps=recommended,
                    rolling_wait=wait,confirmed_scans=self.scans,reference_request=confirmed)
