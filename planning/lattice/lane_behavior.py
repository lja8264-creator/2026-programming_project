"""Goal-connected lane selection with estimated delay and committed lane changes.

Raw obstacles have no trustworthy velocity/identity. ETA uses observed lane
occupancy and a conservative gap-based speed estimate, not measured traffic speed.
"""
from dataclasses import dataclass
import math
import numpy as np
from .planner_core import wrap
from .lattice_core import projection


@dataclass
class LaneDecision:
    reference: object
    links: tuple
    mode: str
    lane: str
    origin: str
    changing: bool
    revision: int
    reason: str
    candidates: list
    target_members: tuple = ()
    route_change: bool = False


class LaneBehavior:
    def __init__(self,planner,cruise_kmh=30.,horizon=25.,minimum_gain=2.,change_cost=2.,return_to_global=True,return_clear_time=0.):
        if not all(math.isfinite(v) for v in (cruise_kmh,horizon,minimum_gain,change_cost,return_clear_time)) or cruise_kmh<=0 or horizon<=0 or minimum_gain<0 or change_cost<0 or return_clear_time<0:raise ValueError('Invalid lane behavior parameters')
        self.planner=planner;self.cruise=cruise_kmh/3.6;self.horizon=horizon
        self.minimum_gain=minimum_gain;self.change_cost=change_cost
        self.goal=None;self.anchors=[];self.anchor_index=0;self.baseline=None;self.baseline_links=();self.baseline_progress=None;self.has_changed=False;self.decision=None;self.last_evaluation=-float('inf')
        self.last_change=-float('inf');self.aligned_since=None;self.revision=0
        self.rejected={};self.last_traffic_delay=0.
        self.return_to_global=return_to_global;self.return_clear_time=return_clear_time
        self.global_clear_since=None;self.return_lane=None;self.baseline_pose=None
        self.return_blocked=False;self.return_reason='No return requested'

    def reset(self,reference,links,waypoints=None):
        end=np.asarray(reference[-1]);delta=np.asarray(reference[-1])-reference[-2]
        self.goal=(float(end[0]),float(end[1]),math.atan2(delta[1],delta[0]))
        self.anchors=[tuple(v) for v in waypoints] if waypoints else [self.goal]
        self.goal=self.anchors[-1];self.anchor_index=0
        self.baseline=np.asarray(reference,float);self.baseline_links=tuple(links);self.baseline_progress=None;self.has_changed=False
        self.decision=None;self.last_evaluation=-float('inf');self.last_change=-float('inf')
        self.aligned_since=None;self.revision=0;self.rejected={};self.last_traffic_delay=0.
        self.global_clear_since=None;self.return_lane=None;self.baseline_pose=None
        self.return_blocked=False;self.return_reason='No return requested'

    @staticmethod
    def path_error(reference,pose):
        lengths=np.linalg.norm(np.diff(reference,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)]
        stop=max(2,int(np.searchsorted(arc,50.))+1);xy=reference[:stop]
        a=xy[:-1];v=np.diff(xy,axis=0);length2=np.sum(v*v,axis=1)
        t=np.clip(np.sum((pose[:2]-a)*v,axis=1)/length2,0,1)
        distance=np.linalg.norm(a+t[:,None]*v-pose[:2],axis=1)
        error=np.abs(wrap(np.arctan2(v[:,1],v[:,0])-pose[2]));distance[error>math.pi/3]=np.inf
        i=int(np.argmin(distance));return float(distance[i]),float(error[i])

    def traffic(self,reference,pose,obstacles):
        lengths=np.linalg.norm(np.diff(reference,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)]
        stop=max(2,int(np.searchsorted(arc,self.horizon+10.))+1);xy=reference[:stop]
        a=xy[:-1];v=np.diff(xy,axis=0);l2=np.sum(v*v,axis=1);direction=v/np.sqrt(l2[:,None])
        forward=direction[0];origin=xy[0];lead=float('inf');rear=float('inf')
        for ob in obstacles:
            c=np.asarray(ob['center'])[:2];size=np.asarray(ob['size'])[:2]/2
            t=np.clip(np.sum((c-a)*v,axis=1)/l2,0,1);points=a+t[:,None]*v
            i=int(np.argmin(np.linalg.norm(points-c,axis=1)));left=np.array([-direction[i,1],direction[i,0]])
            u=np.array([math.cos(ob['yaw']),math.sin(ob['yaw'])]);w=np.array([-u[1],u[0]])
            lateral=abs(float((c-points[i])@left));radius=size[0]*abs(u@left)+size[1]*abs(w@left)
            polygon=ob.get('polygon')
            if polygon is not None:
                side=(np.asarray(polygon)-points[i])@left
                if side.min()>1.4 or side.max()<-1.4:continue
                longitudinal_radius=float(np.max(np.abs((np.asarray(polygon)-c)@direction[i])))
            else:
                if lateral>1.4+radius:continue
                longitudinal_radius=size[0]*abs(u@direction[i])+size[1]*abs(w@direction[i])
            signed=float((c-origin)@forward)
            if signed<0:
                rear=min(rear,-signed-longitudinal_radius-1.2)
            else:
                # At the preview endpoint use the true longitudinal projection.
                # Clamping a distant large object onto that endpoint invents a
                # closer obstacle and can indefinitely suppress a clear return.
                station=arc[i]+float((c-a[i])@direction[i]);lead=min(lead,station-longitudinal_radius-3.5)
        delay=0.
        if lead<self.horizon:
            estimated_speed=min(self.cruise,max(.5,(lead-4.)/1.8))
            delay=max(0.,self.horizon/estimated_speed-self.horizon/self.cruise)+10.
        return lead,rear,delay

    def _baseline(self,pose):
        station,_,_,arc=projection(self.baseline,np.asarray(pose),self.baseline_progress,forward_window=max(12.,2*abs(pose[3])+5.))
        self.baseline_progress=station
        remaining=self.baseline[arc>station+1e-5]
        start=np.array([np.interp(station,arc,self.baseline[:,j]) for j in (0,1)])
        ref=np.vstack([start,remaining])
        # Keep a tangent at/past the endpoint. A single point has no segments
        # for traffic/path geometry; arrival still requires the local planner's
        # physical goal-distance check, including when stopped in another lane.
        if len(ref)<3:ref=self.baseline[-3:].copy()
        changes=[]
        for a,b in zip(self.baseline_links,self.baseline_links[1:]):
            row=self.planner.links.get(a,{})
            if any(row.get(side+'_lane_change_dst_link_idx')==b and row.get('can_move_'+side+'_lane') for side in ('left','right')):changes.append((a,b))
        return ref,self.baseline_links,False,changes

    def _planned_target(self,current,reference,changes):
        targets=[b for a,b in changes if a==current]
        if not targets:return None
        row=self.planner.links[current];lengths=np.linalg.norm(np.diff(reference,axis=0),axis=1)
        arc=np.r_[0.,np.cumsum(lengths)]
        samples=reference[arc<=self.horizon]
        for point in samples:
            _,_,_,dist=self.planner.project(row,point)
            if dist.min()>1.:
                for target in targets:
                    _,_,_,neighbor_distance=self.planner.project(self.planner.links[target],point)
                    if neighbor_distance.min()<.5:return target
        return None

    def _advance_baseline(self,pose):
        # Keep mission progress while travelling alongside it, including during
        # a committed maneuver. A later return must not project onto old road.
        travel=0. if self.baseline_pose is None else np.linalg.norm(pose[:2]-self.baseline_pose)
        self.baseline_pose=pose[:2].copy()
        try:
            station,_,_,_=projection(self.baseline,pose,self.baseline_progress,
                                    forward_window=max(12.,2*abs(pose[3])+5.,travel+5.))
            self.baseline_progress=station
        except ValueError:
            pass  # Leaving the original corridor does not invent new progress.

    def observation_unavailable(self):
        self.global_clear_since=None;self.aligned_since=None

    def _global_return(self,pose,current,obstacles,now):
        self.return_lane=None
        self.return_blocked=False;self.return_reason='No return requested'
        if not self.return_to_global or not self.has_changed:
            self.global_clear_since=None;return None
        try:
            ref,ids,_,_=self._baseline(pose)
            distance,angle=self.path_error(ref,pose)
            delta=ref[1]-ref[0]
            key=self.planner.match(ref[0],math.atan2(delta[1],delta[0]))[1]
            self.return_lane=key
            if key==current and distance<.4 and angle<math.radians(8):
                self.has_changed=False;self.global_clear_since=None;self.return_reason='Already on global path';return None
            row=self.planner.links[current]
            legal=key==current or (self.planner.allow_lane_changes and any(
                row.get('can_move_'+side+'_lane') and row.get(side+'_lane_change_dst_link_idx')==key
                for side in ('left','right')))
            if not legal or now<self.rejected.get(key,0.):raise ValueError('Return entry unavailable')
            if distance>6. or angle>math.radians(25):raise ValueError('Global path not aligned')
            lead,rear,delay=self.traffic(ref,pose,obstacles)
            if delay>0 or lead<max(6.,abs(pose[3])) or rear<max(8.,2*abs(pose[3])):
                raise ValueError('Global return corridor occupied')
        except ValueError as error:
            self.global_clear_since=None;self.return_blocked=True;self.return_reason=str(error);return None
        if self.global_clear_since is None:self.global_clear_since=now
        if now-self.global_clear_since<self.return_clear_time:
            self.return_reason='Waiting for configured global-clear confirmation';return None
        self.return_reason='Global path clear; return immediately'
        self.aligned_since=None;self.last_change=now
        metric={'lane':key,'purpose':'return_global','goal_connected':True,'eligible':True,
                'clear_for_s':round(now-self.global_clear_since,2),
                'lead_gap_m':round(lead,2) if math.isfinite(lead) else None,
                'rear_gap_m':round(rear,2) if math.isfinite(rear) else None}
        return self._set(ref,ids,'RETURNING',key,current,'Global path clear; return to mission path',[metric])

    def _route(self,pose,key):
        references=[];all_ids=[];all_changes=[];required=False;origin=pose
        for i,goal in enumerate(self.anchors[self.anchor_index:]):
            try:
                ref,ids=self.planner.route(origin,goal,start_link=key if i==0 else None,
                    min_lane_change_distance=self.horizon if i==0 else 0.,
                    lane_change_penalty_m=self.cruise*self.change_cost)
            except ValueError:
                if i!=0:raise
                ref,ids=self.planner.route(origin,goal,start_link=key,
                    lane_change_penalty_m=self.cruise*self.change_cost)
                required=True
            all_changes.extend(self.planner.last_lane_changes)
            references.append(ref if i==0 else ref[1:]);all_ids.extend(ids);origin=goal
        reference=np.vstack(references)
        ids=tuple(k for i,k in enumerate(all_ids) if i==0 or k!=all_ids[i-1])
        return reference,ids,required,all_changes

    def _set(self,ref,ids,mode,key,origin,reason,candidates,route_change=False):
        self.revision+=1
        members=[key]
        if key in ids:
            for following in ids[ids.index(key)+1:]:
                previous=self.planner.links[members[-1]];next_link=self.planner.links[following]
                if previous['to_node_idx']!=next_link['from_node_idx']:break
                members.append(following)
        members=tuple(members)
        self.decision=LaneDecision(ref,ids,mode,key,origin,mode in ('CHANGING','RETURNING'),self.revision,reason,candidates,members,route_change)
        return self.decision

    def update(self,pose,obstacles,now,*,current_lane_blocked=False,avoidance_requested=None):
        pose=np.asarray(pose,float)
        self._advance_baseline(pose)
        while self.anchor_index<len(self.anchors)-1 and np.linalg.norm(pose[:2]-self.anchors[self.anchor_index][:2])<2.:
            self.anchor_index+=1;self.decision=None;self.last_evaluation=-float('inf')
        if not current_lane_blocked and self.decision is not None and np.linalg.norm(pose[:2]-self.goal[:2])<2. and self.path_error(self.decision.reference,pose)[0]<.5:return self.decision
        match=self.planner.match(pose[:2],pose[2]);current=match[1]
        if self.decision is not None and self.decision.changing:
            distance=match[0];link=self.planner.links[current]
            direction=link['xy'][match[2]+1]-link['xy'][match[2]]
            angle=abs(wrap(math.atan2(direction[1],direction[0])-pose[2]))
            entered=current in self.decision.target_members and current!=self.decision.origin
            if self.decision.mode=='RETURNING':
                distance,angle=self.path_error(self.decision.reference,pose)
                entered=current in self.decision.target_members
            if entered and distance<.4 and angle<math.radians(8):
                if self.aligned_since is None:self.aligned_since=now
                if now-self.aligned_since>=.5:
                    if self.decision.mode=='RETURNING':
                        self.has_changed=False;self.global_clear_since=None
                        ref,ids,_,_=self._baseline(pose)
                        self.last_change=now;self.last_evaluation=now
                        return self._set(ref,ids,'KEEP_LANE',current,current,
                                         'Global path rejoined; follow original mission',self.decision.candidates)
                    self.has_changed=True
                    self.global_clear_since=None
                    self.last_change=now
                    returning=self._global_return(pose,current,obstacles,now)
                    if returning is not None:return returning
                    ref,ids,required,_=self._route(pose,current)
                    self.last_evaluation=-float('inf')
                    return self._set(ref,ids,'KEEP_NEW_LANE',current,current,
                                     'Lane change completed; keep new lane',self.decision.candidates)
            else:self.aligned_since=None
            return self.decision
        returning=self._global_return(pose,current,obstacles,now)
        if returning is not None:return returning
        urgent=False
        if self.decision is not None:
            delay=self.traffic(self.decision.reference,pose,obstacles)[2]
            urgent=abs(delay-self.last_traffic_delay)>=2.
            self.last_traffic_delay=delay
        if self.decision is not None and now-self.last_evaluation<1. and not urgent and not current_lane_blocked:return self.decision
        self.last_evaluation=now
        row=self.planner.links[current];keys=[current]
        if self.planner.allow_lane_changes and (self.has_changed or current_lane_blocked or now-self.last_change>=3.):
            for side in ('left','right'):
                key=row.get(side+'_lane_change_dst_link_idx')
                if row.get('can_move_'+side+'_lane') and key in self.planner.links and not self.planner.links[key].get('opp_traffic'):
                    if now>=self.rejected.get(key,0.):keys.append(key)
        options=[];metrics=[]
        for key in keys:
            connected=False
            try:
                ref,ids,required,changes=self._baseline(pose) if key==current and not self.has_changed else self._route(pose,key)
                connected=True
                lead,rear,delay=self.traffic(ref,pose,obstacles)
                if key!=current:
                    if avoidance_requested is False and not current_lane_blocked and not (self.has_changed and self.return_blocked):
                        raise ValueError('Global corridor clear; no avoidance request')
                    if self.return_to_global and self.has_changed and key==self.return_lane:
                        raise ValueError('Waiting for stable clear global return corridor')
                    if required:raise ValueError('Target lane cannot be held through the maneuver')
                    distance,angle=self.path_error(ref,pose)
                    if not 1.5<=distance<=6. or angle>math.radians(25):raise ValueError('Neighbor is not aligned')
                    if rear<max(8.,2*abs(pose[3])):raise ValueError('Rear gap too small')
                    if lead<max(6.,abs(pose[3])):raise ValueError('Front gap too small')
                length=float(np.linalg.norm(np.diff(ref,axis=0),axis=1).sum())
                eta=length/self.cruise+len(changes)*self.change_cost+delay+(self.change_cost if key!=current else 0.)
                metric={'lane':key,'eta_s':round(eta,2),'traffic_delay_s':round(delay,2),
                        'lead_gap_m':round(lead,2) if math.isfinite(lead) else None,
                        'rear_gap_m':round(rear,2) if math.isfinite(rear) else None,
                        'goal_connected':True,'eligible':True,'route_required_change':required}
                if key==current and current_lane_blocked:
                    # The local planner has proved the current target corridor
                    # unavailable. Its finite occupancy ETA must not beat an
                    # executable detour and leave a valid neighbor unselected.
                    metric['eligible']=False;metric['rejection']='Current lane local path blocked'
                else:options.append((eta,key,ref,ids,required,changes))
                metrics.append(metric)
            except ValueError as error:metrics.append({'lane':key,'goal_connected':connected,'eligible':False,'rejection':str(error)})
        keep=next((o for o in options if o[1]==current),None)
        if not options:raise ValueError('No goal-connected lane')
        best=min(options,key=lambda o:o[0])
        if keep is not None and (best[1]==current or keep[0]-best[0]<self.minimum_gain):best=keep
        eta,key,ref,ids,required,changes=best
        if key!=current:
            self.aligned_since=None;self.last_change=now
            return self._set(ref,ids,'CHANGING',key,current,
                             'Current lane blocked; choose goal-connected alternative' if current_lane_blocked else
                             'Estimated time gain exceeds lane-change cost and 2s threshold',metrics)
        planned=self._planned_target(current,ref,changes)
        if (required and changes) or planned:
            # This maneuver already exists in the mission reference. Following
            # it is normal route execution, not a request to build a second
            # obstacle-avoidance curve on top of that curve.
            return self._set(ref,ids,'FOLLOW_GLOBAL',current,current,
                             'Follow planned global lane change',metrics,route_change=True)
        reason='Global return blocked; compare goal-connected alternatives' if self.has_changed and self.return_blocked else 'Follow goal-connected current lane'
        return self._set(ref,ids,'KEEP_NEW_LANE' if self.has_changed else 'KEEP_LANE',key,current,reason,metrics)

    def reject_before_entry(self,pose,now):
        if self.decision is None or not self.decision.changing:return None
        current=self.planner.match(np.asarray(pose[:2]),pose[2])[1]
        if current!=self.decision.origin or self.decision.reason.startswith('Destination requires'):return None
        self.rejected[self.decision.lane]=now+3.
        self.global_clear_since=None
        ref,ids,_,_=self._baseline(pose) if not self.has_changed else self._route(pose,current);self.last_evaluation=now
        return self._set(ref,ids,'KEEP_LANE',current,current,'Target entry infeasible; keep current lane',self.decision.candidates)
