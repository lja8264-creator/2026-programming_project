"""Single executable lattice path along an immutable destination reference.

ROS-free map-frame SI geometry. Display colors remain detection-only; execution
also requires the full body, entry, curvature and permitted mapped road checks.
"""
import math,time
from copy import deepcopy
from dataclasses import replace
import numpy as np
from scipy.interpolate import BPoly
from morai_common.collision import collides,trajectory_collides,collision_mask,trajectory_collision_obstacles
from morai_common.continuous_collision import prepare_static_obstacles
from .lattice_core import plan,projection,vehicle_samples,wrap
from .speed_profile import route_speed_limit,finite_prefix_speed_limit,local_speed_limit
from .turn_connector import TurnSettings,fit_turn,connector_prefix,bounded_curvature
from .maneuver_connector import ManeuverSettings,fit_maneuver,maneuver_prefix
from .turn_fit_job import TurnFitJob
from .lattice_geometry import frenet_curve,candidate_transition, contact_transition_lengths
from .lattice_inspection import resample_curve
from .global_curve_seed import build_global_connector
from .checked_collision_prefix import checked_collision_prefix
from .lane_change_transition import transition_length
from .smooth_return import SmoothReturnJob,return_speed_limit,curvature_limit,curvature_samples


# A swept rejoin already lying on the global path is checked like global follow.
REJOIN_ON_REFERENCE_M=.30
LANE_CHANGE_PREFIX_DECEL_MPS2=3.0
# Positive hand-off speed for a lead-follow braking prefix whose snapshot
# window is exhausted. The executor re-cuts the prefix on live occupancy and
# applies its own window/lead caps; a truly blocked prefix still stops there.
FOLLOW_PREFIX_HANDOFF_MPS=.5


class LocalRouteSelector:
    # Set by the planner node only when the executor owns these limits.
    executor_owns_global_window=False
    executor_owns_follow_prefix=False
    # None disables; set by the planner node (lattice_follow.yaml).
    avoidance_lane_only_margin_m=None

    def __init__(self,reference,road,cfg,maneuver_speed_kmh=10.,turn_settings=None,maneuver_settings=None,turn_executor=None,prefix_braking=None,fixed_cruise_speed=False,enable_global_geometry_seed=False,avoidance_distance_enabled=False,avoidance_trigger_min_m=0.,prioritize_global_return=False,smooth_avoidance_enabled=False,swept_rejoin_enabled=False,early_avoidance_search_enabled=False,cruise_lane_change_enabled=False,continuous_return_enabled=False,immediate_safe_return_enabled=False,obstacle_follow_gap_m=0.,return_executor=None):
        self.reference=np.asarray(reference,float);self.road=road
        self.cfg=replace(cfg,fixed_cruise_speed=True) if fixed_cruise_speed else cfg
        self.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.reference,axis=0),axis=1))]
        self.active=None;self.pass_station=None;self.mode='FOLLOW_GLOBAL'
        self.avoidance_global_replan_enabled=False
        self.avoidance_obstacle_end_rejoin_enabled=False
        self.immediate_obstructed_path_switch_enabled=False
        self.avoidance_lane_change_check=None
        self.return_clear_since=None;self.return_scan=None;self.return_scans=0
        self.avoidance_departed=False;self.avoidance_blockers={}
        self.unexecuted_clear_since=None;self.unexecuted_scan=None;self.unexecuted_scans=0
        self.unexecuted_updated_at=None
        if not math.isfinite(maneuver_speed_kmh) or maneuver_speed_kmh<=0:raise ValueError('Invalid maneuver speed')
        self.maneuver_speed_kmh=maneuver_speed_kmh
        self.fixed_cruise_speed=fixed_cruise_speed
        self.smooth_avoidance_enabled=smooth_avoidance_enabled
        self.swept_rejoin_enabled=swept_rejoin_enabled
        self.early_avoidance_search_enabled=early_avoidance_search_enabled
        self.cruise_lane_change_enabled=cruise_lane_change_enabled
        self.continuous_return_enabled=continuous_return_enabled
        self.immediate_safe_return_enabled=immediate_safe_return_enabled
        self.turn_settings=turn_settings or TurnSettings();self.turn_settings.validate()
        self.turn_cache=None;self.turn_attempt=-float('inf')
        self.controller_curve_requested=False
        self.turn_job=TurnFitJob(turn_executor) if turn_executor is not None else None
        self.obstacle_follow_gap_m=float(obstacle_follow_gap_m)
        if not math.isfinite(self.obstacle_follow_gap_m) or self.obstacle_follow_gap_m<0:
            raise ValueError("Invalid obstacle following gap")
        self.prefix_reaction,self.prefix_deceleration=prefix_braking or (.35+.5,2.)
        if not all(math.isfinite(v) and v>0 for v in (self.prefix_reaction,self.prefix_deceleration)):raise ValueError('Invalid finite-prefix braking policy')
        self.maneuver_settings=maneuver_settings or ManeuverSettings()
        self.maneuver_settings.validate()
        self.pending_maneuver=None;self.maneuver_clear_since=None;self.maneuver_clear_scan=None;self.maneuver_clear_scans=0
        self.enable_global_geometry_seed=bool(enable_global_geometry_seed)
        self.pending_global_geometry_seed=None;self.global_geometry_seed_context=None
        self.avoidance_distance_enabled=bool(avoidance_distance_enabled)
        self.avoidance_trigger_min_m=float(avoidance_trigger_min_m)
        if not math.isfinite(self.avoidance_trigger_min_m) or self.avoidance_trigger_min_m<0:
            raise ValueError('Invalid avoidance minimum distance')
        self.prioritize_global_return=bool(prioritize_global_return)
        self.return_updated_at=None
        self.pending_return=None
        self.external_return_confirmation=None
        self.return_confirmation_reason='NOT_ELIGIBLE'
        self.return_callback_gap_s=None
        self.smooth_return_job=SmoothReturnJob(return_executor)if self.cfg.smooth_global_return_enabled else None
        self.smooth_return_pending=None
        self.continuation_cursor=0
        self.junction_merges=()
        self._junction_stop_state={}

    def configure_junction_merges(self,map_rows,route_links):
        self.junction_merges=()
        self._junction_stop_state={}
        if not map_rows or not route_links or len(self.reference)<3:return
        links={r['idx']:r for r in map_rows if not r.get('lazy_init') and not r.get('opp_traffic') and r.get('points')}
        by_to={};by_from={}
        for k,r in links.items():
            if r.get('to_node_idx'):by_to.setdefault(r['to_node_idx'],[]).append(k)
            if r.get('from_node_idx'):by_from.setdefault(r['from_node_idx'],[]).append(k)
        def _is_roundabout_ring(start_id):
            target_node=links[start_id].get('from_node_idx')
            if not target_node:return False
            p0=np.asarray(links[start_id]['points'],float)[:,:2]
            if len(p0)<2:return False
            d0=float(np.linalg.norm(np.diff(p0,axis=0),axis=1).sum())
            if d0>45.:return False
            h0=math.atan2(p0[-1,1]-p0[-2,1],p0[-1,0]-p0[-2,0])
            queue=[(start_id,links[start_id].get('to_node_idx'),d0,h0,0.,{start_id})]
            while queue:
                _,nd,dist,prev_h,turn_sum,seen=queue.pop(0)
                if dist>180.:continue
                for nxt in by_from.get(nd,[]):
                    np_pts=np.asarray(links[nxt]['points'],float)[:,:2]
                    if len(np_pts)<2:continue
                    nh_s=math.atan2(np_pts[1,1]-np_pts[0,1],np_pts[1,0]-np_pts[0,0])
                    if abs(float(wrap(nh_s-prev_h)))>math.radians(50.):continue
                    seg_d=float(np.linalg.norm(np.diff(np_pts,axis=0),axis=1).sum())
                    if seg_d>50.:continue
                    nh_e=math.atan2(np_pts[-1,1]-np_pts[-2,1],np_pts[-1,0]-np_pts[-2,0])
                    new_turn=turn_sum+float(wrap(nh_e-prev_h))
                    new_dist=dist+seg_d
                    to_n=links[nxt].get('to_node_idx')
                    if to_n==target_node and new_dist<=180. and abs(new_turn)>=math.radians(260.):
                        return True
                    if nxt not in seen and len(seen)<14:
                        queue.append((nxt,to_n,new_dist,nh_e,new_turn,seen|{nxt}))
            return False
        route_set=set(route_links);merges=[];cursor=0.
        for in_id,out_id in zip(route_links,route_links[1:]):
            if in_id not in links or out_id not in links:continue
            r_in=links[in_id];r_out=links[out_id];node=r_in.get('to_node_idx')
            if not node or node!=r_out.get('from_node_idx'):continue
            in_pts=np.asarray(r_in['points'],float)[:,:2];out_pts=np.asarray(r_out['points'],float)[:,:2]
            if len(in_pts)<2 or len(out_pts)<2:continue
            in_h=math.atan2(in_pts[-1,1]-in_pts[-2,1],in_pts[-1,0]-in_pts[-2,0])
            try:
                m_station,m_lat,_,_=projection(self.reference,np.r_[in_pts[-1],in_h,0.],cursor,forward_window=max(40.,float(self.arc[-1]-cursor)))
            except ValueError:continue
            if abs(m_lat)>2.0:continue
            cursor=m_station
            out_h=math.atan2(out_pts[1,1]-out_pts[0,1],out_pts[1,0]-out_pts[0,0])
            for other_id in by_to.get(node,[]):
                if other_id==in_id or other_id in route_set:continue
                if not _is_roundabout_ring(other_id):continue
                o_pts=np.asarray(links[other_id]['points'],float)[:,:2]
                if len(o_pts)<2:continue
                o_h=math.atan2(o_pts[-1,1]-o_pts[-2,1],o_pts[-1,0]-o_pts[-2,0])
                if abs(float(wrap(o_h-out_h)))>math.radians(50.):continue
                # Trace up to 55m of upstream priority/circulating lane geometry
                chain=[o_pts];seen={other_id,in_id,out_id};cur_id=other_id
                total_back=float(np.linalg.norm(np.diff(o_pts,axis=0),axis=1).sum())
                while total_back<55.:
                    fn=links[cur_id].get('from_node_idx')
                    cands=[cid for cid in by_to.get(fn,[]) if cid not in seen and len(links[cid].get('points',()))>=2]
                    if not cands:break
                    cur_start_h=math.atan2(chain[0][1,1]-chain[0][0,1],chain[0][1,0]-chain[0][0,0])
                    def _score(cid):
                        cp=np.asarray(links[cid]['points'],float)[:,:2]
                        ch=math.atan2(cp[-1,1]-cp[-2,1],cp[-1,0]-cp[-2,0])
                        return (str(links[cid].get('link_type'))!='1',abs(float(wrap(ch-cur_start_h))))
                    cands.sort(key=_score)
                    best=cands[0];bp=np.asarray(links[best]['points'],float)[:,:2]
                    bh=math.atan2(bp[-1,1]-bp[-2,1],bp[-1,0]-bp[-2,0])
                    if abs(float(wrap(bh-cur_start_h)))>math.radians(55.):break
                    chain.insert(0,bp[:-1] if np.linalg.norm(bp[-1]-chain[0][0])<.3 else bp)
                    total_back+=float(np.linalg.norm(np.diff(bp,axis=0),axis=1).sum())
                    seen.add(best);cur_id=best
                up_xy=np.vstack(chain)
                dn_xy=out_pts[1:] if np.linalg.norm(out_pts[0]-up_xy[-1])<.3 else out_pts
                full_xy=np.vstack([up_xy,dn_xy])
                seg=np.diff(full_xy,axis=0);slen=np.linalg.norm(seg,axis=1)
                keep=np.r_[True,slen>1e-4];full_xy=full_xy[keep]
                if len(full_xy)<3:continue
                farc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(full_xy,axis=0),axis=1))]
                up_len=float(np.linalg.norm(np.diff(up_xy,axis=0),axis=1).sum())
                fyaw=np.unwrap(np.arctan2(np.gradient(full_xy[:,1]),np.gradient(full_xy[:,0])))
                w_half=min(float(links[other_id].get('width_start') or 3.5),float(links[other_id].get('width_end') or 3.5))/2.
                eff_half=max(1.5,w_half)
                req_clear=eff_half+self.cfg.half_width+.45
                yield_st=max(0.,float(m_station)-10.5)
                for back in np.arange(4.5,18.5,.5):
                    s_cand=float(m_station)-float(back)
                    if s_cand<0.:break
                    probe_s=np.linspace(s_cand,min(float(m_station),s_cand+self.cfg.front+.35),6)
                    probe_xy=np.column_stack([np.interp(probe_s,self.arc,self.reference[:,0]),
                                              np.interp(probe_s,self.arc,self.reference[:,1])])
                    d_ring=float(np.min(np.linalg.norm(probe_xy[:,None,:]-up_xy[None,:,:],axis=2)))
                    if d_ring>=req_clear:
                        yield_st=s_cand;break
                nose_st=min(float(m_station),float(yield_st)+self.cfg.front)
                nose_xy=np.array([np.interp(nose_st,self.arc,self.reference[:,0]),
                                  np.interp(nose_st,self.arc,self.reference[:,1])])
                ndseg=np.diff(full_xy,axis=0);nl2=np.maximum(np.sum(ndseg*ndseg,axis=1),1e-9)
                nt=np.clip(np.sum((nose_xy-full_xy[:-1])*ndseg,axis=1)/nl2,0.,1.)
                ni=int(np.argmin(np.linalg.norm(full_xy[:-1]+nt[:,None]*ndseg-nose_xy,axis=1)))
                nose_arc=float(farc[ni]+nt[ni]*math.sqrt(float(nl2[ni])))
                nose_s_rel=min(-1.0,max(-9.0,nose_arc-up_len))
                merges.append(dict(node=node,priority_link=other_id,merge_station=float(m_station),
                    yield_station=float(yield_st),nose_s_rel=float(nose_s_rel),
                    xy=full_xy,arc=farc,yaw=fyaw,merge_arc=up_len,half_width=eff_half))
        self.junction_merges=tuple(merges)

    def _junction_prefix_lead_moving_away(self,selected,objects,tracked):
        """Return lead info if every object at a braking prefix end is a tracked car moving forward along the path."""
        try:
            xy=np.asarray(selected['xy'],float)
            if len(xy)<2 or not tracked:return None
            end=xy[-1];yaw=selected.get('yaw')
            h=float(yaw[-1]) if yaw is not None and len(yaw) else math.atan2(float(xy[-1,1]-xy[-2,1]),float(xy[-1,0]-xy[-2,0]))
            u=np.array([math.cos(h),math.sin(h)])
            def near(ob):
                c=np.asarray(ob['center'],float)[:2];osz=np.asarray(ob.get('size',[4.5,1.9]),float)[:2]
                rel=c-end;reach=.5*float(np.hypot(osz[0],osz[1]))+self.cfg.front+self.obstacle_follow_gap_m+1.
                return float(rel@u)>=-1. and float(np.linalg.norm(rel))<=reach
            movers=[]
            rej=self._lead_reject={}
            for ob in tracked:
                if not near(ob):continue
                vel=np.asarray(ob.get('velocity',[0.,0.]) if ob.get('velocity') is not None else [0.,0.],float)[:2]
                v_along=float(vel@u)
                if v_along<1.:
                    rej.update(why='TRACKED_NOT_MOVING_AWAY',id=ob.get('id'),xy=[round(float(v),1) for v in np.asarray(ob['center'],float)[:2]],
                               size=[round(float(v),1) for v in np.asarray(ob.get('size',[0,0]),float)[:2]],v_along=round(v_along,2));return None
                movers.append((ob,v_along))
            if not movers:rej.update(why='NO_TRACKED_MOVER_AT_PREFIX_END');return None
            for ob in (objects or ()):
                if not near(ob):continue
                c=np.asarray(ob['center'],float)[:2]
                if not any(float(np.linalg.norm(c-np.asarray(m['center'],float)[:2]))<=.5*float(max(np.asarray(m.get('size',[4.5,1.9]),float)[:2]))+1.5
                           for m,_ in movers):
                    rej.update(why='UNMATCHED_OBJECT_AT_PREFIX_END',xy=[round(float(v),1) for v in c],
                               size=[round(float(v),1) for v in np.asarray(ob.get('size',[0,0]),float)[:2]]);return None
            ob,v=max(movers,key=lambda item:item[1])
            return dict(lead_id=ob.get('id'),lead_v_along_mps=round(v,2))
        except Exception:
            return None

    def _apply_junction_rear_yield(self,selected,pose,objects,station,result,*,threat_objects=None):
        if (selected is None or getattr(self.cfg,'highway_mode',False)
                or not self.junction_merges):
            return selected,None
        scan_objs=objects if threat_objects is None else threat_objects
        v_ego=max(0.,float(pose[3]))
        for jm in self.junction_merges:
            m_st=jm['merge_station']
            yield_st=jm.get('yield_station',max(0.,m_st-10.))
            stop_key=(jm['node'],round(m_st,1))
            if station<yield_st-25. or station>m_st+8.:
                self._junction_stop_state.pop(stop_key,None)
            # Only yield while approaching or waiting at the safe yield line; once committed past yield_st + 1.8m
            # at moving speed, complete entry decisively (trajectory_collides & lead governor still guard safety).
            commit_limit=yield_st+(3.0 if v_ego<1.3 else 1.8)
            if not (yield_st-35.<=station<=min(m_st-1.0,commit_limit)):continue
            st=self._junction_stop_state.setdefault(stop_key,{'done':False})
            if yield_st-8.5<=station<=min(m_st-1.0,yield_st+3.0) and v_ego<=.45:
                st['done']=True
            mandatory_stop_pending=not (st['done'] or st.get('follow'))
            d_to_yield=0. if st['done'] else max(0.,yield_st-station)
            t_approach=d_to_yield/max(v_ego,6.0)
            t_ego_clear=t_approach+2.30+(.25 if v_ego<1.0 else .08)
            lxy=jm['xy'];larc=jm['arc'];lyaw=jm['yaw'];marc=jm['merge_arc']
            nose_s=float(jm.get('nose_s_rel',-4.5))
            dseg=np.diff(lxy,axis=0);l2=np.sum(dseg*dseg,axis=1)
            threats=[];leads=[]
            # Time until our car reaches the yield line; a crossing car that clears the
            # conflict zone well before that is a lead to follow, not a threat.
            t_ego_arrive=max(0.,yield_st-station)/max(v_ego,1.)
            for ob in (scan_objs or ()):
                c=np.asarray(ob['center'],float)[:2]
                if float(np.linalg.norm(c-pose[:2]))<1.4:continue
                osz=np.asarray(ob.get('size',[4.5,1.9]),float)[:2]
                max_dim=float(max(osz[0],osz[1]))
                vel=np.asarray(ob.get('velocity',[0.,0.]),float)[:2]
                v_tot=float(np.hypot(vel[0],vel[1]))
                if max_dim>6.2 and v_tot<.25:continue
                t_proj=np.clip(np.sum((c-lxy[:-1])*dseg,axis=1)/np.maximum(l2,1e-9),0.,1.)
                projs=lxy[:-1]+t_proj[:,None]*dseg
                dists=np.linalg.norm(projs-c,axis=1)
                idx=int(np.argmin(dists))
                d_lat=float(dists[idx])
                if d_lat>jm['half_width']+.35:continue
                ob_arc=float(larc[idx]+t_proj[idx]*math.sqrt(float(l2[idx])))
                s_rel=ob_arc-marc
                # Beyond 3.8 m past the merge only lead cars are collected (below).
                if not (-28.<=s_rel<=24.):continue
                hyaw=float(np.interp(ob_arc,larc,lyaw))
                v_along=float(vel[0]*math.cos(hyaw)+vel[1]*math.sin(hyaw))
                half_len=.5*max_dim
                s_rear=s_rel-half_len
                s_front=s_rel+half_len
                if s_rear>nose_s+.45:
                    if s_rear<=nose_s+20. and v_along>=1.:
                        leads.append(dict(id=ob.get('id'),s_rel_m=round(s_rel,2),v_mps=round(v_along,2)))
                    continue
                if v_along>=1. and s_front>=nose_s-1.2:
                    t_clear=max(0.,(nose_s+.45)-s_rear)/v_along
                    if t_clear+.8<=t_ego_arrive:
                        leads.append(dict(id=ob.get('id'),s_rel_m=round(s_rel,2),v_mps=round(v_along,2),t_clear_s=round(t_clear,2)))
                        continue
                moving_on_ring=(v_along>=.45 or (nose_s-1.2<=s_front and s_rear<=nose_s+.45 and v_tot>=.45))
                if not moving_on_ring:continue
                v_rear=max(v_along,.85*v_tot)
                in_conflict=(s_front>=nose_s-1.2 and s_rear<=nose_s+.45)
                d_rear=max(0.,(nose_s-1.2)-s_front)
                t_rear=d_rear/max(v_rear,1.5)
                t_req=t_ego_clear+max(0.,(v_rear-5.8)*.25)
                if in_conflict or (s_front<nose_s-1.2 and t_rear<t_req):
                    threats.append(dict(id=ob.get('id'),s_rel_m=round(s_rel,2),d_lat_m=round(d_lat,2),
                        v_rear_mps=round(v_rear,2),t_rear_s=round(t_rear,2),t_req_s=round(t_req,2)))
            if mandatory_stop_pending and leads and not threats:
                # Follow a car that is entering/clearing ahead instead of a full stop at the line.
                mandatory_stop_pending=False;st['follow']=True
                result['junction_follow_without_stop']=dict(node=jm['node'],ego_station_m=round(station,2),leads=leads)
            if 'end_station' in selected:
                sel_end=float(selected['end_station'])
            else:
                sel_end=station+float(np.linalg.norm(np.diff(selected['xy'],axis=0),axis=1).sum())
            near_hold_m=max(1.5,self.obstacle_follow_gap_m-self.cfg.margin-self.cfg.step-.45)
            merge_prefix_blocked=bool(selected.get('braking_prefix') and v_ego<.35 and (sel_end-station)<=near_hold_m)
            if merge_prefix_blocked and not mandatory_stop_pending and not threats:
                lead=self._junction_prefix_lead_moving_away(selected,objects,scan_objs)
                if lead is None:result['junction_lead_reject']=dict(getattr(self,'_lead_reject',None) or {})
                if lead is not None:
                    # The prefix is cut only by a car driving away ahead of us.
                    # Follow it; finite-prefix braking and the lead governor keep the gap.
                    merge_prefix_blocked=False
                    result['junction_lead_follow']=dict(node=jm['node'],ego_station_m=round(station,2),**lead)
            if mandatory_stop_pending or threats or merge_prefix_blocked:
                result['junction_rear_yield']=dict(node=jm['node'],merge_station_m=round(m_st,2),
                    yield_station_m=round(yield_st,2),ego_station_m=round(station,2),
                    mandatory_stop_pending=mandatory_stop_pending,
                    merge_prefix_blocked=merge_prefix_blocked,threats=threats)
                hold_msg=('JUNCTION_REAR_YIELD: stop at roundabout yield line before merging'
                    if mandatory_stop_pending and not threats
                    else 'JUNCTION_REAR_YIELD: hold at yield line for circulating vehicle')
                approach_msg=('JUNCTION_REAR_YIELD: approach roundabout yield line and stop'
                    if mandatory_stop_pending and not threats
                    else 'JUNCTION_REAR_YIELD: approach yield line and wait for faster rear traffic')
                if st['done'] or station>=yield_st-.8:
                    return None,hold_msg
                xy=selected['xy'];yaw=selected['yaw']
                p_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
                # finite_prefix_speed reserves self.cfg.front before the path end when braking_prefix=False,
                # bringing rear axle smoothly to 0 m/s at yield_st (front bumper at yield_st + self.cfg.front).
                cut_len=max(0.,(yield_st+self.cfg.front)-station)
                if selected.get('braking_prefix') and len(p_arc)>=3 and float(p_arc[-1])<=cut_len-.5:
                    if float(p_arc[-1])<=max(1.2,self.obstacle_follow_gap_m-.6):
                        return None,hold_msg
                    # Keep the yield-line stop reachable while the prefix is short,
                    # so a lengthening prefix cannot switch abruptly to a zero-speed line stop.
                    return dict(selected,junction_stop_cut_m=float(cut_len)),approach_msg
                cut_idx=int(np.searchsorted(p_arc,cut_len,side='right'))
                if cut_idx<3 or cut_len<=self.cfg.front+.25:
                    return None,hold_msg
                trimmed=dict(selected,xy=xy[:cut_idx].copy(),yaw=yaw[:cut_idx].copy(),
                    end_station=station+float(p_arc[cut_idx-1]),window_limited=True,
                    braking_prefix=False,prefix_speed_cap_mps=None,terminal=False,junction_yield_stop=True)
                if self.validate(trimmed,pose,objects)[0]:
                    return trimmed,approach_msg
                return None,hold_msg
        return selected,None

    def avoidance_trigger_distance(self,speed):
        # The original transition/body and nominal stopping policy set the
        # range. A user minimum cannot shorten the available braking space.
        v=abs(float(speed))
        return max(self.avoidance_trigger_min_m,self.cfg.transition+self.cfg.front,
            self.cfg.front+v*self.prefix_reaction+v*v/(2*self.prefix_deceleration))

    def confirm_return(self,eligible,now,scan_key):
        previous=self.return_updated_at;self.return_updated_at=now
        self.return_callback_gap_s=None if previous is None else now-previous
        self.return_confirmation_reason='COLLECTING_FRESH_SCANS'
        if not eligible or not math.isfinite(now) or previous is not None and (now<previous or now-previous>.3):
            self.return_confirmation_reason=('NOT_ELIGIBLE' if not eligible else
                'INVALID_OR_REVERSED_TIME' if not math.isfinite(now) or previous is not None and now<previous
                else 'CALLBACK_GAP')
            self.return_clear_since=None;self.return_scans=0;self.return_scan=None
            if not eligible or not math.isfinite(now):return False
        try:advancing=self.return_scan is None or scan_key>self.return_scan
        except TypeError:advancing=False
        if not advancing:
            self.return_confirmation_reason='DUPLICATE_SCAN' if scan_key==self.return_scan else 'NONADVANCING_SCAN'
            if scan_key!=self.return_scan:self.return_clear_since=None;self.return_scans=0
            return False
        if self.return_clear_since is None:self.return_clear_since=now
        self.return_scan=scan_key;self.return_scans+=1
        ready=now-self.return_clear_since>=.3 and self.return_scans>=3
        if ready:self.return_confirmation_reason='CONFIRMED'
        return ready

    def set_global_geometry_seed(self,seed,expected_context):
        if not self.enable_global_geometry_seed:return False
        try:
            self.pending_global_geometry_seed=dict(xy=np.asarray(seed['xy'],float).copy(),yaw=np.asarray(seed['yaw'],float).copy(),
                context=deepcopy(seed['context']))
            self.global_geometry_seed_context=deepcopy(expected_context)
            return True
        except (ValueError,TypeError,KeyError):
            self.pending_global_geometry_seed=None;self.global_geometry_seed_context=None;return False

    def toll_center_violation(self,xy,pose):
        """Inside the toll plaza only the lane-center reference passes the booth gap."""
        try:
            from morai_common.toll_zone import shared_zone
            zone=shared_zone()
        except Exception:
            return False
        if zone is None:return False
        xy=np.asarray(xy,float)
        if not len(xy):return False
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        start=int(np.argmin(np.linalg.norm(xy-np.asarray(pose[:2],float),axis=1)))
        ahead=np.flatnonzero(arc-arc[start]>=3.)
        sample=ahead[::2]
        mask=(zone.inside_many(xy[sample]) if hasattr(zone,'inside_many') else
              np.array([zone.inside(float(xy[i,0]),float(xy[i,1])) for i in sample],bool))
        points=[xy[i] for i in sample[mask]]
        if not points:return False
        ref=self.reference;near=np.linalg.norm(ref-np.asarray(pose[:2],float),axis=1)<120.
        seg_a=ref[:-1][near[:-1]];seg_v=np.diff(ref,axis=0)[near[:-1]]
        if not len(seg_a):return False
        l2=np.maximum((seg_v*seg_v).sum(1),1e-12)
        def offset(q):
            t=np.clip(((q-seg_a)*seg_v).sum(1)/l2,0,1)
            return float(np.min(np.linalg.norm(seg_a+t[:,None]*seg_v-q,axis=1)))
        own=offset(np.asarray(pose[:2],float))
        worst=max(offset(q) for q in points)
        # Converging toward the center from an existing offset stays allowed.
        return worst>max(.15,own)+.02

    def validate(self,path,pose,objects,*,tracking_entry_limits=None,curvature_limit_m_inv=None):
        if path is None:return False,'NO_PATH'
        if not path.get('global_follow') and self.toll_center_violation(path['xy'],pose):
            return False,'TOLL_CENTER_LOCK'
        xy=path['xy'];yaw=path['yaw'];ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        if len(xy)<3 or not np.isfinite(xy).all() or np.any(ds<1e-5) or ds.max()>1.:return False,'DISCONNECTED_PATH'
        returning=bool(path.get('return_path') or path.get('swept_rejoin') or path.get('priority_return')
            or path.get('global_rejoin') or (path.get('maneuver_connector') or {}).get('global_rejoin'))
        hw_entry=bool(getattr(self.cfg,'highway_mode',False))
        i=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        tracking=bool(path.get('global_follow') or returning or path.get('ordinary_avoidance'))
        entry_distance=(self.cfg.global_entry_distance_m if tracking
            else max(.5,min(1.,self.cfg.global_entry_distance_m)) if hw_entry else .65)
        entry_heading=(self.cfg.global_entry_heading_rad if tracking
            else max(.25,min(.35,self.cfg.global_entry_heading_rad)) if hw_entry else .32)
        if tracking_entry_limits is not None:
            # The merge adapter distinguishes initial admission from tracking
            # an already committed world curve. Only entry limits change;
            # curvature, body, swept occupancy and road checks below are shared.
            entry_distance,entry_heading=tracking_entry_limits
        entry_ok=(np.linalg.norm(xy[i]-pose[:2])<=entry_distance
            and abs(float(wrap(yaw[i]-pose[2])))<=entry_heading)
        limit=(self.cfg.route_curvature_limit
            if (path.get('turn_connector') is not None or path.get('global_follow') or returning)
            else min(self.cfg.max_curvature,self.cfg.route_curvature_limit))
        if curvature_limit_m_inv is not None:
            if not math.isfinite(curvature_limit_m_inv) or curvature_limit_m_inv<=0:return False,'STEERING_LIMIT'
            limit=min(curvature_limit_m_inv,self.cfg.route_curvature_limit)
        if self.cfg.smooth_global_return_enabled and path.get('smooth_return'):limit=curvature_limit(self.cfg)
        if not bounded_curvature(xy,yaw,limit):return False,'STEERING_LIMIT'
        if not entry_ok:
            return False,'ENTRY_MISMATCH'
        tm=getattr(self,'_timing',None)
        if tm is not None:tm['validate_calls']+=1;tc0=time.monotonic()
        if collides(pose[None,:2],pose[None,2],objects,self.cfg):
            if tm is not None:tm['collision_ms']+=(time.monotonic()-tc0)*1000.
            return False,'CURRENT_BODY_OCCUPIED'
        if trajectory_collides(xy,yaw,objects,self.cfg,pose[3]):
            if tm is not None:tm['collision_ms']+=(time.monotonic()-tc0)*1000.
            return False,'FULL_BODY_COLLISION'
        if (path.get('swept_rejoin') and self.max_reference_deviation(xy)>REJOIN_ON_REFERENCE_M
                and trajectory_collides(xy,yaw,objects,
                replace(self.cfg,margin=self.cfg.margin+.5),pose[3])):
            if tm is not None:tm['collision_ms']+=(time.monotonic()-tc0)*1000.
            return False,'REJOIN_TRACKING_MARGIN'
        if tm is not None:
            now_t=time.monotonic();tm['collision_ms']+=(now_t-tc0)*1000.;tr0=now_t
        if self.road is None:return False,'MAPPED_ROAD_UNAVAILABLE'
        if not self.road.contains(vehicle_samples(xy,yaw,self.cfg,0.),yaw):
            if tm is not None:tm['road_ms']+=(time.monotonic()-tr0)*1000.
            return False,'OUTSIDE_MAPPED_ROAD'
        current_body=vehicle_samples(pose[None,:2],pose[None,2],self.cfg,0.)
        tolerance=float(getattr(self.cfg,'current_body_road_tolerance_m',0.) or 0.)
        # The vehicle already occupies this pose: a corner a few cm past the
        # lane polygon at a turn exit is mapped-geometry slack, not a reason to
        # stop. Only the present footprint gets this slack; the path above
        # still passes the strict check.
        if not self.road.contains(current_body,pose[None,2]) and not (
                tolerance>0. and hasattr(self.road,'clearance')
                and float(np.min(self.road.clearance(current_body,pose[None,2])))>=-tolerance):
            if tm is not None:tm['road_ms']+=(time.monotonic()-tr0)*1000.
            return False,'CURRENT_BODY_OUTSIDE_ROAD'
        avoidance=path.get('ordinary_avoidance') or abs(path.get('offset',0.))>.1
        if self.cfg.avoidance_road_margin_m and avoidance and not path.get('global_follow') and not returning:
            # Reserve tracking room on future avoidance geometry, rather than
            # allowing a nominal body to skim the road boundary. The current
            # footprint and the entire curve still pass the physical gate.
            arc=np.r_[0.,np.cumsum(ds)];future=arc>=arc[i]+max(3.,abs(pose[3])*.3)
            buffered=replace(self.cfg,half_width=self.cfg.half_width+self.cfg.avoidance_road_margin_m)
            if future.any() and not self.road.contains(vehicle_samples(xy[future],yaw[future],buffered,0.),yaw[future]):
                if tm is not None:tm['road_ms']+=(time.monotonic()-tr0)*1000.
                return False,'AVOIDANCE_ROAD_TRACKING_MARGIN'
        lane_margin=self.avoidance_lane_only_margin_m
        if (lane_margin is not None and not path.get('global_follow') and hasattr(self.road,'clearance')
                and (avoidance or path.get('maneuver_connector') is not None)):
            # Junction surfaces make a corner drivable for the route itself,
            # not for a detour around a blocker: there the outer curb is.
            # Wherever the detour leaves the route by >0.3 m, the whole body
            # must stay inside lane polygons with tracking margin. Otherwise
            # no detour exists and the vehicle waits behind the blocker.
            off=self.reference_deviations(xy)>.3
            if off.any():
                body=vehicle_samples(xy[off],yaw[off],self.cfg,0.)
                lane=self.road.clearance(body.reshape(-1,1,2),np.repeat(yaw[off],body.shape[1]))
                if float(np.min(lane))<lane_margin:
                    if tm is not None:tm['road_ms']+=(time.monotonic()-tr0)*1000.
                    return False,'AVOIDANCE_OUTSIDE_LANE'
        if tm is not None:tm['road_ms']+=(time.monotonic()-tr0)*1000.
        return True,'VALIDATED'

    def rejoin_objects(self,objects):
        # An occluded blocker must not disappear from the join proof. Retain
        # its last occupied geometry in addition to every current observation.
        return list(objects)+list(self.avoidance_blockers.values())

    def smooth_rejoin(self,pose,objects,station,horizon,now):
        checked=self.rejoin_objects(objects);kept=None
        if self.smooth_return_pending is not None:
            kept=self.committed(pose,objects,station,horizon,path=self.smooth_return_pending)
        if kept is not None:
            arc,_=curvature_samples(kept['xy'],kept['yaw'])
            remaining=float(arc[-1]);reserve=self.cfg.front+pose[3]*self.prefix_reaction+pose[3]**2/(2*self.prefix_deceleration)+10.
            if not kept.get('window_limited')and (remaining>reserve or kept.get('terminal')):
                self.smooth_return_pending=kept
                return kept,dict(valid=True,reason='KEEP_FIXED_SMOOTH_RETURN')
        commitment=kept
        if commitment is None and self.active is not None:
            commitment=self.committed(pose,objects,station,horizon)
        candidates=self.smooth_return_job.poll(self.reference,pose,self.road,self.cfg,station,
            max(horizon,min(60.,self.cfg.maximum_horizon_m)),now,commitment=commitment)
        failures=[];prepare=None
        for candidate in candidates or []:
            valid,why=self.validate(candidate,pose,checked)
            if not valid:failures.append(why);continue
            cap=(self.cfg.cruise_mps if getattr(self.cfg,'highway_mode',False)
                 else return_speed_limit(candidate,pose,self.cfg.cruise_mps,self.cfg,self.prefix_deceleration))
            if pose[3]>cap+.5:
                prepare=max(prepare or 0.,cap);failures.append('PREPARE_RETURN_SPEED');continue
            self.smooth_return_pending=candidate
            return candidate,dict(self.smooth_return_job.audit,valid=True,reason='WORLD_QUINTIC_RETURN',speed_limit_mps=cap)
        if kept is not None:
            self.smooth_return_pending=kept
            return kept,dict(self.smooth_return_job.audit,valid=True,reason='KEEP_RETURN_WHILE_EXTENDING')
        return None,dict(self.smooth_return_job.audit,valid=False,failures=sorted(set(failures)),prepare_speed_mps=prepare)

    def swept_rejoin(self,pose,objects,station,reference,lateral,heading,*,validate=None):
        """Prove the actual diagonal join even if the raw centerline is blocked.

        Raw global overlap and a scalar pass gate are not a collision proof for
        a different curve. Every proposed join still checks current body, all
        occupancy, motion prediction, road and physical curvature limits.
        """
        if self.pending_return is not None:
            kept=self.committed(pose,objects,station,reference['horizon_m'],path=self.pending_return)
            if kept is not None:
                self.pending_return=kept
                return kept,dict(valid=True,reason='REVALIDATED_PENDING_WORLD_JOIN',
                    transition_m=kept['transition_m'],remembered_blockers=len(self.avoidance_blockers))
            # A different curve must collect its own distinct-scan evidence.
            self.pending_return=None
            self.return_clear_since=None;self.return_scans=0;self.return_scan=None
        samples=reference['samples'];positions=reference['xy'];angles=reference['yaw']
        preferred=transition_length(pose[3],lateral,self.cfg.transition)
        high_speed_rejoin=abs(pose[3])>15.
        raw_lengths=((preferred,96.,84.,72.,60.,48.,40.,36.,32.,24.,20.,16.) if high_speed_rejoin
                     else (preferred,max(preferred,20.),16.,20.,24.,32.))
        min_rejoin=max(16.,abs(pose[3])*1.8) if high_speed_rejoin else 0.
        lengths=[L for L in dict.fromkeys(raw_lengths) if L>=min_rejoin or abs(L-preferred)<1e-6]
        slope=math.tan(float(wrap(pose[2]-heading)))
        checked_objects=self.rejoin_objects(objects)
        failures=[]
        highway_mode=bool(getattr(self.cfg,'highway_mode',False))
        rejoin_t0=time.monotonic()
        win_caps=(float(samples[-1]),265.,185.) if highway_mode and float(samples[-1])>270. else (float(samples[-1]),)
        for win_cap in win_caps:
            if highway_mode and time.monotonic()-rejoin_t0>=.05:break
            if win_cap<float(samples[-1])-.5:
                mask_w=samples<=win_cap+1e-6
                if int(np.sum(mask_w))<8:continue
                w_samples,w_pos,w_ang=samples[mask_w],positions[mask_w],angles[mask_w]
            else:
                w_samples,w_pos,w_ang=samples,positions,angles
            for transition in lengths:
                if highway_mode and time.monotonic()-rejoin_t0>=.05:break
                pass_distance=max(0.,float(self.pass_station or station)-station)
                delays=list(dict.fromkeys((0.,max(0.,pass_distance-transition*.5),
                                          max(0.,pass_distance-transition*.75),pass_distance)))
                for delay in delays:
                    if highway_mode and time.monotonic()-rejoin_t0>=.05:break
                    if delay+transition+1.>w_samples[-1]:continue
                    if delay<.5:
                        delay=0.
                        xy=frenet_curve(w_samples,w_pos,w_ang,lateral,slope,0.,transition)
                    else:
                        # Plan the hold AND return before the old finite prefix
                        # expires. The return may begin alongside the blocker only
                        # when its entire diagonal body sweep is proven clear.
                        enter=min(max(4.,abs(pose[3])*1.1),delay*.65);merge=delay+transition
                        curve=BPoly.from_derivatives([0.,enter,delay,merge],
                            [[lateral,slope,0.],[lateral,0.,0.],[lateral,0.,0.],[0.,0.,0.]])
                        offsets=np.where(w_samples<merge,curve(np.minimum(w_samples,merge)),0.)
                        xy=w_pos+offsets[:,None]*np.c_[-np.sin(w_ang),np.cos(w_ang)]
                    xy[0]=pose[:2];xy,yaw,_=resample_curve(xy,self.cfg.step)
                    path=dict(xy=xy,yaw=yaw,offset=0.,end_station=station+float(w_samples[-1]),
                              global_follow=False,swept_rejoin=True,transition_m=float(transition),
                              rejoin_start_station=station+delay,rejoin_end_station=station+delay+transition)
                    if win_cap<float(samples[-1])-.5:
                        path['highway_window_m']=float(w_samples[-1])
                    valid,why=(self.validate if validate is None else validate)(path,pose,checked_objects)
                    if valid:
                        self.pending_return=path
                        return path,dict(valid=True,transition_m=float(transition),
                            return_delay_m=float(delay),remembered_blockers=len(self.avoidance_blockers),
                            reason='FULL_SWEPT_JOIN_VALIDATED')
                    failures.append(why)
        return None,dict(valid=False,reason='NO_VALID_SWEPT_JOIN',failures=sorted(set(failures)))

    def committed(self,pose,objects,station,horizon,*,path=None):
        p=self.active if path is None else path
        if p is None:return None
        if p.get('junction_yield_stop') and any(v.get('done') or v.get('follow') for v in self._junction_stop_state.values()):
            return None
        if p.get('swept_rejoin'):objects=self.rejoin_objects(objects)
        if p.get('maneuver_connector') is not None:
            kept=maneuver_prefix(p['maneuver_connector'],self.reference,self.arc,pose,station,horizon,self.cfg)
            return kept if kept is not None and self.validate(kept,pose,objects)[0] else None
        if p.get('turn_connector') is not None:
            return self.checked_turn_prefix(p['turn_connector'],pose,objects,station,horizon)
        xy=p['xy'];i=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        if len(xy)-i<4:return None
        xy=xy[max(0,i-1):].copy();base_xy=xy.copy();end=p['end_station'];base_end=end;target=min(self.arc[-1],station+horizon)
        # A final fraction of a sample still belongs to the real destination.
        # Extend using the existing lateral offset/tangent, then revalidate the
        # entire connected curve; never snap laterally to the raw goal point.
        if p.get('highway_window_m') and target>station+p['highway_window_m']:
            target=min(target,max(end,station+p['highway_window_m']))
        terminal_tail=target>=self.arc[-1]-.01 and target>end+1e-5
        if target>end+self.cfg.step or terminal_tail:
            s=np.linspace(end,target,int(math.ceil((target-end)/self.cfg.step))+1)[1:]
            tangent=np.gradient(self.reference,axis=0);a=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
            angles=np.interp(s,self.arc,a)
            tail=np.column_stack([np.interp(s,self.arc,self.reference[:,j]) for j in (0,1)])
            tail+=p['offset']*np.column_stack([-np.sin(angles),np.cos(angles)])
            if len(tail) and np.linalg.norm(tail[0]-xy[-1])<1.:xy=np.vstack([xy,tail]);end=target
        # Six metres is a replanning floor, not a reason to discard a checked
        # mission endpoint. The terminal exemption needs both station coverage
        # and a physical endpoint within the existing .5m entry tolerance.
        terminal_remainder=end>=self.arc[-1]-.01 and np.linalg.norm(xy[-1]-self.reference[-1])<=.5
        if np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()<6. and not terminal_remainder:return None
        yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
        kept=dict(p,xy=xy,yaw=yaw,end_station=end,retained=True)
        if self.validate(kept,pose,objects)[0]:return kept
        if len(xy)>len(base_xy) and len(base_xy)>=4:
            base_len=float(np.linalg.norm(np.diff(base_xy,axis=0),axis=1).sum())
            base_term=base_end>=self.arc[-1]-.01 and np.linalg.norm(base_xy[-1]-self.reference[-1])<=.5
            if base_len>=6. or base_term:
                base_yaw=np.unwrap(np.arctan2(np.gradient(base_xy[:,1]),np.gradient(base_xy[:,0])))
                base_kept=dict(p,xy=base_xy,yaw=base_yaw,end_station=base_end,retained=True,
                               window_limited=not base_term)
                if self.validate(base_kept,pose,objects)[0]:return base_kept
        # A distant occupied tail does not invalidate the already selected
        # local approach. Keep only a fully rechecked finite prefix, and only
        # while measured-speed braking fits. Legacy mode also requires the
        # ordinary avoidance range; the gap policy permits a closer low-speed
        # approach. Never mask current-body or prediction-only hits.
        if self.avoidance_distance_enabled and not p.get('global_follow',False):
            prefix,speed,audit=checked_collision_prefix(kept,pose,objects,self.cfg,
                self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,
                allow_prediction=self.obstacle_follow_gap_m>0)
            if (prefix is not None and (self.obstacle_follow_gap_m>0 or audit['first_collision_station_m']>self.avoidance_trigger_distance(pose[3]))
                    and (speed>1e-3 if self.obstacle_follow_gap_m>0 else speed>=abs(pose[3]))
                    and not trajectory_collides(prefix['xy'],prefix['yaw'],objects,
                        replace(self.cfg,cruise_mps=speed),pose[3])):
                prefix['local_approach_validation']=audit
                return prefix
        # Failure to extend a previously checked world curve is a search
        # failure, not proof that its remaining original portion is unsafe.
        # The speed profile below brakes before this finite prefix ends.
        if (self.turn_job is not None or p.get('finite_return_prefix') or p.get('global_follow') or p.get('smooth_return') or p.get('highway_window_m')) and end>base_end:
            yaw=np.unwrap(np.arctan2(np.gradient(base_xy[:,1]),np.gradient(base_xy[:,0])))
            kept=dict(p,xy=base_xy,yaw=yaw,end_station=base_end,retained=True,
                window_limited=not bool(p.get('highway_window_m') and np.linalg.norm(np.diff(base_xy,axis=0),axis=1).sum()>=90.))
            if self.validate(kept,pose,objects)[0]:return kept
        return None

    def checked_turn_prefix(self,connector,pose,objects,station,horizon):
        if not bounded_curvature(connector['xy'],connector['yaw'],self.cfg.route_curvature_limit):
            if self.turn_cache is connector:self.turn_cache=None
            return None
        # Extending a cache is transactional: an unchecked future tail must
        # never overwrite the already checked world curve we may need to keep.
        trial={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in connector.items()}
        path=connector_prefix(trial,self.reference,self.arc,pose,station,horizon,self.cfg)
        if path is not None:
            valid,why=self.validate(path,pose,objects)
            if valid:
                connector.update(trial);path['turn_connector']=connector;return path
            if (why=='FULL_BODY_COLLISION' and self.obstacle_follow_gap_m>0
                    and not getattr(self.cfg,'highway_mode',False)):
                tagged=dict(path,turn_connector=connector)
                prefix,speed,_=checked_collision_prefix(tagged,pose,objects,self.cfg,
                    self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,allow_prediction=True)
                if prefix is not None and speed>1e-3:
                    connector.update(trial)
                    return dict(prefix,turn_connector=connector,window_limited=True,braking_prefix=True)
        if self.turn_job is not None or connector.get('geometry_seed'):
            known=max(0.,min(horizon,float(connector['stations'][-1])-station))
            path=connector_prefix(connector,self.reference,self.arc,pose,station,known,self.cfg)
            if path is not None:
                valid,why=self.validate(path,pose,objects)
                if valid:return dict(path,turn_connector=connector,window_limited=True)
                if (why=='FULL_BODY_COLLISION' and self.obstacle_follow_gap_m>0
                        and not getattr(self.cfg,'highway_mode',False)):
                    tagged=dict(path,turn_connector=connector)
                    prefix,speed,_=checked_collision_prefix(tagged,pose,objects,self.cfg,
                        self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,allow_prediction=True)
                    if prefix is not None and speed>1e-3:
                        return dict(prefix,turn_connector=connector,window_limited=True,braking_prefix=True)
        return None

    def reanchor_local_path(self,path,pose,objects):
        if path is None or path.get('global_follow') or path.get('turn_connector') is not None or path.get('maneuver_connector') is not None:
            return None
        offset=float(path.get('offset',0.))
        if abs(offset)<=.1 and not path.get('return_path') and not path.get('swept_rejoin'):
            return None
        station,lateral,heading,_=projection(self.reference,pose)
        max_h=float(getattr(self.cfg,'maximum_horizon_m',450.))
        rem_goal=float(self.arc[-1]-station)
        highway_mode=bool(getattr(self.cfg,'highway_mode',False))
        reanchor_guard=35. if highway_mode else min(max_h,max(self.cfg.transition,18.))
        if abs(offset)>.1 and rem_goal<=reanchor_guard+.01:
            return None
        raw_tan=np.unwrap(np.arctan2(np.gradient(self.reference[:,1]),np.gradient(self.reference[:,0])))
        if highway_mode:
            s_lo=np.maximum(0.,self.arc-3.5);s_hi=np.minimum(self.arc[-1],self.arc+3.5)
            d_ref=np.column_stack([np.interp(s_hi,self.arc,self.reference[:,j])-np.interp(s_lo,self.arc,self.reference[:,j]) for j in (0,1)])
            tangent=np.unwrap(np.where(np.linalg.norm(d_ref,axis=1)>1e-4,np.arctan2(d_ref[:,1],d_ref[:,0]),raw_tan))
        else:
            tangent=raw_tan
        base_tr=float(path.get('transition_m') or self.cfg.transition)
        windows=[float(path['highway_window_m'])] if path.get('highway_window_m') else []
        windows.extend([max_h,310.,265.,195.,140.] if highway_mode else [max_h])
        seen_w=set()
        for win in windows:
            cand_len=min(float(win),rem_goal)
            w_key=round(cand_len,1)
            if cand_len<8. or w_key in seen_w:continue
            seen_w.add(w_key)
            c_samples=np.r_[np.arange(0.,cand_len,self.cfg.step),cand_len]
            c_pos=np.column_stack([np.interp(station+c_samples,self.arc,self.reference[:,j]) for j in (0,1)])
            c_ang=np.interp(station+c_samples,self.arc,tangent)
            ref_k=float(np.gradient(c_ang,c_samples)[0])
            slope=math.tan(float(wrap(pose[2]-heading)))*(1-ref_k*lateral)
            for tr in (base_tr,88.,68.,52.,36.,24.):
                tr_use=min(float(tr),cand_len-4.)
                if tr_use<8.:continue
                eff_slope=slope
                if highway_mode and abs(offset-lateral)>.2 and slope*(offset-lateral)>0:
                    eff_slope=math.copysign(min(abs(slope),1.5*abs(offset-lateral)/max(tr_use,16.)),slope)
                xy=frenet_curve(c_samples,c_pos,c_ang,lateral,eff_slope,offset,tr_use);xy[0]=pose[:2]
                if abs(offset)<=.1 and rem_goal<=cand_len+.01:xy[-1]=self.reference[-1]
                xy,yaw,_=resample_curve(xy,self.cfg.step)
                cand=dict(path,xy=xy,yaw=yaw,offset=offset,end_station=station+cand_len,transition_m=tr_use,
                          global_follow=abs(offset)<.1 and abs(lateral)<.35,
                          return_path=abs(offset)<.1 and abs(lateral)>=.35)
                if cand_len<min(max_h,rem_goal)-1e-6:cand['highway_window_m']=float(cand_len)
                valid_c,why_c=self.validate(cand,pose,objects)
                if valid_c:return cand
                if (why_c=='FULL_BODY_COLLISION' and self.obstacle_follow_gap_m>0 and not highway_mode):
                    c_pref,c_spd,_=checked_collision_prefix(cand,pose,objects,self.cfg,
                        self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,allow_prediction=True)
                    if c_pref is not None and c_spd>1e-3:
                        return dict(c_pref,window_limited=True,braking_prefix=True,prefix_speed_cap_mps=float(c_spd))
        return None

    def obstacle_end(self,obj,station):
        v=np.diff(self.reference,axis=0);length=np.diff(self.arc);center=np.asarray(obj['center'])[:2]
        t=np.clip(np.sum((center-self.reference[:-1])*v,axis=1)/length**2,0.,1.)
        raw_distance=np.linalg.norm(self.reference[:-1]+t[:,None]*v-center,axis=1)
        max_forward=460. if getattr(self.cfg,'highway_mode',False) else 45.
        distance=np.where((self.arc[:-1]>station-5.)&(self.arc[:-1]<station+max_forward),raw_distance,np.inf)
        if not np.isfinite(distance).any():distance=raw_distance
        i=int(np.argmin(distance));direction=v[i]/length[i];s=self.arc[i]+t[i]*length[i]
        poly=obj.get('polygon')
        radius=float(np.max(np.abs((np.asarray(poly)-center)@direction))) if poly is not None else float(np.linalg.norm(obj['size'][:2]))/2
        return float(s+radius+obj.get('extra_padding',0.)+self.cfg.rear+1.5)

    @staticmethod
    def blocker_identity(obj):
        return ('source',obj['source_id']) if 'source_id' in obj else ('track',obj.get('id'))

    @staticmethod
    def blocker_footprint(obj):
        if obj.get('polygon') is not None:return np.asarray(obj['polygon'],float)
        half=np.asarray(obj['size'],float)[:2]/2.;c,s=math.cos(obj['yaw']),math.sin(obj['yaw'])
        return np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*half@np.array([[c,s],[-s,c]])+np.asarray(obj['center'])[:2]

    @classmethod
    def same_blocker_geometry(cls,old,new):
        # Identity alone is insufficient when a tracker recycles an ID. Only
        # chain overlapping consecutive observed footprints; no extrapolated
        # disappearance or distant replacement can authorize cancellation.
        a,b=cls.blocker_footprint(old),cls.blocker_footprint(new)
        if len(a)<3 or len(b)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():return False
        edges=np.vstack([np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b])
        axes=np.column_stack([-edges[:,1],edges[:,0]]);axes=axes[np.linalg.norm(axes,axis=1)>1e-9]
        if not len(axes):return False
        x,y=a@axes.T,b@axes.T
        return bool(np.all((x.max(axis=0)>=y.min(axis=0))&(y.max(axis=0)>=x.min(axis=0))))

    def cancel_unexecuted_avoidance(self,global_valid,lateral,heading_error,objects,now,scan_key):
        self.unexecuted_status=dict(eligible=False,departed=self.avoidance_departed,
            remembered_blocker_ids=[key[1] for key in self.avoidance_blockers],
            confirmed_scans=self.unexecuted_scans,reason='NO_AVOIDANCE_MEMORY')
        if self.pass_station is None:return False
        previous_update=self.unexecuted_updated_at
        if not math.isfinite(now) or previous_update is not None and now<previous_update:
            self.unexecuted_clear_since=None;self.unexecuted_scans=0
            self.unexecuted_status.update(reason='CONFIRMATION_TIME_INVALID',confirmed_scans=0)
            return False
        self.unexecuted_updated_at=now
        if previous_update is not None and now-previous_update>.3:
            # A paused planner cannot turn three sparse observations into a
            # continuous clear window. Reuse the existing fresh-state bound.
            self.unexecuted_clear_since=None;self.unexecuted_scans=0
            self.unexecuted_status['confirmation_restarted_reason']='CALLBACK_GAP'
        self.avoidance_departed=bool(self.avoidance_departed or abs(lateral)>.35)
        eligible=(not self.avoidance_departed and global_valid and abs(lateral)<.25
                  and abs(float(wrap(heading_error)))<math.radians(8.) and bool(self.avoidance_blockers))
        status=self.unexecuted_status;status.update(eligible=bool(eligible),departed=self.avoidance_departed)
        status['reason']=('ALREADY_DEPARTED' if self.avoidance_departed else 'GLOBAL_NOT_VALID' if not global_valid
                          else 'NOT_ALIGNED' if abs(lateral)>=.25 or abs(float(wrap(heading_error)))>=math.radians(8.)
                          else 'BLOCKER_MEMORY_MISSING' if not self.avoidance_blockers else 'WAIT_STABLE_OBSERVED_CLEAR')
        if not eligible:
            self.unexecuted_clear_since=None;self.unexecuted_scans=0
        if scan_key==self.unexecuted_scan:
            status['confirmed_scans']=self.unexecuted_scans;return False
        self.unexecuted_scan=scan_key
        observed=True
        for key,old in list(self.avoidance_blockers.items()):
            matches=[o for o in objects if self.blocker_identity(o)==key]
            if len(matches)!=1:
                observed=False;continue
            current=matches[0];seen=current.get('last_observed');previous=old.get('last_observed')
            if (not isinstance(seen,(int,float)) or not isinstance(previous,(int,float))
                    or not math.isfinite(seen) or not math.isfinite(previous) or not previous<seen<=now
                    or not self.same_blocker_geometry(old,current)):
                observed=False;continue
            self.avoidance_blockers[key]=deepcopy(current)
        if not eligible or not observed:
            if eligible:status['reason']='BLOCKER_NOT_OBSERVED_OR_NOT_ASSOCIATED'
            self.unexecuted_clear_since=None;self.unexecuted_scans=0;status['confirmed_scans']=0;return False
        if self.unexecuted_clear_since is None:self.unexecuted_clear_since=now
        self.unexecuted_scans+=1
        confirmed=now-self.unexecuted_clear_since>=.3 and self.unexecuted_scans>=3
        status.update(confirmed_scans=self.unexecuted_scans,clear_duration_s=max(0.,now-self.unexecuted_clear_since),
            reason='OBSERVED_CLEAR_CONFIRMED' if confirmed else 'WAIT_STABLE_OBSERVED_CLEAR')
        return confirmed

    def clear_avoidance_memory(self):
        self.avoidance_departed=False;self.avoidance_blockers={}
        self.unexecuted_clear_since=None;self.unexecuted_scan=None;self.unexecuted_scans=0
        self.unexecuted_updated_at=None
        self.smooth_return_pending=None
        if self.smooth_return_job is not None:
            self.smooth_return_job.close();self.smooth_return_job.future=None
            self.smooth_return_job.retry_at=-float('inf')

    def max_reference_deviation(self,xy):
        """Largest distance (m) of path samples from the global reference polyline."""
        if len(self.reference)<2:return float('inf')
        return float(self.reference_deviations(xy).max())

    def reference_deviations(self,xy):
        """Distance (m) of each path sample from the global reference polyline."""
        ref=self.reference
        if len(ref)<2:return np.full(len(xy),float('inf'))
        tree=getattr(self,'_ref_tree',None)
        if tree is None or getattr(self,'_ref_tree_src',None) is not ref:
            from scipy.spatial import cKDTree
            self._ref_tree=tree=cKDTree(ref);self._ref_tree_src=ref
        p=np.asarray(xy,float);_,idx=tree.query(p)
        def seg(i,j):
            a=ref[i];d=ref[j]-a;L=np.maximum((d*d).sum(1),1e-12)
            t=np.clip(((p-a)*d).sum(1)/L,0.,1.);return np.linalg.norm(p-(a+t[:,None]*d),axis=1)
        n=len(ref)-1
        return np.minimum(seg(np.clip(idx-1,0,n),idx),seg(idx,np.clip(idx+1,0,n)))

    def window_speed(self,path,pose,speed,mode,terminal):
        """Planner cap for a finite window; 0 means the plan must stop.

        Plain global follow: the executor re-extends the window along the
        immutable route and applies finite_prefix_speed on the live pose, so
        an aged snapshot end must not cap speed here. Lead-follow prefix: the
        executor re-cuts it on live occupancy, so an exhausted snapshot window
        hands off at a small positive speed instead of blocking.
        """
        if (self.executor_owns_global_window and mode=='FOLLOW_GLOBAL' and not terminal
                and not path.get('braking_prefix') and abs(float(path.get('offset',0.)))<.1):
            return speed
        capped=self.finite_prefix_speed(path,pose,speed)
        if capped>1e-6:return capped
        if (self.executor_owns_follow_prefix and path.get('braking_prefix') and self.obstacle_follow_gap_m>0
                and not terminal and not getattr(self.cfg,'highway_mode',False)):
            return min(speed,FOLLOW_PREFIX_HANDOFF_MPS)
        return 0.

    def executor_curvature_limit(self,status):
        """Curvature limit the executor applies to a path published as status."""
        from .plan_contract import global_reference,smooth_return
        base=status.removesuffix(':BRAKING_PREFIX')
        if self.cfg.smooth_global_return_enabled and smooth_return(status):return curvature_limit(self.cfg)
        if global_reference(status) or base=='RETURN_GLOBAL':return self.cfg.route_curvature_limit
        return min(self.cfg.max_curvature,self.cfg.route_curvature_limit)

    def finite_prefix_speed(self,path,pose,limit):
        speed=self._finite_prefix_speed_core(path,pose,limit)
        cut=path.get('junction_stop_cut_m')
        if cut is None:return speed
        try:
            xy=np.asarray(path['xy'],float);seg=np.diff(xy,axis=0);ln=np.linalg.norm(seg,axis=1)
            arc=np.r_[0.,np.cumsum(ln)];p=np.asarray(pose,float)
            t=np.clip(np.sum((p[:2]-xy[:-1])*seg,axis=1)/np.maximum(ln*ln,1e-9),0.,1.)
            i=int(np.argmin(np.linalg.norm(xy[:-1]+t[:,None]*seg-p[:2],axis=1)))
            ego_arc=float(arc[i]+t[i]*ln[i])
            # Same stop budget as the yield-line trimmed path (front reserve + reaction).
            remaining=float(cut)-ego_arc-self.cfg.front-max(0.,float(p[3]))*self.prefix_reaction
            return min(speed,math.sqrt(2.*self.prefix_deceleration*max(0.,remaining)))
        except (ValueError,IndexError,TypeError):
            return speed

    def _finite_prefix_speed_core(self,path,pose,limit):
        # A collision-truncated endpoint already includes the complete front
        # body and collision margin. Reserve the requested bumper gap only;
        # ordinary finite windows still need their original front reserve.
        reserve=self.cfg.front
        is_follow_prefix=bool(path.get('braking_prefix') and self.obstacle_follow_gap_m>0)
        if is_follow_prefix:
            reserve=max(0.,self.obstacle_follow_gap_m-self.cfg.margin-self.cfg.step-.40)
        # Lane change / return only: a planning window that merely ends (no
        # obstacle, lead vehicle or infeasible-curve cut) may assume 3 m/s²
        # instead of 2 m/s². Reserve and reaction terms are unchanged.
        decel=self.prefix_deceleration
        lane_change=(getattr(self,'mode',None) in ('FOLLOW_LOCAL','RETURN_GLOBAL')
            or path.get('ordinary_avoidance') or path.get('return_path') or path.get('smooth_return'))
        if lane_change and not path.get('braking_prefix') and not path.get('finite_return_prefix'):
            decel=max(decel,LANE_CHANGE_PREFIX_DECEL_MPS2)
        base_spd=finite_prefix_speed_limit(path['xy'],pose,limit,reserve,
            self.prefix_reaction,decel)
        if not is_follow_prefix or getattr(self.cfg,'highway_mode',False):
            return base_spd
        threats=getattr(self,'threat_objects',None)
        if not threats or len(path['xy'])<3:
            return base_spd
        xy=np.asarray(path['xy'],float);pose_arr=np.asarray(pose,float)
        seg=np.diff(xy,axis=0);slen=np.linalg.norm(seg,axis=1)
        if np.any(slen<=1e-6):return base_spd
        tp=np.clip(np.sum((pose_arr[:2]-xy[:-1])*seg,axis=1)/(slen*slen),0.,1.)
        ii=int(np.argmin(np.linalg.norm(xy[:-1]+tp[:,None]*seg-pose_arr[:2],axis=1)))
        remaining=float((1.-tp[ii])*slen[ii]+slen[ii+1:].sum())
        follow_reserve=max(0.,reserve-.25)
        hard_floor=max(0.,follow_reserve-.65)
        if remaining<=hard_floor:
            return base_spd
        end_xy=xy[-1];end_yaw=float(path['yaw'][-1])
        fwd=np.array([math.cos(end_yaw),math.sin(end_yaw)])
        left=np.array([-fwd[1],fwd[0]])
        bumper_xy=end_xy+self.cfg.front*fwd
        max_edge_gap=self.cfg.half_width+self.cfg.margin+self.cfg.step+.85
        lead_v=None
        for tr in threats:
            tc=np.asarray(tr['center'],float)[:2]
            rel=tc-bumper_xy;along=float(rel@fwd);lat_d=abs(float(rel@left))
            tsz=np.asarray(tr.get('size',[4.5,1.9]),float)[:2]
            if along<-1.5 or lat_d>self.cfg.half_width+.5*float(max(tsz[0],tsz[1]))+1.1:
                continue
            poly=tr.get('polygon')
            if poly is not None and len(poly)>=3:
                p_pts=np.asarray(poly,float)[:,:2]
                eseg=np.roll(p_pts,-1,axis=0)-p_pts
                el2=np.maximum(np.sum(eseg*eseg,axis=1),1e-9)
                et=np.clip(np.sum((bumper_xy-p_pts)*eseg,axis=1)/el2,0.,1.)
                d_gap=float(np.min(np.linalg.norm(p_pts+et[:,None]*eseg-bumper_xy,axis=1)))
            else:
                d_gap=max(0.,float(np.linalg.norm(tc-bumper_xy))-.5*float(math.hypot(tsz[0],tsz[1])))
            if d_gap>max_edge_gap:
                continue
            tvel=np.asarray(tr.get('velocity',[0.,0.]),float)[:2]
            va=float(tvel@fwd);vtot=float(np.linalg.norm(tvel))
            if vtot>.5 and va>=.35*vtot:
                va=max(va,.85*vtot)
            if lead_v is None or va<lead_v:
                lead_v=va
        if lead_v is None or lead_v<.5:
            return base_spd
        avail=max(0.,remaining-follow_reserve)
        scale=min(1.,max(0.,(remaining-hard_floor)/max(.15,follow_reserve-hard_floor)))
        v_match=.92*lead_v*scale
        follow_spd=min(float(limit),math.sqrt(v_match*v_match+2.*self.prefix_deceleration*avail))
        return max(base_spd,follow_spd)

    def global_window(self,station,horizon):
        """An immutable route window, independent of advisory lattice slots."""
        if not np.isfinite(self.reference).all() or not np.isfinite(self.arc).all():
            raise ValueError('Nonfinite global reference')
        remaining=float(self.arc[-1]-station);length=min(float(horizon),remaining)
        if not math.isfinite(length) or length<=0. or station<0.:raise ValueError('Invalid global window')
        samples=np.r_[np.arange(0.,length,self.cfg.step),length]
        if len(samples)<3:raise ValueError('Global window too short')
        xy=np.column_stack([np.interp(station+samples,self.arc,self.reference[:,j]) for j in (0,1)])
        # Heading must describe the geometry actually sent to the follower.
        # Interpolated sparse-route tangents can conceal a sharp XY corner.
        xy,yaw,_=resample_curve(xy,self.cfg.step)
        return dict(xy=xy,yaw=yaw,offset=0.,end_station=station+length,global_follow=True,raw_global=True)

    def finite_return_prefix(self,result,pose,objects):
        """Keep a checked local join when only its later global tail is too tight.

        This is restricted to the original zero-offset Frenet candidate after
        passing a remembered blocker. Never crop an obstruction or an entry
        turn failure. The returned finite window retains the local limit and
        the normal stopping-distance bound until an extension is validated.
        """
        ref=result['reference'];station=ref['station'];paths=result['paths']
        if self.pass_station is None or station<self.pass_station or not paths:return None
        source=paths[len(paths)//2]
        if source['obstacle_blocked'] or abs(source['offset_m'])>1e-9 or abs(ref['lateral'])<=.35:return None
        xy=source['xy'];yaw=source['yaw']
        if self.validate(dict(xy=xy,yaw=yaw,global_follow=False),pose,objects)[1]!='STEERING_LIMIT':return None
        # The display flag describes detected occupancy, whereas execution
        # also predicts moving objects. Prove the entire uncropped geometry
        # against the latest objects and mapped road at the physical limit;
        # only the stricter local curvature failure may be deferred.
        if not self.validate(dict(xy=xy,yaw=yaw,global_follow=True),pose,objects)[0]:return None
        transition=min(self.cfg.transition,ref['horizon_m'])
        ref_k=float(np.gradient(ref['yaw'],ref['samples'])[0])
        slope=math.tan(float(wrap(pose[2]-ref['heading'])))*(1-ref_k*ref['lateral'])
        raw=frenet_curve(ref['samples'],ref['xy'],ref['yaw'],ref['lateral'],slope,0.,transition)
        raw[0]=pose[:2]
        generated,generated_yaw,arc=resample_curve(raw,self.cfg.step)
        # Reject held/refined/display replacements: the zero-offset join proof
        # below applies only to this exact current Frenet construction.
        if generated.shape!=xy.shape or not np.allclose(generated,xy,rtol=0.,atol=1e-10):return None
        if not np.allclose(generated_yaw,yaw,rtol=0.,atol=1e-10):return None
        ds=np.diff(arc);limit=min(self.cfg.max_curvature,self.cfg.route_curvature_limit)
        bad=np.r_[np.flatnonzero(np.abs(np.gradient(yaw,arc))>limit),
                  np.flatnonzero(np.abs(np.diff(yaw)/ds)>limit)+1]
        if not len(bad):return None
        end=int(bad.min());join=int(np.searchsorted(ref['samples'],transition))
        raw_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(raw,axis=0),axis=1))]
        if end<3 or join>=len(raw_arc) or arc[end-1]<raw_arc[join]+self.cfg.front+self.cfg.rear:return None
        path=dict(xy=xy[:end].copy(),yaw=yaw[:end].copy(),offset=0.,global_follow=False,
            end_station=station+float(np.interp(arc[end-1],raw_arc,ref['samples'])),
            window_limited=True,finite_return_prefix=True)
        return path if self.validate(path,pose,objects)[0] else None

    def request_controller_curve(self):
        """Ask the geometry worker for a trackable alternative; grant no motion."""
        if not self.turn_settings.enabled or self.turn_job is None:return False
        self.controller_curve_requested=True
        self.turn_cache=None
        return True

    def update(self,result,pose,objects,now,scan_key,*,threat_objects=None):
        pose=np.asarray(pose,float);ref=result['reference'];station=ref['station'];horizon=ref['horizon_m']
        if objects:objects=prepare_static_obstacles(objects)
        if (self.cruise_lane_change_enabled and self.pass_station is None
                and (self.active is None or self.active.get('global_follow',False))):
            allow_cruise_expand=True
            if not getattr(self.cfg,'highway_mode',False):
                v_now=abs(float(pose[3]))
                ahead_mask=(self.arc>=station)&(self.arc<=station+75.)
                turn_ahead=False
                if np.count_nonzero(ahead_mask)>=3:
                    seg_tan=np.unwrap(np.arctan2(np.gradient(self.reference[:,1]),np.gradient(self.reference[:,0])))[ahead_mask]
                    turn_ahead=float(np.ptp(seg_tan))>math.radians(20.)
                if v_now<4.5 or turn_ahead:
                    allow_cruise_expand=False
            if allow_cruise_expand:
                # Slow measured speed after an earlier maneuver must not shrink
                # the next search to a short, sharp lane-change window.
                horizon=max(horizon,min(self.cfg.maximum_horizon_m,
                    transition_length(self.cfg.cruise_mps,6.,self.cfg.transition,
                        lateral_acceleration_mps2=.8)+self.cfg.front+2.))
        station,lateral,heading,_=projection(self.reference,pose,station,forward_window=12.)
        in_junction_zone=bool(not getattr(self.cfg,'highway_mode',False) and self.junction_merges
            and any(jm.get('yield_station',jm['merge_station']-10.)-20.<=station<=jm['merge_station']+65.
                    for jm in self.junction_merges))
        if in_junction_zone and self.pass_station is not None and abs(lateral)<.85:
            self.pass_station=None;self.clear_avoidance_memory()
        if (self.controller_curve_requested and self.turn_cache is not None
                and station>=self.turn_cache['release_station']):
            self.controller_curve_requested=False
        try:
            if not result.get('input_valid',True) or ref.get('source')!='GLOBAL_PATH':raise ValueError('Global input unavailable')
            global_path=self.global_window(station,horizon)
            global_valid,global_reason=self.validate(global_path,pose,objects)
            # Full validation already checked this exact trajectory before any
            # road result or VALIDATED. Reuse that evidence on normal driving;
            # early geometry/entry failures still need their own obstruction
            # check so they cannot become lateral-avoidance requests.
            if global_reason=='FULL_BODY_COLLISION':global_blocked=True
            elif global_reason in ('VALIDATED','MAPPED_ROAD_UNAVAILABLE','OUTSIDE_MAPPED_ROAD','CURRENT_BODY_OUTSIDE_ROAD'):
                global_blocked=False
            else:global_blocked=trajectory_collides(global_path['xy'],global_path['yaw'],objects,self.cfg,pose[3])
        except (ValueError,KeyError,IndexError) as error:
            result['global_path_safety']=dict(blocked=None,execution_valid=False,reason='GLOBAL_REFERENCE_INVALID: '+str(error),
                source='GLOBAL_PATH',evaluated_horizon_m=0.)
            self.mode='STOPPED'
            return dict(path=None,state=self.mode,reason=result['global_path_safety']['reason'],speed_mps=0.,terminal=False)
        result['global_path_safety']=dict(blocked=bool(global_blocked),execution_valid=bool(global_valid),reason=global_reason,
            source='GLOBAL_PATH',evaluated_horizon_m=float(global_path['end_station']-station))
        trigger=self.avoidance_trigger_distance(pose[3])
        result['obstacle_interaction']=dict(enabled=self.avoidance_distance_enabled,trigger_distance_m=trigger,
            decision='NORMAL_GLOBAL' if not global_blocked else 'AVOID_NEAR_OR_UNCERTAIN')
        fallback_approach_prefix=None
        if self.obstacle_follow_gap_m>0 and not getattr(self.cfg,'highway_mode',False):
            approach_lat_lim=max(.48 if in_junction_zone else .25,float(self.cfg.global_entry_distance_m))
            approach_yaw_lim=max(math.radians(22. if in_junction_zone else 8.),float(self.cfg.global_entry_heading_rad))
        else:
            approach_lat_lim=.48 if in_junction_zone else .25
            approach_yaw_lim=math.radians(22. if in_junction_zone else 8.)
        if (self.avoidance_distance_enabled and self.pass_station is None and global_reason=='FULL_BODY_COLLISION'
                and abs(lateral)<approach_lat_lim and abs(float(wrap(pose[2]-heading)))<approach_yaw_lim):
            prefix,speed,evidence=checked_collision_prefix(global_path,pose,objects,self.cfg,
                self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,
                allow_prediction=self.obstacle_follow_gap_m>0)
            result['obstacle_interaction']['approach_validation']=evidence
            if prefix is not None:
                # A braking prefix can request less than cruise. Also check
                # crossing objects at that later arrival time; preserving the
                # original cruise prediction alone is insufficient here.
                capped_clear=(True if self.obstacle_follow_gap_m>0
                    else not trajectory_collides(prefix['xy'],prefix['yaw'],objects,
                        replace(self.cfg,cruise_mps=speed),pose[3]))
                evidence['capped_target_prediction_clear']=bool(capped_clear)
                if not capped_clear:
                    prefix=None
                    result['obstacle_interaction']['approach_rejected_reason']='CROSSING_AT_CAPPED_TARGET'
            if prefix is not None and self.obstacle_follow_gap_m>0 and not getattr(self.cfg,'highway_mode',False) and speed>1e-3:
                fallback_approach_prefix=dict(prefix,window_limited=True,braking_prefix=True,prefix_speed_cap_mps=float(speed))
            approach_allowed=prefix is not None and evidence['first_collision_station_m']>trigger
            result['obstacle_interaction']['approach_allowed']=bool(approach_allowed)
            if approach_allowed and not self.early_avoidance_search_enabled and not in_junction_zone:
                self.active=prefix;self.mode='FOLLOW_GLOBAL'
                result['obstacle_interaction']['decision']='APPROACH_FAR_OBSTACLE'
                result['selected_index']=None
                return dict(path=prefix,state=self.mode,reason='APPROACH_FAR_OBSTACLE: checked global braking prefix before avoidance range',
                    speed_mps=speed,terminal=False)
        # Reuse the shared motion prediction for evidence as well as the gate.
        # A display slot can have a different entry curve and different hits.
        blocker_hits=(trajectory_collision_obstacles(global_path['xy'],global_path['yaw'],objects,self.cfg,pose[3])
            if global_blocked else np.zeros(len(objects),bool))
        global_blockers=[o for o,hit in zip(objects,blocker_hits) if hit]
        if self.cruise_lane_change_enabled and global_blocked:
            present=collision_mask(global_path['xy'],global_path['yaw'],objects,self.cfg)
            hit=np.flatnonzero(present)
            path_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(global_path['xy'],axis=0),axis=1))]
            distance=float(path_arc[hit[0]]) if len(hit) else None
            result['obstacle_interaction'].update(first_occupied_distance_m=distance,
                time_to_occupied_s=(distance/max(abs(pose[3]),.3) if distance is not None else None),
                distance_basis='FULL_BODY_CURRENT_OCCUPANCY_ALONG_GLOBAL',
                dynamic_prediction_blocked_without_present_hit=not bool(len(hit)))
        if self.avoidance_distance_enabled and global_blockers:
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(global_path['xy'],axis=0),axis=1))]
            near=[]
            for obj in global_blockers:
                dynamic=(np.linalg.norm(obj.get('velocity',[0.,0.]))>1e-6 or obj.get('velocity_uncertainty',0.)>0
                    or abs(obj.get('turn_rate',0.))>1e-6)
                if dynamic:
                    near.append(obj);continue
                indices=np.flatnonzero(collision_mask(global_path['xy'],global_path['yaw'],[obj],self.cfg))
                if not len(indices) or arc[indices[0]]<=trigger:near.append(obj)
            # Every object remains in search/validation. Scope only the pass
            # memory to this encounter, rather than every distant detection.
            result['obstacle_interaction']['encounter_blocker_ids']=[o.get('id') for o in near]
            if near or self.pass_station is not None:global_blockers=near
            # If an initial far approach could not be validated, retain the
            # original conservative memory rather than inventing a pass gate.
        canceled=self.cancel_unexecuted_avoidance(global_valid,lateral,pose[2]-heading,objects,now,scan_key)
        result['unexecuted_avoidance']=dict(self.unexecuted_status,canceled=bool(canceled))
        if canceled:
            self.active=None;self.pass_station=None;self.mode='FOLLOW_GLOBAL';self.clear_avoidance_memory()
            self.pending_maneuver=None;self.maneuver_clear_since=None;self.maneuver_clear_scan=None;self.maneuver_clear_scans=0
            self.return_clear_since=None;self.return_scans=0;self.return_scan=None
        paths=result['paths'];center=len(paths)//2
        # Advisory samples may have been generated before the latest state
        # arrived. A new proposal must cover the actual current world window;
        # never relabel an old, shorter curve with a later end station.
        length=min(horizon,float(self.arc[-1]-station))
        samples=np.r_[np.arange(0.,length,self.cfg.step),length]
        highway_mode=bool(getattr(self.cfg,'highway_mode',False))
        positions=np.column_stack([np.interp(station+samples,self.arc,self.reference[:,j]) for j in (0,1)])
        raw_tangent=np.unwrap(np.arctan2(np.gradient(self.reference[:,1]),np.gradient(self.reference[:,0])))
        if highway_mode:
            s_lo=np.maximum(0.,self.arc-3.5);s_hi=np.minimum(self.arc[-1],self.arc+3.5)
            d_ref=np.column_stack([np.interp(s_hi,self.arc,self.reference[:,j])-np.interp(s_lo,self.arc,self.reference[:,j]) for j in (0,1)])
            tangent=np.unwrap(np.where(np.linalg.norm(d_ref,axis=1)>1e-4,np.arctan2(d_ref[:,1],d_ref[:,0]),raw_tangent))
        else:
            tangent=raw_tangent
        angles=np.interp(station+samples,self.arc,tangent)
        current_reference=dict(source='GLOBAL_PATH',samples=samples,xy=positions,yaw=angles,station=station,
            lateral=lateral,heading=heading,horizon_m=length)
        ref_k=float(np.gradient(angles,samples)[0])
        slope=math.tan(float(wrap(pose[2]-heading)))*(1-ref_k*lateral)
        def convert(p,transition_override=None,window_override=None):
            offset=p['offset_m']
            rem_goal=float(self.arc[-1]-station)
            goal_guard=35. if highway_mode else min(horizon,max(self.cfg.transition,18.))
            if abs(offset)>.1 and rem_goal<=goal_guard+.01:return None
            cand_len=length if window_override is None else min(length,float(window_override))
            if cand_len<8.:return None
            if cand_len<length-1e-6:
                c_samples=np.r_[np.arange(0.,cand_len,self.cfg.step),cand_len]
                c_pos=np.column_stack([np.interp(station+c_samples,self.arc,self.reference[:,j]) for j in (0,1)])
                c_ang=np.interp(station+c_samples,self.arc,tangent)
            else:
                c_samples,c_pos,c_ang=samples,positions,angles
            minimum=candidate_transition(self.cfg,offset,self.cfg.transition,p.get('index'))
            if abs(offset-lateral)>.2:
                curv_cap=.78*min(self.cfg.max_curvature,self.cfg.route_curvature_limit)
                curv_min=math.sqrt((10./math.sqrt(3.))*abs(offset-lateral)/max(curv_cap,1e-4))+3.2*abs(slope)/max(curv_cap,1e-4)
                minimum=max(minimum,min(curv_min,max(minimum,cand_len-.5)))
            transition=min(minimum,cand_len)
            if self.smooth_avoidance_enabled and abs(offset-lateral)>.1:
                design_speed=max(abs(pose[3]),self.cfg.cruise_mps) if self.cruise_lane_change_enabled else pose[3]
                transition=transition_length(design_speed,offset-lateral,minimum,
                    lateral_acceleration_mps2=.8 if self.cruise_lane_change_enabled else 1.5)
                if minimum<=cand_len:
                    transition=min(transition,cand_len)
            if transition_override is not None:
                transition = transition_override
            if transition > cand_len:return None
            eff_slope=slope
            if highway_mode and abs(offset-lateral)>.2 and slope*(offset-lateral)>0:
                eff_slope=math.copysign(min(abs(slope),1.5*abs(offset-lateral)/max(transition,16.)),slope)
            xy=frenet_curve(c_samples,c_pos,c_ang,lateral,eff_slope,offset,transition);xy[0]=pose[:2]
            if abs(offset)<=.1 and rem_goal<=cand_len+.01:xy[-1]=self.reference[-1]
            xy,yaw,_=resample_curve(xy,self.cfg.step)
            out_cand=dict(xy=xy,yaw=yaw,offset=offset,end_station=station+cand_len,
                transition_m=transition,global_follow=abs(offset)<.1 and abs(lateral)<.35,
                return_path=abs(offset)<.1 and abs(lateral)>=.35)
            if window_override is not None and cand_len<length-1e-6:
                out_cand['highway_window_m']=float(cand_len)
            return out_cand
        def convert_pass_rejoin(offset,transition,pass_hold_end):
            rejoin_end=pass_hold_end+transition
            if rejoin_end+2.>length or transition<=4.:return None
            u1=np.clip(samples/transition,0.,1.)
            b1=10*u1**3-15*u1**4+6*u1**5
            s_slope=slope*transition*(u1-6*u1**3+8*u1**4-3*u1**5)
            d_enter=lateral+(offset-lateral)*b1+np.where(samples<transition,s_slope,0.)
            u2=np.clip((samples-pass_hold_end)/transition,0.,1.)
            b2=1.-10*u2**3+15*u2**4-6*u2**5
            offsets=np.where(samples<=pass_hold_end,d_enter,offset*b2)
            xy=positions+offsets[:,None]*np.c_[-np.sin(angles),np.cos(angles)]
            xy[0]=pose[:2]
            if float(self.arc[-1]-station)<=length+.01:xy[-1]=self.reference[-1]
            xy,yaw,_=resample_curve(xy,self.cfg.step)
            return dict(xy=xy,yaw=yaw,offset=offset,end_station=station+length,
                transition_m=transition,global_follow=False,return_path=False)
        dead_end_cache={}
        def highway_dead_end(offset):
            if not highway_mode or self.road is None or abs(offset)<=.5:return False
            key=round(float(offset),3)
            if key in dead_end_cache:return dead_end_cache[key]
            probe_end=min(float(self.arc[-1])-5.,station+145.)
            probe_start=min(probe_end,station+max(25.,abs(pose[3])*1.1))
            if probe_end<=probe_start+4.:
                dead_end_cache[key]=False;return False
            s_probe=np.linspace(probe_start,probe_end,max(4,int(math.ceil((probe_end-probe_start)/6.))+1))
            yaw_probe=np.interp(s_probe,self.arc,tangent)
            xy_probe=np.column_stack([np.interp(s_probe,self.arc,self.reference[:,j]) for j in (0,1)])
            xy_probe=xy_probe+offset*np.column_stack([-np.sin(yaw_probe),np.cos(yaw_probe)])
            ok=bool(self.road.contains(vehicle_samples(xy_probe,yaw_probe,self.cfg,0.),yaw_probe))
            dead_end_cache[key]=not ok
            return not ok
        errors={};eligible=[]
        search_t0=time.monotonic()
        search_budget_s=.10 if highway_mode else (.09 if self.cruise_lane_change_enabled else None)
        self._timing=dict(validate_calls=0,collision_ms=0.,road_ms=0.)
        hw_stats=dict(trials=0,budget_hit=False)
        for p in paths:
            p['execution_valid']=False;p['execution_reason']='DETECTED_COLLISION' if p['obstacle_blocked'] else 'NOT_SELECTED'
        def checked(p):
            hw_stats['trials']+=1
            ok,reason=self.validate(p,pose,objects);return p if ok else None,reason
        def budget_expired():
            if search_budget_s is not None and time.monotonic()-search_t0>=search_budget_s:
                hw_stats['budget_hit']=True
                return True
            return False
        def checked_offset(p,_allow_lane_center=True):
            if budget_expired():return None,'SEARCH_TIME_BUDGET'
            if highway_mode and _allow_lane_center and abs(p['offset_m'])>3.6:
                sgn=math.copysign(1.,p['offset_m'])
                for lane_off in (sgn*3.3,sgn*3.5):
                    if budget_expired():break
                    proposal,lc_reason=checked_offset(dict(p,offset_m=lane_off),_allow_lane_center=False)
                    if proposal is not None:return proposal,lc_reason
                return None,'OUTSIDE_MAPPED_ROAD'
            if highway_mode and abs(p['offset_m'])<2.2 and p.get('obstacle_blocked'):
                return None,'FULL_BODY_COLLISION'
            proposal,reason=checked(convert(p))
            if proposal is not None:return proposal,reason
            contact = paths[center].get('first_collision_distance_m')
            limit = min(self.cfg.max_curvature, self.cfg.route_curvature_limit)
            nominal = candidate_transition(self.cfg, p['offset_m'], self.cfg.transition, p.get('index'))
            trials = contact_transition_lengths(p['offset_m'] - lateral, contact, nominal, limit)
            # Additional shapes must be achievable at the actual entry speed.
            speed_floor = transition_length(abs(pose[3]), abs(p['offset_m'] - lateral), .01)
            lengths = {trial for trial in trials if trial >= speed_floor}
            preferred = nominal
            if self.cruise_lane_change_enabled:
                delta = abs(p['offset_m'] - lateral)
                preferred = transition_length(max(abs(pose[3]), self.cfg.cruise_mps), delta, nominal,
                                              lateral_acceleration_mps2=.8)
                close_minimum = candidate_transition(self.cfg, p['offset_m'], 16., p.get('index'))
                lengths.update((transition_length(pose[3], delta, nominal),
                                *( (88., 68., 48.) if highway_mode
                                   else (96., 84., 72., 64., 56., 48., 40., 32., 24., close_minimum) )))
            if highway_mode and abs(p['offset_m'])>=2.4 and reason in ('OUTSIDE_MAPPED_ROAD','AVOIDANCE_ROAD_TRACKING_MARGIN','FULL_BODY_COLLISION'):
                extra_buf=.12 if abs(lateral)>.8 else .18
                min_tr=16. if abs(p['offset_m']-lateral)<1.2 else 24.
                for win in (310.,265.,195.,140.):
                    if budget_expired():break
                    if win>=length-2.:continue
                    for tr in (min(preferred,win-18.),88.,68.,52.):
                        if budget_expired():break
                        if tr>win-10. or tr<min_tr:continue
                        proposal,w_reason=checked(convert(p,tr,window_override=win))
                        if proposal is not None:
                            return proposal,w_reason
                last_end=max((self.obstacle_end(o,station)-station for o in global_blockers),default=(contact or 65.)+12.)
                obs_clear=max((contact or 65.)+18.,last_end+12.)
                for tr in (84.,64.):
                    if budget_expired():break
                    if tr>length*.46 or tr<min_tr:continue
                    hold_end=max(tr+10.,obs_clear)
                    cand_pr=convert_pass_rejoin(p['offset_m'],tr,hold_end)
                    proposal,pr_reason=checked(cand_pr)
                    if proposal is not None and not trajectory_collides(proposal['xy'],proposal['yaw'],objects,
                            replace(self.cfg,margin=self.cfg.margin+extra_buf),pose[3]):
                        return proposal,pr_reason
                return None,reason
            for transition in sorted(lengths, reverse=True):
                if budget_expired():break
                if transition >= preferred or transition > length:
                    continue
                proposal,reason=checked(convert(p,transition))
                if proposal is not None:
                    # Tight curves have larger closed-loop entry error than
                    # cruise-sized transitions. A merely tangent nominal
                    # centerline is not a usable close-obstacle maneuver.
                    if trajectory_collides(proposal['xy'],proposal['yaw'],objects,
                            replace(self.cfg,margin=self.cfg.margin+.75),pose[3]):
                        reason='CLOSE_MANEUVER_TRACKING_MARGIN';continue
                    if transition in trials:
                        proposal['contact_transition'] = True
                    proposal['close_obstacle_transition']=True
                    proposal['tracking_buffer_m']=.75
                    return proposal,reason
            return None,reason
        keep_changed_lane=bool(not highway_mode and self.avoidance_global_replan_enabled and self.active is not None
            and ((self.avoidance_obstacle_end_rejoin_enabled and abs(self.active.get('offset',0.))>.1)
                 or abs(self.active.get('offset',0.))>1.5
                 and (self.avoidance_lane_change_check is None or self.avoidance_lane_change_check(self.active)))
            and not any(self.active.get(k) for k in ('smooth_return','swept_rejoin','maneuver_connector','turn_connector','braking_prefix')))
        central=global_path if global_valid and not keep_changed_lane else None
        # A checked immutable global curve takes precedence. Previously we
        # revalidated a separate display-center curve, only to discard that
        # result immediately. A blocked global likewise cannot use it here.
        if not keep_changed_lane and not global_valid and not global_blocked and paths and not paths[center]['obstacle_blocked']:
            proposal=convert(paths[center]);central,reason=checked(proposal);errors[center]=reason
            if central is None and reason=='STEERING_LIMIT':
                current_paths=list(paths);current_paths[center]=dict(paths[center],xy=proposal['xy'],yaw=proposal['yaw'])
                central=self.finite_return_prefix(dict(result,reference=current_reference,paths=current_paths),pose,objects)
        if (not keep_changed_lane and self.swept_rejoin_enabled and self.pass_station is not None and self.active is not None
                and abs(lateral)>.35 and not self.active.get('swept_rejoin')
                and not (highway_mode and global_blocked and (self.pass_station is None or station<self.pass_station))):
            join,audit=self.swept_rejoin(pose,objects,station,current_reference,lateral,heading)
            result['swept_global_rejoin']=audit
            if join is not None:central=join
        smooth_prepare=None
        if (not keep_changed_lane and not highway_mode and self.smooth_return_job is not None and not global_blocked
                and (abs(lateral)>.25 or self.active is not None and self.active.get('smooth_return')and not global_valid)):
            join,audit=self.smooth_rejoin(pose,objects,station,horizon,now)
            result['smooth_global_return']=audit;smooth_prepare=audit.get('prepare_speed_mps')
            if join is not None:central=join
        # Road-boundary failures also need a constrained connector search.
        # Keeping only an old finite prefix cannot make its future tail valid.
        # Fitted proposals still pass the exact body/road/collision checks.
        needs_geometry_fit=(not global_valid and global_reason in ('STEERING_LIMIT','OUTSIDE_MAPPED_ROAD')) or errors.get(center)=='STEERING_LIMIT'
        ready_turn=None
        if (self.enable_global_geometry_seed and self.pending_global_geometry_seed is not None and self.pass_station is None
                and not global_blocked and not global_valid and global_reason in ('STEERING_LIMIT','ENTRY_MISMATCH','OUTSIDE_MAPPED_ROAD')
                and self.committed(pose,objects,station,horizon) is None):
            connector,seed_reason=build_global_connector(self.pending_global_geometry_seed,self.reference,pose,self.road,self.cfg,
                objects,self.validate,station,horizon,self.global_geometry_seed_context,self.turn_settings.max_deviation_m)
            result['global_geometry_seed']=dict(accepted=False,reason=seed_reason,geometry_only=True)
            if connector is not None:
                ready_turn=self.checked_turn_prefix(connector,pose,objects,station,horizon)
                if ready_turn is not None:
                    self.turn_cache=connector;self.pending_global_geometry_seed=None
                    result['global_geometry_seed']['accepted']=True
        allow_blocked_turn=bool(self.obstacle_follow_gap_m>0 and not highway_mode)
        if self.turn_job is not None and self.turn_settings.enabled and paths and (not global_blocked or allow_blocked_turn):
            # Start fitting before a corner enters the 35m execution window.
            tangent=np.unwrap(np.arctan2(np.gradient(self.reference[:,1]),np.gradient(self.reference[:,0])))
            curvature=np.abs(np.gradient(tangent,self.arc))
            ahead=(self.arc>=station)&(self.arc<=station+horizon+self.turn_settings.preview_extension_m)
            need=self.controller_curve_requested or needs_geometry_fit or bool(np.any(curvature[ahead]>self.cfg.route_curvature_limit))
            if self.turn_cache is not None:
                p=self.checked_turn_prefix(self.turn_cache,pose,objects,station,horizon)
                if (p is not None and p.get('window_limited') and not p.get('braking_prefix')
                        and self.finite_prefix_speed(p,pose,self.cfg.cruise_mps)<=1e-6):
                    # A still-enterable curve can have no usable forward
                    # braking room. It must not pin the cache/release gate and
                    # repeatedly win selection over a newly solved full curve.
                    result['exhausted_turn_cache_retired']=True
                    self.turn_cache=None;ready_turn=None
                elif p is not None:ready_turn=p
                elif self.turn_cache is not None and np.linalg.norm(self.turn_cache['xy'][0]-pose[:2])>2.:self.turn_cache=None
            # Refill before consuming the current usable window. Waiting for
            # window_limited starts a multi-second solve after its braking
            # reserve is already shrinking under the vehicle.
            refill_lead=max(10.,abs(pose[3])*(self.turn_settings.max_solve_s+self.turn_settings.retry_s)+self.cfg.front)
            prefetch=bool(ready_turn is not None and self.turn_cache is not None
                and float(self.turn_cache['stations'][-1])<self.arc[-1]-.01
                and float(self.turn_cache['stations'][-1])-station<horizon+refill_lead)
            if (need and ready_turn is None) or prefetch or (ready_turn is not None and ready_turn.get('window_limited')):
                fitted=self.turn_job.poll(self.reference,pose,self.road,self.cfg,station,horizon,self.turn_settings,now,
                    commitment=self.turn_cache if ready_turn is not None else None)
                result['turn_worker']=dict(self.turn_job.audit,prefetch=prefetch,refill_lead_m=refill_lead)
                if fitted is not None:
                    p=self.checked_turn_prefix(fitted,pose,objects,station,horizon)
                    if p is not None:self.turn_cache=fitted;ready_turn=p
        if (self.mode=='RETURN_GLOBAL' and not global_blocked and (self.pass_station is None or station>=self.pass_station)
                and abs(lateral)<.25 and abs(float(wrap(pose[2]-heading)))<math.radians(8.)
                and (self.active is None or not self.active.get('smooth_return')or global_valid)):
            self.active=None;self.pass_station=None;self.mode='FOLLOW_GLOBAL'
            self.clear_avoidance_memory()
        # A plain old global curve cannot win over this freshly validated
        # global window. Retain full committed-curve validation for avoidance,
        # return and turn connectors, where that evidence actually selects it.
        fixed_world_return=(self.cfg.smooth_global_return_enabled
            and (abs(lateral)>=.25 or abs(float(wrap(pose[2]-heading)))>=math.radians(8.))
            and ((self.active is not None and self.active.get('smooth_return'))
                 or (central is not None and central.get('smooth_return'))))
        plain_global_priority=(not keep_changed_lane and global_valid and not fixed_world_return and not self.controller_curve_requested and self.pass_station is None
            and (self.active is None or self.active.get('turn_connector') is None))
        held=None if plain_global_priority else self.committed(pose,objects,station,horizon)
        switch_path=None
        switch_required=bool(self.immediate_obstructed_path_switch_enabled and not in_junction_zone
            and not plain_global_priority and self.active is not None
            and (held is None or held.get('braking_prefix')))
        if switch_required:
            audit=dict(required=True,attempts=[],accepted=False)
            result['blocked_path_switch']=audit
            if global_valid:
                switch_path=global_path
            else:
                # A truncated old path is only a fallback. Search from the
                # measured pose before accepting its braking speed envelope.
                ranked=sorted((p for p in paths if not highway_mode or abs(p['offset_m'])>.1),key=lambda p:(
                    highway_dead_end(p['offset_m']),
                    bool(p.get('obstacle_blocked')) if highway_mode else False,
                    abs(abs(p['offset_m'])-3.5)>.65 if highway_mode and abs(p['offset_m'])>.1 else False,
                    (.25 if highway_mode and p['offset_m']<0 else 0.)+abs(p['offset_m']-lateral),
                    abs(p['offset_m']),p['index']))
                for candidate in ranked:
                    if budget_expired():break
                    proposal,why=checked_offset(candidate)
                    audit['attempts'].append(dict(index=candidate['index'],reason=why))
                    errors[candidate['index']]=why
                    if proposal is not None:switch_path=proposal;break
            if switch_path is not None:
                audit.update(accepted=True,offset_m=float(switch_path['offset']))
                self.pending_maneuver=None;self.pending_return=None;self.smooth_return_pending=None
        selected=None;reason=None
        passed=self.pass_station is not None and station>=self.pass_station
        if ready_turn is not None and central is None and not global_blocked:
            central=ready_turn  # Existing pass/three-scan return gate still applies.
        return_ready=False
        continuity_return=False
        preparing_return_cap=smooth_prepare
        if self.prioritize_global_return:
            full_join=bool(central is not None and central.get('swept_rejoin',False)
                           and not (highway_mode and global_blocked and not passed))
            eligible=((passed or full_join) and (not global_blocked or full_join) and central is not None
                and (self.active is not None or self.cfg.smooth_global_return_enabled and central.get('smooth_return'))
                # Smooth refills pin the already validated forward prefix.
                # The old return lock must not strand their safe extension.
                and (central.get('smooth_return') or not (held is not None and held.get('priority_return'))))
            monitor=self.external_return_confirmation
            independent=(monitor is not None and eligible and central is not None
                and not central.get('turn_connector') and not central.get('maneuver_connector'))
            external_audit={}
            if independent:
                monitor.offer(self,central,now)
                approved,external_audit=monitor.ready(self,now)
                checked_join=(self.committed(pose,objects,station,horizon,path=approved)
                    if approved is not None else None)
                return_ready=checked_join is not None
                if return_ready:central=checked_join
                elif approved is not None:monitor.clear(self)
            else:
                if monitor is not None:monitor.clear(self)
                return_ready=self.confirm_return(eligible,now,scan_key)
            immediate_return=bool(self.immediate_safe_return_enabled and eligible and full_join)
            if immediate_return:
                # This exact join was fully validated on this update, including
                # remembered blockers and the extra tracking margin. Neither
                # the pass-station gate nor confirmation debounce adds proof.
                return_ready=True
            if (self.continuous_return_enabled and not return_ready and eligible and full_join
                    and self.active is not None):
                # Consensus is a stability preference, not a reason to run a
                # safe finite curve out. This alternative has already passed
                # full present/remembered occupancy, tracking margin, entry,
                # curvature and road checks on the current decoded scan.
                xy=self.active['xy'];d=np.diff(xy,axis=0);lengths=np.linalg.norm(d,axis=1)
                if len(lengths) and np.all(lengths>1e-6):
                    fraction=np.clip(np.sum((pose[:2]-xy[:-1])*d,axis=1)/lengths**2,0.,1.)
                    i=int(np.argmin(np.linalg.norm(xy[:-1]+fraction[:,None]*d-pose[:2],axis=1)))
                    remaining=float((1-fraction[i])*lengths[i]+lengths[i+1:].sum())
                    v=abs(float(pose[3]));reserve=self.cfg.front+v*(self.prefix_reaction+.5)+v*v/(2*self.prefix_deceleration)+2.
                    if remaining<=reserve:
                        return_ready=True;continuity_return=True
            if (not highway_mode and (self.continuous_return_enabled or self.immediate_safe_return_enabled)
                    and return_ready and central is not None and held is not None):
                check_xy=central['xy']
                lat_cap=1.5
                if highway_mode:
                    lat_cap=2.8
                    c_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(check_xy,axis=0),axis=1))]
                    rejoin_span=max(25.,float(central.get('rejoin_end_station',station+80.))-station+6.)
                    cut=int(np.searchsorted(c_arc,rejoin_span))+1
                    if cut>=4:check_xy=check_xy[:min(len(check_xy),cut)]
                entry_cap=local_speed_limit(check_xy,self.cfg.cruise_mps*3.6,
                    deceleration=self.prefix_deceleration,lateral_acceleration=lat_cap,front_buffer=self.cfg.front)/3.6
                if abs(pose[3])>entry_cap+.5:
                    # Brake smoothly on the still-safe committed curve before
                    # entering a tighter join; never demand instantaneous yaw
                    # or speed changes merely to avoid a window-end stop.
                    if not (highway_mode and not passed and global_blocked):
                        preparing_return_cap=entry_cap
                    return_ready=False;continuity_return=False
            result['priority_global_return']=dict(eligible=bool(eligible),confirmed=bool(return_ready),
                confirmed_scans=self.return_scans,passed_blocker=bool(passed),global_blocked=bool(global_blocked),
                connector_valid=central is not None,confirmation_reason=self.return_confirmation_reason,
                callback_gap_s=self.return_callback_gap_s,
                clear_duration_s=None if self.return_clear_since is None else now-self.return_clear_since)
            result['priority_global_return'].update(external_audit,confirmed=bool(return_ready))
            result['priority_global_return']['continuity_return']=bool(continuity_return)
            result['priority_global_return']['immediate_safe_return']=bool(immediate_return and return_ready)
            result['priority_global_return']['preparing_speed_mps']=preparing_return_cap
        continuation=None
        if (self.cfg.avoidance_continuity_enabled and not in_junction_zone and global_blocked and held is not None
                and (held.get('window_limited') or held.get('braking_prefix'))
                and not held.get('swept_rejoin') and held.get('turn_connector') is None
                and held.get('maneuver_connector') is None):
            xy=held['xy'];arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            i=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));remaining=float(arc[-1]-arc[i])
            v=abs(float(pose[3]));reserve=self.cfg.front+v*self.prefix_reaction+v*v/(2*self.prefix_deceleration)+12.
            audit=dict(remaining_m=remaining,refill_distance_m=reserve,attempts=0,accepted=False,failures=[])
            result['avoidance_continuation']=audit
            if remaining<=reserve:
                bound=max(abs(p['offset_m']) for p in paths)
                targets={float(p['offset_m']+d)for p in paths for d in (-.25,0.,.25)
                    if .1<abs(p['offset_m']+d)<=bound}
                targets=sorted(targets,key=lambda x:(abs(x-held['offset']),abs(x),x))
                # Spread bounded probes over callbacks while the still-safe
                # old remainder stays active. Advisory red is not a substitute
                # for checking this freshly constructed entry geometry.
                started=time.monotonic()
                for k in range(min(3,len(targets))):
                    target=targets[self.continuation_cursor%len(targets)];self.continuation_cursor+=1
                    candidate,why=checked_offset(dict(offset_m=target));audit['attempts']+=1
                    if candidate is not None:
                        candidate_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(candidate['xy'],axis=0),axis=1))]
                        near=candidate['xy'][candidate_arc<=2.]
                        agreement=float(np.max(np.min(np.linalg.norm(near[:,None,:]-xy[None,:,:],axis=2),axis=1)))
                        if candidate_arc[-1]>remaining+2. and agreement<=.25:
                            continuation=candidate;audit.update(accepted=True,offset_m=target,forward_m=float(candidate_arc[-1]));break
                        why='NO_CONTINUOUS_FORWARD_GAIN'
                    audit['failures'].append(why)
                    if time.monotonic()-started>=.04:break
        if (not global_blocked and self.pass_station is not None and not self.avoidance_departed
                and abs(lateral)<.30 and (global_valid or ready_turn is not None)):
            if not self.avoidance_blockers:
                self.pass_station=None;self.clear_avoidance_memory()
        if switch_path is not None:
            selected=switch_path;self.mode='FOLLOW_LOCAL' if abs(selected['offset'])>.1 else 'FOLLOW_GLOBAL'
            reason='IMMEDIATE_CLEAR_CANDIDATE_SWITCH: blocked path replaced on current scan'
            if selected.get('global_follow'):
                self.pass_station=None;self.clear_avoidance_memory()
        elif keep_changed_lane and held is not None:
            selected=held;self.mode='FOLLOW_LOCAL';reason='KEEP_CHANGED_LANE: waiting for destination reference update'
        elif (global_valid and self.pass_station is None and not fixed_world_return
                and not (self.controller_curve_requested and ready_turn is not None) and not (held is not None and held.get('turn_connector') is not None
                and not held['turn_connector'].get('geometry_seed') and station<held['turn_connector']['release_station'])):
            selected=global_path;self.mode='FOLLOW_GLOBAL';reason='Follow safe immutable global path'
            if canceled:reason='Cancel unexecuted avoidance: original blocker observed clear on stable global path'
        elif (ready_turn is not None and not ready_turn.get('braking_prefix')
                and (self.pass_station is None or (not global_blocked and not self.avoidance_departed and abs(lateral)<.30))
                and (station<ready_turn['turn_connector']['release_station'] or central is None)):
            selected=ready_turn;self.mode='FOLLOW_GLOBAL';reason='Follow asynchronously validated global connector'
        elif (held is not None and held.get('window_limited') and self.pass_station is None
                and central is None and not global_blocked):
            selected=held;self.mode='FOLLOW_GLOBAL';reason='Keep safe finite prefix while fitting next corner'
        elif return_ready:
            selected=dict(central,priority_return=True);self.mode='RETURN_GLOBAL'
            reason=('SWEPT_GLOBAL_RETURN: checked diagonal join on fresh scans'
                    if selected.get('swept_rejoin') else 'PRIORITY_GLOBAL_RETURN: passed blocker and checked full join on fresh scans')
            if continuity_return:reason='CONTINUOUS_GLOBAL_RETURN: fresh full join before finite window expires'
            if immediate_return:reason='IMMEDIATE_SAFE_GLOBAL_RETURN: freshly validated full join'
        elif continuation is not None:
            selected=continuation;self.mode='FOLLOW_LOCAL';reason='Extend checked avoidance before finite window expires'
        elif held is not None and held.get('swept_rejoin'):
            selected=held;self.mode='RETURN_GLOBAL';reason='Keep fully revalidated diagonal global join'
        elif held is not None and held.get('maneuver_connector') is not None:
            selected=held
            returning=held['maneuver_connector'].get('global_rejoin',False) or station>=held['maneuver_connector']['return_start_station']
            self.mode='RETURN_GLOBAL' if returning else 'FOLLOW_LOCAL'
            reason='Keep validated world return connector' if returning else 'Pass blocker on committed local connector'
        elif (held is not None and held.get('turn_connector') is not None and not global_blocked
                and (station<held['turn_connector']['release_station'] or central is None)):
            selected=held;self.mode='RETURN_GLOBAL' if self.pass_station is not None else 'FOLLOW_GLOBAL';reason='Keep curvature-feasible global connector'
        elif self.active is not None and abs(self.active['offset'])>.1:
            if passed and not global_blocked and central is not None:
                if not self.prioritize_global_return:
                    if self.return_clear_since is None:self.return_clear_since=now
                    if scan_key!=self.return_scan:self.return_scans+=1;self.return_scan=scan_key
                if (return_ready if self.prioritize_global_return else now-self.return_clear_since>=.3 and self.return_scans>=3):
                    selected=central;self.mode='RETURN_GLOBAL';reason='Passed blocker; safe full global connector confirmed'
            elif not (self.prioritize_global_return and central is not None and central.get('swept_rejoin')):
                self.return_clear_since=None;self.return_scans=0;self.return_scan=None
            if selected is None and held is not None and not held.get('braking_prefix'):
                selected=held;self.mode='FOLLOW_LOCAL';reason='Keep safe committed world curve'
        elif self.active is not None and self.pass_station is not None and held is not None and not global_blocked:
            selected=held;self.mode='RETURN_GLOBAL' if passed else 'FOLLOW_LOCAL';reason='Keep validated return curve until aligned'
        elif held is not None and self.pass_station is None and not global_blocked and abs(held['offset'])<.1:
            selected=held;self.mode='FOLLOW_GLOBAL';reason='Keep safe global world curve during recalculation'
        elif central is not None and (self.pass_station is None or passed):
            selected=central;self.mode='FOLLOW_GLOBAL';reason='Follow global-based central local path'
        if selected is None and not in_junction_zone:
            ranked=sorted((p for p in paths if global_blocked and abs(p['offset_m'])>.1
                           and (self.smooth_avoidance_enabled or not p['obstacle_blocked'])),key=lambda p:(
                highway_dead_end(p['offset_m']),
                bool(p.get('obstacle_blocked')) if highway_mode else False,
                abs(abs(p['offset_m'])-3.5)>.65 if highway_mode else False,
                abs(p['offset_m'])+.4*abs(p['offset_m']-(self.active['offset'] if self.active else 0.))
                +(.25 if highway_mode and p['offset_m']<0 else 0.),p['index']))
            if self.active is not None and abs(self.active['offset'])>.1:
                same=[p for p in ranked if p['offset_m']*self.active['offset']>0]
                same_ids={p['index'] for p in same}
                ranked=same+[p for p in ranked if p['index'] not in same_ids]
            for p in ([] if self.pending_maneuver is not None else ranked):
                if budget_expired():break
                candidate,why=checked_offset(p);errors[p['index']]=why
                if candidate is not None:selected=candidate;break
            if selected is None and not highway_mode and not budget_expired() and self.pending_maneuver is None and global_blocked:
                # Reuse existing bounded refinement if a 1.3m display grid
                # misses a narrow valid band. Every refined curve is rechecked.
                cfg=replace(self.cfg,horizon=horizon,offsets=tuple(p['offset_m'] for p in paths))
                if self.smooth_avoidance_enabled:
                    # Rebuild refined curves with the SAME speed-aware shape;
                    # old fixed-16m collision flags cannot veto a different one.
                    bound=max(abs(p['offset_m']) for p in paths)
                    if highway_mode:
                        targets={x for x in (3.5,3.25,3.0,2.75,-3.0,-3.25,-3.5) if abs(x)<=bound}
                    else:
                        targets={float(p['offset_m']+d) for p in paths for d in (-.5,-.25,0.,.25,.5)
                                 if .1<abs(p['offset_m']+d)<=bound}
                    options=[dict(offset=x) for x in sorted(targets,
                        key=lambda x:(highway_dead_end(x),abs(x)+(.02 if highway_mode and x<0 else 0.),x))]
                else:
                    trial=plan(self.reference,pose,objects,self.road,cfg,station,road_clearance=0.)
                    options=sorted((p for p in trial['paths'] if p['valid']),key=lambda p:abs(p['offset']))
                for p in options:
                    if abs(p['offset'])<=.1:continue
                    candidate=(checked_offset(dict(offset_m=p['offset']))[0]
                        if self.smooth_avoidance_enabled and self.cruise_lane_change_enabled
                        else convert(dict(offset_m=p['offset'])) if self.smooth_avoidance_enabled
                        else dict(p,end_station=station+horizon))
                    if self.validate(candidate,pose,objects)[0]:selected=candidate;break
            if selected is None and not highway_mode and self.maneuver_settings.enabled and (abs(lateral)>.35 or global_blocked):
                # A constant lateral target may leave a tapering lane at the
                # horizon, even though a safe pass-then-return curve exists.
                # Keep the remembered blocker exit when a scan loses the car.
                ends=[self.obstacle_end(o,station) for o in global_blockers]
                pass_at=max([station]+ends+([self.pass_station] if self.pass_station is not None else []))
                connector=self.pending_maneuver
                if connector is not None:
                    candidate=maneuver_prefix(connector,self.reference,self.arc,pose,station,horizon,self.cfg)
                    if (connector['return_start_station']+1e-6<pass_at or candidate is None
                            or not self.validate(candidate,pose,objects)[0]):
                        connector=None;self.pending_maneuver=None;self.maneuver_clear_since=None;self.maneuver_clear_scan=None;self.maneuver_clear_scans=0
                if connector is None:
                    connector=fit_maneuver(self.reference,pose,objects,self.road,self.cfg,station,horizon,pass_at,
                                           self.maneuver_settings,validate=self.validate)
                    if connector is not None:
                        connector['global_rejoin']=not global_blocked
                        self.pending_maneuver=connector;self.maneuver_clear_since=None;self.maneuver_clear_scan=None;self.maneuver_clear_scans=0
                        if pass_at>station:self.pass_station=pass_at
                if connector is not None:
                    candidate=maneuver_prefix(connector,self.reference,self.arc,pose,station,horizon,self.cfg)
                    # Check the entire stored join, including a portion beyond
                    # the 35m display horizon, on distinct fresh observations.
                    full=dict(xy=connector['xy'],yaw=connector['yaw'],global_follow=False)
                    i=int(np.argmin(np.linalg.norm(full['xy']-pose[:2],axis=1)));begin=max(0,i-1)
                    full=dict(xy=full['xy'][begin:],yaw=full['yaw'][begin:],global_follow=False)
                    if candidate is not None and self.validate(full,pose,objects)[0]:
                        if self.maneuver_clear_since is None:self.maneuver_clear_since=now
                        if scan_key!=self.maneuver_clear_scan:self.maneuver_clear_scan=scan_key;self.maneuver_clear_scans+=1
                        if (self.immediate_safe_return_enabled
                                or (now-self.maneuver_clear_since>=.3 and self.maneuver_clear_scans>=3)):
                            selected=candidate;self.pending_maneuver=None
                        elif held is not None:
                            selected=held;reason='Keep current path while confirming return connector'
                        else:reason='RETURN_PATH_CONFIRMATION: need 0.3s and 3 distinct safe scans'
                    else:
                        self.pending_maneuver=None;self.maneuver_clear_since=None;self.maneuver_clear_scan=None;self.maneuver_clear_scans=0
            if selected is not None:
                self.mode='FOLLOW_LOCAL' if abs(selected['offset'])>.1 else 'RETURN_GLOBAL' if self.pass_station else 'FOLLOW_GLOBAL'
                reason='Select safe non-red candidate with smallest global deviation'
                if selected.get('turn_connector') is not None:reason='Follow curvature-feasible global connector'
                if selected.get('maneuver_connector') is not None:reason='Select checked pass-then-return connector before lane taper'
        if (selected is None and (self.pass_station is None or passed) and self.turn_settings.enabled and paths
                and (not global_blocked or (in_junction_zone and allow_blocked_turn)) and needs_geometry_fit):
            if (self.turn_job is None or in_junction_zone) and self.turn_cache is None and now-self.turn_attempt>=self.turn_settings.retry_s:
                self.turn_attempt=now
                started=time.monotonic()
                self.turn_cache=fit_turn(self.reference,pose,self.road,self.cfg,station,horizon,self.turn_settings)
                self.turn_attempt=now+time.monotonic()-started
            if self.turn_cache is not None:
                candidate=self.checked_turn_prefix(self.turn_cache,pose,objects,station,horizon)
                if candidate is not None:
                    selected=candidate
                    self.mode='RETURN_GLOBAL' if self.pass_station else 'FOLLOW_GLOBAL'
                    reason=('BRAKING_PREFIX: approach along validated turn connector before distant obstacle'
                        if candidate.get('braking_prefix') else 'Follow curvature-feasible global connector')
                elif self.turn_cache is not None and np.linalg.norm(self.turn_cache['xy'][0]-pose[:2])>2.:self.turn_cache=None
        if (selected is None and ready_turn is not None and ready_turn.get('braking_prefix')
                and self.pass_station is None and not highway_mode):
            selected=ready_turn;self.mode='FOLLOW_GLOBAL'
            reason='BRAKING_PREFIX: approach along validated turn connector before distant obstacle'
        if (selected is None and fallback_approach_prefix is not None
                and self.pass_station is None and not highway_mode):
            selected=fallback_approach_prefix;self.mode='FOLLOW_GLOBAL'
            reason='BRAKING_PREFIX: approach along checked global prefix before obstacle'
        if (selected is None and self.pass_station is None and self.obstacle_follow_gap_m>0
                and not highway_mode and paths):
            local_trials=[paths[center]] if in_junction_zone else sorted(paths,
                key=lambda p:(abs(p['offset_m'])>.1,abs(p['offset_m']-lateral),abs(p['offset_m']),p['index']))[:3]
            for lp in local_trials:
                lcand=convert(lp)
                if self.validate(lcand,pose,objects)[1]=='FULL_BODY_COLLISION':
                    lpref,lspd,_=checked_collision_prefix(lcand,pose,objects,self.cfg,
                        self.validate,self.finite_prefix_speed,self.cfg.cruise_mps,allow_prediction=True)
                    if lpref is not None and lspd>1e-3:
                        selected=dict(lpref,window_limited=True,braking_prefix=True,prefix_speed_cap_mps=float(lspd))
                        self.mode='FOLLOW_LOCAL' if abs(selected.get('offset',0.))>.1 else 'FOLLOW_GLOBAL'
                        reason='BRAKING_PREFIX: follow behind lead vehicle on checked local path'
                        break
        if (selected is None and global_blocked and held is not None
                and paths and not all(p['obstacle_blocked'] for p in paths)):
            # A previously checked remainder is useful braking space,
            # never evidence that an obstacle has been avoided. Search real
            # lateral alternatives first and retain only its finite endpoint.
            selected=dict(held,window_limited=True,braking_prefix=True)
            self.mode='FOLLOW_LOCAL' if abs(held.get('offset',0.))>.1 else 'FOLLOW_GLOBAL'
            reason='BRAKING_PREFIX: keep checked remainder while searching safe avoidance'
        if selected is None and in_junction_zone and self.pass_station is None:
            for jm in self.junction_merges:
                yield_st=jm.get('yield_station',max(0.,jm['merge_station']-10.))
                stop_key=(jm['node'],round(jm['merge_station'],1))
                if any(self._junction_stop_state.get(stop_key,{}).get(k,False) for k in ('done','follow')):continue
                if not (yield_st-35.<=station<yield_st-.8):continue
                base_cand=(connector_prefix(self.turn_cache,self.reference,self.arc,pose,station,horizon,self.cfg)
                    if self.turn_cache is not None else None) or global_path
                b_xy=base_cand['xy'];b_yaw=base_cand['yaw']
                p_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(b_xy,axis=0),axis=1))]
                cut_len=max(0.,(yield_st+self.cfg.front)-station)
                cut_idx=int(np.searchsorted(p_arc,cut_len,side='right'))
                if cut_idx>=3 and cut_len>self.cfg.front+.25:
                    stop_cand=dict(base_cand,xy=b_xy[:cut_idx].copy(),yaw=b_yaw[:cut_idx].copy(),
                        end_station=station+float(p_arc[cut_idx-1]),window_limited=True,
                        braking_prefix=False,prefix_speed_cap_mps=None,terminal=False,junction_yield_stop=True)
                    if self.validate(stop_cand,pose,objects)[0]:
                        selected=stop_cand;self.mode='FOLLOW_GLOBAL'
                        reason='JUNCTION_REAR_YIELD: approach roundabout yield line and stop'
                        break
        result['highway_search_timing']=dict(trials=hw_stats['trials'],
            validate_calls=self._timing['validate_calls'],
            collision_ms=round(self._timing['collision_ms'],2),
            road_ms=round(self._timing['road_ms'],2),
            budget_hit=hw_stats['budget_hit'],
            elapsed_ms=round((time.monotonic()-search_t0)*1000.,2))
        self._timing=None
        for p in paths:
            if p['index'] in errors:p['execution_reason']=errors[p['index']];p['execution_valid']=errors[p['index']]=='VALIDATED'
        if selected is None:
            self.mode='STOPPED'
            if reason is None:
                if global_blocked and all(p['obstacle_blocked'] for p in paths):reason='ALL_CANDIDATES_OBSTRUCTED'
                else:reason='NO_EXECUTABLE_PATH: '+','.join(sorted(set(errors.values())|{global_reason}))
            out=dict(path=None,state=self.mode,reason=reason,speed_mps=0.,terminal=False)
            if reason=='ALL_CANDIDATES_OBSTRUCTED':
                # Diagnostics only: which detections blocked the global path.
                try:out['blockers']=[dict(x=round(float(o['center'][0]),1),y=round(float(o['center'][1]),1),
                        size=[round(float(v),1) for v in o['size'][:2]],source=o.get('source'),id=o.get('id'),
                        speed=round(float(np.linalg.norm(o.get('velocity',(0.,0.))[:2])),1) if o.get('velocity') is not None else None)
                        for o in global_blockers[:6]]
                except Exception:out["blockers"]=None
            return out
        if selected is not None and not highway_mode and self.junction_merges:
            eff_threats=threat_objects if threat_objects is not None else getattr(self,'threat_objects',None)
            yielded,yield_reason=self._apply_junction_rear_yield(selected,pose,objects,station,result,threat_objects=eff_threats)
            if yield_reason is not None:
                if yielded is None:
                    self.mode='STOPPED'
                    return dict(path=None,state=self.mode,reason=yield_reason,speed_mps=0.,terminal=False)
                selected=yielded;reason=yield_reason
        if (global_blocked and not in_junction_zone and not selected.get('braking_prefix')
                and not (reason and reason.startswith('JUNCTION_REAR_YIELD:'))):
            ends=[self.obstacle_end(o,station) for o in global_blockers]
            if self.pass_station is None:self.pass_station=max(ends,default=station+self.cfg.transition)
            elif ends:self.pass_station=max(self.pass_station,max(ends))
            self.avoidance_departed=bool(self.avoidance_departed or abs(lateral)>.35)
            for obj in global_blockers:
                key=self.blocker_identity(obj)
                if key not in self.avoidance_blockers:self.avoidance_blockers[key]=deepcopy(obj)
            if self.mode=='FOLLOW_GLOBAL':self.mode='FOLLOW_LOCAL'
        if selected.get('maneuver_connector',{}).get('global_rejoin'):
            self.mode='RETURN_GLOBAL';reason='Follow checked connector back to clear global path'
        if self.cfg.smooth_global_return_enabled and selected.get('smooth_return'):
            self.mode='RETURN_GLOBAL';reason='Follow fixed smooth world return with curvature speed envelope'
        if not global_blocked and self.pass_station is None and not selected.get('raw_global') and abs(lateral)>.35 and abs(selected['offset'])<.1:
            selected['global_rejoin']=True
            self.mode='RETURN_GLOBAL';reason='Follow checked zero-offset join back to clear global path'
        if selected.get('finite_return_prefix') and not selected.get('braking_prefix'):
            self.mode='RETURN_GLOBAL';reason='Follow checked finite return join before later global corner'
        if selected.get('turn_connector',{}).get('geometry_seed') and not selected.get('braking_prefix'):
            reason='Follow freshly revalidated global geometry seed'
        self.active=selected
        if selected.get('swept_rejoin'):self.pending_return=None
        if self.cruise_lane_change_enabled and abs(selected.get('offset',0.))>.1:
            result['lane_change_profile']=dict(transition_m=selected.get('transition_m'),
                close_obstacle_transition=bool(selected.get('close_obstacle_transition')),
                cruise_design_mps=self.cfg.cruise_mps,
                obstacle_distance_m=result['obstacle_interaction'].get('first_occupied_distance_m'))
        # The actual held/refined trajectory replaces its display slot. Blue
        # always denotes this checked trajectory, never a separate stale path.
        result['selected_index']=None
        if paths and not selected.get('braking_prefix'):
            index=int(np.argmin([abs(p['offset_m']-selected['offset']) for p in paths]))
            for p in paths:p['state']='RED' if p['obstacle_blocked'] else 'YELLOW'
            selected_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(selected['xy'],axis=0),axis=1))]
            visual=dict(paths[index],xy=selected['xy'],yaw=selected['yaw'],offset_m=selected['offset'],valid=True,geometry_valid=True,
                transition_m=selected.get('transition_m',paths[index].get('transition_m')),
                curvature_max=float(np.max(np.abs(np.gradient(selected['yaw'],selected_arc)))),
                obstacle_blocked=False,blocking_obstacle_ids=[],first_collision_distance_m=None,reasons=[],execution_valid=True,execution_reason='VALIDATED_ACTIVE_PATH')
            # Stage2 blue denotes the chosen, fully checked execution curve,
            # whether it follows global, avoids, or returns. Yellow is unselected.
            visual['state']='BLUE'
            paths[index]=visual;result['selected_index']=index
        if selected.get('turn_connector') is not None:
            result['turn_connector']=dict(max_deviation_m=selected['turn_connector']['max_deviation_m'],
                                          physical_curvature_limit=self.cfg.route_curvature_limit,kind=selected['turn_connector'].get('kind','lateral_spline'))
        if selected.get('maneuver_connector') is not None:
            c=selected['maneuver_connector']
            result['maneuver_connector']=dict(kind=c['kind'],return_start_station=c['return_start_station'],
                release_station=c['release_station'],pass_station=c['pass_station'],min_road_clearance_m=c['min_road_clearance_m'])
        if self.turn_job is not None:
            result['async_turn_fit']=dict(pending=self.turn_job.future is not None and not self.turn_job.future.done(),
                cached=self.turn_cache is not None,window_limited=bool(selected.get('window_limited')),last_error=self.turn_job.error)
        terminal=bool(self.arc[-1]-station<=horizon+.01 and selected['end_station']>=self.arc[-1]-.01)
        if selected.get('smooth_return')and selected.get('terminal'):
            terminal=bool(selected['end_station']>=self.arc[-1]-.01
                and np.linalg.norm(selected['xy'][-1]-self.reference[-1])<1e-5)
        cruise=self.cfg.cruise_mps*3.6
        if not self.fixed_cruise_speed and self.mode!='FOLLOW_GLOBAL':cruise=min(cruise,self.maneuver_speed_kmh)
        speed=route_speed_limit(selected['xy'],cruise,terminal,
            front_buffer=self.cfg.front if selected.get('turn_connector') is not None else 0.,
            fixed_cruise_speed=self.fixed_cruise_speed)/3.6
        if selected.get('contact_transition'):
            _, curvature = curvature_samples(selected['xy'], selected['yaw'])
            lat_cap = 2.8 if highway_mode else 1.5
            speed = min(speed, math.sqrt(lat_cap / max(float(np.max(np.abs(curvature))), 1e-6)))
        if self.fixed_cruise_speed and terminal:
            # Cropping retains one point behind the vehicle. Only distance
            # ahead of the measured pose is available to stop at the real goal.
            speed=finite_prefix_speed_limit(selected['xy'],pose,speed,0.,0.,self.prefix_deceleration)
        if selected.get('window_limited') and not (self.fixed_cruise_speed and terminal):
            # Same 2m/s² braking model as the speed envelope. Reserve the
            # configured front length and one sensor/reaction interval before
            # an unextended path ends; this cannot raise any speed limit.
            speed=self.window_speed(selected,pose,speed,self.mode,terminal)
            if selected.get('prefix_speed_cap_mps') is not None:
                speed=min(speed,float(selected['prefix_speed_cap_mps']))
            if speed<=1e-6:
                return dict(path=None,state='STOPPED',reason='FINITE_PATH_BRAKING_LIMIT',speed_mps=0.,terminal=False)
        if preparing_return_cap is not None:speed=min(speed,preparing_return_cap)
        if self.cfg.smooth_global_return_enabled and selected.get('smooth_return') and not highway_mode:
            speed=min(speed,return_speed_limit(selected,pose,self.cfg.cruise_mps,self.cfg,self.prefix_deceleration))
        return dict(path=selected,state=self.mode,reason=reason,speed_mps=float(speed),terminal=terminal)
