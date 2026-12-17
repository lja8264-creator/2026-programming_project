"""Find converging same-direction lanes from map topology and route geometry.

Topology locates possible convergence. The global route must also leave its
approach lane toward the downstream corridor; a neighbour joining the route's
continuing lane does not authorize a merge from that lane.
"""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import Line,joined,angle_delta


@dataclass(frozen=True)
class Section:
    key: str
    start_s: float
    end_s: float
    ramp_link: str
    target_link: str
    downstream_route_lane: str
    target: Line
    width: float
    adjacent_distance_m: float
    global_route_evidence: dict | None = None

    def report(self):
        return dict(key=self.key,start_s=self.start_s,end_s=self.end_s,ramp_link=self.ramp_link,
                    target_link=self.target_link,downstream_route_lane=self.downstream_route_lane,
                    target_width_m=self.width,adjacent_distance_m=self.adjacent_distance_m,
                    global_route_evidence=self.global_route_evidence)


class MergeMap:
    def __init__(self,rows,*,max_parallel_distance_m=6.,minimum_parallel_m=25.,
                 preview_m=180.,heading_tolerance_rad=math.radians(25.)):
        self.rows={r['idx']:r for r in rows if not r.get('lazy_init')and not r.get('opp_traffic')}
        self.lines={};self.incoming={};self.outgoing={};self.rejections=[]
        self.max_distance=max_parallel_distance_m;self.minimum_parallel=minimum_parallel_m
        self.preview=preview_m;self.heading_tolerance=heading_tolerance_rad
        self.downstream_preview=preview_m
        for key,row in self.rows.items():
            try:self.lines[key]=Line(row['points'])
            except (ValueError,KeyError):continue
            self.incoming.setdefault(row['to_node_idx'],[]).append(key)
            self.outgoing.setdefault(row['from_node_idx'],[]).append(key)

    def _upstream(self,key):
        chain=[self.rows[key]];seen={key};length=self.lines[key].length
        while length<self.preview+100.:
            row=chain[0];line=self.lines[row['idx']];choices=[]
            for other in self.incoming.get(row['from_node_idx'],[]):
                if other in seen:continue
                p=self.lines[other]
                if np.linalg.norm(p.at(p.length)-line.at(0.))>.75:continue
                error=abs(angle_delta(p.heading(p.length-.01),line.heading(0.)))
                if error<self.heading_tolerance:choices.append((error,other))
            choices.sort()
            if not choices or len(choices)>1 and choices[1][0]-choices[0][0]<math.radians(5.):break
            other=choices[0][1];chain.insert(0,self.rows[other]);seen.add(other);length+=self.lines[other].length
        return chain

    def _route_lane(self,route,end_s):
        if route.length-end_s<1.:raise ValueError('Insufficient route after merge')
        s=min(route.length,end_s+30.);point=route.at(s);heading=route.heading(s);ranked=[]
        for key,line in self.lines.items():
            p=line.project(point)
            if (p.distance<=1.5 and abs(p.height-point[2])<=2.
                    and abs(angle_delta(p.heading,heading))<math.radians(15.)):
                ranked.append((p.distance,key))
        ranked.sort()
        if not ranked or len(ranked)>1 and ranked[1][0]-ranked[0][0]<.25:
            raise ValueError('Ambiguous downstream route lane')
        return ranked[0][1]

    def _downstream(self,key):
        chain=[self.rows[key]];seen={key};length=self.lines[key].length
        while length<self.downstream_preview:
            row=chain[-1];line=self.lines[row['idx']];choices=[]
            for other in self.outgoing.get(row['to_node_idx'],[]):
                if other in seen:continue
                p=self.lines[other]
                if np.linalg.norm(line.at(line.length)-p.at(0.))>.75:continue
                error=abs(angle_delta(line.heading(line.length-.01),p.heading(0.)))
                if error<self.heading_tolerance:choices.append((error,other))
            choices.sort()
            if not choices or len(choices)>1 and choices[1][0]-choices[0][0]<math.radians(5.):break
            other=choices[0][1];chain.append(self.rows[other]);seen.add(other);length+=self.lines[other].length
        return chain

    def _global_route_merge(self,route,start,end,ramp_in,target_in,width):
        """Distinguish the joining lane using the global downstream direction.

        Compare approaches before their common endpoint, where their headings
        have already converged. Medians suppress individual map-point noise.
        Link IDs alone must not turn a continuing global route into a merge.
        """
        span=min(40.,end-start,end)
        ahead=min(8.,route.length-end)
        audit=dict(basis='GLOBAL_ROUTE_LATERAL_CONTINUATION',requires_lateral_merge=False)
        if span<15. or ahead<1.:
            return False,'INSUFFICIENT_GLOBAL_ROUTE_MERGE_EVIDENCE',audit
        origin=route.at(end)[:2]
        direction=route.at(end+ahead)[:2]-origin
        length=float(np.linalg.norm(direction))
        if length<1.:
            return False,'INSUFFICIENT_GLOBAL_ROUTE_MERGE_EVIDENCE',audit
        normal=np.array([-direction[1],direction[0]])/length
        back=np.linspace(10.,span,31)
        planned=np.array([route.at(end-distance)[:2]for distance in back])
        adjacent=np.array([target_in.at(target_in.length-distance)[:2]for distance in back])
        source_distance=float(np.median([ramp_in.project(point).distance for point in planned]))
        target_distance=float(np.median([target_in.project(point).distance for point in planned]))
        route_change=float(np.median(np.abs((planned-origin)@normal)))
        target_change=float(np.median(np.abs((adjacent-origin)@normal)))
        # A curved downstream road can put the two approaches on opposite
        # sides of its tangent. Compare sustained approach turning as well:
        # a joining route bends toward the continuing lane, while that lane's
        # approach stays smoother. Three-metre chords suppress vertex noise.
        approach=np.arange(0.,span+.001,1.)
        route_points=np.array([route.at(end-span+distance)[:2]for distance in approach])
        target_points=np.array([target_in.at(target_in.length-span+distance)[:2]for distance in approach])
        def heading_change(points):
            delta=points[3:]-points[:-3]
            heading=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
            return float(np.degrees(np.abs(np.diff(heading)).sum()))
        route_turn=heading_change(route_points)
        target_turn=heading_change(target_points)
        audit.update(approach_span_m=span,downstream_heading_span_m=ahead,
                     route_source_distance_m=source_distance,route_target_distance_m=target_distance,
                     route_lateral_change_m=route_change,target_lateral_change_m=target_change,
                     route_heading_change_deg=route_turn,target_heading_change_deg=target_turn)
        if source_distance>max(.75,.35*width)or target_distance+.5<source_distance:
            return False,'GLOBAL_ROUTE_DOES_NOT_FOLLOW_SOURCE_LANE',audit
        lateral_transition=route_change-target_change>=max(.5,.2*width)
        curved_transition=target_distance>=.5*width and route_turn-target_turn>=3.
        if route_change<max(.75,.25*width)or not(lateral_transition or curved_transition):
            return False,'GLOBAL_ROUTE_CONTINUES_CURRENT_LANE',audit
        audit['transition_evidence']='LATERAL_DISPLACEMENT'if lateral_transition else 'CURVED_ROUTE_CONVERGENCE'
        audit['requires_lateral_merge']=True
        return True,'GLOBAL_ROUTE_REQUIRES_LATERAL_MERGE',audit

    def sections(self,route,link_ids):
        found=[];cursor=0.;self.rejections=[]
        for ramp_id,out_id in zip(link_ids,link_ids[1:]):
            if ramp_id not in self.lines or out_id not in self.lines:continue
            ramp=self.rows[ramp_id];out=self.rows[out_id];node=ramp['to_node_idx']
            if node!=out['from_node_idx']:continue
            end=route.project(self.lines[ramp_id].at(self.lines[ramp_id].length),previous=cursor,forward=route.length)
            if end.distance>1.5:continue
            cursor=end.station
            candidates=[]
            for other in self.incoming.get(node,[]):
                if other==ramp_id:continue
                a=self.lines[ramp_id];b=self.lines[other]
                if abs(angle_delta(a.heading(a.length-.1),b.heading(b.length-.1)))>self.heading_tolerance:continue
                try:
                    target_in=joined(self._upstream(other));ramp_in=joined(self._upstream(ramp_id))
                    target_out=self.lines[out_id]
                    if abs(angle_delta(b.heading(b.length-.1),target_out.heading(0.)))>self.heading_tolerance:continue
                    target=joined(self._upstream(other)+self._downstream(out_id))
                    width=min(float(self.rows[other]['width_start']),float(self.rows[other]['width_end']))
                    if not 2.5<=width<=5.:continue
                    span=min(self.preview,ramp_in.length,end.station)
                    stations=np.arange(max(0.,ramp_in.length-span),ramp_in.length+.01,1.)
                    near=[];separated=[]
                    for s in stations:
                        point=ramp_in.at(s);p=target_in.project(point)
                        aligned=abs(angle_delta(ramp_in.heading(s),p.heading))<=self.heading_tolerance
                        near.append(aligned and p.distance<=self.max_distance and abs(point[2]-p.height)<=2.)
                        separated.append(p.distance if aligned and 2.5<=p.distance<=self.max_distance else 0.)
                    # A sustained distinct parallel lane must lead all the way
                    # into the shared endpoint. A crossing/brief tangent fails.
                    begin=len(near)-1
                    while begin>0 and near[begin-1]:begin-=1
                    distinct=[v for v in separated[begin:]if v>0.]
                    if len(distinct)<self.minimum_parallel:continue
                    start=max(0.,end.station-(ramp_in.length-stations[begin]))
                    candidates.append((float(np.median(distinct)),other,target,width,start,ramp_in,target_in))
                except (ValueError,KeyError,TypeError):continue
            if not candidates:continue
            candidates.sort(key=lambda x:x[0])
            try:
                if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.5:
                    raise ValueError('Ambiguous immediately adjacent lane')
                distance,key,target,width,start,ramp_in,target_in=candidates[0]
                # Keep the existing adjacency/ambiguity gate before route
                # evidence; rejecting one lane must not select a farther lane.
                required,reason,evidence=self._global_route_merge(route,start,end.station,ramp_in,target_in,width)
                if not required:
                    self.rejections.append(dict(ramp_link=ramp_id,target_link=key,reason=reason,
                                                global_route_evidence=evidence))
                    continue
                downstream=self._route_lane(route,end.station)
                found.append(Section(f'{ramp_id}->{out_id}@{end.station:.2f}',start,end.station,
                                     ramp_id,key,downstream,target,width,distance,evidence))
            except ValueError as e:self.rejections.append(dict(ramp_link=ramp_id,reason=str(e)))
        return sorted(found,key=lambda s:s.start_s)
