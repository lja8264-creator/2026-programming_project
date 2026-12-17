"""Directed MGeo shortest-distance routing with permitted smooth lane changes.

Road vertices retain MGeo geometry. A lane-change edge is generated only for an
explicitly allowed adjacent lane; lazy link endpoint chords are never driven.
Start and goal are virtual vertices on the selected physical lane segments.
"""
import heapq
import json
import math
from pathlib import Path

import numpy as np


def wrap(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi


def smooth_reference(xy):
    """Regularize small polyline sampling kinks without moving mission anchors.

    This is bounded map-reference smoothing, not permission to cut a corner:
    physical road and curvature validation still run before execution.
    """
    if len(xy)<11:return xy
    from scipy.ndimage import gaussian_filter1d
    proposed=gaussian_filter1d(xy,2.,axis=0,mode='nearest',truncate=3.)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    edge=np.clip(np.minimum(s,s[-1]-s)/2.,0.,1.)
    weight=edge*edge*(3.-2.*edge)
    delta=(proposed-xy)*weight[:,None]
    if np.max(np.linalg.norm(delta,axis=1))>.25:return xy
    return xy+delta


class Planner:
    def __init__(self, path, allow_lane_changes=True, lane_change_length=20.0):
        path=Path(path)
        if not math.isfinite(lane_change_length) or lane_change_length<15:
            raise ValueError('Lane-change length must be at least 15m')
        self.nodes={}
        for node in json.loads(path.with_name('node_set.json').read_text()):
            point=np.asarray(node['point'],float)
            if point.shape!=(3,) or not np.isfinite(point).all():
                raise ValueError('Invalid node: '+str(node['idx']))
            if node['idx'] in self.nodes:raise ValueError('Duplicate node ID')
            self.nodes[node['idx']]=node
        self.links={};self.out={key:[] for key in self.nodes}
        self.last_nodes=[];self.last_lane_changes=[];self.last_distance_m=None
        self.lane_change_edges=0;self.allow_lane_changes=allow_lane_changes
        self.lane_change_length=lane_change_length
        raw=json.loads(path.read_text())
        for row in raw:
            # Lazy points are only a chord; physical geometry comes from real lanes.
            if row.get('lazy_init') or len(row['points'])<2:continue
            for endpoint in ('from_node_idx','to_node_idx'):
                if row[endpoint] not in self.nodes:
                    raise ValueError(f"Link {row['idx']} references missing node {row[endpoint]}")
            xyz=np.asarray(row['points'],float)
            if xyz.ndim!=2 or xyz.shape[1]<2 or not np.isfinite(xyz).all():
                raise ValueError('Invalid link coordinates: '+str(row['idx']))
            xy=xyz[:,:2];xy=xy[np.r_[True,np.linalg.norm(np.diff(xy,axis=0),axis=1)>.001]]
            if len(xy)<2:continue
            if row['idx'] in self.links:raise ValueError('Duplicate link ID')
            link=dict(row,xy=xy,arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))])
            self.links[row['idx']]=link;self.out[link['from_node_idx']].append(row['idx'])
        # adjacency: vertex -> (destination, distance, optional curve, destination link, road node)
        self.graph={}
        for key,link in self.links.items():
            for i in range(len(link['xy'])):self.graph[(key,i)]=[]
            for i,length in enumerate(np.diff(link['arc'])):
                self.graph[(key,i)].append(((key,i+1),float(length),None,key,None))
        for key,link in self.links.items():
            end=(key,len(link['xy'])-1)
            for next_key in self.out[link['to_node_idx']]:
                next_link=self.links[next_key]
                gap=float(np.linalg.norm(link['xy'][-1]-next_link['xy'][0]))
                # IDs alone are not enough to bridge a geometric gap.
                if gap<=3.:
                    self.graph[end].append(((next_key,0),gap,None,next_key,link['to_node_idx']))
        if allow_lane_changes:
            self.add_lane_changes()

    @staticmethod
    def project(link, xy):
        a=link['xy'][:-1];v=np.diff(link['xy'],axis=0)
        t=np.clip(np.sum((xy-a)*v,axis=1)/np.sum(v*v,axis=1),0.,1.)
        points=a+t[:,None]*v
        distances=np.linalg.norm(points-xy,axis=1)
        return v,t,points,distances

    def match(self, xy, yaw):
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or not math.isfinite(yaw):
            raise ValueError('Invalid position or heading')
        best=None;nearest=None
        for key,link in self.links.items():
            v,t,points,distances=self.project(link,xy)
            angles=np.abs(wrap(np.arctan2(v[:,1],v[:,0])-yaw))
            j=int(np.argmin(distances))
            if nearest is None or distances[j]<nearest[0]:
                nearest=(float(distances[j]),float(np.degrees(angles[j])))
            eligible=distances.copy();eligible[angles>math.pi/3]=np.inf
            i=int(np.argmin(eligible))
            candidate=(float(eligible[i]),key,i,float(t[i]),points[i])
            if best is None or candidate[0]<best[0]:best=candidate
        if best is None or best[0]>3.:
            detail=(f'; nearest lane: {nearest[0]:.2f}m, heading error {nearest[1]:.1f}deg'
                    if nearest else '; map has no usable lanes')
            raise ValueError('No aligned lane within 3m/60deg'+detail)
        return best

    @staticmethod
    def interpolate(link, station):
        return np.column_stack([np.interp(station,link['arc'],link['xy'][:,i]) for i in (0,1)])

    def add_lane_changes(self):
        for key,source in self.links.items():
            for side in ('left','right'):
                if not source.get(f'can_move_{side}_lane',False):continue
                target_key=source.get(f'{side}_lane_change_dst_link_idx')
                if target_key not in self.links or target_key==key:continue
                target=self.links[target_key]
                # Junction links do not advertise lane changes in this map; also
                # reject opposite-direction/too-far neighbours geometrically.
                stations=np.arange(5.,source['arc'][-1]-self.lane_change_length-5.,5.)
                indices=np.unique(np.searchsorted(source['arc'],stations))
                for i in indices:
                    if i>=len(source['xy'])-1:continue
                    src_s=float(source['arc'][i]);start=source['xy'][i]
                    vectors,t,projected,distances=self.project(target,start)
                    j=int(np.argmin(distances));lateral=float(distances[j])
                    if not 1.5<=lateral<=6.:continue
                    src_vec=source['xy'][i+1]-source['xy'][i]
                    delta=projected[j]-start
                    cross=float(src_vec[0]*delta[1]-src_vec[1]*delta[0])
                    if (side=='left' and cross<=0) or (side=='right' and cross>=0):continue
                    angle=abs(wrap(math.atan2(vectors[j,1],vectors[j,0])-math.atan2(src_vec[1],src_vec[0])))
                    if angle>math.radians(25):continue
                    target_s=target['arc'][j]+t[j]*(target['arc'][j+1]-target['arc'][j])
                    end_index=int(np.searchsorted(target['arc'],target_s+self.lane_change_length))
                    if end_index>=len(target['xy']) or target['arc'][end_index]>target['arc'][-1]-5.:
                        continue
                    length=float(target['arc'][end_index]-target_s)
                    if src_s+length>source['arc'][-1]-5.:continue
                    u=np.linspace(0.,1.,max(51,int(length/.25)+1))
                    src=self.interpolate(source,src_s+u*length)
                    dst=self.interpolate(target,target_s+u*length)
                    separation=np.linalg.norm(dst-src,axis=1)
                    if np.any((separation<1.5)|(separation>6.)):continue
                    weight=10*u**3-15*u**4+6*u**5
                    curve=(1-weight[:,None])*src+weight[:,None]*dst
                    steps=np.diff(curve,axis=0);reference=np.diff(src,axis=0)
                    if np.any(np.sum(steps*reference,axis=1)<=0):continue
                    # Endpoint and tangent continuity are inherited from smoothstep.
                    cost=float(np.linalg.norm(steps,axis=1).sum())
                    self.graph[(key,int(i))].append(((target_key,end_index),cost,curve,target_key,None))
                    self.lane_change_edges+=1

    def route_waypoint(self, start, goal, tolerance_m=5., lane_change_penalty_m=0.):
        """Select a reachable waypoint on the selected lane or its permitted neighbour.

        This is road waypoint selection, not a lane-change shortcut: every
        candidate route still traverses the existing directed graph.
        """
        if not math.isfinite(tolerance_m) or tolerance_m < 0:
            raise ValueError('Invalid waypoint lane tolerance')
        match = self.match(np.asarray(goal[:2]), float(goal[2]))
        # At a junction a short approach link may have no lateral metadata.
        # Walk only nearby, aligned, physically connected link endpoints to
        # reach the adjacent-lane metadata on the next/previous road segment.
        keys = []
        pending = [match[1]]
        visited = set()
        incoming = {}
        for key, link in self.links.items():
            incoming.setdefault(link['to_node_idx'], []).append(key)
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            link = self.links[key]
            vectors, _, _, distances = self.project(link, np.asarray(goal[:2]))
            index = int(np.argmin(distances))
            yaw = math.atan2(vectors[index, 1], vectors[index, 0])
            if key != match[1] and (distances[index] > tolerance_m or
                    abs(wrap(yaw-goal[2])) > math.pi/3):
                continue
            keys.append(key)
            for side in ('left', 'right'):
                neighbour = link.get(f'{side}_lane_change_dst_link_idx')
                if link.get(f'can_move_{side}_lane', False) and neighbour in self.links:
                    pending.append(neighbour)
            for following in self.out[link['to_node_idx']]:
                if np.linalg.norm(link['xy'][-1]-self.links[following]['xy'][0]) <= 3.:
                    pending.append(following)
            for previous in incoming.get(link['from_node_idx'], []):
                if np.linalg.norm(link['xy'][0]-self.links[previous]['xy'][-1]) <= 3.:
                    pending.append(previous)
        options = []
        for key in keys:
            link = self.links[key]
            vectors, fractions, projected, distances = self.project(link, np.asarray(goal[:2]))
            index = int(np.argmin(distances))
            yaw = math.atan2(vectors[index, 1], vectors[index, 0])
            if abs(wrap(yaw-goal[2])) > math.pi/3:
                continue
            if key != match[1] and distances[index] > tolerance_m:
                continue
            target = [float(projected[index, 0]), float(projected[index, 1]), yaw]
            try:
                points, ids = self.route(start, target, lane_change_penalty_m=lane_change_penalty_m)
            except ValueError:
                continue
            cost = self.last_distance_m + 10.*float(distances[index])
            options.append((cost, target, points, ids, list(self.last_nodes),
                            list(self.last_lane_changes), self.last_distance_m))
        if not options:
            raise ValueError('No directed route to waypoint or permitted adjacent lane')
        _, target, points, ids, nodes, changes, distance = min(options, key=lambda item: item[0])
        self.last_nodes = nodes
        self.last_lane_changes = changes
        self.last_distance_m = distance
        return points, ids, target

    def route(self, start, goal, start_link=None, min_lane_change_distance=0., lane_change_penalty_m=0.):
        self.last_nodes=[];self.last_lane_changes=[];self.last_distance_m=None
        if not all(math.isfinite(v) and v>=0 for v in (min_lane_change_distance,lane_change_penalty_m)):
            raise ValueError('Invalid routing policy cost')
        try:
            if start_link is None:s=self.match(np.asarray(start[:2]),float(start[2]))
            else:
                link=self.links[start_link];v,t,points,distance=self.project(link,np.asarray(start[:2]))
                eligible=distance.copy();eligible[np.abs(wrap(np.arctan2(v[:,1],v[:,0])-start[2]))>math.pi/3]=np.inf
                i=int(np.argmin(eligible))
                if eligible[i]>7.:raise ValueError('Requested start lane is not adjacent/aligned')
                s=(float(eligible[i]),start_link,i,float(t[i]),points[i])
        except ValueError as error:raise ValueError('START: '+str(error)) from error
        try:g=self.match(np.asarray(goal[:2]),float(goal[2]))
        except ValueError as error:raise ValueError('GOAL: '+str(error)) from error
        sl,gl=self.links[s[1]],self.links[g[1]]
        ss=sl['arc'][s[2]]+s[3]*(sl['arc'][s[2]+1]-sl['arc'][s[2]])
        gs=gl['arc'][g[2]]+g[3]*(gl['arc'][g[2]+1]-gl['arc'][g[2]])
        source=('__START__',-1);target=('__GOAL__',-1)
        initial=[]
        # Exact endpoint matches retain access to lane-change/junction edges.
        if s[3]<=1e-8:
            initial.append(((s[1],s[2]),0.,None,s[1],None))
        else:
            initial.append(((s[1],s[2]+1),float(sl['arc'][s[2]+1]-ss),None,s[1],None))
        if s[1]==g[1] and s[2]==g[2] and g[3]>=s[3]:
            initial.append((target,float(gs-ss),None,g[1],None))
        goal_index=g[2]+1 if g[3]>=1.-1e-8 else g[2]
        goal_vertex=(g[1],goal_index)
        goal_cost=max(0.,float(gs-gl['arc'][goal_index]))
        def edges(vertex):
            if vertex==source:return initial
            base=self.graph.get(vertex,[])
            if vertex==goal_vertex:return [*base,(target,goal_cost,None,g[1],None)]
            return base
        distances={source:0.};previous={};queue=[(0.,source)]
        while queue:
            cost,vertex=heapq.heappop(queue)
            if cost!=distances[vertex]:continue
            if vertex==target:break
            for edge in edges(vertex):
                dest,weight,curve,key,node=edge
                if curve is not None and cost<min_lane_change_distance:continue
                candidate=cost+weight+(lane_change_penalty_m if curve is not None else 0.)
                if candidate<distances.get(dest,float('inf')):
                    distances[dest]=candidate;previous[dest]=(vertex,edge)
                    heapq.heappush(queue,(candidate,dest))
        if target not in distances:
            raise ValueError('No directed route through permitted road/lane-change connections')
        chain=[];vertex=target
        while vertex!=source:
            predecessor,edge=previous[vertex];chain.append((predecessor,edge));vertex=predecessor
        chain.reverse()
        points=[s[4]];ids=[s[1]]
        for predecessor,(dest,cost,curve,key,node) in chain:
            if curve is not None:
                points.extend(curve[1:]);self.last_lane_changes.append((predecessor[0],key))
            elif dest==target:points.append(g[4])
            else:points.append(self.links[dest[0]]['xy'][dest[1]])
            if key!=ids[-1]:ids.append(key)
            if node is not None:self.last_nodes.append(node)
        points=np.asarray(points,float)
        points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>.001]]
        if len(points)<2:raise ValueError('Goal too close')
        d=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if d.max()>3.:raise ValueError('Map has a discontinuous connection >3m')
        arc=np.r_[0.,np.cumsum(d)]
        if arc[-1]<2.:raise ValueError('Goal must be at least 2m ahead')
        samples=np.linspace(0.,arc[-1],max(5,int(arc[-1]/.4)+1))
        result=np.column_stack([np.interp(samples,arc,points[:,i]) for i in (0,1)])
        result=smooth_reference(result)
        self.last_distance_m=float(distances[target])
        return result,ids
