"""Measured-map lane-width checks for manual lattice inspection, without routing."""
from collections import OrderedDict
import heapq
import math
import numpy as np
from .lattice_road import LatticeRoad
from .lattice_core import wrap
from .planner_core import smooth_reference


class InspectionRoadMap:
    def __init__(self,rows):
        self.rows=[r for r in rows if not r.get('lazy_init') and not r.get('opp_traffic') and len(r.get('points',[]))>=2]
        self.links={r['idx']:r for r in self.rows};self.out={};self.incoming={};self.cache=OrderedDict()
        self.unavailable='No map lane geometry' if not self.rows else None
        self.segments=[]
        for row in self.rows:
            widths=[row.get(k) for k in ('width_start','width_end')]
            if not all(isinstance(w,(int,float)) and math.isfinite(w) and 2<=w<=10 for w in widths):
                self.unavailable='Map lane width missing/invalid; no width is invented'
            xy=np.asarray(row['points'],float)[:,:2]
            if not np.isfinite(xy).all():raise ValueError('Nonfinite map road geometry')
            lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)]
            for i,length in enumerate(lengths):
                if length>1e-5:self.segments.append((row['idx'],xy[i],xy[i+1]-xy[i],length,arc[i],arc[-1]))
            self.out.setdefault(row.get('from_node_idx'),[]).append(row['idx'])
            self.incoming.setdefault(row.get('to_node_idx'),[]).append(row['idx'])
        if self.segments:
            self.a=np.array([v[1] for v in self.segments]);self.v=np.array([v[2] for v in self.segments])
            self.length=np.array([v[3] for v in self.segments]);self.heading=np.arctan2(self.v[:,1],self.v[:,0])

    def nearest(self,pose):
        if not self.segments:raise ValueError('No map centerline geometry')
        t=np.clip(np.sum((pose[:2]-self.a)*self.v,axis=1)/self.length**2,0.,1.)
        distance=np.linalg.norm(self.a+t[:,None]*self.v-pose[:2],axis=1)
        angle=np.abs(wrap(self.heading-pose[2]))
        scores=np.where(angle<math.pi/3,distance+.2*angle,np.inf)
        i=int(np.argmin(scores))
        if not np.isfinite(scores[i]) or distance[i]>5.:raise ValueError('No aligned map centerline within 5m')
        return i,float(t[i]),float(distance[i])

    def local_reference(self,pose,horizon):
        """Follow the current mapped lane locally; no goal or mission is created."""
        i,t,distance=self.nearest(pose);seed,a,v,length,station,total=self.segments[i]
        start=a+t*v;row=self.links[seed];xy=np.asarray(row['points'],float)[:,:2]
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        points=[start,*xy[arc>station+t*length+1e-5]];ids=[seed];visited={seed} 
        available=float(np.linalg.norm(np.diff(np.asarray(points),axis=0),axis=1).sum());branches=[]
        while available<horizon+2.:
            previous=self.links[ids[-1]];end=np.asarray(points[-1]);direction=end-np.asarray(points[-2]) if len(points)>1 else v
            heading=math.atan2(direction[1],direction[0]);choices=[]
            for key in self.out.get(previous.get('to_node_idx'),[]) if previous.get('to_node_idx') is not None else []:
                if key in visited:continue
                nxt=np.asarray(self.links[key]['points'],float)[:,:2]
                if np.linalg.norm(nxt[0]-end)>3.:continue
                delta=nxt[1]-nxt[0];error=abs(float(wrap(math.atan2(delta[1],delta[0])-heading)))
                choices.append((error,key,nxt))
            if not choices:break
            choices.sort(key=lambda x:(x[0],x[1]))
            if len(choices)>1:branches.append({'from':ids[-1],'chosen':choices[0][1],'policy':'most aligned connected continuation'})
            _,key,nxt=choices[0];visited.add(key);ids.append(key)
            for point in nxt:
                if np.linalg.norm(point-points[-1])>1e-5:points.append(point)
            available=float(np.linalg.norm(np.diff(np.asarray(points),axis=0),axis=1).sum())
        points=np.asarray(points,float)
        if len(points)<2 or available<2.:raise ValueError('Mapped lane ends too close to vehicle')
        lengths=np.linalg.norm(np.diff(points,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)]
        samples=np.linspace(0.,min(available,horizon+1.),max(5,int(min(available,horizon+1.)/.25)+1))
        reference=np.column_stack([np.interp(samples,arc,points[:,j]) for j in (0,1)])
        return smooth_reference(reference),tuple(ids),{'lane':seed,'lateral_distance_m':distance,'branches':branches,'available_m':available}

    def for_pose(self,pose,horizon,route_links=(),rear_distance=4.):
        if self.unavailable:return None,'NOT_PERFORMED: '+self.unavailable
        if not self.segments:return None,'NOT_PERFORMED: no usable road segment'
        t=np.clip(np.sum((pose[:2]-self.a)*self.v,axis=1)/self.length**2,0.,1.)
        distance=np.linalg.norm(self.a+t[:,None]*self.v-pose[:2],axis=1)
        score=distance+np.where(np.abs(wrap(self.heading-pose[2]))<math.pi/3,0.,10.)
        i=int(np.argmin(score));seed,_,_,length,station,total=self.segments[i]
        if route_links:
            keys=set(route_links)
            if not keys<=self.links.keys():return None,'NOT_PERFORMED: unknown physical route link'
        else:
            remaining=total-station-t[i]*length;keys={seed};queue=[(remaining,seed)];visited={seed}
            while queue:
                distance,key=heapq.heappop(queue)
                if distance>horizon+8.:continue
                endpoint=np.asarray(self.links[key]['points'][-1])[:2]
                for following in self.out.get(self.links[key].get('to_node_idx'),[]):
                    if following in visited:continue
                    row=self.links[following];xy=np.asarray(row['points'])[:,:2]
                    if np.linalg.norm(xy[0]-endpoint)>3.:continue
                    keys.add(following);visited.add(following)
                    heapq.heappush(queue,(distance+float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),following))
        # Crossing a link boundary must not erase the mapped road underneath
        # the rear of the vehicle. Include only connected physical predecessors.
        queue=[(float(station+t[i]*length),seed)] if seed in keys else [];visited={seed}
        while queue:
            distance,key=heapq.heappop(queue)
            if distance>rear_distance:continue
            node=self.links[key].get('from_node_idx')
            for previous in self.incoming.get(node,[]) if node is not None else []:
                if previous in visited:continue
                xy=np.asarray(self.links[previous]['points'])[:,:2]
                if np.linalg.norm(xy[-1]-np.asarray(self.links[key]['points'][0])[:2])>3.:continue
                keys.add(previous);visited.add(previous)
                heapq.heappush(queue,(distance+float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),previous))
        key=tuple(sorted(keys))
        if key not in self.cache:
            self.cache[key]=LatticeRoad(self.rows,key,allow_adjacent=True)
            if len(self.cache)>8:self.cache.popitem(last=False)
        else:self.cache.move_to_end(key)
        return self.cache[key],'MAPPED_LANE_WIDTH: supplied MGeo widths and permitted neighbors'
