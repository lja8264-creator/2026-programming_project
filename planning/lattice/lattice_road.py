"""MGeo route lanes and explicitly permitted direct neighbors, not all map roads."""
import json
from collections import OrderedDict
from threading import RLock
import numpy as np
from scipy.spatial import cKDTree
from .road_corridor import LaneChangeBridges,JunctionBodySurface,EndpointBodySurface


class LatticeRoad:
    # Picklable for the merge reference worker processes (2026-12-17): the lock is per process and the
    # pose-certificate cache is pure memoisation, so neither crosses a process boundary.
    def __getstate__(self):
        state=self.__dict__.copy();state.pop('cache_lock',None);state['pose_certificates']=OrderedDict()
        return state

    def __setstate__(self,state):
        self.__dict__.update(state);self.cache_lock=RLock()

    def __init__(self,rows,link_ids,allow_adjacent=True,cache_static_geometry=False,cache_capacity=16384):
        if type(cache_capacity) is not int or cache_capacity<1:raise ValueError('Invalid road cache capacity')
        self.cache_enabled=bool(cache_static_geometry);self.cache_capacity=cache_capacity
        self.pose_certificates=OrderedDict();self.cache_hits=0;self.cache_misses=0
        self.cache_lock=RLock()
        links={r['idx']:r for r in rows if not r.get('lazy_init') and not r.get('opp_traffic')}
        allowed=set(link_ids)
        if not allowed or not allowed<=links.keys():raise ValueError('Route contains unknown physical links')
        if allow_adjacent:
            route=set(allowed)
            for side in ('left','right'):
                pool={links[key].get(side+'_lane_change_dst_link_idx') for key in route}&links.keys()
                seeds={links[key].get(side+'_lane_change_dst_link_idx') for key in route
                       if links[key].get('can_move_'+side+'_lane')}&pool
                # A lane-change flag controls entry, not whether the same lane
                # ceases to exist at the next connector. Follow only connected,
                # explicitly adjacent continuations of a permitted entry lane.
                by_start={};by_end={}
                for key in pool:
                    row=links[key]
                    if row.get('from_node_idx'):by_start.setdefault(row['from_node_idx'],[]).append(key)
                    if row.get('to_node_idx'):by_end.setdefault(row['to_node_idx'],[]).append(key)
                pending=list(seeds);connected=set(seeds)
                while pending:
                    row=links[pending.pop()]
                    following=by_start.get(row.get('to_node_idx'),[])+by_end.get(row.get('from_node_idx'),[])
                    for key in following:
                        if key not in connected:connected.add(key);pending.append(key)
                allowed.update(connected)
        self.allowed_links=frozenset(allowed)
        self.bridges=LaneChangeBridges(links,allowed)
        self.junction=JunctionBodySurface(links,link_ids)
        self.endcaps=EndpointBodySurface(links,link_ids)
        starts=[];ends=[];widths=[]
        for key in allowed:
            row=links[key];xy=np.asarray(row['points'],float)[:,:2]
            width=min(float(row.get('width_start') or 3.5),float(row.get('width_end') or 3.5))/2
            if not 1<=width<=5 or not np.isfinite(xy).all():raise ValueError('Invalid lane geometry/width')
            for a,b in zip(xy[:-1],xy[1:]):
                length=np.linalg.norm(b-a)
                if length<1e-5:continue
                t=np.linspace(0,1,int(np.ceil(length))+1);dense=a+t[:,None]*(b-a)
                starts.extend(dense[:-1]);ends.extend(dense[1:]);widths.extend([width]*(len(dense)-1))
        if not starts:raise ValueError('No drivable lane segments')
        self.a=np.array(starts);self.v=np.array(ends)-self.a;self.l2=np.sum(self.v**2,axis=1)
        self.width=np.array(widths);self.direction=self.v/np.sqrt(self.l2[:,None])
        self.cover_radius=float(np.max(self.width)+np.max(np.sqrt(self.l2))/2)
        self.tree=cKDTree(self.a+self.v/2)
        if self.cache_enabled:
            # Certificates live only in this immutable route/map instance.
            for component in (self,self.bridges,self.junction,self.endcaps):
                for value in vars(component).values():
                    if isinstance(value,np.ndarray):value.flags.writeable=False
                tree=getattr(component,'tree',None)
                if tree is not None:tree.data.flags.writeable=False

    def contains(self,footprints,yaw):
        footprints=np.asarray(footprints);yaw=np.asarray(yaw)
        if (not self.cache_enabled or not len(yaw) or footprints.dtype!=np.dtype('float64')
                or yaw.dtype!=np.dtype('float64')):
            return self._contains_uncached(footprints,yaw)
        # Exact body samples AND heading form each key. Never cache sensors,
        # obstacle checks, entry/freshness checks or a driving permission.
        geometry=np.ascontiguousarray(np.c_[footprints.reshape(len(yaw),-1),yaw],dtype='<f8')
        keys=[row.tobytes()for row in geometry];missing=[]
        with self.cache_lock:
            for index,key in enumerate(keys):
                if key in self.pose_certificates:
                    self.cache_hits+=1;self.pose_certificates.move_to_end(key)
                else:self.cache_misses+=1;missing.append(index)
        if missing:
            if not self._contains_uncached(footprints[missing],yaw[missing]):return False
            with self.cache_lock:
                for index in missing:
                    self.pose_certificates[keys[index]]=None
                    self.pose_certificates.move_to_end(keys[index])
                    while len(self.pose_certificates)>self.cache_capacity:self.pose_certificates.popitem(last=False)
        return True

    @property
    def cache_statistics(self):
        with self.cache_lock:
            return dict(enabled=self.cache_enabled,hits=self.cache_hits,misses=self.cache_misses,
                        entries=len(self.pose_certificates),capacity=self.cache_capacity)

    def _contains_uncached(self,footprints,yaw):
        if len(yaw)>5:
            index=np.unique(np.linspace(0,len(yaw)-1,5).astype(int))
            if not self._contains_full(footprints[index],yaw[index]):return False
        return self._contains_full(footprints,yaw)

    def body_surface_clearance(self,points,include_endcaps=True):
        base=self.junction.clearance(points)
        return np.maximum(base,self.endcaps.clearance(points)) if include_endcaps else base

    def clearance(self,footprints,yaw,*,include_endcaps=True):
        """Signed lane/seam margin for fitting; contains remains the final gate."""
        shape=np.asarray(footprints).shape[:-1];points=np.asarray(footprints).reshape(-1,2)
        heading=np.repeat(yaw,np.asarray(footprints).shape[1])
        _,index=self.tree.query(points,k=min(16,len(self.a)))
        if index.ndim==1:index=index[:,None]
        delta=points[:,None,:]-self.a[index]
        t=np.clip(np.sum(delta*self.v[index],axis=2)/self.l2[index],0.,1.)
        distance=np.linalg.norm(self.a[index]+t[:,:,None]*self.v[index]-points[:,None,:],axis=2)
        forward=np.column_stack([np.cos(heading),np.sin(heading)])
        aligned=np.sum(self.direction[index]*forward[:,None,:],axis=2)>.707
        margin=np.max(np.where(aligned,self.width[index]-distance,-50.),axis=1)
        margin=np.maximum(margin,self.bridges.clearance(points,heading))
        body=np.tile(np.arange(shape[1])!=4,shape[0]) if shape[1]==9 else np.zeros(len(points),bool)
        if body.any():margin[body]=np.maximum(margin[body],self.body_surface_clearance(points[body],include_endcaps))
        return margin.reshape(shape)

    def _contains_full(self,footprints,yaw):
        points=np.asarray(footprints).reshape(-1,2)
        heading=np.repeat(yaw,np.asarray(footprints).shape[1])
        width=np.asarray(footprints).shape[1]
        body=np.tile(np.arange(width)!=4,len(yaw)) if width==9 else np.zeros(len(points),bool)
        def covered(p,h,index):
            if index.ndim==1:index=index[:,None]
            delta=p[:,None,:]-self.a[index]
            t=np.clip(np.sum(delta*self.v[index],axis=2)/self.l2[index],0,1)
            distance=np.linalg.norm(self.a[index]+t[:,:,None]*self.v[index]-p[:,None,:],axis=2)
            forward=np.column_stack([np.cos(h),np.sin(h)])
            aligned=np.sum(self.direction[index]*forward[:,None,:],axis=2)>.707
            return np.any((distance<=self.width[index])&aligned,axis=1)
        # The nearest segment is a member of the original 16-neighbor set.
        # Accept proven interior points cheaply; use the unchanged full search
        # for every unresolved point, including seams and crossed roads.
        if len(self.a)>1:
            distance,indices=self.tree.query(points,k=2)
            nearest=indices[:,0]
            unique=distance[:,0]<distance[:,1]-1e-12
            far=distance[:,0]>self.cover_radius+1e-12
        else:
            distance,nearest=self.tree.query(points,k=1)
            unique=np.ones(len(points),dtype=bool)
            far=distance>self.cover_radius+1e-12
        # Triangle inequality: even the nearest segment midpoint is farther
        # than every lane half-width plus half segment length. Such a point
        # cannot be inside any lane tube; still honor permitted seam quads.
        if far.any():
            covered_far=self.bridges.contains(points[far],heading[far])
            candidates=np.flatnonzero(far & body)
            if len(candidates):
                surface=np.zeros(len(points),bool);surface[candidates]=self.body_surface_clearance(points[candidates])>=0.
                covered_far|=surface[far]
            if not covered_far.all():return False
        inside=covered(points,heading,nearest)
        inside &= unique  # Equal-distance neighbors retain original tie handling.
        missing=np.flatnonzero(~inside)
        if len(missing) and len(self.a)>1:
            _,index=self.tree.query(points[missing],k=min(16,len(self.a)))
            inside[missing]=covered(points[missing],heading[missing],index)
        missing=np.flatnonzero(~inside)
        if len(missing):inside[missing]=self.bridges.contains(points[missing],heading[missing])
        missing=np.flatnonzero(~inside & body)
        if len(missing):inside[missing]=self.body_surface_clearance(points[missing])>=0.
        return bool(inside.all())


# Road build worker process (2026-12-17). A LatticeRoad build is 0.15-0.3 s of Python work; on a
# thread it shared the GIL with the planner tick and took 2.4-4.4 s at a merge commit while the tick
# and the sensor callbacks starved. The map rows are sent to the worker once (initializer).
_WORKER_ROWS=None


def road_worker_init(rows):
    global _WORKER_ROWS
    _WORKER_ROWS=rows


def road_worker_ready():
    return _WORKER_ROWS is not None


def build_road_in_worker(link_ids,allow_adjacent,cache_static_geometry):
    return LatticeRoad(_WORKER_ROWS,list(link_ids),allow_adjacent,cache_static_geometry=cache_static_geometry)
