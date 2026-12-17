"""Observed low-speed forward connector from the road endpoint into the lot."""
import json
import math
from pathlib import Path

import numpy as np

from .parking_planner import ParkingPath, wrap, reverse_connections


def road_goal(entrance, current_yaw, link_file, max_gap=15., origin=None):
    """Snap the road goal to a nearby real lane, retaining the separate lot goal."""
    xy=np.asarray(entrance,float);best=None;candidates=[]
    for link in json.loads(Path(link_file).read_text()):
        if link.get('lazy_init'):continue
        points=np.asarray(link.get('points',[]),float)
        if points.ndim!=2 or len(points)<2:continue
        a=points[:-1,:2];v=np.diff(points[:,:2],axis=0);length=np.sum(v*v,axis=1)
        good=length>1e-8
        if not good.any():continue
        a=a[good];v=v[good];length=length[good]
        t=np.clip(np.sum((xy-a)*v,axis=1)/length,0,1)
        projected=a+t[:,None]*v
        distance=np.linalg.norm(projected-xy,axis=1)
        i=int(np.argmin(distance));yaw=math.atan2(v[i,1],v[i,0])
        # Distance dominates; heading only disambiguates nearby opposing lanes.
        score=float(distance[i])+.25*abs(wrap(yaw-current_yaw))
        if distance[i]<=max_gap:candidates.append((score,float(distance[i]),np.r_[projected[i],yaw]))
        if best is None or score<best[0]:best=(score,float(distance[i]),np.r_[projected[i],yaw])
    if best is None or best[1]>max_gap:raise ValueError('NO_ROAD_ACCESS_WITHIN_ENTRY_CONNECTOR_RANGE')
    if origin is not None:
        from morai_navigation.planner_core import Planner
        planner=Planner(link_file)
        options=[]
        for _,gap,target in sorted(candidates,key=lambda row:row[0])[:24]:
            try:
                path,_=planner.route(origin,target)
                length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
                options.append((length+2.*gap,target))
            except ValueError:continue
        if not options:raise ValueError('NO_REACHABLE_ROAD_ACCESS_TO_PARKING')
        return min(options,key=lambda row:row[0])[1]
    return best[2]


def forward_entry_path(start, entrance, yaw, grid, vehicle, max_gap=15., inside_m=2., lookahead_m=None):
    """Cubic Hermite candidates with bounded curvature, length and observed sweep."""
    start=np.asarray(start,float);goal=np.r_[entrance,yaw].astype(float)
    goal[:2]+=inside_m*np.array([math.cos(yaw),math.sin(yaw)])
    distance=float(np.linalg.norm(goal[:2]-start[:2]))
    if not .3<distance<=max_gap+inside_m:return None
    max_curvature=math.tan(vehicle.max_steer)/vehicle.wheelbase
    options=[]
    for first in (.5,1.,1.5,2.):
        for last in (.5,1.,1.5,2.):
            m0=distance*first*np.array([math.cos(start[2]),math.sin(start[2])])
            m1=distance*last*np.array([math.cos(yaw),math.sin(yaw)])
            t=np.linspace(0,1,max(100,math.ceil(distance/.04)))[:,None]
            xy=(2*t**3-3*t**2+1)*start[:2]+(t**3-2*t**2+t)*m0+(-2*t**3+3*t**2)*goal[:2]+(t**3-t**2)*m1
            d=(6*t**2-6*t)*start[:2]+(3*t**2-4*t+1)*m0+(-6*t**2+6*t)*goal[:2]+(3*t**2-2*t)*m1
            dd=(12*t-6)*start[:2]+(6*t-4)*m0+(-12*t+6)*goal[:2]+(6*t-2)*m1
            norm=np.linalg.norm(d,axis=1)
            if np.any(norm<.1):continue
            curvature=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/norm**3
            if np.max(np.abs(curvature))>max_curvature*.95:continue
            heading=np.arctan2(d[:,1],d[:,0])
            poses=np.column_stack((xy,heading));ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
            station=np.r_[0.,np.cumsum(ds)]
            checked=poses if lookahead_m is None else entry_horizon(poses,lookahead_m)
            if ds.sum()>max_gap*2+inside_m or not grid.sweep_clear(checked,vehicle):continue
            options.append(ParkingPath(poses,np.ones(len(poses),int),float(ds.sum())))
    # Cubic tangents alone can reject a feasible tight right turn. Reuse the
    # exact bounded-radius CSC solver with headings reversed by pi to obtain
    # forward-only arc/straight/arc connectors in the physical heading frame.
    virtual_start=start.copy();virtual_start[2]=wrap(start[2]+math.pi)
    virtual_goal=goal.copy();virtual_goal[2]=wrap(goal[2]+math.pi)
    for tail,length in reverse_connections(virtual_start,virtual_goal,vehicle):
        if length>max_gap*2+inside_m:continue
        poses=np.vstack((start,tail));poses[1:,2]=[wrap(a-math.pi) for a in tail[:,2]]
        checked=poses if lookahead_m is None else entry_horizon(poses,lookahead_m)
        if grid.sweep_clear(checked,vehicle):options.append(ParkingPath(poses,np.ones(len(poses),int),length))
    return min(options,key=lambda p:p.cost) if options else None


class EntryHandover:
    def __init__(self, config=None):
        self.cfg=dict(max_gap_m=15., takeover_remaining_m=6., approach_radius_m=15., inside_m=2., speed_mps=.4)
        self.cfg.update(config or {})
        if (not all(math.isfinite(v) and v>0 for v in self.cfg.values()) or
                self.cfg['speed_mps']>8./3.6 or self.cfg['takeover_remaining_m']>self.cfg['max_gap_m'] or
                self.cfg['approach_radius_m']>self.cfg['max_gap_m']):
            raise ValueError('Invalid entry handover configuration')
        self.route=None;self.progress=0;self.goal=None

    def set_route(self,poses,entrance):
        poses=np.asarray(poses,float)
        if poses.ndim!=2 or poses.shape[1]!=3 or len(poses)<2 or not np.isfinite(poses).all():return False
        if np.linalg.norm(poses[-1,:2]-entrance)>self.cfg['max_gap_m']:return False
        self.route=poses.copy();self.progress=0
        self.station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
        return True

    def ready(self,pose):
        if self.route is None:return False
        end=int(np.searchsorted(self.station,self.station[self.progress]+8.,side='right'))
        distances=np.linalg.norm(self.route[self.progress:end,:2]-pose[:2],axis=1)
        self.progress+=int(np.argmin(distances))
        lateral=float(distances.min())
        remaining=float(np.linalg.norm(np.diff(self.route[self.progress:,:2],axis=0),axis=1).sum())
        if self.goal is None:return False
        entry_distance=float(np.linalg.norm(np.asarray(pose[:2])-self.goal[:2]))
        near_road_end=(remaining<=self.cfg['takeover_remaining_m'] and
                      np.linalg.norm(np.asarray(pose[:2])-self.route[-1,:2])<=self.cfg['takeover_remaining_m'])
        # A directed road route can loop past the entry before reaching its
        # snapped endpoint. Hand over on the near-entry pass, not after the loop.
        return (lateral<2. and entry_distance<=self.cfg['max_gap_m'] and
                (near_road_end or entry_distance<=self.cfg['approach_radius_m']))


def entry_horizon(poses, lookahead_m=3.):
    """Include the sample just beyond the horizon, so even short paths are checked."""
    poses=np.asarray(poses)
    if len(poses)<2:return poses
    station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
    end=min(len(poses),int(np.searchsorted(station,lookahead_m,side='right'))+1)
    return poses[:end]


def entry_crossed(pose,entrance,yaw,inside_m=2.):
    """Entry is a gate, not a precision parking pose. Rear axle clears the line."""
    delta=np.asarray(pose[:2])-np.asarray(entrance)
    forward=np.array([math.cos(yaw),math.sin(yaw)])
    along=float(delta@forward);lateral=abs(float(delta@np.array([-forward[1],forward[0]])))
    return (max(1.2,inside_m-.4)<=along<=inside_m+2. and lateral<=1.5 and
            abs(wrap(pose[2]-yaw))<=math.radians(40))
