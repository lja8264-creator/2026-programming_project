"""Bounded exploration and repeatedly observed, unmarked reverse-parking goals.

No static parked-car map is assumed. Every footprint still needs fresh LiDAR
free-space evidence. The entry-local radius is a search limit, not a semantic
map of legal parking areas; an optional polygon restricts it further.
"""
import math
import cv2
import numpy as np

from .parking_grid import rotation
from .parking_planner import ParkingPath, integrate, wrap


class FreeSpaceSearch:
    def __init__(self, vehicle, config=None):
        self.vehicle = vehicle
        self.cfg = dict(radius_m=20., max_distance_m=60., max_duration_s=180.,
                        step_m=2.5, speed_mps=.4, confirmations=3,
                        observation_gap_s=.6, bay_length_m=5.5, bay_width_m=2.8,
                        candidate_limit=4, allowed_polygon=[])
        self.cfg.update(config or {})
        for key in ('radius_m', 'max_distance_m', 'max_duration_s', 'step_m',
                    'speed_mps', 'observation_gap_s', 'bay_length_m', 'bay_width_m'):
            if not math.isfinite(self.cfg[key]) or self.cfg[key] <= 0:
                raise ValueError('Invalid parking search setting: '+key)
        if not .1 <= self.cfg['speed_mps'] <= 8./3.6 or not .5 <= self.cfg['step_m'] <= 4.:
            raise ValueError('Parking search speed/step outside low-speed limits')
        if (not isinstance(self.cfg['confirmations'], int) or self.cfg['confirmations'] < 2 or
                not isinstance(self.cfg['candidate_limit'], int) or not 1 <= self.cfg['candidate_limit'] <= 12):
            raise ValueError('Invalid parking search confirmation/candidate limit')
        self.polygon = np.asarray(self.cfg['allowed_polygon'], dtype=np.float32)
        if self.polygon.size and (self.polygon.ndim != 2 or self.polygon.shape[1] != 2 or
                                  len(self.polygon) < 3 or not np.isfinite(self.polygon).all()):
            raise ValueError('allowed_polygon must contain finite map-frame XY vertices')
        if self.polygon.size and (not cv2.isContourConvex(self.polygon) or abs(cv2.contourArea(self.polygon))<1.):
            raise ValueError('allowed_polygon must be a convex area of at least 1 square metre')
        self.origin = None
        self.started = None
        self.previous = None
        self.distance = 0.
        self.visits = {}
        self.evidence = {}
        self.failed = {}
        self.exhausted = None
        self.current_goal = None
        self.last_scan = None

    def reset(self):
        self.origin = None; self.started = None; self.previous = None
        self.distance = 0.; self.visits.clear(); self.evidence.clear(); self.failed.clear()
        self.exhausted = None; self.current_goal = None; self.last_scan = None

    def update(self, pose, now):
        pose = np.asarray(pose, float)
        if self.origin is None:
            self.origin = pose.copy(); self.started = now
        if self.previous is not None:
            self.distance += float(np.linalg.norm(pose[:2]-self.previous[:2]))
        self.previous = pose.copy()
        cell = tuple(np.floor(pose[:2]/2.).astype(int))
        self.visits[cell] = self.visits.get(cell, 0)+1
        if now-self.started >= self.cfg['max_duration_s']:
            self.exhausted = 'SEARCH_TIME_LIMIT_REACHED'
        elif self.distance >= self.cfg['max_distance_m']:
            self.exhausted = 'SEARCH_DISTANCE_LIMIT_REACHED'
        return self.exhausted

    def inside(self, points):
        if self.origin is None:return False
        points = np.asarray(points)
        if np.any(np.linalg.norm(points-self.origin[:2], axis=1) > self.cfg['radius_m']):return False
        return not self.polygon.size or all(
            cv2.pointPolygonTest(self.polygon, tuple(p.astype(float)), False) >= 0 for p in points)

    def sweep_clear(self, poses, grid):
        return (all(self.inside(self.vehicle.footprint(p)) for p in poses) and
                grid.sweep_clear(poses, self.vehicle))

    def candidates(self, grid, now):
        """World-fixed virtual bays; count distinct consecutive LiDAR observations."""
        if self.origin is None or self.exhausted:return []
        if grid.stamp == self.last_scan:return self._ready(grid, now)
        self.last_scan = grid.stamp
        observed = set()
        length = max(self.cfg['bay_length_m'], self.vehicle.front+self.vehicle.rear+2*self.vehicle.margin+.2)
        width = max(self.cfg['bay_width_m'], 2*(self.vehicle.half_width+self.vehicle.margin)+.2)
        # Keep candidates fixed in the entry frame while the vehicle explores.
        for x in np.arange(-self.cfg['radius_m']+3, self.cfg['radius_m']-2, 2.):
            for y in np.arange(-self.cfg['radius_m']+3, self.cfg['radius_m']-2, 2.):
                center = np.array([x,y])@rotation(self.origin[2]).T+self.origin[:2]
                if np.linalg.norm(center-self.previous[:2]) > 12.:continue
                for turn in (0., math.pi/2, -math.pi/2, math.pi):
                    yaw = wrap(self.origin[2]+turn)
                    r = rotation(yaw)
                    corners = np.array([[length/2,width/2],[length/2,-width/2],
                                        [-length/2,-width/2],[-length/2,width/2]])@r.T+center
                    if not self.inside(corners) or not grid.polygon_clear(corners):continue
                    goal = np.r_[center-(self.vehicle.front-self.vehicle.rear)/2*r[:,0], yaw]
                    # Require observed space in front of the bay for reverse preparation.
                    staging = goal.copy(); staging[:2] += (length+1.)*r[:,0]
                    if not self.sweep_clear(np.array([goal, staging]), grid):continue
                    identifier = f'free:{x:g}:{y:g}:{turn:.3f}'
                    observed.add(identifier)
                    old = self.evidence.get(identifier)
                    count = old['hits']+1 if old and 0 < grid.stamp-old['stamp'] <= self.cfg['observation_gap_s'] else 1
                    self.evidence[identifier] = dict(id=identifier, corners=corners, goal=goal,
                        staging=staging, entrance=center+length/2*r[:,0], hits=count,
                        stamp=grid.stamp, observed_stamp=grid.stamp, source='OBSERVED_UNMARKED_SPACE')
        self.evidence = {k:v for k,v in self.evidence.items() if k in observed}
        return self._ready(grid, now)

    def _ready(self, grid, now):
        ready = []
        for key, item in self.evidence.items():
            if (item['hits'] < self.cfg['confirmations'] or not 0 <= now-item['stamp'] <= .5 or
                    now < self.failed.get(key, 0.) or not grid.polygon_clear(item['corners'])):continue
            item = dict(item)
            item['distance'] = float(np.linalg.norm(item['staging'][:2]-self.previous[:2]))
            ready.append(item)
        return sorted(ready, key=lambda c:c['distance'])[:self.cfg['candidate_limit']]

    def exploration_path(self, pose, grid, preferred_yaw=None):
        if self.exhausted:return None
        options = []
        for steer in (0., -.35*self.vehicle.max_steer, .35*self.vehicle.max_steer,
                      -.7*self.vehicle.max_steer, .7*self.vehicle.max_steer):
            segment = integrate(pose, steer, self.cfg['step_m'], self.vehicle.wheelbase)
            poses = np.vstack((pose, segment))
            if not self.sweep_clear(poses, grid):continue
            endpoint = poses[-1,:2]
            visits = self.visits.get(tuple(np.floor(endpoint/2.).astype(int)), 0)
            score = visits + 2*abs(steer) - .1*np.linalg.norm(endpoint-self.origin[:2])
            if preferred_yaw is not None:
                score += 8.*abs(wrap(poses[-1,2]-preferred_yaw))
                if abs(wrap(poses[-1,2]-preferred_yaw))>math.radians(35):continue
            options.append((score, ParkingPath(poses, np.ones(len(poses),int), self.cfg['step_m'])))
        if not options:return None
        path = min(options, key=lambda row:row[0])[1]
        self.current_goal = path.poses[-1].copy()
        return path

    def status(self):
        return dict(strategy='OBSERVED_FREE_SPACE', distance_m=self.distance,
                    visited_cells=len(self.visits), confirmed_candidates=sum(
                        c['hits'] >= self.cfg['confirmations'] for c in self.evidence.values()),
                    target=None if self.current_goal is None else self.current_goal.tolist(),
                    limit_reason=self.exhausted)
