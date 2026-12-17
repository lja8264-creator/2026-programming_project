"""Low-speed, single-lane geometry proposals; no driving authority.

Fit a lateral spline in the permitted adjacent lane instead of insisting on a
zero-curvature quintic at a three-metre stop. Fresh collision/gap checks remain
with AccidentLane and the independent execution validator.
"""
import copy
import math
import time
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from morai_navigation.candidate_collision import occupied_polygon
from morai_navigation.lattice_core import vehicle_samples
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.smooth_return import curvature_samples
from morai_navigation.lattice_road import LatticeRoad
from .geometry import Line


def entry_curvature_limit(cfg):
    return .95 * cfg.route_curvature_limit


def entry_speed_limit(path, cfg, requested, pose=None):
    xy = np.asarray(path['xy'], float)
    yaw = np.asarray(path['yaw'], float)
    if pose is not None and len(xy) >= 4:
        i = int(np.argmin(np.linalg.norm(xy - np.asarray(pose[:2], float), axis=1)))
        sub_xy = xy[i:]
        sub_yaw = yaw[i:]
        if len(sub_xy) >= 4:
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(sub_xy, axis=0), axis=1))]
            near = max(4, int(np.searchsorted(arc, 6.5, side='right')))
            xy, yaw = sub_xy[:near], sub_yaw[:near]
    peak = float(curvature_samples(xy, yaw)[1].max())
    if peak <= cfg.max_curvature:
        return requested
    return min(requested, max(4.8, math.sqrt(4.0 / max(peak, 1e-6))))


def _fit(target, pose, reference, road, cfg, objects):
    """Only the final complete swept-body/road validator can accept a solve."""
    if road is None or abs(pose[3]) > .3:
        return None
    started = time.monotonic()
    at = target.project(pose[:2], unique=True)
    horizon = min(35., target.length-at.station)
    if horizon < 30. or abs(at.lateral) > 6.:
        return None
    arc = np.r_[np.arange(0., horizon, .4), horizon]
    knots = np.array([0., 1., 2.5, 4., 6., 8., 11., 15., 20., 27., horizon])
    baseline = np.array([target.at(at.station+s)[:2] for s in arc])
    headings = np.unwrap([target.heading(at.station+s) for s in arc])
    normals = np.c_[-np.sin(headings), np.cos(headings)]
    prepared = []
    for obj in objects:
        poly = occupied_polygon(obj)
        edges = np.roll(poly, -1, axis=0)-poly
        axes = np.c_[-edges[:, 1], edges[:, 0]]
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes[lengths > 1e-9] / lengths[lengths > 1e-9, None]
        origin = poly.mean(axis=0)
        poly = poly-origin
        projection = poly@axes.T
        prepared.append((poly, origin, axes, projection.min(axis=0), projection.max(axis=0)))
    limit = entry_curvature_limit(cfg)
    slope = math.tan(pose[2]-at.heading)

    def path(z):
        spline = CubicSpline(knots, np.r_[at.lateral, z, 0.], bc_type=((1, slope), (1, 0.)))
        xy = baseline+spline(arc)[:, None]*normals
        xy[0] = pose[:2]
        derivative = np.gradient(xy, arc, axis=0)
        yaw = np.unwrap(np.arctan2(derivative[:, 1], derivative[:, 0]))
        yaw[0] = pose[2]
        return dict(xy=xy, yaw=yaw, global_follow=False, transition_m=15.,
                    accident_endpoint=xy[int(np.searchsorted(arc, 15.))].copy())

    def clearance(p):
        yaw = p['yaw']
        forward = np.c_[np.cos(yaw), np.sin(yaw)]
        left = np.c_[-forward[:, 1], forward[:, 0]]
        center = p['xy']+forward*((cfg.front-cfg.rear)/2)
        half_length = (cfg.front+cfg.rear)/2+cfg.margin
        half_width = cfg.half_width+cfg.margin
        result = []
        for poly, origin, axes, lo, hi in prepared:
            delta = center-origin
            middle = delta@axes.T
            radius = half_length*np.abs(forward@axes.T)+half_width*np.abs(left@axes.T)
            separation = np.maximum(middle-radius-hi, lo-middle-radius).max(axis=1)
            for direction, extent in ((forward, half_length), (left, half_width)):
                projection = poly@direction.T
                middle = np.sum(delta*direction, axis=1)
                separation = np.maximum(separation, np.maximum(
                    middle-extent-projection.max(axis=0), projection.min(axis=0)-middle-extent))
            result.extend(separation)
        return np.asarray(result)

    def constraints(z):
        if time.monotonic()-started > 8.:
            raise TimeoutError('ACCIDENT_ENTRY_FIT_TIMEOUT')
        p = path(z)
        curvature = curvature_samples(p['xy'], p['yaw'])[1]
        # Expand the actual footprint, then test the permitted lane union.
        # Subtracting clearance from each lane tube creates a false ridge at
        # their internal seam, even though both lanes are drivable.
        road_gap = road.clearance(vehicle_samples(p['xy'], p['yaw'], cfg, .05), p['yaw']).min(axis=1)
        # Additional tracking room on top of the unchanged body/uncertainty.
        return np.r_[limit-.003-curvature, road_gap, clearance(p)-.06]

    def cost(z):
        return float(.2*np.sum(np.diff(z, 2)**2)+.03*np.sum(z*z))

    validator = LocalRouteSelector(reference, road, cfg)
    bounds = [(min(-1.4, at.lateral-.2), max(1.4, at.lateral+.2))]*(len(knots)-2)
    for length in (0., 8., 11.):
        # A monotone early-turn seed also covers close stopped entries for
        # which the zero-initial-curvature quintic is an infeasible seed.
        if length == 0.:
            initial = at.lateral*np.array([1., .983, .82, .53, .286, .09, 0., -.04, -.06, -.06, 0.])
        else:
            u = np.clip(knots/length, 0., 1.)
            initial = at.lateral*(1-(10*u**3-15*u**4+6*u**5))
            initial -= np.sign(at.lateral)*.6*np.exp(-((knots-12.)/6.)**4)
        initial[0], initial[-1] = at.lateral, 0.
        try:
            solve = minimize(cost, initial[1:-1], method='SLSQP', bounds=bounds,
                             constraints=[dict(type='ineq', fun=constraints)],
                             options=dict(maxiter=120, ftol=1e-6))
            candidate = path(solve.x)
            if constraints(solve.x).min() < -1e-5:
                continue
        except (TimeoutError, ValueError, FloatingPointError):
            return None
        valid, _ = validator.validate(candidate, pose, objects, curvature_limit_m_inv=limit)
        if valid and road.contains(vehicle_samples(candidate['xy'], candidate['yaw'], cfg, .05),candidate['yaw']):
            return candidate
    return None


def _fit_snapshot(target_points,pose,reference,rows,route_ids,cfg,objects):
    # Build process-local map caches; never pickle a live ROS node or RLock.
    road=LatticeRoad(rows,route_ids,True,cache_static_geometry=True)
    return _fit(Line(target_points),pose,reference,road,cfg,objects)


class AccidentEntryJob:
    def __init__(self, executor=None, rows=None, route_ids=()):
        self.executor = executor
        self.rows = rows
        self.route_ids = tuple(route_ids)
        self.future = None
        self.retry_at = 0.
        self.audit = dict(state='IDLE')

    def reset(self):
        if self.future is not None:
            self.future.cancel()
        self.future = None
        self.retry_at = 0.
        self.audit = dict(state='IDLE')

    def poll(self, target, pose, base, objects):
        now = time.monotonic()
        if self.future is not None:
            if not self.future.done():
                return None
            future, self.future = self.future, None
            self.retry_at = now+.5
            try:
                result = future.result()
                self.audit = dict(state='PROPOSAL_READY' if result is not None else 'NO_VALID_FIT')
                return result
            except Exception as error:
                self.audit = dict(state='FIT_ERROR',reason=str(error))
                return None
        if now < self.retry_at or self.executor is None:
            return None
        self.retry_at = now+.5
        self.future = self.executor.submit(_fit_snapshot, np.array(target.points,copy=True),
            np.array(pose, copy=True),np.array(base.reference, copy=True),self.rows,self.route_ids,
            replace(base.cfg),copy.deepcopy(objects))
        self.audit = dict(state='FITTING')
        return None
