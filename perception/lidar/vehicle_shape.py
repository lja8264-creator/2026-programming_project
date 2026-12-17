"""Display-only semantic vehicle completion, anchored to measured near faces.

Unobserved dimensions use explicit class priors, not simulator object truth.
World-frame history retains dimensions only; stale positions are never replayed.
"""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree

from .box_fitting import fit_observed_box


PRIORS = {
    'car': ((4.6, 1.85, 1.5), (6.2, 2.6, 2.7)),
    'truck': ((7., 2.45, 3.), (16., 3.2, 4.8)),
    'bus': ((11., 2.5, 3.2), (16., 3.2, 4.8)),
    'motorcycle': ((2.1, .8, 1.4), (3.2, 1.4, 2.2)),
}


def angle_error(a, b):
    return abs((a-b+math.pi/2) % math.pi-math.pi/2)


def box_corners(center, size, yaw):
    corners = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])*size
    c, s = math.cos(yaw), math.sin(yaw)
    corners[:, :2] = corners[:, :2] @ np.array([[c, s], [-s, c]])
    return corners+center


class RoadReferences:
    def __init__(self):
        self.tree = None

    def set_lines(self, lines):
        starts, ends = [], []
        for line in lines:
            points = np.asarray(line, float).reshape(-1, 3)
            if not np.isfinite(points).all():
                continue
            for a, b in zip(points[:-1], points[1:]):
                distance = np.linalg.norm(b[:2]-a[:2])
                if distance < .05:
                    continue
                # Short segments avoid selecting the midpoint of a distant
                # long map link over a truly adjacent road segment.
                count = max(1, int(math.ceil(distance/2)))
                samples = np.linspace(a, b, count+1)
                starts.extend(samples[:-1]);ends.extend(samples[1:])
        self.starts = np.asarray(starts).reshape(-1, 3)
        self.ends = np.asarray(ends).reshape(-1, 3)
        self.tree = cKDTree((self.starts[:, :2]+self.ends[:, :2])/2) if starts else None

    def at(self, point):
        if self.tree is None:
            return [], None
        _, indices = self.tree.query(np.asarray(point)[:2], k=min(12, len(self.starts)))
        indices = np.atleast_1d(indices)
        a, b = self.starts[indices], self.ends[indices]
        delta = b[:, :2]-a[:, :2]
        alpha = np.clip(np.sum((point[:2]-a[:, :2])*delta, axis=1)/np.sum(delta*delta, axis=1), 0., 1.)
        closest = a+(b-a)*alpha[:, None]
        distances = np.linalg.norm(closest[:, :2]-point[:2], axis=1)
        order = np.argsort(distances)
        if distances[order[0]] > 5.:
            return [], None
        headings = []
        for index in order:
            if distances[index] > min(5., distances[order[0]]+1.):
                continue
            yaw = math.atan2(delta[index, 1], delta[index, 0])
            if all(angle_error(yaw, previous) > .15 for previous in headings):
                headings.append(yaw)
        return headings, float(closest[order[0], 2])


class VehicleShapeEstimator:
    def __init__(self):
        self.roads = RoadReferences()
        self.history = {}

    def estimate(self, points, label, key, stamp_s, sensor_world, ego_yaw, project_box=None,
                 camera_partial=False):
        points = np.asarray(points, float).reshape(-1, 3)
        if label not in PRIORS or len(points) < 4 or not np.isfinite(points).all():
            return None
        default, maximum = (np.array(values) for values in PRIORS[label])
        for identifier in list(self.history):
            if stamp_s-self.history[identifier]['stamp'] > 3. or stamp_s < self.history[identifier]['stamp']:
                del self.history[identifier]
        previous = self.history.get(key)
        if previous and previous.get('label') != label:
            previous = None
        measured_center = points.mean(axis=0)
        # A reused video ID at a distant position cannot inherit another body.
        if previous and np.linalg.norm(previous['measured_center'][:2]-measured_center[:2]) > 2.+65*(stamp_s-previous['stamp']):
            previous = None
        road_yaws, ground = self.roads.at(measured_center)
        trusted = previous.get('trusted_size') if previous else None
        unique_count = len(np.unique(np.floor((points-points.min(axis=0))/.08).astype(np.int64), axis=0))
        # Hysteresis avoids switching to a full prior body when the same
        # fragment fluctuates just above/below a point-count threshold.
        sparse = unique_count < (40 if previous and previous.get('partial') else 30)
        reference = (previous['trusted_yaw'] if trusted is not None else
                     previous['yaw'] if previous else road_yaws[0] if road_yaws else ego_yaw)
        c, s = math.cos(reference), math.sin(reference)
        reference_axes = np.array([[c, -s], [s, c]])
        reference_span = np.ptp(points[:, :2] @ reference_axes, axis=0)
        occluded_fragment = bool(camera_partial and np.any(reference_span < .65*default[:2]))
        limited = sparse or occluded_fragment
        if limited and trusted is None:
            # Repeated sparse scans are not new evidence of hidden dimensions.
            # Show measured extent and a vehicle label, not a fabricated full
            # class-size cuboid whose centre is shifted metres from the returns.
            c, s = math.cos(reference), math.sin(reference)
            axes = np.array([[c, -s], [s, c]])
            uv = points[:, :2] @ axes
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            center = np.r_[((lo+hi)/2) @ axes.T, (points[:, 2].min()+points[:, 2].max())/2]
            observed = np.r_[hi-lo, np.ptp(points[:, 2])]
            self.history[key] = dict(stamp=stamp_s, measured_center=measured_center, yaw=reference,
                label=label, dimensions=deque(maxlen=20), footprint_hits=0,
                trusted_size=None, trusted_yaw=None, partial=True)
            return dict(center=center.tolist(), size=np.maximum(observed+.03, .05).tolist(), yaw=float(reference),
                observed_size_along_body_axes=observed.tolist(), completed_axes=[],
                shape_source='measured_partial_extent', heading_source='unresolved',
                grounded_on_map=False, surface_residual_m=0., inferred=True, complete_body_verified=False,
                uncertainty_m=1., shape_mode='partial', unique_support_count=unique_count,
                dimension_observed=[False, False, False], camera_partial=bool(camera_partial))
        _, _, q = fit_observed_box(points)
        raw_yaw = 2*math.atan2(q[2], q[3])
        # Both L-shape axes are candidates: a visible rear face's long edge is
        # the vehicle WIDTH, not proof that the vehicle is rotated 90 degrees.
        seeds = [reference, raw_yaw, raw_yaw+math.pi/2, *road_yaws]
        angles = (np.array([reference]) if limited and trusted is not None else
                  np.unique(np.round([seed+offset for seed in seeds for offset in (-.12, 0., .12)], 5)))
        best = None
        for yaw in angles:
            c, s = math.cos(yaw), math.sin(yaw)
            axes = np.array([[c, -s], [s, c]])
            uv = points[:, :2] @ axes
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            observed = np.r_[hi-lo, np.ptp(points[:, 2])]
            if np.any(observed > maximum+.15):
                continue
            prior = np.asarray(trusted).copy() if trusted is not None else default.copy()
            if previous and trusted is None:
                # Previously well-covered dimensions survive partial views.
                for axis in range(3):
                    observations = [item[axis] for item in previous['dimensions'] if np.isfinite(item[axis])]
                    if observations:
                        prior[axis] = max(default[axis], float(np.median(observations)))
            size = np.minimum(maximum, np.maximum(prior, observed+.03))
            footprint_evidence = bool(not camera_partial and unique_count >= 32
                and observed[0] >= .82*default[0] and observed[1] >= .82*default[1]
                and observed[2] >= .45)
            if footprint_evidence:
                # A well-covered compact car need not be forced up to a 4.6m
                # class minimum. Learn observed dimensions, not prior outputs.
                size[:2] = observed[:2]+.05
            middle = (lo+hi)/2
            sensor = np.asarray(sensor_world)[:2] @ axes
            anchor = middle.copy()
            completed_axes = []
            for axis in range(2):
                if observed[axis] < .8*size[axis]:
                    # Extend behind the observed near face, away from the
                    # sensor, rather than inflating symmetrically toward ego.
                    anchor[axis] = lo[axis]+size[axis]/2 if sensor[axis] < middle[axis] else hi[axis]-size[axis]/2
                    completed_axes.append(axis)
            bottom = float(points[:, 2].min())-.08
            grounded = ground is not None and -.25 <= points[:, 2].min()-ground <= .8
            if grounded:
                bottom = ground
                size[2] = min(maximum[2], max(size[2], float(points[:, 2].max()-bottom)+.03))
            center = np.r_[anchor @ axes.T, bottom+size[2]/2]
            local = uv-anchor
            distance_to_face = np.min(np.abs(np.abs(local)-size[:2]/2), axis=1)
            outside = np.linalg.norm(np.maximum(np.abs(local)-size[:2]/2, 0.), axis=1)
            residual = float(np.minimum(distance_to_face, .6).mean()+2*np.minimum(outside, 1.).mean())
            score = residual+.16*angle_error(yaw, reference)
            if road_yaws:
                score += .08*min(angle_error(yaw, direction) for direction in road_yaws)
            if project_box is not None:
                penalty = project_box(box_corners(center, size, yaw))
                if penalty is not None:
                    score += .2*float(penalty)
            if best is None or score < best[0]:
                best = (score, center, size, float(yaw), observed, completed_axes, grounded, residual,
                        footprint_evidence)
        if best is None:
            return None
        score, center, size, yaw, observed, completed_axes, grounded, residual, footprint_evidence = best
        if residual > .55:
            return None
        history = previous['dimensions'] if previous else deque(maxlen=20)
        hits = previous.get('footprint_hits', 0) if previous else 0
        new_observation = previous is None or stamp_s-previous['stamp'] >= .03
        if footprint_evidence and new_observation:
            history.append([float(observed[0]+.05), float(observed[1]+.05), float(size[2])])
            hits += 1
            if hits >= 3:
                trusted = np.median(np.asarray(history), axis=0)
        elif not footprint_evidence and trusted is None:
            hits = 0
            history.clear()
        trusted_yaw = yaw if footprint_evidence and trusted is not None else previous.get('trusted_yaw') if previous else None
        self.history[key] = dict(stamp=stamp_s, measured_center=measured_center, yaw=yaw, dimensions=history,
            label=label, footprint_hits=hits, trusted_size=None if trusted is None else np.asarray(trusted).tolist(),
            trusted_yaw=trusted_yaw, partial=False)
        uncertain = bool(completed_axes or observed[2] < .8*size[2])
        return dict(center=center.tolist(), size=size.tolist(), yaw=yaw,
            observed_size_along_body_axes=observed.tolist(), completed_axes=completed_axes,
            shape_source='confirmed_footprint_history' if trusted is not None else 'observations+class_prior',
            heading_source='confirmed_shape_history' if limited and trusted is not None else
                'history+geometry' if previous else 'map+geometry' if road_yaws else 'ego_reference+geometry',
            grounded_on_map=bool(grounded), surface_residual_m=residual,
            inferred=uncertain, complete_body_verified=False,
            uncertainty_m=.15+(.45 if uncertain else .1)+min(.5, residual),
            shape_mode='tracked_footprint' if trusted is not None else 'inferred',
            unique_support_count=unique_count, dimension_observed=[trusted is not None, trusted is not None, False],
            camera_partial=bool(camera_partial))
