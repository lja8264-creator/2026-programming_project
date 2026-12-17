"""Consume a sampled guard speed envelope at the moving vehicle position.

This pure speed restriction does not validate or authorize a path. The caller
must bind it to its original candidate/route/map and take the minimum with the
existing scalar target. Invalid or ambiguous input adds no extra restriction;
the normal path validation, data watchdogs and independent guardian remain.
"""
import math
import numpy as np


SCHEMA = 'moving-guard-v1'
_EPS = 1e-6


def _number(value, minimum=0.):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value) and value >= minimum)


def _geometry(value):
    xy = np.asarray(value, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= 1000
            or not np.isfinite(xy).all()):
        raise ValueError('Invalid profile polyline')
    delta = np.diff(xy, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= _EPS) or np.any(length > 1.5):
        raise ValueError('Disconnected profile polyline')
    return xy, delta, length, np.r_[0., np.cumsum(length)]


def _project(geometry, pose, maximum_error):
    xy, delta, length, arc = geometry
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4,) or not np.isfinite(pose).all():
        raise ValueError('Invalid profile pose')
    raw = np.sum((pose[:2]-xy[:-1])*delta, axis=1)/length**2
    fraction = np.clip(raw, 0., 1.)
    projected = xy[:-1]+fraction[:, None]*delta
    distance = np.linalg.norm(projected-pose[:2], axis=1)
    index = int(np.argmin(distance))
    station = arc[:-1]+fraction*length
    if distance[index] > maximum_error:
        raise ValueError('Vehicle is away from the profile')
    # A valid curved neighborhood can cover a little more arc than its chord.
    # Separate route visits, rather than its arc span, identify ambiguity.
    # Both branches need not be exactly equally near the measured position.
    alternatives = np.flatnonzero(distance <= maximum_error+_EPS)
    if len(alternatives) > 1 and np.any(np.diff(alternatives) > 1):
        raise ValueError('Ambiguous profile branch')
    forward = np.array([math.cos(pose[2]), math.sin(pose[2])])
    if np.dot(forward, delta[index]) <= 0.:
        raise ValueError('Vehicle is opposed to the profile')
    if index == len(delta)-1 and raw[index] > 1.+_EPS:
        raise ValueError('Vehicle passed the profile end')
    return float(station[index]), float(distance[index])


def build_guard_profile(xy, pose, preview, deceleration_mps2, *, max_cross_track_m=.5):
    """Return bounded JSON-safe spatial constraints, or None if unavailable.

    A report station is relative to the projection of the original preview
    pose. Rollout stations describe travelled distance rather than route arc;
    their projected world pose can move a restriction earlier, never later.
    """
    try:
        if (not isinstance(preview, dict) or not _number(deceleration_mps2)
                or deceleration_mps2 <= 0 or not _number(max_cross_track_m)
                or max_cross_track_m <= 0):
            return None
        geometry = _geometry(xy)
        origin, _ = _project(geometry, pose, max_cross_track_m)
        reserve = preview.get('deceleration_delay_reserve_m')
        horizon = preview.get('horizon_m')
        if not _number(reserve) or not _number(horizon):
            return None
        regular = preview.get('samples', [])
        rolled = preview.get('controller_rollout_samples', [])
        if not isinstance(regular, list) or not isinstance(rolled, list) or len(regular)+len(rolled) > 64:
            return None
        constraints = []
        for rollout, samples in ((False, regular), (True, rolled)):
            for sample in samples:
                if not isinstance(sample, dict):
                    return None
                station, limit = sample.get('station_m'), sample.get('guard_limit_mps')
                if not _number(station) or station > horizon+_EPS:
                    return None
                if limit is None:  # The producer represents an unbounded arc as null.
                    continue
                if not _number(limit):
                    return None
                absolute = origin+float(station)
                if absolute > geometry[3][-1]+_EPS:
                    return None
                if rollout:
                    at, _ = _project(geometry, sample.get('pose'), max_cross_track_m)
                    absolute = min(absolute, at)
                constraints.append((float(absolute), float(limit)))
        if not constraints:
            return None
        merged = []
        for station, limit in sorted(constraints):
            if merged and station-merged[-1][0] <= _EPS:
                merged[-1][1] = min(merged[-1][1], limit)
            else:
                merged.append([station, limit])
        return dict(schema=SCHEMA, xy=geometry[0].tolist(), origin_progress_m=origin,
                    delay_reserve_m=float(reserve), deceleration_mps2=float(deceleration_mps2),
                    constraints=merged)
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def moving_guard_limit(profile, pose, *, max_cross_track_m=.5):
    """Re-evaluate remaining braking distance without granting drive permission."""
    try:
        if (not isinstance(profile, dict) or profile.get('schema') != SCHEMA
                or not _number(max_cross_track_m) or max_cross_track_m <= 0):
            return None
        geometry = _geometry(profile.get('xy'))
        progress, lateral = _project(geometry, pose, max_cross_track_m)
        origin = profile.get('origin_progress_m')
        reserve, deceleration = profile.get('delay_reserve_m'), profile.get('deceleration_mps2')
        if (not all(_number(v) for v in (origin, reserve, deceleration)) or deceleration <= 0
                or origin > geometry[3][-1]+_EPS or progress < origin-_EPS):
            return None
        values = profile.get('constraints')
        if not isinstance(values, list) or not 1 <= len(values) <= 64:
            return None
        remaining = []
        for value in values:
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or not all(_number(v) for v in value) or value[0] > geometry[3][-1]+_EPS):
                return None
            if value[0] < progress-_EPS:
                continue
            available = max(0., value[0]-progress-reserve)
            cap = math.hypot(value[1], math.sqrt(2.*deceleration*available))
            if not math.isfinite(cap):
                return None
            remaining.append((cap, value[0], value[1]))
        if not remaining:
            return None
        cap, station, limit = min(remaining)
        return dict(speed_limit_mps=cap, progress_m=progress, advanced_m=max(0., progress-origin),
                    lateral_error_m=lateral, remaining_constraints=len(remaining),
                    limiting_station_m=station, limiting_guard_limit_mps=limit,
                    delay_reserve_m=reserve)
    except (TypeError, ValueError, OverflowError, IndexError):
        return None
