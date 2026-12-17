"""Recheck a finite safe subset of an otherwise colliding world trajectory.

This grants no exception to obstacle, entry, road, curvature, or body checks.
It never removes an obstacle or extends geometry. The endpoint is temporary,
so the existing finite-prefix braking reserve applies, never terminal cruise.
"""
import hashlib
import math

import numpy as np

from morai_common.collision import collision_mask, trajectory_collides


def _digest(xy):
    return hashlib.sha256(np.asarray(xy, dtype='<f8').tobytes()).hexdigest()


def checked_forward_remainder(path, pose, objects, cfg, validate):
    """Remove only proven past-only hits, keeping an exact forward subset.

    Current occupancy remains authoritative. A separate continuous sweep from
    the actual current body into the first retained original sample closes the
    entry gap; the original complete validator then checks the whole future.
    No endpoint, object, margin, terminal flag, or path sample is synthesized.
    """
    audit = dict(model='CHECKED_FORWARD_REMAINDER', accepted=False)
    try:
        xy, yaw, pose = np.asarray(path['xy'], float), np.asarray(path['yaw'], float), np.asarray(pose, float)
        if (xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= 1000 or yaw.shape != (len(xy),)
                or pose.shape != (4,) or not all(np.isfinite(v).all() for v in (xy, yaw, pose))):
            raise ValueError('Invalid source geometry')
        valid, reason = validate(path, pose, objects)
        audit['original_validation_reason'] = reason
        if valid or reason != 'FULL_BODY_COLLISION':
            audit['reason'] = 'NOT_FULL_BODY_COLLISION'
            return None, audit
        if not getattr(cfg, 'continuous_polygon_sweep', False):
            audit['reason'] = 'CONTINUOUS_SWEEP_UNAVAILABLE'
            return None, audit
        if collision_mask(pose[None, :2], pose[None, 2], objects, cfg).any():
            audit['reason'] = 'CURRENT_BODY_OCCUPIED'
            return None, audit
        delta = np.diff(xy, axis=0); length = np.linalg.norm(delta, axis=1)
        if np.any(length <= 1e-6) or np.any(length > 1.):
            raise ValueError('Disconnected source geometry')
        fraction = np.clip(np.sum((pose[:2]-xy[:-1])*delta, axis=1)/length**2, 0., 1.)
        projected = xy[:-1]+fraction[:, None]*delta
        distance = np.linalg.norm(projected-pose[:2], axis=1)
        segment = int(np.argmin(distance)); nearby = np.flatnonzero(distance <= .5+1e-6)
        if distance[segment] > .5 or (len(nearby) > 1 and np.any(np.diff(nearby) > 1)):
            audit['reason'] = 'ENTRY_PROJECTION_UNAVAILABLE_OR_AMBIGUOUS'
            return None, audit
        start = segment+1+(1 if fraction[segment] >= 1.-1e-9 else 0)
        if len(xy)-start < 3:
            audit['reason'] = 'INSUFFICIENT_FORWARD_REMAINDER'
            return None, audit
        hits = collision_mask(xy, yaw, objects, cfg)
        # The projection-containing swept interval is not certified history.
        # This rescue is deliberately narrower than checking a new shortcut:
        # every original hit must precede that entire interval.
        if not hits.any() or hits[segment:].any():
            audit['reason'] = 'FUTURE_COLLISION_OR_NO_PRESENT_PAST_HIT'
            return None, audit
        bridge_xy = np.vstack((pose[:2], xy[start])); bridge_yaw = np.array([pose[2], yaw[start]])
        if np.linalg.norm(bridge_xy[1]-bridge_xy[0]) <= 1e-6:
            audit['reason'] = 'DEGENERATE_ENTRY_CONNECTOR'
            return None, audit
        if trajectory_collides(bridge_xy, bridge_yaw, objects, cfg, pose[3]):
            audit['reason'] = 'CURRENT_TO_FORWARD_ENTRY_COLLISION'
            return None, audit
        remainder = dict(path, xy=xy[start:].copy(), yaw=yaw[start:].copy())
        valid, reason = validate(remainder, pose, objects)
        audit['forward_validation_reason'] = reason
        if not valid:
            audit['reason'] = 'FORWARD_RECHECK_FAILED'
            return None, audit
        arc = np.r_[0., np.cumsum(length)]
        audit.update(accepted=True, reason='PAST_ONLY_HIT_WITH_CHECKED_FORWARD_ENTRY', source_start_index=start,
                     source_point_count=len(xy), forward_point_count=len(remainder['xy']),
                     removed_history_arc_m=float(arc[start]), projected_progress_m=float(arc[segment]+fraction[segment]*length[segment]),
                     lateral_error_m=float(distance[segment]), source_geometry_digest=_digest(xy),
                     forward_geometry_digest=_digest(remainder['xy']))
        return remainder, audit
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
        audit['reason'] = 'FORWARD_CALCULATION_UNAVAILABLE'
        return None, audit


def checked_collision_prefix(path, pose, objects, cfg, validate, finite_prefix_speed, speed_mps, *, allow_prediction=False):
    """Return (fully checked prefix or None, nonincreased target, JSON evidence).

    ``validate`` and ``finite_prefix_speed`` are the caller's original complete
    validator and braking policy. Opt-in prediction prefixes include every
    original arrival-time hypothesis and revalidate the truncated geometry.
    A successful prefix contains
    exactly original XY/yaw samples strictly before the first colliding swept
    interval, including its actual entry, and is revalidated with ALL objects.
    """
    evidence = dict(model='CHECKED_COLLISION_PREFIX', accepted=False, terminal=False)
    try:
        speed = float(speed_mps)
        if isinstance(speed_mps, (bool, np.bool_)) or not math.isfinite(speed) or speed < 0.:
            raise ValueError('Invalid source target')
        xy, yaw, pose = np.asarray(path['xy'], float), np.asarray(path['yaw'], float), np.asarray(pose, float)
        if (xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= 1000 or
                yaw.shape != (len(xy),) or pose.shape != (4,) or
                not all(np.isfinite(v).all() for v in (xy, yaw, pose))):
            raise ValueError('Invalid source geometry')
        distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if np.any(distance <= 1e-6) or np.any(distance > 1.):
            raise ValueError('Disconnected source geometry')
        arc = np.r_[0., np.cumsum(distance)]
        evidence.update(source_geometry_digest=_digest(xy), source_point_count=len(xy),
                        source_length_m=float(arc[-1]), source_target_speed_mps=speed)
        valid, reason = validate(path, pose, objects)
        evidence['original_validation_reason'] = reason
        if valid or reason != 'FULL_BODY_COLLISION':
            evidence['reason'] = 'NOT_FULL_BODY_COLLISION'
            return None, speed, evidence
        if collision_mask(pose[None, :2], pose[None, 2], objects, cfg).any():
            evidence['reason'] = 'CURRENT_BODY_OCCUPIED'
            return None, speed, evidence
        mask, hits = collision_mask(xy, yaw, objects, cfg, return_obstacles=True)
        present_hit=bool(mask.any())
        if allow_prediction:
            # Match trajectory_collides' present, comfort-arrival and fixed
            # cruise coverage, including 0.25 s motion uncertainty. A moving
            # crossing in a distant tail does not invalidate its clear entry.
            from morai_common.safety import arrival_times
            if getattr(cfg,'highway_mode',False):
                target=getattr(cfg,'cruise_mps',30./3.6)
            else:
                curvature=float(np.max(np.abs(np.gradient(yaw,arc))))
                target=min(getattr(cfg,'cruise_mps',30./3.6),np.sqrt(1.5/max(curvature,1e-6)))
            targets=[target]
            if getattr(cfg,'fixed_cruise_speed',False):targets.append(getattr(cfg,'cruise_mps',30./3.6))
            for target in targets:
                future=arrival_times(arc,abs(pose[3]),target)+.25
                predicted,which=collision_mask(xy,yaw,objects,cfg,future,.25,return_obstacles=True)
                mask|=predicted;hits|=which
        evidence['prediction_approach_enabled']=bool(allow_prediction)
        evidence['prediction_only_hit']=bool(mask.any() and not present_hit)
        indices = np.flatnonzero(mask)
        if not len(indices):
            evidence['reason'] = 'PREDICTION_ONLY_OR_NO_PRESENT_COLLISION'
            return None, speed, evidence
        stop = int(indices[0])
        evidence.update(first_collision_index=stop, first_collision_station_m=float(arc[stop]),
                        collision_obstacle_ids=[int(obj['id']) if isinstance(obj.get('id'), (int, np.integer))
                                                else None for obj, hit in zip(objects, hits) if hit],
                        collision_source_ids=[int(obj['source_id']) if isinstance(obj.get('source_id'), (int, np.integer))
                                              else None for obj, hit in zip(objects, hits) if hit])
        if stop < 3:
            evidence['reason'] = 'INSUFFICIENT_CLEAR_PREFIX'
            return None, speed, evidence
        prefix = dict(path, xy=xy[:stop].copy(), yaw=yaw[:stop].copy(), window_limited=True,
                      braking_prefix=True, terminal=False)
        if 'end_station' in path:
            end = float(path['end_station'])
            if not math.isfinite(end):
                raise ValueError('Invalid source end station')
            # Restrict metadata as well as geometry. The physical prefix end
            # and its exact local arc below remain the authoritative endpoint.
            prefix['end_station'] = max(0., end-float(arc[-1]-arc[stop-1]))
        valid, reason = validate(prefix, pose, objects)
        evidence['prefix_validation_reason'] = reason
        if not valid:
            evidence['reason'] = 'PREFIX_RECHECK_FAILED'
            return None, speed, evidence
        capped = float(finite_prefix_speed(prefix, pose, speed))
        if not math.isfinite(capped) or capped < 0. or capped > speed+1e-9:
            raise ValueError('Invalid finite-prefix speed cap')
        capped = min(speed, capped)
        if allow_prediction:
            from dataclasses import replace
            if trajectory_collides(prefix['xy'],prefix['yaw'],objects,replace(cfg,cruise_mps=capped),pose[3]):
                evidence['reason']='CAPPED_TARGET_MOTION_COLLISION'
                return None, speed, evidence
        if capped <= 1e-6:
            evidence['reason'] = 'FINITE_PATH_BRAKING_LIMIT'
            return None, speed, evidence
        evidence.update(accepted=True, reason='FULLY_VALIDATED_BRAKING_PREFIX', prefix_point_count=stop,
                        prefix_length_m=float(arc[stop-1]), prefix_end_xy=xy[stop-1].tolist(),
                        prefix_geometry_digest=_digest(prefix['xy']), target_speed_mps=capped)
        return prefix, capped, evidence
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
        evidence['reason'] = 'PREFIX_CALCULATION_UNAVAILABLE'
        return None, 0., evidence
