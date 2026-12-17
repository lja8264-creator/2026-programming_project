"""Fresh measured-motion speed ceiling using nominal velocity response.

The emergency guardian remains separate. In particular this helper exports
neither the nominal model's emergency flag nor any stop, latch, or activation
permission. Its caller only lowers an otherwise independently valid target.
"""
import math
import numpy as np

from morai_common.safety import braking_envelope


def _finite(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and math.isfinite(value))


def nominal_speed_ceiling(pose, objects, envelope, requested_mps, curvature, sensor_age,
                          reaction=.35, planning_deceleration=1., clearance=1.5):
    """Return JSON-safe speed-only evidence; propagate geometry failures.

    All inputs are SI in one world frame. Freshness, map/frame identity and
    authorization belong to the caller. ``planning_deceleration`` models the
    ordinary velocity response; it does not change emergency braking policy.
    """
    pose = np.asarray(pose, dtype=float)
    if (pose.shape != (4,) or not np.isfinite(pose).all()
            or not _finite(requested_mps) or requested_mps < 0
            or not _finite(curvature) or not _finite(sensor_age) or sensor_age < 0
            or any(not _finite(value) or value <= 0
                   for value in (reaction, planning_deceleration, clearance))):
        raise ValueError('Invalid nominal speed governor input')
    for key, zero_allowed in (('front', False), ('rear', True), ('half_width', False),
                              ('margin', True), ('step', False)):
        value = getattr(envelope, key)
        if not _finite(value) or value < 0 or not zero_allowed and value == 0:
            raise ValueError('Invalid nominal vehicle envelope: '+key)
    # Keep the existing occupied polygons and sweep, including their failures.
    # Only the requested positive speed ceiling is consumed from this model.
    result = braking_envelope(pose, objects, envelope, requested_mps, curvature,
                              sensor_age, reaction, planning_deceleration, clearance)
    target = result['speed_cap_mps']
    if not _finite(target) or not 0 <= target <= requested_mps:
        raise ValueError('Invalid nominal speed ceiling result')
    limit = result['safe_speed_limit_mps']
    return dict(target_speed_mps=float(target), limit_mps=float(limit) if math.isfinite(limit) else None,
                clearance_m=result['clearance_m'], model='NOMINAL_SPEED_CEILING',
                speed_ceiling_only=True, planning_deceleration_mps2=float(planning_deceleration),
                reaction_s=float(reaction), sensor_age_s=float(sensor_age))
