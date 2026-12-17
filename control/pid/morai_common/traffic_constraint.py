"""Validate a route-bound behavior speed ceiling; no ROS imports."""
import math


def traffic_constraint_limit(payload, now, received_age, route_stamp, map_id, frame, maximum_mps):
    try:
        if not isinstance(payload, dict):raise ValueError('missing')
        if payload['route_stamp'] != list(route_stamp) or payload['map_id'] != map_id or payload['frame_id'] != frame:
            raise ValueError('route/map/frame mismatch')
        stamp = payload['stamp'];state_stamp = payload['state_stamp']
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (stamp, state_stamp, received_age)):
            raise ValueError('invalid timestamp')
        if not 0 <= now-stamp <= .3 or not 0 <= received_age <= .3 or not 0 <= now-state_stamp <= .3:
            raise ValueError('stale')
        cap = payload['speed_limit_mps']
        if payload['input_valid'] is not True or type(cap) not in (int, float) or not math.isfinite(cap) or not 0 <= cap <= maximum_mps+1e-6:
            raise ValueError('invalid ceiling')
        if type(payload['stop']) is not bool or payload['stop'] and cap > 1e-6:
            raise ValueError('invalid stop ceiling')
        return min(cap, maximum_mps), str(payload['state'])
    except (KeyError, TypeError, ValueError) as error:
        return 0., 'FSM_INPUT_INVALID: '+str(error)
