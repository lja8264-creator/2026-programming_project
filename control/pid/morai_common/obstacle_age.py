"""Explicit simulator policy for retaining the last observed obstacle scene.

Disabling expiry never manufactures observations, empty scenes or timestamps.
Frame/map, initial observation, malformed input and collision checks still apply.
"""
import time


def age_stop_enabled(owner):
    return getattr(owner, 'obstacle_age_stop_enabled', True)


def age_limit(owner, timeout=.5):
    return timeout if age_stop_enabled(owner) else None


def receive_expired(owner, received, timeout=.5):
    return age_stop_enabled(owner) and time.monotonic() - received > timeout


def age_only_failure(status):
    prefixes = ('Canonical obstacle input invalid: ', 'Raw obstacle input invalid: ',
                'LIDAR INVALID: ', 'MERGE_INPUT_UNAVAILABLE: ')
    while True:
        prefix = next((p for p in prefixes if status.startswith(p)), None)
        if prefix is None:
            break
        status = status[len(prefix):]
    return status in ('Canonical obstacle input stale', 'Raw obstacle input stale',
                      'LIDAR STALE', 'STALE_LIDAR', 'STALE_AFTER_PROCESSING')


def retain_observation(owner, previous, incoming):
    if (age_stop_enabled(owner) or incoming.valid or previous is None or not previous.valid
            or not age_only_failure(incoming.status)
            or previous.header.frame_id != incoming.header.frame_id
            or getattr(previous, 'map_id', None) != getattr(incoming, 'map_id', None)):
        return incoming
    return previous
