"""Training costs for repeated closed manoeuvres and missed parking stops.

There are no action restrictions or positive rewards. A gear change alone is
not a cycle: the same gear, position and heading must recur repeatedly.
"""
from collections import deque
import math


class ManeuverQuality:
    def __init__(self, rule):
        self.rule = dict(rule)
        for key in ('position_tolerance_m','yaw_tolerance_deg','cycle_cost','missed_stop_cost'):
            if not math.isfinite(rule[key]) or rule[key] <= 0:
                raise ValueError('Invalid manoeuvre quality setting: '+key)
        if not isinstance(rule['free_repeats'],int) or rule['free_repeats']<0:
            raise ValueError('free_repeats must be a nonnegative integer')
        self.events = deque(maxlen=8)
        self.repeats = 0
        self.best_error = math.inf

    def update(self, before, *, shifted, ready_before, ready_after, success, pose_error=None):
        cycle = 0.
        if shifted:
            similar = any(
                before.gear == gear and
                math.hypot(before.x-x, before.y-y) < self.rule['position_tolerance_m'] and
                abs(math.atan2(math.sin(before.yaw-yaw),math.cos(before.yaw-yaw))) < math.radians(self.rule['yaw_tolerance_deg'])
                for x,y,yaw,gear in self.events)
            progress=pose_error is not None and pose_error<self.best_error-.015
            if progress:self.best_error=float(pose_error)
            self.repeats = self.repeats+1 if similar and not progress else 0
            self.events.append((before.x,before.y,before.yaw,before.gear))
            if self.repeats > self.rule['free_repeats']:
                cycle = -self.rule['cycle_cost']
        missed = -self.rule['missed_stop_cost'] if ready_before and not ready_after and not success else 0.
        return dict(maneuver_cycle=cycle, missed_parking_stop=missed)
