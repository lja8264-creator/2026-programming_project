"""Optional Gym-only excursion shaping; never produces vehicle commands.

Bounds describe body corners in the target rear-axle frame, in metres.
They supplement the physical map checks, which always retain precedence.
"""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import rotation

SCHEMA = 'parking_maneuver_limits_v1'


def validate_limits(config):
    rule = config.get('training_maneuver_limits')
    if rule is None:
        return
    if not isinstance(rule, dict) or rule.get('schema') != SCHEMA:
        raise ValueError('Invalid training maneuver limits schema')
    positive = ('margin_m', 'start_margin_m', 'outside_timeout_s', 'no_progress_s',
                'position_progress_m', 'angle_progress_rad', 'away_tolerance_m')
    nonnegative = ('penalty_grace_s',)
    negative = ('penalty_per_m_s', 'termination_penalty')
    for key in positive+nonnegative+negative:
        value = rule.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Invalid training maneuver limits: '+key)
        if (key in positive and value <= 0 or key in nonnegative and value < 0
                or key in negative and value >= 0):
            raise ValueError('Invalid training maneuver limits: '+key)
    if rule['penalty_grace_s'] >= rule['outside_timeout_s']:
        raise ValueError('Maneuver penalty grace must precede termination')
    bounds = rule.get('bounds_by_target')
    known = {b['id'] for b in config['layout']['bays']}
    if not isinstance(bounds, dict) or set(bounds) != known:
        raise ValueError('Training maneuver limits require bounds for every target')
    for value in bounds.values():
        a = np.asarray(value, float)
        if a.shape != (4,) or not np.isfinite(a).all() or not (a[0] < a[1] and a[2] < a[3]):
            raise ValueError('Invalid target maneuver bounds')


@dataclass(frozen=True)
class Excursion:
    excess_m: float = 0.
    outside_s: float = 0.
    no_progress_s: float = 0.
    penalty: float = 0.
    departure: bool = False


class ManeuverMonitor:
    def __init__(self, rule, target_id, goal, initial_body, distance, angle):
        self.rule = rule
        self.goal = np.asarray(goal, float).copy()
        self.turn = rotation(self.goal[2])
        base = np.asarray(rule['bounds_by_target'][target_id], float)
        q = self.local(initial_body)
        # The legitimate initial body and final pose can never start outside
        # the training envelope. Physical map validity is still checked by Gym.
        margin = rule['margin_m']; start = rule['start_margin_m']
        self.bounds = np.array([min(base[0]-margin, q[:, 0].min()-start),
                                max(base[1]+margin, q[:, 0].max()+start),
                                min(base[2]-margin, q[:, 1].min()-start),
                                max(base[3]+margin, q[:, 1].max()+start)])
        self.position_mark = self.best_distance = float(distance)
        self.angle_mark = float(angle)
        self.outside_s = self.no_progress_s = 0.
        self.status = Excursion()

    def local(self, body):
        return (np.asarray(body, float)-self.goal[:2])@self.turn

    def update(self, body, distance, angle, elapsed, *, eligible=True):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid maneuver monitoring interval')
        q = self.local(body); b = self.bounds
        if not np.isfinite(q).all() or not all(math.isfinite(x) for x in (distance, angle)):
            raise ValueError('Invalid maneuver monitoring state')
        dx = max(b[0]-float(q[:, 0].min()), float(q[:, 0].max())-b[1], 0.)
        dy = max(b[2]-float(q[:, 1].min()), float(q[:, 1].max())-b[3], 0.)
        excess = math.hypot(dx, dy)
        position_progress = distance <= self.position_mark-self.rule['position_progress_m']
        angle_progress = angle <= self.angle_mark-self.rule['angle_progress_rad']
        if position_progress:
            self.position_mark = distance
        if angle_progress:
            self.angle_mark = angle
        self.best_distance = min(self.best_distance, distance)
        self.no_progress_s = 0. if position_progress or angle_progress else self.no_progress_s+elapsed
        previous = self.outside_s
        self.outside_s = previous+elapsed if eligible and excess > 1e-9 else 0.
        grace = self.rule['penalty_grace_s']
        charged = max(0., self.outside_s-grace)-max(0., previous-grace) if self.outside_s else 0.
        departure = (eligible and self.outside_s+1e-9 >= self.rule['outside_timeout_s']
                     and self.no_progress_s+1e-9 >= self.rule['no_progress_s']
                     and distance > self.best_distance+self.rule['away_tolerance_m'])
        self.status = Excursion(excess, self.outside_s, self.no_progress_s,
                                self.rule['penalty_per_m_s']*excess*charged, departure)
        return self.status
