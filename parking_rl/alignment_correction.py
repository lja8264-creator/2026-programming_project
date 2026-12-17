"""Opt-in offline credit for new alignment improvements near a parking goal.

The tracker never changes actions. A single joint best-so-far error prevents
steering oscillations and trading heading against lateral error from farming
credit. Backing away within the correction region need not earn distance credit
to earn alignment credit; physical limits still belong to the environment.
"""
import math
import numpy as np
from .geometry import rotation, wrap


def validate(config):
    rule = config.get('alignment_correction_training')
    if rule is None:
        return
    if not isinstance(rule, dict) or rule.get('schema') != 'parking_alignment_correction_v1':
        raise ValueError('Invalid alignment correction schema')
    for key in ('radius_m', 'retreat_allowance_m', 'angle_weight', 'lateral_weight',
                'max_bonus', 'near_stall_timeout_s'):
        value = rule.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid alignment correction '+key)
    timeout = config.get('unproductive_stop_training', {}).get('stall_timeout_s')
    if timeout is not None and rule['near_stall_timeout_s'] < timeout:
        raise ValueError('Correction must not shorten the existing stall allowance')


class AlignmentCorrection:
    def __init__(self, rule, pose, goal):
        self.rule = dict(rule)
        self.goal = np.asarray(goal, float).copy()
        self.best_error = None
        self.closest_distance = math.inf
        self.total_bonus = 0.
        self.update(pose, eligible=True, initialize=True)

    def measure(self, pose):
        pose = np.asarray(pose, float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('Invalid correction pose')
        local = (pose[:2]-self.goal[:2]) @ rotation(self.goal[2])
        distance = float(np.linalg.norm(local))
        angle = abs(wrap(pose[2]-self.goal[2]))
        lateral = abs(float(local[1]))
        return distance, angle, lateral

    def active(self, pose):
        distance, _, _ = self.measure(pose)
        return (distance <= self.rule['radius_m'] and
                distance <= self.closest_distance+self.rule['retreat_allowance_m'])

    def update(self, pose, *, eligible=True, initialize=False):
        distance, angle, lateral = self.measure(pose)
        if not eligible:
            return 0.
        self.closest_distance = min(self.closest_distance, distance)
        if not self.active(pose):
            return 0.
        error = self.rule['angle_weight']*angle+self.rule['lateral_weight']*lateral
        if self.best_error is None or initialize:
            self.best_error = error
            return 0.
        gain = max(0., self.best_error-error)
        self.best_error = min(self.best_error, error)
        if gain < 1e-9:
            return 0.
        bonus = min(gain, max(0., self.rule['max_bonus']-self.total_bonus))
        self.total_bonus += bonus
        return bonus
