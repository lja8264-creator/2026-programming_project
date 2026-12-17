"""Progress rewards for approaching and entering the selected parking bay."""
import math
import numpy as np

from .aisle_starts import entrance
from .geometry import wrap


class BayEntryProgress:
    """Reward new personal bests in the fraction of the car inside its target.

    When target_yaw and max_entry_angle_rad are set (e.g., for parallel bays),
    overlap credit is gated and scaled by heading alignment so shoving the body
    in sideways earns zero bonus while aligned entry earns full credit.
    """

    def __init__(self, target, initial_body, full_credit, *, target_yaw=None, max_entry_angle_rad=None, initial_yaw=None):
        from shapely.geometry import Polygon
        self.target = Polygon(target)
        self.full_credit = full_credit
        self.target_yaw = None if target_yaw is None else float(target_yaw)
        self.max_entry_angle_rad = None if max_entry_angle_rad is None else float(max_entry_angle_rad)
        if self.max_entry_angle_rad is not None and (not math.isfinite(self.max_entry_angle_rad) or self.max_entry_angle_rad <= 0):
            raise ValueError('Invalid max_entry_angle_rad')
        self.best_fraction = self.aligned_fraction(initial_body, initial_yaw)

    def alignment_weight(self, yaw):
        if self.target_yaw is None or self.max_entry_angle_rad is None or yaw is None:
            return 1.
        error = abs(wrap(float(yaw) - self.target_yaw))
        if error >= self.max_entry_angle_rad:
            return 0.
        return 1. - error / self.max_entry_angle_rad

    def fraction_inside(self, body):
        from shapely.geometry import Polygon
        vehicle = Polygon(body)
        return min(1., self.target.intersection(vehicle).area / vehicle.area)

    def aligned_fraction(self, body, yaw=None):
        return self.fraction_inside(body) * self.alignment_weight(yaw)

    def update(self, body, clean_step, yaw=None):
        fraction = self.aligned_fraction(body, yaw)
        gain = max(0., fraction - self.best_fraction)
        self.best_fraction = max(self.best_fraction, fraction)
        return self.full_credit * gain if clean_step else 0.


class ReverseEntryProgress:
    def __init__(self, rule, bay, goal, initial):
        self.rule = rule
        for key in ('approach_max_angle_deg', 'inside_realign_min_angle_deg'):
            val = rule.get(key)
            if val is not None and (isinstance(val, bool) or not math.isfinite(float(val)) or not 0 < float(val) <= 180):
                raise ValueError(f'{key} must be in (0, 180]')
        inside_margin = rule.get('inside_boundary_margin_m')
        if inside_margin is not None and (isinstance(inside_margin, bool) or not math.isfinite(float(inside_margin)) or not 0 <= float(inside_margin) <= 1.):
            raise ValueError('inside_boundary_margin_m must be in [0, 1]')
        inside_cost = rule.get('inside_boundary_cost_per_m')
        if inside_cost is not None and (isinstance(inside_cost, bool) or not math.isfinite(float(inside_cost)) or float(inside_cost) < 0):
            raise ValueError('inside_boundary_cost_per_m must be nonnegative')
        for key in ('min_clearance_gain_m', 'min_center_gain_m', 'inside_realign_max_clearance_m',
                    'inside_realign_min_center_error_m', 'clearance_recovery_max_start_m'):
            val = rule.get(key)
            if val is not None and (isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0):
                raise ValueError(f'{key} must be positive and finite')
        worsen_deg = rule.get('max_realign_angle_worsen_deg')
        if worsen_deg is not None and (isinstance(worsen_deg, bool) or not math.isfinite(float(worsen_deg)) or not 0 <= float(worsen_deg) <= 90):
            raise ValueError('max_realign_angle_worsen_deg must be in [0, 90]')
        self.opening = entrance(bay)
        self.normal = self.opening - np.array([bay['x'], bay['y']])
        self.normal /= np.linalg.norm(self.normal)
        self.goal = np.asarray(goal[:2])
        self.yaw = bay['yaw']
        self.lateral_axis = np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        self.best_entry = np.linalg.norm(initial[:2] - self.opening)
        self.best_goal = np.linalg.norm(initial[:2] - self.goal)
        self.forward_angle = None
        self.forward_clearance = None
        self.forward_center = None
        self.forward_outside = True
        self.forward_distance = 0.
        self.reversing = False
        self.armed = False
        self.earned = 0.
        self.approach_bonus = 0.
        self.approach_earned = 0.

    def _center_error(self, pose, explicit=None):
        if explicit is not None:
            return abs(float(explicit))
        return abs(float((np.asarray(pose[:2], float) - self.goal) @ self.lateral_axis))

    def _reset_forward(self):
        self.forward_angle = None
        self.forward_clearance = None
        self.forward_center = None
        self.armed = False

    def update(self, before, after, gear, clearance_before, clearance_after, clean_step, *,
               center_error_before=None, center_error_after=None):
        rule = self.rule
        self.approach_bonus = 0.
        entry = float(np.linalg.norm(after[:2] - self.opening))
        goal = float(np.linalg.norm(after[:2] - self.goal))
        goal_progress = max(0., self.best_goal - goal)
        progress = max(0., min(self.best_entry-entry, goal_progress))
        self.best_entry = min(self.best_entry, entry)
        self.best_goal = min(self.best_goal, goal)
        outside = bool((before[:2]-self.opening) @ self.normal >= 0)

        if outside:
            margin = rule['boundary_margin_m']
            loss = max(0., min(clearance_before,margin)-min(clearance_after,margin))
            boundary_cost = -rule['boundary_cost_per_m']*loss
        else:
            inside_margin = float(rule.get('inside_boundary_margin_m') or 0.)
            inside_cost = float(rule.get('inside_boundary_cost_per_m') or 0.)
            if inside_margin > 0. and inside_cost > 0.:
                loss = max(0., min(clearance_before, inside_margin) - min(clearance_after, inside_margin))
                boundary_cost = -inside_cost * loss
            else:
                boundary_cost = 0.

        inside_min_deg = rule.get('inside_realign_min_angle_deg')
        inside_max_clr = rule.get('inside_realign_max_clearance_m')
        inside_min_ctr = rule.get('inside_realign_min_center_error_m')
        if not outside and inside_min_deg is None and inside_max_clr is None and inside_min_ctr is None:
            self._reset_forward()
            return 0., boundary_cost

        if not clean_step:
            self._reset_forward()
            return 0., boundary_cost
        travel = float((after[:2]-before[:2]) @ np.array([math.cos(before[2]),math.sin(before[2])]))
        angle = abs(wrap(after[2]-self.yaw))
        if gear==1 and travel>1e-4:
            if self.forward_angle is None or self.reversing:
                self.forward_angle = abs(wrap(before[2]-self.yaw))
                self.forward_clearance = float(clearance_before)
                self.forward_center = self._center_error(before, center_error_before)
                self.forward_outside = outside
                self.forward_distance = 0.
            self.reversing = False
            self.forward_distance += travel
            realign_needed = bool(
                self.forward_outside or outside
                or (inside_min_deg is not None and self.forward_angle >= math.radians(float(inside_min_deg)))
                or (inside_max_clr is not None and self.forward_clearance <= float(inside_max_clr))
                or (inside_min_ctr is not None and self.forward_center >= float(inside_min_ctr))
            )
            angle_improved = self.forward_angle - angle >= math.radians(rule['min_correction_deg'])
            max_worsen_rad = math.radians(float(rule.get('max_realign_angle_worsen_deg', 5.)))
            angle_not_worse = angle <= self.forward_angle + max_worsen_rad
            center_after = self._center_error(after, center_error_after)
            min_ctr_gain = rule.get('min_center_gain_m')
            center_improved = bool(
                min_ctr_gain is not None and angle_not_worse
                and self.forward_center - center_after >= float(min_ctr_gain)
            )
            min_clr_gain = rule.get('min_clearance_gain_m')
            default_clr_cap = (rule['boundary_margin_m'] if self.forward_outside
                               else float(inside_max_clr if inside_max_clr is not None else rule['boundary_margin_m']))
            clr_start_cap = float(rule.get('clearance_recovery_max_start_m', default_clr_cap))
            clearance_improved = bool(
                min_clr_gain is not None and angle_not_worse
                and self.forward_clearance <= clr_start_cap
                and center_after <= self.forward_center + .05
                and float(clearance_after) - self.forward_clearance >= float(min_clr_gain)
            )
            self.armed = bool(
                realign_needed and self.forward_distance >= rule['min_forward_m']
                and (angle_improved or center_improved or clearance_improved)
            )
        elif gear==-1 and travel < -1e-4:
            self.reversing = True
            if clearance_after >= rule['credit_clearance_m']:
                if self.armed:
                    step_progress = progress if (outside and self.forward_outside) else goal_progress
                    bonus = min(rule['max_bonus']-self.earned, rule['reward_per_m']*step_progress)
                    self.earned += bonus
                    return bonus, boundary_cost
                # Safe direct reversing can be the right choice at an already
                # aligned start outside the bay. Provide a smaller signal without requiring a shift.
                if outside:
                    max_approach_deg = rule.get('approach_max_angle_deg')
                    if max_approach_deg is None or angle <= math.radians(float(max_approach_deg)):
                        self.approach_bonus = min(rule.get('max_approach_bonus',0.)-self.approach_earned,
                                                  rule.get('approach_reward_per_m',0.)*progress)
                        self.approach_earned += self.approach_bonus
        return 0., boundary_cost
