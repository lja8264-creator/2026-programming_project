"""Planner output must match what the executor will accept and limit itself.

1. A held curve the selector validated under the route (physical) curvature
   limit must not be published as FOLLOW_LOCAL, which the executor rechecks
   under the stricter lattice limit and rejects forever (STEERING_LIMIT).
2. An aged plain global window is re-extended and window-capped by the
   executor on the live pose; the planner must not cap it from its snapshot.
3. A lead-follow braking prefix whose snapshot window is exhausted is handed
   to the executor at a small positive speed instead of BLOCKED.
"""
import math
import numpy as np
import pytest

from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector, FOLLOW_PREFIX_HANDOFF_MPS
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from morai_navigation.turn_connector import bounded_curvature


class BroadRoad:
    def contains(self, points, yaw):
        return bool(np.isfinite(points).all())

    def clearance(self, points, yaw):
        return np.full(points.shape[:-1], 20.)


def selector(**flags):
    reference = np.c_[np.arange(0., 80.25, .25), np.zeros(321)]
    cfg = InspectionConfig(front=3.5, rear=1.2, half_width=1.05, smooth_global_return_enabled=True,
                           return_curvature_ratio=.98)
    s = LocalRouteSelector(reference, BroadRoad(), cfg, obstacle_follow_gap_m=3.)
    for k, v in flags.items():
        setattr(s, k, v)
    return s


def arc(curvature, length=20., step=.25):
    s = np.arange(0., length + 1e-9, step)
    if curvature == 0:
        xy = np.c_[s, np.zeros_like(s)]; yaw = np.zeros_like(s)
    else:
        r = 1. / curvature; yaw = s * curvature
        xy = np.c_[r * np.sin(yaw), r * (1 - np.cos(yaw))]
    return dict(xy=xy, yaw=yaw, offset=0.)


class FakeLogger:
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass


class FakePlanner:
    match_executor_curvature = LatticeRoutePlanner.match_executor_curvature

    def __init__(self, sel):
        self.selector = sel

    def get_logger(self):
        return FakeLogger()


def test_executor_curvature_limit_follows_wire_status():
    s = selector()
    lattice = min(s.cfg.max_curvature, s.cfg.route_curvature_limit)
    assert s.executor_curvature_limit('FOLLOW_LOCAL') == lattice
    assert s.executor_curvature_limit('FOLLOW_LOCAL:BRAKING_PREFIX') == lattice
    assert s.executor_curvature_limit('RETURN_GLOBAL') == s.cfg.route_curvature_limit
    assert s.executor_curvature_limit('FOLLOW_GLOBAL') == s.cfg.route_curvature_limit
    assert s.executor_curvature_limit('RETURN_GLOBAL_SMOOTH') == pytest.approx(s.cfg.route_curvature_limit * .98)


def test_sharp_held_return_curve_is_relabelled_not_deadlocked():
    s = selector(); planner = FakePlanner(s)
    path = arc(.14)                       # live case: 0.140/m vs lattice 0.13/m
    assert not bounded_curvature(path['xy'], path['yaw'], s.executor_curvature_limit('FOLLOW_LOCAL'))
    execution = dict(state='FOLLOW_LOCAL', path=path)
    planner.match_executor_curvature(execution, path)
    assert execution['wire_state'] == 'RETURN_GLOBAL'
    assert execution['executor_curvature_match']['action'] == 'RELABEL'


def test_ordinary_local_curve_is_unchanged():
    s = selector(); planner = FakePlanner(s)
    path = arc(.08); execution = dict(state='FOLLOW_LOCAL', path=path)
    planner.match_executor_curvature(execution, path)
    assert 'wire_state' not in execution and 'executor_curvature_match' not in execution


def test_infeasible_curve_drops_held_path():
    s = selector(); planner = FakePlanner(s)
    s.active = dict(marker=True)
    path = arc(.40); execution = dict(state='FOLLOW_LOCAL', path=path)
    with pytest.raises(ValueError, match='EXECUTOR_STEERING_LIMIT'):
        planner.match_executor_curvature(execution, path)
    assert s.active is None


def short_window(length):
    p = arc(0., length); p.update(window_limited=True, global_follow=True)
    return p


def test_aged_global_window_not_capped_when_executor_owns_it():
    pose = np.array([0., 0., 0., 8.9])
    p = short_window(16.6)
    old = selector().window_speed(p, pose, 16.67, 'FOLLOW_GLOBAL', False)
    new = selector(executor_owns_global_window=True).window_speed(p, pose, 16.67, 'FOLLOW_GLOBAL', False)
    assert old < 6.                       # the 18:25:33 4.7 m/s cap
    assert new == pytest.approx(16.67)


def test_global_window_still_capped_for_terminal_braking_or_offset():
    pose = np.array([0., 0., 0., 8.9])
    s = selector(executor_owns_global_window=True)
    p = short_window(16.6)
    assert s.window_speed(p, pose, 16.67, 'FOLLOW_GLOBAL', True) < 6.
    assert s.window_speed(dict(p, braking_prefix=True), pose, 16.67, 'FOLLOW_GLOBAL', False) < 6.
    assert s.window_speed(dict(p, offset=1.5), pose, 16.67, 'FOLLOW_GLOBAL', False) < 6.
    assert s.window_speed(p, pose, 16.67, 'FOLLOW_LOCAL', False) < 6.


def test_exhausted_follow_prefix_hands_off_to_executor():
    pose = np.array([0., 0., 0., 6.])
    p = short_window(3.); p.update(braking_prefix=True)
    assert selector().window_speed(p, pose, 8., 'FOLLOW_GLOBAL', False) == 0.
    s = selector(executor_owns_follow_prefix=True)
    assert s.window_speed(p, pose, 8., 'FOLLOW_GLOBAL', False) == pytest.approx(FOLLOW_PREFIX_HANDOFF_MPS)
    assert s.window_speed(p, pose, 8., 'FOLLOW_GLOBAL', True) == 0.          # real destination still stops
    assert s.window_speed(dict(p, braking_prefix=False), pose, 8., 'FOLLOW_LOCAL', False) == 0.


class LaneRoad(BroadRoad):
    """Straight lane |y|<=1.75 plus a junction surface the lane check ignores."""
    def contains(self, points, yaw):
        return bool(np.all(np.abs(np.asarray(points)[..., 1]) <= 4.))

    def clearance(self, points, yaw):
        return 1.75 - np.abs(np.asarray(points)[..., 1])


def lane_selector(margin):
    reference = np.c_[np.arange(0., 80.25, .25), np.zeros(321)]
    cfg = InspectionConfig(front=3.5, rear=1.2, half_width=1.05)
    s = LocalRouteSelector(reference, LaneRoad(), cfg)
    s.avoidance_lane_only_margin_m = margin
    return s


def detour(offset):
    x = np.arange(0., 30.25, .25)
    u = np.clip((x - 5.) / 20., 0., 1.)
    y = offset * (1 - np.cos(np.pi * u)) / 2.
    yaw = np.arctan(np.gradient(y, x))
    return dict(xy=np.c_[x, y], yaw=yaw, offset=offset, ordinary_avoidance=True)


def test_detour_outside_lane_rejected_inside_lane_kept():
    pose = np.array([0., 0., 0., 0.])
    s = lane_selector(.15)
    assert s.validate(detour(.9), pose, [])[1] == 'AVOIDANCE_OUTSIDE_LANE'   # body edge at 1.95 m
    assert s.validate(detour(.4), pose, [])[0]                               # edge 1.45 m, margin .30
    assert lane_selector(None).validate(detour(.9), pose, [])[0]             # disabled: junction surface allowed


def test_global_follow_not_subject_to_lane_only_check():
    pose = np.array([0., 0., 0., 0.])
    p = detour(.9); p.update(global_follow=True, ordinary_avoidance=False, offset=0.)
    assert lane_selector(.15).validate(p, pose, [])[1] != 'AVOIDANCE_OUTSIDE_LANE'
