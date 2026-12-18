"""Async fitting proposes geometry; current observations still authorize it.

These tests have no ROS participants or UDP endpoints. A controlled executor
separates the old fit snapshot from the observation used to publish a path.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import copy
import json
import math
from pathlib import Path
from threading import Event
import time

import numpy as np
import pytest

from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings
from morai_navigation.planner_core import Planner
from morai_navigation.turn_connector import TurnSettings, fit_turn
from morai_navigation.turn_fit_job import TurnFitJob


class ControlledExecutor:
    def __init__(self):
        self.calls = []
        self.futures = []

    def submit(self, fn, *args):
        future = Future()
        self.calls.append((fn, args))
        self.futures.append(future)
        return future


class BroadRoad:
    def contains(self, points, yaw):
        return bool(np.isfinite(points).all())

    def clearance(self, points, yaw):
        return np.full(points.shape[:-1], 20.)


def corner_selector(executor):
    """A valid straight commitment ends before an infeasible square corner."""
    straight = np.c_[np.arange(0., 20.25, .25), np.zeros(81)]
    tail = np.c_[np.full(120, 20.), np.arange(.25, 30.25, .25)]
    reference = np.vstack([straight, tail])
    cfg = InspectionConfig(front=3.5, rear=1.2, half_width=1.05)
    selector = LocalRouteSelector(reference, BroadRoad(), cfg,
        maneuver_settings=ManeuverSettings(enabled=False), turn_executor=executor)
    xy = straight[:73].copy()
    selector.active = dict(xy=xy, yaw=np.zeros(len(xy)), offset=0.,
                           end_station=18., global_follow=True)
    return selector


def update(selector, pose, objects=(), now=0., result=None):
    if result is None:
        result = inspect_candidates(pose, objects, selector.cfg,
            selector.reference, reference_source='GLOBAL_PATH')
    return selector.update(result, pose, objects, now, int(now*100))


def test_blocked_worker_does_not_block_updates_or_replace_safe_finite_prefix(monkeypatch):
    import morai_navigation.turn_fit_job as jobs
    started, release = Event(), Event()

    def blocked_fit(*args):
        started.set()
        assert release.wait(3.), 'Test did not release its blocked worker'
        return None

    monkeypatch.setattr(jobs, 'fit_turn', blocked_fit)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        selector = corner_selector(pool)
        pose = np.array([5., 0., 0., 3.])
        for now in (0., .1, .2):
            result = inspect_candidates(pose, [], selector.cfg, selector.reference,
                                        reference_source='GLOBAL_PATH')
            began = time.monotonic()
            chosen = update(selector, pose, now=now, result=result)
            assert time.monotonic()-began < .2
            assert chosen['path'] is not None and chosen['speed_mps'] > 0.
            assert chosen['path']['window_limited']
            assert chosen['path']['end_station'] == 18.
            assert selector.validate(chosen['path'], pose, [])[0]
            assert np.all(chosen['path']['xy'][:, 0] <= 18.)
        assert started.wait(.2)
        assert not selector.turn_job.future.done()
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=True)


def test_finite_prefix_brakes_for_its_actual_end_and_never_passes_a_new_wall(monkeypatch):
    import morai_navigation.local_route_core as routes
    selector = corner_selector(ControlledExecutor())
    pose = np.array([5., 0., 0., 3.])
    chosen = update(selector, pose)
    path = chosen['path']
    remaining = np.linalg.norm(np.diff(path['xy'], axis=0), axis=1).sum()
    reserve = selector.cfg.front + pose[3]*.85
    assert 0. < chosen['speed_mps'] <= math.sqrt(4.*max(0., remaining-reserve))
    # Suppress independent alternative searches to isolate reuse of this curve.
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    wall = dict(id=99, center=np.array([12., 0., 1.]),
                size=np.array([2., 50., 2.]), yaw=0.)
    stopped = update(selector, pose, [wall], now=.2)
    assert stopped['path'] is None and stopped['speed_mps'] == 0.


def test_finite_prefix_cannot_command_motion_after_its_braking_reserve_is_used(monkeypatch):
    import morai_navigation.local_route_core as routes
    selector = corner_selector(ControlledExecutor())
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    chosen = update(selector, np.array([14., 0., 0., 3.]))
    assert chosen['path'] is None and chosen['speed_mps'] == 0.


def test_failed_extension_does_not_destroy_a_validated_turn_connector_prefix(monkeypatch):
    import morai_navigation.local_route_core as routes
    selector = corner_selector(ControlledExecutor())
    original = selector.active
    curve = dict(xy=original['xy'].copy(), yaw=original['yaw'].copy(),
                 stations=original['xy'][:, 0].copy(), release_station=18.,
                 max_deviation_m=0., kind='lateral_spline')
    selector.active = dict(original, turn_connector=curve)
    selector.turn_cache = curve
    pose = np.array([5., 0., 0., 3.])
    assert selector.validate(selector.active, pose, [])[0]
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    chosen = update(selector, pose)
    assert chosen['path'] is not None, 'An invalid new tail must not erase the checked world prefix'
    assert chosen['path']['window_limited']
    assert chosen['path']['end_station'] == 18.
    assert np.all(chosen['path']['xy'][:, 0] <= 18.)
    assert selector.validate(chosen['path'], pose, [])[0]
    assert chosen['speed_mps'] > 0.


def test_completed_proposal_with_no_remaining_safe_prefix_cannot_restart_motion(monkeypatch):
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    selector = corner_selector(executor)
    original = selector.active
    proposal = dict(xy=original['xy'].copy(), yaw=original['yaw'].copy(),
                    stations=original['xy'][:, 0].copy(), release_station=18.,
                    max_deviation_m=0., kind='lateral_spline')
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    update(selector, np.array([5., 0., 0., 3.]))
    executor.futures[0].set_result(proposal)
    chosen = update(selector, np.array([18., 0., 0., 0.]), now=.1)
    assert chosen['path'] is None and chosen['speed_mps'] == 0.


def test_near_goal_finite_prefix_is_not_a_terminal_destination_path():
    seed = corner_selector(ControlledExecutor())
    # The destination is inside the ordinary lookahead, while the retained
    # executable prefix still stops before the unrepaired square corner.
    selector = LocalRouteSelector(seed.reference[:141].copy(), BroadRoad(), seed.cfg,
        maneuver_settings=ManeuverSettings(enabled=False),
        turn_executor=ControlledExecutor())
    selector.active = copy.deepcopy(seed.active)
    pose = np.array([5., 0., 0., 3.])
    result = inspect_candidates(pose, [], selector.cfg, selector.reference,
                                reference_source='GLOBAL_PATH')
    assert selector.arc[-1]-result['reference']['station'] <= result['reference']['horizon_m']+.01
    chosen = update(selector, pose, result=result)
    assert chosen['path'] is not None and chosen['path']['window_limited']
    assert chosen['path']['end_station'] < selector.arc[-1]-.01
    assert chosen['speed_mps'] > 0.
    assert not chosen['terminal'], 'A finite prefix ending before the goal must remain nonterminal'


@pytest.mark.parametrize('source', ['turn_cache', 'ordinary_commitment'])
def test_released_finite_prefix_yields_to_a_valid_fresh_central_path(source):
    """A finite cache cannot repeatedly brake after its corner is behind us."""
    reference = np.c_[np.arange(0., 100., .25), np.zeros(400)]
    cfg = InspectionConfig(front=3.5, rear=1.2, half_width=1.05)
    selector = LocalRouteSelector(reference, BroadRoad(), cfg,
        maneuver_settings=ManeuverSettings(enabled=False),
        turn_executor=ControlledExecutor())
    xy = reference[:101].copy()
    xy[:, 1] = .02*np.maximum(0., xy[:, 0]-10.)
    yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    curve = dict(xy=xy, yaw=yaw, stations=reference[:101, 0].copy(),
                 release_station=10., max_deviation_m=.3, kind='lateral_spline')
    if source == 'turn_cache':
        selector.turn_cache = curve
        selector.active = dict(xy=xy, yaw=yaw, offset=0., end_station=25.,
                               global_follow=True, turn_connector=curve)
    else:
        selector.active = dict(xy=xy, yaw=yaw, offset=0., end_station=25.,
                               global_follow=True)
    pose = np.array([20., .2, math.atan(.02), 3.])
    result = inspect_candidates(pose, [], cfg, reference, reference_source='GLOBAL_PATH')
    station, horizon = result['reference']['station'], result['reference']['horizon_m']
    assert station > curve['release_station']
    central = result['paths'][len(result['paths'])//2]
    assert selector.validate(dict(xy=central['xy'], yaw=central['yaw'],
                                  global_follow=True), pose, [])[0]
    held = selector.committed(pose, [], station, horizon)
    assert held is not None and held['window_limited']
    assert selector.finite_prefix_speed(held, pose, 30/3.6) == 0.
    chosen = update(selector, pose, now=.1, result=result)
    assert chosen['path'] is not None, 'The valid central path must avoid a finite-cache stop'
    assert chosen['path'].get('turn_connector') is None
    assert not chosen['path'].get('window_limited')
    assert chosen['path']['end_station'] > 50.
    assert chosen['speed_mps'] > 0.
    assert selector.validate(chosen['path'], pose, [])[0]


def test_job_snapshots_inputs_and_failed_fit_has_bounded_retry():
    executor = ControlledExecutor()
    job = TurnFitJob(executor)
    reference = np.c_[np.arange(40.), np.zeros(40)]
    pose = np.zeros(4)
    cfg = InspectionConfig()
    settings = TurnSettings()
    original_reference, original_pose, original_cfg = reference.copy(), pose.copy(), replace(cfg)
    args = (reference, pose, BroadRoad(), cfg, 0., 35., settings)
    assert job.poll(*args, 0.) is None
    reference[:] = 99.
    pose[:] = 99.
    cfg.front += 1.
    snapshot = executor.calls[0][1]
    assert np.array_equal(snapshot[0], original_reference)
    assert np.array_equal(snapshot[1], original_pose)
    assert snapshot[3] == original_cfg
    executor.futures[0].set_exception(RuntimeError('geometry unavailable'))
    assert job.poll(*args, .2) is None
    assert job.error == 'geometry unavailable'
    assert job.poll(*args, .2+settings.retry_s-.01) is None
    assert len(executor.calls) == 1
    assert job.poll(*args, .2+settings.retry_s+.01) is None
    assert len(executor.calls) == 2
    job.close()
    assert executor.futures[-1].cancelled()


@pytest.fixture(scope='module')
def recorded_corner():
    folder = Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri'
    pose = np.array([139.95932, 1575.12195, math.radians(93.53), 0.])
    reference, ids = Planner(folder/'link_set.json').route(pose[:3],
        [144.2198486328125, 1455.68408203125, 1.5872689612430615],
        lane_change_penalty_m=16.6666666667)
    road = LatticeRoad(json.loads((folder/'link_set.json').read_text()), ids)
    cfg = InspectionConfig(front=3.5, rear=1.2, half_width=1.05)
    result = inspect_candidates(pose, [], cfg, reference, reference_source='GLOBAL_PATH')
    curve = fit_turn(reference, pose, road, cfg, result['reference']['station'],
                     result['reference']['horizon_m'], TurnSettings())
    assert curve is not None, 'Recorded corner must have a feasible proposal'
    return reference, road, cfg, pose, curve


def recorded_selector(scene, executor):
    reference, road, cfg, _, _ = scene
    return LocalRouteSelector(reference, road, cfg,
        maneuver_settings=ManeuverSettings(enabled=False), turn_executor=executor)


def test_completed_proposal_is_revalidated_against_new_obstacle(recorded_corner, monkeypatch):
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    selector = recorded_selector(recorded_corner, executor)
    pose = recorded_corner[3]
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    assert update(selector, pose)['path'] is None
    executor.futures[0].set_result(copy.deepcopy(recorded_corner[4]))
    wall = dict(id=99, center=np.r_[pose[:2]+[0., 15.], 1.],
                size=np.array([40., 4., 2.]), yaw=0.)
    # Even a collision-free display snapshot cannot authorize a worker result
    # against a newer occupied sensor snapshot used by the execution checks.
    old_display = inspect_candidates(pose, [], selector.cfg, selector.reference,
                                     reference_source='GLOBAL_PATH')
    chosen = update(selector, pose, [wall], now=.1, result=old_display)
    assert executor.futures[0].done()
    assert chosen['path'] is None and chosen['speed_mps'] == 0.
    assert not any(p['state'] == 'BLUE' for p in old_display['paths'])


def test_async_cache_fallback_cannot_return_before_remembered_blocker_exit(recorded_corner, monkeypatch):
    """Even after the active side path fails, the final fallback keeps the gate."""
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    selector = recorded_selector(recorded_corner, executor)
    pose = recorded_corner[3]
    curve = copy.deepcopy(recorded_corner[4])
    selector.turn_cache = curve
    selector.pass_station = float(curve['stations'][0]+20.)
    selector.active = dict(xy=curve['xy']+np.array([3., 0.]), yaw=curve['yaw'].copy(),
                           offset=1.3, end_station=float(curve['stations'][-1]),
                           global_follow=False)
    result = inspect_candidates(pose, [], selector.cfg, selector.reference,
                                reference_source='GLOBAL_PATH')
    station, horizon = result['reference']['station'], result['reference']['horizon_m']
    assert station < selector.pass_station
    assert selector.committed(pose, [], station, horizon) is None
    assert selector.checked_turn_prefix(curve, pose, [], station, horizon) is not None
    # No independent lattice refinement is available: only the checked cache
    # could make this fall through into an early return to the global route.
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    chosen = update(selector, pose, now=.1, result=result)
    assert chosen['path'] is None and chosen['speed_mps'] == 0.
    assert selector.pass_station > station
    assert selector.return_scans == 0


def test_valid_completed_proposal_is_checked_and_then_kept(recorded_corner, monkeypatch):
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    selector = recorded_selector(recorded_corner, executor)
    pose = recorded_corner[3]
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    update(selector, pose)
    curve = copy.deepcopy(recorded_corner[4])
    executor.futures[0].set_result(curve)
    chosen = update(selector, pose, now=.1)
    assert chosen['path']['turn_connector'] is curve
    assert selector.validate(chosen['path'], pose, [])[0]
    assert chosen['speed_mps'] > 0.
    kept = update(selector, pose, now=.2)
    assert kept['path']['turn_connector'] is curve
    assert len(executor.calls) == 1


def test_new_mission_cannot_receive_the_previous_selectors_completed_fit(recorded_corner, monkeypatch):
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    old = recorded_selector(recorded_corner, executor)
    pose = recorded_corner[3]
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    update(old, pose)
    old_future = executor.futures[0]
    replacement = recorded_selector(recorded_corner, executor)
    old_future.set_result(copy.deepcopy(recorded_corner[4]))
    chosen = update(replacement, pose, now=.1)
    assert replacement.turn_job is not old.turn_job
    assert replacement.turn_job.future is executor.futures[1]
    assert replacement.turn_cache is None
    assert chosen['path'] is None and chosen['speed_mps'] == 0.


def test_old_entry_proposal_cannot_be_promoted_at_a_different_pose(recorded_corner, monkeypatch):
    import morai_navigation.local_route_core as routes
    executor = ControlledExecutor()
    selector = recorded_selector(recorded_corner, executor)
    pose = recorded_corner[3].copy()
    monkeypatch.setattr(routes, 'plan', lambda *args, **kwargs: dict(paths=[]))
    update(selector, pose)
    executor.futures[0].set_result(copy.deepcopy(recorded_corner[4]))
    pose[0] += 3.
    chosen = update(selector, pose, now=.1)
    assert chosen['path'] is None and chosen['speed_mps'] == 0.
    assert selector.turn_cache is None

def test_next_turn_fit_starts_before_current_window_is_exhausted():
    straight=np.c_[np.arange(0.,60.25,.25),np.zeros(241)]
    tail=np.c_[np.full(120,60.),np.arange(.25,30.25,.25)]
    ref=np.vstack([straight,tail]);pool=ControlledExecutor();cfg=InspectionConfig()
    core=LocalRouteSelector(ref,BroadRoad(),cfg,turn_executor=pool,
        turn_settings=TurnSettings(max_solve_s=4.))
    xy=straight[:201].copy();curve=dict(xy=xy,yaw=np.zeros(len(xy)),stations=xy[:,0].copy(),
        release_station=60.,max_deviation_m=0.,kind='lateral_spline')
    core.turn_cache=curve;core.active=dict(xy=xy,yaw=curve['yaw'],offset=0.,end_station=50.,global_follow=True,turn_connector=curve)
    pose=np.array([0.,0.,0.,6.]);result=inspect_candidates(pose,[],cfg,ref,reference_source='GLOBAL_PATH')
    chosen=core.update(result,pose,[],0.,0)
    assert chosen['path']is not None and chosen['speed_mps']>0
    assert not chosen['path'].get('window_limited',False)
    assert len(pool.calls)==1 and result['turn_worker']['prefetch']
    assert core.turn_job.audit['commitment_points']==len(curve['xy'])
    assert core.validate(chosen['path'],pose,[])[0]
