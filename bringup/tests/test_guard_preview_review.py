"""Independent steering-reversal and actuator-memory preview boundaries."""
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings


def circle():
    station = np.arange(0., 35.01, .25)
    return np.c_[12*np.sin(station/12), -12*(1.-np.cos(station/12))], -station/12


def test_reversal_preserves_the_held_angle_measured_bias_and_accelerated_target(monkeypatch):
    import morai_navigation.guard_speed_preview as module

    def guard(pose, objects, envelope, requested, curvature, *args):
        # The right-turn desired arc is clear, but the old left-turn angle
        # has a stricter limit and its measured physical residual is stricter.
        cap = .2 if .149 < curvature < .151 else .4 if curvature > .18 else 3.
        return dict(safe_speed_limit_mps=cap, clearance_m=4., emergency=False)

    monkeypatch.setattr(module, 'braking_envelope', guard)
    xy, yaw = circle()
    objects = [dict(center=np.array([100., 100., 1.]), size=np.ones(3), yaw=0.)]
    settings = PurePursuitSettings(curvature_lookahead=True)
    pose = np.array([0., 0., 0., 1.])
    held, measured = .2, .15
    nominal = guard_speed_preview(xy, yaw, pose, objects, VehicleEnvelope(), 4., .2,
        pursuit_settings=settings, commanded_curvature=held)
    biased = guard_speed_preview(xy, yaw, pose, objects, VehicleEnvelope(), 4., .2,
        pursuit_settings=settings, commanded_curvature=held, measured_curvature=measured)
    first = biased['samples'][0]
    assert first['curvature'] < 0. < held
    assert any(case['curvature'] == pytest.approx(held) for case in first['controller_cases'])
    assert any(case['curvature'] == pytest.approx(measured) for case in first['controller_cases'])
    assert biased['curvature_bias'] == pytest.approx(measured-held)
    assert nominal['speed_limit_mps'] == pytest.approx(.4)
    assert biased['speed_limit_mps'] == pytest.approx(.2)
    assert biased['speed_limit_mps'] <= nominal['speed_limit_mps']
    assert any(len(sample['controller_cases']) >= 4 for sample in biased['samples'][1:])
    # At every future sample retain the reachable endpoint from the 0.7/s
    # normalized steering ramp, including a sign reversal in progress.
    initial = math.atan(held*settings.wheelbase)/settings.max_steer_rad
    for sample in biased['samples']:
        desired = math.atan(sample['curvature']*settings.wheelbase)/settings.max_steer_rad
        limited = float(np.clip(desired, initial-.7*sample['arrival_s'], initial+.7*sample['arrival_s']))
        expected = math.tan(limited*settings.max_steer_rad)/settings.wheelbase
        assert any(case['curvature'] == pytest.approx(expected) for case in sample['controller_cases'])


def test_current_measured_arc_is_retained_without_command_feedback(monkeypatch):
    import morai_navigation.guard_speed_preview as module

    def guard(pose, objects, envelope, requested, curvature, *args):
        return dict(safe_speed_limit_mps=.1 if curvature > .09 else 3.,
                    clearance_m=4., emergency=False)

    monkeypatch.setattr(module, 'braking_envelope', guard)
    xy, yaw = circle()
    objects = [dict(center=np.array([100., 100., 1.]), size=np.ones(3), yaw=0.)]
    report = guard_speed_preview(xy, yaw, [0., 0., 0., 1.], objects, VehicleEnvelope(), 4., .2,
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True), measured_curvature=.1)
    assert any(case['curvature'] == pytest.approx(.1) for case in report['samples'][0]['controller_cases'])
    assert report['speed_limit_mps'] == pytest.approx(.1)


@pytest.mark.parametrize('changes', [
    dict(map_id=True), dict(sent_map_id=True), dict(sent_map_id=2),
    dict(stamp_s=9.5), dict(state_stamp_s=9.5), dict(stamp_s=10.1),
    dict(sent_stamp_s=10.1), dict(sent_stamp_s=0.), dict(sent_stamp_s=float('nan')),
    dict(sent_curvature=True), dict(sent_curvature=None), dict(input_valid=False),
])
def test_invalid_or_stale_feedback_cannot_supply_sent_actuator_memory(changes):
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    now = 10.
    fields = dict(input_valid=True, map_id=1, stamp_s=now, state_stamp_s=now,
                  sent_curvature=.03, sent_stamp_s=1., sent_map_id=1,
                  commanded_curvature=.2)
    fields.update(changes)
    planner = SimpleNamespace(state_timeout=.3, guard_feedback_rx=time.monotonic(),
                              guard_feedback=fields)
    assert LatticeRoutePlanner.commanded_guard_curvature(planner, now, 1) is None


def test_actuator_memory_reports_the_sent_angle_instead_of_an_unsent_wrong_map_request():
    from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    now = 10.
    state = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)), map_id=1)
    request = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0), frame_id='old_frame'),
                              map_id=2, steering_tire_angle=.5)
    bridge = SimpleNamespace(state=state, curvature=.03, last_sent_angle=.1,
        last_sent_stamp=1., last_sent_map_id=1,
        cfg=dict(wheelbase=2.7),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(now*1e9))))
    diagnostic = VehicleCommandBridge.motion_diagnostics(bridge, request)
    assert diagnostic['map_id'] == state.map_id
    assert diagnostic['commanded_curvature'] == pytest.approx(math.tan(request.steering_tire_angle)/2.7)
    assert diagnostic['sent_curvature'] == pytest.approx(math.tan(bridge.last_sent_angle)/2.7)
    planner = SimpleNamespace(state_timeout=.3, guard_feedback_rx=time.monotonic(),
                              guard_feedback=dict(diagnostic, input_valid=True))
    assert LatticeRoutePlanner.commanded_guard_curvature(planner, now, 1) == pytest.approx(diagnostic['sent_curvature'])
    # A parked actuator's held angle may legitimately predate the fresh state
    # and status. A stale status receipt still cannot refresh that evidence.
    planner.guard_feedback_rx = time.monotonic()-1.
    assert LatticeRoutePlanner.commanded_guard_curvature(planner, now, 1) is None


def test_raw_request_without_a_successful_send_does_not_establish_actuator_memory():
    from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    state = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)), map_id=1)
    bridge = SimpleNamespace(state=state, curvature=0., last_sent_angle=0., cfg=dict(wheelbase=2.7),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10*10**9)))
    diagnostic = VehicleCommandBridge.motion_diagnostics(bridge, SimpleNamespace(steering_tire_angle=.5))
    assert diagnostic['sent_curvature'] is None and diagnostic['sent_stamp_s'] is None
    planner = SimpleNamespace(state_timeout=.3, guard_feedback_rx=time.monotonic(),
                              guard_feedback=dict(diagnostic, input_valid=True))
    assert LatticeRoutePlanner.commanded_guard_curvature(planner, 10., 1) is None


def test_current_near_endpoint_pose_is_not_skipped_before_both_follower_finish_conditions(monkeypatch):
    import morai_navigation.guard_speed_preview as module
    from morai_navigation.follower_core import Follower
    xy = np.c_[np.arange(0., 2.01, .25), np.zeros(9)]
    yaw = np.zeros(9)
    pose = np.array([1.36, .5, 0., 1.])
    assert 2.-pose[0] < .65 and np.linalg.norm(xy[-1]-pose[:2]) > .8
    follower = Follower(np.c_[xy, np.zeros((len(xy), 2))], 30., sign=1,
                        curvature_lookahead=True)
    assert not follower.command(pose, 0, .05)[2]
    assert follower.reason == 'TRACK'

    def guard(*args):
        return dict(safe_speed_limit_mps=0., clearance_m=1., emergency=True)

    monkeypatch.setattr(module, 'braking_envelope', guard)
    objects = [dict(center=np.array([100., 100., 1.]), size=np.ones(3), yaw=0.)]
    report = guard_speed_preview(xy, yaw, pose, objects, VehicleEnvelope(), 2., .1,
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True))
    assert any(sample['station_m'] == 0. for sample in report['samples'])
    assert report['speed_limit_mps'] == 0.
