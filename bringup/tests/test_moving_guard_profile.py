"""A finite sampled speed cap must move with its remaining braking distance."""
import json
import math
import numpy as np
import pytest
from morai_navigation.moving_guard_profile import build_guard_profile, moving_guard_limit


def straight():
    return np.column_stack([np.arange(0., 20.25, .25), np.zeros(81)])


def report(station=6.1775, limit=1.5):
    return dict(horizon_m=20., deceleration_delay_reserve_m=3.5,
                samples=[dict(station_m=station, guard_limit_mps=limit)],
                controller_rollout_samples=[])


def test_fresh_scalar_can_be_too_high_as_vehicle_approaches_its_constraint():
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], report(), 2.)
    at_start = moving_guard_limit(profile, [0., 0., 0., 3.6])
    assert at_start['speed_limit_mps'] == pytest.approx(3.6)
    # Only 0.6s at 3.5m/s: still below the executor's 0.8s generation timeout.
    current = moving_guard_limit(profile, [2.1, 0., 0., 3.5])
    assert current['advanced_m'] == pytest.approx(2.1)
    assert current['speed_limit_mps'] == pytest.approx(math.sqrt(1.5**2+4.*.5775))
    assert current['speed_limit_mps'] < 3.6
    assert min(3.6, current['speed_limit_mps']) == current['speed_limit_mps']


def test_passed_constraint_cannot_pin_speed_after_the_bend():
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], report(), 2.)
    assert moving_guard_limit(profile, [6., 0., 0., 1.5])['speed_limit_mps'] == pytest.approx(1.5)
    assert moving_guard_limit(profile, [6.3, 0., 0., 1.5]) is None


def test_origin_is_original_pose_projection_not_polyline_start():
    profile = build_guard_profile(straight(), [4., 0., 0., 3.6], report(), 2.)
    assert profile['origin_progress_m'] == pytest.approx(4.)
    assert profile['constraints'][0][0] == pytest.approx(10.1775)
    assert moving_guard_limit(profile, [6.1, 0., 0., 3.5])['speed_limit_mps'] == pytest.approx(math.sqrt(1.5**2+4.*.5775))


def test_json_roundtrip_and_source_mutation_do_not_change_the_envelope():
    xy = straight(); raw = report()
    profile = build_guard_profile(xy, [0., 0., 0., 3.6], raw, 2.)
    restored = json.loads(json.dumps(profile, allow_nan=False))
    xy[:] = 50.; raw['samples'][0]['guard_limit_mps'] = 100.
    assert moving_guard_limit(restored, [2.1, 0., 0., 3.5]) == moving_guard_limit(profile, [2.1, 0., 0., 3.5])


def test_translation_and_rotation_preserve_speed_restriction():
    xy = straight(); pose = np.array([0., 0., 0., 3.6]); angle = .7
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    offset = np.array([180., 1470.])
    transformed = xy@rotation.T+offset
    profile = build_guard_profile(transformed, [*offset, angle, 3.6], report(), 2.)
    at = np.array([2.1, 0.])@rotation.T+offset
    assert moving_guard_limit(profile, [*at, angle, 3.5])['speed_limit_mps'] == pytest.approx(math.sqrt(1.5**2+4.*.5775))


def test_rollout_constraint_is_not_delayed_by_route_projection_difference():
    raw = report(station=10., limit=5.)
    raw['controller_rollout_samples'] = [dict(station_m=3., guard_limit_mps=1., pose=[2.5, .1, 0., 3.])]
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], raw, 2.)
    assert profile['constraints'][0] == [2.5, 1.]
    assert moving_guard_limit(profile, [1., 0., 0., 3.])['speed_limit_mps'] == 1.


def test_same_station_uses_stricter_observation():
    raw = report(); raw['samples'].append(dict(station_m=6.1775, guard_limit_mps=1.))
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], raw, 2.)
    assert profile['constraints'] == [[6.1775, 1.]]


@pytest.mark.parametrize('fault', ['none', 'nan_limit', 'negative_limit', 'negative_station',
                                  'beyond_horizon', 'far_rollout', 'overload', 'bad_reserve', 'no_constraints'])
def test_malformed_or_unavailable_preview_adds_no_extra_cap(fault):
    raw = report()
    if fault == 'none': raw = None
    if fault == 'nan_limit': raw['samples'][0]['guard_limit_mps'] = float('nan')
    if fault == 'negative_limit': raw['samples'][0]['guard_limit_mps'] = -1.
    if fault == 'negative_station': raw['samples'][0]['station_m'] = -1.
    if fault == 'beyond_horizon': raw['samples'][0]['station_m'] = 30.
    if fault == 'far_rollout': raw['controller_rollout_samples'] = [dict(station_m=3., guard_limit_mps=1., pose=[3., 5., 0., 3.])]
    if fault == 'overload': raw['samples'] *= 65
    if fault == 'bad_reserve': raw['deceleration_delay_reserve_m'] = -1.
    if fault == 'no_constraints': raw['samples'][0]['guard_limit_mps'] = None
    assert build_guard_profile(straight(), [0., 0., 0., 3.6], raw, 2.) is None


@pytest.mark.parametrize('pose', [[2., 1., 0., 3.], [2., 0., math.pi, 3.],
                                  [2., 0., float('nan'), 3.], [21., 0., 0., 3.]])
def test_invalid_or_unmatched_current_pose_adds_no_extra_cap(pose):
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], report(), 2.)
    assert moving_guard_limit(profile, pose) is None


def densify(vertices):
    pieces = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        pieces.extend(np.linspace(a, b, int(np.ceil(np.linalg.norm(b-a)/.25))+1)[:-1])
    return np.vstack([pieces, vertices[-1]])


def test_self_crossing_branch_ambiguity_is_not_assigned_a_future_station():
    xy = densify(np.array([[-1., -1.], [1., 1.], [-1., 1.], [1., -1.]]))
    assert build_guard_profile(xy, [0., 0., math.pi/4, 3.], report(station=1.), 2.) is None


def test_nearby_crossing_branch_is_ambiguous_even_when_one_is_closer():
    xy = densify(np.array([[-1., -1.], [1., 1.], [-1., 1.], [1., -1.]]))
    assert build_guard_profile(xy, [.15, .1, math.pi/4, 3.], report(station=1.), 2.) is None


@pytest.mark.parametrize('radius', [8., 10.])
@pytest.mark.parametrize('lateral', [0., .49])
def test_contiguous_curved_neighborhood_is_not_a_second_route_branch(radius, lateral):
    angle = np.linspace(0., 2., 201)
    xy = np.column_stack([radius*np.sin(angle), radius*(1.-np.cos(angle))])
    profile = build_guard_profile(xy, [0., 0., 0., 3.], report(station=12.), 2.)
    theta = .7
    current = np.array([radius*math.sin(theta), radius*(1.-math.cos(theta))])
    current += lateral*np.array([-math.sin(theta), math.cos(theta)])
    result = moving_guard_limit(profile, [*current, theta, 3.])
    assert result is not None
    assert result['advanced_m'] == pytest.approx(radius*theta, abs=.02)
    assert result['lateral_error_m'] <= .5


@pytest.mark.parametrize('fault', ['disconnected', 'nonfinite', 'bad_constraints', 'bad_deceleration', 'wrong_schema'])
def test_corrupted_transport_profile_cannot_change_speed(fault):
    profile = build_guard_profile(straight(), [0., 0., 0., 3.6], report(), 2.)
    if fault == 'disconnected': profile['xy'][3][0] += 5.
    if fault == 'nonfinite': profile['xy'][2][0] = float('inf')
    if fault == 'bad_constraints': profile['constraints'] = [[3., -1.]]
    if fault == 'bad_deceleration': profile['deceleration_mps2'] = 0.
    if fault == 'wrong_schema': profile['schema'] = 'unbound'
    assert moving_guard_limit(profile, [2., 0., 0., 3.]) is None
