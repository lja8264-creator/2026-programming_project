"""Earlier nominal braking must not change independent emergency thresholds."""
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from morai_common.collision import collides
from morai_common.safety import VehicleEnvelope, braking_envelope
from morai_navigation import guard_speed_preview as preview_module
from morai_navigation.guard_speed_preview import GuardPreviewSettings, guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings


PP = PurePursuitSettings(curvature_lookahead=True, acceleration_mps2=2., steering_rate_per_second=2.)


def scene():
    x = np.arange(0., 35.01, .25)
    xy = np.column_stack([x, 3.*np.sin(x/6.)])
    yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    objects = [dict(id=1, center=np.array([16., 3.*math.sin(16./6.)+2.2, 1.]),
                    size=np.array([.2, .2, 1.]), yaw=0.)]
    return xy, yaw, [0., 0., float(yaw[0]), 4.], objects


def evaluate(settings, objects=None):
    xy, yaw, pose, original = scene()
    return guard_speed_preview(xy, yaw, pose, original if objects is None else objects,
                               VehicleEnvelope(), 30./3.6, .5, settings,
                               pursuit_settings=PP, commanded_curvature=0.)


def test_default_and_explicit_legacy_deceleration_have_identical_caps_and_samples():
    legacy = GuardPreviewSettings(near_samples_m=(.5, 3.), controller_rollout=True)
    explicit = replace(legacy, planning_deceleration_mps2=2.)
    assert legacy.planning_deceleration == legacy.deceleration_mps2 == 2.
    old, same = evaluate(legacy), evaluate(explicit)
    for key in ('speed_limit_mps', 'horizon_m', 'samples', 'controller_rollout_samples'):
        assert old[key] == same[key]
    assert old['planning_deceleration_mps2'] == same['planning_deceleration_mps2'] == 2.


def test_lower_nominal_deceleration_starts_reducing_speed_before_safe_bend():
    xy, yaw, _, objects = scene()
    assert not collides(xy, yaw, objects, VehicleEnvelope())
    settings = GuardPreviewSettings(near_samples_m=(.5, 3.), controller_rollout=True)
    legacy = evaluate(settings)
    nominal = evaluate(replace(settings, planning_deceleration_mps2=1.))
    assert 0. < nominal['speed_limit_mps'] < legacy['speed_limit_mps']
    assert nominal['horizon_m'] > legacy['horizon_m']
    assert len(nominal['samples']) <= 8 and len(nominal['controller_rollout_samples']) <= 4
    assert nominal['added_near_sample_stations_m'] == [.5, 3.]


def test_both_backward_envelopes_use_nominal_response_but_real_guard_stays_at_two(monkeypatch):
    calls = []
    original = preview_module.braking_envelope

    def measured(*args, **kwargs):
        calls.append(args[7] if len(args) > 7 else kwargs.get('deceleration', 2.))
        return original(*args, **kwargs)

    monkeypatch.setattr(preview_module, 'braking_envelope', measured)
    report = evaluate(GuardPreviewSettings(near_samples_m=(.5, 10.), controller_rollout=True,
                                           planning_deceleration_mps2=1.))
    assert calls and all(value == 2. for value in calls)
    assert report['planning_deceleration_mps2'] == 1.
    for collection in ('samples', 'controller_rollout_samples'):
        checked = 0
        for sample in report[collection]:
            limit = sample['guard_limit_mps']
            available = max(0., sample['station_m']-report['deceleration_delay_reserve_m'])
            if limit is not None and available > 0:
                expected = math.sqrt(limit**2+2.*available)
                assert sample['entry_limit_mps'] == pytest.approx(expected)
                assert expected < math.sqrt(limit**2+4.*available)
                checked += 1
        assert checked, collection


@pytest.mark.parametrize('planning', [None, 1., 2.])
def test_clear_straight_keeps_thirty_kmh(planning):
    x = np.arange(0., 100.25, .25)
    xy = np.column_stack([x, np.zeros(len(x))])
    side = [dict(id=1, center=np.array([20., 100., 1.]), size=np.ones(3), yaw=0.)]
    report = guard_speed_preview(xy, np.zeros(len(x)), [0., 0., 0., 30./3.6], side,
        VehicleEnvelope(), 30./3.6, .5, GuardPreviewSettings(near_samples_m=(.5, 3.),
        controller_rollout=True, planning_deceleration_mps2=planning),
        pursuit_settings=PP, commanded_curvature=0.)
    assert report['speed_limit_mps'] == 30./3.6
    assert report['reason'] == 'GUARD_PREVIEW_CLEAR'


def test_recorded_emergency_is_unchanged_after_nominal_planning():
    data = json.loads((Path(__file__).parent/'fixtures/latch_corner_20261101.json').read_text())
    objects = []
    for raw in data['objects']:
        obj = dict(raw)
        for key in ('center', 'size', 'polygon', 'velocity'):
            if obj.get(key) is not None:
                obj[key] = np.asarray(obj[key], float)
        objects.append(obj)
    before = braking_envelope(data['pose']+[data['speed_mps']], objects,
        VehicleEnvelope(**data['vehicle_envelope']), data['requested_speed_mps'],
        data['measured_curvature'], data['braking_result']['sensor_age_s'])
    evaluate(GuardPreviewSettings(planning_deceleration_mps2=1.))
    after = braking_envelope(data['pose']+[data['speed_mps']], objects,
        VehicleEnvelope(**data['vehicle_envelope']), data['requested_speed_mps'],
        data['measured_curvature'], data['braking_result']['sensor_age_s'])
    assert before == after == data['braking_result'] and after['emergency']


@pytest.mark.parametrize('planning', [0., -1., 2.01, float('inf'), float('nan'), True, '1'])
def test_invalid_or_stronger_than_emergency_nominal_model_is_rejected(planning):
    with pytest.raises(ValueError, match='Planning deceleration'):
        GuardPreviewSettings(planning_deceleration_mps2=planning).validate()
