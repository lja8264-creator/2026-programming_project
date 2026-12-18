"""A newly visible wall should lower nominal speed before a hard emergency."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from morai_common.safety import VehicleEnvelope, braking_envelope
from morai_navigation.nominal_speed_governor import nominal_speed_ceiling


def scene():
    data = json.loads((Path(__file__).parent/'fixtures/first_visible_wall_20261101.json').read_text())
    objects = []
    for value in data['objects']:
        obj = dict(value)
        for key in ('center', 'size', 'polygon', 'velocity'):
            if obj.get(key) is not None:
                obj[key] = np.asarray(obj[key], float)
        objects.append(obj)
    return data, objects, VehicleEnvelope(**data['vehicle_envelope'])


def test_first_visible_wall_lowers_positive_target_while_original_hard_guard_is_clear():
    data, objects, envelope = scene()
    hard_before = braking_envelope(data['pose'], objects, envelope, data['requested_mps'],
        data['curvature'], data['sensor_age'], data['reaction'], 2., data['clearance'])
    assert hard_before == data['expected']['hard_current']
    assert not hard_before['emergency'] and hard_before['clearance_m'] == pytest.approx(8.1)
    assert hard_before['safe_speed_limit_mps'] == pytest.approx(4.0526228179168955)
    nominal = nominal_speed_ceiling(data['pose'], objects, envelope, data['requested_mps'],
        data['curvature'], data['modeled_sensor_age'])
    assert nominal['target_speed_mps'] == pytest.approx(2.881286641361127)
    assert 0 < nominal['target_speed_mps'] < data['requested_mps']
    assert nominal['speed_ceiling_only'] and nominal['model'] == 'NOMINAL_SPEED_CEILING'
    assert not {'emergency', 'emergency_latched', 'stop', 'active', 'permission', 'reason'} & nominal.keys()
    # The nominal model itself would flag an emergency; the speed-only API
    # deliberately does not promote that flag into braking authority.
    assert data['expected']['nominal_modeled']['emergency']
    hard_after = braking_envelope(data['pose'], objects, envelope, data['requested_mps'],
        data['curvature'], data['sensor_age'], data['reaction'], 2., data['clearance'])
    assert hard_after == hard_before
    json.dumps(nominal, allow_nan=False)


def test_reduced_old_clear_scene_and_new_wall_keep_same_pose_and_curvature():
    data, objects, envelope = scene()
    # Earlier nonintersecting observations are omitted in this minimal fixture.
    old = nominal_speed_ceiling(data['pose'], [], envelope, data['requested_mps'],
        data['curvature'], data['modeled_sensor_age'])
    new = nominal_speed_ceiling(data['pose'], objects, envelope, data['requested_mps'],
        data['curvature'], data['modeled_sensor_age'])
    assert old['target_speed_mps'] == data['requested_mps'] and old['limit_mps'] is None
    assert 0 < new['target_speed_mps'] < old['target_speed_mps']


def test_empty_clear_straight_keeps_thirty_and_json_has_no_infinite_values():
    out = nominal_speed_ceiling([0., 0., 0., 30./3.6], [], VehicleEnvelope(), 30./3.6, 0., .2)
    assert out['target_speed_mps'] == 30./3.6
    assert out['limit_mps'] is None and out['clearance_m'] is None
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize('requested', [0., 1., 2., 3.6315426385183667, 30./3.6])
def test_target_is_never_increased_and_geometry_is_not_mutated(requested):
    data, objects, envelope = scene(); before = copy.deepcopy(objects)
    out = nominal_speed_ceiling(data['pose'], objects, envelope, requested,
        data['curvature'], data['modeled_sensor_age'])
    assert 0 <= out['target_speed_mps'] <= requested
    for old, new in zip(before, objects):
        for key in ('center', 'size', 'polygon', 'velocity'):
            np.testing.assert_array_equal(old[key], new[key])


def test_invalid_polygon_error_is_not_hidden_as_clear_cruise():
    data, objects, envelope = scene(); objects[0]['polygon'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='Invalid observed polygon'):
        nominal_speed_ceiling(data['pose'], objects, envelope, data['requested_mps'],
            data['curvature'], data['modeled_sensor_age'])


@pytest.mark.parametrize('field,value', [('requested_mps', -1.), ('requested_mps', float('nan')),
    ('curvature', float('inf')), ('sensor_age', -.1), ('reaction', 0.),
    ('planning_deceleration', 0.), ('planning_deceleration', -1.),
    ('planning_deceleration', True), ('planning_deceleration', float('nan')),
    ('clearance', 0.)])
def test_invalid_numeric_model_is_rejected(field, value):
    args = dict(pose=[0., 0., 0., 1.], objects=[], envelope=VehicleEnvelope(),
                requested_mps=2., curvature=0., sensor_age=.1)
    args[field] = value
    with pytest.raises(ValueError, match='Invalid nominal'):
        nominal_speed_ceiling(**args)


@pytest.mark.parametrize('pose', [[0., 0., 0.], [0., float('nan'), 0., 1.]])
def test_invalid_pose_is_rejected(pose):
    with pytest.raises(ValueError, match='Invalid nominal'):
        nominal_speed_ceiling(pose, [], VehicleEnvelope(), 2., 0., .1)
