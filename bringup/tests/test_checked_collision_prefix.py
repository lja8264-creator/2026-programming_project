"""A finite fully revalidated braking subset is distinct from ignoring a hit."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from morai_navigation.checked_collision_prefix import checked_collision_prefix, checked_forward_remainder
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector


class Road:
    def contains(self, points, yaw):return bool((np.abs(points[:, :, 1]) < 8.).all())


def scene(x=24.):
    reference = np.column_stack((np.arange(0., 80.25, .25), np.zeros(321)))
    cfg = InspectionConfig(transition=16., max_curvature=.13)
    core = LocalRouteSelector(reference, Road(), cfg, fixed_cruise_speed=True, prefix_braking=(.85, 1.))
    pose = np.array([0., 0., 0., 3.])
    path = core.global_window(0., 35.)
    polygon = np.array([[x-1., -.5], [x+1., -.5], [x+1., .5], [x-1., .5]])
    objects = [dict(id=9, source_id=47, center=np.array([x, 0., 1.]), size=np.array([2., 1., 2.]),
                    yaw=0., polygon=polygon, velocity=np.zeros(2))]
    return core, path, pose, objects


def apply(core, path, pose, objects, speed=5.):
    return checked_collision_prefix(path, pose, objects, core.cfg, core.validate, core.finite_prefix_speed, speed)


def test_distant_hit_returns_exact_checked_subset_and_lower_nonterminal_speed():
    core, path, pose, objects = scene(); before = copy.deepcopy((path, objects))
    assert core.validate(path, pose, objects)[1] == 'FULL_BODY_COLLISION'
    prefix, speed, audit = apply(core, path, pose, objects)
    assert prefix is not None and 0. < speed <= 5. and audit['accepted']
    assert prefix['window_limited'] and prefix['braking_prefix'] and not prefix['terminal']
    assert prefix['end_station'] < path['end_station']
    assert core.validate(prefix, pose, objects) == (True, 'VALIDATED')
    np.testing.assert_array_equal(prefix['xy'], path['xy'][:audit['first_collision_index']])
    np.testing.assert_array_equal(prefix['yaw'], path['yaw'][:audit['first_collision_index']])
    assert audit['prefix_length_m'] < audit['first_collision_station_m']
    assert audit['collision_source_ids'] == [47]
    json.dumps(audit, allow_nan=False)
    np.testing.assert_array_equal(path['xy'], before[0]['xy'])
    np.testing.assert_array_equal(objects[0]['polygon'], before[1][0]['polygon'])


@pytest.mark.parametrize('x', [0., 3., 4., 5., 7.])
def test_current_or_too_near_obstacles_cannot_authorize_a_braking_prefix(x):
    core, path, pose, objects = scene(x)
    prefix, _, audit = apply(core, path, pose, objects)
    assert prefix is None and not audit['accepted']


@pytest.mark.parametrize('reason', ['ENTRY_MISMATCH', 'STEERING_LIMIT', 'OUTSIDE_MAPPED_ROAD',
                                    'CURRENT_BODY_OCCUPIED', 'MAPPED_ROAD_UNAVAILABLE'])
def test_other_invalidity_is_never_rescued(reason):
    core, path, pose, objects = scene()
    prefix, _, audit = checked_collision_prefix(path, pose, objects, core.cfg,
        lambda *args: (False, reason), core.finite_prefix_speed, 5.)
    assert prefix is None and audit['reason'] == 'NOT_FULL_BODY_COLLISION'


def test_clear_path_is_not_arbitrarily_cropped():
    core, path, pose, _ = scene()
    prefix, speed, audit = apply(core, path, pose, [])
    assert prefix is None and speed == 5. and audit['reason'] == 'NOT_FULL_BODY_COLLISION'


def test_prediction_only_collision_keeps_original_stop_when_no_present_mask_exists():
    core, path, pose, objects = scene()
    objects[0]['center'][1] = 20.; objects[0]['polygon'][:, 1] += 20.
    prefix, _, audit = checked_collision_prefix(path, pose, objects, core.cfg,
        lambda *args: (False, 'FULL_BODY_COLLISION'), core.finite_prefix_speed, 5.)
    assert prefix is None and audit['reason'] == 'PREDICTION_ONLY_OR_NO_PRESENT_COLLISION'


def test_complete_validation_of_prefix_with_all_original_obstacles_is_mandatory():
    core, path, pose, objects = scene(); calls = []
    def validate(candidate, current, original):
        calls.append((len(candidate['xy']), original))
        return False, 'FULL_BODY_COLLISION' if len(calls) == 1 else 'OUTSIDE_MAPPED_ROAD'
    prefix, _, audit = checked_collision_prefix(path, pose, objects, core.cfg, validate,
                                                core.finite_prefix_speed, 5.)
    assert prefix is None and audit['reason'] == 'PREFIX_RECHECK_FAILED'
    assert len(calls) == 2 and calls[0][1] is objects and calls[1][1] is objects


@pytest.mark.parametrize('speed', [0., 1., 3., 5.])
def test_target_is_never_increased(speed):
    core, path, pose, objects = scene()
    prefix, target, audit = apply(core, path, pose, objects, speed)
    assert target <= speed
    assert prefix is not None if speed else prefix is None


def test_source_terminal_true_is_always_replaced_with_temporary_nonterminal_endpoint():
    core, path, pose, objects = scene(); path['terminal'] = True
    prefix, _, audit = apply(core, path, pose, objects)
    assert prefix is not None and prefix['terminal'] is False and audit['terminal'] is False


def recorded_scene():
    from morai_navigation.lattice_road import LatticeRoad
    root = Path(__file__).resolve().parents[1]
    snapshot = root/'verification/corner_hold_fullapproach1_20261101_stop_0.json'
    inputs = root/'verification/corner_hold_fullapproach1_20261101_inputs.jsonl'
    loader = root/'tools/replay_offroad_comfort_filter.py'
    if not all(p.exists() for p in (snapshot, inputs, loader)):
        pytest.skip('Optional exact MORAI inputs unavailable')
    spec = importlib.util.spec_from_file_location('prefix_replay_decoder', loader)
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    messages = json.loads(snapshot.read_text())['messages']; selection = messages['selection']
    stamps = [selection['global_path_safety']['input_state_stamp_s'], selection['state_stamp_s']]
    states = {}
    for line in inputs.open():
        row = json.loads(line)
        if row['key'] == 'state' and replay.stamp(row['data']) in stamps:
            value = row['data']; position = value['pose']['position']
            states[replay.stamp(value)] = np.array([position['x'], position['y'],
                replay.yaw_from_quaternion(value['pose']['orientation']), value['twist']['linear']['x']])
    initial, latest = [states[stamp] for stamp in stamps]
    reference = np.array([[p['pose']['position']['x'], p['pose']['position']['y']] for p in messages['route']['poses']])
    road = LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()), messages['route']['link_ids'])
    core = LocalRouteSelector(reference, road, InspectionConfig(transition=16., max_curvature=.13),
                              fixed_cruise_speed=True, prefix_braking=(.85, 1.))
    path = core.global_window(projection(reference, initial)[0], 35.)
    i = int(np.argmin(np.linalg.norm(path['xy']-latest[:2], axis=1))); begin = max(0, i-1)
    path = dict(path, xy=path['xy'][begin:], yaw=path['yaw'][begin:])
    objects = replay.decode_json_occupancy(messages['objects'], stamps[1]+.03)
    return core, path, latest, objects, messages['last_valid_candidate']['target_speed_mps']


def test_exact_recorded_source8_future_collision_keeps_fully_checked_safe_progress():
    core, path, pose, objects, target = recorded_scene()
    assert core.validate(path, pose, objects) == (False, 'FULL_BODY_COLLISION')
    prefix, speed, audit = apply(core, path, pose, objects, target)
    assert prefix is not None and 0. < speed <= target
    assert audit['collision_source_ids'] == [8]
    assert audit['first_collision_station_m'] == pytest.approx(14.499410947789325)
    assert 14. < audit['prefix_length_m'] < audit['first_collision_station_m']
    assert core.validate(prefix, pose, objects) == (True, 'VALIDATED')
    assert not prefix['terminal'] and prefix['window_limited']


def test_nearer_dynamic_crossing_still_rejects_prefix_before_distant_present_static_hit():
    core, path, pose, objects = scene()
    crossing = dict(id=10, source_id=52, center=np.array([8., 4., 1.]), size=np.array([1., 1., 2.]),
                    yaw=0., polygon=np.array([[7.5, 3.5], [8.5, 3.5], [8.5, 4.5], [7.5, 4.5]]),
                    velocity=np.array([0., -3.]))
    objects.append(crossing)
    prefix, _, audit = apply(core, path, pose, objects)
    assert audit['collision_source_ids'] == [47]  # Current occupancy mask sees only the far wall.
    assert prefix is None and audit['reason'] == 'PREFIX_RECHECK_FAILED'
    assert audit['prefix_validation_reason'] == 'FULL_BODY_COLLISION'


def test_long_parent_guard_profile_keeps_all_constraints_for_exact_published_prefix():
    import hashlib
    from types import SimpleNamespace
    from morai_navigation.local_path_executor import LocalPathExecutor
    from morai_navigation.moving_guard_profile import build_guard_profile, moving_guard_limit
    core, path, pose, objects = scene(); prefix, _, _ = apply(core, path, pose, objects)
    preview = dict(horizon_m=35., deceleration_delay_reserve_m=3.5,
                   samples=[dict(station_m=10., guard_limit_mps=1.), dict(station_m=30., guard_limit_mps=.5)],
                   controller_rollout_samples=[])
    profile = build_guard_profile(path['xy'], pose, preview, 1.)
    profile.update(candidate_stamp_ns=100000000000, route_stamp_ns=90000000000, map_id=1,
                   frame_id='map', route_frame_id='map',
                   geometry_digest=hashlib.sha256(np.asarray(prefix['xy'], dtype='<f8').tobytes()).hexdigest())
    source = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=100, nanosec=0), frame_id='map'),
        route_header=SimpleNamespace(stamp=SimpleNamespace(sec=90, nanosec=0), frame_id='map'), map_id=1)
    executor = SimpleNamespace(cfg=SimpleNamespace(polyline_local_paths=False),
        moving_guard_profile_enabled=True, guard_profile_caps={}, last_moving_output=None,
        guard_profiles={100000000000: profile}, candidate_timeout=.8, last_validated=None)
    result = LocalPathExecutor.moving_speed_limit(executor, source, (prefix['xy'], prefix['yaw']), pose, 100.1)
    assert result is not None and executor.moving_guard_profile_reason == 'MOVING_ENVELOPE'
    assert result['speed_limit_mps'] == moving_guard_limit(profile, pose)['speed_limit_mps']
    assert result['remaining_constraints'] == 2 and profile['constraints'][-1][0] == 30.


from test_preview_latest_inputs import node


@pytest.mark.parametrize('arrival_phase', ['latest', 'post_preview'])
def test_enabled_planner_rescues_only_checked_distant_collision_at_both_latest_gates(monkeypatch, node, arrival_phase):
    import morai_navigation.lattice_route_planner as planner_module
    from test_preview_latest_inputs import add_wall
    n, state, objects, route = node; n.collision_prefix_enabled = True
    def arrive():
        fresh = copy.deepcopy(state); fresh.pose.position.x = 1.2
        fresh.header.stamp = n.get_clock().now().to_msg()
        current = copy.deepcopy(objects); current.header.stamp = copy.deepcopy(fresh.header.stamp)
        add_wall(current)
        current.objects[0].pose.position.x += 16.
        for point in current.objects[0].occupied_footprint:point.x += 16.
        n.input_mailbox.put('state', fresh); n.input_mailbox.put('objects', current)
    original = n.selector.update
    def select(*args):
        execution = original(*args)
        if arrival_phase == 'latest':arrive()
        return execution
    def preview(*args, **kwargs):
        if arrival_phase == 'post_preview':arrive()
        return dict(speed_limit_mps=5., samples=[], controller_rollout_samples=[])
    n.selector.update = select; monkeypatch.setattr(planner_module, 'guard_speed_preview', preview)
    n.tick()
    message = n.output.message
    assert message.valid and not message.blocked and not message.terminal and message.poses
    assert 0. < message.target_speed_mps <= 5.
    assert 'CHECKED_COLLISION_PREFIX' in n.last_report['execution_reason']
    assert n.last_report['stage2_selection']['collision_prefix']['accepted']


def history_scene():
    core, _, _, _ = scene()
    xy = np.column_stack((np.arange(5., 20.25, .25), np.zeros(61)))
    path = dict(xy=xy, yaw=np.zeros(len(xy)), end_station=20., offset=0., global_follow=True, terminal=True)
    pose = np.array([5.31, 0., 0., 3.])
    x = 3.5
    objects = [dict(id=3, source_id=9, center=np.array([x, 0., 1.]), size=np.array([.2, .2, 2.]), yaw=0.,
        polygon=np.array([[x-.1, -.1], [x+.1, -.1], [x+.1, .1], [x-.1, .1]]), velocity=np.zeros(2))]
    return core, path, pose, objects


def test_past_only_hit_keeps_exact_forward_samples_and_actual_destination():
    core, path, pose, objects = history_scene()
    assert core.validate(path, pose, objects) == (False, 'FULL_BODY_COLLISION')
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, core.validate)
    assert output is not None and audit['accepted']
    assert audit['source_start_index'] == 2
    np.testing.assert_array_equal(output['xy'], path['xy'][2:])
    np.testing.assert_array_equal(output['yaw'], path['yaw'][2:])
    np.testing.assert_array_equal(output['xy'][-1], path['xy'][-1])
    assert output['terminal'] and output['end_station'] == path['end_station']
    assert core.validate(output, pose, objects) == (True, 'VALIDATED')
    json.dumps(audit, allow_nan=False)


def test_current_occupancy_is_not_past_history_even_if_forward_points_are_clear():
    core, path, pose, objects = history_scene()
    objects[0]['center'][0] += .5; objects[0]['polygon'][:, 0] += .5
    assert core.validate(path, pose, objects)[1] == 'CURRENT_BODY_OCCUPIED'
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, core.validate)
    assert output is None and not audit['accepted']


def test_genuine_future_hit_cannot_be_hidden_by_history_trim():
    core, path, pose, objects = history_scene()
    second = copy.deepcopy(objects[0]); second['center'][0] = 15.; second['polygon'][:, 0] += 11.4
    objects.append(second)
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, core.validate)
    assert output is None and audit['reason'] == 'FUTURE_COLLISION_OR_NO_PRESENT_PAST_HIT'


def test_clear_endpoints_cannot_skip_an_unsafe_actual_entry_connector(monkeypatch):
    import morai_navigation.checked_collision_prefix as module
    core, path, pose, objects = history_scene()
    monkeypatch.setattr(module, 'trajectory_collides', lambda *args: True)
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, core.validate)
    assert output is None and audit['reason'] == 'CURRENT_TO_FORWARD_ENTRY_COLLISION'


def test_past_only_trim_still_requires_original_full_future_validator():
    core, path, pose, objects = history_scene(); calls = []
    def validate(candidate, current, original):
        calls.append(original)
        return False, 'FULL_BODY_COLLISION' if len(calls) == 1 else 'OUTSIDE_MAPPED_ROAD'
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, validate)
    assert output is None and audit['reason'] == 'FORWARD_RECHECK_FAILED'
    assert calls == [objects, objects]


def test_exact_recorded_fullapproach2_past_only_hit_and_earlier_current_overlap_are_distinct():
    from morai_navigation.lattice_road import LatticeRoad
    root = Path(__file__).resolve().parents[1]
    capture = root/'verification/corner_prefix_fullapproach2_20261101_stop_0.json'
    inputs = root/'verification/corner_prefix_fullapproach2_20261101_inputs.jsonl'
    if not capture.exists() or not inputs.exists():pytest.skip('Optional second recorded corner unavailable')
    spec = importlib.util.spec_from_file_location('forward_replay_decoder', root/'tools/replay_offroad_comfort_filter.py')
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    messages = json.loads(capture.read_text())['messages']
    wanted_states = [1793522668.7126186, 1793522668.5926309]; states = {}; observed = None
    for line in inputs.open():
        row = json.loads(line)
        if row['key'] == 'state' and replay.stamp(row['data']) in wanted_states:
            state = row['data']; point = state['pose']['position']
            states[replay.stamp(state)] = np.array([point['x'], point['y'], replay.yaw_from_quaternion(state['pose']['orientation']), state['twist']['linear']['x']])
        if row['key'] == 'objects' and replay.stamp(row['data']) == 1793522668.5239682:observed = row['data']
    assert len(states) == 2 and observed is not None
    original = messages['last_valid_candidate']
    xy = np.array([[p['pose']['position']['x'], p['pose']['position']['y']] for p in original['poses']])
    yaw = np.unwrap(np.array([replay.yaw_from_quaternion(p['pose']['orientation']) for p in original['poses']]))
    pose = states[wanted_states[0]]; nearest = int(np.argmin(np.linalg.norm(xy-pose[:2], axis=1))); begin = max(0, nearest-1)
    path = dict(xy=xy[begin:], yaw=yaw[begin:], offset=0., global_follow=True)
    reference = np.array([[p['pose']['position']['x'], p['pose']['position']['y']] for p in messages['route']['poses']])
    road = LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()), messages['route']['link_ids'])
    core = LocalRouteSelector(reference, road, InspectionConfig(transition=16., max_curvature=.13), fixed_cruise_speed=True)
    objects = replay.decode_json_occupancy(observed, wanted_states[0]+.03)
    assert core.validate(path, pose, objects) == (False, 'FULL_BODY_COLLISION')
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, core.validate)
    assert output is not None and audit['accepted']
    assert core.validate(output, pose, objects) == (True, 'VALIDATED')
    np.testing.assert_array_equal(output['xy'], path['xy'][audit['source_start_index']:])
    earlier = states[wanted_states[1]]
    assert core.validate(path, earlier, objects)[1] == 'CURRENT_BODY_OCCUPIED'
    output, audit = checked_forward_remainder(path, earlier, objects, core.cfg, core.validate)
    assert output is None and not audit['accepted']


def test_collision_in_projection_interval_is_not_certified_past_even_if_new_bridge_is_clear(monkeypatch):
    import morai_navigation.checked_collision_prefix as module
    core, path, pose, objects = history_scene()
    def mask(xy, yaw, objects, cfg):
        result = np.zeros(len(xy), bool)
        if len(xy) > 1:result[1] = True  # Interval 5.25→5.5 contains projection x5.31.
        return result
    def validate(candidate, current, original):
        return (False, 'FULL_BODY_COLLISION') if len(candidate['xy']) == len(path['xy']) else (True, 'VALIDATED')
    monkeypatch.setattr(module, 'collision_mask', mask)
    monkeypatch.setattr(module, 'trajectory_collides', lambda *args: False)
    output, audit = checked_forward_remainder(path, pose, objects, core.cfg, validate)
    assert output is None and not audit['accepted']
    assert audit['reason'] == 'FUTURE_COLLISION_OR_NO_PRESENT_PAST_HIT'


def crossing_scene(y=10.,velocity=-3.):
    core,path,pose,_=scene();core.obstacle_follow_gap_m=2.
    item=dict(id=99,center=np.array([25.,y,1.]),size=np.array([2.,1.,2.]),yaw=0.,
        polygon=np.array([[24.,y-.5],[26.,y-.5],[26.,y+.5],[24.,y+.5]]),velocity=np.array([0.,velocity]))
    return core,path,pose,[item]


def test_distant_predicted_crossing_keeps_checked_approach_without_zero_target():
    core,path,pose,objects=crossing_scene()
    assert not apply(core,path,pose,objects)[0]  # unchanged legacy default
    prefix,speed,audit=checked_collision_prefix(path,pose,objects,core.cfg,
        core.validate,core.finite_prefix_speed,5.,allow_prediction=True)
    assert prefix is not None and speed==5. and audit['prediction_only_hit']
    assert core.validate(prefix,pose,objects)==(True,'VALIDATED')
    assert prefix['xy'][-1,0]<24.-core.cfg.front
    assert not prefix['terminal'] and prefix['braking_prefix']


def test_slower_arrival_crossing_does_not_receive_approach_permission():
    core,path,pose,objects=crossing_scene(y=10.,velocity=-2.)
    prefix,speed,audit=checked_collision_prefix(path,pose,objects,core.cfg,
        core.validate,core.finite_prefix_speed,5.,allow_prediction=True)
    assert prefix is None and audit['reason']=='CAPPED_TARGET_MOTION_COLLISION'


def test_predicted_prefix_cannot_bypass_road_check():
    core,path,pose,objects=crossing_scene();core.road.contains=lambda *args:False
    prefix,_,audit=checked_collision_prefix(path,pose,objects,core.cfg,
        core.validate,core.finite_prefix_speed,5.,allow_prediction=True)
    assert prefix is None and audit['reason']=='PREFIX_RECHECK_FAILED'


def test_predicted_prefix_cannot_bypass_current_body_occupancy():
    core,path,pose,objects=crossing_scene();objects[0]['center'][:2]=0.
    objects[0]['polygon']=np.array([[-1.,-.5],[1.,-.5],[1.,.5],[-1.,.5]])
    prefix,_,audit=checked_collision_prefix(path,pose,objects,core.cfg,
        core.validate,core.finite_prefix_speed,5.,allow_prediction=True)
    assert prefix is None and audit['reason']=='NOT_FULL_BODY_COLLISION'
