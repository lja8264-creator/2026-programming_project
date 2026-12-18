"""A checked destination remainder must not die at the generic 6m cutoff."""
import json
from pathlib import Path

import numpy as np
import pytest

from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector


class Road:
    def contains(self, points, yaw):
        return bool((np.abs(points[:, :, 1]) < 8.).all())


def scene(end=20., stored_end=None, pose_x=15.2, horizon=35., offset=.25):
    reference = np.column_stack((np.arange(0., 20.001, .2), np.zeros(101)))
    core = LocalRouteSelector(reference, Road(), InspectionConfig(transition=16., max_curvature=.13),
                              fixed_cruise_speed=True, prefix_braking=(.85, 1.))
    xy = np.column_stack((np.linspace(14., end, int(np.ceil((end-14.)/.2))+1),
                          np.full(int(np.ceil((end-14.)/.2))+1, offset)))
    core.active = dict(xy=xy, yaw=np.zeros(len(xy)), offset=offset,
                       end_station=end if stored_end is None else stored_end)
    core.pass_station = 18.
    core.mode = 'FOLLOW_LOCAL'
    pose = np.array([pose_x, offset, 0., 2.])
    return core, pose, horizon


def test_short_terminal_remainder_keeps_original_pass_gate_and_brakes_at_real_goal():
    core, pose, _ = scene()
    result = inspect_candidates(pose, [], core.cfg, core.reference, reference_source='GLOBAL_PATH')
    execution = core.update(result, pose, [], 1., 1)
    assert result['global_path_safety']['execution_valid']
    assert execution['path'] is not None and execution['path'].get('retained')
    assert execution['state'] == 'FOLLOW_LOCAL' and execution['terminal']
    assert 0. < execution['speed_mps'] < core.cfg.cruise_mps
    assert core.pass_station == 18.
    assert core.validate(execution['path'], pose, [])[0]
    # Forward progress naturally satisfies the original gate; it is not erased
    # by disappearance of the old blocker or by the near-destination shortcut.
    pose[0] = 18.3
    for now in (1.1, 1.3, 1.5):
        result = inspect_candidates(pose, [], core.cfg, core.reference, reference_source='GLOBAL_PATH')
        execution = core.update(result, pose, [], now, now)
    assert execution['path'] is not None and execution['state'] == 'RETURN_GLOBAL'
    assert core.pass_station == 18.


def test_subsample_terminal_tail_is_actually_appended_before_short_remainder_acceptance():
    core, pose, horizon = scene(end=19.9)
    retained = core.committed(pose, [], 15.2, horizon)
    assert retained is not None and retained['end_station'] == pytest.approx(core.arc[-1])
    np.testing.assert_allclose(retained['xy'][-1], [20., .25], atol=1e-10)
    assert core.validate(retained, pose, [])[0]


def test_short_nonterminal_remainder_still_rejected_by_original_six_metre_guard():
    core, pose, _ = scene(end=19.9)
    core.active['end_station'] = 19.9
    assert core.committed(pose, [], 15.2, 4.) is None


def test_claimed_terminal_station_does_not_authorize_a_far_physical_endpoint():
    core, pose, horizon = scene(end=18., stored_end=20.)
    assert core.committed(pose, [], 15.2, horizon) is None


@pytest.mark.parametrize('blocked_at', [15., 21.])
def test_current_body_and_future_body_collision_still_reject_short_terminal(blocked_at):
    core, pose, horizon = scene()
    objects = [dict(id=1, center=np.array([blocked_at, .25, 1.]), size=np.ones(3), yaw=0.)]
    assert core.committed(pose, objects, 15.2, horizon) is None


def test_actual_body_road_and_entry_checks_are_preserved():
    core, pose, horizon = scene()
    class BlockedRoad:
        def contains(self, points, yaw):return False
    core.road = BlockedRoad()
    assert core.committed(pose, [], 15.2, horizon) is None
    core.road = Road(); pose[1] = 2.
    assert core.committed(pose, [], 15.2, horizon) is None


def test_curvature_check_is_preserved_for_short_terminal_remainder():
    core, pose, horizon = scene()
    core.active['xy'][10:, 1] += .5*np.sin(np.arange(len(core.active['xy'])-10)*2.)
    assert core.committed(pose, [], 15.2, horizon) is None


def recorded_scene():
    # Large live captures are optional in a source-only checkout. This replay
    # labels inferred internal state separately from saved source geometry.
    import importlib.util
    from morai_navigation.lattice_road import LatticeRoad
    root = Path(__file__).resolve().parents[1]
    capture = root/'verification/corner_hold_resume_20261101_stop_2.json'
    inputs = root/'verification/corner_hold_resume_20261101_inputs.jsonl'
    loader = root/'tools/replay_offroad_comfort_filter.py'
    if not all(p.exists() for p in (capture, inputs, loader)):
        pytest.skip('Optional recorded MORAI evidence is unavailable')
    spec = importlib.util.spec_from_file_location('terminal_replay_decoder', loader)
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    messages = json.loads(capture.read_text())['messages']; selection = messages['selection']
    wanted = selection['global_path_safety']['input_state_stamp_s']
    state = next(row['data'] for line in inputs.open() if (row := json.loads(line))['key'] == 'state'
                 and replay.stamp(row['data']) == wanted)
    position = state['pose']['position']
    pose = np.array([position['x'], position['y'], replay.yaw_from_quaternion(state['pose']['orientation']),
                     state['twist']['linear']['x']])
    def coordinates(message):
        return np.array([[p['pose']['position']['x'], p['pose']['position']['y']] for p in message['poses']])
    reference, xy = coordinates(messages['route']), coordinates(messages['last_valid_candidate'])
    yaw = np.unwrap(np.array([replay.yaw_from_quaternion(p['pose']['orientation'])
                              for p in messages['last_valid_candidate']['poses']]))
    end, offset, _, _ = projection(reference, [*xy[-1], yaw[-1], 0.])
    road = LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),
                       messages['route']['link_ids'])
    core = LocalRouteSelector(reference, road, InspectionConfig(transition=16., max_curvature=.13),
                              fixed_cruise_speed=True, prefix_braking=(.85, 1.))
    core.active = dict(xy=xy, yaw=yaw, offset=offset, end_station=end)
    core.pass_station = selection['return_guard_pass_station_m']; core.mode = 'FOLLOW_LOCAL'
    now = selection['global_path_safety']['evaluated_at_s']
    objects = replay.decode_json_occupancy(messages['objects'], now)
    return core, pose, objects, now


def test_recorded_short_terminal_geometry_that_previous_cutoff_discarded_is_validated():
    core, pose, objects, now = recorded_scene()
    result = inspect_candidates(pose, objects, core.cfg, core.reference, reference_source='GLOBAL_PATH')
    execution = core.update(result, pose, objects, now, now)
    assert result['global_path_safety']['reason'] == 'VALIDATED'
    assert execution['path'] is not None and execution['path'].get('retained')
    assert execution['state'] == 'FOLLOW_LOCAL' and execution['terminal']
    assert 0. < execution['speed_mps'] < 30./3.6
    assert core.pass_station == pytest.approx(68.10325023168747)
    assert core.validate(execution['path'], pose, objects)[0]
