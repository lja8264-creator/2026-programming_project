"""Only proven mapped offroad structures may leave the nominal speed model."""
import copy
import json
import math

import numpy as np
import pytest

from morai_common.safety import VehicleEnvelope
from morai_navigation.offroad_comfort_filter import OffroadComfortFilter, _segment_polygon_distance2, _overlapping_aabbs


def road(y=0., **kwargs):
    return dict(idx='road', points=[[-10., y], [40., y]], width_start=3.5, width_end=3.5, **kwargs)


def structure(y=6., **kwargs):
    return dict(idx='barrier', name='concrete_barrier', points=[[-10., y], [40., y]], width=2., **kwargs)


def obstacle(x=10., y=6., width=.5, **kwargs):
    return dict(id=1, source_id=7, center=np.array([x, y, 1.]), size=np.array([2., width, 2.]), yaw=0.,
                polygon=np.array([[x-1., y-width/2], [x+1., y-width/2], [x+1., y+width/2], [x-1., y+width/2]]),
                velocity=np.array([0., 0.]), **kwargs)


def run(obj=None, roads=None, structures=None, xy=None, yaw=None, pose=None, margin=.25):
    objects = [obstacle() if obj is None else obj]
    xy = np.column_stack((np.arange(21.), np.zeros(21))) if xy is None else xy
    yaw = np.zeros(len(xy)) if yaw is None else yaw
    out, audit = OffroadComfortFilter([road()] if roads is None else roads,
        [structure()] if structures is None else structures, margin).filter(
            objects, xy, yaw, [0., 0., 0., 3.] if pose is None else pose, VehicleEnvelope())
    json.dumps(audit, allow_nan=False)
    return out, audit


def reason(audit):
    return audit['objects'][0]['reason']


def test_explicit_mapped_offroad_barrier_is_removed_only_from_new_comfort_list():
    ob = obstacle(); before = copy.deepcopy(ob)
    out, audit = run(ob)
    assert out == [] and audit['excluded_count'] == 1
    assert reason(audit) == 'EXCLUDED_MAPPED_OFFROAD_STRUCTURE'
    assert audit['hard_obstacles_unchanged'] and audit['model'] == 'OFFROAD_COMFORT_ONLY'
    assert audit['objects'][0]['structure_id'] == 'barrier'
    for key in ('center', 'size', 'polygon', 'velocity'):
        np.testing.assert_array_equal(ob[key], before[key])


@pytest.mark.parametrize('name', ['concrete_curb', 'other_facilities', 'light_pole', None, 'vehicle'])
def test_raw_zero_velocity_or_shape_is_never_static_evidence(name):
    static = structure(); static['name'] = name
    out, audit = run(structures=[static])
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


@pytest.mark.parametrize('field,value', [('velocity', [0.01, 0.]), ('velocity_uncertainty', .01),
    ('turn_rate', -.01), ('partial', True), ('coasting', True), ('surface_only', True),
    ('unverified_motion', True), ('velocity', [float('nan'), 0.])])
def test_motion_uncertainty_or_incomplete_observation_keeps_original(field, value):
    ob = obstacle(); ob[field] = value
    out, audit = run(ob)
    assert len(out) == 1 and out[0] is ob and audit['excluded_count'] == 0


def test_association_uncertainty_expands_not_shrinks_original_occupancy():
    ob = obstacle(association_uncertainty_m=1.1)
    out, audit = run(ob)
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'
    assert ob['association_uncertainty_m'] == 1.1 and 'extra_padding' not in ob


@pytest.mark.parametrize('uncertainty', [-1., float('nan'), float('inf'), None])
def test_invalid_association_uncertainty_is_not_a_static_match(uncertainty):
    out, audit = run(obstacle(association_uncertainty_m=uncertainty))
    assert len(out) == 1 and reason(audit) == 'OBJECT_GEOMETRY_UNAVAILABLE'


def test_all_mapped_physical_lanes_include_opposing_and_unrelated_roads():
    out, audit = run(roads=[road(), road(6., opp_traffic=True)])
    assert len(out) == 1 and reason(audit) == 'ROAD_OVERLAP'
    # Only lazy synthetic lane-change links are excluded from the road domain.
    out, audit = run(roads=[road(), road(6., lazy_init=True)])
    assert out == []


def test_full_polygon_crossing_lane_is_kept_even_when_every_vertex_is_offroad():
    ob = obstacle(width=8., y=0.)
    assert np.all(np.abs(ob['polygon'][:, 1]) > 2.)
    out, audit = run(ob)
    assert len(out) == 1 and reason(audit) == 'ROAD_OVERLAP'
    assert _segment_polygon_distance2(np.array([-10., 0.]), np.array([40., 0.]), ob['polygon']) == 0.


def test_road_segment_fully_inside_polygon_is_not_missed_by_vertex_distances():
    polygon = np.array([[-10., -10.], [10., -10.], [10., 10.], [-10., 10.]])
    assert _segment_polygon_distance2(np.array([-1., 0.]), np.array([1., 0.]), polygon) == 0.


def test_full_width_maximum_and_map_margin_preserve_near_edge_observation():
    r = road(); r['width_start'] = 3.; r['width_end'] = 6.
    out, audit = run(obstacle(y=3.4, width=.4), roads=[r])
    assert len(out) == 1 and reason(audit) == 'ROAD_OVERLAP'


@pytest.mark.parametrize('width', [None, 0., -1., float('nan'), True])
def test_any_physical_road_with_invalid_width_disables_exclusion_without_throw(width):
    r = road(30.); r['width_end'] = width
    out, audit = run(roads=[road(), r])
    assert len(out) == 1 and not audit['available'] and audit['reason'] == 'ROAD_MAP_UNAVAILABLE'


@pytest.mark.parametrize('roads', [[], None, [None], [{'points': [[0., 0.], [0., 0.]]}]])
def test_constructor_invalid_map_fails_closed(roads):
    helper = OffroadComfortFilter(roads, [], .25)
    ob = obstacle()
    out, audit = helper.filter([ob], [[0., 0.], [1., 0.]], [0., 0.], [0., 0., 0., 1.], VehicleEnvelope())
    assert out[0] is ob and not audit['available']


def test_static_match_must_contain_entire_polygon_in_one_supplied_segment():
    # Each end fits a separate segment, but there is no mapped connecting wall.
    structures = [dict(idx='left', name='wall', width=.4, points=[[8.5, 6.], [9.1, 6.]]),
                  dict(idx='right', name='wall', width=.4, points=[[10.9, 6.], [11.5, 6.]])]
    out, audit = run(structures=structures)
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_missing_static_width_uses_only_actual_centerline_plus_map_margin():
    static = structure(); static['width'] = None
    out, audit = run(obstacle(width=.2), structures=[static])
    assert out == []
    out, audit = run(obstacle(width=.7), structures=[static])
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_existing_padding_is_used_for_whole_structure_containment():
    out, audit = run(obstacle(extra_padding=1.1))
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_tracking_error_allowance_preserves_nearby_structure_away_from_nominal_centerline():
    static = structure(3.)
    ob = obstacle(x=2., y=3.)
    out, audit = run(ob, structures=[static])
    assert len(out) == 1 and reason(audit) == 'BODY_SWEEP_OR_TRACKING_ALLOWANCE'
    expected = .5+2.*math.hypot(3.75, 1.3)*math.sin(.25/2.)
    assert audit['tracking_buffer_m'] == pytest.approx(expected)


def test_whole_future_path_not_only_current_pose_is_checked():
    xy = np.column_stack((np.arange(21.), np.r_[np.zeros(4), np.linspace(0., 6., 17)]))
    yaw = np.r_[0., np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0]))]
    out, audit = run(obstacle(x=18.), xy=xy, yaw=yaw)
    assert len(out) == 1 and reason(audit) == 'BODY_SWEEP_OR_TRACKING_ALLOWANCE'


@pytest.mark.parametrize('changes', [dict(xy=[[0., 0.], [3., 0.]]), dict(xy=[[0., 0.], [0., 0.]]),
    dict(xy=[[0., 0.], [float('nan'), 0.]]), dict(pose=[-.6, 0., 0., 3.]),
    dict(pose=[0., 0., .3, 3.]), dict(yaw=[0., 0.])])
def test_invalid_or_unvalidated_path_keeps_every_object(changes):
    out, audit = run(**changes)
    assert len(out) == 1 and audit['reason'] == 'PATH_OR_BODY_UNAVAILABLE'


@pytest.mark.parametrize('polygon', [np.zeros((3, 2)), [[0., 0.]], [[0., 0.], [1., 0.], [2., 0.]],
    [[0., 0.], [1., float('nan')], [2., 0.]]])
def test_degenerate_occupancy_never_falls_back_to_smaller_box_for_exclusion(polygon):
    ob = obstacle(); ob['polygon'] = polygon
    out, audit = run(ob)
    assert len(out) == 1 and reason(audit) == 'OBJECT_GEOMETRY_UNAVAILABLE'


def test_actual_corner_support_polygon_overlaps_road_by_three_centimetres_so_stays():
    # Exact measured hull support and nearest MGeo segment from the frozen
    # response2 trace elapsed26.8818, state1793518527.063986, obs1793518526.930665.
    # A subset suffices to prove overlap: the complete object cannot be outside.
    polygon = np.array([[179.40787200209948, 1465.0778744565325],
        [180.39304424141562, 1465.2612190746415], [180.39237430256685, 1465.2943953362526],
        [180.38626874572907, 1465.5110351953836]])
    points = [[182.11257484412477, 1465.3176101055071], [182.1159842037614, 1464.8176217295186]]
    r = dict(idx='A219BS010435', points=points, width_start=3.5, width_end=3.5)
    distance = math.sqrt(_segment_polygon_distance2(np.asarray(points[0]), np.asarray(points[1]), polygon))
    assert distance-1.75 == pytest.approx(-.030124857876110633)
    ob = obstacle(); ob['polygon'] = polygon
    out, audit = run(ob, roads=[r])
    assert len(out) == 1 and reason(audit) == 'ROAD_OVERLAP'
    assert audit['objects'][0]['road_clearance_m'] == pytest.approx(-.28012485787611063)


def test_static_capsule_aabb_is_only_broadphase_not_containment_authority():
    # Both polygon and centre fit the AABB of a diagonal segment, while its
    # upper-right corner is far outside the narrow actual capsule.
    static = dict(idx='diagonal', name='wall', points=[[5., 3.], [15., 13.]], width=.2)
    out, audit = run(obstacle(x=10., y=10.), structures=[static])
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_static_broadphase_preserves_exact_squared_tolerance_at_capsule_boundary():
    static = structure(); static['width'] = 0.
    # Its x endpoints are well within the actual segment; lateral distance is
    # very slightly above radius .25 but within the exact squared tolerance.
    ob = obstacle(width=.5+2e-12)
    out, audit = run(ob, structures=[static])
    assert out == [] and reason(audit) == 'EXCLUDED_MAPPED_OFFROAD_STRUCTURE'


def test_malformed_non_dictionary_observation_is_retained_without_exception():
    helper = OffroadComfortFilter([road()], [structure()], .25)
    out, audit = helper.filter([None], [[0., 0.], [1., 0.]], [0., 0.], [0., 0., 0., 1.], VehicleEnvelope())
    assert out == [None] and reason(audit) == 'OBJECT_GEOMETRY_UNAVAILABLE'


def test_static_broadphase_rejects_distant_segments_before_exact_distance(monkeypatch):
    import morai_navigation.offroad_comfort_filter as module
    # Road distance uses the segment-polygon function, so point-segment calls
    # here would be exclusively static-match calls. All map lanes are far.
    static = [dict(idx=str(i), name='wall', points=[[100.+i, 100.], [100.+i, 120.]], width=1.)
              for i in range(100)]
    def forbidden(*args):
        raise AssertionError('distant static segment should be rejected by cached AABB')
    monkeypatch.setattr(module, '_point_segment_distance2', forbidden)
    out, audit = run(structures=static, roads=[road(-20.)])
    assert len(out) == 1 and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_l_shaped_junction_interior_is_not_proven_offroad_by_lane_capsules():
    r = road(link_type='1'); r['points'] = [[-10., 0.], [0., 0.], [0., 10.]]
    ob = obstacle(x=-6., y=6.)
    out, audit = run(ob, roads=[r], structures=[structure()])
    assert len(out) == 1 and reason(audit) == 'JUNCTION_DOMAIN_UNCERTAIN'
    assert audit['junction_zone_count'] == 1


def test_connected_junction_rows_share_conservative_component_domain():
    horizontal = road(link_type='1', from_node_idx='a', to_node_idx='b')
    horizontal['points'] = [[-10., 0.], [0., 0.]]
    vertical = road(link_type='1', from_node_idx='b', to_node_idx='c')
    vertical['points'] = [[0., 0.], [0., 10.]]
    out, audit = run(obstacle(x=-6., y=6.), roads=[horizontal, vertical])
    assert len(out) == 1 and reason(audit) == 'JUNCTION_DOMAIN_UNCERTAIN'
    assert audit['junction_zone_count'] == 1


def test_junction_components_do_not_expand_through_normal_road_links():
    first = road(link_type='1', from_node_idx='a', to_node_idx='b')
    first['points'] = [[-10., 0.], [0., 0.]]
    ordinary = road(link_type='6', from_node_idx='b', to_node_idx='c')
    ordinary['points'] = [[0., 0.], [30., 0.]]
    second = road(link_type='1', from_node_idx='c', to_node_idx='d')
    second['points'] = [[30., 0.], [30., 10.]]
    out, audit = run(obstacle(x=10., y=6.), roads=[first, ordinary, second])
    assert out == [] and audit['junction_zone_count'] == 2


def test_missing_junction_endpoint_ids_do_not_falsely_join_unrelated_components():
    first = road(link_type='1'); first['points'] = [[-10., 0.], [0., 0.]]
    second = road(link_type='1'); second['points'] = [[30., 0.], [30., 10.]]
    out, audit = run(roads=[first, second])
    assert out == [] and audit['junction_zone_count'] == 2


def test_column_aabb_broadphase_matches_original_arrays_for_random_and_touching_boxes():
    rng = np.random.default_rng(82731)
    lower = rng.uniform(-100., 100., (1000, 2))
    upper = lower+rng.uniform(0., 10., (1000, 2))
    for lo in rng.uniform(-100., 100., (100, 2)):
        hi = lo+rng.uniform(0., 20., 2)
        expected = np.flatnonzero(np.all(upper >= lo, axis=1) & np.all(lower <= hi, axis=1))
        np.testing.assert_array_equal(_overlapping_aabbs(lower, upper, lo, hi), expected)
    for index in range(10):
        lo, hi = upper[index], upper[index]
        expected = np.flatnonzero(np.all(upper >= lo, axis=1) & np.all(lower <= hi, axis=1))
        np.testing.assert_array_equal(_overlapping_aabbs(lower, upper, lo, hi), expected)
        assert index in expected


def test_column_aabb_broadphase_matches_recorded_all_eighteen_object_candidates():
    # Optional large verification capture is generated by the offline replay
    # tool; the randomized/touching regression above is always portable.
    from pathlib import Path
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    paths = [root/'verification/road_wall_readonly_audit_20261101.json',
             root/'verification/corner_acceleration_response2_20261101_inputs.jsonl',
             root/'verification/corner_acceleration_response2_20261101.jsonl']
    loader = root/'tools/replay_offroad_comfort_filter.py'
    if not loader.exists() or not all(path.exists() for path in paths):
        pytest.skip('Recorded verification inputs are not distributed with source-only checkout')
    spec = importlib.util.spec_from_file_location('offroad_replay_for_candidate_test', loader)
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    _, _, _, objects, _, _, _, _ = replay.load_scene(*paths)
    from morai_navigation.candidate_collision import occupied_polygon
    map_dir = root/'src/morai_navigation/maps/katri'
    helper = OffroadComfortFilter(json.loads((map_dir/'link_set.json').read_text()),
                                  json.loads((map_dir/'object_set.json').read_text()), .25)
    assert helper.available and len(objects) == 18
    for obj in objects:
        polygon = occupied_polygon(obj); lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        expected = np.flatnonzero(np.all(helper.road_hi >= lo, axis=1) & np.all(helper.road_lo <= hi, axis=1))
        np.testing.assert_array_equal(_overlapping_aabbs(helper.road_lo, helper.road_hi, lo, hi), expected)
    assert helper.possible_static_match(objects) is False


def test_possible_static_match_positive_is_only_a_hint_not_a_geometry_authorization():
    helper = OffroadComfortFilter([road()], [structure()], .25)
    assert helper.possible_static_match([obstacle()]) is True
    diagonal = dict(idx='diagonal', name='wall', points=[[5., 3.], [15., 13.]], width=.2)
    helper = OffroadComfortFilter([road()], [diagonal], .25)
    ob = obstacle(x=10., y=10.)
    assert helper.possible_static_match([ob]) is True
    out, audit = helper.filter([ob], np.column_stack((np.arange(21.), np.zeros(21))),
                              np.zeros(21), [0., 0., 0., 3.], VehicleEnvelope())
    assert out[0] is ob and reason(audit) == 'NO_EXPLICIT_STATIC_MAP_MATCH'


def test_possible_static_match_any_object_and_inclusive_touch_bounds():
    helper = OffroadComfortFilter([road()], [structure()], .25)
    assert helper.possible_static_match([]) is False
    assert helper.possible_static_match([obstacle(y=20.)]) is False
    assert helper.possible_static_match([obstacle(y=20.), obstacle()]) is True
    assert helper.possible_static_match([obstacle(width=2.5)]) is True


@pytest.mark.parametrize('polygon', [None, [], [[0., 0.]], [[0., 0.], [1., 1.], [2., 2.]],
    [[0., 0.], [float('nan'), 1.], [2., 0.]]])
def test_possible_static_match_invalid_polygon_delegates_to_full_failclosed_filter(polygon):
    helper = OffroadComfortFilter([road()], [structure()], .25)
    ob = obstacle(); ob['polygon'] = polygon
    assert helper.possible_static_match([ob]) is True
    del ob['polygon']
    assert helper.possible_static_match([ob]) is True


@pytest.mark.parametrize('objects', [None, [None], [1], [{}]])
def test_possible_static_match_exception_is_never_false_clear_assurance(objects):
    helper = OffroadComfortFilter([road()], [structure()], .25)
    assert helper.possible_static_match(objects) is True


def test_possible_static_match_unavailable_map_is_explicitly_false_for_separate_audit():
    helper = OffroadComfortFilter([], [structure()], .25)
    assert not helper.available and helper.possible_static_match([None]) is False


@pytest.mark.parametrize('field,value', [('extra_padding', -.1), ('extra_padding', float('nan')),
                                      ('association_uncertainty_m', -.1), ('association_uncertainty_m', None)])
def test_possible_static_match_invalid_expansion_delegates(field, value):
    helper = OffroadComfortFilter([road()], [structure()], .25)
    ob = obstacle(y=20.); ob[field] = value
    assert helper.possible_static_match([ob]) is True


def test_possible_static_match_false_remains_false_under_nonnegative_expansion_randomized():
    from morai_navigation.candidate_collision import occupied_polygon
    rng = np.random.default_rng(90115)
    helper = OffroadComfortFilter([road()], [structure()], .25)
    false_cases = 0
    for _ in range(200):
        ob = obstacle(x=float(rng.uniform(-20., 50.)), y=float(rng.uniform(-5., 20.)),
                      width=float(rng.uniform(.1, 3.)))
        ob['extra_padding'] = float(rng.uniform(0., 3.))
        ob['association_uncertainty_m'] = float(rng.uniform(0., 3.))
        possible = helper.possible_static_match([ob])
        expanded = dict(ob, extra_padding=ob['extra_padding']+ob['association_uncertainty_m'])
        polygon = occupied_polygon(expanded)
        lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        expanded_fit = bool(np.any(np.all(lo >= helper.structure_lo, axis=1) &
                                   np.all(hi <= helper.structure_hi, axis=1)))
        if not possible:
            false_cases += 1
            assert not expanded_fit
    assert false_cases > 100


def test_possible_static_match_does_not_change_original_padding_or_polygon():
    helper = OffroadComfortFilter([road()], [structure()], .25)
    ob = obstacle(extra_padding=1., association_uncertainty_m=.2); before = copy.deepcopy(ob)
    assert helper.possible_static_match([ob]) is True
    np.testing.assert_array_equal(ob['polygon'], before['polygon'])
    assert ob['extra_padding'] == 1. and ob['association_uncertainty_m'] == .2
