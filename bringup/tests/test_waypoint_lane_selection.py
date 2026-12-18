import math
from pathlib import Path

import numpy as np
import pytest

from morai_navigation.planner_core import Planner


@pytest.fixture(scope='module')
def planner():
    return Planner(Path(__file__).resolve().parents[1] / 'src/morai_navigation/maps/katri/link_set.json')


def test_katri_intersection_waypoint_avoids_wrong_lane_loop(planner):
    start = [139.7014923095703, 1393.544189453125, 1.2544306027276662]
    goal = [74.21202087402344, 1517.3013916015625, 1.4192420577288882]
    strict, strict_ids = planner.route(start, goal)
    route, ids, target = planner.route_waypoint(start, goal)
    assert np.linalg.norm(np.diff(strict, axis=0), axis=1).sum() > 600
    assert np.linalg.norm(np.diff(route, axis=0), axis=1).sum() < 200
    assert strict_ids[-1] == 'A219BS010094'
    assert ids[-1] == 'A219BS010093'
    assert np.linalg.norm(np.array(target[:2])-goal[:2]) < 5
    assert 'A219BS010631' in ids
    np.testing.assert_allclose(route[-1], target[:2])


def test_zero_tolerance_keeps_selected_lane(planner):
    start = [139.7014923095703, 1393.544189453125, 1.2544306027276662]
    goal = [74.21202087402344, 1517.3013916015625, 1.4192420577288882]
    _, ids, _ = planner.route_waypoint(start, goal, tolerance_m=0)
    assert ids[-1] == 'A219BS010094'


def test_invalid_waypoint_tolerance(planner):
    with pytest.raises(ValueError, match='tolerance'):
        planner.route_waypoint([0, 0, 0], [0, 0, 0], tolerance_m=math.nan)


def test_junction_boundary_without_lateral_metadata(planner):
    start = [140.26330496371423, 1401.818753570788, 1.4499117105290875]
    goal = [73.84403991699219, 1511.02978515625, 1.4520603628682587]
    assert planner.match(goal[:2], goal[2])[1] == 'A219BS010091'
    strict, _ = planner.route(start, goal)
    route, ids, target = planner.route_waypoint(start, goal)
    assert np.linalg.norm(np.diff(strict, axis=0), axis=1).sum() > 600
    assert np.linalg.norm(np.diff(route, axis=0), axis=1).sum() < 200
    assert 'A219BS010631' in ids
    assert ids[-1] in ('A219BS010619', 'A219BS010093')
    assert np.linalg.norm(np.array(target[:2])-goal[:2]) <= 5
    np.testing.assert_allclose(route[-1], target[:2])
