"""Fixed cruise and retained geometry never replace current safety evidence."""
import copy
import json
import math

import numpy as np
import pytest
from rclpy.time import Time
from geometry_msgs.msg import Point, Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle

from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings
from morai_navigation.turn_connector import TurnSettings
from test_local_path_executor import executor


class WideRoad:
    def contains(self, points, yaw):
        return bool(np.isfinite(points).all())


def selector(reference, *, fixed=True, road=None):
    return LocalRouteSelector(reference, WideRoad() if road is None else road,
        InspectionConfig(front=3.5, rear=1.2, half_width=1.05),
        turn_settings=TurnSettings(enabled=False),
        maneuver_settings=ManeuverSettings(enabled=False), fixed_cruise_speed=fixed)


def choose(engine, pose, objects=()):
    result = inspect_candidates(pose, objects, engine.cfg, engine.reference, reference_source='GLOBAL_PATH')
    return engine.update(result, np.asarray(pose, float), objects, 0., 1)


def wall(x=25., y=0., length=4., width=1.8):
    return dict(id=3, center=np.array([x, y, 1.]), size=np.array([length, width, 2.]), yaw=0.,
        polygon=np.array([[x-length/2, y-width/2], [x+length/2, y-width/2],
                          [x+length/2, y+width/2], [x-length/2, y+width/2]]))


def test_fixed_cruise_keeps_thirty_on_valid_curve_and_valid_avoidance():
    station = np.arange(0., 48.01, .25)
    curved = np.c_[12*np.sin(station/12), 12*(1.-np.cos(station/12))]
    straight = np.c_[np.arange(0., 100., .25), np.zeros(400)]
    for reference, objects, expected_state in ((curved, [], 'FOLLOW_GLOBAL'),
                                               (straight, [wall()], 'FOLLOW_LOCAL')):
        fixed = selector(reference)
        chosen = choose(fixed, [0., 0., 0., 0.], objects)
        legacy = choose(selector(reference, fixed=False), [0., 0., 0., 0.], objects)
        assert chosen['path'] is not None and chosen['state'] == expected_state
        assert fixed.validate(chosen['path'], np.zeros(4), objects)[0]
        assert chosen['speed_mps'] == pytest.approx(30/3.6)
        assert legacy['speed_mps'] < chosen['speed_mps']


def test_fixed_cruise_does_not_override_body_collision_or_unmapped_road():
    reference = np.c_[np.arange(0., 100., .25), np.zeros(400)]
    collided = choose(selector(reference), np.zeros(4), [wall(x=1.)])
    assert collided['path'] is None and collided['speed_mps'] == 0.

    class NoRoad:
        def contains(self, points, yaw):
            return False

    unmapped = choose(selector(reference, road=NoRoad()), np.zeros(4))
    assert unmapped['path'] is None and unmapped['speed_mps'] == 0.


def test_fixed_cruise_still_brakes_for_the_real_nearby_destination():
    reference = np.c_[np.arange(0., 10.01, .25), np.zeros(41)]
    chosen = choose(selector(reference), [8., 0., 0., 2.])
    assert chosen['path'] is not None and chosen['terminal']
    assert chosen['path']['end_station'] == 10.
    assert 0. < chosen['speed_mps'] <= math.sqrt(4.*2.)


class Clock:
    def __init__(self, ns):
        self.ns = ns

    def now(self):
        return Time(nanoseconds=self.ns)


def advance_with_fresh_sensors(node, clock, seconds):
    clock.ns += int(seconds*1e9)
    state, objects = copy.deepcopy(node.state), copy.deepcopy(node.objects)
    state.header.stamp = clock.now().to_msg()
    objects.header.stamp = clock.now().to_msg()
    for item in objects.objects:
        item.last_observed_stamp = objects.header.stamp
    node.on_state(state)
    node.on_objects(objects)


def begin_held_geometry(node, monkeypatch):
    node.retain_validated_geometry = True
    node.cfg.fixed_cruise_speed = True
    node.tick()
    assert node.output.msg.valid and node.validated_candidate is node.candidate
    source = node.candidate
    clock = Clock(node.get_clock().now().nanoseconds)
    monkeypatch.setattr(node, 'get_clock', lambda: clock)
    advance_with_fresh_sensors(node, clock, 2.)
    node.candidate_rx -= 2.
    return source, clock


def test_validated_old_world_geometry_uses_fresh_evidence_without_rewriting_its_origin(executor, monkeypatch):
    node = executor
    source, clock = begin_held_geometry(node, monkeypatch)
    origin = copy.deepcopy(source.header.stamp)
    geometry = node.geometry[0].copy()
    for _ in range(3):
        node.tick()
        assert node.output.msg.valid and not node.output.msg.blocked
        assert node.candidate is source and source.header.stamp == origin
        assert np.array_equal(node.geometry[0], geometry)
        assert node.output.msg.obstacle_stamp == node.objects.header.stamp
        assert node.output.msg.target_speed_mps <= source.target_speed_mps
        status = json.loads(node.status_pub.msg.data)
        assert status['retained_while_replanning'] and status['held_generation_age_s'] > .8
        advance_with_fresh_sensors(node, clock, .2)
    assert node.count_publishers('/vehicle/control_cmd') == 0


def test_never_validated_old_proposal_cannot_inherit_retention_authority(executor, monkeypatch):
    node = executor
    node.retain_validated_geometry = True
    source = node.candidate
    clock = Clock(node.get_clock().now().nanoseconds)
    monkeypatch.setattr(node, 'get_clock', lambda: clock)
    advance_with_fresh_sensors(node, clock, 2.)
    node.candidate_rx -= 2.
    node.tick()
    assert not node.output.msg.valid and node.output.msg.blocked
    assert 'PLANNING_CANDIDATE_STALE' in node.output.msg.status
    assert node.validated_candidate is None
    assert node.candidate is source


def test_future_proposal_cannot_inherit_previously_validated_geometry(executor, monkeypatch):
    node = executor
    source, clock = begin_held_geometry(node, monkeypatch)
    proposal = copy.deepcopy(source)
    proposal.header.stamp = Time(nanoseconds=clock.ns+1_000_000_000).to_msg()
    node.on_candidate(proposal)
    assert node.validated_candidate is None
    node.tick()
    assert not node.output.msg.valid and 'PLANNING_CANDIDATE_STALE' in node.output.msg.status


@pytest.mark.parametrize('fault', ['state', 'state_invalid', 'occupancy', 'new_wall', 'entry', 'road'])
def test_retention_keeps_fresh_state_occupancy_body_and_entry_checks(executor, monkeypatch, fault):
    node = executor
    begin_held_geometry(node, monkeypatch)
    if fault == 'state':
        node.state.header.stamp.sec -= 1
    elif fault == 'state_invalid':
        node.state.status = node.state.STALE
    elif fault == 'occupancy':
        node.objects.header.stamp.sec -= 1
    elif fault == 'entry':
        node.state.pose.position.y = .6
    elif fault == 'road':
        class NoRoad:
            def contains(self, points, yaw):
                return False
        node.validator.road = NoRoad()
    else:
        obstacle = TrackedObstacle()
        obstacle.id = 7
        obstacle.pose.position = Point(x=10., z=1.)
        obstacle.pose.orientation.w = 1.
        obstacle.size = Vector3(x=2., y=2., z=2.)
        obstacle.last_observed_stamp = node.objects.header.stamp
        obstacle.occupied_footprint = [Point(x=x, y=y) for x, y in [(9., -1.), (11., -1.), (11., 1.), (9., 1.)]]
        node.objects.objects = [obstacle]
    node.tick()
    assert not node.output.msg.valid and node.output.msg.blocked


def test_retention_keeps_rejected_occupancy_barrier_until_that_observation_arrives(executor, monkeypatch):
    node = executor
    source, clock = begin_held_geometry(node, monkeypatch)
    failure = copy.deepcopy(source)
    failure.valid = False
    failure.blocked = True
    failure.status = 'BLOCKED: ALL_CANDIDATES_OBSTRUCTED'
    failure.obstacle_stamp = Time(nanoseconds=clock.ns+1_000_000).to_msg()
    node.on_candidate(failure)
    node.tick()
    assert not node.output.msg.valid and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in node.output.msg.status
    advance_with_fresh_sensors(node, clock, .01)
    node.tick()
    assert node.output.msg.valid and node.candidate is source


@pytest.mark.parametrize('reason', ['STOP', 'USER_STOP', 'UNKNOWN', 'FINISHED'])
def test_hard_stop_clears_validated_retention_authority(executor, monkeypatch, reason):
    node = executor
    source, _ = begin_held_geometry(node, monkeypatch)
    stop = copy.deepcopy(source)
    stop.valid = False
    stop.blocked = True
    stop.status = reason
    node.on_candidate(stop)
    assert node.candidate is None and node.validated_candidate is None
    node.tick()
    assert node.output.msg.blocked


def test_retained_nonterminal_prefix_still_stops_before_its_window_runs_out(executor, monkeypatch):
    node = executor
    begin_held_geometry(node, monkeypatch)
    node.state.pose.position.x = 31.
    node.state.twist.linear.x = 2.
    node.tick()
    assert node.output.msg.blocked and not node.output.msg.valid
    assert 'EXECUTION_PATH_WINDOW_EXHAUSTED' in node.output.msg.status


def test_fixed_terminal_speed_uses_distance_ahead_of_the_actual_pose(executor):
    node = executor
    node.cfg.fixed_cruise_speed = True
    node.state.pose.position.x = 98.
    node.state.twist.linear.x = 2.
    terminal = copy.deepcopy(node.candidate)
    terminal.poses = copy.deepcopy(node.route.poses[384:])
    terminal.target_speed_mps = 30/3.6
    terminal.terminal = True
    node.on_candidate(terminal)
    node.tick()
    assert node.output.msg.valid and node.output.msg.terminal
    assert 0. < node.output.msg.target_speed_mps <= math.sqrt(4.*2.)
