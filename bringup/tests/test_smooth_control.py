"""Controller continuity across validated local-path refreshes and safe stops."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from std_srvs.srv import Trigger

from morai_navigation.follower_core import Follower
from test_lattice_controller import setup_node, local


@pytest.fixture
def tracker():
    node, route = setup_node(30., True)
    node.publisher = SimpleNamespace(publish=lambda msg: setattr(node, 'sent', msg))
    yield node, route
    node.destroy_node()
    rclpy.shutdown()


def refreshed(node, route):
    msg = local(node, route)
    if node.local is not None and msg.header.stamp == node.local.header.stamp:
        msg.header.stamp.nanosec += 1
    return msg


def test_refresh_preserves_jump_supervision_and_fault_until_explicit_restart(tracker):
    node, route = tracker
    node.on_local(refreshed(node, route)); node.tick()
    assert node.active
    node.state.pose.position.x = 3.
    node.on_local(refreshed(node, route)); node.tick()
    assert not node.active and node.reason == 'Position jumped'
    node.on_local(refreshed(node, route)); node.tick()
    assert not node.active and node.reason.startswith('FAULT:')
    assert node.start(Trigger.Request(), Trigger.Response()).success


@pytest.mark.parametrize('crop', [0, 3])
def test_republished_or_cropped_same_path_rebases_progress(tracker, crop):
    node, route = tracker
    node.on_local(refreshed(node, route)); node.tick()
    node.local_follower.progress = 6.25
    previous = node.local_follower
    msg = refreshed(node, route); msg.poses = msg.poses[crop:]
    node.on_local(msg)
    follower, _ = node.ready_local()
    assert follower.started and follower.progress == pytest.approx(6.25 - crop)
    assert np.array_equal(follower.last_position, previous.last_position)


def test_activation_takes_one_steering_step_and_fixed_speed_keeps_alignment_zero(tracker, monkeypatch):
    node, route = tracker
    node.curvature_lookahead = True
    monkeypatch.setattr('morai_navigation.path_tracker.time.monotonic', lambda: 50.)
    node.last = 49.95; node.rx = 50.; node.auto_pending_until = 55.
    msg = refreshed(node, route)
    for p in msg.poses:p.pose.position.y = .025 * p.pose.position.x ** 2
    msg.target_speed_mps = 30. / 3.6
    node.on_local(msg); node.tick()
    assert node.active and node.local_follower.reason == 'ALIGN_STEERING'
    assert node.sent.target_speed_mps == 0.
    assert node.local_follower.steer == pytest.approx(.7 * .05)
    assert node.sent.steering_tire_angle == pytest.approx(.7 * .05 * math.radians(node.max_steer))


@pytest.mark.parametrize('hold', [False, True])
def test_inactive_hold_freezes_memory_at_emitted_braking_angle(tracker, hold):
    node, route = tracker
    node.hold_steering_on_stop = hold
    node.curvature_lookahead = True
    node.on_local(refreshed(node, route)); node.tick()
    node.last_emitted_steer = .3
    node.active = False
    node.obstacle_hold.deadline = float('inf')
    msg = refreshed(node, route)
    for p in msg.poses:p.pose.position.y = .025 * p.pose.position.x ** 2
    node.on_local(msg); node.tick()
    assert node.reason.startswith('HOLD:')
    expected = .3 if hold else 0.
    assert node.sent.stop and not node.sent.active
    assert node.sent.target_speed_mps == 0.
    assert node.local_follower.steer == pytest.approx(expected)
    assert node.last_emitted_steer == pytest.approx(expected)
    assert node.sent.steering_tire_angle == pytest.approx(expected * math.radians(node.max_steer))
    # Repeated previews cannot spend steering-rate steps while brakes are held.
    node.tick()
    assert node.local_follower.steer == pytest.approx(expected)


@pytest.mark.parametrize('terminal', [False, True])
def test_only_actual_terminal_path_reports_finished(terminal):
    route = np.c_[np.arange(6.), np.zeros((6, 3))]
    follower = Follower(route, 30., sign=1, terminal=terminal)
    speed, angle, stop = follower.command(np.array([4.6, 0., 0., .5]), 0, .05)
    assert stop and speed == angle == 0.
    assert follower.reason == ('FINISHED' if terminal else 'STOP: PATH_EXHAUSTED')
    assert follower.done == terminal


@pytest.mark.parametrize('hold', [False, True])
def test_user_stop_and_route_change_keep_braking_steering_policy(tracker, hold):
    node, route = tracker
    node.hold_steering_on_stop = hold
    node.on_local(refreshed(node, route)); node.tick()
    node.last_emitted_steer = .4
    node.stop(Trigger.Request(), Trigger.Response()); node.tick()
    expected = .4 if hold else 0.
    assert not node.active and node.sent.steering_tire_angle == pytest.approx(expected * math.radians(node.max_steer))
    node.on_route(copy.deepcopy(route)); node.tick()
    assert not node.active and node.sent.steering_tire_angle == pytest.approx(expected * math.radians(node.max_steer))


def test_identical_geometry_refresh_applies_new_speed_and_block(tracker):
    node, route = tracker
    node.on_local(refreshed(node, route))
    follower, _ = node.ready_local()
    msg = refreshed(node, route)
    msg.target_speed_mps = 1.25
    node.on_local(msg)
    same, cap = node.ready_local()
    assert same is follower and cap == pytest.approx(4.5)
    blocked = refreshed(node, route)
    blocked.blocked = True
    blocked.status = 'BLOCKED: NEW_REAR_TRACK'
    node.on_local(blocked)
    with pytest.raises(ValueError, match='NEW_REAR_TRACK'):
        node.ready_local()
