"""Lead following re-cuts the planner braking prefix at the lead's current position."""
import copy, json
import pytest
from geometry_msgs.msg import Point, Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from test_local_path_executor import executor


def lead(node, x, vx=0.):
    obj = TrackedObstacle(); obj.id = 9
    obj.pose.position = Point(x=float(x), z=1.); obj.pose.orientation.w = 1.
    obj.size = Vector3(x=4.5, y=1.8, z=1.5); obj.velocity = Vector3(x=float(vx))
    obj.last_observed_stamp = node.objects.header.stamp
    obj.occupied_footprint = [Point(x=x+dx, y=dy) for dx, dy in [(-2.25, -.9), (2.25, -.9), (2.25, .9), (-2.25, .9)]]
    node.objects.objects = [obj]


def follow_prefix(n, length_m, speed):
    c = copy.deepcopy(n.candidate)
    c.poses = c.poses[:int(length_m / .25) + 1]
    c.status = 'FOLLOW_GLOBAL:BRAKING_PREFIX'; c.target_speed_mps = speed
    c.header.stamp = n.get_clock().now().to_msg()
    n.on_candidate(c)


def run(n, live, lead_x, lead_v, ego_v=4.):
    n.collision_prefix_enabled = True; n.obstacle_follow_gap_m = 3.
    n.live_lead_follow = live; n.global_follow_extension = True
    n.state.twist.linear.x = ego_v
    follow_prefix(n, 12., 2.)          # planner snapshot: lead was ~20 m ahead
    lead(n, lead_x, lead_v)            # lead has since moved on
    n.tick()
    return n.output.msg, json.loads(n.status_pub.msg.data)


def test_lead_moved_away_extends_path_and_raises_speed(executor):
    base = copy.deepcopy(executor.candidate)
    old, _ = run(executor, False, 30., 5.)
    executor.on_candidate(copy.deepcopy(base)); executor.last_validated = None; executor.validated_candidate = None
    new, status = run(executor, True, 30., 5.)
    print('old', len(old.poses), old.target_speed_mps, 'new', len(new.poses), new.target_speed_mps, status.get('live_lead_follow'))
    assert old.valid and new.valid
    assert len(new.poses) > len(old.poses)
    assert new.target_speed_mps > old.target_speed_mps
    assert status['live_lead_follow']['applied']
    xs = [p.pose.position.x for p in new.poses]
    assert max(xs) + 3.5 < 30. - 2.25   # still stops behind the lead's rear


def test_close_stopped_lead_still_limits(executor):
    msg, _ = run(executor, True, 9., 0.)
    assert (not msg.valid) or msg.target_speed_mps < 2.
    if msg.valid:
        assert max(p.pose.position.x for p in msg.poses) + 3.5 < 9. - 2.25


def test_disabled_is_unchanged(executor):
    msg, status = run(executor, False, 30., 5.)
    assert 'live_lead_follow' not in status
    assert len(msg.poses) <= int(12. / .25) + 1
