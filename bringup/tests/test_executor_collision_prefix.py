"""A distant new collision permits only checked, bounded braking geometry."""
import copy
import json
import numpy as np
import pytest
from geometry_msgs.msg import Point, Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from morai_common.occupancy import decode_occupancy
from test_local_path_executor import executor


def obstacle(node, x):
    obj = TrackedObstacle()
    obj.id = 71
    obj.pose.position = Point(x=float(x), z=1.)
    obj.pose.orientation.w = 1.
    obj.size = Vector3(x=2., y=1., z=2.)
    obj.last_observed_stamp = node.objects.header.stamp
    obj.occupied_footprint = [Point(x=x+dx, y=dy) for dx, dy in
                              [(-1., -.5), (1., -.5), (1., .5), (-1., .5)]]
    node.objects.objects = [obj]


def test_published_prefix_excludes_blocked_tail_and_cannot_finish_mission(executor):
    n = executor
    n.collision_prefix_enabled = True
    n.candidate.terminal = True
    n.state.twist.linear.x = 3.
    parent = copy.deepcopy(n.candidate)
    obstacle(n, 22.)
    n.tick()
    msg = n.output.msg
    assert msg.valid and not msg.blocked and not msg.terminal
    assert 3 <= len(msg.poses) < len(parent.poses)
    assert msg.poses == parent.poses[:len(msg.poses)]
    assert n.candidate.poses == parent.poses
    assert n.last_validated is None and n.validated_candidate is None
    xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
    path = dict(xy=xy, yaw=np.zeros(len(xy)), global_follow=True)
    now = n.get_clock().now().nanoseconds / 1e9
    objects, _ = decode_occupancy(n.objects, now, n.frame, n.route.map_id, .5)
    pose = np.array([0., 0., 0., 3.])
    assert n.validator.validate(path, pose, objects) == (True, 'VALIDATED')
    assert 0. < msg.target_speed_mps <= n.validator.finite_prefix_speed(path, pose, parent.target_speed_mps)
    assert json.loads(n.status_pub.msg.data)['reason'] == 'VALIDATED_COLLISION_BRAKING_PREFIX'
    assert n.count_publishers('/vehicle/control_cmd') == 0


def test_partial_check_never_overwrites_complete_fallback_cache(executor):
    n = executor
    n.collision_prefix_enabled = True
    n.tick()
    cache = n.last_validated
    proposal = copy.deepcopy(n.candidate)
    proposal.header.stamp.nanosec += 1
    n.on_candidate(proposal)
    obstacle(n, 22.)
    n.tick()
    assert n.output.msg.valid and n.last_validated is cache
    assert n.validated_candidate is None
    n.objects.objects = []
    n.tick()
    assert n.output.msg.valid and len(n.output.msg.poses) == len(proposal.poses)
    assert n.validated_candidate is proposal


@pytest.mark.parametrize('fault', ['current_body', 'state_stale', 'objects_stale', 'road', 'manual_stop'])
def test_prefix_never_bypasses_mandatory_gates(executor, fault):
    n = executor
    n.collision_prefix_enabled = True
    obstacle(n, 22.)
    if fault == 'current_body': obstacle(n, 0.)
    elif fault == 'state_stale': n.state.header.stamp.sec -= 2
    elif fault == 'objects_stale': n.objects.header.stamp.sec -= 2
    elif fault == 'road': n.validator.road = None
    elif fault == 'manual_stop': n.hard_stop = 'STOP'
    n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid and not n.output.msg.poses


def test_feature_is_opt_in(executor):
    n = executor
    assert not n.collision_prefix_enabled
    obstacle(n, 22.)
    n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION' in n.output.msg.status


def test_new_collision_scan_barrier_precedes_retained_prefix(executor):
    n = executor
    n.collision_prefix_enabled = True
    n.retain_validated_geometry = True
    n.tick()
    failure = copy.deepcopy(n.candidate)
    failure.valid = False
    failure.blocked = True
    failure.status = 'BLOCKED: POST_PREVIEW_RECHECK: FULL_BODY_COLLISION'
    failure.obstacle_stamp = n.get_clock().now().to_msg()
    n.on_candidate(failure)
    n.tick()
    assert n.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in n.output.msg.status
    n.objects.header.stamp = copy.deepcopy(failure.obstacle_stamp)
    obstacle(n, 22.)
    n.tick()
    assert n.output.msg.valid and len(n.output.msg.poses) < len(n.candidate.poses)


def test_parent_guard_restrictions_still_apply_to_shortened_output(executor):
    from std_msgs.msg import String
    from test_executor_moving_guard_profile import hint
    n = executor
    n.collision_prefix_enabled = True
    n.moving_guard_profile_enabled = True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick()
    old_cap = n.output.msg.target_speed_mps
    obstacle(n, 22.)
    n.tick()
    assert n.output.msg.valid and len(n.output.msg.poses) < len(n.candidate.poses)
    assert 0. < n.output.msg.target_speed_mps <= old_cap
    assert json.loads(n.status_pub.msg.data)['moving_guard_profile_reason'] == 'MOVING_ENVELOPE'


def test_planner_prefix_identity_can_keep_long_parent_spatial_constraints(executor):
    import hashlib
    from std_msgs.msg import String
    from test_executor_moving_guard_profile import hint
    n = executor
    n.moving_guard_profile_enabled = True
    parent_xy = n.geometry[0].copy()
    prefix = copy.deepcopy(n.candidate)
    prefix.poses = prefix.poses[:61]
    prefix.header.stamp = n.get_clock().now().to_msg()
    profile = hint(n, source=prefix, geometry=parent_xy)
    prefix_xy = parent_xy[:61]
    profile['geometry_digest'] = hashlib.sha256(np.asarray(prefix_xy, dtype='<f8').tobytes()).hexdigest()
    n.on_candidate(prefix)
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=profile))))
    n.tick()
    assert n.output.msg.valid and 0. < n.output.msg.target_speed_mps < prefix.target_speed_mps
    assert json.loads(n.status_pub.msg.data)['moving_guard_profile_reason'] == 'MOVING_ENVELOPE'


def test_already_passed_body_collision_is_separated_from_actual_forward_sweep(executor):
    n = executor
    n.collision_prefix_enabled = True
    n.state.pose.position.x = 5.31
    obstacle(n, 3.5)
    obj = n.objects.objects[0]
    obj.size.x = obj.size.y = .2
    obj.occupied_footprint = [Point(x=3.5+dx, y=dy) for dx, dy in
                              [(-.1, -.1), (.1, -.1), (.1, .1), (-.1, .1)]]
    n.tick()
    assert n.output.msg.valid and n.output.msg.poses[0].pose.position.x > 5.31
    assert n.output.msg.poses[-1] == n.candidate.poses[-1]
    assert n.output.msg.terminal == n.candidate.terminal
    assert n.last_validated is None
    audit = json.loads(n.status_pub.msg.data)['checked_forward_remainder']
    assert audit['accepted']
    # Moving the observed polygon into today's real rear footprint must stop.
    obj.pose.position.x += .5
    for point in obj.occupied_footprint: point.x += .5
    n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid


def test_future_crossing_keeps_publishing_a_positive_checked_approach(executor):
    n=executor;n.collision_prefix_enabled=True;n.obstacle_follow_gap_m=2.
    n.validator.obstacle_follow_gap_m=2.;n.state.twist.linear.x=3.
    obstacle(n,25.);obj=n.objects.objects[0]
    obj.pose.position.y=10.;obj.motion_verified=True;obj.velocity.y=-3.
    for point in obj.occupied_footprint:point.y+=10.
    n.tick();message=n.output.msg
    assert message.valid and not message.blocked and message.target_speed_mps>0
    assert 3<=len(message.poses)<len(n.candidate.poses)
    evidence=json.loads(n.status_pub.msg.data)['collision_braking_prefix']
    assert evidence['accepted'] and evidence['prediction_only_hit']
    assert n.count_publishers('/vehicle/control_cmd')==0


@pytest.mark.parametrize('marked',[False,True])
def test_transport_keeps_bumper_gap_policy_for_short_checked_prefix(executor,marked):
    from morai_navigation.plan_contract import path_status
    n=executor;n.collision_prefix_enabled=True;n.obstacle_follow_gap_m=2.
    n.validator.obstacle_follow_gap_m=2.
    candidate=copy.deepcopy(n.candidate);candidate.poses=candidate.poses[:16]
    candidate.status=path_status('FOLLOW_GLOBAL',dict(braking_prefix=marked))
    n.on_candidate(candidate);n.state.pose.position.x=.25;n.tick()
    if marked:
        assert n.output.msg.valid and 0<n.output.msg.target_speed_mps<=candidate.target_speed_mps
        assert n.output.msg.status.endswith(':BRAKING_PREFIX')
        obstacle(n,4.);n.tick()
        assert n.output.msg.blocked and not n.output.msg.valid
    else:
        assert n.output.msg.blocked and 'EXECUTION_PATH_WINDOW_EXHAUSTED' in n.output.msg.status
