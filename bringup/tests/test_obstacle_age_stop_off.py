"""The MORAI opt-out removes expiry stops, while geometry remains authoritative."""
import copy
import json
import time
from types import SimpleNamespace

import pytest
from rclpy.time import Time

from morai_common.obstacle_age import age_only_failure, retain_observation
from morai_common.occupancy import decode_occupancy, stamp_seconds
from morai_navigation.execution_obstacle_bridge import ExecutionObstacleBridge
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from morai_navigation.path_tracker import PathTracker
from test_local_path_executor import executor, Capture
from test_execution_continuity import obstacle


def old_scene(n):
    n.obstacle_age_stop_enabled=False
    n.objects.header.stamp=Time(nanoseconds=n.get_clock().now().nanoseconds-2_000_000_000).to_msg()
    n.objects_rx=time.monotonic()-2.
    return copy.deepcopy(n.objects.header.stamp)


def test_old_clear_scene_can_execute_without_relabeling_it_as_fresh(executor):
    n=executor;stamp=old_scene(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked,json.loads(n.status_pub.msg.data)
    assert n.output.msg.target_speed_mps>0.
    assert n.output.msg.obstacle_stamp==stamp==n.objects.header.stamp
    report=json.loads(n.status_pub.msg.data)
    assert report['checked_sensor_age_s']>2.
    assert report['obstacle_age_stop_enabled'] is False


@pytest.mark.parametrize('status', ['LIDAR STALE','STALE_LIDAR','STALE_AFTER_PROCESSING',
    'Canonical obstacle input invalid: MERGE_INPUT_UNAVAILABLE: Canonical obstacle input stale'])
def test_expiry_only_invalid_updates_keep_the_last_observation(executor,status):
    n=executor;old_scene(n);previous=n.objects;received=n.objects_rx
    invalid=copy.deepcopy(previous);invalid.header.stamp=n.get_clock().now().to_msg()
    invalid.valid=False;invalid.status=status;n.on_objects(invalid)
    assert n.objects is previous and n.objects_rx==received
    n.tick();assert n.output.msg.valid and not n.output.msg.blocked


def test_obstacle_still_blocks_when_age_stop_is_disabled(executor):
    n=executor;old_scene(n);obstacle(n)
    n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION' in n.output.msg.status
    # A genuinely new clear observation replaces the cached occupied scene.
    objects=copy.deepcopy(n.objects);objects.objects=[];objects.header.stamp=n.get_clock().now().to_msg()
    n.on_objects(objects);n.tick()
    assert n.objects is objects and n.output.msg.valid


@pytest.mark.parametrize('fault', ['missing','map','frame','malformed','future','state','stop'])
def test_disabling_obstacle_expiry_does_not_disable_other_validation(executor,fault):
    n=executor;old_scene(n)
    if fault=='missing':n.objects=None
    if fault=='map':n.objects.map_id+=1
    if fault=='frame':n.objects.header.frame_id='wrong_frame'
    if fault=='malformed':obstacle(n);n.objects.objects[0].size.x=-1.
    if fault=='future':n.objects.header.stamp.sec+=30
    if fault=='state':n.state.header.stamp.sec-=2
    if fault=='stop':
        msg=copy.deepcopy(n.candidate);msg.valid=False;msg.blocked=True;msg.status='STOP';n.on_candidate(msg)
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid


def test_age_cache_never_masks_unknown_or_frame_map_faults(executor):
    n=executor;old_scene(n)
    for status in ('INVALID_CLOUD','DESKEW_POSE_GAP','Vehicle state stale','SENSOR_FAILED'):
        bad=copy.deepcopy(n.objects);bad.valid=False;bad.status=status
        assert not age_only_failure(status)
        assert retain_observation(n,n.objects,bad) is bad
    bad=copy.deepcopy(n.objects);bad.valid=False;bad.status='LIDAR STALE';bad.map_id+=1
    assert retain_observation(n,n.objects,bad) is bad
    assert retain_observation(n,None,bad) is bad


def test_expired_canonical_snapshot_reaches_both_bridge_and_planner(executor):
    n=executor;stamp=old_scene(n)
    bridge=ExecutionObstacleBridge()
    planner=LatticeRoutePlanner()
    try:
        for node in (bridge,planner):
            node.obstacle_age_stop_enabled=False
            node.on_state(copy.deepcopy(n.state))
            node.on_obstacles(copy.deepcopy(n.objects));node.objects_rx=time.monotonic()-2.
        bridge.pub=Capture();bridge.tick()
        assert bridge.pub.msg.valid and bridge.pub.msg.header.stamp==stamp
        # This exercises the final planner recheck as well as its input decoder.
        planner.output=Capture();planner.on_route(copy.deepcopy(n.route));planner.tick()
        assert planner.output.msg.valid and not planner.output.msg.blocked,planner.output.msg.status
        assert planner.output.msg.obstacle_stamp==stamp
        assert bridge.count_publishers('/vehicle/control_cmd')==0
        assert planner.count_publishers('/vehicle/control_cmd')==0
    finally:
        planner.destroy_node();bridge.destroy_node()


def test_default_decoder_still_expires_but_simulator_opt_out_accepts_old_scene(executor):
    n=executor;stamp=old_scene(n);now=stamp_seconds(stamp)+2.
    with pytest.raises(ValueError,match='stale'):
        decode_occupancy(n.objects,now,n.frame,n.route.map_id)
    assert decode_occupancy(n.objects,now,n.frame,n.route.map_id,max_age=None)[0]==[]


def test_controller_accepts_current_plan_with_original_old_obstacle_stamp(executor):
    n=executor;old_scene(n);n.tick();assert n.output.msg.valid
    tracker=PathTracker()
    try:
        tracker.on_route(copy.deepcopy(n.route));tracker.on_state(copy.deepcopy(n.state))
        tracker.on_local(copy.deepcopy(n.output.msg))
        with pytest.raises(ValueError,match='stale'):
            tracker.ready_local()
        tracker.obstacle_age_stop_enabled=False
        follower,speed=tracker.ready_local()
        assert follower is not None and speed>0.
        # Expiry of the PLAN itself remains distinct from obstacle expiry.
        tracker.local_rx=time.monotonic()-2.
        with pytest.raises(ValueError,match='stale'):
            tracker.ready_local()
    finally:
        tracker.destroy_node()
