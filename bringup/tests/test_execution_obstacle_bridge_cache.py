"""Fresh-scan cache cannot hide invalid, missing, old or different-map input."""
import copy
import time
from types import SimpleNamespace

import pytest
import rclpy
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacles,TrackedObstacles
from morai_navigation.execution_obstacle_bridge import ExecutionObstacleBridge


def shifted(stamp,seconds):
    ns=stamp.sec*10**9+stamp.nanosec+round(seconds*10**9)
    return Time(sec=ns//10**9,nanosec=ns%10**9)


def add_poses(node,stamp):
    for seconds in (-.05,.05):
        pose=Odometry();pose.header.frame_id='mgeo_local';pose.child_frame_id='base_link'
        pose.header.stamp=shifted(stamp,seconds);pose.pose.pose.orientation.w=1.;node.scan_buffer.add_pose(pose)


@pytest.fixture
def bridge():
    rclpy.init();node=ExecutionObstacleBridge();output=[];node.pub=SimpleNamespace(publish=output.append)
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.child_frame_id='base_link'
    state.header.stamp=node.get_clock().now().to_msg();state.status=CmdAndPoseVel.VALID
    state.map_id=1;state.pose.orientation.w=1.;node.on_state(state)
    raw=LidarObstacles();raw.header.frame_id='base_link';raw.header.stamp=shifted(state.header.stamp,-.05)
    raw.valid=True;raw.status='OK';add_poses(node,raw.header.stamp);node.on_raw(raw)
    calls=[];original=node.obstacle_snapshot
    def snapshot(now):calls.append(now);return original(now)
    node.obstacle_snapshot=snapshot
    try:yield node,output,calls
    finally:node.destroy_node();rclpy.shutdown()


def test_healthy_empty_scan_is_cached_without_refreshing_its_sensor_stamp(bridge):
    node,output,calls=bridge;node.tick();node.tick();node.tick()
    assert len(calls)==1 and len(output)==1
    assert output[0].valid and not output[0].objects
    assert output[0].header.stamp==node.raw.header.stamp
    # Same stamp on a different message still requires validation.
    node.on_raw(copy.deepcopy(node.raw));node.tick();assert len(calls)==2


@pytest.mark.parametrize('fault',['sensor_old','receive_old','invalid_new_scan','bad_frame','state_old','map_change'])
def test_cached_scan_never_hides_a_watchdog_or_new_invalid_input(bridge,fault):
    node,output,calls=bridge;node.tick();assert output[-1].valid
    if fault=='sensor_old':node.raw.header.stamp=shifted(node.raw.header.stamp,-1.)
    if fault=='receive_old':node.raw_rx-=1.
    if fault=='invalid_new_scan':
        msg=copy.deepcopy(node.raw);msg.valid=False;msg.status='SENSOR_FAILED';node.on_raw(msg)
    if fault=='bad_frame':node.raw.header.frame_id='wrong'
    if fault=='state_old':node.state_rx-=1.
    if fault=='map_change':
        state=copy.deepcopy(node.state);state.map_id=2;node.on_state(state)
    node.tick()
    assert not output[-1].valid and output[-1].status
    assert node.last_key is None and node.cached_input is None


def canonical(node):
    msg=TrackedObstacles();msg.header.frame_id='mgeo_local';msg.header.stamp=copy.deepcopy(node.raw.header.stamp)
    msg.map_id=1;msg.valid=True;msg.status='OK';return msg


def test_canonical_fallback_cache_yields_to_new_raw_and_retries_waiting_transform(bridge):
    node,output,calls=bridge;fallback=canonical(node);raw=node.raw;node.raw=None;node.on_obstacles(fallback)
    node.tick();node.tick();assert len(calls)==1
    assert node.cached_source=='TRACKED_OCCUPANCY'
    node.scan_buffer.clear();node.on_raw(raw)
    node.tick();node.tick();assert len(calls)==3
    assert node.cached_source=='TRACKED_OCCUPANCY'
    add_poses(node,raw.header.stamp);node.tick()
    assert node.cached_source=='FRESH_SCAN_OCCUPANCY' and len(calls)==4
    assert output[-1].valid and output[-1].status=='SCAN_TIME_EXECUTION_OCCUPANCY'


def test_new_invalid_raw_blocks_a_cached_canonical_fallback(bridge):
    node,output,calls=bridge;fallback=canonical(node);raw=node.raw;node.raw=None;node.on_obstacles(fallback)
    node.tick();node.tick();assert len(calls)==1
    raw.valid=False;raw.status='SENSOR_FAILED';node.on_raw(raw);node.tick()
    assert not output[-1].valid and 'SENSOR_FAILED' in output[-1].status


def test_cached_canonical_still_expires_and_new_invalid_canonical_is_rejected(bridge):
    node,output,calls=bridge;fallback=canonical(node);node.raw=None;node.on_obstacles(fallback);node.tick()
    node.objects_rx-=1.;node.tick();assert not output[-1].valid
    fallback.valid=False;fallback.status='TRACKER_FAILED';node.on_obstacles(fallback);node.tick()
    assert not output[-1].valid and 'TRACKER_FAILED' in output[-1].status


def test_clock_rollback_and_cleared_pose_history_force_validation(bridge):
    node,output,calls=bridge;node.tick();assert not node.unchanged_fresh_input(node.cached_at-1.)
    node.scan_buffer.clear();node.tick()
    assert len(calls)==2 and not output[-1].valid
