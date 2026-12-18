"""Discard expired unaccepted entries while retaining only proven old geometry."""
import copy,json,time
import pytest
from rclpy.time import Time
from test_local_path_executor import executor
from test_candidate_acceptance import accepted,proposal
from test_validated_geometry_hold import fresh_inputs,old_generation,obstruction


def pending_after_successful_fallback(node):
    old=node.candidate;old_generation(node,2.5);old_stamp=copy.deepcopy(old.header.stamp)
    pending=proposal(node);node.on_candidate(pending);fresh_inputs(node);node.tick()
    assert node.output.msg.valid and node.validated_candidate is old and node.candidate is pending
    old_generation(node,1.2)
    return old,pending,old_stamp


def test_expired_entry_proposal_is_discarded_without_retiming_validated_geometry(accepted):
    node=accepted;old,pending,stamp=pending_after_successful_fallback(node)
    pending_stamp=copy.deepcopy(pending.header.stamp);old_received=node.last_validated[2]
    fresh_inputs(node);node.tick()
    assert node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is old and node.candidate_rx==old_received
    assert old.header.stamp==stamp and pending.header.stamp==pending_stamp
    status=json.loads(node.status_pub.msg.data)
    assert status['discarded_pending_candidate_age_s']>=1.2 and status['held_generation_age_s']>=2.5
    assert status['source_generation_stamp_s']==stamp.sec+stamp.nanosec/1e9


def test_expiry_never_hides_new_collision_on_the_revalidated_predecessor(accepted):
    node=accepted;pending_after_successful_fallback(node);fresh_inputs(node);obstruction(node);node.tick()
    assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status


def test_discard_preserves_new_proposal_sensor_evidence_barrier(accepted):
    node=accepted;old,pending,stamp=pending_after_successful_fallback(node)
    barrier=node.rejected_obstacle_stamp;assert barrier is not None
    node.objects.header.stamp=Time(nanoseconds=int((barrier-.05)*1e9)).to_msg();node.tick()
    assert node.candidate is old and node.rejected_obstacle_stamp==barrier
    assert node.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in node.output.msg.status
    fresh_inputs(node);obstruction(node);node.tick()
    assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status


@pytest.mark.parametrize('fault',['state','sensor'])
def test_expired_entry_discard_does_not_make_inputs_fresh(accepted,fault):
    node=accepted;pending_after_successful_fallback(node)
    if fault=='state':node.state.header.stamp.sec-=2
    else:node.objects.header.stamp.sec-=2
    node.tick();assert node.output.msg.blocked and not node.output.msg.valid


@pytest.mark.parametrize('fault',['future','zero_stamp','zero_speed','nan_speed'])
def test_invalid_pending_proposal_cannot_use_expiry_discard(accepted,fault):
    node=accepted;old,pending,stamp=pending_after_successful_fallback(node)
    if fault=='future':pending.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds+100_000_000).to_msg()
    if fault=='zero_stamp':pending.header.stamp=Time(nanoseconds=0).to_msg()
    if fault=='zero_speed':pending.target_speed_mps=0.
    if fault=='nan_speed':pending.target_speed_mps=float('nan')
    node.tick()
    assert node.candidate is pending and node.output.msg.blocked
    assert 'discarded_pending_candidate_age_s' not in json.loads(node.status_pub.msg.data)


def test_expired_new_proposal_with_no_successful_fallback_remains_unvalidated(accepted):
    node=accepted;pending=proposal(node);node.on_candidate(pending)
    old_generation(node,1.2);fresh_inputs(node);node.tick()
    assert node.candidate is pending and node.validated_candidate is None
    assert node.output.msg.blocked and 'PLANNING_CANDIDATE_STALE' in node.output.msg.status
