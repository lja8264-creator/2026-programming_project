"""A rejected proposal's entry failure does not revoke another checked curve."""
import copy,json,time
from pathlib import Path
import pytest
from rclpy.time import Time
from rosidl_runtime_py.set_message import set_message_fields
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan,TrackedObstacles
from morai_navigation.local_path_executor import candidate_search_failure,transient_search_failure
from test_local_path_executor import executor
from test_validated_geometry_hold import obstruction

ROOT=Path(__file__).resolve().parents[1]
ENTRY_FAILURES=['POST_PREVIEW_RECHECK: ENTRY_MISMATCH','LATEST_INPUT_RECHECK: ENTRY_MISMATCH']


@pytest.mark.parametrize('reason',ENTRY_FAILURES)
def test_exact_proposal_entry_failures_keep_validated_curve_with_evidence_barrier(executor,reason):
    node=executor;node.retain_validated_geometry=True;node.tick();old=node.candidate
    assert node.output.msg.valid and node.validated_candidate is old
    node.objects.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds-100_000_000).to_msg()
    rejected=copy.deepcopy(old);rejected.valid=False;rejected.blocked=True;rejected.poses=[]
    rejected.status='BLOCKED: '+reason;rejected.obstacle_stamp=node.get_clock().now().to_msg()
    node.on_candidate(rejected);node.tick()
    assert node.candidate is old and node.output.msg.blocked
    assert 'WAIT_REJECTED_SEARCH_OCCUPANCY' in node.output.msg.status
    newer=copy.deepcopy(node.objects);newer.header.stamp=rejected.obstacle_stamp;node.on_objects(newer);node.tick()
    assert node.output.msg.valid and not node.output.msg.blocked and node.validated_candidate is old
    assert node.rejected_obstacle_stamp==pytest.approx(rejected.obstacle_stamp.sec+rejected.obstacle_stamp.nanosec/1e9)
    assert not transient_search_failure(rejected.status) and candidate_search_failure(rejected.status)


def test_new_evidence_wall_blocks_the_old_curve_instead_of_blind_transient_hold(executor):
    node=executor;node.retain_validated_geometry=True;node.tick();old=node.candidate
    rejected=copy.deepcopy(old);rejected.valid=False;rejected.blocked=True;rejected.status='BLOCKED: '+ENTRY_FAILURES[0]
    rejected.obstacle_stamp=node.get_clock().now().to_msg();node.on_candidate(rejected)
    newer=copy.deepcopy(node.objects);newer.header.stamp=rejected.obstacle_stamp;node.on_objects(newer);obstruction(node);node.tick()
    assert node.candidate is old and node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status


def test_missing_rejection_stamp_cannot_preserve_geometry(executor):
    node=executor;node.tick();rejected=copy.deepcopy(node.candidate);rejected.valid=False;rejected.blocked=True
    rejected.status='BLOCKED: '+ENTRY_FAILURES[0];rejected.obstacle_stamp=Time(nanoseconds=0).to_msg()
    node.on_candidate(rejected);node.tick()
    assert node.candidate is None and node.output.msg.blocked


@pytest.mark.parametrize('reason',['STOP','FINISHED','UNKNOWN','POST_PREVIEW_RECHECK: FULL_BODY_COLLISION',
    'LATEST_INPUT_RECHECK: FULL_BODY_COLLISION','POST_PREVIEW_RECHECK: STEERING_LIMIT','POST_PREVIEW_RECHECK: INVALID_EXECUTION_SPEED'])
def test_other_rejections_and_explicit_authority_still_clear_old_candidate(executor,reason):
    node=executor;node.tick();rejected=copy.deepcopy(node.candidate);rejected.valid=False;rejected.blocked=True
    rejected.status='FINISHED' if reason=='FINISHED' else 'BLOCKED: '+reason
    assert not candidate_search_failure(rejected.status)
    node.on_candidate(rejected);node.tick()
    assert node.candidate is None and node.output.msg.blocked


def typed(cls,value):
    message=cls();set_message_fields(message,value);return message


class Clock:
    def __init__(self,seconds):self.ns=int(seconds*1e9)
    def now(self):return Time(nanoseconds=self.ns)


def recorded_node(node,monkeypatch,index):
    path=ROOT/f'verification/stage2_continuous_morai_stop_{index}.json'
    if not path.exists():pytest.skip('Recorded post-preview rejection snapshot unavailable')
    data=json.loads(path.read_text());messages=data['messages'];clock=Clock(data['wall'])
    monkeypatch.setattr(node,'get_clock',lambda:clock)
    node.rows=json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text())
    node.retain_validated_geometry=True;node.cfg.fixed_cruise_speed=True
    node.on_route(typed(RoutePlan,messages['route']));node.on_state(typed(CmdAndPoseVel,messages['state']))
    node.on_objects(typed(TrackedObstacles,messages['objects']))
    old=typed(LocalPlan,messages['last_valid_candidate']);origin=copy.deepcopy(old.header.stamp);node.on_candidate(old)
    # Reconstruct the identity that was actually executed in last_valid_plan;
    # no header is changed, and tick independently rechecks the frozen scene.
    node.validated_candidate=old;node.last_validated=(old,node.geometry,node.candidate_rx)
    return messages,old,origin


def test_actual_first_rejected_entry_proposal_keeps_safe_23m_global_remainder(executor,monkeypatch):
    node=executor;messages,old,origin=recorded_node(node,monkeypatch,0)
    node.tick();assert node.output.msg.valid and not node.output.msg.blocked
    node.on_candidate(typed(LocalPlan,messages['candidate']));node.tick()
    assert node.candidate is old and node.validated_candidate is old and old.header.stamp==origin
    assert node.output.msg.valid and not node.output.msg.blocked and node.output.msg.target_speed_mps>0.
    assert node.output.msg.target_speed_mps<=7.20755
    assert len(node.output.msg.poses)==95
    assert json.loads(node.status_pub.msg.data)['retained_while_replanning']


def test_actual_second_scene_old_local_curve_is_really_colliding_and_stays_stopped(executor,monkeypatch):
    node=executor;messages,old,origin=recorded_node(node,monkeypatch,1)
    node.tick();assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status
    node.on_candidate(typed(LocalPlan,messages['candidate']));node.tick()
    assert node.candidate is None and node.output.msg.blocked and old.header.stamp==origin
