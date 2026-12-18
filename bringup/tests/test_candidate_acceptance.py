"""A new entry-mismatched proposal cannot interrupt a currently safe world path."""
import copy,json,math
import pytest
from rclpy.time import Time
from test_local_path_executor import executor
from test_validated_geometry_hold import fresh_inputs,old_generation,obstruction


@pytest.fixture
def accepted(executor):
    executor.retain_validated_geometry=True;executor.tick()
    assert executor.output.msg.valid and executor.last_validated[0] is executor.candidate
    return executor


def proposal(node,dx=1.,dy=0.):
    message=copy.deepcopy(node.candidate);message.header.stamp=node.get_clock().now().to_msg()
    for point in message.poses:
        point.pose.position.x+=dx;point.pose.position.y+=dy
    return message


def test_new_bad_entry_keeps_old_independently_checked_curve_and_pending_proposal(accepted):
    node=accepted;old=node.candidate;old_generation(node);old_stamp=copy.deepcopy(old.header.stamp)
    pending=proposal(node);node.on_candidate(pending);fresh_inputs(node);node.tick()
    assert node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is pending and node.last_validated[0] is old and node.validated_candidate is old
    assert node.output.msg.poses[0].pose.position.x==0. and old.header.stamp==old_stamp
    status=json.loads(node.status_pub.msg.data)
    assert status['retained_pending_candidate'] and status['pending_candidate_reason']=='ENTRY_MISMATCH'
    assert status['held_generation_age_s']>=2.2 and status['source_generation_stamp_s']==old_stamp.sec+old_stamp.nanosec/1e9


def test_pending_curve_is_accepted_once_vehicle_reaches_its_entry(accepted):
    node=accepted;old=node.candidate;pending=proposal(node);node.on_candidate(pending);node.tick()
    assert node.last_validated[0] is old and node.candidate is pending
    node.state.pose.position.x=1.;fresh_inputs(node);node.tick()
    assert node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is pending and node.validated_candidate is pending and node.last_validated[0] is pending
    assert not json.loads(node.status_pub.msg.data)['retained_pending_candidate']


def test_expired_arrival_cannot_replace_fresh_pending_or_accepted_backup(accepted):
    node=accepted;old=node.candidate;pending=proposal(node);node.on_candidate(pending);node.tick()
    expired=copy.deepcopy(pending)
    expired.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds-2_000_000_000).to_msg()
    node.on_candidate(expired);node.tick()
    assert node.candidate is pending and node.last_validated[0] is old
    assert node.output.msg.valid and not node.output.msg.blocked


def test_new_entry_mismatch_never_hides_real_collision_on_the_previous_curve(accepted):
    node=accepted;node.on_candidate(proposal(node));fresh_inputs(node);obstruction(node);node.tick()
    assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status


def test_new_proposal_scan_must_arrive_before_backup_can_be_reconsidered(accepted):
    node=accepted;old=node.candidate
    node.objects.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds-100_000_000).to_msg()
    pending=proposal(node);pending.obstacle_stamp=node.get_clock().now().to_msg()
    node.on_candidate(pending);node.tick()
    assert node.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in node.output.msg.status
    newest=copy.deepcopy(node.objects);newest.header.stamp=pending.obstacle_stamp;node.on_objects(newest)
    obstruction(node);node.tick()
    assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status
    assert node.last_validated[0] is old


@pytest.mark.parametrize('fault',['state','objects','no_backup','future_backup','zero_backup','barrier'])
def test_backup_requires_current_inputs_valid_timestamps_and_matching_evidence(accepted,fault):
    node=accepted;old=node.candidate;node.on_candidate(proposal(node));fresh_inputs(node)
    if fault=='state':node.state.header.stamp.sec-=2
    if fault=='objects':node.objects.header.stamp.sec-=2
    if fault=='no_backup':node.last_validated=None
    if fault=='future_backup':old.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds+100_000_000).to_msg()
    if fault=='zero_backup':old.header.stamp=Time(nanoseconds=0).to_msg()
    if fault=='barrier':node.rejected_obstacle_stamp=node.get_clock().now().nanoseconds/1e9+.01
    node.tick();assert node.output.msg.blocked and not node.output.msg.valid


@pytest.mark.parametrize('change',['route','map','STOP','FINISHED','UNKNOWN','frame'])
def test_explicit_stop_mission_changes_and_broken_frames_clear_backup(accepted,change):
    node=accepted;node.on_candidate(proposal(node))
    if change=='route':
        route=copy.deepcopy(node.route);route.header.stamp.nanosec+=1;node.on_route(route)
    elif change=='map':
        state=copy.deepcopy(node.state);state.map_id+=1;node.on_state(state)
    elif change=='frame':
        malformed=copy.deepcopy(node.candidate);malformed.poses[0].header.frame_id='wrong_frame';node.on_candidate(malformed)
    else:
        stop=copy.deepcopy(node.candidate);stop.valid=False;stop.blocked=True
        stop.status='FINISHED' if change=='FINISHED' else 'BLOCKED: '+change;node.on_candidate(stop)
    node.tick()
    assert node.last_validated is None and node.validated_candidate is None and node.output.msg.blocked


@pytest.mark.parametrize('fault',['zero_speed','nan_speed','future_proposal','stale_proposal','curvature'])
def test_only_entry_mismatch_can_select_backup(accepted,fault):
    node=accepted;pending=proposal(node,dx=0. if fault=='curvature' else 1.)
    if fault=='zero_speed':pending.target_speed_mps=0.
    if fault=='nan_speed':pending.target_speed_mps=float('nan')
    if fault=='future_proposal':pending.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds+100_000_000).to_msg()
    if fault=='stale_proposal':
        node.on_candidate(pending);old_generation(node)
    elif fault=='curvature':
        # Connected samples with excessive heading curvature cannot fall back.
        for i,point in enumerate(pending.poses):
            angle=.2 if i%2 else 0.
            point.pose.orientation.z=math.sin(angle/2);point.pose.orientation.w=math.cos(angle/2)
        node.on_candidate(pending)
    else:node.on_candidate(pending)
    node.tick();assert node.output.msg.blocked and not node.output.msg.valid


def test_fallback_is_opt_in(executor):
    node=executor;node.tick();node.on_candidate(proposal(node));node.tick()
    assert node.output.msg.blocked and 'ENTRY_MISMATCH' in node.output.msg.status


def test_previous_curve_must_brake_at_its_own_finite_window(accepted):
    node=accepted;short=proposal(node,dx=0.);short.poses=short.poses[:25]
    node.on_candidate(short);node.tick();assert node.output.msg.valid
    pending=proposal(node,dx=0.,dy=1.);node.on_candidate(pending)
    node.state.pose.position.x=2.75;fresh_inputs(node);node.tick()
    assert node.output.msg.blocked and 'EXECUTION_PATH_WINDOW_EXHAUSTED' in node.output.msg.status
