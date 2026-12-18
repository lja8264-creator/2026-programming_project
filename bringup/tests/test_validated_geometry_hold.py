"""Retain only executor-validated finite geometry; never retain sensor freshness."""
import copy,json,time
import pytest
from rclpy.time import Time
from geometry_msgs.msg import Point,Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from test_local_path_executor import executor


@pytest.fixture
def holding(executor):
    executor.retain_validated_geometry=True
    return executor


def fresh_inputs(node):
    state=copy.deepcopy(node.state);state.header.stamp=node.get_clock().now().to_msg();node.on_state(state)
    objects=copy.deepcopy(node.objects);objects.header.stamp=node.get_clock().now().to_msg()
    for obj in objects.objects:obj.last_observed_stamp=objects.header.stamp
    node.on_objects(objects)


def old_generation(node,seconds=2.2):
    node.candidate.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds-int(seconds*1e9)).to_msg()
    node.candidate_rx=time.monotonic()-seconds


def validate_then_age(node):
    node.tick();assert node.output.msg.valid and not node.output.msg.blocked
    assert node.validated_candidate is node.candidate
    old_generation(node);fresh_inputs(node)


def obstruction(node,moving=False):
    obj=TrackedObstacle();obj.id=7;obj.pose.position=Point(x=10.,y=7. if moving else 0.,z=1.)
    obj.pose.orientation.w=1.;obj.size=Vector3(x=2.,y=1.,z=2.)
    obj.motion_verified=moving;obj.velocity.y=-2. if moving else 0.
    obj.last_observed_stamp=node.objects.header.stamp
    x,y=obj.pose.position.x,obj.pose.position.y
    obj.occupied_footprint=[Point(x=x+dx,y=y+dy) for dx,dy in [(-1.,-.5),(1.,-.5),(1.,.5),(-1.,.5)]]
    node.objects.objects=[obj]


def test_hold_is_opt_in_and_default_generation_watchdog_is_unchanged(executor):
    node=executor
    assert node.get_parameter('retain_validated_geometry').value is False
    assert node.retain_validated_geometry is False and node.candidate_timeout==.8
    validate_then_age(node);node.tick()
    assert node.output.msg.blocked and 'PLANNING_CANDIDATE_STALE' in node.output.msg.status


def test_validated_world_curve_survives_two_second_search_gap_with_fresh_checks(holding):
    node=holding;validate_then_age(node);source=node.candidate;original_stamp=copy.deepcopy(source.header.stamp)
    node.tick();assert node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is source and source.header.stamp==original_stamp
    assert node.output.msg.obstacle_stamp==node.objects.header.stamp
    status=json.loads(node.status_pub.msg.data)
    assert status['reason']=='FRESH_PATH_VALIDATED' and status['retained_while_replanning']
    assert status['held_generation_age_s']>=2.2 and status['sensor_age_s']<=.5
    assert node.count_publishers('/vehicle/control_cmd')==0


@pytest.mark.parametrize('stamp',['expired','future','zero'])
def test_first_unvalidated_proposal_never_uses_hold_exemption(holding,stamp):
    node=holding
    if stamp=='expired':old_generation(node)
    if stamp=='future':node.candidate.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds+100_000_000).to_msg()
    if stamp=='zero':node.candidate.header.stamp=Time(nanoseconds=0).to_msg()
    fresh_inputs(node);node.tick()
    assert node.validated_candidate is None and node.output.msg.blocked
    assert 'PLANNING_CANDIDATE_STALE' in node.output.msg.status


def test_expired_new_proposal_cannot_replace_validated_finite_curve(holding):
    node=holding;validate_then_age(node);source=node.candidate;geometry=node.geometry
    proposal=copy.deepcopy(source)
    for point in proposal.poses:point.pose.position.y=2.5
    node.on_candidate(proposal);node.tick()
    assert node.candidate is source and node.geometry is geometry
    assert node.output.msg.valid and not node.output.msg.blocked


def test_fresh_replacement_must_earn_its_own_validation_before_holding(holding):
    node=holding;validate_then_age(node);proposal=copy.deepcopy(node.candidate)
    proposal.header.stamp=node.get_clock().now().to_msg();node.on_candidate(proposal)
    assert node.validated_candidate is None and node.candidate is proposal
    old_generation(node);fresh_inputs(node);node.tick()
    assert node.output.msg.blocked and 'PLANNING_CANDIDATE_STALE' in node.output.msg.status


def test_future_proposal_cannot_inherit_a_previously_validated_identity(holding):
    node=holding;validate_then_age(node);proposal=copy.deepcopy(node.candidate)
    proposal.header.stamp=Time(nanoseconds=node.get_clock().now().nanoseconds+100_000_000).to_msg()
    node.on_candidate(proposal);node.tick()
    assert node.validated_candidate is None and node.output.msg.blocked
    assert 'PLANNING_CANDIDATE_STALE' in node.output.msg.status


@pytest.mark.parametrize('fault',['state','sensor_header','sensor_receive','entry','mapped_road','body','motion'])
def test_old_generation_still_requires_current_full_safety_validation(holding,fault):
    node=holding;validate_then_age(node)
    if fault=='state':node.state.header.stamp.sec-=2
    if fault=='sensor_header':node.objects.header.stamp.sec-=2
    if fault=='sensor_receive':node.objects_rx=time.monotonic()-1.
    if fault=='entry':node.state.pose.position.y=.7
    if fault=='mapped_road':node.validator.road=None
    if fault in ('body','motion'):obstruction(node,moving=fault=='motion')
    node.tick();assert node.output.msg.blocked and not node.output.msg.valid
    if fault in ('body','motion'):assert 'FULL_BODY_COLLISION' in node.output.msg.status


def test_rejected_newer_scan_barrier_still_applies_to_held_geometry(holding):
    node=holding;validate_then_age(node)
    failure=copy.deepcopy(node.candidate);failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: ALL_CANDIDATES_OBSTRUCTED'
    failure.obstacle_stamp=node.get_clock().now().to_msg();node.on_candidate(failure);node.tick()
    assert node.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in node.output.msg.status
    fresh_inputs(node);node.tick();assert node.output.msg.valid and not node.output.msg.blocked


@pytest.mark.parametrize('reason',['BLOCKED: STOP','FINISHED','BLOCKED: UNKNOWN_FATAL_ERROR'])
def test_explicit_stop_and_unknown_errors_clear_validated_identity(holding,reason):
    node=holding;validate_then_age(node);failure=copy.deepcopy(node.candidate)
    failure.valid=False;failure.blocked=True;failure.status=reason
    node.on_candidate(failure);node.tick()
    assert node.candidate is None and node.geometry is None and node.validated_candidate is None
    assert node.output.msg.blocked
    if reason=='FINISHED':assert node.output.msg.status=='FINISHED' and node.output.msg.terminal


@pytest.mark.parametrize('change',['route','vehicle_map'])
def test_mission_and_vehicle_map_changes_clear_validated_identity(holding,change):
    node=holding;validate_then_age(node)
    if change=='route':
        route=copy.deepcopy(node.route);route.header.stamp.nanosec+=1;node.on_route(route)
    else:
        state=copy.deepcopy(node.state);state.map_id+=1;node.on_state(state)
    node.tick()
    assert node.candidate is None and node.geometry is None and node.validated_candidate is None
    assert node.output.msg.blocked


def test_finite_held_window_brakes_and_stops_before_unplanned_extension(holding):
    node=holding;proposal=copy.deepcopy(node.candidate);proposal.poses=proposal.poses[:25]
    node.on_candidate(proposal);validate_then_age(node)
    node.state.pose.position.x=.5;node.state.twist.linear.x=1.;fresh_inputs(node);node.tick()
    assert node.output.msg.valid and 0.<node.output.msg.target_speed_mps<proposal.target_speed_mps
    node.state.pose.position.x=2.75;node.state.twist.linear.x=0.;fresh_inputs(node);node.tick()
    assert node.output.msg.blocked and 'EXECUTION_PATH_WINDOW_EXHAUSTED' in node.output.msg.status
