"""Fresh inactive intent never grants permission without bridge approval."""
import copy,json,time
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan
from morai_navigation.path_tracker import PathTracker


class Future:
    def __init__(self):self.response=None;self.cancelled=False
    def done(self):return self.response is not None
    def result(self):return self.response
    def cancel(self):self.cancelled=True


class Client:
    def __init__(self):self.calls=[]
    def service_is_ready(self):return True
    def call_async(self,request):
        future=Future();self.calls.append(future);return future


class Capture:
    def publish(self,msg):self.msg=msg


@pytest.fixture
def tracker(request):
    rclpy.init(args=['--ros-args','-p','auto_safety_recovery:=true','-p','safety_enabled:=true',
                    '-p','lattice_enabled:=true','-p','auto_start:=false','-p','drive_enabled:=false'])
    n=PathTracker();n.publisher=Capture();n.recovery_client=Client()
    def cleanup():
        n.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    request.addfinalizer(cleanup)
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
    state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
    route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=1
    for x in np.arange(0.,50.25,.25):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    plan=LocalPlan();plan.header=copy.deepcopy(state.header);plan.route_header=copy.deepcopy(route.header)
    plan.map_id=1;plan.valid=True;plan.blocked=False;plan.target_speed_mps=1.;plan.status='FOLLOW_GLOBAL'
    plan.obstacle_stamp=copy.deepcopy(state.header.stamp);plan.poses=copy.deepcopy(route.poses[:141]);n.on_local(plan)
    n.on_safety(String(data=json.dumps(dict(input_valid=True,emergency=False,emergency_latched=False,safe_speed_limit_mps=30/3.6))))
    # Captured publisher and isolated ROS domain: no vehicle commands leave.
    n.drive_enabled=True;n.activate();n.auto_start=True;n.active=False
    stamp=state.header.stamp.sec*10**9+state.header.stamp.nanosec
    event=dict(trigger='INSUFFICIENT_BRAKING_DISTANCE',reason='EMERGENCY_BRAKE',map_id=1,
               state_stamp_ns=stamp-100_000_000,obstacle_stamp_ns=stamp-100_000_000,captured_at=stamp/1e9-.05)
    n.on_safety(String(data=json.dumps(dict(input_valid=True,emergency=False,emergency_latched=True,
        safe_speed_limit_mps=30/3.6,latch_trigger=event))))
    yield n


def observe(n,now):
    n.safety_rx=now;n.local.obstacle_stamp.nanosec+=1;n.prepare_safety_recovery(now)


def request_reset(n):
    t=time.monotonic()
    for elapsed in (0.,.2,.4,.6,.8,1.01):observe(n,t+elapsed)
    assert len(n.recovery_client.calls)==1
    return n.recovery_client.calls[0]


def approve(n,future):
    future.response=Trigger.Response(success=True)
    n.safety_status['last_recovery']=dict(event_stamp_s=n.recovery_requested_event,
                                         target_speed_mps=n.recovery_requested_speed)
    n.safety_status['emergency_latched']=False;n.safety_rx=time.monotonic()


def test_stable_fresh_recovery_needs_three_scans_and_bridge_success(tracker):
    n=tracker;t=time.monotonic();actuator=n.last_emitted_steer
    for elapsed in (0.,.2,.4,.6,.8,.9):observe(n,t+elapsed)
    assert not n.recovery_client.calls and not n.active
    observe(n,t+1.01);future=n.recovery_client.calls[0]
    assert n.recovery_probe[0]==1. and n.last_emitted_steer==actuator and not n.active
    observe(n,t+1.06);assert n.recovery_probe is not None and len(n.recovery_client.calls)==1
    approve(n,future);n.prepare_safety_recovery(time.monotonic())
    assert n.active and n.recovery_state=='RESUMED' and n.recovery_successes==1


def test_probe_is_inactive_stop_and_preserves_actuator_memory(tracker):
    n=tracker;before=n.last_emitted_steer;n.tick()
    assert not n.publisher.msg.active and n.publisher.msg.stop and n.publisher.msg.target_speed_mps==1.
    assert n.last_emitted_steer==before and not n.recovery_client.calls


@pytest.mark.parametrize('fault',['disabled','preview','moving','stale_feedback','invalid_feedback',
                                 'near_contact','bad_plan','different_map','old_scan','fault'])
def test_invalid_or_unrequested_restart_never_requests_reset(tracker,fault):
    n=tracker;t=time.monotonic()
    if fault=='disabled':n.auto_safety_recovery=False
    if fault=='preview':n.auto_start=False;n.started=False
    if fault=='moving':n.state.twist.linear.x=.2
    if fault=='stale_feedback':n.safety_rx=t-1.
    if fault=='invalid_feedback':n.safety_status['input_valid']=False
    if fault=='near_contact':n.safety_status['latch_trigger']['trigger']='CLEARANCE_ENVELOPE'
    if fault=='bad_plan':n.local.blocked=True
    if fault=='different_map':n.state.map_id=2
    if fault=='old_scan':n.safety_status['latch_trigger']['obstacle_stamp_ns']=n.local.obstacle_stamp.sec*10**9+n.local.obstacle_stamp.nanosec
    if fault=='fault':n.local_follower.fault=True
    n.prepare_safety_recovery(t)
    assert n.recovery_probe is None and not n.recovery_client.calls and not n.active


def test_manual_stop_cancels_late_reply_and_never_restarts(tracker):
    n=tracker;future=request_reset(n)
    assert n.stop(Trigger.Request(),Trigger.Response()).success and future.cancelled
    future.response=Trigger.Response(success=True);n.safety_status['emergency_latched']=False;n.safety_rx=time.monotonic();n.tick()
    assert not n.active and not n.started and not n.recovery_armed and not n.publisher.msg.active


def test_new_route_cancels_old_recovery_and_old_reply(tracker):
    n=tracker;future=request_reset(n);n.auto_start=False
    route=copy.deepcopy(n.route);route.header.stamp.nanosec+=1;n.on_route(route)
    future.response=Trigger.Response(success=True);n.prepare_safety_recovery(time.monotonic())
    assert future.cancelled and not n.recovery_armed and not n.active


def test_denied_bridge_request_keeps_latch(tracker):
    n=tracker;future=request_reset(n);future.response=Trigger.Response(success=False);observe(n,time.monotonic())
    assert n.safety_status['emergency_latched'] and not n.active and n.recovery_successes==0


def test_repeated_emergency_does_not_create_unbounded_restart_loop(tracker):
    n=tracker;future=request_reset(n);approve(n,future);n.prepare_safety_recovery(time.monotonic())
    n.active=False;n.safety_status['emergency_latched']=True;n.safety_status['latch_trigger']['state_stamp_ns']+=1
    for i in range(4):observe(n,time.monotonic()+i)
    assert len(n.recovery_client.calls)==1 and n.recovery_state=='RECOVERY_LIMIT_REACHED' and not n.active


def test_executor_gap_restarts_continuous_confirmation(tracker):
    n=tracker;t=time.monotonic()
    for elapsed in (0.,.2,.4):observe(n,t+elapsed)
    observe(n,t+1.5)
    assert not n.recovery_client.calls and n.recovery_hold.since==t+1.5


def test_unanswered_rpc_disarms_mission_and_late_success_cannot_restart(tracker):
    n=tracker;future=request_reset(n)
    observe(n,n.recovery_requested_at+n.recovery_timeout+.01)
    assert future.cancelled and not n.recovery_armed and n.recovery_state=='RPC_TIMEOUT_DISARMED'
    approve(n,future);n.prepare_safety_recovery(time.monotonic())
    assert not n.active


def test_bridge_success_requires_matching_published_recovery_evidence(tracker):
    n=tracker;future=request_reset(n);future.response=Trigger.Response(success=True)
    n.safety_status['emergency_latched']=False;observe(n,time.monotonic())
    assert not n.active and n.recovery_state=='WAIT_BRIDGE_RESTART_EVIDENCE'


def test_new_cruise_plan_cannot_exceed_approved_restart_target(tracker):
    n=tracker;future=request_reset(n);approve(n,future)
    n.local.target_speed_mps=30/3.6;n.prepare_safety_recovery(time.monotonic())
    n.command_speed=30.;n.tick()
    assert n.active and n.publisher.msg.active
    assert n.publisher.msg.target_speed_mps<=1. and n.recovery_speed_ceiling==3.6



def test_missing_postapproval_evidence_times_out_without_restart(tracker):
    n=tracker;future=request_reset(n);future.response=Trigger.Response(success=True)
    n.safety_status['emergency_latched']=False;observe(n,time.monotonic())
    observe(n,n.recovery_requested_at+n.recovery_timeout+.01)
    assert not n.active and not n.recovery_armed and n.recovery_state=='RESTART_TIMEOUT_DISARMED'


def test_initial_ceiling_hands_back_to_fresh_normal_safety_supervision(tracker):
    n=tracker;future=request_reset(n);approve(n,future);n.prepare_safety_recovery(time.monotonic())
    n.recovery_resumed_at=time.monotonic()-1.1
    state=copy.deepcopy(n.state);state.twist.linear.x=.3;state.header.stamp=n.get_clock().now().to_msg();n.on_state(state)
    n.safety_rx=time.monotonic();n.local.target_speed_mps=30/3.6
    n.safety_status['safe_speed_limit_mps']=1.5;n.command_speed=30.;n.tick()
    assert n.active and n.recovery_speed_ceiling is None
    assert n.publisher.msg.target_speed_mps<=1.5


@pytest.mark.parametrize('value',[[],True,42,'broken'])
def test_malformed_original_event_cannot_prepare_restart(tracker,value):
    n=tracker;n.safety_status['latch_trigger']=value
    n.prepare_safety_recovery(time.monotonic())
    assert not n.active and n.recovery_probe is None and not n.recovery_client.calls



@pytest.mark.parametrize('automatic', [True, False])
def test_explicit_start_can_queue_recovery_of_an_existing_latch(tracker, automatic):
    tracker.auto_start=automatic
    n=tracker;n.cancel_recovery();n.started=False
    result=n.start(Trigger.Request(),Trigger.Response())
    assert result.success and n.started and n.recovery_armed and not n.active
    request_reset(n)


@pytest.mark.parametrize('fault',['disabled','contact','moving','stale','blocked'])
def test_start_cannot_queue_ineligible_latch(tracker,fault):
    n=tracker;n.cancel_recovery();n.started=False
    if fault=='disabled':n.auto_safety_recovery=False
    if fault=='contact':n.safety_status['latch_trigger']['trigger']='CLEARANCE_ENVELOPE'
    if fault=='moving':n.state.twist.linear.x=.5
    if fault=='stale':n.safety_rx=time.monotonic()-1.
    if fault=='blocked':n.local.blocked=True
    result=n.start(Trigger.Request(),Trigger.Response())
    assert not result.success and not n.active and not n.recovery_armed


def test_new_goal_can_queue_recovery_only_after_matching_local_plan(tracker):
    n=tracker;n.stop(Trigger.Request(),Trigger.Response())
    route=copy.deepcopy(n.route);route.header.stamp=n.get_clock().now().to_msg()
    local=copy.deepcopy(n.local);n.on_route(route)
    assert n.auto_pending_until and not n.recovery_armed
    local.route_header=copy.deepcopy(route.header);local.header.stamp=n.get_clock().now().to_msg();n.on_local(local)
    n.tick()
    assert n.started and n.recovery_armed and not n.active and not n.recovery_client.calls



def test_fresh_goal_does_not_lose_latch_recovery_intent_while_planner_is_blocked(tracker):
    n=tracker;n.stop(Trigger.Request(),Trigger.Response())
    route=copy.deepcopy(n.route);route.header.stamp=n.get_clock().now().to_msg()
    local=copy.deepcopy(n.local);n.on_route(route)
    local.route_header=copy.deepcopy(route.header);local.header.stamp=n.get_clock().now().to_msg()
    local.blocked=True;local.status='BLOCKED';n.on_local(local);n.tick()
    assert n.auto_pending_until and not n.active and not n.recovery_armed
    local=copy.deepcopy(local);local.blocked=False;local.header.stamp=n.get_clock().now().to_msg()
    n.on_local(local);n.tick()
    assert n.recovery_armed and n.started and not n.active


def test_recovery_probes_a_bounded_restart_not_the_entire_new_cruise_target(tracker):
    n=tracker;n.local.target_speed_mps=30/3.6
    request_reset(n)
    assert n.recovery_probe_speed==1. and n.recovery_probe[0]==pytest.approx(1.)
    assert not n.active


def test_follow_profile_allows_second_validated_recovery_and_remains_bounded(tracker):
    from pathlib import Path
    import yaml
    from morai_navigation.data_hold import DataHold
    profile=yaml.safe_load((Path(__file__).resolve().parents[1]/'src/morai_bringup/config/lattice_follow.yaml').read_text())['path_tracker']['ros__parameters']
    n=tracker;n.recovery_limit=profile['safety_recovery_max_per_route']
    n.recovery_hold=DataHold(profile['safety_recovery_clear_s'],3)
    assert n.recovery_limit==3 and n.recovery_hold.clear_s==.6
    n.recovery_successes=1;t=time.monotonic()
    for elapsed in (0.,.2,.4,.61):observe(n,t+elapsed)
    assert len(n.recovery_client.calls)==1 and not n.active
    future=n.recovery_client.calls[0];approve(n,future);n.prepare_safety_recovery(time.monotonic())
    assert n.active and n.recovery_successes==2
    n.active=False;n.recovery_successes=3;n.safety_status['emergency_latched']=True
    observe(n,time.monotonic())
    assert n.recovery_state=='RECOVERY_LIMIT_REACHED' and len(n.recovery_client.calls)==1


def test_opted_in_noncontact_clearance_event_requests_independent_recovery(tracker):
    n=tracker;n.recover_clearance_near_miss=True
    n.safety_status['latch_trigger'].update(trigger='CLEARANCE_ENVELOPE',braking_result=dict(emergency=True,clearance_m=1.2))
    future=request_reset(n);assert not n.active
    approve(n,future);n.prepare_safety_recovery(time.monotonic())
    assert n.active and n.recovery_successes==1


def test_contact_at_current_body_remains_manual_even_with_near_miss_policy(tracker):
    n=tracker;n.recover_clearance_near_miss=True
    n.safety_status['latch_trigger'].update(trigger='CLEARANCE_ENVELOPE',braking_result=dict(emergency=True,clearance_m=0.))
    t=time.monotonic()
    for elapsed in (0.,.2,.4,.6,.8,1.01):observe(n,t+elapsed)
    assert not n.recovery_client.calls and not n.active


def test_explicit_new_start_can_arm_recovery_for_a_cleared_near_miss(tracker):
    n=tracker;n.recover_clearance_near_miss=True;n.cancel_recovery();n.started=False
    n.safety_status['latch_trigger'].update(trigger='CLEARANCE_ENVELOPE',braking_result=dict(emergency=True,clearance_m=1.2))
    result=n.start(Trigger.Request(),Trigger.Response())
    assert result.success and n.recovery_armed and not n.active
    future=request_reset(n);approve(n,future);n.prepare_safety_recovery(time.monotonic())
    assert n.active and n.recovery_successes==1

def test_waypoint_preview_and_manual_start_with_recovery(tracker):
    n = tracker
    n.auto_start = False
    n.stop(Trigger.Request(), Trigger.Response())
    route = copy.deepcopy(n.route)
    local = copy.deepcopy(n.local)
    for _ in range(2):
        route.header.stamp = n.get_clock().now().to_msg()
        n.on_route(copy.deepcopy(route))
        n.prepare_safety_recovery(time.monotonic())
        assert not n.active and not n.started and not n.recovery_armed
    local.route_header = copy.deepcopy(route.header)
    local.header.stamp = n.get_clock().now().to_msg()
    n.on_local(local)
    n.safety_status['emergency_latched'] = False
    assert n.start(Trigger.Request(), Trigger.Response()).success
    assert n.active and not n.auto_start
    n.active = False
    n.safety_status['emergency_latched'] = True
    future = request_reset(n)
    approve(n, future)
    n.prepare_safety_recovery(time.monotonic())
    assert n.active and n.recovery_state == 'RESUMED'
    n.stop(Trigger.Request(), Trigger.Response())
    assert not n.recovery_armed and not n.started
