"""Fresh nominal braking may lower a target but never authorize a path/latch."""
import copy,json,time
import pytest
from std_msgs.msg import String
import morai_navigation.local_path_executor as module
from test_local_path_executor import executor


def feedback(n,speed=3.8):
    state=copy.deepcopy(n.state);state.twist.linear.x=speed
    state.header.stamp=n.get_clock().now().to_msg();n.on_state(state)
    now=n.get_clock().now().nanoseconds/1e9
    n.on_guard_feedback(String(data=json.dumps(dict(input_valid=True,map_id=state.map_id,
        stamp_s=now,state_stamp_s=state.header.stamp.sec+state.header.stamp.nanosec/1e9,measured_curvature=-.1))))
    n.nominal_guard_enabled=True;n.prefix_braking=(.85,1.)


def test_nominal_exceeded_bound_only_lowers_positive_speed_and_never_latches(executor,monkeypatch):
    n=executor;feedback(n);calls=[]
    def nominal(*args,**kwargs):
        calls.append(kwargs);return dict(target_speed_mps=2.,speed_ceiling_only=True,nominal_bound_exceeded=True)
    monkeypatch.setattr(module,'nominal_speed_ceiling',nominal);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps==2.
    assert n.hard_stop is None and calls[0]['planning_deceleration']==1.
    assert json.loads(n.status_pub.msg.data)['nominal_guard']['target_mps']==2.


@pytest.mark.parametrize('fault',['missing','stale_receive','stale_state','map','invalid','low_speed'])
def test_unusable_optional_feedback_does_not_revoke_a_valid_path(executor,monkeypatch,fault):
    n=executor;feedback(n)
    if fault=='missing':n.guard_feedback=None
    if fault=='stale_receive':n.guard_feedback_rx=time.monotonic()-1.
    if fault=='stale_state':n.guard_feedback['state_stamp_s']-=1.
    if fault=='map':n.guard_feedback['map_id']=2
    if fault=='invalid':n.guard_feedback['input_valid']=False
    if fault=='low_speed':n.state.twist.linear.x=.3
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:pytest.fail('Used unavailable feedback'))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.


def test_nominal_hint_never_overrides_full_body_collision(executor,monkeypatch):
    from test_validated_geometry_hold import obstruction
    n=executor;feedback(n);obstruction(n)
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:pytest.fail('Skipped body validation'))
    n.tick();assert n.output.msg.blocked and 'FULL_BODY_COLLISION' in n.output.msg.status


def test_zero_nominal_cap_is_explicit_retryable_block_not_valid_zero(executor,monkeypatch):
    n=executor;feedback(n)
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:dict(target_speed_mps=0.))
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid and 'NOMINAL_SPEED_NO_BRAKING_SPACE' in n.output.msg.status
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:dict(target_speed_mps=2.))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==2.


def test_time_spent_on_nominal_governor_is_included_in_existing_input_age_retry(executor,monkeypatch):
    from test_executor_fresh_input_retry import prepare,observations
    n=executor;clock,source=prepare(n,monkeypatch);n.state.twist.linear.x=3.8
    n.nominal_guard_enabled=True;n.prefix_braking=(.85,1.)
    def set_feedback():
        now=clock.now().nanoseconds/1e9
        n.on_guard_feedback(String(data=json.dumps(dict(input_valid=True,map_id=1,stamp_s=now,
            state_stamp_s=n.state.header.stamp.sec+n.state.header.stamp.nanosec/1e9,measured_curvature=-.1))))
    set_feedback();calls=[]
    def nominal(*args,**kwargs):
        calls.append(True)
        if len(calls)==1:
            clock.advance(.02);state,objects=observations(n,clock);state.twist.linear.x=3.8
            n.queue_state(state);n.queue_objects(objects)
            now=clock.now().nanoseconds/1e9
            n.on_guard_feedback(String(data=json.dumps(dict(input_valid=True,map_id=1,stamp_s=now,state_stamp_s=now,measured_curvature=-.1))))
        return dict(target_speed_mps=2.)
    monkeypatch.setattr(module,'nominal_speed_ceiling',nominal);n.tick()
    status=json.loads(n.status_pub.msg.data)
    assert len(calls)==2 and n.output.msg.valid and status['validation_attempts']==2
    assert status['checked_state_age_s']==0. and n.candidate is source
