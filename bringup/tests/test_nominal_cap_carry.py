"""Optional model gaps cannot release a prior ceiling or authorize a path."""
import copy,json
import pytest
from test_local_path_executor import executor
from test_executor_nominal_governor import feedback
import morai_navigation.local_path_executor as module


def first_limit(n,monkeypatch,limit=2.):
    feedback(n);n.nominal_cap_carry_enabled=True
    monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:dict(target_speed_mps=limit))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==limit


def test_optional_missing_feedback_carries_last_applied_ceiling(executor,monkeypatch):
    n=executor;first_limit(n,monkeypatch);n.guard_feedback=None
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==2.
    assert json.loads(n.status_pub.msg.data)['nominal_cap_carry_mps']==2.


def test_no_previous_ceiling_does_not_invent_a_stop(executor):
    n=executor;n.nominal_guard_enabled=True;n.nominal_cap_carry_enabled=True
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.


def test_fresh_new_calculation_can_release_previous_nominal_ceiling(executor,monkeypatch):
    n=executor;first_limit(n,monkeypatch);n.guard_feedback=None;n.tick()
    feedback(n);monkeypatch.setattr(module,'nominal_speed_ceiling',lambda *a,**k:dict(target_speed_mps=3.))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.
    assert n.last_nominal_ceiling==3.


def test_new_route_drops_only_old_nominal_ceiling(executor,monkeypatch):
    n=executor;first_limit(n,monkeypatch)
    route=copy.deepcopy(n.route);route.header.stamp.nanosec+=1
    source=copy.deepcopy(n.candidate);source.route_header=copy.deepcopy(route.header)
    n.on_route(route);n.on_candidate(source);n.guard_feedback=None
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.
    assert n.last_nominal_ceiling is None


@pytest.mark.parametrize('fault',['state','objects','collision'])
def test_carried_cap_cannot_bypass_mandatory_input_or_body_checks(executor,monkeypatch,fault):
    n=executor;first_limit(n,monkeypatch);n.guard_feedback=None
    if fault=='state':n.state.header.stamp.sec-=2
    elif fault=='objects':n.objects.valid=False
    else:
        from test_validated_geometry_hold import obstruction
        obstruction(n)
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid


def test_low_speed_dummy_curvature_does_not_trap_restart_below_measurement_floor(executor,monkeypatch):
    n=executor;first_limit(n,monkeypatch,.2)
    n.state.twist.linear.x=.1;n.tick()
    assert n.output.msg.valid and n.output.msg.target_speed_mps==3.
    assert json.loads(n.status_pub.msg.data)['nominal_guard_reason']=='LOW_SPEED_UNOBSERVED_CURVATURE'
