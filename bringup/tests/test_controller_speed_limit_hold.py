"""Speed increase confirmation keeps a positive active target and stop priority."""
import copy
from std_srvs.srv import Trigger
from morai_navigation.speed_limit_hold import SpeedLimitHold
from test_tracker_safety_recovery import tracker


def running(n):
    n.safety_status['emergency_latched']=False;n.active=True;n.fixed_speed=True;n.command_speed=30.
    n.speed_limit_hold=SpeedLimitHold();n.local.target_speed_mps=1.


def test_an_increase_is_held_without_disengaging_or_making_the_target_zero(tracker):
    n=tracker;running(n);n.tick()
    assert n.publisher.msg.active and not n.publisher.msg.stop and n.publisher.msg.target_speed_mps==1.
    n.local.target_speed_mps=3.;n.tick()
    assert n.publisher.msg.active and not n.publisher.msg.stop and n.publisher.msg.target_speed_mps==1.
    assert n.speed_hold_requested==3. and n.speed_limit_hold.held_mps==1.
    n.local.target_speed_mps=.8;n.tick()
    assert n.publisher.msg.active and n.publisher.msg.target_speed_mps==.8


def test_manual_stop_and_new_mission_clear_the_previous_ceiling(tracker):
    n=tracker;running(n);n.tick();assert n.speed_limit_hold.held_mps==1.
    n.stop(Trigger.Request(),Trigger.Response())
    assert n.speed_limit_hold.held_mps is None and not n.active
    n.speed_limit_hold.update(.5,1.,(1,0))
    n.auto_start=False;route=copy.deepcopy(n.route);n.on_route(route)
    assert n.speed_limit_hold.held_mps is None and not n.active
