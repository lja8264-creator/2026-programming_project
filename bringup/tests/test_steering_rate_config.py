"""Configured normalized steering slew is shared without changing angle caps."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy

import morai_navigation.follower_core as core
import morai_navigation.guard_speed_preview as preview
from morai_common.safety import VehicleEnvelope
from morai_navigation.follower_core import Follower
from morai_navigation.pursuit_geometry import PurePursuitSettings
from test_lattice_controller import setup_node,local


def route():
    x=np.linspace(0.,30.,121)
    return np.c_[x,.01*x*x,np.zeros((len(x),2))]


def test_default_follower_preserves_explicit_legacy_rate_outputs():
    default=Follower(route(),30.,sign=1)
    legacy=Follower(route(),30.,sign=1,steering_rate_per_second=.7)
    for x in np.arange(0.,20.,.25):
        pose=np.array([x,.01*x*x,math.atan(.02*x),2.])
        assert default.command(pose,0,.05)==legacy.command(pose,0,.05)
        assert default.progress==legacy.progress and np.array_equal(default.target,legacy.target)
    assert PurePursuitSettings().steering_rate_per_second==.7


def test_faster_rate_limits_both_directions_per_control_tick(monkeypatch):
    requested=dict(value=1.)
    monkeypatch.setattr(core,'pursuit_geometry',lambda *args:SimpleNamespace(
        target=np.array([3.,0.]),tx=3.,desired_steer=requested['value']))
    follower=Follower(route(),30.,sign=1,steering_rate_per_second=2.)
    pose=np.zeros(4)
    assert follower.command(pose,0,.05)[1]==pytest.approx(.1)
    assert follower.command(pose,0,.05)[1]==pytest.approx(.2)
    requested['value']=-1.
    assert follower.command(pose,0,.05)[1]==pytest.approx(.1)
    assert follower.command(pose,0,.05)[1]==pytest.approx(0.)
    assert follower.command(pose,0,.05)[1]==pytest.approx(-.1)


def test_faster_rate_still_obeys_normalized_physical_angle_limit():
    follower=Follower(route(),30.,sign=1,command_limit=.12,steering_rate_per_second=2.)
    _,steer,stop=follower.command(np.array([0.,-1.,0.,0.]),0,.2)
    assert not stop and steer==pytest.approx(.12)


@pytest.mark.parametrize('rate',[0.,-1.,float('nan'),float('inf')])
def test_nonpositive_or_nonfinite_rates_are_rejected(rate):
    with pytest.raises(ValueError,match='steering rate'):
        Follower(route(),steering_rate_per_second=rate)
    with pytest.raises(ValueError,match='steering rate'):
        PurePursuitSettings(steering_rate_per_second=rate)


def test_tracker_parameter_is_preserved_across_local_refresh_and_global_creation(monkeypatch):
    original_init=rclpy.init
    monkeypatch.setattr(rclpy,'init',lambda args=None:original_init(args=(args or [])+['-p','steering_rate_per_second:=2.0']))
    node,plan=setup_node(30.,True)
    try:
        assert node.steering_rate_per_second==node.get_parameter('steering_rate_per_second').value==2.
        assert node.follower.steering_rate_per_second==2.
        node.curvature_lookahead=True
        now=50.;monkeypatch.setattr('morai_navigation.path_tracker.time.monotonic',lambda:now)
        node.last=49.95;node.rx=50.;node.auto_pending_until=55.
        msg=local(node,plan)
        for p in msg.poses:p.pose.position.y=.025*p.pose.position.x**2
        node.on_local(msg);node.tick()
        assert node.active and node.local_follower.steer==pytest.approx(.1)
        previous=node.local_follower
        now=50.05
        msg=local(node,plan);node.on_local(msg)
        refreshed,_=node.ready_local()
        assert refreshed is not previous and refreshed.steer==pytest.approx(.1)
        assert refreshed.steering_rate_per_second==2.
        node.tick()
        assert abs(node.local_follower.steer-.1)<=.1+1e-12
        assert json.loads(node.status_text())['steering_rate_per_second']==2.
    finally:node.destroy_node();rclpy.shutdown()


def test_preview_held_rollout_uses_the_same_configured_rate(monkeypatch):
    monkeypatch.setattr(preview,'pursuit_geometry',lambda *args:SimpleNamespace(trackable=True,desired_steer=.8))
    monkeypatch.setattr(preview,'braking_envelope',lambda *args:dict(
        safe_speed_limit_mps=20.,clearance_m=None,emergency=False))
    xy=np.c_[np.linspace(0.,25.,101),np.zeros(101)]
    obj=dict(center=np.array([100.,100.,1.]),size=np.ones(3),yaw=0.)
    base=PurePursuitSettings()
    def run(settings):
        return preview.guard_speed_preview(xy,np.zeros(len(xy)),np.array([0.,0.,0.,5.]),
            [obj],VehicleEnvelope(),5.,.1,pursuit_settings=settings,commanded_curvature=0.)
    default=run(base);legacy=run(replace(base,steering_rate_per_second=.7))
    default.pop('processing_ms');legacy.pop('processing_ms')
    assert default==legacy
    for rate in (.7,2.):
        report=run(replace(base,steering_rate_per_second=rate))
        sample=report['samples'][1]
        actual=[math.atan(case['curvature']*base.wheelbase)/base.max_steer_rad
                for case in sample['controller_cases']]
        assert min(.8,rate*sample['arrival_s'])==pytest.approx(min(actual))
