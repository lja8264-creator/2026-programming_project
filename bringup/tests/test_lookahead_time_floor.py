import json
import math
from pathlib import Path

import numpy as np
import pytest

from morai_navigation.follower_core import Follower
from morai_navigation.lattice_core import projection, wrap
from morai_navigation.pursuit_geometry import PurePursuitSettings, pursuit_geometry


def replay(floor):
    data=json.loads((Path(__file__).parent/'fixtures/high_speed_fork.json').read_text())
    reference=np.array(data['reference']);pose=np.array(data['initial_pose'])
    follower=Follower(np.c_[reference,np.zeros((len(reference),2))],30.,sign=1.,
        curvature_lookahead=True,turn_preview_angle=.35,minimum_lookahead=1.5,
        steering_rate_per_second=2.,lookahead_time_s=.55,maximum_lookahead_m=12.,
        minimum_lookahead_time_s=floor,terminal=False)
    follower.steer=data['initial_steer'];lateral=[];heading=[]
    for _ in range(65):
        _,steer,stop=follower.command(pose,0,.05)
        assert not stop,follower.reason
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        _,error,tangent,_=projection(reference,pose)
        lateral.append(abs(error));heading.append(abs(wrap(pose[2]-tangent)))
    return max(lateral),max(heading)


def test_recorded_fast_fork_does_not_collapse_steering_horizon():
    legacy_lateral,legacy_heading=replay(0.)
    stable_lateral,stable_heading=replay(.5)
    assert legacy_lateral>1.5 and legacy_heading>math.radians(25.)
    assert stable_lateral<.4 and stable_heading<math.radians(12.)


def test_time_floor_is_bounded_by_maximum_and_retains_stopped_minimum():
    arc=np.linspace(0.,30.,121);xy=np.c_[arc,np.zeros(len(arc))]
    settings=PurePursuitSettings(curvature_lookahead=True,minimum_lookahead=1.5,
        minimum_lookahead_time_s=.5,maximum_lookahead_m=12.)
    assert pursuit_geometry(xy,arc,np.ones(len(arc)),0.,[0.,0.,0.,0.],settings).lookahead==1.5
    assert pursuit_geometry(xy,arc,np.ones(len(arc)),0.,[0.,0.,0.,8.],settings).lookahead==4.
    assert pursuit_geometry(xy,arc,np.ones(len(arc)),0.,[0.,0.,0.,40.],settings).lookahead==12.


@pytest.mark.parametrize('value',[-1.,float('nan'),float('inf')])
def test_invalid_floor_is_rejected(value):
    with pytest.raises(ValueError,match='lookahead'):
        PurePursuitSettings(minimum_lookahead_time_s=value)


def delayed_replay(floor,delay,tau):
    data=json.loads((Path(__file__).parent/'fixtures/fork_delayed_response.json').read_text())
    reference=np.array(data['reference']);pose=np.array(data['initial_pose'])
    follower=Follower(np.c_[reference,np.zeros((len(reference),2))],30.,sign=1.,
        curvature_lookahead=True,turn_preview_angle=.35,minimum_lookahead=1.5,
        steering_rate_per_second=2.,lookahead_time_s=.55,maximum_lookahead_m=12.,
        minimum_lookahead_time_s=floor,terminal=False)
    dt=.025;actual=data['initial_steer']
    follower.steer=actual;commands=[actual]*max(1,round(delay/dt));lateral=[];heading=[]
    for i in range(480):
        pose[3]=np.interp(i*dt,data['speed_times'],data['speeds'])
        _,steer,stop=follower.command(pose,0,dt)
        assert not stop,follower.reason
        commands.append(steer);desired=commands.pop(0)
        actual+=(desired-actual)*min(1.,dt/max(tau,dt))
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*dt
        pose[2]+=pose[3]/2.7*math.tan(actual*math.radians(36.25))*dt
        _,error,tangent,_=projection(reference,pose)
        lateral.append(abs(error));heading.append(abs(wrap(pose[2]-tangent)))
    return max(lateral),max(heading)


def test_half_second_floor_still_oscillates_with_delayed_steering():
    lateral,heading=delayed_replay(.5,.25,.2)
    assert lateral>.5 and heading>.25


@pytest.mark.parametrize('delay,tau',[(0.,0.),(.15,.15),(.25,.2),(.35,.25)])
def test_configured_floor_stays_inside_entry_limits_with_delayed_response(delay,tau):
    import yaml
    config=yaml.safe_load((Path(__file__).parents[1]/'src/morai_bringup/config/lattice_follow.yaml').read_text())
    floor=config['path_tracker']['ros__parameters']['minimum_lookahead_time_s']
    lateral,heading=delayed_replay(floor,delay,tau)
    assert lateral<.5
    assert heading<.25
