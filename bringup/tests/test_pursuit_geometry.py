"""The preview helper must reproduce the follower's original inline geometry."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import morai_navigation.follower_core as follower_module
from morai_navigation.follower_core import Follower
from morai_navigation.pursuit_geometry import PurePursuitSettings,pursuit_geometry


def original_inline(xy,arc,curvature,progress,pose,settings):
    lookahead=max(2.,2.+abs(pose[3])*.8)
    if settings.curvature_lookahead:
        window=(arc>=progress)&(arc<=progress+lookahead+3.5)
        maximum=float(curvature[window].max()) if window.any() else 0.
        lookahead=max(settings.minimum_lookahead,min(lookahead,settings.turn_preview_angle/max(maximum,1e-6)))
    target_s=min(arc[-1],progress+lookahead)
    target=np.array([np.interp(target_s,arc,xy[:,i]) for i in (0,1)])
    delta=target-pose[:2];c=math.cos(pose[2]);s=math.sin(pose[2])
    tx=c*delta[0]+s*delta[1];ty=-s*delta[0]+c*delta[1]
    desired=0.
    if not tx<=.1:
        alpha=math.atan2(2*settings.wheelbase*ty,tx*tx+ty*ty)
        desired=float(np.clip(settings.sign*alpha/settings.max_steer_rad,-settings.command_limit,settings.command_limit))
    return SimpleNamespace(target=target,tx=tx,desired_steer=desired,
                           lookahead=lookahead,target_station=target_s)


def geometry_arrays(xy):
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    heading=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    return arc,np.abs(np.gradient(heading,arc)),heading


@pytest.mark.parametrize('curvature_lookahead',[False,True])
@pytest.mark.parametrize('sign',[-1,1])
@pytest.mark.parametrize('speed',[0.,.14,.33,4.,-3.])
def test_synthetic_geometry_is_bit_identical_to_original_inline(curvature_lookahead,sign,speed):
    station=np.linspace(0.,25.,101)
    for xy in (np.c_[station,np.zeros_like(station)],
               np.c_[12*np.sin(station/12),12*(1-np.cos(station/12))],
               np.c_[station,.6*np.sin(station/3)]):
        arc,curvature,heading=geometry_arrays(xy)
        settings=PurePursuitSettings(curvature_lookahead=curvature_lookahead,sign=sign,command_limit=.7)
        for index in (0,12,67,99):
            pose=np.r_[xy[index]+[.02,-.04],heading[index]+.03,speed]
            before=[a.copy() for a in (xy,arc,curvature,pose)]
            actual=pursuit_geometry(xy,arc,curvature,arc[index],pose,settings)
            expected=original_inline(xy,arc,curvature,arc[index],pose,settings)
            assert np.array_equal(actual.target,expected.target)
            for key in ('tx','desired_steer','lookahead','target_station'):assert getattr(actual,key)==getattr(expected,key)
            for value,original in zip((xy,arc,curvature,pose),before):assert np.array_equal(value,original)


@pytest.mark.parametrize('curvature_lookahead',[False,True])
def test_follower_outputs_and_state_match_original_inline_policy(monkeypatch,curvature_lookahead):
    station=np.linspace(0.,25.,101);xy=np.c_[station,.5*np.sin(station/3)]
    route=np.c_[xy,np.zeros((len(xy),2))]
    actual=Follower(route,30.,sign=1,curvature_lookahead=curvature_lookahead)
    expected=Follower(route,30.,sign=1,curvature_lookahead=curvature_lookahead)
    _,_,heading=geometry_arrays(xy)
    for index in range(0,len(xy),2):
        pose=np.r_[xy[index],heading[index],0. if index==0 else .33]
        result=actual.command(pose,0,.05)
        with monkeypatch.context() as patched:
            patched.setattr(follower_module,'pursuit_geometry',original_inline)
            old_result=expected.command(pose,0,.05)
        assert result==old_result
        for key in ('progress','steer','started','done','fault','reason','cross_track'):
            assert getattr(actual,key)==getattr(expected,key)
        assert np.array_equal(actual.target,expected.target)


def test_behind_target_preserves_follower_fault_and_exposes_untrackable_geometry():
    xy=np.c_[np.arange(10.),np.zeros(10)];arc,curvature,_=geometry_arrays(xy)
    pose=np.array([0.,0.,math.pi,0.])
    result=pursuit_geometry(xy,arc,curvature,0.,pose,PurePursuitSettings())
    assert not result.trackable and result.tx<=.1
    follower=Follower(np.c_[xy,np.zeros((10,2))],30.,sign=1)
    follower.started=True
    assert follower.command(pose,0,.05)==(0.,0.,True)
    assert follower.fault and follower.reason=='Target behind vehicle'


def test_same_helper_accepts_the_recorded_corner_geometry():
    path=Path(__file__).resolve().parents[1]/'verification/current_candidate3_evidence.json'
    if not path.exists():pytest.skip('Saved recorded geometry is unavailable')
    saved=json.loads(path.read_text());central=saved['result']['paths'][3]
    xy=np.array(central['xy']);arc,curvature,heading=geometry_arrays(xy)
    settings=PurePursuitSettings(curvature_lookahead=True)
    for index in range(0,len(xy)-5,7):
        for speed in (0.,.33,3.):
            pose=np.r_[xy[index],heading[index],speed]
            actual=pursuit_geometry(xy,arc,curvature,arc[index],pose,settings)
            expected=original_inline(xy,arc,curvature,arc[index],pose,settings)
            assert np.array_equal(actual.target,expected.target)
            assert actual.desired_steer==expected.desired_steer and actual.tx==expected.tx
