"""Requested 50 straight / 30 right-angle speed, without excessive mild slowdown."""
import math
import numpy as np
import pytest,yaml
from pathlib import Path
from morai_navigation.curve_speed_preview import CurveSpeedSettings,curve_speed_preview
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from types import SimpleNamespace


def settings():
    p=yaml.safe_load((Path(__file__).resolve().parents[1]/'src/morai_bringup/config/lattice_follow.yaml').read_text())['local_path_executor']['ros__parameters']
    return CurveSpeedSettings(**{k:p['curve_'+k]for k in CurveSpeedSettings().__dict__ if 'curve_'+k in p})


def bend(degrees,radius=18.):
    theta=np.linspace(0.,math.radians(degrees),max(3,int(radius*math.radians(degrees)/.2)))
    xy=np.vstack([np.c_[np.arange(-100.,0.,.2),np.zeros(500)],np.c_[radius*np.sin(theta),radius*(1-np.cos(theta))]])
    tail=xy[-1]+np.arange(.2,70.,.2)[:,None]*[math.cos(theta[-1]),math.sin(theta[-1])]
    return np.vstack([xy,tail])


@pytest.mark.parametrize('angle,expected',[(90,30),(45,45.0),(20,49.01)])
def test_requested_road_angle_targets(angle,expected):
    result=curve_speed_preview(bend(angle),[0.,0.,0.,50/3.6],50/3.6,settings())
    assert result['speed_policy']=='ROAD_TURN_ANGLE'
    assert result['limit_mps']*3.6==pytest.approx(expected,abs=.65)


def test_slow_before_entry_keep_target_midcorner_and_release_after_exit():
    xy=bend(90);cfg=settings();cruise=50/3.6
    far=curve_speed_preview(xy,[-100.,0.,0.,cruise],cruise,cfg)
    near=curve_speed_preview(xy,[-20.,0.,0.,cruise],cruise,cfg)
    middle=curve_speed_preview(xy,[18/math.sqrt(2),18*(1-1/math.sqrt(2)),math.pi/4,30/3.6],cruise,cfg)
    clear=curve_speed_preview(xy,[18.,60.,math.pi/2,30/3.6],cruise,cfg)
    assert far['limit_mps']*3.6==pytest.approx(50.)
    assert 30<near['limit_mps']*3.6<50
    assert middle['limit_mps']*3.6==pytest.approx(30.,abs=.65)
    assert not clear['bend_detected'] and clear['limit_mps']==cruise


def test_road_profile_does_not_bypass_local_maneuver_profile():
    n=SimpleNamespace(tracking_curvature_speed_profile=True,road_angle_speed_profile=True)
    execution=dict(state='FOLLOW_GLOBAL',path={'xy':np.c_[np.arange(20.),np.zeros(20)]},speed_mps=50/3.6)
    assert LatticeRoutePlanner.apply_tracking_speed_profile(n,execution) is None
    assert execution['speed_mps']==50/3.6


def test_left_and_right_angles_have_same_target():
    xy=bend(90);right=xy*[1,-1]
    assert curve_speed_preview(xy,[0.,0.,0.,8.],50/3.6,settings())['limit_mps']==pytest.approx(curve_speed_preview(right,[0.,0.,0.,8.],50/3.6,settings())['limit_mps'])


def test_tracker_holds_angle_target_without_duplicate_comfort_cap_but_keeps_lower_limit():
    from test_corner_hold_adapter import adapter,upcoming_minor_bend
    from morai_navigation.path_tracker import PathTracker
    n=adapter();n.corner_angle_speed_profile=True;n.speed=50.;n.safety_rx=0.
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=1000.,state_stamp_s=1000.,
        measured_curvature=.06,emergency=False,emergency_latched=False,safe_speed_limit_mps=50/3.6)
    request=30/3.6
    steer=math.atan(.06*2.7)/math.radians(36.25)
    assert PathTracker.corner_speed_limit(n,request,upcoming_minor_bend(),np.array([0.,0.,0.,8.]),steer,0.,1)==pytest.approx(request)
    n.safety_status['safe_speed_limit_mps']=3.
    assert PathTracker.corner_speed_limit(n,request,upcoming_minor_bend(),np.array([0.,0.,0.,8.]),steer,0.,2)==3.

@pytest.mark.parametrize('angle,expected',[(90,30.),(45,52.5),(20,58.52)])
def test_follow_sixty_cruise_and_proportional_small_turn_reduction(angle,expected):
    result=curve_speed_preview(bend(angle),[0.,0.,0.,60/3.6],60/3.6,settings())
    assert result['limit_mps']*3.6==pytest.approx(expected,abs=.65)

def test_broad_curve_reduces_less_than_tight_curve():
    tight=curve_speed_preview(bend(90,18),[0.,0.,0.,8.],60/3.6,settings())
    broad=curve_speed_preview(bend(90,100),[0.,0.,0.,8.],60/3.6,settings())
    assert broad['limit_mps']>tight['limit_mps']
    assert broad['limit_mps']*3.6>57.

def test_gentle_fifty_metre_radius_road_turn_stays_near_fifty():
    result=curve_speed_preview(bend(90,50.),[0.,0.,0.,50/3.6],60/3.6,settings())
    assert 50.<result['limit_mps']*3.6<57.
