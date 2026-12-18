"""Stage2 speed planning must not alter Stage1 geometry/motion coverage."""
import copy,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from morai_navigation.guard_speed_preview import GuardPreviewSettings


def policy(enabled=True):
    return SimpleNamespace(tracking_curvature_speed_profile=enabled,
        tracking_lateral_acceleration=1.5,cfg=InspectionConfig(fixed_cruise_speed=True),
        guard_preview_settings=GuardPreviewSettings(deceleration_mps2=2.))


def execution(curve=False,state='FOLLOW_GLOBAL',speed=30/3.6,terminal=False,length=35.):
    s=np.arange(0.,length+.001,.25)
    xy=np.c_[15*np.sin(s/15),15*(1-np.cos(s/15))] if curve else np.c_[s,np.zeros(len(s))]
    return dict(path=dict(xy=xy),state=state,speed_mps=speed,terminal=terminal)


@pytest.mark.parametrize('state',['FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL'])
def test_actual_curve_caps_all_tracking_modes_without_changing_stage1_configuration(state):
    n=policy();cfg=copy.deepcopy(n.cfg);ex=execution(True,state);xy=ex['path']['xy'].copy()
    report=LatticeRoutePlanner.apply_tracking_speed_profile(n,ex)
    assert 0.<ex['speed_mps']<30/3.6 and ex['speed_mps']<5.
    assert report['limit_mps']==ex['speed_mps'] and report['lateral_acceleration_mps2']==1.5
    assert n.cfg==cfg and n.cfg.fixed_cruise_speed
    np.testing.assert_array_equal(ex['path']['xy'],xy)


def test_disabled_policy_is_exact_legacy_parity():
    n=policy(False);ex=execution(True);before=copy.deepcopy(ex)
    assert LatticeRoutePlanner.apply_tracking_speed_profile(n,ex) is None
    assert ex['speed_mps']==before['speed_mps']
    np.testing.assert_array_equal(ex['path']['xy'],before['path']['xy'])


def test_clear_straight_retains_30_and_existing_lower_guard_or_finite_cap_never_increases():
    n=policy();ex=execution();LatticeRoutePlanner.apply_tracking_speed_profile(n,ex)
    assert ex['speed_mps']==30/3.6
    for speed in (0.,1.2,3.):
        ex=execution(True,speed=speed);LatticeRoutePlanner.apply_tracking_speed_profile(n,ex)
        assert 0.<=ex['speed_mps']<=speed


def test_real_terminal_stop_is_not_shifted_back_by_front_bumper():
    n=policy();ex=execution(terminal=True,length=2.)
    LatticeRoutePlanner.apply_tracking_speed_profile(n,ex)
    assert ex['speed_mps']==pytest.approx(math.sqrt(2*2*2))


def test_missing_path_cannot_become_driving_permission():
    n=policy();ex=dict(path=None,speed_mps=0.,terminal=False)
    assert LatticeRoutePlanner.apply_tracking_speed_profile(n,ex) is None and ex['speed_mps']==0.


def test_recorded_corner_before_late_observation_already_requests_positive_deceleration():
    path=Path(__file__).resolve().parents[1]/'verification/stage2_avoidance_after_stop_morai_paths.jsonl'
    if not path.exists():pytest.skip('Recorded MORAI corner trace unavailable')
    records=[json.loads(line) for line in path.read_text().splitlines()]
    r=next(r for r in records if r['kind']=='candidate' and r.get('valid') and not r.get('blocked') and 25.8<r['elapsed_s']<26.)
    ex=dict(path=dict(xy=np.asarray(r['poses'])[:,:2]),state='FOLLOW_GLOBAL',speed_mps=r['target_speed_mps'],terminal=False)
    assert ex['speed_mps']==pytest.approx(30/3.6)
    LatticeRoutePlanner.apply_tracking_speed_profile(policy(),ex)
    assert 0.<ex['speed_mps']<5.4


def test_nominal_deceleration_brakes_earlier_for_a_bend_without_changing_emergency_model():
    s=np.arange(0.,25.01,.25)
    xy=np.vstack([np.c_[np.arange(0.,10.,.25),np.zeros(40)],np.c_[10.+15*np.sin(s/15),15*(1-np.cos(s/15))]])
    caps=[]
    for deceleration in (2.,1.):
        n=policy();n.guard_preview_settings=GuardPreviewSettings(planning_deceleration_mps2=deceleration)
        ex=dict(path=dict(xy=xy),state='FOLLOW_GLOBAL',speed_mps=30/3.6,terminal=False)
        report=LatticeRoutePlanner.apply_tracking_speed_profile(n,ex);caps.append(ex['speed_mps'])
        assert report['deceleration_mps2']==deceleration
        assert n.guard_preview_settings.deceleration_mps2==2.
    assert 0<caps[1]<caps[0]<30/3.6
