"""Corner speed evidence never grants motion or releases an unfinished bend."""
import copy
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from std_srvs.srv import Trigger
from morai_navigation.corner_speed_hold import CornerSpeedHold
from morai_navigation.path_tracker import PathTracker
from test_tracker_safety_recovery import tracker


def polyline(xy):
    xy=np.asarray(xy,float)
    return SimpleNamespace(xy=xy,arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))],progress=0.)


def straight():return polyline(np.column_stack([np.arange(0.,30.25,.25),np.zeros(121)]))


def upcoming_minor_bend():
    start=np.column_stack([np.arange(0.,4.,.25),np.zeros(16)])
    angle=np.arange(0.,.3001,.025)
    curve=np.column_stack([4.+10.*np.sin(angle),10.*(1.-np.cos(angle))])
    tail=curve[-1]+np.arange(.25,25.,.25)[:,None]*[math.cos(.3),math.sin(.3)]
    return polyline(np.vstack([start,curve,tail]))


def adapter():
    n=SimpleNamespace(corner_hold=CornerSpeedHold(),corner_lateral_accel=1.5,speed=30.,
        turn_preview_angle=.5,max_steer=36.25,wheelbase=2.7,state=SimpleNamespace(map_id=1),
        safety_rx=0.,safety_status={},corner_hold_context=None)
    n.clock_s=1000.
    n.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round(n.clock_s*10**9)))
    return n


def observed(n,now,scan,*,path=None,pose=None,steer=0.,request=8.,measured=0.,fault=None):
    n.clock_s=1000.+now;clock=n.get_clock().now().nanoseconds/1e9;n.safety_rx=now
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=clock,state_stamp_s=clock,measured_curvature=measured)
    if fault=='receive':n.safety_rx-=1.
    elif fault=='stamp':n.safety_status['stamp_s']-=1.
    elif fault=='state_stamp':n.safety_status['state_stamp_s']-=1.
    elif fault=='invalid':n.safety_status['input_valid']=False
    elif fault is not None:n.safety_status['map_id']=fault
    return PathTracker.corner_speed_limit(n,request,path or straight(),
        np.asarray([0.,0.,0.,2.]if pose is None else pose),steer,now,scan)


def armed():
    n=adapter();n.corner_hold.update(2.,0.,0,True,False);return n


def test_short_upcoming_bend_inside_complete_window_prevents_early_release():
    n=armed();path=upcoming_minor_bend()
    values=[observed(n,t,i,path=path)for i,t in enumerate((.1,.2,.41),1)]
    assert values==[2.,2.,2.]
    context=n.corner_hold_context
    assert context['future_heading_span_rad']<.5  # The former span-only proof was insufficient.
    assert context['future_path_max_curvature']>context['curvature_threshold']
    assert not context['release_ready']


@pytest.mark.parametrize('fault',[True,1.,'1',2,'receive','stamp','state_stamp','invalid'])
def test_invalid_or_foreign_feedback_never_confirms_corner_release(fault):
    n=armed()
    assert [observed(n,t,i,fault=fault)for i,t in enumerate((.1,.2,.41),1)]==[2.]*3
    assert not n.corner_hold_context['feedback_fresh'] and not n.corner_hold_context['release_ready']


def test_valid_straight_release_requires_time_and_three_advancing_scans():
    n=armed()
    assert observed(n,.1,1)==2.
    assert observed(n,.2,2)==2.
    assert observed(n,.41,2)==2.  # A duplicate observation cannot release.
    assert observed(n,.5,3)==8.
    assert n.corner_hold.status['reason']=='RELEASE_CONFIRMED'


@pytest.mark.parametrize('evidence',['command','measured','heading','short_path'])
def test_each_actual_exit_condition_is_required(evidence):
    n=armed();kwargs={}
    if evidence=='command':kwargs['steer']=.3
    if evidence=='measured':kwargs['measured']=.1
    if evidence=='heading':kwargs['pose']=[0.,0.,math.radians(10),2.]
    if evidence=='short_path':kwargs['path']=polyline([[0.,0.],[1.,0.],[2.,0.]])
    assert [observed(n,t,i,**kwargs)for i,t in enumerate((.1,.2,.41),1)]==[2.]*3


def test_low_speed_substituted_zero_cannot_release_without_actual_exit_geometry():
    n=armed()
    for i,t in enumerate((.1,.2,.41),1):
        assert observed(n,t,i,pose=[0.,0.,math.radians(10),.2],measured=0.)==2.
    assert not n.corner_hold_context['release_ready']
    # A low-speed vehicle with genuinely aligned straight geometry can exit;
    # requiring an observable measured curvature here would deadlock it.
    assert observed(n,.5,4,pose=[0.,0.,0.,.2])==2.
    assert observed(n,.7,5,pose=[0.,0.,0.,.2])==2.
    assert observed(n,.81,6,pose=[0.,0.,0.,.2])==8.


def clear_tracker(n):
    n.safety_status.update(input_valid=True,emergency=False,emergency_latched=False,
        safe_speed_limit_mps=30/3.6,map_id=1,measured_curvature=.1,
        stamp_s=n.get_clock().now().nanoseconds/1e9,
        state_stamp_s=n.get_clock().now().nanoseconds/1e9)
    n.safety_rx=time.monotonic();n.corner_hold=CornerSpeedHold()
    n.corner_hold.update(1.,time.monotonic(),(0,0),True,False)


def test_active_tracking_holds_positive_target_and_applies_reductions_immediately(tracker):
    n=tracker;clear_tracker(n);n.active=True;n.fixed_speed=True;n.command_speed=30.;n.local.target_speed_mps=3.
    n.tick()
    assert n.publisher.msg.active and not n.publisher.msg.stop and n.publisher.msg.target_speed_mps==1.
    n.local.target_speed_mps=.8;n.tick()
    assert n.publisher.msg.active and not n.publisher.msg.stop and n.publisher.msg.target_speed_mps==.8


def test_explicit_zero_ceiling_does_not_poison_later_positive_corner_requests(tracker):
    n=tracker;clear_tracker(n);n.active=True;n.fixed_speed=True;n.command_speed=30.;n.local.target_speed_mps=3.
    n.safety_status['safe_speed_limit_mps']=0.
    n.tick()
    assert n.publisher.msg.target_speed_mps==0.  # Respect the explicit input restriction.
    assert n.corner_hold.status['cap_mps']==1.  # It is not a new positive tracking ceiling.
    n.safety_status['safe_speed_limit_mps']=30/3.6
    n.tick()
    assert n.publisher.msg.active and not n.publisher.msg.stop
    assert n.publisher.msg.target_speed_mps>0. and n.corner_hold.status['cap_mps']>0.


def test_manual_stop_and_new_route_clear_episode_but_internal_resume_keeps_it(tracker):
    n=tracker;clear_tracker(n);n.active=False;n.activate()
    assert n.corner_hold.status['cap_mps']==1.  # Ordinary data-hold resume is not a new mission.
    n.stop(Trigger.Request(),Trigger.Response())
    assert not n.active and n.corner_hold.status['state']=='IDLE'
    n.corner_hold.update(1.,time.monotonic(),(0,0),True,False)
    n.auto_start=False;n.on_route(copy.deepcopy(n.route))
    assert n.corner_hold.status['state']=='IDLE' and not n.active


def test_explicit_start_resets_episode_without_overriding_a_fresh_latch(tracker):
    n=tracker;clear_tracker(n);n.safety_status['emergency_latched']=True
    result=n.start(Trigger.Request(),Trigger.Response())
    assert n.corner_hold.status['state']=='IDLE'
    assert not n.active  # Explicit start may queue recovery; it cannot drive through the latch.
    assert n.safety_status['emergency_latched']


def gentle_curve():
    angle=np.arange(0.,1.501,.0125)
    return polyline(np.column_stack([20.*np.sin(angle),20.*(1.-np.cos(angle))]))


def ramp_observed(n,now,scan,*,finite_clearance=False,request=5.,measured=.03):
    n.clock_s=1000.+now;n.safety_rx=now
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
        measured_curvature=measured,emergency=False,emergency_latched=False,
        safe_speed_limit_mps=30/3.6,reason='CLEAR',clearance_m=5. if finite_clearance else None)
    return PathTracker.corner_speed_limit(n,request,gentle_curve(),np.array([0.,0.,.00625,2.]),0.,now,scan)


def test_gentle_following_curve_can_recover_speed_without_declaring_straight():
    n=armed()
    values=[ramp_observed(n,t,i) for i,t in enumerate((.1,.2,.3,.41,.51,.61,.71),1)]
    assert values[:3]==[2.]*3 and 2.<values[-1]<3.
    assert all(0.<=b-a<=.111 for a,b in zip(values[3:],values[4:]))
    assert n.corner_hold_context['ramp_ready']
    assert not n.corner_hold_context['release_ready']
    assert n.corner_hold.status['state']=='TURN_RAMP'


def test_finite_braking_clearance_cannot_unlock_corner_ceiling():
    n=armed()
    assert [ramp_observed(n,t,i,finite_clearance=True)for i,t in enumerate((.1,.2,.41,.51),1)]==[2.]*4
    assert not n.corner_hold_context['ramp_ready']


def test_current_curvature_limits_recovery_even_with_a_clear_guardian():
    n=armed()
    values=[ramp_observed(n,t,i,request=8.,measured=.15)for i,t in enumerate(np.arange(.1,2.,.1),1)]
    assert max(values)<=math.sqrt(1.5/.15)+1e-6


def test_actual_overspeed_cannot_confirm_a_new_increase():
    n=armed()
    for i,t in enumerate((.1,.2,.41,.51),1):
        assert ramp_observed(n,t,i,measured=1.)<=math.sqrt(1.5)
        assert not n.corner_hold_context['ramp_ready']


def test_unavailable_forward_geometry_does_not_store_a_zero_episode_ceiling():
    n=armed();path=straight();path.progress=100.
    before=n.corner_hold.status
    with pytest.raises(ValueError,match='Corner preview geometry unavailable'):
        observed(n,.1,1,path=path)
    assert n.corner_hold.status==before and n.corner_hold.status['cap_mps']==2.


def test_upcoming_bend_limits_reacceleration_without_replacing_distance_braking_profile():
    n=adapter();n.clock_s=1000.1;n.safety_rx=.1
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=1000.1,state_stamp_s=1000.1,
        measured_curvature=0.,emergency=False,emergency_latched=False,
        safe_speed_limit_mps=30/3.6,reason='CLEAR',clearance_m=None)
    original=upcoming_minor_bend()
    # Shift its curve from 4m to 8m ahead while retaining an exact straight entry.
    xy=np.vstack([np.column_stack([np.arange(0.,4.,.25),np.zeros(16)]),original.xy+[4.,0.]])
    value=PathTracker.corner_speed_limit(n,4.8,polyline(xy),np.array([0.,0.,0.,3.]),0.,.1,1)
    assert n.corner_hold_context['curvature_limit_mps']<4.8
    assert value==4.8
    assert not n.corner_hold_context['ramp_ready']


def test_future_ceiling_below_held_floor_blocks_increase_without_a_new_forced_drop():
    n=adapter();n.corner_hold.update(6.,0.,0,True,False)
    value=ramp_observed(n,.1,1,request=7.,measured=0.)
    assert n.corner_hold_context['curvature_limit_mps']<6.
    assert value==6. and not n.corner_hold_context['ramp_ready']
    # Current measured turning, unlike a future peak, is an immediate limit.
    value=ramp_observed(n,.2,2,request=7.,measured=.15)
    assert value==pytest.approx(math.sqrt(1.5/.15))


def finite_recovery_adapter():
    n=adapter();n.corner_finite_clearance_recovery_enabled=True;n.corner_recovery_reaction=.35
    n.corner_hold.update(1.18,0.,0,True,False)
    return n


def finite_observed(n,now,scan,*,hard_limit=2.18,age=.25,clearance=5.,request=1.45,
                    speed=1.2,fault=None,reason='FOLLOWING_DISTANCE_LIMIT'):
    n.clock_s=1000.+now;n.safety_rx=now
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
        measured_curvature=.03,emergency=False,emergency_latched=False,
        safe_speed_limit_mps=hard_limit,reason=reason,clearance_m=clearance)
    if age is not None:n.safety_status['sensor_age_s']=age
    if fault=='receive':n.safety_rx-=1.
    elif fault=='stamp':n.safety_status['stamp_s']-=1.
    elif fault=='future_stamp':n.safety_status['stamp_s']+=.1
    elif fault=='state_stamp':n.safety_status['state_stamp_s']-=1.
    elif fault=='map':n.safety_status['map_id']=2
    elif fault=='emergency':n.safety_status['emergency']=True
    elif fault=='latched':n.safety_status['emergency_latched']=True
    return PathTracker.corner_speed_limit(n,request,gentle_curve(),
        np.array([0.,0.,.00625,speed]),0.,now,scan)


def test_opt_in_finite_clearance_with_reaction_headroom_recovers_requested_speed():
    n=finite_recovery_adapter()
    values=[finite_observed(n,t,i)for i,t in enumerate((.1,.2,.41,.51,.61),1)]
    assert values[:2]==[1.18]*2
    assert values[-1]==pytest.approx(1.45)
    assert all(1.18<=v<=1.45 for v in values)
    assert n.corner_hold_context['finite_clearance_recovery']
    assert n.corner_hold_context['finite_clearance_reserve_s']==pytest.approx(.6)
    assert n.corner_hold_context['finite_clearance_headroom_mps']==pytest.approx(1.58)
    assert n.safety_status['safe_speed_limit_mps']==2.18
    assert not n.safety_status['emergency'] and not n.safety_status['emergency_latched']


def test_finite_clearance_ramp_is_bounded_by_hard_limit_minus_age_and_reaction():
    n=finite_recovery_adapter()
    values=[finite_observed(n,t,i,age=.5)for i,t in enumerate((.1,.2,.41,.51,.61,.71),1)]
    bound=2.18-1.*(.35+.5)
    assert values[-1]==pytest.approx(bound)
    assert all(v<=bound+1e-12 for v in values)
    assert n.corner_hold_context['ramp_limit_mps']==pytest.approx(bound)


def test_finite_recovery_is_disabled_by_default_despite_ample_headroom():
    n=finite_recovery_adapter();del n.corner_finite_clearance_recovery_enabled
    assert [finite_observed(n,t,i)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert not n.corner_hold_context['finite_clearance_recovery']
    assert not n.corner_hold_context['ramp_ready']


def test_insufficient_finite_headroom_does_not_increase_or_force_a_new_drop():
    n=finite_recovery_adapter()
    assert [finite_observed(n,t,i,hard_limit=1.6)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert n.corner_hold_context['finite_clearance_headroom_mps']==pytest.approx(1.)
    assert not n.corner_hold_context['ramp_ready']


@pytest.mark.parametrize('age',[None,-.01,.500001,float('nan'),float('inf'),True])
def test_missing_stale_or_invalid_sensor_age_cannot_authorize_finite_rise(age):
    n=finite_recovery_adapter()
    assert [finite_observed(n,t,i,age=age)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert not n.corner_hold_context['finite_clearance_recovery']
    assert not n.corner_hold_context['ramp_ready']


@pytest.mark.parametrize('clearance',[None,0.,-.1,float('nan'),float('inf'),True])
def test_finite_clearance_evidence_must_be_positive_and_finite(clearance):
    n=finite_recovery_adapter()
    assert [finite_observed(n,t,i,clearance=clearance)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert not n.corner_hold_context['finite_clearance_recovery']


@pytest.mark.parametrize('fault',['receive','stamp','future_stamp','state_stamp','map','emergency','latched'])
def test_finite_rise_preserves_all_current_feedback_identity_and_emergency_gates(fault):
    n=finite_recovery_adapter()
    assert [finite_observed(n,t,i,fault=fault)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert not n.corner_hold_context['ramp_ready']


def test_actual_overspeed_relative_to_finite_recovery_bound_denies_rise():
    n=finite_recovery_adapter()
    assert [finite_observed(n,t,i,speed=1.8)for i,t in enumerate((.1,.2,.41,.51),1)]==[1.18]*4
    assert not n.corner_hold_context['ramp_ready']


def test_finite_recovery_confirmation_stops_when_sensor_age_disappears():
    n=finite_recovery_adapter()
    finite_observed(n,.1,1);finite_observed(n,.2,2)
    assert finite_observed(n,.41,3,age=None)==1.18
    assert finite_observed(n,.5,4)==1.18
    assert finite_observed(n,.7,5)==1.18
    assert finite_observed(n,.81,6)>1.18


def test_real_tracker_default_finite_recovery_is_off_and_reaction_default_is_shared(tracker):
    assert tracker.corner_finite_clearance_recovery_enabled is False
    assert tracker.corner_recovery_reaction==.35


def test_finite_bound_uses_configured_reaction_and_corner_rise_rate():
    n=finite_recovery_adapter();n.corner_recovery_reaction=.4
    n.corner_hold=CornerSpeedHold(increase_rate_mps2=.5);n.corner_hold.update(1.18,0.,0,True,False)
    values=[finite_observed(n,float(t),i,hard_limit=2.,age=.2,request=1.9)
        for i,t in enumerate(np.arange(.1,2.01,.1),1)]
    bound=2.-.5*(.4+.2)
    assert n.corner_hold_context['finite_clearance_headroom_mps']==pytest.approx(bound)
    assert max(values)<=bound+1e-12
    assert values[-1]==pytest.approx(bound)
