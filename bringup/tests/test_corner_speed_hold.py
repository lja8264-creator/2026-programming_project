"""Corner hold tests have no ROS, actuator model or emergency authority."""
import json

import pytest

from morai_navigation.corner_speed_hold import CornerSpeedHold


def test_no_corner_episode_preserves_clear_straight_requests():
    hold=CornerSpeedHold()
    for i,v in enumerate([30/3.6,4.,6.,2.,30/3.6]):
        assert hold.update(v,i*.1,i,False,False)==v
    assert hold.status['state']=='IDLE'


def test_recorded_mid_corner_cap_rise_is_frozen_to_episode_minimum():
    hold=CornerSpeedHold()
    values=[3.523983,3.818456,3.826,3.741493,3.655377,2.514892,3.283669]
    actual=[hold.update(v,i*.1,i,True,False) for i,v in enumerate(values)]
    assert actual==[3.523983]*5+[2.514892]*2
    assert all(0<=a<=v for a,v in zip(actual,values))
    json.dumps(hold.status,allow_nan=False)


def test_missing_optional_feedback_and_false_turning_do_not_end_corner():
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,False)
    for i in range(1,20):assert hold.update(30/3.6,i*.1,i,False,False)==3.
    assert hold.status['reason']=='WAIT_RELEASE_EVIDENCE'


def test_release_requires_both_elapsed_window_and_three_distinct_observations():
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,False)
    assert hold.update(6.,.1,1,False,True)==3.
    assert hold.update(6.,.2,2,False,True)==3.
    assert hold.update(6.,.3,3,False,True)==3.
    assert hold.update(5.,.41,4,False,True)==5.  # Release CURRENT request.
    assert hold.status['reason']=='RELEASE_CONFIRMED'
    assert hold.update(8.,.5,5,False,False)==8.


def test_two_distinct_scans_are_insufficient_even_after_enough_time():
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,False)
    hold.update(6.,.1,1,False,True)
    assert hold.update(6.,.3,2,False,True)==3.
    assert hold.update(6.,.41,2,False,True)==3.
    assert hold.update(6.,.5,3,False,True)==6.


def test_duplicate_callbacks_cannot_count_or_release_and_turn_evidence_wins_conflict():
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,True)
    assert hold.status['reason']=='TURNING'
    hold.update(6.,.1,1,False,True);hold.update(6.,.2,2,False,True);hold.update(6.,.3,3,False,True)
    for t in [.4,.5,.6]:assert hold.update(6.,t,3,False,True)==3.
    assert hold.update(6.,.7,4,False,True)==6.


@pytest.mark.parametrize('interruption',['release_false','turn_again','stale_scan','backward_clock','gap'])
def test_confirmation_interruption_requires_a_new_continuous_window(interruption):
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,False)
    hold.update(6.,.1,1,False,True);hold.update(6.,.2,2,False,True)
    if interruption=='release_false':assert hold.update(6.,.3,3,False,False)==3.
    elif interruption=='turn_again':assert hold.update(6.,.3,3,True,True)==3.
    elif interruption=='stale_scan':assert hold.update(6.,.3,0,False,True)==3.
    elif interruption=='backward_clock':assert hold.update(6.,.05,3,False,True)==3.
    else:
        assert hold.update(6.,1.,3,False,True)==3.
        assert hold.status['confirmation_restarted']
    start=1.1 if interruption=='gap' else .4
    assert hold.update(6.,start,4,False,True)==3.
    # A gap callback itself starts the new window and supplies one scan.
    mid=start+.1 if interruption=='gap' else start+.2
    assert hold.update(6.,mid,5,False,True)==3.
    assert hold.update(6.,start+.31,6,False,True)==6.


def test_decreases_including_explicit_zero_apply_immediately():
    hold=CornerSpeedHold();hold.update(3.,0.,0,True,False)
    assert hold.update(2.,.1,1,True,False)==2.
    assert hold.update(0.,.2,2,True,False)==0.
    assert hold.update(2.,.3,3,False,False)==0.


def test_reset_clears_mission_cap_and_source_history_and_status_is_not_mutable():
    hold=CornerSpeedHold();hold.update(2.,10.,100,True,False)
    status=hold.status;status['cap_mps']=100.
    assert hold.status['cap_mps']==2.
    hold.reset()
    assert hold.update(8.,0.,1,False,False)==8.


@pytest.mark.parametrize('field,bad',[
    ('requested',-1),('requested',float('nan')),('requested',float('inf')),('requested',True),
    ('now',float('nan')),('now',float('inf')),('now',None),
    ('scan',None),('scan',-1),('scan',float('nan')),('scan',(1,-1)),('scan',(1,10**9)),
    ('turning',1),('release',None)])
def test_invalid_inputs_raise_without_discarding_the_corner_ceiling(field,bad):
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    hold.update(4.,.1,1,False,True)
    values=dict(requested=4.,now=.2,scan=2,turning=False,release=True);values[field]=bad
    with pytest.raises(ValueError):hold.update(values['requested'],values['now'],values['scan'],values['turning'],values['release'])
    assert hold.status['cap_mps']==2.
    assert hold.update(4.,.3,3,False,True)==2.


def test_ros_timestamp_tuple_keys_and_second_corner_episode():
    hold=CornerSpeedHold();hold.update(2.,0.,(10,0),True,False)
    hold.update(4.,.1,(10,100),False,True);hold.update(4.,.3,(10,200),False,True)
    assert hold.update(4.,.41,(10,300),False,True)==4.
    assert hold.update(3.,.5,(10,400),True,False)==3.
    assert hold.update(5.,.6,(10,500),True,False)==3.


@pytest.mark.parametrize('kwargs',[dict(clear_s=-1),dict(clear_s=float('nan')),dict(minimum_scans=0),dict(minimum_scans=True)])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):CornerSpeedHold(**kwargs)


def test_fresh_independent_ramp_evidence_unsticks_gentle_bend_without_full_release():
    hold=CornerSpeedHold(increase_rate_mps2=1.)
    floor=1.229062288629179
    assert hold.update(floor,0.,0,True,False)==floor
    previous=floor;previous_time=0.
    for i in range(1,61):
        now=i*.1
        # A gentle continuing curve never meets the strict straight-release
        # condition, but the adapter independently authorizes safe increases.
        actual=hold.update(6.,now,i,True,False,ramp_ready=True)
        assert floor<=actual<=6.
        assert actual-previous<=now-previous_time+1e-12
        if now<.4:assert actual==floor
        previous=actual;previous_time=now
    assert actual==6. and hold.status['state']=='TURN_RAMP'
    assert hold.status['reason']=='BOUNDED_SAFE_RAMP'


def test_duplicate_scan_does_not_ramp_but_does_not_halve_the_configured_fresh_scan_rate():
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3),(.41,4)]:
        cap=hold.update(6.,t,k,True,False,ramp_ready=True)
    assert cap==pytest.approx(2.11)
    assert hold.update(6.,.46,4,True,False,ramp_ready=True)==cap
    assert hold.update(6.,.51,5,True,False,ramp_ready=True)==pytest.approx(cap+.1)


def test_ramp_gate_loss_stops_increase_and_needs_a_new_confirmation():
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3),(.41,4)]:
        cap=hold.update(6.,t,k,True,False,ramp_ready=True)
    assert hold.update(6.,.5,5,False,False,ramp_ready=False)==cap
    assert hold.update(6.,.6,6,True,False,ramp_ready=True)==cap
    assert hold.update(6.,.8,7,True,False,ramp_ready=True)==cap
    assert hold.update(6.,.91,8,True,False,ramp_ready=True)==pytest.approx(cap+.11)


def test_hazard_decrease_is_immediate_and_discards_prior_ramp_confirmation():
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3),(.41,4)]:
        hold.update(6.,t,k,True,False,ramp_ready=True)
    assert hold.update(1.,.5,5,True,False,ramp_ready=True)==1.
    assert hold.update(6.,.6,6,True,False,ramp_ready=True)==1.
    assert hold.update(6.,.7,7,True,False,ramp_ready=True)==1.
    assert hold.update(6.,.81,8,True,False,ramp_ready=True)==pytest.approx(1.11)


@pytest.mark.parametrize('interruption',['gap','backward','stale_scan'])
def test_ramp_clock_or_source_interruption_cannot_accumulate_a_speed_jump(interruption):
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3),(.41,4)]:
        cap=hold.update(6.,t,k,True,False,ramp_ready=True)
    if interruption=='gap':
        assert hold.update(6.,2.,5,True,False,ramp_ready=True)==cap
        timeline=[(2.1,6),(2.2,7),(2.31,8)]
    elif interruption=='backward':
        assert hold.update(6.,.2,5,True,False,ramp_ready=True)==cap
        timeline=[(.5,6),(.7,7),(.81,8)]
    else:
        assert hold.update(6.,.5,1,True,False,ramp_ready=True)==cap
        timeline=[(.6,6),(.8,7),(.91,8)]
    for t,k in timeline[:-1]:assert hold.update(6.,t,k,True,False,ramp_ready=True)==cap
    assert hold.update(6.,*timeline[-1],True,False,ramp_ready=True)==pytest.approx(cap+.11)


def test_ramp_obeys_custom_rate_and_never_exceeds_current_requested_cap():
    hold=CornerSpeedHold(increase_rate_mps2=.5);hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3)]:hold.update(8.,t,k,True,False,ramp_ready=True)
    assert hold.update(2.03,.41,4,True,False,ramp_ready=True)==2.03
    assert hold.update(8.,.51,5,True,False,ramp_ready=True)==pytest.approx(2.08)


def test_full_straight_release_confirmation_is_separate_from_ramp_permission():
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    for t,k in[(.1,1),(.2,2),(.3,3),(.41,4)]:
        cap=hold.update(8.,t,k,True,False,ramp_ready=True)
    assert hold.update(8.,.5,5,False,True,ramp_ready=True)==cap
    assert hold.update(8.,.7,6,False,True,ramp_ready=True)==cap
    assert hold.update(8.,.81,7,False,True,ramp_ready=True)==8.
    assert hold.status['reason']=='RELEASE_CONFIRMED'


@pytest.mark.parametrize('bad',[None,1,'yes'])
def test_ramp_flag_requires_boolean_evidence(bad):
    hold=CornerSpeedHold();hold.update(2.,0.,0,True,False)
    with pytest.raises(ValueError):hold.update(6.,.1,1,True,False,ramp_ready=bad)
    assert hold.status['cap_mps']==2.


@pytest.mark.parametrize('bad',[0.,-1.,float('nan'),float('inf'),True,None])
def test_increase_rate_must_be_positive_finite(bad):
    with pytest.raises(ValueError):CornerSpeedHold(increase_rate_mps2=bad)
