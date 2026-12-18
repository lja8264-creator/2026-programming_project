import pytest
from morai_navigation.traffic_light_fsm import TrafficLightFSM,TrafficFsmSettings

def green():
    f=TrafficLightFSM(TrafficFsmSettings(deceleration_mps2=1.7,red_confirm_s=.12))
    f.set_target('ours');f.observe('GO',1.,1.);f.observe('GO',1.2,1.2)
    assert f.green_ready
    return f

def test_one_red_frame_then_green_does_not_slow_or_reconfirm():
    f=green();old=f.observed_at
    f.observe('STOP',1.25,1.25,debounce_red=True)
    assert f.observed_at==old
    assert f.update(120.,60/3.6,1.25,60/3.6)['speed_limit_mps']==60/3.6
    f.observe('GO',1.3,1.3)
    assert f.update(120.,60/3.6,1.3,60/3.6)['state']=='PROCEED'

def test_sustained_red_stops_and_duplicate_frame_cannot_confirm():
    f=green();f.observe('STOP',1.25,1.25,debounce_red=True)
    f.observe('STOP',1.25,1.3,debounce_red=True)
    assert f.pending_red_frames==1
    f.observe('STOP',1.38,1.38,debounce_red=True)
    assert f.color=='STOP' and not f.green_ready
    assert f.update(40.,8.,1.38,60/3.6)['state']=='APPROACH_RED'

def test_near_line_red_applies_immediately_with_stopping_room_check():
    f=green();f.observe('STOP',1.25,1.25,debounce_red=True)
    out=f.update(20.,10.,1.25,60/3.6)
    assert out['state']=='APPROACH_RED' and out['speed_limit_mps']<10.

def test_pending_red_deadline_applies_even_without_second_packet():
    f=green();f.observe('STOP',1.25,1.25,debounce_red=True)
    assert f.update(120.,60/3.6,1.38,60/3.6)['state']=='APPROACH_RED'

def test_yellow_initial_red_expired_green_and_target_change_are_not_debounced():
    f=green();f.observe('STOP',1.25,1.25) # Yellow has no debounce flag.
    assert f.color=='STOP'
    f=green();f.set_target('next');f.observe('STOP',1.25,1.25,debounce_red=True)
    assert f.color=='STOP'
    f=green();f.observe('STOP',1.8,1.8,debounce_red=True)
    assert f.color=='STOP'
