"""Stop-line behavior must preserve stop authority across vision gaps."""
import math
import pytest
from morai_navigation.traffic_light_fsm import TrafficLightFSM
from morai_navigation.traffic_constraint import traffic_constraint_limit


def test_red_approach_has_distance_based_braking_and_stops_before_bumper_crosses():
    f=TrafficLightFSM();f.set_target('line1');f.observe('STOP',10.,10.)
    far=f.update(80.,10.,10.,50/3.6);near=f.update(20.,5.,10.1,50/3.6)
    assert 0<near['speed_limit_mps']<far['speed_limit_mps']<50/3.6
    stop=f.update(4.5,0.,10.2,50/3.6)
    assert stop['state']=='STOPPED_RED' and stop['stop'] and stop['speed_limit_mps']==0.


def test_lost_or_stale_red_never_resumes_at_stop_line():
    f=TrafficLightFSM();f.set_target('line1');f.observe('STOP',10.,10.)
    assert f.update(4.5,0.,11.,14.)['speed_limit_mps']==0.
    f.observe('UNKNOWN',11.1,11.1)
    assert f.update(4.5,0.,11.1,14.)['speed_limit_mps']==0.


def test_distinct_green_frames_release_without_disarming_mission():
    f=TrafficLightFSM();f.set_target('line1');f.observe('STOP',10.,10.)
    f.observe('GO',10.1,10.1)
    for _ in range(5):f.observe('GO',10.1,10.4)
    assert f.update(4.5,0.,10.4,14.)['speed_limit_mps']==0.
    f.observe('GO',10.3,10.3)
    assert f.update(4.5,0.,10.3,14.)['state']=='PROCEED'
    f.observe('STOP',10.4,10.4)
    assert f.update(4.5,0.,10.4,14.)['speed_limit_mps']==0.


def test_green_expiry_and_next_stop_line_require_new_evidence():
    f=TrafficLightFSM();f.set_target('one');f.observe('GO',10.,10.);f.observe('GO',10.2,10.2)
    assert f.update(10.,1.,11.,14.)['state']=='APPROACH_UNKNOWN'
    f.set_target('two')
    assert not f.green_ready and f.color=='UNKNOWN'


def test_green_entered_intersection_does_not_stop_on_later_loss():
    f=TrafficLightFSM();f.set_target('one');f.observe('GO',10.,10.);f.observe('GO',10.2,10.2)
    assert f.update(3.4,3.,10.2,14.)['state']=='CROSSING'
    f.observe('UNKNOWN',10.3,10.3)
    assert f.update(-2.,3.,11.,14.)['state']=='CROSSING'


def test_late_red_reports_overrun_and_never_grants_crossing():
    f=TrafficLightFSM();f.set_target('one');f.observe('STOP',10.,10.)
    r=f.update(2.,10.,10.,14.)
    assert r['late_braking'] and r['speed_limit_mps']==0. and r['state']!='CROSSING'


def test_unknown_signal_is_anticipated_but_does_not_slow_far_route():
    f=TrafficLightFSM();f.set_target('one')
    assert f.update(200.,10.,10.,14.)['state']=='CRUISE'
    assert f.update(30.,10.,10.,14.)['speed_limit_mps']<14.


def payload():
    return dict(stamp=10.,state_stamp=10.,route_stamp=[1,0],map_id=1,frame_id='map',input_valid=True,
        stop=True,speed_limit_mps=0.,state='STOPPED_RED')

@pytest.mark.parametrize('fault',['route','map','frame','stale','future','invalid','nan','bool','missing','stop_conflict'])
def test_bad_traffic_constraint_never_grants_speed(fault):
    p=payload()
    if fault=='route':p['route_stamp']=[2,0]
    if fault=='map':p['map_id']=2
    if fault=='frame':p['frame_id']='other'
    if fault=='stale':p['stamp']=9.
    if fault=='future':p['stamp']=11.
    if fault=='invalid':p['input_valid']=False
    if fault=='nan':p['speed_limit_mps']=float('nan')
    if fault=='bool':p['speed_limit_mps']=True
    if fault=='missing':p=None
    if fault=='stop_conflict':p['speed_limit_mps']=5.
    assert traffic_constraint_limit(p,10.,0.,[1,0],1,'map',14.)[0]==0.


def test_braking_profile_respects_response_and_deceleration_distance():
    f=TrafficLightFSM();f.set_target('line')
    for d in [5.,10.,30.,80.]:
        out=f.update(d,0.,10.,14.);v=out['speed_limit_mps']
        assert v*f.cfg.response_s+v*v/(2*f.cfg.deceleration_mps2)<=out['remaining_m']+1e-9


def test_closed_loop_fifty_kmh_approach_stops_at_line_and_holds_for_red():
    f=TrafficLightFSM();f.set_target('line');x=0.;v=50/3.6;dt=.02;line=130.;now=10.
    stopped=False
    for i in range(3000):
        if i%5==0:f.observe('STOP',now,now)
        out=f.update(line-x,v,now,50/3.6)
        # Isolated kinematic fixture: bounded speed response, no ROS output.
        accel=max(-2.,min(1.,3.*(out['speed_limit_mps']-v)))
        v=max(0.,v+accel*dt);x+=v*dt;now+=dt
        assert x+f.cfg.front_m<line
        if out['stop'] and v<.01:stopped=True;break
    assert stopped and .5<=line-x-f.cfg.front_m<=1.5
    stopped_x=x
    for i in range(50):
        now+=dt;f.observe('STOP',now,now)
        assert f.update(line-x,0.,now,50/3.6)['speed_limit_mps']==0.
    f.observe('GO',now+.02,now+.02);f.observe('GO',now+.22,now+.22)
    assert f.update(line-stopped_x,0.,now+.22,50/3.6)['state']=='PROCEED'
