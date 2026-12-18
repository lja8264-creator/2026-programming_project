"""Local bend speed and recovery must not pin cruise to a passed tight corner."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
from morai_navigation.curve_speed_preview import curve_speed_preview
from morai_navigation.corner_speed_hold import CornerSpeedHold
from morai_navigation.path_tracker import PathTracker
from test_angle_corner_speed import settings
from test_corner_hold_adapter import adapter,polyline


def connected_bend():
    ds=.2;s=np.arange(0.,145.,ds)
    curvature=np.where(s<120.,.004,.12)
    yaw=np.cumsum(curvature)*ds
    xy=np.c_[np.cumsum(np.cos(yaw))*ds,np.cumsum(np.sin(yaw))*ds]
    return xy,yaw,s


def test_distant_tight_piece_does_not_assign_its_speed_to_whole_gentle_curve():
    xy,yaw,s=connected_bend();cfg=settings();cruise=60/3.6
    far=curve_speed_preview(xy,[*xy[0],yaw[0],cruise],cruise,cfg)
    index=np.searchsorted(s,120.)
    entry=curve_speed_preview(xy,[*xy[index],yaw[index],6.],cruise,cfg)
    assert far['bend_detected'] and far['limit_mps']*3.6>59.
    assert entry['tight_corner_limit_applied'] and 15.<entry['limit_mps']*3.6<25.
    assert far['bend_target_mps']*3.6==pytest.approx(60.)


def episode(error=.1):
    n=adapter();n.speed=60.;n.corner_angle_speed_profile=True;n.corner_hold=CornerSpeedHold(.2,2,2.)
    n.corner_hold.update(8.,0.,0,True,False)
    angle=np.arange(0.,.7001,.002);path=polyline(np.c_[100*np.sin(angle),100*(1-np.cos(angle))]);path.cross_track=error
    return n,path


def tick(n,path,t,scan,request=60/3.6):
    n.clock_s=1000.+t;n.safety_rx=t
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
        measured_curvature=.01,reason='DISABLED',emergency=False,emergency_latched=False,safe_speed_limit_mps=60/3.6)
    steer=math.atan(.01*2.7)/math.radians(36.25)
    return PathTracker.corner_speed_limit(n,request,path,np.array([0.,0.,0.,8.]),steer,t,scan)


def test_previous_corner_cap_rises_through_a_stable_mild_bend_without_guard_clearance():
    n,path=episode();values=[tick(n,path,.1*i,i)for i in range(1,56)]
    assert values[0]==8. and values[-1]>16.
    assert max(np.diff(values))<=.2+1e-8 and max(values)<=60/3.6
    assert n.corner_hold_context['checked_profile_recovery']


def test_do_not_accelerate_during_unsettled_corner_exit():
    n,path=episode(error=.5)
    assert [tick(n,path,.1*i,i)for i in range(1,12)]==[8.]*11
    assert not n.corner_hold_context['checked_profile_recovery']


def test_new_lower_speed_constraint_still_takes_effect_immediately():
    n,path=episode();tick(n,path,.1,1)
    assert tick(n,path,.2,2,request=4.)==4.


def test_straight_exit_does_not_release_before_lateral_error_settles():
    from test_corner_hold_adapter import straight
    n,_=episode();path=straight();path.cross_track=.5
    values=[]
    for scan,t in enumerate([.1,.2,.41],1):
        n.clock_s=1000.+t;n.safety_rx=t
        n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
            measured_curvature=0.,reason='DISABLED',emergency=False,emergency_latched=False,safe_speed_limit_mps=60/3.6)
        values.append(PathTracker.corner_speed_limit(n,60/3.6,path,np.array([0.,0.,0.,8.]),0.,t,scan))
    assert values==[8.]*3 and not n.corner_hold_context['release_ready']
