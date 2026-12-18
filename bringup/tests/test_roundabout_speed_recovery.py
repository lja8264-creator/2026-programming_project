"""A sub-0.5m/s retained corner cap must have a bounded checked way out."""
import math
import numpy as np
import pytest
from morai_navigation.corner_speed_hold import CornerSpeedHold
from morai_navigation.path_tracker import PathTracker
from test_corner_hold_adapter import adapter,polyline


def roundabout():
    theta=np.arange(0.,1.65,.005)
    p=polyline(np.c_[8*np.sin(theta),8*(1-np.cos(theta))]);p.cross_track=.044
    return p


def update(n,path,t,scan,speed,*,sent_fresh=True):
    k=.03257;n.clock_s=1000.+t;n.safety_rx=t
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
        measured_curvature=0. if speed<=.5 else k,reason='DISABLED',emergency=False,
        emergency_latched=False,safe_speed_limit_mps=60/3.6,sent_curvature=k,
        sent_stamp_s=n.clock_s if sent_fresh else n.clock_s-1.)
    steer=math.atan(k*2.7)/math.radians(36.25)
    return PathTracker.corner_speed_limit(n,6.126,path,np.array([0.,0.,0.,speed]),steer,t,scan)


def setup():
    n=adapter();n.speed=60.;n.corner_angle_speed_profile=True;n.corner_low_speed_ramp_enabled=True
    n.corner_hold=CornerSpeedHold(.2,2,2.);n.corner_hold.update(.191,0.,0,True,False)
    return n,roundabout()


def test_recorded_roundabout_crawl_recovers_with_fresh_sent_steering_then_real_motion():
    n,path=setup();speed=.207;values=[]
    for i in range(1,56):
        value=update(n,path,i*.1,i,speed);values.append(value)
        if speed<=.5:assert value<=.75
        speed+=np.clip(value-speed,-.2,.2)
    assert values[0]==pytest.approx(.191) and values[-1]>5.5 and speed>5.
    assert max(np.diff(values))<=.2+1e-8
    assert n.corner_hold_context['future_path_max_curvature']>.1


def test_stale_sent_steering_cannot_start_the_probe():
    n,path=setup()
    assert [update(n,path,i*.1,i,.207,sent_fresh=False)for i in range(1,12)]==[.191]*11


def test_off_path_vehicle_cannot_probe_out_of_crawl():
    n,path=setup();path.cross_track=.5
    assert [update(n,path,i*.1,i,.207)for i in range(1,12)]==[.191]*11
