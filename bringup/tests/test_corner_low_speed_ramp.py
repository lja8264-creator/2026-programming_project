"""A tiny corner ceiling must not require >0.5m/s motion to become movable."""
import math
import numpy as np
import pytest
from morai_navigation.path_tracker import PathTracker
from test_corner_hold_adapter import adapter,upcoming_minor_bend


def run(fault=None):
    n=adapter();n.corner_low_speed_ramp_enabled=True;n.corner_finite_clearance_recovery_enabled=True
    n.corner_recovery_reaction=.35;n.corner_hold.update(.039,0.,0,True,False)
    path=upcoming_minor_bend();steer=.2;k=math.tan(steer*math.radians(36.25))/2.7
    speed=.05;values=[]
    for scan,t in enumerate(np.arange(.1,1.51,.1),1):
        n.clock_s=1000.+float(t);n.safety_rx=float(t)
        n.safety_status=dict(input_valid=True,map_id=1,stamp_s=n.clock_s,state_stamp_s=n.clock_s,
            measured_curvature=0.,emergency=False,emergency_latched=False,reason='CLEAR',
            safe_speed_limit_mps=3.,clearance_m=6.,sensor_age_s=.2,sent_curvature=k,sent_stamp_s=n.clock_s)
        if fault=='stale_sent':n.safety_status['sent_stamp_s']-=1.
        if fault=='different_steer':n.safety_status['sent_curvature']+=.03
        if fault=='latched':n.safety_status['emergency_latched']=True
        if fault=='no_headroom':n.safety_status['safe_speed_limit_mps']=.2
        if fault=='disabled':n.corner_low_speed_ramp_enabled=False
        value=PathTracker.corner_speed_limit(n,2.8,path,np.array([0.,0.,0.,speed]),steer,float(t),scan)
        values.append(value);speed=min(value,speed+.1)
    return n,np.array(values)


def test_fresh_checked_low_speed_motion_recovers_with_a_bounded_ramp():
    n,values=run()
    assert values[:3].max()==pytest.approx(.039)
    assert values[-1]>.5
    assert np.diff(values).max()<=.101
    assert values.max()<=2.45
    assert n.corner_hold_context['turning']  # No fake straight/unwind release.


@pytest.mark.parametrize('fault',['stale_sent','different_steer','latched','no_headroom','disabled'])
def test_low_speed_recovery_never_uses_missing_steering_or_unsafe_feedback(fault):
    n,values=run(fault)
    assert values.max()<=.039+1e-9
    assert not n.corner_hold_context['low_speed_ramp']
