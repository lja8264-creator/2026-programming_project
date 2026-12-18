import pytest
from morai_vehicle_interface.longitudinal_control import SpeedPID


def test_saturation_does_not_wind_up_and_reduced_target_brakes():
    pid=SpeedPID()
    for i in range(200):assert pid.update(14,0,1+i*.05)==1
    assert pid.integral==0
    assert pid.update(4,8,11)==-2


def test_source_stamp_duplicate_does_not_integrate_or_differentiate():
    pid=SpeedPID();pid.update(5,4.5,1);pid.update(5,4.6,1.1)
    before=(pid.integral,pid.derivative)
    for _ in range(10):pid.update(5,4.6,1.1)
    assert (pid.integral,pid.derivative)==before
    pid.update(5,4.6,2)
    assert pid.integral==0 and pid.derivative==0


def test_drag_tracking_and_target_reduction_no_positive_demand():
    pid=SpeedPID();v=0;accel=0
    for i in range(1600):
        demand=pid.update(10,v,1+i*.05)
        accel+=(demand-accel)*.05/.15
        v=max(0,v+.05*(accel-.2))
    assert v==pytest.approx(10,abs=.03)
    assert pid.update(5,v,81)<=0
    assert pid.integral==0
    pid.reset();assert pid.last_stamp is None and pid.integral==0


def test_derivative_uses_measurement_not_target_step():
    pid=SpeedPID();pid.update(4,4,1);pid.update(6,4,1.1)
    assert pid.diagnostics['d']==0


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1])
def test_invalid_observation_clears_memory(bad):
    pid=SpeedPID();pid.update(2,1.8,1);pid.update(2,1.8,1.1)
    with pytest.raises(ValueError):pid.update(2,bad,1.2)
    assert pid.last_stamp is None


def test_acceleration_feedforward_uses_distinct_source_samples_and_keeps_output_bound():
    normal=SpeedPID(max_accel=2.)
    highway=SpeedPID(kp=1.8,max_accel=2.,acceleration_feedforward=True)
    normal.update(20.,20.,1.);highway.update(20.,20.,1.)
    a=highway.update(20.2,20.,1.05)
    assert a>normal.update(20.2,20.,1.05)
    before=(highway.integral,highway.target_acceleration)
    highway.update(20.2,20.,1.05)
    assert (highway.integral,highway.target_acceleration)==before
    assert highway.update(30.,20.,1.1)==2.
    assert highway.update(19.,20.,1.15)<=0.
    assert highway.target_acceleration==0.
    highway.reset();assert highway.target_acceleration==0.


def test_acceleration_feedforward_is_removed_when_highway_mode_ends():
    pid=SpeedPID(max_accel=2.,acceleration_feedforward=True)
    pid.update(20.,20.,1.);pid.update(20.2,20.,1.05)
    assert pid.target_acceleration>0.
    pid.acceleration_feedforward=False;pid.update(20.4,20.,1.1)
    assert pid.target_acceleration==0.
    assert pid.diagnostics['acceleration_feedforward']==0.
