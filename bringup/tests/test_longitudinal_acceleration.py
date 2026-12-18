"""P-only demand tests; ideal plant simulation is not MORAI validation."""
import math

import pytest

from morai_vehicle_interface.longitudinal_control import acceleration_command


def test_signed_error_units_and_separate_acceleration_deceleration_bounds():
    assert acceleration_command(3.,2.,gain=.5)==.5
    assert acceleration_command(2.,3.,gain=.5)==-.5
    assert acceleration_command(30.,0.,max_accel=.8,max_decel=1.2)==.8
    assert acceleration_command(0.,30.,max_accel=.8,max_decel=1.2)==-1.2
    assert acceleration_command(3.,3.)==0.
    assert acceleration_command(0.,0.)==0.


@pytest.mark.parametrize('field',range(5))
@pytest.mark.parametrize('bad',[float('nan'),float('inf'),float('-inf'),None,'1',True])
def test_all_inputs_require_finite_real_numbers(field,bad):
    values=[3.,2.,1.,1.,1.];values[field]=bad
    with pytest.raises(ValueError):acceleration_command(*values)


@pytest.mark.parametrize('values',[
    [-.01,0.,1.,1.,1.],[0.,-.01,1.,1.,1.],
    [1.,0.,0.,1.,1.],[1.,0.,-1.,1.,1.],
    [1.,0.,1.,0.,1.],[1.,0.,1.,-1.,1.],
    [1.,0.,1.,1.,0.],[1.,0.,1.,1.,-1.]])
def test_invalid_speed_or_positive_parameter_contract(values):
    with pytest.raises(ValueError):acceleration_command(*values)


def test_no_integral_windup_or_old_demand_survives_a_changed_error():
    for _ in range(1000):assert acceleration_command(10.,0.)==1.
    assert acceleration_command(2.,2.)==0.
    assert acceleration_command(1.,2.)==-1.
    assert acceleration_command(2.,2.)==0.


@pytest.mark.parametrize('initial,target',[(0.,30/3.6),(30/3.6,3.),(0.,0.),(3.,0.)])
def test_ideal_acceleration_plant_step_is_monotone_bounded_and_has_no_overshoot(initial,target):
    # v[k+1]=v[k]+a[k]*dt is a deliberately ideal plant with no actuator
    # delay. This tests the P law's arithmetic, not actual simulator dynamics.
    v=initial;dt=.05;direction=1 if target>initial else -1
    for _ in range(1200):
        demand=acceleration_command(target,v,gain=1.,max_accel=.8,max_decel=1.)
        assert -1.<=demand<=.8
        new=v+demand*dt
        assert new>=0.
        assert min(v,target)-1e-12<=new<=max(v,target)+1e-12
        assert direction*(new-v)>=-1e-12
        v=new
    assert v==pytest.approx(target,abs=1e-9)


def test_ideal_start_slow_down_and_restart_do_not_retain_previous_phase_state():
    v=0.
    for target in [30/3.6,2.5,0.,2.5]:
        for _ in range(1000):v+=.05*acceleration_command(target,v)
        assert v==pytest.approx(target,abs=1e-9)
        assert abs(acceleration_command(target,v))<1e-9


def test_finite_extreme_inputs_remain_bounded_without_packet_side_effects():
    assert acceleration_command(1e308,0.,gain=1e308,max_accel=.7)==.7
    assert acceleration_command(0.,1e308,gain=1e308,max_decel=.9)==-.9
