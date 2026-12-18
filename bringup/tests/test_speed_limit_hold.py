"""Speed-ceiling hysteresis adds no geometry or vehicle-control authority."""
import math

import pytest

from morai_navigation.speed_limit_hold import SpeedLimitHold


def test_clear_straight_initial_cruise_is_unchanged():
    hold=SpeedLimitHold()
    for i in range(20):assert hold.update(30/3.6,i*.05,(100,i*5000000))==30/3.6


def test_recorded_corner_cap_dip_does_not_immediately_reaccelerate():
    hold=SpeedLimitHold();assert hold.update(4.,0.,0)==4.
    sequence=[(3.44684,1.,10),(3.590,1.10,11),(3.693,1.20,12),(3.808,1.31,13),
              (3.679,1.41,14),(3.638,1.50,15),(3.632,1.60,16)]
    got=[hold.update(v,t,s) for v,t,s in sequence]
    assert got[:4]==[3.44684]*4
    assert got[4]==3.590  # Minimum across the higher requests, never latest max.
    assert all(0<actual<=desired for actual,(desired,_,_) in zip(got,sequence))


def test_immediate_hazard_decrease_interrupts_increase_confirmation():
    hold=SpeedLimitHold();hold.update(4.,0.,0)
    hold.update(5.,.1,1);hold.update(5.,.2,2)
    assert hold.update(2.,.3,3)==2.
    assert hold.update(5.,.4,4)==2.
    assert hold.update(5.,.6,5)==2.
    assert hold.update(5.,.71,6)==5.


def test_release_uses_minimum_of_all_higher_requests_including_duplicates():
    hold=SpeedLimitHold();hold.update(2.,0.,0)
    assert hold.update(5.,.1,1)==2.
    assert hold.update(3.,.2,1)==2.
    assert hold.update(4.,.3,2)==2.
    assert hold.update(4.,.41,3)==3.


def test_duplicate_callbacks_cannot_count_or_release_a_ceiling():
    hold=SpeedLimitHold();hold.update(2.,0.,0)
    hold.update(4.,.1,1);hold.update(4.,.2,2);hold.update(4.,.3,3)
    for t in [.4,.5,.6]:assert hold.update(4.,t,3)==2.
    assert hold.update(4.,.7,4)==4.


@pytest.mark.parametrize('badscan',[None,-1,float('nan'),float('inf'),True,(1,-1),(1,10**9),('1',1),(1,1,1)])
def test_missing_invalid_source_stamp_resets_pending_but_preserves_ceiling(badscan):
    hold=SpeedLimitHold();hold.update(2.,0.,0)
    hold.update(4.,.1,1);hold.update(4.,.2,2)
    assert hold.update(4.,.31,badscan)==2.
    assert hold.update(4.,.4,3)==2.
    assert hold.update(4.,.6,4)==2.
    assert hold.update(4.,.71,5)==4.


def test_old_source_scan_does_not_restart_count_as_if_new():
    hold=SpeedLimitHold();hold.update(2.,0.,10)
    hold.update(4.,.1,11);hold.update(4.,.2,12)
    assert hold.update(4.,.31,9)==2.
    assert hold.update(4.,.4,12)==2.  # Duplicate highest source is still not fresh.
    assert hold.update(4.,.5,13)==2.
    assert hold.update(4.,.6,14)==2.
    assert hold.update(4.,.71,15)==4.


@pytest.mark.parametrize('interruption',['gap','backward','nan','inf'])
def test_clock_discontinuity_cannot_release_old_pending_increase(interruption):
    hold=SpeedLimitHold();hold.update(2.,0.,0)
    hold.update(4.,.1,1);hold.update(4.,.2,2)
    t={'gap':1.,'backward':.05,'nan':float('nan'),'inf':float('inf')}[interruption]
    assert hold.update(4.,t,3)==2.
    start=1.1 if interruption=='gap' else .4
    assert hold.update(4.,start,4)==2.
    assert hold.update(4.,start+(.1 if interruption=='gap' else .2),5)==2.
    assert hold.update(4.,start+.31,6)==4.


def test_interrupted_and_reset_have_different_mission_semantics():
    hold=SpeedLimitHold();hold.update(2.,0.,10);hold.update(4.,.1,11)
    hold.interrupted()
    assert hold.update(4.,.2,12)==2.
    assert hold.update(4.,.4,13)==2.
    hold.reset()
    assert hold.update(30/3.6,.0,1)==30/3.6


def test_zero_is_only_produced_if_it_was_an_explicit_valid_ceiling():
    hold=SpeedLimitHold();assert hold.update(.1,0.,0)==.1
    assert hold.update(0.,.1,1)==0.
    assert hold.update(2.,.2,2)==0.
    assert hold.update(2.,.4,3)==0.
    assert hold.update(2.,.51,4)==2.


def test_decrease_applies_even_with_bad_clock_or_source_and_bad_request_raises():
    hold=SpeedLimitHold();hold.update(3.,0.,0)
    assert hold.update(1.,float('nan'),None)==1.
    for bad in [-1,float('nan'),float('inf'),True,None]:
        with pytest.raises(ValueError):hold.update(bad,.1,1)
    assert hold.held_mps==1.


@pytest.mark.parametrize('kwargs',[dict(clear_s=-1),dict(clear_s=float('nan')),dict(minimum_scans=0),dict(minimum_scans=True)])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):SpeedLimitHold(**kwargs)
