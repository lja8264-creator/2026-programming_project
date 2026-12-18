"""A crossing object must be checked at the commanded 30km/h arrival time."""
from dataclasses import replace
import numpy as np
from morai_common.collision import collides,trajectory_collides
from morai_common.safety import arrival_times
from morai_navigation.lattice_core import LatticeConfig


def crossing(target):
    station=np.linspace(0.,35.,141);yaw=station/10.
    xy=np.c_[10*np.sin(yaw),10*(1-np.cos(yaw))]
    at=24.;angle=at/10.;velocity=3*np.array([-np.sin(angle),np.cos(angle)])
    when=arrival_times(np.array([at]),0.,target)[0]+.25
    center=np.array([10*np.sin(angle),10*(1-np.cos(angle))])-velocity*when
    obstacle=dict(id=7,center=np.r_[center,1.],size=np.array([.5,.5,1.]),yaw=0.,velocity=velocity)
    return xy,yaw,obstacle


def test_fast_crossing_previously_missed_by_comfort_only_forecast_is_blocked():
    xy,yaw,obstacle=crossing(30./3.6);cfg=LatticeConfig()
    assert not collides(xy,yaw,[obstacle],cfg)
    assert not trajectory_collides(xy,yaw,[obstacle],cfg,0.)
    assert trajectory_collides(xy,yaw,[obstacle],replace(cfg,fixed_cruise_speed=True),0.)


def test_fixed_cruise_keeps_the_previous_slower_crossing_coverage():
    xy,yaw,obstacle=crossing(np.sqrt(1.5/.1));cfg=LatticeConfig()
    assert trajectory_collides(xy,yaw,[obstacle],cfg,0.)
    assert trajectory_collides(xy,yaw,[obstacle],replace(cfg,fixed_cruise_speed=True),0.)
