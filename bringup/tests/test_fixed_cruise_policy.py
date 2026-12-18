"""Requested cruise is independent of comfort caps, never hard validity limits."""
from concurrent.futures import Future
import copy
import math

import numpy as np
import pytest

from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings
from morai_navigation.speed_profile import (
    finite_prefix_speed_limit,local_speed_limit,route_speed_limit,
)
from morai_navigation.turn_connector import TurnSettings


class Road:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<8.).all())
    def clearance(self,points,yaw):return np.full(points.shape[:-1],8.)


class PendingExecutor:
    def submit(self,*args):return Future()


def update(selector,pose,objects=()):
    result=inspect_candidates(pose,objects,selector.cfg,selector.reference,reference_source='GLOBAL_PATH')
    return selector.update(result,np.asarray(pose,float),objects,0.,1)


@pytest.mark.parametrize('mode',['FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL'])
@pytest.mark.parametrize('fixed',[False,True])
def test_clear_validated_global_local_and_return_paths_request_cruise(mode,fixed):
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    selector=LocalRouteSelector(reference,Road(),InspectionConfig(),fixed_cruise_speed=fixed)
    pose=np.array([5.,1.3 if mode=='FOLLOW_LOCAL' else 0.,0.,3.])
    if mode!='FOLLOW_GLOBAL':
        xy=np.c_[np.arange(0.,40.25,.25),np.full(161,pose[1])]
        selector.active=dict(xy=xy,yaw=np.zeros(len(xy)),offset=pose[1],
            end_station=40.,global_follow=mode=='RETURN_GLOBAL')
        selector.mode='FOLLOW_LOCAL';selector.pass_station=100. if mode=='FOLLOW_LOCAL' else 0.
        assert selector.validate(selector.active,pose,[])==(True,'VALIDATED')
    chosen=update(selector,pose)
    assert chosen['state']==mode and chosen['path'] is not None
    assert selector.validate(chosen['path'],pose,[])==(True,'VALIDATED')
    expected=30. if fixed or mode=='FOLLOW_GLOBAL' else 10.
    assert chosen['speed_mps']*3.6==pytest.approx(expected)


def test_fixed_route_profile_omits_only_comfort_curvature_slowdown():
    angle=np.linspace(0.,3.5,141)
    curve=np.c_[10*np.sin(angle),10*(1-np.cos(angle))]
    assert route_speed_limit(curve,30.,fixed_cruise_speed=True)==pytest.approx(30.)
    assert route_speed_limit(curve,30.)==local_speed_limit(curve,30.)<20.


@pytest.mark.parametrize('fixed',[False,True])
def test_curved_global_path_keeps_physical_validation_with_optional_comfort_policy(fixed):
    angle=np.linspace(0.,5.5,221);reference=np.c_[10*np.sin(angle),10*(1-np.cos(angle))]
    class CircleRoad:
        def contains(self,points,yaw):
            return bool((np.abs(np.linalg.norm(points-np.array([0.,10.]),axis=2)-10.)<3.5).all())
    selector=LocalRouteSelector(reference,CircleRoad(),InspectionConfig(),fixed_cruise_speed=fixed)
    chosen=update(selector,np.zeros(4))
    assert chosen['path'] is not None and chosen['state']=='FOLLOW_GLOBAL'
    assert selector.validate(chosen['path'],np.zeros(4),[])==(True,'VALIDATED')
    if fixed:assert chosen['speed_mps']*3.6==pytest.approx(30.)
    else:assert chosen['speed_mps']*3.6<20.


@pytest.mark.parametrize('distance',[.8,2.,5.,35.])
def test_real_terminal_stop_keeps_goal_without_front_reserve(distance):
    xy=np.c_[np.linspace(0.,distance,9),np.zeros(9)]
    actual=route_speed_limit(xy,30.,terminal=True,front_buffer=3.5,fixed_cruise_speed=True)
    expected=min(30.,3.6*math.sqrt(4*distance))
    assert actual==pytest.approx(expected) and actual>0.
    assert actual==route_speed_limit(xy,30.,terminal=True,fixed_cruise_speed=True)


def test_fixed_selector_near_real_goal_brakes_without_stranding_before_front_reserve():
    reference=np.c_[np.arange(0.,20.25,.25),np.zeros(81)]
    selector=LocalRouteSelector(reference,Road(),InspectionConfig(),fixed_cruise_speed=True)
    chosen=update(selector,np.array([18.,0.,0.,0.]))
    assert chosen['terminal'] and chosen['path'] is not None
    assert chosen['speed_mps']==pytest.approx(math.sqrt(4*2.))
    assert chosen['speed_mps']>0.


@pytest.mark.parametrize('window_limited',[False,True])
def test_fixed_terminal_retained_curve_does_not_count_the_point_behind_pose(window_limited):
    reference=np.c_[np.arange(0.,100.25,.25),np.zeros(401)]
    selector=LocalRouteSelector(reference,Road(),InspectionConfig(),fixed_cruise_speed=True)
    selector.active=dict(xy=reference.copy(),yaw=np.zeros(len(reference)),offset=0.,
        end_station=100.,global_follow=True,window_limited=window_limited)
    selector.mode='FOLLOW_LOCAL';selector.pass_station=0.
    pose=np.array([92.,0.,0.,0.]);chosen=update(selector,pose)
    assert chosen['terminal'] and chosen['path']['retained']
    assert chosen['path']['xy'][0,0]<pose[0]
    assert chosen['speed_mps']==pytest.approx(math.sqrt(4*8.))


def finite_selector(fixed):
    straight=np.c_[np.arange(0.,20.25,.25),np.zeros(81)]
    tail=np.c_[np.full(120,20.),np.arange(.25,30.25,.25)]
    selector=LocalRouteSelector(np.vstack((straight,tail)),Road(),InspectionConfig(),
        maneuver_settings=ManeuverSettings(enabled=False),turn_executor=PendingExecutor(),
        fixed_cruise_speed=fixed)
    selector.active=dict(xy=straight[:73].copy(),yaw=np.zeros(73),offset=0.,
                         end_station=18.,global_follow=True)
    return selector


@pytest.mark.parametrize('fixed',[False,True])
def test_known_finite_prefix_keeps_its_measured_speed_reaction_and_front_reserve(fixed):
    selector=finite_selector(fixed);pose=np.array([5.,0.,0.,3.])
    selected=update(selector,pose)
    assert selected['path'] is not None and selected['path']['window_limited'] and not selected['terminal']
    expected=math.sqrt(4*(18.-5.-selector.cfg.front-3.*selector.prefix_reaction))
    assert selected['speed_mps']==pytest.approx(expected)
    assert selected['speed_mps']<30./3.6
    assert selector.finite_prefix_speed(selected['path'],pose,30./3.6)==expected
    assert finite_prefix_speed_limit(selected['path']['xy'],pose,30./3.6,
        selector.cfg.front,selector.prefix_reaction,selector.prefix_deceleration)==expected
    stopped=update(selector,np.array([17.,0.,0.,0.]))
    assert stopped['path'] is None and stopped['speed_mps']==0.


def test_fixed_mode_keeps_current_and_future_collision_and_physical_steering_checks():
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    selector=LocalRouteSelector(reference,Road(),InspectionConfig(),fixed_cruise_speed=True,
        turn_settings=TurnSettings(enabled=False),maneuver_settings=ManeuverSettings(enabled=False))
    wall=dict(id=9,center=np.array([12.,0.,1.]),size=np.array([3.,40.,2.]),yaw=0.)
    chosen=update(selector,np.zeros(4),[wall])
    assert chosen['path'] is None and chosen['speed_mps']==0.
    angle=np.linspace(0.,1.,81);xy=np.c_[2*np.sin(angle),2*(1-np.cos(angle))]
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    assert selector.validate(dict(xy=xy,yaw=yaw,global_follow=True),np.zeros(4),[])[1]=='STEERING_LIMIT'


def test_default_false_is_the_legacy_policy_and_does_not_mutate_config():
    cfg=InspectionConfig();before=copy.deepcopy(vars(cfg))
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    selector=LocalRouteSelector(reference,Road(),cfg)
    assert selector.fixed_cruise_speed is False and vars(cfg)==before


def test_pure_fixed_constructor_copies_config_and_aligns_collision_prediction_policy():
    cfg=InspectionConfig();assert not cfg.fixed_cruise_speed
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    selector=LocalRouteSelector(reference,Road(),cfg,fixed_cruise_speed=True)
    assert selector.cfg.fixed_cruise_speed and selector.fixed_cruise_speed
    assert selector.cfg is not cfg and not cfg.fixed_cruise_speed
