"""Unmarked free-space search, directed handover and simulated reverse parking."""
import math
import numpy as np
import pytest

from morai_camera.parking_grid import ParkingGrid, ParkingVehicle
from morai_camera.parking_search import FreeSpaceSearch
from morai_camera.parking_mission_core import ParkingMission
from morai_camera.parking_planner import hybrid_parking, integrate


def grid(stamp=1.):
    return ParkingGrid(np.zeros((250,250),np.int8),[-25.,-25.],.2,stamp,1)


def confirmed(search, observation):
    search.update(np.zeros(3),1.)
    result=[]
    for now in (1.,1.1,1.2):
        observation.stamp=now
        result=search.candidates(observation,now)
    return result


def test_free_space_requires_distinct_repeated_fresh_observations():
    search=FreeSpaceSearch(ParkingVehicle());observation=grid()
    search.update(np.zeros(3),1.)
    assert not search.candidates(observation,1.)
    assert not search.candidates(observation,1.05)
    observation.stamp=1.1
    assert not search.candidates(observation,1.1)
    observation.stamp=1.2
    candidates=search.candidates(observation,1.2)
    assert candidates and all(c['source']=='OBSERVED_UNMARKED_SPACE' for c in candidates)
    assert not search.candidates(observation,2.)
    observation.data[:]=-1;observation.stamp=2.1
    assert not search.candidates(observation,2.1)


def test_unobserved_or_occupied_space_never_becomes_a_virtual_bay():
    for occupancy in (-1,100):
        observation=grid();observation.data[:]=occupancy
        assert not confirmed(FreeSpaceSearch(ParkingVehicle()),observation)


def test_virtual_bays_and_exploration_respect_polygon_and_limit():
    search=FreeSpaceSearch(ParkingVehicle(),dict(allowed_polygon=[[-10,-8],[10,-8],[10,8],[-10,8]]))
    observation=grid();candidates=confirmed(search,observation)
    assert candidates
    assert all(search.inside(c['corners']) for c in candidates)
    path=search.exploration_path(np.zeros(3),observation)
    assert path is not None and search.sweep_clear(path.poses,observation)
    observation.data[:]=-1
    assert search.exploration_path(np.zeros(3),observation) is None
    assert search.update(np.zeros(3),182.)=='SEARCH_TIME_LIMIT_REACHED'
    assert search.exploration_path(np.zeros(3),grid()) is None


def test_search_moves_to_another_area_and_stops_at_distance_limit():
    search=FreeSpaceSearch(ParkingVehicle(),dict(max_distance_m=3.))
    search.update(np.zeros(3),1.)
    path=search.exploration_path(np.zeros(3),grid())
    assert path is not None and path.poses[-1,0]>2.
    search.update(path.poses[-1],2.)
    assert search.distance>2.
    assert search.update([4.,0,0],3.)=='SEARCH_DISTANCE_LIMIT_REACHED'


def test_failed_bay_has_cooldown():
    search=FreeSpaceSearch(ParkingVehicle());observation=grid()
    candidates=confirmed(search,observation)
    identifier=candidates[0]['id'];search.failed[identifier]=20.
    assert identifier not in [c['id'] for c in search.candidates(observation,1.25)]


def test_directed_gate_requires_crossing_in_correct_direction():
    mission=ParkingMission(ParkingVehicle());mission.set_entrance([0,0],1,'mgeo_local',0.)
    # Being close to the gate is not entry.
    for i,x in enumerate((-.5,-.3)):
        mission.observe([x,0,0],.1,1.+i*.1,1,'mgeo_local',1.+i*.1)
    assert mission.phase=='NORMAL'
    # Wrong heading remains road mode even on the inside.
    mission.observe([.1,0,math.pi],.1,1.2,1,'mgeo_local',1.2)
    assert mission.phase=='NORMAL'
    for i,x in enumerate((.2,.3)):
        mission.observe([x,0,0],.1,1.3+i*.1,1,'mgeo_local',1.3+i*.1)
    assert mission.phase=='ENTRY_BRAKE'


def test_empty_lot_virtual_bay_through_reverse_parking_and_park_ack():
    vehicle=ParkingVehicle();observation=grid();search=FreeSpaceSearch(vehicle)
    candidates=confirmed(search,observation)
    mission=ParkingMission(vehicle);mission.phase='SEARCH'
    path=None
    for candidate in candidates:
        path=hybrid_parking(np.zeros(3),candidate['goal'],observation,vehicle,max_seconds=3.)
        if path is not None and search.sweep_clear(path.poses,observation):break
    assert path is not None and path.directions[-1]==-1
    epoch=mission.begin_plan(candidate)
    assert mission.accept_plan(path,epoch,np.zeros(3),observation)
    pose=np.zeros(3);speed=0.;gear=4
    for index in range(2500):
        now=2.+index*.05;observation.stamp=now
        command=mission.command(pose,speed,gear,observation,now,1,'mgeo_local')
        gear=command['gear'];speed=0. if command['stop'] else command['speed_mps']*(1 if gear==4 else -1)
        if mission.phase=='PARKED':break
        pose=integrate(pose,command['steering_rad'],speed*.05,vehicle.wheelbase)[-1]
    assert mission.phase=='PARKED' and gear==1 and command['stop']


def test_persistent_obstacle_returns_to_search_after_stopping():
    vehicle=ParkingVehicle();observation=grid();mission=ParkingMission(vehicle)
    mission.phase='SEARCH'
    candidate=dict(id='x',corners=np.array([[-7,-2],[-1,-2],[-1,2],[-7,2]]),goal=np.array([-5.,0.,0.]))
    epoch=mission.begin_plan(candidate)
    path=hybrid_parking(np.zeros(3),candidate['goal'],observation,vehicle)
    assert mission.accept_plan(path,epoch,np.zeros(3),observation)
    observation.data[:]=100
    for now in (2.,5.1):
        observation.stamp=now
        command=mission.command(np.zeros(3),0.,2,observation,now,1,'mgeo_local')
        assert command['stop']
    assert mission.phase=='SEARCH'


@pytest.mark.parametrize('cfg',[{'speed_mps':3.},{'step_m':20.},{'confirmations':1},{'radius_m':float('nan')}])
def test_invalid_search_configuration(cfg):
    with pytest.raises(ValueError):FreeSpaceSearch(ParkingVehicle(),cfg)


def test_cancellation_during_road_approach_takes_control_and_brakes():
    mission=ParkingMission(ParkingVehicle())
    mission.cancel()
    assert mission.phase=='CANCELLED'
    assert mission.command(np.zeros(3),0.,4,None,1.,1,'mgeo_local')['stop']


def test_concave_allowed_boundary_is_rejected_instead_of_cutting_corners():
    with pytest.raises(ValueError,match='convex'):
        FreeSpaceSearch(ParkingVehicle(),dict(allowed_polygon=[[0,0],[10,0],[5,2],[10,10],[0,10]]))
