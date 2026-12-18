"""Whole manoeuvre planning, observed-only execution and speed envelopes."""
import math
import numpy as np
from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
from morai_camera.parking_planner import ParkingFollower,integrate,wrap
from morai_camera.parking_trajectory import complete_parking_path


def scene(goal):
    grid=ParkingGrid(np.zeros((400,400),np.int8),[-20.,-20.],.1,1.,1)
    return grid,dict(id='camera:test',goal=np.asarray(goal,float),entrance=np.asarray(goal[:2],float)+[2,0])


def test_complete_plan_has_exact_reverse_finish_and_valid_speed_profile():
    grid,target=scene([-5.,0.,0.]);vehicle=ParkingVehicle()
    path=complete_parking_path(np.zeros(3),target,grid,vehicle,max_seconds=3.)
    assert path is not None and path.complete and path.directions[-1]==-1
    assert np.linalg.norm(path.poses[-1,:2]-target['goal'][:2])<.03
    assert grid.sweep_clear(path.poses,vehicle)
    assert len(path.speed_profile)==len(path.poses)
    assert np.all(np.isfinite(path.speed_profile)) and np.max(path.speed_profile)<=5./3.6
    assert path.speed_profile[-1]==0.
    follower=ParkingFollower(path,vehicle,5./3.6);pose=np.zeros(3);speed=0.;gear=4
    for i in range(1800):
        command=follower.command(pose,speed,gear,1+i*.05)
        if command['gear']!=gear:assert abs(speed)<.05
        gear=command['gear'];speed=0. if command['stop'] else command['speed_mps']*(1 if gear==4 else -1)
        if command['done']:break
        pose=integrate(pose,command['steering_rad'],speed*.05,vehicle.wheelbase)[-1]
    assert command['done'] and gear==1 and np.linalg.norm(pose[:2]-target['goal'][:2])<.06


def test_unseen_suffix_returns_only_verified_prefix_of_complete_plan():
    grid,target=scene([-8.,0.,0.]);xx=grid.origin[0]+(np.arange(grid.data.shape[1])+.5)*grid.resolution
    grid.data[:,xx<-5.]=-1;before=grid.data.copy();vehicle=ParkingVehicle()
    path=complete_parking_path(np.zeros(3),target,grid,vehicle,max_seconds=3.)
    assert path is not None and not path.complete and path.stage=='OBSERVATION_APPROACH'
    assert path.cost>=1.5 and grid.sweep_clear(path.poses,vehicle)
    assert np.array_equal(grid.data,before)


def test_sensor_obstacle_in_goal_does_not_authorize_any_motion():
    grid,target=scene([-5.,0.,0.]);x,y=grid.pixels([target['goal'][:2]])[0];grid.data[y,x]=100
    assert complete_parking_path(np.zeros(3),target,grid,ParkingVehicle(),max_seconds=.2) is None


def test_registered_angled_bay_is_approached_from_its_mouth_then_reverse_parked():
    from pathlib import Path
    from dataclasses import replace
    from morai_camera.parking_bays import TracedParkingBays
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_trajectory import backward_entry_seeds
    layout=Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json'
    registry=TracedParkingBays(layout);corridor=ParkingCorridor(layout);vehicle=ParkingVehicle()
    polygon=registry.bays[5][1]
    proof=dict(stamp_sec=1.,selected_slot='camera:angled_06',search=dict(strategy='CAMERA_MARKINGS_AND_VISUAL_OCCUPANCY'))
    target=registry.restore_camera_target(proof,vehicle,np.r_[polygon.mean(0),0.],1.1)
    assert target is not None
    # Seeing the back of the paired bay from the north aisle is not permission
    # to reverse through the neighbouring bay.
    assert not corridor.target_approach_ready(target,corridor.poses[270])
    grid=ParkingGrid(np.zeros((800,800),np.int8),polygon.mean(0)-40.,.1,1.,1)
    allowed=corridor.maneuver_grid(grid,target)
    planning=replace(vehicle,max_steer=vehicle.max_steer*.85)
    seeds=list(backward_entry_seeds(target,allowed,planning,corridor));assert seeds
    setup=seeds[0].poses[0];start=setup.copy();start[:2]-=3.*np.array([math.cos(setup[2]),math.sin(setup[2])])
    assert corridor.target_approach_ready(target,start)
    path=complete_parking_path(start,target,allowed,planning,corridor,max_seconds=5.)
    assert path is not None and path.complete and set(path.directions)=={1,-1}
    assert allowed.sweep_clear(path.poses,vehicle)
    follower=ParkingFollower(path,vehicle,5./3.6);pose=start.copy();speed=0.;gear=4
    for i in range(1800):
        command=follower.command(pose,speed,gear,1+i*.05)
        if command['gear']!=gear:assert abs(speed)<.05
        gear=command['gear'];speed=0. if command['stop'] else command['speed_mps']*(1 if gear==4 else -1)
        if command['done']:break
        pose=integrate(pose,command['steering_rad'],speed*.05,vehicle.wheelbase)[-1]
    assert command['done'] and gear==1
    assert np.linalg.norm(pose[:2]-target['goal'][:2])<.06
