"""Map polygons bound the search; only observed individual markings define bays."""
import json
from pathlib import Path
import numpy as np
from morai_camera.parking_bays import MappedParkingAreas


def test_actual_map_keeps_compound_angled_parking_regions_as_areas():
    folder=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri'
    areas=MappedParkingAreas(folder/'parking_space_set.json')
    assert len(areas.regions)==38
    assert len(dict(areas.regions)['A5256W000004'])==8
    assert areas.filter_candidates([],1,'mgeo_local')==[]
    # The previously chosen safety zone does not become a bay by being free.
    assert areas.containing_region(np.array([[4,1069],[6,1069],[6,1071],[4,1071]]),1,'mgeo_local') is None


def test_two_individually_observed_bays_inside_one_area_are_kept_separate(tmp_path):
    path=tmp_path/'areas.json';path.write_text(json.dumps([dict(idx='compound',points=[
        [0,0,0],[20,0,0],[20,20,0],[0,20,0],[0,0,0]])]))
    areas=MappedParkingAreas(path)
    bays=[dict(id='camera:a',corners=np.array([[2,2],[7,2],[7,5],[2,5]])),
          dict(id='camera:b',corners=np.array([[8,2],[13,2],[13,5],[8,5]]))]
    result=areas.filter_candidates(bays,1,'mgeo_local')
    assert [r['id'] for r in result]==['camera:a','camera:b']
    assert all(r['map_area_id']=='compound' for r in result)
    assert not areas.filter_candidates(bays,2,'mgeo_local')
    assert not areas.filter_candidates([dict(id='outside',corners=np.array([[-1,2],[4,2],[4,5],[-1,5]]))],1,'mgeo_local')


def test_partial_observed_paint_is_visible_without_becoming_a_parking_target():
    from types import SimpleNamespace
    from morai_camera.parking_mission_core import projected_parking_markings
    polygon=np.array([[0.,0.],[5.,0.],[5.,2.5],[0.,2.5]])
    calibration=SimpleNamespace(corners=lambda slot,sensor,plane:polygon.copy())
    payload=dict(slots=[dict(id='partial',input_stamp_sec=1.,state='PARTIAL_MARKING',
        extent_complete=False,observed_edges=[True,False,True,True])])
    result,reasons=projected_parking_markings(payload,calibration,lambda stamp:np.zeros(3),[0,0,-.4],1.2)
    assert not reasons and len(result)==1
    assert not result[0]['complete'] and not result[0]['confirmed']
    assert result[0]['observed_edges']==[True,False,True,True]


def test_aisle_reference_stays_separate_from_parking_bays_and_blocks_on_obstacles():
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    path=Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json'
    corridor=ParkingCorridor(path);vehicle=ParkingVehicle()
    grid=ParkingGrid(np.zeros((800,800),np.int8),[-30.,1000.],.1,1.,1)
    local=corridor.window(corridor.poses[10],grid,vehicle)
    assert local is not None and grid.sweep_clear(local.poses,vehicle)
    grid.data[:]=100;corridor.reset()
    assert corridor.window(corridor.poses[10],grid,vehicle) is None


def test_eight_kmh_entry_packet_requires_explicit_phase_speed_limit():
    import struct,pytest
    from morai_camera.parking_transport import parking_packet
    with pytest.raises(ValueError):parking_packet(8./3.6,0.,4,False,245)
    packet=parking_packet(8./3.6,0.,4,False,245,speed_limit_mps=8./3.6)
    assert struct.unpack_from('<f',packet,33)[0]==pytest.approx(8.)


def test_search_lap_ten_kmh_limit_allows_drive_and_stop():
    import struct
    import pytest
    from morai_camera.parking_transport import parking_packet
    limit = 10. / 3.6
    for speed, stop in [(limit, False), (0., True)]:
        packet = parking_packet(speed, 0., 4, stop, 245, speed_limit_mps=limit)
        assert struct.unpack_from('<f', packet, 33)[0] == pytest.approx(speed * 3.6)
        assert packet[32] == (1 if stop else 2)
    with pytest.raises(ValueError):
        parking_packet(limit, 0., 4, False, 245, speed_limit_mps=limit + .01)


def test_close_side_obstacle_outside_swept_body_does_not_stop_straight_path():
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    from morai_camera.parking_planner import integrate
    grid=ParkingGrid(np.zeros((400,400),np.int8),[-20.,-20.],.1,1.,1)
    vehicle=ParkingVehicle();poses=np.vstack((np.zeros(3),integrate(np.zeros(3),0.,2.,vehicle.wheelbase)))
    # Inflated obstacle edge is only 30 cm from the physical vehicle side.
    edge=grid.pixels([[0.,vehicle.half_width+.3]])[0]
    grid.data[edge[1],edge[0]]=100
    assert grid.sweep_clear(poses,vehicle)
    # A point in the actual swept body must still stop the same route.
    inside=grid.pixels([[vehicle.front+.5,0.]])[0];grid.data[inside[1],inside[0]]=100
    assert not grid.sweep_clear(poses,vehicle)


def test_parking_boundary_blocks_body_crossing_even_on_observed_free_asphalt():
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    grid=ParkingGrid(np.zeros((200,200),np.int8),[-10.,-10.],.1,1.,1)
    restricted=grid.within_boundary([[-6,-5],[6,-5],[6,5],[-6,5]])
    vehicle=ParkingVehicle()
    assert restricted.pose_clear([0,0,0],vehicle)
    # Rear axle inside the lot, but the nose crosses the curb.
    assert grid.pose_clear([4,0,0],vehicle)
    assert not restricted.pose_clear([4,0,0],vehicle)
    assert not restricted.sweep_clear([[0,0,0],[4,0,0]],vehicle)
    assert np.all(grid.data==0)
    grid.data[100,100]=-1
    assert grid.within_boundary([[-6,-5],[6,-5],[6,5],[-6,5]]).data[100,100]==-1


def test_empty_non_target_bays_are_forbidden_while_locked_bay_is_allowed():
    import json
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    from morai_camera.parking_planner import slot_goals
    path=Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json'
    corridor=ParkingCorridor(path);layout=json.loads(path.read_text())
    origin=corridor.boundary.min(axis=0)-2
    size=np.ceil((corridor.boundary.max(axis=0)+2-origin)/.1).astype(int)
    grid=ParkingGrid(np.zeros((size[1],size[0]),np.int8),origin,.1,1.,1)
    bay=layout['selectable_bays'][2];polygon=np.array(bay['polygon'])
    target=dict(id='traced:'+bay['id'],corners=polygon)
    restricted=corridor.maneuver_grid(grid,target)
    vehicle=ParkingVehicle();goal=slot_goals(polygon,[True]*4,vehicle,np.zeros(3))[0][0]
    assert restricted.pose_clear(goal,vehicle)
    assert not corridor.maneuver_grid(grid).pose_clear(goal,vehicle)
    for other in layout['selectable_bays']:
        if other['id']==bay['id']:continue
        center=np.array(other['polygon']).mean(axis=0)
        pixel=restricted.pixels([center])[0]
        assert restricted.data[pixel[1],pixel[0]]==100
    assert np.all(grid.data==0)


def test_actual_north_aisle_stop_can_join_with_steering_reserve():
    from dataclasses import replace
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    corridor=ParkingCorridor(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    pose=np.array([11.424334526062012,1065.67578125,-.5997537977609049])
    origin=pose[:2]-20
    grid=ParkingGrid(np.zeros((400,400),np.int8),origin,.1,1.,1)
    restricted=corridor.maneuver_grid(grid)
    vehicle=ParkingVehicle();vehicle=replace(vehicle,max_steer=vehicle.max_steer*.85)
    assert restricted.pose_clear(pose,vehicle)
    path=corridor.window(pose,restricted,vehicle)
    assert path is not None and restricted.sweep_clear(path.poses,vehicle)
    # Keeping the current pose free must not turn unobserved asphalt into road.
    grid.data[:]=-1;corridor.reset()
    assert corridor.window(pose,corridor.maneuver_grid(grid),vehicle) is None


def test_search_executes_only_observed_prefix_of_fixed_aisle():
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    corridor=ParkingCorridor(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    pose=corridor.poses[180].copy();corridor.index=180;vehicle=ParkingVehicle()
    origin=pose[:2]-20;grid=ParkingGrid(np.zeros((400,400),np.int8),origin,.1,1.,1)
    yy,xx=np.indices(grid.data.shape)
    world=np.stack((origin[0]+(xx+.5)*.1,origin[1]+(yy+.5)*.1),axis=-1)
    direction=np.array([np.cos(pose[2]),np.sin(pose[2])])
    grid.data[(world-pose[:2])@direction>7.]=-1
    restricted=corridor.maneuver_grid(grid)
    path=corridor.window(pose,restricted,vehicle)
    assert path is not None and 1.5<=path.cost<7.
    assert restricted.sweep_clear(path.poses,vehicle)
    assert np.any(grid.data==-1)


def test_camera_underestimated_outline_can_lock_same_registered_bay():
    from morai_camera.parking_bays import TracedParkingBays
    from morai_camera.parking_grid import ParkingVehicle
    bays=TracedParkingBays(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    identifier,polygon=bays.bays[2];seen=polygon.mean(0)+(polygon-polygon.mean(0))*.7
    observation=dict(id='right:9',corners=seen,confirmed=True,complete=True,stamp=1.,
        occupancy='VISUALLY_CLEAR',occupancy_source='CAMERA_OBJECT_DETECTOR',confidence=.9)
    targets,reasons=bays.camera_targets([observation],ParkingVehicle(),np.r_[polygon.mean(0)+[0,8],0],1.1)
    assert targets and all(t['map_bay_id']==identifier for t in targets)
    assert all(np.allclose(t['corners'],polygon) for t in targets)
    assert all(t['source']=='CAMERA_CONFIRMED_REGISTERED_BAY' for t in targets)
    assert not bays.camera_targets([],ParkingVehicle(),np.zeros(3),1.1)[0]
    observation['occupancy']='OCCUPIED'
    assert not bays.camera_targets([observation],ParkingVehicle(),np.zeros(3),1.1)[0]


def test_reverse_preparation_passes_mouth_and_stays_on_aisle():
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    corridor=ParkingCorridor(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    pose=corridor.poses[270];corridor.index=270
    target=dict(entrance=corridor.poses[300,:2].copy())
    setup=corridor.reverse_setup_pose(target,pose)
    assert setup is not None
    assert np.linalg.norm(setup[:2]-target['entrance'])>=2.9
    grid=ParkingGrid(np.zeros((400,400),np.int8),pose[:2]-20,.1,1.,1)
    path=corridor.reverse_setup_path(pose,setup,grid,ParkingVehicle())
    assert path is not None and not path.complete and set(path.directions)=={1}
    assert corridor.maneuver_grid(grid).sweep_clear(path.poses,ParkingVehicle())
    assert corridor.reverse_setup_pose(target,setup) is None


def test_closed_aisle_relocation_does_not_start_on_terminal_repeat():
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    corridor=ParkingCorridor(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    pose=np.array([36.081050872802734,1051.434326171875,-.42528212526654385])
    index=corridor.locate(pose)
    assert corridor.station[index]<50.
    grid=ParkingGrid(np.zeros((400,400),np.int8),pose[:2]-20,.1,1.,1)
    recovery=corridor.aisle_recovery(pose,grid,ParkingVehicle())
    assert recovery is not None and np.all(recovery.directions==-1)
    assert corridor.maneuver_grid(grid).sweep_clear(recovery.poses,ParkingVehicle())
    restored=recovery.poses[-1];corridor.index=corridor.locate(restored)
    assert corridor.window(restored,corridor.maneuver_grid(grid),ParkingVehicle()) is not None


def test_paired_bay_uses_aisle_mouth_and_resolves_only_static_raster_error():
    from morai_camera.parking_bays import TracedParkingBays
    from morai_camera.parking_corridor import ParkingCorridor
    from morai_camera.parking_grid import ParkingGrid,ParkingVehicle
    layout=Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json'
    bays=TracedParkingBays(layout);polygon=bays.bays[5][1];vehicle=ParkingVehicle()
    pose=np.r_[polygon.mean(0)+[5.,5.],0.]
    proof=dict(stamp_sec=1.,selected_slot='camera:angled_06',search=dict(strategy='CAMERA_MARKINGS_AND_VISUAL_OCCUPANCY'))
    target=bays.restore_camera_target(proof,vehicle,pose,1.1)
    assert target is not None
    assert np.allclose(target['entrance'],(polygon[1]+polygon[2])/2)
    grid=ParkingGrid(np.zeros((400,400),np.int8),polygon.mean(0)-20,.1,1.,1)
    restricted=ParkingCorridor(layout).maneuver_grid(grid,target)
    assert restricted.pose_clear(target['goal'],vehicle)
    # Static rounding fallback must never override a real sensor obstacle.
    point=grid.pixels([target['goal'][:2]])[0];grid.data[point[1],point[0]]=100
    assert not ParkingCorridor(layout).maneuver_grid(grid,target).pose_clear(target['goal'],vehicle)
    assert bays.restore_camera_target(dict(proof,stamp_sec=-10000.),vehicle,pose,1.1) is None
    assert bays.restore_camera_target(dict(proof,selected_slot_source='CAMERA_TEMPORAL_MEASURED_BAY'),vehicle,pose,1.1) is None


def test_temporal_target_requires_verified_extent_and_keeps_measured_geometry():
    from morai_camera.parking_bays import TracedParkingBays
    from morai_camera.parking_grid import ParkingVehicle
    bays=TracedParkingBays(Path(__file__).resolve().parents[1]/'config/topdown_parking_lines.json')
    _,polygon=bays.bays[2];measured=polygon+[.02,0.]
    observation=dict(id='left:fused',corners=measured,confirmed=True,complete=True,stamp=1.,
        occupancy='VISUALLY_CLEAR',occupancy_source='CAMERA_TEMPORAL_OBJECT_EVIDENCE',confidence=.9,
        evidence_source='TEMPORAL_OBSERVED_PAINT',temporal_verified=False,coverage_fraction=1.)
    assert not bays.camera_targets([observation],ParkingVehicle(),np.r_[polygon.mean(0),0.],1.1)[0]
    observation['temporal_verified']=True
    targets,_=bays.camera_targets([observation],ParkingVehicle(),np.r_[polygon.mean(0),0.],1.1)
    assert targets and all(np.allclose(t['corners'],measured) for t in targets)
    assert all(t['source']=='CAMERA_TEMPORAL_MEASURED_BAY' for t in targets)
    observation['complete']=False
    assert not bays.camera_targets([observation],ParkingVehicle(),np.zeros(3),1.1)[0]
