"""The front bumper may occupy mapped successor pavement; centers may not."""
import numpy as np
import pytest
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import vehicle_samples
from morai_navigation.lattice_inspection import InspectionConfig

def lane(k,a,b,start,end):return dict(idx=k,points=[a,b],from_node_idx=start,to_node_idx=end,width_start=3.5,width_end=3.5)
def road(next_row):return LatticeRoad([lane('a',[0,0,0],[10,0,0],'n0','n1'),next_row],['a'],False)
def body(x=9.):return vehicle_samples(np.array([[x,0.]]),np.array([0.]),InspectionConfig(),0.)

def test_terminal_bumper_can_overlap_direct_successor():
    r=road(lane('b',[10,0,0],[30,0,0],'n1','n2'))
    assert r.contains(body(),np.array([0.]))
    assert not r.contains(body(13.),np.array([0.]))
    assert r.allowed_links==frozenset(['a'])
    footprint=body();footprint[0,0]=[20,0]
    assert not r.contains(footprint,np.array([0.]))

@pytest.mark.parametrize('other',[
    lane('b',[10,0,0],[10,30,0],'n1','n2'),
    lane('b',[10,0,0],[30,0,0],'different','n2'),
    lane('b',[10,0,0],[-20,0,0],'n1','n2')])
def test_crossing_disconnected_or_opposing_road_is_not_bumper_surface(other):
    assert not road(other).contains(body(),np.array([0.]))

def test_actual_terminal_roundabout_gets_complete_validated_curve():
    import json,yaml
    from pathlib import Path
    from dataclasses import fields
    from morai_navigation.lattice_core import projection
    from morai_navigation.local_route_core import LocalRouteSelector
    from morai_navigation.turn_connector import TurnSettings
    from morai_navigation.turn_fit_job import fit_preview_turn
    root=Path(__file__).resolve().parents[1];d=json.loads((root/'tests/fixtures/terminal_roundabout_20261110.json').read_text())
    ref=np.array(d['reference']);pose=np.array(d['pose']);objects=d['objects']
    for ob in objects:
        for k in ['center','size','polygon','velocity','support']:
            if ob.get(k)is not None:ob[k]=np.array(ob[k])
    cfg=InspectionConfig(global_entry_distance_m=1.,global_entry_heading_rad=.4)
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'])
    station,_,_,arc=projection(ref,pose);core=LocalRouteSelector(ref,road,cfg)
    fitted=fit_preview_turn(ref,pose,road,cfg,station,arc[-1]-station,TurnSettings(road_buffer_m=.15,max_solve_s=4.))
    assert fitted is not None
    path=dict(xy=fitted['xy'],yaw=fitted['yaw'],global_follow=True)
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    assert np.linalg.norm(path['xy'][-1]-ref[-1])<.01
    assert np.min(road.clearance(vehicle_samples(path['xy'],path['yaw'],cfg,0.),path['yaw']))>=.149

def test_stopped_roundabout_entry_can_prefetch_a_longer_validated_curve():
    import json
    from pathlib import Path
    from morai_navigation.local_route_core import LocalRouteSelector
    from morai_navigation.turn_connector import TurnSettings
    from morai_navigation.turn_fit_job import fit_preview_turn
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'tests/fixtures/roundabout_stopped_entry_20261110.json').read_text())
    ref=np.array(d['reference']);pose=np.array(d['pose'])
    cfg=InspectionConfig(global_entry_distance_m=1.,global_entry_heading_rad=.4)
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'])
    core=LocalRouteSelector(ref,road,cfg)
    settings=TurnSettings(road_buffer_m=.15,max_solve_s=4.)
    first=fit_preview_turn(ref,pose,road,cfg,0.,35.,settings)
    assert first is not None
    assert core.validate(dict(xy=first['xy'],yaw=first['yaw'],global_follow=True),pose,[])==(True,'VALIDATED')
    extended=fit_preview_turn(ref,pose,road,cfg,0.,35.,settings,commitment=first)
    assert extended is not None
    assert extended['stations'][-1]>first['stations'][-1]+10.
    assert core.validate(dict(xy=extended['xy'],yaw=extended['yaw'],global_follow=True),pose,[])==(True,'VALIDATED')

def test_recorded_terminal_lane_seam_escapes_infeasible_zero_initialization():
    import json
    from pathlib import Path
    from morai_navigation.lattice_core import projection
    from morai_navigation.local_route_core import LocalRouteSelector
    from morai_navigation.turn_connector import TurnSettings
    from morai_navigation.turn_fit_job import fit_preview_turn
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'tests/fixtures/roundabout_terminal_local_minimum_20261110.json').read_text())
    ref=np.array(d['reference']);pose=np.array(d['pose'])
    cfg=InspectionConfig(global_entry_distance_m=1.,global_entry_heading_rad=.4)
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'])
    station,_,_,arc=projection(ref,pose);core=LocalRouteSelector(ref,road,cfg)
    f=fit_preview_turn(ref,pose,road,cfg,station,arc[-1]-station,TurnSettings(road_buffer_m=.15,max_solve_s=4.))
    assert f is not None
    assert core.validate(dict(xy=f['xy'],yaw=f['yaw'],global_follow=True),pose,[])==(True,'VALIDATED')
    assert np.linalg.norm(f['xy'][-1]-ref[-1])<.01
    assert road.clearance(vehicle_samples(f['xy'],f['yaw'],cfg,0.),f['yaw']).min()>=.149
