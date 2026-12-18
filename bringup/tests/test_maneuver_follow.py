"""Integration of saved road-taper failure, confirmation and world-path reuse."""
import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings


def scene():
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'tests/fixtures/avoid_return_stop.json').read_text());ref=np.asarray(d['reference']);pose=np.asarray(d['pose']);pose[3]=0.
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    selector=LocalRouteSelector(ref,road,cfg,maneuver_settings=ManeuverSettings(max_solve_s=.5))
    return selector,pose,d['objects']


def update(selector,pose,objects,now,key):
    result=inspect_candidates(pose,objects,selector.cfg,selector.reference,reference_source='GLOBAL_PATH')
    return result,selector.update(result,pose,objects,now,key)


def test_recorded_stop_waits_for_distinct_safe_scans_then_selects_actual_blue_curve():
    e,pose,objects=scene();result,first=update(e,pose,objects,0.,1)
    assert first['path'] is None and first['reason'].startswith('RETURN_PATH_CONFIRMATION')
    pending=e.pending_maneuver;assert pending is not None
    _,duplicate=update(e,pose,objects,.5,1);assert duplicate['path'] is None
    _,second=update(e,pose,objects,.6,2);assert second['path'] is None
    result,third=update(e,pose,objects,.7,3)
    assert third['path'] is not None and third['state']=='FOLLOW_LOCAL'
    assert third['path']['maneuver_connector'] is pending
    chosen=result['paths'][result['selected_index']]
    assert chosen['state']=='BLUE' and chosen['execution_valid'] and not chosen['obstacle_blocked']
    assert e.validate(third['path'],pose,objects)[0]
    _,held=update(e,pose,objects,.9,4)
    assert held['path']['maneuver_connector'] is pending


def test_one_missing_object_scan_cannot_discard_the_pending_pass_or_return_early():
    e,pose,objects=scene();_,first=update(e,pose,objects,0.,1);assert first['path'] is None
    remembered=e.pass_station;assert remembered is not None
    _,second=update(e,pose,[],.2,2);assert second['path'] is None
    _,third=update(e,pose,[],.4,3)
    assert third['path'] is not None and third['state']=='FOLLOW_LOCAL'
    assert third['path']['maneuver_connector']['return_start_station']>=remembered
    assert e.pass_station>=remembered


def test_new_wall_during_confirmation_cancels_pending_curve_and_stays_stopped():
    e,pose,objects=scene();update(e,pose,objects,0.,1)
    wall=dict(id=999,center=np.r_[pose[:2]+[0.,6.],1.],size=np.array([40.,3.,2.]),yaw=0.)
    for now,key in ((.2,2),(.4,3),(.6,4)):
        _,blocked=update(e,pose,objects+[wall],now,key)
        assert blocked['path'] is None and blocked['speed_mps']==0.
    assert e.pending_maneuver is None
