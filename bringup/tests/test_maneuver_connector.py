"""Recorded fixed-offset deadlock and bounded, checked return regressions."""
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from morai_common.collision import collides
from morai_navigation.lattice_core import plan,projection,vehicle_samples
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.maneuver_connector import ManeuverSettings,fit_maneuver,maneuver_prefix


@pytest.fixture(scope='module')
def scene():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((Path(__file__).parent/'fixtures/avoid_return_stop.json').read_text())
    reference=np.asarray(data['reference']);pose=np.asarray(data['pose'])
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['link_ids'])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05,horizon=35.,offsets=tuple((np.arange(7)-3)*1.3))
    return reference,pose,data['objects'],road,cfg,data['pass_station']


def fitted(scene,objects=None,settings=None):
    reference,pose,original,road,cfg,passed=scene
    objects=original if objects is None else objects
    station,_,_,arc=projection(reference,pose)
    validator=LocalRouteSelector(reference,road,cfg)
    connector=fit_maneuver(reference,pose,objects,road,cfg,station,35.,passed,
        settings or ManeuverSettings(max_solve_s=.5),validate=validator.validate)
    return connector,station,arc,validator


def test_recorded_fixed_offset_deadlock_has_a_checked_return_curve(scene):
    reference,pose,objects,road,cfg,passed=scene
    fixed=plan(reference,pose,objects,road,cfg,road_clearance=0.)
    assert fixed['selected'] is None
    assert any(p['reason']=='road boundary' for p in fixed['paths'])
    connector,station,arc,validator=fitted(scene)
    assert connector is not None and connector['return_start_station']>=passed
    assert connector['release_station']>connector['return_start_station']
    path=maneuver_prefix(connector,reference,arc,pose,station,35.,cfg)
    assert validator.validate(path,pose,objects)[0]
    assert road.contains(vehicle_samples(path['xy'],path['yaw'],cfg),path['yaw'])
    assert not collides(path['xy'],path['yaw'],objects,cfg)
    assert cfg.margin==.25 and cfg.step==.25
    assert connector['kind']=='avoid_return' and connector['min_road_clearance_m']>=0.


def test_vanished_blocker_does_not_erase_remembered_pass_station(scene):
    reference,pose,_,_,cfg,passed=scene
    connector,station,arc,_=fitted(scene,objects=[])
    assert connector is not None
    assert connector['return_start_station']>=passed
    # The return curve still stays in the avoidance lane until the remembered
    # blocker extent plus ego rear/pass clearance has been crossed.
    samples=connector['stations'];near=int(np.searchsorted(samples,passed-1.))
    refxy=np.array([np.interp(samples[near],arc,reference[:,i]) for i in (0,1)])
    assert np.linalg.norm(connector['xy'][near]-refxy)>2.


def test_new_wall_or_missing_road_cannot_be_bypassed(scene):
    reference,pose,objects,road,cfg,passed=scene
    wall=dict(id=999,center=np.r_[pose[:2]+[0.,6.],1.],size=np.array([40.,3.,2.]),yaw=0.)
    assert fitted(scene,objects=objects+[wall])[0] is None
    assert fit_maneuver(reference,pose,objects,None,cfg,projection(reference,pose)[0],35.,passed) is None


def test_prefix_retains_world_curve_and_extends_only_after_merge(scene):
    reference,pose,objects,_,cfg,_=scene
    connector,station,arc,validator=fitted(scene);assert connector is not None
    original=connector['xy'].copy();i=12
    moved=np.r_[connector['xy'][i],connector['yaw'][i],0.]
    now_station=float(connector['stations'][i])
    path=maneuver_prefix(connector,reference,arc,moved,now_station,35.,cfg)
    assert np.array_equal(original,connector['xy'][:len(original)])
    assert np.linalg.norm(path['xy'][0]-original[i-1])<1e-10
    assert path['maneuver_connector'] is connector
    assert validator.validate(path,moved,objects)[0]


def test_disabled_or_exhausted_budget_does_not_return_unchecked_curve(scene):
    assert fitted(scene,settings=ManeuverSettings(enabled=False))[0] is None
    assert fitted(scene,settings=ManeuverSettings(max_solve_s=1e-12))[0] is None


def test_straight_avoidance_lane_returns_and_preserves_exact_global_join():
    reference=np.c_[np.arange(0.,120.,.25),np.zeros(480)]
    pose=np.array([0.,3.5,0.,0.]);cfg=InspectionConfig()
    class Road:
        def contains(self,p,y):return bool((abs(p[:,:,1])<=5.).all())
        def clearance(self,p,y):return 5.-abs(p[:,:,1])
    objects=[dict(id=1,center=np.array([15.,0.,1.]),size=np.array([4.,1.8,2.]),yaw=0.)]
    connector=fit_maneuver(reference,pose,objects,Road(),cfg,0.,35.,22.,ManeuverSettings(max_solve_s=.5))
    assert connector is not None and connector['return_start_station']>=22.
    assert abs(connector['xy'][-1,1])<1e-9 and abs(connector['yaw'][-1])<.01
    assert not collides(connector['xy'],connector['yaw'],objects,cfg)
    # A complete cross-road wall leaves no checked connection.
    wall=dict(objects[0],size=np.array([4.,20.,2.]))
    assert fit_maneuver(reference,pose,[wall],Road(),cfg,0.,35.,22.,ManeuverSettings(max_solve_s=.5)) is None
