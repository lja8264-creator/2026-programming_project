"""Reference conditioning retains anchors and requires the original road proof."""
import json
from pathlib import Path
import numpy as np
import pytest
from morai_navigation.route_regularization import regularize_route
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_core import vehicle_samples

class Road:
    def contains(self,*args):return True


def test_certified_conditioning_keeps_anchors_and_reduces_sampling_kink():
    x=np.arange(0.,100.,.25);xy=np.c_[x,.5*np.tanh((x-50)/2)]
    fixed,audit=regularize_route(xy,Road(),InspectionConfig())
    assert audit['accepted'];np.testing.assert_array_equal(fixed[[0,-1]],xy[[0,-1]])
    def peak(p):
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];h=np.unwrap(np.arctan2(np.gradient(p[:,1]),np.gradient(p[:,0])));return abs(np.gradient(h,arc)).max()
    assert peak(fixed)<peak(xy)
    class Blocked:
        def contains(self,*args):return False
    kept,audit=regularize_route(xy,Blocked(),InspectionConfig());assert not audit['accepted'];np.testing.assert_array_equal(kept,xy)


def test_actual_recorded_reference_conditions_inside_permitted_body_corridor():
    v=Path(__file__).resolve().parents[1]/'verification';file=v/'independent_full_live_20261102_constraint_audit.json'
    if not file.exists():pytest.skip('Local recorded route is not distributed')
    from morai_navigation.lattice_road import LatticeRoad
    a=json.loads(file.read_text());xy=np.array([[p['pose']['position'][k]for k in ['x','y']]for p in a['route']['poses']]);road=LatticeRoad(json.loads((v.parent/'src/morai_navigation/maps/katri/link_set.json').read_text()),a['route']['link_ids']);cfg=InspectionConfig();fixed,audit=regularize_route(xy,road,cfg)
    assert audit['accepted'] and audit['actual_max_deviation_m']<.75
    yaw=np.unwrap(np.arctan2(np.gradient(fixed[:,1]),np.gradient(fixed[:,0])))
    assert road.contains(vehicle_samples(fixed,yaw,cfg,0.),yaw)
    from morai_navigation.curve_speed_preview import curve_speed_preview
    first=min(a['scenes'],key=lambda s:abs(s['elapsed_s']-28));last=min(a['scenes'],key=lambda s:abs(s['elapsed_s']-98))
    assert curve_speed_preview(fixed,first['pose'],50/3.6)['limit_mps']==50/3.6
    assert 0<curve_speed_preview(fixed,last['pose'],50/3.6)['limit_mps']<=20/3.6+.01
