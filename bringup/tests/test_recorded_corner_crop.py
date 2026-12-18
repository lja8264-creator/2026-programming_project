"""Reject unsafe interval curvature before cropping; preserve solved headings."""
import copy,json,math
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import TurnSettings,fit_turn,connector_prefix,bounded_curvature

ROOT=Path(__file__).resolve().parents[1]
CAPTURE=ROOT/'verification/direct_follow30_morai_stop_3.json'


@pytest.fixture(scope='module')
def recorded():
    if not CAPTURE.exists():pytest.skip('Recorded corner crop snapshot is not present')
    messages=json.loads(CAPTURE.read_text())['messages'];poses=messages['plan']['poses']
    xy=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in poses])
    q=np.array([[p['pose']['orientation'][a] for a in ('x','y','z','w')] for p in poses])
    yaw=np.unwrap(np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2)))
    reference=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in messages['route']['poses']])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),messages['route']['link_ids'])
    pose=np.r_[xy[0],yaw[0],0.];station,_,_,arc=projection(reference,pose)
    return SimpleNamespace(xy=xy,yaw=yaw,reference=reference,cfg=cfg,road=road,pose=pose,station=station,arc=arc)


@pytest.fixture(scope='module')
def rebuilt(recorded):
    s=recorded
    connector=fit_turn(s.reference,s.pose,s.road,s.cfg,s.station,35.,TurnSettings())
    assert connector is not None
    return connector


def test_recorded_interval_is_rejected_before_its_endpoint_crop_surprise(recorded):
    s=recorded;ds=np.linalg.norm(np.diff(s.xy,axis=0),axis=1);arc=np.r_[0.,ds.cumsum()]
    assert np.abs(np.gradient(s.yaw,arc)).max()<s.cfg.route_curvature_limit
    assert np.abs(np.diff(s.yaw)/ds).max()>s.cfg.route_curvature_limit
    selector=LocalRouteSelector(s.reference,s.road,s.cfg)
    assert selector.validate(dict(xy=s.xy,yaw=s.yaw,global_follow=True),s.pose,[])==(False,'STEERING_LIMIT')
    assert s.cfg.route_curvature_limit==pytest.approx(math.tan(math.radians(36.25))/2.7)


def test_rebuilt_corner_satisfies_identical_limits_for_every_cropped_prefix(recorded,rebuilt):
    s=recorded;selector=LocalRouteSelector(s.reference,s.road,s.cfg)
    assert bounded_curvature(rebuilt['xy'],rebuilt['yaw'],s.cfg.route_curvature_limit)
    for i in range(len(rebuilt['xy'])-2):
        path=dict(xy=rebuilt['xy'][i:],yaw=rebuilt['yaw'][i:],global_follow=True)
        pose=np.r_[path['xy'][0],path['yaw'][0],0.]
        assert selector.validate(path,pose,[])==(True,'VALIDATED'),i


def test_extension_keeps_every_existing_solved_heading_and_checks_join(recorded,rebuilt):
    s=recorded;connector=copy.deepcopy(rebuilt);before_xy=connector['xy'].copy();before_yaw=connector['yaw'].copy()
    i=80;pose=np.r_[connector['xy'][i],connector['yaw'][i],0.];station=float(connector['stations'][i])
    path=connector_prefix(connector,s.reference,s.arc,pose,station,35.,s.cfg)
    assert path is not None and len(connector['xy'])>len(before_xy)
    assert np.array_equal(connector['xy'][:len(before_xy)],before_xy)
    assert np.array_equal(connector['yaw'][:len(before_yaw)],before_yaw)
    assert bounded_curvature(connector['xy'],connector['yaw'],s.cfg.route_curvature_limit)
    selector=LocalRouteSelector(s.reference,s.road,s.cfg)
    assert selector.validate(path,pose,[])==(True,'VALIDATED')


def test_discontinuous_future_join_leaves_safe_cache_unchanged():
    cfg=InspectionConfig();x=np.arange(0.,5.01,.25);xy=np.c_[x,np.zeros(len(x))]
    reference=np.r_[xy,np.c_[np.full(20,5.),np.arange(.25,5.01,.25)]]
    arc=np.r_[0.,np.linalg.norm(np.diff(reference,axis=0),axis=1).cumsum()]
    connector=dict(xy=xy.copy(),yaw=np.zeros(len(x)),stations=x.copy(),release_station=5.,max_deviation_m=0.)
    before=copy.deepcopy(connector)
    assert connector_prefix(connector,reference,arc,np.zeros(4),0.,10.,cfg) is None
    for key in ('xy','yaw','stations'):assert np.array_equal(connector[key],before[key])


def test_bad_cached_interval_is_dropped_so_async_refit_can_start(recorded):
    s=recorded
    class Worker:
        def __init__(self):self.calls=0
        def submit(self,*args):self.calls+=1;return Future()
    worker=Worker();selector=LocalRouteSelector(s.reference,s.road,s.cfg,turn_executor=worker)
    selector.turn_cache=dict(xy=s.xy.copy(),yaw=s.yaw.copy(),stations=np.linspace(s.station,s.station+35.,len(s.xy)),
        release_station=s.station+30.,max_deviation_m=1.)
    result=inspect_candidates(s.pose,[],s.cfg,s.reference,reference_source='GLOBAL_PATH')
    selector.update(result,s.pose,[],0.,1)
    assert selector.turn_cache is None and worker.calls==1
