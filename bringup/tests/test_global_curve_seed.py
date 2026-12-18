"""Geometry-only restoration never restores observation or execution authority."""
import copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_navigation.global_curve_seed import (MAX_BYTES,make_context,contexts_match,load_seed,save_seed,build_global_connector)
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.turn_connector import TurnSettings

ROOT=Path(__file__).resolve().parents[1]


class Road:
    def contains(self,p,y):return True


def straight():
    reference=np.c_[np.arange(0.,100.01,.25),np.zeros(401)]
    context=make_context('mgeo_local',1,'a'*64,reference,['a','b'])
    x=np.arange(0.,10.01,.25);seed=dict(xy=np.c_[x,np.zeros(len(x))],yaw=np.zeros(len(x)),context=context)
    return reference,context,seed


def test_goal_tangent_only_allows_numerical_resampling_roundoff():
    _,context,_=straight();rounded=copy.deepcopy(context)
    angle=1e-9;rounded['goal_tangent']=[float(np.cos(angle)),float(np.sin(angle))]
    assert contexts_match(context,rounded)
    changed=copy.deepcopy(context);angle=1e-4
    changed['goal_tangent']=[float(np.cos(angle)),float(np.sin(angle))]
    assert not contexts_match(context,changed)


@pytest.mark.parametrize('version',[True,1.0,2])
def test_non_integer_or_unknown_schema_version_is_not_a_geometry_seed(tmp_path,version):
    _,context,seed=straight();path=tmp_path/'seed.json';save_seed(path,seed,context)
    data=json.loads(path.read_text());data['version']=version;path.write_text(json.dumps(data))
    restored,reason=load_seed(path,context)
    assert restored is None and reason=='SEED_SCHEMA_INVALID'


def build(seed,reference,context,pose=None,objects=None,road=None,horizon=35.):
    cfg=InspectionConfig();road=road or Road();e=LocalRouteSelector(reference,road,cfg)
    return build_global_connector(seed,reference,np.zeros(4) if pose is None else pose,road,cfg,
        objects or [],e.validate,0.,horizon,context)


def test_atomic_roundtrip_contains_geometry_and_context_only(tmp_path):
    reference,context,seed=straight();path=tmp_path/'nested'/'global.json'
    save_seed(path,seed,context);restored,reason=load_seed(path,context)
    assert reason=='SEED_LOADED' and set(restored)=={'xy','yaw','context'}
    np.testing.assert_array_equal(restored['xy'],seed['xy']);np.testing.assert_array_equal(restored['yaw'],seed['yaw'])
    payload=json.loads(path.read_text());assert set(payload)=={'version','context','poses'}
    assert not list(path.parent.glob('.global.json.*'))
    save_seed(path,restored,context);assert load_seed(path,context)[0] is not None


@pytest.mark.parametrize('field,value',[('frame_id','other'),('map_id',2),('map_sha256','b'*64),
    ('goal_xy',[101.,0.]),('goal_tangent',[0.,1.]),('route_links',['x','b'])])
def test_context_changes_reject_loaded_geometry(tmp_path,field,value):
    _,context,seed=straight();path=tmp_path/'seed.json';save_seed(path,seed,context)
    changed=copy.deepcopy(context);changed[field]=value
    assert load_seed(path,changed)==(None,'SEED_CONTEXT_MISMATCH')
    assert not contexts_match(context,changed)


def test_only_exact_passed_prefix_suffix_is_route_compatible():
    _,context,_=straight();old=copy.deepcopy(context);old['route_links']=['passed','a','b']
    assert contexts_match(old,context)
    assert not contexts_match(context,old)
    assert not contexts_match(old,dict(context,route_links=['passed','b']))
    assert not contexts_match(old,dict(context,route_links=[]))


def test_cap_bytes_and_disallow_stored_authority(tmp_path):
    _,context,seed=straight();path=tmp_path/'seed.json';path.write_bytes(b' '* (MAX_BYTES+1))
    assert load_seed(path,context)==(None,'SEED_TOO_LARGE')
    save_seed(path,seed,context);data=json.loads(path.read_text());data['valid']=True;path.write_text(json.dumps(data))
    assert load_seed(path,context)==(None,'SEED_SCHEMA_INVALID')


@pytest.mark.parametrize('fault',['too_many','nan','duplicate','gap','too_short'])
def test_malformed_geometry_is_never_saved(tmp_path,fault):
    _,context,seed=straight()
    if fault=='too_many':seed=dict(xy=np.c_[np.arange(1001)*.25,np.zeros(1001)],yaw=np.zeros(1001))
    elif fault=='nan':seed['yaw'][3]=np.nan
    elif fault=='duplicate':seed['xy'][3]=seed['xy'][2]
    elif fault=='gap':seed['xy'][3,0]+=2.
    elif fault=='too_short':seed=dict(xy=np.zeros((2,2)),yaw=np.zeros(2))
    with pytest.raises(ValueError):save_seed(tmp_path/'seed.json',seed,context)


def test_builder_freshly_checks_curve_and_actual_new_route_join():
    reference,context,seed=straight();connector,reason=build(seed,reference,context)
    assert reason=='SEED_FRESHLY_VALIDATED' and connector['geometry_seed']
    assert connector['stations'][-1]==pytest.approx(35.)
    assert connector['release_station']==pytest.approx(10.)
    assert not np.any(np.diff(connector['stations'])<0)


def test_new_obstacle_current_body_and_road_reject_seed():
    reference,context,seed=straight();obstacle=dict(id=1,center=np.array([6.,0.,1.]),size=np.array([1.,1.,1.]),yaw=0.)
    assert build(seed,reference,context,objects=[obstacle])[0] is None
    obstacle['center'][0]=0.;assert build(seed,reference,context,objects=[obstacle])[0] is None
    class NoRoad:
        def contains(self,p,y):return False
    assert build(seed,reference,context,road=NoRoad())[0] is None


@pytest.mark.parametrize('fault',['sharp_xy_smooth_yaw','smooth_yaw_wrong_xy','reverse_yaw','different_reference_goal'])
def test_xy_yaw_or_reference_context_forgery_is_rejected(fault):
    reference,context,seed=straight()
    if fault=='sharp_xy_smooth_yaw':
        xy=np.r_[np.c_[np.arange(0.,3.01,.25),np.zeros(13)],np.c_[np.full(12,3.),np.arange(.25,3.01,.25)]]
        seed=dict(xy=xy,yaw=np.zeros(len(xy)),context=context)
    elif fault=='smooth_yaw_wrong_xy':seed['yaw']=np.linspace(0.,np.pi/2,len(seed['yaw']))
    elif fault=='reverse_yaw':seed['yaw'][:]=np.pi
    else:reference=reference.copy();reference[-1,0]+=.1
    assert build(seed,reference,context)[0] is None


def test_sequential_projection_cannot_skip_a_self_crossing_route_leg():
    angle=np.linspace(-np.pi/2,3*np.pi/2,160)[1:]
    reference=np.r_[np.c_[np.arange(0.,20.01,.25),np.zeros(81)],
        np.c_[20.+5*np.cos(angle),5.+5*np.sin(angle)],np.c_[np.arange(20.25,100.01,.25),np.zeros(320)]]
    context=make_context('mgeo_local',1,'a'*64,reference,['a','loop','b'])
    x=np.arange(0.,40.01,.25);seed=dict(xy=np.c_[x,np.zeros(len(x))],yaw=np.zeros(len(x)),context=context)
    assert build(seed,reference,context)[0] is None


def test_raw_valid_global_wins_even_over_previously_adopted_restored_seed():
    reference,context,seed=straight();e=LocalRouteSelector(reference,Road(),InspectionConfig(),enable_global_geometry_seed=True)
    assert e.set_global_geometry_seed(seed,context)
    connector,_=build(seed,reference,context);e.turn_cache=connector
    e.active=e.checked_turn_prefix(connector,np.zeros(4),[],0.,35.)
    result=inspect_candidates(np.zeros(4),[],e.cfg,reference,reference_source='GLOBAL_PATH')
    output=e.update(result,np.zeros(4),[],0.,1)
    assert output['path']['raw_global'] and output['state']=='FOLLOW_GLOBAL'
    assert 'global_geometry_seed' not in result


def test_short_seed_remains_finite_nonterminal_before_untrackable_future_corner():
    reference=np.r_[np.c_[np.arange(0.,15.01,.25),np.zeros(61)],np.c_[np.full(180,15.),np.arange(.25,45.01,.25)]]
    context=make_context('mgeo_local',1,'a'*64,reference,['a'])
    x=np.arange(0.,10.01,.25);seed=dict(xy=np.c_[x,np.zeros(len(x))],yaw=np.zeros(len(x)),context=context)
    e=LocalRouteSelector(reference,Road(),InspectionConfig(),turn_settings=TurnSettings(enabled=False),
        enable_global_geometry_seed=True,fixed_cruise_speed=True)
    e.set_global_geometry_seed(seed,context)
    result=inspect_candidates(np.zeros(4),[],e.cfg,reference,reference_source='GLOBAL_PATH')
    output=e.update(result,np.zeros(4),[],0.,1)
    assert output['path'] is not None and output['path']['window_limited'] and not output['terminal']
    assert output['path']['end_station']==pytest.approx(10.5)
    assert 0.<output['speed_mps']<30/3.6
    endpose=np.r_[output['path']['xy'][-1],output['path']['yaw'][-1],0.]
    assert e.finite_prefix_speed(output['path'],endpose,30/3.6)==0.


def attrs(value):
    if isinstance(value,dict):return SimpleNamespace(**{k:attrs(v) for k,v in value.items()})
    if isinstance(value,list):return [attrs(v) for v in value]
    return value


@pytest.fixture(scope='module')
def actual():
    capture=ROOT/'verification/stage2_age_budget_morai_result.json';history=ROOT/'verification/stage2_global_priority_morai_paths.jsonl'
    if not capture.exists() or not history.exists():pytest.skip('Actual frozen-start evidence unavailable')
    m=json.loads(capture.read_text())['last_messages'];pose=np.array(m['decision']['classification_inputs']['pose_m_rad_mps'])
    reference=np.array([[p['pose']['position'][k] for k in ('x','y')] for p in m['route']['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),m['route']['link_ids'])
    rows=[json.loads(line) for line in history.read_text().splitlines()];source=next(r for r in reversed(rows) if r['kind']=='plan' and r['poses'])
    poses=np.array(source['poses']);context=make_context('mgeo_local',1,'a'*64,reference,m['route']['link_ids'])
    seed=dict(xy=poses[:,:2],yaw=poses[:,2],context=context)
    occupancy=attrs(m['objects']);objects,_=decode_occupancy(occupancy,stamp_seconds(occupancy.header.stamp),'mgeo_local',1)
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    return SimpleNamespace(reference=reference,road=road,pose=pose,seed=seed,context=context,objects=objects,cfg=cfg)


def test_actual_stopped_corner_recovers_without_expensive_fit_or_relaxed_checks(actual,monkeypatch):
    import morai_navigation.local_route_core as routes
    s=actual;e=LocalRouteSelector(s.reference,s.road,s.cfg,enable_global_geometry_seed=True)
    e.set_global_geometry_seed(s.seed,s.context)
    def forbidden(*args,**kwargs):raise AssertionError('Restored safe geometry must precede expensive fit')
    monkeypatch.setattr(routes,'fit_turn',forbidden)
    result=inspect_candidates(s.pose,s.objects,s.cfg,s.reference,reference_source='GLOBAL_PATH')
    output=e.update(result,s.pose,s.objects,0.,1)
    assert result['global_path_safety']['reason']=='STEERING_LIMIT' and not result['global_path_safety']['blocked']
    assert result['global_geometry_seed']['accepted'] and output['state']=='FOLLOW_GLOBAL'
    assert e.validate(output['path'],s.pose,s.objects)==(True,'VALIDATED')
    assert output['path']['turn_connector']['geometry_seed'] and e.pass_station is None


def test_feature_default_off_never_adopts_geometry(actual):
    s=actual;e=LocalRouteSelector(s.reference,s.road,s.cfg,turn_settings=TurnSettings(enabled=False))
    assert not e.set_global_geometry_seed(s.seed,s.context)
    result=inspect_candidates(s.pose,s.objects,s.cfg,s.reference,reference_source='GLOBAL_PATH')
    assert e.update(result,s.pose,s.objects,0.,1)['path'] is None


def test_current_global_blockage_cannot_activate_seed_as_avoidance(monkeypatch):
    import morai_navigation.local_route_core as routes
    reference,context,seed=straight();e=LocalRouteSelector(reference,Road(),InspectionConfig(),enable_global_geometry_seed=True)
    e.set_global_geometry_seed(seed,context)
    def forbidden(*args,**kwargs):raise AssertionError('A blocked global cannot authorize a geometry seed')
    monkeypatch.setattr(routes,'build_global_connector',forbidden)
    obstacle=dict(id=1,center=np.array([25.,0.,1.]),size=np.array([4.,1.8,1.]),yaw=0.)
    result=inspect_candidates(np.zeros(4),[obstacle],e.cfg,reference,reference_source='GLOBAL_PATH')
    output=e.update(result,np.zeros(4),[obstacle],0.,1)
    assert result['global_path_safety']['blocked'] and output['state']=='FOLLOW_LOCAL'
    assert not output['path'].get('turn_connector',{}).get('geometry_seed')
    assert 'global_geometry_seed' not in result
