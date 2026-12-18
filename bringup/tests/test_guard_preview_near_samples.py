"""Extra bounded near samples supplement every original braking hypothesis.

Recorded pre-event states below use the later latch's frozen occupancy. They
prove a preview sampling difference, not actual earlier inputs or plant safety.
"""
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from morai_common.collision import collides
from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import GuardPreviewSettings,guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings


PP=PurePursuitSettings(curvature_lookahead=True,acceleration_mps2=2.,steering_rate_per_second=2.)


def synthetic(objects=None,settings=None,pp=PP):
    x=np.arange(0.,35.01,.25);xy=np.c_[x,3.*np.sin(x/6.)]
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    pose=[0.,0.,float(yaw[0]),4.]
    objects=objects if objects is not None else [dict(id=1,center=np.array([11.,5.,1.]),size=np.array([.2,.2,1.]),yaw=0.)]
    preview=guard_speed_preview(xy,yaw,pose,objects,VehicleEnvelope(),30./3.6,.5,settings,pursuit_settings=pp)
    return preview,xy,yaw,objects


def assert_original_samples_retained(original,extended):
    old={sample['station_m']:sample for sample in original['samples']}
    new={sample['station_m']:sample for sample in extended['samples']}
    assert old.keys()<=new.keys()
    assert all(new[station]==sample for station,sample in old.items())
    assert len(new)-len(old)<=2 and len(new)<=8
    assert extended['speed_limit_mps']<=original['speed_limit_mps']


def test_default_preserves_recorded_legacy_synthetic_cap_and_original_six_slots():
    result,_,_,_=synthetic()
    assert result['speed_limit_mps']==pytest.approx(3.712023651093923,abs=1e-12)
    assert result['base_sample_budget']==6 and result['near_sample_budget']==0
    assert result['configured_near_sample_stations_m']==[]
    assert result['added_near_sample_stations_m']==[]
    assert result['base_sample_stations_m']==[sample['station_m'] for sample in result['samples']]
    assert len(result['samples'])<=6


def test_safe_bending_path_has_a_real_braking_gap_between_original_samples():
    old,xy,yaw,objects=synthetic()
    new,_,_,_=synthetic(settings=GuardPreviewSettings(near_samples_m=(.5,3.)))
    assert not collides(xy,yaw,objects,VehicleEnvelope())
    assert_original_samples_retained(old,new)
    assert new['added_near_sample_stations_m']==[.5,3.]
    assert new['speed_limit_mps']==pytest.approx(2.3607881008493905,abs=1e-12)
    assert 0.<new['speed_limit_mps']<old['speed_limit_mps']-1.


@pytest.mark.parametrize('controller',[False,True])
@pytest.mark.parametrize('max_samples',[4,6])
def test_present_and_moving_forecasts_keep_every_original_hypothesis(controller,max_samples):
    objects=[dict(id=1,center=np.array([11.,5.,1.]),size=np.array([.2,.2,1.]),yaw=0.,
                  velocity=np.array([.1,-.2]),velocity_uncertainty=.05,turn_rate=.02)]
    settings=GuardPreviewSettings(max_samples=max_samples)
    old,_,_,_=synthetic(objects,settings,PP if controller else None)
    new,_,_,_=synthetic(objects,replace(settings,near_samples_m=(.5,3.)),PP if controller else None)
    assert_original_samples_retained(old,new)
    assert new['base_sample_budget']==max_samples and new['near_sample_budget']==2


@pytest.mark.parametrize('near',[(-.1,),(.5,3.,4.),(math.nan,),(math.inf,),(100.001,),('3',),(True,),[.5,3.]])
def test_extra_budget_and_station_values_are_validated(near):
    with pytest.raises(ValueError):GuardPreviewSettings(near_samples_m=near).validate()


def test_zero_duplicates_outside_horizon_and_endpoint_keep_original_rules():
    old,_,_,_=synthetic()
    duplicate,_,_,_=synthetic(settings=GuardPreviewSettings(near_samples_m=(0.,0.)))
    assert_original_samples_retained(old,duplicate)
    assert duplicate['added_near_sample_stations_m']==[]
    far,_,_,_=synthetic(settings=GuardPreviewSettings(near_samples_m=(100.,100.)))
    assert_original_samples_retained(old,far)
    assert far['added_near_sample_stations_m']==[]
    xy=np.c_[np.arange(0.,1.51,.25),np.zeros(7)]
    objects=[dict(id=1,center=np.array([20.,30.,1.]),size=np.ones(3),yaw=0.)]
    short=guard_speed_preview(xy,np.zeros(7),[0.,0.,0.,1.],objects,VehicleEnvelope(),2.,.5,
        GuardPreviewSettings(near_samples_m=(.5,1.25)),pursuit_settings=PP)
    assert .5 in short['added_near_sample_stations_m']
    assert 1.25 not in [sample['station_m'] for sample in short['samples']]
    assert all(sample['station_m']<=.85 for sample in short['samples'])


def test_clear_straight_still_requests_thirty_with_near_checks_enabled():
    xy=np.c_[np.arange(0.,100.25,.25),np.zeros(401)]
    objects=[dict(id=1,center=np.array([20.,30.,1.]),size=np.ones(3),yaw=0.)]
    for near in ((),(.5,3.)):
        result=guard_speed_preview(xy,np.zeros(len(xy)),[0.,0.,0.,30./3.6],objects,VehicleEnvelope(),30./3.6,.5,
            GuardPreviewSettings(near_samples_m=near),pursuit_settings=PP)
        assert result['speed_limit_mps']==30./3.6 and result['reason']=='GUARD_PREVIEW_CLEAR'


def test_recorded_earlier_npc_state_with_frozen_later_objects_gets_positive_earlier_cap():
    root=Path(__file__).resolve().parents[1];fixture=root/'verification/stage2_two_latches_quadratic_replay.json'
    if not fixture.exists():pytest.skip('Optional actual-scene replay artifact is absent')
    record=json.loads(fixture.read_text())['reports'][0];event=record['event']
    state=min(record['rows'],key=lambda row:abs(row['before_event_s']-1.))
    paths=[json.loads(line) for line in (root/'verification/stage2_avoidance_priority_morai_paths.jsonl').open()]
    path=max((p for p in paths if p['kind']=='plan' and p.get('valid') and p.get('poses') and p['wall']<=state['wall']),key=lambda p:p['wall'])
    geometry=np.asarray(path['poses'],float);objects=[]
    for value in event['objects']:
        obj=dict(value)
        for key in ('center','size','polygon','velocity'):
            if obj.get(key) is not None:obj[key]=np.asarray(obj[key],float)
        objects.append(obj)
    kwargs=dict(pursuit_settings=PP,measured_curvature=state['measured_curvature'],commanded_curvature=state['commanded_curvature'])
    old=guard_speed_preview(geometry[:,:2],geometry[:,2],state['pose'],objects,VehicleEnvelope(**event['vehicle_envelope']),30./3.6,.5,**kwargs)
    new=guard_speed_preview(geometry[:,:2],geometry[:,2],state['pose'],objects,VehicleEnvelope(**event['vehicle_envelope']),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.)),**kwargs)
    assert_original_samples_retained(old,new)
    assert old['speed_limit_mps']==pytest.approx(4.373713855624086,abs=1e-12)
    assert new['speed_limit_mps']==pytest.approx(4.172818744010409,abs=1e-12)
    assert new['speed_limit_mps']>0.
