"""Optional actual-pose rollout supplements, never replaces, original guards."""
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import GuardPreviewSettings,guard_speed_preview,_controller_rollouts
from morai_navigation.pursuit_geometry import PurePursuitSettings
from test_guard_preview_near_samples import synthetic,assert_original_samples_retained,PP


def straight(length=200.):
    x=np.arange(0.,length+.001,.25)
    return np.c_[x,np.zeros(len(x))],x,np.zeros(len(x))


def test_straight_rollout_matches_exact_translation_and_time():
    xy,arc,k=straight()
    samples,skipped=_controller_rollouts(xy,arc,k,0.,[0.,0.,0.,4.],[.5,3.],PP,0.,0.)
    assert not skipped and len(samples)==2
    for sample in samples:
        np.testing.assert_allclose(sample['pose'],[sample['station_m'],0.,0.,4.],rtol=0.,atol=1e-12)
        assert sample['arrival_s']==pytest.approx(sample['station_m']/4.)
        assert sample['curvature']==0. and sample['steps']<=256


def test_rollout_uses_configured_slew_and_preserves_initial_actuator_state():
    xy,arc,k=straight();settings=replace(PP,steering_rate_per_second=.1)
    held=math.tan(.5*settings.max_steer_rad)/settings.wheelbase
    samples,skipped=_controller_rollouts(xy,arc,k,0.,[0.,0.,0.,4.],[.5],settings,held,0.)
    assert not skipped
    normalized=math.atan(samples[0]['curvature']*settings.wheelbase)/settings.max_steer_rad
    assert abs(normalized-.5)<=settings.steering_rate_per_second*samples[0]['arrival_s']+1e-12
    assert samples[0]['pose'][2]>0.


@pytest.mark.parametrize('fault,expected',[
    ('zero_speed','LOW_SPEED'),('low_speed','LOW_SPEED'),('no_controller','SHARED_CONTROLLER_UNAVAILABLE'),
    ('no_held','INITIAL_STEERING_UNAVAILABLE'),('backward','CONTROLLER_TARGET_UNTRACKABLE'),
    ('endpoint','CONTROLLER_ENDPOINT'),('far','STEP_BUDGET')])
def test_unavailable_future_motion_is_bounded_without_invented_pose(fault,expected):
    xy,arc,k=straight();pose=np.array([0.,0.,0.,4.]);progress=0.;settings=PP;held=0.;stations=[3.]
    if fault=='zero_speed':pose[3]=0.
    if fault=='low_speed':pose[3]=.1
    if fault=='no_controller':settings=None
    if fault=='no_held':held=None
    if fault=='backward':pose[2]=math.pi
    if fault=='endpoint':pose[0]=arc[-1]-.2;progress=pose[0]
    if fault=='far':pose[3]=.3;stations=[100.]
    samples,skipped=_controller_rollouts(xy,arc,k,progress,pose,stations,settings,held,0.)
    assert samples==[] and skipped==[expected]


def test_invalid_rollout_flag_is_rejected():
    for value in (1,'true',None):
        with pytest.raises(ValueError):GuardPreviewSettings(controller_rollout=value).validate()


def test_default_disabled_and_enabled_moving_case_preserve_every_original_sample():
    objects=[dict(id=1,center=np.array([11.,5.,1.]),size=np.array([.2,.2,1.]),yaw=0.,
                  velocity=np.array([.1,-.2]),velocity_uncertainty=.05,turn_rate=.02)]
    old,xy,yaw,_=synthetic(objects,GuardPreviewSettings(near_samples_m=(.5,3.)))
    pose=[0.,0.,float(yaw[0]),4.]
    old=guard_speed_preview(xy,yaw,pose,objects,VehicleEnvelope(),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.)),pursuit_settings=PP,measured_curvature=.01,commanded_curvature=0.)
    enabled=guard_speed_preview(xy,yaw,pose,objects,VehicleEnvelope(),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.),controller_rollout=True),
        pursuit_settings=PP,measured_curvature=.01,commanded_curvature=0.)
    assert_original_samples_retained(old,enabled)
    assert old['controller_rollout_samples']==[] and not old['controller_rollout_enabled']
    assert 0<len(enabled['controller_rollout_samples'])<=4
    assert enabled['evaluated_arcs']-old['evaluated_arcs']<=4
    assert {s['curvature_bias'] for s in enabled['controller_rollout_samples']}=={0.,.01}


def test_missing_initial_steering_keeps_original_preview_instead_of_stopping():
    old,xy,yaw,objects=synthetic(settings=GuardPreviewSettings(near_samples_m=(.5,3.)))
    result=guard_speed_preview(xy,yaw,[0.,0.,float(yaw[0]),4.],objects,VehicleEnvelope(),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.),controller_rollout=True),pursuit_settings=PP)
    assert_original_samples_retained(old,result)
    assert result['speed_limit_mps']==old['speed_limit_mps']
    assert result['controller_rollout_skipped']==['INITIAL_STEERING_UNAVAILABLE']


def test_recorded_heading_error_requires_positive_cap_where_ideal_future_is_clear():
    root=Path(__file__).resolve().parents[1];fixture=root/'verification/stage2_continuous_latch_exact.json'
    if not fixture.exists():pytest.skip('Optional recorded actual-scene artifact is absent')
    event=json.loads(fixture.read_text());snapshot=json.loads((root/'verification/stage2_continuous_morai_stop_2.json').read_text())['messages']
    saved=snapshot['decision']['guard_speed_preview']
    trace=[json.loads(line) for line in (root/'verification/stage2_continuous_morai.jsonl').open()]
    pose=min(trace,key=lambda row:abs(row['wall']-saved['input_state_stamp_s']))['pose']
    paths=[json.loads(line) for line in (root/'verification/stage2_continuous_morai_paths.jsonl').open()]
    path=max((p for p in paths if p['kind']=='plan' and p.get('valid') and p.get('poses') and p['wall']<=saved['input_evaluated_at_s']),key=lambda p:p['wall'])
    geometry=np.asarray(path['poses'],float);objects=[]
    for value in event['objects']:
        obj=dict(value)
        for key in ('center','size','polygon','velocity'):
            if obj.get(key) is not None:obj[key]=np.asarray(obj[key],float)
        objects.append(obj)
    kwargs=dict(pursuit_settings=PP,measured_curvature=saved['measured_curvature'],commanded_curvature=saved['commanded_curvature'])
    old=guard_speed_preview(geometry[:,:2],geometry[:,2],pose,objects,VehicleEnvelope(**event['vehicle_envelope']),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.)),**kwargs)
    result=guard_speed_preview(geometry[:,:2],geometry[:,2],pose,objects,VehicleEnvelope(**event['vehicle_envelope']),30./3.6,.5,
        GuardPreviewSettings(near_samples_m=(.5,3.),controller_rollout=True),**kwargs)
    assert_original_samples_retained(old,result)
    assert old['speed_limit_mps']==pytest.approx(3.893746508378798,abs=1e-12)
    assert result['speed_limit_mps']==pytest.approx(3.6,abs=1e-12)
    ideal=next(s for s in result['samples'] if s['station_m']==3.)
    actual=next(s for s in result['controller_rollout_samples'] if s['station_m']==3. and s['curvature_bias']==0.)
    assert ideal['clearance_m'] is None and actual['clearance_m'] is not None
    assert abs(actual['curvature'])>.03 and result['speed_limit_mps']>0.


def test_full_horizon_rollout_checks_past_three_metres_without_dropping_cases():
    xy,arc,k=straight(120.);pose=[0.,0.,0.,8.]
    objects=[dict(center=np.array([200.,100.,1.]),size=np.array([1.,1.,2.]),yaw=0.)]
    old=guard_speed_preview(xy,k,pose,objects,VehicleEnvelope(),50/3.6,.5,
        GuardPreviewSettings(controller_rollout=True,near_samples_m=(.5,3.)),pursuit_settings=PP,commanded_curvature=0.)
    new=guard_speed_preview(xy,k,pose,objects,VehicleEnvelope(),50/3.6,.5,
        GuardPreviewSettings(controller_rollout=True,controller_rollout_full_horizon=True,near_samples_m=(.5,3.)),pursuit_settings=PP,commanded_curvature=0.)
    assert max(s['station_m']for s in new['controller_rollout_samples'])>25.
    assert len(new['samples'])==len(old['samples'])
    assert new['speed_limit_mps']==old['speed_limit_mps']==50/3.6
