"""Static guard reuse must equal the original complete two-pass envelope."""
import copy
import math

import numpy as np
import pytest

import morai_common.safety as safety
from morai_common.collision import collision_mask


def obstacle(x=14.,y=0.,**fields):
    polygon=np.array([[x-1.,y-.5],[x+1.,y-.5],[x+1.,y+.5],[x-1.,y+.5]])
    return dict(center=np.array([x,y,1.]),size=np.array([2.,1.,2.]),yaw=0.,
                polygon=polygon,extra_padding=.35,**fields)


def scene(kind):
    objects=[obstacle(x=20.,y=4.),obstacle(x=28.,y=-2.)]
    if kind=='static_unmeasured':objects[0].pop('polygon')
    if kind=='mixed':objects += [obstacle(x=9.,y=-4.,velocity=np.array([0.,2.])),
        obstacle(x=17.,y=3.,velocity_uncertainty=.3),obstacle(x=23.,y=-3.,turn_rate=.15)]
    if kind=='moving_away':objects += [obstacle(x=5.,velocity=np.array([7.,0.]))]
    if kind=='negative_growth':objects[0]['velocity_uncertainty']=-.4
    return objects


@pytest.mark.parametrize('precise',[False,True])
@pytest.mark.parametrize('kind',['static','static_unmeasured','mixed','moving_away','negative_growth'])
@pytest.mark.parametrize('curvature',[0.,.055])
def test_full_braking_output_equals_original_two_complete_passes(monkeypatch,precise,kind,curvature):
    objects=scene(kind);before=copy.deepcopy(objects)
    envelope=safety.VehicleEnvelope(continuous_polygon_sweep=precise)
    args=([0.,0.,.13,4.],objects,envelope,7.,curvature,.18)
    actual=safety.braking_envelope(*args)
    def original_expression(xy,yaw,all_objects,cfg,times):
        return collision_mask(xy,yaw,all_objects,cfg)|collision_mask(xy,yaw,all_objects,cfg,times)
    monkeypatch.setattr(safety,'_braking_collision_mask',original_expression)
    expected=safety.braking_envelope(*args)
    assert actual==expected
    for original,unchanged in zip(objects,before):
        assert original.keys()==unchanged.keys()
        for key in original:
            assert np.array_equal(original[key],unchanged[key]),key


@pytest.mark.parametrize('precise',[False,True])
def test_static_scene_uses_one_collision_call_and_mixed_scene_predicts_only_changed_subset(monkeypatch,precise):
    real=safety.collision_mask;calls=[]
    def record(xy,yaw,objects,cfg,times=None):
        calls.append((list(objects),times))
        return real(xy,yaw,objects,cfg,times)
    monkeypatch.setattr(safety,'collision_mask',record)
    envelope=safety.VehicleEnvelope(continuous_polygon_sweep=precise)
    static=scene('static_unmeasured')
    safety.braking_envelope([0.,0.,0.,2.],static,envelope,4.)
    assert len(calls)==1 and calls[0][1] is None
    assert all(a is b for a,b in zip(calls[0][0],static))
    calls.clear();mixed=scene('mixed')
    safety.braking_envelope([0.,0.,0.,2.],mixed,envelope,4.)
    assert len(calls)==2 and calls[0][1] is None and calls[1][1] is not None
    assert len(calls[0][0])==len(mixed)
    assert all(a is b for a,b in zip(calls[1][0],mixed[2:]))


@pytest.mark.parametrize('fields,changes',[
    ({},False),({'velocity':np.array([0.,0.,2.])},False),
    ({'velocity':np.array([1e-12,0.])},True),
    ({'velocity_uncertainty':-.4},False),({'velocity_uncertainty':1e-12},True),
    ({'turn_rate':-1e-12},True),({'turn_rate':.2,'size':np.zeros(3)},False),
    ({'velocity':np.array([float('nan'),0.])},True),
    ({'velocity_uncertainty':float('nan')},True),
    ({'turn_rate':float('inf')},True),({'size':np.array([float('inf'),1.,2.])},True)])
def test_prediction_partition_uses_exact_growth_and_keeps_invalid_values_on_legacy_path(fields,changes):
    obj=obstacle();obj.update(fields)
    assert safety._prediction_changes_occupancy(obj) is changes


def test_moving_away_prediction_cannot_erase_dangerous_present_occupancy():
    objects=[obstacle(x=2.,velocity=np.array([20.,0.]))]
    result=safety.braking_envelope([0.,0.,0.,3.],objects,
        safety.VehicleEnvelope(continuous_polygon_sweep=True),6.)
    assert result['emergency'] and result['clearance_m']==0. and result['speed_cap_mps']==0.


def test_empty_scene_still_checks_present_mask_once(monkeypatch):
    calls=[]
    def record(xy,yaw,objects,cfg,times=None):
        calls.append(times);return np.zeros(len(xy),bool)
    monkeypatch.setattr(safety,'collision_mask',record)
    result=safety.braking_envelope([0.,0.,0.,0.],[],safety.VehicleEnvelope(),3.)
    assert calls==[None] and not result['emergency'] and math.isinf(result['safe_speed_limit_mps'])
