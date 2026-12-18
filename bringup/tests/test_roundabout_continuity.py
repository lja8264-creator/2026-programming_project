"""Replay the actual finite-window starvation at the roundabout, without ROS."""
import json
from pathlib import Path
from dataclasses import fields
from concurrent.futures import Future
import numpy as np
import pytest,yaml
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_fit_job import fit_preview_turn
from morai_navigation.turn_connector import TurnSettings

ROOT=Path(__file__).parents[1]


def scene():
    d=json.loads((ROOT/'tests/fixtures/roundabout_continuity.json').read_text())
    params=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['lattice_inspector']['ros__parameters']
    cfg=InspectionConfig(**{f.name:params[f.name]for f in fields(InspectionConfig)if f.name in params})
    cfg.cruise_mps=60/3.6;cfg.minimum_horizon_m=50.;cfg.maximum_horizon_m=100.;cfg.horizon_time_s=8.
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'],cache_static_geometry=True)
    return np.array(d['reference']),np.array(d['pose']),road,cfg


class DelayedExecutor:
    def __init__(self,delay=.3):self.pending=[];self.now=0.;self.calls=0;self.delay=delay
    def submit(self,fn,*args):
        future=Future();self.pending.append((self.now+self.delay,future,fn(*args)));self.calls+=1
        return future
    def advance(self,now):
        self.now=now
        for due,future,value in self.pending:
            if not future.done()and now>=due:future.set_result(value)


@pytest.mark.parametrize('delay',[.3,2.])
def test_recorded_bend_is_solved_before_consuming_safe_prefix(delay):
    ref,pose,road,cfg=scene();pool=DelayedExecutor(delay)
    core=LocalRouteSelector(ref,road,cfg,turn_executor=pool,
        turn_settings=TurnSettings(road_buffer_m=.15,max_solve_s=4.),fixed_cruise_speed=True)
    station=projection(ref,pose)[0]
    core.active=core.global_window(station,35.)
    assert core.validate(core.active,pose,[])[0]
    original_end=core.active['end_station'];extensions=[]
    # Move on the accepted curve, not a path synthesized through the corner.
    # A delayed worker must hand off before the old finite window ends.
    for i in range(120):
        now=i*.1;pool.advance(now)
        result=inspect_candidates(pose,[],cfg,ref,reference_source='GLOBAL_PATH')
        chosen=core.update(result,pose,[],now,i)
        assert chosen['path']is not None,(i,chosen['reason'])
        assert chosen['speed_mps']>0.,(i,chosen['reason'])
        path=chosen['path'];assert core.validate(path,pose,[])[0]
        extensions.append(path['end_station'])
        xy=path['xy'];yaw=path['yaw'];arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        j=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        target=min(arc[-1],arc[j]+.6)
        pose=np.array([np.interp(target,arc,xy[:,0]),np.interp(target,arc,xy[:,1]),np.interp(target,arc,yaw),6.])
    assert max(extensions)>original_end+20.
    # Fresh occupancy still revokes the curve instead of concealing a gap.
    wall=dict(id=99,center=np.r_[pose[:2],1.],size=np.array([20.,20.,2.]),yaw=0.)
    assert not core.validate(path,pose,[wall])[0]


def test_nearby_fit_falls_back_with_only_remaining_worker_budget(monkeypatch):
    import morai_navigation.turn_fit_job as jobs
    calls=[];clock=iter([0.,.6])
    monkeypatch.setattr(jobs.time,'monotonic',lambda:next(clock))
    def fit(*args):
        calls.append((args[5],args[6].max_solve_s));return None if len(calls)==1 else {'fit':True}
    monkeypatch.setattr(jobs,'fit_turn',fit)
    assert fit_preview_turn(np.c_[np.arange(101.),np.zeros(101)],None,None,None,0.,100.,TurnSettings())=={'fit':True}
    assert calls==[(35.,2.),(100.,1.4)]


def test_failed_nearby_fit_cannot_double_the_time_budget(monkeypatch):
    import morai_navigation.turn_fit_job as jobs
    clock=iter([0.,2.01]);calls=[]
    monkeypatch.setattr(jobs.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(jobs,'fit_turn',lambda *a:calls.append(a)or None)
    assert fit_preview_turn(np.c_[np.arange(101.),np.zeros(101)],None,None,None,0.,100.,TurnSettings())is None
    assert len(calls)==1


def test_unusable_cache_cannot_suppress_a_new_fit(monkeypatch):
    from test_async_turn_fit import ControlledExecutor,corner_selector,update
    pool=ControlledExecutor();core=corner_selector(pool);pose=np.array([5.,0.,0.,3.])
    core.turn_cache={'xy':np.array([[5.,0.],[5.25,0.],[5.5,0.]])}
    monkeypatch.setattr(core,'checked_turn_prefix',lambda *args:None)
    chosen=update(core,pose)
    assert chosen['path']is not None
    assert len(pool.calls)==1


def test_worker_copies_committed_geometry_before_fitting():
    from test_async_turn_fit import ControlledExecutor,BroadRoad
    from morai_navigation.turn_fit_job import TurnFitJob
    pool=ControlledExecutor();job=TurnFitJob(pool)
    xy=np.c_[np.arange(40.),np.zeros(40)]
    commitment=dict(xy=xy.copy(),yaw=np.zeros(40),stations=np.arange(40.),max_deviation_m=0.)
    job.poll(xy,np.array([0.,0.,0.,3.]),BroadRoad(),InspectionConfig(),0.,50.,TurnSettings(),0.,commitment)
    commitment['xy'][:]=99.;commitment['yaw'][:]=99.;commitment['stations'][:]=99.
    saved=pool.calls[0][1][-1]
    np.testing.assert_array_equal(saved['xy'],xy)
    assert not saved['yaw'].any() and saved['stations'][-1]==39.


def test_actual_stopped_scene_retires_exhausted_cache_and_accepts_full_curve():
    from test_async_turn_fit import ControlledExecutor
    d=json.loads((ROOT/'tests/fixtures/roundabout_exhausted_cache.json').read_text())
    ref=np.array(d['reference']);pose=np.array(d['pose']);objects=d['objects']
    for ob in objects:
        for key in ('center','size','polygon','velocity'):
            if key in ob:ob[key]=np.array(ob[key])
    _,_,_,cfg=scene();pool=ControlledExecutor()
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'],cache_static_geometry=True)
    core=LocalRouteSelector(ref,road,cfg,turn_executor=pool,
        turn_settings=TurnSettings(road_buffer_m=.15,max_solve_s=4.),fixed_cruise_speed=True)
    points=np.array(d['seed']);xy=points[:,:2];yaw=points[:,2];station=projection(ref,pose)[0]
    stations=np.array([projection(ref,np.r_[pt,angle,0.],station)[0]for pt,angle in zip(xy,yaw)])
    curve=dict(xy=xy,yaw=yaw,stations=stations,release_station=stations[-1]+10.,max_deviation_m=1.,kind='lateral_spline')
    core.turn_cache=curve;core.active=dict(xy=xy,yaw=yaw,offset=0.,end_station=stations[-1],global_follow=True,turn_connector=curve)
    result=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH')
    core.update(result,pose,objects,0.,0)
    assert result['exhausted_turn_cache_retired']
    assert core.turn_cache is None and len(pool.calls)==1
    fn,args=pool.calls[0];fitted=fn(*args)
    assert fitted is not None
    pool.futures[0].set_result(fitted)
    result=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH')
    chosen=core.update(result,pose,objects,.2,1)
    assert chosen['path']is not None and len(chosen['path']['xy'])>80
    assert chosen['speed_mps']>1.
    assert core.validate(chosen['path'],pose,objects)[0]


def test_successful_finite_fit_does_not_back_off_before_its_extension():
    from test_async_turn_fit import ControlledExecutor,BroadRoad
    from morai_navigation.turn_fit_job import TurnFitJob
    pool=ControlledExecutor();job=TurnFitJob(pool);ref=np.c_[np.arange(40.),np.zeros(40)]
    args=(ref,np.array([0.,0.,0.,3.]),BroadRoad(),InspectionConfig(),0.,50.,TurnSettings())
    job.poll(*args,0.)
    result=dict(xy=ref.copy(),stations=ref[:,0].copy())
    pool.futures[0].set_result(result)
    assert job.poll(*args,.2)is result
    job.poll(*args,.3)
    assert len(pool.calls)==2
