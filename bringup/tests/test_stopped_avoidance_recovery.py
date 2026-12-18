"""Replay the stopped MORAI scene; tests never publish or control a vehicle."""
import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector

ROOT=Path(__file__).resolve().parents[1]


def scene():
    with np.load(ROOT/'tests/fixtures/avoidance_recovery_20261107.npz',allow_pickle=False) as data:
        reference=data['reference'];pose=data['pose'];links=data['link_ids'].tolist()
        objects=json.loads(str(data['objects_json']))
    for obj in objects:
        for key in ('center','size','polygon','velocity'):
            if key in obj and obj[key] is not None:obj[key]=np.asarray(obj[key])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),links)
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05,cruise_mps=50/3.6,
        maximum_horizon_m=100.,horizon_time_s=8.)
    core=LocalRouteSelector(reference,road,cfg,smooth_avoidance_enabled=True,
        avoidance_distance_enabled=True,obstacle_follow_gap_m=2.,fixed_cruise_speed=True)
    return core,pose,objects


def test_recorded_blocked_scene_finds_checked_steering_recovery_and_keeps_speed_cap():
    baseline,pose,objects=scene()
    baseline.stopped_avoidance=lambda *args:None
    report=inspect_candidates(pose,objects,baseline.cfg,baseline.reference,reference_source='GLOBAL_PATH')
    assert baseline.update(report,pose,objects,1.,1)['path'] is None
    core,pose,objects=scene()
    for tick in range(20):
        report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
        output=core.update(report,pose,objects,1.+tick*.2,tick+1)
        if output['path'] is not None:break
    assert output['path'] is not None
    path=output['path']
    assert path['slow_recovery'] and path['recovery_curvature']!=0.
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    assert 0.<output['speed_mps']<=1.
    report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    held=core.update(report,pose,objects,6.,30)
    assert held['path'] is not None and held['path']['slow_recovery']
    assert held['speed_mps']<=1.


def test_recovery_rechecks_changed_obstacles_and_road_and_rejects_high_speed():
    core,pose,objects=scene()
    report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    ref=report['reference'];args=(ref['station'],ref['horizon_m'],ref['lateral'],ref['heading'])
    fast=pose.copy();fast[3]=2.
    assert core.stopped_avoidance(fast,objects,*args) is None
    occupied=objects+[dict(id=999,center=np.r_[pose[:2],1.],size=np.array([20.,20.,2.]),yaw=0.)]
    for _ in range(12):assert core.stopped_avoidance(pose,occupied,*args) is None
    class NoRoad:
        def contains(self,*args):return False
    core.road=NoRoad()
    for _ in range(12):assert core.stopped_avoidance(pose,objects,*args) is None


def test_recorded_recovery_tracks_without_collision_with_runtime_pursuit_settings():
    import math
    from morai_navigation.follower_core import Follower
    from morai_common.collision import collides
    from morai_navigation.lattice_core import vehicle_samples
    core,pose,objects=scene()
    for tick in range(20):
        report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
        output=core.update(report,pose,objects,1.+tick*.2,tick+1)
        if output['path'] is not None:break
    path=output['path'];assert path is not None
    route=np.c_[path['xy'],np.zeros(len(path['xy'])),np.ones(len(path['xy']))]
    follower=Follower(route,3.6,sign=1.,terminal=False,curvature_lookahead=True,
        steering_rate_per_second=2.,lookahead_base_m=2.,lookahead_time_s=.55,
        minimum_lookahead_time_s=1.2,maximum_lookahead_m=12.,
        turn_preview_angle=.35,minimum_lookahead=1.5)
    for tick in range(600):
        speed,steer,stop=follower.command(pose,1,.05,1.+tick*.05)
        assert not stop,follower.reason
        pose[3]=min(1.,speed/3.6)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        assert not collides(pose[None,:2],pose[None,2],objects,core.cfg)
        assert core.road.contains(vehicle_samples(pose[None,:2],pose[None,2],core.cfg),pose[None,2])
    assert follower.progress>20.
    assert follower.cross_track<.1
