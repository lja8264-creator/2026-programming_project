"""Recorded distance-pair dead end must reach physical steering recovery."""
import copy,json,sys
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest,yaml
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.plan_contract import path_status,body_checked_local
from morai_common.collision import trajectory_collides
from test_local_path_executor import executor
from test_return_body_only import side_object
from test_candidate_handoff import fresh
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from replay_offroad_comfort_filter import decode_json_occupancy,yaw_from_quaternion,stamp


def recorded():
    m=json.loads((ROOT/'verification/distance_curve_repair_20261108/scene.json').read_text())
    s=m['/vehicle/state'];p=s['pose']['position']
    pose=np.array([p['x'],p['y'],yaw_from_quaternion(s['pose']['orientation']),s['twist']['linear']['x']])
    ob=m['/safety/current_obstacles'];objects=decode_json_occupancy(ob,stamp(ob));route=m['/planning/route']
    ref=np.array([[p['pose']['position'][k]for k in ('x','y')]for p in route['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),route['link_ids'])
    params=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['lattice_inspector']['ros__parameters']
    cfg=InspectionConfig(**{f.name:params[f.name]for f in fields(InspectionConfig)if f.name in params})
    cfg.cruise_mps=50/3.6
    return LocalRouteSelector(ref,road,cfg,smooth_avoidance_enabled=True,avoidance_distance_enabled=True),pose,objects


def test_recorded_distance_dead_end_finds_and_keeps_a_body_clear_world_curve():
    core,pose,objects=recorded()
    for tick in range(30):
        result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
        out=core.update(result,pose,objects,tick*.2,tick+1)
        if out['path'] is not None:break
    assert out['state']=='FOLLOW_LOCAL' and 1.<out['speed_mps']<=core.cfg.cruise_mps
    path=out['path'];assert path['body_checked_recovery'] and path['recovery_curvature']>0
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    assert not trajectory_collides(path['xy'],path['yaw'],objects,core.cfg,pose[3])
    assert path_status(out['state'],path)=='FOLLOW_LOCAL_BODY_CHECKED'
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    kept=core.update(result,pose,objects,(tick+1)*.2,tick+2)
    assert kept['path']['retained'] and kept['path']['body_checked_recovery']
    assert kept['speed_mps']>1.
    np.testing.assert_array_equal(kept['path']['xy'],path['xy'])
    # An intrusion touching the side, away from the centerline, revokes proof.
    point=path['xy'][30]
    probe=dict(id=999,center=np.r_[point+[.5,0.],1.],size=np.array([.2,.2,1.]),yaw=0.)
    assert not core.validate(path,pose,objects+[probe])[0]


def test_recovery_is_not_a_high_speed_escape():
    core,pose,objects=recorded();pose[3]=2.
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,1)
    assert out['path'] is None and core.recovery_search_cursor==0


@pytest.mark.parametrize('phase',['FOLLOW_LOCAL_BODY_CHECKED','FOLLOW_LOCAL_BODY_CHECKED:BRAKING_PREFIX'])
def test_recovery_body_policy_survives_wire_and_new_side_obstacle(executor,phase):
    n=executor;n.cfg.polyline_local_paths=True
    proposal=copy.deepcopy(n.candidate);proposal.status=phase;n.on_candidate(proposal)
    fresh(n);n.tick();assert n.output.msg.valid and body_checked_local(n.output.msg.status)
    side_object(n);fresh(n);n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION'in n.output.msg.status
