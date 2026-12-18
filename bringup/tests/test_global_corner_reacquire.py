"""Small GLOBAL tracking error must recover without relaxing body/road limits."""
import json,math,sys,copy
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest,yaml
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import projection,vehicle_samples
from morai_navigation.follower_core import Follower
from test_local_path_executor import executor
from test_candidate_handoff import fresh
from test_return_body_only import side_object
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from replay_offroad_comfort_filter import yaw_from_quaternion,decode_json_occupancy,stamp


def recorded():
    m=json.loads((ROOT/'verification/corner_exit_reacquire_20261108/scene.json').read_text());s=m['/vehicle/state'];p=s['pose']['position']
    pose=np.array([p['x'],p['y'],yaw_from_quaternion(s['pose']['orientation']),s['twist']['linear']['x']])
    route=m['/planning/route'];ref=np.array([[p['pose']['position'][k]for k in ('x','y')]for p in route['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),route['link_ids'],cache_static_geometry=True)
    params=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['lattice_inspector']['ros__parameters']
    cfg=InspectionConfig(**{f.name:params[f.name]for f in fields(InspectionConfig)if f.name in params});cfg.cruise_mps=60/3.6
    ob=m['/safety/current_obstacles'];objects=decode_json_occupancy(ob,stamp(ob))
    return LocalRouteSelector(ref,road,cfg,fixed_cruise_speed=True),pose,objects,m


def test_recorded_534mm_error_keeps_immutable_global_path():
    core,pose,objects,_=recorded();station,*_=projection(core.reference,pose)
    path=core.global_window(station,35.);original=path['xy'].copy()
    core.cfg.global_entry_distance_m=.5
    assert core.validate(path,pose,objects)==(False,'ENTRY_MISMATCH')
    core.cfg.global_entry_distance_m=1.
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,1)
    assert out['state']=='FOLLOW_GLOBAL' and out['path']['global_follow'] and out['speed_mps']>0
    np.testing.assert_array_equal(path['xy'],original)
    # The expanded tolerance is not a permission for a lateral return path.
    assert core.validate(dict(path,return_path=True),pose,objects)==(False,'ENTRY_MISMATCH')


@pytest.mark.parametrize('delay',[0,2,4])
@pytest.mark.parametrize('road_cruise',[False,True])
def test_corner_exit_unwinds_held_steering_and_converges_without_road_exit(delay,road_cruise):
    from test_angle_corner_speed import settings
    from morai_navigation.curve_speed_preview import curve_speed_preview
    core,pose,objects,m=recorded();station,*_=projection(core.reference,pose);path=core.global_window(station,70.);xy=path['xy']
    f=Follower(np.c_[xy,np.zeros((len(xy),2))],60.,sign=1.,curvature_lookahead=True,turn_preview_angle=.35,
        minimum_lookahead=1.5,steering_rate_per_second=2.,lookahead_time_s=.55,minimum_lookahead_time_s=.6,maximum_lookahead_m=12.,terminal=False)
    f.steer=m['/navigation/controller_status']['last_emitted_steer'];ego=pose.copy();ego[3]=0.
    history=[ego.copy()]*(delay+1);commands=[f.steer]*(delay+1);distance=0.
    for i in range(500):
        history.append(ego.copy());_,steer,stop=f.command(history[-delay-1],0,.05,1000.+i*.05)
        assert not stop,f.reason
        commands.append(steer);steer=commands[-delay-1]
        target=0. if f.reason=='ALIGN_STEERING' else (
            curve_speed_preview(core.reference,ego,60/3.6,settings())['limit_mps'] if road_cruise else 30/3.6)
        ego[3]+=np.clip(target-ego[3],-.1,.1)
        ds=ego[3]*.05;k=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+k*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=k*ds;distance+=ds
        assert core.road.contains(vehicle_samples(ego[None,:2],ego[None,2],core.cfg,0.),ego[None,2])
        if distance>30.:break
    assert distance>30 and np.linalg.norm(xy-ego[:2],axis=1).min()<(.35 if road_cruise else .2)


def straight_core():
    ref=np.c_[np.arange(0.,120.,.25),np.zeros(480)]
    rows=[dict(idx='a',points=[[-20.,0.,0.],[200.,0.,0.]],width_start=3.5,width_end=3.5)]
    cfg=InspectionConfig(global_entry_distance_m=1.,global_entry_heading_rad=.4)
    return LocalRouteSelector(ref,LatticeRoad(rows,['a']),cfg)


@pytest.mark.parametrize('offset,reason',[(.65,'VALIDATED'),(.9,'CURRENT_BODY_OUTSIDE_ROAD'),(1.1,'ENTRY_MISMATCH')])
def test_tracking_tolerance_never_bypasses_actual_road(offset,reason):
    c=straight_core();assert c.validate(c.global_window(10.,35.),np.array([10.,offset,0.,2.]),[])[1]==reason


def test_new_body_obstacle_still_revokes_global_path(executor):
    n=executor;n.cfg.global_entry_distance_m=1.;n.cfg.global_entry_heading_rad=.4
    n.state.pose.position.y=.6;fresh(n);n.tick();assert n.output.msg.valid
    side_object(n,y=.8);fresh(n);n.tick()
    assert n.output.msg.blocked and 'BODY'in n.output.msg.status


def test_small_radius_corner_gets_extra_cap_without_slowing_mild_bends():
    from test_angle_corner_speed import settings,bend
    from morai_navigation.curve_speed_preview import curve_speed_preview
    tight=curve_speed_preview(bend(90,radius=7.),[0.,0.,0.,60/3.6],60/3.6,settings())
    assert tight['tight_corner_limit_applied'] and 15.<tight['limit_mps']*3.6<24.
    mild=curve_speed_preview(bend(20,radius=100.),[0.,0.,0.,60/3.6],60/3.6,settings())
    assert mild['limit_mps']*3.6>59. and not mild['tight_corner_limit_applied']
