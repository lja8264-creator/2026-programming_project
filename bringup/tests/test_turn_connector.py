"""Recorded KATRI corner: fit, retain and track within physical steering/road limits."""
import math,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from morai_navigation.planner_core import Planner
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import TurnSettings
from morai_navigation.lattice_core import vehicle_samples
from morai_navigation.follower_core import Follower

@pytest.fixture(scope='module')
def scene():
    folder=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri'
    pose=np.array([139.95932,1575.12195,math.radians(93.53),0.])
    ref,ids=Planner(folder/'link_set.json').route(pose[:3],[144.2198486328125,1455.68408203125,1.5872689612430615],lane_change_penalty_m=16.6666666667)
    road=LatticeRoad(json.loads((folder/'link_set.json').read_text()),ids)
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    return ref,road,cfg,pose


def update(e,pose,objects,t):
    result=inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    return result,e.update(result,pose,objects,t,int(t*10))


def test_recorded_corner_is_repaired_without_changing_map_or_physical_limits(scene):
    ref,road,cfg,pose=scene;before=ref.copy();allowed=road.allowed_links
    off=LocalRouteSelector(ref,road,cfg,turn_settings=TurnSettings(enabled=False))
    _,old=update(off,pose,[],0.);assert old['path'] is None and 'STEERING_LIMIT' in old['reason']
    e=LocalRouteSelector(ref,road,cfg);result,chosen=update(e,pose,[],0.)
    assert chosen['state']=='FOLLOW_GLOBAL' and chosen['speed_mps']>0.
    p=chosen['path'];assert p.get('turn_connector') is not None
    assert e.validate(p,pose,[])[0]
    assert road.contains(vehicle_samples(p['xy'],p['yaw'],cfg),p['yaw'])
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p['xy'],axis=0),axis=1))]
    assert np.abs(np.gradient(p['yaw'],s)).max()<=cfg.route_curvature_limit
    assert np.abs(np.diff(p['yaw'])/np.diff(s)).max()<=cfg.route_curvature_limit
    # A cropped path starts at a moving vehicle. Its one-sided derivative
    # must also stay within the same limit; no fresh recheck may invent a kink.
    full=p['turn_connector']
    for i in range(0,len(full['xy'])-3,7):
        fragment=dict(xy=full['xy'][i:],yaw=full['yaw'][i:],global_follow=True)
        car=np.r_[full['xy'][i],full['yaw'][i],0.]
        assert e.validate(fragment,car,[])[0]
    assert p['turn_connector']['max_deviation_m']<=1.3 and cfg.margin==.25
    assert result['paths'][3]['state']=='BLUE' and result['paths'][3]['geometry_valid']
    assert sum(p['state']=='BLUE' for p in result['paths'])==1
    assert np.array_equal(ref,before) and road.allowed_links==allowed


def test_repaired_curve_is_retained_and_a_new_blocking_object_still_stops(scene):
    ref,road,cfg,pose=scene;e=LocalRouteSelector(ref,road,cfg);_,x=update(e,pose,[],0.)
    curve=x['path']['turn_connector'];_,again=update(e,pose,[],.2)
    assert again['path']['turn_connector'] is curve
    assert again['reason']=='Keep curvature-feasible global connector'
    wall=dict(id=99,center=np.r_[pose[:2]+[0.,15.],1.],size=np.array([40.,4.,2.]),yaw=0.)
    _,blocked=update(e,pose,[wall],.4)
    assert blocked['path'] is None and blocked['speed_mps']==0.


def test_optimizer_cannot_create_a_road_when_constraints_are_infeasible(scene):
    ref,_,cfg,pose=scene
    class NoRoad:
        def contains(self,fp,yaw):return False
        def clearance(self,fp,yaw):return np.full(fp.shape[:-1],-1.)
    e=LocalRouteSelector(ref,NoRoad(),cfg,turn_settings=TurnSettings(max_iterations=3))
    _,result=update(e,pose,[],0.);assert result['path'] is None


def test_junction_pavement_accepts_body_corner_but_not_an_extra_centerline(scene):
    _,road,cfg,_=scene
    car=np.array([139.732452,1604.744263,math.radians(75.72),0.])
    footprint=vehicle_samples(car[None,:2],car[None,2],cfg)
    assert 'A219BS010609' in road.junction.links
    assert 'A219BS010429' not in road.junction.links  # Ordinary road is not a junction surface.
    assert road.contains(footprint,car[None,2])
    # The same paved point is not permission to move the vehicle center into
    # a crossing lane; only the body-corner query gets junction surface space.
    corner=footprint[:,8:9,:]
    assert not road.contains(corner,car[None,2])
    assert road.clearance(footprint,car[None,2]).min()>=0.


@pytest.mark.parametrize('initial_speed',[0.,30/3.6])
def test_closed_loop_passes_recorded_corner_without_stop_or_body_leaving_road(scene,initial_speed):
    ref,road,cfg,start=scene;pose=start.copy();pose[3]=initial_speed;e=LocalRouteSelector(ref,road,cfg)
    steer=0.;progress=0.;connectors=set()
    for k in range(1600):
        if k%4==0:
            result,chosen=update(e,pose,[],k*.05)
            assert chosen['path'] is not None,(pose,chosen)
            p=chosen['path'];progress=result['reference']['station']
            if p.get('turn_connector') is not None:connectors.add(id(p['turn_connector']))
            follower=Follower(np.c_[p['xy'],np.zeros((len(p['xy']),2))],30.,sign=1,curvature_lookahead=True)
            follower.steer=steer
        speed,steer,stop=follower.command(pose,0,.05);assert not stop,follower.reason
        target=min(speed/3.6,chosen['speed_mps']);pose[3]+=np.clip(target-pose[3],-.15,.05)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        assert road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg),pose[None,2]),('Body outside road',pose,progress)
        if progress>60.:break
    assert progress>60. and len(connectors)==1


def test_entry_from_stopped_inside_corner_has_exact_pose_anchor_and_bounded_runtime(scene):
    folder=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri'
    pose=np.array([139.73245239257812,1604.7442626953125,math.radians(75.72),0.])
    ref,ids=Planner(folder/'link_set.json').route(pose[:3],[144.2198486328125,1455.68408203125,1.5872689612430615],lane_change_penalty_m=16.6666666667)
    road=LatticeRoad(json.loads((folder/'link_set.json').read_text()),ids);cfg=scene[2]
    e=LocalRouteSelector(ref,road,cfg);_,x=update(e,pose,[],0.)
    p=x['path'];assert p is not None and p['turn_connector']['kind']=='pose_quintic'
    assert np.linalg.norm(p['xy'][0]-pose[:2])<1e-6
    assert e.validate(p,pose,[])[0]
    follower=Follower(np.c_[p['xy'],np.zeros((len(p['xy']),2))],30.,sign=1,curvature_lookahead=True)
    speed,steer,stop=follower.command(pose,0,.05)
    assert speed==0. and not stop and follower.reason=='ALIGN_STEERING'
    assert abs(steer)>0.  # Steering prepares without commanding acceleration.
    # Exhausting the optimizer budget can never return an unchecked curve.
    tiny=LocalRouteSelector(ref,road,cfg,turn_settings=TurnSettings(max_solve_s=1e-9))
    _,blocked=update(tiny,pose,[],0.);assert blocked['path'] is None
