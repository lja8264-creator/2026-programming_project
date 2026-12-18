"""Closed-loop delayed steering and global reacquisition, with real road checks."""
import math,json
from pathlib import Path
import numpy as np
import pytest,yaml
from morai_navigation.follower_core import Follower
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import vehicle_samples
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('delay',[0,2])
def test_configured_predictive_pursuit_tracks_recorded_corner_inside_road(delay):
    data=np.load(ROOT/'verification/corner_control_60_20261108/recorded_corner.npz')
    xy=data['xy'];ego=data['pose'].copy();p=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['path_tracker']['ros__parameters']
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['links'].tolist())
    f=Follower(np.c_[xy,np.zeros((len(xy),2))],60.,sign=1.,curvature_lookahead=True,terminal=False,
        minimum_lookahead=p['minimum_lookahead_m'],**{k:p[k]for k in ['control_prediction_s','turn_preview_angle','steering_rate_per_second','lookahead_base_m','lookahead_time_s','minimum_lookahead_time_s','maximum_lookahead_m']})
    history=[ego.copy()]*(delay+1);actuators=[0.]*(delay+1);distance=0.;error=0.
    for i in range(700):
        history.append(ego.copy());_,steer,stop=f.command(history[-delay-1],0,.05,1000+i*.05)
        assert not stop,f.reason
        actuators.append(steer);steer=actuators[-delay-1]
        ego[3]+=np.clip(30/3.6-ego[3],-.1,.1);ds=ego[3]*.05
        k=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+k*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=k*ds;distance+=ds
        error=max(error,float(np.linalg.norm(xy-ego[:2],axis=1).min()))
        assert road.contains(vehicle_samples(ego[None,:2],ego[None,2],InspectionConfig(),0.),ego[None,2])
        if distance>55:break
    assert distance>55 and error<.4

def core():
    ref=np.c_[np.arange(0,120,.25),np.zeros(480)]
    rows=[dict(idx='a',points=[[-20.,0.,0.],[200.,0.,0.]],width_start=3.5,width_end=3.5)]
    return LocalRouteSelector(ref,LatticeRoad(rows,['a']),InspectionConfig(global_entry_distance_m=1.,global_entry_heading_rad=.4))

@pytest.mark.parametrize('offset,expected',[(.65,'VALIDATED'),(.9,'CURRENT_BODY_OUTSIDE_ROAD'),(1.1,'ENTRY_MISMATCH')])
def test_small_global_error_reacquires_but_body_road_still_applies(offset,expected):
    c=core();path=c.global_window(10,35);pose=np.array([10.,offset,0.,2.])
    assert c.validate(path,pose,[])[1]==expected
    if offset==.65:assert c.validate(dict(path,return_path=True),pose,[])[1]=='ENTRY_MISMATCH'

@pytest.mark.parametrize('bad',[-.1,.26,float('nan')])
def test_invalid_prediction_cannot_start_controller(bad):
    with pytest.raises(ValueError):Follower(np.c_[np.arange(20.),np.zeros((20,3))],control_prediction_s=bad)

@pytest.mark.parametrize('delay',[0,2])
def test_predictive_pursuit_mild_s_curve_at_sixty(delay):
    x=np.arange(0.,180.,.2);xy=np.c_[x,2*np.sin(2*np.pi*x/100.)]
    ego=np.array([0.,0.,math.atan(4*np.pi/100.),60/3.6])
    f=Follower(np.c_[xy,np.zeros((len(xy),2))],60.,sign=1.,curvature_lookahead=True,
        turn_preview_angle=.35,minimum_lookahead=1.5,steering_rate_per_second=2.,
        lookahead_time_s=.55,minimum_lookahead_time_s=.6,maximum_lookahead_m=12.,
        control_prediction_s=.1,terminal=False)
    history=[ego.copy()]*(delay+1);actuators=[0.]*(delay+1)
    for i in range(170):
        history.append(ego.copy());_,steer,stop=f.command(history[-delay-1],0,.05,1000+i*.05)
        assert not stop,f.reason
        actuators.append(steer);steer=actuators[-delay-1];ds=ego[3]*.05
        k=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+k*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=k*ds
        assert np.linalg.norm(xy-ego[:2],axis=1).min()<.35

@pytest.mark.parametrize('remaining',[.15,.5,.9,1.5])
def test_delay_prediction_does_not_pass_finite_endpoint(remaining):
    from morai_navigation.pursuit_geometry import pursuit_geometry,PurePursuitSettings
    xy=np.c_[np.arange(0.,10.01,.1),np.zeros(101)];arc=xy[:,0]
    pose=np.array([10.-remaining,0.,0.,60/3.6])
    geometry=pursuit_geometry(xy,arc,np.zeros(101),10.-remaining,pose,
        PurePursuitSettings(control_prediction_s=.1),current_curvature=0.)
    assert geometry.trackable
