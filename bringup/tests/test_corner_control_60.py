"""Recorded corner geometry and requested 60km/h cruise/faster acceleration."""
import math,shlex,json
from pathlib import Path
import numpy as np
import pytest,yaml,rclpy
from morai_navigation.follower_core import Follower
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import vehicle_samples
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.curve_speed_preview import curve_speed_preview
from morai_vehicle_interface.longitudinal_control import SpeedPID
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
from test_angle_corner_speed import bend,settings
ROOT=Path(__file__).resolve().parents[1]


def profile():return yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())


@pytest.mark.parametrize('delay_steps',[0,2])
def test_recorded_turn_stays_inside_road_at_30_with_stronger_acceleration(delay_steps):
    record=np.load(ROOT/'verification/corner_control_60_20261108/recorded_corner.npz')
    xy=record['xy'];ego=record['pose'].copy();cfg=profile()['path_tracker']['ros__parameters']
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),record['links'].tolist(),cache_static_geometry=True)
    f=Follower(np.c_[xy,np.zeros((len(xy),2))],60.,sign=1.,curvature_lookahead=True,
        **{k:cfg[k]for k in ['turn_preview_angle','steering_rate_per_second','lookahead_time_s','minimum_lookahead_time_s','maximum_lookahead_m']},minimum_lookahead=cfg['minimum_lookahead_m'],terminal=False)
    history=[ego.copy()]*(delay_steps+1);actuators=[0.]*(delay_steps+1);distance=0.;max_error=0.
    for i in range(700):
        history.append(ego.copy());observed=history[-delay_steps-1]
        _,steer,stop=f.command(observed,0,.05,1000.+i*.05);assert not stop,f.reason
        actuators.append(steer);steer=actuators[-delay_steps-1]
        ego[3]+=np.clip(30/3.6-ego[3],-.1,.1)
        ds=ego[3]*.05;k=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+k*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=k*ds;distance+=ds
        max_error=max(max_error,float(np.linalg.norm(xy-ego[:2],axis=1).min()))
        assert road.contains(vehicle_samples(ego[None,:2],ego[None,2],InspectionConfig(),0.),ego[None,2])
        if distance>55.:break
    assert distance>55 and max_error<.4


@pytest.mark.parametrize('angle,radius,lower,upper',[(90,100.,57.,60.),(20,18.,56.,60.),(45,18.,48.,52.),(90,18.,29.,31.)])
def test_gentle_bends_keep_cruise_and_tight_turns_slow(angle,radius,lower,upper):
    r=curve_speed_preview(bend(angle,radius),[0.,0.,0.,60/3.6],60/3.6,settings())
    assert lower<=r['limit_mps']*3.6<=upper


@pytest.mark.parametrize('delay_steps',[0,2])
def test_mild_s_curve_tracks_at_60_without_large_oscillation(delay_steps):
    x=np.arange(0.,180.,.2);xy=np.c_[x,2*np.sin(2*np.pi*x/100.)]
    cfg=profile()['path_tracker']['ros__parameters']
    ego=np.array([0.,0.,math.atan(4*np.pi/100.),60/3.6])
    f=Follower(np.c_[xy,np.zeros((len(xy),2))],60.,sign=1.,curvature_lookahead=True,
        turn_preview_angle=cfg['turn_preview_angle'],minimum_lookahead=cfg['minimum_lookahead_m'],
        minimum_lookahead_time_s=cfg['minimum_lookahead_time_s'],lookahead_time_s=cfg['lookahead_time_s'],
        maximum_lookahead_m=cfg['maximum_lookahead_m'],steering_rate_per_second=cfg['steering_rate_per_second'],terminal=False)
    history=[ego.copy()]*(delay_steps+1);actuators=[0.]*(delay_steps+1)
    for i in range(170):
        history.append(ego.copy());_,steer,stop=f.command(history[-delay_steps-1],0,.05,1000.+i*.05)
        assert not stop,f.reason
        actuators.append(steer);steer=actuators[-delay_steps-1]
        ds=ego[3]*.05;k=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+k*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=k*ds
        assert np.linalg.norm(xy-ego[:2],axis=1).min()<.35
    assert curve_speed_preview(xy,[0.,0.,0.,60/3.6],60/3.6,settings())['limit_mps']*3.6>59.


def test_wrapper_and_acceleration_chain_agree_on_60_and_two_mps2():
    args=dict(t.split(':=',1)for t in shlex.split((ROOT/'run_lattice_follow.sh').read_text(),comments=True)if ':='in t)
    assert args['max_speed_kmh']=='60.0'
    p=profile();assert p['vehicle_command_bridge']['ros__parameters']['longitudinal_max_accel_mps2']==2.
    assert p['path_tracker']['ros__parameters']['corner_speed_release_accel_mps2']==3.
    assert p['path_tracker']['ros__parameters']['minimum_lookahead_time_s']==.6


def test_new_pid_limit_accelerates_faster_without_overshoot():
    def drive(limit):
        pid=SpeedPID(max_accel=limit,max_decel=2.);v=0.
        for i in range(180):v=max(0.,v+.05*(pid.update(60/3.6,v,1+i*.05)-.2))
        return v
    assert drive(2.)>drive(1.)+5.
    assert drive(2.)<=60/3.6


@pytest.mark.parametrize('ceiling',[60.,61.])
def test_command_bridge_accepts_requested_60_but_rejects_higher(ceiling):
    rclpy.init(args=['--ros-args','-p','drive_enabled:=false','-p',f'max_speed_kmh:={ceiling}']);node=None
    try:
        if ceiling>60:
            with pytest.raises(ValueError,match='<=60'):VehicleCommandBridge()
        else:
            node=VehicleCommandBridge();assert node.cfg['max_speed_kmh']==60. and not node.active
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('kind',['tracker','executor','planner','traffic'])
def test_all_speed_owners_start_with_follow_profile_at_60(kind):
    from morai_navigation.path_tracker import PathTracker
    from morai_navigation.local_path_executor import LocalPathExecutor
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    from morai_navigation.traffic_light_fsm_node import TrafficLightFsmNode
    constructors={'tracker':PathTracker,'executor':LocalPathExecutor,'planner':LatticeRoutePlanner,'traffic':TrafficLightFsmNode}
    rclpy.init(args=['--ros-args','--params-file',str(ROOT/'src/morai_bringup/config/lattice_follow.yaml'),
        '-p',f'map_path:={ROOT}/src/morai_navigation/maps/katri','-p','max_speed_kmh:=60.0','-p','drive_enabled:=false'])
    node=None
    try:
        node=constructors[kind]()
        assert node.get_parameter('max_speed_kmh').value==60.
        if kind=='tracker':assert not node.active
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
