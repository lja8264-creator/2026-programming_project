"""Later signal braking and a braking-feasible 60km/h local horizon."""
import copy,json,shlex
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest,yaml
from rclpy.time import Time
from morai_navigation.traffic_light_fsm import TrafficLightFSM,TrafficFsmSettings
from morai_vehicle_interface.longitudinal_control import SpeedPID
from morai_navigation.speed_profile import finite_prefix_speed_limit
from test_local_path_executor import executor
from test_candidate_handoff import fresh
from test_return_body_only import side_object
ROOT=Path(__file__).resolve().parents[1]


def profile():return yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())


def signal_run(cfg):
    fsm=TrafficLightFSM(cfg);pid=SpeedPID(max_accel=2.,max_decel=2.);distance=170.;speed=60/3.6;first=None
    for i in range(1200):
        t=1000.+i*.05;fsm.observe('STOP',t,t);limit=fsm.update(distance,speed,t,60/3.6)['speed_limit_mps']
        if first is None and limit<60/3.6-.01:first=distance
        speed=max(0.,speed+.05*(pid.update(limit,speed,t)-.2));distance-=speed*.05
        if speed<.001 and distance<10.:break
    return first,distance,speed


def test_red_light_slows_later_but_still_stops_before_the_line():
    new=profile()['traffic_light_fsm']['ros__parameters']
    old=signal_run(TrafficFsmSettings());actual=signal_run(TrafficFsmSettings(**new))
    assert actual[0]<old[0]-25. and 90.<actual[0]<105.
    assert actual[1]>TrafficFsmSettings().front_m+.8 and actual[2]<.001


def cruise_run(decel,minimum,rise):
    pid=SpeedPID(max_accel=2.,max_decel=2.);speed=0.;command=0.;first59=None;max_accel=0.
    for i in range(600):
        length=np.clip(speed*8.,minimum,100.);xy=np.c_[np.linspace(0.,length,401),np.zeros(401)]
        cap=finite_prefix_speed_limit(xy,[0.,0.,0.,speed],60/3.6,3.5,.85,decel)
        command=min(cap,command+rise*.05);accel=pid.update(command,speed,1000.+i*.05);max_accel=max(max_accel,accel)
        speed=max(0.,speed+.05*(accel-.2))
        if first59 is None and speed*3.6>=59.:first59=i*.05
    return speed*3.6,first59,max_accel


def test_updated_window_and_actual_braking_policy_can_reach_60():
    args=dict(t.split(':=',1)for t in shlex.split((ROOT/'run_lattice_follow.sh').read_text(),comments=True)if ':='in t)
    p=profile();decel=p['local_path_executor']['ros__parameters']['planning_deceleration_mps2']
    result=cruise_run(decel,float(args['minimum_horizon_m']),p['path_tracker']['ros__parameters']['command_speed_rise_mps2'])
    old=cruise_run(1.,35.,2.)
    assert old[0]<50. and old[1]is None
    assert result[0]>59.8 and result[1]<=11. and result[2]<=2.


@pytest.mark.parametrize('intrusion',[False,True])
def test_expired_unvalidated_proposal_does_not_pulse_safe_previous_path_off(executor,intrusion):
    n=executor;n.retain_validated_geometry=True;n.tick();assert n.output.msg.valid
    old=n.candidate;old.header.stamp=Time(nanoseconds=n.get_clock().now().nanoseconds-int(1.2e9)).to_msg()
    new=copy.deepcopy(old);new.header.stamp=n.get_clock().now().to_msg();n.on_candidate(new)
    assert n.validated_candidate is None
    new.header.stamp=Time(nanoseconds=n.get_clock().now().nanoseconds-int(.9e9)).to_msg();n.candidate_rx-=.9
    if intrusion:side_object(n)
    fresh(n);n.tick()
    if intrusion:
        assert n.output.msg.blocked and 'BODY'in n.output.msg.status
    else:
        assert n.output.msg.valid and not n.output.msg.blocked and n.candidate is old
        assert json.loads(n.status_pub.msg.data)['discarded_pending_candidate_age_s']>.8
        assert old.header.stamp==n.candidate.header.stamp
        assert n.output.msg.obstacle_stamp==n.objects.header.stamp
