"""Skipped controller calls while braking must not invent a position jump."""
import json
from pathlib import Path

import numpy as np
import pytest
import rclpy

from morai_navigation.follower_core import Follower
from test_lattice_controller import setup_node,local


def straight():
    return np.c_[np.arange(0.,60.25,.25),np.zeros((241,2)),np.ones(241)]


def test_saved_coasting_gap_uses_source_elapsed_and_previous_speed():
    path=Path(__file__).resolve().parents[1]/'verification/cruise30_morai_final.jsonl'
    if not path.exists():pytest.skip('Saved MORAI coasting evidence unavailable')
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    before=min(rows,key=lambda row:abs(row['elapsed_s']-37.2765))
    after=min(rows,key=lambda row:abs(row['elapsed_s']-37.995))
    a=np.array(before['pose']);b=np.array(after['pose'])
    direction=b[:2]-a[:2];direction/=np.linalg.norm(direction)
    xy=a[:2]+np.arange(-10.,60.25,.25)[:,None]*direction
    route=np.c_[xy,np.zeros(len(xy)),np.ones(len(xy))]
    old=Follower(route,30.,sign=1);current=Follower(route,30.,sign=1)
    assert not old.command(a,1,.05)[2]
    assert not current.command(a,1,.05,before['safety']['state_stamp_s'])[2]
    assert old.command(b,1,.05)[2] and old.reason=='Position jumped'
    _,_,stop=current.command(b,1,.05,after['safety']['state_stamp_s'])
    assert not stop and not current.fault
    assert current.progress>13.


def test_source_gap_extends_progress_search_but_never_steering_rate():
    follower=Follower(straight(),30.,sign=1)
    assert not follower.command(np.array([0.,0.,0.,6.4]),1,.05,10.)[2]
    previous=follower.steer
    _,steer,stop=follower.command(np.array([3.75,.5,0.,1.56]),1,.05,10.7)
    assert not stop and follower.progress==pytest.approx(3.75)
    assert abs(steer-previous)<=.7*.05+1e-12


@pytest.mark.parametrize('first_speed,last_speed,elapsed,distance',[
    (8.3,8.3,.05,20.),(0.,0.,.7,5.),(0.,0.,10.,5.)])
def test_source_elapsed_does_not_authorize_teleports(first_speed,last_speed,elapsed,distance):
    follower=Follower(straight(),30.,sign=1)
    follower.command(np.array([0.,0.,0.,first_speed]),1,.05,10.)
    assert follower.command(np.array([distance,0.,0.,last_speed]),1,.05,10.+elapsed)[2]
    assert follower.fault and follower.reason=='Position jumped'


def test_repeated_source_stamp_does_not_advance_motion_memory():
    follower=Follower(straight(),30.,sign=1)
    pose=np.array([0.,0.,0.,0.]);follower.command(pose,1,.05,10.)
    position=follower.last_position
    for _ in range(20):assert not follower.command(pose,1,.05,10.)[2]
    assert follower.last_motion_stamp==10. and follower.last_speed==0.
    assert follower.last_position is position
    assert follower.command(np.array([.1,0.,0.,0.]),1,.05,10.)[2]
    assert follower.fault


@pytest.mark.parametrize('stamp',[0.,-1.,float('nan'),float('inf'),9.9])
def test_invalid_or_backward_source_clock_faults_without_resetting_history(stamp):
    follower=Follower(straight(),30.,sign=1)
    follower.command(np.array([0.,0.,0.,1.]),1,.05,10.)
    assert follower.command(np.array([0.,0.,0.,1.]),1,.05,stamp)[2]
    assert follower.fault and follower.last_motion_stamp==10.


def test_wrong_map_preserves_stop_priority_and_source_history():
    follower=Follower(straight(),30.,sign=1)
    follower.command(np.array([0.,0.,0.,1.]),1,.05,10.)
    assert follower.command(np.array([0.,0.,0.,1.]),2,.05,10.1)[2]
    assert follower.reason=='WRONG MAP' and follower.last_motion_stamp==10.


def test_tracker_refresh_preserves_motion_clock_and_speed_across_a_coasting_hold():
    node,route=setup_node(30.,True)
    try:
        node.state.twist.linear.x=6.4
        node.on_local(local(node,route));node.tick();assert node.active
        previous=node.local_follower
        previous.last_motion_stamp-=.7
        node.state.pose.position.x=3.75;node.state.twist.linear.x=1.56
        node.state.header.stamp=node.get_clock().now().to_msg()
        refreshed=local(node,route);node.on_local(refreshed)
        follower,_=node.ready_local()
        assert follower.last_motion_stamp==previous.last_motion_stamp and follower.last_speed==6.4
        assert follower.last_position is previous.last_position
        node.tick()
        assert node.active and not node.local_follower.fault
        assert node.local_follower.progress==pytest.approx(3.75)
        stamp=node.state.header.stamp
        assert node.local_follower.last_motion_stamp==stamp.sec+stamp.nanosec/1e9
        node.state.pose.position.x=15.;node.state.header.stamp=node.get_clock().now().to_msg()
        node.on_local(local(node,route));node.tick()
        assert not node.active and node.local_follower.fault
    finally:node.destroy_node();rclpy.shutdown()


def test_legacy_call_signature_keeps_tick_based_motion_check():
    follower=Follower(straight(),30.,sign=1)
    follower.command(np.array([0.,0.,0.,6.4]),1,.05)
    assert follower.command(np.array([3.75,0.,0.,1.56]),1,.05)[2]
    assert follower.reason=='Position jumped'
