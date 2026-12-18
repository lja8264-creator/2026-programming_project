"""Pose recovery preserves the mission and requires new checked local inputs."""
import copy,json,time
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan,TrackedObstacles

from morai_navigation.path_tracker import PathTracker
from morai_navigation.lattice_route_planner import LatticeRoutePlanner


def state(node,x,age=0.):
    m=CmdAndPoseVel();m.header.frame_id='mgeo_local';m.child_frame_id='base_link'
    ns=node.get_clock().now().nanoseconds-int(age*1e9)
    m.header.stamp.sec,m.header.stamp.nanosec=divmod(ns,10**9)
    m.status=m.VALID;m.map_id=1;m.pose.position.x=float(x);m.pose.orientation.w=1.
    return m


def route(node):
    m=RoutePlan();m.header.frame_id='mgeo_local';m.header.stamp=node.get_clock().now().to_msg();m.map_id=1;m.link_ids=['a']
    for x in np.arange(0.,100.5,.5):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;m.poses.append(p)
    return m


def local(node,start=0.):
    m=LocalPlan();m.header.frame_id='mgeo_local';m.header.stamp=node.get_clock().now().to_msg()
    m.route_header=copy.deepcopy(node.route.header);m.map_id=1
    m.obstacle_stamp=copy.deepcopy(m.header.stamp);m.valid=True;m.blocked=False;m.target_speed_mps=.6;m.status='FOLLOW_GLOBAL'
    for x in np.arange(start,start+30.5,.5):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;m.poses.append(p)
    return m


def safety(node,**overrides):
    value=dict(input_valid=True,emergency=False,emergency_latched=False,safe_speed_limit_mps=2.)
    value.update(overrides);node.on_safety(String(data=json.dumps(value)))


@pytest.fixture
def tracker():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','auto_start:=false',
        '-p','lattice_enabled:=true','-p','resume_started_mission:=true','-p','safety_enabled:=true'])
    n=PathTracker();outputs=[];n.publisher=SimpleNamespace(publish=outputs.append);n.test_outputs=outputs
    n.on_state(state(n,0.,.1));n.on_route(route(n));n.on_local(local(n));safety(n)
    try:yield n
    finally:n.destroy_node();rclpy.shutdown()


def jump(n):
    # The old plan/scan precedes the discontinuity; source times stay genuine.
    time.sleep(.002)
    n.on_state(state(n,20.));n.tick()


def resume_inputs(n):
    n.on_state(state(n,20.));n.on_local(local(n,20.));safety(n);n.tick()


def test_started_mission_rebases_then_resumes_without_new_destination(tracker):
    n=tracker;mission=n.route;stamp=copy.deepcopy(n.route.header.stamp)
    assert n.start(Trigger.Request(),Trigger.Response()).success
    old_follower=n.local_follower;jump(n)
    assert n.route is mission and n.route.header.stamp==stamp
    assert n.started and not n.active and n.obstacle_hold.deadline
    assert n.test_outputs[-1].stop and n.test_outputs[-1].target_speed_mps==0.
    assert n.local_follower is None
    resume_inputs(n);assert not n.active
    n.obstacle_hold.since-=.31
    resume_inputs(n)
    assert n.active and n.local_follower is not old_follower and not n.local_follower.fault
    assert not n.test_outputs[-1].stop and n.route is mission


@pytest.mark.parametrize('manual_stop',[False,True])
def test_pose_change_never_arms_preview_or_restarts_manual_stop(tracker,manual_stop):
    n=tracker
    if manual_stop:
        assert n.start(Trigger.Request(),Trigger.Response()).success
        n.stop(Trigger.Request(),Trigger.Response())
    jump(n);resume_inputs(n);resume_inputs(n)
    assert not n.active and not n.started and not n.test_outputs[-1].active
    assert n.route is not None


@pytest.mark.parametrize('old',['plan','scan'])
def test_pre_jump_geometry_or_scan_cannot_authorize_recovery(tracker,old):
    n=tracker;before=copy.deepcopy(n.local.header.stamp)
    n.start(Trigger.Request(),Trigger.Response());jump(n)
    m=local(n,20.)
    if old=='plan':m.header.stamp=before
    else:m.obstacle_stamp=before
    n.on_local(m)
    with pytest.raises(ValueError,match='WAIT_FRESH_PLAN_AFTER_POSE_CHANGE'):n.ready_local()
    n.tick();assert not n.active and n.test_outputs[-1].stop


@pytest.mark.parametrize('fault',['collision','invalid_safety','wrong_map','bad_geometry'])
def test_recovery_still_obeys_current_safety_and_path_contract(tracker,fault):
    n=tracker;n.start(Trigger.Request(),Trigger.Response());jump(n)
    m=local(n,20.)
    if fault=='collision':safety(n,emergency=True)
    elif fault=='invalid_safety':safety(n,input_valid=False)
    elif fault=='wrong_map':m.map_id=2
    else:m.poses[4].pose.position.x=float('nan')
    n.on_local(m);n.tick()
    assert n.route is not None and not n.active and n.test_outputs[-1].stop


def test_delayed_state_cannot_roll_tracker_back_and_trigger_false_recovery(tracker):
    n=tracker;current=n.state;delayed=copy.deepcopy(current);delayed.header.stamp.sec-=1;delayed.pose.position.x=30.
    n.on_state(delayed)
    assert n.state is current and n.pose_recovery_stamp is None


def test_future_position_cannot_install_an_unreachable_recovery_barrier(tracker):
    n=tracker;original=n.telemetry_state
    future=state(n,100000.);future.header.stamp.sec+=3600;n.on_state(future)
    n.on_state(state(n,0.))
    assert n.pose_recovery_stamp is None and n.telemetry_state is not future


def test_planner_future_position_cannot_poison_original_route():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        n.on_state(state(n,0.,.1))
        future=state(n,100000.);future.header.stamp.sec+=3600;n.on_state(future)
        n.on_state(state(n,0.))
        assert n.pose_recovery_stamp is None
    finally:n.destroy_node();rclpy.shutdown()


def test_planner_cancels_old_jobs_but_keeps_global_route_and_rejects_old_occupancy():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        n.map_rows=[dict(idx='a',points=[[-10.,0.,0.],[110.,0.,0.]],width_start=8.,width_end=8.)]
        mission=route(n);n.on_route(mission);n.on_state(state(n,0.,.1));before=state(n,0.,.05).header.stamp
        cancelled=[]
        n.selector.turn_job=SimpleNamespace(close=lambda:cancelled.append(True))
        n.on_state(state(n,20.))
        assert cancelled and n.route is mission and n.selector is not None and n.route_error is None
        assert n.raw is None and n.objects is None
        old=TrackedObstacles();old.header.frame_id='mgeo_local';old.header.stamp=before;old.map_id=1;old.valid=True
        n.on_obstacles(old)
        with pytest.raises(ValueError,match='WAIT_FRESH_OCCUPANCY_AFTER_POSE_CHANGE'):
            n.obstacle_snapshot(n.get_clock().now().nanoseconds/1e9)
        new=copy.deepcopy(old);new.header.stamp=n.get_clock().now().to_msg();n.on_obstacles(new)
        assert n.obstacle_snapshot(n.get_clock().now().nanoseconds/1e9)[0]==[]
    finally:n.destroy_node();rclpy.shutdown()


def test_real_planner_rechecks_same_global_route_and_tracker_continues_after_jump():
    # Both real node adapters, isolated ROS domain and captured control output.
    # No replacement goal/route is published after the telemetry change.
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','auto_start:=false',
        '-p','lattice_enabled:=true','-p','resume_started_mission:=true'])
    planner=LatticeRoutePlanner();controller=PathTracker();plans=[];commands=[]
    planner.output=SimpleNamespace(publish=plans.append)
    controller.publisher=SimpleNamespace(publish=commands.append)
    try:
        planner.map_rows=[dict(idx='a',points=[[-10.,0.,0.],[110.,0.,0.]],width_start=8.,width_end=8.)]
        mission=route(planner);planner.on_route(mission);controller.on_route(mission)
        def inputs(x,scan=True):
            pose=state(planner,x);planner.on_state(pose);controller.on_state(pose)
            if scan:
                obs=TrackedObstacles();obs.header.frame_id='mgeo_local';obs.header.stamp=planner.get_clock().now().to_msg()
                obs.map_id=1;obs.valid=True;planner.on_obstacles(obs)
            planner.tick();controller.on_local(plans[-1])
        inputs(0.)
        assert plans[-1].valid,plans[-1].status
        assert controller.start(Trigger.Request(),Trigger.Response()).success
        inputs(20.,scan=False);controller.tick()
        assert planner.route is mission and controller.route is mission
        assert not controller.active and commands[-1].stop
        inputs(20.);controller.tick()
        assert plans[-1].valid,plans[-1].status
        assert plans[-1].route_header==mission.header and plans[-1].poses[0].pose.position.x>=19.5
        assert not controller.active and controller.obstacle_hold.since is not None
        controller.obstacle_hold.since-=.31
        inputs(20.);controller.tick()
        assert controller.active and not commands[-1].stop
        assert planner.route is mission and controller.route is mission
        assert planner.reference[-1].tolist()==[100.,0.]
    finally:controller.destroy_node();planner.destroy_node();rclpy.shutdown()
