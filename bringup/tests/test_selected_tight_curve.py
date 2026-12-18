"""A fitted execution curve can be sharper than its road reference."""
import copy,math,json
import numpy as np
import pytest
from geometry_msgs.msg import PoseStamped
from morai_navigation.curve_speed_preview import selected_tight_curve_preview,curve_speed_preview
from morai_navigation.path_tracker import PathTracker
from test_angle_corner_speed import settings,bend
from test_corner_hold_adapter import adapter,upcoming_minor_bend
from test_local_path_executor import executor
from test_candidate_handoff import fresh


def test_selected_sharper_connector_has_its_own_distance_based_speed_cap():
    xy=bend(90,radius=6.5);yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    selected=selected_tight_curve_preview(xy,yaw,[0.,0.,0.,8.],60/3.6,settings())
    ref=curve_speed_preview(bend(90,radius=18.),[0.,0.,0.,8.],60/3.6,settings())
    assert selected['bend_detected'] and 18.<selected['limit_mps']*3.6<21.
    assert selected['limit_mps']<ref['limit_mps']


def test_mild_actual_curve_does_not_get_the_tight_corner_cap():
    xy=bend(20,radius=100.);yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    selected=selected_tight_curve_preview(xy,yaw,[0.,0.,0.,60/3.6],60/3.6,settings())
    assert not selected['bend_detected'] and selected['limit_mps']==60/3.6


def test_tight_actual_steering_lowers_speed_even_before_exit_recovery_is_ready():
    n=adapter();n.speed=60.;n.corner_angle_speed_profile=True;n.safety_rx=0.
    n.safety_status=dict(input_valid=True,map_id=1,stamp_s=1000.,state_stamp_s=1000.,measured_curvature=.15,
        emergency=False,emergency_latched=False,safe_speed_limit_mps=60/3.6,reason='DISABLED')
    path=upcoming_minor_bend();path.cross_track=.5;steer=math.atan(.15*2.7)/math.radians(36.25)
    speed=PathTracker.corner_speed_limit(n,30/3.6,path,np.array([0.,0.,0.,8.]),steer,0.,1)
    assert speed<=math.sqrt(4.5/.15)+1e-6 and not n.corner_hold_context['checked_profile_recovery']


def test_executor_caps_selected_curve_when_immutable_reference_is_straight(executor):
    n=executor;n.speed=60.;n.cfg.cruise_mps=60/3.6;n.cfg.fixed_cruise_speed=True
    n.curve_preview_enabled=True;n.curve_reference_only=True;n.curve_settings=settings()
    class Road:
        def contains(self,*a):return True
    n.validator.road=Road();xy=bend(90,radius=6.5);xy=xy[xy[:,0]>=-10.].copy();xy[:,0]+=10.
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])));source=copy.deepcopy(n.candidate);source.poses=[];source.target_speed_mps=60/3.6
    for p,a in zip(xy,yaw):
        m=PoseStamped();m.header=copy.deepcopy(source.header);m.pose.position.x=float(p[0]);m.pose.position.y=float(p[1]);m.pose.orientation.z=math.sin(a/2);m.pose.orientation.w=math.cos(a/2);source.poses.append(m)
    n.state.twist.linear.x=5.;n.on_candidate(source);fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    status=json.loads(n.status_pub.msg.data);preview=status['selected_tracking_curve_preview']
    assert preview['bend_detected'] and n.output.msg.target_speed_mps<=preview['limit_mps']<60/3.6
    assert status['curve_speed_preview']is None
