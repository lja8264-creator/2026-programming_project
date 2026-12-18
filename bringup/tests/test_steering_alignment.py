import copy
import json
import math
import time
from pathlib import Path
import numpy as np
import pytest
import rclpy
from rosidl_runtime_py.set_message import set_message_fields
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles,VehicleControl,RoutePlan
from std_srvs.srv import Trigger
from morai_common.steering_alignment import checked_alignment
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge


def proposal():
    return dict(stamp=10.,frame_id='mgeo_local',map_id=1,route_stamp=[1,2],pose=[0.,0.,0.],angle_rad=-.2)


@pytest.mark.parametrize('fault',['stale','future','map','route','frame','moving','position','yaw','nan','angle'])
def test_alignment_rejects_stale_mismatched_moving_or_invalid_proposal(fault):
    p=proposal();pose=np.zeros(4)
    if fault=='stale':p['stamp']=9.
    if fault=='future':p['stamp']=11.
    if fault=='map':p['map_id']=2
    if fault=='route':p['route_stamp']=[3,4]
    if fault=='frame':p['frame_id']='other'
    if fault=='moving':pose[3]=.1
    if fault=='position':pose[0]=.2
    if fault=='yaw':pose[2]=.1
    if fault=='nan':p['angle_rad']=float('nan')
    if fault=='angle':p['angle_rad']=1.
    with pytest.raises(ValueError):checked_alignment(p,10.,'mgeo_local',1,[1,2],pose,.6)


def test_valid_proposal_is_only_an_angle_not_motion_permission():
    assert checked_alignment(proposal(),10.1,'mgeo_local',1,[1,2],np.zeros(4),.6)==-.2


@pytest.fixture
def stopped_bridge():
    data=json.loads((Path(__file__).parents[1]/'tests/fixtures/guard_start_alignment.json').read_text())
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','safety_enabled:=true','-p','hold_steering_on_stop:=true'])
    n=VehicleCommandBridge();packets=[]
    # No sockets are used by tests; capture the semantic send call only.
    n.send=lambda *args,**kw:packets.append((args,kw))
    state=CmdAndPoseVel();set_message_fields(state,data['state'])
    objects=TrackedObstacles();set_message_fields(objects,data['occupancy'])
    stamp=n.get_clock().now().to_msg();state.header.stamp=copy.deepcopy(stamp);state.status=state.VALID;state.twist.linear.x=0.;state.status_packet_length=245
    objects.header.stamp=copy.deepcopy(stamp)
    for o in objects.objects:o.last_observed_stamp=copy.deepcopy(stamp)
    n.on_state(state);n.on_obstacles(objects)
    c=VehicleControl();c.header=copy.deepcopy(state.header);c.map_id=state.map_id;c.stop=True;n.on_command(c)
    route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=state.map_id;n.on_alignment_route(route)
    n.alignment_proposal=dict(stamp=stamp.sec+stamp.nanosec/1e9,frame_id=state.header.frame_id,map_id=state.map_id,
        route_stamp=[stamp.sec,stamp.nanosec],pose=n.alignment_pose()[:3].tolist(),angle_rad=math.atan(-.0972206162*n.cfg['wheelbase']))
    try:yield n,packets
    finally:n.destroy_node();rclpy.shutdown()


def test_recorded_straight_guard_block_can_align_under_full_brake(stopped_bridge):
    n,packets=stopped_bridge
    assert n.safety(n.command)['emergency']
    result=n.request_alignment(Trigger.Request(),Trigger.Response())
    assert result.success,result.message
    assert packets==[] # Service grants no movement and does not send a packet.
    n.tick()
    args,kw=packets[-1]
    assert args[0]==0. and args[2] is True and kw['alignment'] is True
    assert abs(args[1])<=2.*math.radians(n.cfg['max_steer_deg'])*.05
    n.last_sent_angle=n.alignment['angle'];n.last_sent_stamp=n.get_clock().now().nanoseconds/1e9
    n.last_sent_map_id=n.state.map_id;n.alignment['settled_at']=time.monotonic()-.6
    aligned=n.safety(n.command)
    assert aligned['steering_alignment_ready'] and not aligned['emergency']
    assert aligned['safe_speed_limit_mps']<=.6
    n.cancel_alignment(Trigger.Request(),Trigger.Response())
    assert n.safety(n.command)['emergency']


@pytest.mark.parametrize('fault',['moving','latched','active','stale','current_collision','route_change'])
def test_alignment_never_overrides_motion_latch_staleness_collision_or_route(stopped_bridge,fault):
    n,packets=stopped_bridge
    if fault=='moving':n.state.twist.linear.x=.1
    if fault=='latched':n.safety_latched=True
    if fault=='active':n.command.active=True
    if fault=='stale':n.alignment_proposal['stamp']-=1.
    if fault=='route_change':n.alignment_route=(1,'mgeo_local',9,9)
    if fault=='current_collision':
        o=n.tracked.objects[0];o.pose.position.x=n.state.pose.position.x;o.pose.position.y=n.state.pose.position.y
        o.size.x=20.;o.size.y=20.;o.occupied_footprint=[]
    assert not n.request_alignment(Trigger.Request(),Trigger.Response()).success
    assert not packets and n.alignment is None


def test_recorded_path_preview_accepts_only_the_aligned_start_hypothesis():
    from morai_common.occupancy import decode_occupancy,stamp_seconds
    from morai_common.safety import VehicleEnvelope
    from morai_navigation.guard_speed_preview import guard_speed_preview,GuardPreviewSettings
    from morai_navigation.pursuit_geometry import PurePursuitSettings
    from morai_navigation.local_route_core import LocalRouteSelector
    from morai_navigation.lattice_inspection import InspectionConfig
    from morai_navigation.lattice_road import LatticeRoad
    from morai_navigation.lattice_core import projection
    root=Path(__file__).parents[1]
    data=json.loads((root/'tests/fixtures/guard_start_alignment.json').read_text())
    state=CmdAndPoseVel();set_message_fields(state,data['state'])
    message=TrackedObstacles();set_message_fields(message,data['occupancy'])
    objects,_=decode_occupancy(message,stamp_seconds(message.header.stamp)+.2,'mgeo_local',1)
    q=state.pose.orientation;p=state.pose.position
    pose=np.array([p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),0.])
    ref=np.array(data['route']['points']);road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['route']['links'])
    selector=LocalRouteSelector(ref,road,InspectionConfig());s=projection(ref,pose)[0]
    path=selector.global_window(s,35.)
    assert selector.validate(path,pose,objects)[0]
    settings=PurePursuitSettings(curvature_lookahead=True,turn_preview_angle=.35,minimum_lookahead=1.5,
        minimum_lookahead_time_s=1.2,lookahead_time_s=.55,maximum_lookahead_m=12.,steering_rate_per_second=2.)
    def preview(k):
        return guard_speed_preview(path['xy'],path['yaw'],pose,objects,VehicleEnvelope(),.6,.5,
            GuardPreviewSettings(),pursuit_settings=settings,commanded_curvature=k)
    straight=preview(0.)
    assert straight['speed_limit_mps']==0.
    aligned=preview(straight['nominal_curvature_at_vehicle'])
    assert aligned['speed_limit_mps']>.1


def test_alignment_wire_packet_always_has_zero_propulsion_and_full_brake():
    import struct
    from types import SimpleNamespace
    packets=[]
    node=SimpleNamespace(layout=245,last_sent_angle=0.,state=SimpleNamespace(map_id=1),
        cfg=dict(hold_steering_on_stop=False,steer_sign=-1,max_steer_deg=36.25,steering_command_limit=1.,sim_ip='127.0.0.1',command_port=1),
        sock=SimpleNamespace(sendto=lambda p,a:packets.append(p)),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10000000000)))
    VehicleCommandBridge.send(node,0.,-.2,True,alignment=True)
    fields=struct.unpack_from('<BBBfffff',packets[-1],len(b'#MoraiCtrlCmd$')+16)
    assert fields[:7]==(2,4,1,0.,0.,0.,1.)
    assert fields[-1]==pytest.approx(.2/math.radians(36.25))
    assert node.last_sent_speed==0. and node.last_sent_stop


def test_explicit_start_queues_alignment_but_manual_stop_cancels_it(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace
    from morai_navigation.path_tracker import PathTracker
    calls=[]
    node=SimpleNamespace(cancel_recovery=lambda:None,speed_limit_hold=None,corner_hold=None,
        local_follower=None,local_key=None,drive_enabled=True,lattice_enabled=True,safety_status={},
        state=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.))),
        alignment_client=SimpleNamespace(service_is_ready=lambda:True,call_async=lambda r:(calls.append('align') or Future())),
        alignment_cancel_client=SimpleNamespace(service_is_ready=lambda:True,call_async=lambda r:calls.append('cancel')),
        activate_or_recover=lambda:(_ for _ in ()).throw(ValueError('SAFETY: insufficient braking space')),
        data_hold=SimpleNamespace(cancel=lambda:None),obstacle_hold=SimpleNamespace(cancel=lambda:None))
    node.cancel_steering_alignment=lambda:PathTracker.cancel_steering_alignment(node)
    result=PathTracker.start(node,Trigger.Request(),Trigger.Response())
    assert result.success and node.alignment_pending and not node.active and calls==['align']
    assert node.auto_pending_until>time.monotonic()
    PathTracker.stop(node,Trigger.Request(),Trigger.Response())
    assert not node.alignment_pending and not node.auto_pending_until and not node.active
    assert calls==['align','cancel']
