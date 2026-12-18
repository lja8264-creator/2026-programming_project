"""Road-to-lot handover geometry, forward control and road request ordering."""
import json
import math
from types import SimpleNamespace
from concurrent.futures import Future

import numpy as np
import pytest

from morai_camera.parking_entry import EntryHandover,forward_entry_path,road_goal
from morai_camera.parking_grid import ParkingVehicle,ParkingGrid
from morai_camera.parking_planner import ParkingFollower,integrate,wrap
from morai_camera.parking_mission_node import ParkingMissionNode


def free_grid():return ParkingGrid(np.zeros((300,300),np.int8),[-30.,-30.],.2,1.,1)


def test_road_endpoint_need_not_reach_inside_the_lot():
    entry=EntryHandover();entry.goal=np.array([12.,5.,math.pi/2])
    route=np.column_stack((np.linspace(0,10,51),np.zeros(51),np.zeros(51)))
    assert entry.set_route(route,entry.goal[:2])  # More than the old 3 m gap.
    assert not entry.ready(np.array([-3.,0,0]))
    assert entry.ready(np.array([5.,0,0]))
    assert not entry.set_route(route,[100.,100.])


@pytest.mark.parametrize('goal,yaw',[([7.,0.],0.),([7.,4.],.7)])
def test_connector_reaches_inside_gate_with_forward_only_bicycle_tracking(goal,yaw):
    vehicle=ParkingVehicle();grid=free_grid()
    path=forward_entry_path(np.zeros(3),goal,yaw,grid,vehicle)
    assert path is not None and np.all(path.directions==1)
    assert grid.sweep_clear(path.poses,vehicle)
    expected=np.array(goal)+2*np.array([math.cos(yaw),math.sin(yaw)])
    np.testing.assert_allclose(path.poses[-1,:2],expected,atol=1e-8)
    ds=np.linalg.norm(np.diff(path.poses[:,:2],axis=0),axis=1)
    dy=np.array([wrap(a) for a in np.diff(path.poses[:,2])])
    assert np.max(np.abs(dy)/ds)<=math.tan(vehicle.max_steer)/vehicle.wheelbase+1e-4  # Arc/chord discretization.
    follower=ParkingFollower(path,vehicle);pose=np.zeros(3);gear=4;speed=0.
    for index in range(1500):
        if np.linalg.norm(pose[:2]-expected)<.2:break
        command=follower.command(pose,speed,gear,1.+index*.05)
        assert command['gear']==4
        speed=0. if command['stop'] else min(.4,command['speed_mps'])
        pose=integrate(pose,command['steering_rad'],speed*.05,vehicle.wheelbase)[-1]
    assert np.linalg.norm(pose[:2]-expected)<.2
    assert abs(wrap(pose[2]-yaw))<math.radians(12)


@pytest.mark.parametrize('occupancy',[-1,100])
def test_connector_cannot_cross_unobserved_or_blocked_ground(occupancy):
    grid=free_grid();grid.data[:]=occupancy
    assert forward_entry_path(np.zeros(3),[7.,0],0.,grid,ParkingVehicle()) is None


def test_connector_rejects_unreachable_turn_or_far_entry():
    assert forward_entry_path(np.zeros(3),[50.,0.],0.,free_grid(),ParkingVehicle()) is None
    assert forward_entry_path(np.zeros(3),[.5,0.],math.pi,free_grid(),ParkingVehicle()) is None


def test_road_goal_is_lane_projection_not_parking_heading(tmp_path):
    path=tmp_path/'links.json';path.write_text(json.dumps([
        dict(points=[[0,0,0],[20,0,0]]),dict(points=[[20,1,0],[0,1,0]])]))
    target=road_goal([10.,4.],0.,path)
    assert abs(target[1])<=1. and target[0]==pytest.approx(10.)
    with pytest.raises(ValueError,match='NO_ROAD_ACCESS'):
        road_goal([10.,40.],0.,path)


class Client:
    def __init__(self):self.calls=[]
    def service_is_ready(self):return True
    def call_async(self,request):
        future=Future();self.calls.append(future);return future


def request_node():
    pub=SimpleNamespace(get_subscription_count=lambda:1,publish=lambda message:published.append(message))
    published=[]
    node=SimpleNamespace(pending_goal=SimpleNamespace(header=SimpleNamespace(stamp=None)),
        goal_stop_confirmed=False,goal_stop_future=None,road_stop=Client(),road_start=Client(),
        road_goal=pub,state=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.))),
        start_pending=None,start_reason='',mission=SimpleNamespace(phase='NORMAL'),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:'stamp')),
        route_request_time=None,next_start=0.,start_deadline=50.,bridge_verified=False,start_attempts=0,road_authorized=False)
    return node,published


def test_new_goal_is_published_only_after_stop_ack():
    node,published=request_node()
    ParkingMissionNode.update_road_request(node,True,1.)
    assert len(node.road_stop.calls)==1 and not published
    node.road_stop.calls[0].set_result(SimpleNamespace(success=True))
    ParkingMissionNode.update_road_request(node,True,1.1)
    assert not published
    ParkingMissionNode.update_road_request(node,True,1.2)
    assert len(published)==1 and node.pending_goal is None


def test_dedicated_stack_uses_fresh_standstill_without_legacy_stop_service():
    node,published=request_node()
    node.cfg={'dedicated_parking_stack':True};node.bridge_verified=True
    node.state.twist.linear.x=.2
    ParkingMissionNode.update_road_request(node,True,1.)
    assert not published and not node.road_stop.calls
    node.state.twist.linear.x=0.
    ParkingMissionNode.update_road_request(node,False,1.1)
    assert not published
    ParkingMissionNode.update_road_request(node,True,1.2)
    assert len(published)==1 and not node.road_stop.calls


def test_start_waits_for_bridge_proof_and_retries_transient_rejection():
    node,_=request_node();node.pending_goal=None;node.start_pending=True
    ParkingMissionNode.update_road_request(node,True,1.)
    assert not node.road_start.calls
    node.bridge_verified=True
    ParkingMissionNode.update_road_request(node,True,1.1)
    assert len(node.road_start.calls)==1
    node.road_start.calls[0].set_result(SimpleNamespace(success=False,message='WAIT_LOCAL_PLAN'))
    ParkingMissionNode.update_road_request(node,True,1.2)
    assert node.start_pending is True and node.start_reason=='WAIT_LOCAL_PLAN'
    ParkingMissionNode.update_road_request(node,True,2.)
    node.road_start.calls[-1].set_result(SimpleNamespace(success=True,message='ACTIVE'))
    ParkingMissionNode.update_road_request(node,True,2.1)
    assert node.start_pending is None and node.start_reason=='ACTIVE'


def test_near_gate_pass_can_handover_before_long_road_loop():
    entry=EntryHandover();entry.goal=np.array([1.,1.,0.])
    xy=np.array([[0.,0.],[10.,0.],[20.,0.],[20.,20.],[0.,20.],[0.,.5]])
    route=np.column_stack((xy,np.zeros(len(xy))))
    assert entry.set_route(route,entry.goal[:2])
    assert entry.ready(np.array([0.,.5,0.]))  # Connector still needs fresh free space.


def test_recorded_morai_stop_enters_on_near_gate_pass_with_observed_horizon():
    from pathlib import Path
    from morai_camera.parking_entry import entry_horizon
    directory=Path(__file__).resolve().parents[1]/'verification/auto_parking'
    replay=np.load(directory/'entry_stop_replay.npz')
    gate=json.loads((directory/'entry_stop_entrance.json').read_text())
    observation=ParkingGrid(replay['data'],replay['origin'],float(replay['resolution']),1.,1)
    entry=EntryHandover();entry.goal=np.r_[gate['xy'],gate['yaw']]
    assert entry.set_route(replay['route'],gate['xy'])
    entry.progress=int(np.argmin(np.linalg.norm(replay['route'][:,:2]-replay['pose'][:2],axis=1)))
    assert entry.ready(replay['pose'])
    vehicle=ParkingVehicle()
    # Distant unknown cells used to reject the entire connector.
    assert forward_entry_path(replay['pose'],gate['xy'],gate['yaw'],observation,vehicle) is None
    path=forward_entry_path(replay['pose'],gate['xy'],gate['yaw'],observation,vehicle,lookahead_m=3.)
    assert path is not None and observation.sweep_clear(entry_horizon(path.poses),vehicle)
    # A newly blocked near-field cell still rejects the same connector.
    observation.data[:]=100
    assert forward_entry_path(replay['pose'],gate['xy'],gate['yaw'],observation,vehicle,lookahead_m=3.) is None


def test_five_kmh_configuration_reaches_speed_cap_and_still_brakes_at_goal():
    import struct
    from morai_camera.parking_planner import ParkingPath
    from morai_camera.parking_transport import parking_packet
    cap=5./3.6
    assert EntryHandover(dict(speed_mps=cap)).cfg['speed_mps']==cap
    poses=np.column_stack((np.linspace(0,10,101),np.zeros(101),np.zeros(101)))
    for direction in (1,-1):
        path_poses=poses.copy();path_poses[:,0]*=direction
        follower=ParkingFollower(ParkingPath(path_poses,np.full(101,direction),10.),ParkingVehicle(),cap)
        gear=4 if direction==1 else 2
        command=follower.command(np.zeros(3),0.,gear,1.)
        assert 0<command['speed_mps']<=.1
        command=follower.command(np.zeros(3),direction*cap,gear,1.1)
        assert command['speed_mps']==pytest.approx(cap)
        packet=parking_packet(command['speed_mps'],command['steering_rad'],gear,False,245)
        assert struct.unpack_from('<f',packet,33)[0]==pytest.approx(5.*direction)
        follower.index=99
        near=follower.command(path_poses[99],.1,gear,2.)
        assert near['speed_mps']<cap
    with pytest.raises(ValueError):parking_packet(cap+.01,0.,4,False,245)


def test_stopped_car_thirteen_metres_from_gate_hands_over_before_road_prefix_ends():
    entry=EntryHandover()
    pose=np.array([-5.977712631225586,1064.208984375,1.1016])
    entry.goal=np.array([3.5309066772460938,1072.766357421875,-1.00455])
    # Directed road route goes away and loops back; finite road prefix stops here.
    xy=np.array([pose[:2],[-2.,1071.],[40.,1100.],[40.,1150.],[2.7042,1071.9681]])
    assert entry.set_route(np.column_stack((xy,np.zeros(len(xy)))),entry.goal[:2])
    assert 12.<np.linalg.norm(pose[:2]-entry.goal[:2])<15.
    assert entry.ready(pose)
    assert not entry.ready(np.array([-100.,1000.,0.]))


def test_tight_right_turn_at_five_kmh_uses_forward_curvature_feasible_connector():
    vehicle=ParkingVehicle();start=np.array([-5.9777,1064.209,1.1016])
    gate=np.array([3.5309,1072.766]);yaw=-1.00455
    observation=ParkingGrid(np.zeros((300,300),np.int8),[-30.,1040.],.2,1.,1)
    path=forward_entry_path(start,gate,yaw,observation,vehicle)
    assert path is not None
    cap=5./3.6;follower=ParkingFollower(path,vehicle,cap);pose=start.copy();gear=4;speed=0.;peak=0.
    for index in range(1500):
        if np.linalg.norm(pose[:2]-path.poses[-1,:2])<.2:break
        command=follower.command(pose,speed,gear,1.+index*.05)
        assert command['gear']==4 and command['reason']!='TRACKING_ERROR'
        speed=0. if command['stop'] else command['speed_mps'];peak=max(peak,speed)
        pose=integrate(pose,command['steering_rad'],speed*.05,vehicle.wheelbase)[-1]
    assert np.linalg.norm(pose[:2]-path.poses[-1,:2])<.2
    assert peak==pytest.approx(cap)


def test_gate_crossing_accepts_real_turn_endpoint_without_precision_pose_hunting():
    from morai_camera.parking_entry import entry_crossed
    gate=[3.5309066772460938,1072.766357421875];yaw=-1.004547692255821
    assert entry_crossed([4.96004,1071.2782,math.radians(-69.5)],gate,yaw)
    assert entry_crossed([5.11219,1070.5519,math.radians(-80.)],gate,yaw)
    assert not entry_crossed([-5.9777,1064.209,1.1016],gate,yaw)
    assert not entry_crossed([gate[0],gate[1],yaw],gate,yaw)
    assert not entry_crossed([4.96004,1071.2782,yaw+math.pi],gate,yaw)


def test_parking_road_access_uses_reachable_short_approach_instead_of_loop():
    from pathlib import Path
    from morai_navigation.planner_core import Planner
    from morai_navigation.traffic_stop_map import route_progress
    path=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri/link_set.json'
    origin=[-18.252325,1040.4812,math.radians(66.2529),0.]
    target=road_goal([3.5309,1072.766],origin[2],path,15.,origin)
    route,_=Planner(path).route(origin,target)
    assert np.linalg.norm(np.diff(route,axis=0),axis=1).sum()<60.
    progress=None
    for point in route:
        progress=route_progress(route,point,progress)
    assert progress>20.


def test_direct_global_approach_preserves_red_signal_and_observed_space_checks():
    import time
    from morai_camera.parking_mission_core import ParkingMission
    from morai_camera.parking_planner import ParkingPath
    vehicle=ParkingVehicle();observation=free_grid();observation.stamp=10.
    poses=np.column_stack((np.linspace(0,15,151),np.zeros(151),np.zeros(151)))
    path=ParkingPath(poses,np.ones(151,int),15.)
    node=SimpleNamespace(road_path=path,road_follower=ParkingFollower(path,vehicle,8./3.6),
        vehicle=vehicle,grid=observation,state=SimpleNamespace(map_id=1),frame='mgeo_local',
        mission=ParkingMission(vehicle),last_gear=4,road_route_stamp=[1,2],traffic_received=time.monotonic(),
        traffic_constraint=dict(route_stamp=[1,2],map_id=1,frame_id='mgeo_local',stamp=10.,state_stamp=10.,
            input_valid=True,speed_limit_mps=15./3.6,stop=False,state='CRUISE'))
    command=ParkingMissionNode.road_approach_command(node,np.zeros(3),0.,10.)
    assert not command['stop'] and 0<command['speed_mps']<=.1
    command=ParkingMissionNode.road_approach_command(node,np.zeros(3),8./3.6,10.)
    assert command['speed_mps']==pytest.approx(8./3.6)
    node.traffic_constraint.update(speed_limit_mps=0.,stop=True,state='RED')
    assert ParkingMissionNode.road_approach_command(node,np.zeros(3),0.,10.)['stop']
    node.traffic_constraint.update(speed_limit_mps=15./3.6,stop=False,state='CRUISE')
    observation.data[:]=-1
    assert ParkingMissionNode.road_approach_command(node,np.zeros(3),0.,10.)['stop']
