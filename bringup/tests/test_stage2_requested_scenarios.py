"""Attachment's ten scenarios: deterministic geometry/ROS adapters, not MORAI.

Stage 1 runs unchanged. A sampled-path story checks selection and PP entry at
successive world poses; it is not a physical plant or a simulator drive test.
ROS publishers are captured and tests must run in an isolated ROS_DOMAIN_ID.
"""
import copy
import json
import math
import struct

import numpy as np
import pytest
import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from morai_navigation.follower_core import Follower
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_vehicle_interface.vehicle_command_bridge import control_packet
from test_lattice_controller import local, setup_node
from test_local_path_executor import executor
from test_validated_geometry_hold import fresh_inputs, old_generation, obstruction


class Road:
    def __init__(self, radius=None):self.radius=radius
    def contains(self, points, yaw):
        distance=(np.abs(points[:,:,1]) if self.radius is None else
                  np.abs(np.linalg.norm(points-np.array([0.,-self.radius]),axis=2)-self.radius))
        return bool((distance<7.).all())


def scene(turn=False):
    station=np.arange(0.,140.,.25)
    reference=(np.c_[70.*np.sin(station/70.),-70.*(1.-np.cos(station/70.))]
               if turn else np.c_[station,np.zeros(len(station))])
    selector=LocalRouteSelector(reference,Road(70. if turn else None),InspectionConfig(),fixed_cruise_speed=True)
    yaw=math.atan2(*(reference[1]-reference[0])[::-1])
    return selector,np.array([0.,0.,yaw,3.])


def obstacle(side=0., turn=False, width=1.8):
    angle=25./70. if turn else 0.
    center=np.array([70.*math.sin(angle),-70.*(1.-math.cos(angle))]) if turn else np.array([25.,0.])
    center+=side*np.array([math.sin(angle),math.cos(angle)])
    return dict(id=1,center=np.r_[center,1.],size=np.array([4.,width,2.]),yaw=-angle)


def select(selector,pose,objects=(),tick=0):
    report=inspect_candidates(pose,objects,selector.cfg,selector.reference,reference_source='GLOBAL_PATH')
    execution=selector.update(report,pose,objects,tick*.8,tick)
    return report,execution


def assert_driveable(selector,pose,objects,execution):
    assert execution['path'] is not None and execution['speed_mps']>0.,execution
    assert selector.validate(execution['path'],pose,objects)==(True,'VALIDATED')
    path=execution['path'];route=np.c_[path['xy'],np.zeros((len(path['xy']),2))]
    follower=Follower(route,30.,sign=1,curvature_lookahead=True,steering_rate_per_second=2.,terminal=execution['terminal'])
    speed,steer,stop=follower.command(pose,0,.05)
    assert not stop and speed>0.,follower.reason
    assert math.isfinite(steer) and abs(steer)<=1.


def test_01_clear_straight_global_remains_available_to_pursuit():
    selector,pose=scene();report,execution=select(selector,pose)
    assert execution['state']=='FOLLOW_GLOBAL' and execution['speed_mps']==pytest.approx(30./3.6)
    assert report['global_path_safety']['execution_valid'] and not report['global_path_safety']['blocked']
    assert_driveable(selector,pose,[],execution)


def test_02_clear_right_turn_global_remains_available_to_pursuit():
    selector,pose=scene(turn=True);report,execution=select(selector,pose)
    assert execution['state']=='FOLLOW_GLOBAL' and execution['speed_mps']==pytest.approx(30./3.6)
    assert np.min(execution['path']['yaw'])<-.4
    assert_driveable(selector,pose,[],execution)


@pytest.mark.parametrize('side',[-3.3,3.3])
def test_03_two_real_side_red_candidates_do_not_stop_safe_right_turn(side):
    selector,pose=scene(turn=True);objects=[obstacle(side,turn=True,width=.5)]
    for tick in range(3):
        report,execution=select(selector,pose,objects,tick)
        assert sum(path['state']=='RED' for path in report['paths'])==2
        assert report['global_path_safety']['execution_valid'] and not report['global_path_safety']['blocked']
        assert execution['state']=='FOLLOW_GLOBAL' and execution['path']['offset']==0.
        assert execution['speed_mps']==pytest.approx(30./3.6)
        assert_driveable(selector,pose,objects,execution)


def test_04_real_central_blocker_requires_an_enterable_blue_local_curve():
    selector,pose=scene();objects=[obstacle()];report,execution=select(selector,pose,objects)
    assert report['global_path_safety']['blocked']
    assert execution['state']=='FOLLOW_LOCAL' and abs(execution['path']['offset'])>0.
    selected=report['paths'][report['selected_index']]
    assert selected['state']=='BLUE' and not selected['obstacle_blocked'] and selected['execution_valid']
    assert_driveable(selector,pose,objects,execution)


@pytest.fixture
def avoidance_story():
    selector,pose=scene();objects=[obstacle()];story=[]
    for tick in range(27):
        report,execution=select(selector,pose,objects,tick)
        assert_driveable(selector,pose,objects,execution)
        story.append((pose.copy(),report,execution))
        path=execution['path'];xy=path['xy'];arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        index=np.argmin(np.linalg.norm(xy-pose[:2],axis=1))
        following=int(np.searchsorted(arc,arc[index]+2.))
        assert following<len(xy)
        pose=np.r_[xy[following],path['yaw'][following],3.]
    return selector,story


def test_05_safe_local_world_curve_is_retained_while_passing_blocker(avoidance_story):
    selector,story=avoidance_story
    passing=[row for row in story if row[2]['state']=='FOLLOW_LOCAL']
    assert len(passing)>5 and any(row[2]['path'].get('retained') for row in passing[1:])
    assert len({row[2]['path']['offset'] for row in passing})==1
    assert any(23.<row[0][0]<30. and abs(row[0][1])>2. for row in passing)


def test_06_after_passing_blocker_safe_return_rejoins_global_without_zero(avoidance_story):
    selector,story=avoidance_story;states=[]
    for pose,report,execution in story:
        if not states or states[-1]!=execution['state']:states.append(execution['state'])
        assert execution['speed_mps']>0.
    assert states==['FOLLOW_LOCAL','RETURN_GLOBAL','FOLLOW_GLOBAL']
    returning=[row for row in story if row[2]['state']=='RETURN_GLOBAL']
    assert returning[0][0][0]>29.  # Rear has actually passed the 23..27 m blocker.
    assert all(not row[1]['global_path_safety']['blocked'] for row in returning)
    assert abs(story[-1][0][1])<.25


def test_07_partial_red_does_not_replace_an_independently_safe_committed_curve():
    selector,pose=scene();objects=[obstacle()];_,first=select(selector,pose,objects)
    curve=first['path'];index=np.argmin(abs(curve['xy'][:,0]-6.))
    pose=np.r_[curve['xy'][index],curve['yaw'][index],3.]
    report,execution=select(selector,pose,objects,1)
    assert any(path['state']=='RED' for path in report['paths'])
    assert any(path['state']!='RED' for path in report['paths'])
    assert execution['state']=='FOLLOW_LOCAL' and execution['path'].get('retained')
    assert_driveable(selector,pose,objects,execution)


def test_08_actual_all_unsafe_wall_requests_zero_and_has_no_blue():
    selector,pose=scene();report,execution=select(selector,pose,[obstacle(width=40.)])
    assert all(path['state']=='RED' for path in report['paths'])
    assert execution['path'] is None and execution['speed_mps']==0. and execution['state']=='STOPPED'
    assert report['selected_index'] is None


def test_09_recalculation_retains_only_freshly_revalidated_geometry(executor):
    node=executor;node.retain_validated_geometry=True;node.tick()
    assert node.output.msg.valid and node.output.msg.target_speed_mps>0.
    source=node.candidate;old_generation(node);original=copy.deepcopy(source.header.stamp);fresh_inputs(node)
    failure=copy.deepcopy(source);failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: INPUT_AGED_DURING_EXECUTION_CHECK';node.on_candidate(failure);node.tick()
    assert node.output.msg.valid and node.output.msg.target_speed_mps>0.
    assert node.candidate is source and source.header.stamp==original
    assert node.output.msg.obstacle_stamp==node.objects.header.stamp
    assert json.loads(node.status_pub.msg.data)['retained_while_replanning']
    obstruction(node);node.tick()
    assert node.output.msg.blocked and 'FULL_BODY_COLLISION' in node.output.msg.status


@pytest.mark.parametrize('authority',['stop_service','emergency_latch'])
def test_10_connected_stop_authority_overrides_safe_path_and_cannot_auto_clear(authority):
    # No traffic/pedestrian/stopline FSM subscriber exists in this tracker.
    # This verifies its connected explicit stop and independent latch gates.
    node,route=setup_node(30.,True)
    class Capture:
        def publish(self,msg):self.msg=msg
    node.publisher=Capture()
    try:
        node.state.twist.linear.x=3.;node.on_local(local(node,route));node.tick()
        assert node.active
        if authority=='stop_service':
            assert node.stop(Trigger.Request(),Trigger.Response()).success
        else:
            node.safety_enabled=True
            node.on_safety(String(data=json.dumps(dict(input_valid=True,emergency=True,emergency_latched=True,safe_speed_limit_mps=0.))))
        node.on_local(local(node,route));node.tick()
        command=node.publisher.msg
        assert not node.active and not command.active
        packet=control_packet(command.target_speed_mps,command.steering_tire_angle,command.stop or not command.active,245)
        fields=struct.unpack_from('<BBBfffff',packet,len(b'#MoraiCtrlCmd$')+16)
        assert fields[3:7]==(0.,0.,0.,1.)
        if authority=='emergency_latch':assert not node.start(Trigger.Request(),Trigger.Response()).success
        node.on_local(local(node,route));node.tick();assert not node.active
    finally:
        node.destroy_node();rclpy.shutdown()
