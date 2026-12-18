"""Conditional restart permission never substitutes stopped CLEAR for motion.

Every service call is isolated without spinning or sending UDP. Default manual
reset and the actual emergency envelope remain unchanged.
"""
import copy
import json
import math
import time

import pytest
import rclpy
from geometry_msgs.msg import Point,Vector3
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl,TrackedObstacle,TrackedObstacles
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge,load_safety_latch_event


def wall(message,x,y,width=2.,length=2.):
    item=TrackedObstacle();item.id=1;item.source_id=47
    item.pose.position=Point(x=float(x),y=float(y),z=1.);item.pose.orientation.w=1.
    item.size=Vector3(x=float(length),y=float(width),z=2.)
    item.last_observed_stamp=copy.deepcopy(message.header.stamp)
    item.occupied_footprint=[Point(x=float(a),y=float(b)) for a,b in
        [(x-length/2,y-width/2),(x+length/2,y-width/2),(x+length/2,y+width/2),(x-length/2,y+width/2)]]
    message.objects=[item]


@pytest.fixture
def bridge():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','safety_enabled:=true','-p','auto_safety_recovery:=true'])
    n=VehicleCommandBridge()
    n.send=lambda *args,**kwargs:pytest.fail('A recovery check must never actuate a vehicle')
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
    state.map_id=1;state.status=CmdAndPoseVel.VALID;state.pose.orientation.w=1.;state.twist.linear.x=30/3.6
    n.on_state(state)
    objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True
    wall(objects,12.,0.,width=1.8,length=4.);n.on_obstacles(objects)
    command=VehicleControl();command.header=copy.deepcopy(state.header);command.map_id=1
    command.target_speed_mps=30/3.6;command.active=True;command.stop=False;n.on_command(command)
    assert n.safety(command)['emergency_latched']
    # New stationary state and a stopped/inactive prospective intent are
    # distinct observations made after the real first-trigger evidence.
    stamp=n.get_clock().now().to_msg();state=copy.deepcopy(state);state.header.stamp=copy.deepcopy(stamp)
    state.twist.linear.x=0.;n.on_state(state)
    objects=copy.deepcopy(objects);objects.header.stamp=copy.deepcopy(stamp);objects.objects=[];n.on_obstacles(objects)
    command=copy.deepcopy(command);command.header.stamp=copy.deepcopy(stamp)
    command.active=False;command.stop=True;command.target_speed_mps=1.;n.on_command(command)
    n.last_sent_angle=0.;n.last_sent_stamp=stamp.sec+stamp.nanosec/1e9;n.last_sent_map_id=1
    try:yield n
    finally:n.destroy_node();rclpy.shutdown()


def recover(n):return n.recover_safety(Trigger.Request(),Trigger.Response())


def test_fresh_low_speed_inactive_intent_can_recover_without_send_or_lost_evidence(bridge):
    evidence=copy.deepcopy(bridge.safety_latch_event);bridge.blocked=True
    result=recover(bridge)
    assert result.success and not bridge.safety_latched and not bridge.blocked
    assert bridge.safety_latch_event==evidence and bridge.safety_recovery_count==1
    assert bridge.last_safety_recovery['target_speed_mps']==1.
    assert bridge.last_safety_recovery['obstacle_stamp_s']>evidence['obstacle_stamp']
    assert all(c['safe_limit_mps'] is None or c['safe_limit_mps']>=1. for c in bridge.last_safety_recovery['checks'])
    assert not bridge.command.active and bridge.command.stop
    assert not recover(bridge).success and bridge.safety_recovery_count==1


def test_default_is_disabled_and_existing_manual_reset_still_works():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=false','-p','safety_enabled:=true'])
    n=VehicleCommandBridge();n.send=lambda *args:pytest.fail('No UDP')
    try:
        n.safety_latched=True
        assert not recover(n).success and n.safety_latched
        assert not n.cfg['auto_safety_recovery']
        assert n.cfg['safety_latch_restore_path']==''
        n.state=CmdAndPoseVel();n.state.twist.linear.x=0.
        n.last_safety=dict(input_valid=True,emergency=False);n.command=None
        assert n.reset_safety(Trigger.Request(),Trigger.Response()).success
        assert not n.safety_latched
    finally:n.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('fault',[
    'disabled','preview','safety_disabled','no_event','diagnostic_error','contact_trigger','contact_distance',
    'not_emergency','wrong_reason','future_event','event_map','event_frame','obstacle_frame',
    'state_stale','state_receive_stale','command_stale','command_receive_stale','objects_stale','objects_receive_stale',
    'objects_invalid','objects_map','objects_frame','old_observation','duplicate_object','moving','active','not_stopped',
    'zero_target','high_target','nan_target','steer_unbounded','held_unbounded','sent_stale','sent_map','bad_pose',
    'missing_curvature','old_intent','old_state','old_scan'])
def test_invalid_or_unauthorized_recovery_never_clears_the_latch(bridge,fault):
    n=bridge
    if fault=='disabled':n.cfg['auto_safety_recovery']=False
    if fault=='preview':n.cfg['drive_enabled']=False
    if fault=='safety_disabled':n.cfg['safety_enabled']=False
    if fault=='no_event':n.safety_latch_event=None
    if fault=='diagnostic_error':n.safety_latch_event['diagnostic_error']='capture unavailable'
    if fault=='contact_trigger':n.safety_latch_event['trigger']='CLEARANCE_ENVELOPE'
    if fault=='contact_distance':n.safety_latch_event['braking_result']['clearance_m']=1.5
    if fault=='not_emergency':n.safety_latch_event['braking_result']['emergency']=False
    if fault=='wrong_reason':n.safety_latch_event['reason']='OTHER_EMERGENCY'
    if fault=='future_event':n.safety_latch_event['captured_at']+=10.
    if fault=='event_map':n.safety_latch_event['map_id']=2
    if fault=='event_frame':n.safety_latch_event['frame_id']='another_map'
    if fault=='obstacle_frame':n.safety_latch_event['obstacle_frame_id']='base_link'
    if fault=='state_stale':n.state.header.stamp.sec-=1
    if fault=='state_receive_stale':n.state_rx-=1.
    if fault=='command_stale':n.command.header.stamp.sec-=1
    if fault=='command_receive_stale':n.command_rx-=1.
    if fault=='objects_stale':n.tracked.header.stamp.sec-=1
    if fault=='objects_receive_stale':n.tracked_rx-=1.
    if fault=='objects_invalid':n.tracked.valid=False
    if fault=='objects_map':n.tracked.map_id=2
    if fault=='objects_frame':n.tracked.header.frame_id='base_link'
    if fault in ('old_observation','duplicate_object'):
        wall(n.tracked,12.,0.)
        if fault=='old_observation':n.tracked.objects[0].last_observed_stamp.sec-=1
        else:n.tracked.objects.append(copy.deepcopy(n.tracked.objects[0]))
    if fault=='moving':n.state.twist.linear.x=.1
    if fault=='active':n.command.active=True
    if fault=='not_stopped':n.command.stop=False
    if fault=='zero_target':n.command.target_speed_mps=0.
    if fault=='high_target':n.command.target_speed_mps=40/3.6
    if fault=='nan_target':n.command.target_speed_mps=float('nan')
    if fault=='steer_unbounded':n.command.steering_tire_angle=math.radians(36.25)+.001
    if fault=='held_unbounded':n.last_sent_angle=math.radians(36.25)+.001
    if fault=='sent_stale':n.last_sent_stamp-=1.
    if fault=='sent_map':n.last_sent_map_id=2
    if fault=='bad_pose':n.state.pose.orientation.w=0.
    if fault=='missing_curvature':n.safety_latch_event.pop('measured_curvature')
    if fault=='old_intent':n.command.header.stamp.sec-=1
    if fault=='old_state':n.safety_latch_event['state_stamp']=n.state.header.stamp.sec+n.state.header.stamp.nanosec/1e9
    if fault=='old_scan':n.safety_latch_event['obstacle_stamp']=n.tracked.header.stamp.sec+n.tracked.header.stamp.nanosec/1e9
    evidence=copy.deepcopy(n.safety_latch_event)
    assert not recover(n).success
    assert n.safety_latched and n.safety_recovery_count==0 and n.last_safety_recovery is None
    assert n.safety_latch_event==evidence


def test_stopped_straight_clear_does_not_release_unsafe_turning_restart_at_cruise(bridge):
    n=bridge;wall(n.tracked,8.,4.)
    n.safety_latch_event['measured_curvature']=.15
    n.last_sent_angle=math.atan(.15*n.cfg['wheelbase'])
    n.command.target_speed_mps=30/3.6
    result=n.safety(n.command)
    assert result['input_valid'] and not result['emergency'] and result['safe_speed_limit_mps']==30/3.6
    assert not recover(n).success and n.safety_latched


def test_same_turning_restart_can_fit_a_low_positive_speed_without_using_zero_speed(bridge):
    n=bridge;wall(n.tracked,8.,4.)
    n.safety_latch_event['measured_curvature']=.15;n.last_sent_angle=math.atan(.15*n.cfg['wheelbase'])
    n.command.target_speed_mps=.5
    assert recover(n).success
    assert any(c['safe_limit_mps'] is not None for c in n.last_safety_recovery['checks'])
    assert n.last_safety_recovery['target_speed_mps']==.5


def test_intermediate_steering_hypothesis_is_checked_even_when_both_ends_are_clear(bridge):
    n=bridge;wall(n.tracked,13.5,5.5,width=1.,length=2.)
    n.safety_latch_event['measured_curvature']=.1;n.last_sent_angle=math.atan(.1*n.cfg['wheelbase'])
    n.command.target_speed_mps=30/3.6
    assert not recover(n).success and n.safety_latched


def test_current_body_contact_requires_manual_reset(bridge):
    wall(bridge.tracked,1.,0.)
    assert not recover(bridge).success and bridge.safety_latched


@pytest.mark.parametrize('fault',[
    'missing_result','null_result','list_result','missing_command_stamp','nan_state_stamp',
    'negative_obstacle_stamp','future_command_stamp','missing_speed','zero_speed','nan_speed',
    'zero_requested','missing_stopping','inconsistent_stopping','nan_limit','negative_limit','missing_age','negative_age'])
def test_malformed_first_trigger_evidence_is_refused_without_service_exception(bridge,fault):
    event=bridge.safety_latch_event
    if fault=='missing_result':event.pop('braking_result')
    if fault=='null_result':event['braking_result']=None
    if fault=='list_result':event['braking_result']=[]
    if fault=='missing_command_stamp':event.pop('command_stamp')
    if fault=='nan_state_stamp':event['state_stamp']=float('nan')
    if fault=='negative_obstacle_stamp':event['obstacle_stamp']=-1.
    if fault=='future_command_stamp':event['command_stamp']=event['captured_at']+1.
    if fault=='missing_speed':event.pop('speed_mps')
    if fault=='zero_speed':event['speed_mps']=0.
    if fault=='nan_speed':event['speed_mps']=float('nan')
    if fault=='zero_requested':event['requested_speed_mps']=0.
    if fault=='missing_stopping':event['braking_result'].pop('required_stopping_m')
    if fault=='inconsistent_stopping':event['braking_result']['required_stopping_m']=event['braking_result']['clearance_m']
    if fault=='nan_limit':event['braking_result']['safe_speed_limit_mps']=float('nan')
    if fault=='negative_limit':event['braking_result']['safe_speed_limit_mps']=-1.
    if fault=='missing_age':event['braking_result'].pop('sensor_age_s')
    if fault=='negative_age':event['braking_result']['sensor_age_s']=-.1
    evidence=copy.deepcopy(event)
    response=recover(bridge)
    assert not response.success and 'evidence' in response.message.lower()
    assert bridge.safety_latched and bridge.safety_recovery_count==0 and bridge.last_safety_recovery is None
    assert bridge.safety_latch_event==evidence


def test_inputs_expiring_during_checks_cannot_clear_the_latch(bridge,monkeypatch):
    import morai_vehicle_interface.vehicle_command_bridge as module
    original=module.braking_envelope;calls=[]
    def slow(*args,**kwargs):
        if not calls:time.sleep(.32)
        calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(module,'braking_envelope',slow)
    assert not recover(bridge).success and bridge.safety_latched
    assert bridge.safety_recovery_count==0


def saved_event():
    # Self-contained event evidence; unknown/full object data must survive
    # restoration without being interpreted as permission to actuate.
    return dict(captured_at=10.,reason='EMERGENCY_BRAKE',trigger='INSUFFICIENT_BRAKING_DISTANCE',
        state_stamp=9.9,obstacle_stamp=9.8,command_stamp=9.9,frame_id='mgeo_local',
        obstacle_frame_id='mgeo_local',map_id=1,pose=[1.,2.,.3],speed_mps=3.,requested_speed_mps=3.,
        measured_curvature=.1,braking_result=dict(emergency=True,clearance_m=5.,required_stopping_m=7.,
        safe_speed_limit_mps=2.,sensor_age_s=.2),objects=[dict(source_id=47,polygon=[[1,2],[3,4],[5,6]])],
        extra_evidence=dict(keep='exact original data'))


def test_restore_file_latches_boot_without_enabling_or_sending(tmp_path,monkeypatch):
    import morai_vehicle_interface.vehicle_command_bridge as module
    event=saved_event();path=tmp_path/'original.json';path.write_text(json.dumps(event))
    class NoSendSocket:
        def sendto(self,*args):pytest.fail('Restoration must never send UDP')
        def close(self):pass
    monkeypatch.setattr(module.socket,'socket',lambda *args:NoSendSocket())
    rclpy.init(args=['--ros-args','-p','safety_enabled:=true','-p','safety_latch_restore_path:='+str(path)])
    n=None
    try:
        n=VehicleCommandBridge()
        assert n.safety_latched and n.safety_latch_event==event
        assert not n.active and n.state is None and n.command is None
        assert not n.cfg['drive_enabled'] and not n.cfg['auto_safety_recovery']
        assert n.safety_recovery_count==0 and n.last_safety_recovery is None
        assert not recover(n).success and n.safety_latched
    finally:
        if n is not None:n.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('fault',['missing','invalid_json','non_dict','no_pose','no_result','no_stamp','nonfinite','wrong_reason'])
def test_restore_bad_file_fails_closed_before_socket_creation(tmp_path,monkeypatch,fault):
    import morai_vehicle_interface.vehicle_command_bridge as module
    event=saved_event();path=tmp_path/'original.json'
    if fault=='no_pose':event.pop('pose')
    if fault=='no_result':event['braking_result']=None
    if fault=='no_stamp':event.pop('obstacle_stamp')
    if fault=='nonfinite':event['measured_curvature']=float('nan')
    if fault=='wrong_reason':event['reason']='READY'
    if fault!='missing':path.write_text('{' if fault=='invalid_json' else json.dumps([] if fault=='non_dict' else event))
    with pytest.raises(ValueError,match='Cannot restore safety latch'):load_safety_latch_event(path)
    monkeypatch.setattr(module.socket,'socket',lambda *args:pytest.fail('Invalid restore must fail before socket setup'))
    rclpy.init(args=['--ros-args','-p','safety_enabled:=true','-p','safety_latch_restore_path:='+str(path)])
    try:
        with pytest.raises(ValueError,match='Cannot restore safety latch'):VehicleCommandBridge()
    finally:rclpy.shutdown()


def test_contact_event_can_only_restore_a_latch_not_restart_permission(tmp_path):
    event=saved_event();event['trigger']='CLEARANCE_ENVELOPE';event['braking_result']['clearance_m']=1.
    path=tmp_path/'contact.json';path.write_text(json.dumps(event))
    assert load_safety_latch_event(path)==event


def test_restored_latch_cannot_be_bypassed_by_disabled_safety_with_drive_enabled(tmp_path,monkeypatch):
    import morai_vehicle_interface.vehicle_command_bridge as module
    path=tmp_path/'original.json';path.write_text(json.dumps(saved_event()))
    monkeypatch.setattr(module.socket,'socket',lambda *args:pytest.fail('Unsafe restore configuration must fail before socket setup'))
    rclpy.init(args=['--ros-args','-p','drive_enabled:=true','-p','safety_enabled:=false',
        '-p','safety_latch_restore_path:='+str(path)])
    try:
        with pytest.raises(ValueError,match='Cannot restore safety latch while safety is disabled'):VehicleCommandBridge()
    finally:rclpy.shutdown()


@pytest.mark.parametrize('enabled,distance,allowed',[(False,1.2,False),(True,0.,False),(True,1.2,True)])
def test_noncontact_clearance_event_can_recover_only_with_opt_in_and_new_proof(bridge,enabled,distance,allowed):
    n=bridge;n.cfg['recover_clearance_near_miss']=enabled
    n.safety_latch_event['trigger']='CLEARANCE_ENVELOPE'
    n.safety_latch_event['braking_result']['clearance_m']=distance
    n.safety_latch_event['braking_result']['safe_speed_limit_mps']=0.
    response=recover(n)
    assert response.success is allowed
    assert n.safety_latched is (not allowed)
    if allowed:assert n.last_safety_recovery['near_miss']


def test_clearance_recovery_requires_current_two_metre_body_gap_even_beside_path(bridge):
    n=bridge;n.cfg['recover_clearance_near_miss']=True
    n.safety_latch_event['trigger']='CLEARANCE_ENVELOPE'
    n.safety_latch_event['braking_result']['clearance_m']=1.2
    wall(n.tracked,0.,2.8,width=.5,length=2.)
    response=recover(n)
    assert not response.success and n.safety_latched
    assert '2m' in response.message


def test_stationary_noncontact_proximity_event_can_recover_after_object_clears(bridge):
    n=bridge;n.cfg['recover_clearance_near_miss']=True
    n.safety_latch_event.update(trigger='CLEARANCE_ENVELOPE',speed_mps=0.,requested_speed_mps=0.)
    n.safety_latch_event['braking_result'].update(clearance_m=1.2,required_stopping_m=1.5,safe_speed_limit_mps=0.)
    assert recover(n).success
    assert not n.safety_latched and n.last_safety_recovery['near_miss']
