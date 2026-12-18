"""Delayed plant checks for scheduled deceleration without emergency bypass."""
import pytest
from morai_vehicle_interface.longitudinal_control import SpeedPID


def decelerate(enabled):
    pid=SpeedPID(max_accel=2.,max_decel=2.,deceleration_feedforward=enabled)
    speed=8.;applied=0.;lag=0.;demand=[]
    for i in range(240):
        t=i*.05;target=max(0.,8.-t)
        command=pid.update(target,speed,1000.+t)
        assert -2.<=command<=2.
        if speed>target:assert command<=0.
        applied+=(command-applied)*.05/.15
        speed=max(0.,speed+.05*applied)
        if 1.<t<7.:lag=max(lag,speed-target)
        demand.append(command)
    return lag,speed,demand


def test_feedforward_tracks_scheduled_stop_with_less_lag():
    before,_,_=decelerate(False);after,speed,demand=decelerate(True)
    assert after<before*.5
    assert speed<.05
    # Normal target ramps stay below maximum emergency-independent deceleration.
    assert min(demand)>-1.8


def test_repeated_source_observation_does_not_accumulate_feedforward():
    p=SpeedPID(deceleration_feedforward=True)
    p.update(8,8,10);p.update(7.9,8,10.1)
    value=p.target_deceleration
    for _ in range(20):p.update(7.9,8,10.1)
    assert p.target_deceleration==value
    p.reset();assert p.target_deceleration==0.


def test_acceleration_has_no_feedforward_braking():
    p=SpeedPID(deceleration_feedforward=True)
    p.update(1,0,10);p.update(2,0,10.1)
    assert p.diagnostics['feedforward']==0.


def test_new_stale_epoch_does_not_reuse_previous_deceleration():
    p=SpeedPID(deceleration_feedforward=True)
    p.update(8,8,10);p.update(7,8,10.1)
    assert p.target_deceleration<0
    p.update(9,8,11)
    assert p.target_deceleration==0.

@pytest.mark.parametrize('driving',[False,True])
def test_preview_bridge_cannot_publish_authoritative_safety(driving):
    import rclpy
    from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
    rclpy.init(args=['--ros-args','-p',f'drive_enabled:={str(driving).lower()}'])
    node=VehicleCommandBridge()
    try:
        assert (node.safety_pub.topic_name=='/safety/status')==driving
        assert (node.safe_command_pub.topic_name=='/safety/safe_control_cmd')==driving
    finally:node.destroy_node();rclpy.shutdown()
