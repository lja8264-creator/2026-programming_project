"""Unused acceleration-mode settings do not constrain legacy velocity mode."""
import pytest
import rclpy
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge


@pytest.mark.parametrize('mode',['velocity','acceleration'])
def test_acceleration_policy_limit_only_applies_when_selected(mode):
    rclpy.init(args=['--ros-args','-p','drive_enabled:=false','-p',
        'safety_deceleration_mps2:=0.5','-p','longitudinal_control_mode:='+mode])
    node=None
    try:
        if mode=='acceleration':
            with pytest.raises(ValueError,match='Nominal acceleration exceeds'):
                VehicleCommandBridge()
        else:
            node=VehicleCommandBridge()
            assert not node.active and not node.cfg['drive_enabled']
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
