"""Final command evidence represents successful UDP sends, not preview requests."""
import pytest
from test_brake_steering import bridge,fields
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge


def test_successful_drive_and_brake_report_the_packet_speed_and_stop_flag():
    node,packets=bridge()
    VehicleCommandBridge.send(node,8.,.2,False)
    assert node.last_sent_speed==pytest.approx(fields(packets[-1])[3]/3.6)
    assert node.last_sent_stop is False
    VehicleCommandBridge.send(node,8.,-.3,True)
    assert node.last_sent_speed==fields(packets[-1])[3]==0.
    assert node.last_sent_stop is True and fields(packets[-1])[6]==1.


def test_failed_transport_does_not_claim_a_new_stop_or_new_speed_was_sent():
    node,packets=bridge();VehicleCommandBridge.send(node,5.,.2,False)
    previous=(node.last_sent_speed,node.last_sent_stop,node.last_sent_stamp)
    def fail(*args):raise OSError('isolated failed transport')
    node.sock.sendto=fail;VehicleCommandBridge.send(node,stop=True)
    assert (node.last_sent_speed,node.last_sent_stop,node.last_sent_stamp)==previous
