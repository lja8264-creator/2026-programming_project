"""Real DDS backlog test in the test domain; actuator socket cannot send."""
import time
from types import SimpleNamespace
import rclpy
from rclpy.executors import SingleThreadedExecutor
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,VehicleControl
from morai_navigation.path_tracker import PathTracker
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge


def test_paused_control_callbacks_receive_latest_state_and_command_only():
    rclpy.init(args=['--ros-args','-p','drive_enabled:=false','-p','auto_start:=false'])
    class Tracker(PathTracker):
        def __init__(self):self.seen=[];super().__init__()
        def on_state(self,msg):self.seen.append(msg.pose.position.x);super().on_state(msg)
    class Bridge(VehicleCommandBridge):
        def __init__(self):self.seen=[];self.commands=[];super().__init__()
        def on_state(self,msg):self.seen.append(msg.pose.position.x);super().on_state(msg)
        def on_command(self,msg):self.commands.append(msg.target_speed_mps);super().on_command(msg)
    tracker=Tracker();bridge=Bridge();source=rclpy.create_node('latest_input_test_source')
    tracker.publisher=SimpleNamespace(publish=lambda msg:None)
    bridge.sock.close()
    def forbidden(*args):raise AssertionError('Tests must never send actuator UDP')
    bridge.sock=SimpleNamespace(sendto=forbidden,close=lambda:None)
    executor=SingleThreadedExecutor()
    for node in (tracker,bridge,source):executor.add_node(node)
    states=source.create_publisher(CmdAndPoseVel,'/vehicle/state',10)
    commands=source.create_publisher(VehicleControl,'/vehicle/control_cmd',10)
    try:
        assert not bridge.cfg['drive_enabled'] and not tracker.drive_enabled
        end=time.monotonic()+2
        while time.monotonic()<end and (states.get_subscription_count()<2 or commands.get_subscription_count()<1):
            executor.spin_once(timeout_sec=.05)
        assert states.get_subscription_count()>=2 and commands.get_subscription_count()>=1
        # Pause executor delivery while DDS receives a burst, representing a
        # busy computation. Nothing may drain obsolete states on resumption.
        for i in range(60):
            state=CmdAndPoseVel();state.header.stamp=source.get_clock().now().to_msg()
            state.header.frame_id='mgeo_local';state.status=CmdAndPoseVel.VALID
            state.status_packet_length=181;state.map_id=1;state.pose.orientation.w=1.;state.pose.position.x=float(i)
            command=VehicleControl();command.header=state.header;command.map_id=1
            command.target_speed_mps=i*.01;command.active=False;command.stop=True
            states.publish(state);commands.publish(command);time.sleep(.002)
        time.sleep(.15)
        end=time.monotonic()+.5
        while time.monotonic()<end:executor.spin_once(timeout_sec=.02)
        assert tracker.seen==[59.]
        assert bridge.seen==[59.]
        assert bridge.commands==[.59]
    finally:
        executor.shutdown()
        for node in (source,tracker,bridge):node.destroy_node()
        rclpy.shutdown()
