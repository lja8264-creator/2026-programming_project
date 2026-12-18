"""Real DDS: a paused safety bridge must retain the intermediate scan poses."""
import time
import rclpy
from rclpy.time import Time
from rclpy.executors import SingleThreadedExecutor
from nav_msgs.msg import Odometry
from morai_navigation.execution_obstacle_bridge import ExecutionObstacleBridge


def test_queued_pose_burst_retains_scan_time_transform():
    rclpy.init(domain_id=98)
    node=ExecutionObstacleBridge();sender=rclpy.create_node('pose_burst_sender')
    executor=SingleThreadedExecutor();executor.add_node(node);executor.add_node(sender)
    publisher=sender.create_publisher(Odometry,'/localization/kinematic_state',256)
    try:
        end=time.monotonic()+3.
        while publisher.get_subscription_count()==0 and time.monotonic()<end:
            executor.spin_once(timeout_sec=.02)
        assert publisher.get_subscription_count()==1
        first=node.get_clock().now().nanoseconds-250_000_000
        # Delivery is deliberately paused while real, distinct samples queue.
        for i in range(25):
            m=Odometry();m.header.frame_id='mgeo_local';m.child_frame_id='base_link'
            m.header.stamp.sec,m.header.stamp.nanosec=divmod(first+i*10_000_000,10**9)
            m.pose.pose.position.x=float(i);m.pose.pose.orientation.w=1.
            publisher.publish(m)
        end=time.monotonic()+2.
        while time.monotonic()<end:
            executor.spin_once(timeout_sec=.01)
            if node.scan_buffer.last is not None and node.scan_buffer.last>=(first+240_000_000)/1e9:break
        transform=node.scan_buffer.buffer.lookup_transform('mgeo_local','base_link',Time(nanoseconds=first+50_000_000))
        assert transform.transform.translation.x==5.
        assert not node.scan_buffer.gaps
    finally:
        executor.shutdown();node.destroy_node();sender.destroy_node();rclpy.shutdown()
