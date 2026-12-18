import rclpy,pytest
from tf2_ros import ExtrapolationException
from vehicle_state_interface_msgs.msg import LidarObstacles
from morai_navigation.lattice_planner import LatticePlanner


def test_pending_scan_keeps_real_previous_timestamp_only_while_fresh():
    rclpy.init();n=LatticePlanner()
    try:
        n.last_odom=10.08;n.obstacle_key=(10,0)
        n.obstacle_history.append((10.,[{'center':[1,2,3]}]))
        msg=LidarObstacles();msg.header.stamp.sec=10;msg.header.stamp.nanosec=100000000
        def pending(_):raise ExtrapolationException('future pose pending')
        n.world_obstacles=pending
        assert n.update_obstacle_snapshot(msg,10.12)==(10,0)
        assert n.obstacle_history[-1][0]==10.
        with pytest.raises(ExtrapolationException):n.update_obstacle_snapshot(msg,10.6)
        n.world_obstacles=lambda _:[]
        assert n.update_obstacle_snapshot(msg,10.12)==(10,100000000)
    finally:n.destroy_node();rclpy.shutdown()


def test_future_pose_without_previous_scan_never_fabricates_free_space():
    rclpy.init();n=LatticePlanner()
    try:
        n.last_odom=10.08
        msg=LidarObstacles();msg.header.stamp.sec=10;msg.header.stamp.nanosec=100000000
        def pending(_):raise ExtrapolationException('future pose pending')
        n.world_obstacles=pending
        with pytest.raises(ExtrapolationException):n.update_obstacle_snapshot(msg,10.12)
        assert not n.obstacle_history and n.obstacle_key is None
    finally:n.destroy_node();rclpy.shutdown()
