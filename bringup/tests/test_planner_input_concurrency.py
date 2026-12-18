import json,time
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile,DurabilityPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacles,RoutePlan,LocalPlan
import morai_navigation.lattice_planner as module


def test_slow_planning_keeps_ingress_fresh_and_revalidates_before_publish(tmp_path,monkeypatch):
    (tmp_path/'link_set.json').write_text(json.dumps([{'idx':'a','points':[[-10.,0.,0.],[100.,0.,0.]],'width_start':3.5,'width_end':3.5}]))
    original=module.driving_plan
    def delayed(*args,**kwargs):time.sleep(.4);return original(*args,**kwargs)
    monkeypatch.setattr(module,'driving_plan',delayed)
    rclpy.init(args=['--ros-args','-p',f'map_path:={tmp_path}'])
    planner=module.LatticePlanner();feed=Node('planning_concurrency_feed');executor=MultiThreadedExecutor(num_threads=3)
    executor.add_node(planner);executor.add_node(feed)
    state_pub=feed.create_publisher(CmdAndPoseVel,'/vehicle/state',1);odom_pub=feed.create_publisher(Odometry,'/localization/kinematic_state',1);ob_pub=feed.create_publisher(LidarObstacles,'/perception/lidar_obstacles',1)
    route_pub=feed.create_publisher(RoutePlan,'/planning/route',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    route=RoutePlan();route.header.frame_id='mgeo_local';route.header.stamp=feed.get_clock().now().to_msg();route.map_id=1;route.link_ids=['a']
    for x in range(76):
        p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
    route_pub.publish(route);received=[]
    sub=feed.create_subscription(LocalPlan,'/planning/local_plan',lambda m:received.append((m,feed.get_clock().now().nanoseconds/1e9)),10)
    def publish():
        s=CmdAndPoseVel();s.header.frame_id='mgeo_local';s.header.stamp=feed.get_clock().now().to_msg();s.child_frame_id='base_link';s.map_id=1;s.status=CmdAndPoseVel.VALID;s.pose.position.x=5.;s.pose.orientation.w=1.;state_pub.publish(s)
        o=Odometry();o.header=s.header;o.child_frame_id='base_link';o.pose.pose=s.pose;odom_pub.publish(o)
        m=LidarObstacles();m.header.frame_id='base_link';stamp=feed.get_clock().now().nanoseconds-80000000;m.header.stamp.sec=stamp//10**9;m.header.stamp.nanosec=stamp%10**9;m.valid=True;ob_pub.publish(m)
    timer=feed.create_timer(.02,publish)
    try:
        end=time.monotonic()+3.5
        while time.monotonic()<end:executor.spin_once(timeout_sec=.02)
        valid=[(m,t) for m,t in received if m.valid and not m.blocked]
        assert len(valid)>=2,[(m.status) for m,t in received]
        for m,t in valid:
            assert t-module.seconds(m.header.stamp)<.2
            assert t-module.seconds(m.obstacle_stamp)<.3
    finally:executor.shutdown();planner.destroy_node();feed.destroy_node();rclpy.shutdown()
