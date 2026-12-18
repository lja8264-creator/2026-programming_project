#!/usr/bin/env python3
"""Record RViz 'Publish Point' (/clicked_point) and '2D Goal Pose' (/goal_pose) clicks to JSONL (read-only)."""
import json, sys, time, rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
out = open(sys.argv[1], 'a', buffering=1)
rclpy.init(); n = rclpy.create_node('rviz_click_recorder')
def w(kind, frame, x, y):
    rec = dict(t=time.strftime('%H:%M:%S'), kind=kind, frame=frame, x=round(x, 3), y=round(y, 3))
    out.write(json.dumps(rec) + '\n'); print('CLICK', json.dumps(rec), flush=True)
n.create_subscription(PointStamped, '/clicked_point', lambda m: w('point', m.header.frame_id, m.point.x, m.point.y), 10)
n.create_subscription(PoseStamped, '/goal_pose', lambda m: w('goal', m.header.frame_id, m.pose.position.x, m.pose.position.y), 10)
rclpy.spin(n)
