#!/usr/bin/env python3
"""Record /localization/gnss_status and /tunnel_lane/status (JSON strings) to JSONL (read-only)."""
import json, sys, time, rclpy
from std_msgs.msg import String
out = open(sys.argv[1], 'a', buffering=1)
rclpy.init(); n = rclpy.create_node('status_topic_recorder')
def cb(topic):
    def f(m):
        try: d = json.loads(m.data)
        except ValueError: d = m.data
        out.write(json.dumps(dict(t=round(time.time(), 2), topic=topic, d=d)) + '\n')
    return f
for t in ('/localization/gnss_status', '/tunnel_lane/status'):
    n.create_subscription(String, t, cb(t), 10)
try: rclpy.spin(n)
except KeyboardInterrupt: pass
