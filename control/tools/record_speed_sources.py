#!/usr/bin/env python3
"""Record path_tracker speed limit sources + mux status (read-only) to JSONL, 5 Hz."""
import json, sys, time, rclpy
from std_msgs.msg import String
out = open(sys.argv[1], 'a', buffering=1); last = [0.]
rclpy.init(); n = rclpy.create_node('speed_source_recorder')
def cb(m):
    if time.time() - last[0] < .2: return
    last[0] = time.time()
    try: d = json.loads(m.data)
    except ValueError: return
    out.write(json.dumps(dict(t=round(time.time(), 2), msg=d.get('message'), src=d.get('speed_limit_sources'),
                              stop=d.get('last_stop_reason'))) + '\n')
n.create_subscription(String, '/navigation/controller_status', cb, 10)
try: rclpy.spin(n)
except KeyboardInterrupt: pass
