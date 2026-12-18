#!/usr/bin/env python3
"""Log GNSS localizer status, vehicle-state validity and truth-vs-GNSS pose error during a drive (read-only)."""
import json, math, sys, time, rclpy
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from rclpy.qos import qos_profile_sensor_data
out = open(sys.argv[1], 'a', buffering=1)
rclpy.init(); n = rclpy.create_node('gnss_run_monitor')
S = dict(gnss=None, state=None)
def on_status(m): S['gnss'] = json.loads(m.data)
def on_state(m):
    S['state'] = (m.status, m.status_message, m.pose.position.x, m.pose.position.y, m.twist.linear.x)
n.create_subscription(String, '/localization/gnss_status', on_status, 10)
n.create_subscription(CmdAndPoseVel, '/vehicle/state', on_state, 10)
def tick():
    st = S['state']; g = S['gnss'] or {}
    if st is None: return
    out.write(json.dumps(dict(t=round(time.time(), 2), mode=g.get('status'), zone=g.get('in_denied_zone'),
        jump=g.get('last_exit_jump_m'), gps=g.get('gps'), ign=g.get('gps_ignored_zone'),
        valid=st[0], msg=st[1], x=round(st[2], 2), y=round(st[3], 2), v=round(st[4], 2))) + '\n')
n.create_timer(.2, tick)
rclpy.spin(n)
