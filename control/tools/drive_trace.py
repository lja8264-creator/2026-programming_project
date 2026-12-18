#!/usr/bin/env python3
"""Record speed-limit sources, steering and pose at ~10 Hz (read-only)."""
import json,sys,time,rclpy
from rclpy.node import Node
from std_msgs.msg import String
class T(Node):
    def __init__(s,path):
        super().__init__('drive_trace');s.f=open(path,'a',buffering=1);s.st=None;s.ex=None
        s.create_subscription(String,'/navigation/controller_status',s.on_st,5)
        s.create_subscription(String,'/planning/execution_status',s.on_ex,5)
        s.create_timer(.1,s.tick)
    def on_st(s,m):s.st=m.data
    def on_ex(s,m):s.ex=m.data
    def tick(s):
        if s.st is None:return
        try:
            d=json.loads(s.st);e=json.loads(s.ex) if s.ex else {}
            s.f.write(json.dumps(dict(t=time.time(),msg=d.get('message'),lim=d.get('speed_limit_sources'),
                cmd=d.get('command_trace'),corner=d.get('corner_speed_hold'),corner_ctx=d.get('corner_hold_context'),
                safety=(d.get('safety') or {}).get('measured_curvature'),
                ex=e))+'\n')
        except Exception as err:s.f.write(json.dumps(dict(t=time.time(),err=str(err)))+'\n')
rclpy.init();rclpy.spin(T(sys.argv[1]))
