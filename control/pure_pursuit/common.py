"""Shared state freshness and node lifecycle helpers."""
import json
import math
import time

import rclpy
from morai_common.executor import spin as morai_spin
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from vehicle_state_interface_msgs.msg import CmdAndPoseVel


def parameter(node, name, default):
    return node.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value


def fresh_state(node, state, received, frame='mgeo_local', timeout=.3):
    if state is None or state.status != CmdAndPoseVel.VALID:
        raise ValueError('Vehicle state missing or invalid')
    if state.header.frame_id != frame:
        raise ValueError('Vehicle and map frames differ: ' + state.header.frame_id)
    stamp = state.header.stamp.sec + state.header.stamp.nanosec/1e9
    if (time.monotonic()-received > timeout or stamp <= 0
            or abs(node.get_clock().now().nanoseconds/1e9-stamp) > timeout):
        raise ValueError('Vehicle state stale')
    p, q = state.pose.position, state.pose.orientation
    if not all(math.isfinite(v) for v in (p.x,p.y,p.z,q.x,q.y,q.z,q.w,state.twist.linear.x)):
        raise ValueError('Nonfinite vehicle state')
    norm = math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
    if norm < 1e-6:
        raise ValueError('Invalid vehicle orientation')
    x,y,z,w = [v/norm for v in (q.x,q.y,q.z,q.w)]
    yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return [p.x,p.y,yaw,state.twist.linear.x]


def run(cls, args=None, threads=1):
    rclpy.init(args=args)
    node = None; executor = None
    try:
        node = cls()
        if threads>1:
            from rclpy.executors import MultiThreadedExecutor
            executor=MultiThreadedExecutor(num_threads=threads);executor.add_node(node);executor.spin()
        else:morai_spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if executor is not None:executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
