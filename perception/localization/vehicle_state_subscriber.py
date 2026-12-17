"""Display vehicle odometry and detect missing, invalid, or stale state."""

import math
import time

import rclpy
from morai_common.executor import spin as morai_spin
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


def decode_state(msg):
    """Read odometry and convert its quaternion to a heading in radians."""
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    speed = msg.twist.twist.linear.x
    values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w, speed)
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Position, orientation, or speed is not finite')
    if not msg.header.frame_id or not msg.child_frame_id:
        raise ValueError('Coordinate frame names are missing')
    norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    if norm < 1e-6:
        raise ValueError('Orientation quaternion has zero length')
    x, y, z, w = (value / norm for value in (q.x, q.y, q.z, q.w))
    yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return {'x': p.x, 'y': p.y, 'z': p.z, 'yaw': yaw,
            'speed_mps': speed, 'frame_id': msg.header.frame_id,
            'child_frame_id': msg.child_frame_id}


class VehicleStateSubscriber(Node):
    """Subscribe to vehicle state without commanding or republishing it."""

    def __init__(self):
        super().__init__('vehicle_state_subscriber')
        descriptor = ParameterDescriptor(read_only=True)
        self.timeout = self.declare_parameter('stale_timeout', 0.3, descriptor).value
        interval = self.declare_parameter('print_interval', 1.0, descriptor).value
        if not all(math.isfinite(value) and value > 0 for value in (self.timeout, interval)):
            raise ValueError('stale_timeout and print_interval must be finite and positive')
        self.state = None
        self.last_rx = None
        self.last_stamp = None
        self.invalid_reason = None
        self.previous_health = None
        self.subscription = self.create_subscription(
            Odometry, '/localization/kinematic_state', self.callback, 10)
        self.timer = self.create_timer(interval, self.display)
        self.get_logger().info('Waiting for /localization/kinematic_state')

    def callback(self, msg):
        """Keep the newest usable state, rejecting invalid and repeated stamps."""
        try:
            state = decode_state(msg)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            if stamp <= 0:
                raise ValueError('Odometry timestamp is missing')
            # Repeated old samples must not extend the freshness window.
            if self.last_stamp == stamp:
                return
        except ValueError as error:
            self.invalid_reason = str(error)
            return
        self.state = state
        self.last_stamp = stamp
        self.last_rx = time.monotonic()
        self.invalid_reason = None

    def health(self):
        """Check receipt age and ROS timestamp age without changing state."""
        if self.invalid_reason is not None:
            return 'INVALID', self.invalid_reason
        if self.state is None:
            return 'WAITING', 'No vehicle state received'
        age = time.monotonic() - self.last_rx
        stamp_age = self.get_clock().now().nanoseconds / 1e9 - self.last_stamp
        if age > self.timeout or abs(stamp_age) > self.timeout:
            return 'STALE', f'receipt_age={age:.2f}s, stamp_age={stamp_age:.2f}s'
        return 'OK', f'age={age:.2f}s'

    def display(self):
        """Print fresh values periodically and report fault transitions once."""
        health, reason = self.health()
        if health != 'OK':
            if health != self.previous_health:
                self.get_logger().warning(f'{health}: {reason}')
            self.previous_health = health
            return
        state = self.state
        self.get_logger().info(
            f"OK | frame={state['frame_id']} | "
            f"X={state['x']:.2f}m Y={state['y']:.2f}m Z={state['z']:.2f}m | "
            f"yaw={math.degrees(state['yaw']):.2f}deg | "
            f"speed={state['speed_mps']:.2f}m/s "
            f"({state['speed_mps'] * 3.6:.2f}km/h) | {reason}")
        self.previous_health = health


def main(args=None):
    """Run the vehicle-state subscriber."""
    rclpy.init(args=args)
    node = None
    try:
        node = VehicleStateSubscriber()
        morai_spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
