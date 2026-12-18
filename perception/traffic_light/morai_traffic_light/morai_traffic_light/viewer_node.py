"""Independent OpenCV display of detector overlays; no model or UDP socket."""
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class TrafficLightViewerNode(Node):
    def __init__(self):
        super().__init__('traffic_light_viewer')
        self.timeout = float(self.declare_parameter('image_timeout_s', .5).value)
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Invalid image timeout')
        self.window = 'MORAI Traffic Lights - 6 classes'
        self.bridge = CvBridge()
        self.latest = None
        self.received = None
        self.displayed = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, '/camera/traffic_overlay', self.on_image, qos)
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 960, 540)
        self.create_timer(.04, self.tick)

    def on_image(self, msg):
        self.latest = msg
        self.received = time.monotonic()

    def tick(self):
        msg = self.latest
        stamp = 0. if msg is None else msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        now = self.get_clock().now().nanoseconds / 1e9
        fresh = (msg is not None and stamp > 0 and 0 <= now - stamp <= self.timeout
                 and 0 <= time.monotonic() - self.received <= self.timeout)
        if not fresh:
            image = np.zeros((540, 960, 3), np.uint8)
            text = 'WAITING FOR CAMERA / DETECTOR' if msg is None else 'CAMERA / DETECTION STREAM LOST'
            cv2.putText(image, text, (30, 260), cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 220, 255), 2)
            cv2.imshow(self.window, image)
            self.displayed = None
        elif self.displayed != stamp:
            cv2.imshow(self.window, self.bridge.imgmsg_to_cv2(msg, 'bgr8'))
            self.displayed = stamp
        if cv2.waitKey(1) & 255 in (ord('q'), 27) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
            self.context.try_shutdown()

    def destroy_node(self):
        try:
            cv2.destroyWindow(self.window)
        except cv2.error:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TrafficLightViewerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
