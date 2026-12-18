"""Fresh camera image -> six-class detections and overlay; no GUI/control."""
import json
import math
import time
import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from .model import YoloTrafficModel
from .overlay import NAMES, draw_detections


class TrafficLightDetectorNode(Node):
    def __init__(self):
        super().__init__('traffic_light_detector')
        def param(name, value):
            return self.declare_parameter(name, value, ParameterDescriptor(read_only=True)).value
        weights = param('weights', '')
        self.conf = float(param('confidence', .35))
        self.size = int(param('image_size', 640))
        rate = float(param('inference_hz', 15.))
        self.timeout = float(param('image_timeout_s', .5))
        if not math.isfinite(rate) or not 0 < rate <= 60 or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Invalid inference rate or image timeout')
        self.model = YoloTrafficModel(weights, self.conf, self.size, param('device', '0'),
                                     int(param('max_detections', 50)))
        self.model_sha = self.model.sha256
        self.bridge = CvBridge()
        self.latest = None
        self.processed = None
        self.last_status = 'WAITING'
        self.frames = 0
        self.last_details = {}
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.overlay = self.create_publisher(Image, '/camera/traffic_overlay', qos)
        self.results = self.create_publisher(String, '/camera/traffic_detections', 1)
        self.status = self.create_publisher(String, '/camera/traffic_status', 1)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos)
        self.create_timer(1 / rate, self.tick)
        self.create_timer(.5, self.heartbeat)
        self.get_logger().info(f'Traffic model ready: {weights}; classes={list(NAMES)}')

    def on_image(self, msg):
        self.latest = msg

    def report(self, status, **details):
        self.last_status = status
        self.last_details = details
        self.status.publish(String(data=json.dumps(dict(status=status, frames=self.frames,
            model_sha256=self.model_sha, **details), allow_nan=False)))

    def heartbeat(self):
        self.report(self.last_status, **self.last_details)

    def tick(self):
        msg = self.latest
        now = self.get_clock().now().nanoseconds / 1e9
        stamp = None if msg is None else msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        if stamp is None or stamp <= 0 or not 0 <= now - stamp <= self.timeout:
            self.report('WAITING' if msg is None else 'STALE')
            return
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if key == self.processed:
            return
        self.processed = key
        started = time.monotonic()
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            detections = self.model.infer(frame)
            latency_ms = (time.monotonic() - started) * 1000.
            if not 0 <= self.get_clock().now().nanoseconds / 1e9 - stamp <= self.timeout:
                self.report('INFERENCE_STALE', inference_ms=latency_ms)
                return
            image = draw_detections(frame, detections)
            cv2.putText(image, f'6-class YOLO | {latency_ms:.0f} ms | conf {self.conf:.2f}',
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            out = self.bridge.cv2_to_imgmsg(image, 'bgr8')
            out.header = msg.header
            self.overlay.publish(out)
            payload = dict(stamp=dict(sec=msg.header.stamp.sec, nanosec=msg.header.stamp.nanosec),
                           frame_id=msg.header.frame_id, width=frame.shape[1], height=frame.shape[0],
                           detections=detections)
            self.results.publish(String(data=json.dumps(payload, allow_nan=False)))
            self.frames += 1
            self.report('RECEIVING', inference_ms=latency_ms, detections=detections)
        except (ValueError, cv2.error, CvBridgeError) as error:
            self.report('INVALID_IMAGE', reason=str(error))


# Compatibility for earlier Python imports. The executable has its own package.
TrafficDetectorNode = TrafficLightDetectorNode


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TrafficLightDetectorNode()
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
