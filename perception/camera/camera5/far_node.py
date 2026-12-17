"""Independent opt-in ROS adapter for the long-range lane detector."""
import cv2
import time
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from morai_camera.lane_detector import LaneDetectorNode
from morai_navigation.common import run
from far_detector import FarLaneDetector
from bev_display import comparison_view


class FarLaneNode(LaneDetectorNode):
    def __init__(self):
        super().__init__()
        image_topic=self.get_parameter('image_topic').value
        for sub in list(self.subscriptions):
            if sub.topic_name==image_topic:self.destroy_subscription(sub)
        # Native-HD processing may run below the camera FPS. Take the latest
        # image instead of draining a queue of five already old frames.
        self.create_subscription(Image,image_topic,self.on_image,
            QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.metric_pub=self.create_publisher(Image,'/camera/lane_bev_metric',qos_profile_sensor_data)
        self.metric_masks_pub=self.create_publisher(Image,'/camera/lane_masks_metric',qos_profile_sensor_data)
        self.windows_pub=self.create_publisher(Image,'/camera/lane_windows_metric',qos_profile_sensor_data)
        self.metric_shape=None
        self.last_metric_at=0.

    def make_detector(self):
        return FarLaneDetector(projection=self.projection,roi_trapezoid=self.roi_trapezoid,
            smooth_masks=self.smooth_masks,roi_polygon=self.roi_polygon)

    def on_image(self,msg):
        previous=self.last_rx;show=self.show
        # The base adapter retains its original processing grid and JSON
        # contract. Its old aspect-distorted GUI is replaced only here.
        self.show=False
        try:super().on_image(msg)
        finally:self.show=show
        if self.last_rx==previous:return
        # Drawing must not delay the lane-result stream. The GUI/metric topics
        # update at most 10Hz; recognition still processes incoming images.
        mono=time.monotonic()
        if ((not show and not self.metric_pub.get_subscription_count()and not self.metric_masks_pub.get_subscription_count()and not self.windows_pub.get_subscription_count())
                or mono-self.last_metric_at<.1):
            if show:
                cv2.imshow(self.windows[0],self.detector.last_overlay)
                if self.roi_editor is not None:cv2.imshow(self.roi_window,self.roi_editor.render())
            return
        self.last_metric_at=mono
        metric=comparison_view(self.detector)if show or self.metric_pub.get_subscription_count()else None
        masks=comparison_view(self.detector,masks=True)if self.metric_masks_pub.get_subscription_count()else None
        windows=comparison_view(self.detector,windows=True)if show or self.windows_pub.get_subscription_count()else None
        for publisher,picture in [(self.metric_pub,metric),(self.metric_masks_pub,masks),(self.windows_pub,windows)]:
            if picture is None:continue
            output=self.bridge.cv2_to_imgmsg(picture,encoding='bgr8');output.header=msg.header
            publisher.publish(output)
        if show:
            overlay=self.detector.last_overlay
            if self.metric_shape!=metric.shape[:2]:
                for name,picture in zip(self.windows[:3],(overlay,metric,windows)):
                    maximum_height=720
                    target_height=min(maximum_height,picture.shape[0])
                    cv2.resizeWindow(name,round(target_height*picture.shape[1]/picture.shape[0]),target_height)
                if self.roi_editor is not None:
                    cv2.resizeWindow(self.roi_window,800,round(800*overlay.shape[0]/overlay.shape[1]))
                self.metric_shape=metric.shape[:2]
            for name,picture in zip(self.windows[:3],(overlay,metric,windows)):cv2.imshow(name,picture)
            if self.roi_editor is not None:cv2.imshow(self.roi_window,self.roi_editor.render())


if __name__=='__main__':raise SystemExit('1번 카메라 차선 인식은 제거됐습니다. Camera-5 실행기를 사용하세요.')
