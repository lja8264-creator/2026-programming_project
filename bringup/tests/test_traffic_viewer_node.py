"""Viewer hides old detections independently of a healthy inference process."""
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from morai_traffic_light.viewer_node import TrafficLightViewerNode


def test_viewer_displays_current_overlay_and_clears_stale_frames(monkeypatch):
    shown=[]
    for name in ['namedWindow','resizeWindow','destroyWindow']:
        monkeypatch.setattr(cv2,name,lambda *args:None)
    monkeypatch.setattr(cv2,'imshow',lambda name,frame:shown.append(frame.copy()))
    monkeypatch.setattr(cv2,'waitKey',lambda delay:0)
    monkeypatch.setattr(cv2,'getWindowProperty',lambda *args:1.)
    rclpy.init();node=TrafficLightViewerNode()
    try:
        node.tick();assert shown[-1].shape==(540,960,3)
        msg=CvBridge().cv2_to_imgmsg(np.full((40,60,3),99,np.uint8),'bgr8')
        msg.header.stamp=node.get_clock().now().to_msg();node.on_image(msg);node.tick()
        assert shown[-1].shape==(40,60,3) and np.all(shown[-1]==99)
        node.latest.header.stamp.sec-=2;node.tick()
        assert shown[-1].shape==(540,960,3)
        msg.header.stamp=node.get_clock().now().to_msg();node.on_image(msg)
        node.received=time.monotonic()-1.;node.tick()
        assert shown[-1].shape==(540,960,3)
        assert node.count_publishers('/vehicle/control_cmd')==0
    finally:node.destroy_node();rclpy.shutdown()
