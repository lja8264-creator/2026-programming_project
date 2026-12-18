"""Detector preserves source time, rejects stale/invalid images and has no GUI."""
import json
import sys
import types
import numpy as np
import pytest
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from morai_traffic_light.detector_node import TrafficLightDetectorNode
from morai_traffic_light.overlay import NAMES


class Capture:
    def __init__(self):self.items=[]
    def publish(self,msg):self.items.append(msg)


@pytest.fixture
def traffic_node(tmp_path,monkeypatch):
    calls=[]
    class Rows:
        def cpu(self):return self
        def tolist(self):return [[5.,6.,25.,26.,.9,4.]]
    class Model:
        def __init__(self,path):self.names=dict(enumerate(NAMES))
        def predict(self,frame,**kwargs):
            calls.append(frame.shape)
            return [types.SimpleNamespace(boxes=types.SimpleNamespace(data=Rows()))]
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=Model))
    weights=tmp_path/'test.pt';weights.write_bytes(b'mocked model')
    rclpy.init(args=['--ros-args','-p',f'weights:={weights}'])
    node=TrafficLightDetectorNode();node.overlay=Capture();node.results=Capture();node.status=Capture()
    yield node,calls
    node.destroy_node();rclpy.shutdown()


def image(node):
    msg=CvBridge().cv2_to_imgmsg(np.zeros((40,60,3),np.uint8),'bgr8')
    msg.header.frame_id='camera_link';msg.header.stamp=node.get_clock().now().to_msg()
    return msg


def test_detection_keeps_camera_time_and_stale_images_do_not_republish(traffic_node):
    node,calls=traffic_node;msg=image(node)
    node.on_image(msg);node.tick()
    assert node.overlay.items[-1].header==msg.header
    payload=json.loads(node.results.items[-1].data)
    assert payload['detections'][0]['name']=='left_and_green'
    assert payload['detections'][0]['confidence']==.9
    assert payload['stamp']==dict(sec=msg.header.stamp.sec,nanosec=msg.header.stamp.nanosec)
    assert node.count_publishers('/vehicle/control_cmd')==0
    node.tick();assert len(node.results.items)==1
    msg.header.stamp.sec-=2;node.on_image(msg);node.tick()
    assert node.last_status=='STALE' and len(node.results.items)==1
    assert len(calls)==2


def test_inference_finishing_after_deadline_does_not_publish(traffic_node,monkeypatch):
    node,_=traffic_node;msg=image(node);node.on_image(msg)
    original=node.model.infer
    late_ns=node.get_clock().now().nanoseconds+600_000_000
    def infer(frame):
        result=original(frame)
        monkeypatch.setattr(node,'get_clock',lambda:types.SimpleNamespace(now=lambda:Time(nanoseconds=late_ns)))
        return result
    monkeypatch.setattr(node.model,'infer',infer);node.tick()
    assert node.last_status=='INFERENCE_STALE'
    assert not node.results.items and not node.overlay.items


def test_invalid_encoding_reports_fault_without_inference(traffic_node):
    node,calls=traffic_node;msg=Image();msg.header=image(node).header
    msg.height=1;msg.width=1;msg.encoding='invalid_encoding';node.on_image(msg);node.tick()
    assert node.last_status=='INVALID_IMAGE' and not node.results.items
    assert len(calls)==1
