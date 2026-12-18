"""Camera-1 projection geometry and ROS output contracts."""
from pathlib import Path
import json
import time

import cv2
import numpy as np
import pytest
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from morai_camera.lane_core import LaneDetector
from morai_camera.lane_detector import LaneDetectorNode
from morai_camera.lane_projection import LaneProjection


SENSOR = Path(__file__).resolve().parents[1] / 'src/morai_camera/config/camera1_sensor.json'


def test_ground_projection_round_trip_and_scaled_input(tmp_path):
    # Include nonzero roll/pitch/yaw so a zero-pose-only transform cannot pass.
    sensor = json.loads(SENSOR.read_text())
    sensor['cameraList'][0]['rot'] = dict(roll='2', pitch='5', yaw='3')
    path = tmp_path / 'camera.json'
    path.write_text(json.dumps(sensor))
    projection = LaneProjection(path)
    for h, w in [(480, 640), (960, 1280)]:
        projection.prepare(h, w)
        expected = np.float32([[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]])
        bev = cv2.perspectiveTransform(projection.source[None], projection.matrix)
        assert np.allclose(bev, expected, atol=.002)
        assert np.allclose(cv2.perspectiveTransform(bev, projection.inverse)[0], projection.source, atol=.002)
        assert 0 < projection.crop_top < h-1
    with pytest.raises(ValueError, match='aspect ratio'):
        projection.prepare(300, 640)


def test_parallel_ground_lanes_remain_parallel_in_bev():
    projection = LaneProjection(SENSOR)
    projection.prepare(480, 640)
    # Paint real ground lines, then project them into the perspective image.
    frame = np.full((480, 640, 3), 70, np.uint8)
    for y in (-1.0, 1.0):
        ground = np.array([[projection.camera.position[0]+d, y+projection.camera.position[1]]
                           for d in np.linspace(.8, 5.6, 400)])
        pixels, _ = projection.camera.project(ground)
        cv2.polylines(frame, [np.rint(pixels).astype(np.int32)], False, (240, 240, 240), 3)
    detector = LaneDetector(projection=projection)
    for _ in range(3):
        detector.process(frame)
    assert detector.last_center_status == 'detected'
    assert all(f is not None for f in detector.last_fits)
    for fit, expected in zip(detector.last_fits, [219.66, 419.34]):
        rows = np.linspace(fit[1], fit[2], 20)
        assert np.max(np.abs(np.polyval(fit[0], rows/479)-expected)) < 4


def test_initial_search_prefers_near_lane_over_bright_adjacent_curb():
    detector = LaneDetector(projection=LaneProjection(SENSOR))
    binary = np.zeros((480, 640), np.uint8)
    for x, thickness in [(150, 8), (360, 8), (490, 40)]:
        cv2.line(binary, (x, 0), (x, 479), 255, thickness)
    for _ in range(3):
        fits, _ = detector.search(binary)
    assert all(f is not None for f in fits)
    assert abs(fits[1][0][2] - 360) < 2


def test_1080p_calibration_keeps_fov_instead_of_stretching_4_by_3_image():
    hd = LaneProjection(SENSOR.with_name('camera1_sensor_1080p.json'))
    sd = LaneProjection(SENSOR)
    hd.prepare(1080, 1920);sd.prepare(480, 640)
    assert np.allclose(hd.camera.intrinsic, [[960,0,960],[0,960,540],[0,0,1]])
    assert np.allclose(hd.source, sd.source*3-[0,180], atol=.002)
    full = hd.source.copy()
    hd.prepare(540, 960)
    assert np.allclose(hd.source, full*.5, atol=.002)


def test_hd_input_uses_aspect_preserving_processing_dimensions():
    sensor=SENSOR.with_name('camera1_sensor_1080p.json')
    rclpy.init(args=['--ros-args','-p',f'sensor_file:={sensor}','-p','processing_width:=960'])
    node=LaneDetectorNode()
    try:
        msg=node.bridge.cv2_to_imgmsg(np.full((1080,1920,3),70,np.uint8),encoding='bgr8')
        msg.header.stamp=node.get_clock().now().to_msg();msg.header.frame_id='Camera-1'
        node.on_image(msg)
        assert node.projection._shape==(540,960)
        assert node.detector.last_bev.shape==(540,960,3)
        assert node.last_rx is not None
    finally:
        node.destroy_node();rclpy.shutdown()


def test_camera1_profile_switch_preserves_roi_ground_rays():
    sensor=SENSOR.with_name('camera1_sensor_1080p.json')
    rclpy.init(args=['--ros-args','-p',f'sensor_file:={sensor}','-p','processing_width:=960',
        '-p','auto_camera1_resolution:=true','-p','roi_enabled:=true',
        '-p','roi_top_ratio:=0.58','-p','roi_bottom_ratio:=0.99'])
    node=LaneDetectorNode()
    try:
        for h,w in [(1080,1920),(480,640),(1080,1920)]:
            msg=node.bridge.cv2_to_imgmsg(np.full((h,w,3),70,np.uint8),encoding='bgr8')
            msg.header.stamp=node.get_clock().now().to_msg();msg.header.frame_id='Camera-1'
            node.on_image(msg)
            assert node.last_rx is not None
            assert node.projection.camera.width==(1920 if w==1920 else 640)
            top,bottom=node.roi_trapezoid[:2]
            camera=node.projection.camera
            rays=(np.array([top,bottom])*(camera.height-1)-camera.intrinsic[1,2])/camera.intrinsic[1,1]
            assert np.allclose(rays,(np.array([.58,.99])*1079-540)/960)
    finally:
        node.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('roi_enabled', [False, True])
def test_ros_bev_dimensions_metadata_and_stale_reset(roi_enabled):
    rclpy.init(args=['--ros-args', '-p', f'sensor_file:={SENSOR}',
                    '-p', f'roi_enabled:={str(roi_enabled).lower()}',
                    '-p','smooth_bev_masks:=true'])
    node = LaneDetectorNode()
    observer = rclpy.create_node('camera1_test_observer')
    received = {}; subscriptions = []
    for topic, kind in [('/camera/lane_overlay', Image), ('/camera/lane_bev', Image),
                        ('/camera/lane_debug', Image), ('/perception/lane_detection', String)]:
        subscriptions.append(observer.create_subscription(kind, topic,
            lambda msg, topic=topic: received.__setitem__(topic, msg),
            qos_profile_sensor_data if kind is Image else 10))
    try:
        deadline = time.monotonic()+3
        while node.bev.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(observer, timeout_sec=.01)
        msg = node.bridge.cv2_to_imgmsg(np.full((480, 640, 3), 70, np.uint8), encoding='bgr8')
        msg.header.frame_id = 'Camera-1'; msg.header.stamp = node.get_clock().now().to_msg()
        node.on_image(msg)
        deadline = time.monotonic()+3
        while len(received) < 4 and time.monotonic() < deadline:
            rclpy.spin_once(observer, timeout_sec=.01)
        assert len(received) == 4
        assert (received['/camera/lane_bev'].width, received['/camera/lane_bev'].height) == (640, 480)
        assert received['/camera/lane_debug'].width == 1280
        payload = json.loads(received['/perception/lane_detection'].data)
        assert payload['bev']['camera_id'] == 1
        assert payload['smooth_bev_masks'] is True
        assert payload['roi']['mode'] == ('trapezoid' if roi_enabled else 'calibrated_bev')
        assert len(payload['roi']['polygon_pixels']) == 4
        assert payload['frame_id'] == 'Camera-1'
        assert node.count_publishers('/vehicle/control_cmd') == 0
        projection = node.projection
        roi = node.detector.roi_trapezoid
        node.last_rx = time.monotonic()-1
        node.check_stale()
        assert node.stale_reported
        assert node.detector.projection is projection
        assert node.detector.roi_trapezoid == roi
        assert node.detector.smooth_masks is True
        assert node.detector.previous == [None, None]
    finally:
        observer.destroy_node(); node.destroy_node(); rclpy.shutdown()
