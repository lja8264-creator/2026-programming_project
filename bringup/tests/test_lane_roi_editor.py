"""User-edited Camera-1 masks survive saving and gate actual lane extraction."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import rclpy

from morai_camera.lane_core import LaneDetector
from morai_camera.lane_detector import LaneDetectorNode
from morai_camera.lane_projection import LaneProjection
from morai_camera.lane_roi import LaneRoiEditor, load_profiles, profile_key, save_profiles, validate_polygon


SENSOR = Path(__file__).resolve().parents[1] / 'src/morai_camera/config/camera1_sensor.json'
POINTS = np.array([[.43, .56], [.55, .56], [.57, .87], [.41, .87]])


@pytest.mark.parametrize('points', [
    [[-.1, .5], [.8, .5], [.9, .9], [.1, .9]],
    [[.1, .5], [.8, .5], [.1, .9], [.9, .9]],
    [[.1, .5], [.8, .5], [.4, .6], [.1, .9]],
    [[.1, .5], [.8, .5], [.9, np.nan], [.1, .9]],
    [[.1, .5], [.8, .5], [.9, .9]],
    [[.5, .5], [.5001, .5], [.5001, .5001], [.5, .5001]],
])
def test_invalid_or_crossing_roi_rejected(points):
    with pytest.raises(ValueError):
        validate_polygon(points)


def test_save_reload_profiles_and_invalid_file_does_not_become_default(tmp_path):
    path = tmp_path / 'camera1_roi.json'
    assert load_profiles(path) == {}
    profiles = {profile_key(480, 640): POINTS, profile_key(1080, 1920): POINTS * [.9, 1]}
    save_profiles(path, profiles)
    for key, points in load_profiles(path).items():
        assert np.allclose(points, profiles[key])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        save_profiles(path, {'1.333333': [[0, 0]]})
    assert path.read_bytes() == before
    bad = json.loads(before)
    bad['camera_id'] = 2
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='Camera-1'):
        load_profiles(path)


def test_mouse_edit_commit_invalid_rollback_and_reset():
    editor = LaneRoiEditor()
    frame = np.full((480, 640, 3), 40, np.uint8)
    editor.set_frame(frame, POINTS, POINTS)
    original = frame.copy()
    x, y = np.rint(POINTS[0] * [639, 479]).astype(int)
    editor.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
    editor.mouse(cv2.EVENT_MOUSEMOVE, 245, 250, 0)
    assert editor.take_pending() is None  # preview stays separate until released
    editor.mouse(cv2.EVENT_LBUTTONUP, 245, 250, 0)
    applied = editor.take_pending()
    assert np.allclose(applied[0], [245/639, 250/479])
    assert editor.render().shape == frame.shape
    assert np.array_equal(frame, original)
    editor.mouse(cv2.EVENT_LBUTTONDOWN, 245, 250, 0)
    editor.mouse(cv2.EVENT_LBUTTONUP, 630, 470, 0)
    assert editor.take_pending() is None
    assert np.allclose(editor.points, applied)
    editor.reset()
    assert np.allclose(editor.take_pending(), POINTS)


def test_saved_polygon_masks_lane_search_without_changing_projection():
    projection = LaneProjection(SENSOR, .8, 5., 5.6)
    for h, w in ((480, 640), (960, 1280)):
        projection.prepare(h, w)
        matrix = projection.matrix.copy()
        frame = np.full((h, w, 3), 40, np.uint8)
        for lateral in (1., -1.):
            ground = np.array([[projection.camera.position[0] + d,
                                projection.camera.position[1] + lateral]
                               for d in np.linspace(.8, 5., 400)])
            pixels, _ = projection.camera.project(ground)
            pixels *= [w / 640, h / 480]
            cv2.polylines(frame, [np.rint(pixels).astype(np.int32)], False, (220, 220, 220), 3)
        baseline = LaneDetector(projection=projection)
        masked = LaneDetector(projection=projection, roi_polygon=POINTS)
        for _ in range(3):
            baseline.process(frame)
            masked.process(frame)
        assert baseline.last_center_status == 'detected'
        assert masked.last_center_status == 'not found'
        assert np.allclose(masked.last_roi_polygon / [w-1, h-1], POINTS)
        assert np.array_equal(projection.matrix, matrix)


def test_node_reloads_roi_preserves_it_after_stale_and_keeps_aspect_profiles_separate(tmp_path):
    path = tmp_path / 'roi.json'
    key = profile_key(480, 640)
    save_profiles(path, {key: POINTS})
    rclpy.init(args=['--ros-args', '-p', f'sensor_file:={SENSOR}',
                     '-p', 'auto_camera1_resolution:=true', '-p', f'roi_config_file:={path}'])
    node = LaneDetectorNode()
    try:
        for h, w in ((480, 640), (960, 1280)):
            msg = node.bridge.cv2_to_imgmsg(np.full((h, w, 3), 70, np.uint8), encoding='bgr8')
            msg.header.stamp = node.get_clock().now().to_msg()
            node.on_image(msg)
            assert np.allclose(node.detector.roi_polygon, POINTS)
            assert node.count_publishers('/vehicle/control_cmd') == 0
        node.last_rx -= 2
        node.check_stale()
        assert np.allclose(node.detector.roi_polygon, POINTS)
        msg = node.bridge.cv2_to_imgmsg(np.full((540, 960, 3), 70, np.uint8), encoding='bgr8')
        msg.header.stamp = node.get_clock().now().to_msg()
        node.on_image(msg)
        assert node.roi_polygon is None  # a different FOV must not use the 4:3 mask
        assert key in node.roi_profiles
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_node_mouse_to_detection_save_key_and_reload(tmp_path, monkeypatch):
    for name in ('namedWindow', 'resizeWindow', 'setMouseCallback', 'imshow', 'destroyWindow'):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *args: 1)
    key = [-1]
    monkeypatch.setattr(cv2, 'waitKey', lambda *args: key[0])
    path = tmp_path / 'edited_roi.json'
    rclpy.init(args=['--ros-args', '-p', f'sensor_file:={SENSOR}',
                     '-p', 'show_window:=true', '-p', 'roi_editor:=true',
                     '-p', 'roi_enabled:=true', '-p', f'roi_config_file:={path}'])
    node = LaneDetectorNode()
    try:
        msg = node.bridge.cv2_to_imgmsg(np.full((480, 640, 3), 70, np.uint8), encoding='bgr8')
        msg.header.stamp = node.get_clock().now().to_msg()
        node.on_image(msg)
        editor = node.roi_editor
        x, y = np.rint(editor.points[0] * [639, 479]).astype(int)
        editor.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
        editor.mouse(cv2.EVENT_LBUTTONUP, x+20, y+10, 0)
        edited = editor.points.copy()
        key[0] = ord('s')
        node.update_windows()
        assert np.allclose(node.detector.roi_polygon, edited)
        assert np.allclose(load_profiles(path)[profile_key(480, 640)], edited)
        assert 'SAVED' in editor.message
        msg.header.stamp = node.get_clock().now().to_msg()
        node.on_image(msg)
        assert np.allclose(node.detector.last_roi_polygon/[639, 479], edited)
        key[0] = ord('r')
        node.update_windows()
        assert np.allclose(node.detector.roi_polygon, editor.default)
        # Reset is only persistent when the user saves again.
        assert np.allclose(load_profiles(path)[profile_key(480, 640)], edited)
        node.last_rx -= 2
        node.update_windows()
        before = editor.points.copy()
        editor.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
        editor.mouse(cv2.EVENT_LBUTTONUP, x+35, y+20, 0)
        assert np.allclose(editor.points, before)
        assert node.count_publishers('/vehicle/control_cmd') == 0
    finally:
        node.destroy_node()
        rclpy.shutdown()
