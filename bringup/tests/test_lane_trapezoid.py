"""An input ROI must gate detection without becoming the BEV calibration."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from morai_camera.lane_core import LaneDetector
from morai_camera.lane_projection import LaneProjection


SENSOR = Path(__file__).resolve().parents[1] / 'src/morai_camera/config/camera1_sensor.json'
TRAPEZOID = (.56, .87, .60, .98)


@pytest.mark.parametrize('ratios', [(-.1, .8, .6, .98), (.8, .5, .6, .98),
    (.5, 1.1, .6, .98), (.5, .8, 0, .98), (.5, .8, .6, 1.1), (np.nan, .8, .6, .98)])
def test_invalid_roi_is_rejected(ratios):
    with pytest.raises(ValueError, match='ROI trapezoid'):
        LaneDetector(roi_trapezoid=ratios)


def test_trapezoid_mask_gates_search_without_changing_ground_homography():
    projection = LaneProjection(SENSOR, .8, 5., 5.6)
    projection.prepare(480, 640)
    matrix = projection.matrix.copy()
    # One apparent pair entirely outside a deliberately narrow input ROI.
    frame = np.full((480, 640, 3), 40, np.uint8)
    for lateral in (1., -1.):
        ground = np.array([[projection.camera.position[0] + d,
                            projection.camera.position[1] + lateral]
                           for d in np.linspace(.8, 5., 400)])
        pixels, _ = projection.camera.project(ground)
        cv2.polylines(frame, [np.rint(pixels).astype(np.int32)], False, (220, 220, 220), 3)
    baseline = LaneDetector(projection=projection)
    masked = LaneDetector(projection=projection, roi_trapezoid=(.56, .87, .08, .08))
    for _ in range(3):
        baseline.process(frame)
        masked.process(frame)
    assert baseline.last_center_status == 'detected'
    assert masked.last_center_status == 'not found'
    assert all(fit is None for fit in masked.last_fits)
    assert np.array_equal(projection.matrix, matrix)


def test_requested_trapezoid_keeps_dark_lane_pair_and_scales_with_image():
    projection = LaneProjection(SENSOR, .8, 5., 5.6)
    for h, w in ((480, 640), (960, 1280)):
        projection.prepare(h, w)
        frame = np.full((h, w, 3), (35, 22, 18), np.uint8)
        for lateral, color in zip((1., -1.), ((8, 55, 65), (78, 64, 60))):
            ground = np.array([[projection.camera.position[0] + d,
                                projection.camera.position[1] + lateral]
                               for d in np.linspace(.8, 5., 400)])
            pixels, _ = projection.camera.project(ground)
            pixels *= [w / 640, h / 480]
            cv2.polylines(frame, [np.rint(pixels).astype(np.int32)], False, color, 3 * (w // 640))
        detector = LaneDetector(projection=projection, roi_trapezoid=TRAPEZOID)
        for _ in range(3):
            detector.process(frame)
        assert detector.last_center_status == 'detected'
        expected = np.float32([[.2, .56], [.8, .56], [.99, .87], [.01, .87]])
        assert np.allclose(detector.last_roi_polygon / [w-1, h-1], expected, atol=1e-6)
