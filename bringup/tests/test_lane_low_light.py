"""Dark, blue-lit road paint must survive without accepting unmarked road."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from morai_camera.lane_core import LaneDetector
from morai_camera.lane_projection import LaneProjection


SENSOR = Path(__file__).resolve().parents[1] / 'src/morai_camera/config/camera1_sensor.json'


def test_blue_lit_asphalt_does_not_bias_threshold_toward_paint():
    frame = np.full((192, 640, 3), (35, 22, 18), np.uint8)
    frame[:, 200:210] = (78, 64, 60)
    frame[:, 420:430] = (8, 55, 65)
    white, yellow = LaneDetector.color_masks(frame)
    assert np.count_nonzero(white[:, 200:210]) > 1500
    assert np.count_nonzero(yellow[:, 420:430]) > 1500
    assert not white[:, :150].any()
    assert not yellow[:, :150].any()


def test_bright_walls_outside_roi_do_not_set_dark_road_threshold():
    frame = np.full((192, 640, 3), 180, np.uint8)
    frame[:, 200:440] = (35, 22, 18)
    frame[:, 240:250] = (78, 64, 60)
    frame[:, 390:400] = (8, 55, 65)
    roi = np.zeros((192, 640), np.uint8)
    roi[:, 200:440] = 255
    white, yellow = LaneDetector.color_masks(frame, roi)
    assert np.count_nonzero(white[:, 240:250]) > 1500
    assert np.count_nonzero(yellow[:, 390:400]) > 1500
    assert not white[:, 280:350].any()


@pytest.mark.parametrize('color', [(0, 0, 0), (20, 20, 20), (35, 22, 18), (150, 150, 150)])
def test_unmarked_road_has_no_paint_in_bright_or_dark_scenes(color):
    frame = np.full((192, 640, 3), color, np.uint8)
    assert not any(mask.any() for mask in LaneDetector.color_masks(frame))


def test_empty_roi_cannot_contribute_paint():
    frame = np.full((192, 640, 3), 200, np.uint8)
    assert not any(mask.any() for mask in LaneDetector.color_masks(
        frame, np.zeros(frame.shape[:2], np.uint8)))


def test_day_to_tunnel_transition_keeps_projected_lane_pair():
    projection = LaneProjection(SENSOR, 2.5, 6.1, 4.8)
    projection.prepare(480, 640)
    detector = LaneDetector(projection=projection)
    for road, paints in [((150, 150, 150), [(0, 200, 200), (240, 240, 240)]),
                         ((35, 22, 18), [(8, 55, 65), (78, 64, 60)])]:
        frame = np.full((480, 640, 3), road, np.uint8)
        for lateral, paint in zip((1., -1.), paints):
            ground = np.array([[projection.camera.position[0] + d,
                                projection.camera.position[1] + lateral]
                               for d in np.linspace(2.5, 6.1, 400)])
            pixels, _ = projection.camera.project(ground)
            cv2.polylines(frame, [np.rint(pixels).astype(np.int32)], False, paint, 3)
        for _ in range(3):
            detector.process(frame)
        assert detector.last_center_status == 'detected'
        assert all(fit is not None for fit in detector.last_fits)
        rows = np.linspace(detector.center[1], detector.center[2], 20)
        assert np.max(np.abs(np.polyval(detector.center[0], rows / 479) - 319.5)) < 4
