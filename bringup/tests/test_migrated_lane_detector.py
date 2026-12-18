"""Regression checks for bright asphalt and bonnet mistaken for lane paint."""
import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np


from morai_camera import lane_core as camera


class ColorMaskTests(unittest.TestCase):
    def test_daylight_asphalt_and_bonnet_are_not_lane_paint(self):
        frame = np.full((192, 640, 3), 150, np.uint8)
        frame[:140, 200:210] = 230
        frame[150:] = 240
        white, _ = camera.LaneDetector.color_masks(frame)
        self.assertGreater(np.count_nonzero(white[:130, 200:210]), 1000)
        self.assertEqual(np.count_nonzero(white[:, :150]), 0)
        self.assertEqual(np.count_nonzero(white[160:]), 0)

    def test_dim_white_and_yellow_paint_remain_detectable(self):
        frame = np.full((192, 640, 3), 40, np.uint8)
        frame[:, 200:210] = 110
        frame[:, 420:430] = (0, 200, 200)
        white, yellow = camera.LaneDetector.color_masks(frame)
        self.assertGreater(np.count_nonzero(white[:, 200:210]), 1500)
        self.assertGreater(np.count_nonzero(yellow[:, 420:430]), 1500)

    def test_blank_bright_road_does_not_produce_lane_fits(self):
        detector = camera.LaneDetector()
        detector.process(np.full((480, 640, 3), 150, np.uint8))
        self.assertEqual(detector.previous, [None, None])


class LaneShapeTests(unittest.TestCase):
    def test_arrow_head_and_shaft_are_both_removed(self):
        binary = np.zeros((480, 640), np.uint8)
        cv2.rectangle(binary, (310, 160), (322, 400), 255, -1)
        cv2.fillPoly(binary, [np.array([(316, 60), (266, 175), (366, 175)])], 255)
        filtered = camera.LaneDetector.filter_lane_components(binary)
        self.assertEqual(np.count_nonzero(filtered), 0)

    def test_turn_arrow_is_removed_before_sliding_windows(self):
        binary = np.zeros((480, 640), np.uint8)
        cv2.rectangle(binary, (200, 180), (214, 400), 255, -1)
        cv2.rectangle(binary, (200, 180), (270, 195), 255, -1)
        cv2.fillPoly(binary, [np.array([(300, 188), (260, 150), (260, 225)])], 255)
        filtered = camera.LaneDetector.filter_lane_components(binary)
        fits, _ = camera.LaneDetector().search(filtered)
        self.assertEqual(fits, [None, None])

    def test_curved_and_dashed_lanes_survive_arrow_filter(self):
        binary = np.zeros((480, 640), np.uint8)
        yy = np.arange(480)
        pts = np.column_stack((120 + (yy / 480) ** 2 * 160, yy)).astype(np.int32)
        cv2.polylines(binary, [pts], False, 255, 10)
        for y in range(20, 480, 100):
            cv2.rectangle(binary, (480, y), (492, y + 60), 255, -1)
        filtered = camera.LaneDetector.filter_lane_components(binary)
        self.assertTrue(np.array_equal(filtered, binary))


class LaneTrackingTests(unittest.TestCase):
    @staticmethod
    def pair(left=130, right=510):
        return [(np.array([0., 0., float(left)]), 0, 479),
                (np.array([0., 0., float(right)]), 0, 479)]

    def acquire(self, detector):
        for _ in range(3):
            fits = detector.validate_fits(self.pair(), 480, 640)
        self.assertTrue(all(f is not None for f in fits))

    def test_initial_pair_needs_three_consistent_frames(self):
        detector = camera.LaneDetector()
        for _ in range(2):
            self.assertEqual(detector.validate_fits(self.pair(), 480, 640), [None, None])
        self.assertTrue(all(f is not None for f in detector.validate_fits(self.pair(), 480, 640)))

    def test_clipped_arrow_cannot_bootstrap_as_single_lane(self):
        detector = camera.LaneDetector()
        for _ in range(6):
            self.assertEqual(detector.validate_fits([self.pair()[0], None], 480, 640), [None, None])

    def test_jump_is_rejected_without_drawing_stale_lane(self):
        detector = camera.LaneDetector()
        self.acquire(detector)
        fits = detector.validate_fits(self.pair(left=230), 480, 640)
        self.assertIsNone(fits[0])
        self.assertIsNotNone(fits[1])
        fits = detector.validate_fits(self.pair(left=140), 480, 640)
        self.assertIsNotNone(fits[0])

    def test_narrow_or_diverging_pairs_are_not_confirmed(self):
        for pair in [self.pair(right=300),
                     [self.pair()[0], (np.array([0., 190., 400.]), 0, 479)]]:
            detector = camera.LaneDetector()
            for _ in range(4):
                self.assertEqual(detector.validate_fits(pair, 480, 640), [None, None])

    def test_reference_expires_after_missing_frames(self):
        detector = camera.LaneDetector()
        self.acquire(detector)
        for _ in range(5):
            self.assertEqual(detector.validate_fits([None, None], 480, 640), [None, None])
        self.assertEqual(detector.previous, [None, None])
        self.assertIsNone(detector.lane_width)

    def test_tracking_prefers_lane_over_stronger_arrow_shaft(self):
        detector = camera.LaneDetector()
        binary = np.zeros((480, 640), np.uint8)
        cv2.line(binary, (130, 0), (130, 479), 255, 8)
        cv2.line(binary, (510, 0), (510, 479), 255, 8)
        for _ in range(3):
            fits, _ = detector.search(binary)
        self.assertTrue(all(f is not None for f in fits))
        cv2.rectangle(binary, (250, 0), (275, 479), 255, -1)
        fits, _ = detector.search(binary)
        self.assertTrue(all(f is not None for f in fits))
        self.assertAlmostEqual(fits[0][0][2], 130, delta=2)


class CornerWindowTests(unittest.TestCase):
    def test_close_curves_have_narrower_nonoverlapping_windows(self):
        centers = np.array([[100., 120., 150.], [180., 170., 170.]])
        lower, upper = camera.LaneDetector.window_bounds(centers, [True, True], 640, 48)
        self.assertTrue(np.all(upper[0] < lower[1]))
        self.assertTrue(np.all(lower <= upper))
        self.assertLess(upper[0, -1] - lower[0, -1], upper[0, 0] - lower[0, 0])

    def test_crossed_or_coincident_centers_are_not_searched(self):
        centers = np.array([[100., 200., 250.], [200., 200., 240.]])
        lower, upper = camera.LaneDetector.window_bounds(centers, [True, True], 640, 48)
        self.assertTrue(np.all(lower[:, 1:] > upper[:, 1:]))
        self.assertTrue(np.all(lower[:, 0] <= upper[:, 0]))

    def test_single_lane_and_offscreen_curve_do_not_wrap(self):
        lower, upper = camera.LaneDetector.window_bounds(
            np.array([[-80., 10., 630., 720.], [300., 300., 300., 300.]]),
            [True, False], 640, 48)
        self.assertTrue(np.all(lower >= 0))
        self.assertTrue(np.all(upper <= 639))
        self.assertTrue(np.all(lower[1] > upper[1]))
        self.assertGreater(lower[0, 0], upper[0, 0])
        self.assertGreater(lower[0, 3], upper[0, 3])

    def test_tracking_follows_curved_lanes_instead_of_rectangles(self):
        detector = camera.LaneDetector()
        detector.previous = [np.array([150., -100., 130.]), np.array([150., -100., 510.])]
        detector.lane_width = 380.
        binary = np.zeros((480, 640), np.uint8)
        rows = np.arange(480)
        for coef in detector.previous:
            pts = np.column_stack((np.polyval(coef, rows / 479), rows)).astype(np.int32)
            cv2.polylines(binary, [pts], False, 255, 8)
        fits, _ = detector.search(binary)
        self.assertTrue(all(f is not None for f in fits))
        separation = np.polyval(fits[1][0] - fits[0][0], rows / 479)
        self.assertTrue(np.all(np.abs(separation - 380) < 2))


class NormalOffsetTests(unittest.TestCase):
    def test_slanted_lane_keeps_perpendicular_distance_on_both_sides(self):
        fit = (np.array([0., .5 * 479, 170.]), 0, 479)
        for distance in (-60., 60.):
            result = camera.LaneDetector.normal_offset(fit, distance, 480, 640)
            self.assertIsNotNone(result)
            coef, lo, hi = result
            yy = np.linspace(lo, hi, 30)
            xx = np.polyval(coef, yy / 479)
            measured_distance = (xx - .5 * yy - 170) / np.sqrt(1 + .5 ** 2)
            self.assertTrue(np.allclose(measured_distance, distance, atol=.1))

    def test_curved_lane_matches_normal_shift_samples(self):
        coef = np.array([100., -70., 240.])
        result = camera.LaneDetector.normal_offset((coef, 0, 479), 70., 480, 640)
        self.assertIsNotNone(result)
        yy = np.linspace(70, 400, 40)
        t = yy / 479
        slope = np.polyval(np.polyder(coef), t) / 479
        shifted_y = yy - 70 * slope / np.sqrt(1 + slope * slope)
        shifted_x = np.polyval(coef, t) + 70 / np.sqrt(1 + slope * slope)
        self.assertLess(np.max(np.abs(np.polyval(result[0], shifted_y / 479) - shifted_x)), 3)

    def test_offscreen_or_folded_offsets_are_not_drawn(self):
        self.assertIsNone(camera.LaneDetector.normal_offset(
            (np.array([0., 0., 600.]), 0, 479), 100., 480, 640))
        self.assertIsNone(camera.LaneDetector.normal_offset(
            (np.array([1000., -1000., 400.]), 0, 479), 300., 480, 640))

    def test_single_slanted_lane_reconstructs_recent_pair_center(self):
        pair = [(np.array([0., 150., 90.]), 0, 479),
                (np.array([0., 150., 470.]), 0, 479)]
        for side in (0, 1):
            detector = camera.LaneDetector()
            detector.update_center(pair, 480, 640, now=10.)
            fit = [None, None]
            fit[side] = pair[side]
            result, status = detector.update_center(fit, 480, 640, now=10.1)
            self.assertEqual(status, 'estimated')
            yy = np.linspace(result[1], result[2], 20)
            self.assertTrue(np.allclose(np.polyval(result[0], yy / 479), 280 + 150 * yy / 479, atol=.1))


class CenterContinuityTests(unittest.TestCase):
    def setUp(self):
        self.detector = camera.LaneDetector()
        self.pair = LaneTrackingTests.pair()

    def test_either_single_lane_can_recover_center_from_recent_width(self):
        for side in (0, 1):
            detector = camera.LaneDetector()
            detector.update_center(self.pair, 480, 640, now=10.)
            fits = [None, None]
            fits[side] = self.pair[side]
            center, status = detector.update_center(fits, 480, 640, now=10.1)
            self.assertEqual(status, 'estimated')
            self.assertAlmostEqual(center[0][2], 320.)

    def test_missing_pair_is_held_briefly_and_then_expires(self):
        self.detector.update_center(self.pair, 480, 640, now=10.)
        for now in (10.1, 10.2, 10.29):
            center, status = self.detector.update_center([None, None], 480, 640, now=now)
            self.assertIsNotNone(center)
            self.assertEqual(status, 'held')
        center, status = self.detector.update_center([None, None], 480, 640, now=10.31)
        self.assertIsNone(center)

    def test_single_lane_without_width_cannot_invent_center(self):
        center, _ = self.detector.update_center([self.pair[0], None], 480, 640, now=10.)
        self.assertIsNone(center)

    def test_width_expires_even_with_continuous_single_lane_observations(self):
        self.detector.update_center(self.pair, 480, 640, now=10.)
        for now in (10.2, 10.4, 10.6, 10.8):
            _, status = self.detector.update_center([self.pair[0], None], 480, 640, now=now)
            self.assertEqual(status, 'estimated')
        center, _ = self.detector.update_center([self.pair[0], None], 480, 640, now=11.2)
        self.assertIsNone(center)

    def test_reacquisition_moves_smoothly(self):
        self.detector.update_center(self.pair, 480, 640, now=10.)
        self.detector.update_center([None, None], 480, 640, now=10.1)
        center, status = self.detector.update_center(LaneTrackingTests.pair(140, 520), 480, 640, now=10.2)
        self.assertEqual(status, 'detected')
        self.assertGreater(center[0][2], 320)
        self.assertLess(center[0][2], 330)

    def test_invalid_geometry_and_large_jumps_clear_held_center(self):
        for pair in (LaneTrackingTests.pair(240, 620), LaneTrackingTests.pair(130, 250)):
            detector = camera.LaneDetector()
            detector.update_center(self.pair, 480, 640, now=10.)
            center, _ = detector.update_center(pair, 480, 640, now=10.1)
            self.assertIsNone(center)
            center, _ = detector.update_center([None, None], 480, 640, now=10.2)
            self.assertIsNone(center)

    def test_rejected_pair_does_not_use_hold_to_hide_inconsistency(self):
        self.detector.update_center(self.pair, 480, 640, now=10.)
        fits = self.detector.validate_fits(LaneTrackingTests.pair(130, 250), 480, 640)
        center, _ = self.detector.update_center(fits, 480, 640, now=10.1)
        self.assertIsNone(center)


if __name__ == '__main__':
    unittest.main()
