"""Regression coverage for multiple independent calibration targets in one image."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from main import (
    CalibrationInput, CalibrationPattern, MAX_TARGETS_PER_IMAGE, _apply_distortion, _apply_homography,
    _affine_from_params, calibrate_distortion_with_debug,
    detect_multiple_patterns_auto, detect_pattern_points_auto,
    generate_normalized_world_points, load_real_patterns_from_images,
)


class MultipleTargetsTest(unittest.TestCase):
    def test_nine_targets_in_one_image(self):
        image = np.full((540, 620, 3), 255, dtype=np.uint8)
        for board_row in range(3):
            for board_col in range(3):
                for row in range(4):
                    for col in range(5):
                        cv2.circle(image, (40 + board_col * 190 + col * 25,
                                           40 + board_row * 160 + row * 25), 5, (0, 0, 0), -1)
        cfg = {"min_area_ratio": 0.000001, "max_area_ratio": 0.01, "max_area_abs": 500}
        patterns, reason = detect_multiple_patterns_auto(
            image, "circles", (4, 5), enable_fallback=False, blob_cfg=cfg,
        )
        self.assertEqual(MAX_TARGETS_PER_IMAGE, 9)
        self.assertEqual(reason, "")
        self.assertEqual(len(patterns), 9)
        self.assertTrue(all(p.pixel_points.shape == (20, 2) for p in patterns))
        centres = {tuple(np.round(p.pixel_points.mean(axis=0)).astype(int)) for p in patterns}
        self.assertEqual(centres, {(90 + x * 190, 78 + y * 160)
                                   for y in range(3) for x in range(3)})

    def test_four_circle_grids_and_single_mode(self):
        image = np.full((600, 1000, 3), 255, dtype=np.uint8)
        for left, top in ((65, 70), (570, 75), (65, 355), (570, 355)):
            for row in range(4):
                for col in range(5):
                    cv2.circle(image, (left + col * 55, top + row * 55), 10, (0, 0, 0), -1)
        cfg = {"min_area_ratio": 0.000001, "max_area_ratio": 0.01, "max_area_abs": 500}
        patterns, reason = detect_multiple_patterns_auto(
            image, "circles", (4, 5), max_targets=5, enable_fallback=False, blob_cfg=cfg,
        )
        self.assertEqual(reason, "")
        self.assertEqual(len(patterns), 4)
        self.assertTrue(all(p.pixel_points.shape == (20, 2) for p in patterns))
        centres = sorted(tuple(np.round(p.pixel_points.mean(axis=0)).astype(int)) for p in patterns)
        self.assertEqual(centres, [(175, 152), (175, 438), (680, 158), (680, 438)])
        single, shape, _, _ = detect_pattern_points_auto(
            image, "circles", (4, 5), enable_fallback=False, blob_cfg=cfg,
        )
        self.assertEqual(shape, (4, 5))
        self.assertEqual(single.shape, (20, 2))
        limited, _ = detect_multiple_patterns_auto(
            image, "circles", (4, 5), max_targets=2, enable_fallback=False, blob_cfg=cfg,
        )
        self.assertEqual(len(limited), 2)

    def test_four_chessboards_reject_cross_board_grid(self):
        image = np.full((650, 1000, 3), 235, dtype=np.uint8)
        for left, top in ((40, 35), (550, 35), (40, 340), (550, 340)):
            for row in range(5):
                for col in range(6):
                    if (row + col) % 2:
                        cv2.rectangle(image, (left + col * 42, top + row * 42),
                                      (left + (col + 1) * 42 - 1, top + (row + 1) * 42 - 1),
                                      (10, 10, 10), -1)
        patterns, _ = detect_multiple_patterns_auto(image, "chessboard", (4, 5), max_targets=5, enable_fallback=False)
        self.assertEqual(len(patterns), 4)
        centres = sorted(tuple(np.round(p.pixel_points.mean(axis=0)).astype(int)) for p in patterns)
        self.assertEqual(centres, [(166, 140), (166, 445), (676, 140), (676, 445)])

    def test_calibration_with_four_targets_from_one_frame(self):
        grid = (4, 5)
        world = generate_normalized_world_points(grid)
        h = np.array([[34., 0., 480.], [0., 34., 300.], [0., 0., 1.]])
        coeffs = np.array([-1.e-8, 1.e-15, 1.e-7, -2.e-7])
        positions = ((-9., -6., -0.12, 0.95), (5., -6., 0.10, 1.08),
                     (-9., 4., 0.06, 1.02), (5., 4., -0.08, 1.12))
        patterns = []
        for s, t, angle, scale in positions:
            undistorted = _apply_homography(h, _affine_from_params(world, s, t, angle, scale))
            observed = _apply_distortion(undistorted, coeffs, 500., 350., "radial+tangential")
            patterns.append(CalibrationPattern(observed.astype(np.float32), grid))
        result, debug = calibrate_distortion_with_debug(
            CalibrationInput(patterns, 1000, 700, distortion_mode="radial+tangential")
        )
        self.assertTrue(np.isfinite(result.distortion_coefficients).all())
        self.assertLess(result.avg_reprojection_error_px, 0.2)
        self.assertEqual(len(debug.valid_pattern_indices), 4)

    def test_invalid_inputs(self):
        image = np.full((80, 80, 3), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            detect_multiple_patterns_auto(image, "circles", (4, 5), max_targets=0)
        with self.assertRaisesRegex(ValueError, "between 1 and 9"):
            detect_multiple_patterns_auto(image, "circles", (4, 5), max_targets=10)
        with self.assertRaises(ValueError):
            detect_multiple_patterns_auto(np.empty((0, 0, 3), dtype=np.uint8), "circles", (4, 5))

    def test_loader_one_image_multiple_targets(self):
        image = np.full((500, 900, 3), 255, dtype=np.uint8)
        for left, top in ((40, 40), (470, 40), (40, 300), (470, 300)):
            for row in range(4):
                for col in range(5):
                    cv2.circle(image, (left + 46 * col, top + 46 * row), 9, (0, 0, 0), -1)
        with patch("main.cv2.imread", return_value=image):
            path = "four.png"
            calib, loaded, paths, skipped = load_real_patterns_from_images(
                [path], (4, 5), "circles", "radial", max_images=1,
                multiple_targets=True,
                blob_cfg={"min_area_ratio": 0.000001, "max_area_ratio": 0.01, "max_area_abs": 500},
            )
            self.assertEqual(len(calib.patterns), 4)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(paths, [path])
            self.assertFalse(skipped)
            with self.assertRaisesRegex(ValueError, "fewer than 3"):
                load_real_patterns_from_images([path], (4, 5), "circles", "radial", max_images=1)


if __name__ == "__main__":
    unittest.main()



