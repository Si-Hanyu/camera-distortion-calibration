"""Core, export, CLI and Tk startup regression tests."""

import json
from pathlib import Path
import subprocess
import sys
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from calibration_io import calibration_to_dict, export_calibration, export_png
from example import synthetic_observations
from main import (
    CalibrationInput, CalibrationPattern, calibrate_distortion_with_debug,
    generate_normalized_world_points, undistort_image_pixel_model,
)
from ui_tester import CalibrationTesterUI, RealImageItem


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "test_output"


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.input_data, cls.ideal = synthetic_observations()
        cls.result, cls.debug = calibrate_distortion_with_debug(cls.input_data)
        OUTPUT.mkdir(exist_ok=True)

    def test_world_grid_and_identity_remap(self):
        np.testing.assert_array_equal(generate_normalized_world_points((2, 3)),
                                      [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]])
        image = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        for mode, coefficients in (("radial", (0, 0)), ("tangential", (0, 0)),
                                    ("radial + tangential", (0, 0, 0, 0))):
            with self.subTest(mode=mode):
                np.testing.assert_array_equal(
                    undistort_image_pixel_model(image, coefficients, (40, 30), mode), image)

    def test_invalid_observations_and_mode(self):
        invalid = CalibrationPattern(np.full((35, 2), np.nan), (5, 7))
        with self.assertRaisesRegex(ValueError, "At least 3"):
            calibrate_distortion_with_debug(CalibrationInput([invalid] * 3, 640, 480))
        with self.assertRaisesRegex(ValueError, "distortion_mode"):
            calibrate_distortion_with_debug(CalibrationInput([], 640, 480, distortion_mode="other"))

    def test_partial_observations(self):
        ids = np.arange(34, dtype=np.int32)
        partial = [CalibrationPattern(p.pixel_points[ids], p.grid_shape, ids)
                   for p in self.input_data.patterns]
        result, debug = calibrate_distortion_with_debug(CalibrationInput(partial, 640, 480))
        self.assertEqual(len(debug.valid_pattern_indices), 5)
        self.assertLess(result.max_reprojection_error_px, 0.01)

    def test_json_round_trip_and_png(self):
        destination = OUTPUT / "calibration.json"
        export_calibration(destination, self.input_data, self.result, self.debug, ["sample.png"])
        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["software_version"], "1.0.0")
        self.assertEqual(payload["distortion_coefficient_names"], ["k1", "k2"])
        self.assertEqual(payload["coordinate_system"]["origin"], "top-left")
        self.assertEqual(payload["image_size"], {"width": 640, "height": 480})
        self.assertEqual(payload["source_images"], ["sample.png"])
        np.testing.assert_allclose(payload["homography"], self.debug.homography)
        exported = export_png(OUTPUT / "preview.png", self.result.undistorted_image)
        restored = cv2.imdecode(np.frombuffer(exported.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(restored, self.result.undistorted_image)

    def test_export_rejects_nonfinite_and_wrong_extension(self):
        with self.assertRaisesRegex(ValueError, ".json"):
            export_calibration(OUTPUT / "wrong.txt", self.input_data, self.result, self.debug)
        with self.assertRaisesRegex(ValueError, ".png"):
            export_png(OUTPUT / "wrong.jpg", self.result.undistorted_image)
        with patch.object(self.result, "avg_reprojection_error_px", float("nan")):
            with self.assertRaises(ValueError):
                export_calibration(OUTPUT / "invalid.json", self.input_data, self.result, self.debug)
        with patch.object(self.input_data, "distortion_mode", "tangential"):
            self.assertEqual(calibration_to_dict(self.input_data, self.result, self.debug)
                             ["distortion_coefficient_names"], ["p1", "p2"])

    def test_cli_known_geometry(self):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "example.py"), "--output-dir", str(OUTPUT / "example")],
            cwd=OUTPUT, capture_output=True, text=True, timeout=90, check=True,
        )
        verification = json.loads(completed.stdout)
        self.assertLess(verification["max_geometry_error_px"], 0.15)
        self.assertLess(verification["max_spacing_error_px"], 0.05)
        saved = json.loads((OUTPUT / "example" / "verification.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, verification)
        missing_arg = subprocess.run([sys.executable, str(ROOT / "example.py")],
                                     capture_output=True, text=True, timeout=10)
        self.assertEqual(missing_arg.returncode, 2)

    def test_gui_startup_preview_and_real_image_export(self):
        root = tk.Tk()
        root.withdraw()
        try:
            app = CalibrationTesterUI(root)
            app._last_preview_bgr = np.full((40, 60, 3), 127, np.uint8)
            app._render_preview_to_label()
            self.assertEqual(app._preview_photo.width(), 60)
            root.update_idletasks()
            app._items = [RealImageItem(str(i), str(i), selected=True, detected=True, patterns=[p])
                          for i, p in enumerate(self.input_data.patterns)]
            image = np.full((480, 640, 3), (10, 90, 160), np.uint8)
            with patch("ui_tester.cv2.imread", return_value=image), \
                    patch("ui_tester.calibrate_distortion_with_debug", return_value=(self.result, self.debug)), \
                    patch.object(app, "_build_real_before_after_montage", return_value=image), \
                    patch.object(app, "_show_result_with_custom_preview"), \
                    patch("ui_tester.messagebox.showerror") as error:
                app._run_real_calibration()
                error.assert_not_called()
            expected = undistort_image_pixel_model(image, self.result.distortion_coefficients,
                                                   self.result.principal_point, "radial")
            np.testing.assert_array_equal(app._last_undistorted, expected)
            self.assertIsNotNone(app._last_calibration)
            destination = OUTPUT / "gui_calibration.json"
            with patch("ui_tester.filedialog.asksaveasfilename", return_value=str(destination)):
                app._save_calibration()
            payload = json.loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(payload["source_images"], [str(i) for i in range(5)])
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
