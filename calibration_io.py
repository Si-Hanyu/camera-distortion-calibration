"""Shared JSON and PNG exports for the GUI and command-line example."""

import json
from pathlib import Path
from typing import Sequence, Union

import cv2
import numpy as np

from main import (
    CalibrationDebugInfo, CalibrationInput, CalibrationResult,
    _normalize_distortion_mode,
)


def calibration_to_dict(
    input_data: CalibrationInput,
    result: CalibrationResult,
    debug: CalibrationDebugInfo,
    source_images: Sequence[str] = (),
) -> dict:
    mode = _normalize_distortion_mode(input_data.distortion_mode)
    names = (["k1", "k2"] if mode == "radial" else
             ["p1", "p2"] if mode == "tangential" else ["k1", "k2", "p1", "p2"])
    if len(result.distortion_coefficients) != len(names):
        raise ValueError("Coefficient count does not match distortion_mode.")
    return {
        "schema_version": 1,
        "software_version": Path(__file__).with_name("VERSION").read_text(encoding="utf-8").strip(),
        "model": "pixel-coordinate-polynomial",
        "distortion_mode": mode,
        "coordinate_system": {
            "origin": "top-left", "x": "right", "y": "down",
            "units": "pixel", "grid_spacing": 1.0,
            "coefficient_units": {"k1": "pixel^-2", "k2": "pixel^-4",
                                  "p1": "pixel^-1", "p2": "pixel^-1"},
        },
        "image_size": {"width": int(input_data.image_width), "height": int(input_data.image_height)},
        "physical_grid_size_mm": input_data.physical_grid_size_mm,
        "distortion_coefficient_names": names,
        "distortion_coefficients": list(result.distortion_coefficients),
        "principal_point": list(result.principal_point),
        "avg_reprojection_error_px": float(result.avg_reprojection_error_px),
        "max_reprojection_error_px": float(result.max_reprojection_error_px),
        "status": result.status,
        "pixel_per_mm": result.pixel_per_mm,
        "homography": np.asarray(debug.homography).tolist(),
        "homography_mapping": "normalized-grid-to-lens-undistorted-reference-image-pixels",
        "valid_pattern_indices": [int(index) for index in debug.valid_pattern_indices],
        "reference_pattern_index": int(debug.reference_pattern_index),
        "source_images": [str(path) for path in source_images],
        "patterns": [
            {"grid_shape": list(pattern.grid_shape),
             "point_count": len(pattern.pixel_points),
             "point_ids": (None if pattern.point_ids is None else
                           np.asarray(pattern.point_ids).tolist())}
            for pattern in input_data.patterns
        ],
    }


def export_calibration(
    path: Union[str, Path],
    input_data: CalibrationInput,
    result: CalibrationResult,
    debug: CalibrationDebugInfo,
    source_images: Sequence[str] = (),
) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        raise ValueError("Calibration output must use the .json extension.")
    text = json.dumps(calibration_to_dict(input_data, result, debug, source_images),
                      ensure_ascii=False, indent=2, allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text + "\n", encoding="utf-8")
    return destination


def export_png(path: Union[str, Path], image: np.ndarray) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".png":
        raise ValueError("Image output must use the .png extension.")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded.tobytes())
    return destination
