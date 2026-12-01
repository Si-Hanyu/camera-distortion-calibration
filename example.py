"""Deterministic calibration example with independently generated geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration_io import export_calibration, export_png
from main import CalibrationInput, CalibrationPattern, calibrate_distortion_with_debug


def synthetic_observations():
    rows, cols = 5, 7
    yy, xx = np.mgrid[:rows, :cols]
    grid = np.column_stack((xx.ravel(), yy.ravel())).astype(float)
    centre = np.array([320.0, 240.0])
    patterns, ideal_points = [], []
    for left, top, angle in ((55, 55, 0), (330, 55, .08), (65, 285, -.08),
                             (345, 280, .04), (210, 170, -.15)):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        ideal = 27.0 * grid @ rotation.T + [left, top]
        delta = ideal - centre
        radius2 = np.sum(delta ** 2, axis=1, keepdims=True)
        observed = centre + delta * (1.0 - 1.e-7 * radius2 + 1.e-13 * radius2 ** 2)
        patterns.append(CalibrationPattern(observed, (rows, cols)))
        ideal_points.append(ideal)
    return CalibrationInput(patterns, 640, 480, 3.0, "radial"), ideal_points


def run_example(output_dir: Path) -> dict:
    input_data, ideal_points = synthetic_observations()
    result, debug = calibrate_distortion_with_debug(input_data)
    centre = np.asarray(result.principal_point)
    k1, k2 = result.distortion_coefficients
    geometry_errors, spacing_errors = [], []
    for pattern, ideal in zip(input_data.patterns, ideal_points):
        observed_delta = pattern.pixel_points - centre
        corrected_delta = observed_delta.copy()
        for _ in range(20):
            radius2 = np.sum(corrected_delta ** 2, axis=1, keepdims=True)
            corrected_delta = observed_delta / (1.0 + k1 * radius2 + k2 * radius2 ** 2)
        corrected = centre + corrected_delta
        geometry_errors.extend(np.linalg.norm(corrected - ideal, axis=1))
        grid = corrected.reshape(5, 7, 2)
        for axis in (0, 1):
            spacing_errors.extend(np.abs(np.linalg.norm(np.diff(grid, axis=axis), axis=2) - 27.0).ravel())
    verification = {
        "known_grid_spacing_px": 27.0,
        "max_geometry_error_px": float(max(geometry_errors)),
        "max_spacing_error_px": float(max(spacing_errors)),
        "avg_reprojection_error_px": result.avg_reprojection_error_px,
    }
    if (result.status != "Success" or verification["max_geometry_error_px"] >= 0.15
            or verification["max_spacing_error_px"] >= 0.05):
        raise RuntimeError(f"Synthetic geometry verification failed: {verification}")
    output_dir = Path(output_dir)
    export_calibration(output_dir / "calibration.json", input_data, result, debug)
    export_png(output_dir / "undistorted_preview.png", result.undistorted_image)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate observations, calibrate and verify known geometry.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for JSON and PNG exports.")
    args = parser.parse_args()
    print(json.dumps(run_example(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
