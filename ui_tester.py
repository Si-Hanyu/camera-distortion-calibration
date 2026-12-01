import os
import base64
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from calibration_io import export_calibration, export_png

from main import (
    CalibrationInput,
    CalibrationPattern,
    MAX_TARGETS_PER_IMAGE,
    calibrate_distortion_with_debug,
    detect_multiple_patterns_auto,
    detect_pattern_points_auto,
    estimate_detection_quality_badness,
    undistort_and_rectify_image_pixel_model,
    undistort_image_pixel_model,
)


@dataclass
class RealImageItem:
    name: str
    path: str
    selected: bool = False
    detected: bool = False
    patterns: Optional[List[CalibrationPattern]] = None
    reason: str = "not detected"
    quality_badness: float = 0.0
    detect_note: str = ""


class CalibrationTesterUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("2D Distortion Calibration Tester")
        self.root.geometry("980x760")

        self._preview_photo = None
        self._last_undistorted = None
        self._last_preview_bgr = None
        self._last_compare_bgr = None
        self._last_calibration = None
        self._selected_folder = ""
        self._items: List[RealImageItem] = []
        self._is_loading = False
        self._is_detecting = False
        self._failed_indices: List[int] = []

        self._build_layout()
        self.root.bind("<Configure>", self._on_window_resize)

    def _build_layout(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)

        ttk.Button(top, text="Select Real Image Folder", command=self._select_real_folder).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Detect Selected", command=self._detect_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Calibrate Selected", command=self._run_real_calibration).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save Undistorted PNG", command=self._save_undistorted).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save Compare PNG", command=self._save_comparison).pack(side=tk.LEFT, padx=4)

        ttk.Button(top, text="Save JSON", command=self._save_calibration).pack(side=tk.LEFT, padx=4)

        options = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        options.pack(fill=tk.X)

        self.mode_var = tk.StringVar(value="radial")
        ttk.Label(options, text="Mode:").pack(side=tk.LEFT, padx=(16, 4))
        mode_box = ttk.Combobox(
            options,
            textvariable=self.mode_var,
            values=["radial", "tangential", "radial + tangential", "radial + tangential + perspective"],
            width=32,
            state="readonly",
        )
        mode_box.pack(side=tk.LEFT)

        real_cfg = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        real_cfg.pack(fill=tk.X)

        self.pattern_type_var = tk.StringVar(value="chessboard")
        ttk.Label(real_cfg, text="Real pattern:").pack(side=tk.LEFT)
        pattern_box = ttk.Combobox(
            real_cfg,
            textvariable=self.pattern_type_var,
            values=["chessboard", "circles"],
            width=12,
            state="readonly",
        )
        pattern_box.pack(side=tk.LEFT, padx=(4, 10))
        pattern_box.bind("<<ComboboxSelected>>", lambda _e: self._show_current_item_preview())

        self.multiple_targets_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(real_cfg, text="Multiple targets / image (max 9)", variable=self.multiple_targets_var,
                        command=self._invalidate_detections).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(real_cfg, text="Grid:").pack(side=tk.LEFT)
        ttk.Label(real_cfg, text="Auto").pack(side=tk.LEFT, padx=(4, 10))

        self.real_limit_var = tk.IntVar(value=16)
        ttk.Label(real_cfg, text="Max used:").pack(side=tk.LEFT)
        ttk.Spinbox(real_cfg, from_=1, to=16, width=4, textvariable=self.real_limit_var).pack(side=tk.LEFT, padx=(4, 8))

        self.real_size_mm_var = tk.StringVar(value="")
        ttk.Label(real_cfg, text="Grid mm(optional):").pack(side=tk.LEFT)
        ttk.Entry(real_cfg, width=8, textvariable=self.real_size_mm_var).pack(side=tk.LEFT, padx=(4, 0))

        self.expected_points_var = tk.StringVar(value="")
        ttk.Label(real_cfg, text="Expected points(optional):").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(real_cfg, width=8, textvariable=self.expected_points_var).pack(side=tk.LEFT, padx=(4, 0))

        self.blob_min_area_abs_var = tk.StringVar(value="24")
        self.blob_min_area_ratio_var = tk.StringVar(value="0.00003")
        self.blob_max_area_abs_var = tk.StringVar(value="200")
        self.blob_max_area_ratio_var = tk.StringVar(value="0.02")
        self.blob_min_circularity_var = tk.StringVar(value="0.70")

        blob_cfg = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        blob_cfg.pack(fill=tk.X)
        ttk.Label(blob_cfg, text="Blob(minA,minAR,maxA,maxAR,circ):").pack(side=tk.LEFT)
        ttk.Entry(blob_cfg, width=6, textvariable=self.blob_min_area_abs_var).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Entry(blob_cfg, width=8, textvariable=self.blob_min_area_ratio_var).pack(side=tk.LEFT, padx=4)
        ttk.Entry(blob_cfg, width=6, textvariable=self.blob_max_area_abs_var).pack(side=tk.LEFT, padx=4)
        ttk.Entry(blob_cfg, width=8, textvariable=self.blob_max_area_ratio_var).pack(side=tk.LEFT, padx=4)
        ttk.Entry(blob_cfg, width=6, textvariable=self.blob_min_circularity_var).pack(side=tk.LEFT, padx=4)

        list_wrap = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        list_wrap.pack(fill=tk.BOTH, expand=False)
        ttk.Label(list_wrap, text="Images (select rows, then toggle with buttons):").pack(anchor="w")

        list_body = ttk.Frame(list_wrap)
        list_body.pack(fill=tk.BOTH, expand=False)

        self.tree = ttk.Treeview(list_body, columns=("sel", "det", "name"), show="headings", height=8, selectmode="extended")
        self.tree.heading("sel", text="Selected")
        self.tree.heading("det", text="Detected")
        self.tree.heading("name", text="File")
        self.tree.column("sel", width=70, anchor="center", stretch=False)
        self.tree.column("det", width=70, anchor="center", stretch=False)
        self.tree.column("name", width=650, anchor="w", stretch=True)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        sb = ttk.Scrollbar(list_body, orient=tk.VERTICAL, command=self.tree.yview)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        self.tree.configure(yscrollcommand=sb.set)

        list_btns = ttk.Frame(list_wrap)
        list_btns.pack(anchor="w", pady=(4, 0))
        ttk.Button(list_btns, text="Mark Selected √", command=self._mark_selected_rows).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(list_btns, text="Unmark Selected □", command=self._unmark_selected_rows).pack(side=tk.LEFT, padx=4)
        ttk.Button(list_btns, text="Mark First N", command=self._mark_first_n).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(options, textvariable=self.status_var).pack(side=tk.RIGHT)

        body = ttk.Frame(self.root, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(body, text="Calibration Result", padding=8)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)

        self.result_text = tk.Text(left, width=50, height=16, wrap=tk.WORD)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        failed_frame = ttk.LabelFrame(left, text="Failure Diagnosis", padding=6)
        failed_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        failed_body = ttk.Frame(failed_frame)
        failed_body.pack(fill=tk.BOTH, expand=True)

        self.failed_listbox = tk.Listbox(failed_body, height=7, exportselection=False)
        self.failed_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.failed_listbox.bind("<<ListboxSelect>>", self._on_failed_select)

        failed_sb = ttk.Scrollbar(failed_body, orient=tk.VERTICAL, command=self.failed_listbox.yview)
        failed_sb.pack(side=tk.LEFT, fill=tk.Y)
        self.failed_listbox.configure(yscrollcommand=failed_sb.set)

        self.failed_detail_text = tk.Text(failed_frame, width=48, height=6, wrap=tk.WORD)
        self.failed_detail_text.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.failed_detail_text.insert(tk.END, "No failed images in current detection run.")

        right = ttk.LabelFrame(body, text="Undistorted Preview", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.image_label = ttk.Label(right, text="No preview yet")
        self.image_label.pack(fill=tk.BOTH, expand=True)

    def _set_result_text(self, result) -> None:
        self.result_text.delete("1.0", tk.END)
        if len(result.distortion_coefficients) == 2:
            coeff_hint = "(k1,k2) or (p1,p2)"
        else:
            coeff_hint = "(k1,k2,p1,p2)"
        lines = [
            f"status: {result.status}",
            f"distortion_coefficients{coeff_hint}: {result.distortion_coefficients}",
            f"principal_point(cx,cy): {result.principal_point}",
            f"avg_reprojection_error_px: {result.avg_reprojection_error_px:.6f}",
            f"max_reprojection_error_px: {result.max_reprojection_error_px:.6f}",
            f"pixel_per_mm: {result.pixel_per_mm}",
        ]
        self.result_text.insert(tk.END, "\n".join(lines))

    def _show_result_with_custom_preview(self, result, preview: np.ndarray) -> None:
        self._set_result_text(result)
        self._last_compare_bgr = preview.copy()
        self._last_preview_bgr = preview
        self._render_preview_to_label()

    def _on_window_resize(self, _event) -> None:
        if self._last_preview_bgr is not None:
            self._render_preview_to_label()

    def _render_preview_to_label(self) -> None:
        if self._last_preview_bgr is None:
            return

        preview = self._fit_image_to_label(self._last_preview_bgr, self.image_label)

        ok, encoded = cv2.imencode(".png", preview)
        if not ok:
            raise ValueError("Preview PNG encoding failed.")
        self._preview_photo = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()))
        self.image_label.configure(image=self._preview_photo, text="")

    @staticmethod
    def _fit_image_to_label(image: np.ndarray, label_widget: ttk.Label) -> np.ndarray:
        img_h, img_w = image.shape[:2]
        # Fallback size before the widget is laid out.
        max_w = max(640, int(label_widget.winfo_width()) - 8)
        max_h = max(360, int(label_widget.winfo_height()) - 8)

        scale = min(max_w / float(img_w), max_h / float(img_h), 1.0)
        if scale >= 1.0:
            return image

        new_w = max(1, int(round(img_w * scale)))
        new_h = max(1, int(round(img_h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _save_undistorted(self) -> None:
        if self._last_undistorted is None:
            messagebox.showinfo("Info", "No undistorted image yet. Run calibration first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Save undistorted image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
            initialfile="undistorted_preview.png",
        )
        if not save_path:
            return

        try:
            export_png(save_path, self._last_undistorted)
            self.status_var.set(f"Saved: {save_path}")
        except (OSError, ValueError, cv2.error) as exc:
            messagebox.showerror("Save Error", str(exc))

    def _save_comparison(self) -> None:
        if self._last_compare_bgr is None:
            messagebox.showinfo("Info", "No calibration comparison image yet. Run calibration first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Save before-after comparison image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
            initialfile="undistortion_comparison.png",
        )
        if not save_path:
            return

        try:
            export_png(save_path, self._last_compare_bgr)
            self.status_var.set(f"Saved: {save_path}")
        except (OSError, ValueError, cv2.error) as exc:
            messagebox.showerror("Save Error", str(exc))

    def _save_calibration(self) -> None:
        if self._last_calibration is None:
            messagebox.showinfo("Info", "Run calibration first.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Save calibration JSON", defaultextension=".json",
            filetypes=[("JSON files", "*.json")], initialfile="calibration.json",
        )
        if not save_path:
            return
        try:
            input_data, result, debug, paths = self._last_calibration
            export_calibration(save_path, input_data, result, debug, paths)
            self.status_var.set(f"Saved: {save_path}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Save Error", str(exc))

    def _select_real_folder(self) -> None:
        if self._is_loading:
            return
        folder = filedialog.askdirectory(title="Select folder with calibration images")
        if not folder:
            return
        self._is_loading = True
        self.status_var.set("Loading folder in background...")
        self._clear_items()
        self._selected_folder = folder

        def worker() -> None:
            ext_ok = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            names = sorted([n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in ext_ok])
            paths = [os.path.join(folder, n) for n in names]
            self.root.after(0, lambda: self._finish_folder_load(folder, names, paths))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_folder_load(self, folder: str, names: List[str], paths: List[str]) -> None:
        self._is_loading = False
        if not names:
            messagebox.showwarning("No Images", "No supported image files found in folder.")
            self.status_var.set("No images found")
            return

        self._items = [RealImageItem(name=name, path=path) for name, path in zip(names, paths)]
        self._reload_tree_in_chunks(0)
        self.status_var.set(f"Folder loaded: {folder} ({len(names)} images)")

    def _reload_tree_in_chunks(self, start: int) -> None:
        if start == 0:
            for iid in self.tree.get_children():
                self.tree.delete(iid)
        end = min(start + 250, len(self._items))
        for idx in range(start, end):
            item = self._items[idx]
            self.tree.insert("", tk.END, iid=str(idx), values=("□", "-", item.name))
        if end < len(self._items):
            self.root.after(1, lambda: self._reload_tree_in_chunks(end))

    def _clear_items(self) -> None:
        self._items = []
        self._failed_indices = []
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.failed_listbox.delete(0, tk.END)
        self.failed_detail_text.delete("1.0", tk.END)

    def _invalidate_detections(self) -> None:
        if self._is_detecting:
            self.multiple_targets_var.set(not self.multiple_targets_var.get())
            return
        for idx, item in enumerate(self._items):
            item.detected = False
            item.patterns = None
            item.reason = "not detected"
            self._update_tree_row(idx)
        self._refresh_failure_panel()
        self.status_var.set("Detection mode changed; please detect selected images again.")

    def _tree_selected_indices(self) -> List[int]:
        return [int(iid) for iid in self.tree.selection()]

    def _update_tree_row(self, idx: int) -> None:
        item = self._items[idx]
        sel_mark = "√" if item.selected else "□"
        det_mark = str(len(item.patterns)) if item.detected and item.patterns else "x"
        self.tree.item(str(idx), values=(sel_mark, det_mark, item.name))

    def _mark_selected_rows(self) -> None:
        for idx in self._tree_selected_indices():
            self._items[idx].selected = True
            self._update_tree_row(idx)

    def _unmark_selected_rows(self) -> None:
        for idx in self._tree_selected_indices():
            self._items[idx].selected = False
            self._update_tree_row(idx)

    def _mark_first_n(self) -> None:
        n = min(max(1 if self.multiple_targets_var.get() else 3, int(self.real_limit_var.get())), 16, len(self._items))
        for idx in range(len(self._items)):
            self._items[idx].selected = idx < n
            self._update_tree_row(idx)

    def _on_tree_select(self, _event) -> None:
        self._show_current_item_preview()

    def _show_current_item_preview(self) -> None:
        idxs = self._tree_selected_indices()
        if not idxs:
            return
        idx = idxs[0]
        item = self._items[idx]
        image = cv2.imread(item.path, cv2.IMREAD_COLOR)
        if image is None:
            self.status_var.set(f"Preview read failed: {item.name}")
            return
        preview = image.copy()
        if item.detected and item.patterns:
            for board_idx, pattern in enumerate(item.patterns, start=1):
                self._draw_detected_pattern(preview, pattern.pixel_points, pattern.grid_shape,
                                            (0, 255, 255), pattern.point_ids)
                centre = np.mean(pattern.pixel_points, axis=0)
                cv2.putText(preview, f"T{board_idx}", tuple(np.round(centre).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 80, 0), 2, cv2.LINE_AA)
            msg = f"Detected {len(item.patterns)} target(s) on {item.name}"
            color = (40, 220, 40)
        else:
            msg = f"Not detected yet: {item.name}"
            color = (40, 40, 230)
        cv2.putText(preview, msg, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        self._last_preview_bgr = preview
        self._render_preview_to_label()
        self.status_var.set(msg)

    def _refresh_failure_panel(self) -> None:
        self.failed_listbox.delete(0, tk.END)
        self._failed_indices = []
        for idx, item in enumerate(self._items):
            if item.detected:
                continue
            if item.reason in ("not detected", ""):
                continue
            self._failed_indices.append(idx)
            q = f"{item.quality_badness:.2f}"
            short_reason = item.reason if len(item.reason) <= 80 else (item.reason[:77] + "...")
            self.failed_listbox.insert(tk.END, f"{item.name} | q={q} | {short_reason}")

        self.failed_detail_text.delete("1.0", tk.END)
        if not self._failed_indices:
            self.failed_detail_text.insert(tk.END, "No failed images in current detection run.")

    def _on_failed_select(self, _event) -> None:
        sel = self.failed_listbox.curselection()
        if not sel:
            return
        rel_idx = int(sel[0])
        if rel_idx < 0 or rel_idx >= len(self._failed_indices):
            return
        idx = self._failed_indices[rel_idx]
        self._show_failed_item_diagnostic(idx)

    def _show_failed_item_diagnostic(self, idx: int) -> None:
        item = self._items[idx]
        image = cv2.imread(item.path, cv2.IMREAD_COLOR)
        if image is None:
            return
        pattern_type = self.pattern_type_var.get().strip().lower()
        if pattern_type == "circles":
            try:
                blob_cfg = self._build_blob_cfg()
            except ValueError:
                blob_cfg = None
            preview, kp_count = self._build_circle_blob_preview(image, blob_cfg)
        else:
            preview = image.copy()
            kp_count = -1

        note_lines = [
            f"file: {item.name}",
            f"reason: {item.reason}",
            f"quality_badness: {item.quality_badness:.3f}",
            f"note: {item.detect_note}",
        ]
        if kp_count >= 0:
            note_lines.append(f"circle blob keypoints: {kp_count}")

        cv2.putText(preview, "Failure Diagnostic", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2, cv2.LINE_AA)
        self._last_preview_bgr = preview
        self._render_preview_to_label()

        self.failed_detail_text.delete("1.0", tk.END)
        self.failed_detail_text.insert(tk.END, "\n".join(note_lines))

    def _detect_selected(self) -> None:
        if self._is_detecting:
            return
        # Prefer checkbox-marked items (√). If none, fall back to highlighted rows.
        idxs = [i for i, it in enumerate(self._items) if it.selected]
        if not idxs:
            idxs = self._tree_selected_indices()
        if not idxs:
            messagebox.showinfo("Select Images", "Please highlight rows or mark images with √, then click Detect Selected.")
            return

        pattern_type = self.pattern_type_var.get().strip().lower()
        multiple_targets = self.multiple_targets_var.get()
        try:
            expected_points = self._parse_optional_int(self.expected_points_var.get().strip())
            blob_cfg = self._build_blob_cfg()
        except ValueError as exc:
            messagebox.showerror("Input Error", str(exc))
            return
        self._is_detecting = True
        hint = ""
        if expected_points is not None:
            hint = f", expected={expected_points}"
        self.status_var.set(f"Detecting {len(idxs)} image(s)... (auto-grid{hint})")
        self.root.update_idletasks()

        def worker() -> None:
            ok_count = 0
            target_count = 0
            preferred_shape: Optional[Tuple[int, int]] = None
            vote_window = 5
            vote_shapes: List[Tuple[int, int]] = []
            voted_shape: Optional[Tuple[int, int]] = None
            badness_threshold_reject = 0.8

            def _vote_mode(shapes: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
                if not shapes:
                    return None
                counter: Dict[Tuple[int, int], int] = {}
                for s in shapes:
                    counter[s] = counter.get(s, 0) + 1
                return max(counter.items(), key=lambda kv: kv[1])[0]

            try:
                for pos, idx in enumerate(idxs, start=1):
                    item = self._items[idx]
                    image = cv2.imread(item.path, cv2.IMREAD_COLOR)
                    if image is None:
                        self.root.after(0, lambda i=idx: self._apply_detect_result(i, [], "image read failed", 1.0, "read"))
                        self.root.after(0, lambda p=pos, total=len(idxs): self.status_var.set(f"Detecting... {p}/{total}"))
                        continue

                    quality_badness = estimate_detection_quality_badness(image)

                    pts, detected_shape, point_ids, reason_a = detect_pattern_points_auto(
                        image,
                        pattern_type,
                        None,
                        preferred_shape=voted_shape if voted_shape is not None else preferred_shape,
                        expected_point_count=expected_points,
                        max_candidates=6 if expected_points is not None else 8,
                        enable_fallback=False,
                        blob_cfg=blob_cfg,
                    )

                    # Reject very low-quality images directly rather than heavy fallback.
                    reason = reason_a
                    note = "stageA"
                    if pts is None and quality_badness > badness_threshold_reject:
                        reason = f"low-quality image (badness={quality_badness:.2f}) - please re-capture"
                        note = f"stageA reject; {reason_a}"
                    elif pts is None:
                        # Stage-B fallback for non-rejected images only.
                        fallback_shape = voted_shape
                        if fallback_shape is None and preferred_shape is not None:
                            fallback_shape = preferred_shape
                        pts, detected_shape, point_ids, reason_b = detect_pattern_points_auto(
                            image,
                            pattern_type,
                            fallback_shape,
                            preferred_shape=voted_shape if voted_shape is not None else preferred_shape,
                            expected_point_count=expected_points,
                            max_candidates=10 if expected_points is not None else 12,
                            enable_fallback=True,
                            blob_cfg=blob_cfg,
                        )
                        reason = reason_b
                        note = f"stageA fail: {reason_a}; stageB {'ok' if pts is not None else 'fail'}"

                    if multiple_targets and detected_shape is not None:
                        detected_patterns, multi_reason = detect_multiple_patterns_auto(
                            image, pattern_type, detected_shape,
                            max_targets=MAX_TARGETS_PER_IMAGE, max_candidates=1, enable_fallback=True, blob_cfg=blob_cfg,
                        )
                        # Preserve the first successful single-target detection if a
                        # second pass through the full image does not reproduce it.
                        if not detected_patterns and pts is not None:
                            detected_patterns = [CalibrationPattern(pts, detected_shape, point_ids)]
                        reason = multi_reason if not detected_patterns else ""
                    elif multiple_targets and quality_badness <= badness_threshold_reject:
                        detected_patterns, reason = detect_multiple_patterns_auto(
                            image, pattern_type, expected_point_count=expected_points,
                            max_targets=MAX_TARGETS_PER_IMAGE, max_candidates=8, enable_fallback=True, blob_cfg=blob_cfg,
                        )
                    elif pts is not None and detected_shape is not None:
                        detected_patterns = [CalibrationPattern(pts, detected_shape, point_ids)]
                    else:
                        detected_patterns = []
                    if detected_patterns:
                        ok_count += 1
                        target_count += len(detected_patterns)
                        detected_grid_shape = detected_patterns[0].grid_shape
                        preferred_shape = detected_grid_shape
                        if len(vote_shapes) < vote_window:
                            vote_shapes.append(detected_grid_shape)
                            if len(vote_shapes) >= 3:
                                voted_shape = _vote_mode(vote_shapes)
                    self.root.after(
                        0,
                        lambda i=idx, pats=tuple(detected_patterns), r=reason, q=quality_badness, n=note:
                        self._apply_detect_result(i, list(pats), r, q, n),
                    )
                    self.root.after(
                        0,
                        lambda p=pos, total=len(idxs), vb=voted_shape: self.status_var.set(
                            f"Detecting... {p}/{total}" + (f" [vote={vb[0]}x{vb[1]}]" if vb is not None else "")
                        ),
                    )
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): messagebox.showerror("Detect Error", e))
            finally:
                self.root.after(0, lambda count=ok_count, total=len(idxs), targets=target_count:
                                self._finish_detect_selected(count, total, targets))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_detect_result(
        self,
        idx: int,
        patterns: List[CalibrationPattern],
        reason: str,
        quality_badness: float,
        note: str,
    ) -> None:
        item = self._items[idx]
        item.quality_badness = float(quality_badness)
        item.detect_note = note
        if not patterns:
            item.detected = False
            item.patterns = None
            item.reason = reason
        else:
            item.detected = True
            item.patterns = patterns
            item.reason = ""
        self._update_tree_row(idx)
        self._refresh_failure_panel()
        self._show_current_item_preview()

    def _finish_detect_selected(self, ok_count: int, total: int, target_count: int) -> None:
        self._is_detecting = False
        self._refresh_failure_panel()
        self.status_var.set(f"Detection complete: images={ok_count}/{total}, targets={target_count}")

    def _run_real_calibration(self) -> None:
        if not self._items:
            messagebox.showinfo("Select Folder", "Please select an image folder first.")
            return

        selected_items = [it for it in self._items if it.selected]
        if not selected_items:
            messagebox.showinfo("Select Images", "Please mark images with √ first.")
            return

        max_used = min(max(1 if self.multiple_targets_var.get() else 3, int(self.real_limit_var.get())), 16)
        selected_items = selected_items[:max_used]
        undetected = [it.name for it in selected_items if (not it.detected) or not it.patterns]
        if undetected:
            messagebox.showwarning("Detect First", "Please detect points first for all selected images:\n" + "\n".join(undetected[:12]))
            return

        mode = self.mode_var.get().strip().lower()

        self.status_var.set("Running real-image calibration...")
        self.root.update_idletasks()

        try:
            physical_size = self._parse_optional_float(self.real_size_mm_var.get().strip())
            patterns: List[CalibrationPattern] = []
            loaded_images: List[np.ndarray] = []
            used_paths: List[str] = []
            target_image_indices: List[int] = []
            wh_ref: Optional[Tuple[int, int]] = None

            for it in selected_items:
                image = cv2.imread(it.path, cv2.IMREAD_COLOR)
                if image is None:
                    continue
                h, w = image.shape[:2]
                if wh_ref is None:
                    wh_ref = (w, h)
                if wh_ref != (w, h):
                    continue
                if not it.patterns:
                    continue
                target_image_indices.extend([len(loaded_images)] * len(it.patterns))
                patterns.extend(it.patterns)
                loaded_images.append(image)
                used_paths.append(it.path)

            if len(patterns) < 3:
                raise ValueError("Usable target observations are fewer than 3 after consistency checks.")

            calib_input = CalibrationInput(
                patterns=patterns,
                image_width=wh_ref[0],
                image_height=wh_ref[1],
                physical_grid_size_mm=physical_size,
                distortion_mode=mode,
            )

            result, debug_info = calibrate_distortion_with_debug(calib_input)
            montage = self._build_real_before_after_montage(
                loaded_images,
                used_paths,
                result.distortion_coefficients,
                result.principal_point,
                mode,
                debug_info.homography,
            )
            reference = loaded_images[target_image_indices[debug_info.reference_pattern_index]]
            if mode.replace(" ", "") == "radial+tangential+perspective":
                self._last_undistorted = undistort_and_rectify_image_pixel_model(
                    reference, result.distortion_coefficients, result.principal_point,
                    debug_info.homography, mode,
                )
            else:
                self._last_undistorted = undistort_image_pixel_model(
                    reference, result.distortion_coefficients, result.principal_point, mode,
                )
            self._last_calibration = (calib_input, result, debug_info, used_paths)
            self._show_result_with_custom_preview(result, montage)
            self.status_var.set(f"Real calibration finished: images={len(used_paths)}, targets={len(patterns)}")
        except Exception as exc:
            self.status_var.set("Failed")
            messagebox.showerror("Real Calibration Error", str(exc))

    @staticmethod
    def _draw_detected_pattern(
        image: np.ndarray,
        pts_xy: np.ndarray,
        grid_shape: Tuple[int, int],
        color: Tuple[int, int, int],
        point_ids: Optional[np.ndarray],
    ) -> None:
        rows, cols = grid_shape
        n = rows * cols
        full = np.full((n, 2), np.nan, dtype=np.float64)
        if point_ids is None and pts_xy.shape[0] == n:
            ids = np.arange(n, dtype=np.int32)
        elif point_ids is not None:
            ids = point_ids.astype(np.int32)
        else:
            ids = np.arange(pts_xy.shape[0], dtype=np.int32)
        m = min(pts_xy.shape[0], ids.shape[0])
        full[ids[:m]] = pts_xy[:m]
        pts = full.reshape(rows, cols, 2)
        for r in range(rows):
            for c in range(cols - 1):
                if np.isfinite(pts[r, c]).all() and np.isfinite(pts[r, c + 1]).all():
                    p0 = tuple(np.round(pts[r, c]).astype(int))
                    p1 = tuple(np.round(pts[r, c + 1]).astype(int))
                    cv2.line(image, p0, p1, color, 2, cv2.LINE_AA)
        for c in range(cols):
            for r in range(rows - 1):
                if np.isfinite(pts[r, c]).all() and np.isfinite(pts[r + 1, c]).all():
                    p0 = tuple(np.round(pts[r, c]).astype(int))
                    p1 = tuple(np.round(pts[r + 1, c]).astype(int))
                    cv2.line(image, p0, p1, color, 2, cv2.LINE_AA)
        for pt in pts_xy:
            center = tuple(np.round(pt).astype(int))
            cv2.circle(image, center, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, center, 4, color, -1, cv2.LINE_AA)

        # Highlight index-0 point for order-consistency debugging.
        zero_idx = 0
        if point_ids is None:
            if pts_xy.shape[0] > 0:
                p0 = tuple(np.round(pts_xy[0]).astype(int))
                cv2.circle(image, p0, 10, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(image, p0, 3, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(image, "0", (p0[0] + 8, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            for i, gid in enumerate(point_ids.tolist()):
                if int(gid) == zero_idx:
                    p0 = tuple(np.round(pts_xy[i]).astype(int))
                    cv2.circle(image, p0, 10, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(image, p0, 3, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(image, "0", (p0[0] + 8, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                    break


    @staticmethod
    def _parse_optional_float(text: str) -> Optional[float]:
        if text == "":
            return None
        return float(text)

    @staticmethod
    def _parse_optional_int(text: str) -> Optional[int]:
        if text == "":
            return None
        value = int(text)
        if value <= 0:
            raise ValueError("Expected points must be a positive integer.")
        return value

    def _build_blob_cfg(self) -> dict:
        min_area_abs = float(self.blob_min_area_abs_var.get().strip())
        min_area_ratio = float(self.blob_min_area_ratio_var.get().strip())
        max_area_abs = float(self.blob_max_area_abs_var.get().strip())
        max_area_ratio = float(self.blob_max_area_ratio_var.get().strip())
        min_circularity = float(self.blob_min_circularity_var.get().strip())
        if min_area_abs <= 0 or min_area_ratio <= 0 or max_area_abs <= 0 or max_area_ratio <= 0:
            raise ValueError("Blob area parameters must be positive numbers.")
        if min_circularity < 0.0 or min_circularity > 1.0:
            raise ValueError("Blob min circularity must be in [0, 1].")
        return {
            "min_area_abs": min_area_abs,
            "min_area_ratio": min_area_ratio,
            "max_area_abs": max_area_abs,
            "max_area_ratio": max_area_ratio,
            "min_circularity": min_circularity,
        }

    @staticmethod
    def _build_real_before_after_montage(
        images_bgr,
        used_paths,
        distortion_coefficients: Tuple[float, ...],
        principal_point: Tuple[float, float],
        distortion_mode: str,
        homography: np.ndarray,
    ) -> np.ndarray:
        def pad_to_size(image: np.ndarray, height: int, width: int) -> np.ndarray:
            image_height, image_width = image.shape[:2]
            if image_height == height and image_width == width:
                return image
            padded_shape = (height, width) + image.shape[2:]
            padded = np.zeros(padded_shape, dtype=image.dtype)
            padded[:image_height, :image_width] = image
            return padded

        rows = []
        for idx, image in enumerate(images_bgr):
            if distortion_mode.lower().strip().replace(" ", "") == "radial+tangential+perspective":
                undistorted = undistort_and_rectify_image_pixel_model(
                    image,
                    distortion_coefficients,
                    principal_point,
                    homography,
                    distortion_mode,
                )
            else:
                undistorted = undistort_image_pixel_model(
                    image,
                    distortion_coefficients,
                    principal_point,
                    distortion_mode,
                )
            before = image.copy()
            after = undistorted.copy()

            name = os.path.basename(used_paths[idx])
            cv2.putText(before, f"Before [{idx}] {name}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(after, f"After [{idx}] {name}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
            row_height = max(before.shape[0], after.shape[0])
            rows.append(np.hstack([pad_to_size(before, row_height, before.shape[1]), pad_to_size(after, row_height, after.shape[1])]))

        if not rows:
            raise ValueError("Cannot build a comparison preview without images.")
        montage_width = max(row.shape[1] for row in rows)
        return np.vstack([pad_to_size(row, row.shape[0], montage_width) for row in rows])

    @staticmethod
    def _build_circle_blob_preview(image_bgr: np.ndarray, blob_cfg: Optional[dict]) -> Tuple[np.ndarray, int]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_med = cv2.medianBlur(gray, 5)
        h, w = gray_med.shape[:2]
        img_area = float(h * w)

        cfg = blob_cfg or {}
        min_area_abs = float(cfg.get("min_area_abs", 24.0))
        min_area_ratio = float(cfg.get("min_area_ratio", 0.00003))
        max_area_abs = float(cfg.get("max_area_abs", 200.0))
        max_area_ratio = float(cfg.get("max_area_ratio", 0.02))
        min_circularity = float(cfg.get("min_circularity", 0.70))
        min_area = max(min_area_abs, img_area * min_area_ratio)
        max_area = max(max_area_abs, img_area * max_area_ratio)
        if max_area < min_area:
            max_area = min_area

        all_kps = []
        preps = [gray_med, cv2.equalizeHist(gray_med), cv2.bitwise_not(gray_med)]
        for blob_color in (0, 255):
            p = cv2.SimpleBlobDetector_Params()
            p.filterByArea = True
            p.minArea = min_area
            p.maxArea = max_area
            p.filterByCircularity = True
            p.minCircularity = float(np.clip(min_circularity, 0.0, 1.0))
            p.filterByConvexity = False
            p.filterByInertia = False
            p.filterByColor = True
            p.blobColor = blob_color
            detector = cv2.SimpleBlobDetector_create(p)
            for prep in preps:
                all_kps.extend(detector.detect(prep))

        # Deduplicate nearby keypoints for readability.
        unique = []
        for kp in all_kps:
            x, y = kp.pt
            if any((x - u.pt[0]) ** 2 + (y - u.pt[1]) ** 2 < 25.0 for u in unique):
                continue
            unique.append(kp)

        vis = cv2.drawKeypoints(
            image_bgr,
            unique,
            None,
            color=(0, 180, 255),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        return vis, len(unique)

if __name__ == "__main__":
    app_root = tk.Tk()
    app = CalibrationTesterUI(app_root)
    app_root.mainloop()
