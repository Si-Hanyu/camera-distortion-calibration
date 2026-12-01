# 畸变标定核心算法说明（`main.py`）

## 1. 职责与依赖

`main.py` 提供真实标定板的特征点检测、坏点过滤、多图全局 LM 标定，以及与标定模型严格一致的去畸变重映射。

依赖：`numpy`、`opencv-python-headless`、`scipy.optimize.least_squares`。

核心公开接口：

```python
generate_normalized_world_points(grid_shape)
detect_pattern_points(image_bgr, grid_shape, pattern_type, robust=True, blob_cfg=None)
detect_pattern_points_auto(image_bgr, pattern_type, grid_shape=None,
                           preferred_shape=None, expected_point_count=None,
                           max_candidates=12, enable_fallback=True, blob_cfg=None)
calibrate_distortion(input_data)
calibrate_distortion_with_debug(input_data)
undistort_image_pixel_model(image_bgr, distortion_coefficients,
                             principal_point, distortion_mode)
undistort_and_rectify_image_pixel_model(image_bgr, distortion_coefficients,
                                        principal_point, homography, distortion_mode)
```

## 2. 数据契约

```python
@dataclass
class CalibrationPattern:
    pixel_points: np.ndarray              # (N, 2) float32
    grid_shape: Tuple[int, int]           # (rows, cols)
    point_ids: Optional[np.ndarray] = None

@dataclass
class CalibrationInput:
    patterns: List[CalibrationPattern]
    image_width: int
    image_height: int
    physical_grid_size_mm: Optional[float] = None
    distortion_mode: str = "radial"       # radial / tangential / radial+tangential / radial+tangential+perspective

@dataclass
class CalibrationResult:
    distortion_coefficients: Tuple[float, ...]
    principal_point: Tuple[float, float]
    avg_reprojection_error_px: float
    max_reprojection_error_px: float
    status: str                            # Success / Failed
    undistorted_image: np.ndarray
    pixel_per_mm: Optional[float] = None
```

- `grid_shape` 始终是 `(rows, cols)`；而 OpenCV 的 `board_size` 必须传 `(cols, rows)`。
- 全网格索引为 `id = row * cols + col`。当剔除少量异常点时，`point_ids` 将像素点映射回完整网格索引。
- 世界坐标只能由 `generate_normalized_world_points` 生成：左上角 `(0,0)`、向右 X、向下 Y、相邻间距恒为 `1.0`。`physical_grid_size_mm` 不得进入优化，只在末端换算 `pixel_per_mm`。

## 3. 检测流程

1. 圆点阵先灰度化并执行 `cv2.medianBlur(gray, 5)`，降低椒盐噪声。
2. 根据 `blob_cfg` 创建黑/白两种 `SimpleBlobDetector`，过滤面积与圆度。配置键为 `min_area_abs`、`min_area_ratio`、`max_area_abs`、`max_area_ratio`、`min_circularity`。
3. 调用 `cv2.findCirclesGrid`（对称、非对称及 clustering 组合）；棋盘格优先 `findChessboardCornersSB`，必要时回退 `findChessboardCorners + cornerSubPix`。
4. 检测成功后，`_canonicalize_grid_point_order` 仅枚举行/列翻转，令 0 号点为最靠图像左上的逻辑角，不进行会破坏拓扑的全局重排序。
5. `_repair_and_filter_grid_points` 通过相邻点预测残差识别坏点，在预测位置附近 ROI 重新提取；仍异常的非零点在比例不超过 5% 时剔除并通过 `point_ids` 保留本图。零点异常、剩余点少于 4 或坏点过多则拒绝本图。
6. `detect_pattern_points_auto` 在填写 `expected_point_count` 时仅从其可行因子形状中搜索；`preferred_shape` 会优先尝试。UI 可用前五张成功图的众数作为优先形状。

## 4. 标定流程

1. 校验每张 `CalibrationPattern`；有效图少于 3 张时抛出 `ValueError`。
2. 选择点数最多、同点数时点分布方差最小的参考图。
3. 在参考图上使用 DLT 求忽略畸变的单应初值 `H0`；其余图借助 `H0^-1` 初始化平面相似变换 `(S, T, theta, alpha)`。`alpha` 初值为 1.0，但作为 LM 参数参与优化。
4. 构建全局参数：

```text
[H(8), distortion(2 或 4), cx, cy, (S,T,theta,alpha) × 图像数]
```

5. 对每一个观测点计算：

```text
标准化世界点 -> 单图相似变换 -> H 投影（无畸变像素）
-> _apply_distortion（畸变像素） -> 与检测像素求残差
```

畸变模式为：`radial=(k1,k2)`、`tangential=(p1,p2)`、`radial+tangential=(k1,k2,p1,p2)`。`radial+tangential+perspective` 使用同一组四个镜头参数，额外决定校正输出应进行透视整形。`_apply_distortion` 中 `r²=(u-cx)²+(v-cy)²` 使用的是**像素坐标**。

6. 使用 `least_squares(..., method="lm", max_nfev=2000)` 优化。输出平均/最大欧氏重投影误差；仅当 `avg < 0.5 px` 且 `max < 2.0 px` 时状态为 `Success`。

## 5. 去畸变：必须使用像素坐标 Remap

```python
undistorted = undistort_image_pixel_model(
    image_bgr,
    result.distortion_coefficients,
    result.principal_point,
    mode,
)
```

该函数将输出像素视为无畸变坐标 `(u,v)`，调用 `_apply_distortion` 求原图畸变采样坐标 `(u_d,v_d)`，再以 `cv2.remap` 采样。故其方向与 LM 中“无畸变坐标 -> 畸变坐标”的正向模型严格一致。

> 禁止将 `distortion_coefficients` 直接传给 `cv2.undistort` 或 `cv2.initUndistortRectifyMap`。OpenCV 将半径定义在归一化相机坐标，而本项目在像素坐标定义半径，系数量纲不兼容。

当模式为 `radial+tangential+perspective` 时，使用 `undistort_and_rectify_image_pixel_model`：先完成镜头畸变校正，再以优化后 `H` 的逆矩阵将无畸变像素映射到参考标定板平面。函数根据 `H` 的局部尺度生成输出画布；`CalibrationDebugInfo.homography` 将归一化网格坐标映射到参考图无畸变像素，H 描述参考平面的投影关系。

## 6. 边界行为

- 非法模式或板型、点阵形状与点数不匹配、少于 3 张有效图都会抛出 `ValueError`。
- `undistort_image_pixel_model` 会验证图像维度和畸变系数数量。
- `pixel_per_mm` 仅在 `physical_grid_size_mm > 0` 时计算；优化坐标不受该参数影响。