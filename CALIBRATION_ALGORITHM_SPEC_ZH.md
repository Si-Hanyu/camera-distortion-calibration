# 2D 相机畸变标定算法说明（开发实现版）

## 1. 文档目的

本文面向开发岗研发人员，说明当前项目中“圆点/棋盘格检测 + 全局畸变标定 + 结果可视化”的完整技术流程、接口约定、关键参数和异常处理策略，便于维护、联调与后续优化。

---

## 2. 模块划分

- `main.py`
  - 标定 DTO 与核心算法
  - 圆点/棋盘格检测
  - 坏点重检与剔除
  - 全局 LM 优化与畸变输出
- `ui_tester.py`
  - 真实图像批量加载
  - 参数输入与检测调试
  - 诊断面板与结果导出

---

## 3. 数据结构（DTO）

### 3.1 `CalibrationPattern`

```python
@dataclass
class CalibrationPattern:
    pixel_points: np.ndarray        # shape: (N,2), float32
    grid_shape: Tuple[int, int]     # (rows, cols)
    point_ids: Optional[np.ndarray] # shape: (N,), 展平网格索引
```

说明：
- 当 `point_ids is None` 时，要求 `N == rows*cols`（完整网格）。
- 当 `point_ids` 非空时，允许缺点（剔除坏点后保留该图），`point_ids[i]` 表示 `pixel_points[i]` 对应的网格索引。

### 3.2 `CalibrationInput`

```python
@dataclass
class CalibrationInput:
    patterns: List[CalibrationPattern]
    image_width: int
    image_height: int
    physical_grid_size_mm: Optional[float] = None
    distortion_mode: str = "radial"   # radial / tangential / radial+tangential / radial+tangential+perspective
```

### 3.3 `CalibrationResult`

```python
@dataclass
class CalibrationResult:
    distortion_coefficients: Tuple[float, ...]
    principal_point: Tuple[float, float]
    avg_reprojection_error_px: float
    max_reprojection_error_px: float
    status: str                        # Success / Failed
    undistorted_image: np.ndarray
    pixel_per_mm: Optional[float] = None
```

### 3.4 `CalibrationDebugInfo`

```python
@dataclass
class CalibrationDebugInfo:
    homography: np.ndarray
    valid_pattern_indices: List[int]
    reference_pattern_index: int
```

---

## 4. 对外接口说明

## 4.1 标定主接口

### `calibrate_distortion(input_data: CalibrationInput) -> CalibrationResult`

- 仅返回业务结果。

### `calibrate_distortion_with_debug(input_data: CalibrationInput) -> Tuple[CalibrationResult, CalibrationDebugInfo]`

- 额外返回优化后的 `homography`（归一化网格坐标到参考图无畸变像素），用于 UI 中可选的 H 逆透视整形。

## 4.2 检测接口

### `detect_pattern_points(...)`

```python
def detect_pattern_points(
    image_bgr: np.ndarray,
    grid_shape: Tuple[int, int],
    pattern_type: str,              # chessboard / circles
    robust: bool = True,
    blob_cfg: Optional[dict] = None,
) -> Optional[np.ndarray]
```

- `chessboard`: `findChessboardCornersSB`，失败时（`robust=True`）回退 `findChessboardCorners + cornerSubPix`。
- `circles`: 中值滤波 + `SimpleBlobDetector` + `findCirclesGrid`（含 stage A/B 不同 flags 组合）。

### `detect_pattern_points_auto(...)`

```python
def detect_pattern_points_auto(
    image_bgr: np.ndarray,
    pattern_type: str,
    grid_shape: Optional[Tuple[int,int]] = None,
    preferred_shape: Optional[Tuple[int,int]] = None,
    expected_point_count: Optional[int] = None,
    max_candidates: int = 12,
    enable_fallback: bool = True,
    blob_cfg: Optional[dict] = None,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int,int]], Optional[np.ndarray], str]
```

返回：`(pixel_points, detected_grid_shape, point_ids, reason)`。

- `grid_shape` 给定时：按固定网格检测。
- 否则：自动候选搜索。
- 若检测成功，会进入坏点修复与剔点逻辑，可能返回“部分点 + point_ids”。

### `load_real_patterns_from_images(...)`

批量读取与检测接口，返回可直接用于标定的 `CalibrationInput`。

---

## 5. 核心数学与标定流程

## 5.1 世界坐标生成（强约束）

`generate_normalized_world_points(grid_shape)`：
- 左上 `(0,0)`；
- X 向右，Y 向下；
- 网格间距固定 `1.0`；
- 核心优化中不使用物理尺寸。

## 5.2 输入校验

`_is_pattern_valid` 检查：
- 点维度/有限值；
- 完整点或 `point_ids` 合法映射；
- 至少 4 点可用于几何估计。

## 5.3 参考图选择

`_select_reference_index`：
- 先点数最多；
- 再按点分布方差和最小。

## 5.4 初值估计

1. 参考图 `world -> pixel` 用 DLT 求 `H0`。
2. 非参考图用 `H0^-1` 回投，再估每图 `(S,T,theta,alpha)` 初值。
3. 畸变初值：
   - `cx, cy` 为图像中心；
   - 畸变系数全零。

## 5.5 全局优化参数向量

`[ H(8), distortion(2/4), cx, cy, (S,T,theta,alpha)*M ]`

畸变模式：
- `radial`: `(k1,k2)`
- `tangential`: `(p1,p2)`
- `radial+tangential`: `(k1,k2,p1,p2)`
- `radial+tangential+perspective`: 使用同一组 `(k1,k2,p1,p2)`，并在镜头校正后用 `H^-1` 整形参考平面。

## 5.6 残差构建

逐点管线：
1. 归一化世界点（按 `point_ids` 对齐后）
2. 每图仿射
3. 单应投影（无畸变像素）
4. 畸变模型
5. 与观测像素做 2D 残差

整体采用 `least_squares(method="lm")`。

## 5.7 评估与状态

- `avg_reprojection_error_px = mean(||res_i||)`
- `max_reprojection_error_px = max(||res_i||)`
- `avg < 0.5 && max < 2.0` => `Success`，否则 `Failed`。

---

## 6. 圆点检测与鲁棒策略

## 6.1 预处理

- 检测前先中值滤波：`medianBlur(5)`。
- 候选预处理序列：原灰度 / 直方图均衡 / 反相。

## 6.2 Blob 参数（可手动）

`blob_cfg` 支持：
- `min_area_abs`
- `min_area_ratio`
- `max_area_abs`
- `max_area_ratio`
- `min_circularity`

默认：
- `min_area_abs=24`
- `min_area_ratio=3e-5`
- `max_area_abs=200`
- `max_area_ratio=0.02`
- `min_circularity=0.70`

## 6.3 两阶段检测

- Stage A（快）：较少组合，快速筛选。
- Stage B（兜底）：Stage A 失败后启用完整组合。

## 6.4 点序统一

`_canonicalize_grid_point_order`：
- 在 4 种翻转候选中选 `point[0]` 最靠近图像左上的顺序；
- 保证跨图零点一致性。

## 6.5 坏点处理（检测后）

`_repair_and_filter_grid_points`：
1. 用邻域预测构建每点一致性残差；
2. 对异常点做局部 ROI 重检；
3. 仍异常则可剔除；
4. 当坏点比例 `<=5%` 且不含零点时，保留该图（输出 `point_ids`）。

## 6.6 近完整恢复（expected-point 模式）

当 `findCirclesGrid` 失败且给定 `expected_point_count` 时：
- 尝试从 blob 点云恢复近完整网格；
- 允许最多缺失 2 个非零点；
- 缺失点尝试局部补检；
- 零点缺失则拒绝。

---

## 7. UI 交互与参数

## 7.1 检测相关

- `Expected points(optional)`：例如 99，会约束候选网格分解。
- `Blob(minA,minAR,maxA,maxAR,circ)`：手动调 blob 参数。

## 7.2 选择与诊断

- 图像列表支持 `√` 选择和检测状态展示。
- `Failure Diagnosis` 显示失败图原因、质量分、阶段备注。
- 圆靶标失败图可叠加 blob 可视化辅助排查。

## 7.3 结果导出

- `Save Undistorted PNG`：保存参考观测所属原图的校正结果。
- `Save JSON`：保存统一格式的标定参数、坐标约定和参考单应矩阵。
- `Save Compare PNG`：保存前后对比拼图。

---

## 8. 异常与边界行为

- 有效图少于 3：抛错并附失败原因摘要。
- 分辨率不一致图像：自动跳过。
- 检测参数非法（UI 输入）：即时报错，不启动检测线程。

---

## 9. 推荐联调顺序

1. 固定 `expected points`（如 99）。
2. 调整 blob 参数，使失败诊断里杂散点数量下降。
3. 先保证零点一致，再观察 `avg/max reprojection`。
4. 若 `max` 异常高，优先检查失败图或坏点剔除日志。

---

## 10. 版本说明

- 本说明对应当前仓库中 `main.py` 与 `ui_tester.py` 的已实现行为。
- 若后续更改优化器（如 robust loss）或匹配策略，请同步更新本文件。
