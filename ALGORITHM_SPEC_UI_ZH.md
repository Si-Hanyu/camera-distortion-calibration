# 标定测试 UI 说明（`ui_tester.py`）

## 1. 功能范围

`ui_tester.py` 是基于 Tkinter 的真实图像标定工具，提供：文件夹异步加载、图像勾选、后台特征检测、失败诊断、全局标定、前后校正对比预览、PNG 图像导出和 JSON 参数导出。

核心依赖：

```python
from main import (
    CalibrationInput,
    CalibrationPattern,
    calibrate_distortion_with_debug,
    detect_pattern_points_auto,
    estimate_detection_quality_badness,
    undistort_and_rectify_image_pixel_model,
    undistort_image_pixel_model,
)
```

## 2. UI 状态与输入

每个图片对应一个 `RealImageItem`：路径、是否勾选、检测状态、检测点、`point_ids`、网格形状、失败原因、质量坏度与检测阶段备注。检测结果只缓存于内存，标定不会重复检测。

界面参数：

| 控件 | 作用 |
|---|---|
| `Mode` | `radial`、`tangential`、`radial + tangential` 或 `radial + tangential + perspective`；传给 `CalibrationInput.distortion_mode` |
| `Real pattern` | `chessboard` 或 `circles` |
| `Max used` | 最多取 16 张、至少 3 张；按列表顺序截断 |
| `Grid mm(optional)` | 仅用于输出 `pixel_per_mm` |
| `Expected points(optional)` | 如填 99，约束自动搜索的网格因子 |
| `Blob(minA,minAR,maxA,maxAR,circ)` | 圆点检测器的最小/最大面积和最小圆度 |

`_build_blob_cfg` 会在启动检测前校验：所有面积参数必须为正，圆度必须在 `[0,1]`；同一配置同时用于检测和失败图 blob 诊断，确保可视化与实际检测一致。

## 3. 文件夹与选择流程

1. `Select Real Image Folder` 启动后台线程枚举 PNG/JPG/JPEG/BMP/TIF/TIFF，避免大目录阻塞主界面。
2. `_finish_folder_load` 创建 `RealImageItem`；`_reload_tree_in_chunks` 每次最多插入 250 行后让出事件循环。
3. 在列表高亮图片后点击 `Mark Selected √` 纳入标定；`Unmark Selected □` 取消；`Mark First N` 按 `Max used` 勾选前 N 张。
4. Treeview 的 iid 是图片在 `_items` 中的下标，`Selected` 列显示 `□/√`，`Detected` 列显示 `-/√/x`。

## 4. 特征检测与诊断

`Detect Selected` 优先检测已勾选的图片；若未勾选则检测当前高亮行。检测循环在 daemon worker 线程运行，每张图完成后以 `root.after(0, ...)` 回主线程更新状态，因此 Tk 控件不会被后台线程直接访问。

每张图的处理顺序：

1. 调用 `estimate_detection_quality_badness` 评估模糊、边缘和对比度问题。
2. Stage-A 用快速组合调用 `detect_pattern_points_auto(..., enable_fallback=False)`。
3. 失败且质量坏度大于 `0.8` 时直接拒绝并提示重拍；其他失败图才执行 Stage-B 完整组合。
4. 前五张成功检测结果中，自第三张起以网格形状众数作为 `preferred_shape`，提高后续检测速度和一致性。
5. 成功结果写入 `points`、`point_ids`、`grid_shape`；失败结果写入 `reason`、`quality_badness`、`detect_note`。

`Failure Diagnosis` 面板列出检测失败图。点击某项会显示最终失败原因、质量坏度、Stage-A/B 轨迹；圆点阵还会用当前 blob 参数绘制双极性、多预处理的 blob 候选叠加图。

点击图像列表行会调用 `_show_current_item_preview`：成功图以网格线和圆点显示检测结果，0 号逻辑点以红圈和 `0` 标记；部分点集基于 `point_ids` 填入 NaN 占位，只有相邻有效点连接，避免产生错误斜线。

## 5. 标定与前后对比图

`Calibrate Selected` 的前置条件是所有勾选且实际使用的图片都已检测成功。它读取同分辨率图片，将每项组装为：

```python
CalibrationPattern(
    pixel_points=it.points.astype(np.float32),
    grid_shape=it.grid_shape,
    point_ids=None if it.point_ids is None else it.point_ids.astype(np.int32),
)
```

随后调用：

```python
result, debug_info = calibrate_distortion_with_debug(calib_input)
montage = self._build_real_before_after_montage(
    loaded_images,
    used_paths,
    result.distortion_coefficients,
    result.principal_point,
    mode,
    debug_info.homography,
)
```

`_build_real_before_after_montage` 对每张用户原图调用：

```python
undistorted = undistort_image_pixel_model(
    image,
    distortion_coefficients,
    principal_point,
    distortion_mode,
)
```

普通模式以标定器所用的**像素坐标畸变模型**建立采样映射，再由 `cv2.remap` 产生右侧校正图。`radial + tangential + perspective` 模式会进一步调用 `undistort_and_rectify_image_pixel_model`，通过 `debug_info.homography` 的逆矩阵将参考标定板平面整形。左侧保留原图，并附带文件名；最终将每行 `Before | After` 纵向拼接。

> 不要将 `result.distortion_coefficients` 直接交给 `cv2.undistort`。该 OpenCV API 按归一化相机坐标解释畸变半径，而本工程参数按像素偏移量定义。

`_show_result_with_custom_preview` 同时缓存完整拼图到 `_last_compare_bgr`，并将其按右侧控件尺寸缩小显示。`_last_undistorted` 保存参考观测所属原始图像的校正结果。

## 6. 保存与预览

- `Save Compare PNG` 导出 `_last_compare_bgr`（所有已用原图的 Before/After 拼图）。
- `Save Undistorted PNG` 导出 `_last_undistorted`（参考观测所属原图的校正结果）。
- `_fit_image_to_label` 仅缩小、不放大；窗口尺寸变化时重新渲染。
- Tk 原生 `PhotoImage` 通过内存中的 PNG 数据加载，实例引用保存在 `_preview_photo`。
- `Save JSON` 使用 `calibration_io.py` 导出 UTF-8 参数文件，包含版本、像素坐标约定、系数顺序、主点、误差、单应矩阵和参考观测索引。
- PNG 图像与 JSON 参数通过保存对话框选择路径；PNG 编码使用内存缓冲，支持中文保存路径。

## 7. 状态安全规则

1. 所有 Tk 控件操作都必须在主线程；worker 只使用 `root.after` 投递回调。
2. `_is_loading` 与 `_is_detecting` 防止重复启动任务。
3. 循环回调中的 lambda 使用默认参数绑定当前值，避免闭包捕获最后一轮变量。
4. 检测 worker 使用 `try/except/finally`，无论异常与否都复位 `_is_detecting`。
5. 标定和拼图当前在主线程同步执行；图像数量多或分辨率大时可能短暂占用界面，这是其余后台检测流程之外的已知性能边界。

运行：

```powershell
python ui_tester.py
```