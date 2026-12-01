# 相机畸变标定工具 1.0.0

支持圆点、棋盘格检测、单图多靶标、畸变标定和真实图像校正。运行环境为 Windows、64 位 Python 3.10，安装 Python 时保留 Tcl/Tk 组件。

## 文件

| 文件 | 用途 |
| --- | --- |
| `main.py` | 检测、标定、图像校正 API |
| `ui_tester.py`、`start_gui.cmd` | 真实图像 GUI 和启动入口 |
| `calibration_io.py` | GUI 与示例共用的 JSON、PNG 导出 |
| `example.py` | 合成观测、真实标定与已知几何验证 |
| `tests\test_delivery.py`、`tests\test_multiple_targets.py` | 核心、导出、命令行、GUI、多靶标测试 |
| `requirements.lock.txt` | Python 3.10 已验证的固定依赖版本，默认安装清单 |
| `requirements.txt`、`VERSION` | 可编辑的依赖范围清单和软件版本 |
| `ALGORITHM_SPEC_MAIN_ZH.md` | 核心算法与接口说明 |
| `ALGORITHM_SPEC_UI_ZH.md` | 界面功能与操作说明 |
| `CALIBRATION_ALGORITHM_SPEC_ZH.md` | 标定流程与参数说明 |

## 安装、启动、示例、测试

在项目目录打开 PowerShell：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe ui_tester.py
.\.venv\Scripts\python.exe example.py --output-dir .\example_output
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

安装后也可双击 `start_gui.cmd`。OpenCV 使用 `opencv-python-headless`，图形窗口由 Tkinter 提供。

示例自行生成 5 组 640×480 像素观测，已知点间距为 27 像素、3 毫米，调用真实标定求解器。输出 `calibration.json`、`undistorted_preview.png` 和 `verification.json`；几何最大误差阈值为 0.15 像素，邻点间距误差阈值为 0.05 像素，验证通过时进程返回 0。预览图绘制参考靶标的检测点。示例直接生成所需数据。测试结果写入项目下 `test_output`。

## 真实图像操作

1. 点击 `Select Real Image Folder` 选择同一分辨率的标定照片目录，选择 `chessboard` 或 `circles`。
2. 勾选待用图片，点击 `Detect Selected`，查看检测结果和失败诊断。网格尺寸自动识别；`Expected points` 可填写预期点数。
3. 至少使用 3 个有效靶标观测。单图有多个独立靶标时勾选 `Multiple targets / image`，每图最多 9 个靶标。
4. 选择畸变模式；`Grid mm` 可填写相邻角点或圆心的实际间距。点击 `Calibrate Selected` 查看重投影误差与前后对比。
5. `Save JSON` 保存结构化参数；`Save Undistorted PNG` 保存参考观测所属原图的校正结果；`Save Compare PNG` 保存全部已用图片的前后对比。每次保存通过对话框选择明确路径。

## 导出格式与坐标

JSON 使用 UTF-8，格式版本为 `schema_version: 1`，包含软件版本、图像尺寸、畸变模式、系数名称及顺序、主点、像素误差、物理间距、单应矩阵和参考观测索引。JSON 数值为有限值，图像统一保存为 PNG。

原图与去镜头畸变图采用左上角原点，x 向右、y 向下，坐标单位为像素。系数基于像素偏移 `dx=u-cx`、`dy=v-cy`、`r²=dx²+dy²`；径向系数顺序为 `(k1,k2)`，切向为 `(p1,p2)`，组合为 `(k1,k2,p1,p2)`。径向缩放为 `1+k1*r²+k2*r⁴`。调用 `main.py` 的像素模型校正函数应用这些参数。

归一化网格相邻点间距为 1，单应矩阵将参考靶标网格映射至去镜头畸变后的参考图像像素。`reference_pattern_index` 指向输入观测列表；多靶标模式中每个靶标各占一个观测。透视校正模式先去镜头畸变，再应用单应矩阵的逆变换；输出左上角对应变换后原图四角包围框的最小网格坐标，输出像素比例取单应矩阵前两列二维长度的均值，画布随包围框扩展。

## 原始资料

原工作目录的 `0907`、`0915` 为实拍资料，`精度评估`、`精度评估9.15` 为评估结果，`运行日志`、`recovery` 保留日志和历史代码。根目录已有 PNG 为历史结果。上述资料留在原位置归档；交付程序与合成示例可独立运行。实拍操作时选择自己的标定照片目录。

本次示例的图片和计算结果保存在 `examples\results`。
