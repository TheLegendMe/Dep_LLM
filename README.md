# EdgeVision

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17%2B-0078D4)
![License](https://img.shields.io/badge/License-MIT-green)

端侧工业视觉缺陷检测项目：YOLO11 缺陷检测 + ONNX 量化部署 + C++ 推理核心 +
异步检测流水线 + FastAPI 良率看板。

在 x86 PC 上完成从训练、量化到看板的完整闭环；同一套 `InferenceBackend` 接口
可迁移到 Jetson（TensorRT）/ RK3588（RKNN）等嵌入式平台。

## 特性

- **训练与量化**：YOLO11n（ultralytics）训练 / 导出 ONNX / 静态 INT8 量化（QDQ）
- **C++ 推理核心**：`InferenceBackend` 抽象接口、手写 letterbox、按类别 NMS、
  ONNX Runtime 后端，仅依赖 C++17 标准库（ORT 可选）
- **异步流水线**：采集线程 + 推理线程、有界队列丢最旧帧、P50/P99 延迟统计、
  OK/NG 规则判定（类别 / 面积 / 数量）
- **应用层**：NG 图落盘、SQLite 记录（WAL）、FastAPI Web 看板、Qt 上位机界面（PySide6）、YAML 配置
- **可复现实测**：NEU-DET 钢材表面缺陷 6 类，ONNX FP32 mAP50 = 0.742，
  INT8 体积 -70% / mAP50 仅 -1.1（数据见 [基准测试](#基准测试)）

## 架构

```
 摄像头/视频/RTSP/图片目录
          │
          ▼
 ┌─────────────────┐  有界队列(满则丢最旧帧)  ┌───────────────────────────┐
 │ 采集线程          │ ─────────────────────▶ │ 推理线程                    │
 │ pipeline/source  │                        │ OnnxDetector / C++ 核心     │
 └─────────────────┘                        │ letterbox → infer → NMS    │
                                            └─────────────┬─────────────┘
                                                          ▼
                                              ┌──────────────────────┐
                                              │ OK/NG 判定 judge      │
                                              │ (类别/面积/数量规则)    │
                                              └──────┬─────────┬─────┘
                                                NG 图 │         │ 全部帧
                                                      ▼         ▼
                                              NG 图落盘    SQLite 记录(WAL)
                                                      │         │
                                                      ▼         ▼
                                                 FastAPI 良率看板
```

## 目录结构

```
configs/
  default.yaml              默认配置(video 输入)
  neu_det.yaml              NEU-DET 验证集离线检测示例(dir 输入)
edgevision/                 Python 包
  config.py                 YAML → dataclass，未知字段报错
  core/detector.py          检测器抽象 + OnnxDetector(YOLOv8 [1,4+nc,N] 解码)
  core/postprocess.py       numpy NMS / 按类别 NMS
  core/vis.py               检测框可视化
  pipeline/source.py        video / rtsp / camera / dir 输入源
  pipeline/judge.py         OK/NG 判定规则
  pipeline/runner.py        采集线程+推理线程，队列丢帧，P50/P99 延迟统计
  storage/db.py             SQLite 记录(WAL，检测进程与看板可并发读写)
  storage/images.py         NG 图落盘
  web/app.py                FastAPI 良率看板(/api/summary /api/records)
  gui/app.py                Qt 上位机界面(PySide6，实时画面+检测框+OK/NG 统计)
  cli.py                    edgevision detect | benchmark | serve | gui
cpp/                        C++ 推理核心
  include/edgevision/
    backend.hpp             InferenceBackend 抽象 —— 换 TensorRT/RKNN 的扩展点
    preprocess.hpp          letterbox(手写双线性缩放，无 OpenCV 依赖)
    postprocess.hpp         按类别 NMS
    onnx_backend.hpp        ONNX Runtime 后端(CMake -DEV_ENABLE_ONNX=ON)
  src/main.cpp              edgevision_cli selftest | bench
scripts/
  train_detect.py           YOLO 训练
  export_onnx.py            导出 ONNX(opset 17)
  quantize.py               INT8 静态量化(仅 Conv 层)
  benchmark.py              多模型延迟对比表
tests/                      pytest，含假 ONNX 模型驱动解码链路
```

权重、数据集与运行产物（`models/`、`data/`、`outputs/`、`runs/`、`*.pt`）
不入库，按下方步骤可完整复现。

## 快速开始

### 环境要求

- Python >= 3.10
- CMake >= 3.20 与 C++17 编译器（编译 C++ 核心）
- ONNX Runtime C++ 发布包（可选，启用 C++ ONNX 后端）
- GPU 可选：仅训练使用；推理基准均在 CPU 上测得

### 安装

```bash
git clone https://github.com/TheLegendMe/Dep_LLM.git
cd Dep_LLM
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest          # 18 个用例
```

### C++ 推理核心

```bash
# 可选 ONNX 后端(需先下载 onnxruntime-linux-x64 发布包并解压)
cmake -S cpp -B cpp/build -DEV_ENABLE_ONNX=ON \
      -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64
cmake --build cpp/build -j

./cpp/build/edgevision_cli selftest                    # NMS/letterbox 自测
./cpp/build/edgevision_cli bench --iters 200           # stub 后端吞吐
LD_LIBRARY_PATH=/path/to/onnxruntime-linux-x64/lib \
  ./cpp/build/edgevision_cli bench --iters 50 --model models/defect_fp32.onnx
```

不装 ONNX Runtime 也可以：`cmake -S cpp -B cpp/build && cmake --build cpp/build -j`
只构建接口与数值工具（stub 后端）。

## 使用

### 1. 准备数据集（NEU-DET）

[NEU-DET](https://github.com/Marfbin/NEU-DET-with-yolov8) 是东北大学发布的
热轧钢带表面缺陷数据集：6 类（crazing / inclusion / patches /
pitted_surface / rolled-in_scale / scratches）、1800 张 200×200 灰度图。
原版为 VOC XML 标注，需转成 YOLO 格式（上述镜像已转好）。

放到 `data/neu_det/` 并写 `data.yaml`：

```yaml
path: /abs/path/to/data/neu_det
train: train/images
val: test/images
names:
  0: crazing
  1: inclusion
  2: patches
  3: pitted_surface
  4: rolled-in_scale
  5: scratches
```

### 2. 训练

```bash
pip install -r requirements-train.txt      # ultralytics + torch(GPU 版按 CUDA 配)
python scripts/train_detect.py --data data/neu_det/data.yaml \
    --model yolo11n.pt --epochs 100 --imgsz 640 --batch 32
```

默认自动选 GPU（可用 `--device cpu` 强制 CPU）。产物在
`runs/train/defect/weights/best.pt`。RTX 5070 上 100 epochs 约 8 分钟。

### 3. 导出 ONNX 与 INT8 量化

```bash
python scripts/export_onnx.py --weights runs/train/defect/weights/best.pt
cp runs/train/defect/weights/best.onnx models/defect_fp32.onnx
mkdir -p data/calib && cp data/neu_det/train/images/*0.jpg data/calib/   # 校准集示例
python scripts/quantize.py --model models/defect_fp32.onnx \
    --calib-dir data/calib --output models/defect_int8.onnx
```

### 4. 检测与看板

```bash
edgevision --config configs/neu_det.yaml detect        # 离线图片目录检测
edgevision --config configs/neu_det.yaml benchmark     # 单帧延迟
edgevision --config configs/neu_det.yaml serve         # http://127.0.0.1:8000
pip install -e ".[gui]"
edgevision --config configs/neu_det.yaml gui           # Qt 上位机界面(PySide6)
```

> 实时流（video/rtsp/camera）保持 `pipeline.queue_size` 较小，丢最旧帧换低时延；
> 离线目录模式不希望丢帧时把 `queue_size` 调大（`configs/neu_det.yaml` 已设 256）。
>
> `detect` 逐帧打 INFO 日志：判定、缺陷明细（类别/score/面积）、
> preprocess/infer/postprocess 分段耗时与累计时间，示例如下：
>
> ```
> 10:00:01.234 INFO frame 000003 NG defects=1 [inclusion 0.82 7564px2] pre=6.4ms infer=36.4ms post=0.5ms total=43.6ms t+0.31s
> ```

### 5. 延迟基准

```bash
python scripts/benchmark.py --models models/defect_fp32.onnx models/defect_int8.onnx
```

## 配置说明

`configs/*.yaml` 共 6 段，未知字段会在加载时报错：

| 段 | 键（默认值） | 说明 |
|---|---|---|
| `model` | `path` `input_size: 640` `conf_threshold: 0.25` `iou_threshold: 0.45` | ONNX 模型与解码阈值 |
| `judge` | `ng_classes: []` `min_area: 0` `max_defect_count: 0` | OK/NG 规则；`ng_classes` 空 = 任何检测即 NG |
| `source` | `type: video` `uri` `fps_limit: 0` | 输入源：`video` / `rtsp` / `camera` / `dir` |
| `pipeline` | `queue_size: 2` `save_ng: true` `output_dir: outputs` | 异步队列与 NG 图落盘 |
| `storage` | `db_path: outputs/records.db` | SQLite 记录路径 |
| `web` | `host: 127.0.0.1` `port: 8000` | 看板监听地址 |

## 基准测试

设备：WSL2 / 20 vCPU；训练 RTX 5070 GPU；推理为 CPU onnxruntime。
训练配置：yolo11n，imgsz=640，batch=32，100 epochs。
数据集：NEU-DET YOLO 格式，train 1620 / val 180（6 类表面缺陷）。

精度（val 180 张 / 446 框）：

| 模型 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| best.pt (Ultralytics) | 0.675 | 0.721 | 0.759 | 0.427 |
| defect_fp32.onnx | 0.715 | 0.673 | 0.742 | 0.396 |
| defect_int8.onnx (Conv-only QDQ) | 0.695 | 0.667 | 0.731 | 0.376 |

单帧延迟（640×640，50 次取平均）：

| 路径 / 模型 | 体积(MB) | mean(ms) | p50(ms) | p99(ms) | FPS |
|---|---|---|---|---|---|
| Python ORT 1.32 - fp32 | 10.1 | 43.9 | 41.9 | 70.4 | 22.8 |
| Python ORT 1.32 - int8 | 3.0 | 39.1 | 37.3 | 57.9 | 25.6 |
| C++ ORT 1.20 - fp32 | 10.1 | 56.6 | - | - | - |
| C++ ORT 1.20 - int8 | 3.0 | 44.3 | - | - | - |

端到端流水线（`edgevision --config configs/neu_det.yaml detect`，180 张 val 图，fp32）：
read=180 inferred=180 dropped=0，OK=1 / NG=179，p50=64.0ms p99=186.1ms，
fps=12.8（含 letterbox/NMS/画框/存 NG 图/写 SQLite）。

### 分析

- **全图 INT8 量化会让 YOLO11 输出全 0**（激活离群值打崩 SiLU/Detect 头），
  改为 `op_types_to_quantize=["Conv"]` 后恢复，mAP50 仅掉 1.1；
- QDQ 量化带 `axis` 属性要求导出 opset >= 13（`export_onnx.py` 默认 17）；
- x86 CPU 上 INT8 提速有限（依赖 VNNI），主要收益是体积 -70%，
  延迟收益要到 NPU/嵌入式平台才能兑现；
- ORT `SetIntraOpNumThreads(1)` 会让 C++ 端慢一倍，默认多线程才与 Python 同档。

## 路线图

- [x] Python 流水线：ONNX 解码 + NMS + 判定 + SQLite + NG 落盘 + Web 看板
- [x] C++ 推理核心：接口 / letterbox / NMS / ONNX Runtime 后端 / selftest / bench
- [x] 训练 / 导出 / INT8 量化 / 基准脚本
- [x] NEU-DET 训练真实 YOLO11n 模型（mAP50 0.759）
- [x] FP32 vs INT8 精度(mAP)与延迟对比（见上表）
- [ ] PatchCore 少样本异常检测接入
- [ ] pybind11 打通 Python ↔ C++ 核心，替换 Python OnnxDetector
- [ ] TensorRT / RKNN 后端（换板卡时实现同一个 `InferenceBackend`）

## 设计 FAQ

- **量化精度掉了怎么办**：校准集选取（覆盖各缺陷类的真实图）、逐通道量化、
  敏感层跳过（本仓库只量化 Conv）、必要时 QAT。
- **延迟怎么优化**：端到端拆解（采集/预处理/推理/后处理），C++ 核心、
  异步流水线丢帧、单线程绑核、动态 batch。
- **为什么这么分层**：`InferenceBackend` 隔离硬件后端；流水线只依赖
  `BaseDetector` 抽象，换模型/换设备不动业务代码。
- **如何迁移到嵌入式**：同一套 letterbox/NMS/接口设计，后端换成 TensorRT/RKNN。

## 致谢

- [NEU-DET](https://github.com/Marfbin/NEU-DET-with-yolov8) 数据集（Song & Yan, 2013）
- [Ultralytics](https://github.com/ultralytics/ultralytics)（YOLO 训练与导出）
- [ONNX Runtime](https://github.com/microsoft/onnxruntime)（推理与静态量化）
- [OpenCV](https://opencv.org/)（图像 I/O 与可视化）

## License

[MIT](LICENSE)
