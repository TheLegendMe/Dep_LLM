# EdgeVision — 端侧工业视觉缺陷检测

面向工业视觉检测场景的端侧推理项目：YOLOv8 风格缺陷检测 + ONNX 量化部署 +
C++ 推理核心 + 异步检测流水线 + 良率看板。目标是在 x86 PC 上完成完整闭环，
同一套 `InferenceBackend` 接口可迁移到 Jetson(TensorRT) / RK3588(RKNN)。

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
configs/default.yaml        全局配置(模型/判定规则/输入源/队列/存储/看板)
edgevision/                 Python 侧
  config.py                 YAML → dataclass，未知字段报错
  core/detector.py          检测器抽象 + OnnxDetector(YOLOv8 [1,4+nc,N] 解码)
  core/postprocess.py       numpy NMS / 按类别 NMS
  core/vis.py               检测框可视化
  pipeline/source.py        video / rtsp / camera / dir 输入源
  pipeline/judge.py         OK/NG 判定规则
  pipeline/runner.py        采集线程+推理线程，队列丢帧，P50/P99 延迟统计
  storage/db.py             SQLite 记录(WAL，支持检测进程与看板并发读写)
  storage/images.py         NG 图落盘
  web/app.py                FastAPI 良率看板(/api/summary /api/records)
  cli.py                    edgevision detect | benchmark | serve
cpp/                        C++ 推理核心(仅依赖 C++17 标准库, ORT 可选)
  include/edgevision/
    backend.hpp             InferenceBackend 抽象 —— 换 TensorRT/RKNN 的扩展点
    preprocess.hpp          letterbox(手写双线性缩放，无 OpenCV 依赖)
    postprocess.hpp         按类别 NMS
    onnx_backend.hpp        ONNX Runtime 后端(CMake -DEV_ENABLE_ONNX=ON)
  src/main.cpp              edgevision_cli selftest | bench
scripts/                    train_detect / export_onnx / quantize / benchmark
tests/                      pytest，含假 ONNX 模型驱动解码链路
```

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                       # 18 个单测

# C++ 推理核心(可选 ONNX 后端, 需下载 onnxruntime-linux-x64 发布包)
cmake -S cpp -B cpp/build -DEV_ENABLE_ONNX=ON -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64
cmake --build cpp/build -j
./cpp/build/edgevision_cli selftest
./cpp/build/edgevision_cli bench --iters 100 --model models/defect_fp32.onnx
```

### 模型链路

```bash
.venv/bin/pip install -r requirements-train.txt      # ultralytics, onnx
python scripts/train_detect.py --data data/neu_det/data.yaml --epochs 100
python scripts/export_onnx.py --weights runs/train/defect/weights/best.pt
python scripts/quantize.py --model runs/.../best.onnx \
    --calib-dir data/calib --output models/defect_int8.onnx
python scripts/benchmark.py --models models/defect_fp32.onnx models/defect_int8.onnx
```

### 检测与看板

```bash
edgevision detect --config configs/default.yaml    # 跑流水线并入库
edgevision benchmark --config configs/default.yaml # 单帧延迟
edgevision serve --config configs/default.yaml     # 打开 http://127.0.0.1:8000
edgevision --config configs/neu_det.yaml detect    # NEU-DET val 图片目录离线检测
```

> 离线图片目录(dir)场景不希望丢帧时，把 `pipeline.queue_size` 调大即可；
> 实时流场景保持小队列，丢最旧帧换低时延。

## Benchmark 记录（实测）

设备：WSL2 / 20 vCPU；训练用 RTX 5070 GPU；推理测的是 CPU(onnxruntime)。
训练配置：yolo11n，imgsz=640，batch=32，100 epochs（GPU 约 8 分钟）。
数据集：NEU-DET YOLO 格式，train 1620 / val 180（6 类表面缺陷）。

精度（val 180 张 / 446 框）：

| 模型 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| best.pt (Ultralytics) | 0.675 | 0.721 | 0.759 | 0.427 |
| defect_fp32.onnx | 0.715 | 0.673 | 0.742 | 0.396 |
| defect_int8.onnx (Conv-only QDQ) | 0.695 | 0.667 | 0.731 | 0.376 |

单帧延迟（640×640，随机帧，50 次，`scripts/benchmark.py`）：

| 路径 / 模型 | 体积(MB) | mean(ms) | p50(ms) | p99(ms) | FPS |
|---|---|---|---|---|---|
| Python ORT 1.32 - fp32 | 10.1 | 43.9 | 41.9 | 70.4 | 22.8 |
| Python ORT 1.32 - int8 | 3.0 | 39.1 | 37.3 | 57.9 | 25.6 |
| C++ ORT 1.20 - fp32 | 10.1 | 56.6 | - | - | - |
| C++ ORT 1.20 - int8 | 3.0 | 44.3 | - | - | - |

端到端流水线（`edgevision --config configs/neu_det.yaml detect`，180 张 val 图，fp32）：
read=180 inferred=180 dropped=0，OK=1 / NG=179，p50=64.0ms p99=186.1ms，
fps=12.8（含 letterbox/NMS/画框/存 NG 图/写 SQLite）。

踩坑记录（面试可讲）：
- **全图量化会让 YOLO11 输出全 0**（激活离群值打崩 SiLU/Detect 头），
  改为 `op_types_to_quantize=["Conv"]` 后恢复，mAP50 仅掉 1.1；
- QDQ 量化带 `axis` 属性要求导出 opset ≥ 13（`export_onnx.py` 默认 17）；
- x86 CPU 上 INT8 提速有限（依赖 VNNI），主要收益是**体积 -70%**，
  延迟收益要到 NPU/嵌入式才兑现；
- ORT `SetIntraOpNumThreads(1)` 会让 C++ 端慢一倍，默认多线程才可比。

## 路线图

- [x] Python 流水线：ONNX 解码 + NMS + 判定 + SQLite + NG 落盘 + Web 看板
- [x] C++ 推理核心：接口 / letterbox / NMS / ONNX Runtime 后端 / selftest / bench
- [x] 训练 / 导出 / INT8 量化 / 基准脚本
- [x] NEU-DET 训练真实 YOLO11n 模型（mAP50 0.759）
- [x] FP32 vs INT8 精度(mAP)与延迟对比（见上表）
- [ ] PatchCore 少样本异常检测接入
- [ ] pybind11 打通 Python ↔ C++ 核心，替换 Python OnnxDetector
- [ ] TensorRT / RKNN 后端（换板卡时实现同一个 `InferenceBackend`）

## 面试高频追问

- **量化精度掉了怎么办**：校准集选取（覆盖各缺陷类的真实图）、逐通道量化、
  敏感层跳过、必要时 QAT。
- **延迟怎么优化**：端到端拆解（采集/预处理/推理/后处理），C++ 核心、
  异步流水线丢帧、单线程绑核、动态 batch。
- **为什么这么分层**：`InferenceBackend` 隔离硬件后端；流水线只依赖
  `BaseDetector` 抽象，换模型/换设备不动业务代码。
- **迁移到嵌入式**：同一套 letterbox/NMS/接口设计，后端换成 TensorRT/RKNN。
