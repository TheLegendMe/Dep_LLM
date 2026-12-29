#pragma once

#include <memory>
#include <string>
#include <vector>

#include "edgevision/types.hpp"

namespace ev {

// 推理后端抽象：换 TensorRT / RKNN 时只需实现该接口。
class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;

    virtual std::string name() const = 0;

    // 输入一帧 BGR 图像，返回原图坐标系下的候选框（已过置信度阈值，未做 NMS）。
    virtual std::vector<Detection> infer(const Frame& frame) = 0;

    virtual void warmup() {}
};

// 占位后端：返回固定假输出，仅用于验证流水线接线与基准吞吐。
std::unique_ptr<InferenceBackend> make_stub_backend();

}  // namespace ev
