#pragma once

#include <memory>
#include <string>

#include "edgevision/backend.hpp"

namespace ev {

// 加载 YOLOv8 风格 ONNX 模型（输入 [1,3,S,S] float，输出 [1,4+nc,N]）。
std::unique_ptr<InferenceBackend> make_onnx_backend(const std::string& model_path,
                                                    int input_size = 640,
                                                    float conf_threshold = 0.25f);

}  // namespace ev
