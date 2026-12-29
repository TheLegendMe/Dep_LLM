#pragma once

#include <vector>

#include "edgevision/types.hpp"

namespace ev {

struct LetterboxResult {
    std::vector<float> tensor;  // RGB, CHW, 0~1
    int size = 0;               // 输出方形边长
    float scale = 1.0f;         // 原图 → 缩放后
    float pad_x = 0.0f;
    float pad_y = 0.0f;
};

// 等比缩放 + 居中 pad(114 填充)，BGR HWC → RGB CHW float。
LetterboxResult letterbox(const Frame& frame, int out_size);

}  // namespace ev
