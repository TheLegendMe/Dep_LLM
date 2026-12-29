#pragma once

#include <cstdint>
#include <vector>

namespace ev {

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
};

// 原始 BGR 图像，HWC 排布，uint8。
struct Frame {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<uint8_t> data;  // size = width * height * channels
};

}  // namespace ev
