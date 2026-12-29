#pragma once

#include <vector>

#include "edgevision/types.hpp"

namespace ev {

float iou(const Detection& a, const Detection& b);

// 贪心 NMS，按类别独立抑制；返回保留的原下标(按 score 降序)。
std::vector<int> nms_class_aware(const std::vector<Detection>& dets, float iou_threshold);

}  // namespace ev
