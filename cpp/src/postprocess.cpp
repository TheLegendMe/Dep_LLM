#include "edgevision/postprocess.hpp"

#include <algorithm>
#include <numeric>

namespace ev {

float iou(const Detection& a, const Detection& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<int> nms_class_aware(const std::vector<Detection>& dets, float iou_threshold) {
    std::vector<int> order(dets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return dets[a].score > dets[b].score; });
    std::vector<int> keep;
    std::vector<bool> removed(dets.size(), false);
    for (size_t i = 0; i < order.size(); ++i) {
        const int idx = order[i];
        if (removed[idx]) continue;
        keep.push_back(idx);
        for (size_t j = i + 1; j < order.size(); ++j) {
            const int other = order[j];
            if (removed[other] || dets[other].class_id != dets[idx].class_id) continue;
            if (iou(dets[idx], dets[other]) > iou_threshold) removed[other] = true;
        }
    }
    return keep;
}

}  // namespace ev
