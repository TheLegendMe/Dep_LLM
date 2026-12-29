#include "edgevision/preprocess.hpp"

#include <algorithm>
#include <cmath>

namespace ev {

namespace {
inline uint8_t pixel(const Frame& f, int y, int x, int c) {
    return f.data[(size_t(y) * f.width + x) * f.channels + c];
}
}  // namespace

LetterboxResult letterbox(const Frame& frame, int out_size) {
    LetterboxResult r;
    r.size = out_size;
    const int h = frame.height, w = frame.width;
    const float scale = std::min(float(out_size) / h, float(out_size) / w);
    const int nh = int(std::round(h * scale));
    const int nw = int(std::round(w * scale));
    const float pad_x = (out_size - nw) / 2.0f;
    const float pad_y = (out_size - nh) / 2.0f;
    r.scale = scale;
    r.pad_x = pad_x;
    r.pad_y = pad_y;

    const float fill = 114.0f / 255.0f;
    r.tensor.assign(size_t(3) * out_size * out_size, fill);
    const int ox = int(pad_x), oy = int(pad_y);
    const float fx_scale = float(w) / nw;
    const float fy_scale = float(h) / nh;

    for (int y = 0; y < nh; ++y) {
        const float sy = (y + 0.5f) * fy_scale - 0.5f;
        const int y0 = std::clamp(int(std::floor(sy)), 0, h - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float wy = std::clamp(sy - y0, 0.0f, 1.0f);
        for (int x = 0; x < nw; ++x) {
            const float sx = (x + 0.5f) * fx_scale - 0.5f;
            const int x0 = std::clamp(int(std::floor(sx)), 0, w - 1);
            const int x1 = std::min(x0 + 1, w - 1);
            const float wx = std::clamp(sx - x0, 0.0f, 1.0f);
            const size_t dst = size_t(oy + y) * out_size + (ox + x);
            for (int c = 0; c < 3; ++c) {  // 输出通道 0,1,2 = R,G,B
                const int sc = 2 - c;      // 源 BGR: B=0,G=1,R=2
                const float top =
                    (1 - wx) * pixel(frame, y0, x0, sc) + wx * pixel(frame, y0, x1, sc);
                const float bot =
                    (1 - wx) * pixel(frame, y1, x0, sc) + wx * pixel(frame, y1, x1, sc);
                const float v = ((1 - wy) * top + wy * bot) / 255.0f;
                r.tensor[size_t(c) * out_size * out_size + dst] = v;
            }
        }
    }
    return r;
}

}  // namespace ev
