#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "edgevision/backend.hpp"
#include "edgevision/postprocess.hpp"
#include "edgevision/preprocess.hpp"
#ifdef EV_ENABLE_ONNX
#include "edgevision/onnx_backend.hpp"
#endif

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

int selftest() {
    // NMS: 同类重叠框只留分数高的；异类框各自保留；输出按分数降序
    std::vector<ev::Detection> dets = {
        {0, 0, 100, 100, 0.9f, 0},
        {5, 5, 105, 105, 0.8f, 0},
        {500, 500, 600, 600, 0.7f, 1},
        {0, 0, 100, 100, 0.95f, 1},
    };
    auto keep = ev::nms_class_aware(dets, 0.45f);
    if (keep.size() != 3) return fail("nms keep size");
    if (keep[0] != 3 || keep[1] != 0 || keep[2] != 2) return fail("nms order");

    // letterbox: 640x480 -> 640, scale=1, 上下各 pad 80
    ev::Frame f;
    f.width = 640;
    f.height = 480;
    f.channels = 3;
    f.data.assign(size_t(f.width) * f.height * 3, 200);
    auto lb = ev::letterbox(f, 640);
    if (lb.size != 640 || std::fabs(lb.scale - 1.0f) > 1e-6f) return fail("letterbox scale");
    if (std::fabs(lb.pad_y - 80.0f) > 1e-6f || std::fabs(lb.pad_x) > 1e-6f)
        return fail("letterbox pad");
    auto at = [&](int c, int y, int x) {
        return lb.tensor[size_t(c) * 640 * 640 + size_t(y) * 640 + x];
    };
    if (std::fabs(at(0, 0, 0) - 114.0f / 255.0f) > 1e-6f) return fail("letterbox fill");
    if (std::fabs(at(0, 100, 100) - 200.0f / 255.0f) > 1e-4f) return fail("letterbox content");

    std::printf("selftest ok\n");
    return 0;
}

int bench(int iters, const std::string& model) {
    std::unique_ptr<ev::InferenceBackend> backend;
    if (!model.empty()) {
#ifdef EV_ENABLE_ONNX
        backend = ev::make_onnx_backend(model, 640, 0.25f);
#else
        std::fprintf(stderr, "built without ONNX Runtime (set EV_ENABLE_ONNX=ON)\n");
        return 1;
#endif
    } else {
        backend = ev::make_stub_backend();
    }

    ev::Frame f;
    f.width = 640;
    f.height = 640;
    f.channels = 3;
    f.data.assign(size_t(f.width) * f.height * 3, 128);

    backend->warmup();
    int total_dets = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        auto dets = backend->infer(f);
        auto keep = ev::nms_class_aware(dets, 0.45f);
        total_dets += int(keep.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("backend=%s iters=%d mean=%.3fms dets_total=%d\n",
                backend->name().c_str(), iters, total_ms / iters, total_dets);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "selftest") == 0) return selftest();
    if (argc >= 2 && std::strcmp(argv[1], "bench") == 0) {
        int iters = 100;
        std::string model;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
                iters = std::atoi(argv[++i]);
            } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
                model = argv[++i];
            }
        }
        return bench(iters > 0 ? iters : 100, model);
    }
    std::printf("usage: edgevision_cli selftest\n"
                "       edgevision_cli bench [--iters N] [--model model.onnx]\n");
    return 0;
}
