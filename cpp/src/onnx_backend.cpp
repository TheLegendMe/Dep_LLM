#include "edgevision/onnx_backend.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "edgevision/preprocess.hpp"

namespace ev {

namespace {

class OnnxBackend final : public InferenceBackend {
public:
    OnnxBackend(const std::string& model_path, int input_size, float conf_threshold)
        : input_size_(input_size),
          conf_threshold_(conf_threshold),
          session_(env_, model_path.c_str(), make_options()) {
        Ort::AllocatorWithDefaultOptions alloc;
        input_name_ = session_.GetInputNameAllocated(0, alloc).get();
        output_name_ = session_.GetOutputNameAllocated(0, alloc).get();
    }

    std::string name() const override { return "onnxruntime"; }

    std::vector<Detection> infer(const Frame& frame) override {
        const LetterboxResult lb = letterbox(frame, input_size_);
        std::array<int64_t, 4> shape = {1, 3, input_size_, input_size_};
        Ort::MemoryInfo mem =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input = Ort::Value::CreateTensor<float>(
            mem, const_cast<float*>(lb.tensor.data()), lb.tensor.size(),
            shape.data(), shape.size());
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};
        auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                                    output_names, 1);

        const Ort::Value& out = outputs.front();
        const auto out_shape = out.GetTensorTypeAndShapeInfo().GetShape();
        const float* data = out.GetTensorData<float>();
        const int channels = int(out_shape[1]);  // 4 + nc
        const int n = int(out_shape[2]);
        const int nc = channels - 4;

        std::vector<Detection> dets;
        for (int i = 0; i < n; ++i) {
            int best = 0;
            float best_score = data[size_t(4) * n + i];
            for (int c = 1; c < nc; ++c) {
                const float s = data[size_t(4 + c) * n + i];
                if (s > best_score) {
                    best_score = s;
                    best = c;
                }
            }
            if (best_score < conf_threshold_) continue;
            const float cx = data[0 * n + i], cy = data[1 * n + i];
            const float w = data[2 * n + i], h = data[3 * n + i];
            Detection d;
            d.x1 = (cx - w / 2 - lb.pad_x) / lb.scale;
            d.y1 = (cy - h / 2 - lb.pad_y) / lb.scale;
            d.x2 = (cx + w / 2 - lb.pad_x) / lb.scale;
            d.y2 = (cy + h / 2 - lb.pad_y) / lb.scale;
            d.score = best_score;
            d.class_id = best;
            dets.push_back(d);
        }
        return dets;
    }

    void warmup() override {
        Frame f;
        f.width = input_size_;
        f.height = input_size_;
        f.channels = 3;
        f.data.assign(size_t(f.width) * f.height * 3, 0);
        infer(f);
    }

private:
    static Ort::SessionOptions make_options() {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return opts;
    }

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "edgevision"};
    Ort::Session session_;
    std::string input_name_;
    std::string output_name_;
    int input_size_;
    float conf_threshold_;
};

}  // namespace

std::unique_ptr<InferenceBackend> make_onnx_backend(const std::string& model_path,
                                                    int input_size,
                                                    float conf_threshold) {
    return std::make_unique<OnnxBackend>(model_path, input_size, conf_threshold);
}

}  // namespace ev
