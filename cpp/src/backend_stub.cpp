#include <memory>
#include <string>
#include <vector>

#include "edgevision/backend.hpp"

namespace ev {

namespace {

class StubBackend final : public InferenceBackend {
public:
    std::string name() const override { return "stub"; }

    std::vector<Detection> infer(const Frame& frame) override {
        const float w = float(frame.width), h = float(frame.height);
        return {
            {0.2f * w, 0.2f * h, 0.4f * w, 0.5f * h, 0.9f, 0},
            {0.6f * w, 0.6f * h, 0.7f * w, 0.7f * h, 0.6f, 1},
        };
    }
};

}  // namespace

std::unique_ptr<InferenceBackend> make_stub_backend() {
    return std::make_unique<StubBackend>();
}

}  // namespace ev
