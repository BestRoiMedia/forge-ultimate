// Video recording on platforms without AVFoundation: not available yet (the CUDA/Windows encoder is still to come).
// Every call reports a clear error instead of failing to link.
#include "forge/Video.hpp"

namespace forge {
struct VideoRecorder::Impl {
    VideoSpec spec;
    std::string error{"video recording is not available on this platform yet (macOS only for now)"};
};
VideoRecorder::VideoRecorder(VideoSpec specification) : impl(std::make_unique<Impl>()) { impl->spec = std::move(specification); }
VideoRecorder::~VideoRecorder() = default;
bool VideoRecorder::pushBGRA(const uint8_t*, size_t) { return false; }
bool VideoRecorder::finish() { return false; }
size_t VideoRecorder::frames() const { return 0; }
const std::string& VideoRecorder::error() const { return impl->error; }
} // namespace forge
