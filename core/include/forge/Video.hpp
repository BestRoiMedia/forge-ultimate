#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
namespace forge {
struct VideoSpec {
    std::string path;
    int width{}, height{}, fps{60};
    bool prores{};
};
class VideoRecorder {
  public:
    explicit VideoRecorder(VideoSpec specification);
    ~VideoRecorder();
    VideoRecorder(const VideoRecorder&) = delete;
    VideoRecorder& operator=(const VideoRecorder&) = delete;
    bool pushBGRA(const uint8_t* pixels, size_t bytesPerRow);
    bool finish();
    size_t frames() const;
    const std::string& error() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace forge
