#include "forge/FrameCompare.hpp"
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <stdio.h>
#include <vector>

namespace forge {
namespace {
namespace fs = std::filesystem;
using J = nlohmann::json;
template <class T> struct Release {
    void operator()(T value) const { CFRelease(value); }
};
template <class T> using CF = std::unique_ptr<std::remove_pointer_t<T>, Release<T>>;

struct Frame {
    int width, height;
    std::vector<uint8_t> pixels;
};

NSURL* fileURL(const fs::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}

CF<CGContextRef> bitmap(Frame& frame) {
    CF<CGColorSpaceRef> space(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    CF<CGContextRef> context(CGBitmapContextCreate(
        frame.pixels.data(), frame.width, frame.height, 8, size_t(frame.width) * 4, space.get(),
        CGBitmapInfo(kCGBitmapByteOrder32Big) | CGBitmapInfo(kCGImageAlphaPremultipliedLast)));
    if (!context)
        throw std::runtime_error("cannot allocate frame bitmap");
    return context;
}

Frame readFrame(const fs::path& path) {
    CF<CGImageSourceRef> source(
        CGImageSourceCreateWithURL((__bridge CFURLRef)fileURL(path), nullptr));
    if (!source || !CGImageSourceGetType(source.get()) ||
        !CFEqual(CGImageSourceGetType(source.get()), CFSTR("public.png")) ||
        CGImageSourceGetCount(source.get()) != 1) {
        throw std::invalid_argument("expected a single PNG frame: " + path.string());
    }
    CF<CGImageRef> image(CGImageSourceCreateImageAtIndex(source.get(), 0, nullptr));
    if (!image || CGImageSourceGetStatusAtIndex(source.get(), 0) != kCGImageStatusComplete)
        throw std::invalid_argument("incomplete PNG frame: " + path.string());
    const auto w = CGImageGetWidth(image.get()), h = CGImageGetHeight(image.get());
    if (w == 0 || h == 0 || w > (size_t(32) << 20) / h)
        throw std::invalid_argument("frame exceeds the 32 megapixel limit or has empty dimensions");
    Frame frame{int(w), int(h), std::vector<uint8_t>(w * h * 4)};
    auto context = bitmap(frame);
    CGContextSetBlendMode(context.get(), kCGBlendModeCopy);
    CGContextDrawImage(context.get(), CGRectMake(0, 0, w, h), image.get());
    return frame;
}

void writeOverlay(Frame& frame, const fs::path& path) {
    auto context = bitmap(frame);
    CF<CGImageRef> image(CGBitmapContextCreateImage(context.get()));
    NSMutableData* data = [NSMutableData data];
    CF<CGImageDestinationRef> dest(CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)data, CFSTR("public.png"), 1, nullptr));
    if (!image || !dest)
        throw std::runtime_error("cannot encode comparison PNG");
    CGImageDestinationAddImage(dest.get(), image.get(), nullptr);
    if (!CGImageDestinationFinalize(dest.get()))
        throw std::runtime_error("cannot encode comparison PNG");
    if (path.has_parent_path())
        fs::create_directories(path.parent_path());
    NSError* error = nil;
    const fs::path temporary = path.parent_path() / NSUUID.UUID.UUIDString.UTF8String;
    if (![data writeToURL:fileURL(temporary) options:NSDataWritingAtomic error:&error])
        throw std::runtime_error("cannot write comparison PNG: " + path.string());
    // Publish a complete overlay without replacing an input or another agent's result.
    if (renamex_np(temporary.c_str(), path.c_str(), RENAME_EXCL) != 0) {
        const std::error_code cause(errno, std::generic_category());
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw fs::filesystem_error("cannot publish comparison PNG", path, cause);
    }
}

int integer(const J& value, int low, int high, const char* name) {
    if (!value.is_number_integer() || value < low || value > high)
        throw std::invalid_argument(std::string(name) + " is outside the supported integer range");
    return value.get<int>();
}
} // namespace

J compareFrames(const J& q) {
    @autoreleasepool {
        for (const auto& [key, value] : q.items()) {
            if (key != "before" && key != "after" && key != "region" && key != "threshold" &&
                key != "max_changed_fraction" && key != "out" && key != "cmd" && key != "fields" &&
                key != "request_id")
                throw std::invalid_argument("unknown compare_frames option: " + key);
        }
        const int threshold = integer(q.value("threshold", J(0)), 0, 255, "threshold");
        if (q.contains("max_changed_fraction") && !q.at("max_changed_fraction").is_number())
            throw std::invalid_argument("max_changed_fraction must be a number");
        const double allowance = q.value("max_changed_fraction", 0.0);
        if (!std::isfinite(allowance) || allowance < 0 || allowance > 1)
            throw std::invalid_argument("max_changed_fraction must be between 0 and 1");
        const auto before = readFrame(q.at("before").get<std::string>());
        const auto after = readFrame(q.at("after").get<std::string>());
        if (before.width != after.width || before.height != after.height)
            throw std::invalid_argument(
                "frame dimensions differ; capture both views at the same resolution");
        int x = 0, y = 0, w = before.width, h = before.height;
        if (q.contains("region")) {
            const auto& region = q.at("region");
            if (!region.is_array() || region.size() != 4)
                throw std::invalid_argument("region must be [x, y, width, height] in pixels");
            x = integer(region[0], 0, w - 1, "region x");
            y = integer(region[1], 0, h - 1, "region y");
            w = integer(region[2], 1, w - x, "region width");
            h = integer(region[3], 1, h - y, "region height");
        }
        const auto output = q.value("out", std::string{});
        if (q.contains("out") && output.empty())
            throw std::invalid_argument("out must be a PNG output path");
        int changed = 0, maxDelta = 0, left = x + w, top = y + h, right = x - 1, bottom = y - 1;
        uint64_t absoluteError = 0, squaredError = 0;
        // The optional overlay is cropped to the exact region measured.
        Frame overlay{w, h, {}};
        if (!output.empty())
            overlay.pixels.resize(size_t(w) * h * 4);
        for (int row = y; row < y + h; ++row) {
            for (int col = x; col < x + w; ++col) {
                const auto i = (size_t(row) * before.width + col) * 4;
                const auto* a = &before.pixels[i];
                const auto* b = &after.pixels[i];
                int delta = 0;
                for (int c = 0; c < 4; ++c) {
                    const int difference = std::abs(a[c] - b[c]);
                    delta = std::max(delta, difference);
                    absoluteError += difference;
                    squaredError += difference * difference;
                }
                maxDelta = std::max(maxDelta, delta);
                if (delta > threshold) {
                    ++changed;
                    left = std::min(left, col);
                    top = std::min(top, row);
                    right = std::max(right, col);
                    bottom = std::max(bottom, row);
                }
                if (!output.empty()) {
                    auto* p = &overlay.pixels[(size_t(row - y) * w + col - x) * 4];
                    const int gray = (int(b[0]) + 2 * int(b[1]) + int(b[2]) + (255 - b[3])) / 6;
                    p[0] = delta > threshold ? 255 : gray;
                    p[1] = delta > threshold ? 72 : gray;
                    p[2] = delta > threshold ? 32 : gray;
                    p[3] = 255;
                }
            }
        }
        const double fraction = double(changed) / (w * h);
        J result = {{"schema", "forge.frame_compare/1"},
                    {"ok", fraction <= allowance},
                    {"size_px", {before.width, before.height}},
                    {"region", {x, y, w, h}},
                    {"changed_pixels", changed},
                    {"compared_pixels", w * h},
                    {"changed_fraction", fraction},
                    {"max_channel_delta", maxDelta},
                    {"mean_absolute_channel_delta", absoluteError / (4.0 * w * h)},
                    {"rms_channel_delta", std::sqrt(squaredError / (4.0 * w * h))},
                    {"threshold", threshold},
                    {"max_changed_fraction", allowance},
                    {"changed_bounds", nullptr}};
        if (changed)
            result["changed_bounds"] = {left, top, right - left + 1, bottom - top + 1};
        if (!output.empty()) {
            writeOverlay(overlay, output);
            result["overlay"] = fs::absolute(output).string();
        }
        return result;
    }
}
} // namespace forge
