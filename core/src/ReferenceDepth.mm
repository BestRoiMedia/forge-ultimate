#include "forge/Portable.hpp"
#include "forge/ReferenceDepth.hpp"
#include "forge/ReferencePairs.hpp"
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace forge {
namespace {
namespace fs = std::filesystem;
struct Release {
    void operator()(CFTypeRef p) const { CFRelease(p); }
};
template <class T> using CF = std::unique_ptr<std::remove_pointer_t<T>, Release>;

struct BufferLock {
    CVPixelBufferRef buffer;
    CVPixelBufferLockFlags flags;
    BufferLock(CVPixelBufferRef value, CVPixelBufferLockFlags mode) : buffer(value), flags(mode) {
        if (CVPixelBufferLockBaseAddress(buffer, flags) != kCVReturnSuccess)
            throw std::runtime_error("Could not access the depth model image buffer.");
    }
    ~BufferLock() { CVPixelBufferUnlockBaseAddress(buffer, flags); }
};

NSURL* fileURL(const fs::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}
struct TemporaryModel {
    NSURL* url = nil;
    ~TemporaryModel() {
        if (url)
            [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
    }
};
void fail(const char* message, NSError* error) {
    throw std::runtime_error(std::string(message) + ": " +
                             (error.localizedDescription.UTF8String ?: "unknown Core ML error"));
}

// Position is measured in pixel centers. Clamping extends the source edge through the padding.
struct Location {
    int first, last;
    double fraction;
};
Location location(double position, int count) {
    const double p = std::clamp(position, 0., double(count - 1));
    const int first = int(p);
    return {first, std::min(first + 1, count - 1), p - first};
}
template <class T>
double pixel(const T* data, int rowStride, int pixelStride, Location x, Location y) {
    auto row = [&](int v) {
        return std::lerp(double(data[v * rowStride + x.first * pixelStride]),
                         double(data[v * rowStride + x.last * pixelStride]), x.fraction);
    };
    return std::lerp(row(y.first), row(y.last), y.fraction);
}
struct Fit {
    int width, height;
    double scale, left, top;
};
void fillInput(CVPixelBufferRef input, const Fit& fit, const std::vector<uint8_t>& rgb, int w,
               int h) {
    BufferLock guard(input, 0);
    auto* buffer = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(input));
    size_t stride = CVPixelBufferGetBytesPerRow(input);
    for (int y = 0; y < fit.height; ++y) {
        Location sy = location((y + .5 - fit.top) / fit.scale - .5, h);
        for (int x = 0; x < fit.width; ++x) {
            Location sx = location((x + .5 - fit.left) / fit.scale - .5, w);
            auto* bgra = buffer + size_t(y) * stride + x * 4;
            for (int c = 0; c < 3; ++c)
                bgra[2 - c] = uint8_t(std::lround(pixel(rgb.data() + c, w * 3, 3, sx, sy)));
            bgra[3] = 255;
        }
    }
}
std::vector<uint16_t> restore(CVPixelBufferRef output, const Fit& fit, int w, int h) {
    if (!output ||
        CVPixelBufferGetPixelFormatType(output) != kCVPixelFormatType_OneComponent16Half ||
        CVPixelBufferGetWidth(output) != size_t(fit.width) ||
        CVPixelBufferGetHeight(output) != size_t(fit.height))
        throw std::invalid_argument(
            "Expected a grayscale Float16 depth output at input resolution.");
    std::vector<float> depth(size_t(fit.width) * fit.height);
    {
        BufferLock guard(output, kCVPixelBufferLock_ReadOnly);
        const auto* bytes = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(output));
        for (int y = 0; y < fit.height; ++y) {
            const auto* row = reinterpret_cast<const _Float16*>(
                bytes + size_t(y) * CVPixelBufferGetBytesPerRow(output));
            for (int x = 0; x < fit.width; ++x) {
                const float value = row[x];
                if (!std::isfinite(value))
                    throw std::runtime_error("Depth model produced a nonfinite estimate.");
                depth[y * fit.width + x] = value;
            }
        }
    }
    std::vector<Location> cols(w), rows(h);
    for (int x = 0; x < w; ++x)
        cols[x] = location((x + .5) * fit.scale + fit.left - .5, fit.width);
    for (int y = 0; y < h; ++y)
        rows[y] = location((y + .5) * fit.scale + fit.top - .5, fit.height);
    auto sample = [&](int x, int y) { return pixel(depth.data(), fit.width, 1, cols[x], rows[y]); };
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double value = sample(x, y);
            low = std::min(low, value);
            high = std::max(high, value);
        }
    if (high <= low)
        throw std::runtime_error("Depth estimate has no measurable range in the source crop.");
    std::vector<uint16_t> gray(size_t(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            gray[size_t(y) * w + x] =
                uint16_t(std::lround(65535. * (sample(x, y) - low) / (high - low)));
    return gray;
}
void saveDepth(const fs::path& out, const std::vector<uint16_t>& gray, int w, int h) {
    CF<CGDataProviderRef> pixels(CGDataProviderCreateWithData(
        nullptr, gray.data(), gray.size() * sizeof(uint16_t), nullptr));
    CF<CGColorSpaceRef> color(CGColorSpaceCreateWithName(kCGColorSpaceLinearGray));
    CF<CGImageRef> image(
        CGImageCreate(w, h, 16, 16, w * sizeof(uint16_t), color.get(),
                      kCGBitmapByteOrder16Host | static_cast<CGBitmapInfo>(kCGImageAlphaNone),
                      pixels.get(), nullptr, false, kCGRenderingIntentDefault));
    if (!image)
        throw std::runtime_error("Could not encode the 16-bit depth image.");
    fs::create_directories(out.parent_path());
    auto stage = out.string() + ".XXXXXX";
    int fd = mkstemp(stage.data());
    if (fd < 0)
        throw std::runtime_error("Could not stage the depth image beside the output.");
    close(fd);
    try {
        CF<CGImageDestinationRef> dest(CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)fileURL(stage), CFSTR("public.png"), 1, nullptr));
        if (!dest)
            throw std::runtime_error("Could not open the staged depth PNG.");
        CGImageDestinationAddImage(dest.get(), image.get(), nullptr);
        if (!CGImageDestinationFinalize(dest.get()))
            throw std::runtime_error("Could not write the depth PNG.");
        forge::renameReplacing(stage, out);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}
} // namespace

nlohmann::json generateReferenceDepth(const std::string& sourceImage, const std::string& outPNG,
                                      const std::string& modelPath) {
    @autoreleasepool {
        if (sourceImage.empty() || outPNG.empty())
            throw std::invalid_argument("A source image and a separate output PNG are required.");
        const fs::path input = fs::absolute(sourceImage).lexically_normal();
        const fs::path out = fs::absolute(outPNG).lexically_normal();
        if (input == out || (fs::exists(out) && fs::equivalent(input, out)))
            throw std::invalid_argument("Choose a depth output separate from the source image.");
        const fs::path path = modelPath.empty()
                                  ? fs::path(NSHomeDirectory().fileSystemRepresentation) /
                                        "Library/Application Support/Forge "
                                        "Ultimate/Models/DepthAnythingV2SmallF16.mlmodelc"
                                  : fs::absolute(modelPath);
        if (!fs::exists(path))
            throw std::invalid_argument(
                "Install DepthAnythingV2SmallF16.mlmodelc or supply a local model path.");
        if (path.extension() != ".mlmodelc" && path.extension() != ".mlpackage")
            throw std::invalid_argument(
                "Supply a compiled Depth Anything V2 Small model or its .mlpackage.");
        // Protect multi-file models against an output accidentally placed inside their package.
        const auto within = fs::weakly_canonical(out).lexically_relative(fs::canonical(path));
        if (!within.empty() && *within.begin() != "..")
            throw std::invalid_argument("Choose a depth image outside the model package.");
        NSError* error = nil;
        NSURL* url = fileURL(path);
        TemporaryModel compiled;
        if (path.extension() == ".mlpackage") {
            compiled.url = [MLModel compileModelAtURL:url error:&error];
            if (!compiled.url)
                fail("Could not compile the depth model", error);
            url = compiled.url;
        }
        MLModel* model = [MLModel modelWithContentsOfURL:url
                                           configuration:[MLModelConfiguration new]
                                                   error:&error];
        if (!model)
            fail("Could not load the depth model", error);
        auto ins = model.modelDescription.inputDescriptionsByName;
        auto outs = model.modelDescription.outputDescriptionsByName;
        auto imageSpec = ins[@"image"].imageConstraint;
        auto depthSpec = outs[@"depth"].imageConstraint;
        if (ins.count != 1 || outs.count != 1 ||
            imageSpec.pixelFormatType != kCVPixelFormatType_32BGRA ||
            depthSpec.pixelFormatType != kCVPixelFormatType_OneComponent16Half ||
            imageSpec.pixelsWide != 518 || imageSpec.pixelsHigh != 392 ||
            depthSpec.pixelsWide != 518 || depthSpec.pixelsHigh != 392)
            throw std::invalid_argument(
                "Expected DepthAnythingV2SmallF16 with 518 x 392 RGB image and Float16 depth.");
        int width = 0, height = 0;
        auto rgb = loadReferenceRGB(input.string(), width, height);
        const double scale = std::min(518. / width, 392. / height);
        Fit fit{518, 392, scale, (518 - width * scale) / 2, (392 - height * scale) / 2};
        CVPixelBufferRef raw = nullptr;
        if (CVPixelBufferCreate(nullptr, fit.width, fit.height, kCVPixelFormatType_32BGRA, nullptr,
                                &raw) != kCVReturnSuccess)
            throw std::runtime_error("Could not allocate the depth model input.");
        CF<CVPixelBufferRef> buffer(raw);
        fillInput(buffer.get(), fit, rgb, width, height);
        MLDictionaryFeatureProvider* features =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"image" : [MLFeatureValue featureValueWithPixelBuffer:buffer.get()]
            }
                                                              error:&error];
        if (!features)
            fail("Could not prepare depth input", error);
        id<MLFeatureProvider> prediction = [model predictionFromFeatures:features error:&error];
        if (!prediction)
            fail("Depth inference failed", error);
        auto gray =
            restore([prediction featureValueForName:@"depth"].imageBufferValue, fit, width, height);
        saveDepth(out, gray, width, height);
        return {{"ok", true},
                {"schema", "forge.reference-depth/1"},
                {"source_image", input.string()},
                {"depth_image", out.string()},
                {"model", path.string()},
                {"width", width},
                {"height", height},
                {"model_width", fit.width},
                {"model_height", fit.height},
                {"backend", "coreml"},
                {"provenance", "estimated"},
                {"encoding", "relative"},
                {"near", "bright"},
                {"bit_depth", 16}};
    }
}
} // namespace forge
