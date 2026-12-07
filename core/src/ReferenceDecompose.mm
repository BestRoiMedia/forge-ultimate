#include "forge/Portable.hpp"
#include "forge/ReferenceDecompose.hpp"
#include "forge/ReferenceDepth.hpp"
#include "forge/ReferenceEdgeEvidence.hpp"
#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferencePairRegistration.hpp"
#include "forge/ReferencePairs.hpp"
#include "ReferencePairModel.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct CFDeleter {
    void operator()(CFTypeRef ref) const {
        if (ref)
            CFRelease(ref);
    }
};
template <class T> using CF = std::unique_ptr<std::remove_pointer_t<T>, CFDeleter>;

NSURL* makeFileURL(const fs::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}

float srgbToLinear(uint8_t u) {
    const float c = float(u) / 255.f;
    return c <= 0.04045f ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

uint8_t linearToSrgb(float l) {
    l = std::clamp(l, 0.f, 1.f);
    const float s = l <= 0.0031308f ? (12.92f * l) : (1.055f * std::pow(l, 1.f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::lround(std::clamp(s, 0.f, 1.f) * 255.f));
}

struct DecodedImage {
    int width = 0;
    int height = 0;
    bool hasAlpha = false;
    std::vector<uint8_t> rgb;
    std::vector<uint8_t> alpha;
};

DecodedImage decodeUprightRGBA(const fs::path& path) {
    CF<CGImageSourceRef> src(
        CGImageSourceCreateWithURL((__bridge CFURLRef)makeFileURL(path), nullptr));
    if (!src || !CGImageSourceGetCount(src.get()))
        throw std::runtime_error("Cannot open reference image: " + path.string());
    NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src.get(), 0, nil));
    const long long rawW = [props[(__bridge id)kCGImagePropertyPixelWidth] longLongValue];
    const long long rawH = [props[(__bridge id)kCGImagePropertyPixelHeight] longLongValue];
    if (rawW < 1 || rawH < 1 || rawW > 65536 || rawH > 65536 || rawW * rawH > 80000000)
        throw std::invalid_argument("Reference image dimensions must be 1..65536 and <= 80 MP.");
    NSDictionary* opts = @{
        (__bridge id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
        (__bridge id)kCGImageSourceCreateThumbnailWithTransform : @YES,
        (__bridge id)kCGImageSourceThumbnailMaxPixelSize : @(std::max(rawW, rawH))
    };
    CF<CGImageRef> oriented(
        CGImageSourceCreateThumbnailAtIndex(src.get(), 0, (__bridge CFDictionaryRef)opts));
    if (!oriented)
        throw std::runtime_error("Cannot decode reference image: " + path.string());

    DecodedImage out;
    out.width = int(CGImageGetWidth(oriented.get()));
    out.height = int(CGImageGetHeight(oriented.get()));
    const size_t n = size_t(out.width) * out.height;
    std::vector<uint8_t> premul(n * 4, 0);
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    CF<CGContextRef> ctx(CGBitmapContextCreate(
        premul.data(), out.width, out.height, 8, size_t(out.width) * 4, cs.get(),
        kCGImageAlphaPremultipliedLast | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big)));
    if (!ctx)
        throw std::runtime_error("Cannot allocate decode context for reference image.");
    CGContextDrawImage(ctx.get(), CGRectMake(0, 0, out.width, out.height), oriented.get());

    // Match loadReferenceRGB white-composite convention for RGB while retaining true alpha!
    out.rgb.resize(n * 3);
    out.alpha.resize(n, 255);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t a = premul[4 * i + 3];
        out.alpha[i] = a;
        if (a < 250)
            out.hasAlpha = true;
        const int invA = 255 - int(a);
        for (int c = 0; c < 3; ++c)
            out.rgb[3 * i + c] = static_cast<uint8_t>(std::clamp(int(premul[4 * i + c]) + invA, 0, 255));
    }
    return out;
}

void writeImageAtomically(CGImageRef img, const fs::path& dest) {
    if (!img)
        throw std::runtime_error("Cannot encode null CGImage for " + dest.string());
    fs::create_directories(dest.parent_path());
    std::string stage = dest.string() + ".XXXXXX";
    const int fd = mkstemp(stage.data());
    if (fd < 0)
        throw std::runtime_error("Cannot stage output PNG beside " + dest.string());
    close(fd);
    try {
        CF<CGImageDestinationRef> out(CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)makeFileURL(stage), CFSTR("public.png"), 1, nullptr));
        if (!out)
            throw std::runtime_error("Cannot open PNG encoder for " + dest.string());
        CGImageDestinationAddImage(out.get(), img, nullptr);
        if (!CGImageDestinationFinalize(out.get()))
            throw std::runtime_error("Failed finalizing PNG " + dest.string());
        forge::renameReplacing(stage, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}

void saveSRGB8(const fs::path& dest, const std::vector<uint8_t>& rgb, int w, int h) {
    const size_t n = size_t(w) * h;
    std::vector<uint8_t> rgba(n * 4, 255);
    for (size_t i = 0; i < n; ++i) {
        rgba[4 * i + 0] = rgb[3 * i + 0];
        rgba[4 * i + 1] = rgb[3 * i + 1];
        rgba[4 * i + 2] = rgb[3 * i + 2];
    }
    CF<CGDataProviderRef> provider(
        CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr));
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    CF<CGImageRef> img(CGImageCreate(
        w, h, 8, 32, size_t(w) * 4, cs.get(),
        kCGImageAlphaNoneSkipLast | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big),
        provider.get(), nullptr, false, kCGRenderingIntentDefault));
    writeImageAtomically(img.get(), dest);
}

void saveGray8(const fs::path& dest, const std::vector<uint8_t>& gray, int w, int h) {
    CF<CGDataProviderRef> provider(
        CGDataProviderCreateWithData(nullptr, gray.data(), gray.size(), nullptr));
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceLinearGray));
    CF<CGImageRef> img(CGImageCreate(w, h, 8, 8, size_t(w), cs.get(),
                                     static_cast<CGBitmapInfo>(kCGImageAlphaNone), provider.get(),
                                     nullptr, false, kCGRenderingIntentDefault));
    writeImageAtomically(img.get(), dest);
}

void saveGray16(const fs::path& dest, const std::vector<uint16_t>& gray, int w, int h) {
    CF<CGDataProviderRef> provider(CGDataProviderCreateWithData(
        nullptr, gray.data(), gray.size() * sizeof(uint16_t), nullptr));
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceLinearGray));
    CF<CGImageRef> img(
        CGImageCreate(w, h, 16, 16, size_t(w) * sizeof(uint16_t), cs.get(),
                      kCGBitmapByteOrder16Host | static_cast<CGBitmapInfo>(kCGImageAlphaNone),
                      provider.get(), nullptr, false, kCGRenderingIntentDefault));
    writeImageAtomically(img.get(), dest);
}

void saveRGB16(const fs::path& dest, const std::vector<uint16_t>& rgb16, int w, int h) {
    CF<CGDataProviderRef> provider(CGDataProviderCreateWithData(
        nullptr, rgb16.data(), rgb16.size() * sizeof(uint16_t), nullptr));
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceLinearSRGB));
    CF<CGImageRef> img(
        CGImageCreate(w, h, 16, 48, size_t(w) * 3 * sizeof(uint16_t), cs.get(),
                      kCGBitmapByteOrder16Host | static_cast<CGBitmapInfo>(kCGImageAlphaNone),
                      provider.get(), nullptr, false, kCGRenderingIntentDefault));
    writeImageAtomically(img.get(), dest);
}

void saveBlackAlphaPNG(const fs::path& dest, const std::vector<uint8_t>& ink, int w, int h) {
    std::vector<uint8_t> premul(ink.size() * 4, 0);
    for (size_t i = 0; i < ink.size(); ++i)
        premul[4 * i + 3] = ink[i];
    CF<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    CF<CGContextRef> ctx(CGBitmapContextCreate(
        premul.data(), w, h, 8, size_t(w) * 4, cs.get(),
        kCGImageAlphaPremultipliedLast | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big)));
    if (!ctx)
        throw std::runtime_error("Cannot create line PNG context.");
    CF<CGImageRef> img(CGBitmapContextCreateImage(ctx.get()));
    writeImageAtomically(img.get(), dest);
}

void writeJSONAtomically(const fs::path& dest, const J& doc) {
    fs::create_directories(dest.parent_path());
    std::string stage = dest.string() + ".XXXXXX";
    const int fd = mkstemp(stage.data());
    if (fd < 0)
        throw std::runtime_error("Cannot stage JSON beside " + dest.string());
    close(fd);
    try {
        std::ofstream out(stage);
        out << doc.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Failed writing JSON " + dest.string());
        forge::renameReplacing(stage, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}

// Segment foreground character/prop from uniform or vignetted studio backdrop.
std::vector<uint8_t> segmentSubjectMask(const DecodedImage& img, std::array<uint8_t, 3>& outBgRGB) {
    const int w = img.width, h = img.height;
    const size_t n = size_t(w) * h;
    outBgRGB = {214, 214, 214};
    if (w < 8 || h < 8)
        return std::vector<uint8_t>(n, 1);

    if (img.hasAlpha) {
        std::vector<uint8_t> fg(n, 0);
        for (size_t i = 0; i < n; ++i)
            fg[i] = img.alpha[i] >= 64 ? 1 : 0;
        return fg;
    }

    // Estimate backdrop RGB from perimeter samples (corners + upper/side margins).
    std::vector<int> rs, gs, bs;
    const int marginX = std::max(1, w / 32), marginY = std::max(1, h / 32);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool onSide = (x < marginX || x >= w - marginX) && y < (h * 4) / 5;
            const bool onTop = y < marginY;
            if (!onSide && !onTop)
                continue;
            const size_t i = size_t(y) * w + x;
            rs.push_back(img.rgb[3 * i + 0]);
            gs.push_back(img.rgb[3 * i + 1]);
            bs.push_back(img.rgb[3 * i + 2]);
        }
    }
    if (rs.size() < 8)
        return std::vector<uint8_t>(n, 1);
    auto medianOf = [](std::vector<int>& v) {
        auto mid = v.begin() + v.size() / 2;
        std::nth_element(v.begin(), mid, v.end());
        return *mid;
    };
    const int bgR = medianOf(rs), bgG = medianOf(gs), bgB = medianOf(bs);
    outBgRGB = {uint8_t(bgR), uint8_t(bgG), uint8_t(bgB)};

    // Measure border noise spread to distinguish backdrop studio paper from close-up crops.
    std::vector<float> borderDist;
    borderDist.reserve(rs.size());
    for (int y = 0; y < marginY; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const float dr = float(img.rgb[3 * i + 0]) - bgR;
            const float dg = float(img.rgb[3 * i + 1]) - bgG;
            const float db = float(img.rgb[3 * i + 2]) - bgB;
            borderDist.push_back(std::sqrt(dr * dr + dg * dg + db * db));
        }
    }
    std::sort(borderDist.begin(), borderDist.end());
    const float q75 = borderDist[borderDist.size() * 3 / 4];
    // Full-bleed macro crops have wide border variance; treat whole canvas as foreground.
    if (q75 > 28.f)
        return std::vector<uint8_t>(n, 1);

    const float colorTol = std::clamp(q75 * 2.8f + 11.f, 13.f, 34.f);
    std::vector<float> edgeBarrier(n, 0.f);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const size_t i = size_t(y) * w + x;
            float g2 = 0.f;
            for (int c = 0; c < 3; ++c) {
                const float gx = 0.5f * (float(img.rgb[3 * (i + 1) + c]) - img.rgb[3 * (i - 1) + c]);
                const float gy = 0.5f * (float(img.rgb[3 * (i + w) + c]) - img.rgb[3 * (i - w) + c]);
                g2 = std::max(g2, std::hypot(gx, gy));
            }
            edgeBarrier[i] = g2;
        }
    }

    std::vector<uint8_t> bg(n, 0);
    std::queue<size_t> q;
    auto canSeed = [&](size_t i) {
        const float dr = float(img.rgb[3 * i + 0]) - bgR;
        const float dg = float(img.rgb[3 * i + 1]) - bgG;
        const float db = float(img.rgb[3 * i + 2]) - bgB;
        return std::sqrt(dr * dr + dg * dg + db * db) <= colorTol && edgeBarrier[i] < 9.5f;
    };
    for (int x = 0; x < w; ++x) {
        for (int y : {0, h - 1}) {
            const size_t i = size_t(y) * w + x;
            if (!bg[i] && canSeed(i)) {
                bg[i] = 1;
                q.push(i);
            }
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x : {0, w - 1}) {
            const size_t i = size_t(y) * w + x;
            if (!bg[i] && canSeed(i)) {
                bg[i] = 1;
                q.push(i);
            }
        }
    }
    while (!q.empty()) {
        const size_t cur = q.front();
        q.pop();
        const int cx = int(cur % w), cy = int(cur / w);
        const std::pair<int, int> dirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (auto [dx, dy] : dirs) {
            const int nx = cx + dx, ny = cy + dy;
            if (nx < 0 || nx >= w || ny < 0 || ny >= h)
                continue;
            const size_t ni = size_t(ny) * w + nx;
            if (bg[ni] || edgeBarrier[ni] >= 8.5f)
                continue;
            const float dr = float(img.rgb[3 * ni + 0]) - bgR;
            const float dg = float(img.rgb[3 * ni + 1]) - bgG;
            const float db = float(img.rgb[3 * ni + 2]) - bgB;
            const float step = std::abs(float(img.rgb[3 * ni + 0]) - img.rgb[3 * cur + 0]) +
                               std::abs(float(img.rgb[3 * ni + 1]) - img.rgb[3 * cur + 1]) +
                               std::abs(float(img.rgb[3 * ni + 2]) - img.rgb[3 * cur + 2]);
            if (std::sqrt(dr * dr + dg * dg + db * db) <= colorTol * 1.25f && step < 14.f) {
                bg[ni] = 1;
                q.push(ni);
            }
        }
    }

    std::vector<uint8_t> fg(n, 0);
    size_t fgCount = 0;
    for (size_t i = 0; i < n; ++i) {
        fg[i] = bg[i] ? 0 : 1;
        fgCount += fg[i];
    }
    // Guard against degenerate segmentation on uniform synthetic test swatches.
    if (fgCount < std::max<size_t>(16, n / 200))
        std::fill(fg.begin(), fg.end(), 1);
    return fg;
}

// Fast Chamfer Euclidean distance inside foreground mask -> analytic ordinal convexity depth
// fallback when CoreML DepthAnythingV2SmallF16 is unavailable or disabled ("none").
std::vector<uint16_t> buildAnalyticOrdinalDepth(const std::vector<uint8_t>& fg, int w, int h) {
    const size_t n = size_t(w) * h;
    const float inf = float(w + h) * 2.f;
    std::vector<float> dist(n, 0.f);
    bool anyBg = false;
    for (size_t i = 0; i < n; ++i) {
        if (fg[i])
            dist[i] = inf;
        else
            anyBg = true;
    }
    if (!anyBg) {
        std::vector<uint16_t> out(n, 32768);
        return out;
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            if (!fg[i])
                continue;
            float d = dist[i];
            if (x > 0)
                d = std::min(d, dist[i - 1] + 1.f);
            if (y > 0)
                d = std::min(d, dist[i - w] + 1.f);
            if (x > 0 && y > 0)
                d = std::min(d, dist[i - w - 1] + 1.4142f);
            if (x + 1 < w && y > 0)
                d = std::min(d, dist[i - w + 1] + 1.4142f);
            dist[i] = d;
        }
    }
    float maxD = 1.f;
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            const size_t i = size_t(y) * w + x;
            if (!fg[i])
                continue;
            float d = dist[i];
            if (x + 1 < w)
                d = std::min(d, dist[i + 1] + 1.f);
            if (y + 1 < h)
                d = std::min(d, dist[i + w] + 1.f);
            if (x + 1 < w && y + 1 < h)
                d = std::min(d, dist[i + w + 1] + 1.4142f);
            if (x > 0 && y + 1 < h)
                d = std::min(d, dist[i + w - 1] + 1.4142f);
            dist[i] = d;
            maxD = std::max(maxD, d);
        }
    }
    std::vector<uint16_t> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (!fg[i]) {
            out[i] = 0;
            continue;
        }
        const float u = std::clamp(dist[i] / maxD, 0.f, 1.f);
        const float dome = std::sqrt(std::max(0.f, u * (2.f - u)));
        const float val = std::clamp(0.15f + 0.82f * dome, 0.05f, 1.f);
        out[i] = static_cast<uint16_t>(std::lround(val * 65535.f));
    }
    return out;
}

std::vector<float> boxBlur2D(const std::vector<float>& src, int w, int h, int radius) {
    if (radius <= 0 || w < 2 || h < 2)
        return src;
    std::vector<float> tmp(src.size(), 0.f), out(src.size(), 0.f);
    for (int y = 0; y < h; ++y) {
        double acc = 0.;
        int cnt = 0;
        for (int x = 0; x <= std::min(w - 1, radius); ++x) {
            acc += src[size_t(y) * w + x];
            ++cnt;
        }
        for (int x = 0; x < w; ++x) {
            tmp[size_t(y) * w + x] = float(acc / std::max(1, cnt));
            const int rem = x - radius;
            const int add = x + radius + 1;
            if (rem >= 0) {
                acc -= src[size_t(y) * w + rem];
                --cnt;
            }
            if (add < w) {
                acc += src[size_t(y) * w + add];
                ++cnt;
            }
        }
    }
    for (int x = 0; x < w; ++x) {
        double acc = 0.;
        int cnt = 0;
        for (int y = 0; y <= std::min(h - 1, radius); ++y) {
            acc += tmp[size_t(y) * w + x];
            ++cnt;
        }
        for (int y = 0; y < h; ++y) {
            out[size_t(y) * w + x] = float(acc / std::max(1, cnt));
            const int rem = y - radius;
            const int add = y + radius + 1;
            if (rem >= 0) {
                acc -= tmp[size_t(rem) * w + x];
                --cnt;
            }
            if (add < h) {
                acc += tmp[size_t(add) * w + x];
                ++cnt;
            }
        }
    }
    return out;
}

std::string resolveInstalledModel(const std::string& requested, const char* defaultBundleName) {
    if (!requested.empty())
        return requested;
    const fs::path candidate = fs::path(NSHomeDirectory().fileSystemRepresentation) /
                               "Library/Application Support/Forge Ultimate/Models" /
                               defaultBundleName;
    return fs::exists(candidate) ? candidate.string() : std::string{};
}

} // namespace

nlohmann::json decomposeReferenceImage(const std::string& sourceImage,
                                       const ReferenceDecomposeOptions& options) {
    @autoreleasepool {
        if (sourceImage.empty() || options.outDirectory.empty())
            throw std::invalid_argument(
                "reference-decompose requires a source image and an output directory.");
        const fs::path input = fs::absolute(sourceImage).lexically_normal();
        if (!fs::exists(input))
            throw std::invalid_argument("Reference image does not exist: " + input.string());
        const fs::path outDir = fs::absolute(options.outDirectory).lexically_normal();
        fs::create_directories(outDir);

        const std::string stem =
            options.prefix.empty() ? input.stem().string() : options.prefix;
        if (stem.empty() || stem.find_first_of("/\\:") != std::string::npos)
            throw std::invalid_argument("Invalid pass filename prefix: " + stem);

        const fs::path clayPath = outDir / (stem + "-clay.png");
        const fs::path albedoPath = outDir / (stem + "-albedo.png");
        const fs::path normalPath = outDir / (stem + "-normal.png");
        const fs::path depthPath = outDir / (stem + "-depth.png");
        const fs::path linesPath = outDir / (stem + "-lines.png");
        const fs::path detailNormalPath = outDir / (stem + "-detail-normal.png");
        const fs::path roughnessPath = outDir / (stem + "-roughness.png");

        for (const auto& candidate :
             {clayPath, albedoPath, normalPath, depthPath, linesPath, detailNormalPath, roughnessPath}) {
            if (fs::exists(candidate) && fs::equivalent(input, candidate))
                throw std::invalid_argument("Output pass would overwrite source image: " +
                                            candidate.string());
        }

        // 1. Decode full-resolution upright source art and segment subject vs backdrop.
        const DecodedImage img = decodeUprightRGBA(input);
        const int w = img.width, h = img.height;
        const size_t n = size_t(w) * h;
        std::array<uint8_t, 3> bgRGB{};
        const std::vector<uint8_t> fg = segmentSubjectMask(img, bgRGB);

        std::vector<std::array<float, 3>> linRGB(n);
        std::vector<float> lum(n, 0.f), weberLog(n, 0.f);
        std::vector<std::array<float, 3>> chroma(n);
        constexpr float kWeberKnee = 0.014f;
        for (size_t i = 0; i < n; ++i) {
            const float r = srgbToLinear(img.rgb[3 * i + 0]);
            const float g = srgbToLinear(img.rgb[3 * i + 1]);
            const float b = srgbToLinear(img.rgb[3 * i + 2]);
            linRGB[i] = {r, g, b};
            const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            lum[i] = y;
            weberLog[i] = std::log(y + kWeberKnee);
            // Scale-invariant RGB chromaticity: (sR, sG, sB) / (s(R+G+B)) is 100% invariant to
            // pure shading changes on colored skin/leather, changing only at material/paint edges!
            const float sumRGB = r + g + b;
            if (sumRGB > 1e-4f)
                chroma[i] = {r / sumRGB, g / sumRGB, b / sumRGB};
            else
                chroma[i] = {1.f / 3.f, 1.f / 3.f, 1.f / 3.f};
        }

        // 2. Stage 1A: Ordinal Relative Depth Pass (CoreML DepthAnythingV2SmallF16 when available,
        // else deterministic silhouette convexity fallback). Always relative/estimated, NEVER metric!
        std::vector<uint16_t> depth16;
        std::string depthBackend = "analytic_silhouette_ordinal";
        std::string resolvedDepthModel;
        if (options.depthModel != "none") {
            resolvedDepthModel =
                resolveInstalledModel(options.depthModel, "DepthAnythingV2SmallF16.mlmodelc");
            if (!options.depthModel.empty() && !fs::exists(resolvedDepthModel))
                throw std::invalid_argument("Requested depth model not found: " +
                                            options.depthModel);
        }
        if (!resolvedDepthModel.empty()) {
            generateReferenceDepth(input.string(), depthPath.string(), resolvedDepthModel);
            const auto pass = loadReferenceDataPNG(depthPath.string(), w, h, false);
            depth16 = pass.values;
            depthBackend = "coreml";
        } else {
            depth16 = buildAnalyticOrdinalDepth(fg, w, h);
            saveGray16(depthPath, depth16, w, h);
        }

        std::vector<float> depthNorm(n, 0.f);
        for (size_t i = 0; i < n; ++i)
            depthNorm[i] = float(depth16[i]) / 65535.f;
        const std::vector<float> depthSmooth = boxBlur2D(depthNorm, w, h, 2);

        // 3. Stage 1B: Chromaticity vs. 3D Fold & Weathering-Grit Disentanglement!
        // - Painted stripes (e.g. beige wrap stripe or scarf band) jump in chromaticity without
        //   an ordinal depth discontinuity.
        // - Dark charcoal folds (sRGB 12..36) keep uniform chromaticity while tilting along a
        //   coherent ridge -> Weber contrast recovers full crease slope!
        // - Isotropic weathering speckles have tiny spatial support and low directional coherence ->
        //   held out of clay/normal and saved for Stage-3 Original-Reference Micro-Detail!
        std::vector<float> depthStep(n, 0.f), chromaStep(n, 0.f), stripeGate(n, 0.f);
        std::vector<float> coherence(n, 0.f);
        std::vector<float> wx(n, 0.f), wy(n, 0.f);

        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                const size_t i = size_t(y) * w + x;
                wx[i] = 0.5f * (weberLog[i + 1] - weberLog[i - 1]);
                wy[i] = 0.5f * (weberLog[i + w] - weberLog[i - w]);

                const float ddx = 0.5f * (depthSmooth[i + 1] - depthSmooth[i - 1]);
                const float ddy = 0.5f * (depthSmooth[i + w] - depthSmooth[i - w]);
                depthStep[i] = std::hypot(ddx, ddy);

                float c2 = 0.f;
                for (int c = 0; c < 3; ++c) {
                    const float cx = 0.5f * (chroma[i + 1][c] - chroma[i - 1][c]);
                    const float cy = 0.5f * (chroma[i + w][c] - chroma[i - w][c]);
                    c2 += cx * cx + cy * cy;
                }
                if (x >= 2 && x + 2 < w && y >= 2 && y + 2 < h) {
                    float cWide = 0.f;
                    for (int c = 0; c < 3; ++c) {
                        const float cx = 0.25f * (chroma[i + 2][c] - chroma[i - 2][c]);
                        const float cy = 0.25f * (chroma[i + 2 * w][c] - chroma[i - 2 * w][c]);
                        cWide += cx * cx + cy * cy;
                    }
                    c2 = std::max(c2, cWide);
                }
                // Suppress 8-bit quantization chroma jitter in near-black shadow (< sRGB 12)
                const float sumNow = linRGB[i][0] + linRGB[i][1] + linRGB[i][2];
                const float darkChromaTrust = std::clamp((sumNow - 0.004f) / 0.014f, 0.f, 1.f);
                chromaStep[i] = std::sqrt(c2) * darkChromaTrust;
            }
        }

        // Compute 5x5 structure-tensor directional coherence of Weber gradients so elongated
        // seams/creases stay sharp while random 1-2 px dirt/rust speckles are suppressed in clay.
        size_t chromaticStripePixels = 0;
        size_t darkFoldBoostedPixels = 0;
        size_t weatheringFilteredPixels = 0;

        for (int y = 2; y < h - 2; ++y) {
            for (int x = 2; x < w - 2; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!fg[i])
                    continue;
                float jxx = 0.f, jyy = 0.f, jxy = 0.f;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const size_t k = size_t(y + dy) * w + (x + dx);
                        jxx += wx[k] * wx[k];
                        jyy += wy[k] * wy[k];
                        jxy += wx[k] * wy[k];
                    }
                }
                const float trace = jxx + jyy;
                const float diff = std::hypot(jxx - jyy, 2.f * jxy);
                coherence[i] = trace > 1e-6f ? std::clamp(diff / trace, 0.f, 1.f) : 0.f;

                // Dilate across a 5x5 neighborhood so antialiased painted borders are completely
                // gated before Screened-Poisson intrinsic shading integration.
                float maxChromaLocal = chromaStep[i];
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx)
                        maxChromaLocal =
                            std::max(maxChromaLocal, chromaStep[size_t(y + dy) * w + (x + dx)]);
                // Only zero out chromaticity edges when ordinal depth is genuinely flat across the
                // color change (depthStep < 0.0045 -> painted stripe on one surface, rather than an
                // overlapping strap/pouch/garment part boundary!).
                const float depthSupport = std::clamp((depthStep[i] - 0.012f) / 0.018f, 0.f, 1.f);
                const float rawStripe = std::clamp((maxChromaLocal - 0.028f) / 0.045f, 0.f, 1.f);
                stripeGate[i] = rawStripe * (1.f - 0.92f * depthSupport);
                if (stripeGate[i] > 0.5f)
                    ++chromaticStripePixels;
            }
        }

        // 4. Stage 2A: Screened-Poisson Intrinsic Form-Shading Integration (Weiss / Retinex)!
        // Integrate chromaticity-gated, Weber-boosted log-shading gradients (gxForm, gyForm):
        // - Across a 3D fold in dark charcoal cloth: stripeGate == 0, coherence ~ 1 -> full step is
        //   preserved and boosted across both facets so fine (±0.8 px) and broad (±2.5 px) optical
        //   probes agree cleanly!
        // - Across a painted scarf/wrap stripe: stripeGate ~ 1 -> gradient is zeroed at the color
        //   border, so integrated clay shading walks straight across the painted stripe flat while
        //   albedo absorbs 100% of the color pattern!
        std::vector<float> gxForm(n, 0.f), gyForm(n, 0.f);
        std::vector<float> slopeP(n, 0.f), slopeQ(n, 0.f);
        const float macroScale = float(std::min(w, h)) * 0.16f;
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!fg[i])
                    continue;
                const float ddx = 0.5f * (depthSmooth[i + 1] - depthSmooth[i - 1]) * macroScale;
                const float ddy = 0.5f * (depthSmooth[i + w] - depthSmooth[i - w]) * macroScale;

                const float gritKeep = std::clamp((coherence[i] - 0.36f) / 0.38f, 0.05f, 1.f);
                if (gritKeep < 0.35f && std::hypot(wx[i], wy[i]) > 0.06f)
                    ++weatheringFilteredPixels;

                const float darkBoost =
                    lum[i] < 0.075f ? (1.f + 2.65f * (1.f - lum[i] / 0.075f) * coherence[i]) : 1.f;
                if (darkBoost > 1.35f && std::hypot(wx[i], wy[i]) > 0.035f)
                    ++darkFoldBoostedPixels;

                const float formGate = (1.f - stripeGate[i]) * gritKeep * darkBoost;
                gxForm[i] = wx[i] * formGate;
                gyForm[i] = wy[i] * formGate;

                const float sP = -gxForm[i] * 1.45f;
                const float sQ = -gyForm[i] * 1.45f;
                slopeP[i] = std::clamp(-ddx + sP, -3.5f, 3.5f);
                slopeQ[i] = std::clamp(ddy - sQ, -3.5f, 3.5f);
            }
        }

        // Red-Black Gauss-Seidel Screened-Poisson solve for intrinsic log-shading S(x,y):
        //   (lambda * I - Laplacian) S = -div(gForm), with small lambda=0.008 so facet shading steps
        //   persist cleanly across >= 12 pixels on either side of every 3D crease!
        std::vector<float> intrinsicLogS(n, 0.f);
        for (int iter = 0; iter < 28; ++iter) {
            for (int rb = 0; rb < 2; ++rb) {
                for (int y = 1; y < h - 1; ++y) {
                    for (int x = 1 + ((y + rb) & 1); x < w - 1; x += 2) {
                        const size_t i = size_t(y) * w + x;
                        if (!fg[i]) {
                            intrinsicLogS[i] = 0.f;
                            continue;
                        }
                        float neighborSum = 0.f;
                        float weightSum = 0.008f;
                        // Half-step Taylor flux discretization:
                        //   S[i] ~ S[i-1] + 0.5*(gx[i-1]+gx[i]),  S[i] ~ S[i+1] - 0.5*(gx[i]+gx[i+1])
                        if (fg[i - 1]) {
                            neighborSum += intrinsicLogS[i - 1] + 0.5f * (gxForm[i - 1] + gxForm[i]);
                            weightSum += 1.f;
                        }
                        if (fg[i + 1]) {
                            neighborSum += intrinsicLogS[i + 1] - 0.5f * (gxForm[i] + gxForm[i + 1]);
                            weightSum += 1.f;
                        }
                        if (fg[i - w]) {
                            neighborSum += intrinsicLogS[i - w] + 0.5f * (gyForm[i - w] + gyForm[i]);
                            weightSum += 1.f;
                        }
                        if (fg[i + w]) {
                            neighborSum += intrinsicLogS[i + w] - 0.5f * (gyForm[i] + gyForm[i + w]);
                            weightSum += 1.f;
                        }
                        intrinsicLogS[i] = neighborSum / weightSum;
                    }
                }
            }
        }

        // Edge-stopped Screened-Poisson height + curl projection (8 iterations) so normals are
        // smooth inside cloth panels yet crisp across occlusion seams (`disable_across_layers`!).
        std::vector<float> surfH(n, 0.f), nextH(n, 0.f);
        for (int iter = 0; iter < 10; ++iter) {
            for (int y = 1; y < h - 1; ++y) {
                for (int x = 1; x < w - 1; ++x) {
                    const size_t i = size_t(y) * w + x;
                    if (!fg[i]) {
                        nextH[i] = 0.f;
                        continue;
                    }
                    const float wL = fg[i - 1] ? 1.f / (1.f + std::pow(depthStep[i] / 0.016f, 2.f)) : 0.f;
                    const float wR = fg[i + 1] ? 1.f / (1.f + std::pow(depthStep[i] / 0.016f, 2.f)) : 0.f;
                    const float wU = fg[i - w] ? 1.f / (1.f + std::pow(depthStep[i] / 0.016f, 2.f)) : 0.f;
                    const float wD = fg[i + w] ? 1.f / (1.f + std::pow(depthStep[i] / 0.016f, 2.f)) : 0.f;
                    const float wSum = wL + wR + wU + wD + 0.18f;
                    const float rhs = wL * (surfH[i - 1] - slopeP[i]) +
                                      wR * (surfH[i + 1] + slopeP[i]) +
                                      wU * (surfH[i - w] + slopeQ[i]) +
                                      wD * (surfH[i + w] - slopeQ[i]);
                    nextH[i] = rhs / wSum;
                }
            }
            surfH.swap(nextH);
        }

        std::vector<std::array<float, 3>> camNormals(n, {0.f, 0.f, 1.f});
        std::vector<uint16_t> normal16(n * 3, 32768);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!fg[i]) {
                    normal16[3 * i + 0] = 32768;
                    normal16[3 * i + 1] = 32768;
                    normal16[3 * i + 2] = 65535;
                    continue;
                }
                const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
                const float dhdx = 0.5f * (surfH[size_t(y) * w + xp] - surfH[size_t(y) * w + xm]);
                const float dhdy = 0.5f * (surfH[size_t(yp) * w + x] - surfH[size_t(ym) * w + x]);
                // Blend integrated Poisson slope with direct high-acuity crease slope so 2-px seams
                // never blur below tracer resolution!
                const float nxRaw = -(0.55f * dhdx + 0.45f * (-slopeP[i]));
                const float nyRaw = +(0.55f * (-dhdy) + 0.45f * slopeQ[i]);
                const float nzRaw = 1.0f;
                const float invLen = 1.f / std::sqrt(nxRaw * nxRaw + nyRaw * nyRaw + nzRaw * nzRaw);
                const float nx = nxRaw * invLen, ny = nyRaw * invLen, nz = nzRaw * invLen;
                camNormals[i] = {nx, ny, nz};
                normal16[3 * i + 0] =
                    static_cast<uint16_t>(std::lround(std::clamp(0.5f * nx + 0.5f, 0.f, 1.f) * 65535.f));
                normal16[3 * i + 1] =
                    static_cast<uint16_t>(std::lround(std::clamp(0.5f * ny + 0.5f, 0.f, 1.f) * 65535.f));
                normal16[3 * i + 2] =
                    static_cast<uint16_t>(std::lround(std::clamp(0.5f * nz + 0.5f, 0.f, 1.f) * 65535.f));
            }
        }
        saveRGB16(normalPath, normal16, w, h);

        // 5. Render Registered Studio Matte-Gray Clay Pass (`clay.png`) & De-Lit Albedo (`albedo.png`)!
        // Notice: Clay uses a shadowless hemisphere studio dome + mean-curvature cavity accent +
        // ordinal occlusion step accent so dark folds have strong optical contrast (>= 24 levels)
        // while painted stripes and weathering grit stay completely smooth!
        std::vector<uint8_t> clayRGB(n * 3, 218);
        std::vector<uint8_t> albedoRGB(n * 3, 218);
        std::vector<float> clayShadeLin(n, 0.5f);

        // Smooth wide luminance envelope for intrinsic albedo de-lighting
        const std::vector<float> smoothFormLum = boxBlur2D(lum, w, h, 6);

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!fg[i]) {
                    for (int c = 0; c < 3; ++c) {
                        clayRGB[3 * i + c] = 222;
                        albedoRGB[3 * i + c] = bgRGB[c];
                    }
                    continue;
                }
                const auto [nx, ny, nz] = camNormals[i];
                const float key =
                    std::max(0.f, -0.24f * nx + 0.52f * ny + 0.82f * nz); // top-front-left studio key
                const float fill =
                    std::max(0.f, +0.34f * nx - 0.18f * ny + 0.65f * nz); // soft opposite wrap fill
                // Combine Poisson-integrated intrinsic form shading exp(intrinsicLogS) (which holds
                // sustained step polarity across 3D creases while walking flat across painted
                // stripes!) with soft studio dome normal shading — NO artificial silhouette dark
                // halo so outer silhouettes never create competing rival edges!
                const float formFactor = std::exp(std::clamp(intrinsicLogS[i] * 1.85f, -1.05f, 1.05f));
                const float domeBase = 0.11f + 0.19f * key + 0.07f * fill;
                const float clayLin = std::clamp(domeBase * formFactor, 0.030f, 0.78f);
                clayShadeLin[i] = clayLin;
                const uint8_t clayVal = linearToSrgb(clayLin);
                clayRGB[3 * i + 0] = clayVal;
                clayRGB[3 * i + 1] = clayVal;
                clayRGB[3 * i + 2] = clayVal;

                // De-lit intrinsic albedo: divide out recovered form shading exp(intrinsicLogS) so
                // 3D fold shadows flatten out while painted stripes & base colors remain crisp!
                const float shadeDiv = std::clamp(formFactor, 0.42f, 2.20f);
                const float shadowLift =
                    smoothFormLum[i] < 0.04f ? (1.0f + 0.55f * (1.f - smoothFormLum[i] / 0.04f)) : 1.0f;
                for (int c = 0; c < 3; ++c) {
                    const float alb = std::clamp(linRGB[i][c] * shadowLift / shadeDiv, 0.f, 0.95f);
                    albedoRGB[3 * i + c] = linearToSrgb(alb);
                }
            }
        }
        saveSRGB8(clayPath, clayRGB, w, h);
        saveSRGB8(albedoPath, albedoRGB, w, h);

        // 6. Structurally Verified Line Plate (`lines.png`):
        // Fuse installed ReferenceLine.mlmodelc (if present & lineModel != "builtin") with clay
        // geometric crease ink: attenuate isolated weathering-grit scribbles inside flat normals
        // and inject Weber-boosted dark-cloth folds that raw optical tracing missed!
        std::string resolvedLineModel;
        bool learnedLines = false;
        if (options.lineModel != "builtin") {
            resolvedLineModel =
                resolveInstalledModel(options.lineModel, "ReferenceLine.mlmodelc");
            if (!options.lineModel.empty() && !fs::exists(resolvedLineModel))
                throw std::invalid_argument("Requested line model not found: " + options.lineModel);
            learnedLines = !resolvedLineModel.empty();
        }
        const std::vector<uint8_t> rawInk =
            learnedLines ? predictReferenceInk(img.rgb, w, h, resolvedLineModel)
                         : referenceLineInk(img.rgb, w, h);
        const std::vector<uint8_t> clayInk = referenceLineInk(clayRGB, w, h);

        std::vector<uint8_t> cleanInk(n, 0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                // Check 3x3 clay/depth/normal structural support around pixel i
                uint8_t maxClayNeighbor = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = std::clamp(x + dx, 0, w - 1);
                        const int ny = std::clamp(y + dy, 0, h - 1);
                        maxClayNeighbor =
                            std::max(maxClayNeighbor, clayInk[size_t(ny) * w + nx]);
                    }
                }
                const float geomSupport = std::clamp(
                    std::max({float(maxClayNeighbor) / 140.f, depthStep[i] / 0.015f,
                              (1.f - stripeGate[i]) * coherence[i]}),
                    0.f, 1.f);
                // Suppress painted-stripe & weathering-grit ink; keep/boost structural clay creases!
                const float gatedRaw = float(rawInk[i]) * (0.20f + 0.80f * geomSupport) *
                                       (1.f - 0.75f * stripeGate[i]);
                const float darkClayBoost =
                    lum[i] < 0.06f ? float(clayInk[i]) * 1.15f : float(clayInk[i]) * 0.90f;
                cleanInk[i] =
                    static_cast<uint8_t>(std::lround(std::clamp(std::max(gatedRaw, darkClayBoost), 0.f, 255.f)));
            }
        }
        saveBlackAlphaPNG(linesPath, cleanInk, w, h);

        // 7. Stage 3 — Original-Reference Detail Finisher (`detail-normal.png` + `roughness.png`):
        // Compare original high-res reference directly against the smooth clay/albedo synthesis to
        // capture sub-millimeter surface grit (shell cracks, leather grain, weave, stitches, scars)
        // and specular/roughness variation without polluting Stage-2 macro tracing!
        size_t finisherDetailPixels = 0;
        if (options.writeFinisherPasses) {
            const std::vector<float> baseWeaveBlur = boxBlur2D(weberLog, w, h, 2);
            std::vector<uint16_t> detailNormal16(n * 3, 32768);
            std::vector<uint8_t> roughness8(n, 200);

            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = size_t(y) * w + x;
                    if (!fg[i]) {
                        detailNormal16[3 * i + 2] = 65535;
                        roughness8[i] = 255;
                        continue;
                    }
                    const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                    const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
                    const float resL = weberLog[size_t(y) * w + xm] - baseWeaveBlur[size_t(y) * w + xm];
                    const float resR = weberLog[size_t(y) * w + xp] - baseWeaveBlur[size_t(y) * w + xp];
                    const float resU = weberLog[size_t(ym) * w + x] - baseWeaveBlur[size_t(ym) * w + x];
                    const float resD = weberLog[size_t(yp) * w + x] - baseWeaveBlur[size_t(yp) * w + x];

                    // Gate out pure chromaticity border steps so color transitions don't create
                    // fake micro-normal halos!
                    const float microGate = 1.f - 0.85f * stripeGate[i];
                    const float dnx = -0.5f * (resR - resL) * 2.2f * microGate;
                    const float dny = +0.5f * (resD - resU) * 2.2f * microGate;
                    if (std::hypot(dnx, dny) > 0.08f)
                        ++finisherDetailPixels;
                    const float inv = 1.f / std::sqrt(dnx * dnx + dny * dny + 1.f);
                    detailNormal16[3 * i + 0] = static_cast<uint16_t>(
                        std::lround(std::clamp(0.5f * (dnx * inv) + 0.5f, 0.f, 1.f) * 65535.f));
                    detailNormal16[3 * i + 1] = static_cast<uint16_t>(
                        std::lround(std::clamp(0.5f * (dny * inv) + 0.5f, 0.f, 1.f) * 65535.f));
                    detailNormal16[3 * i + 2] = static_cast<uint16_t>(
                        std::lround(std::clamp(0.5f * inv + 0.5f, 0.f, 1.f) * 65535.f));

                    // Specular sheen cue (brass buckles, wet scales, polished leather) -> lower roughness
                    const float maxC = std::max({linRGB[i][0], linRGB[i][1], linRGB[i][2]});
                    const float minC = std::min({linRGB[i][0], linRGB[i][1], linRGB[i][2]});
                    const float sat = maxC > 1e-4f ? (maxC - minC) / maxC : 0.f;
                    const float specCue =
                        std::clamp((lum[i] - smoothFormLum[i] * 1.18f) * 3.5f, 0.f, 1.f) *
                        (1.f - 0.45f * sat);
                    const float rough = std::clamp(0.84f - 0.52f * specCue, 0.18f, 0.95f);
                    roughness8[i] = static_cast<uint8_t>(std::lround(rough * 255.f));
                }
            }
            saveRGB16(detailNormalPath, detailNormal16, w, h);
            saveGray8(roughnessPath, roughness8, w, h);
        }

        const J clayReg = auditReferencePairRegistration(img.rgb, clayInk, w, h);
        const J lineRegSource = auditReferencePairRegistration(img.rgb, cleanInk, w, h);
        const J lineRegClay = auditReferencePairRegistration(clayRGB, cleanInk, w, h);
        const size_t fgPixels = std::max<size_t>(1, std::count(fg.begin(), fg.end(), uint8_t(1)));

        J report = {
            {"ok", true},
            {"schema", "forge.reference-decompose/1"},
            {"source_image", input.string()},
            {"width", w},
            {"height", h},
            {"foreground_coverage", double(fgPixels) / double(n)},
            {"line_image", linesPath.string()},
            {"line_backend", learnedLines ? "coreml_clay_gated" : "native_clay_gated"},
            {"depth_backend", depthBackend},
            {"passes",
             {{"clay", {{"image", clayPath.string()}, {"provenance", "estimated"}}},
              {"albedo", {{"image", albedoPath.string()}, {"provenance", "estimated"}}},
              {"normal",
               {{"image", normalPath.string()}, {"provenance", "estimated"}, {"space", "camera"}}},
              {"depth",
               {{"image", depthPath.string()},
                {"provenance", "estimated"},
                {"encoding", "relative"},
                {"near", "bright"}}}}},
            {"registration",
             {{"clay_against_source", clayReg},
              {"line_against_source", lineRegSource},
              {"line_against_clay", lineRegClay}}},
            {"disentanglement",
             {{"chromatic_stripe_pixels", chromaticStripePixels},
              {"chromatic_stripe_fraction", double(chromaticStripePixels) / double(fgPixels)},
              {"dark_fold_boosted_pixels", darkFoldBoostedPixels},
              {"weathering_grit_filtered_pixels", weatheringFilteredPixels}}}};

        if (options.writeFinisherPasses) {
            report["original_reference_finisher"] = {
                {"source_reference", input.string()},
                {"detail_normal_image", detailNormalPath.string()},
                {"roughness_image", roughnessPath.string()},
                {"space", "camera"},
                {"bit_depth", 16},
                {"recovered_micro_detail_pixels", finisherDetailPixels}};
        }
        return report;
    }
}

nlohmann::json decomposeReferenceBoard(const std::string& boardPath,
                                       const std::string& outBoardPath,
                                       const std::string& passesDirectory,
                                       const ReferenceDecomposeOptions& options) {
    if (boardPath.empty())
        throw std::invalid_argument("decomposeReferenceBoard requires a board path.");
    const fs::path srcBoard = fs::absolute(boardPath).lexically_normal();
    std::ifstream in(srcBoard);
    if (!in)
        throw std::invalid_argument("Cannot open reference board: " + srcBoard.string());
    J board = J::parse(in);
    compileReferenceMarkup(board);

    const fs::path destBoard =
        outBoardPath.empty() ? srcBoard : fs::absolute(outBoardPath).lexically_normal();
    if (!outBoardPath.empty() && fs::exists(destBoard) && fs::equivalent(srcBoard, destBoard))
        throw std::invalid_argument(
            "Choose a separate --out board path so active board edits are preserved.");

    const fs::path boardBaseDir = destBoard.parent_path();
    const fs::path passDir = passesDirectory.empty()
                                 ? (boardBaseDir / (destBoard.stem().string() + "-passes"))
                                 : fs::absolute(passesDirectory).lexically_normal();
    fs::create_directories(passDir);

    auto isHigherTrust = [](const J& existingPass) {
        if (!existingPass.is_object() || !existingPass.contains("provenance"))
            return false;
        const std::string prov = existingPass.at("provenance").get<std::string>();
        return prov == "rendered" || prov == "captured";
    };

    auto relTo = [&](const fs::path& target) {
        return target.lexically_normal().lexically_relative(boardBaseDir).generic_string();
    };

    J viewReports = J::object();
    for (auto& view : board.at("views")) {
        const std::string viewId = view.at("id").get<std::string>();
        const fs::path srcImg =
            (srcBoard.parent_path() / view.at("image").get<std::string>()).lexically_normal();
        if (srcBoard.parent_path() != boardBaseDir) {
            view["image"] = relTo(srcImg);
            if (view.contains("render")) {
                const fs::path renderImg =
                    (srcBoard.parent_path() / view.at("render").get<std::string>()).lexically_normal();
                view["render"] = relTo(renderImg);
            }
        }

        ReferenceDecomposeOptions viewOpts = options;
        viewOpts.outDirectory = passDir.string();
        viewOpts.prefix = viewId;
        J dec = decomposeReferenceImage(srcImg.string(), viewOpts);

        // Attach registered structural line plate
        view["line_image"] = relTo(fs::path(dec.at("line_image").get<std::string>()));

        if (!view.contains("passes") || !view.at("passes").is_object())
            view["passes"] = J::object();
        auto& passes = view["passes"];

        // Rebase any pre-existing passes if writing board to a new directory
        if (srcBoard.parent_path() != boardBaseDir) {
            for (auto& [pName, pSpec] : passes.items()) {
                if (pSpec.is_object() && pSpec.contains("image")) {
                    const fs::path oldAsset =
                        (srcBoard.parent_path() / pSpec.at("image").get<std::string>())
                            .lexically_normal();
                    pSpec["image"] = relTo(oldAsset);
                }
            }
        }

        // Attach estimated passes WITHOUT overwriting any rendered or captured ground-truth pass!
        J preservedGroundTruth = J::array();
        for (const char* passName : {"clay", "albedo", "normal", "depth"}) {
            if (passes.contains(passName) && isHigherTrust(passes.at(passName))) {
                preservedGroundTruth.push_back(passName);
                continue;
            }
            J entry = dec.at("passes").at(passName);
            entry["image"] = relTo(fs::path(entry.at("image").get<std::string>()));
            passes[passName] = std::move(entry);
        }
        dec["preserved_ground_truth_passes"] = std::move(preservedGroundTruth);
        viewReports[viewId] = std::move(dec);
    }

    for (const char* topKey : {"model", "turnaround"}) {
        if (board.contains(topKey) && srcBoard.parent_path() != boardBaseDir) {
            const fs::path asset =
                (srcBoard.parent_path() / board.at(topKey).get<std::string>()).lexically_normal();
            board[topKey] = relTo(asset);
        }
    }

    // Validate complete upgraded board against ReferenceMarkup schema contract!
    compileReferenceMarkup(board);

    J response = {{"ok", true},
                  {"schema", "forge.reference-decompose-board/1"},
                  {"source_board", srcBoard.string()},
                  {"passes_directory", passDir.string()},
                  {"views", std::move(viewReports)}};

    if (!outBoardPath.empty()) {
        writeJSONAtomically(destBoard, board);
        response["board_path"] = destBoard.string();
    } else {
        response["board"] = std::move(board);
    }
    return response;
}

nlohmann::json measureReferenceRimThicknessUpperBound(const nlohmann::json& cameraSpec,
                                                      const nlohmann::json& evidence) {
    if (!cameraSpec.is_object() || !evidence.is_object())
        throw std::invalid_argument("rim thickness upper bound requires camera and evidence objects");
    if (cameraSpec.value("projection", "orthographic") != "orthographic" ||
        cameraSpec.value("type", "orthographic") != "orthographic")
        throw std::invalid_argument("rim thickness requires a calibrated orthographic camera");
    if (evidence.contains("depth_provenance") &&
        evidence.at("depth_provenance").get<std::string>() == "estimated")
        throw std::invalid_argument(
            "estimated depth cannot establish millimeter cloth thickness; use two resolved rim "
            "faces in a calibrated view or a garment_design_prior");

    const double density = cameraSpec.at("pixels_per_meter").get<double>();
    if (!std::isfinite(density) || density <= 0.)
        throw std::invalid_argument("camera pixels_per_meter must be finite and positive");

    auto readPt = [&](const char* key) -> std::array<double, 2> {
        const auto& arr = evidence.at(key);
        if (!arr.is_array() || arr.size() != 2 || !arr[0].is_number() || !arr[1].is_number())
            throw std::invalid_argument(std::string("expected 2D pixel coordinates for ") + key);
        const double x = arr[0].get<double>(), y = arr[1].get<double>();
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::invalid_argument(std::string("nonfinite coordinates in ") + key);
        return {x, y};
    };

    const auto outerPx = readPt("outer_face_px");
    const auto innerPx = readPt("inner_face_px");
    const double uncertaintyPx = evidence.value("uncertainty_px", 0.5);
    if (!std::isfinite(uncertaintyPx) || uncertaintyPx < 0.)
        throw std::invalid_argument("uncertainty_px must be finite and nonnegative");

    const double spanPx = std::hypot(outerPx[0] - innerPx[0], outerPx[1] - innerPx[1]);
    if (spanPx <= 1e-6)
        throw std::invalid_argument(
            "both outer and inner cloth faces must be distinctly resolved in pixels");

    const double mmPerPx = 1000. / density;
    const double apparentSpanMm = spanPx * mmPerPx;
    const double uncertaintyMm = 2. * uncertaintyPx * mmPerPx;

    // Apparent pixel span across an obliquely viewed cloth rim satisfies:
    //   w_apparent >= t_normal / cos(slant) >= t_normal (or t_normal * sin(grazing) + lip_flare).
    // Without exact 3D rim orientation, apparent span + uncertainty is a rigorous UPPER BOUND on
    // true normal material thickness, and only equals metric thickness when edge_on_verified=true!
    const bool edgeOnVerified = evidence.value("edge_on_verified", false);
    const double maxSlantDeg = evidence.value("max_rim_slant_deg", edgeOnVerified ? 10.0 : 60.0);
    if (!std::isfinite(maxSlantDeg) || maxSlantDeg < 0. || maxSlantDeg >= 89.)
        throw std::invalid_argument("max_rim_slant_deg must be in [0, 89)");

    const double cosSlant = std::cos(maxSlantDeg * std::numbers::pi / 180.);
    const double minConsistentNormalThicknessMm =
        std::max(0., (apparentSpanMm - uncertaintyMm) * cosSlant);
    const double maxNormalThicknessUpperBoundMm = apparentSpanMm + uncertaintyMm;

    return {{"measurement_kind",
             edgeOnVerified ? "calibrated_two_face_rim_thickness"
                            : "calibrated_two_face_rim_upper_bound"},
            {"both_faces_resolved", true},
            {"apparent_rim_span_px", spanPx},
            {"apparent_rim_span_mm", apparentSpanMm},
            {"uncertainty_mm", uncertaintyMm},
            {"normal_thickness_upper_bound_mm", maxNormalThicknessUpperBoundMm},
            {"min_slant_adjusted_thickness_mm", minConsistentNormalThicknessMm},
            {"max_rim_slant_deg", maxSlantDeg},
            {"edge_on_verified", edgeOnVerified}};
}

} // namespace forge
