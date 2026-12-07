#include "forge/Materials.hpp"
#include <algorithm>
#include <cmath>
#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace forge {
// Base colour of a textured surface at each of its vertices, as linear RGB. The preview
// shades by vertex, so this is how an imported character's texture reaches it. Empty when
// there is no texture or it cannot be decoded.
std::vector<std::array<float, 3>> sampleBaseColorAtVertices(const SourceTexturedMesh& surface) {
    std::vector<std::array<float, 3>> colors;
    if (surface.encodedImageBytes.empty() || surface.uvs.empty())
        return colors;
#ifdef __APPLE__
    auto data = CFDataCreate(nullptr, surface.encodedImageBytes.data(),
                             CFIndex(surface.encodedImageBytes.size()));
    auto source = data ? CGImageSourceCreateWithData(data, nullptr) : nullptr;
    auto image = source ? CGImageSourceCreateImageAtIndex(source, 0, nullptr) : nullptr;
    if (source)
        CFRelease(source);
    if (data)
        CFRelease(data);
    if (!image)
        return colors;
    // Large textures are read at reduced size; vertex shading cannot show more.
    size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    while (width > 2048 || height > 2048) {
        width = std::max<size_t>(1, width / 2);
        height = std::max<size_t>(1, height / 2);
    }
    std::vector<uint8_t> pixels(width * height * 4);
    auto space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto context = CGBitmapContextCreate(pixels.data(), width, height, 8, width * 4, space,
                                         CGBitmapInfo(kCGImageAlphaNoneSkipLast) |
                                             CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(space);
    if (!context) {
        CGImageRelease(image);
        return colors;
    }
    CGContextSetInterpolationQuality(context, kCGInterpolationHigh);
    CGContextDrawImage(context, CGRectMake(0, 0, CGFloat(width), CGFloat(height)), image);
    CGContextRelease(context);
    CGImageRelease(image);

    auto linear = [](double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
    auto wrapped = [](long x, long size, int mode) {
        if (mode == 33071) // CLAMP_TO_EDGE
            return std::clamp(x, 0L, size - 1);
        const long period = mode == 33648 ? 2 * size : size; // MIRRORED_REPEAT or REPEAT
        x = ((x % period) + period) % period;
        return x >= size ? period - 1 - x : x;
    };
    auto texel = [&](long x, long y, int channel) {
        x = wrapped(x, long(width), surface.wrapS);
        y = wrapped(y, long(height), surface.wrapT);
        return pixels[(size_t(y) * width + size_t(x)) * 4 + size_t(channel)] / 255.0;
    };
    colors.reserve(surface.uvs.size());
    for (const auto& uv : surface.uvs) {
        // glTF puts (0,0) at the top left, which is the first row of the bitmap.
        const double fx = double(uv[0]) * double(width) - 0.5, fy = double(uv[1]) * double(height) - 0.5;
        const long x0 = long(std::floor(fx)), y0 = long(std::floor(fy));
        const double tx = fx - double(x0), ty = fy - double(y0);
        std::array<float, 3> color;
        for (int c = 0; c < 3; ++c) {
            const double top = texel(x0, y0, c) * (1 - tx) + texel(x0 + 1, y0, c) * tx;
            const double bottom = texel(x0, y0 + 1, c) * (1 - tx) + texel(x0 + 1, y0 + 1, c) * tx;
            color[size_t(c)] = float(linear(top * (1 - ty) + bottom * ty) * surface.baseColorFactor[size_t(c)]);
        }
        colors.push_back(color);
    }
#endif
    return colors;
}
} // namespace forge
