#include "forge/ReferenceReview.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <fstream>
#include <stdexcept>

namespace forge {
bool decodeReviewImage(const uint8_t* bytes, size_t size, ReviewImage& out) {
    @autoreleasepool {
        CFDataRef data = CFDataCreate(kCFAllocatorDefault, bytes, CFIndex(size));
        if (!data) return false;
        CGImageSourceRef source = CGImageSourceCreateWithData(data, nullptr);
        CFRelease(data);
        if (!source) return false;
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
        CFRelease(source);
        if (!image) return false;
        const size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
        out.width = int(w);
        out.height = int(h);
        out.rgba.assign(w * h * 4, 0);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef context = CGBitmapContextCreate(out.rgba.data(), w, h, 8, w * 4, space,
                                                     kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        if (!context) {
            CGImageRelease(image);
            return false;
        }
        CGContextSetBlendMode(context, kCGBlendModeCopy);
        CGContextDrawImage(context, CGRectMake(0, 0, w, h), image);
        CGContextRelease(context);
        CGImageRelease(image);
        for (size_t i = 0; i < w * h; ++i) {
            const uint8_t a = out.rgba[i * 4 + 3];
            if (a && a != 255)
                for (int c = 0; c < 3; ++c)
                    out.rgba[i * 4 + c] = uint8_t(std::min(255, int(out.rgba[i * 4 + c]) * 255 / a));
        }
        return true;
    }
}

ReviewImage loadReviewImage(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("Cannot open image " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    ReviewImage image;
    if (bytes.empty() || !decodeReviewImage(bytes.data(), bytes.size(), image))
        throw std::invalid_argument("Cannot decode image " + path);
    return image;
}
} // namespace forge
