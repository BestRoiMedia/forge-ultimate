#import "ReferenceImages.hpp"
#include "forge/ReferenceCheckpoints.hpp"
#include "forge/ReferenceLineReview.hpp"
#include "forge/ReferenceLines.hpp"
#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferencePairs.hpp"
#include "forge/ReferenceEdgeEvidence.hpp"
#include <fstream>
#include <cstring>
#include <optional>
#include "forge/ReferencePairRegistration.hpp"
#include "ReferencePairModel.hpp"
#include <unistd.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
#include <string>

namespace {
using J = nlohmann::json;
template <class T> struct CFReleaseRef {
    void operator()(T* p) const {
        if (p)
            CFRelease(p);
    }
};
using Source = std::unique_ptr<std::remove_pointer_t<CGImageSourceRef>,
                               CFReleaseRef<std::remove_pointer_t<CGImageSourceRef>>>;
using Image = std::unique_ptr<std::remove_pointer_t<CGImageRef>,
                              CFReleaseRef<std::remove_pointer_t<CGImageRef>>>;
Source source(NSURL* url) {
    Source image(CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr));
    if (!image || !CGImageSourceGetCount(image.get()))
        throw std::runtime_error(std::string("Cannot read image ") +
                                 url.lastPathComponent.UTF8String);
    return image;
}
NSDictionary* properties(CGImageSourceRef image) {
    return CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(image, 0, nullptr));
}
Image oriented(CGImageSourceRef image, NSDictionary* info) {
    auto w = [info[(__bridge id)kCGImagePropertyPixelWidth] longLongValue];
    auto h = [info[(__bridge id)kCGImagePropertyPixelHeight] longLongValue];
    if (w < 1 || h < 1 || w > 65536 || h > 65536 || w * h > 80000000)
        throw std::runtime_error("Choose an image under 80 megapixels.");
    NSDictionary* options = @{
        (__bridge id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
        (__bridge id)kCGImageSourceCreateThumbnailWithTransform : @YES,
        (__bridge id)kCGImageSourceThumbnailMaxPixelSize : @(std::max(w, h))
    };
    Image result(CGImageSourceCreateThumbnailAtIndex(image, 0, (__bridge CFDictionaryRef)options));
    if (!result)
        throw std::runtime_error("Could not decode the image.");
    return result;
}
void writePNG(CGImageRef image, NSURL* file) {
    CGImageDestinationRef output =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)file, CFSTR("public.png"), 1, nullptr);
    if (!output)
        throw std::runtime_error("Could not create the reference image.");
    CGImageDestinationAddImage(output, image, nullptr);
    bool ok = CGImageDestinationFinalize(output);
    CFRelease(output);
    if (!ok)
        throw std::runtime_error("Could not save the reference image.");
}
CGPoint pixel(CGPoint p, double w, double h) {
    return {std::clamp(p.x * w, 0., w - 1), std::clamp((1. - p.y) * h, 0., h - 1)};
}
void suggestPose(J& board, CGImageRef image, const std::string& view,
                 std::set<std::string>& parts) {
    VNDetectHumanBodyPoseRequest* request = [VNDetectHumanBodyPoseRequest new];
    VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:image
                                                                            options:@{}];
    NSError* error = nil;
    if (![handler performRequests:@[ request ] error:&error] || !request.results.count)
        return;
    const double w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    int person = 0;
    for (VNHumanBodyPoseObservation* observation in request.results) {
        ++person;
        auto joint = [&](VNHumanBodyPoseObservationJointName key) -> VNRecognizedPoint* {
            return [observation recognizedPointForJointName:key error:nil];
        };
        auto left = joint(VNHumanBodyPoseObservationJointNameLeftShoulder);
        auto right = joint(VNHumanBodyPoseObservationJointNameRightShoulder);
        if (std::min(left.confidence, right.confidence) < .45)
            continue;
        auto a = pixel(left.location, w, h), b = pixel(right.location, w, h);
        double span = std::hypot(a.x - b.x, a.y - b.y);
        if (span < 4)
            continue;
        struct Limb {
            const char *id, *label, *color;
            VNHumanBodyPoseObservationJointName a, b;
            double width;
        };
        const Limb limbs[] = {
            {"upper-arm-left", "Left upper arm", "#60b5ad",
             VNHumanBodyPoseObservationJointNameLeftShoulder,
             VNHumanBodyPoseObservationJointNameLeftElbow, .14},
            {"forearm-left", "Left forearm", "#80aca1",
             VNHumanBodyPoseObservationJointNameLeftElbow,
             VNHumanBodyPoseObservationJointNameLeftWrist, .11},
            {"upper-arm-right", "Right upper arm", "#90a5e5",
             VNHumanBodyPoseObservationJointNameRightShoulder,
             VNHumanBodyPoseObservationJointNameRightElbow, .14},
            {"forearm-right", "Right forearm", "#9991d7",
             VNHumanBodyPoseObservationJointNameRightElbow,
             VNHumanBodyPoseObservationJointNameRightWrist, .11},
            {"thigh-left", "Left thigh", "#deaa78", VNHumanBodyPoseObservationJointNameLeftHip,
             VNHumanBodyPoseObservationJointNameLeftKnee, .19},
            {"shin-left", "Left shin", "#b99a69", VNHumanBodyPoseObservationJointNameLeftKnee,
             VNHumanBodyPoseObservationJointNameLeftAnkle, .13},
            {"thigh-right", "Right thigh", "#c38083", VNHumanBodyPoseObservationJointNameRightHip,
             VNHumanBodyPoseObservationJointNameRightKnee, .19},
            {"shin-right", "Right shin", "#c6998e", VNHumanBodyPoseObservationJointNameRightKnee,
             VNHumanBodyPoseObservationJointNameRightAnkle, .13}};
        // Multiple people are identified per image. Single-person views share stable semantic
        // parts.
        std::string prefix =
            request.results.count > 1 ? view + "-person-" + std::to_string(person) + "-" : "";
        auto region = [&](const std::string& stem, const char* label, const char* color,
                          float confidence, const std::vector<CGPoint>& outline) {
            const std::string id = prefix + stem;
            J polygon = J::array();
            double twiceArea = 0.;
            for (auto pt : outline)
                polygon.push_back({std::clamp(pt.x, 0., w - 1), std::clamp(pt.y, 0., h - 1)});
            for (size_t k = 0; k < polygon.size(); ++k) {
                const auto& p = polygon[k];
                const auto& q = polygon[(k + 1) % polygon.size()];
                twiceArea += p[0].get<double>() * q[1].get<double>() -
                             p[1].get<double>() * q[0].get<double>();
            }
            if (std::abs(twiceArea) < 2)
                return;
            const char* level = confidence >= .85 ? "confident" : "uncertain";
            if (parts.insert(id).second)
                board["parts"].push_back(
                    {{"id", id},
                     {"label", prefix.empty() ? std::string(label)
                                              : std::string(label) + " (figure " +
                                                    std::to_string(person) + ")"},
                     {"color", color},
                     {"status", "suggested"},
                     {"confidence", level}});
            else if (confidence < .85)
                for (auto& p : board["parts"])
                    if (p.at("id") == id)
                        p["confidence"] = "uncertain";
            board["marks"].push_back({{"id", view + "-" + id},
                                      {"view", view},
                                      {"part", id},
                                      {"kind", "region"},
                                      {"points", polygon},
                                      {"status", "suggested"},
                                      {"note", "Rough extent from on-device pose landmarks. Check "
                                               "the outline and any clothing that overlaps it."}});
        };
        auto hipL = joint(VNHumanBodyPoseObservationJointNameLeftHip),
             hipR = joint(VNHumanBodyPoseObservationJointNameRightHip);
        float trunkConfidence =
            std::min({left.confidence, right.confidence, hipL.confidence, hipR.confidence});
        if (trunkConfidence >= .55)
            region("torso", "Torso", "#67b6ca", trunkConfidence,
                   {a, b, pixel(hipR.location, w, h), pixel(hipL.location, w, h)});
        auto nose = joint(VNHumanBodyPoseObservationJointNameNose),
             eyeL = joint(VNHumanBodyPoseObservationJointNameLeftEye),
             eyeR = joint(VNHumanBodyPoseObservationJointNameRightEye);
        float faceConfidence = std::min({nose.confidence, eyeL.confidence, eyeR.confidence});
        if (faceConfidence >= .55) {
            const auto l = pixel(eyeL.location, w, h), r = pixel(eyeR.location, w, h),
                       n = pixel(nose.location, w, h);
            double dx = l.x - r.x, dy = l.y - r.y, eyeSpan = std::hypot(dx, dy);
            if (eyeSpan >= 2) {
                double ux = dx / eyeSpan, uy = dy / eyeSpan;
                double vx = -uy, vy = ux, cx = (l.x + r.x) / 2, cy = (l.y + r.y) / 2;
                if ((n.x - cx) * vx + (n.y - cy) * vy < 0) {
                    vx = -vx;
                    vy = -vy;
                }
                std::vector<CGPoint> outline;
                for (int i = 0; i < 8; ++i) {
                    double angle = i * std::acos(-1.) / 4.;
                    double horiz = eyeSpan * 1.15 * std::cos(angle),
                           vert = eyeSpan * (.15 + 1.65 * std::sin(angle));
                    outline.push_back({cx + horiz * ux + vert * vx, cy + horiz * uy + vert * vy});
                }
                region("head", "Head", "#c7a5e4", faceConfidence, outline);
            }
        }
        for (const auto& limb : limbs) {
            auto j = joint(limb.a), k = joint(limb.b);
            if (std::min(j.confidence, k.confidence) < .55)
                continue;
            CGPoint p = pixel(j.location, w, h), q = pixel(k.location, w, h);
            double length = std::hypot(p.x - q.x, p.y - q.y);
            if (length < 4)
                continue;
            double rx = (q.y - p.y) / length * span * limb.width,
                   ry = (p.x - q.x) / length * span * limb.width;
            region(limb.id, limb.label, limb.color, std::min(j.confidence, k.confidence),
                   {{p.x + rx, p.y + ry},
                    {q.x + rx * .7, q.y + ry * .7},
                    {q.x - rx * .7, q.y - ry * .7},
                    {p.x - rx, p.y - ry}});
        }
    }
}
} // namespace
NSString* referenceImageURL(NSURL* file, int w, int h, bool requirePNG) {
    auto input = source(file);
    NSDictionary* info = properties(input.get());
    auto actualW = [info[(__bridge id)kCGImagePropertyPixelWidth] integerValue];
    auto actualH = [info[(__bridge id)kCGImagePropertyPixelHeight] integerValue];
    auto orientation = [info[(__bridge id)kCGImagePropertyOrientation] integerValue];
    if (orientation >= 5 && orientation <= 8)
        std::swap(actualW, actualH);
    if (actualW != w || actualH != h)
        throw std::runtime_error(std::string("Reference dimensions disagree with the board for ") +
                                 file.lastPathComponent.UTF8String);
    if (w < 1 || h < 1 || static_cast<uint64_t>(w) * h > 80000000)
        throw std::runtime_error("Reference exceeds the display limit.");
    NSString* uti = (__bridge NSString*)CGImageSourceGetType(input.get());
    if (requirePNG && ![uti isEqualToString:@"public.png"])
        throw std::runtime_error("Choose a PNG line image matching the source view.");
    NSString* mime = @{
        @"public.png" : @"image/png",
        @"public.jpeg" : @"image/jpeg",
        @"org.webmproject.webp" : @"image/webp"
    }[uti];
    NSData* bytes;
    if (mime) {
        bytes = [NSData dataWithContentsOfURL:file options:NSDataReadingMappedIfSafe error:nil];
    } else {
        auto raster = oriented(input.get(), info);
        NSMutableData* png = [NSMutableData new];
        auto dst = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)png,
                                                    CFSTR("public.png"), 1, nullptr);
        if (!dst)
            throw std::runtime_error("Unable to prepare image for the editor.");
        CGImageDestinationAddImage(dst, raster.get(), nullptr);
        bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        if (!ok)
            throw std::runtime_error("Unable to prepare image for the editor.");
        bytes = png;
        mime = @"image/png";
    }
    if (!bytes.length)
        throw std::runtime_error("Reference image is empty.");
    return [NSString
        stringWithFormat:@"data:%@;base64,%@", mime, [bytes base64EncodedStringWithOptions:0]];
}
J importReferenceImages(NSArray<NSURL*>* images, NSURL* directory, NSString* title) {
    J board = {{"version", 1},
               {"title", title.UTF8String},
               {"views", J::array()},
               {"parts", J::array()},
               {"marks", J::array()}};
    std::set<std::string> parts;
    for (NSUInteger i = 0; i < images.count; ++i) {
        @autoreleasepool {
            NSURL* file = images[i];
            auto input = source(file);
            auto canvas = oriented(input.get(), properties(input.get()));
            auto id = "view-" + std::to_string(i + 1);
            NSString* name = [NSString stringWithFormat:@"view-%lu.png", i + 1];
            writePNG(canvas.get(), [directory URLByAppendingPathComponent:name]);
            board["views"].push_back(
                {{"id", id},
                 {"label", file.URLByDeletingPathExtension.lastPathComponent.UTF8String},
                 {"image",
                  [[directory.lastPathComponent stringByAppendingPathComponent:name] UTF8String]},
                 {"width", CGImageGetWidth(canvas.get())},
                 {"height", CGImageGetHeight(canvas.get())}});
            suggestPose(board, canvas.get(), id, parts);
        }
    }
    return board;
}

namespace forge {
namespace {
std::vector<uint8_t> rasterRGB(CGImageRef canvas) {
    const size_t w = CGImageGetWidth(canvas), h = CGImageGetHeight(canvas);
    std::vector<uint8_t> rgba(w * h * 4);
    auto color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto context = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, color,
                                         kCGImageAlphaNoneSkipLast |
                                             static_cast<uint32_t>(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(color);
    if (!context)
        throw std::runtime_error("Cannot decode the source pixels for line tracing.");
    auto bounds = CGRectMake(0, 0, w, h);
    CGContextSetRGBFillColor(context, 1, 1, 1, 1);
    CGContextFillRect(context, bounds);
    CGContextDrawImage(context, bounds, canvas);
    CGContextRelease(context);
    std::vector<uint8_t> rgb(w * h * 3);
    for (size_t i = 0; i < w * h; ++i)
        std::copy_n(&rgba[4 * i], 3, &rgb[3 * i]);
    return rgb;
}
NSURL* fileURL(const std::filesystem::path& file) {
    return [NSURL fileURLWithFileSystemRepresentation:file.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}

std::vector<uint8_t> boardPixels(const J& view, const std::filesystem::path& directory,
                                 const char* key, const std::string& namedPath = {}) {
    std::filesystem::path file = namedPath.empty() ? view.at(key).get<std::string>() : namedPath;
    if (file.empty() || file.is_absolute())
        throw std::invalid_argument("Board images must use relative paths.");
    auto input = source(fileURL(directory / file));
    if (std::string_view(key) == "line_image" &&
        !CFEqual(CGImageSourceGetType(input.get()), CFSTR("public.png")))
        throw std::invalid_argument("The registered line image must be a PNG.");
    auto canvas = oriented(input.get(), properties(input.get()));
    if (CGImageGetWidth(canvas.get()) != view.at("width") ||
        CGImageGetHeight(canvas.get()) != view.at("height"))
        throw std::invalid_argument(std::string(key) + " dimensions disagree with board view " +
                                    view.at("id").get<std::string>());
    return rasterRGB(canvas.get());
}

std::vector<uint8_t> registeredInk(const J& view, const std::filesystem::path& directory) {
    auto color = boardPixels(view, directory, "line_image");
    std::vector<uint8_t> result(color.size() / 3);
    for (size_t i = 0; i < result.size(); ++i)
        result[i] =
            255 - (54 * color[3 * i] + 183 * color[3 * i + 1] + 19 * color[3 * i + 2] + 128) / 256;
    return result;
}

struct ReviewEvidence {
    std::vector<uint8_t> rgb, ink;
    J lineAudit, clayAudit;
    std::optional<ReferenceDataPass> normals, depth;
    J metadata;
};

ReviewEvidence loadEvidence(const J& view, const std::filesystem::path& directory) {
    ReviewEvidence result;
    result.rgb = boardPixels(view, directory, "image");
    const int w = view.at("width"), h = view.at("height");
    bool clayUsed = false;
    if (view.contains("line_image")) {
        result.ink = registeredInk(view, directory);
        result.lineAudit = auditReferencePairRegistration(result.rgb, result.ink, w, h);
        if (!result.lineAudit.at("usable").get<bool>()) {
            result.ink.clear();
            result.metadata["pair_fallback_reason"] = result.lineAudit.at("status");
        }
    }
    if (view.contains("passes") && view.at("passes").contains("clay")) {
        const auto& pass = view.at("passes").at("clay");
        auto clay = boardPixels(view, directory, "clay", pass.at("image").get<std::string>());
        auto clayInk = referenceLineInk(clay, w, h);
        result.clayAudit = auditReferencePairRegistration(result.rgb, clayInk, w, h);
        result.clayAudit["provenance"] = pass.at("provenance");
        result.metadata["clay_provenance"] = pass.at("provenance");
        clayUsed = result.clayAudit.at("usable").get<bool>();
        if (!clayUsed)
            result.metadata["clay_fallback_reason"] = result.clayAudit.at("status");
        if (clayUsed && !result.ink.empty()) {
            auto match = auditReferencePairRegistration(clay, result.ink, w, h);
            if (!match.at("usable").get<bool>()) {
                clayUsed = false;
                result.metadata["clay_fallback_reason"] = "line_clay_disagreement";
            }
            result.clayAudit["line_against_clay"] = std::move(match);
        }
        if (clayUsed) {
            result.rgb = std::move(clay);
            result.metadata["optical_image"] = pass.at("image");
        }
    }
    if (!clayUsed)
        result.metadata["optical_image"] = view.at("image");
    result.metadata["evidence"] =
        clayUsed ? (result.ink.empty() ? "clay" : "clay_and_line_plate")
                 : (result.ink.empty() ? "finished_image" : "finished_image_and_line_plate");
    if (view.contains("passes")) {
        const auto& passes = view.at("passes");
        auto readPass = [&](const char* name, bool normals) {
            auto file = std::filesystem::path(passes.at(name).at("image").get<std::string>());
            if (file.empty() || file.is_absolute())
                throw std::invalid_argument("Data passes must use relative paths.");
            return loadReferenceDataPNG((directory / file).string(), w, h, normals);
        };
        if (passes.contains("normal"))
            result.normals = readPass("normal", true);
        if (passes.contains("depth"))
            result.depth = readPass("depth", false);
    }
    return result;
}

} // namespace

ReferenceDataPass loadReferenceDataPNG(const std::string& path, int width, int height,
                                       bool normals) {
    auto invalid = [&](const char* why) { throw std::invalid_argument(path + ": " + why); };
    unsigned char header[26]{};
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(header), sizeof(header)) ||
        std::memcmp(header, "\x89PNG\r\n\x1a\n", 8) || std::memcmp(header + 12, "IHDR", 4))
        invalid("reference data passes must be PNG");
    const int bits = header[24], type = header[25];
    if ((bits != 8 && bits != 16) || (normals ? type != 2 && type != 6 : type != 0 && type != 4))
        invalid("expected 8/16-bit RGB normals or grayscale depth, with optional alpha");
    auto input = source(fileURL(path));
    auto info = properties(input.get());
    NSNumber* orientation = info[(__bridge id)kCGImagePropertyOrientation];
    if (orientation && orientation.intValue != 1)
        invalid("data pass must be stored upright");
    if (width < 1 || height < 1 || int64_t(width) * height > 80000000 ||
        [info[(__bridge id)kCGImagePropertyPixelWidth] longLongValue] != width ||
        [info[(__bridge id)kCGImagePropertyPixelHeight] longLongValue] != height)
        invalid("data pass dimensions disagree with the finished view");

    // Retain the explicitly encoded integer samples. Drawing into a managed sRGB
    // context could apply a transfer function, and any 8-bit canvas loses depth precision.
    Image raw(CGImageSourceCreateImageAtIndex(input.get(), 0, nullptr));
    if (!raw || CGImageGetBitsPerComponent(raw.get()) != size_t(bits))
        invalid("data pass did not decode at its stored bit depth");
    auto colors = CGImageGetColorSpace(raw.get());
    if (!colors || CGColorSpaceGetModel(colors) !=
                       (normals ? kCGColorSpaceModelRGB : kCGColorSpaceModelMonochrome))
        invalid("unsupported data pass color model");
    auto bitmap = CGImageGetBitmapInfo(raw.get());
    const auto order = bitmap & kCGBitmapByteOrderMask;
    if ((bitmap & kCGBitmapFloatComponents) ||
        (bits == 16 && order != kCGBitmapByteOrder16Little && order != kCGBitmapByteOrder16Big &&
         order != kCGBitmapByteOrderDefault) ||
        (bits == 8 && order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big))
        invalid("unsupported raw PNG byte order");
    const auto alpha = CGImageGetAlphaInfo(raw.get());
    const int components = normals ? 3 : 1;
    const bool hasAlpha = alpha == kCGImageAlphaLast || alpha == kCGImageAlphaPremultipliedLast;
    if (!hasAlpha && alpha != kCGImageAlphaNone && alpha != kCGImageAlphaNoneSkipLast)
        invalid("unsupported raw PNG component order");
    const size_t channels = components + int(alpha != kCGImageAlphaNone);
    if (CGImageGetBitsPerPixel(raw.get()) != channels * bits)
        invalid("unsupported packed data PNG");
    auto provider = CGImageGetDataProvider(raw.get());
    NSData* buffer = provider ? CFBridgingRelease(CGDataProviderCopyData(provider)) : nil;
    const auto* bytes = static_cast<const uint8_t*>(buffer.bytes);
    const size_t stride = CGImageGetBytesPerRow(raw.get());
    if (!bytes || stride < size_t(width) * channels * (bits / 8) ||
        buffer.length < stride * size_t(height))
        invalid("incomplete PNG data raster");
    const size_t pixels = size_t(width) * height;
    ReferenceDataPass pass{
        width, height, components, bits, std::vector<uint16_t>(pixels * components), {}};
    if (hasAlpha)
        pass.valid.resize(pixels);
    const unsigned full = bits == 16 ? 65535 : 255;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const size_t i = size_t(y) * width + x;
            const uint8_t* p = bytes + y * stride + size_t(x) * channels * (bits / 8);
            auto code = [&](int c) -> uint16_t {
                if (bits == 8)
                    return p[c];
                const uint8_t* b = p + 2 * c;
                return order == kCGBitmapByteOrder16Little ? b[0] | (b[1] << 8)
                                                           : (b[0] << 8) | b[1];
            };
            for (int c = 0; c < components; ++c)
                pass.values[i * components + c] = code(c);
            if (hasAlpha)
                pass.valid[i] = code(components) == full;
        }
    return pass;
}

std::vector<uint8_t> loadReferenceRGB(const std::string& sourceImage, int& width, int& height) {
    auto input = source(fileURL(std::filesystem::path(sourceImage)));
    auto canvas = oriented(input.get(), properties(input.get()));
    width = int(CGImageGetWidth(canvas.get()));
    height = int(CGImageGetHeight(canvas.get()));
    return rasterRGB(canvas.get());
}

J generateReferencePair(const std::string& sourceImage, const std::string& linePNG,
                        const std::string& modelPath) {
    namespace fs = std::filesystem;
    @autoreleasepool {
        if (sourceImage.empty() || linePNG.empty())
            throw std::invalid_argument("A finished image and a separate output PNG are required.");
        fs::path inputPath = fs::absolute(sourceImage).lexically_normal();
        fs::path outputPath = fs::absolute(linePNG).lexically_normal();
        if (![fileURL(outputPath).pathExtension.lowercaseString isEqual:@"png"])
            throw std::invalid_argument("Use a .png file for the line output.");
        if (fs::exists(outputPath) && fs::equivalent(inputPath, outputPath))
            throw std::invalid_argument("The output PNG must be separate from the finished image.");
        int w = 0, h = 0;
        auto rgb = loadReferenceRGB(inputPath.string(), w, h);
        std::string model = modelPath;
        if (model.empty()) {
            NSURL* support =
                [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory
                                                     inDomains:NSUserDomainMask]
                    .firstObject;
            if (support) {
                auto candidate = [support
                    URLByAppendingPathComponent:@"Forge Ultimate/Models/ReferenceLine.mlmodelc"];
                if ([NSFileManager.defaultManager fileExistsAtPath:candidate.path])
                    model = candidate.fileSystemRepresentation;
            }
        }
        const bool learned = !model.empty() && model != "builtin";
        auto ink = learned ? predictReferenceInk(rgb, w, h, model) : referenceLineInk(rgb, w, h);
        std::vector<uint8_t> pixel(ink.size() * 4);
        for (size_t i = 0; i < ink.size(); ++i)
            pixel[4 * i + 3] = ink[i];
        auto color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        auto ctx = CGBitmapContextCreate(pixel.data(), w, h, 8, 4 * w, color,
                                         kCGImageAlphaPremultipliedLast |
                                             uint32_t(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(color);
        if (!ctx)
            throw std::runtime_error("Could not allocate the line image.");
        Image result(CGBitmapContextCreateImage(ctx));
        CGContextRelease(ctx);
        if (!result)
            throw std::runtime_error("Could not create the line image.");
        J report = {{"ok", true},
                    {"schema", "forge.reference-pair/1"},
                    {"width", w},
                    {"height", h},
                    {"source_image", inputPath.string()},
                    {"line_image", outputPath.string()},
                    {"backend", learned ? "coreml" : "native_multiscale"},
                    {"encoding", "black_alpha"},
                    {"registration", auditReferencePairRegistration(rgb, ink, w, h)}};
        if (learned)
            report["model"] = fs::absolute(model).lexically_normal().string();
        fs::create_directories(outputPath.parent_path());
        auto staging = outputPath.string() + ".XXXXXX";
        int fd = mkstemp(staging.data());
        if (fd < 0)
            throw std::runtime_error("Could not stage the line PNG beside the output.");
        close(fd);
        try {
            writePNG(result.get(), fileURL(staging));
            fs::rename(staging, outputPath);
        } catch (...) {
            std::error_code ignored;
            fs::remove(staging, ignored);
            throw;
        }
        return report;
    }
}
J reviewReferenceLines(const J& board, const std::string& boardPath, const std::string& markId,
                       double radiusPx) {
    const auto plan = compileReferenceMarkup(board);
    if (!std::isfinite(radiusPx) || radiusPx < 1 || radiusPx > 32)
        throw std::invalid_argument("Line search radius must be between 1 and 32 source pixels.");
    const auto path = std::filesystem::absolute(boardPath).lexically_normal();
    if (board.contains("line_checkpoints")) {
        const auto& features = board.at("line_checkpoints");
        if (!features.is_array())
            throw std::invalid_argument("line_checkpoints must be an array");
        for (const auto& feature : features) {
            const auto& marks = board.at("marks");
            auto owner = std::find_if(marks.begin(), marks.end(), [&](const auto& m) {
                return m.at("id") == feature.at("mark_id");
            });
            if (owner == marks.end() || owner->at("view") != feature.at("view"))
                throw std::invalid_argument(
                    "Checkpoint references an unknown mark or the wrong view");
        }
    }
    J results = J::array(), pairs = J::object(), clayViews = J::object();
    for (const auto& view : board.at("views")) {
        @autoreleasepool {
            const auto viewId = view.at("id").get<std::string>();
            ReviewEvidence evidence;
            auto loadView = [&] {
                evidence = loadEvidence(view, path.parent_path());
                if (!evidence.lineAudit.is_null())
                    pairs[viewId] = evidence.lineAudit;
                if (!evidence.clayAudit.is_null())
                    clayViews[viewId] = evidence.clayAudit;
            };
            if (markId.empty() && (view.contains("line_image") ||
                                   (view.contains("passes") && view.at("passes").contains("clay"))))
                loadView();
            for (const auto& mark : board.at("marks")) {
                if (mark.at("view") != view.at("id") ||
                    (!markId.empty() && mark.at("id") != markId))
                    continue;
                const auto& kind = mark.at("kind");
                const bool eligible =
                    kind == "region" || kind == "free_edge" || kind == "owned_edge" ||
                    (kind == "detail" && mark.at("points").size() >= 2 &&
                     (!markId.empty() ||
                      mark.value("detail_role", std::string{}) == "visible_boundary"));
                if (!eligible || mark.at("status") == "rejected") {
                    if (!markId.empty())
                        throw std::invalid_argument("Select a visible region, free edge, or detail "
                                                    "stroke with at least two points.");
                    continue;
                }
                if (evidence.rgb.empty())
                    loadView();
                auto proposal =
                    traceReferenceLine(evidence.rgb, view.at("width"), view.at("height"),
                                       mark.at("points"), kind == "region", radiusPx, evidence.ink);
                proposal.update(evidence.metadata);
                if (kind == "owned_edge") {
                    proposal["edge_role"] = mark.at("edge_role");
                    if (mark.contains("behind"))
                        proposal["behind"] = mark.at("behind");
                    if (evidence.normals)
                        proposal["cross_edge"]["normal"] = measureReferenceEdgePass(
                            *evidence.normals, view.at("passes").at("normal"), mark.at("points"));
                    if (evidence.depth)
                        proposal["cross_edge"]["depth"] = measureReferenceEdgePass(
                            *evidence.depth, view.at("passes").at("depth"), mark.at("points"));
                }
                if (board.contains("line_checkpoints"))
                    checkReferenceLine(proposal, mark, board.at("line_checkpoints"),
                                       view.at("width"), view.at("height"));
                proposal.update(J{{"id", mark.at("id")},
                                  {"view", view.at("id")},
                                  {"part", mark.at("part")},
                                  {"kind", kind},
                                  {"input_status", mark.at("status")}});
                results.push_back(std::move(proposal));
            }
        }
    }
    if (!markId.empty() && results.empty())
        throw std::invalid_argument("Unknown reference mark: " + markId);
    J report = {{"ok", true},
                {"schema", "forge.reference-lines/1"},
                {"source_board", path.string()},
                {"radius_px", radiusPx},
                {"marks", std::move(results)}};
    if (!pairs.empty())
        report["pair_registration"] = std::move(pairs);
    if (!clayViews.empty())
        report["clay_registration"] = std::move(clayViews);
    if (plan.contains("source_landmark_checks") && markId.empty())
        report["landmarks"] = plan.at("source_landmark_checks");
    return report;
}
} // namespace forge
