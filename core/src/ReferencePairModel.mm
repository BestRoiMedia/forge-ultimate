#include "ReferencePairModel.hpp"
#import <CoreML/CoreML.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace forge {
namespace {
struct CompiledModel {
    NSURL* temporary = nil;
    ~CompiledModel() {
        if (temporary)
            [[NSFileManager defaultManager] removeItemAtURL:temporary error:nil];
    }
};
void failed(NSString* task, NSError* error) {
    throw std::runtime_error(std::string(task.UTF8String) + ": " +
                             (error.localizedDescription.UTF8String ?: "unknown Core ML error"));
}

int reflect(int p, int length) {
    if (length < 2)
        return 0;
    const int period = 2 * (length - 1);
    int wrapped = p % period;
    if (wrapped < 0)
        wrapped += period;
    return std::min(wrapped, period - wrapped);
}

struct Tile {
    int begin, end, origin;
};
std::vector<Tile> tiles(int length, int field) {
    if (length <= field)
        return {{0, length, -(field - length) / 2}};
    const int halo = std::min(64, field / 4);
    std::vector<Tile> result;
    for (int i = 0; i < length;) {
        int origin = std::clamp(i - halo, 0, length - field);
        int end = origin + field == length ? length : origin + field - halo;
        result.push_back({i, end, origin});
        i = end;
    }
    return result;
}
// Neighboring receptive fields share this strip. Complementary weights keep tile-local
// normalization from introducing a visible brightness jump at the crop boundary.
float coverage(int p, const Tile& tile, int length, int fade) {
    if (tile.begin > 0 && p < tile.begin + fade)
        return (float(p - tile.begin + fade) + .5f) / (2 * fade);
    if (tile.end < length && p >= tile.end - fade)
        return (float(tile.end + fade - p) - .5f) / (2 * fade);
    return 1.f;
}
} // namespace

std::vector<uint8_t> predictReferenceInk(const std::vector<uint8_t>& rgb, int width, int height,
                                         const std::string& modelPath) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithFileSystemRepresentation:modelPath.c_str()
                                                    isDirectory:NO
                                                  relativeToURL:nil];
        CompiledModel generated;
        NSError* error = nil;
        if (![url.pathExtension.lowercaseString isEqual:@"mlmodelc"]) {
            generated.temporary = [MLModel compileModelAtURL:url error:&error];
            if (!generated.temporary)
                failed(@"Could not compile the line model", error);
            url = generated.temporary;
        }
        MLModelConfiguration* config = [MLModelConfiguration new];
        MLModel* model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model)
            failed(@"Could not load the line model", error);
        auto inputs = model.modelDescription.inputDescriptionsByName;
        auto outputs = model.modelDescription.outputDescriptionsByName;
        if (inputs.count != 1 || outputs.count != 1)
            throw std::invalid_argument(
                "Line model needs a single RGB tensor input and gray tensor output.");
        NSString* inKey = inputs.allKeys.firstObject;
        NSString* outKey = outputs.allKeys.firstObject;
        auto inSpec = inputs[inKey].multiArrayConstraint;
        auto outSpec = outputs[outKey].multiArrayConstraint;
        auto shape = inSpec.shape;
        int fw = shape.count == 4 ? shape[3].intValue : 0;
        int fh = shape.count == 4 ? shape[2].intValue : 0;
        if (shape.count != 4 || shape[0].intValue != 1 || shape[1].intValue != 3 || fw < 8 ||
            fh < 8 || fw > 4096 || fh > 4096 || int64_t(fw) * fh > 4194304 ||
            inSpec.dataType != MLMultiArrayDataTypeFloat32 || !outSpec ||
            outSpec.dataType != MLMultiArrayDataTypeFloat32)
            throw std::invalid_argument(
                "Expected Float32 [1,3,H,W] RGB input and [1,1,H,W] gray output.");
        MLMultiArray* input = [[MLMultiArray alloc] initWithShape:shape
                                                         dataType:MLMultiArrayDataTypeFloat32
                                                            error:&error];
        if (!input)
            failed(@"Could not allocate the model input", error);
        auto provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{inKey : [MLFeatureValue featureValueWithMultiArray:input]}
                         error:&error];
        if (!provider)
            failed(@"Could not prepare the model input", error);
        std::vector<uint8_t> ink(size_t(width) * height);
        auto xt = tiles(width, fw), yt = tiles(height, fh);
        const int fadeX = std::min(16, fw / 8), fadeY = std::min(16, fh / 8);
        for (const Tile& yTile : yt)
            for (const Tile& xTile : xt) {
                @autoreleasepool {
                    float* data = static_cast<float*>(input.dataPointer);
                    const auto strides = input.strides;
                    const long sx = strides[3].longValue, sy = strides[2].longValue,
                               sc = strides[1].longValue;
                    for (int y = 0; y < fh; ++y) {
                        const int row = reflect(yTile.origin + y, height);
                        for (int x = 0; x < fw; ++x) {
                            int col = reflect(xTile.origin + x, width);
                            size_t p = (size_t(row) * width + col) * 3;
                            for (int c = 0; c < 3; ++c)
                                data[c * sc + y * sy + x * sx] = rgb[p + c] / 255.f;
                        }
                    }
                    id<MLFeatureProvider> prediction = [model predictionFromFeatures:provider
                                                                               error:&error];
                    if (!prediction)
                        failed(@"The line model could not trace this image", error);
                    MLMultiArray* gray = [prediction featureValueForName:outKey].multiArrayValue;
                    if (gray.dataType != MLMultiArrayDataTypeFloat32 || gray.shape.count != 4 ||
                        gray.shape[0].intValue != 1 || gray.shape[1].intValue != 1 ||
                        gray.shape[2].intValue != fh || gray.shape[3].intValue != fw)
                        throw std::invalid_argument(
                            "Expected gray Float32 [1,1,H,W] at input resolution.");
                    const float* values = static_cast<const float*>(gray.dataPointer);
                    const long dx = gray.strides[3].longValue, dy = gray.strides[2].longValue;
                    for (int y = std::max(0, yTile.begin - fadeY);
                         y < std::min(height, yTile.end + fadeY); ++y)
                        for (int x = std::max(0, xTile.begin - fadeX);
                             x < std::min(width, xTile.end + fadeX); ++x) {
                            float light = values[(y - yTile.origin) * dy + (x - xTile.origin) * dx];
                            if (!std::isfinite(light) || light < -.01f || light > 1.01f)
                                throw std::invalid_argument(
                                    "Line model must return grayscale light in [0,1].");
                            // Remove faint paper noise without moving the predicted stroke.
                            float density = std::clamp((.965f - light) / .965f, 0.f, 1.f);
                            const float weight = coverage(x, xTile, width, fadeX) *
                                                 coverage(y, yTile, height, fadeY);
                            auto& pixel = ink[size_t(y) * width + x];
                            pixel = uint8_t(std::min(
                                255l, pixel + std::lround(255 * std::pow(density, .79f) * weight)));
                        }
                }
            }
        return ink;
    }
}
} // namespace forge
