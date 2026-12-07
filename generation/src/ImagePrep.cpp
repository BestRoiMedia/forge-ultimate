// CPU image preparation shared by every inference back end (and by builds without one).
#include "forge/ai/Engine.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace forge::ai {
namespace {
// Pillow-style antialiased resample (bicubic, a = -0.5), separable, 8-bit between passes like Pillow.
double bicubicW(double x) {
    const double a = -0.5;
    x = std::abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
double lanczosW(double x) {
    auto sinc = [](double v) { return v == 0 ? 1.0 : std::sin(3.14159265358979323846 * v) / (3.14159265358979323846 * v); };
    x = std::abs(x);
    return x < 3 ? sinc(x) * sinc(x / 3) : 0.0;
}
// Pillow-style antialiased resample pass (bicubic support 2, or Lanczos support 3), 8-bit between passes like Pillow.
std::vector<uint8_t> resamplePass(const std::vector<uint8_t>& src, int w, int h, int outLen, bool horizontal, bool lanczos = false) {
    const int inLen = horizontal ? w : h;
    const double scale = double(inLen) / outLen, fs = std::max(scale, 1.0), support = (lanczos ? 3.0 : 2.0) * fs;
    const int ow = horizontal ? outLen : w, oh = horizontal ? h : outLen;
    std::vector<uint8_t> out(size_t(ow) * oh * 3);
    for (int o = 0; o < outLen; ++o) {
        const double c = (o + 0.5) * scale;
        const int lo = std::max(0, int(c - support + 0.5)), hi = std::min(inLen, int(c + support + 0.5));
        std::vector<double> wts;
        double sum = 0;
        for (int i = lo; i < hi; ++i) wts.push_back(lanczos ? lanczosW((i - c + 0.5) / fs) : bicubicW((i - c + 0.5) / fs)), sum += wts.back();
        for (double& x : wts) x /= sum;
        const int other = horizontal ? h : w;
        for (int k = 0; k < other; ++k)
            for (int ch = 0; ch < 3; ++ch) {
                double acc = 0;
                for (int i = lo; i < hi; ++i) {
                    const size_t idx = horizontal ? (size_t(k) * w + i) * 3 + ch : (size_t(i) * w + k) * 3 + ch;
                    acc += wts[size_t(i - lo)] * src[idx];
                }
                const size_t oi = horizontal ? (size_t(k) * ow + o) * 3 + ch : (size_t(o) * ow + k) * 3 + ch;
                out[oi] = uint8_t(std::clamp(std::lround(acc), 0L, 255L));
            }
    }
    return out;
}
} // namespace

std::vector<float> DinoV2Encoder::preprocess(const std::vector<uint8_t>& rgb, int w, int h) {
    // resize the shortest edge to 256 (Pillow bicubic), centre crop 224
    const int rw = w <= h ? 256 : int(256.0 * w / h), rh = w <= h ? int(256.0 * h / w) : 256; // truncated, as the reference
    std::vector<uint8_t> a = resamplePass(rgb, w, h, rw, true);
    a = resamplePass(a, rw, h, rh, false);
    const int x0 = (rw - 224) / 2, y0 = (rh - 224) / 2;
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> chw(size_t(3) * 224 * 224);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x)
                chw[(size_t(c) * 224 + y) * 224 + x] = (float(a[(size_t(y0 + y) * rw + x0 + x) * 3 + c]) / 255.0f - mean[c]) / stdv[c];
    return chw;
}

std::vector<float> DinoV3Encoder::preprocess(const std::vector<uint8_t>& rgb, int w, int h, int size) {
    std::vector<uint8_t> a = resamplePass(rgb, w, h, size, true, true);
    a = resamplePass(a, size, h, size, false, true);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> chw(size_t(3) * size * size);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) chw[(size_t(c) * size + y) * size + x] = (float(a[(size_t(y) * size + x) * 3 + c]) / 255.0f - mean[c]) / stdv[c];
    return chw;
}

} // namespace forge::ai
