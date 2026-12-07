#include "forge/SheetReconstruct.hpp"
#include <fstream>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <queue>
#include <stdexcept>
#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;

namespace {

static Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 scale3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double len3(Vec3 v) { return std::sqrt(dot3(v, v)); }
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-11 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}
static Vec3 lerp3(Vec3 a, Vec3 b, double t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
static double smoothstep01(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}
static double wendlandC2(double r) {
    if (r >= 1.0) {
        return 0.0;
    }
    double t = 1.0 - std::max(0.0, r);
    return t * t * t * t * (4.0 * std::max(0.0, r) + 1.0);
}
static double sminPoly(double a, double b, double k) {
    if (k <= 1e-6) {
        return std::min(a, b);
    }
    double h = std::clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}
static double smaxPoly(double a, double b, double k) { return -sminPoly(-a, -b, k); }

struct RawImage {
    int w{0};
    int h{0};
    std::vector<uint8_t> rgba;
    std::vector<float> gray;
};

static RawImage loadNativeImage(const std::string& path) {
    RawImage out;
#ifdef __APPLE__
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.size(), false);
    auto src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) {
        throw std::runtime_error("cannot open reference sheet: " + path);
    }
    auto cgImg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cgImg) {
        throw std::runtime_error("cannot decode reference sheet: " + path);
    }
    int origW = int(CGImageGetWidth(cgImg));
    int origH = int(CGImageGetHeight(cgImg));
    double scale = 1.0;
    if (std::max(origW, origH) > 2048) {
        scale = 2048.0 / double(std::max(origW, origH));
    }
    out.w = std::max(16, int(std::round(origW * scale)));
    out.h = std::max(16, int(std::round(origH * scale)));
    out.rgba.assign(size_t(out.w * out.h * 4), 0);

    auto space = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(
        out.rgba.data(), size_t(out.w), size_t(out.h), 8, size_t(out.w * 4), space,
        CGBitmapInfo(kCGImageAlphaPremultipliedLast) | CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(space);
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, out.w, out.h), cgImg);
    CGContextRelease(ctx);
    CGImageRelease(cgImg);

    out.gray.resize(size_t(out.w * out.h));
    for (int i = 0; i < out.w * out.h; i++) {
        float r = float(out.rgba[size_t(i * 4)]) / 255.0f;
        float g = float(out.rgba[size_t(i * 4 + 1)]) / 255.0f;
        float b = float(out.rgba[size_t(i * 4 + 2)]) / 255.0f;
        out.gray[size_t(i)] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
#else
    throw std::runtime_error("native sheet loading requires Apple ImageIO");
#endif
    return out;
}

// Vignette-compensated + Sobel-stopped studio clay segmentation with 1D morphological isophote-dent
// repair so JPEG block grain and cranial highlight crossings NEVER create horizontal bands!
static void segmentClayPanel(SheetPanel& p, bool isMacroHint) {
    const int W = p.width, H = p.height;
    p.fgMask.assign(size_t(W * H), 1);
    if (W < 12 || H < 12) {
        return;
    }

    bool hasAlphaCutout = false;
    for (int i = 0; i < W * H; i++) {
        if (p.rgba[size_t(i * 4 + 3)] < 128) {
            hasAlphaCutout = true;
            break;
        }
    }
    if (hasAlphaCutout) {
        int minX = W, minY = H, maxX = 0, maxY = 0;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                uint8_t fg = p.rgba[size_t((y * W + x) * 4 + 3)] > 64 ? 1 : 0;
                p.fgMask[size_t(y * W + x)] = fg;
                if (fg) {
                    minX = std::min(minX, x);
                    minY = std::min(minY, y);
                    maxX = std::max(maxX, x);
                    maxY = std::max(maxY, y);
                }
            }
        }
        p.bboxMinX = std::min(minX, maxX);
        p.bboxMinY = std::min(minY, maxY);
        p.bboxMaxX = maxX;
        p.bboxMaxY = maxY;
        return;
    }

    if (isMacroHint) {
        p.touchesAllBorders = true;
        p.bboxMinX = 0;
        p.bboxMinY = 0;
        p.bboxMaxX = W - 1;
        p.bboxMaxY = H - 1;
        return;
    }

    auto rawG = [&](int x, int y) -> float {
        x = std::clamp(x, 0, W - 1);
        y = std::clamp(y, 0, H - 1);
        return p.gray[size_t(y * W + x)];
    };

    // 1. Separable 3x3 Gaussian blur (2 passes) to suppress 8x8 JPEG DCT mosquito noise
    std::vector<float> gSmooth = p.gray, gTmp(size_t(W * H), 0.0f);
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float a = gSmooth[size_t(y * W + std::max(0, x - 1))];
                float b = gSmooth[size_t(y * W + x)];
                float c = gSmooth[size_t(y * W + std::min(W - 1, x + 1))];
                gTmp[size_t(y * W + x)] = 0.25f * a + 0.50f * b + 0.25f * c;
            }
        }
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float a = gTmp[size_t(std::max(0, y - 1) * W + x)];
                float b = gTmp[size_t(y * W + x)];
                float c = gTmp[size_t(std::min(H - 1, y + 1) * W + x)];
                gSmooth[size_t(y * W + x)] = 0.25f * a + 0.50f * b + 0.25f * c;
            }
        }
    }
    auto smG = [&](int x, int y) -> float {
        x = std::clamp(x, 0, W - 1);
        y = std::clamp(y, 0, H - 1);
        return gSmooth[size_t(y * W + x)];
    };

    // 2. Fit bilinear row-by-row studio backdrop field bgField(x, y) across left & right margins
    std::vector<float> cornerSamples;
    for (int y = 1; y < std::min(H / 3, 40); y++) {
        for (int x : {1, 2, 3, 4, W - 5, W - 4, W - 3, W - 2}) {
            if (std::abs(smG(x + 1, y) - smG(x - 1, y)) < 0.012f) {
                cornerSamples.push_back(smG(x, y));
            }
        }
    }
    if (cornerSamples.size() < 8) {
        p.touchesAllBorders = true;
        p.bboxMinX = 0;
        p.bboxMinY = 0;
        p.bboxMaxX = W - 1;
        p.bboxMaxY = H - 1;
        return;
    }
    std::sort(cornerSamples.begin(), cornerSamples.end());
    float topBg = cornerSamples[cornerSamples.size() / 2];

    std::vector<float> bgL(size_t(H), topBg), bgR(size_t(H), topBg);
    float prevL = topBg, prevR = topBg;
    for (int y = 0; y < H; y++) {
        std::vector<float> cL, cR;
        for (int x = 1; x <= 5; x++) {
            float v = smG(x, y);
            if (std::abs(v - topBg) < 0.11f && std::abs(smG(x + 1, y) - smG(x, y)) < 0.012f) {
                cL.push_back(v);
            }
        }
        for (int x = W - 6; x <= W - 2; x++) {
            float v = smG(x, y);
            if (std::abs(v - topBg) < 0.11f && std::abs(smG(x, y) - smG(x - 1, y)) < 0.012f) {
                cR.push_back(v);
            }
        }
        if (!cL.empty()) {
            std::sort(cL.begin(), cL.end());
            prevL = cL[cL.size() / 2];
        }
        if (!cR.empty()) {
            std::sort(cR.begin(), cR.end());
            prevR = cR[cR.size() / 2];
        }
        bgL[size_t(y)] = prevL;
        bgR[size_t(y)] = prevR;
    }
    std::vector<float> sBgL(size_t(H), topBg), sBgR(size_t(H), topBg);
    for (int y = 0; y < H; y++) {
        float sumL = 0.0f, sumR = 0.0f;
        int cnt = 0;
        for (int dy = -14; dy <= 14; dy++) {
            int ny = std::clamp(y + dy, 0, H - 1);
            sumL += bgL[size_t(ny)];
            sumR += bgR[size_t(ny)];
            cnt++;
        }
        sBgL[size_t(y)] = sumL / float(cnt);
        sBgR[size_t(y)] = sumR / float(cnt);
    }

    auto bgField = [&](int x, int y) -> float {
        float t = float(std::clamp(x, 0, W - 1)) / float(std::max(1, W - 1));
        return sBgL[size_t(y)] * (1.0f - t) + sBgR[size_t(y)] * t;
    };

    // 3. 3x3 Sobel gradient magnitude on denoised image
    std::vector<float> sobel(size_t(W * H), 0.0f);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float gx = (smG(x + 1, y - 1) + 2.0f * smG(x + 1, y) + smG(x + 1, y + 1) -
                        smG(x - 1, y - 1) - 2.0f * smG(x - 1, y) - smG(x - 1, y + 1)) *
                       0.125f;
            float gy = (smG(x - 1, y + 1) + 2.0f * smG(x, y + 1) + smG(x + 1, y + 1) -
                        smG(x - 1, y - 1) - 2.0f * smG(x, y - 1) - smG(x + 1, y - 1)) *
                       0.125f;
            sobel[size_t(y * W + x)] = std::hypot(gx, gy);
        }
    }

    // Measure actual backdrop noise floor directly on known studio margin strips
    std::vector<float> bgRes, bgSob;
    for (int y = 2; y < (H * 3) / 4; y++) {
        for (int x : {1, 2, 3, 4, W - 5, W - 4, W - 3, W - 2}) {
            float d = std::abs(gSmooth[size_t(y * W + x)] - bgField(x, y));
            if (d < 0.04f) {
                bgRes.push_back(d);
                bgSob.push_back(sobel[size_t(y * W + x)]);
            }
        }
    }
    float diffThresh = 0.015f, sobelThresh = 0.011f;
    if (bgRes.size() >= 16) {
        std::sort(bgRes.begin(), bgRes.end());
        std::sort(bgSob.begin(), bgSob.end());
        float p96Diff = bgRes[size_t(double(bgRes.size() - 1) * 0.96)];
        float p96Sob = bgSob[size_t(double(bgSob.size() - 1) * 0.96)];
        diffThresh = std::clamp(p96Diff * 2.4f + 0.0045f, 0.0105f, 0.020f);
        sobelThresh = std::clamp(p96Sob * 2.4f + 0.0045f, 0.0080f, 0.0135f);
    }

    auto isBackdropPixel = [&](int x, int y) -> bool {
        size_t i = size_t(y * W + x);
        float diff = std::abs(gSmooth[i] - bgField(x, y));
        return diff < diffThresh && sobel[i] < sobelThresh;
    };

    // 4. Geodesic flood-fill from top, left, and right studio margins (not bottom pedestal!)
    std::vector<uint8_t> extBg(size_t(W * H), 0);
    std::queue<std::pair<int, int>> q;
    auto trySeed = [&](int x, int y) {
        size_t i = size_t(y * W + x);
        if (!extBg[i] && isBackdropPixel(x, y)) {
            extBg[i] = 1;
            q.push({x, y});
        }
    };
    for (int x = 0; x < W; x++) {
        trySeed(x, 0);
        trySeed(x, 1);
    }
    for (int y = 0; y < H; y++) {
        trySeed(0, y);
        trySeed(1, y);
        trySeed(W - 1, y);
        trySeed(W - 2, y);
    }

    const int dx4[4] = {1, -1, 0, 0};
    const int dy4[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        auto [cx, cy] = q.front();
        q.pop();
        float cVal = gSmooth[size_t(cy * W + cx)];
        for (int k = 0; k < 4; k++) {
            int nx = cx + dx4[k], ny = cy + dy4[k];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                size_t ni = size_t(ny * W + nx);
                if (!extBg[ni] && isBackdropPixel(nx, ny) &&
                    std::abs(gSmooth[ni] - cVal) < 0.0095f) {
                    extBg[ni] = 1;
                    q.push({nx, ny});
                }
            }
        }
    }

    std::vector<uint8_t> rawFg(size_t(W * H), 0);
    for (int i = 0; i < W * H; i++) {
        rawFg[size_t(i)] = extBg[size_t(i)] ? 0 : 1;
    }

    auto morphStep = [&](const std::vector<uint8_t>& src, uint8_t targetVal, int r) {
        std::vector<uint8_t> dst = src;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                if (src[size_t(y * W + x)] == targetVal) {
                    continue;
                }
                bool hit = false;
                for (int dy = -r; dy <= r && !hit; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= H) {
                        continue;
                    }
                    for (int dx = -r; dx <= r; dx++) {
                        int nx = x + dx;
                        if (nx >= 0 && nx < W && src[size_t(ny * W + nx)] == targetVal) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    dst[size_t(y * W + x)] = targetVal;
                }
            }
        }
        return dst;
    };

    // Close small gaps + flood exterior 0s to fill all interior facial highlights/holes
    auto dilated = morphStep(rawFg, 1, 4);
    std::vector<uint8_t> outZero(size_t(W * H), 0);
    for (int x = 0; x < W; x++) {
        if (!dilated[size_t(x)]) {
            outZero[size_t(x)] = 1;
            q.push({x, 0});
        }
    }
    for (int y = 0; y < H; y++) {
        if (!dilated[size_t(y * W)]) {
            outZero[size_t(y * W)] = 1;
            q.push({0, y});
        }
        if (!dilated[size_t(y * W + W - 1)]) {
            outZero[size_t(y * W + W - 1)] = 1;
            q.push({W - 1, y});
        }
    }
    while (!q.empty()) {
        auto [cx, cy] = q.front();
        q.pop();
        for (int k = 0; k < 4; k++) {
            int nx = cx + dx4[k], ny = cy + dy4[k];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H && !outZero[size_t(ny * W + nx)] &&
                !dilated[size_t(ny * W + nx)]) {
                outZero[size_t(ny * W + nx)] = 1;
                q.push({nx, ny});
            }
        }
    }
    for (int i = 0; i < W * H; i++) {
        dilated[size_t(i)] = outZero[size_t(i)] ? 0 : 1;
    }
    p.fgMask = morphStep(dilated, 0, 4);

    // Keep largest foreground connected component
    std::vector<int> comp(size_t(W * H), -1);
    int bestComp = -1;
    size_t bestSize = 0;
    int cid = 0;
    for (int i = 0; i < W * H; i++) {
        if (!p.fgMask[size_t(i)] || comp[size_t(i)] >= 0) {
            continue;
        }
        size_t sz = 0;
        comp[size_t(i)] = cid;
        q.push({i % W, i / W});
        while (!q.empty()) {
            auto [cx, cy] = q.front();
            q.pop();
            sz++;
            for (int k = 0; k < 4; k++) {
                int nx = cx + dx4[k], ny = cy + dy4[k];
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                    size_t ni = size_t(ny * W + nx);
                    if (p.fgMask[ni] && comp[ni] < 0) {
                        comp[ni] = cid;
                        q.push({nx, ny});
                    }
                }
            }
        }
        if (sz > bestSize) {
            bestSize = sz;
            bestComp = cid;
        }
        cid++;
    }

    int minX = W, minY = H, maxX = 0, maxY = 0;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t i = size_t(y * W + x);
            p.fgMask[i] = (comp[i] == bestComp) ? 1 : 0;
            if (p.fgMask[i]) {
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
        }
    }

    // 5. Repair any upper-cranium or smooth-highlight isophote crossing dents where clay highlight
    // matched studio backdrop (v in upper 34% convex cranial dome)
    if (maxY > minY + 40 && maxX > minX + 20) {
        int spanH = maxY - minY + 1;
        std::vector<int> rowL(static_cast<size_t>(spanH), W), rowR(static_cast<size_t>(spanH), -1);
        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                if (p.fgMask[size_t(y * W + x)]) {
                    rowL[size_t(y - minY)] = std::min(rowL[size_t(y - minY)], x);
                    rowR[size_t(y - minY)] = std::max(rowR[size_t(y - minY)], x);
                }
            }
        }
        int domeRows = int(0.36 * spanH);
        const int win = 16;
        std::vector<int> dilL = rowL, clL = rowL, dilR = rowR, clR = rowR;
        for (int r = 0; r < domeRows; r++) {
            int mnL = rowL[size_t(r)], mxR = rowR[size_t(r)];
            for (int d = -win; d <= win; d++) {
                int nr = std::clamp(r + d, 0, spanH - 1);
                mnL = std::min(mnL, rowL[size_t(nr)]);
                mxR = std::max(mxR, rowR[size_t(nr)]);
            }
            dilL[size_t(r)] = mnL;
            dilR[size_t(r)] = mxR;
        }
        for (int r = 0; r < domeRows; r++) {
            int mxL = dilL[size_t(r)], mnR = dilR[size_t(r)];
            for (int d = -win; d <= win; d++) {
                int nr = std::clamp(r + d, 0, domeRows - 1);
                mxL = std::max(mxL, dilL[size_t(nr)]);
                mnR = std::min(mnR, dilR[size_t(nr)]);
            }
            clL[size_t(r)] = mxL;
            clR[size_t(r)] = mnR;
            int y = minY + r;
            for (int x = std::max(0, clL[size_t(r)]); x <= std::min(W - 1, clR[size_t(r)]); x++) {
                p.fgMask[size_t(y * W + x)] = 1;
                minX = std::min(minX, x);
                maxX = std::max(maxX, x);
            }
        }
    }

    p.bboxMinX = std::min(minX, maxX);
    p.bboxMinY = std::min(minY, maxY);
    p.bboxMaxX = maxX;
    p.bboxMaxY = maxY;
    p.touchesAllBorders = false;

    if (maxY > minY && maxX > minX) {
        double symErr = 0.0;
        int rows = 0;
        for (int y = minY; y <= maxY; y++) {
            int lx = W, rx = -1;
            for (int x = minX; x <= maxX; x++) {
                if (p.fgMask[size_t(y * W + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx > lx + 6) {
                double mid = 0.5 * double(minX + maxX);
                double dL = mid - lx, dR = rx - mid;
                symErr += std::abs(dL - dR) / std::max(1.0, dL + dR);
                int halfSpan = int(std::min(dL, dR) * 0.75);
                double lumDiff = 0.0;
                for (int dx = 2; dx < halfSpan; dx += 2) {
                    lumDiff += std::abs(rawG(int(mid) - dx, y) - rawG(int(mid) + dx, y));
                }
                if (halfSpan > 4) {
                    symErr += 0.6 * (lumDiff / (double(halfSpan) * 0.5));
                }
                rows++;
            }
        }
        p.symmetryScore = rows > 0 ? std::clamp(1.0 - symErr / rows, 0.0, 1.0) : 0.0;
    }
}

static std::vector<double> regularizeOuterProfile(const std::vector<double>& raw, int closeWin,
                                                  int smoothRad) {
    int n = int(raw.size());
    if (n == 0) {
        return raw;
    }
    std::vector<double> closed = raw;
    if (closeWin > 0) {
        std::vector<double> dil(static_cast<size_t>(n));
        for (int i = 0; i < n; i++) {
            double mx = raw[size_t(i)];
            for (int d = -closeWin; d <= closeWin; d++) {
                mx = std::max(mx, raw[size_t(std::clamp(i + d, 0, n - 1))]);
            }
            dil[size_t(i)] = mx;
        }
        for (int i = 0; i < n; i++) {
            double mn = dil[size_t(i)];
            for (int d = -closeWin; d <= closeWin; d++) {
                mn = std::min(mn, dil[size_t(std::clamp(i + d, 0, n - 1))]);
            }
            closed[size_t(i)] = mn;
        }
    }
    if (smoothRad <= 0) {
        return closed;
    }
    std::vector<double> out(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) {
        double sum = 0.0, wSum = 0.0;
        for (int d = -smoothRad; d <= smoothRad; d++) {
            double w = std::exp(-0.5 * double(d * d) /
                                std::max(0.4, double(smoothRad * smoothRad) * 0.36));
            sum += closed[size_t(std::clamp(i + d, 0, n - 1))] * w;
            wSum += w;
        }
        out[size_t(i)] = sum / wSum;
    }
    return out;
}

struct ClaySfSFields {
    std::vector<float> mesoHeight;
    std::vector<float> microDetail;
};

static ClaySfSFields solveClayShapeFromShading(const SheetPanel& panel, bool fullBleed) {
    const int W = panel.width, H = panel.height;
    ClaySfSFields out;
    out.mesoHeight.assign(size_t(W * H), 0.0f);
    out.microDetail.assign(size_t(W * H), 0.0f);
    if (W < 8 || H < 8) {
        return out;
    }

    auto boxSmooth = [&](const std::vector<float>& src, int rad) {
        std::vector<float> tmp(size_t(W * H), 0.0f), dst(size_t(W * H), 0.0f);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                if (!fullBleed && !panel.fgMask[size_t(y * W + x)]) {
                    tmp[size_t(y * W + x)] = src[size_t(y * W + x)];
                    continue;
                }
                float s = 0.0f;
                int c = 0;
                for (int dx = -rad; dx <= rad; dx++) {
                    int nx = std::clamp(x + dx, 0, W - 1);
                    if (fullBleed || panel.fgMask[size_t(y * W + nx)]) {
                        s += src[size_t(y * W + nx)];
                        c++;
                    }
                }
                tmp[size_t(y * W + x)] = c > 0 ? s / float(c) : src[size_t(y * W + x)];
            }
        }
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                if (!fullBleed && !panel.fgMask[size_t(y * W + x)]) {
                    dst[size_t(y * W + x)] = tmp[size_t(y * W + x)];
                    continue;
                }
                float s = 0.0f;
                int c = 0;
                for (int dy = -rad; dy <= rad; dy++) {
                    int ny = std::clamp(y + dy, 0, H - 1);
                    if (fullBleed || panel.fgMask[size_t(ny * W + x)]) {
                        s += tmp[size_t(ny * W + x)];
                        c++;
                    }
                }
                dst[size_t(y * W + x)] = c > 0 ? s / float(c) : tmp[size_t(y * W + x)];
            }
        }
        return dst;
    };

    int macroRad = std::max(7, std::min(W, H) / 10);
    int mesoRad = std::max(2, std::min(W, H) / 48);
    auto lowPass = boxSmooth(boxSmooth(panel.gray, macroRad), macroRad / 2);
    auto midPass = boxSmooth(panel.gray, mesoRad);

    std::vector<float> rhs(size_t(W * H), 0.0f);
    for (int y = 6; y < H - 6; y++) {
        for (int x = 6; x < W - 6; x++) {
            size_t i = size_t(y * W + x);
            if (!fullBleed) {
                if (!panel.fgMask[i] || !panel.fgMask[i - 6] || !panel.fgMask[i + 6] ||
                    !panel.fgMask[size_t((y - 6) * W + x)] ||
                    !panel.fgMask[size_t((y + 6) * W + x)]) {
                    continue;
                }
            }
            float dMeso = midPass[i] - lowPass[i];
            float dMesoUp = midPass[size_t((y - 1) * W + x)] - lowPass[size_t((y - 1) * W + x)];
            float dMesoDn = midPass[size_t((y + 1) * W + x)] - lowPass[size_t((y + 1) * W + x)];
            float slopeTerm = -(dMesoDn - dMesoUp) * 0.5f;
            rhs[i] = 1.20f * slopeTerm + 0.68f * dMeso;
            out.microDetail[i] = std::clamp((panel.gray[i] - midPass[i]) * 4.5f, -1.0f, 1.0f);
        }
    }

    const float alpha = 0.14f;
    for (int iter = 0; iter < 32; iter++) {
        for (int y = 1; y < H - 1; y++) {
            for (int x = 1; x < W - 1; x++) {
                size_t i = size_t(y * W + x);
                if (!fullBleed && !panel.fgMask[i]) {
                    out.mesoHeight[i] = 0.0f;
                    continue;
                }
                float nb = out.mesoHeight[i - 1] + out.mesoHeight[i + 1] +
                           out.mesoHeight[i - size_t(W)] + out.mesoHeight[i + size_t(W)];
                out.mesoHeight[i] = (nb + rhs[i]) / (4.0f + alpha);
            }
        }
    }

    double sqSum = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < out.mesoHeight.size(); i++) {
        if (fullBleed || panel.fgMask[i]) {
            sqSum += double(out.mesoHeight[i]) * double(out.mesoHeight[i]);
            cnt++;
        }
    }
    float rms = cnt > 0 ? float(std::sqrt(sqSum / double(cnt))) : 1.0f;
    float normScale = rms > 1e-5f ? (0.52f / rms) : 1.0f;
    for (size_t i = 0; i < out.mesoHeight.size(); i++) {
        if (fullBleed || panel.fgMask[i]) {
            out.mesoHeight[i] = std::clamp(out.mesoHeight[i] * normScale, -1.55f, 1.55f);
        }
    }
    return out;
}

struct CropAlignment {
    double uCenter{0.5};
    double vCenter{0.38};
    double uHalfSpan{0.28};
    double vHalfSpan{0.18};
    bool valid{false};
};

static CropAlignment alignMacroEyesToFront(const SheetPanel& front, const SheetPanel& macroEyes) {
    CropAlignment best;
    int fbW = front.bboxMaxX - front.bboxMinX;
    int fbH = front.bboxMaxY - front.bboxMinY;
    if (fbW < 30 || fbH < 40 || macroEyes.width < 20 || macroEyes.height < 20) {
        return best;
    }

    const int TW = 28, TH = 28;
    auto samplePatch = [](const SheetPanel& p, double x0, double y0, double x1, double y1) {
        std::array<float, TW * TH> out{};
        double mean = 0.0;
        for (int ty = 0; ty < TH; ty++) {
            double py = y0 + (double(ty) + 0.5) / TH * (y1 - y0);
            int iy = std::clamp(int(std::round(py)), 0, p.height - 1);
            for (int tx = 0; tx < TW; tx++) {
                double px = x0 + (double(tx) + 0.5) / TW * (x1 - x0);
                int ix = std::clamp(int(std::round(px)), 0, p.width - 1);
                float v = p.gray[size_t(iy * p.width + ix)];
                out[size_t(ty * TW + tx)] = v;
                mean += v;
            }
        }
        mean /= double(TW * TH);
        double norm = 0.0;
        for (float& v : out) {
            v -= float(mean);
            norm += double(v) * double(v);
        }
        float inv = norm > 1e-6 ? float(1.0 / std::sqrt(norm)) : 0.0f;
        for (float& v : out) {
            v *= inv;
        }
        return out;
    };

    auto tpl = samplePatch(macroEyes, 0, 0, macroEyes.width - 1, macroEyes.height - 1);
    double macroAspect = double(macroEyes.width) / double(macroEyes.height);

    double bestNCC = -1.0;
    for (double uHalf : {0.22, 0.26, 0.30, 0.34, 0.38}) {
        double halfPxX = uHalf * fbW;
        double halfPxY = halfPxX / macroAspect;
        double vHalf = halfPxY / fbH;
        for (double vc = 0.22; vc <= 0.46; vc += 0.02) {
            for (double uc = 0.45; uc <= 0.55; uc += 0.025) {
                double cx = front.bboxMinX + uc * fbW;
                double cy = front.bboxMinY + vc * fbH;
                auto cand =
                    samplePatch(front, cx - halfPxX, cy - halfPxY, cx + halfPxX, cy + halfPxY);
                double ncc = 0.0;
                for (size_t k = 0; k < tpl.size(); k++) {
                    ncc += double(tpl[k]) * double(cand[k]);
                }
                if (ncc > bestNCC) {
                    bestNCC = ncc;
                    best = {uc, vc, uHalf, vHalf, true};
                }
            }
        }
    }
    if (bestNCC < 0.20) {
        best.valid = false;
    }
    return best;
}

static float sampleBilinear(const std::vector<float>& grid, int w, int h, double fx, double fy) {
    fx = std::clamp(fx, 0.0, double(w - 1));
    fy = std::clamp(fy, 0.0, double(h - 1));
    int x0 = int(fx), y0 = int(fy);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    double tx = fx - x0, ty = fy - y0;
    float c00 = grid[size_t(y0 * w + x0)], c10 = grid[size_t(y0 * w + x1)];
    float c01 = grid[size_t(y1 * w + x0)], c11 = grid[size_t(y1 * w + x1)];
    return float((c00 * (1 - tx) + c10 * tx) * (1 - ty) + (c01 * (1 - tx) + c11 * tx) * ty);
}

// 3D Sculpted External Ear (Pinna) SDF evaluated in ear-local coordinates (centered at ear root):
// lx = outward lateral (+away from skull), ly = upward (+toward crown), lz = posterior (+toward
// occiput)
static double evalSculptedPinnaSDF(double lx, double ly, double lz, double earW, double earH,
                                   double earDepth) {
    double ca = 0.9816, sa = 0.1908;
    double py = ca * ly - sa * lz;
    double pz = sa * ly + ca * lz;
    double px = lx - 0.18 * pz;

    double ry = std::max(1e-4, 0.49 * earH);
    double rz = std::max(1e-4, 0.49 * earDepth);
    double rx = std::max(1e-4, earW);

    double v = py / ry;
    double widthScale = 0.82 + 0.20 * smoothstep01((v + 1.0) * 0.55);
    double effRz = rz * widthScale;
    double u = pz / effRz;

    double ovalRho = std::hypot(u, v);
    double dInPlane = (ovalRho - 1.0) * std::min(effRz, ry);
    double dThick = std::abs(px - 0.38 * rx) - 0.34 * rx;
    // Exact exterior Euclidean rounded-plate distance (strictly >= max(dInPlane, dThick) outside!)
    double extX = std::max(0.0, dInPlane), extY = std::max(0.0, dThick);
    double dPlate = std::min(std::max(dInPlane, dThick), 0.0) + std::hypot(extX, extY);

    double insideGate = wendlandC2(std::max(0.0, ovalRho - 0.68) / 0.42);
    double ang = std::atan2(v, u);
    // Crisp smooth C-shaped outer Helix rim + Y-shaped Antihelix + Tragus + Concha Cavum
    double helixArcW =
        smoothstep01((ang + 1.25) / 0.50) * (1.0 - smoothstep01((ang - 2.72) / 0.42)) * insideGate;
    double dHelix = std::hypot(dInPlane + 0.13 * effRz, px - 0.66 * rx) - 0.21 * rx * helixArcW;
    double dEar = (helixArcW > 0.03) ? sminPoly(dPlate, dHelix, 0.11 * rx * helixArcW) : dPlate;

    double antiRho = std::hypot(u - 0.06, (v - 0.04) * 0.90);
    double antiArc =
        smoothstep01((ang + 1.30) / 0.48) * (1.0 - smoothstep01((ang - 2.20) / 0.50)) * insideGate;
    double dAnti = std::hypot((antiRho - 0.48) * effRz, px - 0.60 * rx) - 0.16 * rx * antiArc;
    if (antiArc > 0.03) {
        dEar = sminPoly(dEar, dAnti, 0.10 * rx * antiArc);
    }

    // Anterior Tragus prominence guarding ear canal (u ~ -0.60, v ~ -0.18)
    double tragusR = std::hypot((u + 0.58) / 0.22, (v + 0.18) / 0.20);
    if (tragusR < 1.2) {
        dEar -= (1.0 - smoothstep01(tragusR / 1.2)) * 0.18 * rx *
                std::exp(-std::pow((px - 0.58 * rx) / (0.30 * rx), 2.0));
    }

    double conchaR = std::hypot((u + 0.15) / 0.35, (v + 0.08) / 0.36);
    if (conchaR < 1.22) {
        double bowl = (1.0 - smoothstep01(conchaR / 1.22)) * 0.46 * rx;
        dEar += bowl * std::exp(-std::pow((px - 0.54 * rx) / (0.42 * rx), 2.0));
    }
    double scaphaW = std::exp(-std::pow((ovalRho - 0.68) / 0.09, 2.0)) * antiArc;
    dEar += scaphaW * 0.16 * rx * std::exp(-std::pow((px - 0.64 * rx) / (0.30 * rx), 2.0));

    return dEar;
}

} // namespace

std::vector<SheetPanel> loadAndSplitReferenceSheet(const std::string& imagePath,
                                                   bool isMacroDetailSheet) {
    RawImage raw = loadNativeImage(imagePath);
    const int W = raw.w, H = raw.h;
    double aspect = double(W) / double(H);

    std::vector<std::pair<int, int>> colRanges;
    int expectedN = 1;
    if (aspect > 2.45) {
        expectedN = std::clamp(int(std::round(aspect / 0.75)), 3, 6);
    } else if (aspect > 1.62) {
        expectedN = 2;
    }

    if (expectedN > 1) {
        std::vector<int> cuts;
        cuts.push_back(0);
        for (int k = 1; k < expectedN; k++) {
            int nominal = int(std::round(double(k * W) / double(expectedN)));
            int bestX = nominal;
            double bestScore = -1e9;
            for (int x = std::max(8, nominal - 18); x <= std::min(W - 9, nominal + 18); x++) {
                double vertDiff = 0.0, horizJump = 0.0;
                for (int y = 6; y < H - 6; y += 2) {
                    float c = raw.gray[size_t(y * W + x)];
                    vertDiff += std::abs(c - raw.gray[size_t((y + 2) * W + x)]);
                    float flank =
                        0.5f * (raw.gray[size_t(y * W + x - 3)] + raw.gray[size_t(y * W + x + 3)]);
                    horizJump += std::abs(c - flank);
                }
                double score = horizJump / (0.01 + vertDiff);
                if (score > bestScore) {
                    bestScore = score;
                    bestX = x;
                }
            }
            cuts.push_back(bestX);
        }
        cuts.push_back(W);
        for (int k = 0; k < expectedN; k++) {
            int x0 = cuts[size_t(k)] + 6;
            int x1 = cuts[size_t(k + 1)] - 7;
            if (x1 > x0 + 16) {
                colRanges.push_back({x0, x1});
            }
        }
    } else {
        colRanges.push_back({6, W - 7});
    }

    int yTrim0 = 6, yTrim1 = H - 7;
    int pH = std::max(12, yTrim1 - yTrim0 + 1);

    std::vector<SheetPanel> panels;
    for (size_t idx = 0; idx < colRanges.size(); idx++) {
        auto [x0, x1] = colRanges[idx];
        int pW = x1 - x0 + 1;
        SheetPanel sp;
        sp.index = int(idx);
        sp.width = pW;
        sp.height = pH;
        sp.gray.resize(size_t(pW * pH));
        sp.rgba.resize(size_t(pW * pH * 4));
        for (int y = 0; y < pH; y++) {
            int sy = yTrim0 + y;
            for (int x = 0; x < pW; x++) {
                int sx = x0 + x;
                sp.gray[size_t(y * pW + x)] = raw.gray[size_t(sy * W + sx)];
                for (int c = 0; c < 4; c++) {
                    sp.rgba[size_t((y * pW + x) * 4 + c)] = raw.rgba[size_t((sy * W + sx) * 4 + c)];
                }
            }
        }
        segmentClayPanel(sp, isMacroDetailSheet);
        panels.push_back(std::move(sp));
    }

    if (isMacroDetailSheet) {
        const std::array<const char*, 4> defaultMacroRoles = {
            {"macro_eyes", "macro_profile", "macro_jaw", "macro_ear"}};
        for (size_t i = 0; i < panels.size(); i++) {
            panels[i].role = i < 4 ? defaultMacroRoles[i] : "macro_detail";
        }
        return panels;
    }

    int frontIdx = 0;
    double bestSym = -1.0;
    for (size_t i = 0; i < panels.size(); i++) {
        if (panels[i].symmetryScore > bestSym) {
            bestSym = panels[i].symmetryScore;
            frontIdx = int(i);
        }
    }
    panels[size_t(frontIdx)].role = "front";

    int sideIdx = -1;
    bool nosePointsLeft = true;
    double bestProfileSharpness = -1.0;

    for (size_t i = 0; i < panels.size(); i++) {
        if (int(i) == frontIdx) {
            continue;
        }
        const auto& p = panels[i];
        int bh = std::max(1, p.bboxMaxY - p.bboxMinY);
        int yStart = p.bboxMinY + int(0.26 * bh);
        int yEnd = p.bboxMinY + int(0.68 * bh);
        std::vector<int> leftEdge, rightEdge;
        for (int y = yStart; y <= yEnd; y++) {
            int lx = p.width, rx = -1;
            for (int x = p.bboxMinX; x <= p.bboxMaxX; x++) {
                if (p.fgMask[size_t(y * p.width + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx > lx) {
                leftEdge.push_back(lx);
                rightEdge.push_back(rx);
            }
        }
        if (leftEdge.size() < 12) {
            continue;
        }
        double leftRough = 0.0, rightRough = 0.0;
        for (size_t k = 2; k + 2 < leftEdge.size(); k++) {
            leftRough += std::abs(double(leftEdge[k + 2] - 2 * leftEdge[k] + leftEdge[k - 2]));
            rightRough += std::abs(double(rightEdge[k + 2] - 2 * rightEdge[k] + rightEdge[k - 2]));
        }
        double asymRatio =
            std::max(leftRough, rightRough) / std::max(4.0, std::min(leftRough, rightRough));
        double score = (1.0 - p.symmetryScore) * 2.0 + 0.15 * asymRatio;
        if (score > bestProfileSharpness) {
            bestProfileSharpness = score;
            sideIdx = int(i);
            nosePointsLeft = (leftRough >= rightRough);
        }
    }
    if (sideIdx >= 0) {
        panels[size_t(sideIdx)].role = nosePointsLeft ? "side_left" : "side_right";
    }

    bool assignedTQ = false;
    for (size_t i = 0; i < panels.size(); i++) {
        if (panels[i].role == "unknown") {
            if (!assignedTQ) {
                panels[i].role = "three_quarter";
                assignedTQ = true;
            } else {
                panels[i].role = "low_angle";
            }
        }
    }
    return panels;
}

static SheetReconstructResult reconstructSheetsImpl(const SheetReconstructOptions& opts, SheetImplicitVolume* fieldOut) {
    if (opts.turnaroundSheetPath.empty() && opts.referenceImages.empty()) {
        throw std::invalid_argument("reconstruct_sheet requires a turnaround image path");
    }
    SheetReconstructResult result;
    if(opts.referenceImages.empty()){
        result.turnaroundPanels = loadAndSplitReferenceSheet(opts.turnaroundSheetPath, false);
        if (!opts.detailSheetPath.empty())result.detailPanels = loadAndSplitReferenceSheet(opts.detailSheetPath, true);
    }else{
        for(auto role:{"front","side_left","three_quarter","low_angle","macro_eyes","macro_profile","macro_jaw","macro_ear"}){
            auto it=opts.referenceImages.find(role);if(it==opts.referenceImages.end())throw std::runtime_error(std::string("missing explicit reference role: ")+role);
            bool macro=std::string(role).starts_with("macro_");auto panels=loadAndSplitReferenceSheet(it->second,macro);if(panels.size()!=1)throw std::runtime_error("explicit role must identify one cropped image");
            auto panel=std::move(panels.front());panel.role=role;panel.index=int(macro?result.detailPanels.size():result.turnaroundPanels.size());
            (macro?result.detailPanels:result.turnaroundPanels).push_back(std::move(panel));
        }
    }


    const SheetPanel* frontP = nullptr;
    const SheetPanel* sideP = nullptr;
    const SheetPanel* tqP = nullptr;
    bool sideNoseLeft = true;
    for (const auto& p : result.turnaroundPanels) {
        if (p.role == "front" && !frontP) {
            frontP = &p;
        } else if ((p.role == "side_left" || p.role == "side_right") && !sideP) {
            sideP = &p;
            sideNoseLeft = (p.role == "side_left");
        } else if (p.role == "three_quarter" && !tqP) {
            tqP = &p;
        }
    }
    if (!frontP && !result.turnaroundPanels.empty()) {
        frontP = &result.turnaroundPanels[0];
    }
    if (!frontP || frontP->bboxMaxY <= frontP->bboxMinY) {
        throw std::runtime_error("could not extract valid figure silhouette from turnaround sheet");
    }

    const double H = std::clamp(opts.targetHeightM, 0.08, 2.5);
    const double reliefMul = std::clamp(opts.reliefStrength, 0.0, 2.5);

    // =========================================================================
    // 1. Extract Smooth Coronal, Sagittal & 3/4 Profiles + Anatomical Landmarks
    // =========================================================================
    const int NS = 512;
    int fSpanY = std::max(1, frontP->bboxMaxY - frontP->bboxMinY);
    double mPerPxF = H / double(fSpanY);
    double fMidPxX = 0.5 * double(frontP->bboxMinX + frontP->bboxMaxX);

    std::vector<double> halfWidthFull(NS, 0.0);
    std::vector<double> centerOffsetX(NS, 0.0);

    for (int s = 0; s < NS; s++) {
        double v = double(s) / double(NS - 1);
        int py = std::clamp(int(std::round(frontP->bboxMinY + v * fSpanY)), 0, frontP->height - 1);
        int lx = frontP->width, rx = -1;
        for (int x = frontP->bboxMinX; x <= frontP->bboxMaxX; x++) {
            if (frontP->fgMask[size_t(py * frontP->width + x)]) {
                lx = std::min(lx, x);
                rx = std::max(rx, x);
            }
        }
        if (rx >= lx) {
            halfWidthFull[size_t(s)] = 0.5 * double(rx - lx + 1) * mPerPxF;
            centerOffsetX[size_t(s)] = (0.5 * double(lx + rx) - fMidPxX) * mPerPxF;
        }
    }

    // Detect cylindrical pedestal plinth step near bottom (v in [0.85..0.95])
    int plinthStartS = int(0.915 * NS);
    bool hasPlinthStep = false;
    for (int s = int(0.84 * NS); s < int(0.955 * NS); s++) {
        if (halfWidthFull[size_t(s + 3)] - halfWidthFull[size_t(s - 2)] > 0.010 * H) {
            plinthStartS = s;
            hasPlinthStep = true;
            break;
        }
    }

    // Regularize body coronal profile + enforce convex elliptical cranial dome (zero crown cap!)
    {
        int sParietal = int(0.28 * NS);
        double wParietal = 0.0;
        for (int s = int(0.20 * NS); s <= int(0.32 * NS); s++) {
            if (halfWidthFull[size_t(s)] > wParietal) {
                wParietal = halfWidthFull[size_t(s)];
                sParietal = s;
            }
        }
        for (int s = 0; s < sParietal; s++) {
            double u = double(sParietal - s) / std::max(1.0, double(sParietal));
            double domeFloor = wParietal * std::pow(std::max(0.0, 1.0 - u * u), 0.49);
            halfWidthFull[size_t(s)] = std::max(halfWidthFull[size_t(s)], domeFloor);
        }

        std::vector<double> bodyW(halfWidthFull.begin(), halfWidthFull.begin() + plinthStartS);
        auto smoothDome = regularizeOuterProfile(bodyW, 18, 8);
        auto smoothDetail = regularizeOuterProfile(bodyW, 6, 3);
        for (int s = 0; s < plinthStartS; s++) {
            double v = double(s) / double(NS - 1);
            double earZone =
                smoothstep01((v - 0.31) / 0.05) * (1.0 - smoothstep01((v - 0.61) / 0.05));
            halfWidthFull[size_t(s)] =
                smoothDome[size_t(s)] * (1.0 - earZone) + smoothDetail[size_t(s)] * earZone;
        }
        if (hasPlinthStep) {
            double plinthMeanW = 0.0;
            int pCnt = 0;
            for (int s = plinthStartS + 3; s < NS - 2; s++) {
                plinthMeanW += halfWidthFull[size_t(s)];
                pCnt++;
            }
            if (pCnt > 0) {
                plinthMeanW /= pCnt;
                for (int s = plinthStartS; s < NS; s++) {
                    halfWidthFull[size_t(s)] = plinthMeanW;
                }
            }
        }
        centerOffsetX = regularizeOuterProfile(centerOffsetX, 0, 14);
    }

    // Separate ear-free skull/cheek/temple coronal half-width from protruding pinna flare
    std::vector<double> halfWidthSkull = halfWidthFull;
    int earS0 = int(0.32 * NS), earS1 = int(0.61 * NS);
    double wTopEar = halfWidthFull[size_t(earS0)];
    double wBotEar = halfWidthFull[size_t(earS1)];
    for (int s = earS0; s <= earS1; s++) {
        double t = double(s - earS0) / double(earS1 - earS0);
        // Zygomatic cheekbone arch maintains ~96% of temple width around t=0.45 before tapering to
        // jaw
        double skullChord =
            wTopEar * (1.0 - t) + wBotEar * t + 0.005 * H * std::sin(t * 3.14159265);
        halfWidthSkull[size_t(s)] = std::min(halfWidthFull[size_t(s)], skullChord);
    }
    halfWidthSkull = regularizeOuterProfile(halfWidthSkull, 5, 5);

    // Extract 512-row Sagittal Profile [zAnt(v), zPost(v)]
    std::vector<double> zAnt(NS, -0.10 * H), zPost(NS, 0.10 * H);
    double sMidAxisZ_px = 0.0;
    int sSpanY = fSpanY;
    double mPerPxS = mPerPxF;

    if (sideP && sideP->bboxMaxY > sideP->bboxMinY) {
        sSpanY = std::max(1, sideP->bboxMaxY - sideP->bboxMinY);
        mPerPxS = H / double(sSpanY);
        double baseCenterSum = 0.0;
        int baseRows = 0;
        for (int s = plinthStartS + 2; s < NS - 2; s++) {
            double v = double(s) / double(NS - 1);
            int py =
                std::clamp(int(std::round(sideP->bboxMinY + v * sSpanY)), 0, sideP->height - 1);
            int lx = sideP->width, rx = -1;
            for (int x = sideP->bboxMinX; x <= sideP->bboxMaxX; x++) {
                if (sideP->fgMask[size_t(py * sideP->width + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx > lx) {
                baseCenterSum += 0.5 * double(lx + rx);
                baseRows++;
            }
        }
        sMidAxisZ_px =
            baseRows > 0 ? (baseCenterSum / baseRows) : (0.5 * (sideP->bboxMinX + sideP->bboxMaxX));

        std::vector<double> antDepthPos(NS, 0.10 * H);
        for (int s = 0; s < NS; s++) {
            double v = double(s) / double(NS - 1);
            int py =
                std::clamp(int(std::round(sideP->bboxMinY + v * sSpanY)), 0, sideP->height - 1);
            int lx = sideP->width, rx = -1;
            for (int x = sideP->bboxMinX; x <= sideP->bboxMaxX; x++) {
                if (sideP->fgMask[size_t(py * sideP->width + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx >= lx) {
                if (sideNoseLeft) {
                    antDepthPos[size_t(s)] = (sMidAxisZ_px - double(lx)) * mPerPxS;
                    zPost[size_t(s)] = (double(rx) - sMidAxisZ_px) * mPerPxS;
                } else {
                    antDepthPos[size_t(s)] = (double(rx) - sMidAxisZ_px) * mPerPxS;
                    zPost[size_t(s)] = (sMidAxisZ_px - double(lx)) * mPerPxS;
                }
            }
        }
        // Enforce convex elliptical crown dome on sagittal front & back arcs too (zero crown cap!)
        int sDomP = int(0.27 * NS);
        double wAntDom = antDepthPos[size_t(sDomP)], wPostDom = zPost[size_t(sDomP)];
        for (int s = 0; s < sDomP; s++) {
            double u = double(sDomP - s) / std::max(1.0, double(sDomP));
            double fac = std::pow(std::max(0.0, 1.0 - u * u), 0.49);
            antDepthPos[size_t(s)] = std::max(antDepthPos[size_t(s)], wAntDom * fac);
            zPost[size_t(s)] = std::max(zPost[size_t(s)], wPostDom * fac);
        }

        std::vector<double> bodyPost(zPost.begin(), zPost.begin() + plinthStartS);
        bodyPost = regularizeOuterProfile(bodyPost, 18, 9);

        std::vector<double> bodyAntRaw(antDepthPos.begin(), antDepthPos.begin() + plinthStartS);
        // Zero dilation on dome apex or submental neck so chin NEVER dilates downward into a
        // goiter!
        auto antSmoothDome = regularizeOuterProfile(bodyAntRaw, 0, 7);
        auto antSharpFace = regularizeOuterProfile(bodyAntRaw, 1, 1);
        auto antSmoothNeck = regularizeOuterProfile(bodyAntRaw, 0, 5);

        for (int s = 0; s < plinthStartS; s++) {
            double v = double(s) / double(NS - 1);
            double faceW =
                smoothstep01((v - 0.25) / 0.05) * (1.0 - smoothstep01((v - 0.72) / 0.035));
            double neckW = smoothstep01((v - 0.715) / 0.035);
            double domeW = std::max(0.0, 1.0 - faceW - neckW);
            double antVal = antSmoothDome[size_t(s)] * domeW + antSharpFace[size_t(s)] * faceW +
                            antSmoothNeck[size_t(s)] * neckW;
            zPost[size_t(s)] = bodyPost[size_t(s)];
            zAnt[size_t(s)] = -antVal;
        }
        if (hasPlinthStep) {
            double plinthR = halfWidthFull[size_t(NS - 1)];
            for (int s = plinthStartS; s < NS; s++) {
                zAnt[size_t(s)] = -plinthR;
                zPost[size_t(s)] = plinthR;
            }
        }
    } else {
        for (int s = 0; s < NS; s++) {
            zAnt[size_t(s)] = -halfWidthSkull[size_t(s)] * 1.08;
            zPost[size_t(s)] = halfWidthSkull[size_t(s)] * 1.05;
        }
    }

    // Extract 3/4 oblique silhouette constraint (34 deg yaw) when tqP is available
    std::vector<double> tqLeftR(NS, 1e9), tqRightR(NS, 1e9);
    bool hasTQProfile = false;
    if (tqP && tqP->bboxMaxY > tqP->bboxMinY + 30) {
        hasTQProfile = true;
        int tqSpanY = std::max(1, tqP->bboxMaxY - tqP->bboxMinY);
        double mPerPxT = H / double(tqSpanY);
        double baseMidSum = 0.0;
        int bCnt = 0;
        for (int s = plinthStartS + 2; s < NS - 2; s++) {
            double v = double(s) / double(NS - 1);
            int py = std::clamp(int(std::round(tqP->bboxMinY + v * tqSpanY)), 0, tqP->height - 1);
            int lx = tqP->width, rx = -1;
            for (int x = tqP->bboxMinX; x <= tqP->bboxMaxX; x++) {
                if (tqP->fgMask[size_t(py * tqP->width + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx > lx) {
                baseMidSum += 0.5 * double(lx + rx);
                bCnt++;
            }
        }
        double tqAxisX = bCnt > 0 ? (baseMidSum / bCnt) : (0.5 * (tqP->bboxMinX + tqP->bboxMaxX));
        for (int s = 0; s < NS; s++) {
            double v = double(s) / double(NS - 1);
            int py = std::clamp(int(std::round(tqP->bboxMinY + v * tqSpanY)), 0, tqP->height - 1);
            int lx = tqP->width, rx = -1;
            for (int x = tqP->bboxMinX; x <= tqP->bboxMaxX; x++) {
                if (tqP->fgMask[size_t(py * tqP->width + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            if (rx >= lx) {
                tqLeftR[size_t(s)] = (tqAxisX - double(lx)) * mPerPxT;
                tqRightR[size_t(s)] = (double(rx) - tqAxisX) * mPerPxT;
            }
        }
        tqLeftR = regularizeOuterProfile(tqLeftR, 14, 6);
        tqRightR = regularizeOuterProfile(tqRightR, 14, 6);
    }

    // =========================================================================
    // 2. Detect Precision Craniofacial Landmarks Directly from Profile & Front
    // =========================================================================
    int radixS = int(0.36 * NS), browS = int(0.31 * NS), noseTipS = int(0.47 * NS);
    int subnasaleS = int(0.515 * NS), upperLipS = int(0.555 * NS), stomionS = int(0.578 * NS);
    int lowerLipS = int(0.600 * NS), mentolabialS = int(0.630 * NS), chinS = int(0.680 * NS);
    int submentalS = int(0.725 * NS);

    {
        // Nasal tip = furthest anterior point (-Z minimum) in mid-face [0.38..0.56]
        double minTipZ = 1e9;
        for (int s = int(0.38 * NS); s <= int(0.56 * NS); s++) {
            if (zAnt[size_t(s)] < minTipZ) {
                minTipZ = zAnt[size_t(s)];
                noseTipS = s;
            }
        }
        // Radix = deepest bridge recess (+Z local max) above nose tip [0.29..noseTip-0.04]
        double maxRadZ = -1e9;
        for (int s = int(0.29 * NS); s <= std::max(int(0.30 * NS), noseTipS - int(0.04 * NS));
             s++) {
            if (zAnt[size_t(s)] > maxRadZ) {
                maxRadZ = zAnt[size_t(s)];
                radixS = s;
            }
        }
        // Supraorbital brow peak = local anterior minimum above radix
        double minBrowZ = 1e9;
        for (int s = std::max(int(0.24 * NS), radixS - int(0.065 * NS)); s <= radixS - 2; s++) {
            if (zAnt[size_t(s)] < minBrowZ) {
                minBrowZ = zAnt[size_t(s)];
                browS = s;
            }
        }
        // Subnasale = local recess immediately below nose tip
        double maxSubZ = -1e9;
        for (int s = noseTipS + 3; s <= std::min(NS - 1, noseTipS + int(0.065 * NS)); s++) {
            if (zAnt[size_t(s)] > maxSubZ) {
                maxSubZ = zAnt[size_t(s)];
                subnasaleS = s;
            }
        }
        // Upper lip peak
        double minULZ = 1e9;
        for (int s = subnasaleS + 2; s <= std::min(NS - 1, subnasaleS + int(0.055 * NS)); s++) {
            if (zAnt[size_t(s)] < minULZ) {
                minULZ = zAnt[size_t(s)];
                upperLipS = s;
            }
        }
        // Oral stomion cleft (local recess / inflection below upper lip)
        double maxStomZ = -1e9;
        for (int s = upperLipS + 2; s <= std::min(NS - 1, upperLipS + int(0.040 * NS)); s++) {
            double detrend = zAnt[size_t(s)] - 0.5 * (zAnt[size_t(s - 3)] + zAnt[size_t(s + 3)]);
            if (detrend > maxStomZ) {
                maxStomZ = detrend;
                stomionS = s;
            }
        }
        // Lower lip peak
        double minLLZ = 1e9;
        for (int s = stomionS + 2; s <= std::min(NS - 1, stomionS + int(0.038 * NS)); s++) {
            if (zAnt[size_t(s)] < minLLZ) {
                minLLZ = zAnt[size_t(s)];
                lowerLipS = s;
            }
        }
        // Mentolabial sulcus (recess between lower lip and chin)
        double maxMentoZ = -1e9;
        for (int s = lowerLipS + 2; s <= std::min(NS - 1, lowerLipS + int(0.050 * NS)); s++) {
            if (zAnt[size_t(s)] > maxMentoZ) {
                maxMentoZ = zAnt[size_t(s)];
                mentolabialS = s;
            }
        }
        // Chin pogonion
        double minChinZ = 1e9;
        for (int s = mentolabialS + 2;
             s <= std::min(plinthStartS - 8, mentolabialS + int(0.075 * NS)); s++) {
            if (zAnt[size_t(s)] < minChinZ) {
                minChinZ = zAnt[size_t(s)];
                chinS = s;
            }
        }
        submentalS = std::min(plinthStartS - 4, chinS + int(0.042 * NS));
    }

    double vBrow = double(browS) / double(NS - 1);
    double vRadix = double(radixS) / double(NS - 1);
    double vNoseTip = double(noseTipS) / double(NS - 1);
    double vSub = double(subnasaleS) / double(NS - 1);
    double vULip = double(upperLipS) / double(NS - 1);
    double vStomion = double(stomionS) / double(NS - 1);
    double vLLip = double(lowerLipS) / double(NS - 1);
    double vMento = double(mentolabialS) / double(NS - 1);
    double vChin = double(chinS) / double(NS - 1);
    double vSubmental = double(submentalS) / double(NS - 1);

    // Measure exact bilateral palpebral fissure (eye slit) row & interpupillary spacing on frontP
    // Search strictly BELOW the eyebrow shadow (starting at vRadix + 0.006) so eyes never lock to
    // brows!
    double vEye = std::clamp(vRadix + 0.020, 0.35, 0.44);
    double xEyeHalfM = 0.35 * halfWidthSkull[size_t(radixS)];
    {
        int fBoxW = std::max(1, frontP->bboxMaxX - frontP->bboxMinX);
        double bestDarkScore = 1e9;
        for (double vc = std::max(vBrow + 0.052, vRadix + 0.006); vc <= vNoseTip - 0.042;
             vc += 0.004) {
            int py =
                std::clamp(int(std::round(frontP->bboxMinY + vc * fSpanY)), 1, frontP->height - 2);
            for (double uOff = 0.145; uOff <= 0.225; uOff += 0.008) {
                int lx = std::clamp(int(std::round(fMidPxX - uOff * fBoxW)), 2, frontP->width - 3);
                int rx = std::clamp(int(std::round(fMidPxX + uOff * fBoxW)), 2, frontP->width - 3);
                double lum = 0.0;
                for (int dx = -3; dx <= 3; dx++) {
                    lum += frontP->gray[size_t(py * frontP->width + lx + dx)] +
                           frontP->gray[size_t(py * frontP->width + rx + dx)];
                }
                lum /= 14.0;
                if (lum < bestDarkScore) {
                    bestDarkScore = lum;
                    vEye = vc;
                    xEyeHalfM = uOff * double(fBoxW) * mPerPxF;
                }
            }
        }
    }

    // Measure exact ear vertical span & Z center
    double vEarTop = 0.345, vEarBot = 0.595;
    for (int s = int(0.30 * NS); s < int(0.46 * NS); s++) {
        if (halfWidthFull[size_t(s)] - halfWidthSkull[size_t(s)] > 0.004 * H) {
            vEarTop = std::max(0.32, double(s - 3) / double(NS - 1));
            break;
        }
    }
    for (int s = int(0.64 * NS); s > int(0.46 * NS); s--) {
        if (halfWidthFull[size_t(s)] - halfWidthSkull[size_t(s)] > 0.004 * H) {
            vEarBot = std::min(0.63, double(s + 3) / double(NS - 1));
            break;
        }
    }
    if (!opts.landmarkAtlasPath.empty()) {
        // The atlas triangulation uses all nine source panels, including detail and rear.
        // Transfer its calibrated frontal projection to this independently segmented image.
        J atlas;std::ifstream(opts.landmarkAtlasPath)>>atlas;
        double aw=0,ah=0;for(auto& r:atlas.at("references"))if(r.at("id")=="front"){aw=r.at("width");ah=r.at("height");}
        if(aw<=0||ah<=0)throw std::runtime_error("landmark atlas lacks calibrated front reference");
        std::map<std::string,std::pair<double,double>> uv;
        for(auto& view:atlas.at("views"))if(view.at("id")=="front")for(auto& p:view.at("residuals")){auto q=p.at("projected_px");uv[p.at("name")]=std::pair{double(q[0])/aw,double(q[1])/ah};}
        auto y=[&](const char* name,double fallback){auto it=uv.find(name);return it==uv.end()?fallback:std::clamp((it->second.second*frontP->height-frontP->bboxMinY)/fSpanY,.02,.95);};
        vBrow=.5*(y("brow_left",vBrow)+y("brow_right",vBrow));vRadix=y("nose_root",vRadix);
        vEye=.5*(y("eye_left",vEye)+y("eye_right",vEye));vNoseTip=y("nose_tip",vNoseTip);vSub=y("subnasale",vSub);
        vULip=y("upper_lip",vULip);vStomion=y("mouth_center",vStomion);vLLip=y("lower_lip",vLLip);vChin=y("chin",vChin);
        vSubmental=y("under_chin",vSubmental);vMento=.5*(vLLip+vChin);vEarTop=y("ear_right_top",vEarTop);vEarBot=y("ear_right_lobe",vEarBot);
        if(uv.contains("eye_left")&&uv.contains("eye_right"))xEyeHalfM=.5*std::abs(uv["eye_left"].first-uv["eye_right"].first)*frontP->width*mPerPxF;
        browS=int(vBrow*(NS-1));radixS=int(vRadix*(NS-1));noseTipS=int(vNoseTip*(NS-1));subnasaleS=int(vSub*(NS-1));upperLipS=int(vULip*(NS-1));stomionS=int(vStomion*(NS-1));lowerLipS=int(vLLip*(NS-1));mentolabialS=int(vMento*(NS-1));chinS=int(vChin*(NS-1));submentalS=int(vSubmental*(NS-1));
    }
    const double yEarTop = H * (1.0 - vEarTop);
    const double yEarBot = H * (1.0 - vEarBot);
    const double yEarMid = 0.5 * (yEarTop + yEarBot);
    const double earHeightM = std::max(0.04 * H, yEarTop - yEarBot);

    // =========================================================================
    // 3. Solve Multi-Scale Screened-Poisson SfS on Turnaround & Macro Sheets
    // =========================================================================
    ClaySfSFields frontSfS, sideSfS, macroEyesSfS, macroJawSfS, macroEarSfS;
    CropAlignment eyesAlign;
    const SheetPanel* macroEyesP = nullptr;
    const SheetPanel* macroJawP = nullptr;
    const SheetPanel* macroEarP = nullptr;

    if (reliefMul > 1e-4) {
        frontSfS = solveClayShapeFromShading(*frontP, false);
        if (sideP) {
            sideSfS = solveClayShapeFromShading(*sideP, false);
        }
        for (const auto& dp : result.detailPanels) {
            if (dp.role == "macro_eyes" && !macroEyesP) {
                macroEyesP = &dp;
            } else if (dp.role == "macro_jaw" && !macroJawP) {
                macroJawP = &dp;
            } else if (dp.role == "macro_ear" && !macroEarP) {
                macroEarP = &dp;
            }
        }
        if (macroEyesP) {
            macroEyesSfS = solveClayShapeFromShading(*macroEyesP, true);
            eyesAlign = alignMacroEyesToFront(*frontP, *macroEyesP);
        }
        if (macroJawP) {
            macroJawSfS = solveClayShapeFromShading(*macroJawP, true);
        }
        if (macroEarP) {
            macroEarSfS = solveClayShapeFromShading(*macroEarP, true);
        }
    }

    // Ultra-smooth cheek/forehead/jaw anterior baseline (zero lip/nose ripples on lateral cheeks!)
    std::vector<double> zCheekBase = zAnt;
    {
        int sStart = std::max(0, radixS - 6);
        int sEnd = std::min(NS - 1, submentalS + 6);
        double z0Ref = zAnt[size_t(sStart)] + 0.008 * H;
        double zChinRef = zAnt[size_t(chinS)] + 0.018 * H;
        double zNeckRef = zAnt[size_t(sEnd)];
        for (int s = sStart; s <= sEnd; s++) {
            double zEnv = 0.0;
            if (s <= chinS) {
                double t = double(s - sStart) / std::max(1.0, double(chinS - sStart));
                zEnv = z0Ref * (1.0 - t) + zChinRef * t;
            } else {
                double t = double(s - chinS) / std::max(1.0, double(sEnd - chinS));
                zEnv = zChinRef * (1.0 - t) + zNeckRef * t;
            }
            zCheekBase[size_t(s)] = std::max(zAnt[size_t(s)], zEnv);
        }
        std::vector<double> smCheek(zCheekBase.begin(), zCheekBase.begin() + plinthStartS);
        smCheek = regularizeOuterProfile(smCheek, 0, 18);
        for (int s = 0; s < plinthStartS; s++) {
            zCheekBase[size_t(s)] = smCheek[size_t(s)];
        }
    }

    // =========================================================================
    // 4. Evaluate Full 3D Volumetric Craniofacial + Pinna + Neck SDF
    // =========================================================================
    const int gy = std::clamp(opts.gridResolution, 96, 288);
    double maxHalfX = 0.0, minZ = 0.0, maxZ = 0.0;
    for (int s = 0; s < NS; s++) {
        maxHalfX = std::max(maxHalfX, halfWidthFull[size_t(s)]);
        minZ = std::min(minZ, zAnt[size_t(s)]);
        maxZ = std::max(maxZ, zPost[size_t(s)]);
    }
    double pad = 0.030 * H;
    Vec3 bLo{-maxHalfX - pad, -pad, minZ - pad};
    Vec3 bHi{maxHalfX + pad, H + pad, maxZ + pad};
    double pitch = (bHi.y - bLo.y) / double(gy - 1);
    const int gx = std::clamp(int(std::ceil((bHi.x - bLo.x) / pitch)) + 1, 64, 260);
    const int gz = std::clamp(int(std::ceil((bHi.z - bLo.z) / pitch)) + 1, 64, 260);
    Vec3 step{(bHi.x - bLo.x) / double(gx - 1), (bHi.y - bLo.y) / double(gy - 1),
              (bHi.z - bLo.z) / double(gz - 1)};

    auto gIdx = [&](int x, int y, int z) -> size_t { return size_t((y * gz + z) * gx + x); };
    auto gPos = [&](int x, int y, int z) -> Vec3 {
        return {bLo.x + double(x) * step.x, bLo.y + double(y) * step.y, bLo.z + double(z) * step.z};
    };

    double yTrimBottom = (opts.keepPedestal || !hasPlinthStep)
                             ? 0.0
                             : (H * (1.0 - double(plinthStartS - 2) / double(NS - 1)));
    std::vector<float> sdf(size_t(gx * gy * gz), 1.0f);

    const double yEye = H * (1.0 - vEye);
    const double yBrow = H * (1.0 - vBrow);
    const double ySub = H * (1.0 - vSub);
    const double yStomion = H * (1.0 - vStomion);
    const double yULip = H * (1.0 - vULip);
    const double yLLip = H * (1.0 - vLLip);
    const double yChin = H * (1.0 - vChin);
    const double ySubmental = H * (1.0 - vSubmental);
    const double yNoseTip = H * (1.0 - vNoseTip);
    const double rGlobe = 0.029 * H;
    const double xAla = 0.54 * xEyeHalfM;
    const double xMouth = 0.80 * xEyeHalfM;

    const double fBoxW = std::max(1.0, double(frontP->bboxMaxX - frontP->bboxMinX));
    const double fBoxH = std::max(1.0, double(frontP->bboxMaxY - frontP->bboxMinY));
    const double cosTQ = std::cos(34.0 * 3.14159265 / 180.0);
    const double sinTQ = std::sin(34.0 * 3.14159265 / 180.0);

    int earMidS = int(0.5 * (vEarTop + vEarBot) * (NS - 1));
    double skullAtEarMid = halfWidthSkull[size_t(std::clamp(earMidS, 0, NS - 1))];
    double fullAtEarMid = halfWidthFull[size_t(std::clamp(earMidS, 0, NS - 1))];
    double earOutSpan = std::max(0.018 * H, fullAtEarMid - skullAtEarMid + 0.006 * H);
    double zEarCenter =
        0.25 * zCheekBase[size_t(earMidS)] + 0.35 * zPost[size_t(earMidS)] + 0.022 * H;
    double earDepthM = 0.56 * earHeightM;

    // True 3D Ellipsoidal Crown Dome Anchor at vParietal = 0.26 (eliminates flat top slice / cap!)
    const int domeBaseS = int(0.26 * NS);
    const double yDomeBase = H * (1.0 - double(domeBaseS) / double(NS - 1));
    const double hDomeSpan = std::max(0.05 * H, H - yDomeBase);
    const double aDomeBase = halfWidthSkull[size_t(domeBaseS)];
    const double z0DomeBase =
        0.26 * zCheekBase[size_t(domeBaseS)] + 0.36 * zPost[size_t(domeBaseS)];
    const double bAntDomeBase = std::max(1e-4, z0DomeBase - zAnt[size_t(domeBaseS)]);
    const double bPostDomeBase = std::max(1e-4, zPost[size_t(domeBaseS)] - z0DomeBase);
    const double xCenDome = centerOffsetX[size_t(domeBaseS)];

    for (int yi = 1; yi < gy - 1; yi++) {
        double wy = bLo.y + double(yi) * step.y;
        if (wy < yTrimBottom || wy > H + 0.02 * H) {
            continue;
        }
        // Above yDomeBase + 0.03*H: pure 3D ellipsoid dome; across [yDomeBase - 0.03*H .. yDomeBase
        // + 0.03*H]: C2 cross-fade!
        if (wy > yDomeBase + 0.030 * H) {
            double uY = (wy - yDomeBase) / hDomeSpan;
            for (int zi = 1; zi < gz - 1; zi++) {
                double wz = bLo.z + double(zi) * step.z;
                double dzD = wz - z0DomeBase;
                double bSideD = (dzD < 0.0) ? bAntDomeBase : bPostDomeBase;
                for (int xi = 1; xi < gx - 1; xi++) {
                    double wx = bLo.x + double(xi) * step.x - xCenDome;
                    double uX = std::abs(wx) / std::max(1e-4, aDomeBase);
                    double uZ = std::abs(dzD) / bSideD;
                    double rho3 = std::sqrt(uX * uX + uZ * uZ + uY * uY);
                    double dDome = (rho3 - 1.0) * std::min({aDomeBase, bSideD, hDomeSpan});
                    sdf[gIdx(xi, yi, zi)] = float(std::max(dDome, yTrimBottom - wy));
                }
            }
            continue;
        }
        double domeCrossBlend = smoothstep01((wy - (yDomeBase - 0.030 * H)) / (0.060 * H));
        double vNorm = std::clamp((H - wy) / H, 0.0, 1.0);
        double fs = vNorm * double(NS - 1);
        int s0 = std::clamp(int(fs), 0, NS - 2);
        double st = fs - s0;
        auto interp = [&](const std::vector<double>& arr) {
            return arr[size_t(s0)] * (1.0 - st) + arr[size_t(s0 + 1)] * st;
        };

        double aSkull = interp(halfWidthSkull);
        double aFull = interp(halfWidthFull);
        double xCen = interp(centerOffsetX);
        double zA_mid = interp(zAnt);
        double zA_cheek = interp(zCheekBase);
        double zP = interp(zPost);
        if (aFull < 1e-4) {
            continue;
        }

        bool isPlinth = hasPlinthStep && (s0 >= plinthStartS);
        double z0 = isPlinth ? (0.5 * (zA_mid + zP)) : (0.26 * zA_cheek + 0.36 * zP);

        double noseFrac = std::clamp((vNorm - (vRadix - 0.015)) /
                                         std::max(0.04, (vSub + 0.015) - (vRadix - 0.015)),
                                     0.0, 1.0);
        double wNose = aSkull * (0.11 + 0.14 * std::pow(noseFrac, 1.30));

        // Zygomatic malar arch fullness (v in [0.39..0.53]) vs sub-zygomatic buccal hollow
        double zygoV = std::exp(-std::pow((vNorm - (vNoseTip - 0.02)) / 0.065, 2.0));
        double jawCornerV = std::exp(-std::pow((vNorm - (vChin - 0.025)) / 0.065, 2.0));
        double neckV = smoothstep01((vNorm - vSubmental) / 0.045) *
                       (1.0 - smoothstep01((vNorm - 0.89) / 0.03));

        double tqLimL = hasTQProfile ? interp(tqLeftR) : 1e9;
        double tqLimR = hasTQProfile ? interp(tqRightR) : 1e9;

        for (int zi = 1; zi < gz - 1; zi++) {
            double wz = bLo.z + double(zi) * step.z;

            for (int xi = 1; xi < gx - 1; xi++) {
                double wx = bLo.x + double(xi) * step.x - xCen;
                double absX = std::abs(wx);

                if (isPlinth) {
                    double bR = std::max(1e-4, 0.5 * (zP - zA_mid));
                    double rho = std::hypot(absX / aFull, (wz - z0) / bR);
                    double baseDist = (rho - 1.0) * std::min(aFull, bR);
                    // Subtle machined bevel on top edge of plinth
                    double capDist = std::max(yTrimBottom - wy, wy - H);
                    sdf[gIdx(xi, yi, zi)] = float(std::max(baseDist, capDist));
                    continue;
                }

                // 1. Craniofacial & Cervical Base Solid (Midline x=0 locked to exact zAnt(v),
                // compact C2 Wendland falloff so lip/nose profile ripples NEVER streak the cheeks!)
                double midProtrusion = std::max(0.0, zA_cheek - zA_mid);
                double muzzleBlend = smoothstep01((vNorm - (vSub - 0.008)) / 0.024);
                double halfSpanX =
                    (1.0 - muzzleBlend) * (wNose * 1.55) + muzzleBlend * (xMouth * 1.28);
                double midRidge = wendlandC2(absX / std::max(1e-4, halfSpanX));
                double localZAnt = zA_cheek - midProtrusion * midRidge;

                // Zygomatic cheekbone forward-lateral sweep + buccal hollow beneath it
                double zygoX = std::exp(-std::pow((absX - 0.68 * aSkull) / (0.24 * aSkull), 2.0));
                localZAnt -= 0.0085 * H * zygoV * zygoX;
                double buccalV = std::exp(-std::pow((vNorm - vStomion) / 0.060, 2.0));
                double buccalX = std::exp(-std::pow((absX - 0.64 * aSkull) / (0.20 * aSkull), 2.0));
                localZAnt += 0.0055 * H * buccalV * buccalX;

                double bAnt = std::max(1e-4, z0 - localZAnt);
                double bPost = std::max(1e-4, zP - z0);
                double dz = wz - z0;
                double bSide = (dz < 0.0) ? bAnt : bPost;

                // Slight squareness at gonial jaw & zygoma (pExp ~ 2.28), rounder at cranium & neck
                double pExp = 2.04 + 0.28 * std::max(zygoV, jawCornerV) * (dz < 0.0 ? 1.0 : 0.4);
                double uX = absX / std::max(1e-4, aSkull);
                double uZ = std::abs(dz) / bSide;
                double rho = std::pow(std::pow(uX, pExp) + std::pow(uZ, pExp), 1.0 / pExp);
                double dHead = (rho - 1.0) * std::min(aSkull, bSide);

                // Apply soft 3/4 oblique silhouette carving on skull/cheek/jaw (excluding nose tip
                // & ears)
                if (hasTQProfile && vNorm < (fieldOut?vChin+.02:.86)) {
                    // Camera at {-0.56, 0, -0.83}: screenRight = {-cos34, 0, +sin34}
                    // Symmetric bilateral check (enforces oblique temporal & buccal plane
                    // flatness!)
                    double uOblAnt = absX * cosTQ + (-dz) * sinTQ;
                    double dTQ = uOblAnt - (tqLimL + 0.006 * H);
                    if(fieldOut)dTQ-=(smoothstep01((vNorm-vChin+.04)/.06))*H;
                    if (absX > 0.24 * aSkull && dz < 0.02 * H) {
                        dHead = smaxPoly(dHead, dTQ * 0.65, 0.012 * H);
                    }
                }

                // 2. Orbital Cavities + Flush-Seated 3D Eyeballs + Tarsal Eyelids + Brow + Glabella
                if (wy > yNoseTip - 0.015 * H && wy < yBrow + 0.055 * H && wz < z0) {
                    // Superciliary brow arch anchored to local curved forehead surface
                    double browArchY =
                        yBrow +
                        0.007 * H *
                            std::sin(std::clamp(absX / (1.55 * xEyeHalfM), 0.0, 1.0) * 3.14159);
                    double browSpan = smoothstep01(1.0 - absX / (1.58 * xEyeHalfM)) *
                                      smoothstep01((absX - 0.04 * aSkull) / (0.06 * aSkull));
                    double browBump =
                        std::exp(-std::pow((wy - browArchY) / (0.014 * H), 2.0)) * browSpan;
                    dHead -= 0.0038 * H * browBump;

                    // Corrugator glabellar scowl vertical twin furrows
                    double glabY =
                        std::exp(-std::pow((wy - (yBrow - 0.002 * H)) / (0.024 * H), 2.0));
                    double glabX =
                        std::exp(-std::pow((absX - 0.16 * xEyeHalfM) / (0.075 * xEyeHalfM), 2.0));
                    dHead += 0.0028 * H * glabY * glabX;

                    // Subtle superior-medial orbital recess right under brow (never digging pits
                    // below eye!)
                    double dxE = absX - xEyeHalfM;
                    double dyE = wy - yEye;
                    double supHollow = std::exp(-std::pow(dxE / (0.46 * xEyeHalfM), 2.0)) *
                                       std::exp(-std::pow((dyE - 0.010 * H) / (0.011 * H), 2.0));
                    dHead += 0.0046 * H * supHollow;

                    // Seat eyeball flush with curved face at x = xEyeHalfM!
                    double uEyeCenter = std::min(0.92, xEyeHalfM / std::max(1e-4, aSkull));
                    double zSurfAtEye =
                        z0 - bAnt * std::pow(std::max(0.0, 1.0 - std::pow(uEyeCenter, pExp)),
                                             1.0 / pExp);
                    double zGlobeCenter = zSurfAtEye + 0.0035 * H + rGlobe;

                    double dGlobe =
                        std::sqrt(dxE * dxE + dyE * dyE + std::pow(wz - zGlobeCenter, 2.0)) -
                        rGlobe;
                    double eyeHorizMask = wendlandC2(std::abs(dxE) / (0.56 * xEyeHalfM));
                    if (eyeHorizMask > 0.005) {
                        double canthalTilt = 0.065 * dxE;
                        double slitHalfH =
                            0.0044 * H *
                            std::max(0.0, 1.0 - std::pow(dxE / (0.45 * xEyeHalfM), 2.0));
                        // Smooth upper & lower eyelid rims wrapping cornea with open almond
                        // aperture
                        double upperLidOverhang =
                            std::exp(-std::pow(
                                (dyE - canthalTilt - slitHalfH * 1.15) / (0.0030 * H), 2.0)) *
                            eyeHorizMask;
                        double lowerLidRim =
                            std::exp(-std::pow(
                                (dyE - canthalTilt + slitHalfH * 1.10) / (0.0026 * H), 2.0)) *
                            eyeHorizMask;
                        dHead = sminPoly(dHead, dGlobe, 0.0032 * H);
                        dHead -= (0.0026 * H * upperLidOverhang + 0.0016 * H * lowerLidRim);

                        // Classical sculptor's iris limbus groove & central pupil recess inside
                        // open slit!
                        if (std::abs(dyE - canthalTilt) < slitHalfH * 1.05) {
                            double irisR = std::hypot(dxE, dyE - canthalTilt * 0.4) / (0.0115 * H);
                            double limbusRing = std::exp(-std::pow((irisR - 0.92) / 0.18, 2.0));
                            double pupilPit =
                                (irisR < 0.42) ? (1.0 - smoothstep01(irisR / 0.42)) : 0.0;
                            dHead += 0.0012 * H * limbusRing + 0.0018 * H * pupilPit;
                        }

                        // Medial/lateral corner shadow + supratarsal crease + subtle lower
                        // tear-trough
                        double foldCrease =
                            std::exp(
                                -std::pow((dyE - canthalTilt - 0.0115 * H) / (0.0026 * H), 2.0)) *
                            eyeHorizMask;
                        double bagPuff =
                            std::exp(
                                -std::pow((dyE - canthalTilt + 0.0120 * H) / (0.0050 * H), 2.0)) *
                            eyeHorizMask;
                        double tearTrough =
                            std::exp(
                                -std::pow((dyE - canthalTilt + 0.0190 * H) / (0.0038 * H), 2.0)) *
                            eyeHorizMask;
                        dHead += 0.0022 * H * foldCrease + 0.0015 * H * tearTrough -
                                 0.0014 * H * bagPuff;
                    }
                }

                // 3. Nasal Alar-Facial Crease & Paired Inferior Nostril Cavities (zero protruding
                // spheres!)
                if (wy > ySub - 0.012 * H && wy < yNoseTip + 0.028 * H && wz < z0 &&
                    absX < 1.55 * xAla) {
                    double alaY = ySub + 0.011 * H;
                    double alarFlare =
                        std::exp(-std::pow((absX - 0.78 * xAla) / (0.24 * xAla), 2.0)) *
                        std::exp(-std::pow((wy - alaY) / (0.013 * H), 2.0));
                    double alarCrease =
                        std::exp(-std::pow((absX - 1.08 * xAla) / (0.14 * xAla), 2.0)) *
                        std::exp(-std::pow((wy - alaY) / (0.014 * H), 2.0));
                    dHead += 0.0024 * H * alarCrease - 0.0018 * H * alarFlare;

                    double dNostril =
                        std::sqrt(std::pow((absX - 0.50 * xAla) / (0.22 * xAla), 2.0) +
                                  std::pow((wy - (ySub + 0.0035 * H)) / (0.0055 * H), 2.0) +
                                  std::pow((wz - (localZAnt + 0.005 * H)) / (0.008 * H), 2.0));
                    if (dNostril < 1.1) {
                        dHead += 0.0038 * H * (1.0 - smoothstep01(dNostril / 1.1));
                    }
                }

                // 4. Oral Barrel, Vermilion Lips, Philtrum, Crisp Stomion Cleft & Nasolabial Folds
                if (wy > yChin - 0.03 * H && wy < ySub + 0.02 * H && wz < z0) {
                    double mouthSpan = 1.0 - smoothstep01((absX - 0.78 * xMouth) / (0.30 * xMouth));
                    // Stomion horizontal parting cleft (tapers to oral commissure dimples at
                    // ±xMouth)
                    double stomionCurveY = yStomion - 0.0035 * H * std::pow(absX / xMouth, 2.0);
                    double stomCleft =
                        std::exp(-std::pow((wy - stomionCurveY) / (0.0032 * H), 2.0)) * mouthSpan;
                    dHead += 0.0052 * H * stomCleft;

                    // Oral commissure corner tuck
                    double commR = std::hypot((absX - xMouth) / (0.20 * xMouth),
                                              (wy - stomionCurveY) / (0.010 * H));
                    if (commR < 1.2) {
                        dHead += 0.0038 * H * (1.0 - smoothstep01(commR));
                    }

                    // Cupid's bow & philtral dimple + twin philtral columns under subnasale
                    if (wy > yULip && wy < ySub) {
                        double philT = (wy - yULip) / std::max(1e-4, ySub - yULip);
                        double philGroove = std::exp(-std::pow(absX / (0.16 * xMouth), 2.0)) *
                                            std::sin(philT * 3.14159);
                        double philRidge =
                            std::exp(-std::pow((absX - 0.22 * xMouth) / (0.09 * xMouth), 2.0)) *
                            std::sin(philT * 3.14159);
                        dHead += 0.0022 * H * philGroove - 0.0014 * H * philRidge;
                    }

                    // Diagonal Nasolabial Sulcus from alar wing (±1.18*xAla, ySub) to
                    // (±1.22*xMouth, yLLip)
                    if (wy < ySub + 0.01 * H && wy > yLLip - 0.02 * H) {
                        double nlT =
                            std::clamp((ySub - wy) / std::max(1e-4, ySub - yLLip), 0.0, 1.0);
                        double nlX = (1.16 * xAla) * (1.0 - nlT) + (1.24 * xMouth) * nlT;
                        double nlDist = std::abs(absX - nlX);
                        double nlFold = std::exp(-std::pow(nlDist / (0.0085 * H), 2.0)) *
                                        std::sin(nlT * 3.14159);
                        dHead += 0.0030 * H * nlFold;
                    }
                }

                // 5. Masculine Gonial Jaw Angle Fullness & Bilateral Sternocleidomastoid (SCM) Neck
                if (wy < yEarBot && wy > ySubmental - 0.03 * H && wz < z0 + 0.03 * H) {
                    double gonialR = std::hypot((absX - 0.86 * aSkull) / (0.18 * aSkull),
                                                (wy - (yChin + 0.025 * H)) / (0.035 * H));
                    if (gonialR < 1.2) {
                        dHead -= 0.0022 * H * (1.0 - smoothstep01(gonialR / 1.2));
                    }
                }
                if (neckV > 0.02 && wz < z0 + 0.03 * H) {
                    // SCM muscle descends obliquely from mastoid (±0.76*aSkull) to medial clavicle
                    // (±0.18*aSkull)
                    double nProg = std::clamp(
                        (ySubmental - wy) / std::max(1e-4, ySubmental - (H * 0.10)), 0.0, 1.0);
                    double scmX = aSkull * (0.76 * (1.0 - nProg) + 0.20 * nProg);
                    double scmZ = localZAnt + aSkull * (0.55 * (1.0 - nProg) + 0.08 * nProg);
                    double scmRidge = std::exp(-std::pow((absX - scmX) / (0.16 * aSkull), 2.0)) *
                                      std::exp(-std::pow((wz - scmZ) / (0.28 * aSkull), 2.0));
                    dHead -= 0.0042 * H * neckV * scmRidge;

                    // Suprasternal jugular pit at lower anterior midline of neck
                    double pit = std::exp(-std::pow(absX / (0.16 * aSkull), 2.0)) *
                                 std::exp(-std::pow(nProg - 0.85, 2.0) / 0.06) *
                                 (wz < z0 ? 1.0 : 0.0);
                    dHead += 0.0048 * H * neckV * pit;
                }

                // 6. Bilateral 3D Sculpted External Ears (Pinnae) — wide guard so sminPoly has ZERO
                // seam
                if (wy > yEarBot - 0.08 * H && wy < yEarTop + 0.08 * H &&
                    absX > 0.65 * skullAtEarMid && std::abs(wz - zEarCenter) < earDepthM * 1.45) {
                    double lx = absX - (skullAtEarMid - 0.005 * H);
                    double ly = wy - yEarMid;
                    double lz = wz - zEarCenter;
                    double dPinna =
                        evalSculptedPinnaSDF(lx, ly, lz, earOutSpan, earHeightM, earDepthM);
                    dHead = sminPoly(dHead, dPinna, 0.0065 * H);
                }

                // 7. Narrow-Band Multi-View Screened-Poisson SfS Meso-Sculpting (wrinkles, creases,
                // ear relief)
                if (reliefMul > 1e-4 && std::abs(dHead) < 0.022 * H) {
                    double mesoDisp = 0.0;
                    if (wz < z0 + 0.01 * H) {
                        double uFront = 0.5 - wx / std::max(1e-4, fBoxW * mPerPxF);
                        double fPxX = frontP->bboxMinX + uFront * fBoxW;
                        double fPxY = frontP->bboxMinY + vNorm * fBoxH;
                        double hF = double(sampleBilinear(frontSfS.mesoHeight, frontP->width,
                                                          frontP->height, fPxX, fPxY));
                        if (macroEyesP && eyesAlign.valid) {
                            double du = (uFront - eyesAlign.uCenter) / eyesAlign.uHalfSpan;
                            double dv = (vNorm - eyesAlign.vCenter) / eyesAlign.vHalfSpan;
                            if (std::abs(du) < 1.0 && std::abs(dv) < 1.0) {
                                double blend = std::clamp(std::cos(du * 1.570796) *
                                                              std::cos(dv * 1.570796) * 1.3,
                                                          0.0, 1.0);
                                double mx = (0.5 + 0.5 * du) * (macroEyesP->width - 1);
                                double my = (0.5 + 0.5 * dv) * (macroEyesP->height - 1);
                                double hM = double(sampleBilinear(macroEyesSfS.mesoHeight,
                                                                  macroEyesP->width,
                                                                  macroEyesP->height, mx, my));
                                hF = hF * (1.0 - blend) + hM * 1.25 * blend;
                            }
                        }
                        double antFacing = smoothstep01((-dz) / std::max(1e-4, 0.55 * bAnt));
                        mesoDisp += 0.0020 * H * antFacing * hF;
                    }
                    if (macroEarP && wy > yEarBot && wy < yEarTop && absX > skullAtEarMid * 0.92) {
                        double eu = std::clamp((wz - (zEarCenter - 0.5 * earDepthM)) /
                                                   std::max(1e-4, earDepthM),
                                               0.0, 1.0);
                        double ev =
                            std::clamp((yEarTop - wy) / std::max(1e-4, earHeightM), 0.0, 1.0);
                        double earMask = std::sin(eu * 3.14159) * std::sin(ev * 3.14159);
                        double hEar = double(sampleBilinear(
                            macroEarSfS.mesoHeight, macroEarP->width, macroEarP->height,
                            eu * (macroEarP->width - 1), ev * (macroEarP->height - 1)));
                        mesoDisp += 0.0012 * H * earMask * hEar;
                    }
                    dHead -= mesoDisp * reliefMul * (1.0 - domeCrossBlend);
                }

                if(fieldOut && vNorm>vSubmental){
                    // Neck uses its measured front/profile cross section. Oblique facial
                    // carving and muzzle extrapolation must not continue down the throat.
                    double center=.5*(zA_mid+zP),radius=std::max(.004,.5*(zP-zA_mid));
                    double neck=(std::hypot(wx/std::max(.004,aFull),(wz-center)/radius)-1)*std::min(aFull,radius);
                    double w=smoothstep01((vNorm-vSubmental)/.04);dHead=dHead*(1-w)+neck*w;
                }

                if (domeCrossBlend > 0.0) {
                    double uY = std::max(0.0, wy - yDomeBase) / hDomeSpan;
                    double dzD = wz - z0DomeBase;
                    double bSideD = (dzD < 0.0) ? bAntDomeBase : bPostDomeBase;
                    double uXD = std::abs(bLo.x + double(xi) * step.x - xCenDome) /
                                 std::max(1e-4, aDomeBase);
                    double uZD = std::abs(dzD) / bSideD;
                    double dDome = (std::sqrt(uXD * uXD + uZD * uZD + uY * uY) - 1.0) *
                                   std::min({aDomeBase, bSideD, hDomeSpan});
                    dHead = dHead * (1.0 - domeCrossBlend) + dDome * domeCrossBlend;
                }

                sdf[gIdx(xi, yi, zi)] = float(std::max(dHead, yTrimBottom - wy));
            }
        }
    }

    if (fieldOut) {
        // Posterior silhouette constrains the posterior half of the actual field.
        // A rear concept does not determine its depth, so profile-derived depth remains explicit.
        if (!opts.rearReferencePath.empty()) {
            auto rearPanels = loadAndSplitReferenceSheet(opts.rearReferencePath, false);
            if (rearPanels.empty()) throw std::runtime_error("rear reference could not be decoded");
            const auto& rear = rearPanels.front();
            int span = std::max(1, rear.bboxMaxY - rear.bboxMinY);
            double scale = H / span, mid = .5 * (rear.bboxMinX + rear.bboxMaxX);
            std::vector<double> widths(gy, 0), centers(gy, 0);
            for (int y=0;y<gy;y++) {
                double wy=bLo.y+y*step.y, v=std::clamp((H-wy)/H,0.,1.);
                int ry=std::clamp(int(rear.bboxMinY+v*span),0,rear.height-1), l=rear.width,r=-1;
                for(int x=0;x<rear.width;x++)if(rear.fgMask[size_t(ry*rear.width+x)]){l=std::min(l,x);r=std::max(r,x);}
                if(r>=l){widths[y]=.5*(r-l+1)*scale;centers[y]=-(.5*(l+r)-mid)*scale;}
            }
            auto raw=widths;for(int y=0;y<gy;y++){double sum=0;for(int k=-3;k<=3;k++)sum+=raw[std::clamp(y+k,0,gy-1)];widths[y]=sum/7;}
            for(int y=0;y<gy;y++)for(int z=0;z<gz;z++)for(int x=0;x<gx;x++){
                double wz=bLo.z+z*step.z,wx=bLo.x+x*step.x;
                double posterior=smoothstep01((wz-.015*H)/(.16*H));
                double cut=std::abs(wx-centers[y])-widths[y]-(1-posterior)*H;
                sdf[gIdx(x,y,z)]=float(std::max(double(sdf[gIdx(x,y,z)]),cut));
            }
            fieldOut->usedSources.push_back(opts.rearReferencePath);
        }
        // Connected cervical loft: facial profile protrusions must end at the mandible.
        // Reference-derived section anchors replace the noisy lower visual-hull slices.
        auto at=[&](const std::vector<double>& a,double v){double s=std::clamp(v,0.,1.)*(NS-1);int i=std::min(int(s),NS-2);return a[i]*(1-(s-i))+a[i+1]*(s-i);};
        double vNeckSample=std::min(.86,vSubmental+.035),vNeckBase=std::min(.89,double(plinthStartS-8)/(NS-1));
        double neckTopY=H*(1-std::min(vEarBot+.035,vChin-.07));
        double headCutY=H*(1-std::min(.86,vChin+.040));
        double frontTop=at(zAnt,vNeckSample),backTop=at(zPost,std::min(vEarBot+.035,vChin-.07));
        double frontBase=at(zAnt,vNeckBase),backBase=at(zPost,vNeckBase);
        double rxTop=at(halfWidthFull,vNeckSample),rxBase=at(halfWidthFull,vNeckBase);
        for(int y=0;y<gy;y++){
            double wy=bLo.y+y*step.y;if(wy>neckTopY+.01||wy<yTrimBottom-.01)continue;
            double t=smoothstep01((neckTopY-wy)/std::max(.02,neckTopY-yTrimBottom));
            double rx=std::max(.012,rxTop*(1-t)+rxBase*t);
            double front=frontTop*(1-t)+frontBase*t,back=backTop*(1-t)+backBase*t;
            double cz=.5*(front+back),rz=std::max(.012,.5*(back-front));
            for(int z=0;z<gz;z++)for(int x=0;x<gx;x++){
                double wx=bLo.x+x*step.x,wz=bLo.z+z*step.z;
                double radial=(std::hypot(wx/rx,(wz-cz)/rz)-1)*std::min(rx,rz);
                double neck=std::max(radial,std::max(wy-neckTopY,yTrimBottom-wy));
                double cranialBase=headCutY+.035*smoothstep01((wz+.030)/.080);
                double cut=smaxPoly(sdf[gIdx(x,y,z)],cranialBase-wy,.004);
                sdf[gIdx(x,y,z)]=float(sminPoly(cut,neck,.012));
            }
        }
        fieldOut->nx=gx;fieldOut->ny=gy;fieldOut->nz=gz;
        fieldOut->lo=bLo;fieldOut->hi=bHi;fieldOut->eyeHeightM=yEye;fieldOut->frontUV={1/(mPerPxF*frontP->width),-1/(mPerPxF*frontP->height),fMidPxX/frontP->width,(frontP->bboxMinY+H/mPerPxF)/frontP->height};
        fieldOut->values=std::move(sdf);
        if(!frontSfS.microDetail.empty()){fieldOut->detailWidth=frontP->width;fieldOut->detailHeight=frontP->height;fieldOut->frontReliefM=frontSfS.microDetail;for(float& h:fieldOut->frontReliefM)h=float(std::clamp(double(h)*H*.0012,-.0003,.0003));}
        if(!opts.landmarkAtlasPath.empty())fieldOut->usedSources.push_back(opts.landmarkAtlasPath);
        if(opts.referenceImages.empty()){fieldOut->usedSources.push_back(opts.turnaroundSheetPath);if(!opts.detailSheetPath.empty())fieldOut->usedSources.push_back(opts.detailSheetPath);}else for(auto& [role,path]:opts.referenceImages)fieldOut->usedSources.push_back(path);
        return result; // No isosurface extraction, smoothing or triangle allocation is executed.
    }

    // =========================================================================
    // 5. Kuhn Marching Tetrahedra Isosurface Extraction (Guaranteed Watertight)
    // =========================================================================
    Mesh sculptMesh;
    std::map<std::pair<size_t, size_t>, uint32_t> edgeCache;
    auto interpEdge = [&](size_t ia, size_t ib, Vec3 pa, Vec3 pb, float va, float vb) -> uint32_t {
        auto key = std::minmax(ia, ib);
        if (auto it = edgeCache.find(key); it != edgeCache.end()) {
            return it->second;
        }
        double denom = double(va) - double(vb);
        double u = std::abs(denom) > 1e-9 ? std::clamp(double(va) / denom, 0.03, 0.97) : 0.5;
        uint32_t idx = uint32_t(sculptMesh.positions.size());
        sculptMesh.positions.push_back(lerp3(pa, pb, u));
        edgeCache[key] = idx;
        return idx;
    };

    static const int kKuhnTets[6][4] = {{0, 1, 3, 7}, {0, 1, 5, 7}, {0, 4, 5, 7},
                                        {0, 4, 6, 7}, {0, 2, 6, 7}, {0, 2, 3, 7}};
    auto emitOriented = [&](uint32_t i0, uint32_t i1, uint32_t i2, Vec3 outHint) {
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            return;
        }
        Vec3 p0 = sculptMesh.positions[i0], p1 = sculptMesh.positions[i1],
             p2 = sculptMesh.positions[i2];
        if (dot3(cross3(sub3(p1, p0), sub3(p2, p0)), outHint) < 0.0) {
            std::swap(i1, i2);
        }
        sculptMesh.triangles.insert(sculptMesh.triangles.end(), {i0, i1, i2});
        sculptMesh.faceMaterials.push_back(opts.material);
        sculptMesh.faceIDs.push_back(uint32_t(sculptMesh.faceIDs.size()));
        sculptMesh.cutFaces.push_back(0);
    };

    for (int y = 0; y < gy - 1; y++) {
        for (int z = 0; z < gz - 1; z++) {
            for (int x = 0; x < gx - 1; x++) {
                size_t cIdx[8] = {gIdx(x, y, z),         gIdx(x + 1, y, z),
                                  gIdx(x, y + 1, z),     gIdx(x + 1, y + 1, z),
                                  gIdx(x, y, z + 1),     gIdx(x + 1, y, z + 1),
                                  gIdx(x, y + 1, z + 1), gIdx(x + 1, y + 1, z + 1)};
                float cVal[8];
                bool anyNeg = false, anyPos = false;
                for (int c = 0; c < 8; c++) {
                    cVal[c] = sdf[cIdx[c]];
                    anyNeg |= (cVal[c] < 0.0f);
                    anyPos |= (cVal[c] >= 0.0f);
                }
                if (!anyNeg || !anyPos) {
                    continue;
                }
                Vec3 cPos[8] = {gPos(x, y, z),         gPos(x + 1, y, z),
                                gPos(x, y + 1, z),     gPos(x + 1, y + 1, z),
                                gPos(x, y, z + 1),     gPos(x + 1, y, z + 1),
                                gPos(x, y + 1, z + 1), gPos(x + 1, y + 1, z + 1)};
                for (const auto& tet : kKuhnTets) {
                    int ins[4], outs[4], nIn = 0, nOut = 0;
                    for (int k = 0; k < 4; k++) {
                        if (cVal[tet[k]] < 0.0f) {
                            ins[nIn++] = tet[k];
                        } else {
                            outs[nOut++] = tet[k];
                        }
                    }
                    if (nIn == 0 || nIn == 4) {
                        continue;
                    }
                    Vec3 avgIn{}, avgOut{};
                    for (int k = 0; k < nIn; k++) {
                        avgIn = add3(avgIn, cPos[ins[k]]);
                    }
                    for (int k = 0; k < nOut; k++) {
                        avgOut = add3(avgOut, cPos[outs[k]]);
                    }
                    Vec3 outHint =
                        sub3(scale3(avgOut, 1.0 / double(nOut)), scale3(avgIn, 1.0 / double(nIn)));
                    if (nIn == 1) {
                        int i0 = ins[0];
                        emitOriented(interpEdge(cIdx[i0], cIdx[outs[0]], cPos[i0], cPos[outs[0]],
                                                cVal[i0], cVal[outs[0]]),
                                     interpEdge(cIdx[i0], cIdx[outs[1]], cPos[i0], cPos[outs[1]],
                                                cVal[i0], cVal[outs[1]]),
                                     interpEdge(cIdx[i0], cIdx[outs[2]], cPos[i0], cPos[outs[2]],
                                                cVal[i0], cVal[outs[2]]),
                                     outHint);
                    } else if (nIn == 3) {
                        int o0 = outs[0];
                        emitOriented(interpEdge(cIdx[ins[0]], cIdx[o0], cPos[ins[0]], cPos[o0],
                                                cVal[ins[0]], cVal[o0]),
                                     interpEdge(cIdx[ins[1]], cIdx[o0], cPos[ins[1]], cPos[o0],
                                                cVal[ins[1]], cVal[o0]),
                                     interpEdge(cIdx[ins[2]], cIdx[o0], cPos[ins[2]], cPos[o0],
                                                cVal[ins[2]], cVal[o0]),
                                     outHint);
                    } else {
                        uint32_t e00 = interpEdge(cIdx[ins[0]], cIdx[outs[0]], cPos[ins[0]],
                                                  cPos[outs[0]], cVal[ins[0]], cVal[outs[0]]);
                        uint32_t e01 = interpEdge(cIdx[ins[0]], cIdx[outs[1]], cPos[ins[0]],
                                                  cPos[outs[1]], cVal[ins[0]], cVal[outs[1]]);
                        uint32_t e11 = interpEdge(cIdx[ins[1]], cIdx[outs[1]], cPos[ins[1]],
                                                  cPos[outs[1]], cVal[ins[1]], cVal[outs[1]]);
                        uint32_t e10 = interpEdge(cIdx[ins[1]], cIdx[outs[0]], cPos[ins[1]],
                                                  cPos[outs[0]], cVal[ins[1]], cVal[outs[0]]);
                        emitOriented(e00, e01, e11, outHint);
                        emitOriented(e00, e11, e10, outHint);
                    }
                }
            }
        }
    }

    // 2 passes of volume-preserving Taubin fairing: removes tetrahedral grid facets while keeping
    // eyelids, nostrils, stomion cleft, and ear helix/antihelix razor-crisp!
    size_t nv = sculptMesh.positions.size();
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t f = 0; f < sculptMesh.triangles.size(); f += 3) {
        uint32_t a = sculptMesh.triangles[f], b = sculptMesh.triangles[f + 1],
                 c = sculptMesh.triangles[f + 2];
        adj[a].push_back(b);
        adj[a].push_back(c);
        adj[b].push_back(a);
        adj[b].push_back(c);
        adj[c].push_back(a);
        adj[c].push_back(b);
    }
    double baseFloorY = 1e9;
    for (const auto& vp : sculptMesh.positions) {
        baseFloorY = std::min(baseFloorY, vp.y);
    }
    {
        auto taubinPass = [&](double factor) {
            std::vector<Vec3> next = sculptMesh.positions;
            for (size_t v = 0; v < nv; v++) {
                if (adj[v].empty() || sculptMesh.positions[v].y <= baseFloorY + 0.004 * H) {
                    continue;
                }
                Vec3 avg{};
                for (uint32_t nb : adj[v]) {
                    avg = add3(avg, sculptMesh.positions[nb]);
                }
                avg = scale3(avg, 1.0 / double(adj[v].size()));
                next[v] = add3(sculptMesh.positions[v],
                               scale3(sub3(avg, sculptMesh.positions[v]), factor));
            }
            sculptMesh.positions.swap(next);
        };
        for (int iter = 0; iter < 2; iter++) {
            taubinPass(0.42);
            taubinPass(-0.44);
        }
    }

    // =========================================================================
    // 6. Post-Fairing Sub-Pixel Micro-Detail Stamping (Forehead Creases, Pores, Brow/Lobe Texture)
    // =========================================================================
    if (reliefMul > 1e-4) {
        std::vector<Vec3> vNorms(nv, {0, 0, 0});
        for (size_t f = 0; f < sculptMesh.triangles.size(); f += 3) {
            uint32_t i0 = sculptMesh.triangles[f], i1 = sculptMesh.triangles[f + 1],
                     i2 = sculptMesh.triangles[f + 2];
            Vec3 fn = cross3(sub3(sculptMesh.positions[i1], sculptMesh.positions[i0]),
                             sub3(sculptMesh.positions[i2], sculptMesh.positions[i0]));
            vNorms[i0] = add3(vNorms[i0], fn);
            vNorms[i1] = add3(vNorms[i1], fn);
            vNorms[i2] = add3(vNorms[i2], fn);
        }
        for (auto& vn : vNorms) {
            vn = norm3(vn);
        }

        double plinthTopY =
            hasPlinthStep ? (H * (1.0 - double(plinthStartS - 2) / double(NS - 1))) : 0.0;
        double maxMicro = pitch * 0.28;

        for (size_t v = 0; v < nv; v++) {
            const Vec3& p = sculptMesh.positions[v];
            const Vec3& n = vNorms[v];
            if (p.y <= plinthTopY + 0.005 * H) {
                continue;
            }
            double vCoord = std::clamp((H - p.y) / H, 0.0, 1.0);
            double uFront = 0.5 - p.x / std::max(1e-4, fBoxW * mPerPxF);
            double frontW = std::pow(std::clamp(-n.z, 0.0, 1.0), 1.3);

            double fPxX = frontP->bboxMinX + uFront * fBoxW;
            double fPxY = frontP->bboxMinY + vCoord * fBoxH;
            double micF = double(
                sampleBilinear(frontSfS.microDetail, frontP->width, frontP->height, fPxX, fPxY));

            if (macroEyesP && eyesAlign.valid) {
                double du = (uFront - eyesAlign.uCenter) / eyesAlign.uHalfSpan;
                double dv = (vCoord - eyesAlign.vCenter) / eyesAlign.vHalfSpan;
                if (std::abs(du) < 1.0 && std::abs(dv) < 1.0) {
                    double blend = std::clamp(
                        std::cos(du * 1.570796) * std::cos(dv * 1.570796) * 1.35, 0.0, 1.0);
                    double mx = (0.5 + 0.5 * du) * (macroEyesP->width - 1);
                    double my = (0.5 + 0.5 * dv) * (macroEyesP->height - 1);
                    double micM = double(sampleBilinear(macroEyesSfS.microDetail, macroEyesP->width,
                                                        macroEyesP->height, mx, my));
                    micF = micF * (1.0 - blend) + micM * 1.35 * blend;
                }
            }

            double latW = std::pow(std::clamp(std::abs(n.x), 0.0, 1.0), 1.5);
            double micLat = 0.0;
            if (macroEarP && p.y > yEarBot && p.y < yEarTop &&
                std::abs(p.x) > skullAtEarMid * 0.90) {
                double eu = std::clamp(
                    (p.z - (zEarCenter - 0.5 * earDepthM)) / std::max(1e-4, earDepthM), 0.0, 1.0);
                double ev = std::clamp((yEarTop - p.y) / std::max(1e-4, earHeightM), 0.0, 1.0);
                double earMask = std::sin(eu * 3.14159) * std::sin(ev * 3.14159);
                micLat = double(sampleBilinear(macroEarSfS.microDetail, macroEarP->width,
                                               macroEarP->height, eu * (macroEarP->width - 1),
                                               ev * (macroEarP->height - 1))) *
                         earMask;
            } else if (sideP && !sideSfS.microDetail.empty()) {
                double sPxX =
                    sideNoseLeft ? (sMidAxisZ_px + p.z / mPerPxS) : (sMidAxisZ_px - p.z / mPerPxS);
                double sPxY = sideP->bboxMinY + vCoord * sSpanY;
                micLat = double(sampleBilinear(sideSfS.microDetail, sideP->width, sideP->height,
                                               sPxX, sPxY)) *
                         0.55;
            }

            double d =
                std::clamp((0.0016 * H * frontW * micF + 0.0014 * H * latW * micLat) * reliefMul,
                           -maxMicro, maxMicro);
            sculptMesh.positions[v] = add3(sculptMesh.positions[v], scale3(n, d));
        }
    }

    // Ground cleanly on y = 0
    if (!sculptMesh.positions.empty()) {
        double minY = sculptMesh.positions[0].y;
        for (const auto& vp : sculptMesh.positions) {
            minY = std::min(minY, vp.y);
        }
        for (auto& vp : sculptMesh.positions) {
            vp.y -= minY;
        }
    }

    Metrics m = inspect(sculptMesh);
    Asset asset = anchored(std::move(sculptMesh));
    asset.sockets["node.Crown"] = {{0.0, m.maximum.y, 0.0}, {0, 1, 0}, {0, 0, -1}};
    asset.sockets["node.Eyes"] = {{0.0, yEye, zAnt[size_t(radixS)]}, {0, 0, -1}, {1, 0, 0}};
    asset.sockets["node.NoseTip"] = {
        {0.0, yNoseTip, zAnt[size_t(noseTipS)]}, {0, 0, -1}, {1, 0, 0}};
    asset.sockets["node.LeftEar"] = {{-fullAtEarMid, yEarMid, zEarCenter}, {-1, 0, 0}, {0, 1, 0}};
    asset.sockets["node.RightEar"] = {{fullAtEarMid, yEarMid, zEarCenter}, {1, 0, 0}, {0, 1, 0}};
    asset.sockets["node.NeckBase"] = {{0.0, m.minimum.y, 0.0}, {0, -1, 0}, {0, 0, -1}};

    // =========================================================================
    // 7. Quantitative Multi-View Silhouette Fidelity Verification (Front, Side, 3/4)
    // =========================================================================
    auto computeOrthographicIoU = [&](const SheetPanel& ref, Vec3 camDir) -> double {
        const int R = 160;
        std::vector<uint8_t> ren(size_t(R * R), 0);
        Vec3 fwd = norm3(scale3(camDir, -1.0));
        Vec3 rightAx = norm3(cross3(fwd, {0, 1, 0}));
        Vec3 upAx = cross3(rightAx, fwd);

        double uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9;
        std::vector<double> pu(asset.mesh.positions.size()), pv(asset.mesh.positions.size());
        for (size_t i = 0; i < asset.mesh.positions.size(); i++) {
            const Vec3& p = asset.mesh.positions[i];
            double rx = dot3(p, rightAx);
            double ry = -dot3(p, upAx);
            pu[i] = rx;
            pv[i] = ry;
            uMin = std::min(uMin, rx);
            uMax = std::max(uMax, rx);
            vMin = std::min(vMin, ry);
            vMax = std::max(vMax, ry);
        }
        double rSpanY = std::max(1.0, double(ref.bboxMaxY - ref.bboxMinY));
        double scale = (double(R) / double(ref.height)) * rSpanY / std::max(1e-5, vMax - vMin);
        double refTop = double(ref.bboxMinY) * double(R) / double(ref.height);
        double refMidX = 0.5 * double(ref.bboxMinX + ref.bboxMaxX) * double(R) / double(ref.width);
        double renMidX = 0.5 * (uMin + uMax);

        for (size_t i = 0; i < pu.size(); i++) {
            pu[i] = refMidX + (pu[i] - renMidX) * scale * (double(ref.height) / double(ref.width));
            pv[i] = refTop + (pv[i] - vMin) * scale;
        }
        for (size_t f = 0; f < asset.mesh.triangles.size(); f += 3) {
            uint32_t i0 = asset.mesh.triangles[f], i1 = asset.mesh.triangles[f + 1],
                     i2 = asset.mesh.triangles[f + 2];
            double x0 = pu[i0], y0 = pv[i0], x1 = pu[i1], y1 = pv[i1], x2 = pu[i2], y2 = pv[i2];
            double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if (std::abs(area) < 1e-4) {
                continue;
            }
            int bx0 = std::max(0, int(std::floor(std::min({x0, x1, x2}))));
            int bx1 = std::min(R - 1, int(std::ceil(std::max({x0, x1, x2}))));
            int by0 = std::max(0, int(std::floor(std::min({y0, y1, y2}))));
            int by1 = std::min(R - 1, int(std::ceil(std::max({y0, y1, y2}))));
            for (int y = by0; y <= by1; y++) {
                double sy = y + 0.5;
                for (int x = bx0; x <= bx1; x++) {
                    double sx = x + 0.5;
                    double w0 = (x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx);
                    double w1 = (x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx);
                    double w2 = (x0 - sx) * (y1 - sy) - (y0 - sy) * (x1 - sx);
                    if ((area > 0 && w0 >= 0 && w1 >= 0 && w2 >= 0) ||
                        (area < 0 && w0 <= 0 && w1 <= 0 && w2 <= 0)) {
                        ren[size_t(y * R + x)] = 1;
                    }
                }
            }
        }
        size_t inter = 0, uni = 0;
        for (int y = 0; y < R; y++) {
            int ry = std::clamp(int(double(y) * ref.height / R), 0, ref.height - 1);
            for (int x = 0; x < R; x++) {
                int rx = std::clamp(int(double(x) * ref.width / R), 0, ref.width - 1);
                bool a = ref.fgMask[size_t(ry * ref.width + rx)] != 0;
                bool b = ren[size_t(y * R + x)] != 0;
                if (a && b) {
                    inter++;
                }
                if (a || b) {
                    uni++;
                }
            }
        }
        return uni > 0 ? double(inter) / double(uni) : 0.0;
    };

    SheetFidelityReport rep;
    rep.turnaroundPanelsDetected = result.turnaroundPanels.size();
    rep.detailPanelsDetected = result.detailPanels.size();
    rep.frontSilhouetteIoU = computeOrthographicIoU(*frontP, {0, 0, -1});
    rep.sideSilhouetteIoU =
        sideP ? computeOrthographicIoU(*sideP, sideNoseLeft ? Vec3{-1, 0, 0} : Vec3{1, 0, 0})
              : rep.frontSilhouetteIoU;
    rep.threeQuarterSilhouetteIoU = tqP ? computeOrthographicIoU(*tqP, {-0.56, 0.02, -0.83})
                                        : (0.5 * (rep.frontSilhouetteIoU + rep.sideSilhouetteIoU));
    double meanIoU = 0.45 * rep.frontSilhouetteIoU + 0.40 * rep.sideSilhouetteIoU +
                     0.15 * rep.threeQuarterSilhouetteIoU;
    rep.meanSilhouetteMismatch = 1.0 - meanIoU;
    rep.watertight = m.watertight;
    rep.vertices = m.vertices;
    rep.triangles = m.triangles;
    rep.valid = rep.watertight && (rep.meanSilhouetteMismatch <= 0.14);
    rep.hint = rep.valid ? "High-precision multi-view visual hull + 3D craniofacial/pinna SDF + "
                           "Screened-Poisson SfS sculpt converged cleanly"
                         : "Silhouette mismatch or manifold issue detected on reference sheet";

    result.asset = std::move(asset);
    result.report = rep;
    return result;
}

SheetReconstructResult reconstructFromReferenceSheets(const SheetReconstructOptions& opts) {
    return reconstructSheetsImpl(opts,nullptr);
}
SheetImplicitVolume reconstructImplicitFromReferenceSheets(const SheetReconstructOptions& opts) {
    SheetImplicitVolume out;
    reconstructSheetsImpl(opts,&out);
    return out;
}

J sheetFidelityToJSON(const SheetFidelityReport& r) {
    return {{"turnaround_panels_detected", r.turnaroundPanelsDetected},
            {"detail_panels_detected", r.detailPanelsDetected},
            {"front_silhouette_iou", r.frontSilhouetteIoU},
            {"side_silhouette_iou", r.sideSilhouetteIoU},
            {"three_quarter_silhouette_iou", r.threeQuarterSilhouetteIoU},
            {"mean_silhouette_mismatch", r.meanSilhouetteMismatch},
            {"watertight", r.watertight},
            {"vertices", r.vertices},
            {"triangles", r.triangles},
            {"valid", r.valid},
            {"hint", r.hint}};
}

} // namespace forge
