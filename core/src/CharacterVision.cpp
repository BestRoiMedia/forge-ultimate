#include "forge/CharacterVision.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;

namespace {

static std::string inferViewRole(const std::string& id, const std::string& hint,
                                 const std::string& path) {
    // An authored view name outranks incidental words in a prompt. Use complete
    // words so "backdrop", "outside", and "surface" do not select cameras.
    for (const std::string& field : {id, fs::path(path).stem().string(), hint}) {
        std::set<std::string> words;
        std::string word;
        for (size_t i = 0; i <= field.size(); ++i) {
            const unsigned char c = i < field.size() ? field[i] : 0;
            const bool camelBoundary = i && std::isupper(c) &&
                                       std::islower(static_cast<unsigned char>(field[i - 1]));
            if ((!std::isalpha(c) || camelBoundary) && !word.empty()) {
                words.insert(word);
                word.clear();
            }
            if (std::isalpha(c))
                word += char(std::tolower(c));
        }
        if (words.contains("side") || words.contains("sideview") || words.contains("profile"))
            return "side";
        if (words.contains("back") || words.contains("backview") || words.contains("rear"))
            return "back";
        if (words.contains("front") || words.contains("frontview") || words.contains("frontal"))
            return "front";
        if (words.contains("closeup") || words.contains("close") || words.contains("face") ||
            words.contains("head") || words.contains("headshot"))
            return "closeup";
    }
    return "front";
}

static double srgbToLin(uint8_t u) {
    double c = double(u) / 255.0;
    return c <= 0.04045 ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

static float linToSrgb(double l) {
    l = std::clamp(l, 0.0, 1.0);
    return float(l <= 0.0031308 ? (12.92 * l) : (1.055 * std::pow(l, 1.0 / 2.4) - 0.055));
}

} // namespace

ReferenceImage loadReferenceImage(const std::string& path, const std::string& id,
                                  const std::string& roleHint, int targetSize) {
    return loadReferenceImage(path, id, roleHint, targetSize, 1.0);
}

ReferenceImage loadReferenceImage(const std::string& path, const std::string& id,
                                  const std::string& roleHint, int targetSize, double fill) {
    if (!(fill > 0 && fill <= 1))
        throw std::invalid_argument("reference fill must be in (0, 1]");
    ReferenceImage out;
    out.id = id;
    out.path = path;
    out.viewRole = inferViewRole(id, roleHint, path);
    int W = std::clamp(targetSize, 64, 1024);
    out.width = W;
    out.height = W;
    out.rgba.assign(size_t(W * W * 4), 0);

#ifdef __APPLE__
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.size(), false);
    auto src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) {
        throw std::runtime_error("cannot open reference image: " + path);
    }
    auto cgImg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cgImg) {
        throw std::runtime_error("cannot decode reference image: " + path);
    }
    double iw = double(CGImageGetWidth(cgImg));
    double ih = double(CGImageGetHeight(cgImg));
    double scale = std::min(double(W) / std::max(1.0, iw), double(W) / std::max(1.0, ih));
    const int width = std::clamp(int(std::lround(iw * scale * fill)), 1, W);
    const int height = std::clamp(int(std::lround(ih * scale * fill)), 1, W);
    const int left = (W - width) / 2, top = (W - height) / 2;
    out.imageRect = {left, top, width, height};
    std::vector<uint8_t> image(size_t(width * height * 4));
    auto space = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(image.data(), size_t(width), size_t(height), 8,
                                     size_t(width * 4), space,
                                     CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                         CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(space);
    if (!ctx) {
        CGImageRelease(cgImg);
        throw std::runtime_error("cannot create reference image context");
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), cgImg);
    CGContextRelease(ctx);
    CGImageRelease(cgImg);
    for (int y = 0; y < height; ++y)
        std::copy_n(image.data() + y * width * 4, width * 4,
                    out.rgba.data() + ((top + y) * W + left) * 4);
#else
    throw std::runtime_error("reference image loading requires Apple ImageIO");
#endif
    return out;
}

ReferenceAnalysis analyzeReference(ReferenceImage& img) {
    const int W = img.width, H = img.height;
    img.fgMask.assign(size_t(W * H), 0);
    img.layerClass.assign(size_t(W * H), 0);

    // Detect transparency and sample the backdrop inside the source image. Letterbox
    // pixels belong to the review canvas and provide no evidence about the subject.
    auto [left, top, width, height] = img.imageRect;
    if (width == 0 && height == 0) {
        left = top = 0;
        width = W;
        height = H;
    }
    if (width < 1 || height < 1 || left < 0 || top < 0 || width > W || height > H ||
        left > W - width || top > H - height || img.rgba.size() != size_t(W) * H * 4)
        throw std::invalid_argument("invalid reference image bounds");
    bool hasAlpha = false;
    for (int y = top; y < top + height && !hasAlpha; ++y) {
        for (int x = left; x < left + width; ++x) {
            if (img.rgba[size_t((y * W + x) * 4 + 3)] < 245) {
                hasAlpha = true;
                break;
            }
        }
    }

    const int dx = std::min(2, (width - 1) / 2), dy = std::min(2, (height - 1) / 2);
    double bgR = 0, bgG = 0, bgB = 0;
    for (int y : {top + dy, top + height - 1 - dy}) {
        for (int x : {left + dx, left + width - 1 - dx}) {
            const auto* pixel = &img.rgba[size_t((y * W + x) * 4)];
            bgR += pixel[0] * .25;
            bgG += pixel[1] * .25;
            bgB += pixel[2] * .25;
        }
    }

    int minX = W, minY = H, maxX = 0, maxY = 0;
    size_t fgCount = 0;
    for (int y = top; y < top + height; y++) {
        for (int x = left; x < left + width; x++) {
            size_t idx = size_t((y * W + x) * 4);
            uint8_t r = img.rgba[idx], g = img.rgba[idx + 1], b = img.rgba[idx + 2],
                    a = img.rgba[idx + 3];
            bool fg = false;
            if (hasAlpha) {
                fg = (a > 32);
            } else {
                double dr = double(r) - bgR, dg = double(g) - bgG, db = double(b) - bgB;
                fg = (dr * dr + dg * dg + db * db) > (24.0 * 24.0);
            }
            if (fg) {
                img.fgMask[size_t(y * W + x)] = 1;
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
                fgCount++;
            }
        }
    }

    ReferenceAnalysis rep;
    rep.id = img.id;
    rep.viewRole = img.viewRole;
    rep.width = W;
    rep.height = H;
    if (fgCount == 0 || maxY <= minY || maxX <= minX) {
        rep.overallConfidence = 0.0;
        rep.uncertainRegions.push_back("empty_silhouette");
        rep.widthProfile32.assign(32, 0.0);
        return rep;
    }

    rep.bboxMinX = minX;
    rep.bboxMinY = minY;
    rep.bboxMaxX = maxX;
    rep.bboxMaxY = maxY;
    rep.foregroundCoverage = double(fgCount) / double(W * H);
    double bboxH = std::max(1.0, double(maxY - minY));

    // Compute 32-slice horizontal width profile & bilateral medial-axis skew
    rep.widthProfile32.assign(32, 0.0);
    double bboxCenterX = 0.5 * double(minX + maxX);
    double skewAccum = 0.0;
    int skewSamples = 0;

    for (int s = 0; s < 32; s++) {
        int y0 = minY + int(std::floor((double(s) / 32.0) * bboxH));
        int y1 = std::max(y0, minY + int(std::floor((double(s + 1) / 32.0) * bboxH)) - 1);
        double sliceWidthSum = 0.0;
        int sliceRows = 0;
        for (int y = y0; y <= y1 && y <= maxY; y++) {
            int rowMin = W, rowMax = -1;
            for (int x = minX; x <= maxX; x++) {
                if (img.fgMask[size_t(y * W + x)]) {
                    rowMin = std::min(rowMin, x);
                    rowMax = std::max(rowMax, x);
                }
            }
            if (rowMax >= rowMin) {
                sliceWidthSum += double(rowMax - rowMin + 1) / bboxH;
                double rowMid = 0.5 * double(rowMin + rowMax);
                skewAccum += (rowMid - bboxCenterX) / bboxH;
                skewSamples++;
                sliceRows++;
            }
        }
        rep.widthProfile32[size_t(s)] = sliceRows > 0 ? (sliceWidthSum / sliceRows) : 0.0;
    }

    // Detect neck constriction (min width in upper 10%..20% of silhouette) & shoulder peak
    // (18%..32%)
    int neckSlice = 4;
    double minNeckW = 1e9;
    for (int s = 3; s <= 6; s++) {
        if (rep.widthProfile32[size_t(s)] > 0.01 && rep.widthProfile32[size_t(s)] < minNeckW) {
            minNeckW = rep.widthProfile32[size_t(s)];
            neckSlice = s;
        }
    }
    int shSlice = 7;
    double maxShW = 0.0;
    for (int s = 5; s <= 11; s++) {
        if (rep.widthProfile32[size_t(s)] > maxShW) {
            maxShW = rep.widthProfile32[size_t(s)];
            shSlice = s;
        }
    }
    int waistSlice = 14;
    double minWaistW = 1e9;
    for (int s = 11; s <= 17; s++) {
        if (rep.widthProfile32[size_t(s)] > 0.02 && rep.widthProfile32[size_t(s)] < minWaistW) {
            minWaistW = rep.widthProfile32[size_t(s)];
            waistSlice = s;
        }
    }
    double hemMaxW = 0.0;
    for (int s = 18; s <= 28; s++) {
        hemMaxW = std::max(hemMaxW, rep.widthProfile32[size_t(s)]);
    }

    rep.crownY = 0.0;
    rep.chinNeckY = (double(neckSlice) + 0.5) / 32.0;
    rep.eyesY = rep.chinNeckY * 0.54;
    rep.shouldersY = (double(shSlice) + 0.5) / 32.0;
    rep.waistObiY = (double(waistSlice) + 0.5) / 32.0;
    rep.hipsY = std::min(0.62, rep.waistObiY + 0.10);
    rep.kneesY = 0.76;
    rep.anklesY = 0.97;

    rep.headToHeightRatio = std::clamp(rep.chinNeckY, 0.09, 0.22);
    rep.shoulderToHeightRatio = maxShW > 0.02 ? maxShW : 0.26;
    rep.waistToHeightRatio = minWaistW < 1e8 ? minWaistW : 0.18;
    rep.hemFlareToHeightRatio = hemMaxW > 0.02 ? hemMaxW : rep.waistToHeightRatio;

    // Semantic Layer Classification (1=skin, 2=clothing, 3=hair) + Shadow/Boundary Uncertainty
    size_t skinCnt = 0, clothCnt = 0, hairCnt = 0, darkShadowCnt = 0, boundaryCnt = 0;
    for (int y = minY; y <= maxY; y++) {
        double vNorm = double(y - minY) / bboxH;
        for (int x = minX; x <= maxX; x++) {
            size_t pIdx = size_t(y * W + x);
            if (!img.fgMask[pIdx]) {
                continue;
            }
            // Check 4-neighbor boundary
            bool onBoundary = (x == 0 || x == W - 1 || y == 0 || y == H - 1 ||
                               !img.fgMask[pIdx - 1] || !img.fgMask[pIdx + 1] ||
                               !img.fgMask[pIdx - size_t(W)] || !img.fgMask[pIdx + size_t(W)]);
            if (onBoundary) {
                boundaryCnt++;
            }

            size_t cIdx = pIdx * 4;
            double r = srgbToLin(img.rgba[cIdx]);
            double g = srgbToLin(img.rgba[cIdx + 1]);
            double b = srgbToLin(img.rgba[cIdx + 2]);
            double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if (lum < 0.025) {
                darkShadowCnt++;
            }

            // Warm epidermal signature: R > G > B with moderate saturation
            bool warmSkin = (r > g * 1.16 && g > b * 1.05 && lum > 0.035 &&
                             (vNorm < 0.20 || vNorm > 0.80 ||
                              std::abs(double(x) - bboxCenterX) > 0.06 * bboxH));
            bool cranialHair = (vNorm < rep.chinNeckY * 1.25 && lum < 0.09 && !warmSkin);

            if (cranialHair) {
                img.layerClass[pIdx] = 3;
                hairCnt++;
            } else if (warmSkin) {
                img.layerClass[pIdx] = 1;
                skinCnt++;
            } else {
                img.layerClass[pIdx] = 2;
                clothCnt++;
            }
        }
    }

    rep.skinPixelFraction = double(skinCnt) / double(fgCount);
    rep.garmentPixelFraction = double(clothCnt) / double(fgCount);
    rep.hairPixelFraction = double(hairCnt) / double(fgCount);

    // Camera perspective estimate
    double meanSkew = skewSamples > 0 ? (skewAccum / skewSamples) : 0.0;
    rep.estimatedYawDeg = (img.viewRole == "side")   ? 90.0
                          : (img.viewRole == "back") ? 180.0
                                                     : std::clamp(meanSkew * 140.0, -35.0, 35.0);
    rep.estimatedFovDeg = (img.viewRole == "closeup") ? 26.0 : 38.0;
    rep.estimatedElevationDeg = 8.0;

    // Explicit uncertainty tracking
    rep.shadowAmbiguityFraction = double(darkShadowCnt) / double(fgCount);
    rep.boundaryUncertaintyFraction = double(boundaryCnt) / double(fgCount);
    rep.posteriorHiddenFraction = (img.viewRole == "back") ? 0.0 : 0.50;
    if (rep.posteriorHiddenFraction > 0.25) {
        rep.uncertainRegions.push_back("posterior_back_unobserved");
    }
    if (img.viewRole != "side") {
        rep.uncertainRegions.push_back("sagittal_depth_profile_inferred");
    }
    if (rep.shadowAmbiguityFraction > 0.18) {
        rep.uncertainRegions.push_back("deep_shadow_albedo_ambiguous");
    }
    if (rep.skinPixelFraction < 0.04) {
        rep.uncertainRegions.push_back("hands_or_face_heavily_occluded");
    }
    rep.overallConfidence =
        std::clamp(1.0 - 0.35 * rep.posteriorHiddenFraction - 0.40 * rep.shadowAmbiguityFraction -
                       0.15 * rep.boundaryUncertaintyFraction,
                   0.15, 0.98);
    return rep;
}

MultiViewConsistencyReport
reconstructConsistentViews(const std::vector<ReferenceImage>& views,
                           const std::vector<ReferenceAnalysis>& analyses) {
    MultiViewConsistencyReport rep;
    rep.viewsProvided = views.size();
    if (views.empty() || analyses.empty()) {
        rep.consistent = true;
        rep.inferredHiddenFraction = 1.0;
        rep.notes.push_back("no reference views provided; 100% procedural synthesis");
        return rep;
    }

    const ReferenceImage* frontImg = nullptr;
    const ReferenceAnalysis* frontAna = nullptr;
    const ReferenceImage* sideImg = nullptr;
    const ReferenceAnalysis* sideAna = nullptr;
    const ReferenceImage* backImg = nullptr;
    const ReferenceAnalysis* backAna = nullptr;

    for (size_t i = 0; i < views.size() && i < analyses.size(); i++) {
        const std::string& role = views[i].viewRole;
        if (role == "front" && !frontImg) {
            frontImg = &views[i];
            frontAna = &analyses[i];
            rep.hasFront = true;
        } else if (role == "side" && !sideImg) {
            sideImg = &views[i];
            sideAna = &analyses[i];
            rep.hasSide = true;
        } else if (role == "back" && !backImg) {
            backImg = &views[i];
            backAna = &analyses[i];
            rep.hasBack = true;
        } else if (role == "closeup") {
            rep.hasCloseup = true;
        }
    }

    // Check cross-view vertical height & horizontal width consistency!
    std::vector<double> heightsPx;
    for (const auto& a : analyses) {
        if (a.viewRole != "closeup" && a.bboxMaxY > a.bboxMinY) {
            heightsPx.push_back(double(a.bboxMaxY - a.bboxMinY) / double(a.height));
        }
    }
    if (heightsPx.size() >= 2) {
        auto [mnIt, mxIt] = std::minmax_element(heightsPx.begin(), heightsPx.end());
        rep.heightMismatchRatio = (*mxIt - *mnIt) / std::max(0.05, *mxIt);
    }

    if (frontAna && backAna) {
        double fw = frontAna->shoulderToHeightRatio;
        double bw = backAna->shoulderToHeightRatio;
        rep.widthMismatchRatio = std::abs(fw - bw) / std::max(0.05, std::max(fw, bw));
    }

    // Carve 32^3 normalized visual hull in [-0.5, 0.5] x [0, 1] x [-0.5, 0.5]
    const int G = 32;
    size_t hullOccupied = 0;
    size_t emptyHorizontalSlices = 0;
    for (int yi = 0; yi < G; yi++) {
        double vNorm = (double(yi) + 0.5) / double(G); // 0 = crown, 1 = soles!
        bool sliceAny = false;
        for (int zi = 0; zi < G; zi++) {
            double zNorm = (double(zi) + 0.5) / double(G) - 0.5;
            for (int xi = 0; xi < G; xi++) {
                double xNorm = (double(xi) + 0.5) / double(G) - 0.5;
                bool inside = true;
                if (frontImg && frontAna) {
                    double bh = std::max(1.0, double(frontAna->bboxMaxY - frontAna->bboxMinY));
                    double cx = 0.5 * double(frontAna->bboxMinX + frontAna->bboxMaxX);
                    int px = int(std::round(cx + xNorm * bh));
                    int py = int(std::round(frontAna->bboxMinY + vNorm * bh));
                    if (px < 0 || px >= frontImg->width || py < 0 || py >= frontImg->height ||
                        !frontImg->fgMask[size_t(py * frontImg->width + px)]) {
                        inside = false;
                    }
                }
                if (inside && sideImg && sideAna) {
                    double bh = std::max(1.0, double(sideAna->bboxMaxY - sideAna->bboxMinY));
                    double cx = 0.5 * double(sideAna->bboxMinX + sideAna->bboxMaxX);
                    int px = int(std::round(cx + zNorm * bh));
                    int py = int(std::round(sideAna->bboxMinY + vNorm * bh));
                    if (px < 0 || px >= sideImg->width || py < 0 || py >= sideImg->height ||
                        !sideImg->fgMask[size_t(py * sideImg->width + px)]) {
                        inside = false;
                    }
                } else if (inside && !sideImg) {
                    // Anthropometric sagittal depth prior when side view is unobserved
                    if (std::abs(zNorm) > 0.22) {
                        inside = false;
                    }
                }
                if (inside) {
                    hullOccupied++;
                    sliceAny = true;
                }
            }
        }
        if (!sliceAny && yi >= 2 && yi <= G - 3) {
            emptyHorizontalSlices++;
        }
    }

    rep.visualHullOccupiedFraction = double(hullOccupied) / double(G * G * G);
    rep.inferredHiddenFraction = 1.0 - (rep.hasFront ? 0.42 : 0.0) - (rep.hasSide ? 0.30 : 0.0) -
                                 (rep.hasBack ? 0.20 : 0.0) - (rep.hasCloseup ? 0.08 : 0.0);
    rep.inferredHiddenFraction = std::clamp(rep.inferredHiddenFraction, 0.0, 1.0);

    double slicePenalty = double(emptyHorizontalSlices) / double(G);
    // Also check profile shape contradiction if both front & back exist
    double profileDiff = 0.0;
    if (frontAna && backAna && frontAna->widthProfile32.size() == 32 &&
        backAna->widthProfile32.size() == 32) {
        for (size_t s = 0; s < 32; s++) {
            profileDiff += std::abs(frontAna->widthProfile32[s] - backAna->widthProfile32[s]);
        }
        profileDiff /= 32.0;
    }

    rep.contradictionScore = 0.55 * rep.heightMismatchRatio + 0.35 * rep.widthMismatchRatio +
                             0.60 * slicePenalty + 0.45 * profileDiff;
    rep.consistent = (rep.contradictionScore <= 0.06);
    if (!rep.hasSide) {
        rep.notes.push_back("side view absent: sagittal depth inferred from anthropometric prior");
    }
    if (!rep.hasBack) {
        rep.notes.push_back("back view absent: posterior garment pleats & hair inferred");
    }
    if (!rep.consistent) {
        rep.notes.push_back(
            "cross-view silhouette contradiction detected (mismatched height/width across views)");
    }
    return rep;
}

IntrinsicAppearance reconstructIntrinsicAppearance(const ReferenceImage& img,
                                                   const ReferenceAnalysis& analysis) {
    IntrinsicAppearance out;
    const int W = img.width, H = img.height;
    if (W <= 0 || H <= 0 || img.fgMask.empty()) {
        return out;
    }

    // Compute smooth low-frequency illumination envelope S(x, y) via 9x9 box filter over foreground
    std::vector<double> lumMap(size_t(W * H), 0.0);
    for (int i = 0; i < W * H; i++) {
        if (!img.fgMask[size_t(i)]) {
            continue;
        }
        double r = srgbToLin(img.rgba[size_t(i * 4)]);
        double g = srgbToLin(img.rgba[size_t(i * 4 + 1)]);
        double b = srgbToLin(img.rgba[size_t(i * 4 + 2)]);
        lumMap[size_t(i)] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }

    std::vector<double> smoothShade(size_t(W * H), 0.25);
    const int rad = 6;
    for (int y = analysis.bboxMinY; y <= analysis.bboxMaxY; y++) {
        for (int x = analysis.bboxMinX; x <= analysis.bboxMaxX; x++) {
            if (!img.fgMask[size_t(y * W + x)]) {
                continue;
            }
            uint8_t cls = img.layerClass[size_t(y * W + x)];
            double sumL = 0.0;
            int cnt = 0;
            for (int dy = -rad; dy <= rad; dy += 2) {
                int ny = std::clamp(y + dy, 0, H - 1);
                for (int dx = -rad; dx <= rad; dx += 2) {
                    int nx = std::clamp(x + dx, 0, W - 1);
                    size_t nIdx = size_t(ny * W + nx);
                    if (img.fgMask[nIdx] && img.layerClass[nIdx] == cls) {
                        sumL += lumMap[nIdx];
                        cnt++;
                    }
                }
            }
            smoothShade[size_t(y * W + x)] = cnt > 0 ? (sumL / cnt) : lumMap[size_t(y * W + x)];
        }
    }

    // Compute per-class median luminance so we normalize shading relative to mid-lit diffuse level
    std::array<double, 4> classMeanLum{{0.0, 0.0, 0.0, 0.0}};
    std::array<size_t, 4> classCounts{{0, 0, 0, 0}};
    for (int i = 0; i < W * H; i++) {
        uint8_t c = img.layerClass[size_t(i)];
        if (c >= 1 && c <= 3) {
            classMeanLum[c] += lumMap[size_t(i)];
            classCounts[c]++;
        }
    }
    for (int c = 1; c <= 3; c++) {
        if (classCounts[size_t(c)] > 0) {
            classMeanLum[size_t(c)] /= double(classCounts[size_t(c)]);
        }
    }

    std::array<double, 3> skinSum{{0, 0, 0}}, clothSum{{0, 0, 0}}, hairSum{{0, 0, 0}};
    size_t skinValid = 0, clothValid = 0, hairValid = 0;
    size_t shadowRejected = 0, specRejected = 0, totalFg = 0;

    for (int i = 0; i < W * H; i++) {
        uint8_t c = img.layerClass[size_t(i)];
        if (c < 1 || c > 3) {
            continue;
        }
        totalFg++;
        double r = srgbToLin(img.rgba[size_t(i * 4)]);
        double g = srgbToLin(img.rgba[size_t(i * 4 + 1)]);
        double b = srgbToLin(img.rgba[size_t(i * 4 + 2)]);
        double L = lumMap[size_t(i)];
        double refMean = std::max(0.02, classMeanLum[c]);

        // Strip deep baked cast shadows & clipped low-saturation specular glints!
        double maxC = std::max({r, g, b}), minC = std::min({r, g, b});
        double sat = maxC > 1e-4 ? ((maxC - minC) / maxC) : 0.0;
        if (L < refMean * 0.42) {
            shadowRejected++;
            continue;
        }
        if (L > refMean * 2.15 && sat < 0.22) {
            specRejected++;
            continue;
        }

        // Delighting ratio: lift smooth shading gradient back toward unshadowed mid-key diffuse!
        double shadeRatio = std::clamp(smoothShade[size_t(i)] / (refMean * 1.18), 0.55, 1.65);
        double dr = std::clamp(r / shadeRatio, 0.02, 0.88);
        double dg = std::clamp(g / shadeRatio, 0.02, 0.88);
        double db = std::clamp(b / shadeRatio, 0.02, 0.88);

        if (c == 1) {
            skinSum[0] += dr;
            skinSum[1] += dg;
            skinSum[2] += db;
            skinValid++;
        } else if (c == 2) {
            clothSum[0] += dr;
            clothSum[1] += dg;
            clothSum[2] += db;
            clothValid++;
        } else if (c == 3) {
            hairSum[0] += dr;
            hairSum[1] += dg;
            hairSum[2] += db;
            hairValid++;
        }
    }

    if (skinValid > 8) {
        out.skinAlbedoSRGB = {linToSrgb(skinSum[0] / skinValid), linToSrgb(skinSum[1] / skinValid),
                              linToSrgb(skinSum[2] / skinValid)};
    }
    if (clothValid > 8) {
        out.garmentAlbedoSRGB = {linToSrgb(clothSum[0] / clothValid),
                                 linToSrgb(clothSum[1] / clothValid),
                                 linToSrgb(clothSum[2] / clothValid)};
    }
    if (hairValid > 4) {
        out.hairAlbedoSRGB = {linToSrgb(hairSum[0] / hairValid), linToSrgb(hairSum[1] / hairValid),
                              linToSrgb(hairSum[2] / hairValid)};
    }
    out.bakedShadowRemovedFraction = totalFg > 0 ? double(shadowRejected) / double(totalFg) : 0.0;
    out.specularHighlightRemovedFraction =
        totalFg > 0 ? double(specRejected) / double(totalFg) : 0.0;
    return out;
}

void rasterizeMeshSilhouetteAligned(const Mesh& mesh, double yawDeg, double elevationDeg,
                                    double fovDeg, int w, int h, int refMinX, int refMinY,
                                    int refMaxX, int refMaxY, std::vector<uint8_t>& outMask) {
    outMask.assign(size_t(w * h), 0);
    if (mesh.positions.empty() || mesh.triangles.empty() || refMaxY <= refMinY) {
        return;
    }

    Metrics mb = inspect(mesh);
    Vec3 center{(mb.minimum.x + mb.maximum.x) * 0.5, (mb.minimum.y + mb.maximum.y) * 0.5,
                (mb.minimum.z + mb.maximum.z) * 0.5};
    double diag = std::max(
        0.2, std::hypot(mb.maximum.x - mb.minimum.x,
                        std::hypot(mb.maximum.y - mb.minimum.y, mb.maximum.z - mb.minimum.z)));

    double yaw = yawDeg * 3.141592653589793 / 180.0;
    double elev = elevationDeg * 3.141592653589793 / 180.0;
    double fov = std::clamp(fovDeg, 15.0, 75.0) * 3.141592653589793 / 180.0;
    double tanHalf = std::tan(fov * 0.5);
    double camDist = (diag * 0.72) / tanHalf;

    Vec3 offsetDir{std::cos(elev) * std::sin(yaw), std::sin(elev), -std::cos(elev) * std::cos(yaw)};
    Vec3 eye{center.x + offsetDir.x * camDist, center.y + offsetDir.y * camDist,
             center.z + offsetDir.z * camDist};
    Vec3 fwd{-offsetDir.x, -offsetDir.y, -offsetDir.z};
    double rl = std::hypot(fwd.z, fwd.x);
    Vec3 right = rl > 1e-6 ? Vec3{-fwd.z / rl, 0.0, fwd.x / rl} : Vec3{1, 0, 0};
    Vec3 up{right.y * fwd.z - right.z * fwd.y, right.z * fwd.x - right.x * fwd.z,
            right.x * fwd.y - right.y * fwd.x};

    // Project all vertices to NDC first so we align vertical top/bottom & horizontal center to ref
    std::vector<double> px(mesh.positions.size()), py(mesh.positions.size()),
        pz(mesh.positions.size());
    double ndcMinX = 1e9, ndcMaxX = -1e9, ndcMinY = 1e9, ndcMaxY = -1e9;
    for (size_t i = 0; i < mesh.positions.size(); i++) {
        Vec3 rel{mesh.positions[i].x - eye.x, mesh.positions[i].y - eye.y,
                 mesh.positions[i].z - eye.z};
        double cz = std::max(0.05, rel.x * fwd.x + rel.y * fwd.y + rel.z * fwd.z);
        double cx = (rel.x * right.x + rel.y * right.y + rel.z * right.z) / (cz * tanHalf);
        double cy = -(rel.x * up.x + rel.y * up.y + rel.z * up.z) / (cz * tanHalf); // +down
        px[i] = cx;
        py[i] = cy;
        pz[i] = cz;
        ndcMinX = std::min(ndcMinX, cx);
        ndcMaxX = std::max(ndcMaxX, cx);
        ndcMinY = std::min(ndcMinY, cy);
        ndcMaxY = std::max(ndcMaxY, cy);
    }

    double refH = double(refMaxY - refMinY);
    double refMidX = 0.5 * double(refMinX + refMaxX);
    double ndcH = std::max(1e-5, ndcMaxY - ndcMinY);
    double ndcMidX = 0.5 * (ndcMinX + ndcMaxX);
    double scalePx = refH / ndcH; // uniform isotropic scale matching character height!

    for (size_t i = 0; i < mesh.positions.size(); i++) {
        px[i] = refMidX + (px[i] - ndcMidX) * scalePx;
        py[i] = double(refMinY) + (py[i] - ndcMinY) * scalePx;
    }

    // Half-space 2D triangle rasterization
    for (size_t f = 0; f < mesh.triangles.size(); f += 3) {
        uint32_t i0 = mesh.triangles[f], i1 = mesh.triangles[f + 1], i2 = mesh.triangles[f + 2];
        double x0 = px[i0], y0 = py[i0];
        double x1 = px[i1], y1 = py[i1];
        double x2 = px[i2], y2 = py[i2];
        int bx0 = std::max(0, int(std::floor(std::min({x0, x1, x2}))));
        int bx1 = std::min(w - 1, int(std::ceil(std::max({x0, x1, x2}))));
        int by0 = std::max(0, int(std::floor(std::min({y0, y1, y2}))));
        int by1 = std::min(h - 1, int(std::ceil(std::max({y0, y1, y2}))));
        double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (std::abs(area) < 1e-4) {
            continue;
        }
        for (int y = by0; y <= by1; y++) {
            double sy = double(y) + 0.5;
            for (int x = bx0; x <= bx1; x++) {
                double sx = double(x) + 0.5;
                double w0 = (x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx);
                double w1 = (x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx);
                double w2 = (x0 - sx) * (y1 - sy) - (y0 - sy) * (x1 - sx);
                if ((area > 0 && w0 >= 0 && w1 >= 0 && w2 >= 0) ||
                    (area < 0 && w0 <= 0 && w1 <= 0 && w2 <= 0)) {
                    outMask[size_t(y * w + x)] = 1;
                }
            }
        }
    }
}

ReferenceFitReport fitBioEntityToReference(const BioEntitySpec& initialSpec,
                                           const ReferenceImage& frontImg,
                                           const ReferenceAnalysis& frontAnalysis,
                                           const ReferenceImage* optionalSideImg,
                                           const ReferenceAnalysis* optionalSideAnalysis) {
    ReferenceFitReport rep;
    rep.referenceId = frontImg.id;
    rep.fittedSpec = initialSpec;
    if (frontAnalysis.overallConfidence <= 0.01) {
        return rep;
    }

    // Downsample target mask to 128x128 for ultra-fast iterative inverse rendering
    const int R = 128;
    auto downsampleMask = [](const ReferenceImage& src, int outDim) {
        std::vector<uint8_t> m(size_t(outDim * outDim), 0);
        for (int y = 0; y < outDim; y++) {
            int sy = std::clamp(int(double(y) * src.height / outDim), 0, src.height - 1);
            for (int x = 0; x < outDim; x++) {
                int sx = std::clamp(int(double(x) * src.width / outDim), 0, src.width - 1);
                m[size_t(y * outDim + x)] = src.fgMask[size_t(sy * src.width + sx)];
            }
        }
        return m;
    };

    auto targetFront = downsampleMask(frontImg, R);
    // A reference touching the last source pixel can round to R on the smaller grid.
    const auto fitPixel = [R](int p, int extent) {
        return std::clamp(int(std::lround(double(p) * R / extent)), 0, R - 1);
    };
    int rMinX = fitPixel(frontAnalysis.bboxMinX, frontImg.width);
    int rMaxX = fitPixel(frontAnalysis.bboxMaxX, frontImg.width);
    int rMinY = fitPixel(frontAnalysis.bboxMinY, frontImg.height);
    int rMaxY = fitPixel(frontAnalysis.bboxMaxY, frontImg.height);

    std::vector<uint8_t> targetSide;
    int sMinX = 0, sMaxX = 0, sMinY = 0, sMaxY = 0;
    if (optionalSideImg && optionalSideAnalysis && optionalSideAnalysis->overallConfidence > 0.05) {
        targetSide = downsampleMask(*optionalSideImg, R);
        sMinX = fitPixel(optionalSideAnalysis->bboxMinX, optionalSideImg->width);
        sMaxX = fitPixel(optionalSideAnalysis->bboxMaxX, optionalSideImg->width);
        sMinY = fitPixel(optionalSideAnalysis->bboxMinY, optionalSideImg->height);
        sMaxY = fitPixel(optionalSideAnalysis->bboxMaxY, optionalSideImg->height);
    }

    struct EvalMetrics {
        double iou{0.0};
        double rowWidthErr{0.0};
        double loss{1.0};
    };

    std::vector<uint8_t> candMask;
    auto evaluateSpec = [&](const BioEntitySpec& cand) -> EvalMetrics {
        auto synth = synthesizeBioEntity(cand);
        rasterizeMeshSilhouetteAligned(
            synth.asset.mesh, frontAnalysis.estimatedYawDeg, frontAnalysis.estimatedElevationDeg,
            frontAnalysis.estimatedFovDeg, R, R, rMinX, rMinY, rMaxX, rMaxY, candMask);
        size_t inter = 0, uni = 0;
        for (size_t i = 0; i < candMask.size(); i++) {
            bool a = targetFront[i] != 0, b = candMask[i] != 0;
            if (a && b) {
                inter++;
            }
            if (a || b) {
                uni++;
            }
        }
        double frontIoU = uni > 0 ? double(inter) / double(uni) : 0.0;

        // Row-by-row horizontal contour span residual (fast exact 1D Chamfer proxy!)
        double rowErrSum = 0.0;
        int rowCnt = 0;
        double spanNorm = std::max(1.0, double(rMaxY - rMinY));
        for (int y = rMinY; y <= rMaxY; y++) {
            int tL = R, tR = -1, cL = R, cR = -1;
            for (int x = 0; x < R; x++) {
                if (targetFront[size_t(y * R + x)]) {
                    tL = std::min(tL, x);
                    tR = std::max(tR, x);
                }
                if (candMask[size_t(y * R + x)]) {
                    cL = std::min(cL, x);
                    cR = std::max(cR, x);
                }
            }
            if (tR >= tL && cR >= cL) {
                rowErrSum += (std::abs(double(tL - cL)) + std::abs(double(tR - cR))) / spanNorm;
                rowCnt++;
            }
        }
        double rowErr = rowCnt > 0 ? (rowErrSum / rowCnt) : 0.5;

        double totalIoU = frontIoU;
        if (!targetSide.empty()) {
            std::vector<uint8_t> sideCand;
            rasterizeMeshSilhouetteAligned(
                synth.asset.mesh, 90.0, optionalSideAnalysis->estimatedElevationDeg,
                optionalSideAnalysis->estimatedFovDeg, R, R, sMinX, sMinY, sMaxX, sMaxY, sideCand);
            size_t si = 0, su = 0;
            for (size_t i = 0; i < sideCand.size(); i++) {
                bool a = targetSide[i] != 0, b = sideCand[i] != 0;
                if (a && b) {
                    si++;
                }
                if (a || b) {
                    su++;
                }
            }
            double sIoU = su > 0 ? double(si) / double(su) : 0.0;
            totalIoU = 0.65 * frontIoU + 0.35 * sIoU;
        }
        return {totalIoU, rowErr, (1.0 - totalIoU) + 0.30 * rowErr};
    };

    EvalMetrics initM = evaluateSpec(initialSpec);
    rep.initialIoU = initM.iou;
    EvalMetrics bestM = initM;
    BioEntitySpec cur = initialSpec;

    // Step 1: Analytical warm-start from reference landmark ratios!
    {
        BioEntitySpec seeded = cur;
        seeded.sculpt.headScale = std::clamp(frontAnalysis.headToHeightRatio / 0.130, 0.80, 1.25);
        seeded.sculpt.shoulderScale =
            std::clamp(frontAnalysis.shoulderToHeightRatio / 0.27, 0.78, 1.32);
        if (cur.garment != "none") {
            seeded.garmentFlare =
                std::clamp(frontAnalysis.hemFlareToHeightRatio / 0.28, 0.65, 1.55);
        }
        rep.iterations++;
        EvalMetrics sm = evaluateSpec(seeded);
        if (sm.loss < bestM.loss) {
            bestM = sm;
            cur = seeded;
        }
    }

    // Step 2: Coordinate-pattern inverse refinement over proportion & garment/build controls
    struct ParamDesc {
        const char* name;
        double minV;
        double maxV;
        double step;
        double (*get)(const BioEntitySpec&);
        void (*set)(BioEntitySpec&, double);
    };
    const std::array<ParamDesc, 5> params = {{
        {"shoulder_scale", 0.75, 1.35, 0.08,
         [](const BioEntitySpec& s) { return s.sculpt.shoulderScale; },
         [](BioEntitySpec& s, double v) { s.sculpt.shoulderScale = v; }},
        {"garment_flare", 0.60, 1.60, 0.10, [](const BioEntitySpec& s) { return s.garmentFlare; },
         [](BioEntitySpec& s, double v) { s.garmentFlare = v; }},
        {"build", 0.05, 0.95, 0.12, [](const BioEntitySpec& s) { return s.build; },
         [](BioEntitySpec& s, double v) { s.build = v; }},
        {"head_scale", 0.78, 1.25, 0.06, [](const BioEntitySpec& s) { return s.sculpt.headScale; },
         [](BioEntitySpec& s, double v) { s.sculpt.headScale = v; }},
        {"hip_scale", 0.75, 1.35, 0.08, [](const BioEntitySpec& s) { return s.sculpt.hipScale; },
         [](BioEntitySpec& s, double v) { s.sculpt.hipScale = v; }},
    }};

    for (int pass = 0; pass < 2; pass++) {
        double scaleStep = (pass == 0) ? 1.0 : 0.45;
        for (const auto& pd : params) {
            double baseVal = pd.get(cur);
            double delta = pd.step * scaleStep;
            for (double dir : {+1.0, -1.0}) {
                double trialVal = std::clamp(baseVal + dir * delta, pd.minV, pd.maxV);
                if (std::abs(trialVal - baseVal) < 1e-4) {
                    continue;
                }
                BioEntitySpec trial = cur;
                pd.set(trial, trialVal);
                rep.iterations++;
                EvalMetrics tm = evaluateSpec(trial);
                if (tm.loss + 1e-5 < bestM.loss) {
                    bestM = tm;
                    cur = trial;
                    break;
                }
            }
        }
    }

    rep.fittedSpec = cur;
    rep.fittedIoU = bestM.iou;
    rep.mismatch = 1.0 - bestM.iou;
    rep.chamferErrorNorm = bestM.rowWidthErr;
    rep.parameterDeltas = {
        {"build_delta", cur.build - initialSpec.build},
        {"shoulder_scale_delta", cur.sculpt.shoulderScale - initialSpec.sculpt.shoulderScale},
        {"hip_scale_delta", cur.sculpt.hipScale - initialSpec.sculpt.hipScale},
        {"head_scale_delta", cur.sculpt.headScale - initialSpec.sculpt.headScale},
        {"garment_flare_delta", cur.garmentFlare - initialSpec.garmentFlare}};
    return rep;
}

J referenceAnalysisToJSON(const ReferenceAnalysis& a) {
    return {{"id", a.id},
            {"view_role", a.viewRole},
            {"bbox_px", {a.bboxMinX, a.bboxMinY, a.bboxMaxX, a.bboxMaxY}},
            {"foreground_coverage", a.foregroundCoverage},
            {"landmarks_norm_y",
             {{"crown", a.crownY},
              {"eyes", a.eyesY},
              {"chin_neck", a.chinNeckY},
              {"acromion_shoulders", a.shouldersY},
              {"waist_obi", a.waistObiY},
              {"pelvis_hips", a.hipsY},
              {"knees", a.kneesY},
              {"ankles", a.anklesY}}},
            {"proportions",
             {{"head_to_height", a.headToHeightRatio},
              {"shoulder_to_height", a.shoulderToHeightRatio},
              {"waist_to_height", a.waistToHeightRatio},
              {"hem_flare_to_height", a.hemFlareToHeightRatio}}},
            {"layers",
             {{"skin_fraction", a.skinPixelFraction},
              {"garment_fraction", a.garmentPixelFraction},
              {"hair_fraction", a.hairPixelFraction}}},
            {"camera_estimate",
             {{"fov_deg", a.estimatedFovDeg},
              {"yaw_deg", a.estimatedYawDeg},
              {"elevation_deg", a.estimatedElevationDeg}}},
            {"uncertainty",
             {{"shadow_ambiguity_fraction", a.shadowAmbiguityFraction},
              {"boundary_uncertainty_fraction", a.boundaryUncertaintyFraction},
              {"posterior_hidden_fraction", a.posteriorHiddenFraction},
              {"overall_confidence", a.overallConfidence},
              {"uncertain_regions", a.uncertainRegions}}}};
}

J multiViewConsistencyToJSON(const MultiViewConsistencyReport& r) {
    return {{"views_provided", r.viewsProvided},
            {"has_front", r.hasFront},
            {"has_side", r.hasSide},
            {"has_back", r.hasBack},
            {"has_closeup", r.hasCloseup},
            {"height_mismatch_ratio", r.heightMismatchRatio},
            {"width_mismatch_ratio", r.widthMismatchRatio},
            {"visual_hull_occupied_fraction", r.visualHullOccupiedFraction},
            {"inferred_hidden_fraction", r.inferredHiddenFraction},
            {"contradiction_score", r.contradictionScore},
            {"consistent", r.consistent},
            {"notes", r.notes}};
}

J intrinsicAppearanceToJSON(const IntrinsicAppearance& a) {
    return {{"skin_albedo_srgb", a.skinAlbedoSRGB},
            {"skin_roughness", a.skinRoughness},
            {"skin_subsurface_weight", a.skinSubsurfaceWeight},
            {"garment_albedo_srgb", a.garmentAlbedoSRGB},
            {"garment_roughness", a.garmentRoughness},
            {"hair_albedo_srgb", a.hairAlbedoSRGB},
            {"hair_roughness", a.hairRoughness},
            {"baked_shadow_removed_fraction", a.bakedShadowRemovedFraction},
            {"specular_highlight_removed_fraction", a.specularHighlightRemovedFraction}};
}

J referenceFitToJSON(const ReferenceFitReport& r) {
    return {{"reference_id", r.referenceId},
            {"initial_iou", r.initialIoU},
            {"fitted_iou", r.fittedIoU},
            {"mismatch", r.mismatch},
            {"chamfer_error_norm", r.chamferErrorNorm},
            {"iterations", r.iterations},
            {"parameter_deltas", r.parameterDeltas}};
}

} // namespace forge
