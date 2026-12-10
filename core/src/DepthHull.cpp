#include "forge/DepthHull.hpp"
#include "GlbEdit.hpp"
#include "forge/Portable.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <zlib.h>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
using blender::ForgeMesh;
using blender::ForgeScene;
using blender::ForgeSceneLayer;

inline double clamp01(double x) { return std::clamp(x, 0.0, 1.0); }
inline double smooth01(double x) {
    x = clamp01(x);
    return x * x * (3.0 - 2.0 * x);
}
inline Vec3 vSub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vAdd(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vCross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 vUnit(const Vec3& a) {
    const double l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return l > 1e-12 ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0, 0, 1};
}

// Minimal self-contained RGBA PNG encoder (zlib deflate, zero external deps)
std::vector<uint8_t> encodeRgbaPng(int W, int H, const std::vector<uint8_t>& rgba) {
    auto writeBE32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(uint8_t((v >> 24) & 0xff));
        buf.push_back(uint8_t((v >> 16) & 0xff));
        buf.push_back(uint8_t((v >> 8) & 0xff));
        buf.push_back(uint8_t(v & 0xff));
    };
    auto appendChunk = [&](std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
        writeBE32(out, uint32_t(data.size()));
        const size_t tStart = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        const uint32_t crc = uint32_t(crc32(0L, out.data() + tStart, uInt(4 + data.size())));
        writeBE32(out, crc);
    };
    std::vector<uint8_t> raw;
    raw.reserve(size_t(H) * size_t(1 + W * 4));
    for (int y = 0; y < H; ++y) {
        raw.push_back(0);
        const size_t row = size_t(y) * size_t(W) * 4;
        raw.insert(raw.end(), rgba.begin() + std::ptrdiff_t(row),
                   rgba.begin() + std::ptrdiff_t(row + size_t(W) * 4));
    }
    uLongf zLen = compressBound(uLong(raw.size()));
    std::vector<uint8_t> zData(zLen);
    if (compress2(zData.data(), &zLen, raw.data(), uLong(raw.size()), Z_BEST_SPEED) != Z_OK)
        throw std::runtime_error("encodeRgbaPng: zlib compress2 failed");
    zData.resize(zLen);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    writeBE32(ihdr, uint32_t(W));
    writeBE32(ihdr, uint32_t(H));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
    appendChunk(png, "IHDR", ihdr);
    appendChunk(png, "IDAT", zData);
    appendChunk(png, "IEND", {});
    return png;
}

struct DepthViewMap {
    ReviewCamera cam;
    int w{0}, h{0};
    std::vector<float> depth; // normalized [0..1], 1 = nearest camera, <0 = background/invalid
    bool loaded{false};

    bool sample(const Vec3& p, float& outD) const {
        if (!loaded || w <= 0 || h <= 0) return false;
        const Vec3 right = vUnit(vCross(cam.up, cam.towardCamera));
        const double sx = p.x * right.x + p.y * right.y + p.z * right.z;
        const double sy = p.x * cam.up.x + p.y * cam.up.y + p.z * cam.up.z;
        const double px = cam.originX + sx * cam.pixelsPerMeter;
        const double py = cam.originY - sy * cam.pixelsPerMeter;
        const int ix = int(std::floor(px));
        const int iy = int(std::floor(py));
        if (ix < 1 || iy < 1 || ix + 1 >= w || iy + 1 >= h) return false;
        const float d00 = depth[size_t(iy) * size_t(w) + size_t(ix)];
        const float d10 = depth[size_t(iy) * size_t(w) + size_t(ix + 1)];
        const float d01 = depth[size_t(iy + 1) * size_t(w) + size_t(ix)];
        const float d11 = depth[size_t(iy + 1) * size_t(w) + size_t(ix + 1)];
        if (d00 < 0.f || d10 < 0.f || d01 < 0.f || d11 < 0.f) return false;
        const float fx = float(px - ix), fy = float(py - iy);
        outD = (d00 * (1.f - fx) + d10 * fx) * (1.f - fy) + (d01 * (1.f - fx) + d11 * fx) * fy;
        return true;
    }
};

DepthViewMap loadDepthViewMap(const ReviewCamera& cam, const std::string& mapsDir, bool brightIsNear) {
    DepthViewMap out;
    out.cam = cam;
    if (mapsDir.empty()) return out;
    const std::vector<fs::path> cands = {
        fs::path(mapsDir) / (cam.name + "_depth.png"),
        fs::path(mapsDir) / (cam.name + "_depth.jpg"),
        fs::path(mapsDir) / (cam.name + ".png"),
    };
    fs::path found;
    for (const auto& c : cands) {
        if (fs::exists(c)) { found = c; break; }
    }
    if (found.empty()) return out;
    const ReviewImage img = loadReviewImage(found.string());
    if (img.width <= 0 || img.height <= 0) return out;
    out.w = img.width;
    out.h = img.height;
    const size_t n = size_t(img.width) * size_t(img.height);
    out.depth.assign(n, -1.f);
    // Estimate background luminance from border corners
    float bgLum = 0.f;
    int bgCnt = 0;
    for (int cy : {0, img.height - 1})
        for (int cx : {0, img.width - 1}) {
            const size_t k = (size_t(cy) * size_t(img.width) + size_t(cx)) * 4;
            bgLum += (0.299f * img.rgba[k] + 0.587f * img.rgba[k + 1] + 0.114f * img.rgba[k + 2]) / 255.f;
            ++bgCnt;
        }
    bgLum /= std::max(1, bgCnt);
    std::vector<float> fgVals;
    fgVals.reserve(n / 3);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t a = img.rgba[i * 4 + 3];
        if (a < 128) continue;
        const float lum = (0.299f * img.rgba[i * 4 + 0] + 0.587f * img.rgba[i * 4 + 1] + 0.114f * img.rgba[i * 4 + 2]) / 255.f;
        if (std::abs(lum - bgLum) < 0.035f) continue;
        const float d = brightIsNear ? lum : (1.f - lum);
        out.depth[i] = d;
        fgVals.push_back(d);
    }
    if (fgVals.size() < 64) return out;
    // Robust 2%..98% normalization into [0..1]
    std::sort(fgVals.begin(), fgVals.end());
    const float lo = fgVals[fgVals.size() * 2 / 100];
    const float hi = fgVals[fgVals.size() * 98 / 100];
    const float span = std::max(0.05f, hi - lo);
    for (float& d : out.depth) {
        if (d >= 0.f) d = std::clamp((d - lo) / span, 0.f, 1.f);
    }
    out.loaded = true;
    return out;
}

inline void sampleBilinearRGBA(const ReviewImage& im, double u, double v, double out[4]) {
    const double x = std::clamp(u * (im.width - 1), 0.0, double(im.width - 1));
    const double y = std::clamp(v * (im.height - 1), 0.0, double(im.height - 1));
    const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    const int x1 = std::min(x0 + 1, im.width - 1), y1 = std::min(y0 + 1, im.height - 1);
    const double fx = x - x0, fy = y - y0;
    const size_t i00 = (size_t(y0) * size_t(im.width) + size_t(x0)) * 4;
    const size_t i10 = (size_t(y0) * size_t(im.width) + size_t(x1)) * 4;
    const size_t i01 = (size_t(y1) * size_t(im.width) + size_t(x0)) * 4;
    const size_t i11 = (size_t(y1) * size_t(im.width) + size_t(x1)) * 4;
    for (int c = 0; c < 4; ++c) {
        const double a = im.rgba[i00 + size_t(c)] * (1.0 - fx) + im.rgba[i10 + size_t(c)] * fx;
        const double b = im.rgba[i01 + size_t(c)] * (1.0 - fx) + im.rgba[i11 + size_t(c)] * fx;
        out[c] = (a * (1.0 - fy) + b * fy) / 255.0;
    }
}

bool isSkinPixel(uint8_t r8, uint8_t g8, uint8_t b8) {
    const double r = r8 / 255.0, g = g8 / 255.0, b = b8 / 255.0;
    const double lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const double sat = std::max({r, g, b}) - std::min({r, g, b});
    // Warm fair/medium/tan anime skin: bright, pinkish-peach (r > g > b), low-to-moderate saturation, not off-white bg
    return lum >= 0.52 && lum <= 0.96 && r > g + 0.02 && g >= b + 0.01 && (r - b) >= 0.055 && sat <= 0.42;
}

} // namespace

nlohmann::json depthCarveGLB(const std::string& inputGLB,
                             const std::string& outputGLB,
                             const std::string& viewsJsonPath,
                             const std::string& mapsDir,
                             const DepthHullOptions& options) {
    ForgeScene sc = ForgeScene::loadGLB(inputGLB);
    ForgeSceneLayer* layer = sc.findLayer(options.meshLayer);
    if (!layer && !sc.layers.empty()) layer = &sc.layers[0];
    if (!layer) throw std::invalid_argument("depth-hull: no mesh layer found");
    ForgeMesh& mesh = layer->mesh;
    const size_t nv = mesh.numPoints();
    if (nv < 64) throw std::invalid_argument("depth-hull: mesh too small");

    // Parse calibrated cameras & load front/rear depth maps
    std::ifstream vf(viewsJsonPath);
    if (!vf) throw std::invalid_argument("depth-hull: cannot open views file " + viewsJsonPath);
    const J viewsDoc = J::parse(vf);
    const std::vector<ReviewCamera> cams = parseReviewCameras(viewsDoc);
    DepthViewMap frontMap, rearMap;
    for (const auto& c : cams) {
        if (c.towardCamera.z > 0.7 && !frontMap.loaded)
            frontMap = loadDepthViewMap(c, mapsDir, options.depthBrightIsNear);
        else if (c.towardCamera.z < -0.7 && !rearMap.loaded)
            rearMap = loadDepthViewMap(c, mapsDir, options.depthBrightIsNear);
    }

    // Measure character bounds
    double xMin = 1e30, xMax = -1e30, yMin = 1e30, yMax = -1e30, zMin = 1e30, zMax = -1e30;
    for (size_t i = 0; i < nv; ++i) {
        const auto& p = mesh.positions[i];
        xMin = std::min(xMin, p.x); xMax = std::max(xMax, p.x);
        yMin = std::min(yMin, p.y); yMax = std::max(yMax, p.y);
        zMin = std::min(zMin, p.z); zMax = std::max(zMax, p.z);
    }
    const double H = std::max(0.25, yMax - yMin);
    const double xSym = 0.5 * (xMin + xMax);
    const double zMidGlobal = 0.5 * (zMin + zMax);

    // Measure torso half-width per vertical slice (waist/chest/hip) by finding interior gap/drop between torso and A-pose arms
    constexpr int kBins = 80;
    std::vector<double> torsoHalfW(kBins, 0.095 * H);
    std::vector<double> sliceZMin(kBins, 1e9), sliceZMax(kBins, -1e9), sliceXMax(kBins, 0.0);
    for (size_t i = 0; i < nv; ++i) {
        const auto& p = mesh.positions[i];
        const int b = std::clamp(int(((p.y - yMin) / H) * kBins), 0, kBins - 1);
        sliceZMin[size_t(b)] = std::min(sliceZMin[size_t(b)], p.z);
        sliceZMax[size_t(b)] = std::max(sliceZMax[size_t(b)], p.z);
        sliceXMax[size_t(b)] = std::max(sliceXMax[size_t(b)], std::abs(p.x - xSym));
    }
    // Find waist & chest torso half-width cleanly by histogramming |x| in [0.58, 0.72]*H where arms separate from torso
    double measuredTorsoW = 0.088 * H;
    {
        std::vector<int> xHist(60, 0);
        for (size_t i = 0; i < nv; ++i) {
            const double yf = (mesh.positions[i].y - yMin) / H;
            if (yf < 0.56 || yf > 0.70) continue;
            const int xb = std::clamp(int((std::abs(mesh.positions[i].x - xSym) / (0.30 * H)) * 60.0), 0, 59);
            ++xHist[size_t(xb)];
        }
        // First valley after the torso core (x > 0.055 * H) marks the armpit gap between torso and arms!
        int bestValley = 18;
        int minCnt = 1e9;
        for (int xb = 11; xb <= 32; ++xb) {
            if (xHist[size_t(xb)] < minCnt) {
                minCnt = xHist[size_t(xb)];
                bestValley = xb;
            }
        }
        measuredTorsoW = std::clamp((double(bestValley) / 60.0) * 0.30 * H, 0.072 * H, 0.125 * H);
    }

    size_t armVertsDeslabbed = 0;
    size_t cornerVertsRounded = 0;
    size_t depthVertsCarved = 0;
    double maxMoveMm = 0.0;
    const std::vector<Vec3> origPos = mesh.positions;

    // ------------------------------------------------------------------
    // Pass 1: Bare A-Pose Arm De-Slabbing (eliminates torso-profile Popeye slab arms & armpit shelves!)
    // ------------------------------------------------------------------
    if (options.deslabArms) {
        for (int sgn : {-1, +1}) {
            // Collect arm vertices strictly outside torso/skirt envelope on this side
            std::vector<size_t> armIdx;
            double maxReach = 0.0;
            for (size_t i = 0; i < nv; ++i) {
                const auto& p = mesh.positions[i];
                const double yf = (p.y - yMin) / H;
                const double ax = (p.x - xSym) * double(sgn);
                // Skirt/hip can flare out to ~0.135*H at yf in [0.40, 0.55], upper torso to measuredTorsoW
                const double bodyLimit = (yf < 0.57)
                    ? std::max(measuredTorsoW + 0.048 * H, 0.132 * H)
                    : measuredTorsoW * (1.0 + 0.12 * smooth01((yf - 0.72) / 0.07));
                if (yf >= 0.34 && yf <= 0.80 && ax >= bodyLimit) {
                    armIdx.push_back(i);
                    maxReach = std::max(maxReach, ax);
                }
            }
            if (armIdx.size() < 40 || maxReach < measuredTorsoW + 0.05 * H) continue;

            // Fit clean 2D arm axis (shoulder -> wrist) in XY using proximal & distal quartiles of armIdx
            double sx0 = 0, sy0 = 0, sz0 = 0, sx1 = 0, sy1 = 0, sz1 = 0;
            size_t c0 = 0, c1 = 0;
            const double rSpan = std::max(0.04, maxReach - measuredTorsoW);
            for (size_t i : armIdx) {
                const auto& p = mesh.positions[i];
                const double ax = (p.x - xSym) * double(sgn);
                const double frac = (ax - measuredTorsoW) / rSpan;
                if (frac >= 0.05 && frac <= 0.25) { sx0 += p.x; sy0 += p.y; sz0 += p.z; ++c0; }
                if (frac >= 0.68 && frac <= 0.88) { sx1 += p.x; sy1 += p.y; sz1 += p.z; ++c1; }
            }
            if (c0 < 8 || c1 < 8) continue;
            const Vec3 pSh{sx0 / double(c0), sy0 / double(c0), sz0 / double(c0)};
            const Vec3 pWr{sx1 / double(c1), sy1 / double(c1), sz1 / double(c1)};
            // Pure XY arm direction (so arm cross-sections are orthogonal to the arm in the front/rear plane!)
            const double dx = pWr.x - pSh.x, dy = pWr.y - pSh.y;
            const double armLenXY = std::max(0.08, std::hypot(dx, dy));
            const double ux = dx / armLenXY, uy = dy / armLenXY; // along arm
            const double nx = -uy, ny = ux;                      // across arm in front/rear view!

            // Sample arm XY cross-section half-width rXY(t) in 20 stations along the arm!
            constexpr int kStations = 20;
            std::vector<double> rStation(kStations, 0.025 * H);
            std::vector<double> zCenterStation(kStations, zMidGlobal);
            std::vector<double> cPerpStation(kStations, 0.0);
            for (int st = 0; st < kStations; ++st) {
                const double tLo = (double(st) - 0.5) / double(kStations - 1);
                const double tHi = (double(st) + 1.5) / double(kStations - 1);
                double pMin = 1e9, pMax = -1e9, zSum = 0.0;
                size_t cnt = 0;
                for (size_t i : armIdx) {
                    const auto& p = mesh.positions[i];
                    const double relX = p.x - pSh.x, relY = p.y - pSh.y;
                    const double t = (relX * ux + relY * uy) / armLenXY;
                    if (t < tLo || t > tHi) continue;
                    const double perp = relX * nx + relY * ny;
                    pMin = std::min(pMin, perp);
                    pMax = std::max(pMax, perp);
                    zSum += p.z;
                    ++cnt;
                }
                if (cnt >= 6 && pMax > pMin) {
                    // True unobstructed arm radius from front/rear silhouettes!
                    const double rHalf = 0.5 * (pMax - pMin);
                    rStation[size_t(st)] = std::clamp(rHalf, 0.011 * H, 0.036 * H);
                    cPerpStation[size_t(st)] = 0.5 * (pMin + pMax);
                    // Estimate clean anatomical Z centerline (gentle forward drift from shoulder toward wrist)
                    zCenterStation[size_t(st)] = std::clamp(zSum / double(cnt), zMidGlobal - 0.03 * H, zMidGlobal + 0.03 * H);
                }
            }
            // Smooth station radii & Z centerlines so arm tapers organically from deltoid -> bicep -> elbow -> wrist
            for (int pass = 0; pass < 3; ++pass) {
                auto rOld = rStation, zOld = zCenterStation;
                for (int st = 1; st + 1 < kStations; ++st) {
                    rStation[size_t(st)] = 0.25 * rOld[size_t(st - 1)] + 0.5 * rOld[size_t(st)] + 0.25 * rOld[size_t(st + 1)];
                    zCenterStation[size_t(st)] = 0.25 * zOld[size_t(st - 1)] + 0.5 * zOld[size_t(st)] + 0.25 * zOld[size_t(st + 1)];
                }
            }

            // Clamp every arm vertex cleanly onto an organic circular/elliptical cylinder!
            for (size_t i : armIdx) {
                auto& p = mesh.positions[i];
                const double relX = p.x - pSh.x, relY = p.y - pSh.y;
                const double t = std::clamp((relX * ux + relY * uy) / armLenXY, 0.0, 1.0);
                // Smoothly blend in from shoulder root (t = 0 -> 0.14) so shoulder-to-torso stays seamless!
                const double shoulderFade = smooth01((t + 0.05) / 0.22);
                const double stF = t * double(kStations - 1);
                const int s0 = std::clamp(int(std::floor(stF)), 0, kStations - 1);
                const int s1 = std::min(s0 + 1, kStations - 1);
                const double frac = stF - s0;
                const double rXY = rStation[size_t(s0)] * (1.0 - frac) + rStation[size_t(s1)] * frac;
                const double zC = zCenterStation[size_t(s0)] * (1.0 - frac) + zCenterStation[size_t(s1)] * frac;
                const double cPerp = cPerpStation[size_t(s0)] * (1.0 - frac) + cPerpStation[size_t(s1)] * frac;
                const double perp = (relX * nx + relY * ny) - cPerp;
                const double uPerp = std::clamp(std::abs(perp) / std::max(0.008, rXY), 0.0, 0.995);
                // Target Z envelope of a clean round cylinder at this transverse position uPerp!
                const double rZMax = rXY * options.armAspectRatio * std::sqrt(std::max(0.04, 1.0 - uPerp * uPerp));
                const double dz = p.z - zC;
                if (std::abs(dz) > rZMax) {
                    const double zTarget = zC + std::copysign(rZMax, dz);
                    p.z = p.z * (1.0 - shoulderFade) + zTarget * shoulderFade;
                    ++armVertsDeslabbed;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 2: 45-Degree Orthogonal Box-Corner Superellipse Rounding (torso, hips, skirt, legs, head)
    // ------------------------------------------------------------------
    if (options.roundBoxCorners && options.cornerRoundStrength > 1e-4) {
        // Process each horizontal band: separate left/right legs below crotch, unified torso/skirt/head above
        const double crotchY = yMin + 0.43 * H;
        for (int b = 1; b + 1 < kBins; ++b) {
            const double yLo = yMin + (double(b) / double(kBins)) * H;
            const double yHi = yMin + (double(b + 1) / double(kBins)) * H;
            const double yf = (double(b) + 0.5) / double(kBins);
            if (yf < 0.06) continue; // keep flat grounded shoes/feet untouched

            auto roundCluster = [&](const std::vector<size_t>& verts, double superExp) {
                if (verts.size() < 16) return;
                double cxMin = 1e9, cxMax = -1e9, czMin = 1e9, czMax = -1e9;
                for (size_t i : verts) {
                    cxMin = std::min(cxMin, mesh.positions[i].x);
                    cxMax = std::max(cxMax, mesh.positions[i].x);
                    czMin = std::min(czMin, mesh.positions[i].z);
                    czMax = std::max(czMax, mesh.positions[i].z);
                }
                const double cx = 0.5 * (cxMin + cxMax), cz = 0.5 * (czMin + czMax);
                const double rx = 0.5 * (cxMax - cxMin), rz = 0.5 * (czMax - czMin);
                if (rx < 0.012 || rz < 0.012) return;
                for (size_t i : verts) {
                    auto& p = mesh.positions[i];
                    const double nx = (p.x - cx) / rx;
                    const double nz = (p.z - cz) / rz;
                    const double rSuper = std::pow(std::pow(std::abs(nx), superExp) + std::pow(std::abs(nz), superExp), 1.0 / superExp);
                    if (rSuper > 1.005) {
                        const double scale = 1.0 / rSuper;
                        const double w = options.cornerRoundStrength * smooth01((rSuper - 1.005) / 0.25);
                        p.x = cx + (p.x - cx) * (1.0 - w + w * scale);
                        p.z = cz + (p.z - cz) * (1.0 - w + w * scale);
                        ++cornerVertsRounded;
                    }
                }
            };

            if (yHi <= crotchY) {
                // Separate left & right legs cleanly!
                std::vector<size_t> legL, legR;
                for (size_t i = 0; i < nv; ++i) {
                    const auto& p = mesh.positions[i];
                    if (p.y < yLo || p.y > yHi) continue;
                    if (p.x >= xSym) legL.push_back(i);
                    else legR.push_back(i);
                }
                roundCluster(legL, 2.05);
                roundCluster(legR, 2.05);
            } else {
                // Torso / skirt / head (excluding lateral arms already cylindrified!)
                std::vector<size_t> core;
                const double coreLimit = (yf < 0.57) ? 0.145 * H
                                       : (yf < 0.81 ? measuredTorsoW * 1.06 : 0.12 * H);
                for (size_t i = 0; i < nv; ++i) {
                    const auto& p = mesh.positions[i];
                    if (p.y < yLo || p.y > yHi) continue;
                    if (std::abs(p.x - xSym) <= coreLimit) core.push_back(i);
                }
                roundCluster(core, (yf > 0.81) ? 2.15 : 2.25);
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 3: Front/Rear Macroscopic Depth Envelope Carving (carves chin-neck recess, waist, collarbone)
    // ------------------------------------------------------------------
    if (options.carveDepthEnvelope && options.depthCarveStrength > 1e-4 && (frontMap.loaded || rearMap.loaded)) {
        // Compute per-vertex smooth normal so we only carve along view axis on clearly visible front/rear surfaces
        std::vector<Vec3> vNorm(nv, {0, 0, 0});
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f];
            if (mesh.faceOffsets[f + 1] - s < 3) continue;
            const uint32_t a = mesh.cornerVerts[s], b = mesh.cornerVerts[s + 1], c = mesh.cornerVerts[s + 2];
            const Vec3 fn = vCross(vSub(mesh.positions[b], mesh.positions[a]), vSub(mesh.positions[c], mesh.positions[a]));
            vNorm[a] = vAdd(vNorm[a], fn);
            vNorm[b] = vAdd(vNorm[b], fn);
            vNorm[c] = vAdd(vNorm[c], fn);
        }
        for (auto& n : vNorm) n = vUnit(n);

        // Calibrate depth-to-Z linear regression on visible front & rear torso/head vertices
        auto fitDepthLinear = [&](const DepthViewMap& dm, double zSign, double& outSlope, double& outBias) -> bool {
            if (!dm.loaded) return false;
            double sD = 0, sZ = 0, sDD = 0, sDZ = 0;
            size_t cnt = 0;
            for (size_t i = 0; i < nv; ++i) {
                const auto& p = mesh.positions[i];
                if (vNorm[i].z * zSign < 0.55) continue;
                const double yf = (p.y - yMin) / H;
                if (yf < 0.12 || yf > 0.96) continue;
                float d = 0.f;
                if (!dm.sample(p, d)) continue;
                const double zCoord = p.z * zSign;
                sD += d; sZ += zCoord; sDD += double(d) * double(d); sDZ += double(d) * zCoord;
                ++cnt;
            }
            if (cnt < 100) return false;
            const double inv = 1.0 / double(cnt);
            const double mD = sD * inv, mZ = sZ * inv;
            const double varD = sDD * inv - mD * mD;
            if (varD < 1e-4) return false;
            outSlope = std::clamp((sDZ * inv - mD * mZ) / varD, 0.04 * H, 0.22 * H);
            outBias = mZ - outSlope * mD;
            return true;
        };

        double fSlope = 0, fBias = 0, rSlope = 0, rBias = 0;
        const bool hasF = fitDepthLinear(frontMap, +1.0, fSlope, fBias);
        const bool hasR = fitDepthLinear(rearMap, -1.0, rSlope, rBias);

        for (size_t i = 0; i < nv; ++i) {
            auto& p = mesh.positions[i];
            const double yf = (p.y - yMin) / H;
            if (yf < 0.07) continue; // protect flat grounded soles
            const double maxCarve = (yf >= 0.78 && yf <= 0.86) ? 0.038 : 0.024; // deeper allowance under chin/neck!
            if (hasF && vNorm[i].z > 0.35) {
                float d = 0.f;
                if (frontMap.sample(p, d)) {
                    const double zPred = fSlope * double(d) + fBias;
                    const double delta = zPred - p.z;
                    // Carve INWARD cleanly where depth shows recess (neck/under-chin/waist/collarbone), gentle outward pull
                    const double clamped = std::clamp(delta, -maxCarve, 0.012);
                    const double w = options.depthCarveStrength * smooth01((vNorm[i].z - 0.35) / 0.45);
                    if (std::abs(clamped * w) > 0.0005) {
                        p.z += clamped * w;
                        ++depthVertsCarved;
                    }
                }
            } else if (hasR && vNorm[i].z < -0.35) {
                float d = 0.f;
                if (rearMap.sample(p, d)) {
                    const double zPred = -(rSlope * double(d) + rBias);
                    const double delta = zPred - p.z;
                    const double clamped = std::clamp(delta, -0.012, maxCarve);
                    const double w = options.depthCarveStrength * smooth01((-vNorm[i].z - 0.35) / 0.45);
                    if (std::abs(clamped * w) > 0.0005) {
                        p.z += clamped * w;
                        ++depthVertsCarved;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 4: Volume-Preserving Taubin Smoothing (erases transition creases while keeping topology watertight!)
    // ------------------------------------------------------------------
    if (options.smoothPasses > 0) {
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f];
            const uint32_t e = mesh.faceOffsets[f + 1];
            for (uint32_t k = s; k < e; ++k) {
                const uint32_t u = mesh.cornerVerts[k];
                const uint32_t v = mesh.cornerVerts[k + 1 < e ? k + 1 : s];
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
        }
        for (int it = 0; it < options.smoothPasses; ++it) {
            const double lam = (it % 2 == 0) ? 0.46 : -0.38;
            auto nextP = mesh.positions;
            for (size_t i = 0; i < nv; ++i) {
                if (mesh.positions[i].y <= yMin + 0.012 || adj[i].empty()) continue;
                double sx = 0, sy = 0, sz = 0;
                for (uint32_t nb : adj[i]) {
                    sx += mesh.positions[nb].x;
                    sy += mesh.positions[nb].y;
                    sz += mesh.positions[nb].z;
                }
                const double inv = 1.0 / double(adj[i].size());
                nextP[i].x += lam * (sx * inv - mesh.positions[i].x);
                nextP[i].y += lam * (sy * inv - mesh.positions[i].y);
                nextP[i].z += lam * (sz * inv - mesh.positions[i].z);
            }
            mesh.positions.swap(nextP);
        }
    }

    for (size_t i = 0; i < nv; ++i) {
        const Vec3 d = vSub(mesh.positions[i], origPos[i]);
        maxMoveMm = std::max(maxMoveMm, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) * 1000.0);
    }

    mesh.buildTopology();
    mesh.modified = true;

    const std::string staged = outputGLB + ".staged.glb";
    if (const auto parent = fs::path(outputGLB).parent_path(); !parent.empty())
        fs::create_directories(parent);
    sc.saveGLB(staged);
    forge::renameReplacing(staged, outputGLB);

    return {
        {"schema", "forge.depth-hull/1"},
        {"ok", true},
        {"in", inputGLB},
        {"out", outputGLB},
        {"layer", layer->name},
        {"front_depth_loaded", frontMap.loaded},
        {"rear_depth_loaded", rearMap.loaded},
        {"arm_verts_deslabbed", armVertsDeslabbed},
        {"corner_verts_rounded", cornerVertsRounded},
        {"depth_verts_carved", depthVertsCarved},
        {"max_move_mm", std::round(maxMoveMm * 10.0) / 10.0},
    };
}

nlohmann::json projectFaceCloseupGLB(const std::string& inputGLB,
                                     const std::string& outputGLB,
                                     const std::string& faceImagePath,
                                     const FaceProjectOptions& options) {
    const ReviewImage portrait = loadReviewImage(faceImagePath);
    if (portrait.width < 32 || portrait.height < 32)
        throw std::invalid_argument("face-project: failed to load portrait image " + faceImagePath);

    const ReviewScene scene = loadReviewScene(inputGLB, true);
    if (scene.positions.empty() || scene.triangles.empty() || scene.uv0.empty() || scene.textures.empty())
        throw std::invalid_argument("face-project: input GLB must have UV0 and an embedded baseColor texture");

    // Locate baseColor texture index from first textured material
    int baseTexIdx = 0;
    for (const auto& mat : scene.materials) {
        if (mat.texture >= 0 && mat.texture < int(scene.textures.size())) {
            baseTexIdx = mat.texture;
            break;
        }
    }
    const ReviewTexture& srcTex = scene.textures[size_t(baseTexIdx)];
    int TW = srcTex.width, TH = srcTex.height;
    std::vector<uint8_t> texRgba = srcTex.rgba;
    // Upscale baseColor texture to minTexSize if needed so high-res eyes stay razor crisp!
    if (TW < options.minTexSize || TH < options.minTexSize) {
        const int newW = std::max(TW, options.minTexSize);
        const int newH = std::max(TH, options.minTexSize);
        ReviewImage tmp{TW, TH, texRgba};
        std::vector<uint8_t> up(size_t(newW) * size_t(newH) * 4);
        for (int y = 0; y < newH; ++y)
            for (int x = 0; x < newW; ++x) {
                double c[4];
                sampleBilinearRGBA(tmp, double(x) / double(newW - 1), double(y) / double(newH - 1), c);
                const size_t k = (size_t(y) * size_t(newW) + size_t(x)) * 4;
                for (int ch = 0; ch < 4; ++ch)
                    up[k + size_t(ch)] = uint8_t(std::clamp(std::lround(c[ch] * 255.0), 0L, 255L));
            }
        TW = newW; TH = newH;
        texRgba.swap(up);
    }

    // 1. Auto-detect skin face oval inside the portrait image (upper 75% to exclude neck/collarbones!)
    //    Find horizontal skin-row widths to pinpoint exact forehead top, cheekbones, and chin bottom!
    int pMinY = portrait.height, pMaxY = 0;
    std::vector<int> rowXLo(size_t(portrait.height), portrait.width), rowXHi(size_t(portrait.height), -1);
    std::vector<int> rowSkinCnt(size_t(portrait.height), 0);
    double portSkinR = 0, portSkinG = 0, portSkinB = 0;
    size_t portSkinN = 0;
    const int xMidLo = int(portrait.width * 0.24), xMidHi = int(portrait.width * 0.76);
    const int yTopLimit = int(portrait.height * 0.14), yBotLimit = int(portrait.height * 0.74);
    for (int y = yTopLimit; y < yBotLimit; ++y) {
        for (int x = xMidLo; x < xMidHi; ++x) {
            const size_t k = (size_t(y) * size_t(portrait.width) + size_t(x)) * 4;
            if (isSkinPixel(portrait.rgba[k], portrait.rgba[k + 1], portrait.rgba[k + 2])) {
                rowXLo[size_t(y)] = std::min(rowXLo[size_t(y)], x);
                rowXHi[size_t(y)] = std::max(rowXHi[size_t(y)], x);
                ++rowSkinCnt[size_t(y)];
                portSkinR += portrait.rgba[k] / 255.0;
                portSkinG += portrait.rgba[k + 1] / 255.0;
                portSkinB += portrait.rgba[k + 2] / 255.0;
                ++portSkinN;
            }
        }
    }
    if (portSkinN < 200) throw std::runtime_error("face-project: could not detect skin face oval in portrait");
    portSkinR /= double(portSkinN);
    portSkinG /= double(portSkinN);
    portSkinB /= double(portSkinN);

    // Peak skin row = cheek/brow band; scan up to forehead top and down to chin pinch!
    int peakY = yTopLimit;
    int maxWidth = 0;
    for (int y = yTopLimit; y < yBotLimit; ++y) {
        const int w = rowXHi[size_t(y)] - rowXLo[size_t(y)];
        if (rowSkinCnt[size_t(y)] > 25 && w > maxWidth) {
            maxWidth = w;
            peakY = y;
        }
    }
    // Scan upward for true forehead hairline (solid skin width >= 85 px so hair speculars never trigger!)
    pMinY = peakY;
    for (int y = peakY; y >= yTopLimit; --y) {
        if (rowSkinCnt[size_t(y)] >= 85) pMinY = y;
        else if (peakY - y > portrait.height / 10) break;
    }
    // Scan downward for chin tip (right where narrowest neck begins, stopping before collarbones widen!)
    pMaxY = peakY;
    int chinY = peakY;
    int minNeckW = maxWidth;
    for (int y = peakY + portrait.height / 10; y < yBotLimit; ++y) {
        const int w = rowXHi[size_t(y)] - rowXLo[size_t(y)];
        if (rowSkinCnt[size_t(y)] >= 40 && w < minNeckW) {
            minNeckW = w;
            chinY = y;
        }
    }
    pMaxY = std::max(peakY + maxWidth / 3, chinY);

    // Measure median face center X and cheek half-width (excluding protruding ears via central 75% skin core)
    double pCx = 0.5 * portrait.width;
    double pHalfW = 0.46 * double(maxWidth);
    {
        double sumC = 0.0, sumW = 0.0; int cntC = 0;
        for (int y = pMinY + (pMaxY - pMinY) / 3; y <= pMinY + 2 * (pMaxY - pMinY) / 3; ++y) {
            if (rowXHi[size_t(y)] > rowXLo[size_t(y)]) {
                sumC += 0.5 * (rowXLo[size_t(y)] + rowXHi[size_t(y)]);
                sumW += 0.5 * (rowXHi[size_t(y)] - rowXLo[size_t(y)]);
                ++cntC;
            }
        }
        if (cntC > 0) {
            pCx = sumC / double(cntC);
            pHalfW = 0.90 * (sumW / double(cntC));
        }
    }
    const double pCy = 0.5 * (pMinY + pMaxY);
    const double pHalfH = std::max(16.0, 0.5 * double(pMaxY - pMinY));

    // 2. Measure 3D character head/face bounds and existing face/neck skin color for color harmonization
    double xMin = 1e30, xMax = -1e30, yMin = 1e30, yMax = -1e30;
    for (const auto& p : scene.positions) {
        xMin = std::min(xMin, p.x); xMax = std::max(xMax, p.x);
        yMin = std::min(yMin, p.y); yMax = std::max(yMax, p.y);
    }
    const double H = std::max(0.25, yMax - yMin);
    const double xCenter = 0.5 * (xMin + xMax);

    // Measure anterior face Z frontmost extent in the face band so we only project onto front face, not back of head
    const double yFaceLo = yMin + options.yMinFrac * H;
    const double yFaceHi = yMin + options.yMaxFrac * H;
    const double yFaceMid = 0.5 * (yFaceLo + yFaceHi);
    const double rFaceY = 0.5 * (yFaceHi - yFaceLo);
    const double rFaceX = options.halfWidthFrac * H;

    double zFaceMax = -1e30;
    for (size_t i = 0; i < scene.positions.size(); ++i) {
        const auto& p = scene.positions[i];
        if (p.y >= yFaceLo && p.y <= yFaceHi && std::abs(p.x - xCenter) <= rFaceX * 1.15)
            zFaceMax = std::max(zFaceMax, p.z);
    }
    const double zFaceBackCutoff = zFaceMax - 0.085 * H;

    // Sample existing face/neck skin color from the GLB texture to match skin tone seamlessly!
    double gainR = 1.0, gainG = 1.0, gainB = 1.0;
    if (options.matchSkinTone) {
        double mR = 0, mG = 0, mB = 0;
        size_t mN = 0;
        for (size_t i = 0; i < scene.positions.size(); ++i) {
            const auto& p = scene.positions[i];
            const double yf = (p.y - yMin) / H;
            // Sample clean lower face / upper neck front-facing skin
            if (yf < options.yMinFrac - 0.045 || yf > options.yMinFrac + 0.045) continue;
            if (std::abs(p.x - xCenter) > rFaceX * 0.65 || p.z < zFaceBackCutoff) continue;
            if (i < scene.normals.size() && scene.normals[i].z < 0.45) continue;
            const int tx = std::clamp(int(std::lround(scene.uv0[i][0] * (TW - 1))), 0, TW - 1);
            const int ty = std::clamp(int(std::lround(scene.uv0[i][1] * (TH - 1))), 0, TH - 1);
            const size_t k = (size_t(ty) * size_t(TW) + size_t(tx)) * 4;
            if (isSkinPixel(texRgba[k], texRgba[k + 1], texRgba[k + 2])) {
                mR += texRgba[k] / 255.0;
                mG += texRgba[k + 1] / 255.0;
                mB += texRgba[k + 2] / 255.0;
                ++mN;
            }
        }
        if (mN >= 12) {
            gainR = std::clamp((mR / double(mN)) / std::max(0.1, portSkinR), 0.82, 1.18);
            gainG = std::clamp((mG / double(mN)) / std::max(0.1, portSkinG), 0.82, 1.18);
            gainB = std::clamp((mB / double(mN)) / std::max(0.1, portSkinB), 0.82, 1.18);
        }
    }

    // 3. Rasterize anterior face triangles directly into the UV texture with high-res supersampled projection!
    const size_t nTris = scene.triangles.size() / 3;
    std::vector<uint8_t> written(size_t(TW) * size_t(TH), 0);
    size_t texelsProjected = 0;

    for (size_t t = 0; t < nTris; ++t) {
        const uint32_t i0 = scene.triangles[t * 3 + 0];
        const uint32_t i1 = scene.triangles[t * 3 + 1];
        const uint32_t i2 = scene.triangles[t * 3 + 2];
        const Vec3 p0 = scene.positions[i0], p1 = scene.positions[i1], p2 = scene.positions[i2];
        const Vec3 fn = vUnit(vCross(vSub(p1, p0), vSub(p2, p0)));
        if (fn.z < options.minNormalZ) continue;
        // Quick bounding reject outside anterior face oval
        const double tYMin = std::min({p0.y, p1.y, p2.y}), tYMax = std::max({p0.y, p1.y, p2.y});
        if (tYMax < yFaceLo - 0.02 || tYMin > yFaceHi + 0.02) continue;
        const double tXMin = std::min({p0.x, p1.x, p2.x}), tXMax = std::max({p0.x, p1.x, p2.x});
        if (tXMax < xCenter - rFaceX * 1.25 || tXMin > xCenter + rFaceX * 1.25) continue;
        if (std::max({p0.z, p1.z, p2.z}) < zFaceBackCutoff) continue;

        const double u0 = scene.uv0[i0][0] * TW, v0 = scene.uv0[i0][1] * TH;
        const double u1 = scene.uv0[i1][0] * TW, v1 = scene.uv0[i1][1] * TH;
        const double u2 = scene.uv0[i2][0] * TW, v2 = scene.uv0[i2][1] * TH;
        const double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if (std::abs(area) < 1e-6) continue;
        const double invArea = 1.0 / area;

        const int bx0 = std::max(0, int(std::floor(std::min({u0, u1, u2}))) - 1);
        const int bx1 = std::min(TW - 1, int(std::ceil(std::max({u0, u1, u2}))) + 1);
        const int by0 = std::max(0, int(std::floor(std::min({v0, v1, v2}))) - 1);
        const int by1 = std::min(TH - 1, int(std::ceil(std::max({v0, v1, v2}))) + 1);

        for (int ty = by0; ty <= by1; ++ty) {
            for (int tx = bx0; tx <= bx1; ++tx) {
                const double px = tx + 0.5, py = ty + 0.5;
                double w0 = ((u1 - px) * (v2 - py) - (u2 - px) * (v1 - py)) * invArea;
                double w1 = ((u2 - px) * (v0 - py) - (u0 - px) * (v2 - py)) * invArea;
                double w2 = 1.0 - w0 - w1;
                if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
                w0 = std::max(0.0, w0); w1 = std::max(0.0, w1); w2 = std::max(0.0, w2);
                const double ws = w0 + w1 + w2;
                if (ws <= 1e-8) continue;
                w0 /= ws; w1 /= ws; w2 /= ws;

                const Vec3 wp{p0.x * w0 + p1.x * w1 + p2.x * w2,
                              p0.y * w0 + p1.y * w1 + p2.y * w2,
                              p0.z * w0 + p1.z * w1 + p2.z * w2};
                if (wp.z < zFaceBackCutoff) continue;

                // Normalized face oval coordinates nx, ny in [-1..+1] (+ny = up toward forehead)
                const double nx = (wp.x - xCenter) / (rFaceX * options.scaleX);
                const double ny = ((wp.y - yFaceMid) / (rFaceY * options.scaleY)) - options.offsetY;
                const double rEll = std::hypot(nx, ny);
                if (rEll >= 1.08) continue;

                // Map 3D face oval coordinates cleanly onto the detected portrait face oval!
                const double pu = (pCx + nx * pHalfW) / double(portrait.width);
                const double pv = (pCy - ny * pHalfH) / double(portrait.height);
                if (pu <= 0.01 || pu >= 0.99 || pv <= 0.01 || pv >= 0.99) continue;

                double rgbaP[4];
                sampleBilinearRGBA(portrait, pu, pv, rgbaP);
                const size_t k = (size_t(ty) * size_t(TW) + size_t(tx)) * 4;
                // Hair-bang guard: don't project 2D portrait hair onto 3D forehead/cheeks, and don't overwrite
                // 3D sculpted chestnut bangs on upper forehead/temples (never skip lower jaw/chin skin!)
                const double pLum = 0.299 * rgbaP[0] + 0.587 * rgbaP[1] + 0.114 * rgbaP[2];
                const double eLum = (0.299 * texRgba[k] + 0.587 * texRgba[k + 1] + 0.114 * texRgba[k + 2]) / 255.0;
                const bool inEyeBrowMouthCore = (std::abs(nx) < 0.72 && ny > -0.78 && ny < 0.45);
                const bool inHairZone = (ny > 0.18 || std::abs(nx) > 0.86);
                if (!inEyeBrowMouthCore && (pLum < 0.46 || (inHairZone && eLum < 0.44))) continue;

                // Smooth C1 elliptical feather + normal-facing taper at cheeks/hairline/chin
                const double edgeW = 1.0 - smooth01((rEll - (1.0 - options.feather)) / std::max(0.05, options.feather));
                const double normW = smooth01((fn.z - options.minNormalZ) / 0.25);
                const double alpha = edgeW * normW;
                if (alpha <= 1e-3) continue;

                const double pr = std::clamp(rgbaP[0] * gainR, 0.0, 1.0);
                const double pg = std::clamp(rgbaP[1] * gainG, 0.0, 1.0);
                const double pb = std::clamp(rgbaP[2] * gainB, 0.0, 1.0);
                texRgba[k + 0] = uint8_t(std::clamp(std::lround((texRgba[k + 0] * (1.0 - alpha) + pr * 255.0 * alpha)), 0L, 255L));
                texRgba[k + 1] = uint8_t(std::clamp(std::lround((texRgba[k + 1] * (1.0 - alpha) + pg * 255.0 * alpha)), 0L, 255L));
                texRgba[k + 2] = uint8_t(std::clamp(std::lround((texRgba[k + 2] * (1.0 - alpha) + pb * 255.0 * alpha)), 0L, 255L));
                written[size_t(ty) * size_t(TW) + size_t(tx)] = 1;
                ++texelsProjected;
            }
        }
    }

    // 3b. 2-pass UV gutter bleed strictly around projected face islands so bilinear sampling & decimation never pull seam blotches
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint8_t> nextWritten = written;
        std::vector<uint8_t> nextRgba = texRgba;
        for (int y = 1; y + 1 < TH; ++y) {
            for (int x = 1; x + 1 < TW; ++x) {
                const size_t idx = size_t(y) * size_t(TW) + size_t(x);
                if (written[idx]) continue;
                int sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const size_t ni = size_t(y + dy) * size_t(TW) + size_t(x + dx);
                        if (!written[ni]) continue;
                        sr += texRgba[ni * 4 + 0];
                        sg += texRgba[ni * 4 + 1];
                        sb += texRgba[ni * 4 + 2];
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    // Only bleed into bright/gutter texels (never overwrite solid dark brown hair islands)
                    const double curLum = (0.299 * texRgba[idx * 4] + 0.587 * texRgba[idx * 4 + 1] + 0.114 * texRgba[idx * 4 + 2]) / 255.0;
                    if (curLum > 0.42) {
                        nextRgba[idx * 4 + 0] = uint8_t(sr / cnt);
                        nextRgba[idx * 4 + 1] = uint8_t(sg / cnt);
                        nextRgba[idx * 4 + 2] = uint8_t(sb / cnt);
                        nextWritten[idx] = 1;
                    }
                }
            }
        }
        written.swap(nextWritten);
        texRgba.swap(nextRgba);
    }

    // Write modified texture back cleanly into GLB preserving ALL skins, rigs, animations, and morphs!
    glbedit::Editor ed(inputGLB);
    size_t imgIndex = 0;
    if (ed.json.contains("textures") && size_t(baseTexIdx) < ed.json["textures"].size()) {
        imgIndex = ed.json["textures"][size_t(baseTexIdx)].value("source", size_t(0));
    }
    ed.replaceImage(imgIndex, encodeRgbaPng(TW, TH, texRgba), "image/png");
    if (const auto parent = fs::path(outputGLB).parent_path(); !parent.empty())
        fs::create_directories(parent);
    const std::string staged = outputGLB + ".staged.glb";
    ed.write(staged);
    forge::renameReplacing(staged, outputGLB);

    return {
        {"schema", "forge.face-project/1"},
        {"ok", true},
        {"in", inputGLB},
        {"out", outputGLB},
        {"portrait", faceImagePath},
        {"texture_px", {TW, TH}},
        {"portrait_face_px", {int(std::lround(pCx - pHalfW)), pMinY, int(std::lround(pCx + pHalfW)), pMaxY}},
        {"skin_tone_gain", {std::round(gainR * 1000.0) / 1000.0, std::round(gainG * 1000.0) / 1000.0, std::round(gainB * 1000.0) / 1000.0}},
        {"texels_projected", texelsProjected},
    };
}

} // namespace forge
