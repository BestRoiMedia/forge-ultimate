#include "forge/AnatomyBase.hpp"
#include "forge/AnatomyGraft.hpp"
#include "forge/Portable.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <manifold/manifold.h>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
using manifold::Manifold;
using manifold::MeshGL;
using blender::ForgeMesh;
using blender::ForgeScene;
using blender::ForgeSceneLayer;

constexpr double kPi = 3.14159265358979323846;

struct V3 {
    double x{0}, y{0}, z{0};
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
inline double dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double len3(const V3& a) { return std::sqrt(dot3(a, a)); }
inline V3 unit3(const V3& a, const V3& fb = {0, 1, 0}) {
    const double l = len3(a);
    return l > 1e-12 ? a * (1.0 / l) : fb;
}
inline double clamp01(double t) { return std::clamp(t, 0.0, 1.0); }
inline double smooth01(double t) {
    t = clamp01(t);
    return t * t * (3.0 - 2.0 * t);
}

Manifold buildClosedLoft(const std::vector<std::vector<V3>>& rings) {
    if (rings.size() < 2 || rings[0].size() < 3) return Manifold();
    const size_t R = rings.size();
    const size_t M = rings[0].size();
    MeshGL gl;
    gl.numProp = 3;
    auto pushV = [&](const V3& p) -> uint32_t {
        const uint32_t id = uint32_t(gl.vertProperties.size() / 3);
        gl.vertProperties.push_back(float(p.x));
        gl.vertProperties.push_back(float(p.y));
        gl.vertProperties.push_back(float(p.z));
        return id;
    };
    V3 c0{0, 0, 0}, c1{0, 0, 0};
    for (size_t j = 0; j < M; ++j) { c0 = c0 + rings.front()[j]; c1 = c1 + rings.back()[j]; }
    c0 = c0 * (1.0 / double(M));
    c1 = c1 * (1.0 / double(M));
    const uint32_t capStart = pushV(c0);
    std::vector<uint32_t> ringBase(R);
    for (size_t r = 0; r < R; ++r) {
        ringBase[r] = uint32_t(gl.vertProperties.size() / 3);
        for (size_t j = 0; j < M; ++j) pushV(rings[r][j]);
    }
    const uint32_t capEnd = pushV(c1);
    auto addTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        gl.triVerts.push_back(a); gl.triVerts.push_back(b); gl.triVerts.push_back(c);
    };
    for (size_t j = 0; j < M; ++j) addTri(capStart, ringBase[0] + uint32_t((j + 1) % M), ringBase[0] + uint32_t(j));
    for (size_t r = 0; r + 1 < R; ++r) {
        const uint32_t b0 = ringBase[r], b1 = ringBase[r + 1];
        for (size_t j = 0; j < M; ++j) {
            const uint32_t jn = uint32_t((j + 1) % M);
            addTri(b0 + uint32_t(j), b0 + jn, b1 + jn);
            addTri(b0 + uint32_t(j), b1 + jn, b1 + uint32_t(j));
        }
    }
    for (size_t j = 0; j < M; ++j) addTri(capEnd, ringBase[R - 1] + uint32_t(j), ringBase[R - 1] + uint32_t((j + 1) % M));
    double vol6 = 0.0;
    for (size_t t = 0; t + 2 < gl.triVerts.size(); t += 3) {
        auto getP = [&](uint32_t id) -> V3 {
            return {gl.vertProperties[id * 3], gl.vertProperties[id * 3 + 1], gl.vertProperties[id * 3 + 2]};
        };
        vol6 += dot3(getP(gl.triVerts[t]), cross3(getP(gl.triVerts[t + 1]), getP(gl.triVerts[t + 2])));
    }
    if (vol6 < 0.0) {
        for (size_t t = 0; t + 2 < gl.triVerts.size(); t += 3) std::swap(gl.triVerts[t + 1], gl.triVerts[t + 2]);
    }
    gl.Merge();
    return Manifold(gl);
}

// Smooth cylindrical/elliptical limb tube loft along a polyline of centers with per-station (rx, rz) radii
Manifold buildLimbLoft(const std::vector<V3>& pts, const std::vector<double>& r1, const std::vector<double>& r2,
                       const V3& sideHint, int segs = 28) {
    std::vector<std::vector<V3>> rings;
    rings.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        V3 tan;
        if (i == 0) tan = unit3(pts[1] - pts[0]);
        else if (i + 1 == pts.size()) tan = unit3(pts[i] - pts[i - 1]);
        else tan = unit3(pts[i + 1] - pts[i - 1]);
        V3 e1 = unit3(sideHint - tan * dot3(sideHint, tan), {0, 0, 1});
        V3 e2 = unit3(cross3(tan, e1), {1, 0, 0});
        std::vector<V3> ring(static_cast<size_t>(segs));
        for (int j = 0; j < segs; ++j) {
            const double ang = 2.0 * kPi * double(j) / double(segs);
            ring[size_t(j)] = pts[i] + e1 * (r1[i] * std::cos(ang)) + e2 * (r2[i] * std::sin(ang));
        }
        rings.push_back(std::move(ring));
    }
    return buildClosedLoft(rings);
}

struct SilSpan {
    double lo{0}, hi{0};
    bool valid{false};
};

// Measure contiguous central foreground span outward from x = 0 at height y (stops at the FIRST gap
// so torso width NEVER accidentally jumps across the armpit gap into the A-pose arms!)
SilSpan measureCentralSpanAtY(const ReviewView& v, const std::vector<uint8_t>& fig, double yWorld,
                              double maxHalfClip = 0.20) {
    SilSpan sp;
    const int py = int(std::lround(v.camera.originY - yWorld * v.camera.pixelsPerMeter));
    if (py < 0 || py >= v.camera.height) return sp;
    const int cx = std::clamp(int(std::lround(v.camera.originX)), 0, v.camera.width - 1);
    if (!fig[size_t(py) * size_t(v.camera.width) + size_t(cx)]) return sp;
    int pxL = cx, pxR = cx;
    const int maxPx = int(std::lround(maxHalfClip * v.camera.pixelsPerMeter));
    while (pxL > 0 && cx - pxL < maxPx && fig[size_t(py) * size_t(v.camera.width) + size_t(pxL - 1)]) --pxL;
    while (pxR + 1 < v.camera.width && pxR - cx < maxPx && fig[size_t(py) * size_t(v.camera.width) + size_t(pxR + 1)]) ++pxR;
    sp.lo = (double(pxL) - v.camera.originX) / v.camera.pixelsPerMeter;
    sp.hi = (double(pxR) - v.camera.originX) / v.camera.pixelsPerMeter;
    sp.valid = (sp.hi > sp.lo);
    return sp;
}

// Measure horizontal foreground span in world coordinates at height y from a ReviewView silhouette
SilSpan measureSpanAtY(const ReviewView& v, const std::vector<uint8_t>& fig, double yWorld,
                       double xClipLo = -1e9, double xClipHi = 1e9) {
    SilSpan sp;
    const int py = int(std::lround(v.camera.originY - yWorld * v.camera.pixelsPerMeter));
    if (py < 0 || py >= v.camera.height) return sp;
    double lo = 1e9, hi = -1e9;
    bool any = false;
    for (int px = 0; px < v.camera.width; ++px) {
        if (!fig[size_t(py) * size_t(v.camera.width) + size_t(px)]) continue;
        const double sx = (double(px) - v.camera.originX) / v.camera.pixelsPerMeter;
        if (sx < xClipLo || sx > xClipHi) continue;
        lo = std::min(lo, sx);
        hi = std::max(hi, sx);
        any = true;
    }
    if (any && hi > lo) { sp.lo = lo; sp.hi = hi; sp.valid = true; }
    return sp;
}

ForgeMesh manifoldToForgeMesh(const Manifold& m) {
    const MeshGL gl = m.GetMeshGL();
    ForgeMesh out;
    const size_t nv = gl.vertProperties.size() / size_t(gl.numProp);
    out.positions.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        out.positions[i] = {double(gl.vertProperties[i * size_t(gl.numProp) + 0]),
                            double(gl.vertProperties[i * size_t(gl.numProp) + 1]),
                            double(gl.vertProperties[i * size_t(gl.numProp) + 2])};
    }
    const size_t nf = gl.triVerts.size() / 3;
    out.faceOffsets.resize(nf + 1);
    out.cornerVerts.resize(nf * 3);
    for (size_t f = 0; f < nf; ++f) {
        out.faceOffsets[f] = uint32_t(f * 3);
        out.cornerVerts[f * 3 + 0] = gl.triVerts[f * 3 + 0];
        out.cornerVerts[f * 3 + 1] = gl.triVerts[f * 3 + 1];
        out.cornerVerts[f * 3 + 2] = gl.triVerts[f * 3 + 2];
    }
    out.faceOffsets[nf] = uint32_t(nf * 3);
    out.buildTopology();
    out.modified = true;
    return out;
}

} // namespace

nlohmann::json buildAnatomyBaseGLB(const std::string& viewsJsonPath,
                                   const std::string& outputGLB,
                                   const AnatomyBaseOptions& options) {
    std::ifstream vf(viewsJsonPath);
    if (!vf) throw std::invalid_argument("anatomy-base: cannot open views file " + viewsJsonPath);
    const J viewsDoc = J::parse(vf);
    const std::string baseDir = fs::path(viewsJsonPath).parent_path().string();
    const std::vector<ReviewView> views = loadReviewViews(viewsDoc, baseDir, true);

    const ReviewView* frontV = nullptr;
    const ReviewView* profV = nullptr;
    std::vector<uint8_t> frontFig, profFig;
    for (const auto& v : views) {
        if (v.rgba.empty()) continue;
        if (v.camera.towardCamera.z > 0.7 && !frontV) {
            frontV = &v;
            frontFig = reviewDrawnFigure(v.rgba, v.camera.width, v.camera.height);
        } else if (std::abs(v.camera.towardCamera.x) > 0.7 && !profV) {
            profV = &v;
            profFig = reviewDrawnFigure(v.rgba, v.camera.width, v.camera.height);
        }
    }

    const double H = (options.heightM > 0.25) ? options.heightM : viewsDoc.value("height_m", 1.66);
    const bool isAnime = (options.style != "realistic");

    // 1. Measure key anatomical widths & depths directly from front + profile turnaround silhouettes!
    //    Use central-contiguous span so torso/waist NEVER jumps across the armpit gap into the A-pose arms!
    auto frontHalfW = [&](double yf, double defFrac, double maxClip = 0.16) {
        if (!frontV) return defFrac * H;
        const SilSpan sp = measureCentralSpanAtY(*frontV, frontFig, yf * H, maxClip * H);
        return sp.valid ? std::clamp(0.5 * (sp.hi - sp.lo), 0.015 * H, maxClip * H) : defFrac * H;
    };
    auto profDepth = [&](double yf, double defZLo, double defZHi) -> std::pair<double, double> {
        if (!profV) return {defZLo * H, defZHi * H};
        // Note: for profile camera looking from +X toward -X, screen right = up x toward = (0,1,0)x(1,0,0) = (0,0,-1)
        // so world Z = -sx! (If toward.x < 0, world Z = +sx.)
        const double zSign = (profV->camera.towardCamera.x > 0.0) ? -1.0 : +1.0;
        const SilSpan sp = measureSpanAtY(*profV, profFig, yf * H, -0.22 * H, 0.22 * H);
        if (!sp.valid) return {defZLo * H, defZHi * H};
        const double zA = sp.lo * zSign, zB = sp.hi * zSign;
        return {std::min(zA, zB), std::max(zA, zB)};
    };

    const double waistW   = frontHalfW(0.61, 0.068, 0.115);
    const double chestW   = frontHalfW(0.70, 0.088, 0.130);
    const double hipW     = frontHalfW(0.51, 0.112, 0.165);
    const double hemW     = frontHalfW(0.43, 0.135, 0.195);
    const double neckW    = std::clamp(frontHalfW(0.815, 0.032, 0.060), 0.024 * H, 0.042 * H);
    const double shSpanX  = std::clamp(frontHalfW(0.765, 0.105, 0.145), chestW * 1.05, 0.138 * H);

    // Measure actual A-pose arm tip reach & height from front silhouette
    double armTipX = 0.255 * H, armTipY = 0.485 * H;
    if (frontV) {
        double bestReach = 0.0;
        for (int py = int(frontV->camera.originY - 0.72 * H * frontV->camera.pixelsPerMeter);
             py <= int(frontV->camera.originY - 0.34 * H * frontV->camera.pixelsPerMeter); ++py) {
            if (py < 0 || py >= frontV->camera.height) continue;
            for (int px = 0; px < frontV->camera.width; ++px) {
                if (!frontFig[size_t(py) * size_t(frontV->camera.width) + size_t(px)]) continue;
                const double wx = std::abs((double(px) - frontV->camera.originX) / frontV->camera.pixelsPerMeter);
                if (wx > bestReach) {
                    bestReach = wx;
                    armTipX = wx;
                    armTipY = (frontV->camera.originY - double(py)) / frontV->camera.pixelsPerMeter;
                }
            }
        }
    }
    const double wristX = std::max(shSpanX + 0.08 * H, armTipX - 0.048 * H);
    const double wristY = std::clamp(armTipY + 0.082 * H, 0.45 * H, 0.62 * H);

    // Measure leg lateral center & slender radii from front silhouette below hem
    double legCenterX = 0.036 * H;
    double thighR = 0.034 * H, kneeR = 0.025 * H, calfR = 0.027 * H, ankleR = 0.017 * H;
    if (frontV) {
        const SilSpan spThigh = measureSpanAtY(*frontV, frontFig, 0.36 * H, 0.002 * H, 0.14 * H);
        const SilSpan spKnee  = measureSpanAtY(*frontV, frontFig, 0.27 * H, 0.002 * H, 0.12 * H);
        const SilSpan spCalf  = measureSpanAtY(*frontV, frontFig, 0.18 * H, 0.002 * H, 0.12 * H);
        const SilSpan spAnk   = measureSpanAtY(*frontV, frontFig, 0.075 * H, 0.002 * H, 0.10 * H);
        if (spThigh.valid) { legCenterX = 0.5 * (spThigh.lo + spThigh.hi); thighR = std::clamp(0.5 * (spThigh.hi - spThigh.lo), 0.026 * H, 0.048 * H); }
        if (spKnee.valid)  kneeR  = std::clamp(0.5 * (spKnee.hi - spKnee.lo), 0.020 * H, 0.036 * H);
        if (spCalf.valid)  calfR  = std::clamp(0.5 * (spCalf.hi - spCalf.lo), 0.021 * H, 0.038 * H);
        if (spAnk.valid)   ankleR = std::clamp(0.5 * (spAnk.hi - spAnk.lo), 0.014 * H, 0.026 * H);
    }

    std::vector<Manifold> parts;

    // ------------------------------------------------------------------
    // 2. Clean Sculpted Torso + Flared Garment Shell (36-station smooth organic loft, zero 45° corners!)
    // ------------------------------------------------------------------
    {
        constexpr int kRings = 34;
        constexpr int kSegs = 40;
        const double yBot = 0.425 * H;
        const double yTop = 0.800 * H;
        std::vector<double> rxProf(kRings, 0.095 * H);
        std::vector<double> zcProf(kRings, 0.0), rzProf(kRings, 0.060 * H);
        for (int r = 0; r < kRings; ++r) {
            const double t = double(r) / double(kRings - 1);
            const double y = yBot + t * (yTop - yBot);
            const double yf = y / H;
            // Enforce smooth anatomical minimum so bright white lace neckline never notches the chest!
            double rx = frontHalfW(yf, 0.095, (yf < 0.56 ? 0.165 : 0.118));
            if (yf < 0.755) rx = std::max(rx, 0.058 * H);
            if (yf > 0.755) {
                const double shT = smooth01((yf - 0.755) / 0.045);
                rx = rx * (1.0 - shT) + (neckW * 1.15) * shT;
            }
            auto [zLo, zHi] = profDepth(yf, -0.055, 0.065);
            rxProf[size_t(r)] = rx;
            zcProf[size_t(r)] = 0.5 * (zLo + zHi);
            rzProf[size_t(r)] = std::clamp(0.5 * (zHi - zLo), 0.040 * H, 0.098 * H);
        }
        // Smooth torso profile (4 passes) so bright neckline pixels or stray gaps never create horizontal creases!
        for (int pass = 0; pass < 4; ++pass) {
            auto rxO = rxProf, zcO = zcProf, rzO = rzProf;
            for (int r = 1; r + 1 < kRings; ++r) {
                rxProf[size_t(r)] = 0.25 * rxO[size_t(r - 1)] + 0.5 * rxO[size_t(r)] + 0.25 * rxO[size_t(r + 1)];
                zcProf[size_t(r)] = 0.25 * zcO[size_t(r - 1)] + 0.5 * zcO[size_t(r)] + 0.25 * zcO[size_t(r + 1)];
                rzProf[size_t(r)] = 0.25 * rzO[size_t(r - 1)] + 0.5 * rzO[size_t(r)] + 0.25 * rzO[size_t(r + 1)];
            }
        }
        std::vector<std::vector<V3>> rings;
        rings.reserve(kRings);
        for (int r = 0; r < kRings; ++r) {
            const double t = double(r) / double(kRings - 1);
            const double y = yBot + t * (yTop - yBot);
            const double yf = y / H;
            const double rx = rxProf[size_t(r)], zC = zcProf[size_t(r)], rz = rzProf[size_t(r)];
            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                const double ca = std::cos(ang), sa = std::sin(ang);
                double bustBoost = 0.0;
                if (yf >= 0.65 && yf <= 0.75 && sa > 0.0) {
                    const double by = std::sin(clamp01((yf - 0.65) / 0.10) * kPi);
                    const double twin = 0.82 + 0.18 * std::sin(std::abs(ca) * kPi);
                    bustBoost = 0.010 * H * by * sa * twin;
                }
                ring[size_t(j)] = {rx * ca, y, zC + rz * sa + bustBoost};
            }
            rings.push_back(std::move(ring));
        }
        Manifold torso = buildClosedLoft(rings);
        // Optional hollow underside recess under flared skirt/shorts hem so legs emerge cleanly from inside!
        if (options.hollowSkirt && hemW > hipW * 1.05) {
            Manifold recess = Manifold::Cylinder(0.055 * H, hemW * 0.76, hipW * 0.62, 32, false)
                                  .Rotate(-90.0, 0.0, 0.0)
                                  .Translate({0.0, yBot - 0.005 * H, 0.0});
            torso = torso - recess;
        }
        parts.push_back(std::move(torso));
    }

    // ------------------------------------------------------------------
    // 3. Clean Slender Neck + Smooth Oval Anime Head + Distinct Hair Crown Shell (ZERO chin-hair fusion!)
    // ------------------------------------------------------------------
    const auto [headZLo, headZHi] = profDepth(0.895, -0.068, 0.072);
    const double headZC = 0.5 * (headZLo + headZHi) + 0.006 * H;
    // Neck cylinder (0.785 -> 0.860 * H)
    {
        std::vector<V3> nPts = {{0, 0.785 * H, headZC - 0.004 * H}, {0, 0.818 * H, headZC - 0.003 * H}, {0, 0.862 * H, headZC}};
        std::vector<double> nr1 = {neckW * 1.18, neckW * 0.94, neckW * 1.02};
        std::vector<double> nr2 = {neckW * 1.15, neckW * 0.96, neckW * 1.04};
        parts.push_back(buildLimbLoft(nPts, nr1, nr2, {1, 0, 0}, 28));
    }
    // Smooth Anime Oval Head (y in [0.832, 0.962]*H): crisp delicate chin -> rounded cheeks -> smooth cranium!
    const double headRx = (isAnime ? 0.055 : 0.048) * H;
    const double headRz = (isAnime ? 0.060 : 0.056) * H;
    {
        constexpr int kRings = 22;
        constexpr int kSegs = 36;
        const double y0 = 0.832 * H, y1 = 0.962 * H;
        std::vector<std::vector<V3>> rings;
        rings.reserve(kRings);
        for (int r = 0; r < kRings; ++r) {
            const double t = double(r) / double(kRings - 1);
            const double y = y0 + t * (y1 - y0);
            const double u = 2.0 * t - 1.0; // -1 chin -> +1 crown
            const double baseProf = std::sqrt(std::max(0.03, 1.0 - u * u));
            // Anime tapered jawline below cheekbones (t < 0.42), fuller cranium above
            const double jawTaper = (t < 0.45) ? (0.58 + 0.42 * smooth01(t / 0.45)) : 1.0;
            const double rx = headRx * baseProf * jawTaper;
            const double rz = headRz * baseProf * (0.86 + 0.14 * smooth01(t / 0.5));
            // Subtle chin forward point & rounded forehead
            const double zOff = headZC + (t < 0.3 ? 0.006 * H * (1.0 - t / 0.3) : 0.0);
            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                ring[size_t(j)] = {rx * std::cos(ang), y, zOff + rz * std::sin(ang)};
            }
            rings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(rings));
    }
    // Optional Sculpted Hair Volume Shell fitted to turnaround silhouette strictly AROUND/ABOVE/BEHIND the face oval!
    if (options.includeHairShell) {
        constexpr int kRings = 20;
        constexpr int kSegs = 36;
        const double yHairBot = 0.822 * H, yHairTop = 0.992 * H;
        std::vector<std::vector<V3>> rings;
        rings.reserve(kRings);
        for (int r = 0; r < kRings; ++r) {
            const double t = double(r) / double(kRings - 1);
            const double y = yHairBot + t * (yHairTop - yHairBot);
            const double yf = y / H;
            const double wSil = frontHalfW(yf, 0.088, 0.135);
            auto [zLo, zHi] = profDepth(yf, -0.082, 0.068);
            const double cap = (t < 0.12) ? std::sqrt(std::max(0.08, t / 0.12))
                             : (t > 0.82 ? std::sqrt(std::max(0.04, (1.0 - t) / 0.18)) : 1.0);
            const double rx = std::max(headRx * 1.04, wSil * 0.98) * cap;
            // Keep hair shell strictly BEHIND the anterior face plane so the smooth anime face stays 100% uncovered!
            const double zBack = std::min(zLo, headZC - headRz * 1.08);
            const double zFront = (t > 0.72) ? (headZC + headRz * 0.96) : (headZC + headRz * 0.20);
            const double zC = 0.5 * (zBack + zFront);
            const double rz = std::max(0.025 * H, 0.5 * (zFront - zBack)) * cap;
            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                ring[size_t(j)] = {rx * std::cos(ang), y, zC + rz * std::sin(ang)};
            }
            rings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(rings));
    }

    // ------------------------------------------------------------------
    // 4. Slender Cylindrical A-Pose Arms (ZERO Popeye torso-overlap slabbing!)
    // ------------------------------------------------------------------
    const double armUpperR = (isAnime ? 0.0245 : 0.029) * H;
    const double armElbowR = (isAnime ? 0.0205 : 0.024) * H;
    const double armWristR = (isAnime ? 0.0150 : 0.018) * H;
    const double shY = 0.750 * H;
    const double shZ = headZC - 0.008 * H;
    for (int sgn : {-1, +1}) {
        const V3 pRoot{double(sgn) * (shSpanX * 0.56), shY + 0.005 * H, shZ};
        const V3 pDel {double(sgn) * (shSpanX * 0.96), shY - 0.016 * H, shZ};
        const V3 pElb {double(sgn) * (0.48 * shSpanX + 0.52 * wristX), 0.48 * shY + 0.52 * wristY, shZ - 0.008 * H};
        const V3 pWr  {double(sgn) * wristX, wristY, shZ + 0.010 * H};
        const V3 dir = unit3(pWr - pElb);
        const V3 pTip = pWr + dir * (0.095 * H);
        // Smooth spherical deltoid cap + continuous slender arm loft (zero shoulder seam!)
        parts.push_back(Manifold::Sphere(armUpperR * 1.18, 22).Translate({pDel.x, pDel.y, pDel.z}));
        std::vector<V3> aPts = {pRoot, pDel, (pDel + pElb) * 0.5, pElb, (pElb + pWr) * 0.5, pWr, pTip};
        std::vector<double> r1 = {armUpperR * 1.16, armUpperR * 1.08, armUpperR * 0.96, armElbowR, armElbowR * 0.92, armWristR, armWristR * 0.85};
        std::vector<double> r2 = {armUpperR * 1.14, armUpperR * 1.04, armUpperR * 0.94, armElbowR * 0.96, armElbowR * 0.90, armWristR * 0.94, armWristR * 0.82};
        parts.push_back(buildLimbLoft(aPts, r1, r2, {0, 0, 1}, 28));
    }

    // ------------------------------------------------------------------
    // 5. Separated Slender Legs (thigh -> knee -> calf -> ankle + multi-ring foot stub for anatomy-graft!)
    // ------------------------------------------------------------------
    const double legZ = headZC - 0.006 * H;
    for (int sgn : {-1, +1}) {
        const double lx = double(sgn) * legCenterX;
        std::vector<V3> lPts = {
            {lx * 0.95, 0.485 * H, legZ},
            {lx * 1.04, 0.410 * H, legZ + 0.004 * H},
            {lx * 1.00, 0.340 * H, legZ + 0.006 * H},
            {lx * 0.96, 0.270 * H, legZ + 0.004 * H},
            {lx * 0.94, 0.185 * H, legZ - 0.006 * H},
            {lx * 0.90, 0.075 * H, legZ - 0.008 * H},
            {lx * 0.90, 0.056 * H, legZ - 0.008 * H},
            {lx * 0.90, 0.036 * H, legZ + 0.004 * H},
            {lx * 0.90, 0.018 * H, legZ + 0.022 * H},
            {lx * 0.90, 0.002 * H, legZ + 0.036 * H},
        };
        std::vector<double> rX = {thighR * 1.12, thighR * 1.04, thighR * 0.92, kneeR, calfR, ankleR, ankleR * 0.98, ankleR * 1.05, ankleR * 1.12, ankleR * 1.15};
        std::vector<double> rZ = {thighR * 1.16, thighR * 1.08, thighR * 0.96, kneeR * 1.02, calfR * 1.06, ankleR * 1.08, ankleR * 1.05, 0.032 * H, 0.048 * H, 0.055 * H};
        parts.push_back(buildLimbLoft(lPts, rX, rZ, {1, 0, 0}, 28));
    }

    Manifold body = Manifold::BatchBoolean(parts, manifold::OpType::Add);
    // Clip cleanly flat at y = 0.0
    body = body - Manifold::Cube({2.0, 1.0, 2.0}, true).Translate({0.0, -0.5, 0.0});
    if (body.Status() != Manifold::Error::NoError)
        throw std::runtime_error("anatomy-base: manifold boolean union failed");

    ForgeScene sc;
    ForgeSceneLayer layer;
    layer.name = options.meshLayer;
    layer.mesh = manifoldToForgeMesh(body);
    layer.mesh.name = options.meshLayer;
    sc.layers.push_back(std::move(layer));

    if (const auto parent = fs::path(outputGLB).parent_path(); !parent.empty())
        fs::create_directories(parent);
    const std::string preGraft = outputGLB + ".pregraft.glb";
    sc.saveGLB(preGraft);

    // Graft our silky-smooth 5-fingered hands & flat-grounded ballet slippers/feet directly onto the base!
    AnatomyGraftOptions go;
    go.meshLayer = options.meshLayer;
    go.digits = options.digits;
    go.footStyle = options.footStyle;
    J graftRep = anatomyGraftGLB(preGraft, outputGLB, go);
    std::error_code ec;
    fs::remove(preGraft, ec);

    return {
        {"schema", "forge.anatomy-base/1"},
        {"ok", true},
        {"views", viewsJsonPath},
        {"out", outputGLB},
        {"height_m", H},
        {"style", options.style},
        {"measured", {
            {"chest_half_w_mm", std::round(chestW * 1e4) / 10.0},
            {"waist_half_w_mm", std::round(waistW * 1e4) / 10.0},
            {"hip_half_w_mm", std::round(hipW * 1e4) / 10.0},
            {"hem_half_w_mm", std::round(hemW * 1e4) / 10.0},
            {"arm_upper_r_mm", std::round(armUpperR * 1e4) / 10.0},
            {"leg_center_x_mm", std::round(legCenterX * 1e4) / 10.0},
        }},
        {"graft", graftRep},
    };
}

} // namespace forge
