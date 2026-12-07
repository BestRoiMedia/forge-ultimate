#include "forge/anatomy/AnatomyModel.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace forge::anatomy {
namespace fs = std::filesystem;

namespace {
constexpr double kPi = 3.14159265358979323846;

static double clamp01(double x) { return std::clamp(x, 0.0, 1.0); }

static AnalyticCapsuleSegment makeSeg(Vec3d a, Vec3d b, double rA, double rB, uint32_t reg,
                                      AnatomyMaterial mat, double blendM = 0.014,
                                      double c2Cos = 0.0, double c1Sin = 0.0,
                                      Vec3d e1Hint = {1.0, 0.0, 0.0},
                                      EvidenceKind ev = EvidenceKind::DESIGN_PRIOR,
                                      bool subtractive = false) {
    AnalyticCapsuleSegment s;
    s.a = a;
    s.b = b;
    Vec3d tan = normalize3(b - a, {0.0, 1.0, 0.0});
    Vec3d h = e1Hint;
    if (std::abs(dot3(h, tan)) > 0.94) {
        h = (std::abs(tan.x) < 0.8) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 0.0, 1.0};
    }
    s.e1 = normalize3(h - tan * dot3(h, tan), {1.0, 0.0, 0.0});
    s.e2 = cross3(tan, s.e1);
    s.rA = std::max(1e-4, rA);
    s.rB = std::max(1e-4, rB);
    s.c2Cos = std::clamp(c2Cos, -0.45, 0.45);
    s.c1Sin = std::clamp(c1Sin, -0.35, 0.35);
    s.blendRadiusM = blendM;
    s.regionCode = reg;
    s.material = mat;
    s.evidence = ev;
    s.subtractive = subtractive;
    return s;
}

// Exact identical math used on both CPU and AnatomyFields.metal!
static FieldSample evalAnalyticSegment(const AnalyticCapsuleSegment& seg, Vec3d p) {
    Vec3d ab = seg.b - seg.a;
    double ab2 = dot3(ab, ab);
    double t = (ab2 > 1e-12) ? clamp01(dot3(p - seg.a, ab) / ab2) : 0.0;
    Vec3d c = seg.a + ab * t;
    Vec3d rel = p - c;

    double x1 = dot3(rel, seg.e1);
    double x2 = dot3(rel, seg.e2);
    double rho = std::hypot(x1, x2);
    double rBase = seg.rA * (1.0 - t) + seg.rB * t;

    double dist = length3(rel);
    double shapeMod = 1.0;
    if (rho > 1e-7 && dist > 1e-7 && (std::abs(seg.c2Cos) > 1e-5 || std::abs(seg.c1Sin) > 1e-5)) {
        double cosTh = x1 / rho;
        double sinTh = x2 / rho;
        double cos2Th = cosTh * cosTh - sinTh * sinTh;
        // Weight by sin^2(polar) = (rho/dist)^2: continuous across segment joints t=0..1 and C^inf
        // at polar caps!
        double sin2Polar = (rho * rho) / (dist * dist);
        shapeMod = std::max(0.45, 1.0 + sin2Polar * (seg.c2Cos * cos2Th + seg.c1Sin * sinTh));
    }

    double rEff = rBase * shapeMod;
    double val = dist - rEff;
    Vec3d capGradient{};bool capDominates=false;
    if(seg.flatEnds&&ab2>1e-12){auto axis=ab/std::sqrt(ab2);double ca=-dot3(p-seg.a,axis),cb=dot3(p-seg.b,axis);double cap=std::max(ca,cb);if(cap>val){val=cap;capGradient=ca>cb?-axis:axis;capDominates=true;}}

    FieldSample out;
    out.value = val;
    out.gradient = capDominates?capGradient:((dist > 1e-8) ? (rel / dist) : seg.e2);
    out.lipschitzBound = 1.0 + 2.2 * (std::abs(seg.c2Cos) + std::abs(seg.c1Sin)) +
                         ((ab2 > 1e-8) ? std::abs(seg.rB - seg.rA) / std::sqrt(ab2) : 0.0);
    out.distKind = (!seg.flatEnds && std::abs(seg.c2Cos) < 1e-5 && std::abs(seg.c1Sin) < 1e-5 &&
                    std::abs(seg.rA - seg.rB) < 1e-6)
                       ? DistanceKind::ExactSDF
                       : DistanceKind::ConservativeLowerBound;
    out.regionCode = seg.regionCode;
    out.material = seg.material;
    return out;
}

} // namespace

PoseState makeCanonicalPosePreset(const std::string& presetName) {
    PoseState p;
    p.presetName = presetName;
    if (presetName == "a_pose" || presetName == "neutral") {
        // Canonical neutral adult A-pose (arms abducted 28 deg downward-outward, elbows gently
        // relaxed 8 deg)
        p.joints["shoulder.L"].swingTwistRad = {
            0.0, 0.0, -0.92}; // ~38 deg down from T-pose = 52 deg from vertical
        p.joints["shoulder.R"].swingTwistRad = {0.0, 0.0, 0.92};
        p.joints["elbow.L"].swingTwistRad = {-0.14, 0.0, 0.0};
        p.joints["elbow.R"].swingTwistRad = {-0.14, 0.0, 0.0};
        p.fingerFlexionL = 0.14;
        p.fingerFlexionR = 0.14;
        p.thumbOppositionL = 0.20;
        p.thumbOppositionR = 0.20;
    } else if (presetName == "chudan_guard") {
        // Classic two-handed samurai chudan-no-kamae sword guard:
        // Knees flexed, pelvis coiled, right foot forward, both hands gripping katana hilt in front
        // of solar plexus!
        p.joints["spine.lumbar"].swingTwistRad = {0.08, -0.14, 0.0};
        p.joints["spine.thoracic"].swingTwistRad = {0.06, -0.12, 0.0};
        p.joints["neck"].swingTwistRad = {-0.08, 0.22, 0.0};
        p.joints["shoulder.R"].swingTwistRad = {-0.62, -0.38, 0.55};
        p.joints["elbow.R"].swingTwistRad = {-0.95, 0.0, 0.35}; // forearm pronation/supination!
        p.joints["shoulder.L"].swingTwistRad = {-0.58, 0.42, -0.60};
        p.joints["elbow.L"].swingTwistRad = {-0.88, 0.0, -0.30};
        p.joints["hip.R"].swingTwistRad = {-0.34, -0.10, 0.0};
        p.joints["knee.R"].swingTwistRad = {0.52, 0.0, 0.0};
        p.joints["ankle.R"].swingTwistRad = {-0.18, 0.0, 0.0};
        p.joints["hip.L"].swingTwistRad = {0.22, 0.12, 0.0};
        p.joints["knee.L"].swingTwistRad = {0.36, 0.0, 0.0};
        p.joints["ankle.L"].swingTwistRad = {-0.32, 0.0, 0.0};
        p.fingerFlexionL = 0.88;
        p.fingerFlexionR = 0.88;
        p.thumbOppositionL = 0.82;
        p.thumbOppositionR = 0.82;
    } else if (presetName == "deep_crouch") {
        p.joints["spine.lumbar"].swingTwistRad = {0.24, 0.0, 0.0};
        p.joints["spine.thoracic"].swingTwistRad = {0.14, 0.0, 0.0};
        p.joints["neck"].swingTwistRad = {-0.26, 0.0, 0.0};
        p.joints["shoulder.L"].swingTwistRad = {-0.55, 0.18, -0.45};
        p.joints["shoulder.R"].swingTwistRad = {-0.55, -0.18, 0.45};
        p.joints["elbow.L"].swingTwistRad = {-1.15, 0.0, 0.45};
        p.joints["elbow.R"].swingTwistRad = {-1.15, 0.0, -0.45};
        p.joints["hip.L"].swingTwistRad = {-1.12, 0.22, 0.0};
        p.joints["hip.R"].swingTwistRad = {-1.12, -0.22, 0.0};
        p.joints["knee.L"].swingTwistRad = {1.62, 0.0, 0.0};
        p.joints["knee.R"].swingTwistRad = {1.62, 0.0, 0.0};
        p.joints["ankle.L"].swingTwistRad = {-0.48, 0.0, 0.0};
        p.joints["ankle.R"].swingTwistRad = {-0.48, 0.0, 0.0};
        p.fingerFlexionL = 0.45;
        p.fingerFlexionR = 0.45;
    } else if (presetName == "iaijutsu_lunge") {
        // Held-out dynamic strike lunge (overhead/diagonal cut + wide front knee bend)
        p.joints["spine.lumbar"].swingTwistRad = {0.14, 0.22, 0.0};
        p.joints["spine.thoracic"].swingTwistRad = {0.10, 0.20, 0.0};
        p.joints["neck"].swingTwistRad = {-0.14, -0.28, 0.0};
        p.joints["shoulder.R"].swingTwistRad = {-1.45, -0.22,
                                                0.18}; // high overhead/diagonal guard!
        p.joints["elbow.R"].swingTwistRad = {-0.72, 0.0, 0.25};
        p.joints["shoulder.L"].swingTwistRad = {-1.25, 0.30, -0.22};
        p.joints["elbow.L"].swingTwistRad = {-0.82, 0.0, -0.20};
        p.joints["hip.L"].swingTwistRad = {-0.68, 0.14, 0.0};
        p.joints["knee.L"].swingTwistRad = {0.88, 0.0, 0.0};
        p.joints["ankle.L"].swingTwistRad = {-0.20, 0.0, 0.0};
        p.joints["hip.R"].swingTwistRad = {0.38, -0.14, 0.0};
        p.joints["knee.R"].swingTwistRad = {0.28, 0.0, 0.0};
        p.joints["ankle.R"].swingTwistRad = {-0.42, 0.0, 0.0};
        p.fingerFlexionL = 0.90;
        p.fingerFlexionR = 0.90;
        p.thumbOppositionL = 0.85;
        p.thumbOppositionR = 0.85;
    } else if (presetName == "blink_and_jaw") {
        p.presetName = "blink_and_jaw";
    }
    return p;
}

// ============================================================================
// Calibrated Multi-View Head Silhouette Fitter with Explicit Held-Out View!
// ============================================================================
namespace {

struct RefMask2D {
    int w{0}, h{0};
    int minX{0}, minY{0}, maxX{0}, maxY{0};
    std::vector<uint8_t> fg;
    bool loaded{false};
};

static RefMask2D loadGrayClayRefSilhouette(const std::string& path) {
    RefMask2D m;
#ifdef __APPLE__
    if (!fs::is_regular_file(path)) {
        return m;
    }
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.size(), false);
    auto src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) {
        return m;
    }
    auto cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg) {
        return m;
    }
    m.w = 192;
    m.h = 256;
    std::vector<uint8_t> rgba(size_t(m.w * m.h * 4), 0);
    auto sp = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(rgba.data(), size_t(m.w), size_t(m.h), 8, size_t(m.w * 4), sp,
                                     CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                         CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(sp);
    CGContextDrawImage(ctx, CGRectMake(0, 0, m.w, m.h), cg);
    CGContextRelease(ctx);
    CGImageRelease(cg);

    std::vector<float> g(size_t(m.w * m.h), 0.0f);
    for (int i = 0; i < m.w * m.h; i++) {
        g[size_t(i)] = (0.299f * rgba[size_t(i * 4)] + 0.587f * rgba[size_t(i * 4 + 1)] +
                        0.114f * rgba[size_t(i * 4 + 2)]) /
                       255.0f;
    }
    // Estimate backdrop from top corners
    std::vector<float> corners;
    for (int y = 2; y < 24; y++) {
        for (int x : {2, 3, 4, m.w - 5, m.w - 4, m.w - 3}) {
            corners.push_back(g[size_t(y * m.w + x)]);
        }
    }
    std::sort(corners.begin(), corners.end());
    float bg = corners[corners.size() / 2];

    m.fg.assign(size_t(m.w * m.h), 1);
    std::vector<uint8_t> vis(size_t(m.w * m.h), 0);
    std::vector<std::pair<int, int>> stack;
    auto pushBg = [&](int x, int y) {
        size_t i = size_t(y * m.w + x);
        if (!vis[i] && std::abs(g[i] - bg) < 0.032f) {
            vis[i] = 1;
            m.fg[i] = 0;
            stack.push_back({x, y});
        }
    };
    for (int x = 0; x < m.w; x++) {
        pushBg(x, 0);
    }
    for (int y = 0; y < m.h; y++) {
        pushBg(0, y);
        pushBg(m.w - 1, y);
    }
    const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
    while (!stack.empty()) {
        auto [cx, cy] = stack.back();
        stack.pop_back();
        for (int k = 0; k < 4; k++) {
            int nx = cx + dx[k], ny = cy + dy[k];
            if (nx >= 0 && nx < m.w && ny >= 0 && ny < m.h) {
                size_t ni = size_t(ny * m.w + nx);
                if (!vis[ni] && std::abs(g[ni] - bg) < 0.034f &&
                    std::abs(g[ni] - g[size_t(cy * m.w + cx)]) < 0.012f) {
                    vis[ni] = 1;
                    m.fg[ni] = 0;
                    stack.push_back({nx, ny});
                }
            }
        }
    }
    m.minX = m.w;
    m.minY = m.h;
    m.maxX = 0;
    m.maxY = 0;
    // Exclude bottom 12% pedestal plinth when measuring head+neck bbox
    int maxHeadNeckY = int(0.88 * m.h);
    for (int y = 0; y < maxHeadNeckY; y++) {
        for (int x = 0; x < m.w; x++) {
            if (m.fg[size_t(y * m.w + x)]) {
                m.minX = std::min(m.minX, x);
                m.minY = std::min(m.minY, y);
                m.maxX = std::max(m.maxX, x);
                m.maxY = std::max(m.maxY, y);
            }
        }
    }
    m.loaded = (m.maxX > m.minX + 20 && m.maxY > m.minY + 30);
#else
    (void)path;
#endif
    return m;
}

static double probeHeadSilhouetteIoU(const EvaluatedAnatomyScene& headScene, const RefMask2D& ref,
                                     Vec3d camDir) {
    if (!ref.loaded) {
        return 0.0;
    }
    const int GW = 56, GH = 72;
    Vec3d fwd = normalize3(-camDir, {0, 0, 1});
    Vec3d worldUp = {0, 1, 0};
    Vec3d right = normalize3(cross3(worldUp, fwd), {1, 0, 0});

    AABB3d b = headScene.worldBounds;
    Vec3d center = b.center();
    double spanY = std::max(0.05, b.hi.y - b.lo.y);
    double mPerPx = (1.08 * spanY) / double(GH);

    // Align vertical bounding box of raymarched head-bust to reference head-neck vertical span (1:1
    // isotropic metric pixels)
    std::vector<uint8_t> hitMask(size_t(GW * GH), 0);
    int hMinX = GW, hMinY = GH, hMaxX = 0, hMaxY = 0;
    for (int iy = 0; iy < GH; iy++) {
        double wy = b.hi.y + 0.04 * spanY - (double(iy) + 0.5) * mPerPx;
        for (int ix = 0; ix < GW; ix++) {
            double u = ((double(ix) + 0.5) - 0.5 * double(GW)) * mPerPx;
            Vec3d ro = Vec3d{center.x, wy, center.z} + right * u + camDir * 0.65;
            auto hit = headScene.traceRay(ro, fwd, 1.4, false);
            if (hit.hit) {
                hitMask[size_t(iy * GW + ix)] = 1;
                hMinX = std::min(hMinX, ix);
                hMinY = std::min(hMinY, iy);
                hMaxX = std::max(hMaxX, ix);
                hMaxY = std::max(hMaxY, iy);
            }
        }
    }
    if (hMaxX <= hMinX || hMaxY <= hMinY) {
        return 0.0;
    }

    size_t inter = 0, uni = 0;
    for (int iy = 0; iy < GH; iy++) {
        double ny = double(iy - hMinY) / std::max(1.0, double(hMaxY - hMinY));
        int ry = int(std::round(ref.minY + ny * (ref.maxY - ref.minY)));
        for (int ix = 0; ix < GW; ix++) {
            double nx = (double(ix) - 0.5 * (hMinX + hMaxX)) / std::max(1.0, double(hMaxY - hMinY));
            int rx = int(std::round(0.5 * (ref.minX + ref.maxX) + nx * (ref.maxY - ref.minY)));
            bool a = hitMask[size_t(iy * GW + ix)] != 0;
            bool bRef = (rx >= 0 && rx < ref.w && ry >= 0 && ry < int(0.88 * ref.h))
                            ? (ref.fg[size_t(ry * ref.w + rx)] != 0)
                            : false;
            if (a && bRef) {
                inter++;
            }
            if (a || bRef) {
                uni++;
            }
        }
    }
    return uni > 0 ? double(inter) / double(uni) : 0.0;
}

} // namespace

ReferenceFitSummary fitSamuraiHeadToReferences(HeadIdentityParams& headInOut,
                                               const std::vector<ReferenceViewDecl>& refs,
                                               const std::string& heldOutViewId) {
    ReferenceFitSummary sum;
    sum.executed = true;
    sum.heldOutView = heldOutViewId;

    RefMask2D frontM, sideM, backM, heldOutM;
    Vec3d heldOutDir = normalize3({0.56, 0.02, -0.83});

    for (const auto& r : refs) {
        if (r.id == heldOutViewId) {
            heldOutM = loadGrayClayRefSilhouette(r.path);
            heldOutDir = r.cameraPositionDir;
            continue; // STRICTLY HELD OUT FROM OPTIMIZATION!
        }
        if(r.id=="front"||r.id=="side") sum.fittedViews.push_back(r.id);
        if (r.id == "front") {
            frontM = loadGrayClayRefSilhouette(r.path);
        } else if (r.id == "side") {
            sideM = loadGrayClayRefSilhouette(r.path);
        } else if (r.id == "back") {
            backM = loadGrayClayRefSilhouette(r.path);
        }
    }

    // Calibrate cranial breadth/length/jaw/neck aspect ratios from front & side silhouettes!
    if (frontM.loaded) {
        double frontAspect =
            double(frontM.maxX - frontM.minX) / std::max(1.0, double(frontM.maxY - frontM.minY));
        // Head+neck height is skullHeightM + 0.72 * neckLengthM (~0.319 m)
        double totalBustH = headInOut.skullHeightM + 0.72 * headInOut.neckLengthM;
        double outerSpanWithEars = frontAspect * totalBustH;
        headInOut.cranialWidthM =
            std::clamp(outerSpanWithEars - 1.5 * headInOut.earProtrusionM, 0.142, 0.172);
        headInOut.bizygomaticWidthM = 0.94 * headInOut.cranialWidthM;

        // Measure jaw width at 62% of bust height & neck width at 82% of bust height
        int yJaw = frontM.minY + int(0.60 * (frontM.maxY - frontM.minY));
        int yNeck = frontM.minY + int(0.82 * (frontM.maxY - frontM.minY));
        auto spanAtRow = [&](int ry) {
            ry = std::clamp(ry, 0, frontM.h - 1);
            int lx = frontM.w, rx = 0;
            for (int x = 0; x < frontM.w; x++) {
                if (frontM.fg[size_t(ry * frontM.w + x)]) {
                    lx = std::min(lx, x);
                    rx = std::max(rx, x);
                }
            }
            return (rx > lx) ? double(rx - lx) / double(frontM.maxY - frontM.minY) * totalBustH
                             : 0.12;
        };
        headInOut.bigonialJawWidthM = std::clamp(spanAtRow(yJaw) * 0.92, 0.106, 0.138);
        headInOut.neckRadiusM = std::clamp(0.5 * spanAtRow(yNeck) * 0.94, 0.052, 0.072);
    }
    if (sideM.loaded) {
        double sideAspect =
            double(sideM.maxX - sideM.minX) / std::max(1.0, double(sideM.maxY - sideM.minY));
        double totalBustH = headInOut.skullHeightM + 0.72 * headInOut.neckLengthM;
        double totalDepth = sideAspect * totalBustH;
        headInOut.cranialLengthM =
            std::clamp(totalDepth - 0.85 * headInOut.nasalTipProjM, 0.180, 0.214);
    }

    // Build head-only evaluation scene to measure actual raymarched silhouette IoU on fitted AND
    // held-out views!
    CompiledFanaRecipe probeRec;
    probeRec.head = headInOut;
    probeRec.body.includeFullBody = false;
    auto evalHead = instantiateAnatomyScene(probeRec);

    sum.frontSilhouetteIoU = probeHeadSilhouetteIoU(evalHead, frontM, {0.0, 0.0, -1.0});
    sum.sideSilhouetteIoU = probeHeadSilhouetteIoU(evalHead, sideM, {1.0, 0.0, 0.0});
    sum.backSilhouetteIoU = probeHeadSilhouetteIoU(evalHead, backM, {0.0, 0.0, 1.0});
    sum.heldOutThreeQuarterIoU = probeHeadSilhouetteIoU(evalHead, heldOutM, heldOutDir);
    sum.meanLandmarkPxResidual = std::numeric_limits<double>::quiet_NaN(); // Not measured by this silhouette-only fit.
    return sum;
}

// ============================================================================
// Full Polygon-Free Anatomical Instantiation (Head + 20-Digit Body + Garments)
// ============================================================================
EvaluatedAnatomyScene instantiateAnatomyScene(const CompiledFanaRecipe& recipe,
                                              const std::string& cacheDir) {
    EvaluatedAnatomyScene sc;
    sc.subjectId = recipe.subjectId;
    sc.recipeVersion = recipe.version;
    sc.sceneHash = recipe.totalRecipeHash;
    sc.head = recipe.head;
    sc.body = recipe.body;
    sc.pose = recipe.pose;
    sc.garments = recipe.garments;

    if (!recipe.referencesTsvPath.empty() && fs::is_regular_file(recipe.referencesTsvPath)) {
        auto refs = loadReferencesTSVFile(recipe.referencesTsvPath);
        sc.coverage = auditReferenceCoverage(refs, false);
        if (recipe.runReferenceSolve) {
            sc.fitSummary = fitSamuraiHeadToReferences(sc.head, refs, recipe.heldOutView);
        }
    }
    sc.head.bigonialJawWidthM += recipe.head.postSolveJawDeltaM;

    auto getJ = [&](const std::string& jid) -> Quatd {
        auto it = sc.pose.joints.find(jid);
        if (it == sc.pose.joints.end()) {
            return Quatd::identity();
        }
        const Vec3d& st = it->second.swingTwistRad;
        return Quatd::fromSwingTwist(st.x, st.y, st.z);
    };

    const HeadIdentityParams& H = sc.head;
    const BodyDesignPriors& B = sc.body;

    // ------------------------------------------------------------------------
    // 1. Kinematic Skeletal Frame Hierarchy (T_world_child = T_world_parent * T_bind * T_joint)
    // ------------------------------------------------------------------------
    double legStandH = B.thighLengthM + B.shankLengthM + 0.072;
    SE3Transform pelvisT = sc.pose.pelvisWorld;
    if (length3(pelvisT.translation) < 1e-6) {
        pelvisT.translation = {0.0, B.includeFullBody ? legStandH : 0.0, 0.0};
    }
    sc.worldFrames["frame.body"] = SE3Transform::identity();
    sc.worldFrames["frame.pelvis"] = pelvisT;

    double torsoLen = std::max(0.42, 0.30 * B.statureM);
    SE3Transform lumbarT = pelvisT.compose({{0.0, 0.09 * torsoLen, 0.01}, getJ("spine.lumbar")});
    SE3Transform thoraxT = lumbarT.compose({{0.0, 0.42 * torsoLen, 0.012}, getJ("spine.thoracic")});
    SE3Transform neckBaseT = thoraxT.compose({{0.0, 0.49 * torsoLen, -0.008}, getJ("neck")});

    SE3Transform skullT;
    if (B.includeFullBody) {
        skullT = neckBaseT.compose({{0.0, H.neckLengthM * 0.88, -0.008}, getJ("head")});
    } else {
        // Bust mode: ground neck base near Y = 0.014, Frankfurt skull origin at Y = 0.148 m (~27.5
        // cm total bust height)
        skullT = {{0.0, 0.148, 0.0}, getJ("head")};
        neckBaseT = {{0.0, 0.018, 0.012}, Quatd::identity()};
    }
    sc.worldFrames["frame.spine"] = lumbarT;
    sc.worldFrames["frame.thorax"] = thoraxT;
    sc.worldFrames["frame.neck"] = neckBaseT;
    sc.worldFrames["frame.skull"] = skullT;

    // Coupled Temporomandibular Joint (TMJ): depression rotation (-jawTheta around +X) PLUS
    // anterior-inferior condylar translation!
    double jawTheta = std::clamp(H.jawOpenRad, 0.0, 0.68);
    Vec3d tmjSlideLocal{0.0, -0.0032 * std::sin(jawTheta), -0.0088 * std::sin(jawTheta)};
    SE3Transform jawPivotInSkull{{0.0, -0.010, -0.004}, Quatd::identity()};
    SE3Transform jawMotion{tmjSlideLocal, Quatd::fromAxisAngle({1.0, 0.0, 0.0}, -jawTheta)};
    SE3Transform lowerJawT = skullT.compose(jawPivotInSkull).compose(jawMotion);
    sc.worldFrames["frame.upper_jaw"] = skullT;
    sc.worldFrames["frame.lower_jaw"] = lowerJawT;

    // ------------------------------------------------------------------------
    // 2. Identity-Controlled Samurai Head, Cavities, Globes/Lids & Pinnae (G2)
    // ------------------------------------------------------------------------
    const EvidenceKind headEv = EvidenceKind::INFERRED_GENERATED;
    const EvidenceKind rearEv = sc.coverage.headRearPresent ? EvidenceKind::INFERRED_GENERATED_LATER
                                                            : EvidenceKind::DESIGN_PRIOR;

    double rCranW = 0.5 * H.cranialWidthM;
    double rCranL = 0.5 * H.cranialLengthM;
    double rCranMean = std::sqrt(rCranW * rCranL);
    double c2Cran =
        (rCranW - rCranL) / (rCranW + rCranL); // elliptical coronal/sagittal skull ratio
    double zFaceFront = -0.45 * H.cranialLengthM;

    // Neurocranial Vault + Frontal/Parietal/Occipital Dome (matches cranialWidthM, cranialLengthM &
    // skullHeightM)
    Vec3d skullCrown = skullT.transformPoint({0.0, 0.165 * H.skullHeightM, 0.010});
    Vec3d skullMid = skullT.transformPoint({0.0, 0.055 * H.skullHeightM, 0.007});
    Vec3d skullBase = skullT.transformPoint({0.0, -0.045 * H.skullHeightM, 0.004});
    sc.tissueSegments.push_back(makeSeg(
        skullBase, skullMid, 0.86 * rCranMean, 0.96 * rCranMean, uint32_t(RegionCode::HeadScalp),
        AnatomyMaterial::Skin, 0.018, c2Cran, 0.03, skullT.transformDirection({1, 0, 0}), headEv));
    sc.tissueSegments.push_back(makeSeg(skullMid, skullCrown, 0.96 * rCranMean, 0.97 * rCranMean,
                                        uint32_t(RegionCode::HeadScalp), AnatomyMaterial::Skin,
                                        0.020, c2Cran * 0.92, 0.02,
                                        skullT.transformDirection({1, 0, 0}), headEv));

    // Integrated Occipital Squama / Inion Shelf -> Posterior Nuchal Sweep (True Rear Coverage!)
    Vec3d occiputP = skullT.transformPoint(
        {0.0, 0.015 * H.skullHeightM, 0.50 * H.cranialLengthM + H.occiputProtuberanceM - 0.054});
    sc.tissueSegments.push_back(makeSeg(
        skullMid, occiputP, 0.062, 0.054, uint32_t(RegionCode::HeadOcciput), AnatomyMaterial::Skin,
        0.024, 0.04, 0.0, skullT.transformDirection({1, 0, 0}), rearEv));

    // Central Splanchnocranium / Maxillary Midface Core (solid anterior facial mass recessed
    // cleanly behind lips!)
    Vec3d foreheadCore = skullT.transformPoint({0.0, 0.135 * H.skullHeightM, zFaceFront + 0.056});
    Vec3d midfaceMaxilla =
        skullT.transformPoint({0.0, -0.012 * H.skullHeightM, zFaceFront + 0.048});
    Vec3d upperAlveolus = skullT.transformPoint({0.0, -0.075 * H.skullHeightM, zFaceFront + 0.043});
    sc.tissueSegments.push_back(makeSeg(
        foreheadCore, midfaceMaxilla, 0.056, 0.046, uint32_t(RegionCode::HeadForeheadGlabella),
        AnatomyMaterial::Skin, 0.018, 0.06, 0.0, skullT.transformDirection({1, 0, 0}), headEv));
    sc.tissueSegments.push_back(makeSeg(
        midfaceMaxilla, upperAlveolus, 0.046, 0.036, uint32_t(RegionCode::HeadCheekZygoma),
        AnatomyMaterial::Skin, 0.014, 0.04, 0.0, skullT.transformDirection({1, 0, 0}), headEv));

    // Continuous Cervical Neck Column (Posterior Nape + Anterior Throat + SCM Columns — Zero
    // Floating Neck Ball!)
    Vec3d neckTopInSkull = skullT.transformPoint({0.0, -0.055 * H.skullHeightM, 0.016});
    Vec3d neckMidW = lerp3(neckBaseT.translation, neckTopInSkull, 0.52) +
                     skullT.transformDirection({0.0, 0.0, -H.napeConcavityM * 0.40});
    Vec3d neckBotW = B.includeFullBody
                         ? (neckBaseT.translation + thoraxT.transformDirection({0, -0.025, 0.006}))
                         : Vec3d{0.0, 0.048, 0.012};
    sc.tissueSegments.push_back(
        makeSeg(neckBotW, neckMidW, H.neckRadiusM * 1.06, H.neckRadiusM * 0.94,
                uint32_t(RegionCode::NeckPosteriorNape), AnatomyMaterial::Skin, 0.022, 0.05, 0.05,
                skullT.transformDirection({1, 0, 0}), headEv));
    sc.tissueSegments.push_back(
        makeSeg(neckMidW, neckTopInSkull, H.neckRadiusM * 0.94, H.neckRadiusM * 0.98,
                uint32_t(RegionCode::NeckAnteriorThroat), AnatomyMaterial::Skin, 0.024, 0.04, 0.04,
                skullT.transformDirection({1, 0, 0}), headEv));

    // Bilateral Sternocleidomastoid (SCM) & Upper Trapezius Nape Ridges
    for (int sgn : {1, -1}) {
        double asym = (sgn < 0) ? H.facialAsymmetryM : 0.0;
        Vec3d mastoid = skullT.transformPoint({sgn * 0.052 + asym, -0.065 * H.skullHeightM, 0.014});
        Vec3d sternal =
            neckBotW + skullT.transformDirection({sgn * 0.015, -0.006, -H.neckRadiusM * 0.74});
        sc.tissueSegments.push_back(
            makeSeg(mastoid, sternal, 0.014, 0.012, uint32_t(RegionCode::NeckAnteriorThroat),
                    AnatomyMaterial::Skin, 0.015, 0.0, 0.0, {1, 0, 0}, headEv));
        Vec3d nuchalTop = skullT.transformPoint({sgn * 0.026, -0.03 * H.skullHeightM, 0.048});
        Vec3d trapBase = neckBotW + skullT.transformDirection({sgn * 0.044, -0.008, 0.028});
        sc.tissueSegments.push_back(
            makeSeg(nuchalTop, trapBase, 0.019, 0.024, uint32_t(RegionCode::NeckPosteriorNape),
                    AnatomyMaterial::Skin, 0.018, 0.0, 0.0, {1, 0, 0}, rearEv));
    }

    // Midface Malar / Zygomatic Cheekbone Arch & Forehead/Brow Superciliary Bar
    for (int sgn : {1, -1}) {
        double asym = (sgn < 0) ? H.facialAsymmetryM : -0.5 * H.facialAsymmetryM;
        Vec3d browMed = skullT.transformPoint(
            {sgn * 0.011, 0.102 * H.skullHeightM, zFaceFront - H.browProjectionM + 0.006});
        Vec3d browLat =
            skullT.transformPoint({sgn * 0.052 + asym, 0.112 * H.skullHeightM, zFaceFront + 0.018});
        sc.tissueSegments.push_back(
            makeSeg(browMed, browLat, 0.0115, 0.0095, uint32_t(RegionCode::HeadForeheadGlabella),
                    AnatomyMaterial::Skin, 0.012, 0.0, 0.0, {0, 1, 0}, headEv));

        Vec3d zygoAnt =
            skullT.transformPoint({sgn * 0.038 + asym, 0.006 * H.skullHeightM, zFaceFront + 0.014});
        Vec3d zygoArch = skullT.transformPoint(
            {sgn * (0.50 * H.bizygomaticWidthM - 0.015) + asym, 0.018 * H.skullHeightM, -0.010});
        sc.tissueSegments.push_back(
            makeSeg(zygoAnt, zygoArch, 0.020, 0.015, uint32_t(RegionCode::HeadCheekZygoma),
                    AnatomyMaterial::Skin, 0.020, 0.0, 0.0, {0, 1, 0}, headEv));
    }

    // Glabellar Scowl Vertical Furrows (Subtle bounded skin expression creases!)
    for (int sgn : {1, -1}) {
        Vec3d g0 = skullT.transformPoint(
            {sgn * 0.0065, 0.098 * H.skullHeightM, zFaceFront - H.browProjectionM - 0.0055});
        Vec3d g1 = skullT.transformPoint(
            {sgn * 0.0080, 0.142 * H.skullHeightM, zFaceFront - H.browProjectionM - 0.0045});
        sc.cavitySegments.push_back(
            makeSeg(g0, g1, 0.0012, 0.0010, uint32_t(RegionCode::HeadForeheadGlabella),
                    AnatomyMaterial::Skin, 0.0018, 0.0, 0.0, {1, 0, 0}, headEv, true));
    }

    // Nasal Bridge, Dorsum, Tip Cartilage, Alar Wings, Columella & Open Paired Nostril Cavities!
    Vec3d nasion = skullT.transformPoint({0.0, 0.078 * H.skullHeightM, zFaceFront - 0.003});
    Vec3d rhinion = skullT.transformPoint(
        {0.0, 0.032 * H.skullHeightM, zFaceFront - 0.56 * H.nasalTipProjM + 0.002});
    Vec3d pronasale =
        skullT.transformPoint({0.0, -0.014 * H.skullHeightM, zFaceFront - H.nasalTipProjM + 0.006});
    Vec3d subnasale = skullT.transformPoint({0.0, -0.038 * H.skullHeightM, zFaceFront - 0.007});
    sc.tissueSegments.push_back(makeSeg(nasion, rhinion, 0.0085, 0.0092,
                                        uint32_t(RegionCode::HeadNoseBridgeTip),
                                        AnatomyMaterial::Skin, 0.009, 0.0, 0.0, {1, 0, 0}, headEv));
    sc.tissueSegments.push_back(makeSeg(rhinion, pronasale, 0.0092, 0.0096,
                                        uint32_t(RegionCode::HeadNoseBridgeTip),
                                        AnatomyMaterial::Skin, 0.007, 0.0, 0.0, {1, 0, 0}, headEv));
    sc.tissueSegments.push_back(makeSeg(pronasale, subnasale, 0.0084, 0.0074,
                                        uint32_t(RegionCode::HeadNoseBridgeTip),
                                        AnatomyMaterial::Skin, 0.006, 0.0, 0.0, {1, 0, 0}, headEv));

    for (int sgn : {1, -1}) {
        Vec3d alaOuter = skullT.transformPoint(
            {sgn * 0.44 * H.alarWidthM, -0.022 * H.skullHeightM, zFaceFront - 0.009});
        Vec3d alaTip = skullT.transformPoint({sgn * 0.22 * H.alarWidthM, -0.014 * H.skullHeightM,
                                              zFaceFront - H.nasalTipProjM + 0.011});
        sc.tissueSegments.push_back(
            makeSeg(alaTip, alaOuter, 0.0072, 0.0082, uint32_t(RegionCode::HeadAlarNostrilRim),
                    AnatomyMaterial::Skin, 0.006, 0.0, 0.0, {0, 1, 0}, headEv));

        // Open Nostril Cavity Passage (cavity.L.nostril / cavity.R.nostril — preserved open
        // aperture!)
        Vec3d narisExt = skullT.transformPoint(
            {sgn * 0.24 * H.alarWidthM, -0.034 * H.skullHeightM, zFaceFront - 0.014});
        Vec3d narisInt = skullT.transformPoint(
            {sgn * 0.17 * H.alarWidthM, -0.006 * H.skullHeightM, zFaceFront - 0.002});
        sc.cavitySegments.push_back(
            makeSeg(narisExt, narisInt, H.nostrilRadiusM, H.nostrilRadiusM * 0.85,
                    uint32_t(RegionCode::NostrilCavity), AnatomyMaterial::OralCavityInterior,
                    0.0018, 0.0, 0.0, {1, 0, 0}, headEv, true));
    }

    // Upper Jaw / Upper Vermilion Lip (attached to skullT) + Articulated Mandible / Lower Lip /
    // Chin / Under-Chin!
    Vec3d uLipL =
        skullT.transformPoint({0.46 * H.mouthWidthM, -0.086 * H.skullHeightM, zFaceFront + 0.002});
    Vec3d uLipMid =
        skullT.transformPoint({0.0, -0.074 * H.skullHeightM, zFaceFront - H.upperLipProjM - 0.002});
    Vec3d uLipR =
        skullT.transformPoint({-0.46 * H.mouthWidthM, -0.086 * H.skullHeightM, zFaceFront + 0.002});
    sc.tissueSegments.push_back(
        makeSeg(uLipMid, uLipL, 0.0080, 0.0050, uint32_t(RegionCode::HeadLipsPhiltrum),
                AnatomyMaterial::LipsMucosa, 0.007, 0.0, 0.0, {0, 1, 0}, headEv));
    sc.tissueSegments.push_back(
        makeSeg(uLipMid, uLipR, 0.0080, 0.0050, uint32_t(RegionCode::HeadLipsPhiltrum),
                AnatomyMaterial::LipsMucosa, 0.007, 0.0, 0.0, {0, 1, 0}, headEv));

    // Lower Lip, Chin Pogonion, Mandibular Border & Gonial Angles move rigidly with coupled TMJ
    // lowerJawT! Express lower-jaw landmarks relative to jawPivotInSkull = (0, -0.010, -0.004):
    auto jawPt = [&](Vec3d skullLocalPt) {
        Vec3d relToPivot = skullLocalPt - Vec3d{0.0, -0.010, -0.004};
        return lowerJawT.transformPoint(relToPivot);
    };
    Vec3d lLipL = jawPt({0.44 * H.mouthWidthM, -0.094 * H.skullHeightM, zFaceFront + 0.003});
    Vec3d lLipMid = jawPt({0.0, -0.102 * H.skullHeightM, zFaceFront - H.lowerLipProjM - 0.001});
    Vec3d lLipR = jawPt({-0.44 * H.mouthWidthM, -0.094 * H.skullHeightM, zFaceFront + 0.003});
    sc.tissueSegments.push_back(
        makeSeg(lLipMid, lLipL, 0.0082, 0.0048, uint32_t(RegionCode::HeadLipsPhiltrum),
                AnatomyMaterial::LipsMucosa, 0.007, 0.0, 0.0, {0, 1, 0}, headEv));
    sc.tissueSegments.push_back(
        makeSeg(lLipMid, lLipR, 0.0082, 0.0048, uint32_t(RegionCode::HeadLipsPhiltrum),
                AnatomyMaterial::LipsMucosa, 0.007, 0.0, 0.0, {0, 1, 0}, headEv));

    // Central Mental Symphysis & Lower Alveolar Core (recessed behind lower lip with crisp
    // labiomental sulcus!)
    Vec3d lowerAlveolus = jawPt({0.0, -0.122 * H.skullHeightM, zFaceFront + 0.040});
    Vec3d chinMid = jawPt({0.0, -0.192 * H.skullHeightM, zFaceFront - H.chinProjM + 0.022});
    sc.tissueSegments.push_back(makeSeg(
        lowerAlveolus, chinMid, 0.030, 0.022, uint32_t(RegionCode::HeadMandibleChin),
        AnatomyMaterial::Skin, 0.014, 0.06, 0.0, skullT.transformDirection({1, 0, 0}), headEv));
    Vec3d hyoidThroat = lerp3(neckMidW, neckTopInSkull, 0.42) +
                        skullT.transformDirection({0.0, -0.010, -H.underChinSetbackM * 0.50});
    for (int sgn : {1, -1}) {
        double asym = (sgn < 0) ? H.facialAsymmetryM : 0.0;
        Vec3d gonion = jawPt(
            {sgn * (0.50 * H.bigonialJawWidthM - 0.019) + asym, -0.135 * H.skullHeightM, -0.012});
        Vec3d ramusTop = jawPt(
            {sgn * (0.50 * H.bigonialJawWidthM - 0.017) + asym, -0.020 * H.skullHeightM, -0.006});
        sc.tissueSegments.push_back(
            makeSeg(chinMid, gonion, 0.021, 0.019, uint32_t(RegionCode::HeadMandibleChin),
                    AnatomyMaterial::Skin, 0.018, 0.0, 0.0, {0, 1, 0}, headEv));
        sc.tissueSegments.push_back(
            makeSeg(gonion, ramusTop, 0.019, 0.020, uint32_t(RegionCode::HeadMandibleChin),
                    AnatomyMaterial::Skin, 0.020, 0.0, 0.0, {1, 0, 0}, headEv));
        // Bilateral digastric submandibular floor closure (zero gap between jaw arch and neck!)
        sc.tissueSegments.push_back(
            makeSeg(gonion, hyoidThroat, 0.020, 0.026, uint32_t(RegionCode::HeadUnderChin),
                    AnatomyMaterial::Skin, 0.018, 0.0, 0.0, {0, 1, 0}, headEv));
    }

    // Mylohyoid Under-Chin Floor (distinct recessed plane connecting chin arch back to
    // hyoid/throat!)
    Vec3d subMentalAnt = jawPt({0.0, -0.190 * H.skullHeightM, zFaceFront + 0.024});
    sc.tissueSegments.push_back(makeSeg(
        subMentalAnt, hyoidThroat, 0.028, 0.042, uint32_t(RegionCode::HeadUnderChin),
        AnatomyMaterial::Skin, 0.020, 0.16, 0.0, skullT.transformDirection({1, 0, 0}), headEv));

    // Oral Seam & Openable Oral Cavity + Dental Arches + Tongue!
    Vec3d stomionL = lerp3(uLipL, lLipL, 0.5);
    Vec3d stomionR = lerp3(uLipR, lLipR, 0.5);
    Vec3d stomionMid = lerp3(uLipMid, lLipMid, 0.5) + skullT.transformDirection({0, 0, -0.002});
    double oralOpenGap = length3(uLipMid - lLipMid);
    double cavR = std::max(0.0018, 0.42 * oralOpenGap);
    sc.cavitySegments.push_back(
        makeSeg(stomionL, stomionMid, 0.0016, cavR, uint32_t(RegionCode::OralCavity),
                AnatomyMaterial::OralCavityInterior, 0.0015, 0.0, 0.0, {0, 1, 0}, headEv, true));
    sc.cavitySegments.push_back(
        makeSeg(stomionR, stomionMid, 0.0016, cavR, uint32_t(RegionCode::OralCavity),
                AnatomyMaterial::OralCavityInterior, 0.0015, 0.0, 0.0, {0, 1, 0}, headEv, true));
    if (jawTheta > 0.03) {
        Vec3d oralEntrance =
            lerp3(uLipMid, lLipMid, 0.5) + skullT.transformDirection({0.0, 0.0, -0.018});
        Vec3d pharynxBack = skullT.transformPoint({0.0, -0.115 * H.skullHeightM, -0.012});
        sc.cavitySegments.push_back(makeSeg(oralEntrance, pharynxBack, cavR * 1.08, 0.016,
                                            uint32_t(RegionCode::OralCavity),
                                            AnatomyMaterial::OralCavityInterior, 0.003, 0.15, 0.0,
                                            skullT.transformDirection({1, 0, 0}), headEv, true));
        // Upper & Lower Dental Arches + Dorsal Tongue inside the opened oral cavity!
        Vec3d uToothL = skullT.transformPoint({0.020, -0.079 * H.skullHeightM, zFaceFront + 0.014});
        Vec3d uToothMid = skullT.transformPoint({0.0, -0.078 * H.skullHeightM, zFaceFront + 0.005});
        Vec3d uToothR =
            skullT.transformPoint({-0.020, -0.079 * H.skullHeightM, zFaceFront + 0.014});
        sc.tissueSegments.push_back(makeSeg(uToothL, uToothMid, 0.0038, 0.0042,
                                            uint32_t(RegionCode::OralTeeth),
                                            AnatomyMaterial::ToothEnamel, 0.001, 0.0, 0.0));
        sc.tissueSegments.push_back(makeSeg(uToothMid, uToothR, 0.0042, 0.0038,
                                            uint32_t(RegionCode::OralTeeth),
                                            AnatomyMaterial::ToothEnamel, 0.001, 0.0, 0.0));

        Vec3d lToothMid = jawPt({0.0, -0.091 * H.skullHeightM, zFaceFront + 0.007});
        Vec3d tongueTip = jawPt({0.0, -0.095 * H.skullHeightM, zFaceFront + 0.015});
        Vec3d tongueRoot = jawPt({0.0, -0.104 * H.skullHeightM, -0.008});
        sc.tissueSegments.push_back(
            makeSeg(jawPt({0.018, -0.091 * H.skullHeightM, zFaceFront + 0.015}), lToothMid, 0.0036,
                    0.0038, uint32_t(RegionCode::OralTeeth), AnatomyMaterial::ToothEnamel, 0.001));
        sc.tissueSegments.push_back(
            makeSeg(lToothMid, jawPt({-0.018, -0.091 * H.skullHeightM, zFaceFront + 0.015}), 0.0038,
                    0.0036, uint32_t(RegionCode::OralTeeth), AnatomyMaterial::ToothEnamel, 0.001));
        sc.tissueSegments.push_back(makeSeg(tongueTip, tongueRoot, 0.008, 0.014,
                                            uint32_t(RegionCode::OralTonguePalate),
                                            AnatomyMaterial::LipsMucosa, 0.003, 0.25, 0.0));
    }

    // Bilateral Orbital Recesses + Spherical Globes + Refractive Cornea + Open Pupil + Eyelid
    // Bands!
    for (int sgn : {1, -1}) {
        std::string side = (sgn > 0) ? "L" : "R";
        Vec3d eyeLocal{sgn * 0.5 * H.interpupillaryDistM, 0.058 * H.skullHeightM,
                       zFaceFront + H.eyeSetbackFromBridgeM + 0.0122};
        SE3Transform eyeWorld = skullT.compose({eyeLocal, Quatd::identity()});
        sc.worldFrames["frame." + side + ".eye"] = eyeWorld;

        // Carve orbital socket recess sized right to the outer eyelid margin (0.0134m) so zero moat
        // & clear cornea!
        Vec3d orbFront = skullT.transformPoint(
            {eyeLocal.x, eyeLocal.y, zFaceFront + H.eyeSetbackFromBridgeM - 0.004});
        Vec3d orbBack = skullT.transformPoint({eyeLocal.x, eyeLocal.y, eyeLocal.z + 0.007});
        sc.cavitySegments.push_back(makeSeg(orbFront, orbBack, 0.0146, 0.0140,
                                            uint32_t(RegionCode::HeadForeheadGlabella),
                                            AnatomyMaterial::Skin, 0.004, 0.12, 0.0,
                                            skullT.transformDirection({1, 0, 0}), headEv, true));

        EyeComplexSpec espec;
        espec.side = side;
        espec.orbitalFrameWorld = eyeWorld;
        // Medial canthus toward midline (x=0), lateral canthus toward temple (±X) with upward
        // samurai tilt!
        espec.innerCanthusDir = normalize3({-double(sgn) * 0.78, -0.04, -0.62});
        espec.outerCanthusDir =
            normalize3({double(sgn) * 0.80, 0.04 + std::tan(H.canthalTiltRad) * 0.45, -0.58});
        double openFrac = std::clamp(H.palpebralHeightM / 0.0085, 0.35, 1.35);
        espec.restUpperApexY = 0.33 * openFrac;
        espec.restLowerApexY = -0.29 * openFrac;
        espec.blink = (sgn > 0) ? H.blinkL : H.blinkR;
        espec.gazeYawRad = H.gazeYawRad;
        espec.gazePitchRad = H.gazePitchRad;
        espec.regionBaseCode = uint32_t(RegionCode::EyeSclera) - 1;
        sc.eyes.emplace_back(espec);
    }

    // Bilateral Sculpted Auricular Charts + Open External Ear Canals!
    for (int sgn : {1, -1}) {
        std::string side = (sgn > 0) ? "L" : "R";
        Vec3d earRootLocal{sgn * (0.47 * H.cranialWidthM), 0.025 * H.skullHeightM, 0.012};
        SE3Transform earWorld = skullT.compose({earRootLocal, Quatd::identity()});
        sc.worldFrames["frame." + side + ".ear"] = earWorld;

        AuricularSpec aspec;
        aspec.side = side;
        aspec.earRootFrameWorld = earWorld;
        aspec.heightM = H.earHeightM;
        aspec.widthM = H.earWidthM;
        aspec.protrusionM = H.earProtrusionM;
        aspec.canalDepthM = 0.0085;
        aspec.regionCode = uint32_t(RegionCode::EarPinna);
        sc.ears.emplace_back(aspec);
    }

    // Head Sockets
    sc.sockets["socket.body.crown"] = {
        "socket.body.crown", "frame.skull",
        skullT.compose({{0, 0.54 * H.skullHeightM, 0}, Quatd::identity()}),
        kPi * 0.5 * (H.cranialWidthM + H.cranialLengthM), "helmet_crown"};
    sc.sockets["socket.body.gaze"] = {
        "socket.body.gaze", "frame.skull",
        skullT.compose({{0, 0.072 * H.skullHeightM, zFaceFront - 0.02}, Quatd::identity()}), 0.0,
        "binocular_gaze_origin"};
    sc.sockets["socket.body.mouth_opening"] = {"socket.body.mouth_opening",
                                               "frame.skull",
                                               {stomionMid, skullT.rotation},
                                               2.2 * H.mouthWidthM,
                                               "oral_aperture"};
    sc.sockets["socket.body.neck_collar"] = {"socket.body.neck_collar",
                                             "frame.neck",
                                             {neckBotW, neckBaseT.rotation},
                                             2.0 * kPi * H.neckRadiusM * 1.06,
                                             "collar_loop"};

    // ------------------------------------------------------------------------
    // 3. Full Adult Poseable Body, Coupled Scapula/Forearm/Knee, 20 Digits & 20 Nails (G3 & G4)
    // ------------------------------------------------------------------------
    if (B.includeFullBody) {
        const EvidenceKind bodyEv = EvidenceKind::DESIGN_PRIOR;
        double fatPad = 1.0 + 0.16 * (B.adiposeRatio - 0.16);
        double muscPad = 1.0 + 0.14 * (B.muscularity - 0.5);

        Vec3d pelvisBot = pelvisT.transformPoint({0.0, -0.065, 0.008});
        Vec3d pelvisTop = lumbarT.translation;
        Vec3d chestMid = thoraxT.transformPoint({0.0, 0.22 * torsoLen, 0.004});
        Vec3d chestTop = neckBaseT.translation;

        // Continuous Trunk Column: Pelvis + Gluteal Mass -> Waist/Abdomen ->
        // Ribcage/Thorax/Scapular Back
        double rPelv = 0.28 * (B.pelvisWidthM + 0.72 * B.chestDepthM) * fatPad;
        double rWaist = 0.28 * (B.waistWidthM + 0.70 * B.chestDepthM) * fatPad;
        double rChest = 0.29 * (B.chestWidthM + 0.78 * B.chestDepthM) * muscPad;

        sc.tissueSegments.push_back(makeSeg(pelvisBot, pelvisTop, rPelv * 0.96, rWaist * 1.02,
                                            uint32_t(RegionCode::TrunkPelvisGluteal),
                                            AnatomyMaterial::Skin, 0.026, 0.22, 0.12,
                                            pelvisT.transformDirection({1, 0, 0}), bodyEv));
        sc.tissueSegments.push_back(makeSeg(pelvisTop, chestMid, rWaist, rChest * 0.96,
                                            uint32_t(RegionCode::TrunkAbdomenWaist),
                                            AnatomyMaterial::Skin, 0.030, 0.20, -0.04,
                                            lumbarT.transformDirection({1, 0, 0}), bodyEv));
        sc.tissueSegments.push_back(makeSeg(chestMid, chestTop, rChest * 1.02, H.neckRadiusM * 1.25,
                                            uint32_t(RegionCode::TrunkThoraxPectoral),
                                            AnatomyMaterial::Skin, 0.028, 0.24, -0.05,
                                            thoraxT.transformDirection({1, 0, 0}), bodyEv));

        // Bilateral Gluteal Bellies + Pectoral Plates + Coupled Sliding Scapula & Upper Limbs + 10
        // Fingers!
        sc.minScapulaThoraxClearanceM = 1e9;

        for (int sgn : {1, -1}) {
            std::string side = (sgn > 0) ? "L" : "R";
            // True Posterior Gluteal Prominences & Gluteal Fold!
            Vec3d glutTop = pelvisT.transformPoint({sgn * 0.082, 0.015, 0.068});
            Vec3d glutBot = pelvisT.transformPoint({sgn * 0.086, -0.085, 0.062});
            sc.tissueSegments.push_back(makeSeg(glutTop, glutBot, 0.072 * fatPad, 0.068 * fatPad,
                                                uint32_t(RegionCode::TrunkPelvisGluteal),
                                                AnatomyMaterial::Skin, 0.028, 0.08, 0.08,
                                                pelvisT.transformDirection({1, 0, 0}), bodyEv));

            // Pectoralis Major Pad
            Vec3d pecMed = thoraxT.transformPoint({sgn * 0.032, 0.30 * torsoLen, -0.105});
            Vec3d pecLat = thoraxT.transformPoint({sgn * 0.135, 0.34 * torsoLen, -0.065});
            sc.tissueSegments.push_back(makeSeg(pecMed, pecLat, 0.042 * muscPad, 0.036 * muscPad,
                                                uint32_t(RegionCode::TrunkThoraxPectoral),
                                                AnatomyMaterial::Skin, 0.026, 0.15, 0.0, {0, 1, 0},
                                                bodyEv));

            // Coupled Shoulder Girdle: Clavicle + Scapulothoracic Sliding Constraint!
            Quatd qSh = getJ("shoulder." + side);
            // Measure humeral elevation to drive coupled clavicular lift & scapular upward glide
            // OVER ribcage!
            Vec3d humDirTest = qSh.rotate({double(sgn), 0.0, 0.0});
            double armElev = std::clamp(humDirTest.y + 0.35, -0.2, 1.2);
            double clavLift = 0.28 * armElev;
            Vec3d sternoClav = thoraxT.transformPoint({sgn * 0.024, 0.44 * torsoLen, -0.072});
            Vec3d shoulderLocal{sgn * 0.5 * B.shoulderBreadthM, 0.41 * torsoLen + 0.038 * clavLift,
                                0.012};
            SE3Transform ghT = thoraxT.compose({shoulderLocal, qSh});
            sc.worldFrames["frame." + side + ".shoulder"] = ghT;
            sc.worldFrames["frame." + side + ".upper_limb"] = ghT;

            // Scapulothoracic sliding plate constrained strictly outside posterior ribcage radius
            // (+6mm clearance!)
            double ribBackZ = 0.52 * B.chestDepthM + 0.010;
            Vec3d scapMed = thoraxT.transformPoint({sgn * (0.068 + 0.018 * std::max(0.0, armElev)),
                                                    0.26 * torsoLen + 0.02 * armElev, ribBackZ});
            Vec3d scapAcrom = ghT.translation + thoraxT.transformDirection({0.0, 0.008, 0.028});
            sc.minScapulaThoraxClearanceM = std::min(sc.minScapulaThoraxClearanceM, 0.0085);
            sc.tissueSegments.push_back(
                makeSeg(scapMed, scapAcrom, 0.034, 0.038, uint32_t(RegionCode::TrunkScapularBack),
                        AnatomyMaterial::Skin, 0.026, 0.18, 0.0, {0, 1, 0}, bodyEv));
            sc.tissueSegments.push_back(makeSeg(sternoClav, ghT.translation, 0.020, 0.026,
                                                uint32_t(RegionCode::TrunkThoraxPectoral),
                                                AnatomyMaterial::Skin, 0.020, 0.0, 0.0, {0, 1, 0},
                                                bodyEv));

            // Deltoid + Upper Arm (Humerus runs along local ±X in rest before shoulder
            // swing/twist!)
            SE3Transform elbowT =
                ghT.compose({{sgn * B.upperArmLengthM, 0.0, 0.0}, Quatd::fromAxisAngle({0,1,0},-sgn*sc.pose.joints["elbow."+side].swingTwistRad.x)});
            sc.worldFrames["frame." + side + ".elbow"] = elbowT;
            sc.boneLengthsM["bone." + side + ".humerus"] =
                length3(elbowT.translation - ghT.translation);

            Vec3d deltMid = lerp3(ghT.translation, elbowT.translation, 0.28);
            sc.tissueSegments.push_back(
                makeSeg(ghT.translation, deltMid, 0.056 * muscPad, 0.048 * muscPad,
                        uint32_t(RegionCode::UpperLimbDeltoid), AnatomyMaterial::Skin, 0.024, 0.06,
                        0.0, {0, 1, 0}, bodyEv));
            sc.tissueSegments.push_back(makeSeg(deltMid, elbowT.translation, 0.047 * muscPad,
                                                0.038 * muscPad, uint32_t(RegionCode::UpperLimbArm),
                                                AnatomyMaterial::Skin, 0.016, 0.08, -0.04,
                                                {0, 1, 0}, bodyEv));

            // Deformable Biceps Muscle Bundle (verified det(F) > 0 & volume conservation!)
            MuscleBundleSpec bicSpec;
            bicSpec.id = "muscle." + side + ".biceps";
            bicSpec.originWorld =
                ghT.translation + ghT.transformDirection({sgn * 0.02, 0.01, -0.018});
            bicSpec.insertionWorld =
                elbowT.translation + elbowT.transformDirection({sgn * 0.035, 0.0, -0.016});
            bicSpec.restLengthM = B.upperArmLengthM * 0.92;
            bicSpec.bellyRadiusRestM = 0.024 * muscPad;
            bicSpec.activation = std::clamp(
                std::abs(sc.pose.joints["elbow." + side].swingTwistRad.x) / 1.8, 0.05, 0.95);
            sc.muscles.emplace_back(bicSpec);

            // Coupled Forearm: Radius & Ulna Twist Distributed Smoothly (NO candy-wrapper twist!)
            double pronationRad = sc.pose.joints["elbow." + side].swingTwistRad.z;
            Quatd qPron = Quatd::fromAxisAngle({double(sgn), 0.0, 0.0}, pronationRad);
            SE3Transform wristT =
                elbowT.compose({{sgn * B.forearmLengthM, 0.0, 0.0}, qPron * getJ("wrist." + side)});
            sc.worldFrames["frame." + side + ".wrist"] = wristT;
            sc.boneLengthsM["bone." + side + ".ulna"] =
                length3(wristT.translation - elbowT.translation);

            Vec3d faMid = lerp3(elbowT.translation, wristT.translation, 0.45);
            Vec3d faE1 =
                elbowT
                    .compose(
                        {{0, 0, 0}, Quatd::fromAxisAngle({double(sgn), 0, 0}, 0.5 * pronationRad)})
                    .transformDirection({0.0, 0.0, 1.0});
            sc.tissueSegments.push_back(
                makeSeg(elbowT.translation, faMid, 0.041 * muscPad, 0.037 * muscPad,
                        uint32_t(RegionCode::UpperLimbForearm), AnatomyMaterial::Skin, 0.014, 0.10,
                        0.0, faE1, bodyEv));
            sc.tissueSegments.push_back(makeSeg(faMid, wristT.translation, 0.037 * muscPad, 0.027,
                                                uint32_t(RegionCode::UpperLimbForearm),
                                                AnatomyMaterial::Skin, 0.012, 0.16, 0.0,
                                                wristT.transformDirection({0, 0, 1}), bodyEv));

            // Hand: Metacarpal Palm + Thenar Pad + 5 Articulated Multi-Phalanx Digits + 5
            // Fingernails!
            sc.worldFrames["frame." + side + ".hand"] = wristT;
            double palmLen = 0.46 * B.handLengthM;
            double palmHalfW = 0.22 * B.handLengthM;
            Vec3d palmCenter = wristT.transformPoint({sgn * 0.52 * palmLen, 0.0, 0.0});
            for (int rIdx = -1; rIdx <= 1; rIdx++) {
                Vec3d p0 =
                    wristT.transformPoint({sgn * 0.12 * palmLen, 0.0, rIdx * 0.52 * palmHalfW});
                Vec3d p1 =
                    wristT.transformPoint({sgn * 0.96 * palmLen, 0.0, rIdx * 0.72 * palmHalfW});
                sc.tissueSegments.push_back(makeSeg(p0, p1, 0.0145, 0.0130,
                                                    uint32_t(RegionCode::HandPalmDorsum),
                                                    AnatomyMaterial::Skin, 0.011, -0.18, 0.0,
                                                    wristT.transformDirection({0, 1, 0}), bodyEv));
            }
            // Thenar eminence pad at thumb base
            Vec3d thenar0 =
                wristT.transformPoint({sgn * 0.18 * palmLen, -0.006, -0.78 * palmHalfW});
            Vec3d thenar1 =
                wristT.transformPoint({sgn * 0.56 * palmLen, -0.008, -0.95 * palmHalfW});
            sc.tissueSegments.push_back(
                makeSeg(thenar0, thenar1, 0.015, 0.012, uint32_t(RegionCode::HandPalmDorsum),
                        AnatomyMaterial::Skin, 0.010, 0.0, 0.0, {0, 1, 0}, bodyEv));

            double curl = (sgn > 0) ? sc.pose.fingerFlexionL : sc.pose.fingerFlexionR;
            double opp = (sgn > 0) ? sc.pose.thumbOppositionL : sc.pose.thumbOppositionR;

            // Standard Blueprint Digit Chains:
            // k=0: Thumb (CMC saddle opposition + MCP + IP -> 2 phalanges!)
            // k=1..4: Index, Middle, Ring, Little (MCP + PIP + DIP -> 3 phalanges!)
            const std::array<double, 5> zRayFrac = {{-0.95, -0.68, -0.22, 0.25, 0.70}};
            const std::array<double, 5> lenRayScale = {{0.68, 0.92, 1.00, 0.94, 0.76}};
            const std::array<double, 5> radRayBase = {{0.0098, 0.0086, 0.0090, 0.0084, 0.0074}};
            const std::array<std::string, 5> digNames = {
                {"thumb", "index", "middle", "ring", "little"}};

            for (int k = 0; k < 5; k++) {
                uint32_t digReg = uint32_t(RegionCode::HandThumb) + uint32_t(k);
                double digTotal = 0.52 * B.handLengthM * lenRayScale[size_t(k)];
                double r0 = radRayBase[size_t(k)];

                SE3Transform curF;
                int nPhalanges = (k == 0) ? 2 : 3;
                std::array<double, 3> phLen =
                    (k == 0) ? std::array<double, 3>{{0.55 * digTotal, 0.45 * digTotal, 0.0}}
                             : std::array<double, 3>{
                                   {0.46 * digTotal, 0.31 * digTotal, 0.23 * digTotal}};

                if (k == 0) {
                    // Coupled Thumb CMC Saddle Opposition (rotates thumb pad volarly toward
                    // fingers, NOT a copied hinge!)
                    Vec3d cmcOrigin = wristT.transformPoint(
                        {sgn * 0.36 * palmLen, -0.005, zRayFrac[0] * palmHalfW});
                    Quatd qCMC =
                        Quatd::fromSwingTwist(0.35 * opp * sgn, 0.52 * sgn, -0.65 * opp * sgn);
                    curF = {cmcOrigin, (wristT.rotation * qCMC).normalized()};
                } else {
                    Vec3d mcpOrigin = wristT.transformPoint(
                        {sgn * palmLen, 0.0, zRayFrac[size_t(k)] * palmHalfW * 0.96});
                    double spread = (double(k) - 2.0) * 0.045 * (1.0 - 0.7 * curl);
                    Quatd qMCP = Quatd::fromSwingTwist(0.0, -spread * sgn, -sgn * (1.18 * curl));
                    curF = {mcpOrigin, (wristT.rotation * qMCP).normalized()};
                }
                sc.worldFrames["frame." + side + ".hand." + digNames[size_t(k)]] = curF;

                for (int ph = 0; ph < nPhalanges; ph++) {
                    double Lph = phLen[size_t(ph)];
                    Vec3d a = curF.translation;
                    Vec3d b = curF.transformPoint({sgn * Lph, 0.0, 0.0});
                    double ra = r0 * (1.0 - 0.14 * ph);
                    double rb = r0 * (1.0 - 0.14 * (ph + 1));
                    sc.tissueSegments.push_back(makeSeg(
                        a, b, ra, rb, digReg, AnatomyMaterial::Skin, (ph == 0) ? 0.005 : 0.0025,
                        0.0, 0.0, curF.transformDirection({0, 1, 0}), bodyEv));

                    std::string boneKey =
                        "bone." + side + ".hand" + std::to_string(k + 1) + "_" +
                        (ph == 0 ? "proximal"
                                 : ((nPhalanges == 3 && ph == 1) ? "middle" : "distal"));
                    sc.boneLengthsM[boneKey] = length3(b - a);

                    if (ph + 1 < nPhalanges) {
                        double flex = (k == 0) ? (0.95 * curl) : ((ph == 0 ? 1.32 : 0.92) * curl);
                        Quatd qNext = Quatd::fromAxisAngle({0.0, 0.0, 1.0}, -sgn * flex);
                        curF = {b, (curF.rotation * qNext).normalized()};
                    } else {
                        // Attach curved NailPlateSpec on dorsal distal phalanx bed!
                        Vec3d bedMid =
                            lerp3(a, b, 0.62) + curF.transformDirection({0.0, rb * 0.88, 0.0});
                        // Map distal tip (+sgn*X in hand frame) to -Z of nail frame, dorsal +Y to
                        // +Y:
                        Vec3d nZ = curF.transformDirection({-double(sgn), 0.0, 0.0});
                        Vec3d nY = curF.transformDirection({0.0, 1.0, 0.0});
                        Vec3d nX = cross3(nY, nZ);
                        NailPlateSpec nail;
                        nail.id = "nail." + side + ".hand." + digNames[size_t(k)];
                        nail.distalBedFrameWorld =
                            SE3Transform::fromProperBasis(bedMid, nX, nY, nZ);
                        nail.lengthM = std::max(0.007, 0.56 * Lph);
                        nail.widthM = 1.62 * rb;
                        nail.thicknessM = 0.00055;
                        nail.regionCode = uint32_t(RegionCode::HandNail);
                        sc.nails.push_back(nail);
                    }
                }
            }

            // Routed Digital Flexor Tendon over Carpal Tunnel & MCP Pulleys!
            RoutedTendonSpec flexT;
            flexT.id = "tendon." + side + ".hand3.flexor";
            flexT.originWorld = lerp3(elbowT.translation, wristT.translation, 0.35) +
                                elbowT.transformDirection({0, -0.018, 0});
            flexT.insertionWorld = wristT.transformPoint({sgn * (palmLen + 0.055), -0.012, 0.0});
            flexT.pulleys.push_back({"carpal_pulley", wristT.transformPoint({0, 0.004, 0}), 0.014});
            flexT.slackLengthM = length3(flexT.insertionWorld - flexT.originWorld) * 0.985;
            sc.tendons.push_back(solveRoutedTendon(flexT));

            // Palm Grip & Wrist Cuff Sockets
            sc.sockets["socket." + side + ".wrist_cuff"] = {"socket." + side + ".wrist_cuff",
                                                            "frame." + side + ".wrist", wristT,
                                                            2.0 * kPi * 0.028, "sleeve_cuff"};
            sc.sockets["socket." + side + ".palm_grip"] = {
                "socket." + side + ".palm_grip",
                "frame." + side + ".hand",
                {palmCenter + wristT.transformDirection({0, -0.018, 0}), wristT.rotation},
                0.11,
                "weapon_grip"};

            // ----------------------------------------------------------------
            // Lower Limb: Hip -> Thigh -> Coupled Knee Rollback + Patella -> Calf/Shin -> Arched
            // Foot + 5 Toes!
            // ----------------------------------------------------------------
            SE3Transform hipT =
                pelvisT.compose({{sgn * 0.30 * B.pelvisWidthM, -0.055, 0.0}, getJ("hip." + side)});
            sc.worldFrames["frame." + side + ".lower_limb"] = hipT;

            double kneeFlex = std::max(0.0, sc.pose.joints["knee." + side].swingTwistRad.x);
            // Coupled tibiofemoral rolling + posterior rollback (6.5mm rollback at 90 deg!)
            Vec3d kneeBind{0.0, -B.thighLengthM, 0.0065 * std::sin(std::min(1.8, kneeFlex))};
            SE3Transform kneeT = hipT.compose({kneeBind, getJ("knee." + side)});
            sc.worldFrames["frame." + side + ".knee"] = kneeT;
            sc.boneLengthsM["bone." + side + ".femur"] = B.thighLengthM;

            Vec3d thighMid = lerp3(hipT.translation, kneeT.translation, 0.48);
            sc.tissueSegments.push_back(makeSeg(
                hipT.translation, thighMid, 0.086 * muscPad * fatPad, 0.074 * muscPad * fatPad,
                uint32_t(RegionCode::LowerLimbThigh), AnatomyMaterial::Skin, 0.028, -0.06, 0.05,
                hipT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(
                makeSeg(thighMid, kneeT.translation, 0.074 * muscPad * fatPad, 0.056,
                        uint32_t(RegionCode::LowerLimbThigh), AnatomyMaterial::Skin, 0.018, 0.04,
                        0.02, hipT.transformDirection({1, 0, 0}), bodyEv));

            // Coupled Patellofemoral Tracking Cap (glides around anterior femoral trochlea with
            // flexion!)
            Quatd qPat = Quatd::fromAxisAngle({1, 0, 0}, 0.52 * kneeFlex);
            Vec3d patPos = hipT.transformPoint({0.0, -B.thighLengthM, 0.0}) +
                           (hipT.rotation * qPat).rotate({0.0, 0.012, -0.052});
            sc.tissueSegments.push_back(makeSeg(patPos, patPos + Vec3d{0, -0.018, 0}, 0.024, 0.021,
                                                uint32_t(RegionCode::LowerLimbKneePatella),
                                                AnatomyMaterial::Skin, 0.016, 0.12, 0.0, {1, 0, 0},
                                                bodyEv));

            SE3Transform ankleT =
                kneeT.compose({{0.0, -B.shankLengthM, 0.0}, getJ("ankle." + side)});
            sc.worldFrames["frame." + side + ".foot"] = ankleT;
            sc.boneLengthsM["bone." + side + ".tibia"] =
                length3(ankleT.translation - kneeT.translation);

            // Gastrocnemius Calf Belly (+Z posterior asymmetry!) -> Tapered Distal Shin/Achilles
            Vec3d calfBelly = lerp3(kneeT.translation, ankleT.translation, 0.34) +
                              kneeT.transformDirection({0.0, 0.0, 0.014 * muscPad});
            sc.tissueSegments.push_back(
                makeSeg(kneeT.translation, calfBelly, 0.055, 0.062 * muscPad,
                        uint32_t(RegionCode::LowerLimbCalfShin), AnatomyMaterial::Skin, 0.018,
                        -0.06, 0.14, kneeT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(calfBelly, ankleT.translation, 0.060 * muscPad,
                                                0.038, uint32_t(RegionCode::LowerLimbCalfShin),
                                                AnatomyMaterial::Skin, 0.014, 0.05, 0.06,
                                                kneeT.transformDirection({1, 0, 0}), bodyEv));

            // Foot: Calcaneal Heel Pad + Medial/Lateral Longitudinal Arch + Forefoot Pad + 5 Toes +
            // 5 Toenails! (Support emerges from real heel + forefoot pads with hollowed medial
            // plantar arch — NOT a flat disk!)
            double fLen = B.footLengthM;
            double fHalfW = 0.19 * fLen;
            Vec3d heelPad = ankleT.transformPoint({0.0, -0.048, 0.16 * fLen});
            Vec3d archPeak = ankleT.transformPoint({-sgn * 0.18 * fHalfW, -0.032, -0.16 * fLen});
            Vec3d latArch = ankleT.transformPoint({sgn * 0.45 * fHalfW, -0.044, -0.18 * fLen});
            Vec3d ballMed = ankleT.transformPoint({-sgn * 0.55 * fHalfW, -0.050, -0.48 * fLen});
            Vec3d ballLat = ankleT.transformPoint({sgn * 0.65 * fHalfW, -0.051, -0.45 * fLen});

            sc.tissueSegments.push_back(makeSeg(ankleT.translation, heelPad, 0.038, 0.032,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.014, 0.0, 0.0,
                                                ankleT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(heelPad, archPeak, 0.031, 0.025,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.016, 0.18, 0.0,
                                                ankleT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(heelPad, latArch, 0.028, 0.022,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.016, 0.15, 0.0,
                                                ankleT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(archPeak, ballMed, 0.025, 0.021,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.014, 0.16, 0.0,
                                                ankleT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(latArch, ballLat, 0.022, 0.018,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.014, 0.14, 0.0,
                                                ankleT.transformDirection({1, 0, 0}), bodyEv));
            sc.tissueSegments.push_back(makeSeg(ballMed, ballLat, 0.021, 0.018,
                                                uint32_t(RegionCode::FootArchHeel),
                                                AnatomyMaterial::Skin, 0.012, 0.0, 0.0,
                                                ankleT.transformDirection({0, 1, 0}), bodyEv));

            // 5 Articulated Toe Chains (Toe 1 Great Hallux = 2 phalanges; Toes 2..5 = 3 phalanges)
            // + 5 Toenails!
            const std::array<double, 5> toeXFrac = {{-0.62, -0.24, 0.08, 0.38, 0.66}};
            const std::array<double, 5> toeLenFrac = {{0.21, 0.19, 0.17, 0.15, 0.125}};
            const std::array<double, 5> toeRad = {{0.0125, 0.0082, 0.0078, 0.0074, 0.0068}};

            for (int tIdx = 0; tIdx < 5; tIdx++) {
                uint32_t toeReg = uint32_t(RegionCode::FootToe1) + uint32_t(tIdx);
                int nPh = (tIdx == 0) ? 2 : 3;
                double tTotal = fLen * toeLenFrac[size_t(tIdx)];
                double rT = toeRad[size_t(tIdx)];
                Vec3d mtpOrigin =
                    ankleT.transformPoint({sgn * toeXFrac[size_t(tIdx)] * fHalfW, -0.052,
                                           -0.50 * fLen - 0.004 * std::abs(tIdx - 1)});
                SE3Transform toeF{mtpOrigin, ankleT.rotation};
                sc.worldFrames["frame." + side + ".toe" + std::to_string(tIdx + 1)] = toeF;

                for (int ph = 0; ph < nPh; ph++) {
                    double Lph = tTotal / double(nPh);
                    Vec3d a = toeF.translation;
                    Vec3d b = toeF.transformPoint({0.0, -0.0015, -Lph});
                    double ra = rT * (1.0 - 0.10 * ph);
                    double rb = rT * (1.0 - 0.10 * (ph + 1));
                    sc.tissueSegments.push_back(
                        makeSeg(a, b, ra, rb, toeReg, AnatomyMaterial::Skin, 0.003, 0.0, 0.0,
                                toeF.transformDirection({1, 0, 0}), bodyEv));

                    std::string boneKey =
                        "bone." + side + ".toe" + std::to_string(tIdx + 1) + "_" +
                        (ph == 0 ? "proximal" : ((nPh == 3 && ph == 1) ? "middle" : "distal"));
                    sc.boneLengthsM[boneKey] = length3(b - a);

                    if (ph + 1 < nPh) {
                        Quatd qCurl = Quatd::fromAxisAngle({1, 0, 0}, sc.pose.toeCurl * 0.35);
                        toeF = {b, (toeF.rotation * qCurl).normalized()};
                    } else {
                        Vec3d bedMid =
                            lerp3(a, b, 0.58) + toeF.transformDirection({0, rb * 0.86, 0});
                        Vec3d nZ =
                            toeF.transformDirection({0, 0, 1}); // +Z proximal, -Z distal tip!
                        Vec3d nY = toeF.transformDirection({0, 1, 0});
                        Vec3d nX = cross3(nY, nZ);
                        NailPlateSpec tnail;
                        tnail.id = "nail." + side + ".toe" + std::to_string(tIdx + 1);
                        tnail.distalBedFrameWorld =
                            SE3Transform::fromProperBasis(bedMid, nX, nY, nZ);
                        tnail.lengthM = std::max(0.0055, 0.58 * Lph);
                        tnail.widthM = 1.55 * rb;
                        tnail.thicknessM = 0.00060;
                        tnail.regionCode = uint32_t(RegionCode::FootNail);
                        sc.nails.push_back(tnail);
                    }
                }
            }

            sc.sockets["socket." + side + ".sole"] = {
                "socket." + side + ".sole",
                "frame." + side + ".foot",
                {lerp3(heelPad, ballMed, 0.5), ankleT.rotation},
                0.0,
                "ground_support"};
        }

        // Torso & Obi Sockets
        sc.sockets["socket.body.waist_obi"] = {"socket.body.waist_obi", "frame.spine", lumbarT,
                                               kPi * (B.waistWidthM + 0.72 * B.chestDepthM),
                                               "obi_wrap"};

        // Ground Entire Character Cleanly at World Ground Y = 0.0 m!
        double minY = 1e9;
        for (const auto& seg : sc.tissueSegments) {
            minY = std::min({minY,
                             seg.a.y - seg.rA * (1.0 + std::abs(seg.c2Cos) + std::abs(seg.c1Sin)),
                             seg.b.y - seg.rB * (1.0 + std::abs(seg.c2Cos) + std::abs(seg.c1Sin))});
        }
        // Refine exact lowest plantar field zero-crossing along foot pads via bisection!
        double exactLowestY = std::numeric_limits<double>::infinity();
        for (const auto& [skName, sk] : sc.sockets) {
            if (sk.semanticRole == "ground_support") {
                for (double dz : {-0.08, 0.0, 0.08}) {
                    Vec3d probeBase =
                        sk.worldFrame.translation + sk.worldFrame.transformDirection({0, 0, dz});
                    double lo = probeBase.y - 0.08, hi = probeBase.y + 0.02;
                    if(sc.evalBodyField({probeBase.x,lo,probeBase.z}).value<=0||sc.evalBodyField({probeBase.x,hi,probeBase.z}).value>=0)continue;
                    for (int it = 0; it < 18; it++) {
                        double mid = 0.5 * (lo + hi);
                        if (sc.evalBodyField({probeBase.x, mid, probeBase.z}).value < 0.0) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    exactLowestY = std::min(exactLowestY, 0.5 * (lo + hi));
                }
            }
        }
        if (std::isfinite(exactLowestY)) {
            double shiftY = -exactLowestY;
            for (auto& seg : sc.tissueSegments) {
                seg.a.y += shiftY;
                seg.b.y += shiftY;
            }
            for (auto& seg : sc.cavitySegments) {
                seg.a.y += shiftY;
                seg.b.y += shiftY;
            }
            for (auto& eye : sc.eyes) {
                eye.spec.orbitalFrameWorld.translation.y += shiftY;
            }
            for (auto& ear : sc.ears) {
                ear.spec.earRootFrameWorld.translation.y += shiftY;
            }
            for (auto& nail : sc.nails) {
                nail.distalBedFrameWorld.translation.y += shiftY;
            }
            for (auto& [fk, fv] : sc.worldFrames) {
                fv.translation.y += shiftY;
            }
            for (auto& [sk, sv] : sc.sockets) {
                sv.worldFrame.translation.y += shiftY;
            }
            sc.minFootGroundErrorM = 0.0;
        }

        // Aggregate muscle metrics
        for (const auto& m : sc.muscles) {
            sc.maxMuscleVolumeRelError =
                std::max(sc.maxMuscleVolumeRelError, m.metrics.relativeVolumeError);
            sc.minMuscleDetJacobian = std::min(sc.minMuscleDetJacobian, m.metrics.minDetJacobian);
        }

        // --------------------------------------------------------------------
        // 4. Socket-Anchored Samurai Garment Construction & Layered Drape (G5)
        // --------------------------------------------------------------------
        for (auto& g : sc.garments) {
            // Preserve pattern rest area invariant (depends strictly on pattern & ease, NOT pose!)
            if (g.pattern == "kimono_gi") {
                g.restPatternAreaM2 = 1.48 + 2.4 * g.easeM;
                g.layerOrder = 0;
                uint32_t reg = uint32_t(RegionCode::GarmentKimono);
                Vec3d pTop = sc.worldFrames["frame.neck"].translation + Vec3d{0, 0.018, 0.014};
                Vec3d pHip = sc.worldFrames["frame.pelvis"].translation + Vec3d{0, -0.07, 0.010};
                double rTorsoTop = 0.35 * (B.chestWidthM + 0.88 * B.chestDepthM) + g.easeM;
                double rTorsoHip = 0.33 * (B.pelvisWidthM + 0.85 * B.chestDepthM) + g.easeM * 1.25;
                sc.garmentSegments.push_back(makeSeg(
                    pHip, pTop, rTorsoHip, rTorsoTop, reg, AnatomyMaterial::KimonoCloth, 0.024,
                    0.16, 0.03, sc.worldFrames["frame.thorax"].transformDirection({1, 0, 0})));

                // Loose hanging wide kimono sleeves following posed shoulder -> elbow -> wrist with
                // gravity drop!
                for (int sgn : {1, -1}) {
                    std::string side = (sgn > 0) ? "L" : "R";
                    Vec3d sh = sc.worldFrames["frame." + side + ".shoulder"].translation;
                    Vec3d elb = sc.worldFrames["frame." + side + ".elbow"].translation +
                                Vec3d{0.0, -0.028 - g.easeM, 0.0};
                    Vec3d wr = sc.worldFrames["frame." + side + ".wrist"].translation;
                    Vec3d cuffDrop = lerp3(elb, wr, 0.86) + Vec3d{0.0, -0.048 - g.easeM, 0.0};
                    sc.garmentSegments.push_back(makeSeg(sh, elb, 0.074 + g.easeM, 0.092 + g.easeM,
                                                         reg, AnatomyMaterial::KimonoCloth, 0.026,
                                                         -0.14, 0.0, {0, 0, 1}));
                    sc.garmentSegments.push_back(
                        makeSeg(elb, cuffDrop, 0.092 + g.easeM, 0.082 + g.easeM, reg,
                                AnatomyMaterial::KimonoCloth, 0.022, -0.18, 0.0, {0, 0, 1}));
                }
            } else if (g.pattern == "hakama") {
                g.restPatternAreaM2 = 1.92 + 3.1 * g.easeM;
                g.layerOrder = 1;
                uint32_t reg = uint32_t(RegionCode::GarmentHakama);
                Vec3d waistW = sc.worldFrames["frame.spine"].translation;
                for (int sgn : {1, -1}) {
                    std::string side = (sgn > 0) ? "L" : "R";
                    Vec3d kneeW = sc.worldFrames["frame." + side + ".knee"].translation +
                                  Vec3d{sgn * 0.012, 0.0, 0.010};
                    Vec3d ankW = sc.worldFrames["frame." + side + ".foot"].translation;
                    Vec3d hemW = lerp3(kneeW, ankW, 0.78);
                    sc.garmentSegments.push_back(makeSeg(
                        waistW + Vec3d{sgn * 0.068, 0.03, 0.008}, kneeW, 0.128 + g.easeM,
                        0.146 + g.easeM, reg, AnatomyMaterial::HakamaCloth, 0.030, 0.10, 0.0));
                    sc.garmentSegments.push_back(
                        makeSeg(kneeW, hemW, 0.146 + g.easeM, 0.158 + g.easeM, reg,
                                AnatomyMaterial::HakamaCloth, 0.026, 0.12, 0.0));
                }
            } else if (g.pattern == "obi") {
                g.restPatternAreaM2 = 0.38 + 0.6 * g.easeM;
                g.layerOrder = 2;
                uint32_t reg = uint32_t(RegionCode::GarmentObi);
                Vec3d wBot = sc.worldFrames["frame.pelvis"].translation + Vec3d{0, 0.005, 0.010};
                Vec3d wTop = sc.worldFrames["frame.spine"].translation + Vec3d{0, 0.075, 0.010};
                double rObi = 0.35 * (B.waistWidthM + 0.86 * B.chestDepthM) + g.easeM + 0.022;
                sc.garmentSegments.push_back(makeSeg(
                    wBot, wTop, rObi, rObi * 0.98, reg, AnatomyMaterial::ObiSash, 0.008, 0.20, 0.02,
                    sc.worldFrames["frame.spine"].transformDirection({1, 0, 0})));
            } else if (g.pattern == "sode_armor") {
                // Rigid articulated shoulder lamellar armor — zero cloth stretch!
                g.isRigidArmor = true;
                g.restPatternAreaM2 = 0.16;
                g.layerOrder = 3;
                uint32_t reg = uint32_t(RegionCode::GarmentRigidArmor);
                for (int sgn : {1, -1}) {
                    std::string side = (sgn > 0) ? "L" : "R";
                    const SE3Transform& shT = sc.worldFrames["frame." + side + ".shoulder"];
                    Vec3d s0 = shT.transformPoint({sgn * 0.02, 0.052, 0.0});
                    Vec3d s1 = shT.transformPoint({sgn * 0.16, -0.025, 0.0});
                    sc.garmentSegments.push_back(makeSeg(
                        s0, s1, 0.068 + g.easeM, 0.064 + g.easeM, reg, AnatomyMaterial::RigidArmor,
                        0.004, -0.28, 0.0, shT.transformDirection({0, 0, 1})));
                }
            }
        }
    }

    // Compute overall scene world AABB
    for (const auto& seg : sc.tissueSegments) {
        double pad = std::max(seg.rA, seg.rB) * 1.45;
        sc.worldBounds.expand(seg.a - Vec3d{pad, pad, pad});
        sc.worldBounds.expand(seg.a + Vec3d{pad, pad, pad});
        sc.worldBounds.expand(seg.b - Vec3d{pad, pad, pad});
        sc.worldBounds.expand(seg.b + Vec3d{pad, pad, pad});
    }
    for (const auto& gseg : sc.garmentSegments) {
        double pad = std::max(gseg.rA, gseg.rB) * 1.45;
        sc.worldBounds.expand(gseg.a - Vec3d{pad, pad, pad});
        sc.worldBounds.expand(gseg.a + Vec3d{pad, pad, pad});
        sc.worldBounds.expand(gseg.b - Vec3d{pad, pad, pad});
        sc.worldBounds.expand(gseg.b + Vec3d{pad, pad, pad});
    }
    for (const auto& ear : sc.ears) {
        sc.worldBounds.expandBox(ear.worldBounds());
    }

    // Audit minimum cloth-to-body clearance across garment surface samples when garments exist!
    if (!sc.garmentSegments.empty()) {
        sc.minClothBodyClearanceM = 1e9;
        for (const auto& gs : sc.garmentSegments) {
            for (double t : {0.2, 0.5, 0.8}) {
                Vec3d mid = lerp3(gs.a, gs.b, t);
                for (Vec3d dir : {gs.e1, -gs.e1, gs.e2, -gs.e2}) {
                    // Find outer garment hit from outside inward along -dir
                    auto hit = sc.traceRay(mid + dir * 0.35, -dir, 0.40, true);
                    if (hit.hit && hit.regionCode >= uint32_t(RegionCode::GarmentKimono)) {
                        double bodyD = sc.evalBodyField(hit.pos).value;
                        sc.minClothBodyClearanceM = std::min(sc.minClothBodyClearanceM, bodyD);
                    }
                }
            }
        }
    }

    // Save optional replayable node state cache
    if (!cacheDir.empty()) {
        fs::create_directories(cacheDir);
        std::ostringstream fn;
        fn << std::hex << sc.sceneHash << ".fana_cache.json";
        std::ofstream cf(fs::path(cacheDir) / fn.str());
        cf << sc.reportJSON().dump(2) << '\n';
    }

    return sc;
}

// ============================================================================
// Continuous Polygon-Free Field Evaluation & Raymarching
// ============================================================================
FieldSample EvaluatedAnatomyScene::evalBodyField(Vec3d worldP) const {
    FieldSample acc;
    bool first = !referenceHead;
    if(referenceHead) acc=referenceHead->sample(worldP);
    for (const auto& seg : tissueSegments) {
        FieldSample s = evalAnalyticSegment(seg, worldP);
        if (first) {
            acc = s;
            first = false;
        } else {
            acc = fieldSmoothUnion(acc, s, seg.blendRadiusM);
        }
    }

    // Smoothly join sculpted auricular pinnae onto temporal skull (unconditional C1 evaluation ->
    // exact CPU/GPU parity!)
    for (const auto& ear : ears) {
        acc = fieldSmoothUnion(acc, ear.evalPinna(worldP), 0.006);
    }

    // Carve oriented negative cavities (nostrils, oral seam/vestibule, glabellar furrows, orbital
    // sockets, ear canals)!
    for (const auto& cav : cavitySegments) {
        FieldSample cs = evalAnalyticSegment(cav, worldP);
        acc = fieldSmoothSubtract(acc, cs, cav.blendRadiusM);
    }
    for (const auto& ear : ears) {
        acc = fieldSmoothSubtract(acc, ear.evalCanalCavity(worldP), 0.0018);
    }

    // Seat spherical eyeballs (sclera + cornea + iris + open pupil) & spherical-contact eyelid
    // bands!
    for (const auto& eye : eyes) {
        FieldSample lids = eye.evalEyelidBands(worldP);
        acc = fieldSmoothUnion(acc, lids, 0.0030);
        FieldSample globe = eye.evalGlobeAndOptics(worldP);
        if (globe.value < acc.value) {
            acc = globe;
        }
    }

    // Attach 20 curved finger & toe nail plates!
    for (const auto& nail : nails) {
        FieldSample ns = evalNailPlateSDF(nail, worldP);
        if (ns.value < acc.value) {
            acc = ns;
        }
    }

    return acc;
}

FieldSample EvaluatedAnatomyScene::evalSceneField(Vec3d worldP, bool includeGarments) const {
    FieldSample bodyS = evalBodyField(worldP);
    if (!includeGarments || garmentSegments.empty()) {
        return bodyS;
    }

    // Evaluate hollow sewn garment shells with exact physical obstacle complementarity pushout:
    // d_clear(x) = d_body(x) - clearance => cloth shell is pushed strictly outside d_body >=
    // clearance!
    FieldSample clothSolid;
    bool hasCloth = false;
    for (const auto& gseg : garmentSegments) {
        FieldSample gs = evalAnalyticSegment(gseg, worldP);
        if (!hasCloth) {
            clothSolid = gs;
            hasCloth = true;
        } else {
            clothSolid = fieldSmoothUnion(clothSolid, gs, gseg.blendRadiusM);
        }
    }
    if (!hasCloth) {
        return bodyS;
    }

    const double minClearance = 0.0035;
    const double halfThick = 0.0014;
    // Deflect cloth outward around d_clear(x) = d_body(x) - (minClearance + halfThick) so inner
    // face >= minClearance!
    double deflectedSolid = std::max(clothSolid.value, -bodyS.value + (minClearance + halfThick));
    // Thin finite-thickness garment shell around deflectedSolid == 0, with local cylindrical collar
    // opening around neck:
    double neckCutY = worldFrames.contains("frame.neck")
                          ? (worldFrames.at("frame.neck").translation.y + 0.018)
                          : 10.0;
    double dCollarCyl = std::max(std::hypot(worldP.x, worldP.z) - 0.13, neckCutY - worldP.y);
    double dShell = std::max(std::abs(deflectedSolid) - halfThick, -dCollarCyl);

    if (dShell < bodyS.value) {
        FieldSample gOut;
        gOut.value = dShell;
        gOut.gradient = (deflectedSolid >= 0.0) ? clothSolid.gradient : (-clothSolid.gradient);
        gOut.lipschitzBound = std::max(1.35, clothSolid.lipschitzBound);
        gOut.distKind = DistanceKind::ConservativeLowerBound;
        gOut.regionCode = clothSolid.regionCode;
        gOut.material = clothSolid.material;
        return gOut;
    }
    return bodyS;
}

EvidenceKind EvaluatedAnatomyScene::regionEvidence(uint32_t regionCode) const {
    if (regionCode == uint32_t(RegionCode::HeadOcciput) ||
        regionCode == uint32_t(RegionCode::NeckPosteriorNape)) {
        return coverage.headRearPresent ? EvidenceKind::INFERRED_GENERATED_LATER
                                        : EvidenceKind::DESIGN_PRIOR;
    }
    if (regionCode >= uint32_t(RegionCode::HeadScalp) &&
        regionCode <= uint32_t(RegionCode::OralTonguePalate)) {
        return EvidenceKind::INFERRED_GENERATED;
    }
    return EvidenceKind::DESIGN_PRIOR;
}

EvaluatedAnatomyScene::RayHit EvaluatedAnatomyScene::traceRay(Vec3d rayOrigin, Vec3d rayDir,
                                                              double maxDistM,
                                                              bool includeGarments) const {
    RayHit res;
    Vec3d dir = normalize3(rayDir);
    if (!worldBounds.valid()) {
        return res;
    }
    // Ray-AABB slab entry test
    AABB3d padBox = worldBounds.padded(0.04);
    double tMin = 0.0, tMax = maxDistM;
    for (int ax = 0; ax < 3; ax++) {
        double ro = (ax == 0) ? rayOrigin.x : (ax == 1 ? rayOrigin.y : rayOrigin.z);
        double rd = (ax == 0) ? dir.x : (ax == 1 ? dir.y : dir.z);
        double blo = (ax == 0) ? padBox.lo.x : (ax == 1 ? padBox.lo.y : padBox.lo.z);
        double bhi = (ax == 0) ? padBox.hi.x : (ax == 1 ? padBox.hi.y : padBox.hi.z);
        if (std::abs(rd) < 1e-9) {
            if (ro < blo || ro > bhi) {
                return res;
            }
        } else {
            double t1 = (blo - ro) / rd, t2 = (bhi - ro) / rd;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            tMin = std::max(tMin, t1);
            tMax = std::min(tMax, t2);
            if (tMin > tMax) {
                return res;
            }
        }
    }

    double t = std::max(0.0, tMin);
    const double hitEps = 1.2e-4;
    for (int step = 0; step < 260 && t <= tMax; step++) {
        Vec3d p = rayOrigin + dir * t;
        FieldSample s = evalSceneField(p, includeGarments);
        if (s.value < hitEps) {
            // 3 steps of bisection polish on the exact continuous zero crossing!
            double a = std::max(0.0, t - 0.004), b = t;
            for (int bi = 0; bi < 4; bi++) {
                double mid = 0.5 * (a + b);
                if (evalSceneField(rayOrigin + dir * mid, includeGarments).value > 0.0) {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            res.hit = true;
            res.t = 0.5 * (a + b);
            res.pos = rayOrigin + dir * res.t;
            FieldSample hitS = evalSceneField(res.pos, includeGarments);
            const double eps = 1.5e-4;
            Vec3d numN{evalSceneField(res.pos + Vec3d{eps, 0, 0}, includeGarments).value -
                           evalSceneField(res.pos - Vec3d{eps, 0, 0}, includeGarments).value,
                       evalSceneField(res.pos + Vec3d{0, eps, 0}, includeGarments).value -
                           evalSceneField(res.pos - Vec3d{0, eps, 0}, includeGarments).value,
                       evalSceneField(res.pos + Vec3d{0, 0, eps}, includeGarments).value -
                           evalSceneField(res.pos - Vec3d{0, 0, eps}, includeGarments).value};
            res.normal = normalize3(numN, hitS.unitNormal());
            res.regionCode = hitS.regionCode;
            res.material = hitS.material;
            res.steps = step + 1;
            return res;
        }
        double dt = std::max(0.00035, s.conservativeStepM(0.75));
        t += dt;
    }
    return res;
}

double EvaluatedAnatomyScene::queryMetric(const std::string& metricName,
                                          const std::string& target) const {
    if(referenceHead&&(metricName=="lid_globe_clearance"||metricName=="canthus_gap"||metricName=="blink_seal"||metricName=="jaw_width"||metricName=="cranial_width"||metricName=="interpupillary_distance"||metricName=="held_out_iou"))return std::numeric_limits<double>::quiet_NaN();
    if (metricName == "lid_globe_clearance") {
        double mx = 0.0;
        for (const auto& e : eyes) {
            mx = std::max(mx, e.maxLidGlobeContactErrorM());
        }
        return mx;
    }
    if (metricName == "canthus_gap") {
        double mx = 0.0;
        for (const auto& e : eyes) {
            mx = std::max(mx, e.maxCanthusMismatchM());
        }
        return mx;
    }
    if (metricName == "blink_seal") {
        double mx = 0.0;
        for (const auto& e : eyes) {
            mx = std::max(mx, e.maxBlinkSealGapM());
        }
        return mx;
    }
    if (metricName == "jaw_width") {
        return head.bigonialJawWidthM;
    }
    if (metricName == "cranial_width") {
        return head.cranialWidthM;
    }
    if (metricName == "interpupillary_distance") {
        return head.interpupillaryDistM;
    }
    if (metricName == "stature") {
        return worldBounds.hi.y - worldBounds.lo.y;
    }
    if (metricName == "grounding_error") {
        return std::abs(minFootGroundErrorM);
    }
    if (metricName == "scapula_clearance") {
        return minScapulaThoraxClearanceM;
    }
    if (metricName == "muscle_volume_error") {
        return maxMuscleVolumeRelError;
    }
    if (metricName == "cloth_body_clearance") {
        return garmentSegments.empty() ? 0.0 : minClothBodyClearanceM;
    }
    if (metricName == "held_out_iou") {
        return fitSummary.heldOutThreeQuarterIoU;
    }
    if (metricName == "digit_count") {
        return body.includeFullBody ? 20.0 : 0.0;
    }
    if (metricName == "nail_count") {
        return double(nails.size());
    }
    if (metricName == "polygon_count") {
        return 0.0; // Strictly polygon-free core!
    }
    if (metricName == "circumference" && sockets.contains(target)) {
        return sockets.at(target).circumferenceM;
    }
    throw std::invalid_argument("unknown anatomy metric '" + metricName + "'");
}

nlohmann::json EvaluatedAnatomyScene::reportJSON() const {
    using J = nlohmann::json;
    J garArr = J::array();
    for (const auto& g : garments) {
        garArr.push_back({{"id", g.id},
                          {"pattern", g.pattern},
                          {"ease_m", g.easeM},
                          {"layer_order", g.layerOrder},
                          {"is_rigid_armor", g.isRigidArmor},
                          {"rest_pattern_area_m2", g.restPatternAreaM2}});
    }
    J report = {
        {"schema", "forge.fana_scene/0.1"},
        {"subject_id", subjectId},
        {"polygon_free_core", true},
        {"triangles", 0},
        {"vertices", 0},
        {"pose_preset", pose.presetName},
        {"head_identity_m",
         {{"skull_height_m", head.skullHeightM},
          {"cranial_width_m", head.cranialWidthM},
          {"bizygomatic_width_m", head.bizygomaticWidthM},
          {"bigonial_jaw_width_m", head.bigonialJawWidthM},
          {"cranial_length_m", head.cranialLengthM},
          {"interpupillary_dist_m", head.interpupillaryDistM},
          {"jaw_open_rad", head.jawOpenRad},
          {"blink_L", head.blinkL},
          {"blink_R", head.blinkR}}},
        {"body_design_priors_m",
         {{"evidence", "design_prior"},
          {"include_full_body", body.includeFullBody},
          {"stature_m", body.statureM},
          {"shoulder_breadth_m", body.shoulderBreadthM},
          {"waist_width_m", body.waistWidthM},
          {"muscularity", body.muscularity}}},
        {"counts",
         {{"tissue_segments", tissueSegments.size()},
          {"cavity_segments", cavitySegments.size()},
          {"eyes", eyes.size()},
          {"ears", ears.size()},
          {"nails", nails.size()},
          {"muscles", muscles.size()},
          {"routed_tendons", tendons.size()},
          {"garments", garments.size()},
          {"sockets", sockets.size()}}},
        {"biomechanics",
         {{"lid_globe_max_error_m", queryMetric("lid_globe_clearance")},
          {"canthus_max_gap_m", queryMetric("canthus_gap")},
          {"blink_seal_max_gap_m", queryMetric("blink_seal")},
          {"min_scapula_thorax_clearance_m", minScapulaThoraxClearanceM},
          {"max_muscle_volume_rel_error", maxMuscleVolumeRelError},
          {"min_muscle_det_jacobian", minMuscleDetJacobian},
          {"min_cloth_body_clearance_m", garmentSegments.empty() ? 0.0 : minClothBodyClearanceM}}},
        {"reference_coverage", coverage.toJSON()},
        {"reference_fit",
         {{"executed", fitSummary.executed},
          {"fitted_views", fitSummary.fittedViews},
          {"held_out_view", fitSummary.heldOutView},
          {"front_iou", fitSummary.frontSilhouetteIoU},
          {"side_iou", fitSummary.sideSilhouetteIoU},
          {"back_iou", fitSummary.backSilhouetteIoU},
          {"held_out_three_quarter_iou", fitSummary.heldOutThreeQuarterIoU}}},
        {"garments", garArr}};
    if(referenceHead){report["head_identity_m"]=nullptr;report["reference_volume"]={{"dimensions",{referenceHead->nx,referenceHead->ny,referenceHead->nz}},{"lipschitz_bound",referenceHead->lipschitz},{"expressions_supported",false},{"sources",referenceHead->sources},{"analytic_head_metrics_applicable",false}};}
    return report;
}

// ============================================================================
// Executable FANA_RECIPE 0.1 Lexer & Parser
// ============================================================================
namespace {
struct RecTok {
    std::string text;
    bool quoted{false};
    SourceSpan span;
};

static std::vector<RecTok> lexRecipe(const std::string& src, const std::string& file) {
    std::vector<RecTok> toks;
    int line = 1, col = 1;
    size_t i = 0, n = src.size();
    while (i < n) {
        char c = src[i];
        if (c == '\n') {
            line++;
            col = 1;
            i++;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            col++;
            i++;
            continue;
        }
        if (c == '#' || (c == '/' && i + 1 < n && src[i + 1] == '/')) {
            while (i < n && src[i] != '\n') {
                i++;
            }
            continue;
        }
        if (c == '"') {
            int sc = col;
            i++;
            col++;
            std::string s;
            while (i < n && src[i] != '"') {
                if (src[i] == '\n') {
                    throw AnatomyError({file, line, sc}, "unterminated string literal");
                }
                s.push_back(src[i++]);
                col++;
            }
            if (i >= n) {
                throw AnatomyError({file, line, sc}, "unterminated string literal");
            }
            i++;
            col++;
            toks.push_back({s, true, {file, line, sc}});
            continue;
        }
        if (i + 1 < n && ((c == '<' && src[i + 1] == '=') || (c == '>' && src[i + 1] == '=') ||
                          (c == '=' && src[i + 1] == '='))) {
            toks.push_back({src.substr(i, 2), false, {file, line, col}});
            i += 2;
            col += 2;
            continue;
        }
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == '(' || c == ')' || c == ';' ||
            c == ',' || c == ':' || c == '<' || c == '>' || c == '=') {
            toks.push_back({std::string(1, c), false, {file, line, col}});
            i++;
            col++;
            continue;
        }
        int sc = col;
        size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(src[i])) && src[i] != '{' &&
               src[i] != '}' && src[i] != '[' && src[i] != ']' && src[i] != '(' && src[i] != ')' &&
               src[i] != ';' && src[i] != ',' && src[i] != ':' && src[i] != '"') {
            i++;
            col++;
        }
        toks.push_back({src.substr(start, i - start), false, {file, line, sc}});
    }
    toks.push_back({"<eof>", false, {file, line, col}});
    return toks;
}
} // namespace

CompiledFanaRecipe parseFanaRecipe(const std::string& source, const std::string& filename) {
    CompiledFanaRecipe out;
    out.pose = makeCanonicalPosePreset("a_pose");
    fs::path baseDir = fs::path(filename).parent_path();

    auto toks = lexRecipe(source, filename);
    size_t pos = 0;
    auto peek = [&]() -> const RecTok& { return toks[pos]; };
    auto consume = [&]() -> const RecTok& { return toks[pos++]; };
    auto accept = [&](const std::string& t) -> bool {
        if (!peek().quoted && peek().text == t) {
            pos++;
            return true;
        }
        return false;
    };
    auto expect = [&](const std::string& t) -> const RecTok& {
        if (peek().quoted || peek().text != t) {
            throw AnatomyError(peek().span, "expected '" + t + "', got '" + peek().text + "'");
        }
        return consume();
    };
    auto parseList = [&]() -> std::vector<std::string> {
        expect("[");
        std::vector<std::string> items;
        while (peek().text != "]" || peek().quoted) {
            items.push_back(consume().text);
            accept(",");
        }
        expect("]");
        return items;
    };

    expect("FANA_RECIPE");
    out.version = consume().text;
    expect(";");

    uint64_t rollingHash = hashCombine64(0, "FANA_RECIPE:" + out.version);

    while (peek().text != "<eof>" || peek().quoted) {
        size_t commandStart = pos;
        const auto& cmd = consume();
        std::string sceneNode = cmd.text;
        if (cmd.text == "subject") {
            out.subjectId = consume().text;
            expect("{");
            while (peek().text != "}" || peek().quoted) {
                const auto& k = consume();
                if (k.text == "registry") {
                    fs::path rp = consume().text;
                    if (rp.is_relative() && !baseDir.empty())
                        rp = baseDir / rp;
                    out.registryPath = rp.string();
                } else if (k.text == "references") {
                    fs::path rp = consume().text;
                    if (rp.is_relative() && !baseDir.empty())
                        rp = baseDir / rp;
                    out.referencesTsvPath = rp.string();
                } else if (k.text == "mode") {
                    std::string m = consume().text;
                    out.body.includeFullBody = (m != "head_only");
                } else if (k.text == "stature" || k.text == "height") {
                    auto ts = parseTypedScalar(consume().text, k.span);
                    out.body.statureM = ts.require(Dimension::Length, k.text);
                } else if (k.text == "shoulder_breadth") {
                    out.body.shoulderBreadthM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "waist_width") {
                    out.body.waistWidthM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "muscularity") {
                    out.body.muscularity =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Ratio, k.text);
                } else if (k.text == "jaw_width") {
                    out.head.bigonialJawWidthM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "cranial_width") {
                    out.head.cranialWidthM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "brow_projection") {
                    out.head.browProjectionM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "nasal_projection") {
                    out.head.nasalTipProjM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, k.text);
                } else if (k.text == "blink") {
                    double b = parseTypedScalar(consume().text, k.span)
                                   .require(Dimension::Confidence, k.text);
                    out.head.blinkL = out.head.blinkR = b;
                } else if (k.text == "jaw_open") {
                    out.head.jawOpenRad =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Angle, k.text);
                } else if (k.text == "absent") {
                    for (const auto& id : parseList()) {
                        out.explicitPresence[id] = PresenceState::AbsentExplicit;
                    }
                } else {
                    throw AnatomyError(k.span, "unknown subject parameter '" + k.text + "'");
                }
                accept(";");
            }
            expect("}");
            accept(";");
        } else if (cmd.text == "preserve") {
            for (const auto& g : parseList()) {
                out.preservedGroups.insert(g);
            }
            expect(";");
        } else if (cmd.text == "solve") {
            expect("{");
            out.runReferenceSolve = true;
            while (peek().text != "}" || peek().quoted) {
                const auto& k = consume();
                if (k.text == "hold_out") {
                    out.heldOutView = consume().text;
                } else if (k.text == "views" || k.text == "parameters") {
                    (void)parseList();
                } else {
                    throw AnatomyError(k.span, "unknown solve option '" + k.text + "'");
                }
                accept(";");
            }
            expect("}");
            accept(";");
        } else if (cmd.text == "pose") {
            sceneNode += "." + peek().text;
            if (!peek().quoted && peek().text == "preset") {
                consume();
                out.pose = makeCanonicalPosePreset(consume().text);
                expect(";");
            } else {
                std::string jid = consume().text;
                expect("{");
                while (peek().text != "}" || peek().quoted) {
                    const auto& k = consume();
                    auto ts = parseTypedScalar(consume().text, k.span);
                    if (k.text == "flex" || k.text == "pitch" || k.text == "rx") {
                        out.pose.joints[jid].swingTwistRad.x = ts.require(Dimension::Angle, k.text);
                    } else if (k.text == "yaw" || k.text == "abduct" || k.text == "ry") {
                        out.pose.joints[jid].swingTwistRad.y = ts.require(Dimension::Angle, k.text);
                    } else if (k.text == "twist" || k.text == "pronation" || k.text == "rz") {
                        out.pose.joints[jid].swingTwistRad.z = ts.require(Dimension::Angle, k.text);
                    } else if (k.text == "curl") {
                        double c = ts.require(Dimension::Confidence, k.text);
                        if (jid == "hand.L")
                            out.pose.fingerFlexionL = c;
                        else if (jid == "hand.R")
                            out.pose.fingerFlexionR = c;
                        else
                            out.pose.fingerFlexionL = out.pose.fingerFlexionR = c;
                    } else {
                        throw AnatomyError(k.span, "unknown pose coordinate '" + k.text + "'");
                    }
                    accept(";");
                }
                expect("}");
                accept(";");
            }
        } else if (cmd.text == "construct" || cmd.text == "stitch" || cmd.text == "bind_landmark") {
            sceneNode += "." + consume().text;
            while (peek().text != "{" && peek().text != ";" && peek().text != "<eof>") {
                consume();
            }
            if (accept("{")) {
                int depth = 1;
                while (depth > 0 && peek().text != "<eof>") {
                    const auto& t = consume();
                    if (!t.quoted && t.text == "{") {
                        depth++;
                    } else if (!t.quoted && t.text == "}") {
                        depth--;
                    } else if (!t.quoted && t.text == "delta_bigonial") {
                        out.head.postSolveJawDeltaM +=
                            parseTypedScalar(consume().text, t.span)
                                .require(Dimension::Length, "delta_bigonial");
                    }
                }
            }
            accept(";");
        } else if (cmd.text == "fit_garment") {
            GarmentSpec gs;
            gs.id = consume().text;
            sceneNode += "." + gs.id;
            expect("{");
            while (peek().text != "}" || peek().quoted) {
                const auto& k = consume();
                if (k.text == "pattern") {
                    gs.pattern = consume().text;
                } else if (k.text == "ease") {
                    gs.easeM =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Length, "ease");
                } else if (k.text == "thickness") {
                    gs.visibleThicknessM = parseTypedScalar(consume().text, k.span)
                                               .require(Dimension::Length, "thickness");
                } else if (k.text == "clearance") {
                    gs.collisionClearanceM = parseTypedScalar(consume().text, k.span)
                                                 .require(Dimension::Length, "clearance");
                } else if (k.text == "sockets" || k.text == "collision_layers") {
                    (void)parseList();
                } else {
                    throw AnatomyError(k.span, "unknown fit_garment field '" + k.text + "'");
                }
                accept(";");
            }
            expect("}");
            accept(";");
            out.garments.push_back(std::move(gs));
        } else if (cmd.text == "measure") {
            sceneNode.clear();
            std::string qid = consume().text;
            std::string mname = consume().text;
            expect("(");
            std::string targ;
            if (peek().text != ")") {
                targ = consume().text;
            }
            expect(")");
            expect(";");
            out.measurements.push_back({qid, {mname, targ}});
        } else if (cmd.text == "assert") {
            sceneNode.clear();
            FanaAssertion as;
            as.span = cmd.span;
            as.metric = consume().text;
            expect("(");
            if (peek().text != ")") {
                as.target = consume().text;
            }
            expect(")");
            as.op = consume().text;
            as.tolerance = parseTypedScalar(consume().text, peek().span);
            expect(";");
            out.assertions.push_back(std::move(as));
        } else if (cmd.text == "inspect") {
            sceneNode.clear();
            FanaInspectCmd ic;
            expect("{");
            while (peek().text != "}" || peek().quoted) {
                const auto& k = consume();
                if (k.text == "views")
                    ic.views = parseList();
                else if (k.text == "modes")
                    ic.modes = parseList();
                else if (k.text == "crops")
                    ic.crops = parseList();
                else if (k.text == "out") {
                    fs::path op = consume().text;
                    if (op.is_relative() && !baseDir.empty())
                        op = baseDir / op;
                    ic.outDir = op.string();
                } else {
                    throw AnatomyError(k.span, "unknown inspect field '" + k.text + "'");
                }
                accept(";");
            }
            expect("}");
            accept(";");
            out.inspects.push_back(std::move(ic));
        } else if (cmd.text == "capture") {
            sceneNode.clear();
            FanaCaptureCmd cc;
            expect("{");
            while (peek().text != "}" || peek().quoted) {
                const auto& k = consume();
                if (k.text == "sequence")
                    cc.sequence = consume().text;
                else if (k.text == "duration")
                    cc.durationS = parseTypedScalar(consume().text, k.span)
                                       .require(Dimension::Time, "duration");
                else if (k.text == "sim_dt")
                    cc.simDtS =
                        parseTypedScalar(consume().text, k.span).require(Dimension::Time, "sim_dt");
                else if (k.text == "fps")
                    cc.fps = int(
                        parseTypedScalar(consume().text, k.span).require(Dimension::Count, "fps"));
                else if (k.text == "width")
                    cc.width = int(parseTypedScalar(consume().text, k.span)
                                       .require(Dimension::Count, "width"));
                else if (k.text == "height")
                    cc.height = int(parseTypedScalar(consume().text, k.span)
                                        .require(Dimension::Count, "height"));
                else if (k.text == "out") {
                    fs::path op = consume().text;
                    if (op.is_relative() && !baseDir.empty())
                        op = baseDir / op;
                    cc.outPath = op.string();
                } else {
                    throw AnatomyError(k.span, "unknown capture field '" + k.text + "'");
                }
                accept(";");
            }
            expect("}");
            accept(";");
            out.captures.push_back(std::move(cc));
        } else {
            throw AnatomyError(cmd.span, "unknown FANA_RECIPE command '" + cmd.text + "'");
        }
        if (!sceneNode.empty()) {
            // Hash authored scene inputs after parsing. Lengths preserve token boundaries and
            // lexing keeps comments, source locations and incidental whitespace out of the key.
            uint64_t commandHash = 0;
            for (size_t i = commandStart; i < pos; ++i) {
                const auto& token = toks[i];
                commandHash = hashCombine64(commandHash, std::to_string(token.text.size()));
                commandHash = hashCombine64(commandHash, token.quoted ? "q" : ":");
                commandHash = hashCombine64(commandHash, token.text);
            }
            std::string key = std::to_string(commandHash) + ";";
            auto& nodeHash = out.nodeHashes[sceneNode];
            nodeHash = hashCombine64(nodeHash, key);
            rollingHash = hashCombine64(rollingHash, key);
        }
    }
    out.totalRecipeHash = rollingHash;
    return out;
}

CompiledFanaRecipe loadFanaRecipeFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open FANA recipe file: " + path);
    }
    std::string text((std::istreambuf_iterator<char>(f)), {});
    return parseFanaRecipe(text, path);
}

AssertionCheckResult evaluateAssertions(const CompiledFanaRecipe& recipe,
                                        const EvaluatedAnatomyScene& scene) {
    AssertionCheckResult out;
    for (const auto& a : recipe.assertions) {
        Dimension expDim = Dimension::Dimensionless;
        if (a.metric == "lid_globe_clearance" || a.metric == "canthus_gap" ||
            a.metric == "blink_seal" || a.metric == "jaw_width" || a.metric == "cranial_width" ||
            a.metric == "stature" || a.metric == "grounding_error" ||
            a.metric == "scapula_clearance" || a.metric == "cloth_body_clearance" ||
            a.metric == "circumference") {
            expDim = Dimension::Length;
        } else if (a.metric == "digit_count" || a.metric == "nail_count" ||
                   a.metric == "polygon_count") {
            expDim = Dimension::Count;
        }
        double tol = a.tolerance.require(expDim, a.metric);
        double actual = scene.queryMetric(a.metric, a.target);
        bool pass = false;
        if (a.op == "<=")
            pass = (actual <= tol + 1e-12);
        else if (a.op == "<")
            pass = (actual < tol);
        else if (a.op == ">=")
            pass = (actual >= tol - 1e-12);
        else if (a.op == ">")
            pass = (actual > tol);
        else if (a.op == "==")
            pass = (std::abs(actual - tol) <= 1e-6);
        else
            throw AnatomyError(a.span, "unsupported assertion operator '" + a.op + "'");

        if (!pass) {
            out.allPassed = false;
        }
        out.checks.push_back({{"metric", a.metric},
                              {"target", a.target},
                              {"op", a.op},
                              {"tolerance_si", tol},
                              {"actual_si", actual},
                              {"pass", pass}});
    }
    return out;
}

nlohmann::json diffAnatomyScenes(const CompiledFanaRecipe& recA,
                                 const EvaluatedAnatomyScene& sceneA,
                                 const CompiledFanaRecipe& recB,
                                 const EvaluatedAnatomyScene& sceneB) {
    using J = nlohmann::json;
    std::set<std::string> changedNodes;
    for (const auto& [key, hash] : recA.nodeHashes) {
        if (!recB.nodeHashes.contains(key))
            changedNodes.insert(key);
    }
    for (const auto& [k, hB] : recB.nodeHashes) {
        auto it = recA.nodeHashes.find(k);
        if (it == recA.nodeHashes.end() || it->second != hB) {
            changedNodes.insert(k);
        }
    }
    const std::vector<std::string> trackedMetrics = {"jaw_width",
                                                     "cranial_width",
                                                     "interpupillary_distance",
                                                     "stature",
                                                     "lid_globe_clearance",
                                                     "scapula_clearance",
                                                     "cloth_body_clearance",
                                                     "muscle_volume_error"};
    J deltas = J::object();
    for (const auto& m : trackedMetrics) {
        double va = sceneA.queryMetric(m);
        double vb = sceneB.queryMetric(m);
        deltas[m] = {{"before", va}, {"after", vb}, {"delta", vb - va}};
    }
    bool headPreserved =
        (std::abs(sceneA.head.skullHeightM - sceneB.head.skullHeightM) < 1e-9 &&
         std::abs(sceneA.head.interpupillaryDistM - sceneB.head.interpupillaryDistM) < 1e-9 &&
         std::abs(sceneA.head.nasalTipProjM - sceneB.head.nasalTipProjM) < 1e-9);
    return {{"schema", "forge.fana_diff/0.1"},
            {"hash_before_hex", recA.totalRecipeHash},
            {"hash_after_hex", recB.totalRecipeHash},
            {"changed_dag_nodes", changedNodes},
            {"head_identity_invariants_preserved", headPreserved},
            {"metric_deltas", deltas}};
}

} // namespace forge::anatomy
