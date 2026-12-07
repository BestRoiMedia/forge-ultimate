#include "forge/Portable.hpp"
#include "forge/ReferenceRelief.hpp"
#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "RigMath.hpp"
#include "forge/GLB.hpp"
#include "forge/StdLib.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <algorithm>
#include <array>
#include <cgltf.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <meshoptimizer.h>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct Pt2 {
    double x{}, y{};
    Pt2 operator+(Pt2 b) const { return {x + b.x, y + b.y}; }
    Pt2 operator-(Pt2 b) const { return {x - b.x, y - b.y}; }
    Pt2 operator*(double s) const { return {x * s, y * s}; }
};

double dot2(Pt2 a, Pt2 b) { return a.x * b.x + a.y * b.y; }
double len2(Pt2 v) { return std::hypot(v.x, v.y); }

Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(Vec3 v) { return std::sqrt(dot3(v, v)); }
Vec3 norm3(Vec3 v, Vec3 fallback = {0.0, 1.0, 0.0}) {
    const double l = len3(v);
    return l > 1e-14 ? mul3(v, 1.0 / l) : fallback;
}

double quinticStep(double t) {
    const double u = std::clamp(t, 0.0, 1.0);
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
}

void writeJSONAtomically(const fs::path& dest, const J& doc) {
    if (dest.has_parent_path())
        fs::create_directories(dest.parent_path());
    std::string stage = dest.string() + ".XXXXXX";
    if (!forge::makeUniqueFile(stage))
        throw std::runtime_error("Cannot stage JSON report beside " + dest.string());
    try {
        std::ofstream out(stage);
        out << doc.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Failed writing JSON report " + dest.string());
        forge::renameReplacing(stage, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}

struct OrthoView {
    std::string id{"rear"};
    Pt2 originPx{250.0, 863.0};
    double pxPerM{470.7865};
    Vec3 toward{0.0, 0.0, -1.0};
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right{-1.0, 0.0, 0.0};
    std::string refImage;
    std::string clayImage;

    static OrthoView fromJSON(const J& v) {
        OrthoView o;
        o.id = v.value("id", "rear");
        const J& cam = v.contains("camera") ? v.at("camera") : v;
        if (cam.contains("origin_px")) {
            o.originPx = {cam.at("origin_px")[0].get<double>(),
                          cam.at("origin_px")[1].get<double>()};
        } else if (cam.contains("resolution") && cam.contains("ortho_width_m")) {
            const int rw = cam.at("resolution")[0].get<int>();
            const int rh = cam.at("resolution")[1].get<int>();
            const double ow = cam.at("ortho_width_m").get<double>();
            o.pxPerM = double(rw) / ow;
            const Vec3 c = cam.contains("center_m")
                               ? Vec3{cam.at("center_m")[0].get<double>(),
                                      cam.at("center_m")[1].get<double>(),
                                      cam.at("center_m")[2].get<double>()}
                               : Vec3{0.0, 0.0, 0.0};
            const auto tw = cam.at("toward_camera");
            const auto upA = cam.value("up", J::array({0.0, 1.0, 0.0}));
            o.toward = norm3({tw[0].get<double>(), tw[1].get<double>(), tw[2].get<double>()});
            const Vec3 upIn =
                norm3({upA[0].get<double>(), upA[1].get<double>(), upA[2].get<double>()});
            o.right = norm3(cross3(upIn, o.toward));
            o.up = cross3(o.toward, o.right);
            o.originPx = {0.5 * rw - o.pxPerM * dot3(o.right, c),
                          0.5 * rh + o.pxPerM * dot3(o.up, c)};
            o.refImage = v.value("image", "");
            o.clayImage = v.value("clay_image", "");
            return o;
        }
        o.pxPerM = cam.at("pixels_per_meter").get<double>();
        if (!(o.pxPerM > 1.0))
            throw std::invalid_argument("OrthoView pixels_per_meter must be > 1");
        const auto tw = cam.at("toward_camera");
        const auto upA = cam.value("up", J::array({0.0, 1.0, 0.0}));
        o.toward = norm3({tw[0].get<double>(), tw[1].get<double>(), tw[2].get<double>()});
        const Vec3 upIn = norm3({upA[0].get<double>(), upA[1].get<double>(), upA[2].get<double>()});
        o.right = norm3(cross3(upIn, o.toward));
        o.up = cross3(o.toward, o.right);
        o.refImage = v.value("image", "");
        o.clayImage = v.value("clay_image", "");
        return o;
    }

    Pt2 project(Vec3 p) const {
        return {originPx.x + pxPerM * dot3(right, p), originPx.y - pxPerM * dot3(up, p)};
    }

    double depthTowardCamera(Vec3 p) const { return dot3(toward, p); }
};

double pointToSegmentDistSigned(Pt2 p, Pt2 a, Pt2 b, double& outS, double& outSide) {
    const Pt2 ab = b - a;
    const double l2 = dot2(ab, ab);
    outS = l2 > 1e-12 ? std::clamp(dot2(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    const Pt2 q = a + ab * outS;
    const double cross = ab.x * (p.y - a.y) - ab.y * (p.x - a.x);
    outSide = cross >= 0.0 ? 1.0 : -1.0;
    return len2(p - q);
}

bool pointInPolygon(Pt2 p, const std::vector<Pt2>& poly) {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const Pt2 pi = poly[i], pj = poly[j];
        if (((pi.y > p.y) != (pj.y > p.y)) &&
            (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x))
            inside = !inside;
    }
    return inside;
}

// Signed distance in mm (>0 inside polygon, <0 outside polygon, 0 on boundary) with optional
// smooth-min interior corner filleting (filletMm > 0 for organic scutes/pads, 0 for crisp stone/wood!)
double signedDistToPolygonMm(Pt2 pPx, const std::vector<Pt2>& polyPx, double pxPerM,
                             double filletMm = 4.2) {
    const bool isIn = pointInPolygon(pPx, polyPx);
    const size_t n = polyPx.size();
    double minMm = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0, side = 1.0;
        const double dMm =
            (pointToSegmentDistSigned(pPx, polyPx[i], polyPx[(i + 1) % n], s, side) / pxPerM) *
            1000.0;
        if (!isIn || filletMm <= 0.05 || !std::isfinite(minMm)) {
            minMm = std::min(minMm, dMm);
        } else {
            const double h = std::max(filletMm - std::abs(minMm - dMm), 0.0) / filletMm;
            minMm = std::min(minMm, dMm) - h * h * filletMm * 0.25;
        }
    }
    return isIn ? std::max(0.0, minMm) : -minMm;
}

bool segmentIntersectsBox2D(Pt2 a, Pt2 b, double minX, double minY, double maxX, double maxY) {
    if (std::max(a.x, b.x) < minX || std::min(a.x, b.x) > maxX || std::max(a.y, b.y) < minY ||
        std::min(a.y, b.y) > maxY)
        return false;
    auto inside = [&](Pt2 p) { return p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY; };
    if (inside(a) || inside(b))
        return true;
    // Liang-Barsky clip
    double t0 = 0.0, t1 = 1.0;
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double p[4] = {-dx, dx, -dy, dy};
    const double q[4] = {a.x - minX, maxX - a.x, a.y - minY, maxY - a.y};
    for (int i = 0; i < 4; ++i) {
        if (std::abs(p[i]) < 1e-12) {
            if (q[i] < 0.0)
                return false;
        } else {
            const double r = q[i] / p[i];
            if (p[i] < 0.0)
                t0 = std::max(t0, r);
            else
                t1 = std::min(t1, r);
            if (t0 > t1)
                return false;
        }
    }
    return true;
}

enum class AdjacentMode { Auto, Enabled, Disabled };

struct ReliefContour {
    std::string id;
    // Closed plates: scute_plate | armor_plate | ashlar_masonry | chamfer_panel | lap_course | quilted_pad
    // Open curves:   seam_channel | cloth_fold | ogee_molding | cove_flute | v_carve | leather_welt
    std::string kind{"scute_plate"};
    std::string viewId{"rear"};
    std::string provenance{"design_prior"};
    std::vector<Pt2> pointsPx;
    double bboxMinX{}, bboxMinY{}, bboxMaxX{}, bboxMaxY{};

    // Universal cross-sectional profile parameters in millimetres
    double grooveDepthMm{4.2};
    double grooveHalfWidthMm{4.2};
    double plateLiftMm{9.6};
    double lipCrownMm{3.4};
    double lipWidthMm{7.2};
    double domeCrownMm{1.4};
    double marginWidthMm{12.0}; // drafted margin width for ashlar_masonry
    double cornerFilletMm{4.2}; // >0 organic rounded corners, 0 crisp architectural corners

    AdjacentMode adjacentMode{AdjacentMode::Auto};
    double adjacentLiftMm{9.6};
    double adjacentLipCrownMm{3.4};
    double adjacentLipWidthMm{7.2};
    double adjacentFalloffMm{28.0};

    // Open curve / fold / molding parameters
    double leftLipMm{5.0};
    double rightLipMm{5.0};
    double endTaperMm{8.0};

    bool isClosedPlate() const {
        return kind == "scute_plate" || kind == "armor_plate" || kind == "scute_bolster" ||
               kind == "ashlar_masonry" || kind == "chamfer_panel" || kind == "timber_joinery" ||
               kind == "lap_course" || kind == "quilted_pad";
    }

    void applyKindPresetDefaults() {
        if (kind == "ashlar_masonry") {
            grooveDepthMm = 8.0;
            grooveHalfWidthMm = 5.5;
            plateLiftMm = 9.0;
            lipCrownMm = 0.0;
            lipWidthMm = 6.5;
            domeCrownMm = 5.5;
            marginWidthMm = 14.0;
            cornerFilletMm = 0.4;
        } else if (kind == "chamfer_panel" || kind == "timber_joinery") {
            grooveDepthMm = 4.5;
            grooveHalfWidthMm = 3.5;
            plateLiftMm = 6.5;
            lipCrownMm = 0.0;
            lipWidthMm = 9.0;
            domeCrownMm = 0.0;
            cornerFilletMm = 0.0;
        } else if (kind == "lap_course") {
            grooveDepthMm = 5.0;
            grooveHalfWidthMm = 3.0;
            plateLiftMm = 11.0;
            lipCrownMm = 2.0;
            lipWidthMm = 5.5;
            domeCrownMm = 0.0;
            cornerFilletMm = 0.5;
        } else if (kind == "quilted_pad") {
            grooveDepthMm = 5.5;
            grooveHalfWidthMm = 3.0;
            plateLiftMm = 6.0;
            lipCrownMm = 0.0;
            lipWidthMm = 10.0;
            domeCrownMm = 7.5;
            cornerFilletMm = 5.0;
        } else if (kind == "cloth_fold") {
            grooveDepthMm = 5.8;
            grooveHalfWidthMm = 4.5;
            leftLipMm = 2.0;
            rightLipMm = 10.5;
            lipWidthMm = 11.5;
            endTaperMm = 14.0;
        } else if (kind == "ogee_molding") {
            grooveDepthMm = 5.0;
            grooveHalfWidthMm = 4.0;
            leftLipMm = 15.0;
            rightLipMm = 3.0;
            lipWidthMm = 14.0;
            endTaperMm = 2.0;
        } else if (kind == "cove_flute") {
            grooveDepthMm = 9.0;
            grooveHalfWidthMm = 11.0;
            leftLipMm = 0.0;
            rightLipMm = 0.0;
            lipWidthMm = 3.0;
            endTaperMm = 6.0;
        } else if (kind == "v_carve") {
            grooveDepthMm = 7.5;
            grooveHalfWidthMm = 5.5;
            leftLipMm = 0.0;
            rightLipMm = 0.0;
            lipWidthMm = 1.5;
            endTaperMm = 4.0;
        } else if (kind == "leather_welt") {
            grooveDepthMm = 2.8;
            grooveHalfWidthMm = 3.2;
            lipCrownMm = 3.6;
            lipWidthMm = 4.5;
            endTaperMm = 6.0;
        }
    }

    void computeBBox() {
        bboxMinX = bboxMinY = 1e9;
        bboxMaxX = bboxMaxY = -1e9;
        for (const auto& p : pointsPx) {
            bboxMinX = std::min(bboxMinX, p.x);
            bboxMinY = std::min(bboxMinY, p.y);
            bboxMaxX = std::max(bboxMaxX, p.x);
            bboxMaxY = std::max(bboxMaxY, p.y);
        }
    }

    double activeCorridorMm(bool allowAdjacentBolster) const {
        if (isClosedPlate()) {
            const double innerSpan = grooveHalfWidthMm + marginWidthMm + lipWidthMm * 2.6 + 6.0;
            const double outerSpan =
                allowAdjacentBolster
                    ? (grooveHalfWidthMm + adjacentLipWidthMm * 2.4 + adjacentFalloffMm)
                    : (grooveHalfWidthMm + 0.8 * lipWidthMm + 4.0);
            return std::max(innerSpan, outerSpan);
        }
        return grooveHalfWidthMm + lipWidthMm * 3.2 + 4.0;
    }

    // Evaluate closed plate interior (d >= 0) or exterior groove/bolster (d < 0) given signed dist d
    double evaluatePlateFromSignedMm(double d, Pt2 pPx, bool useAdjBolster) const {
        if (d >= 0.0) {
            if (kind == "ashlar_masonry") {
                // 1) Mortar channel + 45-deg arris up to drafted margin, 2) drafted flat border,
                // 3) pitched bevel up to rusticated stone boss!
                const double dArris = grooveHalfWidthMm + 0.45 * lipWidthMm;
                const double draftLift = 0.48 * plateLiftMm;
                if (d <= dArris)
                    return -grooveDepthMm + (draftLift + grooveDepthMm) * quinticStep(d / dArris);
                const double dBossStart = dArris + marginWidthMm;
                if (d <= dBossStart)
                    return draftLift;
                const double pitchW = std::max(3.0, lipWidthMm);
                const double bossRise = quinticStep((d - dBossStart) / pitchW);
                const double pillow = domeCrownMm * quinticStep((d - dBossStart) / (2.5 * pitchW));
                return draftLift + (plateLiftMm - draftLift) * bossRise + pillow;
            }
            if (kind == "chamfer_panel" || kind == "timber_joinery") {
                // Crisp linear 45-degree joinery chamfer!
                const double dTop = grooveHalfWidthMm + std::max(1.5, lipWidthMm);
                if (d <= grooveHalfWidthMm * 0.5)
                    return -grooveDepthMm;
                const double t = std::clamp((d - 0.5 * grooveHalfWidthMm) /
                                                std::max(1.0, dTop - 0.5 * grooveHalfWidthMm),
                                            0.0, 1.0);
                return -grooveDepthMm + (plateLiftMm + grooveDepthMm) * t;
            }
            if (kind == "lap_course") {
                // Stepped overlap course: bottom edge (near bboxMaxY) projects proudly, tapering up
                // toward bboxMinY like roof tiles, clapboard siding, or lamellar armor lames!
                const double dPeak = grooveHalfWidthMm + 0.5 * lipWidthMm;
                const double edgeRise =
                    d <= dPeak ? quinticStep(d / dPeak) : 1.0;
                const double spanY = std::max(4.0, bboxMaxY - bboxMinY);
                const double vCourse = std::clamp((pPx.y - bboxMinY) / spanY, 0.0, 1.0);
                const double targetH =
                    std::lerp(0.18 * plateLiftMm, plateLiftMm + lipCrownMm, vCourse);
                return -grooveDepthMm + (targetH + grooveDepthMm) * edgeRise;
            }
            if (kind == "quilted_pad") {
                const double cushW = std::max(4.0, grooveHalfWidthMm + 2.0 * lipWidthMm);
                const double u = std::clamp(d / cushW, 0.0, 1.0);
                // Smooth parabolic-pillow rise (sin(pi/2 * u))
                const double s = std::sin(0.5 * std::numbers::pi * u);
                return -grooveDepthMm + (plateLiftMm + domeCrownMm + grooveDepthMm) * s;
            }
            // Default: scute_plate / armor_plate / scute_bolster
            const double dPeakIn = grooveHalfWidthMm + 0.55 * lipWidthMm;
            const double wSettleIn = std::max(1.5, 1.25 * lipWidthMm);
            if (d <= dPeakIn) {
                return -grooveDepthMm +
                       (plateLiftMm + lipCrownMm + grooveDepthMm) * quinticStep(d / dPeakIn);
            }
            const double settle = quinticStep((d - dPeakIn) / wSettleIn);
            const double dome = domeCrownMm * quinticStep((d - dPeakIn) / 26.0);
            return (plateLiftMm + lipCrownMm) - lipCrownMm * settle + dome;
        }

        // Exterior (d < 0)
        const double a = -d;
        if (!useAdjBolster) {
            const double wOut = grooveHalfWidthMm + 0.65 * lipWidthMm;
            if (a >= wOut)
                return 0.0;
            return -grooveDepthMm * (1.0 - quinticStep(a / wOut));
        }
        const double dPeakAdj = grooveHalfWidthMm + 0.55 * adjacentLipWidthMm;
        const double wSettleAdj = std::max(1.5, 1.15 * adjacentLipWidthMm);
        const double endPlateau = dPeakAdj + wSettleAdj;
        if (a <= dPeakAdj) {
            return -grooveDepthMm +
                   (adjacentLiftMm + adjacentLipCrownMm + grooveDepthMm) * quinticStep(a / dPeakAdj);
        }
        if (a <= endPlateau) {
            const double settle = quinticStep((a - dPeakAdj) / wSettleAdj);
            return (adjacentLiftMm + adjacentLipCrownMm) - adjacentLipCrownMm * settle;
        }
        const double fall = std::max(2.0, adjacentFalloffMm);
        if (a >= endPlateau + fall)
            return 0.0;
        return adjacentLiftMm * (1.0 - quinticStep((a - endPlateau) / fall));
    }

    // Evaluate open curve / fold / architectural molding in millimetres
    double evaluateOpenCurveMm(Pt2 pPx, double pxPerM) const {
        const size_t n = pointsPx.size();
        if (n < 2)
            return 0.0;
        std::vector<double> cumM(n, 0.0);
        for (size_t i = 1; i < n; ++i)
            cumM[i] = cumM[i - 1] + len2(pointsPx[i] - pointsPx[i - 1]) / pxPerM;
        const double totalMm = cumM.back() * 1000.0;

        double bestPx = std::numeric_limits<double>::infinity();
        double bestArcMm = 0.0;
        double bestSide = 1.0;
        for (size_t i = 0; i + 1 < n; ++i) {
            double segT = 0.0, side = 1.0;
            const double dPx =
                pointToSegmentDistSigned(pPx, pointsPx[i], pointsPx[i + 1], segT, side);
            if (dPx < bestPx) {
                bestPx = dPx;
                bestSide = side;
                bestArcMm = (cumM[i] + segT * (cumM[i + 1] - cumM[i])) * 1000.0;
            }
        }
        const double absMm = (bestPx / pxPerM) * 1000.0;
        const double signedMm = bestSide * absMm;
        const double taper = std::max(0.2, endTaperMm);
        const double endWeight =
            totalMm > 2.5 * taper
                ? (quinticStep(bestArcMm / taper) * quinticStep((totalMm - bestArcMm) / taper))
                : 1.0;
        if (endWeight <= 1e-5)
            return 0.0;

        if (kind == "cove_flute") {
            const double R = std::max(1.0, grooveHalfWidthMm);
            if (absMm >= R)
                return 0.0;
            const double u = absMm / R;
            return -grooveDepthMm * std::sqrt(std::max(0.0, 1.0 - u * u)) * endWeight;
        }
        if (kind == "v_carve") {
            const double W = std::max(0.8, grooveHalfWidthMm);
            if (absMm >= W)
                return 0.0;
            return -grooveDepthMm * (1.0 - absMm / W) * endWeight;
        }
        if (kind == "leather_welt") {
            // Central raised bead [0..wBead] flanked by twin stitch channels around 1.8*wBead
            const double wBead = std::max(1.2, 0.55 * grooveHalfWidthMm);
            const double wOuter = wBead + std::max(2.0, lipWidthMm);
            if (absMm >= wOuter)
                return 0.0;
            if (absMm <= wBead) {
                const double u = absMm / wBead;
                return (lipCrownMm * (1.0 - u * u) - grooveDepthMm * u * u) * endWeight;
            }
            return -grooveDepthMm * (1.0 - quinticStep((absMm - wBead) / (wOuter - wBead))) *
                   endWeight;
        }
        if (kind == "ogee_molding") {
            // Classical Cyma Recta architectural S-curve molding with upper cornice shelf & base quirk
            const double W = std::max(4.0, grooveHalfWidthMm + 1.5 * lipWidthMm);
            const double outerFade = W * 1.4;
            if (absMm >= W + outerFade)
                return 0.0;
            double h = 0.0;
            if (absMm <= W) {
                const double u = signedMm / W; // in [-1, +1]
                const double mid = 0.5 * (leftLipMm + rightLipMm);
                const double halfSpan = 0.5 * (leftLipMm - rightLipMm);
                // S-curve cyma inflection + crisp shadow quirk at u = +0.85
                h = mid - halfSpan * std::sin(0.5 * std::numbers::pi * u) -
                    grooveDepthMm * std::exp(-std::pow((u - 0.82) / 0.18, 2.0));
            } else {
                const double shelf = signedMm < 0.0 ? leftLipMm : rightLipMm;
                h = shelf * (1.0 - quinticStep((absMm - W) / outerFade));
            }
            return h * endWeight;
        }

        // cloth_fold or seam_channel (asymmetric or symmetric lip + undercut groove!)
        const double lipAmp = bestSide >= 0.0 ? rightLipMm : leftLipMm;
        const double widthScale =
            (kind == "cloth_fold" && bestSide >= 0.0) ? 1.45 : 0.85;
        const double dPeak = grooveHalfWidthMm + 0.55 * lipWidthMm * widthScale;
        const double wFall = std::max(2.5, 2.1 * lipWidthMm * widthScale);
        double h = 0.0;
        if (absMm <= dPeak) {
            h = -grooveDepthMm + (lipAmp + grooveDepthMm) * quinticStep(absMm / dPeak);
        } else if (absMm < dPeak + wFall) {
            h = lipAmp * (1.0 - quinticStep((absMm - dPeak) / wFall));
        }
        return h * endWeight;
    }
};

void validateProvenance(const std::string& prov, const std::string& id) {
    if (prov == "estimated" || prov == "estimated_depth") {
        throw std::invalid_argument(
            "Contour '" + id +
            "' cannot derive metric millimeter cross-section depth from estimated_depth; use "
            "design_prior or calibrated_view.");
    }
}

std::vector<ReliefContour> parseContours(const J& guide, const fs::path& dir) {
    std::vector<ReliefContour> out;
    if (!guide.contains("contours") || !guide.at("contours").is_array() ||
        guide.at("contours").empty())
        throw std::invalid_argument("reference-relief guide requires a non-empty contours array");

    std::map<std::string, J> loadedBoards;
    for (const auto& c : guide.at("contours")) {
        ReliefContour rc;
        rc.id = c.value("id", "contour_" + std::to_string(out.size()));
        rc.kind = c.value("preset", c.value("kind", "scute_plate"));
        rc.viewId = c.value("view", "rear");
        rc.provenance = c.value("provenance", "design_prior");
        validateProvenance(rc.provenance, rc.id);
        rc.applyKindPresetDefaults();

        J rawPts;
        if (c.contains("polygon_px"))
            rawPts = c.at("polygon_px");
        else if (c.contains("points_px"))
            rawPts = c.at("points_px");
        else if (c.contains("board_path") && c.contains("mark_id")) {
            const fs::path bp = (dir / c.at("board_path").get<std::string>()).lexically_normal();
            if (!loadedBoards.contains(bp.string())) {
                std::ifstream in(bp);
                if (!in)
                    throw std::runtime_error("Cannot open reference board: " + bp.string());
                loadedBoards[bp.string()] = J::parse(in);
            }
            const std::string mid = c.at("mark_id").get<std::string>();
            for (const auto& m : loadedBoards.at(bp.string()).at("marks")) {
                if (m.at("id") == mid) {
                    rawPts = m.at("points");
                    break;
                }
            }
            if (rawPts.is_null())
                throw std::invalid_argument("Mark not found in board: " + mid);
        } else {
            throw std::invalid_argument("Contour '" + rc.id +
                                        "' requires polygon_px, points_px, or board_path+mark_id");
        }

        for (const auto& pt : rawPts)
            rc.pointsPx.push_back({pt[0].get<double>(), pt[1].get<double>()});
        if (rc.isClosedPlate() && rc.pointsPx.size() < 3)
            throw std::invalid_argument("Closed plate contour requires >= 3 points: " + rc.id);
        if (!rc.isClosedPlate() && rc.pointsPx.size() < 2)
            throw std::invalid_argument("Open relief contour requires >= 2 points: " + rc.id);

        if (c.contains("profile")) {
            const auto& pr = c.at("profile");
            if (pr.contains("provenance")) {
                rc.provenance = pr.at("provenance").get<std::string>();
                validateProvenance(rc.provenance, rc.id);
            }
            if (pr.contains("preset")) {
                rc.kind = pr.at("preset").get<std::string>();
                rc.applyKindPresetDefaults();
            }
            rc.grooveDepthMm = pr.value("groove_depth_mm", rc.grooveDepthMm);
            rc.grooveHalfWidthMm = pr.value("groove_half_width_mm", rc.grooveHalfWidthMm);
            rc.plateLiftMm = pr.value("plate_lift_mm", rc.plateLiftMm);
            rc.lipCrownMm = pr.value("lip_crown_mm", rc.lipCrownMm);
            rc.lipWidthMm = pr.value("lip_width_mm", rc.lipWidthMm);
            rc.domeCrownMm = pr.value("dome_crown_mm", rc.domeCrownMm);
            rc.marginWidthMm = pr.value("margin_width_mm", rc.marginWidthMm);
            rc.cornerFilletMm = pr.value("corner_fillet_mm", rc.cornerFilletMm);
            rc.adjacentLiftMm = rc.plateLiftMm;
            rc.adjacentLipCrownMm = rc.lipCrownMm;
            rc.adjacentLipWidthMm = rc.lipWidthMm;

            if (pr.contains("adjacent_bolster")) {
                const auto& ab = pr.at("adjacent_bolster");
                if (ab.is_boolean()) {
                    rc.adjacentMode =
                        ab.get<bool>() ? AdjacentMode::Enabled : AdjacentMode::Disabled;
                } else if (ab.is_string() && ab.get<std::string>() == "auto") {
                    rc.adjacentMode = AdjacentMode::Auto;
                } else if (ab.is_object()) {
                    rc.adjacentMode = ab.value("enabled", true) ? AdjacentMode::Enabled
                                                                : AdjacentMode::Disabled;
                    rc.adjacentLiftMm = ab.value("lift_mm", rc.plateLiftMm);
                    rc.adjacentLipCrownMm = ab.value("lip_crown_mm", rc.lipCrownMm);
                    rc.adjacentLipWidthMm = ab.value("lip_width_mm", rc.lipWidthMm);
                    rc.adjacentFalloffMm = ab.value("falloff_mm", rc.adjacentFalloffMm);
                }
            }
            rc.leftLipMm = pr.value("left_lip_mm", rc.leftLipMm);
            rc.rightLipMm = pr.value("right_lip_mm", rc.rightLipMm);
            rc.endTaperMm = pr.value("end_taper_mm", rc.endTaperMm);
        }
        rc.computeBBox();
        out.push_back(std::move(rc));
    }
    return out;
}

struct OrthoDepthMap {
    int x0{}, y0{}, gw{}, gh{};
    double binPx{1.5};
    std::vector<float> maxDepth;

    void build(const Mesh& m, const OrthoView& view, double binSizePx = 1.5) {
        binPx = binSizePx;
        if (m.positions.empty() || m.triangles.empty()) {
            gw = gh = 0;
            return;
        }
        double minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
        std::vector<Pt2> proj(m.positions.size());
        std::vector<float> dep(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            proj[i] = view.project(m.positions[i]);
            dep[i] = float(view.depthTowardCamera(m.positions[i]));
            minX = std::min(minX, proj[i].x);
            minY = std::min(minY, proj[i].y);
            maxX = std::max(maxX, proj[i].x);
            maxY = std::max(maxY, proj[i].y);
        }
        x0 = int(std::floor(minX / binPx)) - 2;
        y0 = int(std::floor(minY / binPx)) - 2;
        const int x1 = int(std::ceil(maxX / binPx)) + 2;
        const int y1 = int(std::ceil(maxY / binPx)) + 2;
        gw = std::max(1, x1 - x0 + 1);
        gh = std::max(1, y1 - y0 + 1);
        if (size_t(gw) * size_t(gh) > 16000000ull) {
            gw = gh = 0;
            return;
        }
        maxDepth.assign(size_t(gw) * gh, -std::numeric_limits<float>::infinity());

        for (size_t f = 0; f + 2 < m.triangles.size(); f += 3) {
            const uint32_t i0 = m.triangles[f], i1 = m.triangles[f + 1], i2 = m.triangles[f + 2];
            const Pt2 a{proj[i0].x / binPx - x0, proj[i0].y / binPx - y0};
            const Pt2 b{proj[i1].x / binPx - x0, proj[i1].y / binPx - y0};
            const Pt2 c{proj[i2].x / binPx - x0, proj[i2].y / binPx - y0};
            const int bx0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
            const int bx1 = std::min(gw - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
            const int by0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y}))));
            const int by1 = std::min(gh - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
            const double den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
            if (std::abs(den) < 1e-10)
                continue;
            for (int gy = by0; gy <= by1; ++gy) {
                for (int gx = bx0; gx <= bx1; ++gx) {
                    const double px = gx + 0.5, py = gy + 0.5;
                    const double w0 = ((b.y - c.y) * (px - c.x) + (c.x - b.x) * (py - c.y)) / den;
                    const double w1 = ((c.y - a.y) * (px - c.x) + (a.x - c.x) * (py - c.y)) / den;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 >= -0.08 && w1 >= -0.08 && w2 >= -0.08) {
                        const float z = float(w0 * dep[i0] + w1 * dep[i1] + w2 * dep[i2]);
                        float& cell = maxDepth[size_t(gy) * gw + gx];
                        cell = std::max(cell, z);
                    }
                }
            }
        }
    }

    float queryMaxNeighborhood(Pt2 pPx, int radiusCells = 1) const {
        if (gw <= 0 || gh <= 0)
            return -std::numeric_limits<float>::infinity();
        const int cx = int(std::floor(pPx.x / binPx)) - x0;
        const int cy = int(std::floor(pPx.y / binPx)) - y0;
        float best = -std::numeric_limits<float>::infinity();
        for (int dy = -radiusCells; dy <= radiusCells; ++dy) {
            const int yy = cy + dy;
            if (yy < 0 || yy >= gh)
                continue;
            for (int dx = -radiusCells; dx <= radiusCells; ++dx) {
                const int xx = cx + dx;
                if (xx < 0 || xx >= gw)
                    continue;
                best = std::max(best, maxDepth[size_t(yy) * gw + xx]);
            }
        }
        return best;
    }
};

using PosKey = std::tuple<int64_t, int64_t, int64_t>;
PosKey weldKey(Vec3 p) {
    return {int64_t(std::llround(p.x * 1e7)), int64_t(std::llround(p.y * 1e7)),
            int64_t(std::llround(p.z * 1e7))};
}

struct MultiAttr {
    size_t width{};
    std::vector<float> values;
};

// Crack-free adaptive corridor & flat-wall subdivision (handles both dense character meshes AND
// 12-triangle 4m architectural walls via 2D segment-to-corridor intersection up to 10 passes!).
size_t subdivideReliefCorridor(Mesh& mesh, std::map<std::string, MultiAttr>& attrs,
                               const std::map<std::string, OrthoView>& views,
                               const std::vector<ReliefContour>& contours, double maxEdgeMm,
                               size_t maxAddedVertices = 200000) {
    if (!(maxEdgeMm > 0.2) || mesh.triangles.empty())
        return 0;
    const double maxEdgeM = maxEdgeMm * 0.001;
    const size_t initialVerts = mesh.positions.size();
    size_t totalSplits = 0;

    // Count closed plates per view to determine adjacentBolster span
    std::map<std::string, size_t> platesPerView;
    for (const auto& rc : contours)
        if (rc.isClosedPlate())
            platesPerView[rc.viewId]++;

    for (int pass = 0; pass < 10; ++pass) {
        if (mesh.positions.size() - initialVerts >= maxAddedVertices)
            break;

        std::map<PosKey, size_t> posToWeld;
        std::vector<size_t> vertWeld(mesh.positions.size());
        for (size_t i = 0; i < mesh.positions.size(); ++i) {
            auto [it, ins] = posToWeld.emplace(weldKey(mesh.positions[i]), posToWeld.size());
            (void)ins;
            vertWeld[i] = it->second;
        }

        std::map<std::string, OrthoDepthMap> selfFront;
        for (const auto& [vid, vw] : views)
            selfFront[vid].build(mesh, vw, 2.0);

        auto edgeCrossesCorridor = [&](Vec3 pa, Vec3 pb, Vec3 faceNorm) {
            for (const auto& rc : contours) {
                const auto& vw = views.at(rc.viewId);
                if (dot3(faceNorm, vw.toward) < 0.04)
                    continue;
                const Pt2 aPx = vw.project(pa), bPx = vw.project(pb);
                const Pt2 midPx = (aPx + bPx) * 0.5;
                const float frontD = selfFront.at(rc.viewId).queryMaxNeighborhood(midPx, 1);
                const double midDepth = vw.depthTowardCamera(mul3(add3(pa, pb), 0.5));
                if (std::isfinite(frontD) && (frontD - midDepth) > 0.018)
                    continue;

                const bool useAdj = rc.adjacentMode == AdjacentMode::Enabled ||
                                    (rc.adjacentMode == AdjacentMode::Auto &&
                                     platesPerView[rc.viewId] <= 1);
                const double corrPx = rc.activeCorridorMm(useAdj) * 0.001 * vw.pxPerM;

                // Fast AABB cull, then exact 2D segment-to-segment corridor test so flat stone/panel
                // interiors never waste triangles while every mortar/margin/molding refines cleanly!
                if (!segmentIntersectsBox2D(aPx, bPx, rc.bboxMinX - corrPx, rc.bboxMinY - corrPx,
                                            rc.bboxMaxX + corrPx, rc.bboxMaxY + corrPx))
                    continue;

                const size_t nPts = rc.pointsPx.size();
                const size_t segCount = rc.isClosedPlate() ? nPts : (nPts - 1);
                const Pt2 u = bPx - aPx;
                for (size_t k = 0; k < segCount; ++k) {
                    const Pt2 cPx = rc.pointsPx[k];
                    const Pt2 dPx = rc.pointsPx[(k + 1) % nPts];
                    const Pt2 v = dPx - cPx;
                    const double det = u.x * v.y - u.y * v.x;
                    if (std::abs(det) > 1e-12) {
                        const Pt2 ac = cPx - aPx;
                        const double s = (ac.x * v.y - ac.y * v.x) / det;
                        const double t = (ac.x * u.y - ac.y * u.x) / det;
                        if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)
                            return true;
                    }
                    double dummyS = 0.0, dummySide = 1.0;
                    if (pointToSegmentDistSigned(aPx, cPx, dPx, dummyS, dummySide) <= corrPx ||
                        pointToSegmentDistSigned(bPx, cPx, dPx, dummyS, dummySide) <= corrPx ||
                        pointToSegmentDistSigned(cPx, aPx, bPx, dummyS, dummySide) <= corrPx ||
                        pointToSegmentDistSigned(dPx, aPx, bPx, dummyS, dummySide) <= corrPx)
                        return true;
                }
            }
            return false;
        };

        using WeldEdge = std::pair<size_t, size_t>;
        std::set<WeldEdge> flaggedWeldEdges;
        for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
            const uint32_t tri[3] = {mesh.triangles[f], mesh.triangles[f + 1],
                                     mesh.triangles[f + 2]};
            const Vec3 fn = norm3(cross3(sub3(mesh.positions[tri[1]], mesh.positions[tri[0]]),
                                         sub3(mesh.positions[tri[2]], mesh.positions[tri[0]])));
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = tri[e], v = tri[(e + 1) % 3];
                const double edgeLen = len3(sub3(mesh.positions[v], mesh.positions[u]));
                if (edgeLen <= maxEdgeM)
                    continue;
                if (edgeCrossesCorridor(mesh.positions[u], mesh.positions[v], fn))
                    flaggedWeldEdges.insert(std::minmax(vertWeld[u], vertWeld[v]));
            }
        }
        if (flaggedWeldEdges.empty())
            break;
        totalSplits += flaggedWeldEdges.size();

        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midVertCache;
        auto getMidpointVertex = [&](uint32_t u, uint32_t v) -> uint32_t {
            const auto key = std::minmax(u, v);
            if (auto it = midVertCache.find(key); it != midVertCache.end())
                return it->second;
            const uint32_t idx = uint32_t(mesh.positions.size());
            mesh.positions.push_back(mul3(add3(mesh.positions[u], mesh.positions[v]), 0.5));
            for (auto& [aname, att] : attrs) {
                const size_t w = att.width;
                for (size_t c = 0; c < w; ++c)
                    att.values.push_back(0.5f * (att.values[u * w + c] + att.values[v * w + c]));
                if (aname == "NORMAL") {
                    const Vec3 n = norm3({att.values[idx * w + 0], att.values[idx * w + 1],
                                          att.values[idx * w + 2]});
                    att.values[idx * w + 0] = float(n.x);
                    att.values[idx * w + 1] = float(n.y);
                    att.values[idx * w + 2] = float(n.z);
                } else if (aname == "TANGENT" && w == 4) {
                    const Vec3 t = norm3({att.values[idx * w + 0], att.values[idx * w + 1],
                                          att.values[idx * w + 2]},
                                         {1.0, 0.0, 0.0});
                    att.values[idx * w + 0] = float(t.x);
                    att.values[idx * w + 1] = float(t.y);
                    att.values[idx * w + 2] = float(t.z);
                    att.values[idx * w + 3] = att.values[u * w + 3] < 0.f ? -1.f : 1.f;
                }
            }
            midVertCache[key] = idx;
            return idx;
        };

        std::vector<uint32_t> nextTris;
        nextTris.reserve(mesh.triangles.size() * 2);
        std::vector<std::string> nextMats;
        const bool hasMats = mesh.faceMaterials.size() == mesh.triangles.size() / 3;
        auto pushTri = [&](uint32_t a, uint32_t b, uint32_t c, const std::string& mat) {
            nextTris.push_back(a);
            nextTris.push_back(b);
            nextTris.push_back(c);
            if (hasMats)
                nextMats.push_back(mat);
        };

        for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
            uint32_t v0 = mesh.triangles[f], v1 = mesh.triangles[f + 1], v2 = mesh.triangles[f + 2];
            const std::string mat = hasMats ? mesh.faceMaterials[f / 3] : "default";
            const bool s01 = flaggedWeldEdges.contains(std::minmax(vertWeld[v0], vertWeld[v1]));
            const bool s12 = flaggedWeldEdges.contains(std::minmax(vertWeld[v1], vertWeld[v2]));
            const bool s20 = flaggedWeldEdges.contains(std::minmax(vertWeld[v2], vertWeld[v0]));
            const int sc = int(s01) + int(s12) + int(s20);

            if (sc == 0) {
                pushTri(v0, v1, v2, mat);
            } else if (sc == 3) {
                const uint32_t m01 = getMidpointVertex(v0, v1);
                const uint32_t m12 = getMidpointVertex(v1, v2);
                const uint32_t m20 = getMidpointVertex(v2, v0);
                pushTri(v0, m01, m20, mat);
                pushTri(m01, v1, m12, mat);
                pushTri(m20, m12, v2, mat);
                pushTri(m01, m12, m20, mat);
            } else if (sc == 1) {
                uint32_t a = v0, b = v1, c = v2;
                if (s12) {
                    a = v1;
                    b = v2;
                    c = v0;
                } else if (s20) {
                    a = v2;
                    b = v0;
                    c = v1;
                }
                const uint32_t mab = getMidpointVertex(a, b);
                pushTri(a, mab, c, mat);
                pushTri(mab, b, c, mat);
            } else {
                uint32_t a = v0, b = v1, c = v2;
                if (!s01) {
                    a = v1;
                    b = v2;
                    c = v0;
                } else if (!s12) {
                    a = v2;
                    b = v0;
                    c = v1;
                }
                const uint32_t mab = getMidpointVertex(a, b);
                const uint32_t mbc = getMidpointVertex(b, c);
                pushTri(mab, b, mbc, mat);
                if (len3(sub3(mesh.positions[a], mesh.positions[mbc])) <=
                    len3(sub3(mesh.positions[c], mesh.positions[mab]))) {
                    pushTri(a, mab, mbc, mat);
                    pushTri(a, mbc, c, mat);
                } else {
                    pushTri(a, mab, c, mat);
                    pushTri(mab, mbc, c, mat);
                }
            }
        }
        mesh.triangles = std::move(nextTris);
        if (hasMats) {
            mesh.faceMaterials = std::move(nextMats);
            mesh.faceIDs.resize(mesh.faceMaterials.size());
            std::iota(mesh.faceIDs.begin(), mesh.faceIDs.end(), 0u);
            mesh.cutFaces.assign(mesh.faceMaterials.size(), 0);
        }
    }
    return totalSplits;
}

#ifdef __APPLE__
bool loadGrayscalePNG(const fs::path& p, std::vector<float>& lum, int& w, int& h) {
    if (!fs::exists(p))
        return false;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(p.c_str()), p.string().size(), false);
    if (!url)
        return false;
    CGImageSourceRef src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src)
        return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img)
        return false;
    w = int(CGImageGetWidth(img));
    h = int(CGImageGetHeight(img));
    std::vector<uint8_t> rgba(size_t(w) * h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), w, h, 8, size_t(w) * 4, cs,
        CGBitmapInfo(kCGImageAlphaPremultipliedLast) | CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(img);
        return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    lum.resize(size_t(w) * h);
    for (size_t i = 0; i < lum.size(); ++i)
        lum[i] = 0.2126f * rgba[4 * i] + 0.7152f * rgba[4 * i + 1] + 0.0722f * rgba[4 * i + 2];
    return true;
}
#endif

J samplePhotometricLipEvidence(const ReliefContour& rc, const OrthoView& vw, const fs::path& dir) {
#ifdef __APPLE__
    const std::string relPath = !vw.clayImage.empty() ? vw.clayImage : vw.refImage;
    if (relPath.empty())
        return {{"available", false}};
    std::vector<float> lum;
    int iw = 0, ih = 0;
    const fs::path imgPath = (dir / relPath).lexically_normal();
    if (!loadGrayscalePNG(imgPath, lum, iw, ih))
        return {{"available", false}};

    auto sampleAt = [&](Pt2 p) -> float {
        const int x = std::clamp(int(std::lround(p.x)), 0, iw - 1);
        const int y = std::clamp(int(std::lround(p.y)), 0, ih - 1);
        return lum[size_t(y) * iw + x];
    };

    double troughSum = 0.0, flankBrightSum = 0.0, flankOppSum = 0.0;
    size_t count = 0;
    const size_t n = rc.pointsPx.size();
    const size_t segCount = rc.isClosedPlate() ? n : (n - 1);
    for (size_t i = 0; i < segCount; ++i) {
        const Pt2 a = rc.pointsPx[i], b = rc.pointsPx[(i + 1) % n];
        const double segLen = len2(b - a);
        if (segLen < 4.0)
            continue;
        const Pt2 tang = (b - a) * (1.0 / segLen);
        const Pt2 perp{-tang.y, tang.x};
        const Pt2 mid = (a + b) * 0.5;
        float minGroove = 255.f;
        for (int d = -2; d <= 2; ++d)
            minGroove = std::min(minGroove, sampleAt(mid + perp * double(d)));
        float posPeak = 0.f, negPeak = 0.f;
        for (int d = 3; d <= 8; ++d) {
            posPeak = std::max(posPeak, sampleAt(mid + perp * double(d)));
            negPeak = std::max(negPeak, sampleAt(mid - perp * double(d)));
        }
        troughSum += minGroove;
        flankBrightSum += std::max(posPeak, negPeak);
        flankOppSum += std::min(posPeak, negPeak);
        ++count;
    }
    if (count == 0)
        return {{"available", false}};
    const double troughMean = troughSum / double(count);
    const double brightMean = flankBrightSum / double(count);
    const double oppMean = flankOppSum / double(count);
    return {{"available", true},
            {"source_pass", !vw.clayImage.empty() ? "decomposed_clay" : "reference_rgb"},
            {"image", imgPath.string()},
            {"sampled_segments", count},
            {"groove_trough_luminance", troughMean},
            {"bright_lip_luminance", brightMean},
            {"opposing_lip_luminance", oppMean},
            {"lip_to_groove_contrast", brightMean - troughMean},
            {"supports_beveled_channel", (brightMean - troughMean) >= 12.0}};
#else
    (void)rc;
    (void)vw;
    (void)dir;
    return {{"available", false}};
#endif
}

Vec3 transportShadingVec(Vec3 val, Vec3 before, Vec3 after) {
    const Vec3 a = norm3(before, {0, 0, 0}), b = norm3(after, {0, 0, 0});
    if (len3(a) < 0.1 || len3(b) < 0.1)
        return val;
    Vec3 axis = cross3(a, b);
    const double cosA = std::clamp(dot3(a, b), -1.0, 1.0);
    if (cosA < -0.999999) {
        axis = norm3(cross3(a, std::abs(a.x) < 0.8 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
        return sub3(mul3(axis, 2.0 * dot3(axis, val)), val);
    }
    return add3(add3(val, cross3(axis, val)),
                mul3(cross3(axis, cross3(axis, val)), 1.0 / (1.0 + cosA)));
}

void sculptReliefCore(Mesh& mesh, std::map<std::string, MultiAttr>& attrs, const J& guide,
                      const fs::path& dir, const Mesh* foregroundOccluders,
                      const Mesh* backingCollider, J* outDiagnostics) {
    std::map<std::string, OrthoView> views;
    if (guide.contains("views")) {
        const auto& vNode = guide.at("views");
        if (vNode.is_array()) {
            for (const auto& v : vNode) {
                OrthoView ov = OrthoView::fromJSON(v);
                views[ov.id] = ov;
            }
        } else if (vNode.is_object()) {
            for (const auto& [k, v] : vNode.items()) {
                J copy = v;
                copy["id"] = k;
                views[k] = OrthoView::fromJSON(copy);
            }
        }
    } else if (guide.contains("camera")) {
        OrthoView ov = OrthoView::fromJSON(guide);
        views[ov.id] = ov;
    }
    if (views.empty())
        throw std::invalid_argument("reference-relief guide requires at least one calibrated view");

    const auto contours = parseContours(guide, dir);
    std::map<std::string, std::vector<const ReliefContour*>> platesByView, curvesByView;
    for (const auto& rc : contours) {
        if (!views.contains(rc.viewId))
            throw std::invalid_argument("Unknown view '" + rc.viewId + "' in contour " + rc.id);
        if (rc.isClosedPlate())
            platesByView[rc.viewId].push_back(&rc);
        else
            curvesByView[rc.viewId].push_back(&rc);
    }

    const double maxEdgeMm = guide.value("subdivide_max_edge_mm", 3.0);
    const size_t maxAddedVerts = guide.value("max_added_vertices", size_t(220000));
    const size_t splitCount =
        subdivideReliefCorridor(mesh, attrs, views, contours, maxEdgeMm, maxAddedVerts);

    // Welded vertex table: coincident UV/face-seam vertices move identically (0 cracks!)
    std::map<PosKey, size_t> posToWeld;
    std::vector<size_t> vertWeld(mesh.positions.size());
    std::vector<Vec3> weldPos;
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        auto [it, ins] = posToWeld.emplace(weldKey(mesh.positions[i]), weldPos.size());
        if (ins)
            weldPos.push_back(mesh.positions[i]);
        vertWeld[i] = it->second;
    }
    const size_t nw = weldPos.size();

    std::vector<Vec3> weldNormBefore(nw, {0.0, 0.0, 0.0});
    std::vector<std::vector<size_t>> weldAdj(nw);
    // For planar architectural walls with sharp 90-deg box corners, compute per-view face-weighted
    // alignment too so box corner vertices on a front wall don't get tilted 45-deg into the side wall!
    std::map<std::string, std::vector<double>> weldViewFaceCos;
    for (const auto& [vid, _] : views)
        weldViewFaceCos[vid].assign(nw, -1.0);

    for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
        const size_t wa = vertWeld[mesh.triangles[f]];
        const size_t wb = vertWeld[mesh.triangles[f + 1]];
        const size_t wc = vertWeld[mesh.triangles[f + 2]];
        const Vec3 rawFn = cross3(sub3(weldPos[wb], weldPos[wa]), sub3(weldPos[wc], weldPos[wa]));
        const Vec3 unitFn = norm3(rawFn);
        weldNormBefore[wa] = add3(weldNormBefore[wa], rawFn);
        weldNormBefore[wb] = add3(weldNormBefore[wb], rawFn);
        weldNormBefore[wc] = add3(weldNormBefore[wc], rawFn);
        weldAdj[wa].insert(weldAdj[wa].end(), {wb, wc});
        weldAdj[wb].insert(weldAdj[wb].end(), {wa, wc});
        weldAdj[wc].insert(weldAdj[wc].end(), {wa, wb});
        for (const auto& [vid, vw] : views) {
            const double cf = dot3(unitFn, vw.toward);
            weldViewFaceCos[vid][wa] = std::max(weldViewFaceCos[vid][wa], cf);
            weldViewFaceCos[vid][wb] = std::max(weldViewFaceCos[vid][wb], cf);
            weldViewFaceCos[vid][wc] = std::max(weldViewFaceCos[vid][wc], cf);
        }
    }
    for (auto& wn : weldNormBefore)
        wn = norm3(wn);

    std::vector<Vec3> smoothDirNorm = weldNormBefore;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<Vec3> next = smoothDirNorm;
        for (size_t w = 0; w < nw; ++w) {
            Vec3 acc = mul3(smoothDirNorm[w], 2.0);
            for (size_t nb : weldAdj[w])
                acc = add3(acc, smoothDirNorm[nb]);
            next[w] = norm3(acc, smoothDirNorm[w]);
        }
        smoothDirNorm.swap(next);
    }

    std::map<std::string, OrthoDepthMap> selfDepth, occDepth, backDepth;
    for (const auto& [vid, vw] : views) {
        selfDepth[vid].build(mesh, vw, 1.5);
        if (foregroundOccluders && !foregroundOccluders->triangles.empty())
            occDepth[vid].build(*foregroundOccluders, vw, 2.0);
        if (backingCollider && !backingCollider->triangles.empty())
            backDepth[vid].build(*backingCollider, vw, 2.0);
    }

    const double maxFrontLayerM = guide.value("max_front_layer_mm", 12.0) * 0.001;
    const double occClearanceM = guide.value("occluder_clearance_mm", 2.0) * 0.001;
    const double backClearanceM = guide.value("backing_clearance_mm", 1.8) * 0.001;
    const double cameraAxisBlend = std::clamp(guide.value("camera_axis_blend", 0.45), 0.0, 1.0);
    const int smoothPasses = std::clamp(guide.value("smooth_passes", 1), 0, 4);

    std::vector<Vec3> weldDisp(nw, {0.0, 0.0, 0.0});
    size_t movedWeldedVerts = 0;
    double maxOutwardMm = 0.0, maxInwardMm = 0.0;

    for (size_t w = 0; w < nw; ++w) {
        const Vec3 p = weldPos[w];
        const Vec3 sn = smoothDirNorm[w];
        Vec3 totalDelta{0.0, 0.0, 0.0};

        for (const auto& [vid, vw] : views) {
            const double cosFace = std::max(dot3(sn, vw.toward), weldViewFaceCos.at(vid)[w]);
            if (cosFace <= 0.04)
                continue;
            const Pt2 px = vw.project(p);
            const double myDepth = vw.depthTowardCamera(p);
            const float frontD = selfDepth.at(vid).queryMaxNeighborhood(px, 1);
            const double behindFrontM =
                std::isfinite(frontD) ? std::max(0.0, frontD - myDepth) : 0.0;
            if (behindFrontM >= maxFrontLayerM * 1.8)
                continue;

            const double wFace = quinticStep((cosFace - 0.04) / 0.30) *
                                 (1.0 - quinticStep((behindFrontM - 0.5 * maxFrontLayerM) /
                                                    std::max(0.002, maxFrontLayerM)));
            if (wFace <= 1e-5)
                continue;

            double viewHMm = 0.0;

            // 1. Evaluate Tiled Closed Plates via Voronoi / max-signed-distance partition so
            //    neighboring scutes, ashlar masonry stones, or timber panels NEVER double-stack!
            if (auto pit = platesByView.find(vid); pit != platesByView.end() && !pit->second.empty()) {
                const auto& plates = pit->second;
                const bool multiPlate = plates.size() >= 2;
                const ReliefContour* bestPlate = nullptr;
                double bestSignedMm = -std::numeric_limits<double>::infinity();

                for (const ReliefContour* rc : plates) {
                    const bool useAdj =
                        rc->adjacentMode == AdjacentMode::Enabled ||
                        (rc->adjacentMode == AdjacentMode::Auto && !multiPlate);
                    const double corrPx = rc->activeCorridorMm(useAdj) * 0.001 * vw.pxPerM;
                    if (px.x < rc->bboxMinX - corrPx || px.x > rc->bboxMaxX + corrPx ||
                        px.y < rc->bboxMinY - corrPx || px.y > rc->bboxMaxY + corrPx)
                        continue;
                    const double dMm =
                        signedDistToPolygonMm(px, rc->pointsPx, vw.pxPerM, rc->cornerFilletMm);
                    if (dMm > bestSignedMm) {
                        bestSignedMm = dMm;
                        bestPlate = rc;
                    }
                }
                if (bestPlate && std::isfinite(bestSignedMm)) {
                    const bool useAdj =
                        bestPlate->adjacentMode == AdjacentMode::Enabled ||
                        (bestPlate->adjacentMode == AdjacentMode::Auto && !multiPlate);
                    viewHMm += bestPlate->evaluatePlateFromSignedMm(bestSignedMm, px, useAdj);
                }
            }

            // 2. Evaluate Open Curves (cloth folds, ogee moldings, flutes, V-carvings, welts)
            if (auto cit = curvesByView.find(vid); cit != curvesByView.end()) {
                for (const ReliefContour* rc : cit->second) {
                    const double corrPx = rc->activeCorridorMm(false) * 0.001 * vw.pxPerM;
                    if (px.x < rc->bboxMinX - corrPx || px.x > rc->bboxMaxX + corrPx ||
                        px.y < rc->bboxMinY - corrPx || px.y > rc->bboxMaxY + corrPx)
                        continue;
                    viewHMm += rc->evaluateOpenCurveMm(px, vw.pxPerM);
                }
            }

            double hMm = viewHMm * wFace;
            if (std::abs(hMm) <= 1e-5)
                continue;

            // Foreground mounted-gear / column occlusion cliff mask
            if (hMm > 0.0 && occDepth.contains(vid)) {
                const float occD = occDepth.at(vid).queryMaxNeighborhood(px, 2);
                if (std::isfinite(occD) && occD > myDepth + 0.0025) {
                    const double gapM = occD - myDepth;
                    if (gapM < 0.055) {
                        const double allowMm = std::max(0.0, (gapM - occClearanceM) * 1000.0);
                        hMm = std::min(hMm, allowMm);
                    } else {
                        // Deep occlusion cliff (> 5.5 cm foreground occluder in --mesh auto): don't
                        // stamp front-view facade details onto hidden surfaces far behind an occluder
                        hMm = 0.0;
                    }
                }
            }

            if (hMm < 0.0 && backDepth.contains(vid)) {
                const float bD = backDepth.at(vid).queryMaxNeighborhood(px, 1);
                if (std::isfinite(bD) && bD < myDepth + 0.002) {
                    const double maxRecessM = std::max(0.0, (myDepth - bD) - backClearanceM);
                    hMm = std::max(hMm, -maxRecessM * 1000.0);
                }
            }

            maxOutwardMm = std::max(maxOutwardMm, hMm);
            maxInwardMm = std::max(maxInwardMm, -hMm);
            // On planar architectural walls where face aligns strongly with view, displace purely
            // along vw.toward so box edges never bow sideways!
            const double axisW = weldViewFaceCos.at(vid)[w] > 0.92 ? 1.0 : cameraAxisBlend;
            const Vec3 dispDir =
                norm3(add3(mul3(sn, 1.0 - axisW), mul3(vw.toward, axisW)), vw.toward);
            totalDelta = add3(totalDelta, mul3(dispDir, hMm * 0.001));
        }

        if (len3(totalDelta) > 1e-7) {
            weldDisp[w] = totalDelta;
            ++movedWeldedVerts;
        }
    }

    for (int pass = 0; pass < smoothPasses; ++pass) {
        std::vector<Vec3> nextDisp = weldDisp;
        for (size_t w = 0; w < nw; ++w) {
            if (weldAdj[w].empty() || len3(weldDisp[w]) <= 1e-8)
                continue;
            Vec3 acc = mul3(weldDisp[w], 5.0);
            double wSum = 5.0;
            for (size_t nb : weldAdj[w]) {
                acc = add3(acc, weldDisp[nb]);
                wSum += 1.0;
            }
            nextDisp[w] = mul3(acc, 1.0 / wSum);
        }
        weldDisp.swap(nextDisp);
    }

    for (size_t i = 0; i < mesh.positions.size(); ++i)
        mesh.positions[i] = add3(mesh.positions[i], weldDisp[vertWeld[i]]);

    std::vector<Vec3> weldNormAfter(nw, {0.0, 0.0, 0.0});
    for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
        const size_t wa = vertWeld[mesh.triangles[f]];
        const size_t wb = vertWeld[mesh.triangles[f + 1]];
        const size_t wc = vertWeld[mesh.triangles[f + 2]];
        const Vec3 fn = cross3(
            sub3(mesh.positions[mesh.triangles[f + 1]], mesh.positions[mesh.triangles[f]]),
            sub3(mesh.positions[mesh.triangles[f + 2]], mesh.positions[mesh.triangles[f]]));
        weldNormAfter[wa] = add3(weldNormAfter[wa], fn);
        weldNormAfter[wb] = add3(weldNormAfter[wb], fn);
        weldNormAfter[wc] = add3(weldNormAfter[wc], fn);
    }
    for (auto& wn : weldNormAfter)
        wn = norm3(wn);

    if (auto it = attrs.find("NORMAL"); it != attrs.end() && it->second.width >= 3) {
        auto& na = it->second;
        for (size_t i = 0; i < mesh.positions.size(); ++i) {
            const size_t w = vertWeld[i];
            if (len3(weldDisp[w]) > 1e-7) {
                na.values[i * na.width + 0] = float(weldNormAfter[w].x);
                na.values[i * na.width + 1] = float(weldNormAfter[w].y);
                na.values[i * na.width + 2] = float(weldNormAfter[w].z);
            }
        }
    }
    if (auto it = attrs.find("TANGENT"); it != attrs.end() && it->second.width == 4) {
        auto& ta = it->second;
        for (size_t i = 0; i < mesh.positions.size(); ++i) {
            const size_t w = vertWeld[i];
            if (len3(weldDisp[w]) > 1e-7) {
                const Vec3 oldT{ta.values[4 * i], ta.values[4 * i + 1], ta.values[4 * i + 2]};
                const Vec3 newT = norm3(
                    transportShadingVec(oldT, weldNormBefore[w], weldNormAfter[w]), {1.0, 0.0, 0.0});
                ta.values[4 * i + 0] = float(newT.x);
                ta.values[4 * i + 1] = float(newT.y);
                ta.values[4 * i + 2] = float(newT.z);
            }
        }
    }

    if (outDiagnostics) {
        J photoArr = J::array();
        for (const auto& rc : contours) {
            J pe = samplePhotometricLipEvidence(rc, views.at(rc.viewId), dir);
            pe["contour_id"] = rc.id;
            pe["kind"] = rc.kind;
            pe["provenance"] = rc.provenance;
            photoArr.push_back(std::move(pe));
        }
        *outDiagnostics = {{"subdivided_edges", splitCount},
                           {"displaced_welded_vertices", movedWeldedVerts},
                           {"max_outward_lift_mm", maxOutwardMm},
                           {"max_inward_groove_mm", maxInwardMm},
                           {"total_relief_span_mm", maxOutwardMm + maxInwardMm},
                           {"photometric_evidence", std::move(photoArr)}};
    }
}

MultiAttr unpackGLBAttr(const cgltf_data& doc, size_t accIdx) {
    const auto& a = doc.accessors[accIdx];
    MultiAttr out{cgltf_num_components(a.type), {}};
    out.values.resize(a.count * out.width);
    if (cgltf_accessor_unpack_floats(&a, out.values.data(), out.values.size()) != out.values.size())
        throw std::invalid_argument("Unreadable GLB vertex attribute in reference-relief");
    return out;
}

Mesh collectSceneSubset(const cgltf_data& data, const std::set<size_t>& skipIndices,
                        const std::string& onlyNamed = {},
                        const std::set<std::string>& excludeNames = {}) {
    detail::SceneNodes subset;
    for (const auto* node : detail::activeSceneNodes(data)) {
        if (!node->mesh)
            continue;
        const size_t mIdx = size_t(node->mesh - data.meshes);
        if (skipIndices.contains(mIdx))
            continue;
        const std::string mName = node->mesh->name ? node->mesh->name : "";
        const std::string nName = node->name ? node->name : "";
        if (excludeNames.contains(mName) || excludeNames.contains(nName))
            continue;
        if (!onlyNamed.empty() && onlyNamed != mName && onlyNamed != nName)
            continue;
        subset.push_back(node);
    }
    return subset.empty() ? Mesh{} : detail::restSceneMesh(subset);
}

Vec3 viewTowardFromName(const std::string& viewName) {
    if (viewName == "front")
        return {0.0, 0.0, 1.0};
    if (viewName == "back" || viewName == "rear")
        return {0.0, 0.0, -1.0};
    if (viewName == "right" || viewName == "profile")
        return {1.0, 0.0, 0.0};
    if (viewName == "left")
        return {-1.0, 0.0, 0.0};
    if (viewName == "top")
        return {0.0, 1.0, 0.0};
    if (viewName == "bottom")
        return {0.0, -1.0, 0.0};
    return {0.0, 0.0, 1.0};
}

Vec3 viewUpFromToward(Vec3 tw) {
    return std::abs(tw.y) > 0.9 ? Vec3{0.0, 0.0, -1.0} : Vec3{0.0, 1.0, 0.0};
}

// Trace simple Marching-Squares outer loop of a binary cell mask for discoverReferenceReliefGuide
std::vector<Pt2> traceBinaryCellPolygon(const std::vector<uint8_t>& mask, int x0, int y0, int rw,
                                        int rh) {
    std::vector<Pt2> hull;
    // Scan top-to-bottom left/right envelope + simplify cleanly into convex/concave cell polygon
    std::vector<Pt2> leftPts, rightPts;
    const int stepY = std::max(1, rh / 16);
    for (int y = 0; y < rh; y += stepY) {
        int lx = rw, rx = -1;
        for (int x = 0; x < rw; ++x) {
            if (mask[size_t(y) * rw + x]) {
                lx = std::min(lx, x);
                rx = std::max(rx, x);
            }
        }
        if (rx > lx + 1) {
            leftPts.push_back({double(x0 + lx) + 0.5, double(y0 + y) + 0.5});
            rightPts.push_back({double(x0 + rx) + 0.5, double(y0 + y) + 0.5});
        }
    }
    if (leftPts.size() < 2)
        return {};
    hull.insert(hull.end(), rightPts.begin(), rightPts.end());
    for (auto it = leftPts.rbegin(); it != leftPts.rend(); ++it)
        hull.push_back(*it);
    return hull;
}

} // namespace

nlohmann::json discoverReferenceReliefGuide(const std::string& imagePath,
                                            const nlohmann::json& cameraOrBounds,
                                            const nlohmann::json& options) {
#ifdef __APPLE__
    std::vector<float> lum;
    int iw = 0, ih = 0;
    if (!loadGrayscalePNG(fs::path(imagePath), lum, iw, ih) || iw < 16 || ih < 16)
        throw std::runtime_error("Cannot decode image for relief auto-discovery: " + imagePath);

    const std::string viewId = options.value("view", "front");
    const std::string preset = options.value("preset", "ashlar_masonry");
    const double depthMm = options.value("depth_mm", 12.0);

    // Build calibrated OrthoView either from explicit camera JSON or mapped onto 3D bounds
    J viewJSON = {{"id", viewId}, {"image", fs::absolute(imagePath).string()}};
    if (cameraOrBounds.contains("pixels_per_meter") || cameraOrBounds.contains("camera")) {
        viewJSON["camera"] =
            cameraOrBounds.contains("camera") ? cameraOrBounds.at("camera") : cameraOrBounds;
    } else {
        const Vec3 tw = viewTowardFromName(viewId);
        const Vec3 up = viewUpFromToward(tw);
        const double widthM = cameraOrBounds.value("width_m", 2.0);
        const Vec3 centerM = cameraOrBounds.contains("center_m")
                                 ? Vec3{cameraOrBounds.at("center_m")[0].get<double>(),
                                        cameraOrBounds.at("center_m")[1].get<double>(),
                                        cameraOrBounds.at("center_m")[2].get<double>()}
                                 : Vec3{0.0, 0.0, 0.0};
        const double ppm = double(iw) / std::max(0.05, widthM);
        const Vec3 right = norm3(cross3(up, tw));
        viewJSON["camera"] = {{"origin_px",
                               {0.5 * iw - ppm * dot3(right, centerM),
                                0.5 * ih + ppm * dot3(up, centerM)}},
                              {"pixels_per_meter", ppm},
                              {"toward_camera", {tw.x, tw.y, tw.z}},
                              {"up", {up.x, up.y, up.z}}};
    }

    // Detect dark mortar/seam/ink network using local mean minus luminance (valley detector!)
    const int boxR = std::max(3, std::min(iw, ih) / 28);
    std::vector<float> integral((size_t(ih) + 1) * (size_t(iw) + 1), 0.f);
    for (int y = 0; y < ih; ++y) {
        double rowSum = 0.0;
        for (int x = 0; x < iw; ++x) {
            rowSum += lum[size_t(y) * iw + x];
            integral[size_t(y + 1) * (iw + 1) + (x + 1)] =
                float(rowSum + integral[size_t(y) * (iw + 1) + (x + 1)]);
        }
    }
    auto boxMean = [&](int cx, int cy, int r) {
        const int x0 = std::max(0, cx - r), y0 = std::max(0, cy - r);
        const int x1 = std::min(iw - 1, cx + r), y1 = std::min(ih - 1, cy + r);
        const float area = float((x1 - x0 + 1) * (y1 - y0 + 1));
        const float s = integral[size_t(y1 + 1) * (iw + 1) + (x1 + 1)] -
                        integral[size_t(y0) * (iw + 1) + (x1 + 1)] -
                        integral[size_t(y1 + 1) * (iw + 1) + x0] +
                        integral[size_t(y0) * (iw + 1) + x0];
        return s / std::max(1.f, area);
    };

    // Estimate background from corners so background exterior isn't emitted as a panel cell
    const float bgLum =
        0.25f * (lum[0] + lum[size_t(iw - 1)] + lum[size_t(ih - 1) * iw] +
                 lum[size_t(ih - 1) * iw + (iw - 1)]);
    const float valleyThresh = options.value("valley_threshold", 10.5f);

    std::vector<uint8_t> cellInterior(size_t(iw) * ih, 1);
    for (int y = 0; y < ih; ++y) {
        for (int x = 0; x < iw; ++x) {
            const size_t i = size_t(y) * iw + x;
            const float l = lum[i];
            const float localAvg = boxMean(x, y, boxR);
            const bool isJoint = (localAvg - l) >= valleyThresh || l < 38.f;
            const bool isBorder = (x < 2 || y < 2 || x >= iw - 2 || y >= ih - 2);
            if (isJoint || isBorder)
                cellInterior[i] = 0;
        }
    }

    // Flood-fill 4-connected interior cells (stones / scutes / timber panels)
    const size_t minArea =
        options.value("min_cell_area_px", std::max<size_t>(120, size_t(iw * ih) / 400));
    const size_t maxArea =
        options.value("max_cell_area_px", size_t(double(iw) * double(ih) * 0.48));
    std::vector<uint8_t> visited(size_t(iw) * ih, 0);
    J contours = J::array();
    const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    for (int y = 2; y < ih - 2; ++y) {
        for (int x = 2; x < iw - 2; ++x) {
            const size_t start = size_t(y) * iw + x;
            if (!cellInterior[start] || visited[start])
                continue;
            std::queue<size_t> q;
            std::vector<size_t> pixels;
            q.push(start);
            visited[start] = 1;
            int minX = x, maxX = x, minY = y, maxY = y;
            bool touchesImageEdge = false;
            double sumLum = 0.0;

            while (!q.empty()) {
                const size_t cur = q.front();
                q.pop();
                pixels.push_back(cur);
                const int cx = int(cur % iw), cy = int(cur / iw);
                sumLum += lum[cur];
                minX = std::min(minX, cx);
                maxX = std::max(maxX, cx);
                minY = std::min(minY, cy);
                maxY = std::max(maxY, cy);
                if (cx <= 3 || cy <= 3 || cx >= iw - 4 || cy >= ih - 4)
                    touchesImageEdge = true;
                for (auto [dx, dy] : dirs) {
                    const int nx = cx + dx, ny = cy + dy;
                    if (nx < 0 || nx >= iw || ny < 0 || ny >= ih)
                        continue;
                    const size_t ni = size_t(ny) * iw + nx;
                    if (cellInterior[ni] && !visited[ni]) {
                        visited[ni] = 1;
                        q.push(ni);
                    }
                }
            }

            if (pixels.size() < minArea || pixels.size() > maxArea)
                continue;
            const double meanCellLum = sumLum / double(pixels.size());
            if (touchesImageEdge && std::abs(meanCellLum - bgLum) < 8.0)
                continue;

            const int rw = maxX - minX + 1, rh = maxY - minY + 1;
            if (rw < 8 || rh < 8)
                continue;
            std::vector<uint8_t> localMask(size_t(rw) * rh, 0);
            for (size_t idx : pixels) {
                const int lx = int(idx % iw) - minX, ly = int(idx / iw) - minY;
                localMask[size_t(ly) * rw + lx] = 1;
            }
            const auto poly = traceBinaryCellPolygon(localMask, minX, minY, rw, rh);
            if (poly.size() < 4)
                continue;
            J jPts = J::array();
            for (auto pt : poly)
                jPts.push_back({pt.x, pt.y});
            contours.push_back(
                {{"id", "auto_cell_" + std::to_string(contours.size())},
                 {"kind", preset},
                 {"view", viewId},
                 {"provenance", "design_prior"},
                 {"polygon_px", std::move(jPts)},
                 {"profile",
                  {{"preset", preset},
                   {"groove_depth_mm", depthMm * 0.42},
                   {"plate_lift_mm", depthMm * 0.58},
                   {"adjacent_bolster", "auto"}}}});
        }
    }

    return {{"version", 1},
            {"discovered_cells", contours.size()},
            {"views", J::array({viewJSON})},
            {"contours", std::move(contours)}};
#else
    (void)imagePath;
    (void)cameraOrBounds;
    (void)options;
    throw std::runtime_error("discoverReferenceReliefGuide requires Apple ImageIO");
#endif
}

nlohmann::json generateProceduralReliefGuide(const Mesh& targetMesh, const nlohmann::json& params) {
    if (targetMesh.positions.empty())
        throw std::invalid_argument("contour_relief target mesh has no vertices");

    const std::string viewName = params.value("view", "front");
    const std::string pattern = params.value("pattern", "running_bond");
    const std::string preset = params.value(
        "preset", pattern == "coffered_grid" || pattern == "shoji_frame"
                      ? "chamfer_panel"
                      : (pattern == "roof_tiles"
                             ? "lap_course"
                             : (pattern == "fluted_band"
                                    ? "cove_flute"
                                    : (pattern == "ogee_cornice" ? "ogee_molding"
                                                                 : "ashlar_masonry"))));

    const Vec3 tw = viewTowardFromName(viewName);
    const Vec3 up = viewUpFromToward(tw);
    const Vec3 right = norm3(cross3(up, tw));

    double uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9;
    for (const auto& p : targetMesh.positions) {
        const double u = dot3(right, p), v = dot3(up, p);
        uMin = std::min(uMin, u);
        uMax = std::max(uMax, u);
        vMin = std::min(vMin, v);
        vMax = std::max(vMax, v);
    }
    const double spanU = std::max(0.05, uMax - uMin);
    const double spanV = std::max(0.05, vMax - vMin);
    const double ppm = 500.0; // exact 2 mm per pixel virtual ortho plane!
    const Pt2 originPx{200.0 - ppm * uMin, 200.0 + ppm * vMax};

    // Map local (u in [uMin..uMax], v in [vMin..vMax]) -> OrthoView pixel coords
    auto toPx = [&](double u, double v) -> J {
        return J::array({originPx.x + ppm * u, originPx.y - ppm * v});
    };

    const double marginM = params.value("margin", 0.04);
    const double depthMm = params.value("depth", 0.014) * 1000.0;
    const double jointMm = params.value("joint_width", 0.012) * 1000.0;
    const double bevelMm = params.value("bevel", 0.008) * 1000.0;
    const double ratio = params.value("ratio", 1.61803398875);
    int rows = params.value("rows", 5);
    int cols = params.value("cols", 0);

    const double x0 = uMin + marginM, x1 = uMax - marginM;
    const double y0 = vMin + marginM, y1 = vMax - marginM;
    if (x1 <= x0 + 0.02 || y1 <= y0 + 0.02)
        throw std::invalid_argument("contour_relief margin exceeds surface span");

    const double workW = x1 - x0, workH = y1 - y0;
    rows = std::max(1, rows);
    const double rowH = workH / double(rows);
    if (cols <= 0)
        cols = std::max(1, int(std::lround(workW / std::max(0.04, rowH * ratio))));

    const double halfGapM = 0.5 * (jointMm * 0.001);
    J contours = J::array();

    auto makePlateProfile = [&]() -> J {
        return {{"preset", preset},
                {"provenance", "design_prior"},
                {"groove_depth_mm", depthMm * 0.45},
                {"groove_half_width_mm", std::max(1.5, 0.5 * jointMm)},
                {"plate_lift_mm", depthMm * 0.55},
                {"lip_width_mm", std::max(2.0, bevelMm)},
                {"dome_crown_mm", preset == "ashlar_masonry" ? depthMm * 0.22 : 0.0},
                {"margin_width_mm", std::max(4.0, bevelMm * 1.4)},
                {"adjacent_bolster", "auto"}};
    };

    if (pattern == "running_bond" || pattern == "ashlar_courses" || pattern == "roof_tiles") {
        for (int r = 0; r < rows; ++r) {
            const double cy0 = y0 + r * rowH + halfGapM;
            const double cy1 = y0 + (r + 1) * rowH - halfGapM;
            if (cy1 <= cy0)
                continue;
            const double blockW = workW / double(cols);
            const bool stagger = (pattern != "coffered_grid") && (r % 2 == 1);
            const int nBlocks = stagger ? (cols + 1) : cols;
            for (int c = 0; c < nBlocks; ++c) {
                double cx0 = x0 + (c - (stagger ? 0.5 : 0.0)) * blockW + halfGapM;
                double cx1 = x0 + (c + 1.0 - (stagger ? 0.5 : 0.0)) * blockW - halfGapM;
                cx0 = std::max(x0, cx0);
                cx1 = std::min(x1, cx1);
                if (cx1 - cx0 < 0.025)
                    continue;
                contours.push_back(
                    {{"id", "course_" + std::to_string(r) + "_" + std::to_string(c)},
                     {"kind", preset},
                     {"view", viewName},
                     {"polygon_px",
                      J::array({toPx(cx0, cy1), toPx(cx1, cy1), toPx(cx1, cy0), toPx(cx0, cy0)})},
                     {"profile", makePlateProfile()}});
            }
        }
    } else if (pattern == "coffered_grid" || pattern == "shoji_frame") {
        const double cellW = workW / double(cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const double cx0 = x0 + c * cellW + halfGapM * 1.6;
                const double cx1 = x0 + (c + 1) * cellW - halfGapM * 1.6;
                const double cy0 = y0 + r * rowH + halfGapM * 1.6;
                const double cy1 = y0 + (r + 1) * rowH - halfGapM * 1.6;
                if (cx1 <= cx0 + 0.01 || cy1 <= cy0 + 0.01)
                    continue;
                contours.push_back(
                    {{"id", "panel_" + std::to_string(r) + "_" + std::to_string(c)},
                     {"kind", preset},
                     {"view", viewName},
                     {"polygon_px",
                      J::array({toPx(cx0, cy1), toPx(cx1, cy1), toPx(cx1, cy0), toPx(cx0, cy0)})},
                     {"profile", makePlateProfile()}});
            }
        }
    } else if (pattern == "fluted_band") {
        const int nFlutes = std::max(2, cols);
        const double pitch = workW / double(nFlutes);
        for (int c = 0; c < nFlutes; ++c) {
            const double ux = x0 + (c + 0.5) * pitch;
            contours.push_back(
                {{"id", "flute_" + std::to_string(c)},
                 {"kind", "cove_flute"},
                 {"view", viewName},
                 {"points_px", J::array({toPx(ux, y1), toPx(ux, y0)})},
                 {"profile",
                  {{"preset", "cove_flute"},
                   {"groove_depth_mm", depthMm},
                   {"groove_half_width_mm", std::min(pitch * 380.0, std::max(4.0, jointMm))},
                   {"end_taper_mm", std::max(4.0, bevelMm)}}}});
        }
    } else if (pattern == "ogee_cornice") {
        const double yLine = 0.5 * (y0 + y1);
        contours.push_back({{"id", "cornice_run"},
                            {"kind", "ogee_molding"},
                            {"view", viewName},
                            {"points_px", J::array({toPx(uMin + 0.005, yLine), toPx(uMax - 0.005, yLine)})},
                            {"profile",
                             {{"preset", "ogee_molding"},
                              {"left_lip_mm", depthMm},
                              {"right_lip_mm", 0.0},
                              {"groove_depth_mm", depthMm * 0.30},
                              {"groove_half_width_mm", std::max(3.0, jointMm * 0.4)},
                              {"lip_width_mm", std::max(6.0, bevelMm * 1.6)},
                              {"end_taper_mm", 1.0}}}});
    } else {
        throw std::invalid_argument("Unknown contour_relief pattern: " + pattern);
    }

    if (contours.empty())
        throw std::invalid_argument("contour_relief pattern produced zero valid contours");

    // Adaptive edge size scaled appropriately to physical wall/prop span so architectural walls stay fast & crisp
    const double autoEdgeMm =
        std::clamp(std::max({jointMm * 0.45, bevelMm * 0.60, std::max(spanU, spanV) * 2.8}), 3.0, 12.0);

    return {{"version", 1},
            {"subdivide_max_edge_mm", params.value("subdivide_mm", autoEdgeMm)},
            {"max_added_vertices", 75000},
            {"smooth_passes", preset == "chamfer_panel" || preset == "ashlar_masonry" ? 0 : 1},
            {"views",
             J::array({J{{"id", viewName},
                         {"camera",
                          {{"origin_px", {originPx.x, originPx.y}},
                           {"pixels_per_meter", ppm},
                           {"toward_camera", {tw.x, tw.y, tw.z}},
                           {"up", {up.x, up.y, up.z}}}}}})},
            {"contours", std::move(contours)}};
}

Mesh applyReferenceReliefMesh(const Mesh& input, const nlohmann::json& guide,
                              const std::string& baseDir, const Mesh* foregroundOccluders,
                              const Mesh* backingCollider, nlohmann::json* outDiagnostics) {
    Mesh work = input;
    std::map<std::string, MultiAttr> attrs;
    const fs::path dir = baseDir.empty() ? fs::current_path() : fs::path(baseDir);
    sculptReliefCore(work, attrs, guide, dir, foregroundOccluders, backingCollider, outDiagnostics);
    return work;
}

Mesh applyDeclarativeContourRelief(const Mesh& input, const nlohmann::json& nodeParams,
                                   const std::string& recipeDir, const Mesh* collider,
                                   nlohmann::json* outDiagnostics) {
    const fs::path dir = recipeDir.empty() ? fs::current_path() : fs::path(recipeDir);
    J guide;
    if (nodeParams.contains("guides")) {
        const fs::path gp = (dir / nodeParams.at("guides").get<std::string>()).lexically_normal();
        std::ifstream in(gp);
        if (!in)
            throw std::runtime_error("Cannot open contour_relief guide: " + gp.string());
        guide = J::parse(in);
        return applyReferenceReliefMesh(input, guide, gp.parent_path().string(), collider, nullptr,
                                        outDiagnostics);
    }
    if (nodeParams.contains("from_reference")) {
        const fs::path ip =
            (dir / nodeParams.at("from_reference").get<std::string>()).lexically_normal();
        const std::string viewName = nodeParams.value("view", "front");
        const Vec3 tw = viewTowardFromName(viewName);
        const Vec3 up = viewUpFromToward(tw);
        const Vec3 right = norm3(cross3(up, tw));
        double uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9;
        Vec3 cSum{0, 0, 0};
        for (const auto& p : input.positions) {
            uMin = std::min(uMin, dot3(right, p));
            uMax = std::max(uMax, dot3(right, p));
            vMin = std::min(vMin, dot3(up, p));
            vMax = std::max(vMax, dot3(up, p));
            cSum = add3(cSum, p);
        }
        const Vec3 centerM = mul3(cSum, 1.0 / double(input.positions.size()));
        const J bounds = {{"width_m", std::max(0.05, uMax - uMin)},
                          {"center_m", {centerM.x, centerM.y, centerM.z}}};
        const J discOpts = {{"view", viewName},
                            {"preset", nodeParams.value("preset", "ashlar_masonry")},
                            {"depth_mm", nodeParams.value("depth", 0.014) * 1000.0}};
        guide = discoverReferenceReliefGuide(ip.string(), bounds, discOpts);
        return applyReferenceReliefMesh(input, guide, dir.string(), collider, nullptr,
                                        outDiagnostics);
    }
    guide = generateProceduralReliefGuide(input, nodeParams);
    return applyReferenceReliefMesh(input, guide, dir.string(), collider, nullptr, outDiagnostics);
}

nlohmann::json measureOrthographicSeamRecess(const Mesh& sceneMesh, const nlohmann::json& probe) {
    const OrthoView vw = OrthoView::fromJSON(probe);
    const int c0 = probe.at("columns")[0].get<int>();
    const int c1 = probe.at("columns")[1].get<int>();
    const int r0 = probe.at("rows")[0].get<int>();
    const int r1 = probe.at("rows")[1].get<int>();
    if (c1 < c0 || r1 <= r0 + 1)
        throw std::invalid_argument("Invalid columns/rows range in seam recess probe");

    struct ProjTri {
        Pt2 a, b, c;
        double za{}, zb{}, zc{}, den{};
        double minX{}, maxX{}, minY{}, maxY{};
    };
    std::vector<ProjTri> activeTris;
    for (size_t f = 0; f + 2 < sceneMesh.triangles.size(); f += 3) {
        const Vec3 p0 = sceneMesh.positions[sceneMesh.triangles[f]];
        const Vec3 p1 = sceneMesh.positions[sceneMesh.triangles[f + 1]];
        const Vec3 p2 = sceneMesh.positions[sceneMesh.triangles[f + 2]];
        const Pt2 a = vw.project(p0), b = vw.project(p1), c = vw.project(p2);
        const double minX = std::min({a.x, b.x, c.x}), maxX = std::max({a.x, b.x, c.x});
        const double minY = std::min({a.y, b.y, c.y}), maxY = std::max({a.y, b.y, c.y});
        if (maxX < c0 - 1.0 || minX > c1 + 1.0 || maxY < r0 - 1.0 || minY > r1 + 1.0)
            continue;
        const double den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
        if (std::abs(den) < 1e-12)
            continue;
        activeTris.push_back({a, b, c, vw.depthTowardCamera(p0), vw.depthTowardCamera(p1),
                              vw.depthTowardCamera(p2), den, minX, maxX, minY, maxY});
    }

    auto rayFrontDepth = [&](double px, double py) -> double {
        double best = -std::numeric_limits<double>::infinity();
        for (const auto& t : activeTris) {
            if (px < t.minX - 1e-5 || px > t.maxX + 1e-5 || py < t.minY - 1e-5 || py > t.maxY + 1e-5)
                continue;
            const double w0 = ((t.b.y - t.c.y) * (px - t.c.x) + (t.c.x - t.b.x) * (py - t.c.y)) / t.den;
            const double w1 = ((t.c.y - t.a.y) * (px - t.c.x) + (t.a.x - t.c.x) * (py - t.c.y)) / t.den;
            const double w2 = 1.0 - w0 - w1;
            if (w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5)
                best = std::max(best, w0 * t.za + w1 * t.zb + w2 * t.zc);
        }
        return best;
    };

    const int nRows = r1 - r0 + 1;
    std::vector<double> peaksMm;
    for (int col = c0; col <= c1; ++col) {
        std::vector<double> dProf(static_cast<size_t>(nRows), 0.0);
        bool valid = true;
        for (int r = r0; r <= r1; ++r) {
            const double d = rayFrontDepth(col + 0.5, r + 0.5);
            if (!std::isfinite(d)) {
                valid = false;
                break;
            }
            dProf[size_t(r - r0)] = d;
        }
        if (!valid)
            continue;
        double peakMm = 0.0;
        for (int k = 0; k < nRows; ++k) {
            const double u = double(k) / double(nRows - 1);
            const double chord = std::lerp(dProf.front(), dProf.back(), u);
            peakMm = std::max(peakMm, (chord - dProf[size_t(k)]) * 1000.0);
        }
        peaksMm.push_back(peakMm);
    }
    if (peaksMm.empty())
        throw std::runtime_error("Orthographic seam recess probe hit no geometry in ROI");

    std::sort(peaksMm.begin(), peaksMm.end());
    auto pct = [&](double q) {
        const double idx = q * double(peaksMm.size() - 1);
        const size_t i0 = size_t(std::floor(idx));
        const size_t i1 = std::min(peaksMm.size() - 1, i0 + 1);
        return std::lerp(peaksMm[i0], peaksMm[i1], idx - double(i0));
    };

    return {{"ray_profiles", peaksMm.size()},
            {"columns", {c0, c1}},
            {"rows", {r0, r1}},
            {"camera_depth_recess_median_mm", pct(0.50)},
            {"iqr_mm", {pct(0.25), pct(0.75)}},
            {"min_mm", peaksMm.front()},
            {"max_mm", peaksMm.back()}};
}

nlohmann::json applyReferenceReliefGLB(const std::string& inputGLB, const std::string& meshName,
                                       const nlohmann::json& guide, const std::string& outputGLB,
                                       const std::string& baseDir,
                                       const std::string& integrityContract,
                                       const std::string& outReportPath) {
    if (outputGLB.empty() || fs::weakly_canonical(inputGLB) == fs::weakly_canonical(outputGLB))
        throw std::invalid_argument("reference-relief requires a distinct output GLB");

    auto data = detail::readSceneDocument(inputGLB);
    if (!data->bin || data->buffers_count != 1 || data->buffers[0].uri)
        throw std::invalid_argument("reference-relief requires a self-contained single-buffer GLB");

    J doc = J::parse(data->json, data->json + data->json_size);
    const auto* rawBin = static_cast<const uint8_t*>(data->bin);
    std::vector<uint8_t> bin(rawBin, rawBin + data->buffers[0].size);

    const auto& meshes = doc.at("meshes");
    const bool autoMode = meshName.empty() || meshName == "auto" || meshName == "*";

    std::set<std::string> excludeNames;
    if (guide.contains("exclude_meshes")) {
        for (const auto& ex : guide.at("exclude_meshes"))
            excludeNames.insert(ex.get<std::string>());
    }

    std::vector<size_t> targetIndices;
    if (autoMode) {
        // Select all active single-primitive uncompressed triangle meshes not in exclude_meshes
        for (const auto* n : detail::activeSceneNodes(*data)) {
            if (!n->mesh || n->skin || n->has_mesh_gpu_instancing)
                continue;
            const size_t mi = size_t(n->mesh - data->meshes);
            const std::string mName = meshes.at(mi).value("name", std::string{});
            const std::string nName = n->name ? n->name : "";
            if (excludeNames.contains(mName) || excludeNames.contains(nName))
                continue;
            const auto& prims = meshes.at(mi).at("primitives");
            if (prims.size() != 1 || prims[0].value("mode", 4) != 4 ||
                prims[0].contains("extensions"))
                continue;
            if (std::find(targetIndices.begin(), targetIndices.end(), mi) == targetIndices.end())
                targetIndices.push_back(mi);
        }
        if (targetIndices.empty())
            throw std::invalid_argument("No eligible static scene meshes found for --mesh auto");
    } else {
        size_t found = meshes.size();
        for (size_t i = 0; i < meshes.size(); ++i) {
            if (meshes.at(i).value("name", std::string{}) == meshName) {
                if (found != meshes.size())
                    throw std::invalid_argument("Ambiguous mesh name in GLB: " + meshName);
                found = i;
            }
        }
        if (found == meshes.size())
            throw std::invalid_argument("Unknown mesh name in GLB: " + meshName);
        targetIndices.push_back(found);
    }

    const Mesh beforeFullScene = detail::restSceneMesh(detail::activeSceneNodes(*data));
    J probeReports = J::array();
    if (guide.contains("depth_probes")) {
        for (const auto& pr : guide.at("depth_probes")) {
            probeReports.push_back(
                {{"id", pr.value("id", "seam_probe")},
                 {"before", measureOrthographicSeamRecess(beforeFullScene, pr)}});
        }
    }

    const std::string backingName = guide.value("backing_mesh", std::string{});
    const bool recessBacking = guide.value("recess_backing_mesh", false);
    const fs::path dir =
        baseDir.empty() ? fs::absolute(inputGLB).parent_path() : fs::path(baseDir);

    bool anyTopoChanged = false;
    J editedMeshesReport = J::array();
    Mesh nonBackingSculptedOverlay;

    for (size_t targetIdx : targetIndices) {
        const std::string curName =
            meshes.at(targetIdx).value("name", "mesh_" + std::to_string(targetIdx));
        auto& prim = doc.at("meshes").at(targetIdx).at("primitives").at(0);
        auto& bindings = prim.at("attributes");

        const MultiAttr posAttr = unpackGLBAttr(*data, bindings.at("POSITION").get<size_t>());
        Mesh partMesh;
        partMesh.positions.reserve(posAttr.values.size() / 3);
        for (size_t i = 0; i < posAttr.values.size() / 3; ++i)
            partMesh.positions.push_back(
                {posAttr.values[3 * i], posAttr.values[3 * i + 1], posAttr.values[3 * i + 2]});

        const size_t origVertCount = partMesh.positions.size();
        const size_t origTriCount = [&]() {
            if (prim.contains("indices")) {
                const auto& ia = data->accessors[prim.at("indices").get<size_t>()];
                partMesh.triangles.resize(ia.count);
                if (cgltf_accessor_unpack_indices(&ia, partMesh.triangles.data(), 4, ia.count) !=
                    ia.count)
                    throw std::invalid_argument("Unreadable indices in reference-relief");
            } else {
                partMesh.triangles.resize(partMesh.positions.size());
                std::iota(partMesh.triangles.begin(), partMesh.triangles.end(), 0u);
            }
            return partMesh.triangles.size() / 3;
        }();

        std::map<std::string, MultiAttr> attrs;
        for (const auto& [name, accIdx] : bindings.items()) {
            if (name == "POSITION")
                continue;
            attrs.emplace(name, unpackGLBAttr(*data, accIdx.get<size_t>()));
        }

        std::set<std::string> skipOccNames;
        if (!backingName.empty() && backingName != curName)
            skipOccNames.insert(backingName);

        Mesh fgOccluders = guide.value("respect_occluders", true)
                               ? collectSceneSubset(*data, {targetIdx}, {}, skipOccNames)
                               : Mesh{};
        Mesh backingMesh = (!backingName.empty() && !recessBacking && backingName != curName)
                               ? collectSceneSubset(*data, {targetIdx}, backingName)
                               : Mesh{};

        J sculptDiag;
        sculptReliefCore(partMesh, attrs, guide, dir,
                         fgOccluders.triangles.empty() ? nullptr : &fgOccluders,
                         backingMesh.triangles.empty() ? nullptr : &backingMesh, &sculptDiag);

        const size_t movedCount = sculptDiag.at("displaced_welded_vertices").get<size_t>();
        const size_t splitCount = sculptDiag.at("subdivided_edges").get<size_t>();
        if (autoMode && movedCount == 0 && splitCount == 0)
            continue;

        if (curName != backingName) {
            const uint32_t vBase = uint32_t(nonBackingSculptedOverlay.positions.size());
            nonBackingSculptedOverlay.positions.insert(nonBackingSculptedOverlay.positions.end(),
                                                       partMesh.positions.begin(),
                                                       partMesh.positions.end());
            for (uint32_t idx : partMesh.triangles)
                nonBackingSculptedOverlay.triangles.push_back(vBase + idx);
        }

        std::vector<float> outPos;
        outPos.reserve(partMesh.positions.size() * 3);
        std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
        std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};
        for (const auto& p : partMesh.positions) {
            const float px = float(p.x), py = float(p.y), pz = float(p.z);
            outPos.insert(outPos.end(), {px, py, pz});
            lo = {std::min(lo[0], px), std::min(lo[1], py), std::min(lo[2], pz)};
            hi = {std::max(hi[0], px), std::max(hi[1], py), std::max(hi[2], pz)};
        }
        const size_t posAccIdx = detail::appendClothAccessor(doc, bin, outPos, 3);
        doc.at("accessors").at(posAccIdx)["min"] = {lo[0], lo[1], lo[2]};
        doc.at("accessors").at(posAccIdx)["max"] = {hi[0], hi[1], hi[2]};
        bindings["POSITION"] = posAccIdx;
        for (const auto& [name, att] : attrs)
            bindings[name] = detail::appendClothAccessor(doc, bin, att.values, att.width);
        const bool topoChanged = partMesh.positions.size() != origVertCount ||
                                 partMesh.triangles.size() / 3 != origTriCount;
        anyTopoChanged = anyTopoChanged || topoChanged;
        if (topoChanged)
            prim["indices"] = detail::appendClothAccessor(doc, bin, partMesh.triangles, 1, true);

        editedMeshesReport.push_back({{"mesh", curName},
                                      {"vertices_before", origVertCount},
                                      {"vertices_after", partMesh.positions.size()},
                                      {"triangles_before", origTriCount},
                                      {"triangles_after", partMesh.triangles.size() / 3},
                                      {"sculpt", std::move(sculptDiag)}});
    }

    size_t backingAdjustedVerts = 0;
    if (!backingName.empty() && recessBacking && !nonBackingSculptedOverlay.positions.empty()) {
        size_t backIdx = meshes.size();
        for (size_t i = 0; i < meshes.size(); ++i)
            if (meshes.at(i).value("name", std::string{}) == backingName)
                backIdx = i;
        if (backIdx < meshes.size() && doc.at("meshes").at(backIdx).at("primitives").size() == 1) {
            auto& bPrim = doc.at("meshes").at(backIdx).at("primitives").at(0);
            auto& bBind = bPrim.at("attributes");
            // Read current (possibly already sculpted in auto mode!) POSITION accessor from doc/bin
            const auto& curAcc = doc.at("accessors").at(bBind.at("POSITION").get<size_t>());
            const auto& curBV = doc.at("bufferViews").at(curAcc.at("bufferView").get<size_t>());
            const size_t byteOff =
                curBV.value("byteOffset", size_t(0)) + curAcc.value("byteOffset", size_t(0));
            const size_t vCount = curAcc.at("count").get<size_t>();
            std::vector<float> bPos(vCount * 3);
            std::memcpy(bPos.data(), bin.data() + byteOff, vCount * 3 * sizeof(float));

            const double minGapM = guide.value("backing_clearance_mm", 2.2) * 0.001;
            OrthoView primaryView =
                guide.contains("views")
                    ? (guide.at("views").is_array()
                           ? OrthoView::fromJSON(guide.at("views")[0])
                           : OrthoView::fromJSON(guide.at("views").begin().value()))
                    : OrthoView::fromJSON(guide);
            OrthoDepthMap sculptedFront;
            sculptedFront.build(nonBackingSculptedOverlay, primaryView, 1.5);

            std::array<float, 3> bLo{INFINITY, INFINITY, INFINITY};
            std::array<float, 3> bHi{-INFINITY, -INFINITY, -INFINITY};
            for (size_t i = 0; i < vCount; ++i) {
                Vec3 bp{bPos[3 * i], bPos[3 * i + 1], bPos[3 * i + 2]};
                const Pt2 px = primaryView.project(bp);
                const float sf = sculptedFront.queryMaxNeighborhood(px, 1);
                const double bd = primaryView.depthTowardCamera(bp);
                if (std::isfinite(sf) && bd > sf - minGapM && bd < sf + 0.012) {
                    const double pushIn = (bd - (sf - minGapM));
                    bp = sub3(bp, mul3(primaryView.toward, pushIn));
                    bPos[3 * i + 0] = float(bp.x);
                    bPos[3 * i + 1] = float(bp.y);
                    bPos[3 * i + 2] = float(bp.z);
                    ++backingAdjustedVerts;
                }
                bLo = {std::min(bLo[0], bPos[3 * i + 0]), std::min(bLo[1], bPos[3 * i + 1]),
                       std::min(bLo[2], bPos[3 * i + 2])};
                bHi = {std::max(bHi[0], bPos[3 * i + 0]), std::max(bHi[1], bPos[3 * i + 1]),
                       std::max(bHi[2], bPos[3 * i + 2])};
            }
            if (backingAdjustedVerts > 0) {
                const size_t newBPos = detail::appendClothAccessor(doc, bin, bPos, 3);
                doc.at("accessors").at(newBPos)["min"] = {bLo[0], bLo[1], bLo[2]};
                doc.at("accessors").at(newBPos)["max"] = {bHi[0], bHi[1], bHi[2]};
                bBind["POSITION"] = newBPos;
            }
        }
    }

    doc.at("buffers").at(0)["byteLength"] = bin.size();

    J report = {{"ok", true},
                {"schema", "forge.reference-relief/2"},
                {"mesh", autoMode ? "auto" : meshName},
                {"topology_changed", anyTopoChanged},
                {"edited_mesh_count", editedMeshesReport.size()},
                {"edited_meshes", editedMeshesReport},
                {"backing_adjusted_vertices", backingAdjustedVerts},
                {"output_written", false}};
    if (editedMeshesReport.size() == 1)
        report["sculpt"] = editedMeshesReport[0].at("sculpt");

    bool probePass = true;
    auto validate = [&](const std::string& stagedPath) {
        if (guide.contains("depth_probes")) {
            auto afterDoc = detail::readSceneDocument(stagedPath);
            const Mesh afterFullScene = detail::restSceneMesh(detail::activeSceneNodes(*afterDoc));
            const auto& prSpecs = guide.at("depth_probes");
            for (size_t i = 0; i < prSpecs.size(); ++i) {
                J afterMeas = measureOrthographicSeamRecess(afterFullScene, prSpecs[i]);
                const double med = afterMeas.at("camera_depth_recess_median_mm").get<double>();
                bool ok = true;
                if (prSpecs[i].contains("min_median_mm"))
                    ok = ok && (med >= prSpecs[i].at("min_median_mm").get<double>());
                if (prSpecs[i].contains("max_median_mm"))
                    ok = ok && (med <= prSpecs[i].at("max_median_mm").get<double>());
                afterMeas["ok"] = ok;
                probePass = probePass && ok;
                probeReports[i]["after"] = std::move(afterMeas);
            }
            report["depth_probes"] = probeReports;
            if (!probePass)
                return false;
        }
        if (!integrityContract.empty()) {
            auto audit = auditSurfaceGeometry(stagedPath, integrityContract);
            const bool ok = audit.at("ok").get<bool>();
            report["integrity"] = std::move(audit);
            return ok;
        }
        return true;
    };

    if (!detail::writeEmbeddedGLB(doc, bin, outputGLB, validate)) {
        report["ok"] = false;
        if (!outReportPath.empty())
            writeJSONAtomically(fs::absolute(outReportPath), report);
        return report;
    }

    report["output_written"] = true;
    report["output"] = fs::absolute(outputGLB).lexically_normal().string();
    if (!outReportPath.empty())
        writeJSONAtomically(fs::absolute(outReportPath), report);
    return report;
}

} // namespace forge
