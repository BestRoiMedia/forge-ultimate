#include "forge/CreatureLayerRig.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Matrix;
using glbedit::Stream;
using Quat = std::array<double, 4>;

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
Vec3 vLerp(Vec3 a, Vec3 b, double t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

Quat qAxisAngle(Vec3 axis, double deg) {
    const double l = vLen(axis);
    if (l < 1e-10) return {0, 0, 0, 1};
    const double half = (deg * 3.14159265358979323846 / 180.0) * 0.5;
    const double s = std::sin(half) / l;
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(half)};
}

Quat qMul(Quat a, Quat b) {
    return {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

Vec3 qRotate(Quat q, Vec3 v) {
    const Vec3 qv{q[0], q[1], q[2]};
    const Vec3 t = vScale(vCross(qv, v), 2.0);
    return vAdd(v, vAdd(vScale(t, q[3]), vCross(qv, t)));
}

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

struct CJoint {
    std::string name;
    int parent{-1};
    Vec3 world{};
};

struct PrimSurface {
    size_t meshIndex{};
    size_t primIndex{};
    int nodeIndex{-1};
    std::string name;
    bool rigid{false};
    std::vector<Vec3> positions;
    std::vector<uint32_t> triangles;
};

struct LoftCurveInfo {
    std::string name;
    std::string side; // "center", "left", "right"
    std::vector<Vec3> pts;
};

Vec3 samplePolyline(const std::vector<Vec3>& pts, double u) {
    if (pts.empty()) return {};
    if (pts.size() == 1 || u <= 0.0) return pts.front();
    if (u >= 1.0) return pts.back();
    std::vector<double> cum(pts.size(), 0.0);
    for (size_t i = 1; i < pts.size(); ++i) cum[i] = cum[i - 1] + vLen(vSub(pts[i], pts[i - 1]));
    const double total = cum.back();
    if (total <= 1e-9) return pts.front();
    const double target = u * total;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        if (target <= cum[i + 1]) {
            const double span = std::max(1e-9, cum[i + 1] - cum[i]);
            return vLerp(pts[i], pts[i + 1], (target - cum[i]) / span);
        }
    }
    return pts.back();
}

std::vector<LoftCurveInfo> extractLoftCurves(const J& glbJson, const std::string& specPath) {
    std::vector<LoftCurveInfo> out;
    if (glbJson.contains("asset") && glbJson["asset"].contains("extras") &&
        glbJson["asset"]["extras"].contains("forge_loft_skeleton")) {
        for (const J& item : glbJson["asset"]["extras"]["forge_loft_skeleton"]) {
            LoftCurveInfo c;
            c.name = item.value("name", "");
            c.side = item.value("side", "center");
            for (const J& st : item.value("stations_m", J::array())) {
                if (st.size() >= 3) c.pts.push_back({st[0].get<double>(), st[1].get<double>(), st[2].get<double>()});
            }
            if (c.pts.size() >= 2) out.push_back(std::move(c));
        }
    }
    if (!out.empty() || specPath.empty()) return out;

    std::ifstream in(specPath);
    if (!in) throw std::invalid_argument("creature-rig: cannot open --spec " + specPath);
    const J spec = J::parse(in);
    const bool has2D = spec.contains("side") && spec.contains("front");
    double sx = 0, sy = 0, sp = 1, fp = 1, sgn = 1;
    if (has2D) {
        sx = spec["side"]["origin_px"][0].get<double>();
        sy = spec["side"]["origin_px"][1].get<double>();
        sp = spec["side"]["pixels_per_meter"].get<double>();
        fp = spec["front"]["pixels_per_meter"].get<double>();
        if (spec["side"].value("faces", "left") == "right") sgn = -1.0;
    }
    for (const J& entry : spec.value("parts", J::array())) {
        if (entry.value("cut", false)) continue;
        std::vector<Vec3> pts;
        for (const J& s : entry.value("stations", J::array())) {
            if (s.is_array() && s.size() >= 5) {
                if (has2D) pts.push_back({s[3].get<double>() / fp, (sy - s[1].get<double>()) / sp, sgn * (sx - s[0].get<double>()) / sp});
                else pts.push_back({s[0].get<double>(), s[1].get<double>(), s[2].get<double>()});
            } else if (s.is_object() && s.contains("at_m")) {
                pts.push_back({s["at_m"][0].get<double>(), s["at_m"][1].get<double>(), s["at_m"][2].get<double>()});
            }
        }
        if (pts.size() < 2) continue;
        const std::string nm = entry.value("name", "");
        if (entry.value("mirror", false)) {
            out.push_back({nm, "left", pts});
            std::vector<Vec3> rpts = pts;
            for (Vec3& p : rpts) p.x = -p.x;
            out.push_back({nm, "right", std::move(rpts)});
        } else {
            out.push_back({nm, "center", std::move(pts)});
        }
    }
    return out;
}

// Count floor-touching connected clusters to distinguish quadrupeds, winged bipeds, and arachnids.
std::vector<Vec3> findGroundClusters(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi) {
    const double H = std::max(1e-4, hi.y - lo.y);
    const double yMax = lo.y + 0.085 * H;
    std::vector<Vec3> lowPts;
    for (const Vec3& p : pts) if (p.y <= yMax) lowPts.push_back(p);
    const double mergeR = std::max(0.035 * H, 0.04 * std::max(hi.x - lo.x, hi.z - lo.z));
    std::vector<Vec3> centers;
    std::vector<size_t> counts;
    for (const Vec3& p : lowPts) {
        int best = -1;
        double bestD = mergeR;
        for (size_t c = 0; c < centers.size(); ++c) {
            const double d = std::hypot(p.x - centers[c].x, p.z - centers[c].z);
            if (d < bestD) bestD = d, best = int(c);
        }
        if (best < 0) {
            centers.push_back(p);
            counts.push_back(1);
        } else {
            const double n = double(counts[size_t(best)]);
            centers[size_t(best)] = vScale(vAdd(vScale(centers[size_t(best)], n), p), 1.0 / (n + 1.0));
            counts[size_t(best)]++;
        }
    }
    return centers;
}

std::string detectCreatureArchetype(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi) {
    const double W = hi.x - lo.x, H = std::max(1e-4, hi.y - lo.y), L = hi.z - lo.z;
    const auto clusters = findGroundClusters(pts, lo, hi);
    if (clusters.size() >= 6 && W > 1.15 * H) return "arachnid";
    // Check wide high wing span with <= 2 ground feet
    double upperWLo = 1e9, upperWHi = -1e9;
    for (const Vec3& p : pts) {
        if (p.y > lo.y + 0.42 * H) {
            upperWLo = std::min(upperWLo, p.x);
            upperWHi = std::max(upperWHi, p.x);
        }
    }
    if (clusters.size() <= 3 && (upperWHi - upperWLo) > 1.35 * H && W > 1.25 * L) return "winged";
    return "quadruped";
}

// Detect whether creature faces +Z (ReferenceReview / ReferenceLoft default) or -Z (procedural Recipe default).
double detectForwardZSign(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi, const std::vector<LoftCurveInfo>& loft) {
    const LoftCurveInfo *headCurve = nullptr, *barrelCurve = nullptr;
    for (const auto& c : loft) {
        if (c.name == "barrel" || c.name == "torso" || c.name == "body") barrelCurve = &c;
        if (c.name == "skull" || c.name == "head" || c.name == "face" || c.name == "muzzle" || c.name == "neck") headCurve = &c;
    }
    if (headCurve && barrelCurve) {
        const double hz = samplePolyline(headCurve->pts, 0.5).z;
        const double bz = samplePolyline(barrelCurve->pts, 0.5).z;
        if (std::fabs(hz - bz) > 1e-3) return hz > bz ? 1.0 : -1.0;
    }
    const double midZ = 0.5 * (lo.z + hi.z);
    const double spanZ = std::max(1e-4, hi.z - lo.z);
    double maxYPos = lo.y, maxYNeg = lo.y;
    for (const Vec3& p : pts) {
        if (p.z > midZ + 0.12 * spanZ) maxYPos = std::max(maxYPos, p.y);
        if (p.z < midZ - 0.12 * spanZ) maxYNeg = std::max(maxYNeg, p.y);
    }
    if (std::fabs(maxYPos - maxYNeg) > 0.03 * (hi.y - lo.y)) {
        return maxYPos >= maxYNeg ? 1.0 : -1.0;
    }
    return 1.0;
}

std::vector<CJoint> buildQuadrupedJoints(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi,
                                         double fwdZ, const std::vector<LoftCurveInfo>& loft) {
    const double H = std::max(1e-4, hi.y - lo.y);
    const double L = std::max(1e-4, hi.z - lo.z);
    const double W = std::max(1e-4, hi.x - lo.x);

    auto findCurve = [&](std::initializer_list<const char*> names, const std::string& side = "") -> const LoftCurveInfo* {
        for (const char* nm : names) {
            for (const auto& c : loft) {
                if (c.name == nm && (side.empty() || c.side == side)) return &c;
            }
        }
        return nullptr;
    };

    auto boxCentroid = [&](double x0, double x1, double y0, double y1, double z0, double z1, Vec3 fb) {
        if (x0 > x1) std::swap(x0, x1);
        if (y0 > y1) std::swap(y0, y1);
        if (z0 > z1) std::swap(z0, z1);
        Vec3 sum{0, 0, 0};
        size_t cnt = 0;
        for (const Vec3& p : pts) {
            if (p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 && p.z >= z0 && p.z <= z1) {
                sum = vAdd(sum, p);
                ++cnt;
            }
        }
        return cnt ? vScale(sum, 1.0 / double(cnt)) : fb;
    };

    const double zMid = 0.5 * (lo.z + hi.z);
    const double zFrontGuess = zMid + fwdZ * 0.24 * L;
    const double zBackGuess = zMid - fwdZ * 0.24 * L;
    const double legXGuess = std::max(0.06 * H, 0.24 * W);

    // Trunk & Neck & Head
    Vec3 hips{}, spine{}, spine1{}, chest{}, neck{}, neck1{}, head{}, jaw{};
    if (const auto* barrel = findCurve({"barrel", "torso", "trunk"})) {
        // Orient barrel from rear (-fwdZ) to front (+fwdZ)
        std::vector<Vec3> bpts = barrel->pts;
        if ((bpts.front().z - bpts.back().z) * fwdZ > 0.0) std::reverse(bpts.begin(), bpts.end());
        hips = samplePolyline(bpts, 0.08);
        spine = samplePolyline(bpts, 0.36);
        spine1 = samplePolyline(bpts, 0.66);
        chest = samplePolyline(bpts, 0.94);
    } else {
        const double spineY = lo.y + 0.52 * H;
        hips = boxCentroid(-0.22 * W, 0.22 * W, lo.y + 0.35 * H, lo.y + 0.72 * H, zMid - fwdZ * 0.12 * L, zMid - fwdZ * 0.45 * L, {0, spineY, zBackGuess});
        chest = boxCentroid(-0.22 * W, 0.22 * W, lo.y + 0.35 * H, lo.y + 0.72 * H, zMid + fwdZ * 0.05 * L, zMid + fwdZ * 0.36 * L, {0, spineY + 0.02 * H, zFrontGuess});
        hips.x = chest.x = 0.0;
        spine = vLerp(hips, chest, 0.34);
        spine1 = vLerp(hips, chest, 0.68);
    }

    if (const auto* nk = findCurve({"neck"})) {
        std::vector<Vec3> npts = nk->pts;
        if (vLen(vSub(npts.front(), chest)) > vLen(vSub(npts.back(), chest))) std::reverse(npts.begin(), npts.end());
        neck = samplePolyline(npts, 0.18);
        neck1 = samplePolyline(npts, 0.62);
        head = samplePolyline(npts, 1.0);
    } else {
        neck = {0.0, chest.y + 0.07 * H, chest.z + fwdZ * 0.05 * L};
        neck1 = {0.0, chest.y + 0.15 * H, chest.z + fwdZ * 0.11 * L};
        head = boxCentroid(-0.25 * W, 0.25 * W, chest.y + 0.06 * H, hi.y, chest.z + fwdZ * 0.08 * L, zMid + fwdZ * 0.52 * L,
                           {0.0, std::min(hi.y - 0.10 * H, chest.y + 0.22 * H), chest.z + fwdZ * 0.18 * L});
        head.x = 0.0;
    }

    if (const auto* fc = findCurve({"face", "muzzle", "snout", "skull"})) {
        std::vector<Vec3> fpts = fc->pts;
        if ((fpts.back().z - fpts.front().z) * fwdZ < 0.0) std::reverse(fpts.begin(), fpts.end());
        head = vLerp(head, samplePolyline(fpts, 0.15), 0.65);
        jaw = samplePolyline(fpts, 0.78);
        jaw.y -= 0.02 * H;
    } else {
        jaw = {0.0, head.y - 0.055 * H, head.z + fwdZ * 0.08 * L};
    }

    std::vector<CJoint> joints = {
        {"Hips", -1, hips},     // 0
        {"Spine", 0, spine},    // 1
        {"Spine1", 1, spine1},  // 2
        {"Chest", 2, chest},    // 3
        {"Neck", 3, neck},      // 4
        {"Neck1", 4, neck1},    // 5
        {"Head", 5, head},      // 6
        {"Jaw", 6, jaw},        // 7
    };

    // Optional LeftEar / RightEar when loft has "ear" or mesh rises substantially above Head
    const auto* earL = findCurve({"ear", "horn"}, "left");
    const auto* earR = findCurve({"ear", "horn"}, "right");
    if (earL && earR) {
        const int eL1 = int(joints.size());
        joints.push_back({"LeftEar", 6, samplePolyline(earL->pts, 0.12)});
        joints.push_back({"LeftEarTip", eL1, samplePolyline(earL->pts, 0.78)});
        const int eR1 = int(joints.size());
        joints.push_back({"RightEar", 6, samplePolyline(earR->pts, 0.12)});
        joints.push_back({"RightEarTip", eR1, samplePolyline(earR->pts, 0.78)});
    } else if (hi.y > head.y + 0.11 * H) {
        const Vec3 eL = boxCentroid(0.015 * W, hi.x, head.y + 0.04 * H, hi.y, head.z - 0.15 * L, head.z + 0.15 * L, {0.06 * H, head.y + 0.06 * H, head.z});
        if (eL.y > head.y + 0.05 * H) {
            joints.push_back({"LeftEar", 6, {eL.x * 0.75, head.y + 0.03 * H, eL.z}});
            joints.push_back({"RightEar", 6, {-eL.x * 0.75, head.y + 0.03 * H, eL.z}});
        }
    }

    auto addLegChain = [&](const std::string& prefix, int attachParent, bool front, double signX) {
        const std::string sideName = signX > 0 ? "left" : "right";
        const auto* legC = front ? findCurve({"front_leg", "foreleg"}, sideName) : findCurve({"hind_leg", "back_leg"}, sideName);
        const auto* hoofC = front ? findCurve({"front_hoof", "front_foot", "front_paw"}, sideName)
                                  : findCurve({"hind_hoof", "hind_foot", "hind_paw"}, sideName);

        Vec3 top{}, midUpper{}, midLower{}, ankle{}, foot{};
        if (legC) {
            std::vector<Vec3> lpts = legC->pts;
            if (lpts.front().y < lpts.back().y) std::reverse(lpts.begin(), lpts.end());
            top = samplePolyline(lpts, 0.0);
            midUpper = samplePolyline(lpts, 0.30);
            midLower = samplePolyline(lpts, 0.62);
            ankle = samplePolyline(lpts, 0.90);
            foot = hoofC ? samplePolyline(hoofC->pts, 0.85) : samplePolyline(lpts, 1.0);
        } else {
            const double zA = front ? zMid : zMid;
            const double zB = front ? (zMid + fwdZ * 0.52 * L) : (zMid - fwdZ * 0.52 * L);
            const double xA = signX > 0 ? 0.005 * W : lo.x;
            const double xB = signX > 0 ? hi.x : -0.005 * W;
            foot = boxCentroid(xA, xB, lo.y, lo.y + 0.10 * H, zA, zB, {signX * legXGuess, lo.y + 0.03 * H, front ? zFrontGuess : zBackGuess});
            ankle = boxCentroid(xA, xB, lo.y + 0.10 * H, lo.y + 0.22 * H, foot.z - 0.12 * L, foot.z + 0.12 * L, {foot.x, lo.y + 0.14 * H, foot.z});
            midLower = boxCentroid(xA, xB, lo.y + 0.22 * H, lo.y + 0.36 * H, foot.z - 0.14 * L, foot.z + 0.14 * L, {foot.x, lo.y + 0.28 * H, foot.z - (front ? 0.0 : fwdZ * 0.02 * L)});
            const double attachY = front ? chest.y : hips.y;
            top = {foot.x * 0.82, attachY - 0.03 * H, vLerp(foot, front ? chest : hips, 0.5).z};
            midUpper = vLerp(top, midLower, 0.45);
        }

        const int j0 = int(joints.size());
        joints.push_back({prefix + (front ? "Scapula" : "Hip"), attachParent, top});
        joints.push_back({prefix + "Leg", j0, midUpper});
        joints.push_back({prefix + (front ? "Knee" : "Hock"), j0 + 1, midLower});
        joints.push_back({prefix + "Fetlock", j0 + 2, ankle});
        joints.push_back({prefix + "Hoof", j0 + 3, foot});
    };

    addLegChain("FrontLeft", 3, true, +1.0);
    addLegChain("FrontRight", 3, true, -1.0);
    addLegChain("BackLeft", 0, false, +1.0);
    addLegChain("BackRight", 0, false, -1.0);

    // Optional Tail1..3
    const auto* tailC = findCurve({"tail"});
    const auto* tuftC = findCurve({"tuft", "tail_tip"});
    if (tailC) {
        std::vector<Vec3> tpts = tailC->pts;
        if (tuftC) tpts.insert(tpts.end(), tuftC->pts.begin(), tuftC->pts.end());
        const int t0 = int(joints.size());
        joints.push_back({"Tail1", 0, samplePolyline(tpts, 0.05)});
        joints.push_back({"Tail2", t0, samplePolyline(tpts, 0.48)});
        joints.push_back({"Tail3", t0 + 1, samplePolyline(tpts, 0.88)});
    } else {
        const double rearExtent = fwdZ > 0 ? (hips.z - lo.z) : (hi.z - hips.z);
        if (rearExtent > 0.14 * L) {
            const int t0 = int(joints.size());
            joints.push_back({"Tail1", 0, {0.0, hips.y + 0.02 * H, hips.z - fwdZ * 0.30 * rearExtent}});
            joints.push_back({"Tail2", t0, {0.0, hips.y - 0.05 * H, hips.z - fwdZ * 0.65 * rearExtent}});
            joints.push_back({"Tail3", t0 + 1, {0.0, hips.y - 0.12 * H, hips.z - fwdZ * 0.92 * rearExtent}});
        }
    }
    return joints;
}

std::vector<CJoint> buildWingedJoints(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi, double fwdZ) {
    const double H = std::max(1e-4, hi.y - lo.y);
    const double W = std::max(1e-4, hi.x - lo.x);
    const double L = std::max(1e-4, hi.z - lo.z);
    const double zMid = 0.5 * (lo.z + hi.z);
    Vec3 lTip{0, lo.y + 0.6 * H, zMid}, rTip{0, lo.y + 0.6 * H, zMid};
    for (const Vec3& p : pts) {
        if (p.x > lTip.x) lTip = p;
        if (p.x < rTip.x) rTip = p;
    }
    const double bodyY = lo.y + 0.56 * H;
    std::vector<CJoint> j = {
        {"Hips", -1, {0, bodyY - 0.04 * H, zMid - fwdZ * 0.10 * L}},
        {"Spine", 0, {0, bodyY, zMid}},
        {"Chest", 1, {0, bodyY + 0.04 * H, zMid + fwdZ * 0.08 * L}},
        {"Neck", 2, {0, bodyY + 0.14 * H, zMid + fwdZ * 0.16 * L}},
        {"Head", 3, {0, std::min(hi.y - 0.05 * H, bodyY + 0.22 * H), zMid + fwdZ * 0.26 * L}},
    };
    auto addWing = [&](const std::string& pfx, Vec3 tip, double sx) {
        const Vec3 sh{sx * 0.08 * W, bodyY + 0.04 * H, zMid + fwdZ * 0.05 * L};
        const int b = int(j.size());
        j.push_back({pfx + "WingShoulder", 2, sh});
        j.push_back({pfx + "WingElbow", b, vLerp(sh, tip, 0.34)});
        j.push_back({pfx + "WingWrist", b + 1, vLerp(sh, tip, 0.68)});
        j.push_back({pfx + "WingTip", b + 2, tip});
    };
    addWing("Left", lTip, +1.0);
    addWing("Right", rTip, -1.0);
    for (int side = 0; side < 2; ++side) {
        const double sx = side == 0 ? 1.0 : -1.0;
        const std::string pfx = side == 0 ? "Left" : "Right";
        const int b = int(j.size());
        j.push_back({pfx + "Leg", 0, {sx * 0.07 * H, bodyY - 0.10 * H, zMid - fwdZ * 0.05 * L}});
        j.push_back({pfx + "Knee", b, {sx * 0.07 * H, lo.y + 0.22 * H, zMid - fwdZ * 0.07 * L}});
        j.push_back({pfx + "Foot", b + 1, {sx * 0.08 * H, lo.y + 0.03 * H, zMid}});
    }
    const int t0 = int(j.size());
    j.push_back({"Tail1", 0, {0, bodyY - 0.05 * H, zMid - fwdZ * 0.25 * L}});
    j.push_back({"Tail2", t0, {0, bodyY - 0.08 * H, zMid - fwdZ * 0.44 * L}});
    return j;
}

std::vector<CJoint> buildArachnidJoints(const std::vector<Vec3>& pts, Vec3 lo, Vec3 hi, double fwdZ) {
    const double H = std::max(1e-4, hi.y - lo.y);
    const double W = std::max(1e-4, hi.x - lo.x);
    const double L = std::max(1e-4, hi.z - lo.z);
    const double zMid = 0.5 * (lo.z + hi.z);
    const double bodyY = lo.y + 0.45 * H;
    std::vector<CJoint> j = {
        {"Cephalothorax", -1, {0, bodyY, zMid + fwdZ * 0.06 * L}},
        {"Abdomen", 0, {0, bodyY + 0.05 * H, zMid - fwdZ * 0.24 * L}},
        {"Head", 0, {0, bodyY - 0.02 * H, zMid + fwdZ * 0.22 * L}},
    };
    const double zOffsets[4] = {0.18, 0.06, -0.06, -0.18};
    for (int pairIdx = 0; pairIdx < 4; ++pairIdx) {
        for (int side = 0; side < 2; ++side) {
            const double sx = side == 0 ? 1.0 : -1.0;
            const std::string pfx = (side == 0 ? "LeftLeg" : "RightLeg") + std::to_string(pairIdx + 1);
            const double zBase = zMid + fwdZ * zOffsets[pairIdx] * L;
            Vec3 tip{sx * 0.46 * W, lo.y + 0.02 * H, zBase + fwdZ * zOffsets[pairIdx] * 0.4 * L};
            double bestScore = -1e9;
            for (const Vec3& p : pts) {
                if (p.x * sx <= 0.1 * W || p.y > lo.y + 0.18 * H) continue;
                const double score = std::fabs(p.x) - 1.6 * std::fabs(p.z - tip.z);
                if (score > bestScore) bestScore = score, tip = p;
            }
            const Vec3 coxa{sx * 0.10 * W, bodyY - 0.02 * H, zBase};
            const Vec3 femur{sx * 0.25 * W, std::min(hi.y, bodyY + 0.22 * H), 0.5 * (zBase + tip.z)};
            const Vec3 tibia{sx * 0.38 * W, lo.y + 0.24 * H, vLerp(coxa, tip, 0.78).z};
            const int b = int(j.size());
            j.push_back({pfx + "Coxa", 0, coxa});
            j.push_back({pfx + "Femur", b, femur});
            j.push_back({pfx + "Tibia", b + 1, tibia});
            j.push_back({pfx + "Tarsus", b + 2, tip});
        }
    }
    return j;
}

double pointSegmentDist(Vec3 p, Vec3 a, Vec3 b) {
    const Vec3 ab = vSub(b, a);
    const double l2 = vDot(ab, ab);
    const double t = l2 > 1e-14 ? std::clamp(vDot(vSub(p, a), ab) / l2, 0.0, 1.0) : 0.0;
    return vLen(vSub(p, vAdd(a, vScale(ab, t))));
}

struct Influence4 {
    std::array<uint16_t, 4> j{{0, 0, 0, 0}};
    std::array<float, 4> w{{1.f, 0.f, 0.f, 0.f}};
};

// Geodesic surface-graph Dijkstra bone-segment heat weights + Laplacian relaxation.
std::vector<Influence4> computeGeodesicSkinWeights(const PrimSurface& surf, const std::vector<CJoint>& joints) {
    const size_t nV = surf.positions.size();
    const size_t nJ = joints.size();
    std::vector<Influence4> out(nV);
    if (nV == 0 || nJ == 0) return out;

    if (surf.rigid) {
        Vec3 center{0, 0, 0};
        for (const Vec3& p : surf.positions) center = vAdd(center, p);
        center = vScale(center, 1.0 / double(nV));
        size_t bestJ = 0;
        double bestD = 1e30;
        for (size_t j = 0; j < nJ; ++j) {
            const double d = vLen(vSub(center, joints[j].world));
            if (d < bestD) bestD = d, bestJ = j;
        }
        for (Influence4& inf : out) inf.j = {uint16_t(bestJ), 0, 0, 0}, inf.w = {1.f, 0.f, 0.f, 0.f};
        return out;
    }

    // Weld coincident UV-seam vertices so geodesics cross UV chart seams seamlessly!
    auto keyOf = [](Vec3 p) -> std::array<int64_t, 3> {
        return {std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)};
    };
    std::map<std::array<int64_t, 3>, uint32_t> weldMap;
    std::vector<Vec3> wPos;
    std::vector<uint32_t> vToW(nV, 0);
    for (size_t v = 0; v < nV; ++v) {
        auto [it, ins] = weldMap.emplace(keyOf(surf.positions[v]), uint32_t(wPos.size()));
        if (ins) wPos.push_back(surf.positions[v]);
        vToW[v] = it->second;
    }
    const size_t nW = wPos.size();
    std::vector<std::vector<std::pair<uint32_t, float>>> adj(nW);
    for (size_t t = 0; t + 2 < surf.triangles.size(); t += 3) {
        const uint32_t tri[3] = {vToW[surf.triangles[t]], vToW[surf.triangles[t + 1]], vToW[surf.triangles[t + 2]]};
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tri[k], b = tri[(k + 1) % 3];
            if (a == b) continue;
            const float d = float(vLen(vSub(wPos[a], wPos[b])));
            adj[a].push_back({b, d});
            adj[b].push_back({a, d});
        }
    }

    // Define bone segment [segA[j], segB[j]] for each joint j.
    std::vector<std::vector<int>> children(nJ);
    for (size_t j = 0; j < nJ; ++j) {
        if (joints[j].parent >= 0) children[size_t(joints[j].parent)].push_back(int(j));
    }
    std::vector<Vec3> segA(nJ), segB(nJ);
    std::vector<double> segScale(nJ, 0.05);
    for (size_t j = 0; j < nJ; ++j) {
        segA[j] = joints[j].world;
        if (children[j].size() == 1) {
            segB[j] = joints[size_t(children[j][0])].world;
        } else if (children[j].size() > 1) {
            // Branching hub (Chest, Hips, Head): short central hub segment toward primary spine/neck child
            segB[j] = vLerp(joints[j].world, joints[size_t(children[j][0])].world, 0.55);
        } else if (joints[j].parent >= 0) {
            const Vec3 dir = vSub(joints[j].world, joints[size_t(joints[j].parent)].world);
            segB[j] = vAdd(joints[j].world, vScale(dir, 0.35));
        } else {
            segB[j] = joints[j].world;
        }
        segScale[j] = std::max(0.025, vLen(vSub(segB[j], segA[j])));
    }

    // Seed each bone on its closest surface vertices and propagate geodesic distance via Dijkstra.
    std::vector<std::vector<float>> weights(nW, std::vector<float>(nJ, 0.0f));
    std::vector<float> dist(nW);
    using QItem = std::pair<float, uint32_t>;

    for (size_t j = 0; j < nJ; ++j) {
        double minEuclid = 1e30;
        std::vector<float> euclid(nW);
        for (size_t v = 0; v < nW; ++v) {
            const double d = pointSegmentDist(wPos[v], segA[j], segB[j]);
            euclid[v] = float(d);
            minEuclid = std::min(minEuclid, d);
        }
        const float seedBand = float(minEuclid * 1.45 + 0.018);
        std::fill(dist.begin(), dist.end(), 1e30f);
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        for (size_t v = 0; v < nW; ++v) {
            if (euclid[v] <= seedBand) {
                dist[v] = euclid[v];
                pq.push({dist[v], uint32_t(v)});
            }
        }
        const float cutoff = float(std::max(0.35, segScale[j] * 4.5));
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u] + 1e-6f || d > cutoff) continue;
            for (const auto& [nb, len] : adj[u]) {
                // Penalize crossing the X=0 midline slightly for left/right paired limbs
                const float nd = d + len;
                if (nd < dist[nb]) {
                    dist[nb] = nd;
                    pq.push({nd, nb});
                }
            }
        }
        const double sigma = std::max(0.022, segScale[j] * 0.55);
        for (size_t v = 0; v < nW; ++v) {
            // Blend 85% geodesic + 15% Euclidean fallback for disconnected sub-islands (teeth/eyes/tack).
            const double effD = (dist[v] < 1e20f) ? double(dist[v]) : double(euclid[v]) * 2.5;
            const double ratio = std::max(0.08, effD / sigma);
            weights[v][j] = float(1.0 / std::pow(ratio, 3.4));
        }
    }

    // Smooth weights along the welded surface graph so shoulders, hips, and neck blend organically.
    for (int pass = 0; pass < 8; ++pass) {
        std::vector<std::vector<float>> nextW = weights;
        for (size_t v = 0; v < nW; ++v) {
            if (adj[v].empty()) continue;
            for (size_t j = 0; j < nJ; ++j) {
                double sum = weights[v][j] * 2.0;
                double cnt = 2.0;
                for (const auto& [nb, _] : adj[v]) {
                    sum += weights[nb][j];
                    cnt += 1.0;
                }
                nextW[v][j] = float(sum / cnt);
            }
        }
        weights = std::move(nextW);
    }

    for (size_t v = 0; v < nV; ++v) {
        const auto& wv = weights[vToW[v]];
        std::vector<std::pair<float, uint16_t>> ranked;
        ranked.reserve(nJ);
        for (size_t j = 0; j < nJ; ++j) {
            if (wv[j] > 1e-6f) ranked.push_back({std::pow(wv[j], 1.18f), uint16_t(j)});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        Influence4 inf;
        const size_t kMax = std::min<size_t>(4, ranked.size());
        double sum = 0.0;
        for (size_t k = 0; k < kMax; ++k) sum += ranked[k].first;
        if (sum > 1e-9) {
            for (size_t k = 0; k < kMax; ++k) {
                inf.j[k] = ranked[k].second;
                inf.w[k] = float(ranked[k].first / sum);
            }
        }
        out[v] = inf;
    }
    return out;
}

struct ClipTrack {
    int jointIndex{};
    std::string path; // "rotation" or "translation"
    std::vector<double> values;
};

struct ProceduralClip {
    std::string name;
    std::vector<double> times;
    std::vector<ClipTrack> tracks;
};

std::vector<Vec3> evalSkinnedPositions(const PrimSurface& surf, const std::vector<Influence4>& skin,
                                       const std::vector<CJoint>& joints, const std::vector<Quat>& localRots,
                                       Vec3 rootOffset = {0, 0, 0}) {
    const size_t nJ = joints.size();
    std::vector<Quat> worldRot(nJ, {0, 0, 0, 1});
    std::vector<Vec3> worldPos(nJ);
    for (size_t j = 0; j < nJ; ++j) {
        if (joints[j].parent < 0) {
            worldRot[j] = localRots[j];
            worldPos[j] = vAdd(joints[j].world, rootOffset);
        } else {
            const size_t p = size_t(joints[j].parent);
            const Vec3 restRel = vSub(joints[j].world, joints[p].world);
            worldPos[j] = vAdd(worldPos[p], qRotate(worldRot[p], restRel));
            worldRot[j] = qMul(worldRot[p], localRots[j]);
        }
    }
    std::vector<Vec3> out(surf.positions.size());
    for (size_t v = 0; v < surf.positions.size(); ++v) {
        const Influence4& inf = skin[v];
        Vec3 acc{0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            if (inf.w[size_t(k)] <= 0.0f) continue;
            const size_t j = inf.j[size_t(k)];
            const Vec3 posed = vAdd(worldPos[j], qRotate(worldRot[j], vSub(surf.positions[v], joints[j].world)));
            acc = vAdd(acc, vScale(posed, inf.w[size_t(k)]));
        }
        out[v] = acc;
    }
    return out;
}

void writeMotionStripPNG(const std::string& glbPath, int animIndex, double duration,
                         double yawDeg, bool clay, const std::string& outPng) {
    const int cols = 6;
    std::vector<double> sampleTimes;
    for (int i = 0; i < cols; ++i) sampleTimes.push_back(duration * (double(i) + 0.5) / double(cols));
    ReviewPoses poses = loadReviewPoses(glbPath, animIndex, sampleTimes);
    const int cellW = 360, cellH = 380;
    ReviewPictureOptions picOpts;
    picOpts.yawDeg = yawDeg;
    picOpts.pitchDeg = 8.0;
    picOpts.width = cellW;
    picOpts.height = cellH;
    picOpts.clay = clay;
    picOpts.normalMaps = !clay;

    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const auto& framePos : poses.positions) {
        for (const Vec3& p : framePos) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
    }
    picOpts.centre = vScale(vAdd(lo, hi), 0.5);
    picOpts.widthM = 1.15 * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});

    std::vector<uint8_t> strip(size_t(cellW * cols) * size_t(cellH) * 3, clay ? 255 : 26);
    for (int i = 0; i < cols; ++i) {
        ReviewScene frameScene = poses.scene;
        frameScene.positions = poses.positions[size_t(i)];
        frameScene.normals = poses.normals[size_t(i)];
        const std::vector<uint8_t> cell = renderReviewPicture(frameScene, picOpts);
        for (int y = 0; y < cellH; ++y) {
            std::copy_n(&cell[size_t(y * cellW) * 3], size_t(cellW * 3),
                        &strip[(size_t(y) * size_t(cellW * cols) + size_t(i * cellW)) * 3]);
        }
    }
    writeReviewPNG(outPng, cellW * cols, cellH, 3, strip);
}

} // namespace

nlohmann::json rigCreatureModel(const std::string& inputPath, const std::string& outputPath,
                                const CreatureRigOptions& options) {
    Editor editor(inputPath);
    J& json = editor.json;
    if (!json.contains("meshes") || json["meshes"].empty()) {
        throw std::invalid_argument("creature-rig: model has no meshes");
    }
    const auto worldMats = editor.worldMatrices();
    const std::set<std::string> rigidNames(options.rigid.begin(), options.rigid.end());

    std::vector<PrimSurface> surfaces;
    std::vector<Vec3> bodyPoints;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};

    for (size_t m = 0; m < json["meshes"].size(); ++m) {
        const std::string meshName = glbedit::meshNameOf(json, m);
        const int nodeIdx = glbedit::nodeOfMesh(json, m);
        const Matrix wm = (nodeIdx >= 0 && size_t(nodeIdx) < worldMats.size()) ? worldMats[size_t(nodeIdx)] : glbedit::identity();
        J& prims = json["meshes"][m]["primitives"];
        for (size_t p = 0; p < prims.size(); ++p) {
            J& prim = prims[p];
            if (prim.value("mode", 4) != 4 || !prim["attributes"].contains("POSITION") || !prim.contains("indices")) continue;
            const Stream pos = editor.read(prim["attributes"]["POSITION"].get<size_t>());
            const Stream idx = editor.read(prim["indices"].get<size_t>());
            PrimSurface surf;
            surf.meshIndex = m;
            surf.primIndex = p;
            surf.nodeIndex = nodeIdx;
            surf.name = meshName;
            surf.rigid = rigidNames.count(meshName) > 0;
            surf.positions.resize(pos.count);
            for (size_t v = 0; v < pos.count; ++v) {
                const double x = pos.at(v, 0), y = pos.at(v, 1), z = pos.at(v, 2);
                const Vec3 wp{wm[0] * x + wm[4] * y + wm[8] * z + wm[12],
                              wm[1] * x + wm[5] * y + wm[9] * z + wm[13],
                              wm[2] * x + wm[6] * y + wm[10] * z + wm[14]};
                surf.positions[v] = wp;
                if (!surf.rigid) {
                    bodyPoints.push_back(wp);
                    lo = {std::min(lo.x, wp.x), std::min(lo.y, wp.y), std::min(lo.z, wp.z)};
                    hi = {std::max(hi.x, wp.x), std::max(hi.y, wp.y), std::max(hi.z, wp.z)};
                }
            }
            surf.triangles.resize(idx.count);
            for (size_t i = 0; i < idx.count; ++i) surf.triangles[i] = uint32_t(idx.values[i]);
            // Bake world transform into mesh positions/normals if node had local TRS so skinning operates cleanly in world space.
            if (nodeIdx >= 0) {
                J& nd = json["nodes"][size_t(nodeIdx)];
                if (nd.contains("matrix") || nd.contains("translation") || nd.contains("rotation") || nd.contains("scale")) {
                    Stream bakedPos;
                    bakedPos.componentType = 5126;
                    bakedPos.components = 3;
                    bakedPos.type = "VEC3";
                    bakedPos.count = surf.positions.size();
                    bakedPos.values.resize(bakedPos.count * 3);
                    for (size_t v = 0; v < surf.positions.size(); ++v) {
                        bakedPos.at(v, 0) = surf.positions[v].x;
                        bakedPos.at(v, 1) = surf.positions[v].y;
                        bakedPos.at(v, 2) = surf.positions[v].z;
                    }
                    prim["attributes"]["POSITION"] = editor.add(bakedPos, 34962, true);
                    nd.erase("matrix");
                    nd.erase("translation");
                    nd.erase("rotation");
                    nd.erase("scale");
                }
            }
            surfaces.push_back(std::move(surf));
        }
    }
    if (bodyPoints.empty()) throw std::invalid_argument("creature-rig: no deformable body geometry found");

    const auto loftCurves = extractLoftCurves(json, options.specPath);
    const std::string arch = (options.archetype.empty() || options.archetype == "auto")
                                 ? detectCreatureArchetype(bodyPoints, lo, hi)
                                 : options.archetype;
    const double fwdZ = detectForwardZSign(bodyPoints, lo, hi, loftCurves);

    std::vector<CJoint> joints;
    if (arch == "quadruped") {
        joints = buildQuadrupedJoints(bodyPoints, lo, hi, fwdZ, loftCurves);
    } else if (arch == "winged") {
        joints = buildWingedJoints(bodyPoints, lo, hi, fwdZ);
    } else if (arch == "arachnid") {
        joints = buildArachnidJoints(bodyPoints, lo, hi, fwdZ);
    } else {
        throw std::invalid_argument("creature-rig: unknown archetype '" + arch + "' (expected auto, quadruped, winged, or arachnid)");
    }

    // Compute geodesic surface-distance skinning per primitive and attach JOINTS_0 + WEIGHTS_0.
    std::vector<std::vector<Influence4>> allSkins(surfaces.size());
    for (size_t s = 0; s < surfaces.size(); ++s) {
        allSkins[s] = computeGeodesicSkinWeights(surfaces[s], joints);
        Stream jStream, wStream;
        jStream.componentType = 5123; // UNSIGNED_SHORT
        jStream.components = 4;
        jStream.type = "VEC4";
        jStream.count = allSkins[s].size();
        jStream.values.resize(jStream.count * 4);

        wStream.componentType = 5126; // FLOAT
        wStream.components = 4;
        wStream.type = "VEC4";
        wStream.count = allSkins[s].size();
        wStream.values.resize(wStream.count * 4);

        for (size_t v = 0; v < allSkins[s].size(); ++v) {
            for (int k = 0; k < 4; ++k) {
                jStream.at(v, k) = allSkins[s][v].j[size_t(k)];
                wStream.at(v, k) = allSkins[s][v].w[size_t(k)];
            }
        }
        J& prim = json["meshes"][surfaces[s].meshIndex]["primitives"][surfaces[s].primIndex];
        prim["attributes"]["JOINTS_0"] = editor.add(jStream, 34962);
        prim["attributes"]["WEIGHTS_0"] = editor.add(wStream, 34962);
    }

    // Append Armature + joint nodes + glTF skin.
    if (!json.contains("nodes")) json["nodes"] = J::array();
    if (!json.contains("skins")) json["skins"] = J::array();
    const size_t armatureNode = json["nodes"].size();
    json["nodes"].push_back({{"name", "Armature"}, {"children", J::array()}});
    const size_t sceneIdx = json.value("scene", size_t(0));
    json["scenes"][sceneIdx]["nodes"].push_back(armatureNode);

    std::vector<size_t> jointNodes(joints.size());
    for (size_t j = 0; j < joints.size(); ++j) {
        jointNodes[j] = json["nodes"].size();
        const Vec3 rel = joints[j].parent < 0 ? joints[j].world : vSub(joints[j].world, joints[size_t(joints[j].parent)].world);
        json["nodes"].push_back({
            {"name", joints[j].name},
            {"translation", {rel.x, rel.y, rel.z}},
            {"rotation", {0.0, 0.0, 0.0, 1.0}},
        });
    }
    for (size_t j = 0; j < joints.size(); ++j) {
        const size_t parentNode = joints[j].parent < 0 ? armatureNode : jointNodes[size_t(joints[j].parent)];
        if (!json["nodes"][parentNode].contains("children")) json["nodes"][parentNode]["children"] = J::array();
        json["nodes"][parentNode]["children"].push_back(jointNodes[j]);
    }

    // Inverse bind matrices: identity rotation with translation = -joint.world.
    Stream ibm;
    ibm.componentType = 5126;
    ibm.components = 16;
    ibm.type = "MAT4";
    ibm.count = joints.size();
    ibm.values.assign(joints.size() * 16, 0.0);
    for (size_t j = 0; j < joints.size(); ++j) {
        ibm.at(j, 0) = 1.0;
        ibm.at(j, 5) = 1.0;
        ibm.at(j, 10) = 1.0;
        ibm.at(j, 12) = -joints[j].world.x;
        ibm.at(j, 13) = -joints[j].world.y;
        ibm.at(j, 14) = -joints[j].world.z;
        ibm.at(j, 15) = 1.0;
    }
    const size_t skinIndex = json["skins"].size();
    J jointNodeList = J::array();
    for (size_t n : jointNodes) jointNodeList.push_back(n);
    json["skins"].push_back({
        {"name", arch + "_skin"},
        {"skeleton", armatureNode},
        {"inverseBindMatrices", editor.add(ibm, 0)},
        {"joints", jointNodeList},
    });
    for (const PrimSurface& surf : surfaces) {
        if (surf.nodeIndex >= 0) json["nodes"][size_t(surf.nodeIndex)]["skin"] = skinIndex;
    }

    auto findJ = [&](const std::string& nm) -> int {
        for (size_t j = 0; j < joints.size(); ++j) if (joints[j].name == nm) return int(j);
        return -1;
    };

    // Build procedural trial clips & one-joint-at-a-time diagnostic metrics!
    J jointChecks = J::array();
    double worst99thStretch = 1.0;
    std::vector<ProceduralClip> clips;

    if (options.trialClips) {
        const double H = std::max(1e-4, hi.y - lo.y);
        const double twoPi = 6.2831853071795864769;
        // Note: rotation around +X by (-fwdZ * deg) swings a downward-hanging leg FORWARD (+fwdZ)!
        const double swingFwd = -fwdZ;

        if (arch == "quadruped") {
            // 1. 4-beat natural quadruped walk (BL=0, FL=0.25, BR=0.50, FR=0.75)
            auto makeGait = [&](const std::string& clipName, double dur, double flPhase, double frPhase,
                                double blPhase, double brPhase, double strideDeg, double bobAmp) {
                ProceduralClip clip;
                clip.name = clipName;
                const int F = 25;
                for (int f = 0; f < F; ++f) clip.times.push_back(dur * double(f) / double(F - 1));
                std::map<int, std::vector<Quat>> rotTracks;
                std::vector<Vec3> rootTrans(F, joints[0].world);

                auto addLegGait = [&](const std::string& pfx, bool front, double phase0) {
                    const int jScap = findJ(pfx + (front ? "Scapula" : "Hip"));
                    const int jUpper = findJ(pfx + "Leg");
                    const int jMid = findJ(pfx + (front ? "Knee" : "Hock"));
                    const int jFet = findJ(pfx + "Fetlock");
                    const int jHoof = findJ(pfx + "Hoof");
                    for (int f = 0; f < F; ++f) {
                        const double u = std::fmod(double(f) / double(F - 1) + phase0, 1.0);
                        const double ph = u * twoPi;
                        // Smooth swing-stance cycle: sin(ph) swings leg forward/back; max(0, cos(ph)) lifts knee/hock during forward swing!
                        const double swing = std::sin(ph);
                        const double lift = std::pow(std::max(0.0, std::cos(ph)), 1.4);
                        const double scapDeg = strideDeg * 0.22 * swing;
                        const double upperDeg = strideDeg * 0.78 * swing + (front ? 12.0 : 8.0) * lift;
                        const double midDeg = front ? (-36.0 * lift) : (34.0 * lift);
                        const double fetDeg = -18.0 * lift;
                        const double hoofDeg = -(scapDeg + upperDeg + midDeg + fetDeg) * (1.0 - 0.55 * lift);
                        if (jScap >= 0) rotTracks[jScap].push_back(qAxisAngle({1, 0, 0}, swingFwd * scapDeg));
                        if (jUpper >= 0) rotTracks[jUpper].push_back(qAxisAngle({1, 0, 0}, swingFwd * upperDeg));
                        if (jMid >= 0) rotTracks[jMid].push_back(qAxisAngle({1, 0, 0}, swingFwd * midDeg));
                        if (jFet >= 0) rotTracks[jFet].push_back(qAxisAngle({1, 0, 0}, swingFwd * fetDeg));
                        if (jHoof >= 0) rotTracks[jHoof].push_back(qAxisAngle({1, 0, 0}, swingFwd * hoofDeg));
                    }
                };
                addLegGait("FrontLeft", true, flPhase);
                addLegGait("FrontRight", true, frPhase);
                addLegGait("BackLeft", false, blPhase);
                addLegGait("BackRight", false, brPhase);

                const int jSpine = findJ("Spine"), jNeck = findJ("Neck"), jHead = findJ("Head");
                const int jEarL = findJ("LeftEar"), jEarR = findJ("RightEar");
                const int jTail1 = findJ("Tail1"), jTail2 = findJ("Tail2");
                for (int f = 0; f < F; ++f) {
                    const double ph = (double(f) / double(F - 1)) * twoPi;
                    rootTrans[size_t(f)].y = joints[0].world.y + bobAmp * H * std::sin(2.0 * ph);
                    rotTracks[0].push_back(qAxisAngle({0, 0, 1}, 2.2 * std::sin(ph)));
                    if (jSpine >= 0) rotTracks[jSpine].push_back(qAxisAngle({1, 0, 0}, swingFwd * 2.0 * std::cos(2.0 * ph)));
                    if (jNeck >= 0) rotTracks[jNeck].push_back(qAxisAngle({1, 0, 0}, swingFwd * 4.5 * std::sin(2.0 * ph)));
                    if (jHead >= 0) rotTracks[jHead].push_back(qAxisAngle({1, 0, 0}, -swingFwd * 3.5 * std::sin(2.0 * ph)));
                    if (jEarL >= 0) rotTracks[jEarL].push_back(qAxisAngle({1, 0, 0}, -swingFwd * 5.0 * std::cos(2.0 * ph)));
                    if (jEarR >= 0) rotTracks[jEarR].push_back(qAxisAngle({1, 0, 0}, swingFwd * 5.0 * std::cos(2.0 * ph)));
                    if (jTail1 >= 0) rotTracks[jTail1].push_back(qMul(qAxisAngle({1, 0, 0}, -swingFwd * 8.0), qAxisAngle({0, 0, 1}, 9.0 * std::sin(ph))));
                    if (jTail2 >= 0) rotTracks[jTail2].push_back(qAxisAngle({0, 0, 1}, 12.0 * std::sin(ph - 0.7)));
                }
                ClipTrack tr;
                tr.jointIndex = 0;
                tr.path = "translation";
                for (const Vec3& p : rootTrans) tr.values.insert(tr.values.end(), {p.x, p.y, p.z});
                clip.tracks.push_back(std::move(tr));
                for (auto& [ji, qs] : rotTracks) {
                    ClipTrack rt;
                    rt.jointIndex = ji;
                    rt.path = "rotation";
                    for (const Quat& q : qs) rt.values.insert(rt.values.end(), {q[0], q[1], q[2], q[3]});
                    clip.tracks.push_back(std::move(rt));
                }
                clips.push_back(std::move(clip));
            };

            makeGait("trial_walk", 1.6, 0.25, 0.75, 0.0, 0.50, 22.0, 0.012);
            makeGait("trial_trot", 1.0, 0.0, 0.50, 0.50, 0.0, 28.0, 0.022);

            // 3. Idle look + ear perk + tail swish
            ProceduralClip idle;
            idle.name = "trial_idle_look";
            const int F = 25;
            for (int f = 0; f < F; ++f) idle.times.push_back(2.4 * double(f) / double(F - 1));
            std::map<int, std::vector<Quat>> rotTracks;
            const int jNeck = findJ("Neck"), jNeck1 = findJ("Neck1"), jHead = findJ("Head"), jJaw = findJ("Jaw");
            const int jEarL = findJ("LeftEar"), jEarR = findJ("RightEar"), jTail1 = findJ("Tail1"), jTail2 = findJ("Tail2");
            for (int f = 0; f < F; ++f) {
                const double ph = (double(f) / double(F - 1)) * twoPi;
                if (jNeck >= 0) rotTracks[jNeck].push_back(qAxisAngle({0, 1, 0}, 8.0 * std::sin(ph)));
                if (jNeck1 >= 0) rotTracks[jNeck1].push_back(qAxisAngle({0, 1, 0}, 10.0 * std::sin(ph)));
                if (jHead >= 0) rotTracks[jHead].push_back(qMul(qAxisAngle({0, 1, 0}, 12.0 * std::sin(ph)), qAxisAngle({1, 0, 0}, swingFwd * 5.0 * std::sin(2.0 * ph))));
                if (jJaw >= 0) rotTracks[jJaw].push_back(qAxisAngle({1, 0, 0}, -swingFwd * 4.0 * std::max(0.0, std::sin(2.0 * ph))));
                if (jEarL >= 0) rotTracks[jEarL].push_back(qAxisAngle({0, 1, 0}, 16.0 * std::sin(2.0 * ph)));
                if (jEarR >= 0) rotTracks[jEarR].push_back(qAxisAngle({0, 1, 0}, -14.0 * std::cos(2.0 * ph)));
                if (jTail1 >= 0) rotTracks[jTail1].push_back(qAxisAngle({0, 0, 1}, 14.0 * std::sin(ph)));
                if (jTail2 >= 0) rotTracks[jTail2].push_back(qAxisAngle({0, 0, 1}, 18.0 * std::sin(ph - 0.8)));
            }
            for (auto& [ji, qs] : rotTracks) {
                ClipTrack rt{ji, "rotation", {}};
                for (const Quat& q : qs) rt.values.insert(rt.values.end(), {q[0], q[1], q[2], q[3]});
                idle.tracks.push_back(std::move(rt));
            }
            clips.push_back(std::move(idle));
        } else if (arch == "winged") {
            ProceduralClip flap;
            flap.name = "trial_flap";
            const int F = 25;
            for (int f = 0; f < F; ++f) flap.times.push_back(1.2 * double(f) / double(F - 1));
            std::map<int, std::vector<Quat>> rotTracks;
            for (int f = 0; f < F; ++f) {
                const double ph = (double(f) / double(F - 1)) * twoPi;
                const double s = std::sin(ph), fold = std::max(0.0, -std::cos(ph));
                for (int side = 0; side < 2; ++side) {
                    const double sx = side == 0 ? 1.0 : -1.0;
                    const std::string pfx = side == 0 ? "Left" : "Right";
                    if (int j = findJ(pfx + "WingShoulder"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 0, 1}, sx * 36.0 * s));
                    if (int j = findJ(pfx + "WingElbow"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 0, 1}, sx * (18.0 * s - 24.0 * fold)));
                    if (int j = findJ(pfx + "WingWrist"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 0, 1}, sx * (-16.0 * fold)));
                }
            }
            for (auto& [ji, qs] : rotTracks) {
                ClipTrack rt{ji, "rotation", {}};
                for (const Quat& q : qs) rt.values.insert(rt.values.end(), {q[0], q[1], q[2], q[3]});
                flap.tracks.push_back(std::move(rt));
            }
            clips.push_back(std::move(flap));
        } else {
            ProceduralClip scuttle;
            scuttle.name = "trial_walk";
            const int F = 25;
            for (int f = 0; f < F; ++f) scuttle.times.push_back(1.0 * double(f) / double(F - 1));
            std::map<int, std::vector<Quat>> rotTracks;
            for (int f = 0; f < F; ++f) {
                const double ph = (double(f) / double(F - 1)) * twoPi;
                for (int pairIdx = 0; pairIdx < 4; ++pairIdx) {
                    for (int side = 0; side < 2; ++side) {
                        const double sx = side == 0 ? 1.0 : -1.0;
                        const double groupPhase = ((pairIdx + side) % 2) ? (ph + 3.14159265358979323846) : ph;
                        const std::string pfx = (side == 0 ? "LeftLeg" : "RightLeg") + std::to_string(pairIdx + 1);
                        if (int j = findJ(pfx + "Coxa"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 1, 0}, sx * 16.0 * std::sin(groupPhase)));
                        if (int j = findJ(pfx + "Femur"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 0, 1}, sx * 18.0 * std::max(0.0, std::cos(groupPhase))));
                        if (int j = findJ(pfx + "Tibia"); j >= 0) rotTracks[j].push_back(qAxisAngle({0, 0, 1}, -sx * 16.0 * std::max(0.0, std::cos(groupPhase))));
                    }
                }
            }
            for (auto& [ji, qs] : rotTracks) {
                ClipTrack rt{ji, "rotation", {}};
                for (const Quat& q : qs) rt.values.insert(rt.values.end(), {q[0], q[1], q[2], q[3]});
                scuttle.tracks.push_back(std::move(rt));
            }
            clips.push_back(std::move(scuttle));
        }

        // One-joint-at-a-time diagnostic clip + edge-stretch verification on the main deformable surface!
        size_t mainSurf = 0;
        for (size_t s = 0; s < surfaces.size(); ++s) {
            if (!surfaces[s].rigid && surfaces[s].positions.size() > surfaces[mainSurf].positions.size()) mainSurf = s;
        }
        const PrimSurface& bodySurf = surfaces[mainSurf];
        std::vector<std::pair<uint32_t, uint32_t>> uniqueEdges;
        {
            std::set<std::pair<uint32_t, uint32_t>> seenE;
            for (size_t t = 0; t + 2 < bodySurf.triangles.size(); t += 3) {
                const uint32_t tri[3] = {bodySurf.triangles[t], bodySurf.triangles[t + 1], bodySurf.triangles[t + 2]};
                for (int k = 0; k < 3; ++k) {
                    const auto key = std::minmax(tri[k], tri[(k + 1) % 3]);
                    if (key.first != key.second && seenE.insert(key).second) uniqueEdges.push_back(key);
                }
            }
        }
        const double minStretchRestEdge = std::max(1e-4, 0.0012 * H);

        ProceduralClip eachJoint;
        eachJoint.name = "trial_each_joint";
        const double stepDur = 0.36;
        std::vector<int> testJoints;
        for (size_t j = 1; j < joints.size(); ++j) testJoints.push_back(int(j));
        const size_t totalKeys = testJoints.size() * 2 + 1;
        for (size_t k = 0; k < totalKeys; ++k) eachJoint.times.push_back(double(k) * (stepDur * 0.5));
        std::map<int, std::vector<Quat>> eachTracks;
        for (int j : testJoints) eachTracks[j].assign(totalKeys, {0, 0, 0, 1});

        for (size_t idx = 0; idx < testJoints.size(); ++idx) {
            const int j = testJoints[idx];
            const std::string& nm = joints[size_t(j)].name;
            Vec3 axis{1, 0, 0};
            double deg = swingFwd * 26.0;
            if (nm.find("Wing") != std::string::npos) {
                axis = {0, 0, 1};
                deg = (nm.find("Left") != std::string::npos ? 28.0 : -28.0);
            } else if (nm.find("Tail") != std::string::npos) {
                axis = {0, 0, 1};
                deg = 22.0;
            } else if (nm.find("Ear") != std::string::npos) {
                axis = {0, 1, 0};
                deg = 22.0;
            }
            const Quat bent = qAxisAngle(axis, deg);
            eachTracks[j][idx * 2 + 1] = bent;

            std::vector<Quat> poseRots(joints.size(), {0, 0, 0, 1});
            poseRots[size_t(j)] = bent;
            const auto posedPts = evalSkinnedPositions(bodySurf, allSkins[mainSurf], joints, poseRots);
            std::vector<double> stretches;
            stretches.reserve(uniqueEdges.size());
            double worstEdge = 1.0;
            for (const auto& [a, b] : uniqueEdges) {
                const double restL = vLen(vSub(bodySurf.positions[a], bodySurf.positions[b]));
                if (restL < minStretchRestEdge) continue;
                const double s = vLen(vSub(posedPts[a], posedPts[b])) / restL;
                stretches.push_back(s);
                worstEdge = std::max(worstEdge, s);
            }
            double p99 = 1.0;
            if (!stretches.empty()) {
                std::sort(stretches.begin(), stretches.end());
                p99 = stretches[std::min(stretches.size() - 1, stretches.size() * 99 / 100)];
            }
            worst99thStretch = std::max(worst99thStretch, p99);
            jointChecks.push_back({
                {"joint", nm},
                {"at_seconds", round3(eachJoint.times[idx * 2 + 1])},
                {"edge_stretch_99th", round3(p99)},
                {"edge_stretch_worst", round3(worstEdge)},
            });
        }
        for (auto& [ji, qs] : eachTracks) {
            ClipTrack rt{ji, "rotation", {}};
            for (const Quat& q : qs) rt.values.insert(rt.values.end(), {q[0], q[1], q[2], q[3]});
            eachJoint.tracks.push_back(std::move(rt));
        }
        clips.push_back(std::move(eachJoint));
    }

    if (!clips.empty()) {
        if (!json.contains("animations")) json["animations"] = J::array();
        for (const ProceduralClip& clip : clips) {
            Stream timeStream;
            timeStream.componentType = 5126;
            timeStream.components = 1;
            timeStream.type = "SCALAR";
            timeStream.count = clip.times.size();
            timeStream.values = clip.times;
            const size_t timeAcc = editor.add(timeStream, 0, true);

            J samplers = J::array(), channels = J::array();
            for (const ClipTrack& tr : clip.tracks) {
                Stream valStream;
                valStream.componentType = 5126;
                valStream.components = (tr.path == "rotation") ? 4 : 3;
                valStream.type = (tr.path == "rotation") ? "VEC4" : "VEC3";
                valStream.count = clip.times.size();
                valStream.values = tr.values;
                const size_t outAcc = editor.add(valStream, 0);
                const size_t sampIdx = samplers.size();
                samplers.push_back({{"input", timeAcc}, {"output", outAcc}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", sampIdx}, {"target", {{"node", jointNodes[size_t(tr.jointIndex)]}, {"path", tr.path}}}});
            }
            json["animations"].push_back({{"name", clip.name}, {"samplers", samplers}, {"channels", channels}});
        }
    }

    editor.write(outputPath);

    J picturesWritten = J::array();
    if (!options.picturesDirectory.empty() && !clips.empty()) {
        std::filesystem::create_directories(options.picturesDirectory);
        const size_t baseAnim = json["animations"].size() - clips.size();
        const double picYaw = (fwdZ > 0) ? 52.0 : 128.0; // clear three-quarter side view of all 4 legs!
        for (size_t c = 0; c < clips.size(); ++c) {
            const double dur = clips[c].times.empty() ? 1.0 : clips[c].times.back();
            const std::string colPng = (std::filesystem::path(options.picturesDirectory) / (clips[c].name + ".png")).string();
            const std::string clayPng = (std::filesystem::path(options.picturesDirectory) / (clips[c].name + "-clay.png")).string();
            writeMotionStripPNG(outputPath, int(baseAnim + c), dur, picYaw, false, colPng);
            writeMotionStripPNG(outputPath, int(baseAnim + c), dur, picYaw, true, clayPng);
            picturesWritten.push_back(colPng);
            picturesWritten.push_back(clayPng);
        }
    }

    J jointNames = J::array();
    for (const CJoint& j : joints) jointNames.push_back(j.name);

    return {
        {"ok", true},
        {"schema", "forge.creature-rig/1"},
        {"model", outputPath},
        {"archetype", arch},
        {"forward_z", fwdZ > 0 ? "+Z" : "-Z"},
        {"used_loft_landmarks", !loftCurves.empty()},
        {"joints_count", joints.size()},
        {"joints", jointNames},
        {"edge_stretch_99th_worst_joint", round3(worst99thStretch)},
        {"each_joint_alone", jointChecks},
        {"pictures", picturesWritten},
    };
}

} // namespace forge
