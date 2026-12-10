#include "forge/Portable.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include "forge/blender/HeatWeightsOps.hpp"
#include "forge/blender/SemanticSegment.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

std::string toLowerCopy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

bool isHangingClothName(const std::string& rawName) {
    const std::string n = toLowerCopy(rawName);
    static const char* kCloth[] = {
        "skirt", "cowl", "cape", "cloak", "robe", "tunic", "scarf", "sash",
        "hem", "apron", "mantle", "drape", "coat", "cloth", "poncho", "tabard", "loincloth"
    };
    for (const char* kw : kCloth) if (n.find(kw) != std::string::npos) return true;
    return false;
}

bool isRigidAttachmentName(const std::string& rawName) {
    if (isHangingClothName(rawName)) return false;
    const std::string n = toLowerCopy(rawName);
    static const char* kRigid[] = {
        "sword", "katana", "dagger", "blade", "knife", "axe", "spear", "staff",
        "bow", "quiver", "gun", "rifle", "pistol", "shield", "scabbard", "sheath",
        "handle", "hilt", "tonfa", "nunchaku", "holster", "weapon",
        "belt", "buckle", "pouch", "carrier", "retainer", "pack", "backpack",
        "bag", "satchel", "canteen", "tongue", "flap", "strap",
        "armor", "armour", "plate", "pauldron", "greave", "bracer", "gauntlet",
        "cuirass", "breastplate", "helmet", "helm", "visor", "mask", "crown",
        "badge", "medal", "emblem"
    };
    for (const char* kw : kRigid) if (n.find(kw) != std::string::npos) return true;
    return false;
}

// Returns digit family: 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky, -1=non-finger
int fingerDigitFamily(const std::string& rawName) {
    const std::string n = toLowerCopy(rawName);
    if (n.find("thumb") != std::string::npos) return 0;
    if (n.find("index") != std::string::npos) return 1;
    if (n.find("middle") != std::string::npos) return 2;
    if (n.find("ring") != std::string::npos) return 3;
    if (n.find("pinky") != std::string::npos || n.find("little") != std::string::npos) return 4;
    return -1;
}

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double vLen2(Vec3 a) { return vDot(a, a); }
double vLen(Vec3 a) { return std::sqrt(vLen2(a)); }
Vec3 vNorm(Vec3 a, Vec3 fb = {0, 1, 0}) {
    const double l = vLen(a);
    return l > 1e-12 ? vScale(a, 1.0 / l) : fb;
}

using Quat = std::array<double, 4>; // [x, y, z, w]

Quat qIdent() { return {0.0, 0.0, 0.0, 1.0}; }
Quat qNorm(Quat q) {
    const double l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return l > 1e-12 ? Quat{q[0] / l, q[1] / l, q[2] / l, q[3] / l} : qIdent();
}
Quat qConj(Quat q) { return {-q[0], -q[1], -q[2], q[3]}; }
Quat qMul(Quat a, Quat b) {
    return qNorm({
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    });
}
Vec3 qRot(Quat q, Vec3 v) {
    const Vec3 u{q[0], q[1], q[2]};
    const Vec3 t = vScale(vCross(u, v), 2.0);
    return vAdd(v, vAdd(vScale(t, q[3]), vCross(u, t)));
}
Quat qAxisAngle(Vec3 axis, double rad) {
    const Vec3 u = vNorm(axis, {1, 0, 0});
    const double s = std::sin(0.5 * rad);
    return qNorm({u.x * s, u.y * s, u.z * s, std::cos(0.5 * rad)});
}
Quat qFromTo(Vec3 from, Vec3 to) {
    const Vec3 a = vNorm(from, {0, 1, 0}), b = vNorm(to, {0, 1, 0});
    const double d = std::clamp(vDot(a, b), -1.0, 1.0);
    if (d > 0.999999) return qIdent();
    if (d < -0.999999) {
        Vec3 ortho = std::fabs(a.x) < 0.9 ? vCross({1, 0, 0}, a) : vCross({0, 0, 1}, a);
        return qAxisAngle(ortho, kPi);
    }
    const Vec3 c = vCross(a, b);
    return qNorm({c.x, c.y, c.z, 1.0 + d});
}
Quat qSlerp(Quat a, Quat b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0) { b = {-b[0], -b[1], -b[2], -b[3]}; dot = -dot; }
    if (dot > 0.9995) {
        return qNorm({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                      a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])});
    }
    const double theta0 = std::acos(std::clamp(dot, -1.0, 1.0));
    const double theta = theta0 * t;
    const double s0 = std::cos(theta) - dot * std::sin(theta) / std::sin(theta0);
    const double s1 = std::sin(theta) / std::sin(theta0);
    return qNorm({s0 * a[0] + s1 * b[0], s0 * a[1] + s1 * b[1], s0 * a[2] + s1 * b[2], s0 * a[3] + s1 * b[3]});
}

Vec3 qToEulerXYZDeg(Quat q) {
    q = qNorm(q);
    const double sinr = 2.0 * (q[3] * q[0] + q[1] * q[2]);
    const double cosr = 1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1]);
    const double rx = std::atan2(sinr, cosr);
    const double sinp = std::clamp(2.0 * (q[3] * q[1] - q[2] * q[0]), -1.0, 1.0);
    const double ry = std::asin(sinp);
    const double siny = 2.0 * (q[3] * q[2] + q[0] * q[1]);
    const double cosy = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]);
    const double rz = std::atan2(siny, cosy);
    return {rx * 180.0 / kPi, ry * 180.0 / kPi, rz * 180.0 / kPi};
}

Quat qFromEulerXYZDeg(Vec3 deg) {
    const Quat qx = qAxisAngle({1, 0, 0}, deg.x * kPi / 180.0);
    const Quat qy = qAxisAngle({0, 1, 0}, deg.y * kPi / 180.0);
    const Quat qz = qAxisAngle({0, 0, 1}, deg.z * kPi / 180.0);
    return qMul(qz, qMul(qy, qx));
}

glbedit::Matrix trsMatrixColMajorDouble(Vec3 t, Quat q, Vec3 s = {1, 1, 1}) {
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    return {(1 - 2 * (y * y + z * z)) * s.x, 2 * (x * y + z * w) * s.x, 2 * (x * z - y * w) * s.x, 0,
            2 * (x * y - z * w) * s.y, (1 - 2 * (x * x + z * z)) * s.y, 2 * (y * z + x * w) * s.y, 0,
            2 * (x * z + y * w) * s.z, 2 * (y * z - x * w) * s.z, (1 - 2 * (x * x + y * y)) * s.z, 0,
            t.x, t.y, t.z, 1};
}

Vec3 transformPointColMajor(const glbedit::Matrix& m, Vec3 p) {
    return {
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
    };
}

std::array<float, 16> trsMatrixColMajor(Vec3 t, Quat q, Vec3 s = {1, 1, 1}) {
    const auto m = trsMatrixColMajorDouble(t, q, s);
    std::array<float, 16> out{};
    for (size_t i = 0; i < 16; ++i) out[i] = float(m[i]);
    return out;
}

std::array<float, 16> invertAffineRigidOrUniform(Vec3 pos, Quat rot) {
    // Inverse of `T(pos) * R(rot)` is `R(rot)^T * T(-pos)`
    const Quat invQ = qConj(qNorm(rot));
    const Vec3 invT = vScale(qRot(invQ, pos), -1.0);
    auto m = trsMatrixColMajor(invT, invQ, {1, 1, 1});
    // Wait: `trs(invT, invQ)` is `T(invT) * R(invQ)`, whereas `R(invQ) * T(-pos)` has translation `invT` AND rotation `invQ`!
    // Yes! `(R * v + pos)^{-1}(x) = R^T (x - pos) = R^T x + (-R^T pos) = R(invQ) x + invT`!
    return m;
}

struct PoseJointState {
    std::string name;
    int parent{-1};
    Vec3 restLocalT{};
    Quat restLocalR{0, 0, 0, 1};
    Vec3 localT{};
    Quat localR{0, 0, 0, 1};
    Vec3 localS{1, 1, 1};
    Vec3 worldT{};
    Quat worldR{0, 0, 0, 1};
};

void updateForwardKinematics(std::vector<PoseJointState>& joints) {
    // Topological order pass (handle any parent ordering safely via visited recursion)
    std::vector<uint8_t> done(joints.size(), 0);
    auto evalJ = [&](auto& self, size_t j) -> void {
        if (done[j]) return;
        const int p = joints[j].parent;
        if (p >= 0 && size_t(p) < joints.size()) {
            self(self, size_t(p));
            joints[j].worldR = qMul(joints[size_t(p)].worldR, joints[j].localR);
            const Vec3 scaledLocal{joints[j].localT.x * joints[size_t(p)].localS.x,
                                   joints[j].localT.y * joints[size_t(p)].localS.y,
                                   joints[j].localT.z * joints[size_t(p)].localS.z};
            joints[j].worldT = vAdd(joints[size_t(p)].worldT, qRot(joints[size_t(p)].worldR, scaledLocal));
        } else {
            joints[j].worldR = joints[j].localR;
            joints[j].worldT = joints[j].localT;
        }
        done[j] = 1;
    };
    for (size_t j = 0; j < joints.size(); ++j) evalJ(evalJ, j);
}

void setJointWorldRotation(std::vector<PoseJointState>& joints, size_t j, Quat newWorldR) {
    const int p = joints[j].parent;
    if (p >= 0 && size_t(p) < joints.size()) {
        joints[j].localR = qMul(qConj(joints[size_t(p)].worldR), newWorldR);
    } else {
        joints[j].localR = qNorm(newWorldR);
    }
    updateForwardKinematics(joints);
}

Vec3 evalCatmullRom(const std::vector<Vec3>& pts, double u01) {
    if (pts.empty()) return {};
    if (pts.size() == 1) return pts[0];
    const double scaled = std::clamp(u01, 0.0, 1.0) * double(pts.size() - 1);
    const size_t seg = std::min(pts.size() - 2, size_t(std::floor(scaled)));
    const double t = scaled - double(seg);
    const Vec3 p0 = seg > 0 ? pts[seg - 1] : pts[0];
    const Vec3 p1 = pts[seg];
    const Vec3 p2 = pts[seg + 1];
    const Vec3 p3 = (seg + 2 < pts.size()) ? pts[seg + 2] : pts.back();
    const double t2 = t * t, t3 = t2 * t;
    auto comp = [&](double c0, double c1, double c2, double c3) {
        return 0.5 * ((2.0 * c1) + (-c0 + c2) * t + (2.0 * c0 - 5.0 * c1 + 4.0 * c2 - c3) * t2 +
                      (-c0 + 3.0 * c1 - 3.0 * c2 + c3) * t3);
    };
    return {comp(p0.x, p1.x, p2.x, p3.x), comp(p0.y, p1.y, p2.y, p3.y), comp(p0.z, p1.z, p2.z, p3.z)};
}

// Core single-frame constraint solver shared by both `RiggedModel` and GLB clip evaluators!
void solveFrameConstraints(std::vector<PoseJointState>& joints,
                           const J& constraints,
                           double& ioMaxPosErrMm,
                           double& ioMaxRotErrDeg,
                           size_t& ioLimitHits) {
    if (!constraints.is_array()) return;
    std::map<std::string, size_t> byName;
    for (size_t j = 0; j < joints.size(); ++j) byName[joints[j].name] = j;

    updateForwardKinematics(joints);

    for (const J& c : constraints) {
        if (!c.is_object() || !c.contains("type") || !c.contains("bone")) continue;
        const std::string type = c["type"].get<std::string>();
        const std::string boneName = c["bone"].get<std::string>();
        auto bit = byName.find(boneName);
        if (bit == byName.end()) continue;
        const size_t bi = bit->second;
        const double w = std::clamp(c.value("influence", 1.0), 0.0, 1.0);
        if (w <= 1e-6) continue;

        int ti = -1;
        if (c.contains("target") && c["target"].is_string()) {
            auto tit = byName.find(c["target"].get<std::string>());
            if (tit != byName.end()) ti = int(tit->second);
        }
        auto getTargetWorldPos = [&](Vec3 fallback) -> Vec3 {
            if (ti >= 0) return joints[size_t(ti)].worldT;
            if (c.contains("target_pos") && c["target_pos"].is_array() && c["target_pos"].size() >= 3) {
                return {c["target_pos"][0].get<double>(), c["target_pos"][1].get<double>(), c["target_pos"][2].get<double>()};
            }
            return fallback;
        };

        if (type == "copy_rotation" && ti >= 0) {
            const std::string axes = c.value("axes", "xyz");
            const double sc = c.value("scale", 1.0);
            const Vec3 srcE = qToEulerXYZDeg(joints[size_t(ti)].localR);
            Vec3 dstE = qToEulerXYZDeg(joints[bi].localR);
            if (axes.find('x') != std::string::npos) dstE.x = srcE.x * sc;
            if (axes.find('y') != std::string::npos) dstE.y = srcE.y * sc;
            if (axes.find('z') != std::string::npos) dstE.z = srcE.z * sc;
            const Quat goalQ = qFromEulerXYZDeg(dstE);
            joints[bi].localR = qSlerp(joints[bi].localR, goalQ, w);
            updateForwardKinematics(joints);
            const double angErr = 2.0 * std::acos(std::clamp(std::fabs(
                joints[bi].localR[0] * goalQ[0] + joints[bi].localR[1] * goalQ[1] +
                joints[bi].localR[2] * goalQ[2] + joints[bi].localR[3] * goalQ[3]), 0.0, 1.0)) * 180.0 / kPi;
            if (w > 0.99) ioMaxRotErrDeg = std::max(ioMaxRotErrDeg, angErr);
        } else if (type == "copy_location") {
            const std::string axes = c.value("axes", "xyz");
            const Vec3 tgtW = getTargetWorldPos(joints[bi].worldT);
            Vec3 goalW = joints[bi].worldT;
            if (axes.find('x') != std::string::npos) goalW.x = joints[bi].worldT.x + w * (tgtW.x - joints[bi].worldT.x);
            if (axes.find('y') != std::string::npos) goalW.y = joints[bi].worldT.y + w * (tgtW.y - joints[bi].worldT.y);
            if (axes.find('z') != std::string::npos) goalW.z = joints[bi].worldT.z + w * (tgtW.z - joints[bi].worldT.z);
            const int p = joints[bi].parent;
            if (p >= 0) {
                joints[bi].localT = qRot(qConj(joints[size_t(p)].worldR), vSub(goalW, joints[size_t(p)].worldT));
            } else {
                joints[bi].localT = goalW;
            }
            updateForwardKinematics(joints);
            if (w > 0.99) ioMaxPosErrMm = std::max(ioMaxPosErrMm, vLen(vSub(joints[bi].worldT, goalW)) * 1000.0);
        } else if (type == "limit_rotation") {
            Vec3 minD{-180, -180, -180}, maxD{180, 180, 180};
            if (c.contains("min_deg") && c["min_deg"].is_array() && c["min_deg"].size() >= 3)
                minD = {c["min_deg"][0].get<double>(), c["min_deg"][1].get<double>(), c["min_deg"][2].get<double>()};
            if (c.contains("max_deg") && c["max_deg"].is_array() && c["max_deg"].size() >= 3)
                maxD = {c["max_deg"][0].get<double>(), c["max_deg"][1].get<double>(), c["max_deg"][2].get<double>()};
            const Vec3 curE = qToEulerXYZDeg(joints[bi].localR);
            const Vec3 clE{std::clamp(curE.x, minD.x, maxD.x),
                           std::clamp(curE.y, minD.y, maxD.y),
                           std::clamp(curE.z, minD.z, maxD.z)};
            if (std::fabs(clE.x - curE.x) > 1e-3 || std::fabs(clE.y - curE.y) > 1e-3 || std::fabs(clE.z - curE.z) > 1e-3) {
                ++ioLimitHits;
            }
            joints[bi].localR = qSlerp(joints[bi].localR, qFromEulerXYZDeg(clE), w);
            updateForwardKinematics(joints);
        } else if (type == "damped_track") {
            const Vec3 tgtW = getTargetWorldPos(vAdd(joints[bi].worldT, {0, 0, 1}));
            const Vec3 dir = vSub(tgtW, joints[bi].worldT);
            if (vLen(dir) > 1e-6) {
                const std::string ta = c.value("track_axis", "+Y");
                Vec3 localAxis{0, 1, 0};
                if (ta == "+X") localAxis = {1, 0, 0};
                else if (ta == "-X") localAxis = {-1, 0, 0};
                else if (ta == "-Y") localAxis = {0, -1, 0};
                else if (ta == "+Z") localAxis = {0, 0, 1};
                else if (ta == "-Z") localAxis = {0, 0, -1};
                const Vec3 curAxisW = qRot(joints[bi].worldR, localAxis);
                const Quat swing = qFromTo(curAxisW, dir);
                const Quat goalW = qMul(swing, joints[bi].worldR);
                setJointWorldRotation(joints, bi, qSlerp(joints[bi].worldR, goalW, w));
                if (w > 0.99) {
                    const Vec3 afterAxisW = qRot(joints[bi].worldR, localAxis);
                    const double errDeg = std::acos(std::clamp(vDot(vNorm(afterAxisW), vNorm(dir)), -1.0, 1.0)) * 180.0 / kPi;
                    ioMaxRotErrDeg = std::max(ioMaxRotErrDeg, errDeg);
                }
            }
        } else if (type == "stretch_to") {
            const Vec3 tgtW = getTargetWorldPos(vAdd(joints[bi].worldT, {0, 0.2, 0}));
            const Vec3 diff = vSub(tgtW, joints[bi].worldT);
            const double dist = vLen(diff);
            const double restL = std::max(1e-4, c.value("rest_length_m", dist));
            if (dist > 1e-6) {
                const Vec3 curY = qRot(joints[bi].worldR, {0, 1, 0});
                const Quat goalW = qMul(qFromTo(curY, diff), joints[bi].worldR);
                setJointWorldRotation(joints, bi, qSlerp(joints[bi].worldR, goalW, w));
                const double sy = 1.0 + w * (dist / restL - 1.0);
                const double sxz = c.value("volume_preserve", true) ? (1.0 / std::sqrt(std::max(0.1, sy))) : 1.0;
                joints[bi].localS = {sxz, sy, sxz};
                updateForwardKinematics(joints);
            }
        } else if (type == "child_of" && ti >= 0) {
            const Vec3 goalT = joints[size_t(ti)].worldT;
            const Quat goalR = joints[size_t(ti)].worldR;
            setJointWorldRotation(joints, bi, qSlerp(joints[bi].worldR, goalR, w));
            const int p = joints[bi].parent;
            const Vec3 blendT = vAdd(joints[bi].worldT, vScale(vSub(goalT, joints[bi].worldT), w));
            joints[bi].localT = p >= 0 ? qRot(qConj(joints[size_t(p)].worldR), vSub(blendT, joints[size_t(p)].worldT)) : blendT;
            updateForwardKinematics(joints);
        } else if (type == "transform_remap" && ti >= 0) {
            const double sc = c.value("scale", 0.5);
            const Vec3 srcE = qToEulerXYZDeg(joints[size_t(ti)].localR);
            Vec3 dstE = qToEulerXYZDeg(joints[bi].localR);
            dstE.y += srcE.y * sc * w;
            joints[bi].localR = qFromEulerXYZDeg(dstE);
            updateForwardKinematics(joints);
        } else if (type == "ik") {
            // Buss & Kim (2005) Damped Least Squares (DLS) Jacobian Pseudo-Inverse Solver:
            // `dtheta = J^T (J J^T + lambda^2 I)^{-1} e` over `3 x (3 * chainLen)` rotational DOFs!
            const Vec3 goalW = getTargetWorldPos(joints[bi].worldT);
            const int chainLen = std::clamp(c.value("chain_length", 2), 1, 8);
            std::vector<size_t> chain; // from root of chain -> parent of effector `bi`, plus `bi` at end
            size_t cur = bi;
            chain.push_back(cur);
            for (int k = 0; k < chainLen; ++k) {
                const int p = joints[cur].parent;
                if (p < 0) break;
                cur = size_t(p);
                chain.push_back(cur);
            }
            std::reverse(chain.begin(), chain.end()); // `chain.back() == bi` (effector!)
            if (chain.size() >= 2) {
                const size_t nLinks = chain.size() - 1;
                std::vector<Quat> startLocalR(nLinks);
                for (size_t k = 0; k < nLinks; ++k) startLocalR[k] = joints[chain[k]].localR;

                // Optional pole target plane alignment on 2+ link chains before DLS polish
                if (nLinks >= 2 && (c.contains("pole_pos") || c.contains("pole_target"))) {
                    Vec3 poleW = vAdd(joints[chain[1]].worldT, {0, 0, 0.5});
                    if (c.contains("pole_target") && c["pole_target"].is_string() && byName.count(c["pole_target"].get<std::string>())) {
                        poleW = joints[byName[c["pole_target"].get<std::string>()]].worldT;
                    } else if (c.contains("pole_pos") && c["pole_pos"].is_array() && c["pole_pos"].size() >= 3) {
                        poleW = {c["pole_pos"][0].get<double>(), c["pole_pos"][1].get<double>(), c["pole_pos"][2].get<double>()};
                    }
                    const Vec3 rootP = joints[chain[0]].worldT;
                    const Vec3 midP = joints[chain[1]].worldT;
                    const Vec3 tipP = joints[bi].worldT;
                    const Vec3 axis = vNorm(vSub(tipP, rootP), {0, 1, 0});
                    const Vec3 curPlaneN = vCross(axis, vSub(midP, rootP));
                    const Vec3 desPlaneN = vCross(axis, vSub(poleW, rootP));
                    if (vLen(curPlaneN) > 1e-4 && vLen(desPlaneN) > 1e-4) {
                        const Quat twist = qFromTo(curPlaneN, desPlaneN);
                        setJointWorldRotation(joints, chain[0], qMul(twist, joints[chain[0]].worldR));
                    }
                }

                const int maxIter = std::clamp(c.value("iterations", 24), 4, 80);
                const double lambda = std::max(1e-3, c.value("damping", 0.06));
                const double lam2 = lambda * lambda;
                const size_t mCols = 3 * nLinks;

                for (int it = 0; it < maxIter; ++it) {
                    const Vec3 eff = joints[bi].worldT;
                    const Vec3 err = vSub(goalW, eff);
                    if (vLen(err) < 1e-5) break;

                    // Assemble `3 x mCols` geometric Jacobian `J`: column `3*k + a` is `axis_{k,a} x (eff - p_k)`
                    std::vector<std::array<double, 3>> Jcols(mCols);
                    for (size_t k = 0; k < nLinks; ++k) {
                        const size_t ji = chain[k];
                        const Vec3 r = vSub(eff, joints[ji].worldT);
                        const Vec3 axesW[3] = {
                            qRot(joints[ji].worldR, {1, 0, 0}),
                            qRot(joints[ji].worldR, {0, 1, 0}),
                            qRot(joints[ji].worldR, {0, 0, 1}),
                        };
                        for (int a = 0; a < 3; ++a) {
                            const Vec3 col = vCross(axesW[a], r);
                            Jcols[3 * k + size_t(a)] = {col.x, col.y, col.z};
                        }
                    }

                    // Compute `3 x 3` matrix `M = J J^T + lam2 * I` and invert analytically!
                    double M[3][3] = {{lam2, 0, 0}, {0, lam2, 0}, {0, 0, lam2}};
                    for (size_t col = 0; col < mCols; ++col) {
                        for (int r0 = 0; r0 < 3; ++r0)
                            for (int r1 = 0; r1 < 3; ++r1)
                                M[r0][r1] += Jcols[col][size_t(r0)] * Jcols[col][size_t(r1)];
                    }
                    // Invert symmetric 3x3 `M`
                    const double c00 = M[1][1] * M[2][2] - M[1][2] * M[2][1];
                    const double c01 = -(M[1][0] * M[2][2] - M[1][2] * M[2][0]);
                    const double c02 = M[1][0] * M[2][1] - M[1][1] * M[2][0];
                    const double c11 = M[0][0] * M[2][2] - M[0][2] * M[2][0];
                    const double c12 = -(M[0][0] * M[2][1] - M[0][1] * M[2][0]);
                    const double c22 = M[0][0] * M[1][1] - M[0][1] * M[1][0];
                    const double det = M[0][0] * c00 + M[0][1] * c01 + M[0][2] * c02;
                    if (std::fabs(det) < 1e-18) break;
                    const double invDet = 1.0 / det;
                    const double Minv[3][3] = {
                        {c00 * invDet, c01 * invDet, c02 * invDet},
                        {c01 * invDet, c11 * invDet, c12 * invDet},
                        {c02 * invDet, c12 * invDet, c22 * invDet},
                    };
                    const double eVec[3] = {err.x, err.y, err.z};
                    double u[3] = {0, 0, 0};
                    for (int r0 = 0; r0 < 3; ++r0)
                        for (int r1 = 0; r1 < 3; ++r1)
                            u[r0] += Minv[r0][r1] * eVec[r1];

                    // `dtheta_col = J_col^T * u`, clamped per iteration to `0.35 rad` for smooth convergence
                    for (size_t k = 0; k < nLinks; ++k) {
                        const size_t ji = chain[k];
                        double dth[3];
                        for (int a = 0; a < 3; ++a) {
                            const auto& jc = Jcols[3 * k + size_t(a)];
                            dth[a] = std::clamp(jc[0] * u[0] + jc[1] * u[1] + jc[2] * u[2], -0.35, 0.35);
                        }
                        const Quat dqLocal = qMul(qAxisAngle({0, 0, 1}, dth[2]),
                                                  qMul(qAxisAngle({0, 1, 0}, dth[1]), qAxisAngle({1, 0, 0}, dth[0])));
                        joints[ji].localR = qMul(joints[ji].localR, dqLocal);
                    }
                    updateForwardKinematics(joints);
                }

                if (w < 0.999) {
                    for (size_t k = 0; k < nLinks; ++k) {
                        joints[chain[k]].localR = qSlerp(startLocalR[k], joints[chain[k]].localR, w);
                    }
                    updateForwardKinematics(joints);
                }

                // Compute reachable distance error (if target is within total chain reach)
                double maxReach = 0.0;
                for (size_t k = 0; k < nLinks; ++k) {
                    maxReach += vLen(vSub(joints[chain[k + 1]].worldT, joints[chain[k]].worldT));
                }
                const double distFromRoot = vLen(vSub(goalW, joints[chain[0]].worldT));
                if (w > 0.99 && distFromRoot <= maxReach + 1e-4) {
                    ioMaxPosErrMm = std::max(ioMaxPosErrMm, vLen(vSub(joints[bi].worldT, goalW)) * 1000.0);
                }
            }
        } else if (type == "spline_ik" && c.contains("curve_points") && c["curve_points"].is_array() && c["curve_points"].size() >= 2) {
            std::vector<Vec3> pts;
            for (const J& p : c["curve_points"]) {
                if (p.is_array() && p.size() >= 3) pts.push_back({p[0].get<double>(), p[1].get<double>(), p[2].get<double>()});
            }
            const int chainLen = std::clamp(c.value("chain_length", 3), 1, 16);
            std::vector<size_t> chain;
            size_t cur = bi;
            chain.push_back(cur);
            for (int k = 0; k < chainLen; ++k) {
                const int p = joints[cur].parent;
                if (p < 0) break;
                cur = size_t(p);
                chain.push_back(cur);
            }
            std::reverse(chain.begin(), chain.end());
            if (chain.size() >= 2 && pts.size() >= 2) {
                const size_t nLinks = chain.size() - 1;
                for (size_t k = 0; k < nLinks; ++k) {
                    const double u0 = double(k) / double(nLinks);
                    const double u1 = double(k + 1) / double(nLinks);
                    const Vec3 c0 = evalCatmullRom(pts, u0);
                    const Vec3 c1 = evalCatmullRom(pts, u1);
                    const Vec3 curDir = vSub(joints[chain[k + 1]].worldT, joints[chain[k]].worldT);
                    const Vec3 desDir = vSub(c1, c0);
                    if (vLen(curDir) > 1e-6 && vLen(desDir) > 1e-6) {
                        const Quat swing = qFromTo(curDir, desDir);
                        setJointWorldRotation(joints, chain[k], qSlerp(joints[chain[k]].worldR, qMul(swing, joints[chain[k]].worldR), w));
                    }
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Card 3A: In-Memory Constraint Evaluator (`evaluateRigConstraintsOnClip`)
// ============================================================================
nlohmann::json evaluateRigConstraintsOnClip(RiggedModel& rig,
                                            RigAnimationClip& clip,
                                            const nlohmann::json& constraints) {
    if (!constraints.is_array() || rig.joints.empty()) {
        return {{"schema", "forge.constraints/1"}, {"ok", true}, {"constraints", 0}, {"max_pos_error_mm", 0.0}, {"max_rot_error_deg", 0.0}};
    }
    rig.constraintsJSON = constraints.dump();
    const size_t nj = rig.joints.size();
    const size_t rootIdx = rigMotionRoot(rig);
    double maxPosErrMm = 0.0, maxRotErrDeg = 0.0;
    size_t limitHits = 0;

    for (auto& frame : clip.frames) {
        if (frame.localRotations.size() < nj) frame.localRotations.resize(nj, {0, 0, 0, 1});
        std::vector<PoseJointState> st(nj);
        for (size_t j = 0; j < nj; ++j) {
            st[j].name = rig.joints[j].name;
            st[j].parent = rig.joints[j].parent;
            st[j].restLocalT = rig.joints[j].localTranslation;
            st[j].localT = (j == rootIdx) ? frame.rootTranslation : rig.joints[j].localTranslation;
            const auto& rq = rig.joints[j].localRotation;
            st[j].restLocalR = {rq[0], rq[1], rq[2], rq[3]};
            const auto& fq = frame.localRotations[j];
            st[j].localR = qNorm({fq[0], fq[1], fq[2], fq[3]});
            st[j].localS = {rig.joints[j].localScale[0], rig.joints[j].localScale[1], rig.joints[j].localScale[2]};
        }
        solveFrameConstraints(st, constraints, maxPosErrMm, maxRotErrDeg, limitHits);
        frame.rootTranslation = st[rootIdx].localT;
        for (size_t j = 0; j < nj; ++j) {
            frame.localRotations[j] = {float(st[j].localR[0]), float(st[j].localR[1]),
                                       float(st[j].localR[2]), float(st[j].localR[3])};
        }
    }

    return {
        {"schema", "forge.constraints/1"},
        {"ok", true},
        {"visual_approval", false},
        {"constraints_count", constraints.size()},
        {"frames_evaluated", clip.frames.size()},
        {"max_error_mm", round3(maxPosErrMm)},
        {"max_pos_error_mm", round3(maxPosErrMm)},
        {"max_rot_error_deg", round3(maxRotErrDeg)},
        {"limit_hits", limitHits},
        {"hint", "Evaluated rig constraints across clip frames and persisted constraint metadata for engine export."},
        {"next_actions", J::array({"character_package", "stand-in"})},
    };
}

// ============================================================================
// Card 3B: GLB Constraint Evaluator & Baker (`applyRigConstraintsGLB`)
// ============================================================================
nlohmann::json applyRigConstraintsGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const RigConstraintsOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty()) {
        throw std::invalid_argument("constraints: GLB has no glTF skin");
    }
    const J& skin = js["skins"][0];
    const size_t nj = skin["joints"].size();
    std::vector<size_t> jointNode(nj);
    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < nj; ++j) {
        jointNode[j] = skin["joints"][j].get<size_t>();
        nodeToJoint[jointNode[j]] = j;
    }

    std::vector<PoseJointState> restState(nj);
    for (size_t j = 0; j < nj; ++j) {
        const J& nd = js["nodes"][jointNode[j]];
        restState[j].name = nd.value("name", "joint_" + std::to_string(j));
        if (nd.contains("translation")) {
            restState[j].restLocalT = {nd["translation"][0].get<double>(), nd["translation"][1].get<double>(), nd["translation"][2].get<double>()};
        }
        if (nd.contains("rotation")) {
            restState[j].restLocalR = qNorm({nd["rotation"][0].get<double>(), nd["rotation"][1].get<double>(),
                                             nd["rotation"][2].get<double>(), nd["rotation"][3].get<double>()});
        }
        if (nd.contains("scale")) {
            restState[j].localS = {nd["scale"][0].get<double>(), nd["scale"][1].get<double>(), nd["scale"][2].get<double>()};
        }
        restState[j].localT = restState[j].restLocalT;
        restState[j].localR = restState[j].restLocalR;
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!nodeToJoint.count(ni) || !js["nodes"][ni].contains("children")) continue;
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci)) restState[nodeToJoint[ci]].parent = int(nodeToJoint[ni]);
        }
    }

    double maxPosErrMm = 0.0, maxRotErrDeg = 0.0;
    size_t limitHits = 0, totalFrames = 0;

    // Evaluate on rest pose first (and update node transforms if no animations exist)
    {
        auto posed = restState;
        solveFrameConstraints(posed, opts.constraints, maxPosErrMm, maxRotErrDeg, limitHits);
        ++totalFrames;
        if (opts.bakeToKeys && (!js.contains("animations") || js["animations"].empty())) {
            for (size_t j = 0; j < nj; ++j) {
                J& nd = js["nodes"][jointNode[j]];
                nd["translation"] = {posed[j].localT.x, posed[j].localT.y, posed[j].localT.z};
                nd["rotation"] = {posed[j].localR[0], posed[j].localR[1], posed[j].localR[2], posed[j].localR[3]};
                nd["scale"] = {posed[j].localS.x, posed[j].localS.y, posed[j].localS.z};
            }
        }
    }

    // If animations exist, sample at 30 Hz, solve constraints per frame, and bake updated tracks!
    if (opts.bakeToKeys && js.contains("animations") && !js["animations"].empty()) {
        // Read all existing animation channels BEFORE calling `ed.add(...)`!
        struct RawTrack {
            std::vector<double> times;
            std::vector<double> vals;
            int comps{4};
        };
        struct AnimWork {
            std::string name;
            double duration{1.0};
            std::map<std::pair<size_t, std::string>, RawTrack> tracks; // (jointIdx, path) -> track
        };
        std::vector<AnimWork> animWorks;
        for (const J& anim : js["animations"]) {
            AnimWork aw;
            aw.name = anim.value("name", "clip");
            double maxT = 0.0;
            for (const J& ch : anim.value("channels", J::array())) {
                if (!ch.contains("target") || !ch["target"].contains("node")) continue;
                const size_t tNode = ch["target"]["node"].get<size_t>();
                if (!nodeToJoint.count(tNode)) continue;
                const std::string path = ch["target"].value("path", "");
                if (path != "rotation" && path != "translation" && path != "scale") continue;
                const J& samp = anim["samplers"][ch["sampler"].get<size_t>()];
                const auto inS = ed.read(samp["input"].get<size_t>());
                const auto outS = ed.read(samp["output"].get<size_t>());
                if (inS.count == 0 || outS.count < inS.count) continue;
                RawTrack rt;
                rt.times = inS.values;
                rt.vals = outS.values;
                rt.comps = outS.components;
                maxT = std::max(maxT, rt.times.back());
                aw.tracks[{nodeToJoint[tNode], path}] = std::move(rt);
            }
            aw.duration = std::max(1.0 / 30.0, maxT);
            animWorks.push_back(std::move(aw));
        }

        J bakedAnims = J::array();
        for (const AnimWork& aw : animWorks) {
            const int nFrames = std::max(2, int(std::ceil(aw.duration * 30.0)) + 1);
            std::vector<float> timesF(static_cast<size_t>(nFrames));
            std::vector<std::vector<float>> rotTracks(nj, std::vector<float>(size_t(nFrames) * 4));
            std::vector<std::vector<float>> posTracks(nj, std::vector<float>(size_t(nFrames) * 3));
            std::vector<std::vector<float>> sclTracks(nj, std::vector<float>(size_t(nFrames) * 3));

            auto sampleTrack = [](const RawTrack& rt, double t, std::vector<double>& out) {
                out.resize(size_t(rt.comps), 0.0);
                if (t <= rt.times.front() || rt.times.size() == 1) {
                    for (int c = 0; c < rt.comps; ++c) out[size_t(c)] = rt.vals[size_t(c)];
                    return;
                }
                if (t >= rt.times.back()) {
                    const size_t last = rt.times.size() - 1;
                    for (int c = 0; c < rt.comps; ++c) out[size_t(c)] = rt.vals[last * size_t(rt.comps) + size_t(c)];
                    return;
                }
                auto it = std::upper_bound(rt.times.begin(), rt.times.end(), t);
                const size_t i1 = size_t(it - rt.times.begin());
                const size_t i0 = i1 - 1;
                const double u = (t - rt.times[i0]) / std::max(1e-9, rt.times[i1] - rt.times[i0]);
                if (rt.comps == 4) {
                    const Quat q0{rt.vals[i0 * 4], rt.vals[i0 * 4 + 1], rt.vals[i0 * 4 + 2], rt.vals[i0 * 4 + 3]};
                    const Quat q1{rt.vals[i1 * 4], rt.vals[i1 * 4 + 1], rt.vals[i1 * 4 + 2], rt.vals[i1 * 4 + 3]};
                    const Quat q = qSlerp(q0, q1, u);
                    out = {q[0], q[1], q[2], q[3]};
                } else {
                    for (int c = 0; c < rt.comps; ++c) {
                        const double v0 = rt.vals[i0 * size_t(rt.comps) + size_t(c)];
                        const double v1 = rt.vals[i1 * size_t(rt.comps) + size_t(c)];
                        out[size_t(c)] = v0 + u * (v1 - v0);
                    }
                }
            };

            for (int f = 0; f < nFrames; ++f) {
                const double t = (aw.duration * f) / double(nFrames - 1);
                timesF[size_t(f)] = float(t);
                auto st = restState;
                std::vector<double> tmp;
                for (size_t j = 0; j < nj; ++j) {
                    if (auto it = aw.tracks.find({j, "translation"}); it != aw.tracks.end()) {
                        sampleTrack(it->second, t, tmp);
                        st[j].localT = {tmp[0], tmp[1], tmp[2]};
                    }
                    if (auto it = aw.tracks.find({j, "rotation"}); it != aw.tracks.end()) {
                        sampleTrack(it->second, t, tmp);
                        st[j].localR = qNorm({tmp[0], tmp[1], tmp[2], tmp[3]});
                    }
                    if (auto it = aw.tracks.find({j, "scale"}); it != aw.tracks.end()) {
                        sampleTrack(it->second, t, tmp);
                        st[j].localS = {tmp[0], tmp[1], tmp[2]};
                    }
                }
                solveFrameConstraints(st, opts.constraints, maxPosErrMm, maxRotErrDeg, limitHits);
                ++totalFrames;

                for (size_t j = 0; j < nj; ++j) {
                    rotTracks[j][size_t(f) * 4 + 0] = float(st[j].localR[0]);
                    rotTracks[j][size_t(f) * 4 + 1] = float(st[j].localR[1]);
                    rotTracks[j][size_t(f) * 4 + 2] = float(st[j].localR[2]);
                    rotTracks[j][size_t(f) * 4 + 3] = float(st[j].localR[3]);
                    posTracks[j][size_t(f) * 3 + 0] = float(st[j].localT.x);
                    posTracks[j][size_t(f) * 3 + 1] = float(st[j].localT.y);
                    posTracks[j][size_t(f) * 3 + 2] = float(st[j].localT.z);
                    sclTracks[j][size_t(f) * 3 + 0] = float(st[j].localS.x);
                    sclTracks[j][size_t(f) * 3 + 1] = float(st[j].localS.y);
                    sclTracks[j][size_t(f) * 3 + 2] = float(st[j].localS.z);
                }
            }

            const size_t tAcc = ed.addFloats(timesF, "SCALAR", 0, true);
            J samplers = J::array(), channels = J::array();
            for (size_t j = 0; j < nj; ++j) {
                const size_t rAcc = ed.addFloats(rotTracks[j], "VEC4", 0, false);
                samplers.push_back({{"input", tAcc}, {"output", rAcc}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", jointNode[j]}, {"path", "rotation"}}}});

                if (restState[j].parent < 0 || aw.tracks.count({j, "translation"})) {
                    const size_t pAcc = ed.addFloats(posTracks[j], "VEC3", 0, false);
                    samplers.push_back({{"input", tAcc}, {"output", pAcc}, {"interpolation", "LINEAR"}});
                    channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", jointNode[j]}, {"path", "translation"}}}});
                }
                // Export scale track if `stretch_to` scaled this bone
                bool scaledAny = false;
                for (float sv : sclTracks[j]) if (std::fabs(sv - 1.0f) > 1e-3f) scaledAny = true;
                if (scaledAny) {
                    const size_t sAcc = ed.addFloats(sclTracks[j], "VEC3", 0, false);
                    samplers.push_back({{"input", tAcc}, {"output", sAcc}, {"interpolation", "LINEAR"}});
                    channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", jointNode[j]}, {"path", "scale"}}}});
                }
            }
            bakedAnims.push_back({{"name", aw.name}, {"samplers", samplers}, {"channels", channels}});
        }
        js["animations"] = std::move(bakedAnims);
    }

    js["asset"]["extras"]["forge_constraints"] = opts.constraints;

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".con.tmp.glb") : outputGlb;
    if (const auto parent = fs::path(staged).parent_path(); !parent.empty()) fs::create_directories(parent);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses pBefore = loadReviewPoses(inputGlb, 0, {0.3});
        if (!pBefore.positions.empty()) {
            ReviewScene sc0 = pBefore.scene;
            sc0.positions = pBefore.positions[0];
            ReviewPictureOptions pic0;
            pic0.yawDeg = 25.0; pic0.pitchDeg = 12.0; pic0.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "constraints-before.png").string(),
                           pic0.width, pic0.height, 3, renderReviewPicture(sc0, pic0));
        }
        const ReviewPoses pAfter = loadReviewPoses(outputGlb, 0, {0.3});
        if (!pAfter.positions.empty()) {
            ReviewScene sc = pAfter.scene;
            sc.positions = pAfter.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "constraints-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        } else {
            const ReviewScene sc = loadReviewScene(outputGlb);
            ReviewPictureOptions pic;
            pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "constraints-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    return {
        {"schema", "forge.constraints/1"},
        {"ok", maxPosErrMm < 15.0 && maxRotErrDeg < 5.0},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"constraints_count", opts.constraints.size()},
        {"baked_to_keys", opts.bakeToKeys},
        {"frames_evaluated", totalFrames},
        {"max_error_mm", round3(maxPosErrMm)},
        {"max_pos_error_mm", round3(maxPosErrMm)},
        {"max_rot_error_deg", round3(maxRotErrDeg)},
        {"limit_hits", limitHits},
        {"hint", "Evaluated constraints across frames, baked keyframe tracks, and stored asset.extras.forge_constraints for engine import."},
        {"next_actions", J::array({"character-package", "stand-in"})},
    };
}

// ============================================================================
// Card 4: Pose-Space Deformation Corrective Blendshapes (`buildCorrectiveShapesGLB`)
// ============================================================================
nlohmann::json buildCorrectiveShapesGLB(const std::string& inputGlb,
                                        const std::string& outputGlb,
                                        const CorrectiveShapesOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty() || !js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("corrective-shapes: GLB requires a skinned mesh");
    }

    const J& skin = js["skins"][0];
    const size_t nj = skin["joints"].size();
    std::vector<size_t> jointNode(nj);
    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < nj; ++j) {
        jointNode[j] = skin["joints"][j].get<size_t>();
        nodeToJoint[jointNode[j]] = j;
    }
    const auto ibmStream = ed.read(skin["inverseBindMatrices"].get<size_t>());

    std::vector<PoseJointState> restJoints(nj);
    for (size_t j = 0; j < nj; ++j) {
        const J& nd = js["nodes"][jointNode[j]];
        restJoints[j].name = nd.value("name", "joint_" + std::to_string(j));
        if (nd.contains("translation"))
            restJoints[j].restLocalT = {nd["translation"][0].get<double>(), nd["translation"][1].get<double>(), nd["translation"][2].get<double>()};
        if (nd.contains("rotation"))
            restJoints[j].restLocalR = qNorm({nd["rotation"][0].get<double>(), nd["rotation"][1].get<double>(),
                                              nd["rotation"][2].get<double>(), nd["rotation"][3].get<double>()});
        restJoints[j].localT = restJoints[j].restLocalT;
        restJoints[j].localR = restJoints[j].restLocalR;
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!nodeToJoint.count(ni) || !js["nodes"][ni].contains("children")) continue;
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci)) restJoints[nodeToJoint[ci]].parent = int(nodeToJoint[ni]);
        }
    }
    updateForwardKinematics(restJoints);

    // Pick primary `body` mesh & its node
    size_t bodyMeshIdx = 0;
    size_t bestVerts = 0;
    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        const std::string mn = glbedit::meshNameOf(js, m);
        const auto& prim = js["meshes"][m]["primitives"][0];
        if (!prim["attributes"].contains("POSITION") || !prim["attributes"].contains("JOINTS_0")) continue;
        const size_t cnt = js["accessors"][prim["attributes"]["POSITION"].get<size_t>()]["count"].get<size_t>();
        if (mn == "body" || cnt > bestVerts) {
            if (mn == "body") bestVerts = SIZE_MAX / 2;
            else bestVerts = cnt;
            bodyMeshIdx = m;
        }
    }
    const int bodyNodeIdx = glbedit::nodeOfMesh(js, bodyMeshIdx);
    J& bodyPrim = js["meshes"][bodyMeshIdx]["primitives"][0];
    const auto posS = ed.read(bodyPrim["attributes"]["POSITION"].get<size_t>());
    const auto jntS = ed.read(bodyPrim["attributes"]["JOINTS_0"].get<size_t>());
    const auto wgtS = ed.read(bodyPrim["attributes"]["WEIGHTS_0"].get<size_t>());
    const size_t nv = posS.count;
    std::vector<Vec3> restPos(nv);
    std::vector<std::array<uint16_t, 4>> j4(nv);
    std::vector<std::array<float, 4>> w4(nv);
    for (size_t v = 0; v < nv; ++v) {
        restPos[v] = {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)};
        for (int c = 0; c < 4; ++c) {
            j4[v][size_t(c)] = uint16_t(std::llround(jntS.at(v, c)));
            w4[v][size_t(c)] = float(wgtS.at(v, c));
        }
    }
    std::vector<uint32_t> tris;
    if (bodyPrim.contains("indices")) {
        const auto idxS = ed.read(bodyPrim["indices"].get<size_t>());
        tris.resize(idxS.count);
        for (size_t i = 0; i < idxS.count; ++i) tris[i] = uint32_t(std::llround(idxS.values[i]));
    } else {
        tris.resize(nv);
        std::iota(tris.begin(), tris.end(), 0u);
    }

    // Read any existing animation rotation tracks BEFORE adding new morph buffers!
    struct ExistingAnimRot {
        size_t animIdx{};
        size_t timeAccIdx{};
        std::vector<double> times;
        std::map<size_t, std::vector<Quat>> jointQuats; // jointIdx -> per-keyframe Quat
    };
    std::vector<ExistingAnimRot> existingAnims;
    if (js.contains("animations")) {
        for (size_t ai = 0; ai < js["animations"].size(); ++ai) {
            const J& anim = js["animations"][ai];
            if (!anim.contains("channels") || anim["channels"].empty()) continue;
            ExistingAnimRot ear;
            ear.animIdx = ai;
            bool gotTimes = false;
            for (const J& ch : anim["channels"]) {
                if (!ch.contains("target") || ch["target"].value("path", "") != "rotation") continue;
                const size_t tn = ch["target"]["node"].get<size_t>();
                if (!nodeToJoint.count(tn)) continue;
                const J& samp = anim["samplers"][ch["sampler"].get<size_t>()];
                const size_t inAcc = samp["input"].get<size_t>();
                const auto inS = ed.read(inAcc);
                const auto outS = ed.read(samp["output"].get<size_t>());
                if (!gotTimes && inS.count > 0) {
                    ear.timeAccIdx = inAcc;
                    ear.times = inS.values;
                    gotTimes = true;
                }
                if (inS.count == ear.times.size() && outS.components == 4) {
                    std::vector<Quat> qs(inS.count);
                    for (size_t f = 0; f < inS.count; ++f) {
                        qs[f] = qNorm({outS.at(f, 0), outS.at(f, 1), outS.at(f, 2), outS.at(f, 3)});
                    }
                    ear.jointQuats[nodeToJoint[tn]] = std::move(qs);
                }
            }
            if (gotTimes) existingAnims.push_back(std::move(ear));
        }
    }

    // Build welded neighbor graph + rest tangent offsets for Delta-Mush volume-preserving target!
    struct QK {
        int64_t x, y, z;
        bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct QH {
        size_t operator()(const QK& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
    };
    std::unordered_map<QK, uint32_t, QH> wMap;
    std::vector<uint32_t> wOf(nv);
    std::vector<Vec3> wRest;
    for (size_t v = 0; v < nv; ++v) {
        const Vec3& p = restPos[v];
        auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)},
                                          uint32_t(wRest.size()));
        if (ins) wRest.push_back(p);
        wOf[v] = it->second;
    }
    const size_t nw = wRest.size();
    std::vector<std::vector<uint32_t>> wAdj(nw);
    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t u[3] = {wOf[tris[t]], wOf[tris[t + 1]], wOf[tris[t + 2]]};
        for (int k = 0; k < 3; ++k) {
            if (u[k] != u[(k + 1) % 3]) {
                wAdj[u[k]].push_back(u[(k + 1) % 3]);
                wAdj[u[(k + 1) % 3]].push_back(u[k]);
            }
        }
    }
    auto smoothField = [&](const std::vector<Vec3>& inF, int iters) {
        std::vector<Vec3> cur = inF, nxt = inF;
        for (int it = 0; it < iters; ++it) {
            for (size_t i = 0; i < nw; ++i) {
                if (wAdj[i].empty()) continue;
                Vec3 s{0, 0, 0};
                for (uint32_t nb : wAdj[i]) s = vAdd(s, cur[nb]);
                nxt[i] = vAdd(vScale(cur[i], 0.45), vScale(s, 0.55 / double(wAdj[i].size())));
            }
            cur.swap(nxt);
        }
        return cur;
    };
    const int dmIters = std::max(4, opts.deltaMushIterations);
    const std::vector<Vec3> wRestSmooth = smoothField(wRest, dmIters);
    // Compute local orthonormal frame `(T, B, N)` on `wRestSmooth` to preserve surface detail in Delta Mush!
    std::vector<Vec3> wSmoothN(nw, {0, 1, 0}), wSmoothT(nw, {1, 0, 0}), wSmoothB(nw, {0, 0, 1}), wRestLocalD(nw);
    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t a = wOf[tris[t]], b = wOf[tris[t + 1]], c = wOf[tris[t + 2]];
        if (a == b || b == c || c == a) continue;
        const Vec3 fn = vCross(vSub(wRestSmooth[b], wRestSmooth[a]), vSub(wRestSmooth[c], wRestSmooth[a]));
        wSmoothN[a] = vAdd(wSmoothN[a], fn); wSmoothN[b] = vAdd(wSmoothN[b], fn); wSmoothN[c] = vAdd(wSmoothN[c], fn);
    }
    for (size_t i = 0; i < nw; ++i) {
        wSmoothN[i] = vNorm(wSmoothN[i]);
        const Vec3 ref = !wAdj[i].empty() ? vSub(wRestSmooth[wAdj[i][0]], wRestSmooth[i]) : Vec3{1, 0, 0};
        wSmoothT[i] = vNorm(vSub(ref, vScale(wSmoothN[i], vDot(wSmoothN[i], ref))), {1, 0, 0});
        wSmoothB[i] = vCross(wSmoothN[i], wSmoothT[i]);
        const Vec3 d = vSub(wRest[i], wRestSmooth[i]);
        wRestLocalD[i] = {vDot(d, wSmoothT[i]), vDot(d, wSmoothB[i]), vDot(d, wSmoothN[i])};
    }

    // Select candidate bending joints (elbows, knees, shoulders, hips)
    struct PoseSpec {
        size_t jointIdx{};
        std::string shapeName;
        Vec3 axisLocal{1, 0, 0};
        double angleDeg{75.0};
    };
    std::vector<PoseSpec> specs;
    const double bendDeg = std::clamp(opts.bendAngleDeg, 25.0, 120.0);
    for (size_t j = 0; j < nj; ++j) {
        const std::string& jn = restJoints[j].name;
        if (!opts.joints.empty()) {
            if (std::find(opts.joints.begin(), opts.joints.end(), jn) == opts.joints.end()) continue;
            specs.push_back({j, "psd_" + jn, {1, 0, 0}, bendDeg});
            continue;
        }
        if (jn == "LeftForeArm" || jn == "RightForeArm") {
            specs.push_back({j, "psd_" + jn + "_bend", {0, 0, jn == "LeftForeArm" ? 1.0 : -1.0}, bendDeg});
        } else if (jn == "LeftLeg" || jn == "RightLeg" || jn == "LeftTibia" || jn == "RightTibia") {
            specs.push_back({j, "psd_" + jn + "_bend", {1, 0, 0}, bendDeg});
        } else if (jn == "LeftArm" || jn == "RightArm") {
            specs.push_back({j, "psd_" + jn + "_down", {0, 0, jn == "LeftArm" ? -1.0 : 1.0}, 55.0});
        } else if (jn == "LeftUpLeg" || jn == "RightUpLeg") {
            specs.push_back({j, "psd_" + jn + "_lift", {-1, 0, 0}, 65.0});
        }
    }
    if (specs.empty() && nj >= 2) {
        specs.push_back({1, "psd_" + restJoints[1].name + "_bend", {1, 0, 0}, bendDeg});
    }

    // Skinning helper: compute `4x4` skinning matrices `S_j = World_j * IBM_j`
    auto computeSkinMats = [&](const std::vector<PoseJointState>& pj) {
        std::vector<glbedit::Matrix> skinM(nj);
        for (size_t j = 0; j < nj; ++j) {
            const auto wm = trsMatrixColMajorDouble(pj[j].worldT, pj[j].worldR, {1, 1, 1});
            glbedit::Matrix ibm{};
            for (int k = 0; k < 16; ++k) ibm[size_t(k)] = ibmStream.at(j, k);
            skinM[j] = glbedit::multiply(wm, ibm);
        }
        return skinM;
    };

    J primTargets = J::array();
    J targetNames = J::array();
    J driverSpecs = J::array();
    J jointVolumeReports = J::object();
    size_t totalSparseEntries = 0;
    size_t morphBytes = 0;
    double sumLossBefore = 0.0, sumLossAfter = 0.0;

    for (const PoseSpec& sp : specs) {
        auto posedJ = restJoints;
        posedJ[sp.jointIdx].localR = qMul(posedJ[sp.jointIdx].restLocalR, qAxisAngle(sp.axisLocal, sp.angleDeg * kPi / 180.0));
        updateForwardKinematics(posedJ);
        const auto skinM = computeSkinMats(posedJ);

        // 1. Evaluate Linear Blend Skinning (`lbsPos`) + Kavan et al. (2007) Dual-Quaternion Skinning (`dqsPos`)
        std::vector<Quat> boneDQ0(nj), boneDQe(nj);
        for (size_t j = 0; j < nj; ++j) {
            const Quat rRel = qNorm(qMul(posedJ[j].worldR, qConj(restJoints[j].worldR)));
            const Vec3 tRel = vSub(posedJ[j].worldT, qRot(rRel, restJoints[j].worldT));
            boneDQ0[j] = rRel;
            // Dual part: `q_e = 0.5 * (t_x, t_y, t_z, 0) * q_0`
            const Quat tQuat{tRel.x, tRel.y, tRel.z, 0.0};
            const Quat prod = qMul(tQuat, rRel);
            boneDQe[j] = {0.5 * prod[0], 0.5 * prod[1], 0.5 * prod[2], 0.5 * prod[3]};
        }

        std::vector<Vec3> lbsPos(nv), wLbs(nw, {0, 0, 0}), wDqs(nw, {0, 0, 0});
        std::vector<int> wCnt(nw, 0);
        std::vector<std::array<double, 9>> linMat(nv); // column-major 3x3

        for (size_t v = 0; v < nv; ++v) {
            double m[12] = {0};
            Quat b0{0, 0, 0, 0}, be{0, 0, 0, 0};
            Quat refQ{0, 0, 0, 1};
            bool haveRef = false;
            for (int c = 0; c < 4; ++c) {
                const float wt = w4[v][size_t(c)];
                if (wt <= 0.f) continue;
                const uint16_t bj = j4[v][size_t(c)];
                const auto& sm = skinM[bj];
                for (int r = 0; r < 3; ++r) {
                    m[0 + r] += wt * sm[0 + size_t(r)];
                    m[3 + r] += wt * sm[4 + size_t(r)];
                    m[6 + r] += wt * sm[8 + size_t(r)];
                    m[9 + r] += wt * sm[12 + size_t(r)];
                }
                const Quat& q0 = boneDQ0[bj];
                const Quat& qe = boneDQe[bj];
                if (!haveRef) { refQ = q0; haveRef = true; }
                const double sgn = (q0[0] * refQ[0] + q0[1] * refQ[1] + q0[2] * refQ[2] + q0[3] * refQ[3]) < 0.0 ? -1.0 : 1.0;
                const double sw = double(wt) * sgn;
                b0 = {b0[0] + sw * q0[0], b0[1] + sw * q0[1], b0[2] + sw * q0[2], b0[3] + sw * q0[3]};
                be = {be[0] + sw * qe[0], be[1] + sw * qe[1], be[2] + sw * qe[2], be[3] + sw * qe[3]};
            }
            const Vec3& p = restPos[v];
            lbsPos[v] = {
                m[0] * p.x + m[3] * p.y + m[6] * p.z + m[9],
                m[1] * p.y * 0.0 + m[1] * p.x + m[4] * p.y + m[7] * p.z + m[10],
                m[2] * p.x + m[5] * p.y + m[8] * p.z + m[11],
            };
            Vec3 dqsP = lbsPos[v];
            const double qLen = std::sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2] + b0[3] * b0[3]);
            if (qLen > 1e-9) {
                const double invL = 1.0 / qLen;
                const Quat c0{b0[0] * invL, b0[1] * invL, b0[2] * invL, b0[3] * invL};
                const Quat ce{be[0] * invL, be[1] * invL, be[2] * invL, be[3] * invL};
                const Quat tHalf = qMul(ce, qConj(c0));
                const Vec3 tBlend{2.0 * tHalf[0], 2.0 * tHalf[1], 2.0 * tHalf[2]};
                dqsP = vAdd(qRot(c0, p), tBlend);
            }
            for (int k = 0; k < 9; ++k) linMat[v][size_t(k)] = m[k];
            wLbs[wOf[v]] = vAdd(wLbs[wOf[v]], lbsPos[v]);
            wDqs[wOf[v]] = vAdd(wDqs[wOf[v]], dqsP);
            wCnt[wOf[v]] += 1;
        }
        for (size_t i = 0; i < nw; ++i) {
            if (wCnt[i] > 0) {
                wLbs[i] = vScale(wLbs[i], 1.0 / double(wCnt[i]));
                wDqs[i] = vScale(wDqs[i], 1.0 / double(wCnt[i]));
            }
        }

        // 2. Compute volume-preserving DQS + Delta-Mush target `wTarget` in posed space!
        const std::vector<Vec3> wPosedSmooth = smoothField(wDqs, std::max(2, dmIters / 2));
        std::vector<Vec3> pN(nw, {0, 1, 0});
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            const uint32_t a = wOf[tris[t]], b = wOf[tris[t + 1]], c = wOf[tris[t + 2]];
            if (a == b || b == c || c == a) continue;
            const Vec3 fn = vCross(vSub(wPosedSmooth[b], wPosedSmooth[a]), vSub(wPosedSmooth[c], wPosedSmooth[a]));
            pN[a] = vAdd(pN[a], fn); pN[b] = vAdd(pN[b], fn); pN[c] = vAdd(pN[c], fn);
        }
        std::vector<Vec3> wTarget(nw);
        for (size_t i = 0; i < nw; ++i) {
            const Vec3 nn = vNorm(pN[i]);
            const Vec3 ref = !wAdj[i].empty() ? vSub(wPosedSmooth[wAdj[i][0]], wPosedSmooth[i]) : Vec3{1, 0, 0};
            const Vec3 tt = vNorm(vSub(ref, vScale(nn, vDot(nn, ref))), {1, 0, 0});
            const Vec3 bb = vCross(nn, tt);
            const Vec3& d = wRestLocalD[i];
            const Vec3 dmP = vAdd(wPosedSmooth[i], vAdd(vScale(tt, d.x), vAdd(vScale(bb, d.y), vScale(nn, d.z))));
            // Blend 85% exact SO(3) Dual-Quaternion Skinning + 15% Delta-Mush crease relief!
            wTarget[i] = vAdd(vScale(wDqs[i], 0.85), vScale(dmP, 0.15));
        }

        // 3. Measure radial cross-section volume loss near `sp.jointIdx` BEFORE vs AFTER corrective shape!
        const Vec3 jRestP = restJoints[sp.jointIdx].worldT;
        const Vec3 jPoseP = posedJ[sp.jointIdx].worldT;
        double sumRestR = 0.0, sumLbsR = 0.0, sumCorrR = 0.0;
        size_t nearCnt = 0;

        // 4. Invert `L_v` (`3x3` damped inverse) to pull `wTarget[wOf[v]] - lbsPos[v]` back to rest-pose morph delta!
        const double minDeltaM = opts.deltaThresholdMm * 1e-3;
        std::vector<float> denseDelta(nv * 3, 0.0f);
        size_t nonZeroVerts = 0;
        for (size_t v = 0; v < nv; ++v) {
            // Restrict corrective shape to the neighborhood influenced by `sp.jointIdx` (or its parent)
            double influenceHere = 0.0;
            for (int c = 0; c < 4; ++c) {
                const uint16_t bj = j4[v][size_t(c)];
                if (bj == sp.jointIdx || int(bj) == restJoints[sp.jointIdx].parent) {
                    influenceHere += w4[v][size_t(c)];
                }
            }
            const double dToJoint = vLen(vSub(restPos[v], jRestP));
            if (dToJoint < 0.09) {
                sumRestR += dToJoint;
                sumLbsR += vLen(vSub(lbsPos[v], jPoseP));
                sumCorrR += vLen(vSub(wTarget[wOf[v]], jPoseP));
                ++nearCnt;
            }
            if (influenceHere < 0.05 || dToJoint > 0.22) continue;
            const double falloff = std::clamp(1.0 - (dToJoint - 0.08) / 0.14, 0.0, 1.0);
            const Vec3 worldDiff = vScale(vSub(wTarget[wOf[v]], lbsPos[v]), falloff);
            if (vLen(worldDiff) < minDeltaM) continue;

            // Damped inverse `(L^T L + eps I)^{-1} L^T worldDiff` handles singular/candy-wrapper LBS matrices safely!
            const auto& L = linMat[v];
            double A[3][3]{};
            double bRhs[3]{};
            const double wv[3] = {worldDiff.x, worldDiff.y, worldDiff.z};
            for (int c0 = 0; c0 < 3; ++c0) {
                for (int r = 0; r < 3; ++r) bRhs[c0] += L[size_t(c0 * 3 + r)] * wv[r];
                for (int c1 = 0; c1 < 3; ++c1) {
                    double s = (c0 == c1) ? 0.02 : 0.0;
                    for (int r = 0; r < 3; ++r) s += L[size_t(c0 * 3 + r)] * L[size_t(c1 * 3 + r)];
                    A[c0][c1] = s;
                }
            }
            const double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
            const double c01 = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
            const double c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
            const double c11 = A[0][0] * A[2][2] - A[0][2] * A[2][0];
            const double c12 = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]);
            const double c22 = A[0][0] * A[1][1] - A[0][1] * A[1][0];
            const double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
            if (std::fabs(det) < 1e-12) continue;
            const double invD = 1.0 / det;
            const Vec3 restDelta{
                (c00 * bRhs[0] + c01 * bRhs[1] + c02 * bRhs[2]) * invD,
                (c01 * bRhs[0] + c11 * bRhs[1] + c12 * bRhs[2]) * invD,
                (c02 * bRhs[0] + c12 * bRhs[1] + c22 * bRhs[2]) * invD,
            };
            denseDelta[v * 3 + 0] = float(std::clamp(restDelta.x, -0.05, 0.05));
            denseDelta[v * 3 + 1] = float(std::clamp(restDelta.y, -0.05, 0.05));
            denseDelta[v * 3 + 2] = float(std::clamp(restDelta.z, -0.05, 0.05));
            ++nonZeroVerts;
        }

        if (nonZeroVerts == 0) continue;

        const double lossBeforePct = nearCnt > 0 ? std::max(0.0, (1.0 - (sumLbsR / std::max(1e-6, sumRestR))) * 100.0) : 0.0;
        const double lossAfterPct = nearCnt > 0 ? std::max(0.0, (1.0 - (sumCorrR / std::max(1e-6, sumRestR))) * 100.0) : 0.0;
        sumLossBefore += lossBeforePct;
        sumLossAfter += lossAfterPct;
        jointVolumeReports[restJoints[sp.jointIdx].name] = {
            {"shape", sp.shapeName},
            {"bend_deg", sp.angleDeg},
            {"volume_loss_before_pct", round3(lossBeforePct)},
            {"volume_loss_after_pct", round3(lossAfterPct)},
            {"active_vertices", nonZeroVerts},
        };

        const size_t tAcc = ed.addFloats(denseDelta, "VEC3", 34962, true);
        primTargets.push_back({{"POSITION", tAcc}});
        targetNames.push_back(sp.shapeName);
        driverSpecs.push_back({
            {"shape", sp.shapeName},
            {"joint", restJoints[sp.jointIdx].name},
            {"joint_index", sp.jointIdx},
            {"full_angle_deg", sp.angleDeg},
        });
        totalSparseEntries += nonZeroVerts;
        morphBytes += nonZeroVerts * 16; // sparse equivalent footprint (index + vec3)
    }

    const size_t nShapes = primTargets.size();
    if (nShapes > 0) {
        bodyPrim["targets"] = primTargets;
        js["meshes"][bodyMeshIdx]["weights"] = std::vector<double>(nShapes, 0.0);
        js["meshes"][bodyMeshIdx]["extras"]["targetNames"] = targetNames;
        js["asset"]["extras"]["forge_shape_drivers"] = driverSpecs;

        // Also animate morph `weights` on every existing animation clip driven by joint bend angle!
        if (bodyNodeIdx >= 0) {
            for (const auto& ear : existingAnims) {
                const size_t nf = ear.times.size();
                if (nf == 0) continue;
                std::vector<float> weightTrack(nf * nShapes, 0.0f);
                for (size_t f = 0; f < nf; ++f) {
                    for (size_t si = 0; si < nShapes; ++si) {
                        const size_t jIdx = driverSpecs[si]["joint_index"].get<size_t>();
                        const double fullDeg = std::max(10.0, driverSpecs[si]["full_angle_deg"].get<double>());
                        auto qit = ear.jointQuats.find(jIdx);
                        if (qit == ear.jointQuats.end() || f >= qit->second.size()) continue;
                        const Quat qRel = qMul(qConj(restJoints[jIdx].restLocalR), qit->second[f]);
                        const double angDeg = 2.0 * std::acos(std::clamp(std::fabs(qRel[3]), 0.0, 1.0)) * 180.0 / kPi;
                        const double w = std::clamp(angDeg / fullDeg, 0.0, 1.0);
                        weightTrack[f * nShapes + si] = float(w * w * (3.0 - 2.0 * w));
                    }
                }
                const size_t wAcc = ed.addFloats(weightTrack, "SCALAR", 0, false);
                J& anim = js["animations"][ear.animIdx];
                anim["samplers"].push_back({{"input", ear.timeAccIdx}, {"output", wAcc}, {"interpolation", "LINEAR"}});
                anim["channels"].push_back({
                    {"sampler", anim["samplers"].size() - 1},
                    {"target", {{"node", size_t(bodyNodeIdx)}, {"path", "weights"}}},
                });
            }
        }
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".psd.tmp.glb") : outputGlb;
    if (const auto parent = fs::path(staged).parent_path(); !parent.empty()) fs::create_directories(parent);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses pBefore = loadReviewPoses(inputGlb, 0, {0.5});
        if (!pBefore.positions.empty()) {
            ReviewScene sc0 = pBefore.scene;
            sc0.positions = pBefore.positions[0];
            ReviewPictureOptions pic0;
            pic0.yawDeg = 25.0; pic0.pitchDeg = 12.0; pic0.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / "corrective-shapes-before.png").string(),
                           pic0.width, pic0.height, 3, renderReviewPicture(sc0, pic0));
        }
        const ReviewPoses pAfter = loadReviewPoses(outputGlb, 0, {0.5});
        if (!pAfter.positions.empty()) {
            ReviewScene sc = pAfter.scene;
            sc.positions = pAfter.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / "corrective-shapes-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    const double denom = std::max<size_t>(1, nShapes);
    return {
        {"schema", "forge.corrective-shapes/1"},
        {"ok", nShapes > 0},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"shapes_built", nShapes},
        {"shapes_generated", nShapes},
        {"mean_volume_loss_before_pct", round3(sumLossBefore / double(denom))},
        {"mean_volume_loss_after_pct", round3(sumLossAfter / double(denom))},
        {"joints", jointVolumeReports},
        {"sparse_delta_entries", totalSparseEntries},
        {"morph_bytes", morphBytes},
        {"hint", "Solved Pose-Space Deformation corrective blendshapes and bound pose-angle morph weight drivers."},
        {"next_actions", J::array({"stand-in", "character-package"})},
    };
}

// ============================================================================
// Card 5: Modular Metarig Templates (`buildTemplateRigGLB`: human, quadruped, bird)
// ============================================================================
nlohmann::json buildTemplateRigGLB(const std::string& inputGlb,
                                   const std::string& outputGlb,
                                   const RigTemplateOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("rig-template: GLB has no mesh primitives");
    }

    // Read all mesh primitives in world space BEFORE adding skin/animation accessors!
    const auto worldMats = ed.worldMatrices();
    struct MeshPrim {
        size_t meshIdx{}, primIdx{};
        int nodeIdx{-1};
        std::string name;
        bool isRigidProp{false};
        bool isHangingCloth{false};
        std::vector<Vec3> worldPos;
        std::vector<uint32_t> tris;
    };
    std::vector<MeshPrim> prims;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};

    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        const std::string mName = glbedit::meshNameOf(js, m);
        const int nIdx = glbedit::nodeOfMesh(js, m);
        const glbedit::Matrix wm = nIdx >= 0 ? worldMats[size_t(nIdx)] : glbedit::identity();
        const bool clothByName = isHangingClothName(mName);
        const bool propByName = isRigidAttachmentName(mName);

        for (size_t p = 0; p < js["meshes"][m]["primitives"].size(); ++p) {
            const J& prim = js["meshes"][m]["primitives"][p];
            if (!prim["attributes"].contains("POSITION")) continue;
            const auto posS = ed.read(prim["attributes"]["POSITION"].get<size_t>());
            MeshPrim mp;
            mp.meshIdx = m; mp.primIdx = p; mp.nodeIdx = nIdx; mp.name = mName;
            mp.isRigidProp = propByName;
            mp.isHangingCloth = clothByName;
            mp.worldPos.resize(posS.count);
            for (size_t v = 0; v < posS.count; ++v) {
                const Vec3 tp = transformPointColMajor(wm, {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)});
                mp.worldPos[v] = tp;
                if (!mp.isRigidProp && !mp.isHangingCloth) {
                    lo = {std::min(lo.x, tp.x), std::min(lo.y, tp.y), std::min(lo.z, tp.z)};
                    hi = {std::max(hi.x, tp.x), std::max(hi.y, tp.y), std::max(hi.z, tp.z)};
                }
            }
            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"].get<size_t>());
                mp.tris.resize(idxS.count);
                for (size_t i = 0; i < idxS.count; ++i) mp.tris[i] = uint32_t(std::llround(idxS.values[i]));
            } else {
                mp.tris.resize(posS.count);
                std::iota(mp.tris.begin(), mp.tris.end(), 0u);
            }
            prims.push_back(std::move(mp));
        }
    }
    if (lo.x > hi.x) {
        for (const auto& mp : prims)
            for (const Vec3& p : mp.worldPos) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
    }

    const double W = std::max(0.05, hi.x - lo.x);
    const double H = std::max(0.05, hi.y - lo.y);
    const double D = std::max(0.05, hi.z - lo.z);
    const double cx = 0.5 * (lo.x + hi.x);
    const double cz = 0.5 * (lo.z + hi.z);

    // Auto-detect archetype if `"auto"`
    std::string arch = opts.archetype;
    if (arch == "auto") {
        if (D > 1.35 * W && D > 1.05 * H) arch = "quadruped";
        else if (W > 1.65 * H) arch = "bird";
        else arch = "human";
    }
    if (arch == "humanoid") arch = "human";
    if (arch == "horse" || arch == "donkey" || arch == "wolf" || arch == "cat") arch = "quadruped";
    if (arch == "winged") arch = "bird";

    struct TJoint {
        std::string name;
        int parent{-1};
        Vec3 worldPos{};
        Quat worldRot{0, 0, 0, 1}; // allows explicit oblique thumb CMC roll axis!
    };
    std::vector<TJoint> joints;
    auto addJ = [&](const std::string& name, int parent, Vec3 pos, Quat rot = qIdent()) -> int {
        const int id = int(joints.size());
        joints.push_back({name, parent, pos, rot});
        return id;
    };

    J constraints = J::array();
    bool hasJaw = false, hasTwist = false, hasObliqueThumb = false;
    int detectedDigitsPerHand = (arch == "human" && opts.includeFingers) ? 5 : 0;
    int totalFingerJointsAdded = 0;
    int totalTailJointsAdded = 0;
    SemanticSegmentResult semRes;
    bool hasSemanticSeg = false;
    std::vector<SemanticPrimInput> semInputs;
    semInputs.reserve(prims.size());
    for (const auto& mp : prims) {
        SemanticPrimInput sp;
        sp.meshName = mp.name;
        sp.meshIdx = mp.meshIdx;
        sp.primIdx = mp.primIdx;
        sp.worldPos = mp.worldPos;
        sp.tris.reserve(mp.tris.size() / 3);
        for (size_t i = 0; i + 2 < mp.tris.size(); i += 3) sp.tris.push_back({mp.tris[i], mp.tris[i + 1], mp.tris[i + 2]});
        semInputs.push_back(std::move(sp));
    }

    if (arch == "quadruped") {
        // Detect facing direction (`+Z` vs `-Z` vs `+X` vs `-X`): head is at higher Y near one end of the long horizontal axis!
        const bool longAlongX = W > D * 1.15;
        double frontSign = 1.0;
        {
            double posMaxY = lo.y, negMaxY = lo.y;
            for (const auto& mp : prims) {
                for (const Vec3& p : mp.worldPos) {
                    const double coord = longAlongX ? (p.x - cx) : (p.z - cz);
                    if (coord > 0.18 * (longAlongX ? W : D)) posMaxY = std::max(posMaxY, p.y);
                    if (coord < -0.18 * (longAlongX ? W : D)) negMaxY = std::max(negMaxY, p.y);
                }
            }
            frontSign = (posMaxY >= negMaxY) ? 1.0 : -1.0;
        }
        auto qPt = [&](double latFrac, double yFrac, double fwdFrac) -> Vec3 {
            const double y = lo.y + yFrac * H;
            if (longAlongX) {
                return {cx + frontSign * fwdFrac * (0.5 * W), y, cz + frontSign * latFrac * (0.5 * D)};
            }
            return {cx + latFrac * (0.5 * W), y, cz + frontSign * fwdFrac * (0.5 * D)};
        };

        // Measure actual leg X/Z centers near the bottom 25% of the mesh (`y < lo.y + 0.25 * H`)!
        double legHalfLat = 0.24;
        double foreFwd = 0.42, hindFwd = -0.48;
        {
            std::vector<double> foreLats, foreFwds, hindFwds;
            for (const auto& mp : prims) {
                for (const Vec3& p : mp.worldPos) {
                    if (p.y > lo.y + 0.28 * H) continue;
                    const double lat = longAlongX ? ((p.z - cz) / (0.5 * D)) * frontSign : ((p.x - cx) / (0.5 * W));
                    const double fwd = longAlongX ? ((p.x - cx) / (0.5 * W)) * frontSign : ((p.z - cz) / (0.5 * D)) * frontSign;
                    if (std::fabs(lat) > 0.02) foreLats.push_back(std::fabs(lat));
                    if (fwd >= 0.0) foreFwds.push_back(fwd);
                    else hindFwds.push_back(fwd);
                }
            }
            if (!foreLats.empty()) {
                legHalfLat = std::clamp( std::accumulate(foreLats.begin(), foreLats.end(), 0.0) / double(foreLats.size()), 0.14, 0.48 );
            }
            if (!foreFwds.empty()) {
                foreFwd = std::clamp( std::accumulate(foreFwds.begin(), foreFwds.end(), 0.0) / double(foreFwds.size()), 0.20, 0.68 );
            }
            if (!hindFwds.empty()) {
                hindFwd = std::clamp( std::accumulate(hindFwds.begin(), hindFwds.end(), 0.0) / double(hindFwds.size()), -0.78, -0.20 );
            }
        }

        const int pelvis = addJ("Pelvis", -1, qPt(0.0, 0.56, hindFwd * 0.82));
        const int spine = addJ("Spine", pelvis, qPt(0.0, 0.57, -0.08));
        const int spine1 = addJ("Spine1", spine, qPt(0.0, 0.58, 0.14));
        const int chest = addJ("Chest", spine1, qPt(0.0, 0.60, foreFwd * 0.90));
        const int neck1 = addJ("Neck1", chest, qPt(0.0, 0.68, foreFwd + 0.16));
        const int neck2 = addJ("Neck2", neck1, qPt(0.0, 0.76, foreFwd + 0.26));
        const int head = addJ("Head", neck2, qPt(0.0, 0.80, foreFwd + 0.34));
        if (opts.includeJaw) {
            addJ("Jaw", head, qPt(0.0, 0.72, foreFwd + 0.44));
            hasJaw = true;
        }
        addJ("LeftEar", head, qPt(+0.18, 0.94, foreFwd + 0.28));
        addJ("RightEar", head, qPt(-0.18, 0.94, foreFwd + 0.28));

        const int tail1 = addJ("Tail1", pelvis, qPt(0.0, 0.55, hindFwd - 0.10));
        const int tail2 = addJ("Tail2", tail1, qPt(0.0, 0.46, hindFwd - 0.18));
        addJ("Tail3", tail2, qPt(0.0, 0.36, hindFwd - 0.22));

        for (int s = 0; s < 2; ++s) {
            const std::string side = (s == 0) ? "Left" : "Right";
            const double sgn = (s == 0) ? +1.0 : -1.0;
            const int scap = addJ(side + "Scapula", chest, qPt(sgn * legHalfLat * 0.85, 0.56, foreFwd));
            const int hum = addJ(side + "Humerus", scap, qPt(sgn * legHalfLat, 0.44, foreFwd - 0.02));
            const int rad = addJ(side + "Radius", hum, qPt(sgn * legHalfLat, 0.28, foreFwd));
            const int carp = addJ(side + "Carpus", rad, qPt(sgn * legHalfLat, 0.12, foreFwd + 0.01));
            addJ(side + "FrontHoof", carp, qPt(sgn * legHalfLat, 0.02, foreFwd + 0.03));

            const int fem = addJ(side + "Femur", pelvis, qPt(sgn * legHalfLat, 0.52, hindFwd));
            const int tib = addJ(side + "Tibia", fem, qPt(sgn * legHalfLat, 0.35, hindFwd - 0.04));
            const int hock = addJ(side + "Hock", tib, qPt(sgn * legHalfLat, 0.18, hindFwd - 0.02));
            addJ(side + "HindHoof", hock, qPt(sgn * legHalfLat, 0.02, hindFwd + 0.01));
        }
    } else if (arch == "bird") {
        const int hips = addJ("Hips", -1, {cx, lo.y + 0.45 * H, cz});
        const int spine = addJ("Spine", hips, {cx, lo.y + 0.55 * H, cz + 0.08 * D});
        const int chest = addJ("Chest", spine, {cx, lo.y + 0.64 * H, cz + 0.15 * D});
        const int neck = addJ("Neck", chest, {cx, lo.y + 0.76 * H, cz + 0.22 * D});
        const int head = addJ("Head", neck, {cx, lo.y + 0.86 * H, cz + 0.28 * D});
        if (opts.includeJaw) {
            addJ("Jaw", head, {cx, lo.y + 0.83 * H, cz + 0.38 * D});
            hasJaw = true;
        }
        addJ("TailFan", hips, {cx, lo.y + 0.44 * H, cz - 0.35 * D});
        for (int s = 0; s < 2; ++s) {
            const std::string side = (s == 0) ? "Left" : "Right";
            const double sgn = (s == 0) ? +1.0 : -1.0;
            const int sh = addJ(side + "Shoulder", chest, {cx + sgn * 0.10 * W, lo.y + 0.65 * H, cz + 0.10 * D});
            const int hm = addJ(side + "Humerus", sh, {cx + sgn * 0.24 * W, lo.y + 0.66 * H, cz + 0.05 * D});
            const int ul = addJ(side + "Ulna", hm, {cx + sgn * 0.38 * W, lo.y + 0.65 * H, cz + 0.02 * D});
            addJ(side + "WingTip", ul, {cx + sgn * 0.48 * W, lo.y + 0.62 * H, cz - 0.02 * D});

            const int ulLeg = addJ(side + "UpLeg", hips, {cx + sgn * 0.08 * W, lo.y + 0.40 * H, cz});
            const int leg = addJ(side + "Leg", ulLeg, {cx + sgn * 0.08 * W, lo.y + 0.20 * H, cz - 0.02 * D});
            addJ(side + "Foot", leg, {cx + sgn * 0.08 * W, lo.y + 0.03 * H, cz + 0.04 * D});
        }
    } else {
        // `human` modular metarig with automatic geometric cross-section + medial-axis joint detection:
        // Hips, Spine, SpineTwist, Spine1, Neck, NeckTwist, Head, Jaw,
        // Arms with ForeArmTwist + Oblique Thumb CMC axis + Fingers, and Plantigrade Legs!
        std::vector<Vec3> bodyPts;
        for (const auto& mp : prims) {
            if (mp.isRigidProp) continue;
            bodyPts.insert(bodyPts.end(), mp.worldPos.begin(), mp.worldPos.end());
        }
        if (bodyPts.empty()) {
            for (const auto& mp : prims) bodyPts.insert(bodyPts.end(), mp.worldPos.begin(), mp.worldPos.end());
        }

        // Trimmed front-back midpoint: immune to front-heavy armor/face triangle density AND isolated cape/weapon outliers!
        auto trimmedMidOf = [](std::vector<double>& v, double fallback) -> double {
            if (v.size() < 4) return fallback;
            std::sort(v.begin(), v.end());
            const size_t iLo = size_t(0.12 * double(v.size() - 1));
            const size_t iHi = size_t(0.88 * double(v.size() - 1));
            return 0.5 * (v[iLo] + v[iHi]);
        };

        // 1. Torso-core Z centerline at any height `yTarget`
        auto torsoCenterZ = [&](double yTarget, double bandHalf, double maxAbsX) -> double {
            std::vector<double> zs;
            for (const Vec3& p : bodyPts) {
                if (std::fabs(p.y - yTarget) <= bandHalf && std::fabs(p.x - cx) <= maxAbsX) zs.push_back(p.z);
            }
            return trimmedMidOf(zs, cz);
        };

        // 2. Detect anatomical crotch height via bilateral leg bifurcation scan
        double crotchY = lo.y + 0.47 * H;
        {
            double highestSplitY = -1e30;
            for (int si = 0; si < 24; ++si) {
                const double yS = lo.y + (0.08 + 0.48 * double(si) / 23.0) * H;
                const double halfB = 0.022 * H;
                double minLX = 1e30, maxRX = -1e30;
                size_t cntL = 0, cntR = 0;
                for (const Vec3& p : bodyPts) {
                    if (std::fabs(p.y - yS) > halfB) continue;
                    const double dx = p.x - cx;
                    if (dx > 0.012 * H && dx < 0.28 * H) { minLX = std::min(minLX, p.x); ++cntL; }
                    if (dx < -0.012 * H && dx > -0.28 * H) { maxRX = std::max(maxRX, p.x); ++cntR; }
                }
                if (cntL >= 4 && cntR >= 4 && (minLX - maxRX) > 0.012 * H) {
                    highestSplitY = yS;
                }
            }
            if (highestSplitY > lo.y + 0.34 * H && highestSplitY < lo.y + 0.56 * H) {
                crotchY = highestSplitY;
            }
        }
        const double hipsY = std::clamp(crotchY + 0.055 * H, lo.y + 0.47 * H, lo.y + 0.57 * H);

        // 3. Detect neck constriction & head centroid
        double neckY = lo.y + 0.83 * H;
        {
            double bestWidth = 1e30;
            double bestY = neckY;
            for (int si = 0; si < 14; ++si) {
                const double yS = lo.y + (0.76 + 0.12 * double(si) / 13.0) * H;
                double mnX = 1e30, mxX = -1e30;
                size_t cnt = 0;
                for (const Vec3& p : bodyPts) {
                    if (std::fabs(p.y - yS) <= 0.018 * H && std::fabs(p.x - cx) <= 0.18 * H) {
                        mnX = std::min(mnX, p.x);
                        mxX = std::max(mxX, p.x);
                        ++cnt;
                    }
                }
                if (cnt >= 6 && (mxX - mnX) > 0.02 * H && (mxX - mnX) < bestWidth) {
                    bestWidth = mxX - mnX;
                    bestY = yS;
                }
            }
            if (bestWidth < 0.18 * H) neckY = std::clamp(bestY, lo.y + 0.78 * H, lo.y + 0.87 * H);
        }
        double headY = lo.y + 0.89 * H;
        double headZ = cz + 0.01 * D;
        {
            std::vector<double> hys, hzs;
            for (const Vec3& p : bodyPts) {
                if (p.y > neckY + 0.01 * H && std::fabs(p.x - cx) <= 0.16 * H) {
                    hys.push_back(p.y);
                    hzs.push_back(p.z);
                }
            }
            if (hys.size() >= 8) {
                headY = std::clamp(trimmedMidOf(hys, headY), neckY + 0.03 * H, lo.y + 0.93 * H);
                headZ = trimmedMidOf(hzs, headZ);
            }
        }

        const double spineY = hipsY + 0.28 * (neckY - hipsY);
        const double spineTwistY = hipsY + 0.48 * (neckY - hipsY);
        const double spine1Y = hipsY + 0.68 * (neckY - hipsY);
        const double hipsZ = torsoCenterZ(hipsY, 0.04 * H, 0.16 * H);
        const double spineZ = torsoCenterZ(spineY, 0.04 * H, 0.15 * H);
        const double spine1Z = torsoCenterZ(spine1Y, 0.04 * H, 0.16 * H);
        const double neckZ = torsoCenterZ(neckY, 0.03 * H, 0.12 * H);

        const int hips = addJ("Hips", -1, {cx, hipsY, hipsZ});
        const int spine = addJ("Spine", hips, {cx, spineY, spineZ});
        int spineParent = spine;
        if (opts.includeTwistBones) {
            spineParent = addJ("SpineTwist", spine, {cx, spineTwistY, 0.5 * (spineZ + spine1Z)});
            hasTwist = true;
        }
        const int spine1 = addJ("Spine1", spineParent, {cx, spine1Y, spine1Z});
        const int neck = addJ("Neck", spine1, {cx, neckY, neckZ});
        int headParent = neck;
        if (opts.includeTwistBones) {
            headParent = addJ("NeckTwist", neck, {cx, 0.5 * (neckY + headY), 0.5 * (neckZ + headZ)});
            constraints.push_back({{"type", "copy_rotation"}, {"bone", "NeckTwist"}, {"target", "Head"}, {"axes", "y"}, {"scale", 0.5}, {"influence", 1.0}});
            constraints.push_back({{"type", "copy_rotation"}, {"bone", "SpineTwist"}, {"target", "Spine1"}, {"axes", "y"}, {"scale", 0.5}, {"influence", 1.0}});
        }
        const int head = addJ("Head", headParent, {cx, headY, headZ});
        if (opts.includeJaw) {
            addJ("Jaw", head, {cx, headY - 0.035 * H, headZ + 0.05 * D});
            hasJaw = true;
        }

        // 4. Measure true bilateral leg medial-axis (Hip -> Knee -> Ankle -> ToeBase)
        const double ankleY = lo.y + 0.065 * H;
        const double kneeY = lo.y + 0.50 * ((ankleY - lo.y) + (crotchY - lo.y));
        const double hipY = std::clamp(crotchY + 0.025 * H, lo.y + 0.44 * H, hipsY - 0.005 * H);
        auto legSliceXZ = [&](double yS, double defX, double defZ) -> std::pair<double, double> {
            std::vector<double> xs, zs;
            for (const Vec3& p : bodyPts) {
                if (std::fabs(p.y - yS) <= 0.035 * H && std::fabs(p.x - cx) > 0.015 * H && std::fabs(p.x - cx) < 0.24 * H) {
                    xs.push_back(std::fabs(p.x - cx));
                    zs.push_back(p.z);
                }
            }
            if (xs.size() < 6) return {defX, defZ};
            return {std::clamp(trimmedMidOf(xs, defX), 0.055 * H, 0.16 * H), trimmedMidOf(zs, defZ)};
        };
        const auto [ankleX, ankleZ] = legSliceXZ(ankleY, 0.085 * H, hipsZ - 0.01 * D);
        const auto [kneeX, kneeZ] = legSliceXZ(kneeY, 0.085 * H, hipsZ + 0.005 * D);
        const auto [hipXRaw, hipZ] = legSliceXZ(hipY, 0.085 * H, hipsZ);
        const double hipX = std::clamp(0.45 * hipXRaw + 0.55 * kneeX, 0.060 * H, 0.14 * H);

        // 5. Measure upper-chest shoulder width & bilateral arm medial-axis tracing (handles T-pose, deep A-pose, and bent arms!)
        double upperChestHalfW = 0.135 * H;
        {
            std::vector<double> ax;
            for (const Vec3& p : bodyPts) {
                if (p.y >= neckY - 0.105 * H && p.y <= neckY - 0.020 * H && std::fabs(p.x - cx) <= 0.22 * H) {
                    ax.push_back(std::fabs(p.x - cx));
                }
            }
            if (ax.size() >= 10) {
                std::sort(ax.begin(), ax.end());
                upperChestHalfW = std::clamp(ax[size_t(0.75 * double(ax.size() - 1))], 0.095 * H, 0.175 * H);
            }
        }
        double armSpanHalf = std::max(0.20 * H, 0.44 * W);
        {
            double maxArmX = 0.0;
            for (const Vec3& p : bodyPts) {
                if (p.y >= lo.y + 0.28 * H && p.y <= neckY + 0.04 * H) {
                    maxArmX = std::max(maxArmX, std::fabs(p.x - cx));
                }
            }
            if (maxArmX > 0.16 * H) armSpanHalf = maxArmX;
        }
        const double shoulderX = std::clamp(0.62 * upperChestHalfW, 0.055 * H, std::min(0.11 * H, 0.30 * armSpanHalf));
        const double upperArmX = std::clamp(0.95 * upperChestHalfW, shoulderX + 0.025 * H, std::min(0.165 * H, 0.46 * armSpanHalf));
        const double handX = std::max(upperArmX + 0.10 * H, 0.86 * armSpanHalf);

        // Shoulder height strictly sampled inside the upper acromion band so drooping A-pose forearms/skirts never pull it down!
        const double defaultShoulderY = std::clamp(neckY - 0.045 * H, lo.y + 0.72 * H, lo.y + 0.84 * H);
        double upperArmY = defaultShoulderY - 0.015 * H;
        double upperArmZ = spine1Z;
        {
            std::vector<double> sy, sz;
            for (const Vec3& p : bodyPts) {
                const double ax = std::fabs(p.x - cx);
                if (std::fabs(ax - upperArmX) <= 0.04 * H && p.y >= neckY - 0.12 * H && p.y <= neckY + 0.01 * H) {
                    sy.push_back(p.y);
                    sz.push_back(p.z);
                }
            }
            if (sy.size() >= 6) {
                upperArmY = std::clamp(trimmedMidOf(sy, upperArmY), neckY - 0.095 * H, neckY - 0.022 * H);
                upperArmZ = trimmedMidOf(sz, upperArmZ);
            }
        }
        const double shoulderY = std::clamp(0.45 * defaultShoulderY + 0.55 * upperArmY, neckY - 0.08 * H, neckY - 0.015 * H);
        const double shoulderZ = 0.5 * (spine1Z + upperArmZ);

        // Trace outer wrist/hand station strictly outside the torso/hip envelope (`|x| >= upperArmX + 0.04*H`)
        auto outerArmStationYZ = [&](double xStation, double minYBand, double maxYBand, double defY, double defZ) -> std::pair<double, double> {
            std::vector<double> ys, zs;
            const double halfX = std::max(0.032 * H, 0.14 * (handX - upperArmX));
            for (const Vec3& p : bodyPts) {
                const double ax = std::fabs(p.x - cx);
                if (std::fabs(ax - xStation) <= halfX && ax >= upperArmX + 0.025 * H && p.y >= minYBand && p.y <= maxYBand) {
                    ys.push_back(p.y);
                    zs.push_back(p.z);
                }
            }
            if (ys.size() < 6) return {defY, defZ};
            return {std::clamp(trimmedMidOf(ys, defY), minYBand, maxYBand), trimmedMidOf(zs, defZ)};
        };

        const auto [handY, handZ] = outerArmStationYZ(handX, lo.y + 0.28 * H, neckY + 0.03 * H, upperArmY, upperArmZ);
        // Elbow sits along the shoulder->hand corridor; sample in a radial band around the midpoint so both T-pose & steep A-pose stay centered!
        const double foreArmX = 0.5 * (upperArmX + handX);
        const double midLineY = 0.5 * (upperArmY + handY);
        const double elbowBand = std::max(0.09 * H, 0.35 * std::fabs(upperArmY - handY));
        const auto [elbowY, elbowZ] = outerArmStationYZ(foreArmX,
                                                        std::max(lo.y + 0.30 * H, midLineY - elbowBand),
                                                        std::min(neckY + 0.02 * H, midLineY + elbowBand),
                                                        midLineY,
                                                        0.5 * (upperArmZ + handZ) - 0.008 * D);

        // Run Automatic Semantic Mesh Segmentation (named layers + fused unnamed skirts/capes/tails/armor/hair!)
        if (opts.enableSemanticSegmentation) {
            SemanticLandmarks lm;
            lm.lo = lo; lm.hi = hi; lm.cx = cx; lm.cz = cz;
            lm.W = W; lm.H = H; lm.D = D;
            lm.hipY = hipY; lm.hipZ = hipZ;
            lm.spine1Y = spine1Y; lm.spine1Z = spine1Z;
            lm.neckY = neckY; lm.neckZ = neckZ;
            lm.headY = headY; lm.headZ = headZ;
            lm.shoulderY = shoulderY; lm.shoulderHalfW = upperChestHalfW;
            lm.hipHalfW = hipX;
            lm.kneeY = kneeY; lm.ankleY = ankleY;
            semRes = analyzeSemanticCharacter(semInputs, lm);
            hasSemanticSeg = true;
        }

        // Auto-spawn articulated Tail1..Tail4 bone chain when a posterior tail is detected!
        if (hasSemanticSeg && opts.autoDetectTail && semRes.tail.detected && semRes.tail.joints.size() >= 4) {
            int tParent = hips;
            for (int ti = 0; ti < 4; ++ti) {
                tParent = addJ("Tail" + std::to_string(ti + 1), tParent, semRes.tail.joints[size_t(ti)]);
                ++totalTailJointsAdded;
            }
        }

        // Pre-compute bilateral anatomical digit count (`0` mitten, `3` creature e.g. 3-digit creature, `4` cartoon, `5` human)
        struct HandFrame {
            Vec3 handPos, armDir, uThumb, uPalm;
            double handLen{0.15};
            DetectedHandAnatomy anat;
        };
        std::array<HandFrame, 2> handFrames;
        if (opts.includeFingers) {
            for (int s = 0; s < 2; ++s) {
                const double sgn = (s == 0) ? +1.0 : -1.0;
                auto& hf = handFrames[size_t(s)];
                hf.handPos = {cx + sgn * handX, handY, handZ};
                const Vec3 elbowPos{cx + sgn * foreArmX, elbowY, elbowZ};
                const Vec3 foreDir = vNorm(vSub(hf.handPos, elbowPos), {sgn, 0.0, 0.0});
                double distalMax = 0.0;
                Vec3 distalSum{0.0, 0.0, 0.0};
                size_t distalCnt = 0;
                for (const Vec3& p : bodyPts) {
                    const Vec3 rel = vSub(p, hf.handPos);
                    const double along = vDot(rel, foreDir);
                    if (along > 0.0 && along < 0.16 * H) {
                        const double perp = vLen(vSub(rel, vScale(foreDir, along)));
                        if (perp < 0.075 * H) {
                            distalMax = std::max(distalMax, along);
                            if (along > 0.02 * H) { distalSum = vAdd(distalSum, p); ++distalCnt; }
                        }
                    }
                }
                hf.armDir = foreDir;
                if (distalCnt >= 8) {
                    const Vec3 centroid = vScale(distalSum, 1.0 / double(distalCnt));
                    const Vec3 cDir = vNorm(vSub(centroid, hf.handPos), foreDir);
                    if (vDot(cDir, foreDir) > 0.55) hf.armDir = cDir;
                }
                hf.handLen = std::clamp(distalMax > 0.03 * H ? distalMax : 0.085 * H, 0.062 * H, 0.115 * H);
                Vec3 uT = vSub({0.0, 0.0, 1.0}, vScale(hf.armDir, vDot({0.0, 0.0, 1.0}, hf.armDir)));
                hf.uThumb = vNorm(uT, {0.0, 0.0, 1.0});
                Vec3 uP = vNorm(vCross(hf.uThumb, hf.armDir), {0.0, -1.0, 0.0});
                const double downAmt = std::clamp(-hf.armDir.y, 0.0, 1.0);
                const Vec3 palmWant{-sgn * (0.2 + 0.8 * downAmt), -(1.0 - downAmt), 0.0};
                if (vDot(uP, palmWant) < 0.0) uP = vScale(uP, -1.0);
                hf.uPalm = uP;
                hf.anat = detectHandDigitAnatomy(semInputs, s, hf.handPos, hf.armDir, hf.uThumb, hf.uPalm, hf.handLen, H);
            }
            if (opts.digitCountOverride >= 0) {
                detectedDigitsPerHand = std::clamp(opts.digitCountOverride, 0, 5);
                if (detectedDigitsPerHand == 1 || detectedDigitsPerHand == 2) detectedDigitsPerHand = 3;
            } else {
                detectedDigitsPerHand = std::max(handFrames[0].anat.detectedDigits, handFrames[1].anat.detectedDigits);
            }
        } else {
            detectedDigitsPerHand = 0;
        }

        for (int s = 0; s < 2; ++s) {
            const std::string side = (s == 0) ? "Left" : "Right";
            const double sgn = (s == 0) ? +1.0 : -1.0;
            const int sh = addJ(side + "Shoulder", spine1, {cx + sgn * shoulderX, shoulderY, shoulderZ});
            const int arm = addJ(side + "Arm", sh, {cx + sgn * upperArmX, upperArmY, upperArmZ});
            const int fa = addJ(side + "ForeArm", arm, {cx + sgn * foreArmX, elbowY, elbowZ});
            int handParent = fa;
            if (opts.includeTwistBones) {
                const Vec3 midFA = {cx + sgn * (0.5 * (foreArmX + handX)), 0.5 * (elbowY + handY), 0.5 * (elbowZ + handZ)};
                handParent = addJ(side + "ForeArmTwist", fa, midFA);
                constraints.push_back({{"type", "copy_rotation"}, {"bone", side + "ForeArmTwist"}, {"target", side + "Hand"}, {"axes", "xy"}, {"scale", 0.5}, {"influence", 1.0}});
            }
            const int hand = addJ(side + "Hand", handParent, {cx + sgn * handX, handY, handZ});

            if (opts.includeFingers && detectedDigitsPerHand > 0) {
                // Anatomical variable-digit 3-phalanx finger generator (`3` creature, `4` cartoon, `5` human; `0` mitten skipped cleanly!).
                // Fits detected lobes directly when available so creature hands (like 3-digit creature) have zero dummy bones!
                const auto& hf = handFrames[size_t(s)];
                const Vec3& handPos = hf.handPos;
                const Vec3& armDir = hf.armDir;
                const Vec3& uThumb = hf.uThumb;
                const Vec3& uPalm = hf.uPalm;
                const double handLen = hf.handLen;
                const double palmLen = 0.44 * handLen;
                const double fingerSpan = 0.54 * handLen;
                const double palmHalfW = 0.24 * handLen;

                // Oblique Thumb CMC -> MCP -> IP (3 phalanges)
                const Quat thumbRoll = qFromEulerXYZDeg({35.0, sgn * -42.0, sgn * 28.0});
                const Vec3 thDir = vNorm(vAdd(vScale(armDir, 0.72), vAdd(vScale(uThumb, 0.58), vScale(uPalm, 0.35))), armDir);
                Vec3 pTh1 = vAdd(handPos, vAdd(vScale(armDir, 0.22 * handLen), vScale(uThumb, 0.78 * palmHalfW)));
                Vec3 pTh2 = vAdd(pTh1, vScale(thDir, 0.25 * handLen));
                Vec3 pTh3 = vAdd(pTh2, vScale(thDir, 0.21 * handLen));
                if (int(hf.anat.lobes.size()) == detectedDigitsPerHand && !hf.anat.lobes.empty()) {
                    const auto& tl = hf.anat.lobes[0];
                    if (vLen(vSub(tl.tipPos, tl.basePos)) > 0.14 * handLen) {
                        pTh1 = vAdd(vScale(pTh1, 0.35), vScale(tl.basePos, 0.65));
                        pTh2 = tl.midPos;
                        pTh3 = tl.tipPos;
                    }
                }
                const int th1 = addJ(side + "Thumb1", hand, pTh1, thumbRoll);
                const int th2 = addJ(side + "Thumb2", th1, pTh2, thumbRoll);
                addJ(side + "Thumb3", th2, pTh3, thumbRoll);
                hasObliqueThumb = true;
                totalFingerJointsAdded += 3;

                // Non-thumb fingers: 2 fingers (3-digit), 3 fingers (4-digit), or 4 fingers (5-digit human)
                const int nNonThumb = std::clamp(detectedDigitsPerHand - 1, 0, 4);
                const char* fNames[4] = {"Index", "Middle", "Ring", "Pinky"};
                const double lat5[4] = {0.88, 0.28, -0.32, -0.88};
                const double lat4[3] = {0.82, 0.00, -0.82};
                const double lat3[2] = {0.58, -0.58};
                const double lenMult[4] = {0.92, 1.00, 0.94, 0.78};
                for (int f = 0; f < nNonThumb; ++f) {
                    const double fl = fingerSpan * lenMult[f];
                    const double lf = (nNonThumb == 2) ? lat3[f] : ((nNonThumb == 3) ? lat4[f] : lat5[f]);
                    Vec3 p1 = vAdd(handPos, vAdd(vScale(armDir, palmLen), vScale(uThumb, lf * palmHalfW)));
                    Vec3 p2 = vAdd(p1, vAdd(vScale(armDir, 0.44 * fl), vScale(uPalm, 0.05 * fl)));
                    Vec3 p3 = vAdd(p2, vAdd(vScale(armDir, 0.34 * fl), vScale(uPalm, 0.08 * fl)));
                    if (int(hf.anat.lobes.size()) == detectedDigitsPerHand && size_t(f + 1) < hf.anat.lobes.size()) {
                        const auto& flb = hf.anat.lobes[size_t(f + 1)];
                        if (vLen(vSub(flb.tipPos, flb.basePos)) > 0.14 * handLen) {
                            p1 = vAdd(vScale(p1, 0.35), vScale(flb.basePos, 0.65));
                            p2 = flb.midPos;
                            p3 = flb.tipPos;
                        }
                    }
                    const int f1 = addJ(side + fNames[f] + "1", hand, p1);
                    const int f2 = addJ(side + fNames[f] + "2", f1, p2);
                    addJ(side + fNames[f] + "3", f2, p3);
                    totalFingerJointsAdded += 3;
                }
            }

            const int ul = addJ(side + "UpLeg", hips, {cx + sgn * hipX, hipY, hipZ});
            const int lg = addJ(side + "Leg", ul, {cx + sgn * kneeX, kneeY, kneeZ});
            const int ft = addJ(side + "Foot", lg, {cx + sgn * ankleX, ankleY, ankleZ});
            addJ(side + "ToeBase", ft, {cx + sgn * ankleX, lo.y + 0.015 * H, ankleZ + 0.07 * D});
        }
    }

    // Apply any explicit guide position overrides from `opts.guides`
    double guideFitErrMm = 0.0;
    if (opts.guides.is_object()) {
        for (auto& j : joints) {
            if (opts.guides.contains(j.name) && opts.guides[j.name].is_array() && opts.guides[j.name].size() >= 3) {
                const Vec3 gp{opts.guides[j.name][0].get<double>(), opts.guides[j.name][1].get<double>(), opts.guides[j.name][2].get<double>()};
                guideFitErrMm = std::max(guideFitErrMm, vLen(vSub(gp, j.worldPos)) * 1000.0);
                j.worldPos = gp;
            }
        }
    }

    // Measure L/R rest symmetry error in mm
    double symErrMm = 0.0;
    for (size_t i = 0; i < joints.size(); ++i) {
        if (joints[i].name.rfind("Left", 0) == 0) {
            const std::string rName = "Right" + joints[i].name.substr(4);
            for (size_t k = 0; k < joints.size(); ++k) {
                if (joints[k].name == rName) {
                    // Check mirror symmetry across `cx` (or `cz` if quadruped faces along X)
                    const double d1 = std::fabs((joints[i].worldPos.x - cx) + (joints[k].worldPos.x - cx));
                    const double d2 = std::fabs((joints[i].worldPos.z - cz) + (joints[k].worldPos.z - cz));
                    symErrMm = std::max(symErrMm, std::min(d1, d2) * 1000.0);
                }
            }
        }
    }

    // Bake world positions onto mesh primitives if any mesh node had a non-identity transform, and reset mesh node transforms
    const size_t nj = joints.size();
    std::vector<std::pair<Vec3, Vec3>> boneSegs(nj);
    for (size_t j = 0; j < nj; ++j) {
        Vec3 tail = joints[j].worldPos;
        for (size_t c = 0; c < nj; ++c) {
            if (joints[c].parent == int(j)) { tail = joints[c].worldPos; break; }
        }
        boneSegs[j] = {joints[j].worldPos, tail};
    }

    // Helper to look up named bone index safely
    auto findJointIdx = [&](const std::string& nm) -> int {
        for (size_t j = 0; j < nj; ++j) if (joints[j].name == nm) return int(j);
        return -1;
    };
    const int jHipsIdx = std::max(0, findJointIdx("Hips"));
    const int jSpineIdx = findJointIdx("Spine") >= 0 ? findJointIdx("Spine") : jHipsIdx;
    const int jChestIdx = findJointIdx("Spine1") >= 0 ? findJointIdx("Spine1")
                        : (findJointIdx("Chest") >= 0 ? findJointIdx("Chest") : jSpineIdx);
    const int jNeckIdx = findJointIdx("Neck") >= 0 ? findJointIdx("Neck") : jChestIdx;
    const int jHeadIdx = findJointIdx("Head") >= 0 ? findJointIdx("Head") : jNeckIdx;
    const int jLShoulderIdx = findJointIdx("LeftShoulder") >= 0 ? findJointIdx("LeftShoulder") : jChestIdx;
    const int jRShoulderIdx = findJointIdx("RightShoulder") >= 0 ? findJointIdx("RightShoulder") : jChestIdx;
    const int jLArmIdx = findJointIdx("LeftArm") >= 0 ? findJointIdx("LeftArm") : jChestIdx;
    const int jRArmIdx = findJointIdx("RightArm") >= 0 ? findJointIdx("RightArm") : jChestIdx;
    const int jLForeIdx = findJointIdx("LeftForeArm") >= 0 ? findJointIdx("LeftForeArm") : jLArmIdx;
    const int jRForeIdx = findJointIdx("RightForeArm") >= 0 ? findJointIdx("RightForeArm") : jRArmIdx;
    const int jLHandIdx = findJointIdx("LeftHand") >= 0 ? findJointIdx("LeftHand") : jLForeIdx;
    const int jRHandIdx = findJointIdx("RightHand") >= 0 ? findJointIdx("RightHand") : jRForeIdx;
    const int jLUpLegIdx = findJointIdx("LeftUpLeg") >= 0 ? findJointIdx("LeftUpLeg") : jHipsIdx;
    const int jRUpLegIdx = findJointIdx("RightUpLeg") >= 0 ? findJointIdx("RightUpLeg") : jHipsIdx;
    const int jLLegIdx = findJointIdx("LeftLeg") >= 0 ? findJointIdx("LeftLeg") : jLUpLegIdx;
    const int jRLegIdx = findJointIdx("RightLeg") >= 0 ? findJointIdx("RightLeg") : jRUpLegIdx;

    // Pick exact anatomical anchor bone for each rigid attachment (weapons, belts, pouches, scabbards, armor plates)
    auto pickRigidAnchorJoint = [&](const MeshPrim& mp) -> int {
        const std::string nm = toLowerCopy(mp.name);
        Vec3 c{0, 0, 0};
        for (const Vec3& p : mp.worldPos) c = vAdd(c, p);
        if (!mp.worldPos.empty()) c = vScale(c, 1.0 / double(mp.worldPos.size()));
        const bool isLeft = (c.x >= cx);
        if (nm.find("waist") != std::string::npos || nm.find("belt") != std::string::npos ||
            nm.find("pelvis") != std::string::npos || nm.find("hip") != std::string::npos ||
            nm.find("front_handle") != std::string::npos || nm.find("nunchaku") != std::string::npos ||
            nm.find("holster") != std::string::npos || nm.find("lower") != std::string::npos) {
            return jHipsIdx;
        }
        if (nm.find("chest") != std::string::npos || nm.find("scabbard") != std::string::npos ||
            nm.find("sheath") != std::string::npos || nm.find("staff") != std::string::npos ||
            nm.find("quiver") != std::string::npos || nm.find("pack") != std::string::npos ||
            nm.find("cuirass") != std::string::npos || nm.find("breastplate") != std::string::npos ||
            nm.find("upper") != std::string::npos || nm.find("back_retainer") != std::string::npos) {
            return jChestIdx;
        }
        if (nm.find("helm") != std::string::npos || nm.find("hat") != std::string::npos ||
            nm.find("crown") != std::string::npos || nm.find("mask") != std::string::npos ||
            nm.find("visor") != std::string::npos) {
            return jHeadIdx;
        }
        if (nm.find("pauldron") != std::string::npos) return isLeft ? jLArmIdx : jRArmIdx;
        if (nm.find("bracer") != std::string::npos || nm.find("gauntlet") != std::string::npos) return isLeft ? jLForeIdx : jRForeIdx;
        if (nm.find("greave") != std::string::npos) return isLeft ? jLLegIdx : jRLegIdx;
        if (nm.find("sword") != std::string::npos || nm.find("katana") != std::string::npos ||
            nm.find("dagger") != std::string::npos || nm.find("blade") != std::string::npos ||
            nm.find("axe") != std::string::npos || nm.find("shield") != std::string::npos ||
            nm.find("gun") != std::string::npos || nm.find("rifle") != std::string::npos ||
            nm.find("weapon") != std::string::npos) {
            const double dLH = vLen(vSub(c, joints[size_t(jLHandIdx)].worldPos));
            const double dRH = vLen(vSub(c, joints[size_t(jRHandIdx)].worldPos));
            if (std::min(dLH, dRH) < 0.16 * H) return dLH <= dRH ? jLHandIdx : jRHandIdx;
            return (c.y < joints[size_t(jHipsIdx)].worldPos.y + 0.08 * H) ? jHipsIdx : jChestIdx;
        }
        // Fallback: closest non-finger, non-twist structural bone
        int bestJ = jChestIdx;
        double bestD = 1e30;
        for (size_t j = 0; j < nj; ++j) {
            if (fingerDigitFamily(joints[j].name) >= 0) continue;
            if (joints[j].name.find("Twist") != std::string::npos || joints[j].name.find("Toe") != std::string::npos) continue;
            const Vec3 a = boneSegs[j].first, b = boneSegs[j].second;
            const Vec3 ab = vSub(b, a);
            const double l2 = vLen2(ab);
            const double t = l2 > 1e-12 ? std::clamp(vDot(vSub(c, a), ab) / l2, 0.0, 1.0) : 0.0;
            const double d = vLen(vSub(c, vAdd(a, vScale(ab, t))));
            if (d < bestD) { bestD = d; bestJ = int(j); }
        }
        return bestJ;
    };

    J rigidAttachReport = J::array();
    J hangingClothReport = J::array();
    const double hipsRefY = joints[size_t(jHipsIdx)].worldPos.y;
    std::vector<int> jDigitFam(nj, -1);
    std::vector<int> jSide(nj, 0);
    std::vector<uint8_t> jIsTail(nj, 0);
    std::vector<int> tailJointIndices;
    for (size_t j = 0; j < nj; ++j) {
        jDigitFam[j] = fingerDigitFamily(joints[j].name);
        if (joints[j].name.rfind("Left", 0) == 0) jSide[j] = +1;
        else if (joints[j].name.rfind("Right", 0) == 0) jSide[j] = -1;
        if (joints[j].name.rfind("Tail", 0) == 0) {
            jIsTail[j] = 1;
            tailJointIndices.push_back(int(j));
        }
    }

    auto resolveBoneByName = [&](const std::string& bname, int fallback) -> int {
        if (bname.empty()) return fallback;
        const int idx = findJointIdx(bname);
        return idx >= 0 ? idx : fallback;
    };

    for (size_t mpi = 0; mpi < prims.size(); ++mpi) {
        const MeshPrim& mp = prims[mpi];
        const size_t nv = mp.worldPos.size();
        std::vector<float> posF(nv * 3), wgtF(nv * 4, 0.f), semF(nv, 0.f);
        glbedit::Stream jsOut;
        jsOut.componentType = 5123; jsOut.components = 4; jsOut.type = "VEC4";
        jsOut.count = nv; jsOut.values.assign(nv * 4, 0.0);

        const SemanticPrimResult* spr = (hasSemanticSeg && mpi < semRes.prims.size()) ? &semRes.prims[mpi] : nullptr;
        if (spr && spr->vertClass.size() == nv) {
            for (size_t v = 0; v < nv; ++v) semF[v] = float(uint8_t(spr->vertClass[v]));
        } else if (mp.isRigidProp) {
            std::fill(semF.begin(), semF.end(), float(uint8_t(SemanticClass::RigidAttachment)));
        } else if (mp.isHangingCloth) {
            std::fill(semF.begin(), semF.end(), float(uint8_t(SemanticClass::DeformableCloth)));
        }

        if (mp.isRigidProp) {
            const int anchorJ = pickRigidAnchorJoint(mp);
            rigidAttachReport.push_back({{"mesh", mp.name}, {"anchor_bone", joints[size_t(anchorJ)].name}, {"verts", nv}});
            for (size_t v = 0; v < nv; ++v) {
                posF[v * 3 + 0] = float(mp.worldPos[v].x);
                posF[v * 3 + 1] = float(mp.worldPos[v].y);
                posF[v * 3 + 2] = float(mp.worldPos[v].z);
                jsOut.values[v * 4] = double(anchorJ);
                wgtF[v * 4] = 1.0f;
            }
        } else if (mp.isHangingCloth) {
            // Anti-stretch hanging garment skinning: smooth waist/chest-anchored flow without cross-leg rubber-band tearing!
            double yMin = 1e30, yMax = -1e30;
            Vec3 c{0, 0, 0};
            for (const Vec3& p : mp.worldPos) {
                yMin = std::min(yMin, p.y); yMax = std::max(yMax, p.y);
                c = vAdd(c, p);
            }
            if (nv > 0) c = vScale(c, 1.0 / double(nv));
            const double ySpan = std::max(0.05 * H, yMax - yMin);
            const bool isUpperCloth = (c.y >= hipsRefY + 0.08 * H) ||
                                      (toLowerCopy(mp.name).find("cowl") != std::string::npos) ||
                                      (toLowerCopy(mp.name).find("cape") != std::string::npos) ||
                                      (toLowerCopy(mp.name).find("cloak") != std::string::npos);
            hangingClothReport.push_back({{"mesh", mp.name}, {"zone", isUpperCloth ? "upper_drape" : "lower_skirt"}, {"verts", nv}});
            for (size_t v = 0; v < nv; ++v) {
                const Vec3& p = mp.worldPos[v];
                posF[v * 3 + 0] = float(p.x);
                posF[v * 3 + 1] = float(p.y);
                posF[v * 3 + 2] = float(p.z);
                const double uDown = std::clamp((yMax - p.y) / ySpan, 0.0, 1.0);
                if (isUpperCloth) {
                    const double wNeck = std::clamp(0.28 * (1.0 - uDown), 0.0, 0.28);
                    const double lat = std::clamp((std::fabs(p.x - cx) - 0.06 * H) / (0.14 * H), 0.0, 1.0);
                    const double wSh = 0.22 * lat * (0.3 + 0.7 * uDown);
                    const double wChest = std::max(0.50, 1.0 - wNeck - wSh);
                    const double s = wChest + wNeck + wSh;
                    const int shJ = (p.x >= cx) ? jLShoulderIdx : jRShoulderIdx;
                    jsOut.values[v * 4 + 0] = double(jChestIdx); wgtF[v * 4 + 0] = float(wChest / s);
                    jsOut.values[v * 4 + 1] = double(jNeckIdx);  wgtF[v * 4 + 1] = float(wNeck / s);
                    jsOut.values[v * 4 + 2] = double(shJ);       wgtF[v * 4 + 2] = float(wSh / s);
                } else {
                    const double absX = std::fabs(p.x - cx);
                    const double sideFade = std::clamp((absX - 0.055 * H) / (0.10 * H), 0.0, 1.0);
                    const double wLeg = 0.28 * uDown * sideFade;
                    const double wHips = 1.0 - wLeg;
                    const int legJ = (p.x >= cx) ? jLUpLegIdx : jRUpLegIdx;
                    jsOut.values[v * 4 + 0] = double(jHipsIdx); wgtF[v * 4 + 0] = float(wHips);
                    if (wLeg > 1e-4) {
                        jsOut.values[v * 4 + 1] = double(legJ); wgtF[v * 4 + 1] = float(wLeg);
                    }
                }
            }
        } else {
            // Compute per-primitive cloth vertical bounds for fused unnamed skirts/capes
            double fusedSkirtMaxY = hipsRefY + 0.025 * H;
            double fusedSkirtMinY = hasSemanticSeg && semRes.fusedSkirtDetected ? semRes.fusedSkirtBottomY : (hipsRefY - 0.28 * H);
            const double fusedSkirtSpan = std::max(0.08 * H, fusedSkirtMaxY - fusedSkirtMinY);
            const Vec3 lHandP = joints[size_t(jLHandIdx)].worldPos;
            const Vec3 rHandP = joints[size_t(jRHandIdx)].worldPos;
            const double maxFingerReach = 0.125 * H;
            size_t fusedClothVerts = 0, fusedRigidVerts = 0, fusedTailVerts = 0;

            // Check whether fused lower-skirt vertices are topologically welded to lower-leg Body vertices
            // below the skirt hem: if welded, preserve `_FORGE_SEMANTIC == 1` for NeDO cloth sim while keeping
            // smooth DQS static skinning so welded leg seams never suffer hard Hips/Thigh shear!
            bool fusedSkirtWeldedToLegs = false;
            if (spr && spr->vertClass.size() == nv && mp.tris.size() >= 3) {
                size_t weldCrossings = 0;
                const double hemBandY = fusedSkirtMinY + 0.05 * H;
                for (size_t ti = 0; ti + 2 < mp.tris.size(); ti += 3) {
                    const uint32_t tri[3] = {mp.tris[ti], mp.tris[ti + 1], mp.tris[ti + 2]};
                    if (tri[0] >= nv || tri[1] >= nv || tri[2] >= nv) continue;
                    bool hasCloth = false, hasLowBody = false;
                    for (uint32_t vi : tri) {
                        const SemanticClass c = spr->vertClass[vi];
                        if (c == SemanticClass::DeformableCloth && (vi >= spr->clothZone.size() || spr->clothZone[vi] == 1)) {
                            hasCloth = true;
                        } else if (c == SemanticClass::Body && mp.worldPos[vi].y <= hemBandY) {
                            hasLowBody = true;
                        }
                    }
                    if (hasCloth && hasLowBody) ++weldCrossings;
                }
                fusedSkirtWeldedToLegs = (weldCrossings >= 4);
            }

            for (size_t v = 0; v < nv; ++v) {
                const Vec3& vp = mp.worldPos[v];
                posF[v * 3 + 0] = float(vp.x);
                posF[v * 3 + 1] = float(vp.y);
                posF[v * 3 + 2] = float(vp.z);

                const SemanticClass vc = (spr && v < spr->vertClass.size()) ? spr->vertClass[v] : SemanticClass::Body;

                // Region 1: Semantic RigidAttachment / Armor -> 100% single-bone rigid lock!
                if (vc == SemanticClass::RigidAttachment || vc == SemanticClass::Armor) {
                    const std::string ancName = (spr && v < spr->rigidAnchor.size()) ? spr->rigidAnchor[v] : "";
                    const int anchorJ = resolveBoneByName(ancName, pickRigidAnchorJoint(mp));
                    jsOut.values[v * 4 + 0] = double(anchorJ);
                    wgtF[v * 4 + 0] = 1.0f;
                    ++fusedRigidVerts;
                    continue;
                }

                // Region 2: Semantic DeformableCloth -> anti-stretch cloth skinning for open-hem skirts/capes;
                // welded watertight lower shells keep `_FORGE_SEMANTIC == 1` for NeDO physics and smooth DQS skinning!
                if (vc == SemanticClass::DeformableCloth) {
                    const uint8_t czZone = (spr && v < spr->clothZone.size()) ? spr->clothZone[v] : uint8_t(1);
                    ++fusedClothVerts;
                    if (czZone == 2) {
                        // Upper cape/cowl: Spine1 + gentle Neck/Shoulder drape
                        const double uDown = std::clamp((joints[size_t(jNeckIdx)].worldPos.y - vp.y) / std::max(0.10 * H, 0.35 * H), 0.0, 1.0);
                        const double wNeck = std::clamp(0.25 * (1.0 - uDown), 0.0, 0.25);
                        const double lat = std::clamp((std::fabs(vp.x - cx) - 0.06 * H) / (0.14 * H), 0.0, 1.0);
                        const double wSh = 0.18 * lat * (0.3 + 0.7 * uDown);
                        const double wChest = std::max(0.55, 1.0 - wNeck - wSh);
                        const double s = wChest + wNeck + wSh;
                        const int shJ = (vp.x >= cx) ? jLShoulderIdx : jRShoulderIdx;
                        jsOut.values[v * 4 + 0] = double(jChestIdx); wgtF[v * 4 + 0] = float(wChest / s);
                        jsOut.values[v * 4 + 1] = double(jNeckIdx);  wgtF[v * 4 + 1] = float(wNeck / s);
                        jsOut.values[v * 4 + 2] = double(shJ);       wgtF[v * 4 + 2] = float(wSh / s);
                        continue;
                    } else if (!fusedSkirtWeldedToLegs) {
                        // Open-hem bell coat / skirt / robe: smooth Hips-dominant drape with unilateral outer leg swing
                        const double uDown = std::clamp((fusedSkirtMaxY - vp.y) / fusedSkirtSpan, 0.0, 1.0);
                        const double absX = std::fabs(vp.x - cx);
                        const double sideFade = std::clamp((absX - 0.045 * H) / (0.10 * H), 0.0, 1.0);
                        const double seamFeather = std::clamp((uDown - 0.72) / 0.28, 0.0, 1.0);
                        const double wLeg = std::clamp(0.28 * uDown * sideFade + 0.42 * seamFeather * sideFade, 0.0, 0.70);
                        const double wHips = 1.0 - wLeg;
                        const int legJ = (vp.x >= cx) ? jLUpLegIdx : jRUpLegIdx;
                        jsOut.values[v * 4 + 0] = double(jHipsIdx); wgtF[v * 4 + 0] = float(wHips);
                        if (wLeg > 1e-4) {
                            jsOut.values[v * 4 + 1] = double(legJ); wgtF[v * 4 + 1] = float(wLeg);
                        }
                        continue;
                    }
                    // Welded watertight skirt: fall through to smooth DQS body skinning (zero welded-seam shear!)
                }

                // Region 3: Semantic Tail -> smooth articulated Tail1..Tail4 binding (ZERO thigh/leg grab!)
                if (vc == SemanticClass::Tail && !tailJointIndices.empty()) {
                    ++fusedTailVerts;
                    std::vector<std::pair<double, uint16_t>> tCand;
                    for (int tj : tailJointIndices) {
                        const Vec3 a = boneSegs[size_t(tj)].first, b = boneSegs[size_t(tj)].second;
                        const Vec3 ab = vSub(b, a);
                        const double l2 = vLen2(ab);
                        const double t = l2 > 1e-12 ? std::clamp(vDot(vSub(vp, a), ab) / l2, 0.0, 1.0) : 0.0;
                        const double d = vLen(vSub(vp, vAdd(a, vScale(ab, t))));
                        tCand.push_back({1.0 / std::pow(d + 0.015 * H, 4.0), uint16_t(tj)});
                    }
                    // Gentle root blend to Hips only right at the pelvis seam
                    const double dTailRoot = vLen(vSub(vp, joints[size_t(tailJointIndices.front())].worldPos));
                    if (dTailRoot < 0.08 * H) {
                        tCand.push_back({0.45 / std::pow(dTailRoot + 0.02 * H, 4.0), uint16_t(jHipsIdx)});
                    }
                    std::sort(tCand.rbegin(), tCand.rend());
                    if (tCand.size() > 3) tCand.resize(3);
                    double s = 0.0;
                    for (const auto& c : tCand) s += c.first;
                    for (size_t k = 0; k < tCand.size(); ++k) {
                        jsOut.values[v * 4 + k] = double(tCand[k].second);
                        wgtF[v * 4 + k] = float(tCand[k].first / std::max(1e-12, s));
                    }
                    continue;
                }

                // Region 4: Semantic Hair -> Head-dominant + soft Neck/Chest drape (zero arm/shoulder pull!)
                if (vc == SemanticClass::Hair) {
                    const double belowNeck = std::clamp((joints[size_t(jNeckIdx)].worldPos.y - vp.y) / std::max(0.06 * H, 0.22 * H), 0.0, 1.0);
                    const double wChest = 0.28 * belowNeck;
                    const double wNeck = 0.14 * belowNeck;
                    const double wHead = 1.0 - wChest - wNeck;
                    jsOut.values[v * 4 + 0] = double(jHeadIdx); wgtF[v * 4 + 0] = float(wHead);
                    if (wNeck > 1e-4)  { jsOut.values[v * 4 + 1] = double(jNeckIdx);  wgtF[v * 4 + 1] = float(wNeck); }
                    if (wChest > 1e-4) { jsOut.values[v * 4 + 2] = double(jChestIdx); wgtF[v * 4 + 2] = float(wChest); }
                    continue;
                }

                // Region 5: Semantic SoftAccessory -> damped primary anchor + Spine1/Hips follow
                if (vc == SemanticClass::SoftAccessory) {
                    const std::string ancName = (spr && v < spr->rigidAnchor.size()) ? spr->rigidAnchor[v] : "";
                    const int anchorJ = resolveBoneByName(ancName, jChestIdx);
                    jsOut.values[v * 4 + 0] = double(anchorJ);
                    wgtF[v * 4 + 0] = 0.85f;
                    jsOut.values[v * 4 + 1] = double(jChestIdx);
                    wgtF[v * 4 + 1] = 0.15f;
                    continue;
                }

                // Region 0: Core Body (skin & muscles -> DQS skeletal deformation)
                // Enforce strict bilateral L/R limb isolation so close legs/feet/hands NEVER grab opposite-side bones!
                const int vSide = (vp.x >= cx + 0.004 * H) ? +1 : ((vp.x <= cx - 0.004 * H) ? -1 : 0);
                const bool inLowerLegs = (vp.y < hipsRefY - 0.035 * H);
                const bool belowMidThigh = (vp.y < hipsRefY - 0.14 * H);
                const bool inLateralArm = (std::fabs(vp.x - cx) > 0.155 * H) && (vp.y > hipsRefY - 0.16 * H);
                std::vector<std::pair<double, uint16_t>> cand;
                cand.reserve(nj);
                for (size_t j = 0; j < nj; ++j) {
                    if (jIsTail[j]) continue; // tail bones NEVER grab body thighs/pelvis!
                    if (jDigitFam[j] >= 0) {
                        const Vec3& hp = (jSide[j] >= 0) ? lHandP : rHandP;
                        if (vLen(vSub(vp, hp)) > maxFingerReach) continue; // fingers NEVER grab thighs/hips/torso!
                    }
                    // Strict bilateral L/R isolation on separated legs, feet, toes, and lateral arms/hands!
                    if (vSide != 0 && jSide[j] == -vSide && (inLowerLegs || inLateralArm || std::fabs(vp.x - cx) > 0.06 * H))
                        continue;
                    // Prevent lower legs/ankles/feet from being pulled by torso/arm/hand bones, and arms from pulling on legs!
                    const std::string& jn = joints[j].name;
                    const bool isLegBone = (jn.find("Leg") != std::string::npos || jn.find("Foot") != std::string::npos ||
                                            jn.find("Toe") != std::string::npos || jn.find("thigh") != std::string::npos ||
                                            jn.find("calf") != std::string::npos || jn.find("foot") != std::string::npos);
                    const bool isArmBone = (jn.find("Arm") != std::string::npos || jn.find("Hand") != std::string::npos ||
                                            jn.find("Shoulder") != std::string::npos || jDigitFam[j] >= 0);
                    if (belowMidThigh && !isLegBone && std::fabs(vp.x - cx) < 0.155 * H) continue;
                    if (inLateralArm && isLegBone) continue;
                    if (inLowerLegs && std::fabs(vp.x - cx) < 0.155 * H && isArmBone) continue;

                    const Vec3 a = boneSegs[j].first, b = boneSegs[j].second;
                    const Vec3 ab = vSub(b, a);
                    const double l2 = vLen2(ab);
                    const double t = l2 > 1e-12 ? std::clamp(vDot(vSub(vp, a), ab) / l2, 0.0, 1.0) : 0.0;
                    const double d = vLen(vSub(vp, vAdd(a, vScale(ab, t))));
                    const double eps = (jDigitFam[j] >= 0) ? (0.004 * H)
                                     : (belowMidThigh || inLateralArm ? (0.011 * H) : (0.016 * H));
                    const double pwr = (belowMidThigh || inLateralArm) ? 5.0 : 4.0;
                    const double w = 1.0 / std::pow(d + eps, pwr);
                    cand.push_back({w, uint16_t(j)});
                }
                std::sort(cand.rbegin(), cand.rend());
                const uint16_t domJ = cand.empty() ? 0 : cand[0].second;
                const int domFam = jDigitFam[domJ];
                const int domSide = jSide[domJ];
                std::vector<std::pair<double, uint16_t>> filt;
                filt.reserve(4);
                for (const auto& c : cand) {
                    if (domSide != 0 && jSide[c.second] == -domSide) continue; // NEVER mix Left & Right limb bones!
                    if (domFam >= 0) {
                        const int cf = jDigitFam[c.second];
                        const bool sameHand = (domSide > 0 && int(c.second) == jLHandIdx) || (domSide < 0 && int(c.second) == jRHandIdx);
                        if (!(cf == domFam && jSide[c.second] == domSide) && !sameHand) continue;
                    }
                    filt.push_back(c);
                    if (filt.size() == 4) break;
                }
                if (filt.empty() && !cand.empty()) filt.push_back(cand[0]);
                double sum = 0.0;
                for (const auto& c : filt) sum += c.first;
                for (size_t k = 0; k < filt.size(); ++k) {
                    jsOut.values[v * 4 + k] = double(filt[k].second);
                    wgtF[v * 4 + k] = float(filt[k].first / std::max(1e-12, sum));
                }
            }
            if (fusedClothVerts > 0) hangingClothReport.push_back({{"mesh", mp.name}, {"zone", "fused_semantic_cloth"}, {"verts", fusedClothVerts}});
            if (fusedRigidVerts > 0) rigidAttachReport.push_back({{"mesh", mp.name}, {"anchor_bone", "semantic_auto"}, {"verts", fusedRigidVerts}});
            (void)fusedTailVerts;
        }

        J& prim = js["meshes"][mp.meshIdx]["primitives"][mp.primIdx];
        prim["attributes"]["POSITION"] = ed.addFloats(posF, "VEC3", 34962, true);
        prim["attributes"]["_FORGE_SEMANTIC"] = ed.addFloats(semF, "SCALAR", 34962, false);
        if (prim["attributes"].contains("NORMAL") && mp.nodeIdx >= 0 && size_t(mp.nodeIdx) < worldMats.size()) {
            const auto& wm = worldMats[size_t(mp.nodeIdx)];
            const auto nS = ed.read(prim["attributes"]["NORMAL"].get<size_t>());
            if (nS.count == mp.worldPos.size()) {
                std::vector<float> nrmF(nS.count * 3);
                for (size_t v = 0; v < nS.count; ++v) {
                    const double nx = nS.at(v, 0), ny = nS.at(v, 1), nz = nS.at(v, 2);
                    const Vec3 wn = vNorm({wm[0] * nx + wm[4] * ny + wm[8] * nz,
                                           wm[1] * nx + wm[5] * ny + wm[9] * nz,
                                           wm[2] * nx + wm[6] * ny + wm[10] * nz}, {0.0, 1.0, 0.0});
                    nrmF[v * 3 + 0] = float(wn.x);
                    nrmF[v * 3 + 1] = float(wn.y);
                    nrmF[v * 3 + 2] = float(wn.z);
                }
                prim["attributes"]["NORMAL"] = ed.addFloats(nrmF, "VEC3", 34962, false);
            }
        }
        prim["attributes"]["JOINTS_0"] = ed.add(jsOut, 34962);
        prim["attributes"]["WEIGHTS_0"] = ed.addFloats(wgtF, "VEC4", 34962);
        if (mp.nodeIdx >= 0) {
            J& nd = js["nodes"][size_t(mp.nodeIdx)];
            nd.erase("translation");
            nd.erase("rotation");
            nd.erase("scale");
            nd.erase("matrix");
            nd["skin"] = 0;
        }
    }

    // Reparent baked world-space skinned mesh nodes cleanly to scene root (glTF 2.0 §3.7.3.1!)
    // so legacy FBX/Sketchfab ancestor nodes (0.01 cm scale, 90-deg Z-up rotations) NEVER double-transform baked vertices!
    {
        std::set<size_t> bakedMeshNodes;
        for (const auto& mp : prims) if (mp.nodeIdx >= 0) bakedMeshNodes.insert(size_t(mp.nodeIdx));
        if (!bakedMeshNodes.empty()) {
            for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
                auto& nd = js["nodes"][ni];
                if (!nd.contains("children") || !nd["children"].is_array()) continue;
                J kept = J::array();
                for (const auto& c : nd["children"]) {
                    const size_t ci = c.get<size_t>();
                    if (!bakedMeshNodes.count(ci)) kept.push_back(ci);
                }
                if (kept.empty()) nd.erase("children");
                else nd["children"] = std::move(kept);
            }
            if (!js.contains("scenes") || js["scenes"].empty()) {
                js["scenes"] = J::array({J::object({{"nodes", J::array()}})});
            }
            auto& rootNodes = js["scenes"][0]["nodes"];
            std::set<size_t> inRoots;
            for (const auto& rn : rootNodes) inRoots.insert(rn.get<size_t>());
            for (size_t mn : bakedMeshNodes) {
                if (inRoots.insert(mn).second) rootNodes.push_back(mn);
            }
        }
    }

    // Append skeleton joint nodes + skin[0] + inverseBindMatrices!
    const size_t firstJointNode = js["nodes"].size();
    std::vector<float> ibmAll(nj * 16);
    J skinJointsArr = J::array();
    for (size_t j = 0; j < nj; ++j) {
        const int p = joints[j].parent;
        Vec3 locT = joints[j].worldPos;
        Quat locR = joints[j].worldRot;
        if (p >= 0) {
            locT = qRot(qConj(joints[size_t(p)].worldRot), vSub(joints[j].worldPos, joints[size_t(p)].worldPos));
            locR = qMul(qConj(joints[size_t(p)].worldRot), joints[j].worldRot);
        }
        J jNode = {
            {"name", joints[j].name},
            {"translation", {locT.x, locT.y, locT.z}},
            {"rotation", {locR[0], locR[1], locR[2], locR[3]}},
            {"scale", {1.0, 1.0, 1.0}},
        };
        J ch = J::array();
        for (size_t c = 0; c < nj; ++c) if (joints[c].parent == int(j)) ch.push_back(firstJointNode + c);
        if (!ch.empty()) jNode["children"] = ch;
        js["nodes"].push_back(std::move(jNode));
        skinJointsArr.push_back(firstJointNode + j);

        const auto ibm = invertAffineRigidOrUniform(joints[j].worldPos, joints[j].worldRot);
        std::copy(ibm.begin(), ibm.end(), ibmAll.begin() + std::ptrdiff_t(j * 16));
    }
    js["scenes"][0]["nodes"].push_back(firstJointNode);
    const size_t ibmAcc = ed.addFloats(ibmAll, "MAT4", 0, false);
    js["skins"] = J::array({J::object({
        {"name", arch + "_template_skin"},
        {"skeleton", firstJointNode},
        {"joints", skinJointsArr},
        {"inverseBindMatrices", ibmAcc},
    })});
    if (hasSemanticSeg) {
        J semMeta = semRes.summary;
        semMeta["detected_digits_per_hand"] = detectedDigitsPerHand;
        semMeta["finger_joints"] = totalFingerJointsAdded;
        semMeta["tail_joints"] = totalTailJointsAdded;
        js["asset"]["extras"]["forge_semantic"] = std::move(semMeta);
    }

    // Synthesize template trial animations (`trial_walk`, `trial_each_joint`, plus archetype clip)!
    auto findJ = [&](const std::string& nm) -> int {
        for (size_t j = 0; j < nj; ++j) if (joints[j].name == nm) return int(j);
        return -1;
    };
    auto buildClipGLTF = [&](const std::string& clipName, double dur, int nF, auto&& poseFn) -> J {
        std::vector<float> times(static_cast<size_t>(nF));
        std::vector<std::vector<float>> rots(nj, std::vector<float>(size_t(nF) * 4));
        std::vector<float> rootPos(size_t(nF) * 3);
        for (int f = 0; f < nF; ++f) {
            const double t = (dur * f) / double(std::max(1, nF - 1));
            const double phase = 2.0 * kPi * (double(f) / double(std::max(1, nF - 1)));
            times[size_t(f)] = float(t);
            std::vector<Quat> localDelta(nj, qIdent());
            Vec3 rootShift{0, 0, 0};
            poseFn(t, phase, localDelta, rootShift);
            rootPos[size_t(f) * 3 + 0] = float(joints[0].worldPos.x + rootShift.x);
            rootPos[size_t(f) * 3 + 1] = float(joints[0].worldPos.y + rootShift.y);
            rootPos[size_t(f) * 3 + 2] = float(joints[0].worldPos.z + rootShift.z);

            for (size_t j = 0; j < nj; ++j) {
                const int p = joints[j].parent;
                const Quat restLoc = p >= 0 ? qMul(qConj(joints[size_t(p)].worldRot), joints[j].worldRot) : joints[j].worldRot;
                const Quat q = qMul(restLoc, localDelta[j]);
                rots[j][size_t(f) * 4 + 0] = float(q[0]);
                rots[j][size_t(f) * 4 + 1] = float(q[1]);
                rots[j][size_t(f) * 4 + 2] = float(q[2]);
                rots[j][size_t(f) * 4 + 3] = float(q[3]);
            }
        }
        const size_t tAcc = ed.addFloats(times, "SCALAR", 0, true);
        J samplers = J::array(), channels = J::array();
        samplers.push_back({{"input", tAcc}, {"output", ed.addFloats(rootPos, "VEC3", 0, false)}, {"interpolation", "LINEAR"}});
        channels.push_back({{"sampler", 0}, {"target", {{"node", firstJointNode}, {"path", "translation"}}}});
        for (size_t j = 0; j < nj; ++j) {
            samplers.push_back({{"input", tAcc}, {"output", ed.addFloats(rots[j], "VEC4", 0, false)}, {"interpolation", "LINEAR"}});
            channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", firstJointNode + j}, {"path", "rotation"}}}});
        }
        return {{"name", clipName}, {"samplers", samplers}, {"channels", channels}};
    };

    J animations = J::array();
    if (arch == "quadruped") {
        // 4-beat lateral quadruped walk (`LH -> LF -> RH -> RF`)!
        const Vec3 swingAxis = (W > D * 1.15) ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
        animations.push_back(buildClipGLTF("trial_walk", 1.2, 37, [&](double, double ph, std::vector<Quat>& dq, Vec3& rShift) {
            rShift.y = 0.012 * H * std::sin(2.0 * ph);
            const double phLF = ph, phRF = ph + kPi, phLH = ph - 0.5 * kPi, phRH = ph + 0.5 * kPi;
            auto swingLeg = [&](const std::string& upper, const std::string& mid, const std::string& low, double lph, bool hind) {
                const int ju = findJ(upper), jm = findJ(mid), jl = findJ(low);
                const double hipAng = 22.0 * std::sin(lph) * kPi / 180.0;
                const double kneeLift = std::max(0.0, std::cos(lph)) * (hind ? -32.0 : 32.0) * kPi / 180.0;
                if (ju >= 0) dq[size_t(ju)] = qAxisAngle(swingAxis, hipAng);
                if (jm >= 0) dq[size_t(jm)] = qAxisAngle(swingAxis, kneeLift);
                if (jl >= 0) dq[size_t(jl)] = qAxisAngle(swingAxis, -0.5 * kneeLift);
            };
            swingLeg("LeftHumerus", "LeftRadius", "LeftCarpus", phLF, false);
            swingLeg("RightHumerus", "RightRadius", "RightCarpus", phRF, false);
            swingLeg("LeftFemur", "LeftTibia", "LeftHock", phLH, true);
            swingLeg("RightFemur", "RightTibia", "RightHock", phRH, true);
            if (int nk = findJ("Neck1"); nk >= 0) dq[size_t(nk)] = qAxisAngle(swingAxis, 0.06 * std::sin(2.0 * ph));
            if (int tl = findJ("Tail1"); tl >= 0) dq[size_t(tl)] = qAxisAngle({0, 1, 0}, 0.18 * std::sin(ph));
        }));
    } else if (arch == "bird") {
        animations.push_back(buildClipGLTF("trial_walk", 1.0, 31, [&](double, double ph, std::vector<Quat>& dq, Vec3& rShift) {
            rShift.y = 0.02 * H * std::fabs(std::sin(ph));
            if (int lw = findJ("LeftHumerus"); lw >= 0) dq[size_t(lw)] = qAxisAngle({0, 0, 1}, 0.55 * std::sin(ph));
            if (int rw = findJ("RightHumerus"); rw >= 0) dq[size_t(rw)] = qAxisAngle({0, 0, -1}, 0.55 * std::sin(ph));
            if (int ll = findJ("LeftUpLeg"); ll >= 0) dq[size_t(ll)] = qAxisAngle({1, 0, 0}, 0.30 * std::sin(ph));
            if (int rl = findJ("RightUpLeg"); rl >= 0) dq[size_t(rl)] = qAxisAngle({1, 0, 0}, -0.30 * std::sin(ph));
        }));
    } else {
        // Humanoid `trial_walk` + `trial_jaw_thumb`!
        animations.push_back(buildClipGLTF("trial_walk", 1.2, 37, [&](double, double ph, std::vector<Quat>& dq, Vec3& rShift) {
            rShift.y = 0.015 * H * std::cos(2.0 * ph);
            if (int lul = findJ("LeftUpLeg"); lul >= 0) dq[size_t(lul)] = qAxisAngle({1, 0, 0}, 0.42 * std::sin(ph));
            if (int rul = findJ("RightUpLeg"); rul >= 0) dq[size_t(rul)] = qAxisAngle({1, 0, 0}, -0.42 * std::sin(ph));
            if (int llg = findJ("LeftLeg"); llg >= 0) dq[size_t(llg)] = qAxisAngle({1, 0, 0}, std::max(0.0, -std::cos(ph)) * 0.65);
            if (int rlg = findJ("RightLeg"); rlg >= 0) dq[size_t(rlg)] = qAxisAngle({1, 0, 0}, std::max(0.0, std::cos(ph)) * 0.65);
            if (int la = findJ("LeftArm"); la >= 0) dq[size_t(la)] = qAxisAngle({1, 0, 0}, -0.28 * std::sin(ph));
            if (int ra = findJ("RightArm"); ra >= 0) dq[size_t(ra)] = qAxisAngle({1, 0, 0}, 0.28 * std::sin(ph));
            if (int sp1 = findJ("Spine1"); sp1 >= 0) dq[size_t(sp1)] = qAxisAngle({0, 1, 0}, 0.12 * std::sin(ph));
        }));
        animations.push_back(buildClipGLTF("trial_jaw_thumb", 1.0, 31, [&](double, double ph, std::vector<Quat>& dq, Vec3&) {
            const double open01 = 0.5 - 0.5 * std::cos(ph);
            if (int jw = findJ("Jaw"); jw >= 0) dq[size_t(jw)] = qAxisAngle({1, 0, 0}, 0.38 * open01);
            if (int hd = findJ("Head"); hd >= 0) dq[size_t(hd)] = qAxisAngle({0, 1, 0}, 0.35 * std::sin(ph));
            if (int lh = findJ("LeftHand"); lh >= 0) dq[size_t(lh)] = qAxisAngle({1, 0, 0}, 0.50 * std::sin(ph));
            if (int lt1 = findJ("LeftThumb1"); lt1 >= 0) dq[size_t(lt1)] = qAxisAngle({1, 0, 0}, 0.55 * open01);
            if (int rt1 = findJ("RightThumb1"); rt1 >= 0) dq[size_t(rt1)] = qAxisAngle({1, 0, 0}, 0.55 * open01);
        }));
    }

    // `trial_each_joint` calisthenics strip across major joints
    animations.push_back(buildClipGLTF("trial_each_joint", 2.0, 41, [&](double t, double, std::vector<Quat>& dq, Vec3&) {
        const double u = t / 2.0; // 0..1 across 4 windows
        const double pulse = std::sin(kPi * std::fmod(u * 4.0, 1.0));
        const double armSwing = (W < 0.65 * H) ? 0.45 : 0.60;
        if (u < 0.25) {
            for (const char* n : {"LeftArm", "LeftHumerus"}) if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({0, 0, 1}, armSwing * pulse);
            for (const char* n : {"RightArm", "RightHumerus"}) if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({0, 0, -1}, armSwing * pulse);
        } else if (u < 0.50) {
            for (const char* n : {"LeftForeArm", "RightForeArm", "LeftRadius", "RightRadius"})
                if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({1, 0, 0}, -0.75 * pulse);
        } else if (u < 0.75) {
            for (const char* n : {"LeftUpLeg", "LeftFemur"}) if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({1, 0, 0}, -0.60 * pulse);
            for (const char* n : {"RightUpLeg", "RightFemur"}) if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({1, 0, 0}, 0.50 * pulse);
        } else {
            for (const char* n : {"Head", "Spine1"}) if (int j = findJ(n); j >= 0) dq[size_t(j)] = qAxisAngle({0, 1, 0}, 0.45 * pulse);
        }
    }));

    js["animations"] = std::move(animations);
    if (!constraints.empty()) {
        js["asset"]["extras"]["forge_constraints"] = constraints;
    }

    if (const auto parent = fs::path(outputGlb).parent_path(); !parent.empty()) fs::create_directories(parent);
    const std::string rawStage = outputGlb + ".tmpl_raw.glb";
    ed.write(rawStage);

    // Refine weights with our Cotangent Bone-Heat solver (`computeBoneHeatWeightsGLB`) + evaluate twist constraints!
    std::string curStage = rawStage;
    if (opts.useHeatWeights) {
        const std::string heatStage = outputGlb + ".tmpl_heat.glb";
        BoneHeatOptions hopts;
        hopts.mirrorX = true;
        computeBoneHeatWeightsGLB(curStage, heatStage, hopts);
        fs::remove(curStage);
        curStage = heatStage;
    }
    if (!constraints.empty()) {
        RigConstraintsOptions copts;
        copts.constraints = constraints;
        copts.bakeToKeys = true;
        applyRigConstraintsGLB(curStage, outputGlb, copts);
        fs::remove(curStage);
    } else {
        forge::renameReplacing(curStage, outputGlb);
    }

    const J stretchAudit = measureRigStretchAuditGLB(outputGlb);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses restP = loadReviewPoses(outputGlb, 0, {0.0});
        if (!restP.positions.empty()) {
            ReviewScene sc = restP.scene;
            sc.positions = restP.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 32.0; pic.pitchDeg = 12.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / ("rig-template-" + arch + "-rest.png")).string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
        const ReviewPoses walkP = loadReviewPoses(outputGlb, 0, {0.30});
        if (!walkP.positions.empty()) {
            ReviewScene sc = walkP.scene;
            sc.positions = walkP.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 32.0; pic.pitchDeg = 12.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / ("rig-template-" + arch + "-walk.png")).string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
            pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / ("rig-template-" + arch + "-walk-clay.png")).string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    const size_t unW = stretchAudit.value("unweighted_vertices", size_t(0));
    const bool pass = unW == 0 && stretchAudit.value("edge_stretch_99th", 99.0) < 3.5;

    return {
        {"schema", "forge.rig-template/1"},
        {"ok", pass},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"template", arch},
        {"joint_count", nj},
        {"unweighted_vertices", unW},
        {"max_weight_sum_error", stretchAudit.value("max_weight_sum_error", 0.0)},
        {"guide_fit_error_mm", round3(guideFitErrMm)},
        {"symmetry_error_mm", round3(symErrMm)},
        {"has_jaw", hasJaw},
        {"has_twist_bones", hasTwist},
        {"has_oblique_thumb", hasObliqueThumb},
        {"finger_joints", totalFingerJointsAdded},
        {"detected_digits_per_hand", detectedDigitsPerHand},
        {"tail_joints", totalTailJointsAdded},
        {"semantic_segmentation", hasSemanticSeg ? semRes.summary : J::object()},
        {"rigid_attachments", rigidAttachReport},
        {"hanging_cloth_layers", hangingClothReport},
        {"constraints_added", constraints.size()},
        {"clips_generated", arch == "human" ? 3 : 2},
        {"edge_stretch_99th", stretchAudit.value("edge_stretch_99th", 1.0)},
        {"stretch_99th", stretchAudit.value("edge_stretch_99th", 1.0)},
        {"trial_motions_pass", pass},
        {"hint", "Expanded modular metarig template with helper twist bones, constraints, bone-heat weights, and procedural trial clips."},
        {"next_actions", J::array({"corrective-shapes", "stand-in", "character-package"})},
    };
}

// ============================================================================
// Card 6: Armature / Skeleton Edits (`editSkeletonGLB`)
// ============================================================================
nlohmann::json editSkeletonGLB(const std::string& inputGlb,
                               const std::string& outputGlb,
                               const SkeletonEditOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty()) {
        throw std::invalid_argument("skeleton: GLB has no glTF skin");
    }

    J& skin = js["skins"][0];
    size_t nj = skin["joints"].size();
    const size_t jointsBefore = nj;
    std::vector<size_t> jointNode(nj);
    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < nj; ++j) {
        jointNode[j] = skin["joints"][j].get<size_t>();
        nodeToJoint[jointNode[j]] = j;
    }

    const auto worldMats = ed.worldMatrices();
    std::vector<Vec3> worldPos(nj);
    std::vector<Quat> worldRot(nj, qIdent());
    std::vector<int> parent(nj, -1);
    std::vector<std::string> names(nj);

    for (size_t j = 0; j < nj; ++j) {
        const size_t ni = jointNode[j];
        names[j] = js["nodes"][ni].value("name", "joint_" + std::to_string(j));
        const auto& m = worldMats[ni];
        worldPos[j] = {m[12], m[13], m[14]};
        // Extract rotation from upper-left 3x3 of `m`
        const float mf[16] = {
            float(m[0]), float(m[1]), float(m[2]), float(m[3]),
            float(m[4]), float(m[5]), float(m[6]), float(m[7]),
            float(m[8]), float(m[9]), float(m[10]), float(m[11]),
            float(m[12]), float(m[13]), float(m[14]), float(m[15]),
        };
        const auto rq = rotationFromRigMatrix(mf);
        worldRot[j] = qNorm({rq[0], rq[1], rq[2], rq[3]});
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!nodeToJoint.count(ni) || !js["nodes"][ni].contains("children")) continue;
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci)) parent[nodeToJoint[ci]] = int(nodeToJoint[ni]);
        }
    }

    if (opts.op == "rename_sides") {
        for (size_t j = 0; j < nj; ++j) {
            if (names[j].rfind("Left", 0) == 0 || names[j].rfind("Right", 0) == 0) continue;
            if (std::fabs(worldPos[j].x) > 0.03) {
                names[j] = (worldPos[j].x > 0.0 ? "Left_" : "Right_") + names[j];
                js["nodes"][jointNode[j]]["name"] = names[j];
            }
        }
    } else if (opts.op == "symmetrize") {
        // Mirror `Left*` (+X) rest positions, rotations & hierarchy onto `Right*` (-X) joints,
        // creating any missing `Right*` counterparts (just like `armature.symmetrize`)!
        const size_t origCount = nj;
        for (size_t j = 0; j < origCount; ++j) {
            if (names[j].rfind("Left", 0) != 0) continue;
            const std::string rName = "Right" + names[j].substr(4);
            int foundK = -1;
            for (size_t k = 0; k < nj; ++k) {
                if (names[k] == rName) { foundK = int(k); break; }
            }
            const Vec3 mirP{-worldPos[j].x, worldPos[j].y, worldPos[j].z};
            const Quat mirQ = qNorm({worldRot[j][0], -worldRot[j][1], -worldRot[j][2], worldRot[j][3]});
            if (foundK >= 0) {
                worldPos[size_t(foundK)] = mirP;
                worldRot[size_t(foundK)] = mirQ;
            } else {
                const size_t newNodeIdx = js["nodes"].size();
                js["nodes"].push_back(J::object({{"name", rName}}));
                jointNode.push_back(newNodeIdx);
                names.push_back(rName);
                worldPos.push_back(mirP);
                worldRot.push_back(mirQ);
                parent.push_back(parent[j]);
                skin["joints"].push_back(newNodeIdx);
                ++nj;
            }
        }
        // Synchronize `Right*` parent links with mirrored `Left*` parent links
        for (size_t j = 0; j < nj; ++j) {
            if (names[j].rfind("Left", 0) != 0 || parent[j] < 0) continue;
            const std::string rName = "Right" + names[j].substr(4);
            std::string rParName = names[size_t(parent[j])];
            if (rParName.rfind("Left", 0) == 0) rParName = "Right" + rParName.substr(4);
            int rk = -1, rp = -1;
            for (size_t k = 0; k < nj; ++k) {
                if (names[k] == rName) rk = int(k);
                if (names[k] == rParName) rp = int(k);
            }
            if (rk >= 0 && rp >= 0 && rk != rp) parent[size_t(rk)] = rp;
        }
    } else if (opts.op == "roll" || opts.op == "align") {
        // Recompute orthonormal bone orientation: `+Y` along bone -> primary child, `+X` consistent lateral hinge axis!
        for (size_t j = 0; j < nj; ++j) {
            if (!opts.boneName.empty() && names[j] != opts.boneName) continue;
            int childIdx = -1;
            for (size_t c = 0; c < nj; ++c) if (parent[c] == int(j)) { childIdx = int(c); break; }
            if (childIdx < 0) {
                if (parent[j] >= 0) worldRot[j] = worldRot[size_t(parent[j])];
                continue;
            }
            const Vec3 yAxis = vNorm(vSub(worldPos[size_t(childIdx)], worldPos[j]), {0, 1, 0});
            Vec3 refForward = std::fabs(yAxis.z) < 0.92 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
            const Vec3 xAxis = vNorm(vCross(yAxis, refForward), {1, 0, 0});
            const Vec3 zAxis = vCross(xAxis, yAxis);
            const float m[16] = {
                float(xAxis.x), float(xAxis.y), float(xAxis.z), 0.f,
                float(yAxis.x), float(yAxis.y), float(yAxis.z), 0.f,
                float(zAxis.x), float(zAxis.y), float(zAxis.z), 0.f,
                0.f, 0.f, 0.f, 1.f,
            };
            const auto rq = rotationFromRigMatrix(m);
            worldRot[j] = qNorm({rq[0], rq[1], rq[2], rq[3]});
        }
    } else if (opts.op == "subdivide") {
        // Subdivide `opts.boneName` into `cuts + 1` chained segments and smoothly split its vertex weights!
        int targetJ = -1;
        for (size_t j = 0; j < nj; ++j) if (names[j] == opts.boneName) { targetJ = int(j); break; }
        if (targetJ < 0) throw std::invalid_argument("skeleton subdivide: unknown bone '" + opts.boneName + "'");
        int childJ = -1;
        for (size_t c = 0; c < nj; ++c) if (parent[c] == targetJ) { childJ = int(c); break; }
        const Vec3 headP = worldPos[size_t(targetJ)];
        const Vec3 tailP = childJ >= 0 ? worldPos[size_t(childJ)] : vAdd(headP, {0, 0.15, 0});
        const int cuts = std::clamp(opts.cuts, 1, 8);

        // Pre-read all primitive POSITION / JOINTS_0 / WEIGHTS_0 before calling `ed.add(...)`!
        struct PrimW {
            size_t m{}, p{};
            std::vector<Vec3> pos;
            glbedit::Stream jS, wS;
        };
        std::vector<PrimW> pws;
        for (size_t m = 0; m < js["meshes"].size(); ++m) {
            for (size_t p = 0; p < js["meshes"][m]["primitives"].size(); ++p) {
                const J& pr = js["meshes"][m]["primitives"][p];
                if (!pr["attributes"].contains("JOINTS_0") || !pr["attributes"].contains("WEIGHTS_0")) continue;
                PrimW pw;
                pw.m = m; pw.p = p;
                const auto ps = ed.read(pr["attributes"]["POSITION"].get<size_t>());
                pw.pos.resize(ps.count);
                for (size_t v = 0; v < ps.count; ++v) pw.pos[v] = {ps.at(v, 0), ps.at(v, 1), ps.at(v, 2)};
                pw.jS = ed.read(pr["attributes"]["JOINTS_0"].get<size_t>());
                pw.wS = ed.read(pr["attributes"]["WEIGHTS_0"].get<size_t>());
                pws.push_back(std::move(pw));
            }
        }

        // Insert `cuts` intermediate joints between `targetJ` and all direct children of `targetJ`
        int prevJ = targetJ;
        std::vector<size_t> chainJoints = {size_t(targetJ)};
        for (int k = 1; k <= cuts; ++k) {
            const double frac = double(k) / double(cuts + 1);
            const Vec3 ip = vAdd(headP, vScale(vSub(tailP, headP), frac));
            const size_t newNodeIdx = js["nodes"].size();
            const size_t newJIdx = nj++;
            const std::string subName = opts.boneName + "_Sub" + std::to_string(k);
            js["nodes"].push_back(J::object({{"name", subName}}));
            jointNode.push_back(newNodeIdx);
            names.push_back(subName);
            worldPos.push_back(ip);
            worldRot.push_back(worldRot[size_t(targetJ)]);
            parent.push_back(prevJ);
            skin["joints"].push_back(newNodeIdx);
            chainJoints.push_back(newJIdx);
            prevJ = int(newJIdx);
        }
        // Re-parent former children of `targetJ` onto the last subdivided link `prevJ`
        for (size_t c = 0; c < chainJoints[1]; ++c) {
            if (parent[c] == targetJ) parent[c] = prevJ;
        }

        // Partition vertex weight originally owned by `targetJ` smoothly along `chainJoints`!
        const Vec3 segVec = vSub(tailP, headP);
        const double segL2 = std::max(1e-10, vLen2(segVec));
        for (PrimW& pw : pws) {
            const size_t nv = pw.pos.size();
            std::vector<float> wsOut(nv * 4, 0.f);
            glbedit::Stream jsOut = pw.jS;
            jsOut.values.assign(nv * 4, 0.0);
            for (size_t v = 0; v < nv; ++v) {
                std::map<uint16_t, double> acc;
                const double tAlong = std::clamp(vDot(vSub(pw.pos[v], headP), segVec) / segL2, 0.0, 1.0) * double(cuts);
                const size_t segA = std::min(size_t(cuts), size_t(std::floor(tAlong)));
                const size_t segB = std::min(size_t(cuts), segA + 1);
                const double fracB = tAlong - double(segA);
                for (int c = 0; c < 4; ++c) {
                    const uint16_t jid = uint16_t(std::llround(pw.jS.at(v, c)));
                    const double wt = pw.wS.at(v, c);
                    if (wt <= 1e-6) continue;
                    if (int(jid) == targetJ) {
                        acc[uint16_t(chainJoints[segA])] += wt * (1.0 - fracB);
                        acc[uint16_t(chainJoints[segB])] += wt * fracB;
                    } else {
                        acc[jid] += wt;
                    }
                }
                std::vector<std::pair<double, uint16_t>> top;
                for (const auto& [j, val] : acc) top.push_back({val, j});
                std::sort(top.rbegin(), top.rend());
                double sum = 0.0;
                const size_t kLim = std::min<size_t>(4, top.size());
                for (size_t k = 0; k < kLim; ++k) sum += top[k].first;
                for (size_t k = 0; k < kLim; ++k) {
                    jsOut.values[v * 4 + k] = double(top[k].second);
                    wsOut[v * 4 + k] = float(top[k].first / std::max(1e-12, sum));
                }
            }
            J& pr = js["meshes"][pw.m]["primitives"][pw.p];
            pr["attributes"]["JOINTS_0"] = ed.add(jsOut, 34962);
            pr["attributes"]["WEIGHTS_0"] = ed.addFloats(wsOut, "VEC4", 34962);
        }
    } else {
        throw std::invalid_argument("skeleton: unknown --op '" + opts.op + "'");
    }

    // Write updated node hierarchies, local transforms, and recomputed `inverseBindMatrices`!
    std::vector<float> ibmAll(nj * 16);
    for (size_t j = 0; j < nj; ++j) {
        const int p = parent[j];
        Vec3 locT = worldPos[j];
        Quat locR = worldRot[j];
        if (p >= 0) {
            locT = qRot(qConj(worldRot[size_t(p)]), vSub(worldPos[j], worldPos[size_t(p)]));
            locR = qMul(qConj(worldRot[size_t(p)]), worldRot[j]);
        }
        J& nd = js["nodes"][jointNode[j]];
        nd["name"] = names[j];
        nd["translation"] = {locT.x, locT.y, locT.z};
        nd["rotation"] = {locR[0], locR[1], locR[2], locR[3]};
        nd["scale"] = {1.0, 1.0, 1.0};
        nd.erase("matrix");
        J ch = J::array();
        for (size_t c = 0; c < nj; ++c) if (parent[c] == int(j)) ch.push_back(jointNode[c]);
        if (!ch.empty()) nd["children"] = ch;
        else nd.erase("children");

        const auto ibm = invertAffineRigidOrUniform(worldPos[j], worldRot[j]);
        std::copy(ibm.begin(), ibm.end(), ibmAll.begin() + std::ptrdiff_t(j * 16));
    }
    skin["inverseBindMatrices"] = ed.addFloats(ibmAll, "MAT4", 0, false);

    // Measure L/R mismatch & roll consistency
    double lrPosMm = 0.0, lrRollDeg = 0.0;
    size_t rollAligned = 0, rollChecked = 0;
    for (size_t j = 0; j < nj; ++j) {
        int ch = -1;
        for (size_t c = 0; c < nj; ++c) if (parent[c] == int(j)) { ch = int(c); break; }
        if (ch >= 0) {
            const Vec3 boneDir = vNorm(vSub(worldPos[size_t(ch)], worldPos[j]));
            const Vec3 localY = qRot(worldRot[j], {0, 1, 0});
            ++rollChecked;
            if (vDot(boneDir, localY) > 0.92) ++rollAligned;
        }
        if (names[j].rfind("Left", 0) == 0) {
            const std::string rName = "Right" + names[j].substr(4);
            for (size_t k = 0; k < nj; ++k) {
                if (names[k] == rName) {
                    const Vec3 mir{-worldPos[k].x, worldPos[k].y, worldPos[k].z};
                    lrPosMm = std::max(lrPosMm, vLen(vSub(worldPos[j], mir)) * 1000.0);
                    const Quat mirQ = qNorm({worldRot[k][0], -worldRot[k][1], -worldRot[k][2], worldRot[k][3]});
                    const double d = std::clamp(std::fabs(worldRot[j][0] * mirQ[0] + worldRot[j][1] * mirQ[1] +
                                                          worldRot[j][2] * mirQ[2] + worldRot[j][3] * mirQ[3]), 0.0, 1.0);
                    lrRollDeg = std::max(lrRollDeg, 2.0 * std::acos(d) * 180.0 / kPi);
                }
            }
        }
    }

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewScene sc0 = loadReviewScene(inputGlb);
        ReviewPictureOptions pic;
        pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = true;
        writeReviewPNG((fs::path(opts.pictureDir) / ("skeleton-" + opts.op + "-before.png")).string(),
                       pic.width, pic.height, 3, renderReviewPicture(sc0, pic));
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".skel.tmp.glb") : outputGlb;
    if (const auto parentDir = fs::path(staged).parent_path(); !parentDir.empty()) fs::create_directories(parentDir);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    if (!opts.pictureDir.empty()) {
        const ReviewScene sc1 = loadReviewScene(outputGlb);
        ReviewPictureOptions pic;
        pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = true;
        writeReviewPNG((fs::path(opts.pictureDir) / ("skeleton-" + opts.op + "-after.png")).string(),
                       pic.width, pic.height, 3, renderReviewPicture(sc1, pic));
    }

    const J auditAfter = measureRigStretchAuditGLB(outputGlb);
    const size_t unw = auditAfter.value("unweighted_vertices", size_t(0));
    const double rollPct = rollChecked > 0 ? (double(rollAligned) / double(rollChecked)) * 100.0 : 100.0;
    return {
        {"schema", "forge.skeleton/1"},
        {"ok", unw == 0},
        {"visual_approval", false},
        {"op", opts.op},
        {"source", inputGlb},
        {"output", outputGlb},
        {"joint_count", nj},
        {"joints_before", jointsBefore},
        {"joints_after", nj},
        {"unweighted_vertices", unw},
        {"left_right_pos_mismatch_mm", round3(lrPosMm)},
        {"left_right_roll_mismatch_deg", round3(lrRollDeg)},
        {"roll_consistency_pct", round3(rollPct)},
        {"hint", "Updated skeleton hierarchy, bone roll frames, and inverse bind matrices cleanly."},
        {"next_actions", J::array({"weights --heat", "constraints", "stand-in"})},
    };
}

} // namespace forge::blender
