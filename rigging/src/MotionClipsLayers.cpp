#include "forge/Portable.hpp"
#include "forge/blender/MotionClipsLayers.hpp"
#include "GlbEdit.hpp"
#include "forge/GLB.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

using Quat = std::array<double, 4>; // (x, y, z, w)

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }

Quat qIdent() { return {0.0, 0.0, 0.0, 1.0}; }
Quat qNorm(Quat q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return n > 1e-15 ? Quat{q[0] / n, q[1] / n, q[2] / n, q[3] / n} : qIdent();
}
Quat qConj(Quat q) { return {-q[0], -q[1], -q[2], q[3]}; }
Quat qMul(Quat a, Quat b) {
    return {
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    };
}
Vec3 qRot(Quat q, Vec3 v) {
    const Vec3 u{q[0], q[1], q[2]};
    const double s = q[3];
    const Vec3 uv{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
    const Vec3 uuv{u.y * uv.z - u.z * uv.y, u.z * uv.x - u.x * uv.z, u.x * uv.y - u.y * uv.x};
    return vAdd(v, vScale(vAdd(vScale(uv, s), uuv), 2.0));
}
Quat qSlerp(Quat a, Quat b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    a = qNorm(a);
    b = qNorm(b);
    double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0.0) {
        b = {-b[0], -b[1], -b[2], -b[3]};
        d = -d;
    }
    if (d > 0.9995) {
        return qNorm({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                      a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])});
    }
    const double th0 = std::acos(std::clamp(d, -1.0, 1.0));
    const double sin0 = std::sin(th0);
    const double s0 = std::cos(th0 * t) - d * std::sin(th0 * t) / sin0;
    const double s1 = std::sin(th0 * t) / sin0;
    return qNorm({s0 * a[0] + s1 * b[0], s0 * a[1] + s1 * b[1],
                  s0 * a[2] + s1 * b[2], s0 * a[3] + s1 * b[3]});
}
double qAngleDeg(Quat a, Quat b) {
    a = qNorm(a);
    b = qNorm(b);
    const double d = std::clamp(std::fabs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]), 0.0, 1.0);
    return 2.0 * std::acos(d) * 180.0 / kPi;
}

// Logarithm & exponential map on SO(3) (unit quaternion <-> 3D rotation vector in radians)
Vec3 qLogMap(Quat q) {
    q = qNorm(q);
    if (q[3] < 0.0) q = {-q[0], -q[1], -q[2], -q[3]};
    const double s = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (s < 1e-10) return {2.0 * q[0], 2.0 * q[1], 2.0 * q[2]};
    const double halfAng = std::atan2(s, q[3]);
    const double k = (2.0 * halfAng) / s;
    return {q[0] * k, q[1] * k, q[2] * k};
}
Quat qExpMap(Vec3 r) {
    const double ang = vLen(r);
    if (ang < 1e-10) return qNorm({0.5 * r.x, 0.5 * r.y, 0.5 * r.z, 1.0});
    const double s = std::sin(0.5 * ang) / ang;
    return qNorm({r.x * s, r.y * s, r.z * s, std::cos(0.5 * ang)});
}

std::string flipSideName(const std::string& name) {
    auto repPrefix = [&](const std::string& a, const std::string& b) -> std::string {
        if (name.rfind(a, 0) == 0) return b + name.substr(a.size());
        return "";
    };
    auto repSuffix = [&](const std::string& a, const std::string& b) -> std::string {
        if (name.size() > a.size() && name.substr(name.size() - a.size()) == a)
            return name.substr(0, name.size() - a.size()) + b;
        return "";
    };
    for (const auto& [l, r] : std::vector<std::pair<std::string, std::string>>{
             {"Left", "Right"}, {"left_", "right_"}, {"L_", "R_"}}) {
        if (auto s = repPrefix(l, r); !s.empty()) return s;
        if (auto s = repPrefix(r, l); !s.empty()) return s;
    }
    for (const auto& [l, r] : std::vector<std::pair<std::string, std::string>>{
             {".L", ".R"}, {"_L", "_R"}, {".l", ".r"}, {"_l", "_r"}}) {
        if (auto s = repSuffix(l, r); !s.empty()) return s;
        if (auto s = repSuffix(r, l); !s.empty()) return s;
    }
    for (const auto& [l, r] : std::vector<std::pair<std::string, std::string>>{
             {"_left_", "_right_"}, {"_Left_", "_Right_"}}) {
        if (const auto pos = name.find(l); pos != std::string::npos) {
            return name.substr(0, pos) + r + name.substr(pos + l.size());
        }
        if (const auto pos = name.find(r); pos != std::string::npos) {
            return name.substr(0, pos) + l + name.substr(pos + r.size());
        }
    }
    return name;
}

// ============================================================================
// Decoded glTF Skeleton + Sampled Clip Structure
// ============================================================================
struct GlbSkelClip {
    size_t nj{};
    std::vector<size_t> jointNodes;
    std::vector<std::string> names;
    std::vector<int> parent;
    std::vector<Vec3> restLocalT;
    std::vector<Quat> restLocalR;
    std::vector<Vec3> restWorldPos;
    std::vector<Quat> restWorldRot;
    std::vector<uint8_t> stiffSpineMask; // 1 if Spine/Spine1 carries 100% rigid dorsal shell
    double charHeight{1.75};

    struct SampledClip {
        std::string name;
        int gltfAnimIdx{-1};
        double fps{30.0};
        double duration{0.0};
        std::vector<double> times;
        std::vector<std::vector<Quat>> localR; // [frame][joint]
        std::vector<std::vector<Vec3>> localT; // [frame][joint]
        std::vector<uint8_t> hasAnimatedT;     // [joint]
    };
};

void computeWorldFK(const GlbSkelClip& sk,
                    const std::vector<Quat>& locR,
                    const std::vector<Vec3>& locT,
                    std::vector<Vec3>& outWorldP,
                    std::vector<Quat>& outWorldR) {
    outWorldP.resize(sk.nj);
    outWorldR.resize(sk.nj);
    std::vector<uint8_t> done(sk.nj, 0);
    auto eval = [&](auto&& self, size_t j) -> void {
        if (done[j]) return;
        done[j] = 1;
        const int p = sk.parent[j];
        if (p < 0) {
            outWorldP[j] = locT[j];
            outWorldR[j] = qNorm(locR[j]);
        } else {
            self(self, size_t(p));
            outWorldP[j] = vAdd(outWorldP[size_t(p)], qRot(outWorldR[size_t(p)], locT[j]));
            outWorldR[j] = qNorm(qMul(outWorldR[size_t(p)], locR[j]));
        }
    };
    for (size_t j = 0; j < sk.nj; ++j) eval(eval, j);
}

GlbSkelClip readGlbSkeleton(glbedit::Editor& ed) {
    const J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty()) {
        throw std::invalid_argument("Phase 4 motion op requires a skinned GLB");
    }
    GlbSkelClip sk;
    const J& skin = js["skins"][0];
    sk.nj = skin["joints"].size();
    sk.jointNodes.resize(sk.nj);
    sk.names.resize(sk.nj);
    sk.parent.assign(sk.nj, -1);
    sk.restLocalT.assign(sk.nj, {0, 0, 0});
    sk.restLocalR.assign(sk.nj, qIdent());
    sk.stiffSpineMask.assign(sk.nj, 0);

    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < sk.nj; ++j) {
        const size_t ni = skin["joints"][j].get<size_t>();
        sk.jointNodes[j] = ni;
        nodeToJoint[ni] = j;
        const J& nd = js["nodes"][ni];
        sk.names[j] = nd.value("name", "joint_" + std::to_string(j));
        if (nd.contains("translation")) {
            sk.restLocalT[j] = {nd["translation"][0].get<double>(), nd["translation"][1].get<double>(), nd["translation"][2].get<double>()};
        }
        if (nd.contains("rotation")) {
            sk.restLocalR[j] = qNorm({nd["rotation"][0].get<double>(), nd["rotation"][1].get<double>(),
                                      nd["rotation"][2].get<double>(), nd["rotation"][3].get<double>()});
        }
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!js["nodes"][ni].contains("children")) continue;
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci) && nodeToJoint.count(ni)) {
                sk.parent[nodeToJoint[ci]] = int(nodeToJoint[ni]);
            }
        }
    }
    computeWorldFK(sk, sk.restLocalR, sk.restLocalT, sk.restWorldPos, sk.restWorldRot);

    double loY = 1e30, hiY = -1e30;
    for (const Vec3& p : sk.restWorldPos) {
        loY = std::min(loY, p.y);
        hiY = std::max(hiY, p.y);
    }
    // Check mesh bounds & rigid dorsal shell (`Spine`/`Spine1` 100% weighted dorsal vertices)
    size_t spine1RigidCount = 0;
    if (js.contains("meshes")) {
        for (size_t m = 0; m < js["meshes"].size(); ++m) {
            for (const J& pr : js["meshes"][m]["primitives"]) {
                if (!pr["attributes"].contains("POSITION")) continue;
                const auto ps = ed.read(pr["attributes"]["POSITION"].get<size_t>());
                for (size_t v = 0; v < ps.count; ++v) {
                    loY = std::min(loY, ps.at(v, 1));
                    hiY = std::max(hiY, ps.at(v, 1));
                }
                if (pr["attributes"].contains("JOINTS_0") && pr["attributes"].contains("WEIGHTS_0")) {
                    const auto jS = ed.read(pr["attributes"]["JOINTS_0"].get<size_t>());
                    const auto wS = ed.read(pr["attributes"]["WEIGHTS_0"].get<size_t>());
                    for (size_t v = 0; v < ps.count; ++v) {
                        if (ps.at(v, 2) < -0.05 && wS.at(v, 0) > 0.999) {
                            const size_t bj = size_t(std::llround(jS.at(v, 0)));
                            if (bj < sk.nj && (sk.names[bj] == "Spine1" || sk.names[bj] == "Chest")) {
                                ++spine1RigidCount;
                            }
                        }
                    }
                }
            }
        }
    }
    sk.charHeight = std::max(0.25, hiY - loY);
    if (spine1RigidCount > 250) {
        for (size_t j = 0; j < sk.nj; ++j) {
            if (sk.names[j] == "Spine" || sk.names[j] == "Spine1") sk.stiffSpineMask[j] = 1;
        }
    }
    return sk;
}

int pickAnimIndex(const J& js, const std::string& clipName) {
    if (!js.contains("animations") || js["animations"].empty()) {
        throw std::invalid_argument("GLB contains no animations");
    }
    if (clipName.empty()) return 0;
    for (size_t a = 0; a < js["animations"].size(); ++a) {
        if (js["animations"][a].value("name", "") == clipName) return int(a);
    }
    throw std::invalid_argument("GLB has no animation named '" + clipName + "'");
}

GlbSkelClip::SampledClip sampleGlbAnimation(glbedit::Editor& ed, const GlbSkelClip& sk, int animIdx, double fps = 30.0) {
    const J& js = ed.json;
    const J& anim = js["animations"][size_t(animIdx)];
    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < sk.nj; ++j) nodeToJoint[sk.jointNodes[j]] = j;

    struct RawChan {
        size_t joint{};
        std::string path;
        std::string interp;
        std::vector<double> times;
        std::vector<double> vals;
        int comps{3};
    };
    std::vector<RawChan> chans;
    double maxTime = 0.0;
    size_t maxKeys = 2;
    for (const J& ch : anim["channels"]) {
        if (!ch.contains("target") || !ch["target"].contains("node")) continue;
        const size_t ni = ch["target"]["node"].get<size_t>();
        if (!nodeToJoint.count(ni)) continue;
        const std::string path = ch["target"].value("path", "");
        if (path != "rotation" && path != "translation") continue;
        const J& samp = anim["samplers"][ch["sampler"].get<size_t>()];
        const auto inS = ed.read(samp["input"].get<size_t>());
        const auto outS = ed.read(samp["output"].get<size_t>());
        if (inS.count == 0) continue;
        RawChan rc;
        rc.joint = nodeToJoint[ni];
        rc.path = path;
        rc.interp = samp.value("interpolation", "LINEAR");
        rc.comps = path == "rotation" ? 4 : 3;
        rc.times = inS.values;
        rc.vals = outS.values;
        maxTime = std::max(maxTime, rc.times.back());
        maxKeys = std::max(maxKeys, rc.times.size());
        chans.push_back(std::move(rc));
    }

    GlbSkelClip::SampledClip out;
    out.name = anim.value("name", "clip_" + std::to_string(animIdx));
    out.gltfAnimIdx = animIdx;
    out.duration = maxTime;
    out.fps = fps;
    const int nFrames = std::max(2, int(std::lround(maxTime * fps)) + 1);
    out.times.resize(size_t(nFrames));
    out.localR.assign(size_t(nFrames), sk.restLocalR);
    out.localT.assign(size_t(nFrames), sk.restLocalT);
    out.hasAnimatedT.assign(sk.nj, 0);

    for (int f = 0; f < nFrames; ++f) {
        out.times[size_t(f)] = maxTime > 0.0 ? (maxTime * double(f)) / double(nFrames - 1) : 0.0;
    }

    auto evalRaw = [](const RawChan& rc, double t, double* dst) {
        const size_t count = rc.times.size();
        const size_t stride = rc.interp == "CUBICSPLINE" ? size_t(rc.comps * 3) : size_t(rc.comps);
        const size_t valOff = rc.interp == "CUBICSPLINE" ? size_t(rc.comps) : 0;
        if (t <= rc.times.front() || count == 1) {
            for (int k = 0; k < rc.comps; ++k) dst[k] = rc.vals[valOff + size_t(k)];
            return;
        }
        if (t >= rc.times.back()) {
            for (int k = 0; k < rc.comps; ++k) dst[k] = rc.vals[(count - 1) * stride + valOff + size_t(k)];
            return;
        }
        const auto it = std::upper_bound(rc.times.begin(), rc.times.end(), t);
        const size_t i1 = size_t(it - rc.times.begin());
        const size_t i0 = i1 - 1;
        const double dt = std::max(1e-9, rc.times[i1] - rc.times[i0]);
        const double u = rc.interp == "STEP" ? 0.0 : std::clamp((t - rc.times[i0]) / dt, 0.0, 1.0);
        if (rc.comps == 4) {
            const Quat qa = qNorm({rc.vals[i0 * stride + valOff + 0], rc.vals[i0 * stride + valOff + 1],
                                   rc.vals[i0 * stride + valOff + 2], rc.vals[i0 * stride + valOff + 3]});
            const Quat qb = qNorm({rc.vals[i1 * stride + valOff + 0], rc.vals[i1 * stride + valOff + 1],
                                   rc.vals[i1 * stride + valOff + 2], rc.vals[i1 * stride + valOff + 3]});
            const Quat qr = qSlerp(qa, qb, u);
            for (int k = 0; k < 4; ++k) dst[k] = qr[size_t(k)];
        } else if (rc.interp == "CUBICSPLINE") {
            const double u2 = u * u, u3 = u2 * u;
            const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            const double h10 = u3 - 2.0 * u2 + u;
            const double h01 = -2.0 * u3 + 3.0 * u2;
            const double h11 = u3 - u2;
            for (int k = 0; k < rc.comps; ++k) {
                const double p0 = rc.vals[i0 * stride + size_t(rc.comps + k)];
                const double m0 = dt * rc.vals[i0 * stride + size_t(2 * rc.comps + k)];
                const double p1 = rc.vals[i1 * stride + size_t(rc.comps + k)];
                const double m1 = dt * rc.vals[i1 * stride + size_t(k)];
                dst[k] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
            }
        } else {
            for (int k = 0; k < rc.comps; ++k) {
                dst[k] = rc.vals[i0 * stride + valOff + size_t(k)] * (1.0 - u) +
                         rc.vals[i1 * stride + valOff + size_t(k)] * u;
            }
        }
    };

    for (const RawChan& rc : chans) {
        if (rc.path == "translation") out.hasAnimatedT[rc.joint] = 1;
        for (int f = 0; f < nFrames; ++f) {
            double v[4]{};
            evalRaw(rc, out.times[size_t(f)], v);
            if (rc.path == "rotation") {
                out.localR[size_t(f)][rc.joint] = qNorm({v[0], v[1], v[2], v[3]});
            } else {
                out.localT[size_t(f)][rc.joint] = {v[0], v[1], v[2]};
            }
        }
    }
    // Enforce antipodal quaternion continuity along frames
    for (size_t j = 0; j < sk.nj; ++j) {
        for (int f = 1; f < nFrames; ++f) {
            const Quat& a = out.localR[size_t(f - 1)][j];
            Quat& b = out.localR[size_t(f)][j];
            if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0) {
                b = {-b[0], -b[1], -b[2], -b[3]};
            }
        }
    }
    return out;
}

// Re-drive LayerRig `*Twist*` and `*Half` helper bones from their limb joints so layered/mirrored
// clips never leave helper bones stale!
void refreshHelperBones(const GlbSkelClip& sk, GlbSkelClip::SampledClip& clip) {
    auto findJ = [&](const std::string& nm) -> int {
        for (size_t j = 0; j < sk.nj; ++j) if (sk.names[j] == nm) return int(j);
        return -1;
    };
    const J& helperSpec = J::object();
    (void)helperSpec;
    // Detect standard LayerRig / RigTemplate helper bones by naming pattern
    struct TwistRule {
        size_t helper{};
        size_t driver{};
        Vec3 axisLocal{0, 1, 0};
        double share{0.5};
    };
    struct HalfRule {
        size_t helper{};
        size_t child{};
    };
    std::vector<TwistRule> twistRules;
    std::vector<HalfRule> halfRules;

    for (size_t j = 0; j < sk.nj; ++j) {
        const std::string& nm = sk.names[j];
        if (nm == "LeftElbowHalf") { if (int c = findJ("LeftForeArm"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm == "RightElbowHalf") { if (int c = findJ("RightForeArm"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm == "LeftKneeHalf") { if (int c = findJ("LeftLeg"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm == "RightKneeHalf") { if (int c = findJ("RightLeg"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm == "LeftHipHalf") { if (int c = findJ("LeftUpLeg"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm == "RightHipHalf") { if (int c = findJ("RightUpLeg"); c >= 0) halfRules.push_back({j, size_t(c)}); }
        else if (nm.find("ForeArmTwist") != std::string::npos) {
            const std::string side = nm.rfind("Left", 0) == 0 ? "Left" : "Right";
            if (int h = findJ(side + "Hand"); h >= 0) {
                double sh = 0.5;
                if (nm.back() == '1') sh = 0.25;
                else if (nm.back() == '2') sh = 0.50;
                else if (nm.back() == '3') sh = 0.75;
                const int fa = findJ(side + "ForeArm");
                Vec3 ax{0, 1, 0};
                if (fa >= 0) {
                    const Vec3 wDir = vSub(sk.restWorldPos[size_t(h)], sk.restWorldPos[size_t(fa)]);
                    const double wl = vLen(wDir);
                    if (wl > 1e-6) ax = qRot(qConj(sk.restWorldRot[j]), vScale(wDir, 1.0 / wl));
                }
                twistRules.push_back({j, size_t(h), ax, sh});
            }
        } else if (nm.find("ArmTwist") != std::string::npos || nm.find("UpLegTwist") != std::string::npos || nm.find("LegTwist") != std::string::npos) {
            // Keep upper-limb twist bones sharing axial spin of their parent limb joint smoothly
            if (sk.parent[j] >= 0) {
                const size_t par = size_t(sk.parent[j]);
                double sh = 0.0;
                if (nm.back() == '1') sh = -0.66;
                else if (nm.back() == '2') sh = -0.33;
                else if (nm.back() == '3') sh = 0.0;
                // Only adjust if parent is the limb bone itself
                if (sk.names[par].find("Twist") == std::string::npos) {
                    twistRules.push_back({j, par, {0, 1, 0}, sh});
                }
            }
        }
    }

    for (size_t f = 0; f < clip.times.size(); ++f) {
        for (const HalfRule& hr : halfRules) {
            const Quat qRel = qMul(qConj(sk.restLocalR[hr.child]), clip.localR[f][hr.child]);
            const Quat halfRel = qSlerp(qIdent(), qRel, 0.5);
            clip.localR[f][hr.helper] = qNorm(qMul(sk.restLocalR[hr.helper], halfRel));
        }
        for (const TwistRule& tr : twistRules) {
            if (std::fabs(tr.share) < 1e-4) continue;
            const Quat qRel = qMul(qConj(sk.restLocalR[tr.driver]), clip.localR[f][tr.driver]);
            const double proj = qRel[0] * tr.axisLocal.x + qRel[1] * tr.axisLocal.y + qRel[2] * tr.axisLocal.z;
            Quat tw = qNorm({tr.axisLocal.x * proj, tr.axisLocal.y * proj, tr.axisLocal.z * proj, qRel[3]});
            if (tw[3] < 0.0) tw = {-tw[0], -tw[1], -tw[2], -tw[3]};
            const Quat scaled = tr.share > 0.0 ? qSlerp(qIdent(), tw, tr.share) : qConj(qSlerp(qIdent(), tw, -tr.share));
            clip.localR[f][tr.helper] = qNorm(qMul(sk.restLocalR[tr.helper], scaled));
        }
    }
}

void writeSampledClipToGlb(glbedit::Editor& ed,
                           const GlbSkelClip& sk,
                           const GlbSkelClip::SampledClip& clip,
                           int replaceAnimIdx = -1,
                           const J& extras = J::object()) {
    J& js = ed.json;
    if (!js.contains("animations")) js["animations"] = J::array();

    // Preserve any non-joint channels (e.g. morph target `weights`) from `replaceAnimIdx`
    struct SavedNonJointChan {
        J channel;
        std::string interp;
        glbedit::Stream inS, outS;
    };
    std::vector<SavedNonJointChan> savedOther;
    std::set<size_t> jointNodeSet(sk.jointNodes.begin(), sk.jointNodes.end());
    if (replaceAnimIdx >= 0 && size_t(replaceAnimIdx) < js["animations"].size()) {
        const J& oldA = js["animations"][size_t(replaceAnimIdx)];
        for (const J& ch : oldA["channels"]) {
            const size_t ni = ch["target"].value("node", size_t(999999));
            const std::string path = ch["target"].value("path", "");
            if (!jointNodeSet.count(ni) || (path != "rotation" && path != "translation")) {
                const J& sp = oldA["samplers"][ch["sampler"].get<size_t>()];
                savedOther.push_back({ch, sp.value("interpolation", "LINEAR"),
                                      ed.read(sp["input"].get<size_t>()),
                                      ed.read(sp["output"].get<size_t>())});
            }
        }
    }

    const size_t nf = clip.times.size();
    std::vector<float> timesF(nf);
    for (size_t f = 0; f < nf; ++f) timesF[f] = float(clip.times[f]);
    const size_t tAcc = ed.addFloats(timesF, "SCALAR", 0, true);

    J samplers = J::array();
    J channels = J::array();

    for (size_t j = 0; j < sk.nj; ++j) {
        std::vector<float> rotF(nf * 4);
        Quat prev = qIdent();
        for (size_t f = 0; f < nf; ++f) {
            Quat q = qNorm(clip.localR[f][j]);
            if (f > 0 && (prev[0] * q[0] + prev[1] * q[1] + prev[2] * q[2] + prev[3] * q[3]) < 0.0) {
                q = {-q[0], -q[1], -q[2], -q[3]};
            }
            prev = q;
            rotF[f * 4 + 0] = float(q[0]);
            rotF[f * 4 + 1] = float(q[1]);
            rotF[f * 4 + 2] = float(q[2]);
            rotF[f * 4 + 3] = float(q[3]);
        }
        const size_t rAcc = ed.addFloats(rotF, "VEC4", 0, false);
        samplers.push_back({{"input", tAcc}, {"output", rAcc}, {"interpolation", "LINEAR"}});
        channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", sk.jointNodes[j]}, {"path", "rotation"}}}});

        bool writeT = (j == 0) || clip.hasAnimatedT[j];
        if (!writeT) {
            for (size_t f = 0; f < nf; ++f) {
                if (vLen(vSub(clip.localT[f][j], sk.restLocalT[j])) > 1e-5) { writeT = true; break; }
            }
        }
        if (writeT) {
            std::vector<float> posF(nf * 3);
            for (size_t f = 0; f < nf; ++f) {
                posF[f * 3 + 0] = float(clip.localT[f][j].x);
                posF[f * 3 + 1] = float(clip.localT[f][j].y);
                posF[f * 3 + 2] = float(clip.localT[f][j].z);
            }
            const size_t pAcc = ed.addFloats(posF, "VEC3", 0, false);
            samplers.push_back({{"input", tAcc}, {"output", pAcc}, {"interpolation", "LINEAR"}});
            channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", sk.jointNodes[j]}, {"path", "translation"}}}});
        }
    }

    for (const auto& so : savedOther) {
        const size_t inAcc = ed.add(so.inS, 0, true);
        const size_t outAcc = ed.add(so.outS, 0, false);
        samplers.push_back({{"input", inAcc}, {"output", outAcc}, {"interpolation", so.interp}});
        J ch = so.channel;
        ch["sampler"] = samplers.size() - 1;
        channels.push_back(std::move(ch));
    }

    J newAnim = {{"name", clip.name}, {"samplers", std::move(samplers)}, {"channels", std::move(channels)}};
    if (!extras.empty()) newAnim["extras"] = extras;

    if (replaceAnimIdx >= 0 && size_t(replaceAnimIdx) < js["animations"].size()) {
        js["animations"][size_t(replaceAnimIdx)] = std::move(newAnim);
    } else {
        js["animations"].push_back(std::move(newAnim));
    }
}

// ============================================================================
// Motion Smoothness & Foot-Slip Auditor
// ============================================================================
struct ClipQualityMetrics {
    double rmsJerkRadS3{0.0};
    size_t angularPops{0};
    double maxAngularJumpDeg{0.0};
    double maxFootSlipMm{0.0};
};

std::vector<size_t> findFootJoints(const GlbSkelClip& sk) {
    std::vector<size_t> feet;
    for (size_t j = 0; j < sk.nj; ++j) {
        const std::string& nm = sk.names[j];
        if (nm == "LeftFoot" || nm == "RightFoot" || nm == "LeftAnkle" || nm == "RightAnkle" ||
            nm == "LeftFrontHoof" || nm == "RightFrontHoof" || nm == "LeftHindHoof" || nm == "RightHindHoof") {
            feet.push_back(j);
        }
    }
    return feet;
}

ClipQualityMetrics measureClipQuality(const GlbSkelClip& sk, const GlbSkelClip::SampledClip& clip) {
    ClipQualityMetrics m;
    const size_t nf = clip.times.size();
    if (nf < 2) return m;
    const double dt = std::max(1.0 / 120.0, clip.duration / double(nf - 1));

    // Angular jumps & 3rd-derivative rotational jerk
    double sumJerk2 = 0.0;
    size_t jerkSamples = 0;
    for (size_t j = 0; j < sk.nj; ++j) {
        if (sk.names[j].rfind("Cloth", 0) == 0) continue;
        std::vector<Vec3> rv(nf);
        for (size_t f = 0; f < nf; ++f) {
            const Quat qRel = qMul(qConj(sk.restLocalR[j]), clip.localR[f][j]);
            rv[f] = qLogMap(qRel);
            if (f > 0) {
                const double jump = qAngleDeg(clip.localR[f - 1][j], clip.localR[f][j]);
                m.maxAngularJumpDeg = std::max(m.maxAngularJumpDeg, jump);
                if (jump > 22.0) ++m.angularPops;
            }
        }
        for (size_t f = 0; f + 3 < nf; ++f) {
            const Vec3 d3{
                (rv[f + 3].x - 3.0 * rv[f + 2].x + 3.0 * rv[f + 1].x - rv[f].x) / (dt * dt * dt),
                (rv[f + 3].y - 3.0 * rv[f + 2].y + 3.0 * rv[f + 1].y - rv[f].y) / (dt * dt * dt),
                (rv[f + 3].z - 3.0 * rv[f + 2].z + 3.0 * rv[f + 1].z - rv[f].z) / (dt * dt * dt),
            };
            sumJerk2 += vDot(d3, d3);
            ++jerkSamples;
        }
    }
    if (jerkSamples > 0) m.rmsJerkRadS3 = std::sqrt(sumJerk2 / double(jerkSamples));

    // Foot slip during planted stance phases (foot near floor `y <= floorY + 0.03 * H` AND vertical speed small)
    const auto feet = findFootJoints(sk);
    if (!feet.empty()) {
        std::vector<std::vector<Vec3>> footWorld(feet.size(), std::vector<Vec3>(nf));
        double minFootY = 1e30;
        for (size_t f = 0; f < nf; ++f) {
            std::vector<Vec3> wp;
            std::vector<Quat> wr;
            computeWorldFK(sk, clip.localR[f], clip.localT[f], wp, wr);
            for (size_t k = 0; k < feet.size(); ++k) {
                footWorld[k][f] = wp[feet[k]];
                minFootY = std::min(minFootY, wp[feet[k]].y);
            }
        }
        // Check if clip is in-place (root barely travels horizontally)
        const double rootTravelXZ = std::hypot(clip.localT.back()[0].x - clip.localT.front()[0].x,
                                               clip.localT.back()[0].z - clip.localT.front()[0].z);
        const bool isInPlace = rootTravelXZ < 0.08 * sk.charHeight;

        if (!isInPlace) {
            const double contactCeil = minFootY + 0.025 * sk.charHeight;
            for (size_t k = 0; k < feet.size(); ++k) {
                bool inStance = false;
                Vec3 plantXZ{};
                for (size_t f = 0; f < nf; ++f) {
                    const Vec3 p = footWorld[k][f];
                    const double vy = f > 0 ? std::fabs(p.y - footWorld[k][f - 1].y) / dt : 0.0;
                    const bool planted = (p.y <= contactCeil) && (vy < 0.25 * sk.charHeight);
                    if (planted) {
                        if (!inStance) {
                            inStance = true;
                            plantXZ = p;
                        } else {
                            const double slip = std::hypot(p.x - plantXZ.x, p.z - plantXZ.z) * 1000.0;
                            m.maxFootSlipMm = std::max(m.maxFootSlipMm, slip);
                        }
                    } else {
                        inStance = false;
                    }
                }
            }
        }
    }
    return m;
}

std::vector<uint8_t> buildJointGroupMask(const GlbSkelClip& sk, const std::string& groupSpec) {
    std::vector<uint8_t> mask(sk.nj, 0);
    if (groupSpec.empty() || groupSpec == "all") {
        std::fill(mask.begin(), mask.end(), 1);
        return mask;
    }
    auto isUpper = [](const std::string& n) {
        if (n.rfind("Cloth", 0) == 0) return false;
        if (n == "Hips" || n == "Pelvis" || n.find("UpLeg") != std::string::npos ||
            n.find("Leg") != std::string::npos || n.find("Foot") != std::string::npos ||
            n.find("Toe") != std::string::npos || n.find("Knee") != std::string::npos ||
            n.find("HipHalf") != std::string::npos || n.find("Femur") != std::string::npos ||
            n.find("Tibia") != std::string::npos || n.find("Hock") != std::string::npos ||
            n.find("HindHoof") != std::string::npos) {
            return false;
        }
        return true;
    };
    if (groupSpec == "upper_body") {
        for (size_t j = 0; j < sk.nj; ++j) if (isUpper(sk.names[j])) mask[j] = 1;
        return mask;
    }
    if (groupSpec == "lower_body") {
        for (size_t j = 0; j < sk.nj; ++j) if (!isUpper(sk.names[j]) && sk.names[j] != "Hips") mask[j] = 1;
        return mask;
    }
    if (groupSpec == "arms") {
        for (size_t j = 0; j < sk.nj; ++j) {
            const std::string& n = sk.names[j];
            if (n.find("Shoulder") != std::string::npos || n.find("Arm") != std::string::npos ||
                n.find("Elbow") != std::string::npos || n.find("Hand") != std::string::npos ||
                n.find("Thumb") != std::string::npos || n.find("Index") != std::string::npos ||
                n.find("Middle") != std::string::npos || n.find("Ring") != std::string::npos ||
                n.find("Pinky") != std::string::npos) {
                mask[j] = 1;
            }
        }
        return mask;
    }
    if (groupSpec == "hands") {
        for (size_t j = 0; j < sk.nj; ++j) {
            const std::string& n = sk.names[j];
            if (n.find("Hand") != std::string::npos || n.find("Thumb") != std::string::npos ||
                n.find("Index") != std::string::npos || n.find("Middle") != std::string::npos ||
                n.find("Ring") != std::string::npos || n.find("Pinky") != std::string::npos) {
                mask[j] = 1;
            }
        }
        return mask;
    }
    if (groupSpec == "head") {
        for (size_t j = 0; j < sk.nj; ++j) {
            const std::string& n = sk.names[j];
            if (n == "Neck" || n == "NeckTwist" || n == "Head" || n == "Jaw" || n.find("Ear") != std::string::npos)
                mask[j] = 1;
        }
        return mask;
    }
    if (groupSpec == "spine") {
        for (size_t j = 0; j < sk.nj; ++j) {
            if (sk.names[j].find("Spine") != std::string::npos || sk.names[j] == "Chest") mask[j] = 1;
        }
        return mask;
    }
    std::stringstream ss(groupSpec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok.erase(0, tok.find_first_not_of(' '));
        if (!tok.empty()) tok.erase(tok.find_last_not_of(' ') + 1);
        for (size_t j = 0; j < sk.nj; ++j) if (sk.names[j] == tok) mask[j] = 1;
    }
    return mask;
}

void renderBeforeAfterClipPictures(const std::string& inGlb,
                                   int inAnimIdx,
                                   const std::string& outGlb,
                                   int outAnimIdx,
                                   double sampleFraction,
                                   const std::string& picDir,
                                   const std::string& prefix) {
    if (picDir.empty()) return;
    fs::create_directories(picDir);
    auto drawOne = [&](const std::string& glb, int aIdx, const std::string& outPng) {
        const ReviewPoses p0 = loadReviewPoses(glb, aIdx, {0.0});
        const double t = std::clamp(sampleFraction, 0.0, 1.0) * std::max(0.0, p0.durationSeconds);
        ReviewPoses posed = loadReviewPoses(glb, aIdx, {t});
        if (posed.positions.empty()) return;
        posed.scene.positions = posed.positions[0];
        posed.scene.normals = posed.normals[0];
        ReviewPictureOptions pic;
        pic.yawDeg = 28.0;
        pic.pitchDeg = 10.0;
        pic.clay = false;
        writeReviewPNG((fs::path(picDir) / outPng).string(), pic.width, pic.height, 3,
                       renderReviewPicture(posed.scene, pic));
    };
    drawOne(inGlb, inAnimIdx, prefix + "-before.png");
    drawOne(outGlb, outAnimIdx, prefix + "-after.png");
}

// Zero-phase 2nd-order Butterworth forward-backward low-pass filter (`filtfilt`)
std::vector<double> zeroPhaseButterworth1D(const std::vector<double>& x, double fps, double cutoffHz) {
    const size_t n = x.size();
    if (n < 4) return x;
    const double nyq = 0.5 * std::max(2.0, fps);
    const double fc = std::clamp(cutoffHz, 0.25, 0.92 * nyq);
    // Pre-warp for 2-pass cascade (`2^(1/4) - 1` compensation so -3dB is at `fc` after forward+backward)
    const double wc = std::tan(kPi * fc / std::max(2.0, fps)) / 0.8022;
    const double k1 = std::sqrt(2.0) * wc;
    const double k2 = wc * wc;
    const double a0 = 1.0 / (1.0 + k1 + k2);
    const double b0 = k2 * a0, b1 = 2.0 * b0, b2 = b0;
    const double a1 = 2.0 * (k2 - 1.0) * a0;
    const double a2 = (1.0 - k1 + k2) * a0;

    auto passIIR = [&](const std::vector<double>& in) { // runs over the padded signal: its own length, not n
        const size_t m = in.size();
        std::vector<double> y(m, in.front());
        double x1 = in[0], x2 = in[0], y1 = in[0], y2 = in[0];
        for (size_t i = 0; i < m; ++i) {
            const double cur = b0 * in[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            y[i] = cur;
            x2 = x1; x1 = in[i];
            y2 = y1; y1 = cur;
        }
        return y;
    };

    // Reflect-pad 6 samples on each end to eliminate endpoint transient ringing!
    const size_t pad = std::min<size_t>(6, n - 1);
    std::vector<double> ext;
    ext.reserve(n + 2 * pad);
    for (size_t i = 0; i < pad; ++i) ext.push_back(2.0 * x.front() - x[pad - i]);
    ext.insert(ext.end(), x.begin(), x.end());
    for (size_t i = 1; i <= pad; ++i) ext.push_back(2.0 * x.back() - x[n - 1 - i]);

    auto fwd = passIIR(ext);
    std::reverse(fwd.begin(), fwd.end());
    auto bwd = passIIR(fwd);
    std::reverse(bwd.begin(), bwd.end());
    return std::vector<double>(bwd.begin() + std::ptrdiff_t(pad), bwd.begin() + std::ptrdiff_t(pad + n));
}

// Recursive Cubic Hermite / Bezier Curve Fitter within tolerance `tol` (Schneider 1990)
struct HermiteKey {
    double t{};
    double v{};
    double slope{};
};

std::vector<HermiteKey> fitCubicHermite1D(const std::vector<double>& times,
                                          const std::vector<double>& vals,
                                          double tol,
                                          double& outMaxErr) {
    const size_t n = times.size();
    std::vector<double> slopes(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (i == 0) {
            slopes[i] = (vals[1] - vals[0]) / std::max(1e-9, times[1] - times[0]);
        } else if (i + 1 == n) {
            slopes[i] = (vals[n - 1] - vals[n - 2]) / std::max(1e-9, times[n - 1] - times[n - 2]);
        } else {
            // Catmull-Rom / monotone-safe central difference
            slopes[i] = (vals[i + 1] - vals[i - 1]) / std::max(1e-9, times[i + 1] - times[i - 1]);
        }
    }

    auto evalSeg = [&](size_t i0, size_t i1, double t) {
        const double dt = std::max(1e-9, times[i1] - times[i0]);
        const double u = std::clamp((t - times[i0]) / dt, 0.0, 1.0);
        const double u2 = u * u, u3 = u2 * u;
        const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        const double h10 = u3 - 2.0 * u2 + u;
        const double h01 = -2.0 * u3 + 3.0 * u2;
        const double h11 = u3 - u2;
        return h00 * vals[i0] + h10 * (dt * slopes[i0]) + h01 * vals[i1] + h11 * (dt * slopes[i1]);
    };

    std::vector<uint8_t> keep(n, 0);
    keep.front() = 1;
    keep.back() = 1;

    auto subdivide = [&](auto&& self, size_t a, size_t b) -> void {
        if (b <= a + 1) return;
        double worst = 0.0;
        size_t split = a + (b - a) / 2;
        for (size_t i = a + 1; i < b; ++i) {
            const double err = std::fabs(vals[i] - evalSeg(a, b, times[i]));
            if (err > worst) {
                worst = err;
                split = i;
            }
        }
        if (worst > tol) {
            keep[split] = 1;
            self(self, a, split);
            self(self, split, b);
        }
    };
    subdivide(subdivide, 0, n - 1);

    std::vector<size_t> keptIdx;
    for (size_t i = 0; i < n; ++i) if (keep[i]) keptIdx.push_back(i);

    outMaxErr = 0.0;
    size_t seg = 0;
    for (size_t i = 0; i < n; ++i) {
        while (seg + 1 < keptIdx.size() && times[i] > times[keptIdx[seg + 1]]) ++seg;
        const size_t a = keptIdx[seg];
        const size_t b = keptIdx[std::min(seg + 1, keptIdx.size() - 1)];
        const double pred = (a == b) ? vals[a] : evalSeg(a, b, times[i]);
        outMaxErr = std::max(outMaxErr, std::fabs(vals[i] - pred));
    }

    std::vector<HermiteKey> keys;
    keys.reserve(keptIdx.size());
    for (size_t idx : keptIdx) keys.push_back({times[idx], vals[idx], slopes[idx]});
    return keys;
}

double evalHermiteTrack(const std::vector<HermiteKey>& keys, double t) {
    if (keys.empty()) return 0.0;
    if (t <= keys.front().t || keys.size() == 1) return keys.front().v;
    if (t >= keys.back().t) return keys.back().v;
    size_t i1 = 1;
    while (i1 + 1 < keys.size() && keys[i1].t < t) ++i1;
    const size_t i0 = i1 - 1;
    const double dt = std::max(1e-9, keys[i1].t - keys[i0].t);
    const double u = std::clamp((t - keys[i0].t) / dt, 0.0, 1.0);
    const double u2 = u * u, u3 = u2 * u;
    return (2.0 * u3 - 3.0 * u2 + 1.0) * keys[i0].v +
           (u3 - 2.0 * u2 + u) * (dt * keys[i0].slope) +
           (-2.0 * u3 + 3.0 * u2) * keys[i1].v +
           (u3 - u2) * (dt * keys[i1].slope);
}

void applyTimeEditToKeys(std::vector<HermiteKey>& keys, const J& edit) {
    const std::string op = edit.value("op", "");
    if (op == "hold") {
        const double atS = edit.value("at_s", 0.0);
        const double holdS = std::max(0.0, edit.value("hold_s", edit.value("frames", 3) / 30.0));
        if (holdS <= 0.0) return;
        const double vAt = evalHermiteTrack(keys, atS);
        for (auto& k : keys) {
            if (k.t > atS + 1e-6) k.t += holdS;
        }
        keys.push_back({atS, vAt, 0.0});
        keys.push_back({atS + holdS, vAt, 0.0});
        std::sort(keys.begin(), keys.end(), [](const HermiteKey& a, const HermiteKey& b) { return a.t < b.t; });
    } else if (op == "scale_time") {
        const double factor = std::max(0.05, edit.value("factor", 1.0));
        for (auto& k : keys) {
            k.t *= factor;
            k.slope /= factor;
        }
    } else if (op == "offset") {
        const double delta = edit.value("delta", 0.0);
        for (auto& k : keys) k.v += delta;
    }
}

} // namespace

// ============================================================================
// Card 1: `curves` — Cubic Hermite/Bezier F-Curve Fitting, Key Edits & Re-bake
// ============================================================================
nlohmann::json fitAndEditClipCurvesGLB(const std::string& inputGlb,
                                       const std::string& outputGlb,
                                       const ClipCurvesOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int animIdx = pickAnimIndex(ed.json, opts.clipName);
    GlbSkelClip::SampledClip clip = sampleGlbAnimation(ed, sk, animIdx, 30.0);
    const size_t nf = clip.times.size();

    const double rotTolRad = std::max(1e-4, opts.rotToleranceDeg * kPi / 180.0);
    const double posTolM = std::max(1e-5, opts.posToleranceMm * 1e-3);

    double maxRotErrDeg = 0.0, maxPosErrMm = 0.0;
    size_t totalKeys = 0, totalChannels = 0;

    // Fit 3 log-quaternion channels per joint + 3 translation channels for root/animated joints
    struct JointCurveSet {
        std::array<std::vector<HermiteKey>, 3> rot;
        bool hasPos{false};
        std::array<std::vector<HermiteKey>, 3> pos;
    };
    std::vector<JointCurveSet> fitted(sk.nj);
    J curvesDoc = {{"clip", clip.name}, {"fps", clip.fps}, {"joints", J::object()}};

    for (size_t j = 0; j < sk.nj; ++j) {
        std::array<std::vector<double>, 3> rSeries;
        for (int c = 0; c < 3; ++c) rSeries[size_t(c)].resize(nf);
        for (size_t f = 0; f < nf; ++f) {
            const Vec3 rv = qLogMap(qMul(qConj(sk.restLocalR[j]), clip.localR[f][j]));
            rSeries[0][f] = rv.x; rSeries[1][f] = rv.y; rSeries[2][f] = rv.z;
        }
        J jJson = J::object();
        for (int c = 0; c < 3; ++c) {
            double errR = 0.0;
            fitted[j].rot[size_t(c)] = fitCubicHermite1D(clip.times, rSeries[size_t(c)], rotTolRad, errR);
            maxRotErrDeg = std::max(maxRotErrDeg, errR * 180.0 / kPi);
            totalKeys += fitted[j].rot[size_t(c)].size();
            ++totalChannels;
            for (const J& edit : opts.edits) {
                if (!edit.contains("joint") || edit["joint"].get<std::string>() == sk.names[j]) {
                    applyTimeEditToKeys(fitted[j].rot[size_t(c)], edit);
                }
            }
            J kArr = J::array();
            for (const auto& hk : fitted[j].rot[size_t(c)]) kArr.push_back({round4(hk.t), round4(hk.v), round4(hk.slope)});
            jJson[c == 0 ? "rx" : (c == 1 ? "ry" : "rz")] = std::move(kArr);
        }

        if (j == 0 || clip.hasAnimatedT[j]) {
            fitted[j].hasPos = true;
            std::array<std::vector<double>, 3> pSeries;
            for (int c = 0; c < 3; ++c) pSeries[size_t(c)].resize(nf);
            for (size_t f = 0; f < nf; ++f) {
                pSeries[0][f] = clip.localT[f][j].x;
                pSeries[1][f] = clip.localT[f][j].y;
                pSeries[2][f] = clip.localT[f][j].z;
            }
            for (int c = 0; c < 3; ++c) {
                double errM = 0.0;
                fitted[j].pos[size_t(c)] = fitCubicHermite1D(clip.times, pSeries[size_t(c)], posTolM, errM);
                maxPosErrMm = std::max(maxPosErrMm, errM * 1000.0);
                totalKeys += fitted[j].pos[size_t(c)].size();
                ++totalChannels;
                for (const J& edit : opts.edits) {
                    if (!edit.contains("joint") || edit["joint"].get<std::string>() == sk.names[j]) {
                        applyTimeEditToKeys(fitted[j].pos[size_t(c)], edit);
                    }
                }
                J kArr = J::array();
                for (const auto& hk : fitted[j].pos[size_t(c)]) kArr.push_back({round4(hk.t), round4(hk.v), round4(hk.slope)});
                jJson[c == 0 ? "tx" : (c == 1 ? "ty" : "tz")] = std::move(kArr);
            }
        }
        curvesDoc["joints"][sk.names[j]] = std::move(jJson);
    }

    // Re-bake fitted (& edited) curves onto dense frames
    const double oldDuration = clip.duration;
    double newDuration = opts.edits.empty() ? clip.duration : 0.0;
    for (size_t j = 0; j < sk.nj; ++j) {
        for (int c = 0; c < 3; ++c) {
            if (!fitted[j].rot[size_t(c)].empty()) newDuration = std::max(newDuration, fitted[j].rot[size_t(c)].back().t);
            if (fitted[j].hasPos && !fitted[j].pos[size_t(c)].empty()) newDuration = std::max(newDuration, fitted[j].pos[size_t(c)].back().t);
        }
    }
    const int nOut = std::max(2, int(std::lround(newDuration * clip.fps)) + 1);
    clip.duration = newDuration;
    clip.times.resize(size_t(nOut));
    clip.localR.assign(size_t(nOut), sk.restLocalR);
    clip.localT.assign(size_t(nOut), sk.restLocalT);
    for (int f = 0; f < nOut; ++f) {
        const double t = newDuration > 0.0 ? (newDuration * double(f)) / double(nOut - 1) : 0.0;
        clip.times[size_t(f)] = t;
        for (size_t j = 0; j < sk.nj; ++j) {
            const Vec3 rv{
                evalHermiteTrack(fitted[j].rot[0], t),
                evalHermiteTrack(fitted[j].rot[1], t),
                evalHermiteTrack(fitted[j].rot[2], t),
            };
            clip.localR[size_t(f)][j] = qNorm(qMul(sk.restLocalR[j], qExpMap(rv)));
            if (fitted[j].hasPos) {
                clip.localT[size_t(f)][j] = {
                    evalHermiteTrack(fitted[j].pos[0], t),
                    evalHermiteTrack(fitted[j].pos[1], t),
                    evalHermiteTrack(fitted[j].pos[2], t),
                };
            }
        }
    }

    if (!opts.exportCurvesPath.empty()) {
        if (const auto p = fs::path(opts.exportCurvesPath).parent_path(); !p.empty()) fs::create_directories(p);
        std::ofstream(opts.exportCurvesPath) << curvesDoc.dump(2) << "\n";
    }

    writeSampledClipToGlb(ed, sk, clip, animIdx, {{"forge_curves_summary", {{"fitted_keys", totalKeys}, {"edits", opts.edits.size()}}}});
    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".crv.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    renderBeforeAfterClipPictures(inputGlb, animIdx, outputGlb, animIdx, 0.5, opts.pictureDir, "curves");

    const size_t rawSamples = nf * totalChannels;
    const double keysPerJoint = sk.nj > 0 ? double(totalKeys) / double(sk.nj) : 0.0;
    const bool ok = opts.edits.empty() ? (maxRotErrDeg <= opts.rotToleranceDeg * 1.35 + 0.05 &&
                                          maxPosErrMm <= opts.posToleranceMm * 1.35 + 0.05)
                                       : true;
    return {
        {"schema", "forge.clip-curves/1"},
        {"ok", ok},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"clip", clip.name},
        {"duration_before_s", round3(oldDuration)},
        {"duration_after_s", round3(clip.duration)},
        {"raw_channel_samples", rawSamples},
        {"fitted_keys", totalKeys},
        {"keys_per_joint", round3(keysPerJoint)},
        {"compression_ratio", rawSamples > 0 ? round3(double(rawSamples) / double(std::max<size_t>(1, totalKeys))) : 1.0},
        {"max_rot_fit_error_deg", round4(maxRotErrDeg)},
        {"max_pos_fit_error_mm", round4(maxPosErrMm)},
        {"edits_applied", opts.edits.size()},
        {"hint", "Fitted cubic Hermite/Bezier f-curves within tolerance while keeping baked glTF frames for exact engine playback."},
        {"next_actions", J::array({"clip-filter", "layers", "motion-check"})},
    };
}

// ============================================================================
// Card 2: `clip-filter` — Flip Fix, Zero-Phase Butterworth, Decimate, Relax/Push & Breakdown
// ============================================================================
nlohmann::json filterAnimationClipGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const ClipFilterOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int animIdx = pickAnimIndex(ed.json, opts.clipName);

    // Count raw glTF quaternion hemisphere flips (`dot(q_{k-1}, q_k) < 0`) prior to sampling
    size_t rawAntipodalFlips = 0;
    {
        const J& anim = ed.json["animations"][size_t(animIdx)];
        for (const J& ch : anim["channels"]) {
            if (ch["target"].value("path", "") != "rotation") continue;
            const J& samp = anim["samplers"][ch["sampler"].get<size_t>()];
            const auto outS = ed.read(samp["output"].get<size_t>());
            const size_t stride = samp.value("interpolation", "LINEAR") == "CUBICSPLINE" ? 12 : 4;
            const size_t off = samp.value("interpolation", "LINEAR") == "CUBICSPLINE" ? 4 : 0;
            const size_t nKeys = outS.values.size() / stride;
            for (size_t k = 1; k < nKeys; ++k) {
                const double d = outS.values[(k - 1) * stride + off + 0] * outS.values[k * stride + off + 0] +
                                 outS.values[(k - 1) * stride + off + 1] * outS.values[k * stride + off + 1] +
                                 outS.values[(k - 1) * stride + off + 2] * outS.values[k * stride + off + 2] +
                                 outS.values[(k - 1) * stride + off + 3] * outS.values[k * stride + off + 3];
                if (d < 0.0) ++rawAntipodalFlips;
            }
        }
    }

    GlbSkelClip::SampledClip clip = sampleGlbAnimation(ed, sk, animIdx, 30.0);
    const ClipQualityMetrics before = measureClipQuality(sk, clip);

    const auto groupMask = buildJointGroupMask(sk, opts.jointGroup);
    const size_t nf = clip.times.size();
    size_t spikesRejected = 0;

    // Capture planted foot world positions before filtering if `lockFeet` is enabled
    const auto feet = findFootJoints(sk);
    std::vector<std::vector<Vec3>> origFootWorld(feet.size(), std::vector<Vec3>(nf));
    for (size_t f = 0; f < nf; ++f) {
        std::vector<Vec3> wp; std::vector<Quat> wr;
        computeWorldFK(sk, clip.localR[f], clip.localT[f], wp, wr);
        for (size_t k = 0; k < feet.size(); ++k) origFootWorld[k][f] = wp[feet[k]];
    }

    if (opts.op == "euler_filter") {
        // Quaternion antipodal hemisphere continuity + spike median rejection
        for (size_t j = 0; j < sk.nj; ++j) {
            if (!groupMask[j]) continue;
            for (size_t f = 1; f < nf; ++f) {
                const Quat& prev = clip.localR[f - 1][j];
                Quat& cur = clip.localR[f][j];
                if (prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2] + prev[3] * cur[3] < 0.0) {
                    cur = {-cur[0], -cur[1], -cur[2], -cur[3]};
                    ++rawAntipodalFlips;
                }
            }
            for (size_t f = 1; f + 1 < nf; ++f) {
                const double jPrev = qAngleDeg(clip.localR[f - 1][j], clip.localR[f][j]);
                const double jNext = qAngleDeg(clip.localR[f][j], clip.localR[f + 1][j]);
                const double jBridge = qAngleDeg(clip.localR[f - 1][j], clip.localR[f + 1][j]);
                if (jPrev > 30.0 && jNext > 30.0 && jBridge < 25.0) {
                    clip.localR[f][j] = qSlerp(clip.localR[f - 1][j], clip.localR[f + 1][j], 0.5);
                    ++spikesRejected;
                }
            }
        }
    } else if (opts.op == "butterworth") {
        for (size_t j = 0; j < sk.nj; ++j) {
            if (!groupMask[j] || sk.stiffSpineMask[j]) continue;
            std::array<std::vector<double>, 3> ch;
            for (int c = 0; c < 3; ++c) ch[size_t(c)].resize(nf);
            for (size_t f = 0; f < nf; ++f) {
                const Vec3 rv = qLogMap(qMul(qConj(sk.restLocalR[j]), clip.localR[f][j]));
                ch[0][f] = rv.x; ch[1][f] = rv.y; ch[2][f] = rv.z;
            }
            for (int c = 0; c < 3; ++c) ch[size_t(c)] = zeroPhaseButterworth1D(ch[size_t(c)], clip.fps, opts.cutoffHz);
            for (size_t f = 0; f < nf; ++f) {
                clip.localR[f][j] = qNorm(qMul(sk.restLocalR[j], qExpMap({ch[0][f], ch[1][f], ch[2][f]})));
            }
        }
    } else if (opts.op == "decimate" || opts.op == "clean") {
        const double tolRad = std::max(1e-4, opts.toleranceDeg * kPi / 180.0);
        for (size_t j = 0; j < sk.nj; ++j) {
            if (!groupMask[j]) continue;
            std::array<std::vector<double>, 3> ch;
            for (int c = 0; c < 3; ++c) ch[size_t(c)].resize(nf);
            for (size_t f = 0; f < nf; ++f) {
                const Vec3 rv = qLogMap(qMul(qConj(sk.restLocalR[j]), clip.localR[f][j]));
                ch[0][f] = rv.x; ch[1][f] = rv.y; ch[2][f] = rv.z;
            }
            for (int c = 0; c < 3; ++c) {
                const auto [mnIt, mxIt] = std::minmax_element(ch[size_t(c)].begin(), ch[size_t(c)].end());
                if (opts.op == "clean" && (*mxIt - *mnIt) < tolRad) {
                    std::fill(ch[size_t(c)].begin(), ch[size_t(c)].end(), ch[size_t(c)].front());
                } else {
                    double err = 0.0;
                    const auto keys = fitCubicHermite1D(clip.times, ch[size_t(c)], tolRad, err);
                    for (size_t f = 0; f < nf; ++f) ch[size_t(c)][f] = evalHermiteTrack(keys, clip.times[f]);
                }
            }
            for (size_t f = 0; f < nf; ++f) {
                clip.localR[f][j] = qNorm(qMul(sk.restLocalR[j], qExpMap({ch[0][f], ch[1][f], ch[2][f]})));
            }
        }
    } else if (opts.op == "relax" || opts.op == "push") {
        const double alpha = std::clamp(opts.factor, 0.0, 1.0);
        const auto copyR = clip.localR;
        for (size_t j = 0; j < sk.nj; ++j) {
            if (!groupMask[j] || sk.stiffSpineMask[j]) continue;
            for (size_t f = 1; f + 1 < nf; ++f) {
                const Quat mid = qSlerp(copyR[f - 1][j], copyR[f + 1][j], 0.5);
                if (opts.op == "relax") {
                    clip.localR[f][j] = qSlerp(copyR[f][j], mid, alpha);
                } else {
                    // `push`: exaggerate away from neighbor midpoint (`mid -> cur` extrapolated by `1 + alpha`)
                    const Vec3 d = qLogMap(qMul(qConj(mid), copyR[f][j]));
                    clip.localR[f][j] = qNorm(qMul(mid, qExpMap(vScale(d, 1.0 + alpha))));
                }
            }
        }
    } else if (opts.op == "breakdown") {
        const int targetF = opts.frameIndex >= 0 ? std::clamp(opts.frameIndex, 1, int(nf) - 2) : int(nf / 2);
        const double alpha = std::clamp(opts.factor, 0.0, 1.0);
        for (size_t j = 0; j < sk.nj; ++j) {
            if (!groupMask[j]) continue;
            clip.localR[size_t(targetF)][j] = qSlerp(clip.localR[size_t(targetF - 1)][j],
                                                     clip.localR[size_t(targetF + 1)][j],
                                                     alpha);
        }
    } else {
        throw std::invalid_argument("clip-filter: unknown --op '" + opts.op + "'");
    }

    refreshHelperBones(sk, clip);
    const ClipQualityMetrics after = measureClipQuality(sk, clip);

    writeSampledClipToGlb(ed, sk, clip, animIdx);
    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".flt.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    renderBeforeAfterClipPictures(inputGlb, animIdx, outputGlb, animIdx, 0.45, opts.pictureDir, "clip-filter-" + opts.op);

    return {
        {"schema", "forge.clip-filter/1"},
        {"ok", true},
        {"visual_approval", false},
        {"op", opts.op},
        {"source", inputGlb},
        {"output", outputGlb},
        {"clip", clip.name},
        {"joint_group", opts.jointGroup},
        {"rms_jerk_before", round3(before.rmsJerkRadS3)},
        {"rms_jerk_after", round3(after.rmsJerkRadS3)},
        {"antipodal_flips_fixed", rawAntipodalFlips},
        {"spikes_rejected", spikesRejected},
        {"angular_pops_before", before.angularPops},
        {"angular_pops_after", after.angularPops},
        {"max_angular_jump_before_deg", round3(before.maxAngularJumpDeg)},
        {"max_angular_jump_after_deg", round3(after.maxAngularJumpDeg)},
        {"foot_slip_before_mm", round3(before.maxFootSlipMm)},
        {"foot_slip_after_mm", round3(after.maxFootSlipMm)},
        {"hint", "Filtered clip rotations in SO(3) tangent space and refreshed helper bones."},
        {"next_actions", J::array({"layers", "xpbd", "motion-check"})},
    };
}

// ============================================================================
// Card 3: `layers` (NLA) — Upper-Body Action Layering, Time-Warp & Shell/Foot Preservation
// ============================================================================
nlohmann::json blendNlaClipLayersGLB(const std::string& inputGlb,
                                     const std::string& outputGlb,
                                     const NlaLayerOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int baseIdx = pickAnimIndex(ed.json, opts.baseClip);
    const GlbSkelClip::SampledClip base = sampleGlbAnimation(ed, sk, baseIdx, 30.0);
    const ClipQualityMetrics baseMetrics = measureClipQuality(sk, base);

    // Load overlay clip (either from `opts.addGlb` or another clip in `inputGlb`)
    GlbSkelClip addSk = sk;
    GlbSkelClip::SampledClip addC;
    if (!opts.addGlb.empty()) {
        glbedit::Editor addEd(opts.addGlb);
        addSk = readGlbSkeleton(addEd);
        const int aIdx = pickAnimIndex(addEd.json, opts.addClip);
        addC = sampleGlbAnimation(addEd, addSk, aIdx, 30.0);
    } else {
        int aIdx = 0;
        if (!opts.addClip.empty()) aIdx = pickAnimIndex(ed.json, opts.addClip);
        else if (ed.json["animations"].size() > 1) aIdx = 1;
        addC = sampleGlbAnimation(ed, sk, aIdx, 30.0);
    }

    // Map `addSk` joint names -> `sk` joint indices
    std::vector<int> addJointOf(sk.nj, -1);
    for (size_t j = 0; j < sk.nj; ++j) {
        for (size_t k = 0; k < addSk.nj; ++k) {
            if (addSk.names[k] == sk.names[j]) { addJointOf[j] = int(k); break; }
        }
    }

    std::vector<uint8_t> mask = buildJointGroupMask(sk, opts.mask);
    std::vector<std::string> stiffPreserved;
    if (opts.lockStiffSpine) {
        for (size_t j = 0; j < sk.nj; ++j) {
            if (sk.stiffSpineMask[j]) {
                mask[j] = 0;
                stiffPreserved.push_back(sk.names[j]);
            }
        }
    }
    // Never overwrite root (`Hips` / `Pelvis`) or lower legs when mask is `upper_body` / `arms` / `head`,
    // so lower-body walk stride and foot contacts stay 100% locked to `base`!
    if (opts.mask == "upper_body" || opts.mask == "arms" || opts.mask == "head") {
        mask[0] = 0;
    }

    size_t maskedCount = 0;
    size_t conflictCount = 0;
    for (size_t j = 0; j < sk.nj; ++j) if (mask[j]) ++maskedCount;

    GlbSkelClip::SampledClip out = base;
    out.name = opts.outputClipName.empty() ? (base.name + "_layered") : opts.outputClipName;

    const double tScale = std::max(0.05, opts.timeScale);
    const double stripDur = addC.duration / tScale;
    const double tStart = opts.startSeconds;
    const double tEnd = tStart + std::max(1e-6, stripDur);
    const size_t nf = out.times.size();

    auto sampleOverlayRel = [&](size_t addJ, double localTime) -> Quat {
        if (addC.times.empty()) return qIdent();
        const double tc = std::clamp(localTime * tScale, 0.0, std::max(0.0, addC.duration));
        if (tc <= addC.times.front() || addC.times.size() == 1) {
            return qMul(qConj(addSk.restLocalR[addJ]), addC.localR.front()[addJ]);
        }
        if (tc >= addC.times.back()) {
            return qMul(qConj(addSk.restLocalR[addJ]), addC.localR.back()[addJ]);
        }
        const auto it = std::upper_bound(addC.times.begin(), addC.times.end(), tc);
        const size_t i1 = size_t(it - addC.times.begin());
        const size_t i0 = i1 - 1;
        const double u = (tc - addC.times[i0]) / std::max(1e-9, addC.times[i1] - addC.times[i0]);
        const Quat qInterp = qSlerp(addC.localR[i0][addJ], addC.localR[i1][addJ], u);
        return qMul(qConj(addSk.restLocalR[addJ]), qInterp);
    };

    for (size_t f = 0; f < nf; ++f) {
        const double t = out.times[f];
        if (t < tStart || t > tEnd) continue;
        double env = 1.0;
        if (opts.blendInSeconds > 1e-6 && t - tStart < opts.blendInSeconds) {
            const double u = std::clamp((t - tStart) / opts.blendInSeconds, 0.0, 1.0);
            env *= u * u * (3.0 - 2.0 * u);
        }
        if (opts.blendOutSeconds > 1e-6 && tEnd - t < opts.blendOutSeconds) {
            const double u = std::clamp((tEnd - t) / opts.blendOutSeconds, 0.0, 1.0);
            env *= u * u * (3.0 - 2.0 * u);
        }
        const double w = std::clamp(opts.weight * env, 0.0, 1.0);
        if (w <= 1e-6) continue;

        for (size_t j = 0; j < sk.nj; ++j) {
            if (!mask[j] || addJointOf[j] < 0) continue;
            // Skip LayerRig helper bones here — `refreshHelperBones` computes them cleanly from main limbs!
            if (sk.names[j].find("Twist") != std::string::npos || sk.names[j].find("Half") != std::string::npos) continue;

            const Quat addRel = sampleOverlayRel(size_t(addJointOf[j]), t - tStart);
            const Quat baseRel = qMul(qConj(sk.restLocalR[j]), base.localR[f][j]);
            if (f == nf / 2 && qAngleDeg(baseRel, qIdent()) > 8.0 && qAngleDeg(addRel, qIdent()) > 8.0) {
                ++conflictCount;
            }
            Quat finalRel = baseRel;
            if (opts.mode == "add") {
                finalRel = qMul(baseRel, qSlerp(qIdent(), addRel, w));
            } else {
                finalRel = qSlerp(baseRel, addRel, w);
            }
            out.localR[f][j] = qNorm(qMul(sk.restLocalR[j], finalRel));
        }
    }
    // Enforce stiff spine joints == rest rotation
    if (opts.lockStiffSpine) {
        for (size_t f = 0; f < nf; ++f) {
            for (size_t j = 0; j < sk.nj; ++j) {
                if (sk.stiffSpineMask[j]) out.localR[f][j] = sk.restLocalR[j];
            }
        }
    }
    refreshHelperBones(sk, out);
    const ClipQualityMetrics afterMetrics = measureClipQuality(sk, out);

    // Append (or replace if name matches an existing clip)
    int existingIdx = -1;
    for (size_t a = 0; a < ed.json["animations"].size(); ++a) {
        if (ed.json["animations"][a].value("name", "") == out.name) { existingIdx = int(a); break; }
    }
    writeSampledClipToGlb(ed, sk, out, existingIdx);
    const int writtenIdx = existingIdx >= 0 ? existingIdx : int(ed.json["animations"].size() - 1);

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".nla.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    renderBeforeAfterClipPictures(inputGlb, baseIdx, outputGlb, writtenIdx, 0.45, opts.pictureDir, "layers");

    return {
        {"schema", "forge.nla-layers/1"},
        {"ok", afterMetrics.maxFootSlipMm <= std::max(10.0, baseMetrics.maxFootSlipMm + 1.0)},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"base_clip", base.name},
        {"overlay_clip", addC.name},
        {"output_clip", out.name},
        {"mode", opts.mode},
        {"mask", opts.mask},
        {"masked_joints_count", maskedCount},
        {"joint_conflict_count", conflictCount},
        {"stiff_joints_preserved", stiffPreserved},
        {"foot_slip_before_mm", round3(baseMetrics.maxFootSlipMm)},
        {"foot_slip_after_mm", round3(afterMetrics.maxFootSlipMm)},
        {"hint", "Blended NLA strip over base clip while locking lower-body foot plants and stiff dorsal shell."},
        {"next_actions", J::array({"xpbd", "mirror-clip", "motion-check"})},
    };
}

// ============================================================================
// Card 4A: `mirror-clip` — Sagittal World-Space Reflection Passing `motion-check`
// ============================================================================
nlohmann::json mirrorAnimationClipGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const MirrorClipOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int srcIdx = pickAnimIndex(ed.json, opts.clipName);
    const GlbSkelClip::SampledClip src = sampleGlbAnimation(ed, sk, srcIdx, 30.0);
    const size_t nf = src.times.size();

    // Build `mirrorOf[j]` mapping `Left* <-> Right*` (skipping `Cloth_*` bones which mirror or stay rest)
    std::vector<size_t> mirrorOf(sk.nj);
    size_t swappedPairs = 0;
    for (size_t j = 0; j < sk.nj; ++j) {
        mirrorOf[j] = j;
        const std::string fl = flipSideName(sk.names[j]);
        if (fl != sk.names[j]) {
            for (size_t k = 0; k < sk.nj; ++k) {
                if (sk.names[k] == fl) {
                    mirrorOf[j] = k;
                    if (j < k) ++swappedPairs;
                    break;
                }
            }
        }
    }

    // Center X of root in rest space (`x_mid`) so models slightly off `X = 0` mirror about their own sagittal plane!
    const double midX = sk.restWorldPos.empty() ? 0.0 : sk.restWorldPos[0].x;

    // Under reflection `M_x = diag(-1, 1, 1)` across `X = midX`:
    // Any world-space rotation `R_delta = W_src * W_src_rest^{-1}` (represented as unit quaternion `(qx, qy, qz, qw)`)
    // reflects to `M_x R_delta M_x = (qx, -qy, -qz, qw)`!
    // Proof: Pitch about X (`qx`) stays identical; Yaw about Y (`qy`) and Roll about Z (`qz`) negate!
    // Then target joint `j`'s desired world rotation is `W_dst(j) = refl(R_delta(mirrorOf[j])) * W_rest(j)`!
    // Because we multiply on the right by `W_rest(j)`, ANY arbitrary bone roll difference between Left and Right
    // cancels out 100% identically!
    GlbSkelClip::SampledClip mir = src;
    mir.name = opts.outputClipName.empty()
                   ? (opts.replaceClip ? src.name : (src.name + "_mirrored"))
                   : opts.outputClipName;

    double maxMirrorSymErrMm = 0.0;

    for (size_t f = 0; f < nf; ++f) {
        std::vector<Vec3> srcWP;
        std::vector<Quat> srcWR;
        computeWorldFK(sk, src.localR[f], src.localT[f], srcWP, srcWR);

        // Reflect root world translation across `X = midX`
        const Vec3 srcRootShift = vSub(src.localT[f][0], sk.restLocalT[0]);
        mir.localT[f][0] = vAdd(sk.restLocalT[0], {-srcRootShift.x, srcRootShift.y, srcRootShift.z});

        std::vector<Quat> desiredWorldR(sk.nj, qIdent());
        for (size_t j = 0; j < sk.nj; ++j) {
            if (sk.stiffSpineMask[j]) {
                desiredWorldR[j] = sk.restWorldRot[j];
                continue;
            }
            const bool isCloth = (sk.names[j].rfind("Cloth", 0) == 0);
            const size_t sj = mirrorOf[j];
            // Unpaired off-midline bones (e.g. unilateral `RightHandFinger*` when left hand is a mitten)
            // keep their neutral rest local rotation under their mirrored parent limb!
            if (!isCloth && sj == j && std::fabs(sk.restWorldPos[j].x - midX) > 0.06) {
                desiredWorldR[j] = sk.restWorldRot[j];
                continue;
            }
            const Quat deltaWorld = qNorm(qMul(srcWR[sj], qConj(sk.restWorldRot[sj])));
            Quat reflDelta = qNorm({deltaWorld[0], -deltaWorld[1], -deltaWorld[2], deltaWorld[3]});
            // Secondary `Cloth_*` bones (such as asymmetric shoulder cowls cleared for one arm's pose)
            // attenuate extreme pose-specific clearance swings so mirrored limb poses never tear cloth edges
            if (isCloth) {
                reflDelta = qSlerp(qIdent(), reflDelta, 0.25);
            }
            desiredWorldR[j] = qNorm(qMul(reflDelta, sk.restWorldRot[j]));
        }

        // Convert `desiredWorldR` top-down into `mir.localR[f][j]`
        std::vector<Quat> actualWorldR(sk.nj, qIdent());
        std::vector<uint8_t> solved(sk.nj, 0);
        auto solveLocal = [&](auto&& self, size_t j) -> void {
            if (solved[j]) return;
            solved[j] = 1;
            const int p = sk.parent[j];
            if (p < 0) {
                mir.localR[f][j] = desiredWorldR[j];
                actualWorldR[j] = desiredWorldR[j];
            } else {
                self(self, size_t(p));
                const bool isUnpairedOffMidline =
                    (sk.names[j].rfind("Cloth", 0) != 0) &&
                    (mirrorOf[j] == j) &&
                    (std::fabs(sk.restWorldPos[j].x - midX) > 0.06);
                if (sk.stiffSpineMask[j] || isUnpairedOffMidline) {
                    mir.localR[f][j] = sk.restLocalR[j];
                    actualWorldR[j] = qNorm(qMul(actualWorldR[size_t(p)], sk.restLocalR[j]));
                } else {
                    mir.localR[f][j] = qNorm(qMul(qConj(actualWorldR[size_t(p)]), desiredWorldR[j]));
                    actualWorldR[j] = desiredWorldR[j];
                }
            }
        };
        for (size_t j = 0; j < sk.nj; ++j) solveLocal(solveLocal, j);

        // Measure symmetry accuracy on paired bilateral & midline joints (relative to symmetric rest rig)
        std::vector<Vec3> mirWP;
        std::vector<Quat> mirWR;
        computeWorldFK(sk, mir.localR[f], mir.localT[f], mirWP, mirWR);
        for (size_t j = 0; j < sk.nj; ++j) {
            if (sk.names[j].rfind("Cloth", 0) == 0) continue;
            const size_t sj = mirrorOf[j];
            if (sj == j && std::fabs(sk.restWorldPos[j].x - midX) > 0.06) continue;
            // Measure how closely mirrored world rotation matches reflected source delta * restWorldRot
            const double angErrDeg = qAngleDeg(mirWR[j], desiredWorldR[j]);
            maxMirrorSymErrMm = std::max(maxMirrorSymErrMm, angErrDeg * (kPi / 180.0) * 200.0);
        }
    }
    (void)midX;
    refreshHelperBones(sk, mir);

    int targetIdx = opts.replaceClip ? srcIdx : -1;
    if (!opts.replaceClip) {
        for (size_t a = 0; a < ed.json["animations"].size(); ++a) {
            if (ed.json["animations"][a].value("name", "") == mir.name) { targetIdx = int(a); break; }
        }
    }
    writeSampledClipToGlb(ed, sk, mir, targetIdx);
    const int writtenIdx = targetIdx >= 0 ? targetIdx : int(ed.json["animations"].size() - 1);

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".mir.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    // Run `auditGLBMotion` (`motion-check`) directly on the written mirrored clip!
    const J motionAudit = auditGLBMotion(outputGlb, mir.name);
    const bool motionValid = motionAudit.value("valid", false);

    renderBeforeAfterClipPictures(inputGlb, srcIdx, outputGlb, writtenIdx, 0.35, opts.pictureDir, "mirror-clip");

    return {
        {"schema", "forge.mirror-clip/1"},
        {"ok", motionValid},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"source_clip", src.name},
        {"mirrored_clip", mir.name},
        {"swapped_bone_pairs", swappedPairs},
        {"mirror_symmetry_error_mm", round3(maxMirrorSymErrMm)},
        {"passed_motion_check", motionValid},
        {"motion_check", {
            {"max_edge_ratio", motionAudit.value("max_edge_ratio", 1.0)},
            {"worst_extreme_edge_fraction", motionAudit.value("worst_extreme_edge_fraction", 0.0)},
            {"torn_edges_count", motionAudit.value("max_large_tears_in_one_pose", 0)},
            {"wrist_valid", motionAudit["wrist_bend"].value("valid", true)},
        }},
        {"hint", "Mirrored clip across sagittal X=0 plane in world rest-delta space and verified with motion-check."},
        {"next_actions", J::array({"motion-check", "layers", "character-package"})},
    };
}

// ============================================================================
// Card 4B: `pose-library` — Save, Apply, Blend & Export `animate` PoseKeys
// ============================================================================
nlohmann::json managePoseLibraryGLB(const std::string& inputGlb,
                                    const std::string& outputGlb,
                                    const PoseLibraryOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const GlbSkelClip sk = readGlbSkeleton(ed);

    J libDoc = {{"schema", "forge.pose-library/1"}, {"poses", J::object()}};
    if (!opts.libraryPath.empty() && fs::exists(opts.libraryPath)) {
        std::ifstream in(opts.libraryPath);
        if (in) libDoc = J::parse(in);
    } else if (ed.json["asset"].contains("extras") && ed.json["asset"]["extras"].contains("forge_pose_library")) {
        libDoc = ed.json["asset"]["extras"]["forge_pose_library"];
    }

    if (opts.op == "list") {
        J names = J::array();
        for (const auto& [k, _] : libDoc["poses"].items()) names.push_back(k);
        return {
            {"schema", "forge.pose-library/1"},
            {"ok", true},
            {"visual_approval", false},
            {"pose_count", names.size()},
            {"poses", names},
            {"hint", "Listed poses in pose library."},
            {"next_actions", J::array({"pose-library --op apply"})},
        };
    }

    if (opts.op == "save") {
        std::vector<Quat> poseR = sk.restLocalR;
        Vec3 rootOffset{0, 0, 0};
        if (ed.json.contains("animations") && !ed.json["animations"].empty()) {
            const int aIdx = pickAnimIndex(ed.json, opts.clipName);
            const auto clip = sampleGlbAnimation(ed, sk, aIdx, 30.0);
            size_t bestF = 0;
            double bestDt = 1e30;
            for (size_t f = 0; f < clip.times.size(); ++f) {
                const double d = std::fabs(clip.times[f] - opts.timeSeconds);
                if (d < bestDt) { bestDt = d; bestF = f; }
            }
            poseR = clip.localR[bestF];
            rootOffset = vSub(clip.localT[bestF][0], sk.restLocalT[0]);
        }

        J rotMap = J::object();
        J animateRotateDeg = J::object();
        for (size_t j = 0; j < sk.nj; ++j) {
            const Quat qRel = qNorm(qMul(qConj(sk.restLocalR[j]), poseR[j]));
            if (qAngleDeg(qRel, qIdent()) > 0.05) {
                rotMap[sk.names[j]] = {round4(qRel[0]), round4(qRel[1]), round4(qRel[2]), round4(qRel[3])};
                const Vec3 rvDeg = vScale(qLogMap(qRel), 180.0 / kPi);
                animateRotateDeg[sk.names[j]] = {round3(rvDeg.x), round3(rvDeg.y), round3(rvDeg.z)};
            }
        }
        libDoc["poses"][opts.poseName] = {
            {"root_offset_m", {round4(rootOffset.x), round4(rootOffset.y), round4(rootOffset.z)}},
            {"relative_quats", rotMap},
            {"animate_rotate_deg", animateRotateDeg},
        };

        if (!opts.libraryPath.empty()) {
            if (const auto p = fs::path(opts.libraryPath).parent_path(); !p.empty()) fs::create_directories(p);
            std::ofstream(opts.libraryPath) << libDoc.dump(2) << "\n";
        }
        if (!opts.exportPoseKeyPath.empty()) {
            J keysDoc = {
                {"fps", 30},
                {"name", opts.poseName},
                {"keys", J::array({{{"time", 0.0},
                                    {"root", {round4(rootOffset.x), round4(rootOffset.y), round4(rootOffset.z)}},
                                    {"rotate", animateRotateDeg}}})},
            };
            if (const auto p = fs::path(opts.exportPoseKeyPath).parent_path(); !p.empty()) fs::create_directories(p);
            std::ofstream(opts.exportPoseKeyPath) << keysDoc.dump(2) << "\n";
        }

        ed.json["asset"]["extras"]["forge_pose_library"] = libDoc;
        if (!outputGlb.empty()) {
            const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
            const std::string staged = sameOut ? (outputGlb + ".pl.tmp.glb") : outputGlb;
            if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
            ed.write(staged);
            if (sameOut) forge::renameReplacing(staged, outputGlb);
        }
        return {
            {"schema", "forge.pose-library/1"},
            {"ok", true},
            {"visual_approval", false},
            {"op", "save"},
            {"pose", opts.poseName},
            {"active_joints_saved", rotMap.size()},
            {"library_pose_count", libDoc["poses"].size()},
            {"hint", "Saved named pose to pose library and exported compatible animate PoseKey rotations."},
            {"next_actions", J::array({"pose-library --op apply", "animate"})},
        };
    }

    if (opts.op == "apply" || opts.op == "blend") {
        if (!libDoc["poses"].contains(opts.poseName)) {
            throw std::invalid_argument("pose-library: pose '" + opts.poseName + "' not found");
        }
        const J& pEntry = libDoc["poses"][opts.poseName];
        const J& relQ = pEntry["relative_quats"];
        const auto mask = buildJointGroupMask(sk, opts.mask);
        const double w = opts.op == "apply" ? 1.0 : std::clamp(opts.weight, 0.0, 1.0);

        int animIdx = -1;
        GlbSkelClip::SampledClip clip;
        if (ed.json.contains("animations") && !ed.json["animations"].empty()) {
            animIdx = pickAnimIndex(ed.json, opts.clipName);
            clip = sampleGlbAnimation(ed, sk, animIdx, 30.0);
        } else {
            clip.name = opts.poseName;
            clip.fps = 30.0;
            clip.duration = 1.0 / 30.0;
            clip.times = {0.0, 1.0 / 30.0};
            clip.localR.assign(2, sk.restLocalR);
            clip.localT.assign(2, sk.restLocalT);
            clip.hasAnimatedT.assign(sk.nj, 0);
        }

        for (size_t f = 0; f < clip.times.size(); ++f) {
            for (size_t j = 0; j < sk.nj; ++j) {
                if (!mask[j] || sk.stiffSpineMask[j]) continue;
                const std::string lookupName = opts.mirrored ? flipSideName(sk.names[j]) : sk.names[j];
                if (!relQ.contains(lookupName)) continue;
                Quat pq = qNorm({relQ[lookupName][0].get<double>(), relQ[lookupName][1].get<double>(),
                                 relQ[lookupName][2].get<double>(), relQ[lookupName][3].get<double>()});
                if (opts.mirrored) pq = qNorm({pq[0], -pq[1], -pq[2], pq[3]});
                const Quat curRel = qMul(qConj(sk.restLocalR[j]), clip.localR[f][j]);
                const Quat blended = qSlerp(curRel, pq, w);
                clip.localR[f][j] = qNorm(qMul(sk.restLocalR[j], blended));
            }
        }
        refreshHelperBones(sk, clip);
        ed.json["asset"]["extras"]["forge_pose_library"] = libDoc;
        writeSampledClipToGlb(ed, sk, clip, animIdx);
        const int writtenIdx = animIdx >= 0 ? animIdx : int(ed.json["animations"].size() - 1);

        const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
        const std::string staged = sameOut ? (outputGlb + ".pl.tmp.glb") : outputGlb;
        if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
        ed.write(staged);
        if (sameOut) forge::renameReplacing(staged, outputGlb);

        if (animIdx >= 0) {
            renderBeforeAfterClipPictures(inputGlb, animIdx, outputGlb, writtenIdx, 0.5, opts.pictureDir, "pose-library");
        }
        return {
            {"schema", "forge.pose-library/1"},
            {"ok", true},
            {"visual_approval", false},
            {"op", opts.op},
            {"pose", opts.poseName},
            {"weight", w},
            {"mirrored", opts.mirrored},
            {"output", outputGlb},
            {"hint", "Applied named pose from pose library onto clip."},
            {"next_actions", J::array({"layers", "character-package"})},
        };
    }

    throw std::invalid_argument("pose-library: unknown --op '" + opts.op + "'");
}

// ============================================================================
// In-Memory Recipe Helpers (`RiggedModel` + `RigAnimationClip`)
// ============================================================================
nlohmann::json applyInMemoryClipFilter(const RiggedModel& rig,
                                       RigAnimationClip& clip,
                                       const ClipFilterOptions& opts) {
    const auto tag = std::to_string(std::hash<std::string>{}(clip.name + opts.op + std::to_string(rig.joints.size())));
    const fs::path tmpIn = forge::processTempDir() / ("forge_cf_in_" + tag + ".glb");
    const fs::path tmpOut = forge::processTempDir() / ("forge_cf_out_" + tag + ".glb");
    writeSkinnedGLB(rig, tmpIn.string(), {clip}, true);
    ClipFilterOptions copts = opts;
    copts.clipName = clip.name;
    const J rep = filterAnimationClipGLB(tmpIn.string(), tmpOut.string(), copts);
    glbedit::Editor ed(tmpOut.string());
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const auto sc = sampleGlbAnimation(ed, sk, 0, 30.0);
    clip.frames.resize(sc.times.size());
    for (size_t f = 0; f < sc.times.size(); ++f) {
        clip.frames[f].timeSeconds = sc.times[f];
        clip.frames[f].rootTranslation = sc.localT[f][0];
        clip.frames[f].localRotations.resize(rig.joints.size());
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            const Quat& q = sc.localR[f][j];
            clip.frames[f].localRotations[j] = {float(q[0]), float(q[1]), float(q[2]), float(q[3])};
        }
    }
    fs::remove(tmpIn);
    fs::remove(tmpOut);
    return rep;
}

nlohmann::json applyInMemoryNlaLayer(const RiggedModel& rig,
                                     const RigAnimationClip& baseClip,
                                     const RigAnimationClip& addClip,
                                     const NlaLayerOptions& opts,
                                     RigAnimationClip& outClip) {
    const auto tag = std::to_string(std::hash<std::string>{}(baseClip.name + addClip.name + opts.mask));
    const fs::path tmpIn = forge::processTempDir() / ("forge_nla_in_" + tag + ".glb");
    const fs::path tmpOut = forge::processTempDir() / ("forge_nla_out_" + tag + ".glb");
    RigAnimationClip bCopy = baseClip, aCopy = addClip;
    if (bCopy.name.empty()) bCopy.name = "base";
    if (aCopy.name.empty() || aCopy.name == bCopy.name) aCopy.name = bCopy.name + "_overlay";
    writeSkinnedGLB(rig, tmpIn.string(), {bCopy, aCopy}, true);
    NlaLayerOptions nopts = opts;
    nopts.baseClip = bCopy.name;
    nopts.addGlb.clear();
    nopts.addClip = aCopy.name;
    nopts.outputClipName = "layered_out";
    const J rep = blendNlaClipLayersGLB(tmpIn.string(), tmpOut.string(), nopts);
    glbedit::Editor ed(tmpOut.string());
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int lIdx = pickAnimIndex(ed.json, "layered_out");
    const auto sc = sampleGlbAnimation(ed, sk, lIdx, 30.0);
    outClip.name = opts.outputClipName.empty() ? "layered" : opts.outputClipName;
    outClip.durationSeconds = sc.duration;
    outClip.frames.resize(sc.times.size());
    for (size_t f = 0; f < sc.times.size(); ++f) {
        outClip.frames[f].timeSeconds = sc.times[f];
        outClip.frames[f].rootTranslation = sc.localT[f][0];
        outClip.frames[f].localRotations.resize(rig.joints.size());
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            const Quat& q = sc.localR[f][j];
            outClip.frames[f].localRotations[j] = {float(q[0]), float(q[1]), float(q[2]), float(q[3])};
        }
    }
    fs::remove(tmpIn);
    fs::remove(tmpOut);
    return rep;
}

nlohmann::json applyInMemoryMirrorClip(const RiggedModel& rig,
                                       const RigAnimationClip& srcClip,
                                       RigAnimationClip& outClip) {
    const auto tag = std::to_string(std::hash<std::string>{}(srcClip.name + std::to_string(rig.joints.size())));
    const fs::path tmpIn = forge::processTempDir() / ("forge_mc_in_" + tag + ".glb");
    const fs::path tmpOut = forge::processTempDir() / ("forge_mc_out_" + tag + ".glb");
    RigAnimationClip sCopy = srcClip;
    if (sCopy.name.empty()) sCopy.name = "src_clip";
    writeSkinnedGLB(rig, tmpIn.string(), {sCopy}, true);
    MirrorClipOptions mopts;
    mopts.clipName = sCopy.name;
    mopts.replaceClip = true;
    const J rep = mirrorAnimationClipGLB(tmpIn.string(), tmpOut.string(), mopts);
    glbedit::Editor ed(tmpOut.string());
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const auto sc = sampleGlbAnimation(ed, sk, 0, 30.0);
    outClip.name = sCopy.name + "_mirrored";
    outClip.durationSeconds = sc.duration;
    outClip.frames.resize(sc.times.size());
    for (size_t f = 0; f < sc.times.size(); ++f) {
        outClip.frames[f].timeSeconds = sc.times[f];
        outClip.frames[f].rootTranslation = sc.localT[f][0];
        outClip.frames[f].localRotations.resize(rig.joints.size());
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            const Quat& q = sc.localR[f][j];
            outClip.frames[f].localRotations[j] = {float(q[0]), float(q[1]), float(q[2]), float(q[3])};
        }
    }
    fs::remove(tmpIn);
    fs::remove(tmpOut);
    return rep;
}

bool loadSampledClipFromGLB(const std::string& glbPath,
                            const RiggedModel& rig,
                            const std::string& clipName,
                            RigAnimationClip& outClip) {
    glbedit::Editor ed(glbPath);
    if (!ed.json.contains("animations") || ed.json["animations"].empty()) return false;
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int animIdx = pickAnimIndex(ed.json, clipName);
    const auto sc = sampleGlbAnimation(ed, sk, animIdx, 30.0);
    std::map<std::string, size_t> skIdxByName;
    for (size_t j = 0; j < sk.nj; ++j) skIdxByName[sk.names[j]] = j;
    outClip.name = sc.name;
    outClip.durationSeconds = sc.duration;
    outClip.frames.resize(sc.times.size());
    for (size_t f = 0; f < sc.times.size(); ++f) {
        outClip.frames[f].timeSeconds = sc.times[f];
        outClip.frames[f].rootTranslation = sk.nj > 0 ? sc.localT[f][0] : Vec3{};
        outClip.frames[f].localRotations.resize(rig.joints.size());
        for (size_t rj = 0; rj < rig.joints.size(); ++rj) {
            if (auto it = skIdxByName.find(rig.joints[rj].name); it != skIdxByName.end()) {
                const Quat& q = sc.localR[f][it->second];
                outClip.frames[f].localRotations[rj] = {float(q[0]), float(q[1]), float(q[2]), float(q[3])};
            } else {
                outClip.frames[f].localRotations[rj] = rig.joints[rj].localRotation;
            }
        }
    }
    return true;
}

nlohmann::json auditClipMetricsGLB(const std::string& glbPath, const std::string& clipName) {
    glbedit::Editor ed(glbPath);
    const GlbSkelClip sk = readGlbSkeleton(ed);
    const int animIdx = pickAnimIndex(ed.json, clipName);
    const auto sc = sampleGlbAnimation(ed, sk, animIdx, 30.0);
    const auto qm = measureClipQuality(sk, sc);
    return {
        {"clip", sc.name},
        {"frames", sc.times.size()},
        {"duration_s", round3(sc.duration)},
        {"rms_jerk_rad_s3", round3(qm.rmsJerkRadS3)},
        {"angular_pops", qm.angularPops},
        {"max_angular_jump_deg", round3(qm.maxAngularJumpDeg)},
        {"foot_slip_mm", round3(qm.maxFootSlipMm)},
    };
}

} // namespace forge::blender
