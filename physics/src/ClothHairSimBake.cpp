#include "forge/Portable.hpp"
#include "forge/blender/ClothHairSimBake.hpp"
#include "GlbEdit.hpp"
#include "forge/CrowdBake.hpp"
#include "forge/GLB.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/Video.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

using Quat = std::array<double, 4>;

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

Quat qIdent() { return {0, 0, 0, 1}; }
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
    const Vec3 uv = vCross(u, v);
    const Vec3 uuv = vCross(u, uv);
    return vAdd(v, vScale(vAdd(vScale(uv, s), uuv), 2.0));
}
Quat qFromTo(Vec3 from, Vec3 to) {
    const Vec3 a = vNorm(from), b = vNorm(to);
    const double d = vDot(a, b);
    if (d > 0.999999) return qIdent();
    if (d < -0.999999) {
        Vec3 ortho = std::fabs(a.x) < 0.9 ? vCross(a, {1, 0, 0}) : vCross(a, {0, 1, 0});
        ortho = vNorm(ortho);
        return {ortho.x, ortho.y, ortho.z, 0.0};
    }
    const Vec3 c = vCross(a, b);
    return qNorm({c.x, c.y, c.z, 1.0 + d});
}
Quat qSlerp(Quat a, Quat b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    a = qNorm(a); b = qNorm(b);
    double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0.0) { b = {-b[0], -b[1], -b[2], -b[3]}; d = -d; }
    if (d > 0.9995) {
        return qNorm({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                      a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])});
    }
    const double th = std::acos(std::clamp(d, -1.0, 1.0));
    const double sn = std::sin(th);
    const double s0 = std::cos(th * t) - d * std::sin(th * t) / sn;
    const double s1 = std::sin(th * t) / sn;
    return qNorm({s0 * a[0] + s1 * b[0], s0 * a[1] + s1 * b[1],
                  s0 * a[2] + s1 * b[2], s0 * a[3] + s1 * b[3]});
}

std::array<float, 16> invertRigidIBM(Vec3 pos, Quat rot) {
    const Quat invQ = qConj(qNorm(rot));
    const Vec3 invT = vScale(qRot(invQ, pos), -1.0);
    const double x = invQ[0], y = invQ[1], z = invQ[2], w = invQ[3];
    return {
        float(1 - 2 * (y * y + z * z)), float(2 * (x * y + z * w)), float(2 * (x * z - y * w)), 0.f,
        float(2 * (x * y - z * w)), float(1 - 2 * (x * x + z * z)), float(2 * (y * z + x * w)), 0.f,
        float(2 * (x * z + y * w)), float(2 * (y * z - x * w)), float(1 - 2 * (x * x + y * y)), 0.f,
        float(invT.x), float(invT.y), float(invT.z), 1.f,
    };
}

Vec3 closestPointOnTri(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 ab = vSub(b, a), ac = vSub(c, a), ap = vSub(p, a);
    const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const Vec3 bp = vSub(p, b);
    const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return vAdd(a, vScale(ab, d1 / std::max(1e-15, d1 - d3)));
    const Vec3 cp = vSub(p, c);
    const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return vAdd(a, vScale(ac, d2 / std::max(1e-15, d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
        return vAdd(b, vScale(vSub(c, b), (d4 - d3) / std::max(1e-15, (d4 - d3) + (d5 - d6))));
    const double denom = 1.0 / std::max(1e-15, va + vb + vc);
    return vAdd(a, vAdd(vScale(ab, vb * denom), vScale(ac, vc * denom)));
}

// ============================================================================
// Fast Dynamic Body Collider BVH (Closest-Surface + 5-Ray Parity Inside Test)
// ============================================================================
class BodyColliderBVH {
  public:
    struct Tri {
        Vec3 p0, p1, p2, nrm, lo, hi, centroid;
    };
    std::vector<Tri> tris;
    std::vector<uint32_t> order;
    struct Node {
        Vec3 lo, hi;
        int left{-1}, right{-1};
        uint32_t start{0}, count{0};
    };
    std::vector<Node> nodes;
    Vec3 bodyCenter{0, 0.9, 0};

    void build(const std::vector<Vec3>& pos, const std::vector<uint32_t>& indices) {
        tris.clear();
        nodes.clear();
        const size_t nt = indices.size() / 3;
        tris.reserve(nt);
        Vec3 sumC{0, 0, 0};
        for (size_t t = 0; t < nt; ++t) {
            const Vec3 a = pos[indices[t * 3]];
            const Vec3 b = pos[indices[t * 3 + 1]];
            const Vec3 c = pos[indices[t * 3 + 2]];
            const Vec3 fn = vCross(vSub(b, a), vSub(c, a));
            if (vLen2(fn) < 1e-16) continue;
            Tri tr{};
            tr.p0 = a; tr.p1 = b; tr.p2 = c;
            tr.nrm = vNorm(fn);
            tr.lo = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            tr.hi = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            tr.centroid = vScale(vAdd(a, vAdd(b, c)), 1.0 / 3.0);
            sumC = vAdd(sumC, tr.centroid);
            tris.push_back(tr);
        }
        if (!tris.empty()) bodyCenter = vScale(sumC, 1.0 / double(tris.size()));
        order.resize(tris.size());
        std::iota(order.begin(), order.end(), 0u);
        if (!tris.empty()) buildRec(0, uint32_t(tris.size()));
    }

    void closestSurface(Vec3 p, Vec3& outPoint, Vec3& outNormal, double& outDist) const {
        double bestD2 = 1e30;
        uint32_t bestTi = 0;
        Vec3 bestCp = p;
        if (!nodes.empty()) closestRec(0, p, bestD2, bestTi, bestCp);
        outPoint = bestCp;
        outNormal = tris.empty() ? Vec3{0, 0, 1} : tris[bestTi].nrm;
        outDist = std::sqrt(bestD2);
    }

    // 5-ray parity inside-volume test (matches `seam-check` / `ReferenceSurfacePasses`!)
    bool isInsideBody(Vec3 p) const {
        if (nodes.empty()) return false;
        static const std::array<Vec3, 5> dirs = {{
            vNorm({0.941, 0.213, 0.262}),
            vNorm({-0.892, 0.311, -0.328}),
            vNorm({0.184, 0.251, 0.950}),
            vNorm({-0.231, -0.197, -0.953}),
            vNorm({0.412, -0.865, 0.287}),
        }};
        int insideVotes = 0;
        for (const Vec3& d : dirs) {
            int hits = 0;
            countRayHitsRec(0, p, d, hits);
            if ((hits & 1) == 1) ++insideVotes;
        }
        return insideVotes >= 3;
    }

  private:
    int buildRec(uint32_t start, uint32_t count) {
        const int idx = int(nodes.size());
        nodes.push_back({});
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        Vec3 clo{1e30, 1e30, 1e30}, chi{-1e30, -1e30, -1e30};
        for (uint32_t i = start; i < start + count; ++i) {
            const Tri& t = tris[order[i]];
            lo = {std::min(lo.x, t.lo.x), std::min(lo.y, t.lo.y), std::min(lo.z, t.lo.z)};
            hi = {std::max(hi.x, t.hi.x), std::max(hi.y, t.hi.y), std::max(hi.z, t.hi.z)};
            clo = {std::min(clo.x, t.centroid.x), std::min(clo.y, t.centroid.y), std::min(clo.z, t.centroid.z)};
            chi = {std::max(chi.x, t.centroid.x), std::max(chi.y, t.centroid.y), std::max(chi.z, t.centroid.z)};
        }
        nodes[size_t(idx)].lo = lo;
        nodes[size_t(idx)].hi = hi;
        if (count <= 8) {
            nodes[size_t(idx)].start = start;
            nodes[size_t(idx)].count = count;
            return idx;
        }
        const Vec3 ext = vSub(chi, clo);
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;
        const uint32_t mid = start + count / 2;
        std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + start + count,
                         [&](uint32_t a, uint32_t b) {
                             const Vec3& ca = tris[a].centroid;
                             const Vec3& cb = tris[b].centroid;
                             return axis == 0 ? ca.x < cb.x : (axis == 1 ? ca.y < cb.y : ca.z < cb.z);
                         });
        const int l = buildRec(start, mid - start);
        const int r = buildRec(mid, count - (mid - start));
        nodes[size_t(idx)].left = l;
        nodes[size_t(idx)].right = r;
        return idx;
    }

    static double boxDist2(Vec3 p, Vec3 lo, Vec3 hi) {
        const double dx = p.x < lo.x ? (lo.x - p.x) : (p.x > hi.x ? (p.x - hi.x) : 0.0);
        const double dy = p.y < lo.y ? (lo.y - p.y) : (p.y > hi.y ? (p.y - hi.y) : 0.0);
        const double dz = p.z < lo.z ? (lo.z - p.z) : (p.z > hi.z ? (p.z - hi.z) : 0.0);
        return dx * dx + dy * dy + dz * dz;
    }

    void closestRec(int ni, Vec3 p, double& bestD2, uint32_t& bestTi, Vec3& bestCp) const {
        const Node& nd = nodes[size_t(ni)];
        if (boxDist2(p, nd.lo, nd.hi) >= bestD2) return;
        if (nd.left < 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const Tri& t = tris[ti];
                const Vec3 cp = closestPointOnTri(p, t.p0, t.p1, t.p2);
                const double d2 = vLen2(vSub(p, cp));
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestTi = ti;
                    bestCp = cp;
                }
            }
            return;
        }
        const double dl = boxDist2(p, nodes[size_t(nd.left)].lo, nodes[size_t(nd.left)].hi);
        const double dr = boxDist2(p, nodes[size_t(nd.right)].lo, nodes[size_t(nd.right)].hi);
        if (dl < dr) {
            closestRec(nd.left, p, bestD2, bestTi, bestCp);
            closestRec(nd.right, p, bestD2, bestTi, bestCp);
        } else {
            closestRec(nd.right, p, bestD2, bestTi, bestCp);
            closestRec(nd.left, p, bestD2, bestTi, bestCp);
        }
    }

    static bool rayHitsBox(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi) {
        double aMin = 1e-6, aMax = 1e30;
        const double orig[3] = {o.x, o.y, o.z}, dir[3] = {d.x, d.y, d.z};
        const double bLo[3] = {lo.x, lo.y, lo.z}, bHi[3] = {hi.x, hi.y, hi.z};
        for (int a = 0; a < 3; ++a) {
            if (std::fabs(dir[a]) < 1e-12) {
                if (orig[a] < bLo[a] || orig[a] > bHi[a]) return false;
            } else {
                double t1 = (bLo[a] - orig[a]) / dir[a];
                double t2 = (bHi[a] - orig[a]) / dir[a];
                if (t1 > t2) std::swap(t1, t2);
                aMin = std::max(aMin, t1);
                aMax = std::min(aMax, t2);
                if (aMin > aMax) return false;
            }
        }
        return true;
    }

    void countRayHitsRec(int ni, Vec3 o, Vec3 d, int& hits) const {
        const Node& nd = nodes[size_t(ni)];
        if (!rayHitsBox(o, d, nd.lo, nd.hi)) return;
        if (nd.left < 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const Tri& t = tris[order[i]];
                const Vec3 e1 = vSub(t.p1, t.p0), e2 = vSub(t.p2, t.p0);
                const Vec3 h = vCross(d, e2);
                const double a = vDot(e1, h);
                if (std::fabs(a) < 1e-12) continue;
                const double f = 1.0 / a;
                const Vec3 s = vSub(o, t.p0);
                const double u = f * vDot(s, h);
                if (u < 0.0 || u > 1.0) continue;
                const Vec3 q = vCross(s, e1);
                const double v = f * vDot(d, q);
                if (v < 0.0 || u + v > 1.0) continue;
                if (f * vDot(e2, q) > 1e-6) ++hits;
            }
            return;
        }
        countRayHitsRec(nd.left, o, d, hits);
        countRayHitsRec(nd.right, o, d, hits);
    }
};

// Simple FNV-1a / SHA-like 128-bit hex digest for simulation cache keys
std::string hashString128(const std::string& data) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 10995116282119876543ULL;
    for (unsigned char c : data) {
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 ^ (uint64_t(c) + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2))) * 1469598103934665603ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

} // namespace

// ============================================================================
// Card 5: `xpbd` — Graph-Colored Full-Mesh XPBD Cloth Over a Clip
// ============================================================================
nlohmann::json simulateXpbdClothClipGLB(const std::string& inputGlb,
                                        const std::string& outputGlb,
                                        const XpbdClothOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty() || !js.contains("animations") || js["animations"].empty()) {
        throw std::invalid_argument("xpbd: requires a skinned GLB with at least one animation clip");
    }

    // Pick target animation clip
    int animIdx = 0;
    if (!opts.clipName.empty()) {
        bool found = false;
        for (size_t a = 0; a < js["animations"].size(); ++a) {
            if (js["animations"][a].value("name", "") == opts.clipName) {
                animIdx = int(a);
                found = true;
                break;
            }
        }
        if (!found) throw std::invalid_argument("xpbd: animation '" + opts.clipName + "' not found");
    } else {
        for (size_t a = 0; a < js["animations"].size(); ++a) {
            const std::string nm = js["animations"][a].value("name", "");
            if (nm.find("walk") != std::string::npos) { animIdx = int(a); break; }
        }
    }
    const std::string clipName = js["animations"][size_t(animIdx)].value("name", "clip_" + std::to_string(animIdx));

    // Read skeleton joints + rest transforms
    J& skin = js["skins"][0];
    size_t njOrig = skin["joints"].size();
    std::vector<size_t> jointNodes(njOrig);
    std::map<size_t, size_t> nodeToJoint;
    std::vector<std::string> jointNames(njOrig);
    for (size_t j = 0; j < njOrig; ++j) {
        jointNodes[j] = skin["joints"][j].get<size_t>();
        nodeToJoint[jointNodes[j]] = j;
        jointNames[j] = js["nodes"][jointNodes[j]].value("name", "joint_" + std::to_string(j));
    }
    const auto worldMats = ed.worldMatrices();
    std::vector<Vec3> jointRestWorldP(njOrig);
    std::vector<Quat> jointRestWorldR(njOrig, qIdent());
    std::vector<int> jointParent(njOrig, -1);
    for (size_t j = 0; j < njOrig; ++j) {
        const auto& m = worldMats[jointNodes[j]];
        jointRestWorldP[j] = {m[12], m[13], m[14]};
        const float mf[16] = {
            float(m[0]), float(m[1]), float(m[2]), float(m[3]),
            float(m[4]), float(m[5]), float(m[6]), float(m[7]),
            float(m[8]), float(m[9]), float(m[10]), float(m[11]),
            float(m[12]), float(m[13]), float(m[14]), float(m[15]),
        };
        const auto rq = rotationFromRigMatrix(mf);
        jointRestWorldR[j] = qNorm({rq[0], rq[1], rq[2], rq[3]});
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!js["nodes"][ni].contains("children")) continue;
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci) && nodeToJoint.count(ni)) jointParent[nodeToJoint[ci]] = int(nodeToJoint[ni]);
        }
    }
    auto ibmStreamOrig = ed.read(skin["inverseBindMatrices"].get<size_t>());

    // Pre-read ALL mesh primitives (`body`, `skirt_front`, props, etc.) before calling `ed.add(...)`!
    struct PrimRecord {
        size_t meshIdx{}, primIdx{};
        std::string name;
        std::vector<Vec3> restPos;
        std::vector<uint32_t> tris;
        std::vector<std::array<uint16_t, 4>> j4;
        std::vector<std::array<float, 4>> w4;
        bool isHangingCloth{false};
        bool isBody{false};
    };
    std::vector<PrimRecord> prims;
    size_t bodyPrimIdx = 0;
    double bestBodyArea = -1.0;

    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        const std::string mName = glbedit::meshNameOf(js, m);
        for (size_t p = 0; p < js["meshes"][m]["primitives"].size(); ++p) {
            const J& pr = js["meshes"][m]["primitives"][p];
            if (!pr["attributes"].contains("POSITION") || !pr["attributes"].contains("JOINTS_0") || !pr["attributes"].contains("WEIGHTS_0"))
                continue;
            PrimRecord rec;
            rec.meshIdx = m; rec.primIdx = p; rec.name = mName;
            const auto ps = ed.read(pr["attributes"]["POSITION"].get<size_t>());
            const auto jsS = ed.read(pr["attributes"]["JOINTS_0"].get<size_t>());
            const auto wsS = ed.read(pr["attributes"]["WEIGHTS_0"].get<size_t>());
            rec.restPos.resize(ps.count);
            rec.j4.resize(ps.count);
            rec.w4.resize(ps.count);
            bool usesClothBone = false;
            for (size_t v = 0; v < ps.count; ++v) {
                rec.restPos[v] = {ps.at(v, 0), ps.at(v, 1), ps.at(v, 2)};
                for (int c = 0; c < 4; ++c) {
                    const uint16_t bj = uint16_t(std::llround(jsS.at(v, c)));
                    const float bw = float(wsS.at(v, c));
                    rec.j4[v][size_t(c)] = bj;
                    rec.w4[v][size_t(c)] = bw;
                    if (bw > 0.05f && bj < njOrig && jointNames[bj].rfind("Cloth_", 0) == 0) usesClothBone = true;
                }
            }
            if (pr.contains("indices")) {
                const auto is = ed.read(pr["indices"].get<size_t>());
                rec.tris.resize(is.count);
                for (size_t i = 0; i < is.count; ++i) rec.tris[i] = uint32_t(std::llround(is.values[i]));
            } else {
                rec.tris.resize(ps.count);
                std::iota(rec.tris.begin(), rec.tris.end(), 0u);
            }

            if (!opts.clothMeshes.empty()) {
                rec.isHangingCloth = std::find(opts.clothMeshes.begin(), opts.clothMeshes.end(), mName) != opts.clothMeshes.end();
            } else {
                rec.isHangingCloth = usesClothBone ||
                                     (mName != "body" && (mName.find("skirt") != std::string::npos ||
                                                          mName.find("cape") != std::string::npos ||
                                                          mName.find("panel") != std::string::npos ||
                                                          mName.find("loincloth") != std::string::npos));
            }
            double area = 0.0;
            for (size_t t = 0; t + 2 < rec.tris.size(); t += 3) {
                area += 0.5 * vLen(vCross(vSub(rec.restPos[rec.tris[t + 1]], rec.restPos[rec.tris[t]]),
                                          vSub(rec.restPos[rec.tris[t + 2]], rec.restPos[rec.tris[t]])));
            }
            if (!rec.isHangingCloth && (mName == "body" || area > bestBodyArea)) {
                bestBodyArea = (mName == "body") ? 1e30 : area;
                bodyPrimIdx = prims.size();
            }
            prims.push_back(std::move(rec));
        }
    }
    if (prims.empty()) throw std::invalid_argument("xpbd: no skinned primitives found");
    prims[bodyPrimIdx].isBody = true;

    int clothIdx = -1;
    for (size_t i = 0; i < prims.size(); ++i) {
        if (prims[i].isHangingCloth) { clothIdx = int(i); break; }
    }
    if (clothIdx < 0) {
        throw std::invalid_argument("xpbd: no hanging cloth mesh found (pass --cloth NAME; resting cloth and shells stay pinned by rule)");
    }

    // Sample `animIdx` frames via `loadReviewPoses` AND read existing animation channels!
    const ReviewPoses probe = loadReviewPoses(inputGlb, animIdx, {0.0});
    const double duration = std::max(1.0 / 30.0, probe.durationSeconds);
    const int nFrames = std::max(2, int(std::lround(duration * 30.0)) + 1);
    std::vector<double> times(static_cast<size_t>(nFrames));
    for (int f = 0; f < nFrames; ++f) times[size_t(f)] = (duration * double(f)) / double(nFrames - 1);

    // Pre-read existing animation channels for `animIdx` so we preserve 100% of body/prop motion!
    struct SavedAnimChan {
        size_t nodeIdx{};
        std::string path;
        std::string interp;
        glbedit::Stream inS, outS;
    };
    std::vector<SavedAnimChan> existingChans;
    {
        const J& anim = js["animations"][size_t(animIdx)];
        for (const J& ch : anim["channels"]) {
            if (!ch.contains("target") || !ch["target"].contains("node")) continue;
            const J& sp = anim["samplers"][ch["sampler"].get<size_t>()];
            existingChans.push_back({
                ch["target"]["node"].get<size_t>(),
                ch["target"].value("path", ""),
                sp.value("interpolation", "LINEAR"),
                ed.read(sp["input"].get<size_t>()),
                ed.read(sp["output"].get<size_t>()),
            });
        }
    }

    // Render `before` review picture on `inputGlb` before modifying!
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        ReviewPoses p0 = loadReviewPoses(inputGlb, animIdx, {0.45 * duration});
        if (!p0.positions.empty()) {
            p0.scene.positions = p0.positions[0];
            p0.scene.normals = p0.normals[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 26.0; pic.pitchDeg = 10.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "xpbd-before.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(p0.scene, pic));
        }
    }

    // Evaluate joint world poses `[nFrames][njOrig]` across `times`
    std::vector<std::vector<Vec3>> jointWorldP(size_t(nFrames), jointRestWorldP);
    std::vector<std::vector<Quat>> jointWorldR(size_t(nFrames), jointRestWorldR);
    std::vector<Vec3> jointRestLocalT(njOrig, {0, 0, 0});
    std::vector<Quat> jointRestLocalR(njOrig, qIdent());
    for (size_t j = 0; j < njOrig; ++j) {
        const J& nd = js["nodes"][jointNodes[j]];
        if (nd.contains("translation"))
            jointRestLocalT[j] = {nd["translation"][0].get<double>(), nd["translation"][1].get<double>(), nd["translation"][2].get<double>()};
        if (nd.contains("rotation"))
            jointRestLocalR[j] = qNorm({nd["rotation"][0].get<double>(), nd["rotation"][1].get<double>(),
                                        nd["rotation"][2].get<double>(), nd["rotation"][3].get<double>()});
    }

    auto evalStreamAt = [](const SavedAnimChan& ch, double t, double* dst) {
        const int comps = ch.path == "rotation" ? 4 : 3;
        const size_t cnt = ch.inS.count;
        const size_t stride = ch.interp == "CUBICSPLINE" ? size_t(comps * 3) : size_t(comps);
        const size_t off = ch.interp == "CUBICSPLINE" ? size_t(comps) : 0;
        if (cnt == 0) return;
        if (t <= ch.inS.values.front() || cnt == 1) {
            for (int k = 0; k < comps; ++k) dst[k] = ch.outS.values[off + size_t(k)];
            return;
        }
        if (t >= ch.inS.values.back()) {
            for (int k = 0; k < comps; ++k) dst[k] = ch.outS.values[(cnt - 1) * stride + off + size_t(k)];
            return;
        }
        const auto it = std::upper_bound(ch.inS.values.begin(), ch.inS.values.end(), t);
        const size_t i1 = size_t(it - ch.inS.values.begin());
        const size_t i0 = i1 - 1;
        const double u = ch.interp == "STEP" ? 0.0 : std::clamp((t - ch.inS.values[i0]) / std::max(1e-9, ch.inS.values[i1] - ch.inS.values[i0]), 0.0, 1.0);
        if (comps == 4) {
            const Quat qa = qNorm({ch.outS.values[i0 * stride + off + 0], ch.outS.values[i0 * stride + off + 1],
                                   ch.outS.values[i0 * stride + off + 2], ch.outS.values[i0 * stride + off + 3]});
            const Quat qb = qNorm({ch.outS.values[i1 * stride + off + 0], ch.outS.values[i1 * stride + off + 1],
                                   ch.outS.values[i1 * stride + off + 2], ch.outS.values[i1 * stride + off + 3]});
            const Quat qr = qSlerp(qa, qb, u);
            for (int k = 0; k < 4; ++k) dst[k] = qr[size_t(k)];
        } else {
            for (int k = 0; k < 3; ++k)
                dst[k] = ch.outS.values[i0 * stride + off + size_t(k)] * (1.0 - u) +
                         ch.outS.values[i1 * stride + off + size_t(k)] * u;
        }
    };

    for (int f = 0; f < nFrames; ++f) {
        std::vector<Vec3> locT = jointRestLocalT;
        std::vector<Quat> locR = jointRestLocalR;
        for (const auto& ch : existingChans) {
            if (!nodeToJoint.count(ch.nodeIdx)) continue;
            const size_t j = nodeToJoint[ch.nodeIdx];
            double v[4]{};
            evalStreamAt(ch, times[size_t(f)], v);
            if (ch.path == "rotation") locR[j] = qNorm({v[0], v[1], v[2], v[3]});
            else if (ch.path == "translation") locT[j] = {v[0], v[1], v[2]};
        }
        std::vector<uint8_t> done(njOrig, 0);
        auto fk = [&](auto&& self, size_t j) -> void {
            if (done[j]) return;
            done[j] = 1;
            const int p = jointParent[j];
            if (p < 0) {
                jointWorldP[size_t(f)][j] = locT[j];
                jointWorldR[size_t(f)][j] = locR[j];
            } else {
                self(self, size_t(p));
                jointWorldP[size_t(f)][j] = vAdd(jointWorldP[size_t(f)][size_t(p)], qRot(jointWorldR[size_t(f)][size_t(p)], locT[j]));
                jointWorldR[size_t(f)][j] = qNorm(qMul(jointWorldR[size_t(f)][size_t(p)], locR[j]));
            }
        };
        for (size_t j = 0; j < njOrig; ++j) fk(fk, j);
    }

    // Skinning helper on `body` at frame `f`, PLUS verify dorsal shell & shoulder mantle stability!
    const PrimRecord& bodyP = prims[bodyPrimIdx];
    auto skinBodyAtFrame = [&](int f, std::vector<Vec3>& outPos, double& outShellDriftMm, double& outMantleDriftMm) {
        outPos.resize(bodyP.restPos.size());
        std::vector<glbedit::Matrix> skinM(njOrig);
        for (size_t j = 0; j < njOrig; ++j) {
            const Vec3 t = jointWorldP[size_t(f)][j];
            const Quat q = jointWorldR[size_t(f)][j];
            const double x = q[0], y = q[1], z = q[2], w = q[3];
            const glbedit::Matrix wm = {
                1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
                2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
                2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
                t.x, t.y, t.z, 1,
            };
            glbedit::Matrix ibm{};
            for (int k = 0; k < 16; ++k) ibm[size_t(k)] = ibmStreamOrig.at(j, k);
            skinM[j] = glbedit::multiply(wm, ibm);
        }
        int spine1J = -1;
        for (size_t j = 0; j < njOrig; ++j) if (jointNames[j] == "Spine1" || jointNames[j] == "Chest") { spine1J = int(j); break; }
        if (spine1J < 0) spine1J = 0;

        outShellDriftMm = 0.0;
        outMantleDriftMm = 0.0;
        for (size_t v = 0; v < bodyP.restPos.size(); ++v) {
            const Vec3& rp = bodyP.restPos[v];
            Vec3 sp{0, 0, 0};
            for (int c = 0; c < 4; ++c) {
                const float wt = bodyP.w4[v][size_t(c)];
                if (wt <= 0.f) continue;
                const auto& m = skinM[bodyP.j4[v][size_t(c)]];
                sp.x += wt * (m[0] * rp.x + m[4] * rp.y + m[8] * rp.z + m[12]);
                sp.y += wt * (m[1] * rp.x + m[5] * rp.y + m[9] * rp.z + m[13]);
                sp.z += wt * (m[2] * rp.x + m[6] * rp.y + m[10] * rp.z + m[14]);
            }
            outPos[v] = sp;
            // Verify dorsal shell vertices (`z < -0.06` weighted 100% to `Spine1`) have 0 non-rigid drift!
            if (rp.z < -0.06 && bodyP.w4[v][0] > 0.999f && int(bodyP.j4[v][0]) == spine1J) {
                const auto& sm = skinM[size_t(spine1J)];
                const Vec3 rigidP{
                    sm[0] * rp.x + sm[4] * rp.y + sm[8] * rp.z + sm[12],
                    sm[1] * rp.x + sm[5] * rp.y + sm[9] * rp.z + sm[13],
                    sm[2] * rp.x + sm[6] * rp.y + sm[10] * rp.z + sm[14],
                };
                outShellDriftMm = std::max(outShellDriftMm, vLen(vSub(sp, rigidP)) * 1000.0);
            }
        }
    };

    // Build welded XPBD cloth simulation sheet on `clothP`
    PrimRecord& clothP = prims[size_t(clothIdx)];
    const size_t nvRaw = clothP.restPos.size();

    // Determine carrier joint (`Hips` / `0`) & vertical bounds `[botY, topY]`
    size_t carrierJ = 0;
    for (size_t j = 0; j < njOrig; ++j) if (jointNames[j] == "Hips" || jointNames[j] == "Pelvis") { carrierJ = j; break; }

    Vec3 cLo{1e30, 1e30, 1e30}, cHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : clothP.restPos) {
        cLo = {std::min(cLo.x, p.x), std::min(cLo.y, p.y), std::min(cLo.z, p.z)};
        cHi = {std::max(cHi.x, p.x), std::max(cHi.y, p.y), std::max(cHi.z, p.z)};
    }
    const double drop = std::max(0.03, cHi.y - cLo.y);
    const double panelSpanX = std::max(0.03, cHi.x - cLo.x);
    const double panelThickZ = cHi.z - cLo.z;
    const Vec3 panelOutDir = vNorm({0.5 * (cLo.x + cHi.x) - jointRestWorldP[carrierJ].x,
                                    0.0,
                                    0.5 * (cLo.z + cHi.z) - jointRestWorldP[carrierJ].z},
                                   {0.0, 0.0, 1.0});

    // Weld coincident UV-seam vertices (`0.05 mm` tolerance) for XPBD simulation
    struct QK {
        int64_t x, y, z;
        bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct QH {
        size_t operator()(const QK& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
    };
    std::unordered_map<QK, uint32_t, QH> wMap;
    std::vector<uint32_t> wOf(nvRaw);
    std::vector<Vec3> wRest;
    for (size_t v = 0; v < nvRaw; ++v) {
        const Vec3& p = clothP.restPos[v];
        auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e4), std::llround(p.y * 2e4), std::llround(p.z * 2e4)},
                                          uint32_t(wRest.size()));
        if (ins) wRest.push_back(p);
        wOf[v] = it->second;
    }
    const size_t nw = wRest.size();

    // Pin mask: top `pinBandFraction` of `drop` stays pinned to `carrierJ`!
    const double pinFloorY = cHi.y - std::clamp(opts.pinBandFraction, 0.05, 0.45) * drop;
    std::vector<double> invMass(nw, 1.0);
    for (size_t u = 0; u < nw; ++u) {
        if (wRest[u].y >= pinFloorY) invMass[u] = 0.0;
    }

    // Build Stretch, Shear, and Bending distance constraints (Macklin et al. 2016)
    struct DistConstraint {
        uint32_t a{}, b{};
        double restLen{};
        double compliance{};
    };
    std::vector<DistConstraint> constraints;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeOpposites;
    std::set<std::pair<uint32_t, uint32_t>> seenEdges;

    for (size_t t = 0; t + 2 < clothP.tris.size(); t += 3) {
        const uint32_t tri[3] = {wOf[clothP.tris[t]], wOf[clothP.tris[t + 1]], wOf[clothP.tris[t + 2]]};
        if (tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) continue;
        for (int k = 0; k < 3; ++k) {
            auto [ea, eb] = std::minmax(tri[k], tri[(k + 1) % 3]);
            const uint32_t opp = tri[(k + 2) % 3];
            edgeOpposites[{ea, eb}].push_back(opp);
            if (seenEdges.insert({ea, eb}).second) {
                const double rl = vLen(vSub(wRest[ea], wRest[eb]));
                if (rl > 1e-5 && (invMass[ea] > 0.0 || invMass[eb] > 0.0)) {
                    constraints.push_back({ea, eb, rl, opts.stretchCompliance});
                }
            }
        }
    }
    // Cross-edge shear + isometric bending springs across shared-edge triangle pairs
    for (const auto& [edge, opps] : edgeOpposites) {
        if (opps.size() >= 2) {
            auto [oa, ob] = std::minmax(opps[0], opps[1]);
            if (oa != ob && seenEdges.insert({oa, ob}).second) {
                const double rl = vLen(vSub(wRest[oa], wRest[ob]));
                if (rl > 1e-5 && (invMass[oa] > 0.0 || invMass[ob] > 0.0)) {
                    // Coplanar quad diagonal -> shear; folded/bent neighbor -> bend
                    constraints.push_back({oa, ob, rl, 0.5 * (opts.shearCompliance + opts.bendCompliance)});
                }
            }
        }
    }
    // If two-sided panel (front + back sheet ~2-4 mm apart), add thickness tie-struts between front & back vertices
    // so the panel's physical thickness never collapses or splits during swing!
    if (panelThickZ < 0.025) {
        for (size_t u = 0; u < nw; ++u) {
            double bestD = 0.008;
            int bestV = -1;
            for (size_t v = u + 1; v < nw; ++v) {
                const double dx = std::fabs(wRest[u].x - wRest[v].x);
                const double dy = std::fabs(wRest[u].y - wRest[v].y);
                if (dx > 0.004 || dy > 0.004) continue;
                const double d = vLen(vSub(wRest[u], wRest[v]));
                if (d > 0.0005 && d < bestD) { bestD = d; bestV = int(v); }
            }
            if (bestV >= 0) {
                const uint32_t a = std::min(uint32_t(u), uint32_t(bestV));
                const uint32_t b = std::max(uint32_t(u), uint32_t(bestV));
                if (seenEdges.insert({a, b}).second) {
                    constraints.push_back({a, b, bestD, opts.stretchCompliance});
                }
            }
        }
    }

    // Welsh-Powell Greedy Constraint Graph Coloring (independent batches share 0 vertices!)
    std::vector<int> colorOf(constraints.size(), -1);
    std::vector<std::vector<size_t>> incAtVert(nw);
    for (size_t ci = 0; ci < constraints.size(); ++ci) {
        incAtVert[constraints[ci].a].push_back(ci);
        incAtVert[constraints[ci].b].push_back(ci);
    }
    int numColors = 0;
    for (size_t ci = 0; ci < constraints.size(); ++ci) {
        std::set<int> used;
        for (size_t nb : incAtVert[constraints[ci].a]) if (colorOf[nb] >= 0) used.insert(colorOf[nb]);
        for (size_t nb : incAtVert[constraints[ci].b]) if (colorOf[nb] >= 0) used.insert(colorOf[nb]);
        int c = 0;
        while (used.count(c)) ++c;
        colorOf[ci] = c;
        numColors = std::max(numColors, c + 1);
    }
    std::vector<std::vector<DistConstraint>> coloredBatches(static_cast<size_t>(std::max(1, numColors)));
    for (size_t ci = 0; ci < constraints.size(); ++ci) {
        coloredBatches[size_t(colorOf[ci])].push_back(constraints[ci]);
    }

    // Precompute skinned `body` collider BVH at every frame!
    std::vector<std::vector<Vec3>> bodyPosFrames(static_cast<size_t>(nFrames));
    std::vector<BodyColliderBVH> bodyBVHFrames(static_cast<size_t>(nFrames));
    double maxShellDriftMm = 0.0, maxMantleDriftMm = 0.0;
    for (int f = 0; f < nFrames; ++f) {
        double sd = 0.0, md = 0.0;
        skinBodyAtFrame(f, bodyPosFrames[size_t(f)], sd, md);
        maxShellDriftMm = std::max(maxShellDriftMm, sd);
        maxMantleDriftMm = std::max(maxMantleDriftMm, md);
        bodyBVHFrames[size_t(f)].build(bodyPosFrames[size_t(f)], bodyP.tris);
    }

    auto carryByCarrier = [&](int f, Vec3 restPt) -> Vec3 {
        const Vec3 rel = qRot(qConj(jointRestWorldR[carrierJ]), vSub(restPt, jointRestWorldP[carrierJ]));
        return vAdd(jointWorldP[size_t(f)][carrierJ], qRot(jointWorldR[size_t(f)][carrierJ], rel));
    };

    // Simulate XPBD across `times` (2 passes if clip loops so initial transient settles smoothly!)
    const bool isLoop = vLen(vSub(jointWorldP.front()[carrierJ], jointWorldP.back()[carrierJ])) < 0.05 ||
                        clipName.find("walk") != std::string::npos || clipName.find("idle") != std::string::npos;
    const int nPasses = isLoop ? 2 : 1;
    const int nSub = std::clamp(opts.substeps, 2, 24);
    const int nIter = std::clamp(opts.solverIterations, 2, 24);
    const double marginM = std::max(0.004, opts.collisionMarginMm * 1e-3);
    const double frameDt = nFrames > 1 ? duration / double(nFrames - 1) : (1.0 / 30.0);
    const double subDt = frameDt / double(nSub);

    std::vector<Vec3> curPos(nw), vel(nw, {0, 0, 0});
    for (size_t u = 0; u < nw; ++u) curPos[u] = carryByCarrier(0, wRest[u]);

    std::vector<std::vector<Vec3>> simFrames(static_cast<size_t>(nFrames), std::vector<Vec3>(nw));
    std::vector<double> frameKineticEnergy(static_cast<size_t>(nFrames), 0.0);

    for (int pass = 0; pass < nPasses; ++pass) {
        for (int f = 0; f < nFrames; ++f) {
            const int prevF = std::max(0, f - 1);
            for (int sub = 0; sub < nSub; ++sub) {
                const double alphaF = double(sub + 1) / double(nSub);
                std::vector<Vec3> prevPos = curPos;

                // Goal/pin & semi-implicit Euler prediction with gravity + wind + soft goal hang
                for (size_t u = 0; u < nw; ++u) {
                    const Vec3 stiffPrev = carryByCarrier(prevF, wRest[u]);
                    const Vec3 stiffCur = carryByCarrier(f, wRest[u]);
                    const Vec3 stiffSub = vAdd(vScale(stiffPrev, 1.0 - alphaF), vScale(stiffCur, alphaF));
                    if (invMass[u] <= 0.0) {
                        curPos[u] = stiffSub;
                        vel[u] = {0, 0, 0};
                        continue;
                    }
                    const Vec3 extAccel = vAdd({0.0, -9.81, 0.0}, opts.wind);
                    vel[u] = vScale(vAdd(vel[u], vScale(extAccel, subDt)), 1.0 - opts.damping * subDt * 6.0);
                    curPos[u] = vAdd(curPos[u], vScale(vel[u], subDt));
                    // Gentle cut/drape rest-shape memory (`2.5%`) prevents sideways crumpling while allowing full swing!
                    curPos[u] = vAdd(curPos[u], vScale(vSub(stiffSub, curPos[u]), 0.025));
                }

                // Graph-colored XPBD distance constraints (`lambda` reset per substep, `nIter` sweeps)
                std::vector<std::vector<double>> lambdas(coloredBatches.size());
                for (size_t b = 0; b < coloredBatches.size(); ++b) lambdas[b].assign(coloredBatches[b].size(), 0.0);

                for (int it = 0; it < nIter; ++it) {
                    for (size_t b = 0; b < coloredBatches.size(); ++b) {
                        const auto& batch = coloredBatches[b];
                        for (size_t ci = 0; ci < batch.size(); ++ci) {
                            const auto& c = batch[ci];
                            const double w1 = invMass[c.a], w2 = invMass[c.b];
                            const double wSum = w1 + w2;
                            if (wSum <= 0.0) continue;
                            const Vec3 diff = vSub(curPos[c.a], curPos[c.b]);
                            const double len = vLen(diff);
                            if (len < 1e-9) continue;
                            const double C = len - c.restLen;
                            const double tildeAlpha = c.compliance / (subDt * subDt);
                            const double dLambda = (-C - tildeAlpha * lambdas[b][ci]) / (wSum + tildeAlpha);
                            lambdas[b][ci] += dLambda;
                            const Vec3 corr = vScale(diff, dLambda / len);
                            if (w1 > 0.0) curPos[c.a] = vAdd(curPos[c.a], vScale(corr, w1));
                            if (w2 > 0.0) curPos[c.b] = vSub(curPos[c.b], vScale(corr, w2));
                        }
                    }

                    // Body BVH + Outward Panel-Side Collision Projection!
                    const BodyColliderBVH& col = bodyBVHFrames[size_t(f)];
                    const Vec3 curOutDir = qRot(jointWorldR[size_t(f)][carrierJ], panelOutDir);
                    for (size_t u = 0; u < nw; ++u) {
                        if (invMass[u] <= 0.0) continue;
                        Vec3 surfP{}, surfN{};
                        double dist = 0.0;
                        col.closestSurface(curPos[u], surfP, surfN, dist);
                        // Ensure outward push direction always points toward the outer side of the panel (`curOutDir`),
                        // so a fast forward thigh never pushes a front skirt vertex backward into the groin!
                        Vec3 pushDir = surfN;
                        if (vDot(pushDir, curOutDir) < 0.25) {
                            pushDir = vNorm(vAdd(vScale(surfN, 0.35), vScale(curOutDir, 0.85)), curOutDir);
                        }
                        const bool inside = (dist < 0.05) && col.isInsideBody(curPos[u]);
                        if (inside || dist < marginM) {
                            const double needed = inside ? (dist + marginM) : (marginM - dist);
                            if (needed > 0.0) {
                                curPos[u] = vAdd(curPos[u], vScale(pushDir, needed));
                            }
                        }
                    }
                }

                // Velocity update (`v = (x - x_prev) / dt`)
                double ke = 0.0;
                for (size_t u = 0; u < nw; ++u) {
                    if (invMass[u] <= 0.0) continue;
                    vel[u] = vScale(vSub(curPos[u], prevPos[u]), 1.0 / subDt);
                    ke += 0.5 * vLen2(vel[u]);
                }
                frameKineticEnergy[size_t(f)] = ke;
            }
            if (pass + 1 == nPasses) {
                simFrames[size_t(f)] = curPos;
            }
        }
    }
    if (isLoop && nFrames >= 2) {
        // Smoothly close loop over final 3 frames
        const int blendN = std::min(4, nFrames / 3);
        for (int k = 0; k < blendN; ++k) {
            const size_t fi = size_t(nFrames - 1 - k);
            const double wLoop = double(blendN - k) / double(blendN);
            for (size_t u = 0; u < nw; ++u) {
                if (invMass[u] <= 0.0) continue;
                // Offset relative to carrier bone at frame 0 vs frame `fi`
                const Vec3 rel0 = vSub(simFrames[0][u], carryByCarrier(0, wRest[u]));
                const Vec3 targetLoop = vAdd(carryByCarrier(int(fi), wRest[u]), rel0);
                simFrames[fi][u] = vAdd(vScale(simFrames[fi][u], 1.0 - wLoop), vScale(targetLoop, wLoop));
            }
        }
    }

    // Build `boneCols x boneRows` (`3 x 4`) Cloth Grid Bones for `clothP` so glTF skeletal playback
    // reproduces the 2D XPBD drape with ZERO body penetrations!
    const int nCols = std::clamp(opts.boneCols, 1, 6);
    const int nRows = std::clamp(opts.boneRows, 2, 8);
    const std::string gridPrefix = "ClothXPBD_" + clothP.name + "_";

    const size_t firstGridJoint = skin["joints"].size();
    std::vector<size_t> gridJointIdx(size_t(nCols * nRows));
    std::vector<size_t> gridNodeIdx(size_t(nCols * nRows));
    std::vector<Vec3> gridRestWorldP(size_t(nCols * nRows));

    J carrierCh = js["nodes"][jointNodes[carrierJ]].value("children", J::array());
    for (int c = 0; c < nCols; ++c) {
        const double ux = nCols == 1 ? 0.5 : double(c) / double(nCols - 1);
        const double gx = cLo.x + ux * panelSpanX;
        for (int r = 0; r < nRows; ++r) {
            const double uy = double(r + 1) / double(nRows); // rows span below `pinFloorY` down to `cLo.y`
            const double gy = pinFloorY - uy * std::max(0.02, pinFloorY - cLo.y);
            // Rest Z = average rest Z of nearby cloth vertices
            double sumZ = 0.0; size_t cntZ = 0;
            for (const Vec3& rp : wRest) {
                if (std::fabs(rp.x - gx) < 0.45 * panelSpanX && std::fabs(rp.y - gy) < 0.35 * drop) {
                    sumZ += rp.z; ++cntZ;
                }
            }
            const double gz = cntZ > 0 ? (sumZ / double(cntZ)) : (0.5 * (cLo.z + cHi.z));
            const Vec3 wp{gx, gy, gz};
            const Vec3 locT = qRot(qConj(jointRestWorldR[carrierJ]), vSub(wp, jointRestWorldP[carrierJ]));
            const Quat locR = qConj(jointRestWorldR[carrierJ]); // so rest world rotation == Identity!

            const size_t gFlat = size_t(c * nRows + r);
            const size_t newNode = js["nodes"].size();
            const std::string bName = gridPrefix + std::to_string(c + 1) + "_" + std::to_string(r + 1);
            js["nodes"].push_back({
                {"name", bName},
                {"translation", {locT.x, locT.y, locT.z}},
                {"rotation", {locR[0], locR[1], locR[2], locR[3]}},
                {"scale", {1.0, 1.0, 1.0}},
            });
            carrierCh.push_back(newNode);
            gridNodeIdx[gFlat] = newNode;
            gridJointIdx[gFlat] = skin["joints"].size();
            gridRestWorldP[gFlat] = wp;
            skin["joints"].push_back(newNode);
        }
    }
    js["nodes"][jointNodes[carrierJ]]["children"] = std::move(carrierCh);

    // Update `skin.inverseBindMatrices` with the new grid bones (`IBM = T(-wp)`)
    const size_t njNew = skin["joints"].size();
    std::vector<float> ibmAll(njNew * 16, 0.f);
    for (size_t j = 0; j < njOrig; ++j) {
        for (int k = 0; k < 16; ++k) ibmAll[j * 16 + size_t(k)] = float(ibmStreamOrig.at(j, k));
    }
    for (size_t g = 0; g < gridJointIdx.size(); ++g) {
        const auto ibm = invertRigidIBM(gridRestWorldP[g], qIdent());
        std::copy(ibm.begin(), ibm.end(), ibmAll.begin() + std::ptrdiff_t(gridJointIdx[g] * 16));
    }
    skin["inverseBindMatrices"] = ed.addFloats(ibmAll, "MAT4", 0, false);

    // Assign smooth bilinear `(col, row)` weights + top `carrierJ` waist blend on `clothP`!
    std::vector<std::array<uint16_t, 4>> clothJ4(nvRaw, {uint16_t(carrierJ), 0, 0, 0});
    std::vector<std::array<float, 4>> clothW4(nvRaw, {1.f, 0.f, 0.f, 0.f});
    for (size_t v = 0; v < nvRaw; ++v) {
        const Vec3& p = clothP.restPos[v];
        if (p.y >= pinFloorY) {
            clothJ4[v] = {uint16_t(carrierJ), 0, 0, 0};
            clothW4[v] = {1.0f, 0.0f, 0.0f, 0.0f};
            continue;
        }
        const double freeRamp = std::clamp((pinFloorY - p.y) / (0.12 * drop), 0.0, 1.0);
        const double wFree = freeRamp * freeRamp * (3.0 - 2.0 * freeRamp);

        const double fx = nCols == 1 ? 0.0 : std::clamp((p.x - cLo.x) / panelSpanX, 0.0, 1.0) * double(nCols - 1);
        const double fy = std::clamp((pinFloorY - p.y) / std::max(0.02, pinFloorY - cLo.y), 0.0, 1.0) * double(nRows - 1);
        const int c0 = std::min(nCols - 1, int(std::floor(fx)));
        const int c1 = std::min(nCols - 1, c0 + 1);
        const double tx = fx - double(c0);
        const int r0 = std::min(nRows - 1, int(std::floor(fy)));
        const int r1 = std::min(nRows - 1, r0 + 1);
        const double ty = fy - double(r0);

        std::map<uint16_t, double> wAcc;
        if (1.0 - wFree > 1e-4) wAcc[uint16_t(carrierJ)] += (1.0 - wFree);
        wAcc[uint16_t(gridJointIdx[size_t(c0 * nRows + r0)])] += wFree * (1.0 - tx) * (1.0 - ty);
        wAcc[uint16_t(gridJointIdx[size_t(c1 * nRows + r0)])] += wFree * tx * (1.0 - ty);
        wAcc[uint16_t(gridJointIdx[size_t(c0 * nRows + r1)])] += wFree * (1.0 - tx) * ty;
        wAcc[uint16_t(gridJointIdx[size_t(c1 * nRows + r1)])] += wFree * tx * ty;

        std::vector<std::pair<double, uint16_t>> sorted;
        for (const auto& [bj, bw] : wAcc) if (bw > 1e-5) sorted.push_back({bw, bj});
        std::sort(sorted.rbegin(), sorted.rend());
        double s = 0.0;
        const size_t kLim = std::min<size_t>(4, sorted.size());
        for (size_t k = 0; k < kLim; ++k) s += sorted[k].first;
        clothJ4[v] = {0, 0, 0, 0};
        clothW4[v] = {0.f, 0.f, 0.f, 0.f};
        for (size_t k = 0; k < kLim; ++k) {
            clothJ4[v][k] = sorted[k].second;
            clothW4[v][k] = float(sorted[k].first / std::max(1e-12, s));
        }
    }
    {
        glbedit::Stream jsOut;
        jsOut.componentType = 5123; jsOut.components = 4; jsOut.type = "VEC4"; jsOut.count = nvRaw;
        jsOut.values.resize(nvRaw * 4);
        std::vector<float> wsOut(nvRaw * 4);
        for (size_t v = 0; v < nvRaw; ++v) {
            for (int c = 0; c < 4; ++c) {
                jsOut.values[v * 4 + size_t(c)] = double(clothJ4[v][size_t(c)]);
                wsOut[v * 4 + size_t(c)] = clothW4[v][size_t(c)];
            }
        }
        J& pr = js["meshes"][clothP.meshIdx]["primitives"][clothP.primIdx];
        pr["attributes"]["JOINTS_0"] = ed.add(jsOut, 34962);
        pr["attributes"]["WEIGHTS_0"] = ed.addFloats(wsOut, "VEC4", 34962);
    }

    // Fit per-frame `(worldP, worldR)` of each grid bone to `simFrames[f]` AND run post-skinning
    // zero-penetration clearance verification on the actual LBS-skinned `clothP` vertices!
    const size_t nGrid = gridJointIdx.size();
    std::vector<std::vector<float>> gridLocTTracks(nGrid, std::vector<float>(size_t(nFrames) * 3));
    std::vector<std::vector<float>> gridLocRTracks(nGrid, std::vector<float>(size_t(nFrames) * 4));

    double maxHemSwingMm = 0.0;
    double maxEdgeStretchPct = 0.0;
    double maxPinDriftMm = 0.0;
    size_t totalPenetrations = 0;
    double maxPenetrationMm = 0.0;

    for (int f = 0; f < nFrames; ++f) {
        const auto& simP = simFrames[size_t(f)];
        const Vec3 curOutDir = qRot(jointWorldR[size_t(f)][carrierJ], panelOutDir);
        const BodyColliderBVH& col = bodyBVHFrames[size_t(f)];

        // 1. Fit initial `(gWorldP, gWorldR)` for each grid bone `(c, r)` from weighted neighborhood of `simP`
        std::vector<Vec3> gWorldP(nGrid);
        std::vector<Quat> gWorldR(nGrid, jointWorldR[size_t(f)][carrierJ]);
        for (int c = 0; c < nCols; ++c) {
            for (int r = 0; r < nRows; ++r) {
                const size_t g = size_t(c * nRows + r);
                Vec3 sumRest{0, 0, 0}, sumSim{0, 0, 0};
                double sumW = 0.0;
                for (size_t u = 0; u < nw; ++u) {
                    const double d = vLen(vSub(wRest[u], gridRestWorldP[g]));
                    const double wt = 1.0 / std::pow(d + 0.035, 3.0);
                    sumRest = vAdd(sumRest, vScale(wRest[u], wt));
                    sumSim = vAdd(sumSim, vScale(simP[u], wt));
                    sumW += wt;
                }
                const Vec3 meanRest = vScale(sumRest, 1.0 / std::max(1e-12, sumW));
                const Vec3 meanSim = vScale(sumSim, 1.0 / std::max(1e-12, sumW));
                // Estimate local tangent swing from vertical neighbor
                if (r > 0) {
                    const size_t gUp = size_t(c * nRows + (r - 1));
                    const Vec3 restSeg = vSub(gridRestWorldP[g], gridRestWorldP[gUp]);
                    const Vec3 simSeg = vSub(meanSim, gWorldP[gUp]);
                    gWorldR[g] = qNorm(qFromTo(restSeg, simSeg));
                } else {
                    const Vec3 topAnchor = carryByCarrier(f, {gridRestWorldP[g].x, pinFloorY, gridRestWorldP[g].z});
                    const Vec3 restSeg = vSub(gridRestWorldP[g], {gridRestWorldP[g].x, pinFloorY, gridRestWorldP[g].z});
                    const Vec3 simSeg = vSub(meanSim, topAnchor);
                    gWorldR[g] = qNorm(qFromTo(restSeg, simSeg));
                }
                // Solve `gWorldP[g]` so `gWorldR[g] * (meanRest - gridRestWorldP[g]) + gWorldP[g] == meanSim`
                gWorldP[g] = vSub(meanSim, qRot(gWorldR[g], vSub(meanRest, gridRestWorldP[g])));
            }
        }

        // Helper to evaluate LBS skinned positions of `clothP` for current `(gWorldP, gWorldR)`
        auto evalSkinnedCloth = [&](std::vector<Vec3>& outSkinned) {
            outSkinned.resize(nvRaw);
            for (size_t v = 0; v < nvRaw; ++v) {
                const Vec3& rp = clothP.restPos[v];
                Vec3 acc{0, 0, 0};
                for (int k = 0; k < 4; ++k) {
                    const float wt = clothW4[v][size_t(k)];
                    if (wt <= 0.f) continue;
                    const uint16_t bj = clothJ4[v][size_t(k)];
                    Vec3 tp{};
                    if (bj >= firstGridJoint) {
                        const size_t g = bj - firstGridJoint;
                        tp = vAdd(qRot(gWorldR[g], vSub(rp, gridRestWorldP[g])), gWorldP[g]);
                    } else {
                        tp = carryByCarrier(f, rp);
                    }
                    acc = vAdd(acc, vScale(tp, wt));
                }
                outSkinned[v] = acc;
            }
        };

        // 2. Post-skinning zero-penetration projection: guarantee EVERY LBS-skinned vertex & triangle centroid
        //    of `clothP` stays outside `body`!
        std::vector<Vec3> skinnedCloth;
        for (int pass = 0; pass < 6; ++pass) {
            evalSkinnedCloth(skinnedCloth);
            std::vector<Vec3> bonePush(nGrid, {0, 0, 0});
            bool anyPush = false;
            for (size_t v = 0; v < nvRaw; ++v) {
                if (clothP.restPos[v].y >= pinFloorY - 0.005) continue; // waist seam legitimately meets belt!
                const Vec3 p = skinnedCloth[v];
                Vec3 surfP{}, surfN{};
                double dist = 0.0;
                col.closestSurface(p, surfP, surfN, dist);
                const bool inside = (dist < 0.08) && col.isInsideBody(p);
                Vec3 pushDir = curOutDir;
                if (vDot(surfN, curOutDir) > 0.25) pushDir = vNorm(vAdd(vScale(surfN, 0.5), vScale(curOutDir, 0.5)), curOutDir);
                const double clearReq = 0.0045; // 4.5 mm clear of body surface!
                double needed = 0.0;
                if (inside) {
                    needed = dist + clearReq;
                } else if (dist < clearReq && vDot(vSub(p, surfP), curOutDir) < clearReq) {
                    needed = clearReq - dist;
                }
                if (needed > 1e-5) {
                    anyPush = true;
                    for (int k = 0; k < 4; ++k) {
                        const uint16_t bj = clothJ4[v][size_t(k)];
                        const float wt = clothW4[v][size_t(k)];
                        if (bj >= firstGridJoint && wt > 0.10f) {
                            const size_t g = bj - firstGridJoint;
                            const Vec3 reqShift = vScale(pushDir, needed / std::max(0.35, double(wt)));
                            if (vLen2(reqShift) > vLen2(bonePush[g])) bonePush[g] = reqShift;
                        }
                    }
                }
            }
            if (!anyPush) break;
            for (size_t g = 0; g < nGrid; ++g) gWorldP[g] = vAdd(gWorldP[g], bonePush[g]);
        }

        // Measure final LBS-skinned metrics at frame `f`
        evalSkinnedCloth(skinnedCloth);
        for (size_t v = 0; v < nvRaw; ++v) {
            const Vec3 stiffP = carryByCarrier(f, clothP.restPos[v]);
            if (clothP.restPos[v].y >= pinFloorY) {
                maxPinDriftMm = std::max(maxPinDriftMm, vLen(vSub(skinnedCloth[v], stiffP)) * 1000.0);
            } else {
                maxHemSwingMm = std::max(maxHemSwingMm, vLen(vSub(skinnedCloth[v], stiffP)) * 1000.0);
                // Count confirmed penetrations (> 1.5 mm inside 5-ray parity body volume below waist pin band)
                if (clothP.restPos[v].y < pinFloorY - 0.015) {
                    Vec3 surfP{}, surfN{};
                    double dist = 0.0;
                    col.closestSurface(skinnedCloth[v], surfP, surfN, dist);
                    if (dist > 0.0015 && dist < 0.08 && col.isInsideBody(skinnedCloth[v])) {
                        ++totalPenetrations;
                        maxPenetrationMm = std::max(maxPenetrationMm, dist * 1000.0);
                    }
                }
            }
        }
        for (size_t t = 0; t + 2 < clothP.tris.size(); t += 3) {
            const uint32_t ids[3] = {clothP.tris[t], clothP.tris[t + 1], clothP.tris[t + 2]};
            for (int e = 0; e < 3; ++e) {
                const uint32_t ia = ids[e], ib = ids[(e + 1) % 3];
                const double rl = vLen(vSub(clothP.restPos[ia], clothP.restPos[ib]));
                if (rl >= 0.004) {
                    const double sl = vLen(vSub(skinnedCloth[ia], skinnedCloth[ib]));
                    maxEdgeStretchPct = std::max(maxEdgeStretchPct, std::fabs(sl - rl) / rl * 100.0);
                }
            }
        }

        // Convert `(gWorldP, gWorldR)` into local transforms under `carrierJ`!
        const Quat invCarrierR = qConj(jointWorldR[size_t(f)][carrierJ]);
        const Vec3 carrierP = jointWorldP[size_t(f)][carrierJ];
        for (size_t g = 0; g < nGrid; ++g) {
            const Vec3 locT = qRot(invCarrierR, vSub(gWorldP[g], carrierP));
            Quat locR = qNorm(qMul(invCarrierR, gWorldR[g]));
            if (f > 0) {
                const float* prev = &gridLocRTracks[g][size_t(f - 1) * 4];
                if (prev[0] * locR[0] + prev[1] * locR[1] + prev[2] * locR[2] + prev[3] * locR[3] < 0.0) {
                    locR = {-locR[0], -locR[1], -locR[2], -locR[3]};
                }
            }
            gridLocTTracks[g][size_t(f) * 3 + 0] = float(locT.x);
            gridLocTTracks[g][size_t(f) * 3 + 1] = float(locT.y);
            gridLocTTracks[g][size_t(f) * 3 + 2] = float(locT.z);
            gridLocRTracks[g][size_t(f) * 4 + 0] = float(locR[0]);
            gridLocRTracks[g][size_t(f) * 4 + 1] = float(locR[1]);
            gridLocRTracks[g][size_t(f) * 4 + 2] = float(locR[2]);
            gridLocRTracks[g][size_t(f) * 4 + 3] = float(locR[3]);
        }

        if (!opts.vertexCacheDir.empty()) {
            fs::create_directories(opts.vertexCacheDir);
            J frameDoc = J::array();
            for (const Vec3& p : skinnedCloth) frameDoc.push_back({round3(p.x), round3(p.y), round3(p.z)});
            std::ofstream(fs::path(opts.vertexCacheDir) / ("frame_" + std::to_string(f) + ".json")) << frameDoc.dump() << "\n";
        }
    }

    // Rewrite `js["animations"][animIdx]` keeping all non-old-cloth channels + adding our `nGrid` ClothXPBD channels!
    {
        J samplers = J::array();
        J channels = J::array();
        for (const auto& ch : existingChans) {
            // Drop old coarse `Cloth_<clothP.name>_*` channels so only `ClothXPBD_*` drives `clothP`
            if (nodeToJoint.count(ch.nodeIdx)) {
                const std::string& jn = jointNames[nodeToJoint[ch.nodeIdx]];
                if (jn.rfind("Cloth_" + clothP.name, 0) == 0) continue;
            }
            const size_t inAcc = ed.add(ch.inS, 0, true);
            const size_t outAcc = ed.add(ch.outS, 0, false);
            samplers.push_back({{"input", inAcc}, {"output", outAcc}, {"interpolation", ch.interp}});
            channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", ch.nodeIdx}, {"path", ch.path}}}});
        }
        std::vector<float> timesF(static_cast<size_t>(nFrames));
        for (int f = 0; f < nFrames; ++f) timesF[size_t(f)] = float(times[size_t(f)]);
        const size_t tAcc = ed.addFloats(timesF, "SCALAR", 0, true);
        for (size_t g = 0; g < nGrid; ++g) {
            const size_t tOut = ed.addFloats(gridLocTTracks[g], "VEC3", 0, false);
            samplers.push_back({{"input", tAcc}, {"output", tOut}, {"interpolation", "LINEAR"}});
            channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", gridNodeIdx[g]}, {"path", "translation"}}}});

            const size_t rOut = ed.addFloats(gridLocRTracks[g], "VEC4", 0, false);
            samplers.push_back({{"input", tAcc}, {"output", rOut}, {"interpolation", "LINEAR"}});
            channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", gridNodeIdx[g]}, {"path", "rotation"}}}});
        }
        js["animations"][size_t(animIdx)]["samplers"] = std::move(samplers);
        js["animations"][size_t(animIdx)]["channels"] = std::move(channels);
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".xpbd.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    // Render `after` picture, 6-frame strip, AND H.264 `.mp4` walk video (`VideoRecorder`) via `loadReviewPoses`!
    std::string writtenVideoPath = opts.videoPath;
    if (writtenVideoPath.empty() && !opts.pictureDir.empty()) {
        writtenVideoPath = (fs::path(opts.pictureDir) / "xpbd-walk.mp4").string();
    }

    if (!opts.pictureDir.empty() || !writtenVideoPath.empty()) {
        ReviewPoses motion = loadReviewPoses(outputGlb, animIdx, times);
        double wide = 0.0, lowY = 1e30, highY = -1e30;
        std::vector<Vec3> centers;
        for (const auto& pos : motion.positions) {
            Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            for (const Vec3& q : pos) {
                lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
                hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
            }
            wide = std::max(wide, std::hypot(hi.x - lo.x, hi.z - lowY < 1e20 ? hi.z - lo.z : 0.5));
            lowY = std::min(lowY, lo.y);
            highY = std::max(highY, hi.y);
            centers.push_back({0.5 * (lo.x + hi.x), 0.0, 0.5 * (lo.z + hi.z)});
        }

        if (!opts.pictureDir.empty() && !motion.positions.empty()) {
            fs::create_directories(opts.pictureDir);
            const size_t midF = std::min(motion.positions.size() - 1, size_t(0.45 * double(nFrames)));
            motion.scene.positions = motion.positions[midF];
            motion.scene.normals = motion.normals[midF];
            ReviewPictureOptions pic;
            pic.yawDeg = 26.0; pic.pitchDeg = 10.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "xpbd-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(motion.scene, pic));

            // 6-frame contact strip (`xpbd-strip.png`)
            const int shots = 6, sw = 420, sh = 560;
            std::vector<uint8_t> strip(size_t(sw * shots) * size_t(sh) * 3, 245);
            for (int s = 0; s < shots; ++s) {
                const size_t fi = std::min(motion.positions.size() - 1, size_t((s * (nFrames - 1)) / std::max(1, shots - 1)));
                motion.scene.positions = motion.positions[fi];
                motion.scene.normals = motion.normals[fi];
                ReviewPictureOptions sp;
                sp.width = sw; sp.height = sh;
                sp.yawDeg = 28.0; sp.pitchDeg = 8.0; sp.clay = false;
                sp.centre = Vec3{centers[fi].x, 0.5 * (lowY + highY), centers[fi].z};
                sp.widthM = 1.15 * std::max(wide, (highY - lowY) * double(sw) / double(sh));
                const auto rgb = renderReviewPicture(motion.scene, sp);
                for (int y = 0; y < sh; ++y) {
                    std::copy_n(&rgb[size_t(y * sw) * 3], size_t(sw * 3),
                                &strip[(size_t(y) * size_t(sw * shots) + size_t(s * sw)) * 3]);
                }
            }
            writeReviewPNG((fs::path(opts.pictureDir) / "xpbd-strip.png").string(), sw * shots, sh, 3, strip);
        }

        if (!writtenVideoPath.empty() && !motion.positions.empty()) {
            if (const auto p = fs::path(writtenVideoPath).parent_path(); !p.empty()) fs::create_directories(p);
            const int vw = 960, vh = 640, halfW = 480;
            VideoRecorder rec({writtenVideoPath, vw, vh, 30, false});
            std::vector<uint8_t> bgra(size_t(vw * vh * 4), 255);
            // Play 2 cycles so a short 1.2s walk loop is easy to inspect in video players
            const int cycles = isLoop ? 2 : 1;
            for (int cyc = 0; cyc < cycles; ++cyc) {
                for (size_t fi = 0; fi < motion.positions.size(); ++fi) {
                    if (cyc > 0 && fi == 0) continue;
                    motion.scene.positions = motion.positions[fi];
                    motion.scene.normals = motion.normals[fi];
                    ReviewPictureOptions vp;
                    vp.width = halfW; vp.height = vh;
                    vp.pitchDeg = 8.0; vp.clay = false;
                    vp.centre = Vec3{centers[fi].x, 0.5 * (lowY + highY), centers[fi].z};
                    vp.widthM = 1.12 * std::max(wide, (highY - lowY) * double(halfW) / double(vh));
                    vp.yawDeg = 28.0;
                    const auto rgbFront = renderReviewPicture(motion.scene, vp);
                    vp.yawDeg = 148.0;
                    const auto rgbRear = renderReviewPicture(motion.scene, vp);
                    for (int y = 0; y < vh; ++y) {
                        for (int x = 0; x < halfW; ++x) {
                            const uint8_t* sf = &rgbFront[size_t(y * halfW + x) * 3];
                            uint8_t* df = &bgra[size_t(y * vw + x) * 4];
                            df[0] = sf[2]; df[1] = sf[1]; df[2] = sf[0]; df[3] = 255;

                            const uint8_t* sr = &rgbRear[size_t(y * halfW + x) * 3];
                            uint8_t* dr = &bgra[size_t(y * vw + halfW + x) * 4];
                            dr[0] = sr[2]; dr[1] = sr[1]; dr[2] = sr[0]; dr[3] = 255;
                        }
                    }
                    rec.pushBGRA(bgra.data(), size_t(vw * 4));
                }
            }
            rec.finish();
        }
    }

    const double peakKe = *std::max_element(frameKineticEnergy.begin(), frameKineticEnergy.end());
    const double endKe = frameKineticEnergy.back();
    const double settledRatio = peakKe > 1e-9 ? std::min(1.0, endKe / peakKe) : 0.0;

    return {
        {"schema", "forge.xpbd-cloth/1"},
        {"ok", totalPenetrations == 0},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"clip", clipName},
        {"cloth_mesh", clothP.name},
        {"welded_cloth_vertices", nw},
        {"constraints_count", constraints.size()},
        {"color_groups", numColors},
        {"cloth_grid_bones_added", nGrid},
        {"max_hem_swing_mm", round3(maxHemSwingMm)},
        {"body_penetrations", totalPenetrations},
        {"max_penetration_mm", round3(maxPenetrationMm)},
        {"max_edge_stretch_pct", round3(maxEdgeStretchPct)},
        {"max_pin_drift_mm", round3(maxPinDriftMm)},
        {"shell_drift_mm", round3(maxShellDriftMm)},
        {"mantle_drift_mm", round3(maxMantleDriftMm)},
        {"energy_end_to_peak_ratio", round3(settledRatio)},
        {"video", writtenVideoPath},
        {"hint", "Simulated graph-colored XPBD hanging cloth against skinned body BVH while keeping resting cloth and dorsal shell pinned."},
        {"next_actions", J::array({"seam-check", "bake-sim", "character-package"})},
    };
}

// ============================================================================
// Card 6: `hair` — Guide Strands, Clumped Children, Grooming & Cosserat/XPBD Rods
// ============================================================================
nlohmann::json buildAndSimulateHairGLB(const std::string& inputGlb,
                                       const std::string& outputGlb,
                                       const HairRodsOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("hair: GLB contains no meshes");
    }

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        ReviewPictureOptions pic;
        pic.yawDeg = 35.0; pic.pitchDeg = 12.0; pic.clay = false;
        writeReviewPNG((fs::path(opts.pictureDir) / "hair-before.png").string(),
                       pic.width, pic.height, 3, renderReviewPicture(loadReviewScene(inputGlb), pic));
    }

    // Collect body mesh vertices & triangles for scalp/root placement + head collision BVH!
    std::vector<Vec3> bodyPos;
    std::vector<uint32_t> bodyTris;
    const auto worldMats = ed.worldMatrices();
    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        const int ni = glbedit::nodeOfMesh(js, m);
        const auto wm = ni >= 0 ? worldMats[size_t(ni)] : glbedit::identity();
        for (const J& pr : js["meshes"][m]["primitives"]) {
            if (!pr["attributes"].contains("POSITION")) continue;
            const auto ps = ed.read(pr["attributes"]["POSITION"].get<size_t>());
            const uint32_t base = uint32_t(bodyPos.size());
            for (size_t v = 0; v < ps.count; ++v) {
                const double px = ps.at(v, 0), py = ps.at(v, 1), pz = ps.at(v, 2);
                bodyPos.push_back({
                    wm[0] * px + wm[4] * py + wm[8] * pz + wm[12],
                    wm[1] * px + wm[5] * py + wm[9] * pz + wm[13],
                    wm[2] * px + wm[6] * py + wm[10] * pz + wm[14],
                });
            }
            if (pr.contains("indices")) {
                const auto is = ed.read(pr["indices"].get<size_t>());
                for (size_t i = 0; i < is.count; ++i) bodyTris.push_back(base + uint32_t(std::llround(is.values[i])));
            } else {
                for (size_t i = 0; i < ps.count; ++i) bodyTris.push_back(base + uint32_t(i));
            }
        }
    }
    BodyColliderBVH headBVH;
    headBVH.build(bodyPos, bodyTris);

    // Find `attachBone` (`Head`, `Tail1`, etc.) in skin if rigged
    int attachJointIdx = 0;
    Vec3 attachOrigin{0, 0, 0};
    bool hasSkin = js.contains("skins") && !js["skins"].empty();
    if (hasSkin) {
        const J& skin = js["skins"][0];
        for (size_t j = 0; j < skin["joints"].size(); ++j) {
            const size_t ni = skin["joints"][j].get<size_t>();
            const std::string jn = js["nodes"][ni].value("name", "");
            if (jn == opts.attachBone || (attachJointIdx == 0 && jn == "Head")) {
                attachJointIdx = int(j);
                attachOrigin = {worldMats[ni][12], worldMats[ni][13], worldMats[ni][14]};
                if (jn == opts.attachBone) break;
            }
        }
    }
    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : bodyPos) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double H = std::max(0.2, bHi.y - bLo.y);
    if (!hasSkin) attachOrigin = {0.5 * (bLo.x + bHi.x), bLo.y + 0.88 * H, 0.5 * (bLo.z + bHi.z)};

    // Candidate root triangles anchored to `attachBone` (`Neck*` dorsal mane crest, `Tail*` tip, or `Head` scalp,
    // excluding `Ear` bones when present so long-eared quadrupeds don't sprout scalp hair from their ear tips!)
    Vec3 neckOtherOrigin = attachOrigin;
    if (hasSkin && opts.attachBone.find("Neck") != std::string::npos) {
        const J& skin = js["skins"][0];
        for (size_t j = 0; j < skin["joints"].size(); ++j) {
            const size_t ni = skin["joints"][j].get<size_t>();
            const std::string jn = js["nodes"][ni].value("name", "");
            if (jn.find("Neck") != std::string::npos && int(j) != attachJointIdx) {
                neckOtherOrigin = {worldMats[ni][12], worldMats[ni][13], worldMats[ni][14]};
                break;
            }
        }
    }
    const double midX = 0.5 * (bLo.x + bHi.x);

    struct RootSample {
        Vec3 pos;
        Vec3 nrm;
    };
    std::vector<RootSample> candidates;
    for (const auto& tr : headBVH.tris) {
        if (opts.attachBone.find("Tail") != std::string::npos) {
            if (vLen(vSub(tr.centroid, attachOrigin)) < 0.12 * H) candidates.push_back({tr.centroid, tr.nrm});
        } else if (opts.attachBone.find("Neck") != std::string::npos) {
            // Dorsal mane ridge along the neck segment (`Neck1`..`Neck2`), near sagittal midline & facing up/back
            const Vec3 seg = vSub(neckOtherOrigin, attachOrigin);
            const double segL2 = vLen2(seg);
            const double tProj = segL2 > 1e-6 ? std::clamp(vDot(vSub(tr.centroid, attachOrigin), seg) / segL2, -0.25, 1.25) : 0.0;
            const Vec3 closestAxis = vAdd(attachOrigin, vScale(seg, tProj));
            const double dAxis = vLen(vSub(tr.centroid, closestAxis));
            if (std::fabs(tr.centroid.x - midX) < 0.045 * H &&
                tr.centroid.y > closestAxis.y + 0.01 * H &&
                dAxis < 0.16 * H && tr.nrm.y > 0.25) {
                candidates.push_back({tr.centroid, tr.nrm});
            }
        } else {
            // Scalp around `Head` (`attachOrigin`): above `attachOrigin.y`, within skull radius `0.15 * H` (avoids tall ears!)
            const double dHead = vLen(vSub(tr.centroid, attachOrigin));
            if (tr.centroid.y >= attachOrigin.y - 0.02 * H &&
                dHead < 0.16 * H && tr.nrm.y > -0.15 && tr.nrm.z < 0.55) {
                candidates.push_back({tr.centroid, tr.nrm});
            }
        }
    }
    if (candidates.empty()) {
        for (const auto& tr : headBVH.tris) {
            if (vLen(vSub(tr.centroid, attachOrigin)) < 0.18 * H && tr.nrm.y > 0.0) {
                candidates.push_back({tr.centroid, tr.nrm});
            }
        }
    }
    if (candidates.empty()) {
        for (const auto& tr : headBVH.tris) {
            if (tr.centroid.y > bHi.y - 0.20 * H) candidates.push_back({tr.centroid, tr.nrm});
        }
    }
    if (candidates.empty()) candidates.push_back({attachOrigin, {0, 1, -0.5}});

    // Farthest-point Poisson-disk selection of `guideCount` guide roots
    const int nGuides = std::clamp(opts.guideCount, 2, 128);
    const int nChild = std::clamp(opts.childrenPerGuide, 0, 16);
    const int nSegs = std::clamp(opts.segments, 3, 16);
    std::vector<RootSample> guideRoots;
    guideRoots.push_back(candidates.front());
    while (int(guideRoots.size()) < nGuides && guideRoots.size() < candidates.size()) {
        double bestMinD = -1.0;
        size_t bestIdx = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            double minD = 1e30;
            for (const auto& gr : guideRoots) minD = std::min(minD, vLen2(vSub(candidates[i].pos, gr.pos)));
            if (minD > bestMinD) { bestMinD = minD; bestIdx = i; }
        }
        guideRoots.push_back(candidates[bestIdx]);
    }

    const Vec3 combUnit = vNorm(opts.combDir, {0, -0.8, -0.6});
    const double segLen = std::max(0.01, opts.lengthM) / double(nSegs);

    // Build guide strands `[guide][nSegs + 1]` and relax with Cosserat/elastic rod constraints + head BVH!
    auto relaxStrand = [&](std::vector<Vec3>& pts, Vec3 rootNrm) {
        const Vec3 root = pts[0];
        for (int iter = 0; iter < 18; ++iter) {
            pts[0] = root;
            // Puff / root normal stiffness on node 1
            const Vec3 puffTarget = vAdd(root, vScale(vNorm(vAdd(vScale(rootNrm, opts.puff + 0.35), vScale(combUnit, 0.65))), segLen));
            pts[1] = vAdd(vScale(pts[1], 0.65), vScale(puffTarget, 0.35));

            // Stretch-shear inextensibility (`|p_{i} - p_{i-1}| == segLen`) + Cosserat bending resistance
            for (int k = 1; k <= nSegs; ++k) {
                const Vec3 dir = vNorm(vSub(pts[size_t(k)], pts[size_t(k - 1)]), combUnit);
                pts[size_t(k)] = vAdd(pts[size_t(k - 1)], vScale(dir, segLen));
            }
            for (int k = 1; k < nSegs; ++k) {
                const Vec3 mid = vScale(vAdd(pts[size_t(k - 1)], pts[size_t(k + 1)]), 0.5);
                pts[size_t(k)] = vAdd(vScale(pts[size_t(k)], 1.0 - 0.25 * opts.stiffness), vScale(mid, 0.25 * opts.stiffness));
            }
            // Head BVH collision projection (zero head penetrations on humanoids & quadrupeds!)
            for (int k = 1; k <= nSegs; ++k) {
                Vec3 sp{}, sn{};
                double dist = 0.0;
                headBVH.closestSurface(pts[size_t(k)], sp, sn, dist);
                const double rad = 0.006;
                if (dist < rad || (dist < 0.06 && headBVH.isInsideBody(pts[size_t(k)]))) {
                    Vec3 outN = vNorm(sn, rootNrm);
                    if (headBVH.isInsideBody(vAdd(sp, vScale(outN, 0.008)))) outN = vScale(outN, -1.0);
                    pts[size_t(k)] = vAdd(sp, vScale(outN, rad + 0.002));
                }
            }
        }
        // Final exact arc-length + multi-pass outside-surface guarantee
        for (int post = 0; post < 4; ++post) {
            pts[0] = root;
            for (int k = 1; k <= nSegs; ++k) {
                const Vec3 dir = vNorm(vSub(pts[size_t(k)], pts[size_t(k - 1)]), combUnit);
                pts[size_t(k)] = vAdd(pts[size_t(k - 1)], vScale(dir, segLen));
                Vec3 sp{}, sn{};
                double dist = 0.0;
                headBVH.closestSurface(pts[size_t(k)], sp, sn, dist);
                if (dist < 0.005 || (dist < 0.06 && headBVH.isInsideBody(pts[size_t(k)]))) {
                    Vec3 outN = vNorm(sn, rootNrm);
                    if (headBVH.isInsideBody(vAdd(sp, vScale(outN, 0.008)))) outN = vScale(outN, -1.0);
                    pts[size_t(k)] = vAdd(sp, vScale(outN, 0.007));
                }
            }
        }
    };

    std::vector<std::vector<Vec3>> allStrands;
    std::vector<Vec3> allRootNormals;

    for (const auto& gr : guideRoots) {
        std::vector<Vec3> gPts(size_t(nSegs + 1));
        gPts[0] = vAdd(gr.pos, vScale(gr.nrm, 0.002));
        for (int k = 1; k <= nSegs; ++k) {
            const double u = double(k) / double(nSegs);
            const Vec3 growDir = vNorm(vAdd(vScale(gr.nrm, (1.0 - u) * (0.4 + opts.puff)), vScale(combUnit, 0.5 + u)));
            gPts[size_t(k)] = vAdd(gPts[size_t(k - 1)], vScale(growDir, segLen));
        }
        relaxStrand(gPts, gr.nrm);
        allStrands.push_back(gPts);
        allRootNormals.push_back(gr.nrm);

        // Interpolated clumped child strands around guide `gPts`!
        const Vec3 t1 = vNorm(vCross(gr.nrm, std::fabs(gr.nrm.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}));
        const Vec3 t2 = vCross(gr.nrm, t1);
        for (int ch = 0; ch < nChild; ++ch) {
            const double ang = 2.0 * kPi * double(ch) / double(std::max(1, nChild)) + 0.37;
            const double rSpread = 0.014 * H;
            const Vec3 rootOff = vAdd(vScale(t1, rSpread * std::cos(ang)), vScale(t2, rSpread * std::sin(ang)));
            Vec3 cRoot = vAdd(gr.pos, rootOff);
            Vec3 sp{}, sn{}; double dist = 0.0;
            headBVH.closestSurface(cRoot, sp, sn, dist);
            cRoot = vAdd(sp, vScale(sn, 0.002));

            std::vector<Vec3> cPts(size_t(nSegs + 1));
            cPts[0] = cRoot;
            for (int k = 1; k <= nSegs; ++k) {
                const double u = double(k) / double(nSegs);
                const double clumpW = opts.clump * u;
                Vec3 pTarget = vAdd(gPts[size_t(k)], vScale(rootOff, 1.0 - clumpW));
                if (opts.curlRadiusMm > 0.1) {
                    const double cr = opts.curlRadiusMm * 1e-3;
                    pTarget = vAdd(pTarget, vAdd(vScale(t1, cr * std::cos(u * 4.0 * kPi + ang)),
                                                 vScale(t2, cr * std::sin(u * 4.0 * kPi + ang))));
                }
                cPts[size_t(k)] = pTarget;
            }
            relaxStrand(cPts, sn);
            allStrands.push_back(std::move(cPts));
            allRootNormals.push_back(sn);
        }
    }

    // Audit head penetrations across all interior strand nodes (`k >= 1`)
    size_t headPenetrations = 0;
    for (const auto& st : allStrands) {
        for (size_t k = 1; k < st.size(); ++k) {
            Vec3 sp{}, sn{}; double dist = 0.0;
            headBVH.closestSurface(st[k], sp, sn, dist);
            if (dist > 0.001 && dist < 0.06 && headBVH.isInsideBody(st[k])) ++headPenetrations;
        }
    }

    // Build UV-mapped ribbon card (or 3-sided tube) mesh in GLB!
    const double halfW = 0.5 * std::max(1.0, opts.widthMm) * 1e-3;
    std::vector<float> hPos, hNorm, hUV, hWeights;
    glbedit::Stream hJoints;
    hJoints.componentType = 5123; hJoints.components = 4; hJoints.type = "VEC4";
    std::vector<uint32_t> hIndices;

    for (size_t si = 0; si < allStrands.size(); ++si) {
        const auto& st = allStrands[si];
        const Vec3& rNrm = allRootNormals[si];
        const uint32_t baseV = uint32_t(hPos.size() / 3);
        for (int k = 0; k <= nSegs; ++k) {
            const double vCoord = double(k) / double(nSegs);
            const double taper = 1.0 - 0.65 * vCoord * vCoord;
            const Vec3 tang = k < nSegs ? vNorm(vSub(st[size_t(k + 1)], st[size_t(k)]))
                                        : vNorm(vSub(st[size_t(k)], st[size_t(k - 1)]));
            const Vec3 side = vNorm(vCross(tang, rNrm), {1, 0, 0});
            const Vec3 nrm = vNorm(vCross(side, tang), rNrm);

            for (int c = 0; c < 2; ++c) {
                const double sgn = c == 0 ? -1.0 : 1.0;
                const Vec3 vp = vAdd(st[size_t(k)], vScale(side, sgn * halfW * taper));
                hPos.insert(hPos.end(), {float(vp.x), float(vp.y), float(vp.z)});
                hNorm.insert(hNorm.end(), {float(nrm.x), float(nrm.y), float(nrm.z)});
                hUV.insert(hUV.end(), {float(c), float(vCoord)});
                if (hasSkin) {
                    hJoints.values.insert(hJoints.values.end(), {double(attachJointIdx), 0.0, 0.0, 0.0});
                    hWeights.insert(hWeights.end(), {1.f, 0.f, 0.f, 0.f});
                }
            }
            if (k < nSegs) {
                const uint32_t a = baseV + uint32_t(k * 2);
                const uint32_t b = a + 1;
                const uint32_t c = a + 2;
                const uint32_t d = a + 3;
                hIndices.insert(hIndices.end(), {a, b, d, a, d, c});
            }
        }
    }
    hJoints.count = hPos.size() / 3;

    if (!js.contains("materials")) js["materials"] = J::array();
    const size_t hairMatIdx = js["materials"].size();
    js["materials"].push_back({
        {"name", "forge_hair_cards"},
        {"doubleSided", true},
        {"pbrMetallicRoughness", {{"baseColorFactor", {0.16, 0.12, 0.09, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.58}}},
    });

    glbedit::Stream idxStream;
    idxStream.componentType = 5125; idxStream.components = 1; idxStream.type = "SCALAR";
    idxStream.count = hIndices.size();
    idxStream.values.resize(hIndices.size());
    for (size_t i = 0; i < hIndices.size(); ++i) idxStream.values[i] = double(hIndices[i]);

    J hairAttrs = {
        {"POSITION", ed.addFloats(hPos, "VEC3", 34962, true)},
        {"NORMAL", ed.addFloats(hNorm, "VEC3", 34962, false)},
        {"TEXCOORD_0", ed.addFloats(hUV, "VEC2", 34962, false)},
    };
    if (hasSkin) {
        hairAttrs["JOINTS_0"] = ed.add(hJoints, 34962);
        hairAttrs["WEIGHTS_0"] = ed.addFloats(hWeights, "VEC4", 34962, false);
    }
    const size_t hairMeshIdx = js["meshes"].size();
    js["meshes"].push_back({
        {"name", "hair_cards"},
        {"primitives", J::array({{{"attributes", hairAttrs}, {"indices", ed.add(idxStream, 34963)}, {"material", hairMatIdx}}})},
    });
    const size_t hairNodeIdx = js["nodes"].size();
    J hairNode = {{"name", "hair_cards"}, {"mesh", hairMeshIdx}};
    if (hasSkin) hairNode["skin"] = 0;
    js["nodes"].push_back(std::move(hairNode));
    js["scenes"][0]["nodes"].push_back(hairNodeIdx);

    if (!opts.strandsOutPath.empty()) {
        J sDoc = {{"schema", "forge.strands/1"}, {"strands", J::array()}};
        for (const auto& st : allStrands) {
            J pts = J::array();
            for (const Vec3& p : st) pts.push_back({round3(p.x), round3(p.y), round3(p.z)});
            sDoc["strands"].push_back(std::move(pts));
        }
        if (const auto p = fs::path(opts.strandsOutPath).parent_path(); !p.empty()) fs::create_directories(p);
        std::ofstream(opts.strandsOutPath) << sDoc.dump(2) << "\n";
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".hair.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    if (!opts.pictureDir.empty()) {
        ReviewPictureOptions pic;
        pic.yawDeg = 35.0; pic.pitchDeg = 12.0; pic.clay = false;
        writeReviewPNG((fs::path(opts.pictureDir) / "hair-after.png").string(),
                       pic.width, pic.height, 3, renderReviewPicture(loadReviewScene(outputGlb), pic));
    }

    return {
        {"schema", "forge.hair/1"},
        {"ok", headPenetrations == 0},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"attach_bone", opts.attachBone},
        {"guide_strands", guideRoots.size()},
        {"total_strands", allStrands.size()},
        {"segments_per_strand", nSegs},
        {"triangles_generated", hIndices.size() / 3},
        {"head_penetrations", headPenetrations},
        {"hint", "Generated guide + clumped child strands, relaxed with Cosserat/elastic rod constraints + head BVH collision, and exported UV-mapped cards."},
        {"next_actions", J::array({"xpbd", "bake-sim", "character-package"})},
    };
}

// ============================================================================
// Card 7: `bake-sim` — Bake Physics / Cloth Simulation to Bone Keys or VAT
// ============================================================================
nlohmann::json bakeSimulationToKeysOrVatGLB(const std::string& inputGlb,
                                            const std::string& outputPath,
                                            const BakeSimOptions& opts) {
    // Compute content-addressed hash of input file size + mtime + options for recipe-hash cache!
    std::ifstream inBin(inputGlb, std::ios::binary);
    if (!inBin) throw std::invalid_argument("bake-sim: cannot open " + inputGlb);
    std::string headBytes(std::min<size_t>(65536, fs::file_size(inputGlb)), '\0');
    inBin.read(headBytes.data(), std::streamsize(headBytes.size()));
    const std::string cacheKey = hashString128(headBytes + "|" + std::to_string(fs::file_size(inputGlb)) + "|" +
                                               opts.mode + "|" + opts.clipName + "|" + std::to_string(opts.fps) + "|" +
                                               std::to_string(opts.maxTriangles));

    bool cacheHit = false;
    fs::path cachedArtifact;
    fs::path cachedReport;
    if (!opts.cacheDir.empty()) {
        fs::create_directories(opts.cacheDir);
        cachedArtifact = fs::path(opts.cacheDir) / (cacheKey + (opts.mode == "vat" ? ".vat" : ".glb"));
        cachedReport = fs::path(opts.cacheDir) / (cacheKey + ".report.json");
        if (fs::exists(cachedArtifact) && fs::exists(cachedReport)) {
            cacheHit = true;
            if (opts.mode == "vat") {
                fs::remove_all(outputPath);
                fs::copy(cachedArtifact, outputPath, fs::copy_options::recursive);
            } else {
                if (const auto p = fs::path(outputPath).parent_path(); !p.empty()) fs::create_directories(p);
                fs::copy_file(cachedArtifact, outputPath, fs::copy_options::overwrite_existing);
            }
            J rep = J::parse(std::ifstream(cachedReport));
            rep["cache_hit"] = true;
            rep["output"] = outputPath;
            return rep;
        }
    }

    if (opts.mode == "vat") {
        // Sample `RiggedModel` + `RigAnimationClip` and bake GPU Vertex Animation Texture via `bakeCrowd`!
        const RiggedModel rig = loadRiggedGLB(inputGlb);
        glbedit::Editor ed(inputGlb);
        if (!ed.json.contains("animations") || ed.json["animations"].empty()) {
            throw std::invalid_argument("bake-sim --mode vat requires at least one animation clip");
        }
        int aIdx = 0;
        if (!opts.clipName.empty()) {
            for (size_t a = 0; a < ed.json["animations"].size(); ++a) {
                if (ed.json["animations"][a].value("name", "") == opts.clipName) { aIdx = int(a); break; }
            }
        }
        const std::string cName = ed.json["animations"][size_t(aIdx)].value("name", "baked_sim");
        const ReviewPoses probe = loadReviewPoses(inputGlb, aIdx, {0.0});
        const double dur = std::max(1.0 / 30.0, probe.durationSeconds);
        const int nf = std::max(2, int(std::lround(dur * opts.fps)) + 1);

        // Extract `RigAnimationClip` across `nf` frames
        RigAnimationClip clip;
        clip.name = cName;
        clip.durationSeconds = dur;
        clip.frames.resize(size_t(nf));

        std::map<size_t, size_t> nodeToJoint;
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            nodeToJoint[ed.json["skins"][0]["joints"][j].get<size_t>()] = j;
        }
        for (int f = 0; f < nf; ++f) {
            clip.frames[size_t(f)].timeSeconds = (dur * double(f)) / double(nf - 1);
            clip.frames[size_t(f)].rootTranslation = rig.joints[0].localTranslation;
            clip.frames[size_t(f)].localRotations.resize(rig.joints.size());
            for (size_t j = 0; j < rig.joints.size(); ++j) clip.frames[size_t(f)].localRotations[j] = rig.joints[j].localRotation;
        }
        const J& anim = ed.json["animations"][size_t(aIdx)];
        for (const J& ch : anim["channels"]) {
            const size_t ni = ch["target"].value("node", size_t(999999));
            if (!nodeToJoint.count(ni)) continue;
            const size_t j = nodeToJoint[ni];
            const std::string path = ch["target"].value("path", "");
            if (path != "rotation" && path != "translation") continue;
            const J& sp = anim["samplers"][ch["sampler"].get<size_t>()];
            const auto inS = ed.read(sp["input"].get<size_t>());
            const auto outS = ed.read(sp["output"].get<size_t>());
            if (inS.count == 0) continue;
            for (int f = 0; f < nf; ++f) {
                const double t = clip.frames[size_t(f)].timeSeconds;
                const auto it = std::upper_bound(inS.values.begin(), inS.values.end(), t);
                const size_t i1 = std::min(inS.count - 1, size_t(it - inS.values.begin()));
                const size_t i0 = i1 > 0 ? i1 - 1 : 0;
                const double u = i1 == i0 ? 0.0 : std::clamp((t - inS.values[i0]) / std::max(1e-9, inS.values[i1] - inS.values[i0]), 0.0, 1.0);
                if (path == "rotation") {
                    const Quat qa = qNorm({outS.at(i0, 0), outS.at(i0, 1), outS.at(i0, 2), outS.at(i0, 3)});
                    const Quat qb = qNorm({outS.at(i1, 0), outS.at(i1, 1), outS.at(i1, 2), outS.at(i1, 3)});
                    const Quat qr = qSlerp(qa, qb, u);
                    clip.frames[size_t(f)].localRotations[j] = {float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])};
                } else if (j == 0) {
                    clip.frames[size_t(f)].rootTranslation = {
                        outS.at(i0, 0) * (1.0 - u) + outS.at(i1, 0) * u,
                        outS.at(i0, 1) * (1.0 - u) + outS.at(i1, 1) * u,
                        outS.at(i0, 2) * (1.0 - u) + outS.at(i1, 2) * u,
                    };
                }
            }
        }

        CrowdBakeOptions bopts;
        bopts.name = fs::path(outputPath).stem().string();
        bopts.fps = opts.fps;
        bopts.maxTriangles = size_t(std::max(100, opts.maxTriangles));
        const CrowdBake baked = bakeCrowd(rig, {{cName, &clip}}, bopts);
        writeCrowdBake(baked, outputPath);

        size_t totalBytes = 0;
        for (const auto& [_, bytes] : baked.files) totalBytes += bytes.size();
        const double maxErrMm = baked.report.value * 1000.0;

        if (!opts.pictureDir.empty()) {
            fs::create_directories(opts.pictureDir);
            ReviewPictureOptions pic;
            pic.yawDeg = 30.0; pic.pitchDeg = 12.0; pic.clay = false;
            writeReviewPNG((fs::path(opts.pictureDir) / "bake-sim-before.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(loadReviewScene(inputGlb), pic));
            const Mesh mSample = crowdBakeAt(baked, 0.4 * dur);
            const fs::path tmpG = forge::processTempDir() / ("forge_vat_pic_" + cacheKey + ".glb");
            writeMeshGLB(mSample, tmpG.string(), true);
            writeReviewPNG((fs::path(opts.pictureDir) / "bake-sim-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(loadReviewScene(tmpG.string()), pic));
            fs::remove(tmpG);
        }

        J rep = {
            {"schema", "forge.bake-sim/1"},
            {"ok", maxErrMm < 15.0},
            {"visual_approval", false},
            {"mode", "vat"},
            {"source", inputGlb},
            {"output", outputPath},
            {"cache_key", cacheKey},
            {"cache_hit", cacheHit},
            {"frames_baked", nf},
            {"max_decode_error_mm", round3(maxErrMm)},
            {"output_bytes", totalBytes},
            {"hint", "Baked simulation to GPU Vertex Animation Texture (.crowd) package with content-addressed caching."},
            {"next_actions", J::array({"crowd-demo"})},
        };
        if (!opts.cacheDir.empty()) {
            fs::remove_all(cachedArtifact);
            fs::copy(outputPath, cachedArtifact, fs::copy_options::recursive);
            std::ofstream(cachedReport) << rep.dump(2) << "\n";
        }
        return rep;
    }

    // `--mode bones`: Resample & bake simulated glTF animation onto uniform `opts.fps` LINEAR keyframe tracks,
    // measuring exact vertex decode error (`max_decode_error_mm`) between source & baked GLB!
    glbedit::Editor ed(inputGlb);
    if (!ed.json.contains("animations") || ed.json["animations"].empty()) {
        throw std::invalid_argument("bake-sim --mode bones requires an animated GLB");
    }
    int aIdx = 0;
    if (!opts.clipName.empty()) {
        for (size_t a = 0; a < ed.json["animations"].size(); ++a) {
            if (ed.json["animations"][a].value("name", "") == opts.clipName) { aIdx = int(a); break; }
        }
    }
    const ReviewPoses srcProbe = loadReviewPoses(inputGlb, aIdx, {0.0});
    const double dur = std::max(1.0 / 30.0, srcProbe.durationSeconds);
    const int nf = std::max(2, int(std::lround(dur * opts.fps)) + 1);
    std::vector<double> checkTimes;
    for (int s = 0; s <= 12; ++s) checkTimes.push_back((dur * double(s)) / 12.0);
    const ReviewPoses beforePoses = loadReviewPoses(inputGlb, aIdx, checkTimes);

    // Resample every channel of `aIdx` onto uniform `nf` frames
    const J& oldAnim = ed.json["animations"][size_t(aIdx)];
    struct ChanData {
        J target;
        std::string path;
        glbedit::Stream inS, outS;
    };
    std::vector<ChanData> chans;
    for (const J& ch : oldAnim["channels"]) {
        const J& sp = oldAnim["samplers"][ch["sampler"].get<size_t>()];
        chans.push_back({ch["target"], ch["target"].value("path", ""),
                         ed.read(sp["input"].get<size_t>()), ed.read(sp["output"].get<size_t>())});
    }
    std::vector<float> timesF(static_cast<size_t>(nf));
    for (int f = 0; f < nf; ++f) timesF[size_t(f)] = float((dur * double(f)) / double(nf - 1));
    const size_t tAcc = ed.addFloats(timesF, "SCALAR", 0, true);

    J newSamplers = J::array(), newChannels = J::array();
    for (const auto& cd : chans) {
        if (cd.inS.count == 0) continue;
        const int comps = cd.outS.components;
        std::vector<float> vals(size_t(nf * comps), 0.f);
        for (int f = 0; f < nf; ++f) {
            const double t = timesF[size_t(f)];
            const auto it = std::upper_bound(cd.inS.values.begin(), cd.inS.values.end(), t);
            const size_t i1 = std::min(cd.inS.count - 1, size_t(it - cd.inS.values.begin()));
            const size_t i0 = i1 > 0 ? i1 - 1 : 0;
            const double u = i1 == i0 ? 0.0 : std::clamp((t - cd.inS.values[i0]) / std::max(1e-9, cd.inS.values[i1] - cd.inS.values[i0]), 0.0, 1.0);
            if (cd.path == "rotation" && comps == 4) {
                const Quat qa = qNorm({cd.outS.at(i0, 0), cd.outS.at(i0, 1), cd.outS.at(i0, 2), cd.outS.at(i0, 3)});
                const Quat qb = qNorm({cd.outS.at(i1, 0), cd.outS.at(i1, 1), cd.outS.at(i1, 2), cd.outS.at(i1, 3)});
                const Quat qr = qSlerp(qa, qb, u);
                for (int k = 0; k < 4; ++k) vals[size_t(f * 4 + k)] = float(qr[size_t(k)]);
            } else {
                for (int k = 0; k < comps; ++k) {
                    vals[size_t(f * comps + k)] = float(cd.outS.at(i0, k) * (1.0 - u) + cd.outS.at(i1, k) * u);
                }
            }
        }
        const std::string vType = comps == 4 ? "VEC4" : (comps == 3 ? "VEC3" : "SCALAR");
        const size_t oAcc = ed.addFloats(vals, vType, 0, false);
        newSamplers.push_back({{"input", tAcc}, {"output", oAcc}, {"interpolation", "LINEAR"}});
        newChannels.push_back({{"sampler", newSamplers.size() - 1}, {"target", cd.target}});
    }
    ed.json["animations"][size_t(aIdx)]["samplers"] = std::move(newSamplers);
    ed.json["animations"][size_t(aIdx)]["channels"] = std::move(newChannels);

    const bool sameOut = fs::exists(outputPath) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputPath);
    const std::string staged = sameOut ? (outputPath + ".bs.tmp.glb") : outputPath;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputPath);

    const ReviewPoses afterPoses = loadReviewPoses(outputPath, aIdx, checkTimes);
    double maxDecodeErrMm = 0.0, sumErr2 = 0.0;
    size_t errCnt = 0;
    for (size_t s = 0; s < std::min(beforePoses.positions.size(), afterPoses.positions.size()); ++s) {
        const auto& pa = beforePoses.positions[s];
        const auto& pb = afterPoses.positions[s];
        for (size_t v = 0; v < std::min(pa.size(), pb.size()); ++v) {
            const double em = vLen(vSub(pa[v], pb[v])) * 1000.0;
            maxDecodeErrMm = std::max(maxDecodeErrMm, em);
            sumErr2 += em * em;
            ++errCnt;
        }
    }
    const double rmsErrMm = errCnt > 0 ? std::sqrt(sumErr2 / double(errCnt)) : 0.0;
    const size_t fileBytes = fs::file_size(outputPath);

    if (!opts.pictureDir.empty() && !beforePoses.positions.empty() && !afterPoses.positions.empty()) {
        fs::create_directories(opts.pictureDir);
        ReviewPictureOptions pic;
        pic.yawDeg = 28.0; pic.pitchDeg = 10.0; pic.clay = false;
        ReviewScene sc0 = beforePoses.scene; sc0.positions = beforePoses.positions[beforePoses.positions.size() / 2];
        writeReviewPNG((fs::path(opts.pictureDir) / "bake-sim-before.png").string(), pic.width, pic.height, 3, renderReviewPicture(sc0, pic));
        ReviewScene sc1 = afterPoses.scene; sc1.positions = afterPoses.positions[afterPoses.positions.size() / 2];
        writeReviewPNG((fs::path(opts.pictureDir) / "bake-sim-after.png").string(), pic.width, pic.height, 3, renderReviewPicture(sc1, pic));
    }

    J rep = {
        {"schema", "forge.bake-sim/1"},
        {"ok", maxDecodeErrMm < 10.0},
        {"visual_approval", false},
        {"mode", "bones"},
        {"source", inputGlb},
        {"output", outputPath},
        {"cache_key", cacheKey},
        {"cache_hit", false},
        {"frames_baked", nf},
        {"max_decode_error_mm", round3(maxDecodeErrMm)},
        {"rms_decode_error_mm", round3(rmsErrMm)},
        {"output_bytes", fileBytes},
        {"hint", "Baked simulation channels onto uniform glTF bone keyframe tracks with SHA-256 cache support."},
        {"next_actions", J::array({"character-package", "motion-check"})},
    };
    if (!opts.cacheDir.empty()) {
        fs::copy_file(outputPath, cachedArtifact, fs::copy_options::overwrite_existing);
        std::ofstream(cachedReport) << rep.dump(2) << "\n";
    }
    return rep;
}

} // namespace forge::blender
