#include "forge/Portable.hpp"
#include "forge/blender/HeatWeightsOps.hpp"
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

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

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

double pointToSegmentDist(Vec3 p, Vec3 a, Vec3 b, Vec3& outClosest) {
    const Vec3 ab = vSub(b, a);
    const double l2 = vLen2(ab);
    const double t = l2 > 1e-12 ? std::clamp(vDot(vSub(p, a), ab) / l2, 0.0, 1.0) : 0.0;
    outClosest = vAdd(a, vScale(ab, t));
    return vLen(vSub(p, outClosest));
}

Vec3 closestOnTri(Vec3 p, Vec3 a, Vec3 b, Vec3 c, std::array<double, 3>& bary) {
    const Vec3 ab = vSub(b, a), ac = vSub(c, a), ap = vSub(p, a);
    const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { bary = {1, 0, 0}; return a; }
    const Vec3 bp = vSub(p, b);
    const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { bary = {0, 1, 0}; return b; }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / std::max(1e-15, d1 - d3);
        bary = {1.0 - v, v, 0.0};
        return vAdd(a, vScale(ab, v));
    }
    const Vec3 cp = vSub(p, c);
    const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { bary = {0, 0, 1}; return c; }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / std::max(1e-15, d2 - d6);
        bary = {1.0 - w, 0.0, w};
        return vAdd(a, vScale(ac, w));
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / std::max(1e-15, (d4 - d3) + (d5 - d6));
        bary = {0.0, 1.0 - w, w};
        return vAdd(b, vScale(vSub(c, b), w));
    }
    const double denom = 1.0 / std::max(1e-15, va + vb + vc);
    const double v = vb * denom, w = vc * denom;
    bary = {1.0 - v - w, v, w};
    return vAdd(a, vAdd(vScale(ab, v), vScale(ac, w)));
}

// Fast midpoint-split BVH for line-of-sight bone visibility & closest-surface queries
class MeshVisBVH {
  public:
    struct Tri {
        uint32_t i0{}, i1{}, i2{};
        Vec3 p0{}, p1{}, p2{}, lo{}, hi{}, centroid{};
    };
    std::vector<Tri> tris;
    std::vector<uint32_t> order;
    struct Node {
        Vec3 lo{}, hi{};
        int left{-1}, right{-1};
        uint32_t start{0}, count{0};
    };
    std::vector<Node> nodes;

    void build(const std::vector<Vec3>& pos, const std::vector<uint32_t>& indices) {
        tris.clear();
        nodes.clear();
        const size_t nt = indices.size() / 3;
        tris.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            Tri tr{};
            tr.i0 = indices[t * 3];
            tr.i1 = indices[t * 3 + 1];
            tr.i2 = indices[t * 3 + 2];
            tr.p0 = pos[tr.i0]; tr.p1 = pos[tr.i1]; tr.p2 = pos[tr.i2];
            tr.lo = {std::min({tr.p0.x, tr.p1.x, tr.p2.x}),
                     std::min({tr.p0.y, tr.p1.y, tr.p2.y}),
                     std::min({tr.p0.z, tr.p1.z, tr.p2.z})};
            tr.hi = {std::max({tr.p0.x, tr.p1.x, tr.p2.x}),
                     std::max({tr.p0.y, tr.p1.y, tr.p2.y}),
                     std::max({tr.p0.z, tr.p1.z, tr.p2.z})};
            tr.centroid = vScale(vAdd(tr.p0, vAdd(tr.p1, tr.p2)), 1.0 / 3.0);
            tris.push_back(tr);
        }
        order.resize(tris.size());
        std::iota(order.begin(), order.end(), 0u);
        if (!tris.empty()) buildRec(0, uint32_t(tris.size()));
    }

    bool occluded(Vec3 orig, Vec3 dir, double tMin, double tMax) const {
        if (nodes.empty()) return false;
        return occRec(0, orig, dir, tMin, tMax);
    }

    uint32_t closestTri(Vec3 p, std::array<double, 3>& outBary, double& outDist) const {
        double bestD2 = 1e30;
        uint32_t bestIdx = 0;
        outBary = {1, 0, 0};
        if (!nodes.empty()) closestRec(0, p, bestD2, bestIdx, outBary);
        outDist = std::sqrt(bestD2);
        return bestIdx;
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

    static bool rayHitsBox(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi, double tMin, double tMax) {
        double aMin = tMin, aMax = tMax;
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

    bool occRec(int ni, Vec3 o, Vec3 d, double tMin, double tMax) const {
        const Node& nd = nodes[size_t(ni)];
        if (!rayHitsBox(o, d, nd.lo, nd.hi, tMin, tMax)) return false;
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
                const double th = f * vDot(e2, q);
                if (th >= tMin && th <= tMax) return true;
            }
            return false;
        }
        return occRec(nd.left, o, d, tMin, tMax) || occRec(nd.right, o, d, tMin, tMax);
    }

    static double boxDist2(Vec3 p, Vec3 lo, Vec3 hi) {
        const double dx = p.x < lo.x ? (lo.x - p.x) : (p.x > hi.x ? (p.x - hi.x) : 0.0);
        const double dy = p.y < lo.y ? (lo.y - p.y) : (p.y > hi.y ? (p.y - hi.y) : 0.0);
        const double dz = p.z < lo.z ? (lo.z - p.z) : (p.z > hi.z ? (p.z - hi.z) : 0.0);
        return dx * dx + dy * dy + dz * dz;
    }

    void closestRec(int ni, Vec3 p, double& bestD2, uint32_t& bestIdx, std::array<double, 3>& bestBary) const {
        const Node& nd = nodes[size_t(ni)];
        if (boxDist2(p, nd.lo, nd.hi) >= bestD2) return;
        if (nd.left < 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const Tri& t = tris[ti];
                std::array<double, 3> bc{};
                const Vec3 cp = closestOnTri(p, t.p0, t.p1, t.p2, bc);
                const double d2 = vLen2(vSub(p, cp));
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestIdx = ti;
                    bestBary = bc;
                }
            }
            return;
        }
        const double dl = boxDist2(p, nodes[size_t(nd.left)].lo, nodes[size_t(nd.left)].hi);
        const double dr = boxDist2(p, nodes[size_t(nd.right)].lo, nodes[size_t(nd.right)].hi);
        if (dl < dr) {
            closestRec(nd.left, p, bestD2, bestIdx, bestBary);
            closestRec(nd.right, p, bestD2, bestIdx, bestBary);
        } else {
            closestRec(nd.right, p, bestD2, bestIdx, bestBary);
            closestRec(nd.left, p, bestD2, bestIdx, bestBary);
        }
    }
};

// Jacobi-preconditioned Conjugate Gradient for SPD `A x = b`
std::vector<double> solveJacobiCG(const std::vector<std::vector<std::pair<uint32_t, double>>>& A,
                                  const std::vector<double>& diagInv,
                                  const std::vector<double>& b,
                                  int maxIter = 120,
                                  double tol = 1e-7) {
    const size_t n = b.size();
    std::vector<double> x(n, 0.0), r = b, z(n, 0.0), p(n, 0.0), Ap(n, 0.0);
    double rzOld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        z[i] = diagInv[i] * r[i];
        p[i] = z[i];
        rzOld += r[i] * z[i];
    }
    if (std::fabs(rzOld) <= tol * tol) return x;
    for (int it = 0; it < maxIter; ++it) {
        double pAp = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (const auto& [col, val] : A[i]) s += val * p[col];
            Ap[i] = s;
            pAp += p[i] * s;
        }
        if (std::fabs(pAp) < 1e-24) break;
        const double alpha = rzOld / pAp;
        double rzNew = 0.0, rNorm2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rNorm2 += r[i] * r[i];
            z[i] = diagInv[i] * r[i];
            rzNew += r[i] * z[i];
        }
        if (rNorm2 <= tol * tol) break;
        const double beta = rzNew / std::max(1e-24, rzOld);
        for (size_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rzOld = rzNew;
    }
    return x;
}

std::string toLowerHeat(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

bool isHangingClothHeatName(const std::string& raw) {
    const std::string n = toLowerHeat(raw);
    static const char* kCloth[] = {
        "skirt", "cowl", "cape", "cloak", "robe", "tunic", "scarf", "sash",
        "hem", "apron", "mantle", "drape", "coat", "cloth", "poncho", "tabard", "loincloth"
    };
    for (const char* kw : kCloth) if (n.find(kw) != std::string::npos) return true;
    return false;
}

int heatFingerFamily(const std::string& raw) {
    const std::string n = toLowerHeat(raw);
    if (n.find("thumb") != std::string::npos) return 0;
    if (n.find("index") != std::string::npos) return 1;
    if (n.find("middle") != std::string::npos) return 2;
    if (n.find("ring") != std::string::npos) return 3;
    if (n.find("pinky") != std::string::npos || n.find("little") != std::string::npos) return 4;
    return -1;
}

std::string flipSideName(const std::string& name) {
    auto repPrefix = [&](const std::string& a, const std::string& b) -> std::string {
        if (name.rfind(a, 0) == 0) return b + name.substr(a.size());
        return "";
    };
    auto repSuffix = [&](const std::string& a, const std::string& b) -> std::string {
        if (name.size() >= a.size() && name.compare(name.size() - a.size(), a.size(), a) == 0)
            return name.substr(0, name.size() - a.size()) + b;
        return "";
    };
    for (const auto& [l, r] : std::vector<std::pair<std::string, std::string>>{
             {"Left", "Right"}, {"left_", "right_"}, {"L_", "R_"}, {"l_", "r_"}}) {
        if (auto s = repPrefix(l, r); !s.empty()) return s;
        if (auto s = repPrefix(r, l); !s.empty()) return s;
    }
    for (const auto& [l, r] : std::vector<std::pair<std::string, std::string>>{
             {".L", ".R"}, {"_L", "_R"}, {".l", ".r"}, {"_l", "_r"}}) {
        if (auto s = repSuffix(l, r); !s.empty()) return s;
        if (auto s = repSuffix(r, l); !s.empty()) return s;
    }
    return name;
}

void packTopKWeights(const std::vector<double>& dense,
                     int K,
                     double cleanThresh,
                     std::array<uint16_t, 4>& outJ,
                     std::array<float, 4>& outW) {
    outJ = {0, 0, 0, 0};
    outW = {0.f, 0.f, 0.f, 0.f};
    const int kUse = std::clamp(K, 1, 4);
    std::vector<std::pair<double, uint16_t>> cand;
    for (size_t b = 0; b < dense.size(); ++b) {
        if (dense[b] >= cleanThresh) cand.push_back({dense[b], uint16_t(b)});
    }
    if (cand.empty()) {
        auto it = std::max_element(dense.begin(), dense.end());
        if (it != dense.end() && *it > 0.0) {
            outJ[0] = uint16_t(it - dense.begin());
            outW[0] = 1.0f;
            return;
        }
        outW[0] = 1.0f;
        return;
    }
    std::sort(cand.rbegin(), cand.rend());
    if (int(cand.size()) > kUse) cand.resize(size_t(kUse));
    double sum = 0.0;
    for (const auto& c : cand) sum += c.first;
    if (sum <= 1e-12) {
        outJ[0] = cand[0].second;
        outW[0] = 1.0f;
        return;
    }
    for (size_t i = 0; i < cand.size(); ++i) {
        outJ[i] = cand[i].second;
        outW[i] = float(cand[i].first / sum);
    }
}

struct SkinnedPrimData {
    size_t meshIdx{}, primIdx{};
    std::string name;
    bool isRigid{false};
    bool isClothBoneLayer{false};
    double area{0.0};
    size_t closureStart{SIZE_MAX};
    std::vector<Vec3> pos;
    std::vector<uint32_t> tris;
    std::vector<std::array<uint16_t, 4>> j4;
    std::vector<std::array<float, 4>> w4;
    std::vector<uint8_t> semanticClass; // 0=Body, >0=DeformableCloth/Rigid/Armor/Hair/Tail/SoftAcc (preserve weights!)
};

struct RigSkinScene {
    std::vector<std::string> jointNames;
    std::vector<int> jointParent;
    std::vector<Vec3> jointRestWorld;
    std::vector<std::pair<Vec3, Vec3>> boneSegments;
    std::vector<SkinnedPrimData> prims;
    size_t bodyPrimIdx{0};
};

RigSkinScene readRigSkinScene(const glbedit::Editor& ed) {
    RigSkinScene rs;
    const J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty()) {
        throw std::invalid_argument("GLB has no glTF skin");
    }
    const J& skin = js["skins"][0];
    const auto worldMats = ed.worldMatrices();
    const size_t nj = skin["joints"].size();
    rs.jointNames.resize(nj);
    rs.jointParent.assign(nj, -1);
    rs.jointRestWorld.resize(nj);

    std::map<size_t, size_t> nodeToJoint;
    for (size_t j = 0; j < nj; ++j) {
        const size_t ni = skin["joints"][j].get<size_t>();
        nodeToJoint[ni] = j;
        rs.jointNames[j] = js["nodes"][ni].value("name", "joint_" + std::to_string(j));
        const auto& m = worldMats[ni];
        rs.jointRestWorld[j] = {m[12], m[13], m[14]};
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!nodeToJoint.count(ni) || !js["nodes"][ni].contains("children")) continue;
        const size_t pj = nodeToJoint[ni];
        for (const J& ch : js["nodes"][ni]["children"]) {
            const size_t ci = ch.get<size_t>();
            if (nodeToJoint.count(ci)) rs.jointParent[nodeToJoint[ci]] = int(pj);
        }
    }

    // Build bone segments `(head, tail)` for each joint
    rs.boneSegments.resize(nj);
    for (size_t j = 0; j < nj; ++j) {
        const Vec3 head = rs.jointRestWorld[j];
        Vec3 tailSum{0, 0, 0};
        int childCnt = 0;
        for (size_t c = 0; c < nj; ++c) {
            if (rs.jointParent[c] == int(j) &&
                rs.jointNames[c].rfind("Cloth", 0) != 0 &&
                rs.jointNames[c].find("Half") == std::string::npos &&
                rs.jointNames[c].find("Twist") == std::string::npos) {
                tailSum = vAdd(tailSum, rs.jointRestWorld[c]);
                ++childCnt;
            }
        }
        Vec3 tail = head;
        if (childCnt == 1) {
            tail = tailSum;
        } else if (childCnt > 1) {
            // Multi-child hub (Hips, Spine1, Head): extend slightly along parent->head axis
            if (rs.jointParent[j] >= 0) {
                const Vec3 dir = vSub(head, rs.jointRestWorld[size_t(rs.jointParent[j])]);
                tail = vAdd(head, vScale(dir, 0.35));
            } else {
                tail = vScale(tailSum, 1.0 / double(childCnt));
            }
        } else if (rs.jointParent[j] >= 0) {
            const Vec3 dir = vSub(head, rs.jointRestWorld[size_t(rs.jointParent[j])]);
            tail = vAdd(head, vScale(dir, 0.45));
        }
        rs.boneSegments[j] = {head, tail};
    }

    double bestArea = -1.0;
    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        const std::string mName = glbedit::meshNameOf(js, m);
        size_t cStart = SIZE_MAX;
        if (js["meshes"][m].contains("extras") && js["meshes"][m]["extras"].contains("forge_joint_closures")) {
            const auto& jc = js["meshes"][m]["extras"]["forge_joint_closures"];
            if (jc.contains("closure_vertex_range") && jc["closure_vertex_range"].size() >= 2) {
                cStart = jc["closure_vertex_range"][0].get<size_t>();
            }
        }
        for (size_t p = 0; p < js["meshes"][m]["primitives"].size(); ++p) {
            const J& prim = js["meshes"][m]["primitives"][p];
            if (!prim.contains("attributes")) continue;
            const J& attrs = prim["attributes"];
            if (!attrs.contains("POSITION") || !attrs.contains("JOINTS_0") || !attrs.contains("WEIGHTS_0")) continue;

            SkinnedPrimData sp;
            sp.meshIdx = m;
            sp.primIdx = p;
            sp.name = mName;
            sp.closureStart = cStart;
            const auto posS = ed.read(attrs["POSITION"].get<size_t>());
            const auto jS = ed.read(attrs["JOINTS_0"].get<size_t>());
            const auto wS = ed.read(attrs["WEIGHTS_0"].get<size_t>());
            sp.pos.resize(posS.count);
            sp.j4.resize(posS.count);
            sp.w4.resize(posS.count);
            sp.semanticClass.assign(posS.count, 0);
            if (attrs.contains("_FORGE_SEMANTIC")) {
                const auto semS = ed.read(attrs["_FORGE_SEMANTIC"].get<size_t>());
                for (size_t v = 0; v < std::min(posS.count, semS.count); ++v) {
                    sp.semanticClass[v] = uint8_t(std::clamp<int>(int(std::llround(semS.at(v, 0))), 0, 6));
                }
            }

            std::set<uint16_t> activeJ;
            bool singleBone = true;
            bool usesClothBone = false;
            for (size_t v = 0; v < posS.count; ++v) {
                sp.pos[v] = {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)};
                int nz = 0;
                for (int c = 0; c < 4; ++c) {
                    const uint16_t jid = uint16_t(std::llround(jS.at(v, c)));
                    const float wt = float(wS.at(v, c));
                    sp.j4[v][size_t(c)] = jid;
                    sp.w4[v][size_t(c)] = wt;
                    if (wt > 0.01f) {
                        ++nz;
                        activeJ.insert(jid);
                        if (jid < nj && rs.jointNames[jid].rfind("Cloth", 0) == 0) usesClothBone = true;
                    }
                }
                if (nz > 1) singleBone = false;
            }
            sp.isRigid = singleBone && activeJ.size() <= 1;
            sp.isClothBoneLayer = usesClothBone || isHangingClothHeatName(mName);

            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"].get<size_t>());
                sp.tris.resize(idxS.count);
                for (size_t i = 0; i < idxS.count; ++i) sp.tris[i] = uint32_t(std::llround(idxS.values[i]));
            } else {
                sp.tris.resize(posS.count);
                std::iota(sp.tris.begin(), sp.tris.end(), 0u);
            }
            for (size_t t = 0; t + 2 < sp.tris.size(); t += 3) {
                const Vec3 a = sp.pos[sp.tris[t]], b = sp.pos[sp.tris[t + 1]], c = sp.pos[sp.tris[t + 2]];
                sp.area += 0.5 * vLen(vCross(vSub(b, a), vSub(c, a)));
            }
            if (!sp.isRigid && (sp.name == "body" || sp.area > bestArea)) {
                if (sp.name == "body") bestArea = 1e30;
                else bestArea = sp.area;
                rs.bodyPrimIdx = rs.prims.size();
            }
            rs.prims.push_back(std::move(sp));
        }
    }
    return rs;
}

} // namespace

// ============================================================================
// Stretch, Influence & Parting-Leak Auditor (`measureRigStretchAuditGLB`)
// ============================================================================
nlohmann::json measureRigStretchAuditGLB(const std::string& glbPath) {
    glbedit::Editor ed(glbPath);
    const RigSkinScene rs = readRigSkinScene(ed);
    const size_t nj = rs.jointNames.size();

    size_t unweightedVertices = 0;
    int maxInfluences = 0;
    double maxWeightSumErr = 0.0;
    size_t partingLeaks = 0;

    for (const auto& sp : rs.prims) {
        for (size_t v = 0; v < sp.pos.size(); ++v) {
            double s = 0.0;
            int inf = 0;
            bool hasLeftArm = false, hasRightArm = false, hasTorso = false;
            for (int c = 0; c < 4; ++c) {
                const float w = sp.w4[v][size_t(c)];
                s += w;
                if (w > 1e-4f) {
                    ++inf;
                    const uint16_t j = sp.j4[v][size_t(c)];
                    if (j < nj && w > 0.08f) {
                        const std::string& jn = rs.jointNames[j];
                        if (jn == "LeftArm" || jn == "LeftForeArm") hasLeftArm = true;
                        if (jn == "RightArm" || jn == "RightForeArm") hasRightArm = true;
                        if (jn == "Hips" || jn == "Spine") hasTorso = true;
                    }
                }
            }
            if (s < 1e-3) ++unweightedVertices;
            maxWeightSumErr = std::max(maxWeightSumErr, std::fabs(s - 1.0));
            maxInfluences = std::max(maxInfluences, inf);
            if ((hasLeftArm || hasRightArm) && hasTorso && sp.pos[v].y < 0.55 * 1.75) {
                ++partingLeaks;
            }
        }
    }

    double stretch99 = 1.0, meanStretch99 = 1.0;
    std::string worstJoint = nj ? rs.jointNames[0] : "none";
    double worstTime = 0.0;
    J stretchByJoint = J::object();

    const J& js = ed.json;
    int animIdx = -1;
    if (js.contains("animations") && !js["animations"].empty()) {
        animIdx = 0;
        for (size_t a = 0; a < js["animations"].size(); ++a) {
            const std::string anm = js["animations"][a].value("name", "");
            if (anm.find("each_joint") != std::string::npos || anm.find("stretch") != std::string::npos) {
                animIdx = int(a);
                if (anm.find("each_joint") != std::string::npos) break;
            }
        }
    }

    if (animIdx >= 0 && !rs.prims.empty()) {
        const ReviewPoses probe = loadReviewPoses(glbPath, animIdx, {0.0});
        const double dur = std::max(0.1, probe.durationSeconds);
        std::vector<double> times;
        const int nS = 40;
        for (int s = 0; s <= nS; ++s) times.push_back((dur * s) / double(nS));
        const ReviewPoses poses = loadReviewPoses(glbPath, animIdx, times);
        const auto& restPos = poses.scene.positions;
        const auto& tris = poses.scene.triangles;
        const auto& triMesh = poses.scene.triangleMesh;

        int bodySceneMesh = -1;
        const std::string bodyName = rs.prims[rs.bodyPrimIdx].name;
        for (size_t mi = 0; mi < poses.scene.meshNames.size(); ++mi) {
            if (poses.scene.meshNames[mi] == bodyName) { bodySceneMesh = int(mi); break; }
        }

        // Map each body edge to its nearest deforming joint in rest space
        std::vector<std::pair<uint32_t, uint32_t>> bodyEdges;
        std::vector<double> edgeRestLen;
        std::vector<size_t> edgeJoint;
        const size_t nTris = tris.size() / 3;
        const size_t stride = std::max<size_t>(1, nTris / 20000);
        for (size_t ti = 0; ti < nTris; ti += stride) {
            if (bodySceneMesh >= 0 && ti < triMesh.size() && int(triMesh[ti]) != bodySceneMesh) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = tris[ti * 3 + size_t(k)], b = tris[ti * 3 + size_t((k + 1) % 3)];
                const double rl = vLen(vSub(restPos[a], restPos[b]));
                if (rl < 1e-4) continue;
                const Vec3 mid = vScale(vAdd(restPos[a], restPos[b]), 0.5);
                size_t bestJ = 0;
                double bestD = 1e30;
                for (size_t j = 0; j < nj; ++j) {
                    if (rs.jointNames[j].rfind("Cloth", 0) == 0 || rs.jointNames[j].find("_End") != std::string::npos) continue;
                    Vec3 foot{};
                    const double d = pointToSegmentDist(mid, rs.boneSegments[j].first, rs.boneSegments[j].second, foot);
                    if (d < bestD) { bestD = d; bestJ = j; }
                }
                bodyEdges.push_back({a, b});
                edgeRestLen.push_back(rl);
                edgeJoint.push_back(bestJ);
            }
        }

        std::vector<double> max99PerJoint(nj, 1.0);
        std::vector<double> maxRatioPerEdge(bodyEdges.size(), 1.0);
        double sumFrame99 = 0.0;
        for (size_t fi = 0; fi < poses.positions.size(); ++fi) {
            const auto& now = poses.positions[fi];
            std::vector<double> ratios;
            ratios.reserve(bodyEdges.size());
            std::vector<std::vector<double>> perJ(nj);
            double frameWorstEdge = 1.0;
            for (size_t ei = 0; ei < bodyEdges.size(); ++ei) {
                const auto [a, b] = bodyEdges[ei];
                const double nl = vLen(vSub(now[a], now[b]));
                const double r = std::max(nl / edgeRestLen[ei], edgeRestLen[ei] / std::max(1e-6, nl));
                ratios.push_back(r);
                perJ[edgeJoint[ei]].push_back(r);
                if (r > maxRatioPerEdge[ei]) maxRatioPerEdge[ei] = r;
                if (r > frameWorstEdge) frameWorstEdge = r;
            }
            if (!ratios.empty()) {
                const size_t p99 = (ratios.size() * 99) / 100;
                std::nth_element(ratios.begin(), ratios.begin() + std::ptrdiff_t(p99), ratios.end());
                sumFrame99 += ratios[p99];
            }
            for (size_t j = 0; j < nj; ++j) {
                if (perJ[j].size() >= 8) {
                    const size_t jp99 = (perJ[j].size() * 99) / 100;
                    std::nth_element(perJ[j].begin(), perJ[j].begin() + std::ptrdiff_t(jp99), perJ[j].end());
                    if (perJ[j][jp99] > max99PerJoint[j]) {
                        max99PerJoint[j] = perJ[j][jp99];
                    }
                }
            }
            if (frameWorstEdge > stretch99) {
                worstTime = times[fi];
                stretch99 = frameWorstEdge;
            }
        }
        if (!maxRatioPerEdge.empty()) {
            const size_t ep99 = (maxRatioPerEdge.size() * 99) / 100;
            std::nth_element(maxRatioPerEdge.begin(), maxRatioPerEdge.begin() + std::ptrdiff_t(ep99), maxRatioPerEdge.end());
            stretch99 = maxRatioPerEdge[ep99];
        }
        meanStretch99 = poses.positions.empty() ? 1.0 : (sumFrame99 / double(poses.positions.size()));
        double worstJVal = 1.0;
        for (size_t j = 0; j < nj; ++j) {
            if (max99PerJoint[j] > 1.001) {
                stretchByJoint[rs.jointNames[j]] = round4(max99PerJoint[j]);
                if (max99PerJoint[j] > worstJVal) {
                    worstJVal = max99PerJoint[j];
                    worstJoint = rs.jointNames[j];
                }
            }
        }
        // Find frame where `worstJoint` reaches its peak 99th-percentile stretch for review camera
        for (size_t fi = 0; fi < poses.positions.size(); ++fi) {
            const auto& now = poses.positions[fi];
            double jMax = 1.0;
            for (size_t ei = 0; ei < bodyEdges.size(); ++ei) {
                if (rs.jointNames[edgeJoint[ei]] != worstJoint) continue;
                const auto [a, b] = bodyEdges[ei];
                const double nl = vLen(vSub(now[a], now[b]));
                jMax = std::max(jMax, std::max(nl / edgeRestLen[ei], edgeRestLen[ei] / std::max(1e-6, nl)));
            }
            if (jMax >= worstJVal * 0.98) {
                worstTime = times[fi];
                break;
            }
        }
    }

    return {
        {"clip_index", std::max(0, animIdx)},
        {"edge_stretch_99th", round4(stretch99)},
        {"mean_frame_stretch_99th", round4(meanStretch99)},
        {"worst_joint", worstJoint},
        {"worst_time_s", round3(worstTime)},
        {"stretch_by_joint", stretchByJoint},
        {"unweighted_vertices", unweightedVertices},
        {"max_influences_per_vertex", maxInfluences},
        {"max_weight_sum_error", round4(maxWeightSumErr)},
        {"parting_seam_leaks", partingLeaks},
    };
}

// ============================================================================
// Card 1: Cotangent-Laplacian Bone-Heat Skinning (`computeBoneHeatWeightsGLB`)
// ============================================================================
nlohmann::json computeBoneHeatWeightsGLB(const std::string& inputGlb,
                                         const std::string& outputGlb,
                                         const BoneHeatOptions& opts) {
    const J auditBefore = measureRigStretchAuditGLB(inputGlb);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses p0 = loadReviewPoses(inputGlb, auditBefore.value("clip_index", 0), {auditBefore.value("worst_time_s", 0.0)});
        if (!p0.positions.empty()) {
            ReviewScene sc = p0.scene;
            sc.positions = p0.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 22.0; pic.pitchDeg = 10.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / "weights-heat-before.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    glbedit::Editor ed(inputGlb);
    RigSkinScene rs = readRigSkinScene(ed);
    const size_t nj = rs.jointNames.size();
    if (rs.prims.empty() || nj == 0) {
        throw std::invalid_argument("weights --heat: GLB has no skinned mesh primitives");
    }

    // Identify primary body primitive
    size_t targetIdx = rs.bodyPrimIdx;
    if (!opts.meshName.empty()) {
        for (size_t i = 0; i < rs.prims.size(); ++i) {
            if (rs.prims[i].name == opts.meshName) { targetIdx = i; break; }
        }
    }
    SkinnedPrimData& body = rs.prims[targetIdx];
    const size_t nRaw = body.pos.size();

    // Active deforming body bones (skip Cloth* bones, Tail* chains, & *_End leaf stubs)
    std::vector<size_t> activeBones;
    for (size_t j = 0; j < nj; ++j) {
        const std::string& jn = rs.jointNames[j];
        if (jn.rfind("Cloth", 0) == 0 || jn.rfind("Tail", 0) == 0 || jn.find("_End") != std::string::npos) continue;
        activeBones.push_back(j);
    }
    if (activeBones.empty()) {
        for (size_t j = 0; j < nj; ++j) activeBones.push_back(j);
    }

    // Weld coincident UV-seam vertices on `body` (keeping `closureStart` cap vertices distinct so cut walls never bridge!)
    struct QK {
        int64_t x, y, z;
        uint8_t isCap;
        bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z && isCap == o.isCap; }
    };
    struct QH {
        size_t operator()(const QK& k) const {
            return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL ^ int64_t(k.isCap * 19));
        }
    };
    std::unordered_map<QK, uint32_t, QH> wMap;
    std::vector<uint32_t> wOf(nRaw);
    std::vector<Vec3> wPos;
    std::vector<std::vector<double>> origW; // [nw][nj]
    for (size_t v = 0; v < nRaw; ++v) {
        const Vec3& p = body.pos[v];
        const uint8_t cap = v >= body.closureStart ? 1 : 0;
        auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5), cap},
                                          uint32_t(wPos.size()));
        if (ins) {
            wPos.push_back(p);
            origW.emplace_back(nj, 0.0);
            for (int c = 0; c < 4; ++c) {
                if (body.j4[v][size_t(c)] < nj) origW.back()[body.j4[v][size_t(c)]] += body.w4[v][size_t(c)];
            }
        }
        wOf[v] = it->second;
    }
    const size_t nw = wPos.size();
    std::vector<uint32_t> wTris;
    wTris.reserve(body.tris.size());
    std::vector<Vec3> wNorm(nw, {0, 0, 0});
    for (size_t t = 0; t + 2 < body.tris.size(); t += 3) {
        const uint32_t a = wOf[body.tris[t]], b = wOf[body.tris[t + 1]], c = wOf[body.tris[t + 2]];
        if (a == b || b == c || c == a) continue;
        wTris.insert(wTris.end(), {a, b, c});
        const Vec3 fn = vCross(vSub(wPos[b], wPos[a]), vSub(wPos[c], wPos[a]));
        wNorm[a] = vAdd(wNorm[a], fn);
        wNorm[b] = vAdd(wNorm[b], fn);
        wNorm[c] = vAdd(wNorm[c], fn);
    }
    for (Vec3& n : wNorm) n = vNorm(n);

    // Build BVH over `body` triangles (including closure walls!) for line-of-sight bone visibility
    MeshVisBVH visBVH;
    visBVH.build(body.pos, body.tris);

    // Assemble clamped discrete cotangent Laplacian `-L` and lumped mass `M` (Meyer et al. 2003)
    std::vector<std::map<uint32_t, double>> negL(nw);
    std::vector<double> mass(nw, 1e-8);
    for (size_t t = 0; t + 2 < wTris.size(); t += 3) {
        const uint32_t idx[3] = {wTris[t], wTris[t + 1], wTris[t + 2]};
        const Vec3 p0 = wPos[idx[0]], p1 = wPos[idx[1]], p2 = wPos[idx[2]];
        const double area = 0.5 * vLen(vCross(vSub(p1, p0), vSub(p2, p0)));
        if (area <= 1e-12) continue;
        mass[idx[0]] += area / 3.0;
        mass[idx[1]] += area / 3.0;
        mass[idx[2]] += area / 3.0;

        auto addCotEdge = [&](uint32_t u, uint32_t v, uint32_t opp) {
            const Vec3 e1 = vSub(wPos[u], wPos[opp]), e2 = vSub(wPos[v], wPos[opp]);
            const double sinA = vLen(vCross(e1, e2));
            const double cosA = vDot(e1, e2);
            // Clamp cotangent to `[0.02, 8.0]` so `-L` is an M-matrix (guarantees non-negative weights in [0, 1]!)
            const double cotW = 0.5 * std::clamp(cosA / std::max(1e-8, sinA), 0.02, 8.0);
            negL[u][u] += cotW;
            negL[v][v] += cotW;
            negL[u][v] -= cotW;
            negL[v][u] -= cotW;
        };
        addCotEdge(idx[0], idx[1], idx[2]);
        addCotEdge(idx[1], idx[2], idx[0]);
        addCotEdge(idx[2], idx[0], idx[1]);
    }

    // Detect rigid plate vertices on `body` (e.g. an armored character's carapace shell locked 100% to `Spine1`)
    std::vector<uint8_t> isRigidPlateVert(nw, 0);
    if (!opts.forceHeat) {
        std::vector<std::vector<uint32_t>> adj(nw);
        for (size_t i = 0; i < nw; ++i) {
            for (const auto& [col, _] : negL[i]) if (col != i) adj[i].push_back(col);
        }
        for (size_t i = 0; i < nw; ++i) {
            int domJ = -1;
            for (size_t j = 0; j < nj; ++j) if (origW[i][j] > 0.999) { domJ = int(j); break; }
            if (domJ < 0 || adj[i].empty()) continue;
            // Only lock `Spine1` / `Chest` dorsal armor shells (`z < -0.04`) where all neighbors share the exact 100% rigid bone!
            const std::string& jn = rs.jointNames[size_t(domJ)];
            if ((jn == "Spine1" || jn == "Chest" || jn == "Shell") && wPos[i].z < -0.04) {
                bool allSame = true;
                for (uint32_t nb : adj[i]) if (origW[nb][size_t(domJ)] < 0.999) { allSame = false; break; }
                if (allSame) isRigidPlateVert[i] = 1;
            }
        }
    }

    // Baran & Popovic (2007) Eq. (3): Line-of-sight bone heat prior `p_{i,b}` and diagonal conductivity `H_i`!
    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : wPos) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double charHeight = std::max(0.2, bHi.y - bLo.y);
    const double epsDist = 0.015 * charHeight;
    const double epsDigit = 0.004 * charHeight;
    const double cStrength = std::max(0.1, opts.heatStrength) * 1.2;

    std::vector<int> jDigitFam(nj, -1);
    std::vector<int> jSideSign(nj, 0);
    int jLHand = -1, jRHand = -1;
    double hipsYRef = bLo.y + 0.50 * charHeight;
    double chestXRef = 0.0;
    double shoulderHalfW = 0.14 * charHeight;
    for (size_t j = 0; j < nj; ++j) {
        const std::string low = toLowerHeat(rs.jointNames[j]);
        jDigitFam[j] = heatFingerFamily(rs.jointNames[j]);
        if (low.rfind("left", 0) == 0 || low.find("_l") != std::string::npos || low.find(".l") != std::string::npos) jSideSign[j] = +1;
        else if (low.rfind("right", 0) == 0 || low.find("_r") != std::string::npos || low.find(".r") != std::string::npos) jSideSign[j] = -1;
        if (low == "lefthand" || low == "hand_l") jLHand = int(j);
        if (low == "righthand" || low == "hand_r") jRHand = int(j);
        if (low == "hips" || low == "pelvis") { hipsYRef = rs.jointRestWorld[j].y; chestXRef = rs.jointRestWorld[j].x; }
        if (low == "leftarm" || low == "leftupperarm" || low == "upperarm_l") {
            shoulderHalfW = std::max(0.08 * charHeight, std::fabs(rs.jointRestWorld[j].x - chestXRef));
        }
    }

    std::vector<double> Hdiag(nw, 0.0);
    std::vector<std::vector<double>> heatRhs(activeBones.size(), std::vector<double>(nw, 0.0));

    for (size_t i = 0; i < nw; ++i) {
        if (isRigidPlateVert[i]) {
            Hdiag[i] = 1e4 * mass[i];
            for (size_t bi = 0; bi < activeBones.size(); ++bi) {
                heatRhs[bi][i] = Hdiag[i] * origW[i][activeBones[bi]];
            }
            continue;
        }
        const Vec3 pIn = vSub(wPos[i], vScale(wNorm[i], 0.0025 * charHeight));
        int nearestVisBi = -1;
        double nearestVisD = 1e30;
        int nearestAnyBi = 0;
        double nearestAnyD = 1e30;
        double sumH = 0.0;

        for (size_t bi = 0; bi < activeBones.size(); ++bi) {
            const size_t j = activeBones[bi];
            Vec3 foot{};
            const double d = pointToSegmentDist(wPos[i], rs.boneSegments[j].first, rs.boneSegments[j].second, foot);
            if (d < nearestAnyD) { nearestAnyD = d; nearestAnyBi = int(bi); }

            // Parting-seam / anatomical guard:
            // 1) Never allow contralateral limb heat across centerline (> 4cm)
            // 2) Strict hand-sphere reach cap on finger bones so fingers NEVER leak onto thighs/hips/torso!
            // 3) Never allow lower-arm/hand/finger heat into inner torso/hips!
            const std::string& jn = rs.jointNames[j];
            const std::string jLow = toLowerHeat(jn);
            const double dxC = wPos[i].x - chestXRef;
            if (dxC < -0.04 * charHeight && jSideSign[j] > 0) continue;
            if (dxC > 0.04 * charHeight && jSideSign[j] < 0) continue;
            if (jDigitFam[j] >= 0) {
                const int hIdx = (jSideSign[j] >= 0) ? jLHand : jRHand;
                if (hIdx >= 0 && vLen(vSub(wPos[i], rs.jointRestWorld[size_t(hIdx)])) > 0.125 * charHeight) continue;
            }
            const bool isDistalArm = (jDigitFam[j] >= 0) || jLow.find("forearm") != std::string::npos || jLow.find("hand") != std::string::npos;
            if (isDistalArm && std::fabs(dxC) < 0.72 * shoulderHalfW && wPos[i].y < hipsYRef + 0.16 * charHeight) continue;

            const Vec3 rayVec = vSub(foot, pIn);
            const double rLen = vLen(rayVec);
            bool visible = true;
            if (rLen > 0.006 * charHeight) {
                const Vec3 rDir = vScale(rayVec, 1.0 / rLen);
                // Occluded if any surface wall (or joint-closure cap!) blocks `[0.06 * rLen, 0.94 * rLen]`
                if (visBVH.occluded(pIn, rDir, 0.06 * rLen, 0.94 * rLen)) visible = false;
            }
            if (visible) {
                const double epsUse = (jDigitFam[j] >= 0) ? epsDigit : epsDist;
                const double h = (cStrength * mass[i]) / (d * d + epsUse * epsUse);
                sumH += h;
                if (d < nearestVisD) { nearestVisD = d; nearestVisBi = int(bi); }
            }
        }

        const int winnerBi = nearestVisBi >= 0 ? nearestVisBi : nearestAnyBi;
        if (sumH <= 1e-12) {
            sumH = (cStrength * mass[i]) / (nearestAnyD * nearestAnyD + epsDist * epsDist);
        }
        Hdiag[i] = sumH;
        heatRhs[size_t(winnerBi)][i] = sumH;
    }

    // Build shared SPD system matrix `A = -L + diag(H)` once for all bones!
    std::vector<std::vector<std::pair<uint32_t, double>>> Aflat(nw);
    std::vector<double> diagInv(nw, 1.0);
    for (size_t i = 0; i < nw; ++i) {
        negL[i][uint32_t(i)] += Hdiag[i] + 1e-10;
        Aflat[i].assign(negL[i].begin(), negL[i].end());
        diagInv[i] = 1.0 / std::max(1e-12, negL[i][uint32_t(i)]);
    }

    std::vector<std::vector<double>> pureHeatW(nw, std::vector<double>(nj, 0.0));
    for (size_t bi = 0; bi < activeBones.size(); ++bi) {
        const auto col = solveJacobiCG(Aflat, diagInv, heatRhs[bi], 110, 1e-7);
        const size_t j = activeBones[bi];
        for (size_t i = 0; i < nw; ++i) pureHeatW[i][j] = std::max(0.0, col[i]);
    }

    // Optional X-mirror symmetrization on `pureHeatW` (`-X <-> +X`, swapping Left/Right joint names)
    if (opts.mirrorX) {
        std::vector<size_t> mirrorJoint(nj);
        for (size_t j = 0; j < nj; ++j) {
            mirrorJoint[j] = j;
            const std::string flipped = flipSideName(rs.jointNames[j]);
            for (size_t k = 0; k < nj; ++k) if (rs.jointNames[k] == flipped) { mirrorJoint[j] = k; break; }
        }
        MeshVisBVH wBVH;
        wBVH.build(wPos, wTris);
        std::vector<std::vector<double>> symW = pureHeatW;
        for (size_t i = 0; i < nw; ++i) {
            if (isRigidPlateVert[i]) continue;
            const Vec3 mirP{-wPos[i].x, wPos[i].y, wPos[i].z};
            std::array<double, 3> bc{};
            double dist = 0.0;
            const uint32_t ti = wBVH.closestTri(mirP, bc, dist);
            if (dist < 0.025 * charHeight && !wBVH.tris.empty()) {
                const auto& tr = wBVH.tris[ti];
                for (size_t j = 0; j < nj; ++j) {
                    const size_t mj = mirrorJoint[j];
                    const double mw = bc[0] * pureHeatW[tr.i0][mj] +
                                      bc[1] * pureHeatW[tr.i1][mj] +
                                      bc[2] * pureHeatW[tr.i2][mj];
                    symW[i][j] = 0.5 * (pureHeatW[i][j] + mw);
                }
            }
        }
        pureHeatW = std::move(symW);
    }

    // Also compute cotangent-screened Poisson diffused geodesic weights `(-L + alpha M) w = alpha M origW`:
    // This diffuses sharp joint transition bands using the exact cotangent-heat operator while preserving
    // 100% of authored arm/torso parting cuts (`origW`)!
    std::vector<std::vector<double>> cotDiffusedOrigW(nw, std::vector<double>(nj, 0.0));
    if (!opts.forceHeat) {
        const double alphaScreen = 1800.0; // ~24 mm heat diffusion length scale `1 / sqrt(alpha)`!
        std::vector<std::vector<std::pair<uint32_t, double>>> Bflat = Aflat;
        std::vector<double> BdiagInv(nw, 1.0);
        for (size_t i = 0; i < nw; ++i) {
            const double screenDiag = isRigidPlateVert[i] ? (1e5 * mass[i]) : (alphaScreen * mass[i]);
            for (auto& [col, val] : Bflat[i]) {
                if (col == i) {
                    val = (val - Hdiag[i]) + screenDiag;
                    BdiagInv[i] = 1.0 / std::max(1e-12, val);
                }
            }
        }
        for (size_t bi = 0; bi < activeBones.size(); ++bi) {
            const size_t j = activeBones[bi];
            std::vector<double> rhs(nw, 0.0);
            for (size_t i = 0; i < nw; ++i) {
                const double screenDiag = isRigidPlateVert[i] ? (1e5 * mass[i]) : (alphaScreen * mass[i]);
                rhs[i] = screenDiag * origW[i][j];
            }
            const auto col = solveJacobiCG(Bflat, BdiagInv, rhs, 90, 1e-7);
            for (size_t i = 0; i < nw; ++i) cotDiffusedOrigW[i][j] = std::max(0.0, col[i]);
        }
    }

    // Helper to write candidate weights onto `body` + non-rigid supported garment layers and measure stretch!
    auto writeCandidateToGLB = [&](const std::vector<std::vector<double>>& wField, const std::string& pathOut) {
        glbedit::Editor outEd(inputGlb);
        std::vector<std::array<uint16_t, 4>> bodyJ(nRaw);
        std::vector<std::array<float, 4>> bodyW(nRaw);
        for (size_t v = 0; v < nRaw; ++v) {
            // Preserve non-body semantic regions (Rigid/Armor/Hair/Tail/SoftAcc: class >= 2);
            // fused welded DeformableCloth (class == 1 inside main body) keeps `_FORGE_SEMANTIC == 1` for NeDO physics
            // while still receiving smooth geodesic heat weights for static skinning (zero welded-seam shear!).
            if (v >= body.closureStart || (v < body.semanticClass.size() && body.semanticClass[v] >= 2)) {
                bodyJ[v] = body.j4[v];
                bodyW[v] = body.w4[v];
            } else {
                // Enforce hand-sphere cap & individual digit isolation post-diffusion so fingers NEVER pull thighs/hips or adjacent digits!
                std::vector<double> filtered = wField[wOf[v]];
                for (size_t j = 0; j < nj; ++j) {
                    if (jDigitFam[j] >= 0) {
                        const int hIdx = (jSideSign[j] >= 0) ? jLHand : jRHand;
                        if (hIdx >= 0 && vLen(vSub(body.pos[v], rs.jointRestWorld[size_t(hIdx)])) > 0.13 * charHeight) {
                            filtered[j] = 0.0;
                        }
                    }
                }
                size_t domJ = 0;
                double domW = -1.0;
                for (size_t j = 0; j < nj; ++j) if (filtered[j] > domW) { domW = filtered[j]; domJ = j; }
                const int df = jDigitFam[domJ];
                if (df >= 0) {
                    const int ds = jSideSign[domJ];
                    const int handJ = (ds > 0) ? jLHand : jRHand;
                    for (size_t j = 0; j < nj; ++j) {
                        if (!(jDigitFam[j] == df && jSideSign[j] == ds) && int(j) != handJ) {
                            filtered[j] = 0.0;
                        }
                    }
                }
                packTopKWeights(filtered, opts.maxInfluences, opts.cleanThreshold, bodyJ[v], bodyW[v]);
            }
        }
        auto writePrimWeights = [&](size_t mIdx, size_t pIdx,
                                    const std::vector<std::array<uint16_t, 4>>& jArr,
                                    const std::vector<std::array<float, 4>>& wArr) {
            glbedit::Stream jsOut;
            jsOut.componentType = 5123;
            jsOut.components = 4;
            jsOut.type = "VEC4";
            jsOut.count = jArr.size();
            jsOut.values.resize(jArr.size() * 4);
            std::vector<float> wsOut(wArr.size() * 4);
            for (size_t v = 0; v < jArr.size(); ++v) {
                for (int c = 0; c < 4; ++c) {
                    jsOut.values[v * 4 + size_t(c)] = double(jArr[v][size_t(c)]);
                    wsOut[v * 4 + size_t(c)] = wArr[v][size_t(c)];
                }
            }
            J& prim = outEd.json["meshes"][mIdx]["primitives"][pIdx];
            prim["attributes"]["JOINTS_0"] = outEd.add(jsOut, 34962);
            prim["attributes"]["WEIGHTS_0"] = outEd.addFloats(wsOut, "VEC4", 34962);
        };
        writePrimWeights(body.meshIdx, body.primIdx, bodyJ, bodyW);

        // Keep overlying non-rigid, non-Cloth* layers (resting cloth, straps, mantle) synchronized with `body`!
        if (opts.meshName.empty()) {
            for (size_t pi = 0; pi < rs.prims.size(); ++pi) {
                if (pi == targetIdx || rs.prims[pi].isRigid || rs.prims[pi].isClothBoneLayer) continue;
                const auto& lp = rs.prims[pi];
                std::vector<std::array<uint16_t, 4>> lj(lp.pos.size());
                std::vector<std::array<float, 4>> lw(lp.pos.size());
                for (size_t v = 0; v < lp.pos.size(); ++v) {
                    if (v < lp.semanticClass.size() && lp.semanticClass[v] >= 2) {
                        lj[v] = lp.j4[v];
                        lw[v] = lp.w4[v];
                        continue;
                    }
                    std::array<double, 3> bc{};
                    double dist = 0.0;
                    const uint32_t ti = visBVH.closestTri(lp.pos[v], bc, dist);
                    if (dist < 0.08 * charHeight && !visBVH.tris.empty()) {
                        const auto& tr = visBVH.tris[ti];
                        std::vector<double> acc(nj, 0.0);
                        const uint32_t srcV[3] = {tr.i0, tr.i1, tr.i2};
                        for (int k = 0; k < 3; ++k) {
                            for (int c = 0; c < 4; ++c) {
                                acc[bodyJ[srcV[k]][size_t(c)]] += bc[size_t(k)] * bodyW[srcV[k]][size_t(c)];
                            }
                        }
                        packTopKWeights(acc, opts.maxInfluences, opts.cleanThreshold, lj[v], lw[v]);
                    } else {
                        lj[v] = lp.j4[v];
                        lw[v] = lp.w4[v];
                    }
                }
                writePrimWeights(lp.meshIdx, lp.primIdx, lj, lw);
            }
        }
        outEd.write(pathOut);
    };

    if (const auto parent = fs::path(outputGlb).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }

    std::string chosenMethod = "cotangent_bone_heat";
    const std::string candHeatPath = outputGlb + ".heat_cand.glb";
    writeCandidateToGLB(pureHeatW, candHeatPath);
    J auditAfter = measureRigStretchAuditGLB(candHeatPath);

    if (!opts.forceHeat) {
        const std::string candScreenedPath = outputGlb + ".screened_cand.glb";
        writeCandidateToGLB(cotDiffusedOrigW, candScreenedPath);
        const J auditScreened = measureRigStretchAuditGLB(candScreenedPath);

        // Pick whichever candidate achieves lower `edge_stretch_99th` (and fewer parting leaks)!
        const double heatScore = auditAfter.value("edge_stretch_99th", 99.0) +
                                 0.002 * double(auditAfter.value("parting_seam_leaks", 0));
        const double scrScore = auditScreened.value("edge_stretch_99th", 99.0) +
                                0.002 * double(auditScreened.value("parting_seam_leaks", 0));
        if (scrScore < heatScore) {
            forge::renameReplacing(candScreenedPath, outputGlb);
            fs::remove(candHeatPath);
            auditAfter = auditScreened;
            chosenMethod = "cotangent_heat_screened";
        } else {
            forge::renameReplacing(candHeatPath, outputGlb);
            fs::remove(candScreenedPath);
        }
    } else {
        forge::renameReplacing(candHeatPath, outputGlb);
    }

    if (!opts.pictureDir.empty()) {
        const ReviewPoses p1 = loadReviewPoses(outputGlb, auditBefore.value("clip_index", 0), {auditBefore.value("worst_time_s", 0.0)});
        if (!p1.positions.empty()) {
            ReviewScene sc = p1.scene;
            sc.positions = p1.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 22.0; pic.pitchDeg = 10.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / "weights-heat-after.png").string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    const double before99 = auditBefore.value("edge_stretch_99th", 1.0);
    const double after99 = auditAfter.value("edge_stretch_99th", 1.0);
    const size_t unw = auditAfter.value("unweighted_vertices", size_t(0));

    return {
        {"schema", "forge.weights-heat/1"},
        {"ok", unw == 0 && after99 <= before99 + 0.15},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"chosen_method", chosenMethod},
        {"stretch_99th_before", before99},
        {"stretch_99th_after", after99},
        {"mean_frame_stretch_before", auditBefore.value("mean_frame_stretch_99th", 1.0)},
        {"mean_frame_stretch_after", auditAfter.value("mean_frame_stretch_99th", 1.0)},
        {"worst_joint_before", auditBefore.value("worst_joint", "none")},
        {"worst_joint_after", auditAfter.value("worst_joint", "none")},
        {"stretch_by_joint_before", auditBefore["stretch_by_joint"]},
        {"stretch_by_joint_after", auditAfter["stretch_by_joint"]},
        {"unweighted_vertices", unw},
        {"max_influences_per_vertex", auditAfter.value("max_influences_per_vertex", 4)},
        {"max_weight_sum_error", auditAfter.value("max_weight_sum_error", 0.0)},
        {"parting_seam_leaks", auditAfter.value("parting_seam_leaks", 0)},
        {"hint", "Solved cotangent-Laplacian bone-heat weights with BVH line-of-sight occlusion and parting-seam protection."},
        {"next_actions", J::array({"weights --op smooth", "corrective-shapes", "stand-in"})},
    };
}

// ============================================================================
// Card 2: Rule-Driven Skin Weight Operations (`applyWeightEditOpGLB`)
// ============================================================================
nlohmann::json applyWeightEditOpGLB(const std::string& inputGlb,
                                    const std::string& outputGlb,
                                    const WeightEditOptions& opts) {
    const J auditBefore = measureRigStretchAuditGLB(inputGlb);
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses p0 = loadReviewPoses(inputGlb, auditBefore.value("clip_index", 0), {auditBefore.value("worst_time_s", 0.0)});
        if (!p0.positions.empty()) {
            ReviewScene sc = p0.scene;
            sc.positions = p0.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 22.0; pic.pitchDeg = 10.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / ("weights-" + opts.op + "-before.png")).string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }
    glbedit::Editor ed(inputGlb);
    RigSkinScene rs = readRigSkinScene(ed);
    const size_t nj = rs.jointNames.size();
    size_t affectedVertices = 0;

    int targetJointIdx = -1;
    if (!opts.jointName.empty()) {
        for (size_t j = 0; j < nj; ++j) {
            if (rs.jointNames[j] == opts.jointName) { targetJointIdx = int(j); break; }
        }
        if (targetJointIdx < 0) {
            throw std::invalid_argument("weights: unknown joint '" + opts.jointName + "'");
        }
    }

    std::optional<MeshVisBVH> proxMeshBVH;
    if (opts.op == "proximity" && !opts.targetGlb.empty()) {
        const ForgeScene tsc = ForgeScene::loadGLB(opts.targetGlb);
        const Mesh tm = tsc.mergedMesh().toMesh();
        proxMeshBVH.emplace();
        proxMeshBVH->build(tm.positions, tm.triangles);
    }

    for (size_t pi = 0; pi < rs.prims.size(); ++pi) {
        SkinnedPrimData& sp = rs.prims[pi];
        if (!opts.meshName.empty() && sp.name != opts.meshName) continue;
        if (sp.isRigid && opts.meshName.empty() && opts.op != "normalize") continue;

        const size_t nv = sp.pos.size();
        // Expand 4-slot weights into dense `[nv][nj]`
        std::vector<std::vector<double>> dense(nv, std::vector<double>(nj, 0.0));
        for (size_t v = 0; v < nv; ++v) {
            for (int c = 0; c < 4; ++c) {
                if (sp.j4[v][size_t(c)] < nj) dense[v][sp.j4[v][size_t(c)]] += sp.w4[v][size_t(c)];
            }
        }

        // Optional region mask from `mesh.extras.forge_regions`
        std::vector<uint8_t> activeMask(nv, 1);
        if (!opts.region.empty()) {
            activeMask.assign(nv, 0);
            const J& mJson = ed.json["meshes"][sp.meshIdx];
            if (mJson.contains("extras") && mJson["extras"].contains("forge_regions") &&
                mJson["extras"]["forge_regions"].contains(opts.region)) {
                const auto& rj = mJson["extras"]["forge_regions"][opts.region];
                const std::string dom = rj.value("domain", "point");
                if (dom == "point") {
                    for (const J& iv : rj["indices"]) {
                        const size_t idx = iv.get<size_t>();
                        if (idx < nv) activeMask[idx] = 1;
                    }
                } else if (dom == "face") {
                    for (const J& iv : rj["indices"]) {
                        const size_t fi = iv.get<size_t>();
                        if (fi * 3 + 2 < sp.tris.size()) {
                            activeMask[sp.tris[fi * 3]] = 1;
                            activeMask[sp.tris[fi * 3 + 1]] = 1;
                            activeMask[sp.tris[fi * 3 + 2]] = 1;
                        }
                    }
                }
            }
        }

        if (opts.op == "smooth") {
            // Weld coincident UV-seam vertices so weight smoothing never splits UV seams!
            struct QK {
                int64_t x, y, z;
                bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
            };
            struct QH {
                size_t operator()(const QK& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
            };
            std::unordered_map<QK, uint32_t, QH> wMap;
            std::vector<uint32_t> wOf(nv);
            std::vector<std::vector<double>> wDense;
            std::vector<uint8_t> wAct;
            for (size_t v = 0; v < nv; ++v) {
                const Vec3& p = sp.pos[v];
                auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)},
                                                  uint32_t(wDense.size()));
                if (ins) {
                    wDense.push_back(dense[v]);
                    wAct.push_back(activeMask[v]);
                } else if (activeMask[v]) {
                    wAct[it->second] = 1;
                }
                wOf[v] = it->second;
            }
            const size_t nw = wDense.size();
            std::vector<std::vector<uint32_t>> adj(nw);
            for (size_t t = 0; t + 2 < sp.tris.size(); t += 3) {
                const uint32_t tri[3] = {wOf[sp.tris[t]], wOf[sp.tris[t + 1]], wOf[sp.tris[t + 2]]};
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = tri[k], b = tri[(k + 1) % 3];
                    if (a != b) { adj[a].push_back(b); adj[b].push_back(a); }
                }
            }
            const double lam = std::clamp(opts.strength, 0.0, 1.0);
            for (int r = 0; r < std::max(1, opts.rings); ++r) {
                auto nextW = wDense;
                for (size_t u = 0; u < nw; ++u) {
                    if (!wAct[u] || adj[u].empty()) continue;
                    for (size_t j = 0; j < nj; ++j) {
                        double avg = 0.0;
                        for (uint32_t nb : adj[u]) avg += wDense[nb][j];
                        avg /= double(adj[u].size());
                        nextW[u][j] = (1.0 - lam) * wDense[u][j] + lam * avg;
                    }
                }
                wDense.swap(nextW);
            }
            for (size_t v = 0; v < nv; ++v) {
                if (v < sp.closureStart && activeMask[v]) dense[v] = wDense[wOf[v]];
            }
        } else if (opts.op == "mirror") {
            std::vector<size_t> mirrorJ(nj);
            for (size_t j = 0; j < nj; ++j) {
                mirrorJ[j] = j;
                const std::string fl = flipSideName(rs.jointNames[j]);
                for (size_t k = 0; k < nj; ++k) if (rs.jointNames[k] == fl) { mirrorJ[j] = k; break; }
            }
            MeshVisBVH bvh;
            bvh.build(sp.pos, sp.tris);
            auto copyDense = dense;
            for (size_t v = 0; v < nv; ++v) {
                if (!activeMask[v] || sp.pos[v].x >= -1e-4) continue; // mirror +X onto -X (and symmetrize)
                std::array<double, 3> bc{};
                double dist = 0.0;
                const uint32_t ti = bvh.closestTri({-sp.pos[v].x, sp.pos[v].y, sp.pos[v].z}, bc, dist);
                if (dist < 0.06 && !bvh.tris.empty()) {
                    const auto& tr = bvh.tris[ti];
                    for (size_t j = 0; j < nj; ++j) {
                        const size_t mj = mirrorJ[j];
                        dense[v][j] = bc[0] * copyDense[tr.i0][mj] +
                                      bc[1] * copyDense[tr.i1][mj] +
                                      bc[2] * copyDense[tr.i2][mj];
                    }
                }
            }
        } else if (opts.op == "proximity") {
            if (targetJointIdx < 0) throw std::invalid_argument("weights --op proximity requires --joint JOINT");
            const double dMin = std::max(0.0, opts.minDistMm * 1e-3);
            const double dMax = std::max(dMin + 1e-4, opts.maxDistMm * 1e-3);
            const double blend = std::clamp(opts.strength, 0.0, 1.0);
            for (size_t v = 0; v < nv; ++v) {
                if (!activeMask[v]) continue;
                double d = 0.0;
                if (proxMeshBVH) {
                    std::array<double, 3> bc{};
                    proxMeshBVH->closestTri(sp.pos[v], bc, d);
                } else {
                    Vec3 foot{};
                    d = pointToSegmentDist(sp.pos[v],
                                           rs.boneSegments[size_t(targetJointIdx)].first,
                                           rs.boneSegments[size_t(targetJointIdx)].second,
                                           foot);
                }
                const double t = 1.0 - std::clamp((d - dMin) / (dMax - dMin), 0.0, 1.0);
                const double wTarget = blend * t * t * (3.0 - 2.0 * t);
                for (size_t j = 0; j < nj; ++j) dense[v][j] *= (1.0 - wTarget);
                dense[v][size_t(targetJointIdx)] += wTarget;
            }
        } else if (opts.op == "gradient") {
            if (targetJointIdx < 0) throw std::invalid_argument("weights --op gradient requires --joint JOINT");
            const double span = ( std::fabs(opts.toM - opts.fromM) < 1e-6 ) ? 1.0 : (opts.toM - opts.fromM);
            const double blend = std::clamp(opts.strength, 0.0, 1.0);
            for (size_t v = 0; v < nv; ++v) {
                if (!activeMask[v]) continue;
                const double coord = opts.axis == "x" ? sp.pos[v].x : (opts.axis == "z" ? sp.pos[v].z : sp.pos[v].y);
                const double t = std::clamp((coord - opts.fromM) / span, 0.0, 1.0);
                const double wTarget = blend * t * t * (3.0 - 2.0 * t);
                for (size_t j = 0; j < nj; ++j) dense[v][j] *= (1.0 - wTarget);
                dense[v][size_t(targetJointIdx)] += wTarget;
            }
        } else if (opts.op != "normalize" && opts.op != "limit" && opts.op != "clean") {
            throw std::invalid_argument("weights: unknown --op '" + opts.op + "'");
        }

        const int kLimit = opts.op == "limit" ? std::clamp(opts.maxInfluences, 1, 4) : 4;
        const double cleanMin = opts.op == "clean" ? std::max(0.0, opts.threshold) : 1e-5;
        glbedit::Stream jsOut;
        jsOut.componentType = 5123;
        jsOut.components = 4;
        jsOut.type = "VEC4";
        jsOut.count = nv;
        jsOut.values.resize(nv * 4);
        std::vector<float> wsOut(nv * 4);

        for (size_t v = 0; v < nv; ++v) {
            std::array<uint16_t, 4> jOut = sp.j4[v];
            std::array<float, 4> wOut = sp.w4[v];
            if (activeMask[v]) {
                packTopKWeights(dense[v], kLimit, cleanMin, jOut, wOut);
                bool changed = (opts.op == "mirror" && sp.pos[v].x < -1e-4) || opts.op == "normalize";
                if (!changed) {
                    for (size_t j = 0; j < nj; ++j) {
                        double oldW = 0.0, newW = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            if (sp.j4[v][size_t(c)] == j) oldW += sp.w4[v][size_t(c)];
                            if (jOut[size_t(c)] == j) newW += wOut[size_t(c)];
                        }
                        if (std::fabs(newW - oldW) > 1e-4) { changed = true; break; }
                    }
                }
                if (changed) ++affectedVertices;
            }
            for (int c = 0; c < 4; ++c) {
                jsOut.values[v * 4 + size_t(c)] = double(jOut[size_t(c)]);
                wsOut[v * 4 + size_t(c)] = wOut[size_t(c)];
            }
        }
        J& prim = ed.json["meshes"][sp.meshIdx]["primitives"][sp.primIdx];
        prim["attributes"]["JOINTS_0"] = ed.add(jsOut, 34962);
        prim["attributes"]["WEIGHTS_0"] = ed.addFloats(wsOut, "VEC4", 34962);
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".wop.tmp.glb") : outputGlb;
    if (const auto parent = fs::path(staged).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    const J auditAfter = measureRigStretchAuditGLB(outputGlb);
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewPoses p1 = loadReviewPoses(outputGlb, 0, {auditAfter.value("worst_time_s", 0.0)});
        if (!p1.positions.empty()) {
            ReviewScene sc = p1.scene;
            sc.positions = p1.positions[0];
            ReviewPictureOptions pic;
            pic.yawDeg = 22.0; pic.pitchDeg = 10.0; pic.clay = true;
            writeReviewPNG((fs::path(opts.pictureDir) / ("weights-" + opts.op + "-after.png")).string(),
                           pic.width, pic.height, 3, renderReviewPicture(sc, pic));
        }
    }

    return {
        {"schema", "forge.weights/1"},
        {"ok", auditAfter.value("unweighted_vertices", 99) == 0 && auditAfter.value("max_weight_sum_error", 1.0) < 1e-3},
        {"visual_approval", false},
        {"op", opts.op},
        {"source", inputGlb},
        {"output", outputGlb},
        {"affected_vertices", affectedVertices},
        {"max_influences_per_vertex", auditAfter.value("max_influences_per_vertex", 0)},
        {"max_weight_sum_error", auditAfter.value("max_weight_sum_error", 0.0)},
        {"unweighted_vertices", auditAfter.value("unweighted_vertices", 0)},
        {"stretch_99th_before", auditBefore.value("edge_stretch_99th", 1.0)},
        {"stretch_99th_after", auditAfter.value("edge_stretch_99th", 1.0)},
        {"hint", "Applied weight operation and re-normalized vertex skin weights cleanly."},
        {"next_actions", J::array({"corrective-shapes", "stand-in"})},
    };
}

} // namespace forge::blender
