#include "forge/Portable.hpp"
#include "forge/blender/ScatterAndSdfOps.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;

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

using Quat = std::array<double, 4>; // (x, y, z, w)
Quat qIdent() { return {0.0, 0.0, 0.0, 1.0}; }
Quat qNorm(Quat q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return n > 1e-15 ? Quat{q[0] / n, q[1] / n, q[2] / n, q[3] / n} : qIdent();
}
Quat qMul(Quat a, Quat b) {
    return {
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    };
}
Quat qAxisAngle(Vec3 ax, double rad) {
    ax = vNorm(ax, {0, 1, 0});
    const double s = std::sin(0.5 * rad);
    return qNorm({ax.x * s, ax.y * s, ax.z * s, std::cos(0.5 * rad)});
}
Quat qFromUpToNormal(Vec3 n) {
    n = vNorm(n, {0, 1, 0});
    const Vec3 up{0.0, 1.0, 0.0};
    const double d = vDot(up, n);
    if (d > 0.999999) return qIdent();
    if (d < -0.999999) return {1.0, 0.0, 0.0, 0.0};
    const Vec3 c = vCross(up, n);
    return qNorm({c.x, c.y, c.z, 1.0 + d});
}
Vec3 qRot(Quat q, Vec3 v) {
    const Vec3 u{q[0], q[1], q[2]};
    const double s = q[3];
    const Vec3 uv = vCross(u, v);
    const Vec3 uuv = vCross(u, uv);
    return vAdd(v, vScale(vAdd(vScale(uv, s), uuv), 2.0));
}

Vec3 closestPtTri(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 ab = vSub(b, a), ac = vSub(c, a), ap = vSub(p, a);
    const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const Vec3 bp = vSub(p, b);
    const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return vAdd(a, vScale(ab, d1 / (d1 - d3)));
    const Vec3 cp = vSub(p, c);
    const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return vAdd(a, vScale(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return vAdd(b, vScale(vSub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    const double denom = 1.0 / (va + vb + vc);
    return vAdd(a, vAdd(vScale(ab, vb * denom), vScale(ac, vc * denom)));
}

// ============================================================================
// Fast Triangle BVH + 5-Ray Parity Signed Distance Evaluator
// ============================================================================
struct SdfTriBVH {
    struct Tri {
        Vec3 a, b, c, nrm, centroid;
        uint32_t origFace{0};
    };
    struct Node {
        Vec3 bmin{}, bmax{};
        int left{-1}, right{-1};
        int start{0}, count{0};
    };
    std::vector<Tri> tris;
    std::vector<int> order;
    std::vector<Node> nodes;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};

    void buildFromForgeMesh(const ForgeMesh& fm) {
        tris.clear();
        order.clear();
        nodes.clear();
        lo = {1e30, 1e30, 1e30};
        hi = {-1e30, -1e30, -1e30};
        for (const Vec3& p : fm.positions) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const uint32_t nf = uint32_t(fm.numFaces());
        for (uint32_t f = 0; f < nf; ++f) {
            const uint32_t deg = fm.faceDegree(f);
            if (deg < 3) continue;
            const uint32_t cs = fm.faceCornerStart(f);
            const Vec3 v0 = fm.positions[fm.cornerVerts[cs]];
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                const Vec3 v1 = fm.positions[fm.cornerVerts[cs + k]];
                const Vec3 v2 = fm.positions[fm.cornerVerts[cs + k + 1]];
                const Vec3 cr = vCross(vSub(v1, v0), vSub(v2, v0));
                if (vLen2(cr) < 1e-18) continue;
                tris.push_back({v0, v1, v2, vNorm(cr), vScale(vAdd(v0, vAdd(v1, v2)), 1.0 / 3.0), f});
            }
        }
        order.resize(tris.size());
        std::iota(order.begin(), order.end(), 0);
        if (!tris.empty()) buildRec(0, int(tris.size()));
    }

    int buildRec(int s, int e) {
        const int idx = int(nodes.size());
        nodes.push_back({});
        Vec3 mn{1e30, 1e30, 1e30}, mx{-1e30, -1e30, -1e30};
        Vec3 cmin{1e30, 1e30, 1e30}, cmax{-1e30, -1e30, -1e30};
        for (int i = s; i < e; ++i) {
            const Tri& t = tris[size_t(order[size_t(i)])];
            for (const Vec3& v : {t.a, t.b, t.c}) {
                mn = {std::min(mn.x, v.x), std::min(mn.y, v.y), std::min(mn.z, v.z)};
                mx = {std::max(mx.x, v.x), std::max(mx.y, v.y), std::max(mx.z, v.z)};
            }
            cmin = {std::min(cmin.x, t.centroid.x), std::min(cmin.y, t.centroid.y), std::min(cmin.z, t.centroid.z)};
            cmax = {std::max(cmax.x, t.centroid.x), std::max(cmax.y, t.centroid.y), std::max(cmax.z, t.centroid.z)};
        }
        nodes[size_t(idx)].bmin = mn;
        nodes[size_t(idx)].bmax = mx;
        const int cnt = e - s;
        if (cnt <= 8) {
            nodes[size_t(idx)].start = s;
            nodes[size_t(idx)].count = cnt;
            return idx;
        }
        const Vec3 ext = vSub(cmax, cmin);
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;
        const int mid = s + cnt / 2;
        std::nth_element(order.begin() + s, order.begin() + mid, order.begin() + e, [&](int ia, int ib) {
            const Vec3& ca = tris[size_t(ia)].centroid;
            const Vec3& cb = tris[size_t(ib)].centroid;
            return axis == 0 ? ca.x < cb.x : (axis == 1 ? ca.y < cb.y : ca.z < cb.z);
        });
        const int l = buildRec(s, mid);
        const int r = buildRec(mid, e);
        nodes[size_t(idx)].left = l;
        nodes[size_t(idx)].right = r;
        return idx;
    }

    static double boxDist2(Vec3 p, Vec3 mn, Vec3 mx) {
        const double dx = p.x < mn.x ? mn.x - p.x : (p.x > mx.x ? p.x - mx.x : 0.0);
        const double dy = p.y < mn.y ? mn.y - p.y : (p.y > mx.y ? p.y - mx.y : 0.0);
        const double dz = p.z < mn.z ? mn.z - p.z : (p.z > mx.z ? p.z - mx.z : 0.0);
        return dx * dx + dy * dy + dz * dz;
    }

    double closest(Vec3 p, Vec3* outPt = nullptr, Vec3* outNrm = nullptr, uint32_t* outFace = nullptr) const {
        if (nodes.empty()) return 1e30;
        double best2 = 1e30;
        Vec3 bp = p, bn{0, 1, 0};
        uint32_t bf = 0;
        auto rec = [&](auto&& self, int ni) -> void {
            const Node& nd = nodes[size_t(ni)];
            if (boxDist2(p, nd.bmin, nd.bmax) >= best2) return;
            if (nd.count > 0) {
                for (int i = 0; i < nd.count; ++i) {
                    const Tri& t = tris[size_t(order[size_t(nd.start + i)])];
                    const Vec3 cp = closestPtTri(p, t.a, t.b, t.c);
                    const double d2 = vLen2(vSub(p, cp));
                    if (d2 < best2) {
                        best2 = d2;
                        bp = cp;
                        bn = t.nrm;
                        bf = t.origFace;
                    }
                }
                return;
            }
            const double dl = boxDist2(p, nodes[size_t(nd.left)].bmin, nodes[size_t(nd.left)].bmax);
            const double dr = boxDist2(p, nodes[size_t(nd.right)].bmin, nodes[size_t(nd.right)].bmax);
            if (dl < dr) {
                self(self, nd.left);
                if (dr < best2) self(self, nd.right);
            } else {
                self(self, nd.right);
                if (dl < best2) self(self, nd.left);
            }
        };
        rec(rec, 0);
        if (outPt) *outPt = bp;
        if (outNrm) *outNrm = bn;
        if (outFace) *outFace = bf;
        return std::sqrt(best2);
    }

    int countHits(Vec3 orig, Vec3 dir) const {
        if (nodes.empty()) return 0;
        const Vec3 invD{
            std::fabs(dir.x) > 1e-12 ? 1.0 / dir.x : 1e12,
            std::fabs(dir.y) > 1e-12 ? 1.0 / dir.y : 1e12,
            std::fabs(dir.z) > 1e-12 ? 1.0 / dir.z : 1e12,
        };
        int hits = 0;
        auto rec = [&](auto&& self, int ni) -> void {
            const Node& nd = nodes[size_t(ni)];
            double tmin = 0.0, tmax = 1e30;
            for (int a = 0; a < 3; ++a) {
                const double o = a == 0 ? orig.x : (a == 1 ? orig.y : orig.z);
                const double mn = a == 0 ? nd.bmin.x : (a == 1 ? nd.bmin.y : nd.bmin.z);
                const double mx = a == 0 ? nd.bmax.x : (a == 1 ? nd.bmax.y : nd.bmax.z);
                const double iv = a == 0 ? invD.x : (a == 1 ? invD.y : invD.z);
                double t1 = (mn - o) * iv, t2 = (mx - o) * iv;
                if (t1 > t2) std::swap(t1, t2);
                tmin = std::max(tmin, t1);
                tmax = std::min(tmax, t2);
                if (tmax < tmin) return;
            }
            if (nd.count > 0) {
                for (int i = 0; i < nd.count; ++i) {
                    const Tri& tr = tris[size_t(order[size_t(nd.start + i)])];
                    const Vec3 e1 = vSub(tr.b, tr.a), e2 = vSub(tr.c, tr.a);
                    const Vec3 h = vCross(dir, e2);
                    const double det = vDot(e1, h);
                    if (std::fabs(det) < 1e-12) continue;
                    const double f = 1.0 / det;
                    const Vec3 s = vSub(orig, tr.a);
                    const double u = f * vDot(s, h);
                    if (u < 0.0 || u > 1.0) continue;
                    const Vec3 q = vCross(s, e1);
                    const double v = f * vDot(dir, q);
                    if (v < 0.0 || u + v > 1.0) continue;
                    if (f * vDot(e2, q) > 1e-7) ++hits;
                }
                return;
            }
            self(self, nd.left);
            self(self, nd.right);
        };
        rec(rec, 0);
        return hits;
    }

    bool isInside(Vec3 p) const {
        if (p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x > hi.x || p.y > hi.y || p.z > hi.z) return false;
        static const std::array<Vec3, 5> kDirs = {{
            vNorm({0.891, 0.231, 0.391}),
            vNorm({-0.812, 0.411, -0.414}),
            vNorm({0.217, -0.883, 0.416}),
            vNorm({-0.319, 0.219, 0.922}),
            vNorm({0.413, 0.771, -0.485}),
        }};
        int insideVotes = 0;
        for (const Vec3& d : kDirs) {
            if ((countHits(p, d) % 2) == 1) ++insideVotes;
        }
        return insideVotes >= 3;
    }

    double signedDistance(Vec3 p) const {
        const double d = closest(p);
        return isInside(p) ? -d : d;
    }
};

struct InstanceTransform {
    Vec3 pos{};
    Quat rot{0, 0, 0, 1};
    Vec3 scale{1, 1, 1};
};

// Generate Bridson/dart Poisson-disk instances on `surface`
std::vector<InstanceTransform> sampleScatterTransforms(const ForgeMesh& surf,
                                                       const ScatterOptions& opts,
                                                       const ForgeMesh* proxMesh,
                                                       double& outMinSpacingAchievedM) {
    ForgeMesh sm = surf;
    sm.buildTopology();
    const size_t np = sm.numPoints();
    const size_t nf = sm.numFaces();
    if (np == 0 || nf == 0) return {};

    // 1. Compute per-point density weight `[0, 1]`
    std::vector<double> density(np, 1.0);
    if (!opts.region.empty()) {
        std::fill(density.begin(), density.end(), 0.0);
        if (const auto* rl = sm.findAttribute(AttrDomain::Point, "region:" + opts.region)) {
            for (size_t i = 0; i < np && i < rl->idata.size(); ++i) if (rl->idata[i] != 0) density[i] = 1.0;
        } else if (const auto* rf = sm.findAttribute(AttrDomain::Face, "region:" + opts.region)) {
            for (uint32_t f = 0; f < nf && f < rf->idata.size(); ++f) {
                if (rf->idata[f] != 0) {
                    const uint32_t cs = sm.faceCornerStart(f), deg = sm.faceDegree(f);
                    for (uint32_t k = 0; k < deg; ++k) density[sm.cornerVerts[cs + k]] = 1.0;
                }
            }
        }
    }
    if (!opts.densityAttr.empty()) {
        if (const auto* dl = sm.findAttribute(AttrDomain::Point, opts.densityAttr)) {
            for (size_t i = 0; i < np && i < dl->fdata.size(); ++i) {
                density[i] *= std::clamp(dl->fdata[i], 0.0, 1.0);
            }
        }
    }
    if (proxMesh && proxMesh->numFaces() > 0) {
        SdfTriBVH pbvh;
        pbvh.buildFromForgeMesh(*proxMesh);
        const double maxPM = std::max(1e-4, opts.proximityMaxMm * 1e-3);
        for (size_t i = 0; i < np; ++i) {
            const double d = pbvh.closest(sm.positions[i]);
            const double w = std::clamp(1.0 - d / maxPM, 0.0, 1.0);
            density[i] *= w;
        }
    }
    // Attribute diffusion (`blurRings` graph-Laplacian iterations)
    for (int ring = 0; ring < opts.blurRings; ++ring) {
        std::vector<double> next = density;
        for (size_t i = 0; i < np; ++i) {
            if (sm.pointEdges[i].empty()) continue;
            double sum = density[i];
            for (uint32_t ei : sm.pointEdges[i]) {
                const uint32_t nb = sm.edges[ei].v0 == i ? sm.edges[ei].v1 : sm.edges[ei].v0;
                sum += density[nb];
            }
            next[i] = sum / double(sm.pointEdges[i].size() + 1);
        }
        density.swap(next);
    }

    const double minDistM = std::max(0.0005, opts.minSpacingMm * 1e-3);
    const double cell = minDistM;
    const int maxEmit = std::max(1, opts.maxCount);
    const double cosMaxSlope = std::cos(std::clamp(opts.maxSlopeDeg, 0.0, 180.0) * kPi / 180.0);
    const double normalOffM = opts.normalOffsetMm * 1e-3;

    struct CellKey {
        int64_t x, y, z;
        bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
    };
    std::unordered_map<CellKey, std::vector<size_t>, CellHash> spatial;
    std::vector<InstanceTransform> accepted;

    auto tooClose = [&](Vec3 p) {
        const int64_t cx = std::llround(std::floor(p.x / cell));
        const int64_t cy = std::llround(std::floor(p.y / cell));
        const int64_t cz = std::llround(std::floor(p.z / cell));
        for (int64_t dz = -1; dz <= 1; ++dz) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    auto it = spatial.find({cx + dx, cy + dy, cz + dz});
                    if (it == spatial.end()) continue;
                    for (size_t idx : it->second) {
                        if (vLen2(vSub(p, accepted[idx].pos)) < minDistM * minDistM) return true;
                    }
                }
            }
        }
        return false;
    };
    auto insertPt = [&](const InstanceTransform& tr) {
        const int64_t cx = std::llround(std::floor(tr.pos.x / cell));
        const int64_t cy = std::llround(std::floor(tr.pos.y / cell));
        const int64_t cz = std::llround(std::floor(tr.pos.z / cell));
        spatial[{cx, cy, cz}].push_back(accepted.size());
        accepted.push_back(tr);
    };

    std::mt19937_64 rng(opts.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto makeInstance = [&](Vec3 p, Vec3 nrm) {
        InstanceTransform inst;
        inst.pos = vAdd(p, vScale(nrm, normalOffM));
        Quat q = opts.alignToNormal ? qFromUpToNormal(nrm) : qIdent();
        if (opts.randomYaw) {
            q = qMul(q, qAxisAngle({0, 1, 0}, u01(rng) * 2.0 * kPi));
        }
        if (opts.tiltJitterDeg > 1e-4) {
            const double tiltRad = (u01(rng) * 2.0 - 1.0) * opts.tiltJitterDeg * kPi / 180.0;
            const double az = u01(rng) * 2.0 * kPi;
            q = qMul(q, qAxisAngle({std::cos(az), 0.0, std::sin(az)}, tiltRad));
        }
        inst.rot = qNorm(q);
        const double sc = opts.scaleMin + (opts.scaleMax - opts.scaleMin) * u01(rng);
        inst.scale = {sc, sc, sc};
        return inst;
    };

    if (opts.mode == "volume") {
        SdfTriBVH bvh;
        bvh.buildFromForgeMesh(sm);
        const int maxTrials = maxEmit * 45;
        for (int t = 0; t < maxTrials && int(accepted.size()) < maxEmit; ++t) {
            const Vec3 cand{
                bvh.lo.x + (bvh.hi.x - bvh.lo.x) * u01(rng),
                bvh.lo.y + (bvh.hi.y - bvh.lo.y) * u01(rng),
                bvh.lo.z + (bvh.hi.z - bvh.lo.z) * u01(rng),
            };
            if (tooClose(cand)) continue;
            if (!bvh.isInside(cand)) continue;
            insertPt(makeInstance(cand, {0, 1, 0}));
        }
    } else {
        // Build area * density weighted triangle table
        struct WeightedTri {
            uint32_t ia, ib, ic;
            Vec3 nrm;
            double weight;
        };
        std::vector<WeightedTri> wTris;
        std::vector<double> cdf;
        double cum = 0.0;
        const auto ptNormals = sm.computePointNormals();
        for (uint32_t f = 0; f < nf; ++f) {
            const uint32_t deg = sm.faceDegree(f);
            if (deg < 3) continue;
            const uint32_t cs = sm.faceCornerStart(f);
            const uint32_t v0 = sm.cornerVerts[cs];
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                const uint32_t v1 = sm.cornerVerts[cs + k];
                const uint32_t v2 = sm.cornerVerts[cs + k + 1];
                const Vec3 cr = vCross(vSub(sm.positions[v1], sm.positions[v0]),
                                       vSub(sm.positions[v2], sm.positions[v0]));
                const double area = 0.5 * vLen(cr);
                if (area < 1e-12) continue;
                const Vec3 fn = vScale(cr, 0.5 / area);
                if (fn.y < cosMaxSlope) continue;
                const double dAvg = (density[v0] + density[v1] + density[v2]) / 3.0;
                if (dAvg <= 1e-5) continue;
                cum += area * dAvg;
                wTris.push_back({v0, v1, v2, fn, area * dAvg});
                cdf.push_back(cum);
            }
        }
        if (!wTris.empty() && cum > 0.0) {
            const int maxTrials = std::max(800, maxEmit * 36);
            for (int t = 0; t < maxTrials && int(accepted.size()) < maxEmit; ++t) {
                const double r = u01(rng) * cum;
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
                const size_t ti = std::min(wTris.size() - 1, size_t(it - cdf.begin()));
                const auto& wt = wTris[ti];
                double r1 = std::sqrt(u01(rng));
                double r2 = u01(rng);
                const double wa = 1.0 - r1, wb = r1 * (1.0 - r2), wc = r1 * r2;
                const double dSample = wa * density[wt.ia] + wb * density[wt.ib] + wc * density[wt.ic];
                if (u01(rng) > dSample) continue;
                const Vec3 p = vAdd(vScale(sm.positions[wt.ia], wa),
                                    vAdd(vScale(sm.positions[wt.ib], wb), vScale(sm.positions[wt.ic], wc)));
                if (tooClose(p)) continue;
                const Vec3 nInterp = vNorm(vAdd(vScale(ptNormals[wt.ia], wa),
                                                vAdd(vScale(ptNormals[wt.ib], wb), vScale(ptNormals[wt.ic], wc))),
                                           wt.nrm);
                insertPt(makeInstance(p, nInterp));
            }
        }
    }

    outMinSpacingAchievedM = accepted.size() < 2 ? minDistM : 1e30;
    for (size_t i = 0; i < accepted.size(); ++i) {
        for (size_t j = i + 1; j < accepted.size(); ++j) {
            outMinSpacingAchievedM = std::min(outMinSpacingAchievedM, vLen(vSub(accepted[i].pos, accepted[j].pos)));
        }
    }
    return accepted;
}

ForgeMesh realizeInstancesToForgeMesh(const ForgeMesh& surf,
                                      const ForgeMesh& proto,
                                      const std::vector<InstanceTransform>& instances,
                                      size_t& outOverlapCount) {
    // Estimate prototype bounding radius to audit inter-instance overlaps
    Vec3 pLo{1e30, 1e30, 1e30}, pHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : proto.positions) {
        pLo = {std::min(pLo.x, p.x), std::min(pLo.y, p.y), std::min(pLo.z, p.z)};
        pHi = {std::max(pHi.x, p.x), std::max(pHi.y, p.y), std::max(pHi.z, p.z)};
    }
    const double protoRad = 0.42 * std::max({0.0, pHi.x - pLo.x, pHi.z - pLo.z});
    outOverlapCount = 0;
    for (size_t i = 0; i < instances.size(); ++i) {
        for (size_t j = i + 1; j < instances.size(); ++j) {
            const double req = protoRad * (instances[i].scale.x + instances[j].scale.x) * 0.85;
            if (req > 0.0 && vLen(vSub(instances[i].pos, instances[j].pos)) < req) ++outOverlapCount;
        }
    }

    ForgeMesh combined = surf;
    const size_t pnp = proto.numPoints();
    const size_t pnf = proto.numFaces();
    for (const auto& inst : instances) {
        const uint32_t vBase = uint32_t(combined.positions.size());
        for (size_t v = 0; v < pnp; ++v) {
            const Vec3 sp{proto.positions[v].x * inst.scale.x,
                          proto.positions[v].y * inst.scale.y,
                          proto.positions[v].z * inst.scale.z};
            combined.positions.push_back(vAdd(inst.pos, qRot(inst.rot, sp)));
        }
        for (uint32_t f = 0; f < pnf; ++f) {
            const uint32_t cs = proto.faceCornerStart(f), deg = proto.faceDegree(f);
            for (uint32_t k = 0; k < deg; ++k) {
                combined.cornerVerts.push_back(vBase + proto.cornerVerts[cs + k]);
            }
            combined.faceOffsets.push_back(uint32_t(combined.cornerVerts.size()));
        }
    }
    combined.buildTopology();
    combined.modified = true;
    return combined;
}

double computeSignedMeshVolume(const ForgeMesh& fm) {
    double vol6 = 0.0;
    const uint32_t nf = uint32_t(fm.numFaces());
    for (uint32_t f = 0; f < nf; ++f) {
        const uint32_t deg = fm.faceDegree(f);
        if (deg < 3) continue;
        const uint32_t cs = fm.faceCornerStart(f);
        const Vec3 a = fm.positions[fm.cornerVerts[cs]];
        for (uint32_t k = 1; k + 1 < deg; ++k) {
            const Vec3 b = fm.positions[fm.cornerVerts[cs + k]];
            const Vec3 c = fm.positions[fm.cornerVerts[cs + k + 1]];
            vol6 += vDot(a, vCross(b, c));
        }
    }
    return std::fabs(vol6) / 6.0;
}

} // namespace

// ============================================================================
// Card 1: `scatter` + `EXT_mesh_gpu_instancing`
// ============================================================================
nlohmann::json scatterInstancesInMemory(const ForgeMesh& surface,
                                        const ForgeMesh& proto,
                                        const ScatterOptions& opts,
                                        ForgeMesh& outRealized) {
    std::optional<ForgeMesh> prox;
    if (!opts.proximityGlb.empty() && fs::exists(opts.proximityGlb)) {
        prox = ForgeScene::loadGLB(opts.proximityGlb).mergedMesh();
    }
    double minSpM = 0.0;
    const auto instances = sampleScatterTransforms(surface, opts, prox ? &(*prox) : nullptr, minSpM);
    size_t overlaps = 0;
    outRealized = realizeInstancesToForgeMesh(surface, proto, instances, overlaps);
    const size_t protoTris = proto.summarizeTopology().triangles;
    return {
        {"schema", "forge.scatter/1"},
        {"ok", !instances.empty()},
        {"visual_approval", false},
        {"mode", opts.mode},
        {"instance_count", instances.size()},
        {"target_spacing_mm", round4(opts.minSpacingMm)},
        {"min_spacing_achieved_mm", round4(minSpM * 1000.0)},
        {"overlap_count", overlaps},
        {"proto_triangles", protoTris},
        {"effective_triangles", instances.size() * protoTris},
        {"instanced_extension", opts.realizeInstances ? "realized" : "EXT_mesh_gpu_instancing"},
        {"hint", "Distributed Poisson-disk instances aligned to surface normals with minimum-spacing dart rejection."},
        {"next_actions", J::array({"mesh-analyze", "render --path-trace"})},
    };
}

nlohmann::json scatterInstancesGLB(const std::string& surfaceGlb,
                                   const std::string& outputGlb,
                                   const ScatterOptions& opts) {
    if (opts.protoGlb.empty() || !fs::exists(opts.protoGlb)) {
        throw std::invalid_argument("scatter requires an existing --proto PROTO.glb");
    }
    const ForgeScene surfScene = ForgeScene::loadGLB(surfaceGlb);
    const ForgeMesh surfMesh = surfScene.mergedMesh(opts.targetMesh);
    const ForgeScene protoScene = ForgeScene::loadGLB(opts.protoGlb);
    const ForgeMesh protoMesh = protoScene.mergedMesh();

    std::optional<ForgeMesh> proxMesh;
    if (!opts.proximityGlb.empty() && fs::exists(opts.proximityGlb)) {
        proxMesh = ForgeScene::loadGLB(opts.proximityGlb).mergedMesh();
    }

    double minSpM = 0.0;
    const auto instances = sampleScatterTransforms(surfMesh, opts, proxMesh ? &(*proxMesh) : nullptr, minSpM);
    size_t overlaps = 0;
    const ForgeMesh realizedPreview = realizeInstancesToForgeMesh(surfMesh, protoMesh, instances, overlaps);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(surfMesh, (fs::path(opts.pictureDir) / "scatter-before.png").string());
        renderForgeMeshReviewPNG(realizedPreview, (fs::path(opts.pictureDir) / "scatter-after.png").string());
    }

    glbedit::Editor ed(surfaceGlb);
    J& js = ed.json;
    if (!js.contains("meshes")) js["meshes"] = J::array();
    if (!js.contains("nodes")) js["nodes"] = J::array();
    if (!js.contains("materials")) js["materials"] = J::array();

    // Build prototype glTF mesh primitive from `protoMesh`
    const Mesh triProto = protoMesh.toMesh();
    const size_t pnv = triProto.positions.size();
    std::vector<float> pPos(pnv * 3), pNrm(pnv * 3, 0.f);
    for (size_t t = 0; t + 2 < triProto.triangles.size(); t += 3) {
        const uint32_t ia = triProto.triangles[t], ib = triProto.triangles[t + 1], ic = triProto.triangles[t + 2];
        const Vec3 fn = vCross(vSub(triProto.positions[ib], triProto.positions[ia]),
                               vSub(triProto.positions[ic], triProto.positions[ia]));
        for (uint32_t idx : {ia, ib, ic}) {
            pNrm[idx * 3 + 0] += float(fn.x);
            pNrm[idx * 3 + 1] += float(fn.y);
            pNrm[idx * 3 + 2] += float(fn.z);
        }
    }
    for (size_t v = 0; v < pnv; ++v) {
        pPos[v * 3 + 0] = float(triProto.positions[v].x);
        pPos[v * 3 + 1] = float(triProto.positions[v].y);
        pPos[v * 3 + 2] = float(triProto.positions[v].z);
        const Vec3 n = vNorm({pNrm[v * 3 + 0], pNrm[v * 3 + 1], pNrm[v * 3 + 2]}, {0, 1, 0});
        pNrm[v * 3 + 0] = float(n.x);
        pNrm[v * 3 + 1] = float(n.y);
        pNrm[v * 3 + 2] = float(n.z);
    }
    const size_t matIdx = js["materials"].size();
    js["materials"].push_back({
        {"name", "forge_scatter_instance"},
        {"pbrMetallicRoughness", {{"baseColorFactor", {0.58, 0.56, 0.52, 1.0}}, {"metallicFactor", 0.25}, {"roughnessFactor", 0.55}}},
    });

    const size_t protoMeshIdx = js["meshes"].size();
    js["meshes"].push_back({
        {"name", "scattered_prototype"},
        {"primitives", J::array({{
            {"attributes", {
                {"POSITION", ed.addFloats(pPos, "VEC3", 34962, true)},
                {"NORMAL", ed.addFloats(pNrm, "VEC3", 34962, false)},
            }},
            {"indices", ed.addIndices(triProto.triangles, pnv)},
            {"material", matIdx},
        }})},
    });

    if (opts.realizeInstances) {
        for (size_t k = 0; k < instances.size(); ++k) {
            const auto& inst = instances[k];
            const size_t ni = js["nodes"].size();
            js["nodes"].push_back({
                {"name", "scatter_inst_" + std::to_string(k)},
                {"mesh", protoMeshIdx},
                {"translation", {inst.pos.x, inst.pos.y, inst.pos.z}},
                {"rotation", {inst.rot[0], inst.rot[1], inst.rot[2], inst.rot[3]}},
                {"scale", {inst.scale.x, inst.scale.y, inst.scale.z}},
            });
            js["scenes"][0]["nodes"].push_back(ni);
        }
    } else if (!instances.empty()) {
        // Author canonical glTF 2.0 `EXT_mesh_gpu_instancing`!
        std::vector<float> instT(instances.size() * 3), instR(instances.size() * 4), instS(instances.size() * 3);
        for (size_t k = 0; k < instances.size(); ++k) {
            instT[k * 3 + 0] = float(instances[k].pos.x);
            instT[k * 3 + 1] = float(instances[k].pos.y);
            instT[k * 3 + 2] = float(instances[k].pos.z);
            instR[k * 4 + 0] = float(instances[k].rot[0]);
            instR[k * 4 + 1] = float(instances[k].rot[1]);
            instR[k * 4 + 2] = float(instances[k].rot[2]);
            instR[k * 4 + 3] = float(instances[k].rot[3]);
            instS[k * 3 + 0] = float(instances[k].scale.x);
            instS[k * 3 + 1] = float(instances[k].scale.y);
            instS[k * 3 + 2] = float(instances[k].scale.z);
        }
        const size_t tAcc = ed.addFloats(instT, "VEC3", 0, true);
        const size_t rAcc = ed.addFloats(instR, "VEC4", 0, false);
        const size_t sAcc = ed.addFloats(instS, "VEC3", 0, false);

        if (!js.contains("extensionsUsed") || !js["extensionsUsed"].is_array()) js["extensionsUsed"] = J::array();
        bool hasExt = false;
        for (const auto& ex : js["extensionsUsed"]) if (ex == "EXT_mesh_gpu_instancing") hasExt = true;
        if (!hasExt) js["extensionsUsed"].push_back("EXT_mesh_gpu_instancing");

        const size_t instNodeIdx = js["nodes"].size();
        js["nodes"].push_back({
            {"name", "scattered_instances"},
            {"mesh", protoMeshIdx},
            {"extensions", {
                {"EXT_mesh_gpu_instancing", {
                    {"attributes", {
                        {"TRANSLATION", tAcc},
                        {"ROTATION", rAcc},
                        {"SCALE", sAcc},
                    }},
                }},
            }},
        });
        js["scenes"][0]["nodes"].push_back(instNodeIdx);
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(surfaceGlb) == fs::weakly_canonical(outputGlb);
    const std::string staged = sameOut ? (outputGlb + ".scat.tmp.glb") : outputGlb;
    if (const auto p = fs::path(staged).parent_path(); !p.empty()) fs::create_directories(p);
    ed.write(staged);
    if (sameOut) forge::renameReplacing(staged, outputGlb);

    const size_t protoTris = triProto.triangles.size() / 3;
    return {
        {"schema", "forge.scatter/1"},
        {"ok", !instances.empty()},
        {"visual_approval", false},
        {"source", surfaceGlb},
        {"prototype", opts.protoGlb},
        {"output", outputGlb},
        {"mode", opts.mode},
        {"instance_count", instances.size()},
        {"target_spacing_mm", round4(opts.minSpacingMm)},
        {"min_spacing_achieved_mm", round4(minSpM * 1000.0)},
        {"overlap_count", overlaps},
        {"proto_triangles", protoTris},
        {"stored_proto_triangles", protoTris},
        {"effective_triangles", instances.size() * protoTris},
        {"instanced_extension", opts.realizeInstances ? "realized_nodes" : "EXT_mesh_gpu_instancing"},
        {"hint", "Scattered Poisson-disk instances onto surface and stored GPU instancing table in GLB."},
        {"next_actions", J::array({"render --path-trace", "export-mesh"})},
    };
}

// ============================================================================
// Card 2: `sdf` Grid Booleans (`union`, `subtract`, `intersect`), `fillet`, `offset`, `smooth`
// ============================================================================
nlohmann::json applySdfGridOpMesh(const ForgeMesh& meshA,
                                  const ForgeMesh* meshB,
                                  const SdfGridOptions& opts,
                                  ForgeMesh& outMesh) {
    const bool needsB = (opts.op == "union" || opts.op == "subtract" || opts.op == "intersect");
    if (needsB && (!meshB || meshB->numFaces() == 0)) {
        throw std::invalid_argument("sdf --op " + opts.op + " requires a second mesh (--with B.glb or second recipe input)");
    }

    SdfTriBVH bvhA, bvhB;
    bvhA.buildFromForgeMesh(meshA);
    if (needsB) bvhB.buildFromForgeMesh(*meshB);

    const double kSmoothM = std::max(0.0, opts.smoothMm * 1e-3);
    const double offsetM = opts.offsetMm * 1e-3;
    const double pad = std::max(0.015, std::fabs(offsetM) + kSmoothM + 3.0 * std::max(0.001, opts.voxelMm * 1e-3));

    Vec3 lo = bvhA.lo, hi = bvhA.hi;
    if (needsB) {
        lo = {std::min(lo.x, bvhB.lo.x), std::min(lo.y, bvhB.lo.y), std::min(lo.z, bvhB.lo.z)};
        hi = {std::max(hi.x, bvhB.hi.x), std::max(hi.y, bvhB.hi.y), std::max(hi.z, bvhB.hi.z)};
    }
    lo = vSub(lo, {pad, pad, pad});
    hi = vAdd(hi, {pad, pad, pad});

    const Vec3 span = vSub(hi, lo);
    const double maxAxis = std::max({0.02, span.x, span.y, span.z});
    // Guarantee responsive evaluation (`<= 96^3` grid cells) while honoring requested `voxelMm` on props/parts
    const double h = std::max(std::max(0.0008, opts.voxelMm * 1e-3), maxAxis / 92.0);
    const int nx = std::max(6, int(std::ceil(span.x / h)) + 1);
    const int ny = std::max(6, int(std::ceil(span.y / h)) + 1);
    const int nz = std::max(6, int(std::ceil(span.z / h)) + 1);

    auto gIdx = [&](int x, int y, int z) -> size_t {
        return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x);
    };

    // Quilez (2013) C^2 polynomial smooth minimum / maximum
    auto sminC2 = [](double a, double b, double k) {
        if (k <= 1e-7) return std::min(a, b);
        const double u = std::clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
        return b * (1.0 - u) + a * u - k * u * (1.0 - u);
    };
    auto smaxC2 = [&](double a, double b, double k) {
        return -sminC2(-a, -b, k);
    };

    std::vector<double> phi(size_t(nx) * size_t(ny) * size_t(nz), 1.0);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const Vec3 p{lo.x + double(x) * h, lo.y + double(y) * h, lo.z + double(z) * h};
                const double dA = bvhA.signedDistance(p);
                double val = dA;
                if (opts.op == "union") {
                    const double dB = bvhB.signedDistance(p);
                    val = sminC2(dA, dB, kSmoothM);
                } else if (opts.op == "subtract") {
                    const double dB = bvhB.signedDistance(p);
                    val = smaxC2(dA, -dB, kSmoothM);
                } else if (opts.op == "intersect") {
                    const double dB = bvhB.signedDistance(p);
                    val = smaxC2(dA, dB, kSmoothM);
                } else if (opts.op == "offset") {
                    val = dA - offsetM;
                } else if (opts.op == "fillet" || opts.op == "smooth") {
                    val = dA;
                } else {
                    throw std::invalid_argument("sdf: unknown --op '" + opts.op + "'");
                }
                phi[gIdx(x, y, z)] = val;
            }
        }
    }

    // Morphological fillet (`dilate +r -> smooth -> erode -r`) or mean-curvature smoothing on `phi`
    const int diffPasses = (opts.op == "fillet") ? std::max(2, int(std::lround(kSmoothM / h)) + 1)
                         : (opts.op == "smooth") ? std::max(1, opts.smoothIterations)
                                                 : 0;
    if (opts.op == "fillet" && kSmoothM > 0.0) {
        for (double& v : phi) v -= 0.35 * kSmoothM;
    }
    for (int it = 0; it < diffPasses; ++it) {
        std::vector<double> next = phi;
        for (int z = 1; z + 1 < nz; ++z) {
            for (int y = 1; y + 1 < ny; ++y) {
                for (int x = 1; x + 1 < nx; ++x) {
                    const double avg6 = (phi[gIdx(x - 1, y, z)] + phi[gIdx(x + 1, y, z)] +
                                         phi[gIdx(x, y - 1, z)] + phi[gIdx(x, y + 1, z)] +
                                         phi[gIdx(x, y, z - 1)] + phi[gIdx(x, y, z + 1)]) / 6.0;
                    next[gIdx(x, y, z)] = 0.60 * phi[gIdx(x, y, z)] + 0.40 * avg6;
                }
            }
        }
        phi.swap(next);
    }
    if (opts.op == "fillet" && kSmoothM > 0.0) {
        for (double& v : phi) v += 0.35 * kSmoothM;
    }

    // Dual Surface Nets extraction (Gibson 1998): 1 dual vertex per sign-changing cell `(cx, cy, cz)`,
    // 1 oriented quad per sign-changing grid edge!
    std::vector<int32_t> cellVert(size_t(nx - 1) * size_t(ny - 1) * size_t(nz - 1), -1);
    auto cIdx = [&](int cx, int cy, int cz) -> size_t {
        return (size_t(cz) * size_t(ny - 1) + size_t(cy)) * size_t(nx - 1) + size_t(cx);
    };

    ForgeMesh out;
    out.name = meshA.name.empty() ? "sdf_mesh" : meshA.name;
    static const int kEdgeEnds[12][6] = {
        {0,0,0, 1,0,0}, {0,1,0, 1,1,0}, {0,0,1, 1,0,1}, {0,1,1, 1,1,1},
        {0,0,0, 0,1,0}, {1,0,0, 1,1,0}, {0,0,1, 0,1,1}, {1,0,1, 1,1,1},
        {0,0,0, 0,0,1}, {1,0,0, 1,0,1}, {0,1,0, 0,1,1}, {1,1,0, 1,1,1},
    };

    for (int cz = 0; cz < nz - 1; ++cz) {
        for (int cy = 0; cy < ny - 1; ++cy) {
            for (int cx = 0; cx < nx - 1; ++cx) {
                int neg = 0, pos = 0;
                for (int dz = 0; dz < 2; ++dz)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            (phi[gIdx(cx + dx, cy + dy, cz + dz)] < 0.0 ? neg : pos)++;
                if (neg == 0 || pos == 0) continue;

                Vec3 sum{0, 0, 0};
                int crossings = 0;
                for (const auto& e : kEdgeEnds) {
                    const double v0 = phi[gIdx(cx + e[0], cy + e[1], cz + e[2])];
                    const double v1 = phi[gIdx(cx + e[3], cy + e[4], cz + e[5])];
                    if ((v0 < 0.0) == (v1 < 0.0)) continue;
                    const double t = std::clamp(v0 / (v0 - v1), 0.0, 1.0);
                    const Vec3 p0{lo.x + (cx + e[0]) * h, lo.y + (cy + e[1]) * h, lo.z + (cz + e[2]) * h};
                    const Vec3 p1{lo.x + (cx + e[3]) * h, lo.y + (cy + e[4]) * h, lo.z + (cz + e[5]) * h};
                    sum = vAdd(sum, vAdd(p0, vScale(vSub(p1, p0), t)));
                    ++crossings;
                }
                cellVert[cIdx(cx, cy, cz)] = int32_t(out.positions.size());
                out.positions.push_back(crossings > 0
                                            ? vScale(sum, 1.0 / double(crossings))
                                            : Vec3{lo.x + (cx + 0.5) * h, lo.y + (cy + 0.5) * h, lo.z + (cz + 0.5) * h});
            }
        }
    }

    auto emitQuad = [&](int32_t a, int32_t b, int32_t c, int32_t d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        if (flip) {
            out.cornerVerts.insert(out.cornerVerts.end(), {uint32_t(a), uint32_t(d), uint32_t(c), uint32_t(b)});
        } else {
            out.cornerVerts.insert(out.cornerVerts.end(), {uint32_t(a), uint32_t(b), uint32_t(c), uint32_t(d)});
        }
        out.faceOffsets.push_back(uint32_t(out.cornerVerts.size()));
    };

    // X-parallel interior edges `(x -> x+1, y, z)` for `y in [1..ny-2], z in [1..nz-2]`
    for (int z = 1; z < nz - 1; ++z) {
        for (int y = 1; y < ny - 1; ++y) {
            for (int x = 0; x < nx - 1; ++x) {
                const double a = phi[gIdx(x, y, z)], b = phi[gIdx(x + 1, y, z)];
                if ((a < 0.0) == (b < 0.0)) continue;
                emitQuad(cellVert[cIdx(x, y - 1, z - 1)],
                         cellVert[cIdx(x, y, z - 1)],
                         cellVert[cIdx(x, y, z)],
                         cellVert[cIdx(x, y - 1, z)],
                         a >= 0.0);
            }
        }
    }
    // Y-parallel interior edges
    for (int z = 1; z < nz - 1; ++z) {
        for (int y = 0; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                const double a = phi[gIdx(x, y, z)], b = phi[gIdx(x, y + 1, z)];
                if ((a < 0.0) == (b < 0.0)) continue;
                emitQuad(cellVert[cIdx(x - 1, y, z - 1)],
                         cellVert[cIdx(x - 1, y, z)],
                         cellVert[cIdx(x, y, z)],
                         cellVert[cIdx(x, y, z - 1)],
                         a >= 0.0);
            }
        }
    }
    // Z-parallel interior edges
    for (int z = 0; z < nz - 1; ++z) {
        for (int y = 1; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                const double a = phi[gIdx(x, y, z)], b = phi[gIdx(x, y, z + 1)];
                if ((a < 0.0) == (b < 0.0)) continue;
                emitQuad(cellVert[cIdx(x - 1, y - 1, z)],
                         cellVert[cIdx(x, y - 1, z)],
                         cellVert[cIdx(x, y, z)],
                         cellVert[cIdx(x - 1, y, z)],
                         a >= 0.0);
            }
        }
    }

    out.buildTopology();
    // 2-step Taubin volume-preserving fairing to eliminate voxel staircase faceting
    for (int step = 0; step < 4; ++step) {
        const double lam = (step % 2 == 0) ? 0.42 : -0.44;
        std::vector<Vec3> next = out.positions;
        for (size_t v = 0; v < out.positions.size(); ++v) {
            if (out.pointEdges[v].empty()) continue;
            Vec3 avg{0, 0, 0};
            for (uint32_t ei : out.pointEdges[v]) {
                const uint32_t nb = out.edges[ei].v0 == v ? out.edges[ei].v1 : out.edges[ei].v0;
                avg = vAdd(avg, out.positions[nb]);
            }
            avg = vScale(avg, 1.0 / double(out.pointEdges[v].size()));
            next[v] = vAdd(out.positions[v], vScale(vSub(avg, out.positions[v]), lam));
        }
        out.positions.swap(next);
    }

    // Transfer nearest-face material from `meshA` / `meshB`
    const auto* matA = meshA.findAttribute(AttrDomain::Face, "material");
    const auto* matB = needsB ? meshB->findAttribute(AttrDomain::Face, "material") : nullptr;
    auto& outMat = out.ensureAttribute(AttrDomain::Face, "material", AttrType::String);
    for (uint32_t f = 0; f < out.numFaces(); ++f) {
        const Vec3 fc = out.faceCentroid(f);
        uint32_t fa = 0, fb = 0;
        const double da = bvhA.closest(fc, nullptr, nullptr, &fa);
        const double db = needsB ? bvhB.closest(fc, nullptr, nullptr, &fb) : 1e30;
        if (needsB && db < da && matB && fb < matB->sdata.size() && !matB->sdata[fb].empty()) {
            outMat.sdata[f] = matB->sdata[fb];
        } else if (matA && fa < matA->sdata.size() && !matA->sdata[fa].empty()) {
            outMat.sdata[f] = matA->sdata[fa];
        } else {
            outMat.sdata[f] = "clay";
        }
    }

    out.buildTopology();
    out.modified = true;

    const double volBefore = computeSignedMeshVolume(meshA) +
                             (opts.op == "union" && meshB ? computeSignedMeshVolume(*meshB) : 0.0);
    const double volAfter = computeSignedMeshVolume(out);
    const double volChangePct = volBefore > 1e-12 ? (volAfter - volBefore) / volBefore * 100.0 : 0.0;

    // Measure thin-feature loss: share of `meshA` vertices that fell farther than `2 * voxel + smooth + |offset|` from `out`
    SdfTriBVH outBVH;
    outBVH.buildFromForgeMesh(out);
    const double allowDist = 2.2 * h + kSmoothM + std::fabs(offsetM);
    size_t lostPts = 0;
    if (opts.op != "subtract" && opts.op != "intersect") {
        for (const Vec3& p : meshA.positions) {
            if (outBVH.closest(p) > allowDist) ++lostPts;
        }
    }
    const double thinLossPct = meshA.positions.empty() ? 0.0 : double(lostPts) / double(meshA.positions.size()) * 100.0;
    const auto topo = out.summarizeTopology();
    outMesh = std::move(out);

    return {
        {"schema", "forge.sdf/1"},
        {"ok", topo.faces > 0 && topo.nonManifoldEdges == 0},
        {"visual_approval", false},
        {"op", opts.op},
        {"voxel_mm", round4(h * 1000.0)},
        {"smooth_mm", round4(opts.smoothMm)},
        {"grid_dims", {nx, ny, nz}},
        {"volume_before_m3", round4(volBefore)},
        {"volume_after_m3", round4(volAfter)},
        {"volume_change_pct", round4(volChangePct)},
        {"thin_feature_loss_pct", round4(thinLossPct)},
        {"quads", topo.quads},
        {"faces", topo.faces},
        {"manifold", topo.manifold},
        {"watertight", topo.watertight},
        {"hint", "Evaluated C^2 smooth SDF field and extracted Dual Surface-Nets quad mesh."},
        {"next_actions", J::array({"mesh-analyze", "unwrap", "bake"})},
    };
}

nlohmann::json applySdfGridOpGLB(const std::string& inputGlbA,
                                 const std::string& outputGlb,
                                 const SdfGridOptions& opts) {
    const ForgeScene scA = ForgeScene::loadGLB(inputGlbA);
    const ForgeMesh mA = scA.mergedMesh();
    std::optional<ForgeMesh> mB;
    if (!opts.secondGlb.empty()) {
        mB = ForgeScene::loadGLB(opts.secondGlb).mergedMesh();
    }
    ForgeMesh outM;
    J rep = applySdfGridOpMesh(mA, mB ? &(*mB) : nullptr, opts, outM);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(mA, (fs::path(opts.pictureDir) / "sdf-before.png").string());
        renderForgeMeshReviewPNG(outM, (fs::path(opts.pictureDir) / "sdf-after.png").string());
    }

    if (rep.value("ok", true)) {
        ForgeScene outSc;
        outSc.gltfJson = {{"asset", {{"version", "2.0"}, {"generator", "Forge SDF Grid"}}}};
        ForgeSceneLayer lay;
        lay.name = outM.name;
        lay.mesh = std::move(outM);
        lay.mesh.modified = true;
        outSc.layers.push_back(std::move(lay));
        if (const auto p = fs::path(outputGlb).parent_path(); !p.empty()) fs::create_directories(p);
        outSc.saveGLB(outputGlb);
    }
    rep["source"] = inputGlbA;
    rep["output"] = outputGlb;
    return rep;
}

} // namespace forge::blender
