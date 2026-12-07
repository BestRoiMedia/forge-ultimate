#pragma once
// Shared surface queries for Forge's remeshers (internal header, src/blender only):
// exact closest point (Ericson 2005), median-split BVH, 3-ray inside test, attribute reprojection.
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

namespace forge::blender::surf {

inline Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vCross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
inline Vec3 vUnit(Vec3 a) {
    const double n = vLen(a);
    return n > 1e-18 ? vScale(a, 1.0 / n) : Vec3{0, 1, 0};
}

// Exact closest point on triangle `ABC` to query point `P` (Ericson 2005 Real-Time Collision Detection).
struct ClosestTriHit {
    Vec3 point{};
    std::array<double, 3> bary{1.0, 0.0, 0.0};
    double dist2{1e30};
    uint32_t triIdx{0};
};

inline void closestPointOnTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, Vec3& outPt, std::array<double, 3>& outBary) {
    const Vec3 ab = vSub(b, a), ac = vSub(c, a), ap = vSub(p, a);
    const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { outPt = a; outBary = {1.0, 0.0, 0.0}; return; }

    const Vec3 bp = vSub(p, b);
    const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { outPt = b; outBary = {0.0, 1.0, 0.0}; return; }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        outPt = vAdd(a, vScale(ab, v));
        outBary = {1.0 - v, v, 0.0};
        return;
    }

    const Vec3 cp = vSub(p, c);
    const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { outPt = c; outBary = {0.0, 0.0, 1.0}; return; }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        outPt = vAdd(a, vScale(ac, w));
        outBary = {1.0 - w, 0.0, w};
        return;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outPt = vAdd(b, vScale(vSub(c, b), w));
        outBary = {0.0, 1.0 - w, w};
        return;
    }

    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom, w = vc * denom;
    outPt = vAdd(a, vAdd(vScale(ab, v), vScale(ac, w)));
    outBary = {1.0 - v - w, v, w};
}

class SurfaceProjectorBVH {
  public:
    struct Tri {
        uint32_t v0, v1, v2;
        Vec3 a, b, c, n, bmin, bmax, center;
        uint32_t face{0}; // source face this triangle belongs to
    };
    struct Node {
        Vec3 bmin, bmax;
        int left{-1}, right{-1}, start{0}, count{0};
    };
    std::vector<Tri> tris;
    std::vector<Node> nodes;
    const ForgeMesh* srcMesh{nullptr};

    explicit SurfaceProjectorBVH(const ForgeMesh& fm) : srcMesh(&fm) {
        for (size_t f = 0; f < fm.numFaces(); ++f) {
            const uint32_t s = fm.faceOffsets[f], e = fm.faceOffsets[f + 1];
            if (e - s < 3) continue;
            const uint32_t v0 = fm.cornerVerts[s];
            for (uint32_t c = s + 1; c + 1 < e; ++c) {
                const uint32_t v1 = fm.cornerVerts[c], v2 = fm.cornerVerts[c + 1];
                const Vec3 A = fm.positions[v0], B = fm.positions[v1], C = fm.positions[v2];
                const Vec3 fn = vUnit(vCross(vSub(B, A), vSub(C, A)));
                tris.push_back({v0, v1, v2, A, B, C, fn,
                                {std::min({A.x, B.x, C.x}), std::min({A.y, B.y, C.y}), std::min({A.z, B.z, C.z})},
                                {std::max({A.x, B.x, C.x}), std::max({A.y, B.y, C.y}), std::max({A.z, B.z, C.z})},
                                {(A.x + B.x + C.x) / 3.0, (A.y + B.y + C.y) / 3.0, (A.z + B.z + C.z) / 3.0}, uint32_t(f)});
            }
        }
        if (!tris.empty()) build(0, int(tris.size()));
    }

    int build(int start, int count) {
        const int ni = int(nodes.size());
        nodes.push_back({});
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (int i = start; i < start + count; ++i) {
            lo = {std::min(lo.x, tris[size_t(i)].bmin.x), std::min(lo.y, tris[size_t(i)].bmin.y), std::min(lo.z, tris[size_t(i)].bmin.z)};
            hi = {std::max(hi.x, tris[size_t(i)].bmax.x), std::max(hi.y, tris[size_t(i)].bmax.y), std::max(hi.z, tris[size_t(i)].bmax.z)};
        }
        nodes[size_t(ni)].bmin = lo;
        nodes[size_t(ni)].bmax = hi;
        if (count <= 8) {
            nodes[size_t(ni)].start = start;
            nodes[size_t(ni)].count = count;
            return ni;
        }
        const Vec3 ext = vSub(hi, lo);
        const int axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2);
        const int mid = start + count / 2;
        std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + start + count,
                         [&](const Tri& p, const Tri& q) {
                             const double vp = axis == 0 ? p.center.x : (axis == 1 ? p.center.y : p.center.z);
                             const double vq = axis == 0 ? q.center.x : (axis == 1 ? q.center.y : q.center.z);
                             return vp < vq;
                         });
        const int l = build(start, mid - start);
        const int r = build(mid, start + count - mid);
        nodes[size_t(ni)].left = l;
        nodes[size_t(ni)].right = r;
        return ni;
    }

    ClosestTriHit closest(Vec3 p) const {
        ClosestTriHit best;
        if (nodes.empty()) return best;
        auto boxDist2 = [&](const Node& nd) {
            const double dx = std::max({0.0, nd.bmin.x - p.x, p.x - nd.bmax.x});
            const double dy = std::max({0.0, nd.bmin.y - p.y, p.y - nd.bmax.y});
            const double dz = std::max({0.0, nd.bmin.z - p.z, p.z - nd.bmax.z});
            return dx * dx + dy * dy + dz * dz;
        };
        std::vector<int> stack = {0};
        while (!stack.empty()) {
            const int ni = stack.back();
            stack.pop_back();
            const Node& nd = nodes[size_t(ni)];
            if (boxDist2(nd) >= best.dist2) continue;
            if (nd.count > 0) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    Vec3 cp{};
                    std::array<double, 3> bary{};
                    closestPointOnTriangle(p, tris[size_t(i)].a, tris[size_t(i)].b, tris[size_t(i)].c, cp, bary);
                    const Vec3 diff = vSub(p, cp);
                    const double d2 = vDot(diff, diff);
                    if (d2 < best.dist2) {
                        best = {cp, bary, d2, uint32_t(i)};
                    }
                }
            } else {
                const double dl = boxDist2(nodes[size_t(nd.left)]);
                const double dr = boxDist2(nodes[size_t(nd.right)]);
                if (dl < dr) {
                    if (dr < best.dist2) stack.push_back(nd.right);
                    if (dl < best.dist2) stack.push_back(nd.left);
                } else {
                    if (dl < best.dist2) stack.push_back(nd.left);
                    if (dr < best.dist2) stack.push_back(nd.right);
                }
            }
        }
        return best;
    }

    // Closest point among triangles facing the same way as `n` (dot >= minDot). Keeps points from snapping across
    // thin parts (onto a strap's side wall, or the far side of a cloth shell). Falls back to plain closest if none.
    ClosestTriHit closestAligned(Vec3 p, Vec3 n, double minDot = 0.2, double maxDist = 1e30) const {
        ClosestTriHit best;
        best.dist2 = maxDist * maxDist;
        bool found = false;
        if (nodes.empty()) return best;
        auto boxDist2 = [&](const Node& nd) {
            const double dx = std::max({0.0, nd.bmin.x - p.x, p.x - nd.bmax.x});
            const double dy = std::max({0.0, nd.bmin.y - p.y, p.y - nd.bmax.y});
            const double dz = std::max({0.0, nd.bmin.z - p.z, p.z - nd.bmax.z});
            return dx * dx + dy * dy + dz * dz;
        };
        std::vector<int> stack = {0};
        while (!stack.empty()) {
            const int ni = stack.back();
            stack.pop_back();
            const Node& nd = nodes[size_t(ni)];
            if (boxDist2(nd) >= best.dist2) continue;
            if (nd.count > 0) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    if (vDot(tris[size_t(i)].n, n) < minDot) continue;
                    Vec3 cp{};
                    std::array<double, 3> bary{};
                    closestPointOnTriangle(p, tris[size_t(i)].a, tris[size_t(i)].b, tris[size_t(i)].c, cp, bary);
                    const Vec3 diff = vSub(p, cp);
                    const double d2 = vDot(diff, diff);
                    if (d2 < best.dist2) {
                        best = {cp, bary, d2, uint32_t(i)};
                        found = true;
                    }
                }
            } else {
                if (nd.left >= 0) stack.push_back(nd.left);
                if (nd.right >= 0) stack.push_back(nd.right);
            }
        }
        return found ? best : closest(p);
    }

    // Nearest triangle hit along `dir` (unit) with t in [tMin, tMax]. Möller–Trumbore, both faces count.
    bool raycast(Vec3 o, Vec3 dir, double tMin, double tMax, double& tHit, uint32_t& triOut, std::array<double, 3>& baryOut) const {
        bool found = false;
        tHit = 1e30;
        if (nodes.empty()) return false;
        double best = tMax;
        const double inv[3] = {1.0 / (std::abs(dir.x) > 1e-15 ? dir.x : 1e-15), 1.0 / (std::abs(dir.y) > 1e-15 ? dir.y : 1e-15),
                               1.0 / (std::abs(dir.z) > 1e-15 ? dir.z : 1e-15)};
        auto slab = [&](const Node& nd) {
            double lo = tMin, hi = best;
            const double org[3] = {o.x, o.y, o.z}, b0[3] = {nd.bmin.x, nd.bmin.y, nd.bmin.z}, b1[3] = {nd.bmax.x, nd.bmax.y, nd.bmax.z};
            for (int k = 0; k < 3; ++k) {
                double t0 = (b0[k] - org[k]) * inv[k], t1 = (b1[k] - org[k]) * inv[k];
                if (t0 > t1) std::swap(t0, t1);
                lo = std::max(lo, t0);
                hi = std::min(hi, t1);
                if (lo > hi) return false;
            }
            return true;
        };
        std::vector<int> stack = {0};
        while (!stack.empty()) {
            const int ni = stack.back();
            stack.pop_back();
            const Node& nd = nodes[size_t(ni)];
            if (!slab(nd)) continue;
            if (nd.count > 0) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    const auto& tr = tris[size_t(i)];
                    const Vec3 e1 = vSub(tr.b, tr.a), e2 = vSub(tr.c, tr.a);
                    const Vec3 h = vCross(dir, e2);
                    const double det = vDot(e1, h);
                    if (std::abs(det) < 1e-18) continue;
                    const double f = 1.0 / det;
                    const Vec3 sv = vSub(o, tr.a);
                    const double u = f * vDot(sv, h);
                    if (u < 0.0 || u > 1.0) continue;
                    const Vec3 q = vCross(sv, e1);
                    const double v = f * vDot(dir, q);
                    if (v < 0.0 || u + v > 1.0) continue;
                    const double t = f * vDot(e2, q);
                    if (t >= tMin && t <= best) {
                        best = t;
                        tHit = t;
                        triOut = uint32_t(i);
                        baryOut = {1.0 - u - v, u, v};
                        found = true;
                    }
                }
            } else {
                if (nd.left >= 0) stack.push_back(nd.left);
                if (nd.right >= 0) stack.push_back(nd.right);
            }
        }
        return found;
    }

    // 3-ray majority parity inside/outside test (robust even on multi-shell overlapping character equipment!).
    bool isInside(Vec3 p) const {
        if (nodes.empty()) return false;
        static const std::array<Vec3, 3> dirs = {{
            vUnit({0.981, 0.142, 0.131}),
            vUnit({-0.163, 0.974, 0.158}),
            vUnit({0.129, -0.171, 0.977}),
        }};
        int insideVotes = 0;
        for (const Vec3& d : dirs) {
            int crossings = 0;
            std::vector<int> stack = {0};
            while (!stack.empty()) {
                const int ni = stack.back();
                stack.pop_back();
                const Node& nd = nodes[size_t(ni)];
                double lo = 1e-6, hi = 1e20;
                const double origA[3] = {p.x, p.y, p.z}, dirA[3] = {d.x, d.y, d.z};
                const double b0[3] = {nd.bmin.x, nd.bmin.y, nd.bmin.z}, b1[3] = {nd.bmax.x, nd.bmax.y, nd.bmax.z};
                bool ok = true;
                for (int k = 0; k < 3; ++k) {
                    if (std::abs(dirA[k]) < 1e-15) {
                        if (origA[k] < b0[k] || origA[k] > b1[k]) { ok = false; break; }
                    } else {
                        double t0 = (b0[k] - origA[k]) / dirA[k], t1 = (b1[k] - origA[k]) / dirA[k];
                        if (t0 > t1) std::swap(t0, t1);
                        lo = std::max(lo, t0);
                        hi = std::min(hi, t1);
                        if (lo > hi) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                if (nd.count > 0) {
                    for (int i = nd.start; i < nd.start + nd.count; ++i) {
                        const auto& tr = tris[size_t(i)];
                        const Vec3 e1 = vSub(tr.b, tr.a), e2 = vSub(tr.c, tr.a);
                        const Vec3 h = vCross(d, e2);
                        const double det = vDot(e1, h);
                        if (std::abs(det) < 1e-14) continue;
                        const double inv = 1.0 / det;
                        const Vec3 s = vSub(p, tr.a);
                        const double u = inv * vDot(s, h);
                        if (u < 0.0 || u > 1.0) continue;
                        const Vec3 q = vCross(s, e1);
                        const double v = inv * vDot(d, q);
                        if (v < 0.0 || u + v > 1.0) continue;
                        if (inv * vDot(e2, q) > 1e-6) ++crossings;
                    }
                } else {
                    if (nd.left >= 0) stack.push_back(nd.left);
                    if (nd.right >= 0) stack.push_back(nd.right);
                }
            }
            if (crossings % 2 == 1) ++insideVotes;
        }
        return insideVotes >= 2;
    }

    void reprojectPointAttributes(ForgeMesh& dst) const {
        if (!srcMesh || tris.empty()) return;
        const size_t np = dst.numPoints();
        const auto* srcUV = srcMesh->findAttribute(AttrDomain::Point, "uv");
        const auto* srcCol = srcMesh->findAttribute(AttrDomain::Point, "color");
        const bool hasSkin = (srcMesh->skinJoints.size() == srcMesh->numPoints() &&
                              srcMesh->skinWeights.size() == srcMesh->numPoints());

        AttributeLayer* dstUV = srcUV ? &dst.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2) : nullptr;
        AttributeLayer* dstCol = srcCol ? &dst.ensureAttribute(AttrDomain::Point, "color", srcCol->type) : nullptr;
        if (hasSkin) {
            dst.skinJoints.assign(np, {0, 0, 0, 0});
            dst.skinWeights.assign(np, {1.f, 0.f, 0.f, 0.f});
        }

        for (size_t i = 0; i < np; ++i) {
            const auto hit = closest(dst.positions[i]);
            const auto& tr = tris[hit.triIdx];
            const uint32_t v[3] = {tr.v0, tr.v1, tr.v2};
            const auto& b = hit.bary;
            if (dstUV) {
                dstUV->fdata[2 * i] = b[0] * srcUV->fdata[2 * v[0]] + b[1] * srcUV->fdata[2 * v[1]] + b[2] * srcUV->fdata[2 * v[2]];
                dstUV->fdata[2 * i + 1] = b[0] * srcUV->fdata[2 * v[0] + 1] + b[1] * srcUV->fdata[2 * v[1] + 1] + b[2] * srcUV->fdata[2 * v[2] + 1];
            }
            if (dstCol) {
                const int cN = attrComponents(srcCol->type);
                for (int c = 0; c < cN; ++c)
                    dstCol->fdata[size_t(cN) * i + size_t(c)] =
                        b[0] * srcCol->fdata[size_t(cN) * v[0] + size_t(c)] +
                        b[1] * srcCol->fdata[size_t(cN) * v[1] + size_t(c)] +
                        b[2] * srcCol->fdata[size_t(cN) * v[2] + size_t(c)];
            }
            if (hasSkin) {
                std::map<uint16_t, double> acc;
                for (int corner = 0; corner < 3; ++corner) {
                    const uint32_t vi = v[corner];
                    for (int k = 0; k < 4; ++k)
                        if (srcMesh->skinWeights[vi][size_t(k)] > 1e-7f)
                            acc[srcMesh->skinJoints[vi][size_t(k)]] += b[size_t(corner)] * double(srcMesh->skinWeights[vi][size_t(k)]);
                }
                std::vector<std::pair<double, uint16_t>> ranked;
                for (const auto& [j, wt] : acc) ranked.push_back({wt, j});
                std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
                double sTop = 0.0;
                for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) sTop += ranked[k].first;
                if (sTop > 1e-12) {
                    dst.skinWeights[i] = {0.f, 0.f, 0.f, 0.f};
                    for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) {
                        dst.skinJoints[i][k] = ranked[k].second;
                        dst.skinWeights[i][k] = float(ranked[k].first / sTop);
                    }
                }
            }
        }
    }
};


} // namespace forge::blender::surf
