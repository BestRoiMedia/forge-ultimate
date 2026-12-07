#pragma once
// Bounding-volume tree over triangles for the audits: count ray crossings (inside/outside parity) and find the nearest
// surface distance, in O(log n) per query instead of touching every triangle. Internal to forge_reference_review.
#include "forge/Core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace forge::detail {

class RayTriBVH {
  public:
    RayTriBVH(const std::vector<Vec3>& positions, const std::vector<std::array<uint32_t, 3>>& tris) : pos(positions), tri(tris) {
        order.resize(tri.size());
        std::iota(order.begin(), order.end(), 0u);
        centroid.resize(tri.size());
        for (size_t i = 0; i < tri.size(); ++i) {
            const Vec3 a = pos[tri[i][0]], b = pos[tri[i][1]], c = pos[tri[i][2]];
            centroid[i] = {(a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3};
        }
        if (!tri.empty()) {
            nodes.reserve(tri.size() / 2 + 8);
            nodes.push_back(Node{});
            build(0, 0, uint32_t(tri.size()));
        }
    }

    // Crossings of the ray orig + t dir for t in (tMin, tMax).
    int countHits(Vec3 o, Vec3 d, double tMin, double tMax) const {
        if (nodes.empty()) return 0;
        const double inv[3] = {std::abs(d.x) > 1e-12 ? 1.0 / d.x : 1e30, std::abs(d.y) > 1e-12 ? 1.0 / d.y : 1e30,
                               std::abs(d.z) > 1e-12 ? 1.0 / d.z : 1e30};
        int hits = 0;
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            if (!slab(n, o, inv, tMin, tMax)) continue;
            if (n.count) {
                for (uint32_t k = n.first; k < n.first + n.count; ++k) hits += rayTri(order[k], o, d, tMin, tMax);
            } else if (sp + 2 <= 128) {
                stack[sp++] = n.left;
                stack[sp++] = n.left + 1;
            }
        }
        return hits;
    }

    // Fast early-exit occlusion test: true as soon as any triangle hits orig + t dir for t in (tMin, tMax).
    bool anyHit(Vec3 o, Vec3 d, double tMin, double tMax) const {
        if (nodes.empty()) return false;
        const double inv[3] = {std::abs(d.x) > 1e-12 ? 1.0 / d.x : 1e30, std::abs(d.y) > 1e-12 ? 1.0 / d.y : 1e30,
                               std::abs(d.z) > 1e-12 ? 1.0 / d.z : 1e30};
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            if (!slab(n, o, inv, tMin, tMax)) continue;
            if (n.count) {
                for (uint32_t k = n.first; k < n.first + n.count; ++k)
                    if (rayTri(order[k], o, d, tMin, tMax)) return true;
            } else if (sp + 2 <= 128) {
                stack[sp++] = n.left + 1;
                stack[sp++] = n.left;
            }
        }
        return false;
    }

    // Distance to the nearest surface point (same units as the positions); `triOut` gets that triangle's index.
    double nearest(Vec3 p, uint32_t* triOut = nullptr) const {
        if (nodes.empty()) return 1e30;
        double best2 = 1e300;
        uint32_t bestTri = UINT32_MAX;
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            if (boxDist2(n, p) >= best2) continue;
            if (n.count) {
                for (uint32_t k = n.first; k < n.first + n.count; ++k) {
                    const double d2 = pointTri2(order[k], p);
                    if (d2 < best2) best2 = d2, bestTri = order[k];
                }
            } else if (sp + 2 <= 128) {
                const uint32_t l = n.left, r = n.left + 1;
                const double dl = boxDist2(nodes[l], p), dr = boxDist2(nodes[r], p);
                if (dl < dr) stack[sp++] = r, stack[sp++] = l; // nearer child popped first
                else stack[sp++] = l, stack[sp++] = r;
            }
        }
        if (triOut) *triOut = bestTri;
        return std::sqrt(best2);
    }

  private:
    struct Node {
        double lo[3], hi[3];
        uint32_t left{0}, first{0}, count{0};
    };
    const std::vector<Vec3>& pos;
    const std::vector<std::array<uint32_t, 3>>& tri;
    std::vector<uint32_t> order;
    std::vector<Vec3> centroid;
    std::vector<Node> nodes;

    static double get(const Vec3& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }

    // Fill nodes[slot] for triangles order[first, first + count); children get two adjacent new slots.
    void build(uint32_t slot, uint32_t first, uint32_t count) {
        Node n{};
        for (int a = 0; a < 3; ++a) n.lo[a] = 1e300, n.hi[a] = -1e300;
        double clo[3] = {1e300, 1e300, 1e300}, chi[3] = {-1e300, -1e300, -1e300};
        for (uint32_t k = first; k < first + count; ++k) {
            for (uint32_t v : tri[order[k]])
                for (int a = 0; a < 3; ++a) n.lo[a] = std::min(n.lo[a], get(pos[v], a)), n.hi[a] = std::max(n.hi[a], get(pos[v], a));
            for (int a = 0; a < 3; ++a) clo[a] = std::min(clo[a], get(centroid[order[k]], a)), chi[a] = std::max(chi[a], get(centroid[order[k]], a));
        }
        if (count <= 4) {
            n.first = first, n.count = count;
            nodes[slot] = n;
            return;
        }
        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (chi[a] - clo[a] > chi[axis] - clo[axis]) axis = a;
        const uint32_t mid = first + count / 2;
        std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + first + count,
                         [&](uint32_t x, uint32_t y) { return get(centroid[x], axis) < get(centroid[y], axis); });
        n.left = uint32_t(nodes.size());
        nodes.push_back(Node{});
        nodes.push_back(Node{});
        nodes[slot] = n;
        build(n.left, first, mid - first);
        build(n.left + 1, mid, first + count - mid);
    }

    static bool slab(const Node& n, Vec3 o, const double inv[3], double tMin, double tMax) {
        const double oo[3] = {o.x, o.y, o.z};
        for (int a = 0; a < 3; ++a) {
            double t1 = (n.lo[a] - oo[a]) * inv[a], t2 = (n.hi[a] - oo[a]) * inv[a];
            if (t1 > t2) std::swap(t1, t2);
            tMin = std::max(tMin, t1), tMax = std::min(tMax, t2);
            if (tMin > tMax) return false;
        }
        return true;
    }
    static double boxDist2(const Node& n, Vec3 p) {
        const double pp[3] = {p.x, p.y, p.z};
        double d2 = 0;
        for (int a = 0; a < 3; ++a) {
            const double d = std::max({0.0, n.lo[a] - pp[a], pp[a] - n.hi[a]});
            d2 += d * d;
        }
        return d2;
    }
    int rayTri(uint32_t ti, Vec3 o, Vec3 dir, double tMin, double tMax) const {
        const Vec3 a = pos[tri[ti][0]], b = pos[tri[ti][1]], c = pos[tri[ti][2]];
        const Vec3 e1{b.x - a.x, b.y - a.y, b.z - a.z}, e2{c.x - a.x, c.y - a.y, c.z - a.z};
        const Vec3 h{dir.y * e2.z - dir.z * e2.y, dir.z * e2.x - dir.x * e2.z, dir.x * e2.y - dir.y * e2.x};
        const double det = e1.x * h.x + e1.y * h.y + e1.z * h.z;
        if (std::abs(det) < 1e-14) return 0;
        const double invDet = 1.0 / det;
        const Vec3 s{o.x - a.x, o.y - a.y, o.z - a.z};
        const double u = invDet * (s.x * h.x + s.y * h.y + s.z * h.z);
        if (u < 0.0 || u > 1.0) return 0;
        const Vec3 q{s.y * e1.z - s.z * e1.y, s.z * e1.x - s.x * e1.z, s.x * e1.y - s.y * e1.x};
        const double v = invDet * (dir.x * q.x + dir.y * q.y + dir.z * q.z);
        if (v < 0.0 || u + v > 1.0) return 0;
        const double t = invDet * (e2.x * q.x + e2.y * q.y + e2.z * q.z);
        return (t > tMin && t < tMax) ? 1 : 0;
    }
    double pointTri2(uint32_t ti, Vec3 pt) const {
        const Vec3 a = pos[tri[ti][0]], b = pos[tri[ti][1]], c = pos[tri[ti][2]];
        const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z}, ap{pt.x - a.x, pt.y - a.y, pt.z - a.z};
        const double d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z, d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
        Vec3 cl = a;
        if (!(d1 <= 0.0 && d2 <= 0.0)) {
            const Vec3 bp{pt.x - b.x, pt.y - b.y, pt.z - b.z};
            const double d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z, d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
            if (d3 >= 0.0 && d4 <= d3) cl = b;
            else {
                const double vc = d1 * d4 - d3 * d2;
                if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                    const double v = d1 / (d1 - d3);
                    cl = {a.x + v * ab.x, a.y + v * ab.y, a.z + v * ab.z};
                } else {
                    const Vec3 cp{pt.x - c.x, pt.y - c.y, pt.z - c.z};
                    const double d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z, d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
                    if (d6 >= 0.0 && d5 <= d6) cl = c;
                    else {
                        const double vb = d5 * d2 - d1 * d6;
                        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                            const double w = d2 / (d2 - d6);
                            cl = {a.x + w * ac.x, a.y + w * ac.y, a.z + w * ac.z};
                        } else {
                            const double va = d3 * d6 - d5 * d4, denom = std::max(1e-15, va + vb + vc);
                            const double v = vb / denom, w = vc / denom;
                            cl = {a.x + ab.x * v + ac.x * w, a.y + ab.y * v + ac.y * w, a.z + ab.z * v + ac.z * w};
                        }
                    }
                }
            }
        }
        const double dx = pt.x - cl.x, dy = pt.y - cl.y, dz = pt.z - cl.z;
        return dx * dx + dy * dy + dz * dz;
    }
};

} // namespace forge::detail
