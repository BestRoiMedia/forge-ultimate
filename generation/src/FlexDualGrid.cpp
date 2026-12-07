// Flexible dual grid (dual contouring with QEF + edge flags). Ported from TRELLIS.2 o-voxel
// (src/convert/flexible_dual_grid.cpp, MIT License, Copyright (c) Microsoft Corporation); see FlexDualGrid.hpp.
#include "forge/blender/FlexDualGrid.hpp"
#include "forge/Parallel.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace forge::blender {
namespace {
using Q4 = std::array<double, 16>; // symmetric 4x4 quadric, row-major
inline double& at(Q4& q, int r, int c) { return q[size_t(r * 4 + c)]; }
inline double at(const Q4& q, int r, int c) { return q[size_t(r * 4 + c)]; }
inline void addPlane(Q4& q, Vec3 n, double d, double w = 1.0) { // plane n.x + d = 0
    const double p[4] = {n.x, n.y, n.z, d};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) q[size_t(r * 4 + c)] += w * p[r] * p[c];
}
inline double qerr(const Q4& q, const double p[4]) {
    double e = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e += p[r] * at(q, r, c) * p[c];
    return e;
}
inline double get(const Vec3& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }
inline void set(Vec3& v, int a, double x) { (a == 0 ? v.x : (a == 1 ? v.y : v.z)) = x; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 unit(Vec3 a) {
    const double l = std::sqrt(dot(a, a));
    return l > 1e-30 ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0, 0, 0};
}

// Solve the 3x3 system A x = b (Gaussian elimination, partial pivoting). False when (near) singular.
bool solve3(double A[3][3], const double b[3], double x[3]) {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }
    double scale = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) scale = std::max(scale, std::abs(A[r][c]));
    if (scale <= 0) return false;
    for (int c = 0; c < 3; ++c) {
        int p = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(M[r][c]) > std::abs(M[p][c])) p = r;
        if (std::abs(M[p][c]) < 1e-12 * scale) return false;
        if (p != c)
            for (int k = 0; k < 4; ++k) std::swap(M[p][k], M[c][k]);
        for (int r = c + 1; r < 3; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int k = c; k < 4; ++k) M[r][k] -= f * M[c][k];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double s = M[r][3];
        for (int k = r + 1; k < 3; ++k) s -= M[r][k] * x[k];
        x[r] = s / M[r][r];
    }
    return true;
}

// Minimize the quadric inside the box [mn, mx] (unconstrained, then faces, edges, corners of the box).
Vec3 solveInBox(const Q4& Q, const double mn[3], const double mx[3]) {
    double A[3][3], b[3], x[3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) A[r][c] = at(Q, r, c);
        b[r] = -at(Q, r, 3);
    }
    auto inside = [&](const double* p) {
        for (int a = 0; a < 3; ++a)
            if (p[a] < mn[a] || p[a] > mx[a]) return false;
        return true;
    };
    if (solve3(A, b, x) && inside(x)) return {x[0], x[1], x[2]};
    double best = std::numeric_limits<double>::infinity();
    double bp[3] = {0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn[2] + mx[2])};
    auto consider = [&](const double p3[3]) {
        const double p[4] = {p3[0], p3[1], p3[2], 1.0};
        const double e = qerr(Q, p);
        if (e < best) best = e, bp[0] = p3[0], bp[1] = p3[1], bp[2] = p3[2];
    };
    // one coordinate fixed on a box face
    for (int fa = 0; fa < 3; ++fa) {
        const int a1 = (fa + 1) % 3, a2 = (fa + 2) % 3;
        const double a11 = at(Q, a1, a1), a12 = at(Q, a1, a2), a22 = at(Q, a2, a2);
        const double det = a11 * a22 - a12 * a12;
        if (std::abs(det) < 1e-18) continue;
        for (int side = 0; side < 2; ++side) {
            const double v = side ? mx[fa] : mn[fa];
            const double r1 = -(at(Q, a1, fa) * v + at(Q, a1, 3)), r2 = -(at(Q, a2, fa) * v + at(Q, a2, 3));
            double p[3];
            p[fa] = v;
            p[a1] = (r1 * a22 - a12 * r2) / det;
            p[a2] = (a11 * r2 - a12 * r1) / det;
            if (p[a1] >= mn[a1] && p[a1] <= mx[a1] && p[a2] >= mn[a2] && p[a2] <= mx[a2]) consider(p);
        }
    }
    // two coordinates fixed on a box edge
    for (int free = 0; free < 3; ++free) {
        const int a1 = (free + 1) % 3, a2 = (free + 2) % 3;
        const double a = at(Q, free, free);
        if (std::abs(a) < 1e-18) continue;
        for (int s1 = 0; s1 < 2; ++s1)
            for (int s2 = 0; s2 < 2; ++s2) {
                double p[3];
                p[a1] = s1 ? mx[a1] : mn[a1];
                p[a2] = s2 ? mx[a2] : mn[a2];
                p[free] = -(at(Q, free, a1) * p[a1] + at(Q, free, a2) * p[a2] + at(Q, free, 3)) / a;
                if (p[free] >= mn[free] && p[free] <= mx[free]) consider(p);
            }
    }
    // corners
    for (int c = 0; c < 8; ++c) {
        const double p[3] = {(c & 1) ? mx[0] : mn[0], (c & 2) ? mx[1] : mn[1], (c & 4) ? mx[2] : mn[2]};
        consider(p);
    }
    return {bp[0], bp[1], bp[2]};
}

struct Key {
    int32_t x, y, z;
    bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        return (size_t(uint32_t(k.x)) * 73856093u) ^ (size_t(uint32_t(k.y)) * 19349663u) ^ (size_t(uint32_t(k.z)) * 83492791u);
    }
};

struct Builder {
    double h;
    Vec3 origin;
    int32_t gmax[3];
    std::unordered_map<Key, uint32_t, KeyHash> index;
    std::vector<std::array<int32_t, 3>> coords;
    std::vector<Q4> qefs;
    std::vector<Vec3> sum;
    std::vector<double> cnt;
    std::vector<uint8_t> flags;
    std::vector<std::array<double, 3>> facing;
    uint32_t voxel(Key k) {
        auto it = index.find(k);
        if (it != index.end()) return it->second;
        const uint32_t i = uint32_t(coords.size());
        index.emplace(k, i);
        coords.push_back({k.x, k.y, k.z});
        qefs.push_back(Q4{});
        sum.push_back({0, 0, 0});
        cnt.push_back(0);
        flags.push_back(0);
        facing.push_back({0, 0, 0});
        return i;
    }
    int32_t find(Key k) const {
        auto it = index.find(k);
        return it == index.end() ? -1 : int32_t(it->second);
    }
    // A surface crossing on the grid line along `axis` through grid corner (c0, c1) in the two other axes, inside cell
    // `cz` along the axis: it touches the four voxels around that line; the voxel whose max corner is the line owns it.
    void crossing(int axis, int32_t c0, int32_t c1, int32_t cz, Vec3 p, Vec3 n, double facingSign) {
        const int a0 = (axis + 1) % 3, a1 = (axis + 2) % 3;
        Q4 q{};
        addPlane(q, n, -dot(n, p));
        for (int d0 = 0; d0 < 2; ++d0)
            for (int d1 = 0; d1 < 2; ++d1) {
                int32_t k[3];
                k[a0] = c0 - 1 + d0, k[a1] = c1 - 1 + d1, k[axis] = cz;
                if (k[0] < 0 || k[1] < 0 || k[2] < 0 || k[0] >= gmax[0] || k[1] >= gmax[1] || k[2] >= gmax[2]) continue;
                const uint32_t v = voxel({k[0], k[1], k[2]});
                for (int i = 0; i < 16; ++i) qefs[v][size_t(i)] += q[size_t(i)];
                sum[v] = {sum[v].x + p.x, sum[v].y + p.y, sum[v].z + p.z};
                cnt[v] += 1;
                if (d0 == 0 && d1 == 0) {
                    flags[v] |= uint8_t(1u << axis);
                    facing[v][size_t(axis)] += facingSign;
                }
            }
    }
    FlexDualGrid finish(double regularization) {
        FlexDualGrid g;
        g.origin = origin, g.voxel = h, g.coords = coords, g.flags = flags;
        g.dual.resize(coords.size());
        g.facing.resize(coords.size() * 3);
        parallelFor(coords.size(), [&](size_t i) {
            Q4 Q = qefs[i];
            const double c = std::max(1.0, cnt[i]);
            const Vec3 m{sum[i].x / c, sum[i].y / c, sum[i].z / c};
            if (regularization > 0 && cnt[i] > 0) { // pull toward the mean crossing: |x - m|^2
                const double w = regularization * cnt[i];
                for (int a = 0; a < 3; ++a) at(Q, a, a) += w;
                at(Q, 0, 3) -= w * m.x, at(Q, 3, 0) -= w * m.x;
                at(Q, 1, 3) -= w * m.y, at(Q, 3, 1) -= w * m.y;
                at(Q, 2, 3) -= w * m.z, at(Q, 3, 2) -= w * m.z;
                at(Q, 3, 3) += w * dot(m, m);
            }
            const double mn[3] = {origin.x + coords[i][0] * h, origin.y + coords[i][1] * h, origin.z + coords[i][2] * h};
            const double mx[3] = {mn[0] + h, mn[1] + h, mn[2] + h};
            g.dual[i] = cnt[i] > 0 ? solveInBox(Q, mn, mx) : Vec3{mn[0] + 0.5 * h, mn[1] + 0.5 * h, mn[2] + 0.5 * h};
            for (int a = 0; a < 3; ++a)
                g.facing[i * 3 + size_t(a)] = int8_t(facing[i][size_t(a)] > 0 ? 1 : (facing[i][size_t(a)] < 0 ? -1 : 0));
        });
        return g;
    }
};

} // namespace

FlexDualGrid meshToFlexDualGrid(const ForgeMesh& mesh, const FlexDualGridOptions& o) {
    const double h = o.voxel;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions)
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}, hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    Builder B;
    B.h = h;
    // uneven sub-voxel offsets: grid lines almost never fall exactly on a mesh edge (where rounding could drop a
    // crossing from both triangles beside it and open a hole)
    B.origin = {lo.x - 2.137 * h, lo.y - 2.271 * h, lo.z - 2.419 * h};
    for (int a = 0; a < 3; ++a) B.gmax[a] = int32_t(std::ceil((get(hi, a) - get(lo, a)) / h)) + 4;
    std::vector<std::array<Vec3, 3>> tris;
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
        for (uint32_t c = s + 1; c + 1 < e; ++c)
            tris.push_back({sub(mesh.positions[mesh.cornerVerts[s]], B.origin), sub(mesh.positions[mesh.cornerVerts[c]], B.origin),
                            sub(mesh.positions[mesh.cornerVerts[c + 1]], B.origin)});
    }
    // 1. where triangles cross the grid lines (scan lines in each of the three directions)
    for (const auto& t3 : tris) {
        const Vec3 n = unit(cross(sub(t3[1], t3[0]), sub(t3[2], t3[1])));
        if (dot(n, n) == 0) continue;
        for (int ax2 = 0; ax2 < 3; ++ax2) {
            const int ax0 = (ax2 + 1) % 3, ax1 = (ax2 + 2) % 3;
            std::array<Vec3, 3> t;
            for (int k = 0; k < 3; ++k) t[size_t(k)] = {get(t3[size_t(k)], ax0), get(t3[size_t(k)], ax1), get(t3[size_t(k)], ax2)};
            std::sort(t.begin(), t.end(), [](const Vec3& a, const Vec3& b) { return a.y < b.y; });
            auto clampi = [&](double v, int a) { return std::clamp(int32_t(std::floor(v / h)), int32_t(0), B.gmax[a] - 1); };
            const int32_t start = clampi(t[0].y, ax1), mid = clampi(t[1].y, ax1), end = clampi(t[2].y, ax1);
            auto lerp2 = [](double a, double b, double v, double xa, double xb) { return a == b ? xa : xa + (v - a) / (b - a) * (xb - xa); };
            auto half = [&](int32_t r0, int32_t r1, Vec3 t0, Vec3 t1, Vec3 t2) {
                for (int32_t yi = r0; yi < r1; ++yi) {
                    const double y = (yi + 1) * h;
                    double ax = lerp2(t0.y, t1.y, y, t0.x, t1.x), az = lerp2(t0.y, t1.y, y, t0.z, t1.z);
                    double bx = lerp2(t0.y, t2.y, y, t0.x, t2.x), bz = lerp2(t0.y, t2.y, y, t0.z, t2.z);
                    if (ax > bx) std::swap(ax, bx), std::swap(az, bz);
                    const int32_t l0 = clampi(ax, ax0), l1 = clampi(bx, ax0);
                    for (int32_t xi = l0; xi < l1; ++xi) {
                        const double x = (xi + 1) * h;
                        const double z = lerp2(ax, bx, x, az, bz);
                        const int32_t zi = int32_t(std::floor(z / h));
                        if (zi < 0 || zi >= B.gmax[ax2]) continue;
                        Vec3 p;
                        set(p, ax0, x), set(p, ax1, y), set(p, ax2, z);
                        p = {p.x + B.origin.x, p.y + B.origin.y, p.z + B.origin.z};
                        B.crossing(ax2, xi + 1, yi + 1, zi, p, n, get(n, ax2));
                    }
                }
            };
            half(start, mid, t[0], t[1], t[2]);
            half(mid, end, t[2], t[1], t[0]);
        }
    }
    // 2. faces passing through a voxel add their plane (keeps creases where several faces meet inside one voxel)
    if (o.faceWeight > 0) {
        for (const auto& t3 : tris) {
            const Vec3 n = unit(cross(sub(t3[1], t3[0]), sub(t3[2], t3[1])));
            if (dot(n, n) == 0) continue;
            int32_t b0[3], b1[3];
            for (int a = 0; a < 3; ++a) {
                const double mn = std::min({get(t3[0], a), get(t3[1], a), get(t3[2], a)}), mx = std::max({get(t3[0], a), get(t3[1], a), get(t3[2], a)});
                b0[a] = std::max(int32_t(0), int32_t(std::floor(mn / h))), b1[a] = std::min(B.gmax[a], int32_t(std::floor(mx / h)) + 1);
            }
            const Vec3 pw{t3[0].x + B.origin.x, t3[0].y + B.origin.y, t3[0].z + B.origin.z};
            Q4 q{};
            addPlane(q, n, -dot(n, pw), o.faceWeight);
            // triangle / box overlap: plane test + three projected edge tests (as the original)
            const Vec3 e[3] = {sub(t3[1], t3[0]), sub(t3[2], t3[1]), sub(t3[0], t3[2])};
            const Vec3 c{n.x > 0 ? h : 0, n.y > 0 ? h : 0, n.z > 0 ? h : 0};
            const double d1 = dot(n, sub(c, t3[0])), d2 = dot(n, sub(Vec3{h - c.x, h - c.y, h - c.z}, t3[0]));
            for (int32_t z = b0[2]; z < b1[2]; ++z)
                for (int32_t y = b0[1]; y < b1[1]; ++y)
                    for (int32_t x = b0[0]; x < b1[0]; ++x) {
                        const Vec3 p{x * h, y * h, z * h};
                        const double np = dot(n, p);
                        if ((np + d1) * (np + d2) > 0) continue;
                        bool ok = true;
                        for (int pl = 0; pl < 3 && ok; ++pl) { // projections onto xy, yz, zx
                            const int u = pl == 0 ? 0 : (pl == 1 ? 1 : 2), v = pl == 0 ? 1 : (pl == 1 ? 2 : 0), w = pl == 0 ? 2 : (pl == 1 ? 0 : 1);
                            const double mul = get(n, w) < 0 ? -1 : 1;
                            for (int k = 0; k < 3 && ok; ++k) {
                                const double nu = -mul * get(e[k], v), nv = mul * get(e[k], u);
                                const double d = -(nu * get(t3[size_t(k)], u) + nv * get(t3[size_t(k)], v)) + std::max(0.0, nu) * h + std::max(0.0, nv) * h;
                                if (nu * get(p, u) + nv * get(p, v) + d < 0) ok = false;
                            }
                        }
                        if (!ok) continue;
                        const int32_t i = B.find({x, y, z});
                        if (i >= 0)
                            for (int k = 0; k < 16; ++k) B.qefs[size_t(i)][size_t(k)] += q[size_t(k)];
                    }
        }
    }
    // 3. open edges pull the vertex onto their line (|(I - d d^T)(x - v0)|^2), walked voxel by voxel
    if (o.boundaryWeight > 0) {
        std::map<std::pair<uint32_t, uint32_t>, int> count;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
            for (uint32_t c = s; c < e; ++c) {
                uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1 < e ? c + 1 : s];
                if (a > b) std::swap(a, b);
                ++count[{a, b}];
            }
        }
        for (const auto& [edge, k] : count) {
            if (k != 1) continue;
            const Vec3 v0 = sub(mesh.positions[edge.first], B.origin), v1 = sub(mesh.positions[edge.second], B.origin);
            Vec3 d = sub(v1, v0);
            const double len = std::sqrt(dot(d, d));
            if (len < 1e-9) continue;
            d = {d.x / len, d.y / len, d.z / len};
            const Vec3 w0{v0.x + B.origin.x, v0.y + B.origin.y, v0.z + B.origin.z};
            Q4 q{};
            double A[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) A[r][c] = (r == c ? 1.0 : 0.0) - get(d, r) * get(d, c);
            double bvec[3];
            for (int r = 0; r < 3; ++r) bvec[r] = -(A[r][0] * w0.x + A[r][1] * w0.y + A[r][2] * w0.z);
            double cc = 0;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) cc += get(w0, r) * A[r][c] * get(w0, c);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) at(q, r, c) = o.boundaryWeight * A[r][c];
                at(q, r, 3) = at(q, 3, r) = o.boundaryWeight * bvec[r];
            }
            at(q, 3, 3) = o.boundaryWeight * cc;
            int32_t cur[3] = {int32_t(std::floor(v0.x / h)), int32_t(std::floor(v0.y / h)), int32_t(std::floor(v0.z / h))};
            int32_t step[3];
            double tMax[3], tDelta[3];
            for (int a = 0; a < 3; ++a) {
                const double da = get(d, a);
                step[a] = da > 0 ? 1 : -1;
                if (da == 0) tMax[a] = tDelta[a] = std::numeric_limits<double>::infinity();
                else {
                    const double border = h * (cur[a] + (step[a] > 0 ? 1 : 0));
                    tMax[a] = (border - get(v0, a)) / da, tDelta[a] = h / std::abs(da);
                }
            }
            for (int guard = 0; guard < 100000; ++guard) {
                const int32_t i = B.find({cur[0], cur[1], cur[2]});
                if (i >= 0)
                    for (int k = 0; k < 16; ++k) B.qefs[size_t(i)][size_t(k)] += q[size_t(k)];
                const int a = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
                if (tMax[a] > len) break;
                cur[a] += step[a];
                tMax[a] += tDelta[a];
            }
        }
    }
    return B.finish(o.regularizationWeight);
}

FlexDualGrid fieldToFlexDualGrid(const std::function<double(const Vec3&)>& f, const std::function<Vec3(const Vec3&)>& grad, Vec3 lo,
                                 Vec3 hi, const FlexDualGridOptions& o) {
    const double h = o.voxel;
    Builder B;
    B.h = h;
    B.origin = lo;
    int32_t n[3];
    for (int a = 0; a < 3; ++a) n[a] = int32_t(std::ceil((get(hi, a) - get(lo, a)) / h)) + 1, B.gmax[a] = n[a] - 1;
    std::vector<float> val(size_t(n[0]) * size_t(n[1]) * size_t(n[2]));
    auto id = [&](int32_t i, int32_t j, int32_t k) { return (size_t(i) * size_t(n[1]) + size_t(j)) * size_t(n[2]) + size_t(k); };
    parallelFor(size_t(n[0]), [&](size_t i) {
        for (int32_t j = 0; j < n[1]; ++j)
            for (int32_t k = 0; k < n[2]; ++k) val[id(int32_t(i), j, k)] = float(f({lo.x + double(i) * h, lo.y + j * h, lo.z + k * h}));
    });
    struct Cross {
        int axis;
        int32_t i, j, k;
        Vec3 p, nrm;
        double sign;
    };
    std::vector<std::vector<Cross>> found;
    found.resize(size_t(n[0]));
    parallelFor(size_t(n[0]), [&](size_t ii) {
        const int32_t i = int32_t(ii);
        for (int32_t j = 0; j < n[1]; ++j)
            for (int32_t k = 0; k < n[2]; ++k) {
                const double a = val[id(i, j, k)];
                for (int axis = 0; axis < 3; ++axis) {
                    const int32_t i2 = i + (axis == 0), j2 = j + (axis == 1), k2 = k + (axis == 2);
                    if (i2 >= n[0] || j2 >= n[1] || k2 >= n[2]) continue;
                    const double b = val[id(i2, j2, k2)];
                    if ((a < 0) == (b < 0)) continue;
                    const double t = a / (a - b);
                    Vec3 p{lo.x + i * h, lo.y + j * h, lo.z + k * h};
                    set(p, axis, get(p, axis) + t * h);
                    found[ii].push_back({axis, i, j, k, p, unit(grad(p)), a < 0 ? 1.0 : -1.0});
                }
            }
    });
    for (const auto& list : found)
        for (const Cross& c : list) {
            // grid line along `axis` through node (i, j, k): corner coordinates in the two other axes
            const int a0 = (c.axis + 1) % 3, a1 = (c.axis + 2) % 3;
            const int32_t node[3] = {c.i, c.j, c.k};
            B.crossing(c.axis, node[a0], node[a1], node[c.axis], c.p, c.nrm, c.sign);
        }
    return B.finish(o.regularizationWeight);
}

ForgeMesh flexDualGridToMesh(const FlexDualGrid& g, const std::string& name) {
    ForgeMesh m;
    m.name = name;
    const size_t baseCount = g.coords.size();
    const bool hasSplit = g.split.size() == baseCount;
    std::vector<float> splitW = g.split;
    std::unordered_map<Key, uint32_t, KeyHash> index;
    index.reserve(baseCount * 2 + 1024);
    for (size_t i = 0; i < baseCount; ++i) {
        index.emplace(Key{g.coords[i][0], g.coords[i][1], g.coords[i][2]}, uint32_t(i));
        m.appendPoint(g.dual[i]);
    }
    auto findExact = [&](int32_t x, int32_t y, int32_t z) -> int64_t {
        auto it = index.find({x, y, z});
        return it == index.end() ? -1 : int64_t(it->second);
    };
    auto ekey = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
    std::unordered_map<uint64_t, uint8_t> edgeValence;
    edgeValence.reserve(baseCount * 4);
    auto addTriSafe = [&](uint32_t u, uint32_t v1, uint32_t w) {
        if (u == v1 || v1 == w || w == u) return;
        const Vec3 cr = cross(sub(m.positions[v1], m.positions[u]), sub(m.positions[w], m.positions[u]));
        if (dot(cr, cr) < 1e-22) return;
        m.appendFace({u, v1, w});
        ++edgeValence[ekey(u, v1)];
        ++edgeValence[ekey(v1, w)];
        ++edgeValence[ekey(w, u)];
    };
    auto emitQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        if (a == b || a == c || a == d || b == c || b == d || c == d) return;
        const Vec3 A = m.positions[a], Bv = m.positions[b], C = m.positions[c], D = m.positions[d];
        const Vec3 nabc = unit(cross(sub(Bv, A), sub(C, A))), nacd = unit(cross(sub(C, A), sub(D, A)));
        const Vec3 nabd = unit(cross(sub(Bv, A), sub(D, A))), nbcd = unit(cross(sub(C, Bv), sub(D, Bv)));
        bool diagAC = hasSplit ? splitW[a] * splitW[c] > splitW[b] * splitW[d] : dot(nabc, nacd) >= dot(nabd, nbcd);
        const uint8_t acVal = edgeValence.count(ekey(a, c)) ? edgeValence[ekey(a, c)] : 0;
        const uint8_t bdVal = edgeValence.count(ekey(b, d)) ? edgeValence[ekey(b, d)] : 0;
        if (diagAC && acVal >= 2 && bdVal < 2) diagAC = false;
        else if (!diagAC && bdVal >= 2 && acVal < 2) diagAC = true;
        if (diagAC) {
            addTriSafe(a, b, c);
            addTriSafe(a, c, d);
        } else {
            addTriSafe(a, b, d);
            addTriSafe(b, c, d);
        }
    };
    for (size_t i = 0; i < baseCount; ++i) {
        const int32_t x = g.coords[i][0], y = g.coords[i][1], z = g.coords[i][2];
        const uint8_t fl = g.flags[i];
        if (!fl) continue;
        const uint32_t v = uint32_t(i);
        // the quad around the flagged line, ordered so its normal is +axis; reversed when the surface faces -axis
        auto quad = [&](int axis, int64_t q1, int64_t q2, int64_t q3, bool positiveOrder) {
            if (q1 < 0 || q2 < 0 || q3 < 0) return;
            const int8_t s = g.facing.empty() ? 1 : g.facing[i * 3 + size_t(axis)];
            const bool forward = (s >= 0) == positiveOrder;
            if (forward) emitQuad(v, uint32_t(q1), uint32_t(q2), uint32_t(q3));
            else emitQuad(v, uint32_t(q3), uint32_t(q2), uint32_t(q1));
        };
        if (fl & 4) quad(2, findExact(x + 1, y, z), findExact(x + 1, y + 1, z), findExact(x, y + 1, z), true);     // x then y: +z
        if (fl & 1) quad(0, findExact(x, y + 1, z), findExact(x, y + 1, z + 1), findExact(x, y, z + 1), true);     // y then z: +x
        if (fl & 2) quad(1, findExact(x + 1, y, z), findExact(x + 1, y, z + 1), findExact(x, y, z + 1), false);    // x then z: -y
    }
    m.buildTopology();
    return m;
}

ForgeMesh sampledFieldToManifoldMesh(const SampledField& F, const FlexDualGridOptions& o, const std::string& name) {
    const int32_t n0 = F.n[0], n1 = F.n[1], n2 = F.n[2];
    const double h = F.h;
    auto nid = [&](int32_t i, int32_t j, int32_t k) { return (size_t(i) * size_t(n1) + size_t(j)) * size_t(n2) + size_t(k); };
    auto val = [&](int32_t i, int32_t j, int32_t k) -> double {
        if (i < 0 || j < 0 || k < 0 || i >= n0 || j >= n1 || k >= n2) return 1.0; // beyond the grid: outside (closes the surface)
        const float v = F.v[nid(i, j, k)];
        return v <= -1e30f ? 1.0 : double(v); // no information: outside
    };
    auto gradAt = [&](int32_t i, int32_t j, int32_t k) -> Vec3 {
        const int32_t c[3] = {i, j, k}, nn[3] = {n0, n1, n2};
        Vec3 g;
        for (int a = 0; a < 3; ++a) {
            int32_t lo[3] = {c[0], c[1], c[2]}, hi[3] = {c[0], c[1], c[2]};
            lo[a] = std::max(-1, c[a] - 1), hi[a] = std::min(nn[a], c[a] + 1);
            const double d = (val(hi[0], hi[1], hi[2]) - val(lo[0], lo[1], lo[2])) / (double(hi[a] - lo[a]) * h);
            set(g, a, d);
        }
        return g;
    };
    auto pos = [&](int32_t i, int32_t j, int32_t k) { return Vec3{F.lo.x + i * h, F.lo.y + j * h, F.lo.z + k * h}; };
    // local cell topology: corner c = bx | by << 1 | bz << 2; edge id = axis * 4 + bit(axis+1) + 2 bit(axis+2) of its low corner
    auto bit = [](int c, int a) { return (c >> a) & 1; };
    auto edgeOf = [&](int c1, int c2) {
        const int lo = std::min(c1, c2), a = (c1 ^ c2) == 1 ? 0 : ((c1 ^ c2) == 2 ? 1 : 2);
        return a * 4 + bit(lo, (a + 1) % 3) + 2 * bit(lo, (a + 2) % 3);
    };
    auto edgeCorners = [&](int e, int& c1, int& c2) {
        const int a = e / 4, b0 = e & 1, b1 = (e >> 1) & 1;
        c1 = (b0 << ((a + 1) % 3)) | (b1 << ((a + 2) % 3));
        c2 = c1 | (1 << a);
    };
    struct CellVerts {
        std::array<int32_t, 12> v;
    };
    struct Local {
        std::vector<std::pair<Key, std::array<int32_t, 12>>> cells;
        std::vector<Vec3> verts;
        std::vector<uint64_t> tunnels; // saddle faces whose two curves this cell joins through its inside
    };
    // a face between two cells: key of the lower cell and the face's axis
    auto faceKey = [&](int32_t i, int32_t j, int32_t k, int f, int side) -> uint64_t {
        int32_t c[3] = {i, j, k};
        if (side == 0) c[f] -= 1;
        return ((uint64_t(uint32_t(c[0] + 2)) * uint64_t(n1 + 3) + uint64_t(uint32_t(c[1] + 2))) * uint64_t(n2 + 3) + uint64_t(uint32_t(c[2] + 2))) * 3u + uint64_t(f);
    };
    std::unordered_set<uint64_t> flipped; // saddle faces resolved the other way (to open a tunnel that both cells close)
    const int threads = n0 + 1; // cells -1 .. n0-1: one ring of cells beyond the grid so the surface closes there
    std::vector<Local> locals;
    auto cellPass = [&]() {
    locals.assign(size_t(threads), Local{});
    parallelFor(size_t(n0 + 1), [&](size_t ii) {
        Local& L = locals[ii];
        const int32_t i = int32_t(ii) - 1;
        for (int32_t j = -1; j < n1; ++j)
            for (int32_t k = -1; k < n2; ++k) {
                double cv[8];
                int inside = 0;
                for (int c = 0; c < 8; ++c) {
                    cv[c] = val(i + bit(c, 0), j + bit(c, 1), k + bit(c, 2));
                    inside += cv[c] < 0;
                }
                if (inside == 0 || inside == 8) continue;
                // crossing edges and their face links
                int parent[12];
                bool crossing[12];
                for (int e = 0; e < 12; ++e) {
                    parent[e] = e;
                    int c1, c2;
                    edgeCorners(e, c1, c2);
                    crossing[e] = (cv[c1] < 0) != (cv[c2] < 0);
                }
                std::function<int(int)> findp = [&](int x) { return parent[x] == x ? x : parent[x] = findp(parent[x]); };
                auto unite = [&](int a, int b) { parent[findp(a)] = findp(b); };
                for (int f = 0; f < 3; ++f)
                    for (int side = 0; side < 2; ++side) {
                        const int u = (f + 1) % 3, w = (f + 2) % 3;
                        int q[4];
                        const int ub[4] = {0, 1, 1, 0}, wb[4] = {0, 0, 1, 1};
                        for (int t = 0; t < 4; ++t) q[t] = (side << f) | (ub[t] << u) | (wb[t] << w);
                        int fe[4];
                        int cnt = 0;
                        for (int t = 0; t < 4; ++t) {
                            fe[t] = edgeOf(q[t], q[(t + 1) % 4]); // edge t joins q[t] and q[t+1]
                            cnt += crossing[fe[t]];
                        }
                        if (cnt == 2) {
                            int a = -1, b = -1;
                            for (int t = 0; t < 4; ++t)
                                if (crossing[fe[t]]) (a < 0 ? a : b) = fe[t];
                            unite(a, b);
                        } else if (cnt == 4) { // saddle: decide by the face centre, identically from both cells
                            const double centre = 0.25 * (cv[q[0]] + cv[q[1]] + cv[q[2]] + cv[q[3]]);
                            bool joinQ0Q2 = (centre < 0) == (cv[q[0]] < 0);
                            if (!flipped.empty() && flipped.count(faceKey(i, j, k, f, side))) joinQ0Q2 = !joinQ0Q2;
                            if (joinQ0Q2) { // q0 and q2 joined through the centre: curves around q1, q3
                                unite(fe[0], fe[1]);
                                unite(fe[2], fe[3]);
                            } else { // curves around q0 and q2
                                unite(fe[3], fe[0]);
                                unite(fe[1], fe[2]);
                            }
                        }
                    }
                // a saddle face whose two curves end up in one piece of this cell: a tunnel through the face. If the
                // cell on the other side joins them too, the edge between the two cells' vertices would carry four
                // triangles; such faces are resolved the other way and the cells solved again.
                for (int f = 0; f < 3; ++f)
                    for (int side = 0; side < 2; ++side) {
                        const int u = (f + 1) % 3, w = (f + 2) % 3;
                        const int ub[4] = {0, 1, 1, 0}, wb[4] = {0, 0, 1, 1};
                        int q[4], fe[4], cnt = 0;
                        for (int t = 0; t < 4; ++t) q[t] = (side << f) | (ub[t] << u) | (wb[t] << w);
                        for (int t = 0; t < 4; ++t) fe[t] = edgeOf(q[t], q[(t + 1) % 4]), cnt += crossing[fe[t]];
                        if (cnt == 4 && findp(fe[0]) == findp(fe[2])) L.tunnels.push_back(faceKey(i, j, k, f, side));
                    }
                std::array<int32_t, 12> vid;
                vid.fill(-1);
                const double mn[3] = {F.lo.x + i * h, F.lo.y + j * h, F.lo.z + k * h};
                const double mx[3] = {mn[0] + h, mn[1] + h, mn[2] + h};
                for (int root = 0; root < 12; ++root) {
                    if (!crossing[root] || findp(root) != root) continue;
                    Q4 Q{};
                    Vec3 sum{0, 0, 0};
                    int count = 0;
                    for (int e = 0; e < 12; ++e) {
                        if (!crossing[e] || findp(e) != root) continue;
                        int c1, c2;
                        edgeCorners(e, c1, c2);
                        const double t = cv[c1] / (cv[c1] - cv[c2]);
                        const int32_t a1[3] = {i + bit(c1, 0), j + bit(c1, 1), k + bit(c1, 2)}, a2[3] = {i + bit(c2, 0), j + bit(c2, 1), k + bit(c2, 2)};
                        const Vec3 p1 = pos(a1[0], a1[1], a1[2]), p2 = pos(a2[0], a2[1], a2[2]);
                        const Vec3 p{p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y), p1.z + t * (p2.z - p1.z)};
                        const Vec3 g1 = gradAt(a1[0], a1[1], a1[2]), g2 = gradAt(a2[0], a2[1], a2[2]);
                        const Vec3 nrm = unit({g1.x + t * (g2.x - g1.x), g1.y + t * (g2.y - g1.y), g1.z + t * (g2.z - g1.z)});
                        addPlane(Q, nrm, -dot(nrm, p));
                        sum = {sum.x + p.x, sum.y + p.y, sum.z + p.z};
                        ++count;
                    }
                    const Vec3 m{sum.x / count, sum.y / count, sum.z / count};
                    const double wreg = std::max(1e-6, o.regularizationWeight) * count;
                    for (int a = 0; a < 3; ++a) at(Q, a, a) += wreg;
                    at(Q, 0, 3) -= wreg * m.x, at(Q, 3, 0) -= wreg * m.x;
                    at(Q, 1, 3) -= wreg * m.y, at(Q, 3, 1) -= wreg * m.y;
                    at(Q, 2, 3) -= wreg * m.z, at(Q, 3, 2) -= wreg * m.z;
                    at(Q, 3, 3) += wreg * dot(m, m);
                    const int32_t local = int32_t(L.verts.size());
                    L.verts.push_back(solveInBox(Q, mn, mx));
                    for (int e = 0; e < 12; ++e)
                        if (crossing[e] && findp(e) == root) vid[size_t(e)] = local;
                }
                L.cells.push_back({Key{i, j, k}, vid});
            }
    });
    };
    for (int round = 0; round < 6; ++round) {
        cellPass();
        std::unordered_map<uint64_t, int> seen;
        for (const Local& L : locals)
            for (uint64_t t : L.tunnels) ++seen[t];
        size_t changed = 0;
        for (const auto& [face, count] : seen)
            if (count >= 2) {
                if (!flipped.erase(face)) flipped.insert(face);
                ++changed;
            }
        if (!changed) break;
    }
    ForgeMesh m;
    m.name = name;
    std::unordered_map<Key, std::array<int32_t, 12>, KeyHash> cells;
    size_t total = 0;
    for (const Local& L : locals) total += L.cells.size();
    cells.reserve(total * 2);
    for (Local& L : locals) {
        const int32_t base = int32_t(m.positions.size());
        for (const Vec3& p : L.verts) m.appendPoint(p);
        for (auto& [key, vid] : L.cells) {
            for (auto& x : vid)
                if (x >= 0) x += base;
            cells.emplace(key, vid);
        }
        L = Local{};
    }
    // one quad per crossing grid edge, from the piece of each of its four cells that contains it
    auto ekeyM = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
    std::unordered_map<uint64_t, uint8_t> edgeValM;
    edgeValM.reserve(total * 4);
    auto addTriM = [&](uint32_t u, uint32_t v1, uint32_t w) {
        if (u == v1 || v1 == w || w == u) return;
        m.appendFace({u, v1, w});
        ++edgeValM[ekeyM(u, v1)];
        ++edgeValM[ekeyM(v1, w)];
        ++edgeValM[ekeyM(w, u)];
    };
    auto emitQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        if (a == b || a == c || a == d || b == c || b == d || c == d) return;
        const Vec3 A = m.positions[a], Bv = m.positions[b], C = m.positions[c], D = m.positions[d];
        const Vec3 nabc = unit(cross(sub(Bv, A), sub(C, A))), nacd = unit(cross(sub(C, A), sub(D, A)));
        const Vec3 nabd = unit(cross(sub(Bv, A), sub(D, A))), nbcd = unit(cross(sub(C, Bv), sub(D, Bv)));
        bool diagAC = dot(nabc, nacd) >= dot(nabd, nbcd);
        const uint8_t acVal = edgeValM.count(ekeyM(a, c)) ? edgeValM[ekeyM(a, c)] : 0;
        const uint8_t bdVal = edgeValM.count(ekeyM(b, d)) ? edgeValM[ekeyM(b, d)] : 0;
        if (diagAC && acVal >= 2 && bdVal < 2) diagAC = false;
        else if (!diagAC && bdVal >= 2 && acVal < 2) diagAC = true;
        if (diagAC) {
            addTriM(a, b, c);
            addTriM(a, c, d);
        } else {
            addTriM(a, b, d);
            addTriM(b, c, d);
        }
    };
    for (int32_t i = -1; i <= n0; ++i)
        for (int32_t j = -1; j <= n1; ++j)
            for (int32_t k = -1; k <= n2; ++k) {
                const double va = val(i, j, k);
                const int32_t node[3] = {i, j, k}, nn[3] = {n0, n1, n2};
                for (int a = 0; a < 3; ++a) {
                    if (node[a] + 1 > nn[a]) continue;
                    int32_t up[3] = {i, j, k};
                    up[a] += 1;
                    const double vb = val(up[0], up[1], up[2]);
                    if ((va < 0) == (vb < 0)) continue;
                    const int a0 = (a + 1) % 3, a1 = (a + 2) % 3;
                    // cells around the edge, counter-clockwise about +a: offsets (0,0), (-1,0), (-1,-1), (0,-1) in (a0, a1)
                    const int o0[4] = {0, -1, -1, 0}, o1[4] = {0, 0, -1, -1};
                    int32_t vq[4];
                    bool ok = true;
                    for (int t = 0; t < 4 && ok; ++t) {
                        int32_t c[3] = {i, j, k};
                        c[a0] += o0[t], c[a1] += o1[t];
                        if (c[a0] < -1 || c[a1] < -1 || c[a0] >= nn[a0] || c[a1] >= nn[a1]) {
                            ok = false;
                            break;
                        }
                        auto it = cells.find(Key{c[0], c[1], c[2]});
                        if (it == cells.end()) {
                            ok = false;
                            break;
                        }
                        const int e = a * 4 + (o0[t] < 0 ? 1 : 0) + 2 * (o1[t] < 0 ? 1 : 0);
                        vq[t] = it->second[size_t(e)];
                        ok = vq[t] >= 0;
                    }
                    if (!ok) continue;
                    if (va < 0) emitQuad(uint32_t(vq[0]), uint32_t(vq[1]), uint32_t(vq[2]), uint32_t(vq[3])); // faces +a
                    else emitQuad(uint32_t(vq[3]), uint32_t(vq[2]), uint32_t(vq[1]), uint32_t(vq[0]));
                }
            }
    m.buildTopology();
    return m;
}

nlohmann::json dropSmallPieces(ForgeMesh& mesh, size_t minFaces) {
    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    std::vector<uint32_t> parent(nv);
    for (uint32_t i = 0; i < nv; ++i) parent[i] = i;
    auto find = [&](uint32_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s0 = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
        for (uint32_t c = s0 + 1; c < e; ++c) {
            const uint32_t a = find(mesh.cornerVerts[s0]), b = find(mesh.cornerVerts[c]);
            if (a != b) parent[a] = b;
        }
    }
    std::unordered_map<uint32_t, size_t> faces;
    for (size_t f = 0; f < nf; ++f) ++faces[find(mesh.cornerVerts[mesh.faceOffsets[f]])];
    size_t removedPieces = 0, removedFaces = 0;
    for (const auto& [root, count] : faces)
        if (count < minFaces) ++removedPieces, removedFaces += count;
    nlohmann::json rep = {{"pieces_before", faces.size()}, {"pieces_removed", removedPieces}, {"faces_removed", removedFaces}};
    if (!removedPieces) return rep;
    ForgeMesh out;
    out.name = mesh.name;
    std::vector<int64_t> remap(nv, -1);
    for (size_t f = 0; f < nf; ++f) {
        if (faces[find(mesh.cornerVerts[mesh.faceOffsets[f]])] < minFaces) continue;
        std::vector<uint32_t> poly;
        for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
            const uint32_t v = mesh.cornerVerts[c];
            if (remap[v] < 0) remap[v] = int64_t(out.appendPoint(mesh.positions[v]));
            poly.push_back(uint32_t(remap[v]));
        }
        out.appendFace(poly);
    }
    out.buildTopology();
    mesh = std::move(out);
    return rep;
}

nlohmann::json flexDualRemesh(ForgeMesh& mesh, const FlexDualGridOptions& o) {
    const size_t before = mesh.numFaces();
    const FlexDualGrid g = meshToFlexDualGrid(mesh, o);
    ForgeMesh out = flexDualGridToMesh(g, mesh.name);
    size_t flagged = 0;
    for (uint8_t f : g.flags) flagged += size_t((f & 1) + ((f >> 1) & 1) + ((f >> 2) & 1));
    nlohmann::json rep = {{"schema", "forge.flex-dual-remesh/1"},
                          {"voxel_mm", o.voxel * 1000.0},
                          {"faces_before", before},
                          {"active_voxels", g.coords.size()},
                          {"crossings", flagged},
                          {"triangles_after", out.numFaces()},
                          {"source", "TRELLIS.2 o-voxel flexible dual grid (MIT), ported"}};
    mesh = std::move(out);
    return rep;
}

} // namespace forge::blender
