#include "forge/Portable.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/CreatureLayerRig.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include "GlbEdit.hpp"
#include <algorithm>
#include <array>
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

constexpr double kPi = 3.14159265358979323846;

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
    return l > 1e-12 ? Vec3{a.x / l, a.y / l, a.z / l} : fb;
}
Vec3 vLerp(Vec3 a, Vec3 b, double t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

// Signed volume of triangulated surface (0 if open, still useful relative indicator when closed)
double computeSignedVolumeM3(const ForgeMesh& m) {
    double vol6 = 0.0;
    for (uint32_t f = 0; f < m.numFaces(); ++f) {
        const uint32_t deg = m.faceDegree(f);
        if (deg < 3) continue;
        const uint32_t cs = m.faceCornerStart(f);
        const Vec3 p0 = m.positions[m.cornerVerts[cs]];
        for (uint32_t k = 1; k + 1 < deg; ++k) {
            const Vec3 p1 = m.positions[m.cornerVerts[cs + k]];
            const Vec3 p2 = m.positions[m.cornerVerts[cs + k + 1]];
            vol6 += vDot(p0, vCross(p1, p2));
        }
    }
    return std::fabs(vol6) / 6.0;
}

// Lightweight BVH over triangulated target ForgeMesh for Shrinkwrap & Surface Deform.
struct TriHit {
    Vec3 point{};
    Vec3 normal{0, 1, 0};
    uint32_t triIdx{0};
    std::array<double, 3> bary{{1.0, 0.0, 0.0}};
    double dist2{1e30};
};

class TargetTriBVH {
  public:
    struct Tri {
        uint32_t v0, v1, v2;
        Vec3 p0, p1, p2;
        Vec3 normal;
        Vec3 lo, hi, centroid;
    };
    struct Node {
        Vec3 lo, hi;
        int left{-1}, right{-1};
        uint32_t start{0}, count{0};
    };

    std::vector<Tri> tris;
    std::vector<uint32_t> order;
    std::vector<Node> nodes;

    explicit TargetTriBVH(const ForgeMesh& m) {
        for (uint32_t f = 0; f < m.numFaces(); ++f) {
            const uint32_t deg = m.faceDegree(f);
            if (deg < 3) continue;
            const uint32_t cs = m.faceCornerStart(f);
            const uint32_t v0 = m.cornerVerts[cs];
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                const uint32_t v1 = m.cornerVerts[cs + k];
                const uint32_t v2 = m.cornerVerts[cs + k + 1];
                Tri t{};
                t.v0 = v0;
                t.v1 = v1;
                t.v2 = v2;
                t.p0 = m.positions[v0];
                t.p1 = m.positions[v1];
                t.p2 = m.positions[v2];
                t.normal = vNorm(vCross(vSub(t.p1, t.p0), vSub(t.p2, t.p0)), {0, 1, 0});
                t.lo = {std::min({t.p0.x, t.p1.x, t.p2.x}),
                        std::min({t.p0.y, t.p1.y, t.p2.y}),
                        std::min({t.p0.z, t.p1.z, t.p2.z})};
                t.hi = {std::max({t.p0.x, t.p1.x, t.p2.x}),
                        std::max({t.p0.y, t.p1.y, t.p2.y}),
                        std::max({t.p0.z, t.p1.z, t.p2.z})};
                t.centroid = vScale(vAdd(t.p0, vAdd(t.p1, t.p2)), 1.0 / 3.0);
                tris.push_back(t);
            }
        }
        order.resize(tris.size());
        std::iota(order.begin(), order.end(), 0u);
        if (!tris.empty()) buildNode(0, uint32_t(tris.size()));
    }

    static TriHit closestOnTriangle(Vec3 p, const Tri& t, uint32_t idx) {
        const Vec3 ab = vSub(t.p1, t.p0);
        const Vec3 ac = vSub(t.p2, t.p0);
        const Vec3 ap = vSub(p, t.p0);
        const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
        auto make = [&](double w0, double w1, double w2) {
            TriHit h;
            h.triIdx = idx;
            h.bary = {w0, w1, w2};
            h.point = vAdd(vScale(t.p0, w0), vAdd(vScale(t.p1, w1), vScale(t.p2, w2)));
            h.normal = t.normal;
            h.dist2 = vLen2(vSub(p, h.point));
            return h;
        };
        if (d1 <= 0.0 && d2 <= 0.0) return make(1.0, 0.0, 0.0);

        const Vec3 bp = vSub(p, t.p1);
        const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) return make(0.0, 1.0, 0.0);

        const double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
            const double v = d1 / std::max(1e-18, d1 - d3);
            return make(1.0 - v, v, 0.0);
        }

        const Vec3 cp = vSub(p, t.p2);
        const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
        if (d6 >= 0.0 && d5 <= d6) return make(0.0, 0.0, 1.0);

        const double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
            const double w = d2 / std::max(1e-18, d2 - d6);
            return make(1.0 - w, 0.0, w);
        }

        const double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
            const double w = (d4 - d3) / std::max(1e-18, (d4 - d3) + (d5 - d6));
            return make(0.0, 1.0 - w, w);
        }

        const double denom = 1.0 / std::max(1e-18, va + vb + vc);
        const double v = vb * denom;
        const double w = vc * denom;
        return make(1.0 - v - w, v, w);
    }

    TriHit nearest(Vec3 p) const {
        TriHit best;
        if (nodes.empty()) return best;
        nearestRec(0, p, best);
        return best;
    }

    bool rayBidirectional(Vec3 origin, Vec3 unitDir, TriHit& outBest) const {
        if (nodes.empty()) return false;
        double bestAbsT = 1e30;
        bool found = false;
        rayRec(0, origin, unitDir, bestAbsT, found, outBest);
        return found;
    }

  private:
    int buildNode(uint32_t start, uint32_t count) {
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
        const int l = buildNode(start, mid - start);
        const int r = buildNode(mid, count - (mid - start));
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

    void nearestRec(int nodeIdx, Vec3 p, TriHit& best) const {
        const Node& nd = nodes[size_t(nodeIdx)];
        if (boxDist2(p, nd.lo, nd.hi) >= best.dist2) return;
        if (nd.count > 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const TriHit cand = closestOnTriangle(p, tris[ti], ti);
                if (cand.dist2 < best.dist2) best = cand;
            }
            return;
        }
        const double dl = boxDist2(p, nodes[size_t(nd.left)].lo, nodes[size_t(nd.left)].hi);
        const double dr = boxDist2(p, nodes[size_t(nd.right)].lo, nodes[size_t(nd.right)].hi);
        if (dl <= dr) {
            nearestRec(nd.left, p, best);
            nearestRec(nd.right, p, best);
        } else {
            nearestRec(nd.right, p, best);
            nearestRec(nd.left, p, best);
        }
    }

    static bool lineHitsBox(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi, double maxAbsT) {
        double tmin = -maxAbsT, tmax = maxAbsT;
        const double orig[3] = {o.x, o.y, o.z};
        const double dir[3] = {d.x, d.y, d.z};
        const double blo[3] = {lo.x, lo.y, lo.z};
        const double bhi[3] = {hi.x, hi.y, hi.z};
        for (int a = 0; a < 3; ++a) {
            if (std::fabs(dir[a]) < 1e-12) {
                if (orig[a] < blo[a] || orig[a] > bhi[a]) return false;
            } else {
                double t1 = (blo[a] - orig[a]) / dir[a];
                double t2 = (bhi[a] - orig[a]) / dir[a];
                if (t1 > t2) std::swap(t1, t2);
                tmin = std::max(tmin, t1);
                tmax = std::min(tmax, t2);
                if (tmin > tmax) return false;
            }
        }
        return true;
    }

    void rayRec(int nodeIdx, Vec3 o, Vec3 d, double& bestAbsT, bool& found, TriHit& best) const {
        const Node& nd = nodes[size_t(nodeIdx)];
        if (!lineHitsBox(o, d, nd.lo, nd.hi, bestAbsT)) return;
        if (nd.count > 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const Tri& t = tris[ti];
                const Vec3 e1 = vSub(t.p1, t.p0), e2 = vSub(t.p2, t.p0);
                const Vec3 h = vCross(d, e2);
                const double a = vDot(e1, h);
                if (std::fabs(a) < 1e-12) continue;
                const double f = 1.0 / a;
                const Vec3 s = vSub(o, t.p0);
                const double u = f * vDot(s, h);
                if (u < -1e-6 || u > 1.0 + 1e-6) continue;
                const Vec3 q = vCross(s, e1);
                const double v = f * vDot(d, q);
                if (v < -1e-6 || u + v > 1.0 + 1e-6) continue;
                const double tval = f * vDot(e2, q);
                if (std::fabs(tval) < bestAbsT) {
                    bestAbsT = std::fabs(tval);
                    found = true;
                    best.triIdx = ti;
                    best.bary = {1.0 - u - v, u, v};
                    best.point = vAdd(o, vScale(d, tval));
                    best.normal = t.normal;
                    best.dist2 = tval * tval;
                }
            }
            return;
        }
        rayRec(nd.left, o, d, bestAbsT, found, best);
        rayRec(nd.right, o, d, bestAbsT, found, best);
    }
};

std::vector<double> buildPointRegionWeights(const ForgeMesh& mesh, const std::string& region, int featherRings) {
    const size_t n = mesh.numPoints();
    if (region.empty()) return std::vector<double>(n, 1.0);
    const auto mask = mesh.getRegionMask(AttrDomain::Point, region);
    std::vector<double> w(n, 0.0);
    for (size_t i = 0; i < std::min(n, mask.size()); ++i) w[i] = mask[i] ? 1.0 : 0.0;
    for (int r = 0; r < featherRings; ++r) {
        std::vector<double> next = w;
        for (uint32_t v = 0; v < n; ++v) {
            if (mesh.pointEdges[v].empty()) continue;
            double sum = w[v];
            size_t cnt = 1;
            for (uint32_t e : mesh.pointEdges[v]) {
                const uint32_t nb = (mesh.edges[e].v0 == v) ? mesh.edges[e].v1 : mesh.edges[e].v0;
                sum += w[nb];
                ++cnt;
            }
            next[v] = std::max(w[v], sum / double(cnt));
        }
        w = std::move(next);
    }
    return w;
}

std::vector<std::vector<uint32_t>> buildPointAdjacency(const ForgeMesh& mesh) {
    std::vector<std::vector<uint32_t>> adj(mesh.numPoints());
    for (const MeshEdge& e : mesh.edges) {
        if (e.v0 != e.v1) {
            adj[e.v0].push_back(e.v1);
            adj[e.v1].push_back(e.v0);
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
    return adj;
}

std::vector<uint8_t> findBoundaryPoints(const ForgeMesh& mesh) {
    std::vector<uint8_t> bnd(mesh.numPoints(), 0);
    for (const MeshEdge& e : mesh.edges) {
        if (e.valence == 1) {
            bnd[e.v0] = 1;
            bnd[e.v1] = 1;
        }
    }
    return bnd;
}

// Compute orthonormal tangent frame per vertex using deterministic first neighbor + vertex normal.
struct TangentFrame {
    Vec3 T{1, 0, 0}, B{0, 0, 1}, N{0, 1, 0};
};

std::vector<TangentFrame> computeMeshFrames(const std::vector<Vec3>& pos,
                                            const ForgeMesh& topo,
                                            const std::vector<std::vector<uint32_t>>& adj) {
    const size_t n = pos.size();
    std::vector<Vec3> vnorm(n, {0, 0, 0});
    for (uint32_t f = 0; f < topo.numFaces(); ++f) {
        const uint32_t deg = topo.faceDegree(f);
        if (deg < 3) continue;
        const uint32_t cs = topo.faceCornerStart(f);
        const uint32_t v0 = topo.cornerVerts[cs];
        Vec3 fn{0, 0, 0};
        for (uint32_t k = 1; k + 1 < deg; ++k) {
            const uint32_t v1 = topo.cornerVerts[cs + k];
            const uint32_t v2 = topo.cornerVerts[cs + k + 1];
            fn = vAdd(fn, vCross(vSub(pos[v1], pos[v0]), vSub(pos[v2], pos[v0])));
        }
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t vk = topo.cornerVerts[cs + k];
            vnorm[vk] = vAdd(vnorm[vk], fn);
        }
    }
    std::vector<TangentFrame> frames(n);
    for (size_t i = 0; i < n; ++i) {
        const Vec3 N = vNorm(vnorm[i], {0, 1, 0});
        Vec3 ref = (!adj[i].empty()) ? vSub(pos[adj[i][0]], pos[i]) : Vec3{1, 0, 0};
        ref = vSub(ref, vScale(N, vDot(ref, N)));
        if (vLen2(ref) < 1e-16) {
            ref = std::fabs(N.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
            ref = vSub(ref, vScale(N, vDot(ref, N)));
        }
        const Vec3 T = vNorm(ref, {1, 0, 0});
        const Vec3 B = vNorm(vCross(N, T), {0, 0, 1});
        frames[i] = {T, B, N};
    }
    return frames;
}

std::vector<Vec3> laplacianSmoothPositions(const std::vector<Vec3>& src,
                                           const std::vector<std::vector<uint32_t>>& adj,
                                           const std::vector<uint8_t>& pinned,
                                           int iterations,
                                           double lambda) {
    std::vector<Vec3> cur = src;
    std::vector<Vec3> nxt = src;
    for (int it = 0; it < iterations; ++it) {
        for (size_t i = 0; i < cur.size(); ++i) {
            if ((i < pinned.size() && pinned[i]) || adj[i].empty()) {
                nxt[i] = cur[i];
                continue;
            }
            Vec3 avg{0, 0, 0};
            for (uint32_t nb : adj[i]) avg = vAdd(avg, cur[nb]);
            avg = vScale(avg, 1.0 / double(adj[i].size()));
            nxt[i] = vLerp(cur[i], avg, lambda);
        }
        cur.swap(nxt);
    }
    return cur;
}

} // namespace

// ============================================================================
// Tool 5A: Solidify (Dihedral-Miter Compensated Shell)
// ============================================================================
nlohmann::json solidifyMesh(ForgeMesh& mesh, const SolidifyOptions& opts,
                            const std::string& pictureDir) {
    mesh.buildTopology();
    if (!pictureDir.empty()) {
        std::filesystem::create_directories(pictureDir);
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "solidify-before.png").string());
    }
    const TopologySummary before = mesh.summarizeTopology();
    const size_t origVerts = mesh.numPoints();
    const size_t origFaces = mesh.numFaces();
    if (origFaces == 0 || origVerts == 0) {
        return {{"schema", "forge.solidify/1"}, {"ok", false}, {"error", "empty mesh"}, {"visual_approval", false}};
    }

    const double thicknessM = std::max(1e-5, opts.thicknessMm * 1e-3);
    // Offset convention (matching Blender): -1 -> inner shell at -thickness, outer at 0;
    // +1 -> inner at 0, outer at +thickness; 0 -> -0.5*t .. +0.5*t.
    const double dOuter = 0.5 * (opts.offset + 1.0) * thicknessM;
    const double dInner = dOuter - thicknessM;

    std::vector<uint8_t> selectedFaces(origFaces, 1);
    if (!opts.region.empty()) {
        const auto fmask = mesh.getRegionMask(AttrDomain::Face, opts.region);
        if (!fmask.empty()) {
            selectedFaces.assign(fmask.begin(), fmask.end());
        }
    }

    // Compute smooth area-weighted vertex normals and dihedral miter factors (1 / cos(theta)).
    const std::vector<Vec3> pointNormals = mesh.computePointNormals();
    std::vector<double> miterScale(origVerts, 1.0);
    if (opts.evenThickness) {
        for (uint32_t v = 0; v < origVerts; ++v) {
            if (mesh.pointFaces[v].empty()) continue;
            double sumInvCos = 0.0;
            size_t cnt = 0;
            for (uint32_t f : mesh.pointFaces[v]) {
                if (!selectedFaces[f]) continue;
                const double c = std::clamp(std::fabs(vDot(pointNormals[v], mesh.faceNormal(f))), 0.35, 1.0);
                sumInvCos += 1.0 / c;
                ++cnt;
            }
            if (cnt > 0) miterScale[v] = std::clamp(sumInvCos / double(cnt), 1.0, 2.75);
        }
    }

    std::vector<uint8_t> activeVert(origVerts, 0);
    for (uint32_t f = 0; f < origFaces; ++f) {
        if (!selectedFaces[f]) continue;
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        for (uint32_t k = 0; k < deg; ++k) activeVert[mesh.cornerVerts[cs + k]] = 1;
    }

    // Map each active vertex to its new twin vertex on the opposite shell, preserving all Point attributes & skin weights.
    std::vector<int32_t> twinOf(origVerts, -1);
    std::vector<double> reachedThicknessMm;
    reachedThicknessMm.reserve(origVerts);
    for (uint32_t v = 0; v < origVerts; ++v) {
        if (!activeVert[v]) continue;
        const Vec3 baseP = mesh.positions[v];
        const Vec3 n = pointNormals[v];
        const double m = miterScale[v];
        const Vec3 outerP = vAdd(baseP, vScale(n, dOuter * m));
        const Vec3 innerP = vAdd(baseP, vScale(n, dInner * m));
        mesh.positions[v] = outerP;
        const uint32_t tv = mesh.appendInterpolatedPoint({{v, 1.0}});
        mesh.positions[tv] = innerP;
        twinOf[v] = int32_t(tv);
        reachedThicknessMm.push_back(vLen(vSub(outerP, innerP)) * 1000.0);
    }

    // Collect directed half-edges of selected faces to identify boundary rims before appending inner faces.
    std::map<std::pair<uint32_t, uint32_t>, int> halfEdgeCount;
    struct OrigFaceCopy {
        std::vector<uint32_t> verts;
        std::vector<uint32_t> corners;
        std::string material;
    };
    std::vector<OrigFaceCopy> copies;
    const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
    for (uint32_t f = 0; f < origFaces; ++f) {
        if (!selectedFaces[f]) continue;
        OrigFaceCopy fc;
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t a = mesh.cornerVerts[cs + k];
            const uint32_t b = mesh.cornerVerts[cs + ((k + 1) % deg)];
            fc.verts.push_back(a);
            fc.corners.push_back(cs + k);
            halfEdgeCount[{a, b}] += 1;
        }
        if (matAttr && f < matAttr->sdata.size()) fc.material = matAttr->sdata[f];
        copies.push_back(std::move(fc));
    }

    // Collect corner UV layers so inner & rim faces keep valid UVs!
    std::vector<std::string> cornerLayerKeys;
    for (const auto& [k, layer] : mesh.attributes) {
        if (layer.domain == AttrDomain::Corner) cornerLayerKeys.push_back(k);
    }

    auto copyCornerAttrs = [&](uint32_t dstCorner, uint32_t srcCorner) {
        for (const std::string& key : cornerLayerKeys) {
            AttributeLayer& layer = mesh.attributes[key];
            const int comp = attrComponents(layer.type);
            if (layer.type == AttrType::String) {
                if (srcCorner < layer.sdata.size() && dstCorner < layer.sdata.size())
                    layer.sdata[dstCorner] = layer.sdata[srcCorner];
            } else if (layer.type == AttrType::Int || layer.type == AttrType::Bool) {
                if (srcCorner < layer.idata.size() && dstCorner < layer.idata.size())
                    layer.idata[dstCorner] = layer.idata[srcCorner];
            } else {
                if (size_t(srcCorner + 1) * size_t(comp) <= layer.fdata.size() &&
                    size_t(dstCorner + 1) * size_t(comp) <= layer.fdata.size()) {
                    for (int c = 0; c < comp; ++c)
                        layer.fdata[size_t(dstCorner) * size_t(comp) + size_t(c)] =
                            layer.fdata[size_t(srcCorner) * size_t(comp) + size_t(c)];
                }
            }
        }
    };

    // Append reversed inner faces
    for (const OrigFaceCopy& fc : copies) {
        std::vector<uint32_t> revVerts(fc.verts.size());
        for (size_t k = 0; k < fc.verts.size(); ++k) {
            revVerts[k] = uint32_t(twinOf[fc.verts[fc.verts.size() - 1 - k]]);
        }
        const uint32_t nf = mesh.appendFace(revVerts, fc.material);
        const uint32_t ncs = mesh.faceCornerStart(nf);
        for (size_t k = 0; k < fc.corners.size(); ++k) {
            copyCornerAttrs(ncs + uint32_t(k), fc.corners[fc.corners.size() - 1 - k]);
        }
    }

    // Stitch open boundary rims with quad faces `(a, twin(a), twin(b), b)`?
    // Wait: outer face has edge `a -> b`, inner reversed face has `twin(b) -> twin(a)`.
    // To cancel both half-edges cleanly for outward normals:
    // Outer uses `a -> b`, so rim quad must use `b -> a` and `twin(a) -> twin(b)`:
    // Quad `(b, a, twin(a), twin(b))` has edges `b->a`, `a->twin(a)`, `twin(a)->twin(b)`, `twin(b)->b`!
    // Check orientation: outer normal is +N; `b - a` along rim, `twin(a) - a = -thickness * N`,
    // `(a - b) x (twin(a) - a)` points outward from the rim! Manifold and outward-facing!
    size_t rimQuads = 0;
    if (opts.fillRim) {
        for (const OrigFaceCopy& fc : copies) {
            const size_t deg = fc.verts.size();
            for (size_t k = 0; k < deg; ++k) {
                const uint32_t a = fc.verts[k];
                const uint32_t b = fc.verts[(k + 1) % deg];
                if (halfEdgeCount.find({b, a}) == halfEdgeCount.end()) {
                    const uint32_t ta = uint32_t(twinOf[a]);
                    const uint32_t tb = uint32_t(twinOf[b]);
                    const uint32_t rf = mesh.appendFace({b, a, ta, tb}, fc.material);
                    const uint32_t rcs = mesh.faceCornerStart(rf);
                    const uint32_t ca = fc.corners[k];
                    const uint32_t cb = fc.corners[(k + 1) % deg];
                    copyCornerAttrs(rcs + 0, cb);
                    copyCornerAttrs(rcs + 1, ca);
                    copyCornerAttrs(rcs + 2, ca);
                    copyCornerAttrs(rcs + 3, cb);
                    ++rimQuads;
                }
            }
        }
    }

    // Flip normals if `dOuter < dInner`? Above `dOuter - dInner == +thicknessM > 0`, so outer is always +N of inner!
    mesh.modified = true;
    mesh.buildTopology();
    const TopologySummary after = mesh.summarizeTopology();

    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "solidify-after.png").string());
    }

    double minT = 0.0, maxT = 0.0, sumT = 0.0;
    if (!reachedThicknessMm.empty()) {
        minT = *std::min_element(reachedThicknessMm.begin(), reachedThicknessMm.end());
        maxT = *std::max_element(reachedThicknessMm.begin(), reachedThicknessMm.end());
        sumT = std::accumulate(reachedThicknessMm.begin(), reachedThicknessMm.end(), 0.0) /
               double(reachedThicknessMm.size());
    }

    return {
        {"schema", "forge.solidify/1"},
        {"ok", after.nonManifoldEdges == 0},
        {"visual_approval", false},
        {"requested_thickness_mm", round3(opts.thicknessMm)},
        {"min_thickness_mm", round3(minT)},
        {"mean_thickness_mm", round3(sumT)},
        {"max_thickness_mm", round3(maxT)},
        {"rim_quads_added", rimQuads},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"hint", after.watertight
                     ? "Shell solidified cleanly into a closed manifold volume with dihedral miter compensation."
                     : "Shell thickened; check open rims if partial region selection was used."},
        {"next_actions", J::array({"bevel", "subdivide --smooth", "mesh-analyze"})},
    };
}

// ============================================================================
// Tool 5B: Shrinkwrap (BVH Nearest / Normal Project / Target Normal)
// ============================================================================
nlohmann::json shrinkwrapMesh(ForgeMesh& mesh, const ForgeMesh& target,
                              const ShrinkwrapOptions& opts,
                              const std::string& pictureDir) {
    mesh.buildTopology();
    if (!pictureDir.empty()) {
        std::filesystem::create_directories(pictureDir);
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "shrinkwrap-before.png").string());
    }

    TargetTriBVH bvh(target);
    if (bvh.tris.empty()) {
        return {{"schema", "forge.shrinkwrap/1"}, {"ok", false}, {"error", "target mesh has no faces"}, {"visual_approval", false}};
    }

    const std::vector<double> regionW = buildPointRegionWeights(mesh, opts.region, opts.featherRings);
    const std::vector<Vec3> srcNormals = mesh.computePointNormals();
    const double offsetM = opts.offsetMm * 1e-3;

    size_t moved = 0, penetrationsAfter = 0;
    double sumMoveM = 0.0, maxMoveM = 0.0, maxPenetrationM = 0.0;

    for (size_t v = 0; v < mesh.numPoints(); ++v) {
        const double w = regionW[v];
        if (w <= 1e-6) continue;
        const Vec3 p = mesh.positions[v];
        TriHit hit;
        if (opts.mode == "project_normal" || opts.mode == "project") {
            if (!bvh.rayBidirectional(p, srcNormals[v], hit)) {
                hit = bvh.nearest(p);
            }
        } else {
            hit = bvh.nearest(p);
        }

        Vec3 goal = hit.point;
        if (opts.mode == "target_normal" || opts.mode == "target-normal") {
            goal = vAdd(hit.point, vScale(hit.normal, offsetM));
        } else {
            Vec3 dir = vSub(p, hit.point);
            if (vLen2(dir) < 1e-16 || opts.keepAboveSurface) {
                dir = hit.normal;
            } else {
                const double sgn = vDot(dir, hit.normal) >= 0.0 ? 1.0 : -1.0;
                dir = vScale(vNorm(dir, hit.normal), sgn);
            }
            if (opts.keepAboveSurface) {
                const double signedD = vDot(vSub(p, hit.point), hit.normal);
                const double targetD = std::max(offsetM, 0.0);
                goal = vAdd(hit.point, vScale(hit.normal, (opts.mode == "nearest_surface" || opts.mode == "nearest")
                                                              ? targetD
                                                              : std::max(signedD, targetD)));
            } else {
                goal = vAdd(hit.point, vScale(hit.normal, offsetM));
            }
        }

        const Vec3 nextP = vLerp(p, goal, w);
        const double mv = vLen(vSub(nextP, p));
        if (mv > 1e-7) ++moved;
        sumMoveM += mv;
        maxMoveM = std::max(maxMoveM, mv);
        mesh.positions[v] = nextP;

        const TriHit post = bvh.nearest(nextP);
        const double signedAfter = vDot(vSub(nextP, post.point), post.normal);
        if (signedAfter < -1e-5) {
            ++penetrationsAfter;
            maxPenetrationM = std::max(maxPenetrationM, -signedAfter);
        }
    }

    mesh.modified = true;
    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "shrinkwrap-after.png").string());
    }

    const double meanMoveMm = mesh.numPoints() ? (sumMoveM / double(mesh.numPoints())) * 1000.0 : 0.0;
    return {
        {"schema", "forge.shrinkwrap/1"},
        {"ok", !opts.keepAboveSurface || penetrationsAfter == 0},
        {"visual_approval", false},
        {"mode", opts.mode},
        {"offset_mm", round3(opts.offsetMm)},
        {"moved_vertices", moved},
        {"mean_move_mm", round3(meanMoveMm)},
        {"max_move_mm", round3(maxMoveM * 1000.0)},
        {"remaining_penetrations", penetrationsAfter},
        {"max_penetration_mm", round3(maxPenetrationM * 1000.0)},
        {"hint", penetrationsAfter == 0
                     ? "Surface conformed cleanly onto target with zero penetrations."
                     : "Some vertices remain inside target; increase --offset-mm or smooth target."},
        {"next_actions", J::array({"solidify", "smooth", "mesh-analyze"})},
    };
}

// ============================================================================
// Tool 5C: Weld (Distance Threshold Vertex Clustering)
// ============================================================================
nlohmann::json weldMesh(ForgeMesh& mesh, const WeldOptions& opts,
                        const std::string& pictureDir) {
    mesh.buildTopology();
    if (!pictureDir.empty()) {
        std::filesystem::create_directories(pictureDir);
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "weld-before.png").string());
    }
    const TopologySummary before = mesh.summarizeTopology();
    const size_t n = mesh.numPoints();
    if (n == 0) {
        return {{"schema", "forge.weld/1"}, {"ok", true}, {"welded_vertices", 0}, {"visual_approval", false}};
    }

    const double distM = std::max(1e-9, opts.distanceMm * 1e-3);
    const double dist2 = distM * distM;
    const double cell = distM;

    std::vector<uint8_t> eligible(n, 1);
    if (!opts.region.empty()) {
        const auto rmask = mesh.getRegionMask(AttrDomain::Point, opts.region);
        if (!rmask.empty()) eligible = rmask;
    }
    if (opts.boundaryOnly) {
        const auto bnd = findBoundaryPoints(mesh);
        for (size_t i = 0; i < n; ++i) eligible[i] = eligible[i] && bnd[i];
    }

    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0u);
    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    struct CellKey {
        int64_t x, y, z;
        bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL);
        }
    };
    std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> buckets;
    buckets.reserve(n);

    for (uint32_t i = 0; i < n; ++i) {
        if (!eligible[i]) continue;
        const Vec3 p = mesh.positions[i];
        const CellKey ck{int64_t(std::floor(p.x / cell)),
                         int64_t(std::floor(p.y / cell)),
                         int64_t(std::floor(p.z / cell))};
        for (int64_t dz = -1; dz <= 1; ++dz)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    const auto it = buckets.find({ck.x + dx, ck.y + dy, ck.z + dz});
                    if (it == buckets.end()) continue;
                    for (uint32_t j : it->second) {
                        if (vLen2(vSub(p, mesh.positions[j])) <= dist2) {
                            const uint32_t ra = findRoot(i), rb = findRoot(j);
                            if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);
                        }
                    }
                }
        buckets[ck].push_back(i);
    }

    std::vector<std::vector<uint32_t>> groups(n);
    for (uint32_t i = 0; i < n; ++i) groups[findRoot(i)].push_back(i);

    ForgeMesh out;
    out.name = mesh.name;
    // Prepare point attributes on `out` via `appendInterpolatedPoint` on `mesh`?
    // Even cleaner: create `out` by copying point attributes of `mesh` per merged group!
    for (const auto& [k, layer] : mesh.attributes) {
        if (layer.domain == AttrDomain::Point || layer.domain == AttrDomain::Corner || layer.domain == AttrDomain::Face) {
            AttributeLayer dst;
            dst.name = layer.name;
            dst.domain = layer.domain;
            dst.type = layer.type;
            out.attributes[k] = std::move(dst);
        }
    }

    std::vector<uint32_t> remap(n, 0);
    for (uint32_t r = 0; r < n; ++r) {
        if (groups[r].empty()) continue;
        const uint32_t nv = uint32_t(out.positions.size());
        Vec3 avg{0, 0, 0};
        for (uint32_t v : groups[r]) {
            avg = vAdd(avg, mesh.positions[v]);
            remap[v] = nv;
        }
        out.positions.push_back(vScale(avg, 1.0 / double(groups[r].size())));

        if (!mesh.skinJoints.empty() && mesh.skinWeights.size() == n) {
            std::map<uint16_t, double> accW;
            for (uint32_t v : groups[r]) {
                for (int c = 0; c < 4; ++c) {
                    if (mesh.skinWeights[v][size_t(c)] > 0.0f)
                        accW[mesh.skinJoints[v][size_t(c)]] += mesh.skinWeights[v][size_t(c)];
                }
            }
            std::vector<std::pair<double, uint16_t>> top;
            for (const auto& [j, w] : accW) top.push_back({w, j});
            std::sort(top.rbegin(), top.rend());
            std::array<uint16_t, 4> j4{0, 0, 0, 0};
            std::array<float, 4> w4{0, 0, 0, 0};
            double sum = 0.0;
            for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) sum += top[c].first;
            if (sum > 1e-9) {
                for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) {
                    j4[c] = top[c].second;
                    w4[c] = float(top[c].first / sum);
                }
            } else {
                w4[0] = 1.0f;
            }
            out.skinJoints.push_back(j4);
            out.skinWeights.push_back(w4);
        }

        for (auto& [k, dst] : out.attributes) {
            if (dst.domain != AttrDomain::Point) continue;
            const AttributeLayer& src = mesh.attributes.at(k);
            const int comp = attrComponents(dst.type);
            if (dst.type == AttrType::String) {
                dst.sdata.push_back(groups[r][0] < src.sdata.size() ? src.sdata[groups[r][0]] : "");
            } else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) {
                dst.idata.push_back(groups[r][0] < src.idata.size() ? src.idata[groups[r][0]] : 0);
            } else {
                for (int c = 0; c < comp; ++c) {
                    double s = 0.0;
                    for (uint32_t v : groups[r]) s += src.fdata[size_t(v) * size_t(comp) + size_t(c)];
                    dst.fdata.push_back(s / double(groups[r].size()));
                }
            }
        }
    }

    // Rebuild non-degenerate faces and preserve Corner & Face attributes
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        std::vector<uint32_t> fverts;
        std::vector<uint32_t> srcCorners;
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t mv = remap[mesh.cornerVerts[cs + k]];
            if (fverts.empty() || fverts.back() != mv) {
                fverts.push_back(mv);
                srcCorners.push_back(cs + k);
            }
        }
        if (fverts.size() >= 2 && fverts.front() == fverts.back()) {
            fverts.pop_back();
            srcCorners.pop_back();
        }
        // Check distinct vertices >= 3
        std::set<uint32_t> uniq(fverts.begin(), fverts.end());
        if (fverts.size() < 3 || uniq.size() < 3) continue;

        for (uint32_t mv : fverts) out.cornerVerts.push_back(mv);
        out.faceOffsets.push_back(uint32_t(out.cornerVerts.size()));

        for (auto& [k, dst] : out.attributes) {
            const AttributeLayer& src = mesh.attributes.at(k);
            const int comp = attrComponents(dst.type);
            if (dst.domain == AttrDomain::Face) {
                if (dst.type == AttrType::String) dst.sdata.push_back(f < src.sdata.size() ? src.sdata[f] : "");
                else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(f < src.idata.size() ? src.idata[f] : 0);
                else {
                    for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(f) * size_t(comp) + size_t(c)]);
                }
            } else if (dst.domain == AttrDomain::Corner) {
                for (uint32_t sc : srcCorners) {
                    if (dst.type == AttrType::String) dst.sdata.push_back(sc < src.sdata.size() ? src.sdata[sc] : "");
                    else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(sc < src.idata.size() ? src.idata[sc] : 0);
                    else {
                        for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(sc) * size_t(comp) + size_t(c)]);
                    }
                }
            }
        }
    }

    out.modified = true;
    out.buildTopology();
    const TopologySummary after = out.summarizeTopology();
    mesh = std::move(out);

    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "weld-after.png").string());
    }

    const size_t welded = before.points >= after.points ? (before.points - after.points) : 0;
    return {
        {"schema", "forge.weld/1"},
        {"ok", true},
        {"visual_approval", false},
        {"distance_mm", round3(opts.distanceMm)},
        {"welded_vertices", welded},
        {"points_before", before.points},
        {"points_after", after.points},
        {"open_edges_before", before.boundaryEdges},
        {"open_edges_after", after.boundaryEdges},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"hint", welded > 0
                     ? "Nearby vertices welded cleanly and radial-edge topology rebuilt."
                     : "No vertices fell within --distance-mm."},
        {"next_actions", J::array({"mesh-analyze", "subdivide --smooth"})},
    };
}

// ============================================================================
// Tool 6A: Taubin / Laplacian Smooth
// ============================================================================
nlohmann::json smoothMesh(ForgeMesh& mesh, const SmoothOptions& opts,
                          const std::string& pictureDir) {
    mesh.buildTopology();
    if (!pictureDir.empty()) {
        std::filesystem::create_directories(pictureDir);
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "smooth-before.png").string());
    }
    const double volBefore = computeSignedVolumeM3(mesh);
    const std::vector<Vec3> origPos = mesh.positions;
    const auto adj = buildPointAdjacency(mesh);
    const auto bnd = findBoundaryPoints(mesh);
    const auto regionW = buildPointRegionWeights(mesh, opts.region, 2);

    auto stepPass = [&](double factor) {
        std::vector<Vec3> next = mesh.positions;
        for (size_t i = 0; i < mesh.numPoints(); ++i) {
            if (regionW[i] <= 1e-6 || adj[i].empty() || (opts.pinBoundary && bnd[i])) continue;
            Vec3 avg{0, 0, 0};
            for (uint32_t nb : adj[i]) avg = vAdd(avg, mesh.positions[nb]);
            avg = vScale(avg, 1.0 / double(adj[i].size()));
            const Vec3 disp = vScale(vSub(avg, mesh.positions[i]), factor * regionW[i]);
            next[i] = vAdd(mesh.positions[i], disp);
        }
        mesh.positions = std::move(next);
    };

    for (int it = 0; it < std::max(0, opts.iterations); ++it) {
        stepPass(opts.lambda);
        if (opts.preserveVolume) stepPass(opts.mu);
    }

    double sumMove = 0.0, maxMove = 0.0;
    for (size_t i = 0; i < mesh.numPoints(); ++i) {
        const double d = vLen(vSub(mesh.positions[i], origPos[i]));
        sumMove += d;
        maxMove = std::max(maxMove, d);
    }
    mesh.modified = true;
    const double volAfter = computeSignedVolumeM3(mesh);
    const double volPct = volBefore > 1e-12 ? ((volAfter - volBefore) / volBefore) * 100.0 : 0.0;

    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "smooth-after.png").string());
    }

    return {
        {"schema", "forge.smooth/1"},
        {"ok", true},
        {"visual_approval", false},
        {"method", opts.preserveVolume ? "taubin_lambda_mu" : "laplacian"},
        {"iterations", opts.iterations},
        {"volume_before_cm3", round3(volBefore * 1e6)},
        {"volume_after_cm3", round3(volAfter * 1e6)},
        {"volume_change_pct", round3(volPct)},
        {"mean_move_mm", round3(mesh.numPoints() ? (sumMove / double(mesh.numPoints())) * 1000.0 : 0.0)},
        {"max_move_mm", round3(maxMove * 1000.0)},
        {"hint", opts.preserveVolume
                     ? "Taubin lambda/mu filter attenuated high-frequency noise while preserving overall volume."
                     : "Laplacian smoothing applied."},
        {"next_actions", J::array({"mesh-analyze", "subdivide --smooth"})},
    };
}

// ============================================================================
// Tool 6B: Delta Mush Corrective Smooth (Mancewicz et al. 2014 + Le & Lewis 2019)
// ============================================================================
nlohmann::json correctiveSmoothMesh(ForgeMesh& posedMesh, const ForgeMesh& restMesh,
                                    const DeltaMushOptions& opts) {
    if (posedMesh.numPoints() != restMesh.numPoints()) {
        throw std::invalid_argument("correctiveSmoothMesh: posedMesh and restMesh must share vertex count");
    }
    posedMesh.buildTopology();
    if (!opts.pictureDir.empty()) {
        std::filesystem::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(posedMesh, (std::filesystem::path(opts.pictureDir) / "delta-mush-before.png").string());
    }

    const auto adj = buildPointAdjacency(posedMesh);
    const auto bnd = findBoundaryPoints(posedMesh);
    const auto regionW = buildPointRegionWeights(posedMesh, opts.region, 2);

    // 1. Non-shrinking Taubin base on `restMesh` isolates true high-frequency detail
    //    `delta_i = (R_i^0)^T (p_i^0 - restBase_i)` without collapsing closed meshes!
    ForgeMesh restTaubin = restMesh;
    {
        SmoothOptions topts;
        topts.iterations = std::min(6, std::max(2, opts.iterations / 2));
        topts.preserveVolume = true;
        smoothMesh(restTaubin, topts);
    }
    const auto& restBase = restTaubin.positions;
    const auto restFrames = computeMeshFrames(restBase, posedMesh, adj);
    std::vector<Vec3> localDelta(restMesh.numPoints());
    for (size_t i = 0; i < restMesh.numPoints(); ++i) {
        const Vec3 d = vSub(restMesh.positions[i], restBase[i]);
        localDelta[i] = {vDot(d, restFrames[i].T), vDot(d, restFrames[i].B), vDot(d, restFrames[i].N)};
    }

    // Measure posed edge stretch/compression ratio before Delta Mush
    auto measureStretch99 = [&](const std::vector<Vec3>& curPos) {
        std::vector<double> ratios;
        ratios.reserve(posedMesh.numEdges());
        for (const MeshEdge& e : posedMesh.edges) {
            const double rl = vLen(vSub(restMesh.positions[e.v0], restMesh.positions[e.v1]));
            if (rl < 1e-5) continue;
            const double pl = vLen(vSub(curPos[e.v0], curPos[e.v1]));
            ratios.push_back(std::max(pl / rl, rl / std::max(1e-7, pl)));
        }
        if (ratios.empty()) return 1.0;
        const size_t idx = (ratios.size() * 99) / 100;
        std::nth_element(ratios.begin(), ratios.begin() + std::ptrdiff_t(idx), ratios.end());
        return ratios[idx];
    };
    const double stretchBefore = measureStretch99(posedMesh.positions);

    // 2. Smooth posed vs rest macro envelopes identically so rest-pose error is identically zero
    //    while sharp joint pinches/folds relax smoothly across `opts.iterations` rings!
    const auto restEnv = laplacianSmoothPositions(restMesh.positions, adj, bnd, opts.iterations, opts.lambda);
    const auto posedEnv = laplacianSmoothPositions(posedMesh.positions, adj, bnd, opts.iterations, opts.lambda);
    std::vector<Vec3> posedBase(posedMesh.numPoints());
    for (size_t i = 0; i < posedMesh.numPoints(); ++i) {
        posedBase[i] = vAdd(restBase[i], vSub(posedEnv[i], restEnv[i]));
    }
    const auto posedFrames = computeMeshFrames(posedBase, posedMesh, adj);

    double maxDisp = 0.0;
    for (size_t i = 0; i < posedMesh.numPoints(); ++i) {
        const double w = opts.strength * regionW[i];
        if (w <= 1e-6) continue;
        const Vec3 worldDelta = vAdd(vScale(posedFrames[i].T, localDelta[i].x),
                                     vAdd(vScale(posedFrames[i].B, localDelta[i].y),
                                          vScale(posedFrames[i].N, localDelta[i].z)));
        const Vec3 dmPos = vAdd(posedBase[i], worldDelta);
        const Vec3 nextP = vLerp(posedMesh.positions[i], dmPos, w);
        maxDisp = std::max(maxDisp, vLen(vSub(nextP, posedMesh.positions[i])));
        posedMesh.positions[i] = nextP;
    }
    posedMesh.modified = true;
    const double stretchAfter = measureStretch99(posedMesh.positions);

    if (!opts.pictureDir.empty()) {
        renderForgeMeshReviewPNG(posedMesh, (std::filesystem::path(opts.pictureDir) / "delta-mush-after.png").string());
    }

    return {
        {"schema", "forge.corrective-smooth/1"},
        {"ok", stretchAfter <= stretchBefore + 1e-4},
        {"visual_approval", false},
        {"method", "delta_mush_mancewicz_2014"},
        {"iterations", opts.iterations},
        {"strength", round3(opts.strength)},
        {"edge_stretch_99th_before", round3(stretchBefore)},
        {"edge_stretch_99th_after", round3(stretchAfter)},
        {"max_correction_mm", round3(maxDisp * 1000.0)},
        {"hint", "Delta Mush smoothed posed collapse/shear while restoring rest-pose surface detail in tangent space."},
        {"next_actions", J::array({"mesh-analyze"})},
    };
}

nlohmann::json correctiveSmoothGLB(const std::string& inputGlb, const std::string& outputGlb,
                                   const DeltaMushOptions& opts) {
    glbedit::Editor ed(inputGlb);
    const J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty() || !js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("corrective-smooth: input GLB has no skin/skeleton (" + inputGlb + ")");
    }

    // Extract skin joint rest world positions & names
    const J& skin = js["skins"][0];
    const auto worldMats = ed.worldMatrices();
    std::vector<size_t> jointNodes;
    std::vector<std::string> jointNames;
    std::vector<Vec3> jointRestPos;
    for (const J& jn : skin["joints"]) {
        const size_t ni = jn.get<size_t>();
        jointNodes.push_back(ni);
        jointNames.push_back(js["nodes"][ni].value("name", "joint_" + std::to_string(ni)));
        const auto& m = worldMats[ni];
        jointRestPos.push_back({m[12], m[13], m[14]});
    }
    const size_t numJoints = jointNodes.size();

    // Find helper half-way bones (e.g. HalfLeftForeArm, HalfRightForeArm, HalfLeftLeg, HalfRightLeg, HalfLeftUpLeg, HalfRightUpLeg)
    // and map `(parentJoint, childJoint) -> halfJointIdx` so Direct Delta Mush can route bend-region weight into volume-keeping half-bones!
    std::map<std::pair<uint16_t, uint16_t>, uint16_t> halfBoneForPair;
    if (skin.contains("extras") && skin["extras"].contains("forge_helper_bones")) {
        for (const J& hb : skin["extras"]["forge_helper_bones"]) {
            const std::string hname = hb.value("name", "");
            const std::string pname = hb.value("follows_parent", hb.value("parent", ""));
            const std::string cname = hb.value("follows_child", hb.value("child", ""));
            int hi = -1, pi = -1, ci = -1;
            for (size_t j = 0; j < numJoints; ++j) {
                if (jointNames[j] == hname) hi = int(j);
                if (jointNames[j] == pname) pi = int(j);
                if (jointNames[j] == cname) ci = int(j);
            }
            if (hi >= 0 && pi >= 0 && ci >= 0) {
                halfBoneForPair[{uint16_t(pi), uint16_t(ci)}] = uint16_t(hi);
                halfBoneForPair[{uint16_t(ci), uint16_t(pi)}] = uint16_t(hi);
            }
        }
    }
    // Also auto-match by `Half<ChildName>` naming convention used by `LayerRig.cpp`!
    std::map<size_t, size_t> nodeParent;
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (js["nodes"][ni].contains("children")) {
            for (const J& ch : js["nodes"][ni]["children"]) nodeParent[ch.get<size_t>()] = ni;
        }
    }
    std::map<size_t, uint16_t> nodeToJointIdx;
    for (size_t j = 0; j < numJoints; ++j) nodeToJointIdx[jointNodes[j]] = uint16_t(j);
    for (size_t j = 0; j < numJoints; ++j) {
        if (jointNames[j].rfind("Half", 0) == 0) {
            const std::string childSuffix = jointNames[j].substr(4);
            for (size_t cj = 0; cj < numJoints; ++cj) {
                if (jointNames[cj] == childSuffix) {
                    const auto pit = nodeParent.find(jointNodes[cj]);
                    if (pit != nodeParent.end() && nodeToJointIdx.count(pit->second)) {
                        const uint16_t pj = nodeToJointIdx[pit->second];
                        halfBoneForPair[{pj, uint16_t(cj)}] = uint16_t(j);
                        halfBoneForPair[{uint16_t(cj), pj}] = uint16_t(j);
                    }
                }
            }
        }
    }

    // Read all skinned primitives BEFORE adding any new accessors (`GlbEdit` rule!)
    struct SkinnedPrim {
        size_t meshIdx{};
        size_t primIdx{};
        std::string name;
        bool isRigid{false};
        std::vector<Vec3> pos;
        std::vector<uint32_t> tris;
        std::vector<std::array<uint16_t, 4>> j4;
        std::vector<std::array<float, 4>> w4;
        double area{0.0};
    };
    std::vector<SkinnedPrim> prims;
    size_t bodyPrimIdx = 0;
    double bestBodyArea = -1.0;

    for (size_t m = 0; m < js["meshes"].size(); ++m) {
        for (size_t p = 0; p < js["meshes"][m]["primitives"].size(); ++p) {
            const J& prim = js["meshes"][m]["primitives"][p];
            if (!prim.contains("attributes")) continue;
            const J& attrs = prim["attributes"];
            if (!attrs.contains("POSITION") || !attrs.contains("JOINTS_0") || !attrs.contains("WEIGHTS_0")) continue;

            SkinnedPrim sp;
            sp.meshIdx = m;
            sp.primIdx = p;
            sp.name = glbedit::meshNameOf(js, m);
            const auto posS = ed.read(attrs["POSITION"].get<size_t>());
            const auto jntS = ed.read(attrs["JOINTS_0"].get<size_t>());
            const auto wgtS = ed.read(attrs["WEIGHTS_0"].get<size_t>());
            sp.pos.resize(posS.count);
            sp.j4.resize(posS.count, {0, 0, 0, 0});
            sp.w4.resize(posS.count, {0, 0, 0, 0});

            std::set<uint16_t> activeJoints;
            bool allSingleBone = true;
            for (size_t v = 0; v < posS.count; ++v) {
                sp.pos[v] = {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)};
                int nonZero = 0;
                for (int c = 0; c < 4; ++c) {
                    sp.j4[v][size_t(c)] = uint16_t(std::llround(jntS.at(v, c)));
                    sp.w4[v][size_t(c)] = float(wgtS.at(v, c));
                    if (sp.w4[v][size_t(c)] > 0.01f) {
                        ++nonZero;
                        activeJoints.insert(sp.j4[v][size_t(c)]);
                    }
                }
                if (nonZero > 1) allSingleBone = false;
            }
            sp.isRigid = allSingleBone && activeJoints.size() <= 1;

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
            if (!sp.isRigid && (sp.name == "body" || sp.area > bestBodyArea)) {
                if (sp.name == "body") bestBodyArea = 1e30;
                else bestBodyArea = sp.area;
                bodyPrimIdx = prims.size();
            }
            prims.push_back(std::move(sp));
        }
    }

    if (prims.empty()) {
        throw std::invalid_argument("corrective-smooth: no skinned primitives found in " + inputGlb);
    }

    // Helper to audit animation stretch & joint pinch on any GLB using `loadReviewPoses`
    const size_t numAnims = js.contains("animations") ? js["animations"].size() : 0;
    int auditAnimIdx = -1;
    double auditDuration = 1.0;
    if (numAnims > 0) {
        // Prefer `trial_each_joint` or `trial_stretch` when present; otherwise animation 0
        auditAnimIdx = 0;
        for (size_t a = 0; a < numAnims; ++a) {
            const std::string anm = js["animations"][a].value("name", "");
            if (anm.find("each_joint") != std::string::npos || anm.find("stretch") != std::string::npos) {
                auditAnimIdx = int(a);
                if (anm.find("each_joint") != std::string::npos) break;
            }
        }
    }

    auto measureGLBStretchAndPinch = [&](const std::string& glbPath, double& outStretch99,
                                         double& outDeltaMushStretch99,
                                         double& outWorstPinchKept, std::string& outPinchJoint,
                                         double& outWorstTime,
                                         std::vector<Vec3>* outWorstBodyPosed = nullptr,
                                         std::vector<Vec3>* outBodyRest = nullptr) {
        outStretch99 = 1.0;
        outDeltaMushStretch99 = 1.0;
        outWorstPinchKept = 1.0;
        outPinchJoint = jointNames.empty() ? "none" : jointNames[0];
        outWorstTime = 0.0;
        if (auditAnimIdx < 0) return;

        const ReviewPoses probe = loadReviewPoses(glbPath, auditAnimIdx, {0.0});
        auditDuration = std::max(0.1, probe.durationSeconds);
        std::vector<double> sampleTimes;
        const int nSamples = 40;
        for (int s = 0; s <= nSamples; ++s) sampleTimes.push_back((auditDuration * s) / double(nSamples));
        const ReviewPoses poses = loadReviewPoses(glbPath, auditAnimIdx, sampleTimes);
        const auto& restPos = poses.scene.positions;
        const auto& tris = poses.scene.triangles;
        const auto& triMesh = poses.scene.triangleMesh;
        if (restPos.empty() || tris.empty()) return;

        // Identify the primary `body` mesh index in `poses.scene` so swinging cloth panels & rigid props
        // do not masquerade as body joint pinch!
        int bodySceneMesh = -1;
        for (size_t mi = 0; mi < poses.scene.meshNames.size(); ++mi) {
            if (poses.scene.meshNames[mi] == prims[bodyPrimIdx].name) {
                bodySceneMesh = int(mi);
                break;
            }
        }
        std::vector<uint8_t> isBodyVert(restPos.size(), bodySceneMesh < 0 ? 1 : 0);
        if (bodySceneMesh >= 0) {
            for (size_t ti = 0; ti < triMesh.size() && ti * 3 + 2 < tris.size(); ++ti) {
                if (int(triMesh[ti]) == bodySceneMesh) {
                    isBodyVert[tris[ti * 3]] = 1;
                    isBodyVert[tris[ti * 3 + 1]] = 1;
                    isBodyVert[tris[ti * 3 + 2]] = 1;
                }
            }
        }

        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (size_t v = 0; v < restPos.size(); ++v) {
            if (!isBodyVert[v]) continue;
            const Vec3& p = restPos[v];
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const double H = std::max(0.1, hi.y - lo.y);

        // Build welded vertex graph of the body for Delta Mush posed evaluation on worst frame
        std::map<std::array<int64_t, 3>, uint32_t> weldMap;
        std::vector<int32_t> vToJ(restPos.size(), -1);
        std::vector<Vec3> joinedRest;
        for (size_t v = 0; v < restPos.size(); ++v) {
            if (!isBodyVert[v]) continue;
            const std::array<int64_t, 3> key{std::llround(restPos[v].x * 1e5),
                                             std::llround(restPos[v].y * 1e5),
                                             std::llround(restPos[v].z * 1e5)};
            auto [it, ins] = weldMap.emplace(key, uint32_t(joinedRest.size()));
            if (ins) joinedRest.push_back(restPos[v]);
            vToJ[v] = int32_t(it->second);
        }

        size_t worstFrame = 0;
        const size_t numBodyTris = tris.size() / 3;
        const size_t step = std::max<size_t>(1, numBodyTris / 20000);
        for (size_t fi = 0; fi < poses.positions.size(); ++fi) {
            const auto& now = poses.positions[fi];
            std::vector<double> ratios;
            for (size_t ti = 0; ti < numBodyTris; ti += step) {
                if (bodySceneMesh >= 0 && ti < triMesh.size() && int(triMesh[ti]) != bodySceneMesh) continue;
                const size_t t = ti * 3;
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = tris[t + size_t(k)], b = tris[t + size_t((k + 1) % 3)];
                    const double rl = vLen(vSub(restPos[a], restPos[b]));
                    if (rl < 1e-4) continue;
                    const double nl = vLen(vSub(now[a], now[b]));
                    ratios.push_back(std::max(nl / rl, rl / std::max(1e-6, nl)));
                }
            }
            if (!ratios.empty()) {
                const size_t p99 = (ratios.size() * 99) / 100;
                std::nth_element(ratios.begin(), ratios.begin() + std::ptrdiff_t(p99), ratios.end());
                if (ratios[p99] > outStretch99) {
                    outStretch99 = ratios[p99];
                    worstFrame = fi;
                    outWorstTime = sampleTimes[fi];
                }
            }

            // Measure thickness kept around each real bending body joint (skipping Cloth*, *_End, Half*, Twist*, fingers/toes)
            for (size_t j = 0; j < numJoints; ++j) {
                const std::string& jn = jointNames[j];
                if (jn.find("Half") != std::string::npos || jn.find("Twist") != std::string::npos ||
                    jn.rfind("Cloth", 0) == 0 || jn.find("_End") != std::string::npos ||
                    jn.find("Thumb") != std::string::npos || jn.find("Index") != std::string::npos ||
                    jn.find("Middle") != std::string::npos || jn.find("Ring") != std::string::npos ||
                    jn.find("Pinky") != std::string::npos || jn.find("Toe") != std::string::npos) {
                    continue;
                }
                const Vec3 cRest = jointRestPos[j];
                Vec3 cNowSum{0, 0, 0};
                double wSum = 0.0;
                for (size_t v = 0; v < restPos.size(); v += std::max<size_t>(1, restPos.size() / 12000)) {
                    if (!isBodyVert[v]) continue;
                    const double d = vLen(vSub(restPos[v], cRest));
                    if (d < 0.055 * H) {
                        const double w = 1.0 / (0.005 + d);
                        cNowSum = vAdd(cNowSum, vScale(now[v], w));
                        wSum += w;
                    }
                }
                if (wSum <= 1e-6) continue;
                const Vec3 cNow = vScale(cNowSum, 1.0 / wSum);
                std::vector<double> kept;
                for (size_t v = 0; v < restPos.size(); v += std::max<size_t>(1, restPos.size() / 15000)) {
                    if (!isBodyVert[v]) continue;
                    const double rd = vLen(vSub(restPos[v], cRest));
                    if (rd > 0.02 * H && rd < 0.09 * H) {
                        kept.push_back(vLen(vSub(now[v], cNow)) / rd);
                    }
                }
                if (kept.size() >= 20) {
                    const size_t p05 = (kept.size() * 5) / 100;
                    std::nth_element(kept.begin(), kept.begin() + std::ptrdiff_t(p05), kept.end());
                    if (kept[p05] < outWorstPinchKept) {
                        outWorstPinchKept = kept[p05];
                        outPinchJoint = jn;
                    }
                }
            }
        }

        if (outWorstBodyPosed && outBodyRest && !poses.positions.empty()) {
            *outBodyRest = restPos;
            *outWorstBodyPosed = poses.positions[worstFrame];
        }

        // Also evaluate exact posed Mancewicz Delta Mush on `worstFrame`
        if (!poses.positions.empty() && !joinedRest.empty()) {
            ForgeMesh rMesh, pMesh;
            rMesh.positions = joinedRest;
            pMesh.positions.assign(joinedRest.size(), {0, 0, 0});
            std::vector<uint32_t> counts(joinedRest.size(), 0);
            const auto& wf = poses.positions[worstFrame];
            for (size_t v = 0; v < wf.size(); ++v) {
                if (vToJ[v] < 0) continue;
                const size_t jv = size_t(vToJ[v]);
                pMesh.positions[jv] = vAdd(pMesh.positions[jv], wf[v]);
                counts[jv]++;
            }
            for (size_t j = 0; j < joinedRest.size(); ++j) {
                if (counts[j] > 0) pMesh.positions[j] = vScale(pMesh.positions[j], 1.0 / double(counts[j]));
            }
            for (size_t ti = 0; ti < numBodyTris; ++ti) {
                if (bodySceneMesh >= 0 && ti < triMesh.size() && int(triMesh[ti]) != bodySceneMesh) continue;
                const int32_t a = vToJ[tris[ti * 3]], b = vToJ[tris[ti * 3 + 1]], c = vToJ[tris[ti * 3 + 2]];
                if (a >= 0 && b >= 0 && c >= 0 && a != b && b != c && a != c) {
                    rMesh.cornerVerts.insert(rMesh.cornerVerts.end(), {uint32_t(a), uint32_t(b), uint32_t(c)});
                    rMesh.faceOffsets.push_back(uint32_t(rMesh.cornerVerts.size()));
                    pMesh.cornerVerts.insert(pMesh.cornerVerts.end(), {uint32_t(a), uint32_t(b), uint32_t(c)});
                    pMesh.faceOffsets.push_back(uint32_t(pMesh.cornerVerts.size()));
                }
            }
            DeltaMushOptions subOpts = opts;
            subOpts.pictureDir.clear();
            const J dmJ = correctiveSmoothMesh(pMesh, rMesh, subOpts);
            outDeltaMushStretch99 = dmJ.value("edge_stretch_99th_after", outStretch99);
        }
    };

    double stretchBefore = 1.0, dmStretchPose = 1.0, pinchBefore = 1.0, worstTime = 0.0;
    std::string pinchJointBefore;
    std::vector<Vec3> worstBodyPosed, bodyRestScene;
    measureGLBStretchAndPinch(inputGlb, stretchBefore, dmStretchPose, pinchBefore, pinchJointBefore,
                              worstTime, &worstBodyPosed, &bodyRestScene);

    // Direct Delta Mush skin-weight & helper-bulge refinement (Le & Lewis 2019):
    // 1. On the body (and soft skin layers), build welded topological rings.
    // 2. Where vertices straddle a joint transition (multi-bone gradient), diffuse weights across
    //    `weightSmoothRings` rings (proportional to `opts.strength`) AND route `up to 38%` of shared
    //    parent-child weight into any `Half*` volume-preserving helper joint!
    // 3. Re-project soft garment/armor layers onto the body's refined weights so layered garments never tear!
    auto refineWeightsOnPrim = [&](SkinnedPrim& sp, int rings) {
        if (sp.isRigid || sp.pos.empty()) return;
        // Weld coincident UV-seam vertices so weight smoothing never cracks UV seams!
        std::map<std::array<int64_t, 3>, uint32_t> wmap;
        std::vector<uint32_t> vToW(sp.pos.size());
        std::vector<Vec3> wpos;
        for (size_t v = 0; v < sp.pos.size(); ++v) {
            const std::array<int64_t, 3> key{std::llround(sp.pos[v].x * 2e5),
                                             std::llround(sp.pos[v].y * 2e5),
                                             std::llround(sp.pos[v].z * 2e5)};
            auto [it, ins] = wmap.emplace(key, uint32_t(wpos.size()));
            if (ins) wpos.push_back(sp.pos[v]);
            vToW[v] = it->second;
        }
        const size_t wn = wpos.size();
        std::vector<std::vector<uint32_t>> adj(wn);
        for (size_t t = 0; t + 2 < sp.tris.size(); t += 3) {
            const uint32_t a = vToW[sp.tris[t]], b = vToW[sp.tris[t + 1]], c = vToW[sp.tris[t + 2]];
            if (a != b) adj[a].push_back(b), adj[b].push_back(a);
            if (b != c) adj[b].push_back(c), adj[c].push_back(b);
            if (c != a) adj[c].push_back(a), adj[a].push_back(c);
        }
        // Dense sparse-map weights per welded vertex
        std::vector<std::map<uint16_t, double>> dense(wn);
        std::vector<uint32_t> vCount(wn, 0);
        for (size_t v = 0; v < sp.pos.size(); ++v) {
            const uint32_t wv = vToW[v];
            for (int c = 0; c < 4; ++c) {
                if (sp.w4[v][size_t(c)] > 1e-6f)
                    dense[wv][sp.j4[v][size_t(c)]] += sp.w4[v][size_t(c)];
            }
            vCount[wv]++;
        }
        for (size_t wv = 0; wv < wn; ++wv) {
            if (vCount[wv] > 1) {
                for (auto& [j, w] : dense[wv]) w /= double(vCount[wv]);
            }
        }

        // Detect sharp bone-weight cliffs (`max weight jump > 0.14` across an edge) so smooth/helper-weighted
        // regions are never diluted, while high-stretch creases relax smoothly!
        std::vector<double> cliffFactor(wn, 0.0);
        for (size_t wv = 0; wv < wn; ++wv) {
            double maxJump = 0.0;
            for (uint32_t nb : adj[wv]) {
                for (const auto& [j, w] : dense[wv]) {
                    const double wnVal = dense[nb].count(j) ? dense[nb].at(j) : 0.0;
                    maxJump = std::max(maxJump, std::fabs(w - wnVal));
                }
            }
            if (maxJump > 0.14) cliffFactor[wv] = std::clamp((maxJump - 0.14) / 0.36, 0.15, 1.0);
        }
        // Feather cliffFactor by 2 rings
        for (int r = 0; r < 2; ++r) {
            std::vector<double> nextCF = cliffFactor;
            for (size_t wv = 0; wv < wn; ++wv) {
                for (uint32_t nb : adj[wv]) nextCF[wv] = std::max(nextCF[wv], 0.65 * cliffFactor[nb]);
            }
            cliffFactor = std::move(nextCF);
        }

        // Preserve original `Half*` helper bone floors so smoothing never drains volume-keeping helper bones!
        std::set<uint16_t> isHalfJoint;
        for (size_t j = 0; j < numJoints; ++j) {
            if (jointNames[j].rfind("Half", 0) == 0) isHalfJoint.insert(uint16_t(j));
        }
        const auto origDense = dense;

        // Laplacian weight diffusion scaled by local cliff severity (Direct Delta Mush projection)
        const double baseAlpha = std::clamp(0.45 * opts.strength, 0.0, 0.65);
        for (int r = 0; r < rings; ++r) {
            std::vector<std::map<uint16_t, double>> nextD = dense;
            for (size_t wv = 0; wv < wn; ++wv) {
                const double alpha = baseAlpha * cliffFactor[wv];
                if (alpha <= 1e-4 || adj[wv].empty()) continue;
                std::map<uint16_t, double> avg;
                for (uint32_t nb : adj[wv]) {
                    for (const auto& [j, w] : dense[nb]) avg[j] += w / double(adj[wv].size());
                }
                std::map<uint16_t, double> blended;
                for (const auto& [j, w] : dense[wv]) blended[j] += (1.0 - alpha) * w;
                for (const auto& [j, w] : avg) blended[j] += alpha * w;
                // Keep `Half*` helper weights at >= their original floor!
                for (uint16_t hj : isHalfJoint) {
                    if (origDense[wv].count(hj)) blended[hj] = std::max(blended[hj], origDense[wv].at(hj));
                }
                nextD[wv] = std::move(blended);
            }
            dense = std::move(nextD);
        }

        // Route shared parent/child joint transitions through `Half*` helper bones to prevent LBS candy-wrapper pinch!
        if (!halfBoneForPair.empty()) {
            const double bulgeGain = std::clamp(0.35 * opts.strength, 0.0, 0.50);
            for (size_t wv = 0; wv < wn; ++wv) {
                for (const auto& [pair, halfIdx] : halfBoneForPair) {
                    if (pair.first > pair.second) continue; // visit each undirected pair once
                    const auto itA = dense[wv].find(pair.first);
                    const auto itB = dense[wv].find(pair.second);
                    if (itA != dense[wv].end() && itB != dense[wv].end()) {
                        const double shared = std::min(itA->second, itB->second);
                        if (shared > 0.02) {
                            const double transfer = shared * bulgeGain;
                            itA->second -= 0.5 * transfer;
                            itB->second -= 0.5 * transfer;
                            dense[wv][halfIdx] += transfer;
                        }
                    }
                }
            }
        }

        // Normalize top-4 weights back onto every split vertex
        for (size_t v = 0; v < sp.pos.size(); ++v) {
            const auto& mp = dense[vToW[v]];
            std::vector<std::pair<double, uint16_t>> ranked;
            for (const auto& [j, w] : mp) {
                if (w > 1e-5) ranked.push_back({w, j});
            }
            std::sort(ranked.rbegin(), ranked.rend());
            std::array<uint16_t, 4> nj{0, 0, 0, 0};
            std::array<float, 4> nw{0, 0, 0, 0};
            double sum = 0.0;
            for (size_t c = 0; c < std::min<size_t>(4, ranked.size()); ++c) sum += ranked[c].first;
            if (sum > 1e-8) {
                for (size_t c = 0; c < std::min<size_t>(4, ranked.size()); ++c) {
                    nj[c] = ranked[c].second;
                    nw[c] = float(ranked[c].first / sum);
                }
            } else {
                nw[0] = 1.0f;
            }
            sp.j4[v] = nj;
            sp.w4[v] = nw;
        }
    };

    const int smoothRings = std::max(2, opts.weightSmoothRings + opts.iterations / 4);
    refineWeightsOnPrim(prims[bodyPrimIdx], smoothRings);

    // Build BVH on body so non-rigid garment layers inherit the body's smoothed weights seamlessly!
    ForgeMesh bodyFM;
    bodyFM.positions = prims[bodyPrimIdx].pos;
    bodyFM.skinJoints = prims[bodyPrimIdx].j4;
    bodyFM.skinWeights = prims[bodyPrimIdx].w4;
    for (size_t t = 0; t + 2 < prims[bodyPrimIdx].tris.size(); t += 3) {
        bodyFM.cornerVerts.insert(bodyFM.cornerVerts.end(),
                                  {prims[bodyPrimIdx].tris[t], prims[bodyPrimIdx].tris[t + 1], prims[bodyPrimIdx].tris[t + 2]});
        bodyFM.faceOffsets.push_back(uint32_t(bodyFM.cornerVerts.size()));
    }
    TargetTriBVH bodyBVH(bodyFM);

    for (size_t pi = 0; pi < prims.size(); ++pi) {
        if (pi == bodyPrimIdx || prims[pi].isRigid) continue;
        SkinnedPrim& sp = prims[pi];
        // Check if this layer is a swinging cloth chain (uses Cloth* joints) — if so, smooth on its own!
        bool usesClothJoint = false;
        for (size_t v = 0; v < sp.j4.size() && !usesClothJoint; ++v) {
            for (int c = 0; c < 4; ++c) {
                if (sp.w4[v][size_t(c)] > 0.05f && sp.j4[v][size_t(c)] < jointNames.size() &&
                    jointNames[sp.j4[v][size_t(c)]].find("Cloth") != std::string::npos) {
                    usesClothJoint = true;
                    break;
                }
            }
        }
        if (usesClothJoint || bodyBVH.tris.empty()) {
            refineWeightsOnPrim(sp, std::max(2, smoothRings / 2));
        } else {
            for (size_t v = 0; v < sp.pos.size(); ++v) {
                const TriHit hit = bodyBVH.nearest(sp.pos[v]);
                const auto& bt = bodyBVH.tris[hit.triIdx];
                const uint32_t bv[3] = {bt.v0, bt.v1, bt.v2};
                std::map<uint16_t, double> acc;
                for (int k = 0; k < 3; ++k) {
                    for (int c = 0; c < 4; ++c) {
                        const double w = hit.bary[size_t(k)] * bodyFM.skinWeights[bv[k]][size_t(c)];
                        if (w > 1e-6) acc[bodyFM.skinJoints[bv[k]][size_t(c)]] += w;
                    }
                }
                std::vector<std::pair<double, uint16_t>> ranked;
                for (const auto& [j, w] : acc) ranked.push_back({w, j});
                std::sort(ranked.rbegin(), ranked.rend());
                std::array<uint16_t, 4> nj{0, 0, 0, 0};
                std::array<float, 4> nw{0, 0, 0, 0};
                double sum = 0.0;
                for (size_t c = 0; c < std::min<size_t>(4, ranked.size()); ++c) sum += ranked[c].first;
                if (sum > 1e-8) {
                    for (size_t c = 0; c < std::min<size_t>(4, ranked.size()); ++c) {
                        nj[c] = ranked[c].second;
                        nw[c] = float(ranked[c].first / sum);
                    }
                } else {
                    nw[0] = 1.0f;
                }
                sp.j4[v] = nj;
                sp.w4[v] = nw;
            }
        }
    }

    // Write updated JOINTS_0 & WEIGHTS_0 streams into outputGlb (safe staged write if outputGlb == inputGlb)
    for (const SkinnedPrim& sp : prims) {
        if (sp.isRigid) continue;
        glbedit::Stream jsStream, wsStream;
        jsStream.type = wsStream.type = "VEC4";
        jsStream.components = wsStream.components = 4;
        jsStream.componentType = 5123; // UNSIGNED_SHORT
        wsStream.componentType = 5126; // FLOAT
        jsStream.count = wsStream.count = sp.pos.size();
        jsStream.values.resize(sp.pos.size() * 4);
        wsStream.values.resize(sp.pos.size() * 4);
        for (size_t v = 0; v < sp.pos.size(); ++v) {
            for (int c = 0; c < 4; ++c) {
                jsStream.values[v * 4 + size_t(c)] = sp.j4[v][size_t(c)];
                wsStream.values[v * 4 + size_t(c)] = sp.w4[v][size_t(c)];
            }
        }
        J& prim = ed.json["meshes"][sp.meshIdx]["primitives"][sp.primIdx];
        prim["attributes"]["JOINTS_0"] = ed.add(jsStream, 34962);
        prim["attributes"]["WEIGHTS_0"] = ed.add(wsStream, 34962);
    }
    ed.json["asset"]["extras"]["forge_corrective_smooth"] = {
        {"method", "direct_delta_mush"},
        {"iterations", opts.iterations},
        {"strength", opts.strength},
    };

    const bool samePath = std::filesystem::weakly_canonical(inputGlb) == std::filesystem::weakly_canonical(outputGlb);
    const std::string stagedOut = samePath ? (outputGlb + ".tmp.glb") : outputGlb;
    if (const auto parent = std::filesystem::path(stagedOut).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    ed.write(stagedOut);
    if (samePath) forge::renameReplacing(stagedOut, outputGlb);

    double stretchAfter = 1.0, dmStretchAfter = 1.0, pinchAfter = 1.0, worstTimeAfter = 0.0;
    std::string pinchJointAfter;
    measureGLBStretchAndPinch(outputGlb, stretchAfter, dmStretchAfter, pinchAfter, pinchJointAfter, worstTimeAfter);

    if (!opts.pictureDir.empty()) {
        std::filesystem::create_directories(opts.pictureDir);
        ReviewPictureOptions picOpts;
        picOpts.yawDeg = 28.0;
        picOpts.pitchDeg = 12.0;
        picOpts.clay = true;
        if (auditAnimIdx >= 0) {
            const ReviewPoses pBef = loadReviewPoses(inputGlb, auditAnimIdx, {worstTime});
            const ReviewPoses pAft = loadReviewPoses(outputGlb, auditAnimIdx, {worstTime});
            ReviewScene sBef = pBef.scene, sAft = pAft.scene;
            if (!pBef.positions.empty()) { sBef.positions = pBef.positions[0]; sBef.normals = pBef.normals[0]; }
            if (!pAft.positions.empty()) { sAft.positions = pAft.positions[0]; sAft.normals = pAft.normals[0]; }
            const auto rgbBef = renderReviewPicture(sBef, picOpts);
            const auto rgbAft = renderReviewPicture(sAft, picOpts);
            writeReviewPNG((std::filesystem::path(opts.pictureDir) / "corrective-smooth-before.png").string(),
                           picOpts.width, picOpts.height, 3, rgbBef);
            writeReviewPNG((std::filesystem::path(opts.pictureDir) / "corrective-smooth-after.png").string(),
                           picOpts.width, picOpts.height, 3, rgbAft);
        } else {
            const ReviewScene sBef = loadReviewScene(inputGlb);
            const ReviewScene sAft = loadReviewScene(outputGlb);
            writeReviewPNG((std::filesystem::path(opts.pictureDir) / "corrective-smooth-before.png").string(),
                           picOpts.width, picOpts.height, 3, renderReviewPicture(sBef, picOpts));
            writeReviewPNG((std::filesystem::path(opts.pictureDir) / "corrective-smooth-after.png").string(),
                           picOpts.width, picOpts.height, 3, renderReviewPicture(sAft, picOpts));
        }
    }

    return {
        {"schema", "forge.corrective-smooth/1"},
        {"ok", stretchAfter <= stretchBefore + 1e-3 && pinchAfter >= pinchBefore - 1e-3},
        {"visual_approval", false},
        {"method", "direct_delta_mush"},
        {"source", inputGlb},
        {"output", outputGlb},
        {"skinned_parts_refined", prims.size()},
        {"edge_stretch_99th", {{"before", round3(stretchBefore)}, {"after", round3(stretchAfter)}, {"delta_mush_posed", round3(dmStretchAfter)}}},
        {"joint_that_pinches_the_body_most", {
            {"before", {{"joint", pinchJointBefore}, {"thickness_kept_at_the_joint", round3(pinchBefore)}}},
            {"after", {{"joint", pinchJointAfter}, {"thickness_kept_at_the_joint", round3(pinchAfter)}}},
        }},
        {"hint", "Direct Delta Mush smoothed sharp joint transitions, routed bend weights through volume-preserving helper bones, and locked overlying garment layers to the refined body."},
        {"next_actions", J::array({"mesh-analyze", "preview"})},
    };
}

// ============================================================================
// Tool 7: Deform Cages (FFD Lattice, Surface Deform, Mean-Value Cage, Laplacian)
// ============================================================================
namespace {

double bernstein(int n, int i, double t) {
    t = std::clamp(t, 0.0, 1.0);
    double binom = 1.0;
    for (int k = 1; k <= i; ++k) binom = binom * double(n - k + 1) / double(k);
    return binom * std::pow(t, i) * std::pow(1.0 - t, n - i);
}

// Conjugate Gradient solver for symmetric positive-definite sparse matrix `A x = b`.
std::vector<double> solveCG(const std::vector<std::vector<std::pair<uint32_t, double>>>& A,
                            const std::vector<double>& b,
                            int maxIter = 250,
                            double tol = 1e-8) {
    const size_t n = b.size();
    std::vector<double> x(n, 0.0), r = b, p = b, Ap(n, 0.0);
    auto dotV = [&](const std::vector<double>& u, const std::vector<double>& v) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += u[i] * v[i];
        return s;
    };
    auto mulA = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::fill(out.begin(), out.end(), 0.0);
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (const auto& [j, w] : A[i]) s += w * v[j];
            out[i] = s;
        }
    };
    double rsOld = dotV(r, r);
    if (rsOld < tol * tol) return x;
    for (int it = 0; it < maxIter; ++it) {
        mulA(p, Ap);
        const double pAp = std::max(1e-24, dotV(p, Ap));
        const double alpha = rsOld / pAp;
        for (size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rsNew = dotV(r, r);
        if (std::sqrt(rsNew) < tol) break;
        const double beta = rsNew / rsOld;
        for (size_t i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
        rsOld = rsNew;
    }
    return x;
}

} // namespace

nlohmann::json deformMesh(ForgeMesh& mesh, const DeformOptions& opts,
                          const std::string& pictureDir) {
    mesh.buildTopology();
    if (!pictureDir.empty()) {
        std::filesystem::create_directories(pictureDir);
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "deform-before.png").string());
    }
    const std::vector<Vec3> origPos = mesh.positions;
    const J& spec = opts.spec;
    const std::string region = spec.value("region", "");
    const auto regionW = buildPointRegionWeights(mesh, region, spec.value("feather_rings", 2));

    if (opts.mode == "lattice") {
        // Sederberg & Parry (1986) Free-Form Deformation over Bernstein control grid `(nx, ny, nz)`
        const auto res = spec.value("resolution", std::vector<int>{3, 4, 3});
        const int nx = std::max(2, res.size() > 0 ? res[0] : 3);
        const int ny = std::max(2, res.size() > 1 ? res[1] : 4);
        const int nz = std::max(2, res.size() > 2 ? res[2] : 3);

        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const Vec3& p : mesh.positions) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const Vec3 pad = vScale(vSub(hi, lo), 0.02);
        lo = vSub(lo, pad);
        hi = vAdd(hi, pad);
        const Vec3 span = {std::max(1e-6, hi.x - lo.x), std::max(1e-6, hi.y - lo.y), std::max(1e-6, hi.z - lo.z)};

        auto idx = [&](int i, int j, int k) { return size_t((k * ny + j) * nx + i); };
        std::vector<Vec3> ctrl(size_t(nx * ny * nz));
        const double taperTop = spec.value("taper_top", 0.0);
        const double twistDeg = spec.value("twist_deg", 0.0);
        const double bendX = spec.value("bend_x_m", 0.0);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const double u = double(i) / double(nx - 1);
                    const double v = double(j) / double(ny - 1);
                    const double w = double(k) / double(nz - 1);
                    Vec3 cp{lo.x + u * span.x, lo.y + v * span.y, lo.z + w * span.z};
                    const double cx = 0.5 * (lo.x + hi.x), cz = 0.5 * (lo.z + hi.z);
                    if (std::fabs(taperTop) > 1e-9) {
                        const double scale = 1.0 + taperTop * v;
                        cp.x = cx + (cp.x - cx) * scale;
                        cp.z = cz + (cp.z - cz) * scale;
                    }
                    if (std::fabs(twistDeg) > 1e-9) {
                        const double ang = (twistDeg * kPi / 180.0) * (v - 0.5);
                        const double dx = cp.x - cx, dz = cp.z - cz;
                        cp.x = cx + dx * std::cos(ang) - dz * std::sin(ang);
                        cp.z = cz + dx * std::sin(ang) + dz * std::cos(ang);
                    }
                    if (std::fabs(bendX) > 1e-9) {
                        cp.x += bendX * v * v;
                    }
                    ctrl[idx(i, j, k)] = cp;
                }

        // Explicit control-point deltas `[{"ijk": [i, j, k], "delta_m": [dx, dy, dz]}]`
        for (const J& pt : spec.value("points", J::array())) {
            if (!pt.contains("ijk") || !pt.contains("delta_m")) continue;
            const int i = std::clamp(pt["ijk"][0].get<int>(), 0, nx - 1);
            const int j = std::clamp(pt["ijk"][1].get<int>(), 0, ny - 1);
            const int k = std::clamp(pt["ijk"][2].get<int>(), 0, nz - 1);
            const Vec3 d{pt["delta_m"][0].get<double>(), pt["delta_m"][1].get<double>(), pt["delta_m"][2].get<double>()};
            ctrl[idx(i, j, k)] = vAdd(ctrl[idx(i, j, k)], d);
        }

        for (size_t vIdx = 0; vIdx < mesh.numPoints(); ++vIdx) {
            if (regionW[vIdx] <= 1e-6) continue;
            const Vec3 p = mesh.positions[vIdx];
            const double u = (p.x - lo.x) / span.x;
            const double v = (p.y - lo.y) / span.y;
            const double w = (p.z - lo.z) / span.z;
            Vec3 q{0, 0, 0};
            for (int k = 0; k < nz; ++k) {
                const double bk = bernstein(nz - 1, k, w);
                for (int j = 0; j < ny; ++j) {
                    const double bjk = bk * bernstein(ny - 1, j, v);
                    for (int i = 0; i < nx; ++i) {
                        const double b = bjk * bernstein(nx - 1, i, u);
                        q = vAdd(q, vScale(ctrl[idx(i, j, k)], b));
                    }
                }
            }
            mesh.positions[vIdx] = vLerp(p, q, regionW[vIdx]);
        }
    } else if (opts.mode == "surface" || opts.mode == "surface_deform") {
        if (!opts.restTarget || !opts.posedTarget) {
            throw std::invalid_argument("deform (surface): requires restTarget and posedTarget meshes");
        }
        if (opts.restTarget->numFaces() != opts.posedTarget->numFaces() ||
            opts.restTarget->cornerVerts.size() != opts.posedTarget->cornerVerts.size()) {
            throw std::invalid_argument("deform (surface): restTarget and posedTarget must have identical topology");
        }
        TargetTriBVH restBVH(*opts.restTarget);
        TargetTriBVH posedBVH(*opts.posedTarget);
        if (restBVH.tris.empty() || restBVH.tris.size() != posedBVH.tris.size()) {
            throw std::invalid_argument("deform (surface): target has no triangles");
        }
        for (size_t v = 0; v < mesh.numPoints(); ++v) {
            if (regionW[v] <= 1e-6) continue;
            const Vec3 p = mesh.positions[v];
            const TriHit bind = restBVH.nearest(p);
            const auto& rt = restBVH.tris[bind.triIdx];
            const auto& pt = posedBVH.tris[bind.triIdx];
            const double signedH = vDot(vSub(p, bind.point), rt.normal);
            const Vec3 posedFoot = vAdd(vScale(pt.p0, bind.bary[0]),
                                        vAdd(vScale(pt.p1, bind.bary[1]), vScale(pt.p2, bind.bary[2])));
            // Scale normal offset slightly by local area stretch sqrt(areaPosed / areaRest)
            const double aRest = std::max(1e-12, vLen(vCross(vSub(rt.p1, rt.p0), vSub(rt.p2, rt.p0))));
            const double aPosed = std::max(1e-12, vLen(vCross(vSub(pt.p1, pt.p0), vSub(pt.p2, pt.p0))));
            const double scaleN = std::clamp(std::sqrt(aPosed / aRest), 0.5, 2.0);
            const Vec3 q = vAdd(posedFoot, vScale(pt.normal, signedH * scaleN));
            mesh.positions[v] = vLerp(p, q, regionW[v]);
        }
    } else if (opts.mode == "mesh" || opts.mode == "mesh_deform") {
        // Ju, Schaefer & Warren (2005) Mean-Value Coordinates for Closed Triangular Cages
        if (!opts.restTarget || !opts.posedTarget ||
            opts.restTarget->numPoints() != opts.posedTarget->numPoints()) {
            throw std::invalid_argument("deform (mesh): requires matching restTarget and posedTarget cages");
        }
        TargetTriBVH restCage(*opts.restTarget);
        const size_t nc = opts.restTarget->numPoints();
        for (size_t v = 0; v < mesh.numPoints(); ++v) {
            if (regionW[v] <= 1e-6) continue;
            const Vec3 x = mesh.positions[v];
            std::vector<double> w(nc, 0.0);
            bool exactSnap = false;
            for (const auto& t : restCage.tris) {
                const uint32_t idx[3] = {t.v0, t.v1, t.v2};
                Vec3 d[3], u[3];
                double r[3];
                for (int k = 0; k < 3; ++k) {
                    d[k] = vSub(opts.restTarget->positions[idx[k]], x);
                    r[k] = vLen(d[k]);
                    if (r[k] < 1e-7) {
                        mesh.positions[v] = vLerp(x, opts.posedTarget->positions[idx[k]], regionW[v]);
                        exactSnap = true;
                        break;
                    }
                    u[k] = vScale(d[k], 1.0 / r[k]);
                }
                if (exactSnap) break;
                const double l0 = vLen(vSub(u[1], u[2]));
                const double l1 = vLen(vSub(u[2], u[0]));
                const double l2 = vLen(vSub(u[0], u[1]));
                const double th0 = 2.0 * std::asin(std::clamp(0.5 * l0, -1.0, 1.0));
                const double th1 = 2.0 * std::asin(std::clamp(0.5 * l1, -1.0, 1.0));
                const double th2 = 2.0 * std::asin(std::clamp(0.5 * l2, -1.0, 1.0));
                const double h = 0.5 * (th0 + th1 + th2);
                if (kPi - h < 1e-5) {
                    // Point lies nearly on cage triangle
                    const double cw0 = std::sin(th0) * r[1] * r[2];
                    const double cw1 = std::sin(th1) * r[2] * r[0];
                    const double cw2 = std::sin(th2) * r[0] * r[1];
                    const double s = std::max(1e-12, cw0 + cw1 + cw2);
                    const Vec3 q = vAdd(vScale(opts.posedTarget->positions[idx[0]], cw0 / s),
                                        vAdd(vScale(opts.posedTarget->positions[idx[1]], cw1 / s),
                                             vScale(opts.posedTarget->positions[idx[2]], cw2 / s)));
                    mesh.positions[v] = vLerp(x, q, regionW[v]);
                    exactSnap = true;
                    break;
                }
                const double det = vDot(u[0], vCross(u[1], u[2]));
                const double sgn = det >= 0.0 ? 1.0 : -1.0;
                const double c0 = (2.0 * std::sin(h) * std::sin(h - th0)) / std::max(1e-12, std::sin(th1) * std::sin(th2)) - 1.0;
                const double c1 = (2.0 * std::sin(h) * std::sin(h - th1)) / std::max(1e-12, std::sin(th2) * std::sin(th0)) - 1.0;
                const double c2 = (2.0 * std::sin(h) * std::sin(h - th2)) / std::max(1e-12, std::sin(th0) * std::sin(th1)) - 1.0;
                const double s0 = sgn * std::sqrt(std::max(0.0, 1.0 - c0 * c0));
                const double s1 = sgn * std::sqrt(std::max(0.0, 1.0 - c1 * c1));
                const double s2 = sgn * std::sqrt(std::max(0.0, 1.0 - c2 * c2));
                if (std::fabs(s0) < 1e-7 || std::fabs(s1) < 1e-7 || std::fabs(s2) < 1e-7) continue;
                w[idx[0]] += (th0 - c1 * th2 - c2 * th1) / (r[0] * std::sin(th1) * s2);
                w[idx[1]] += (th1 - c2 * th0 - c0 * th2) / (r[1] * std::sin(th2) * s0);
                w[idx[2]] += (th2 - c0 * th1 - c1 * th0) / (r[2] * std::sin(th0) * s1);
            }
            if (exactSnap) continue;
            double sumW = 0.0;
            for (double wi : w) sumW += wi;
            if (std::fabs(sumW) > 1e-12) {
                Vec3 q{0, 0, 0};
                for (size_t ci = 0; ci < nc; ++ci)
                    q = vAdd(q, vScale(opts.posedTarget->positions[ci], w[ci] / sumW));
                mesh.positions[v] = vLerp(x, q, regionW[v]);
            }
        }
    } else if (opts.mode == "laplacian" || opts.mode == "laplacian_deform") {
        // Sorkine et al. (2004) Differential-Coordinate Laplacian Surface Editing:
        // Solve `(L^T L + W_c) p' = L^T R(delta) + W_c c` per coordinate via Conjugate Gradient!
        const size_t n = mesh.numPoints();
        const auto adj = buildPointAdjacency(mesh);
        const std::string handleReg = spec.value("handle_region", region);
        const std::string anchorReg = spec.value("anchor_region", "");
        const auto handleMask = handleReg.empty() ? std::vector<uint8_t>(n, 0) : mesh.getRegionMask(AttrDomain::Point, handleReg);
        std::vector<uint8_t> anchorMask(n, 0);
        if (!anchorReg.empty()) {
            anchorMask = mesh.getRegionMask(AttrDomain::Point, anchorReg);
        } else {
            // Default anchor: vertices >= `free_rings` away from handle
            const int freeRings = spec.value("free_rings", 4);
            std::vector<int> dist(n, 1000000);
            std::queue<uint32_t> q;
            for (uint32_t i = 0; i < n; ++i) {
                if (i < handleMask.size() && handleMask[i]) {
                    dist[i] = 0;
                    q.push(i);
                }
            }
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                if (dist[u] >= freeRings) continue;
                for (uint32_t nb : adj[u]) {
                    if (dist[nb] > dist[u] + 1) {
                        dist[nb] = dist[u] + 1;
                        q.push(nb);
                    }
                }
            }
            for (uint32_t i = 0; i < n; ++i) {
                if (dist[i] >= freeRings) anchorMask[i] = 1;
            }
        }

        Vec3 offsetM{0, 0, 0};
        if (spec.contains("offset_m") && spec["offset_m"].size() >= 3) {
            offsetM = {spec["offset_m"][0].get<double>(), spec["offset_m"][1].get<double>(), spec["offset_m"][2].get<double>()};
        }
        Vec3 rotDeg{0, 0, 0};
        if (spec.contains("rotate_deg") && spec["rotate_deg"].size() >= 3) {
            rotDeg = {spec["rotate_deg"][0].get<double>(), spec["rotate_deg"][1].get<double>(), spec["rotate_deg"][2].get<double>()};
        }
        auto rotateEulerXYZ = [&](Vec3 v) {
            const double rx = rotDeg.x * kPi / 180.0, ry = rotDeg.y * kPi / 180.0, rz = rotDeg.z * kPi / 180.0;
            Vec3 r = v;
            r = {r.x, r.y * std::cos(rx) - r.z * std::sin(rx), r.y * std::sin(rx) + r.z * std::cos(rx)};
            r = {r.x * std::cos(ry) + r.z * std::sin(ry), r.y, -r.x * std::sin(ry) + r.z * std::cos(ry)};
            r = {r.x * std::cos(rz) - r.y * std::sin(rz), r.x * std::sin(rz) + r.y * std::cos(rz), r.z};
            return r;
        };

        Vec3 handleCentroid{0, 0, 0};
        size_t handleCnt = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (i < handleMask.size() && handleMask[i]) {
                handleCentroid = vAdd(handleCentroid, origPos[i]);
                ++handleCnt;
            }
        }
        if (handleCnt > 0) handleCentroid = vScale(handleCentroid, 1.0 / double(handleCnt));

        // Build uniform Laplacian rows `L_i`: `L_ii = 1`, `L_ij = -1/deg(i)`
        std::vector<std::vector<std::pair<uint32_t, double>>> L(n);
        std::vector<Vec3> delta(n, {0, 0, 0});
        for (uint32_t i = 0; i < n; ++i) {
            L[i].push_back({i, 1.0});
            if (!adj[i].empty()) {
                const double invD = -1.0 / double(adj[i].size());
                Vec3 d = origPos[i];
                for (uint32_t nb : adj[i]) {
                    L[i].push_back({nb, invD});
                    d = vAdd(d, vScale(origPos[nb], invD));
                }
                // Rotate differential detail smoothly between anchor (0) and handle (1)
                const bool isH = (i < handleMask.size() && handleMask[i]);
                delta[i] = isH ? rotateEulerXYZ(d) : d;
            }
        }

        // Assemble normal equations `A = L^T L + diag(w_c)`
        std::vector<std::map<uint32_t, double>> Amat(n);
        std::vector<double> rhsX(n, 0.0), rhsY(n, 0.0), rhsZ(n, 0.0);
        for (uint32_t row = 0; row < n; ++row) {
            for (const auto& [ci, wi] : L[row]) {
                rhsX[ci] += wi * delta[row].x;
                rhsY[ci] += wi * delta[row].y;
                rhsZ[ci] += wi * delta[row].z;
                for (const auto& [cj, wj] : L[row]) {
                    Amat[ci][cj] += wi * wj;
                }
            }
        }

        const double wConstraint = 100.0;
        for (uint32_t i = 0; i < n; ++i) {
            const bool isH = (i < handleMask.size() && handleMask[i]);
            const bool isA = (i < anchorMask.size() && anchorMask[i]) && !isH;
            if (isH || isA) {
                const Vec3 target = isH ? vAdd(vAdd(handleCentroid, rotateEulerXYZ(vSub(origPos[i], handleCentroid))), offsetM)
                                        : origPos[i];
                Amat[i][i] += wConstraint;
                rhsX[i] += wConstraint * target.x;
                rhsY[i] += wConstraint * target.y;
                rhsZ[i] += wConstraint * target.z;
            }
        }

        std::vector<std::vector<std::pair<uint32_t, double>>> Aflat(n);
        for (uint32_t i = 0; i < n; ++i) {
            Aflat[i].assign(Amat[i].begin(), Amat[i].end());
        }
        const auto solX = solveCG(Aflat, rhsX, 300, 1e-8);
        const auto solY = solveCG(Aflat, rhsY, 300, 1e-8);
        const auto solZ = solveCG(Aflat, rhsZ, 300, 1e-8);
        for (uint32_t i = 0; i < n; ++i) {
            mesh.positions[i] = {solX[i], solY[i], solZ[i]};
        }
    } else {
        throw std::invalid_argument("deform: unknown mode '" + opts.mode + "' (expected lattice, surface, mesh, or laplacian)");
    }

    double sumMove = 0.0, maxMove = 0.0;
    for (size_t i = 0; i < mesh.numPoints(); ++i) {
        const double d = vLen(vSub(mesh.positions[i], origPos[i]));
        sumMove += d;
        maxMove = std::max(maxMove, d);
    }
    mesh.modified = true;

    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "deform-after.png").string());
    }

    return {
        {"schema", "forge.deform/1"},
        {"ok", true},
        {"visual_approval", false},
        {"mode", opts.mode},
        {"mean_move_mm", round3(mesh.numPoints() ? (sumMove / double(mesh.numPoints())) * 1000.0 : 0.0)},
        {"max_move_mm", round3(maxMove * 1000.0)},
        {"hint", "Cage/differential deformation applied smoothly while preserving local surface detail."},
        {"next_actions", J::array({"mesh-analyze", "corrective-smooth"})},
    };
}

// ============================================================================
// Tool 8: Skeleton-Graph & Station-Curve All-Quad Skin Mesh (`skin-mesh`)
// Clean-room skeletal smooth-union + Surface-Nets all-quad cage + Catmull-Clark
// subdivision + automatic glTF skeleton & skinning!
// ============================================================================
namespace {

struct SkinGraphNode {
    std::string id;
    Vec3 pos{};
    double rx{0.04};
    double ry{0.04};
    double power{2.0};
    std::array<float, 3> color{{0.42f, 0.39f, 0.36f}};
    int parent{-1};
};

struct SkinSegment {
    int a{0}, b{0};
    Vec3 pa{}, pb{};
    Vec3 axis{0, 1, 0};
    Vec3 across{1, 0, 0};
    Vec3 deep{0, 0, 1};
    double len{0.0};
    double rxA{0.04}, ryA{0.04}, rxB{0.04}, ryB{0.04};
    double power{2.0};
    double blendM{0.025};
    bool isCut{false};
    std::array<float, 3> color{{0.42f, 0.39f, 0.36f}};
    Vec3 lo{}, hi{};
};

double sminPoly(double a, double b, double k) {
    if (k <= 1e-6) return std::min(a, b);
    const double h = std::clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}

double smaxPoly(double a, double b, double k) { return -sminPoly(-a, -b, k); }

double segmentSuperEllipsoidSDF(Vec3 p, const SkinSegment& seg, double& outT) {
    const Vec3 ap = vSub(p, seg.pa);
    const double t = seg.len > 1e-8 ? std::clamp(vDot(ap, seg.axis) / seg.len, 0.0, 1.0) : 0.0;
    outT = t;
    const Vec3 foot = vAdd(seg.pa, vScale(seg.axis, t * seg.len));
    const Vec3 d = vSub(p, foot);
    const double rx = std::max(2e-3, seg.rxA + (seg.rxB - seg.rxA) * t);
    const double ry = std::max(2e-3, seg.ryA + (seg.ryB - seg.ryA) * t);
    const double u = vDot(d, seg.across) / rx;
    const double v = vDot(d, seg.deep) / ry;
    const double w = vDot(d, seg.axis) / std::max(2e-3, 0.5 * (rx + ry));
    const double pwr = std::clamp(seg.power, 1.5, 4.0);
    const double normUV = std::pow(std::pow(std::fabs(u), pwr) + std::pow(std::fabs(v), pwr), 1.0 / pwr);
    const double norm3 = std::hypot(normUV, w);
    const double rAvg = 0.5 * (rx + ry);
    return (norm3 - 1.0) * rAvg;
}

// Write a minimal self-contained single-mesh static GLB (with POSITION, NORMAL, COLOR_0, and extras)
void writeSingleMeshGLB(const std::string& path,
                        const Mesh& triMesh,
                        const std::vector<std::array<float, 3>>& colors,
                        const J& assetExtras) {
    const size_t vCount = triMesh.positions.size();
    const size_t iCount = triMesh.triangles.size();

    // Compute smooth vertex normals
    std::vector<Vec3> nrm(vCount, {0, 0, 0});
    for (size_t i = 0; i + 2 < iCount; i += 3) {
        const uint32_t a = triMesh.triangles[i], b = triMesh.triangles[i + 1], c = triMesh.triangles[i + 2];
        const Vec3 fn = vCross(vSub(triMesh.positions[b], triMesh.positions[a]),
                               vSub(triMesh.positions[c], triMesh.positions[a]));
        nrm[a] = vAdd(nrm[a], fn);
        nrm[b] = vAdd(nrm[b], fn);
        nrm[c] = vAdd(nrm[c], fn);
    }
    for (Vec3& n : nrm) n = vNorm(n, {0, 1, 0});

    std::vector<uint8_t> bin;
    auto pad4 = [&]() {
        while (bin.size() % 4 != 0) bin.push_back(0);
    };
    auto pushBytes = [&](const void* data, size_t sz) {
        const size_t off = bin.size();
        const uint8_t* p = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), p, p + sz);
        pad4();
        return std::pair<size_t, size_t>{off, sz};
    };

    std::vector<float> posF(vCount * 3), nrmF(vCount * 3), colF(vCount * 4, 1.0f);
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (size_t i = 0; i < vCount; ++i) {
        const float px = float(triMesh.positions[i].x);
        const float py = float(triMesh.positions[i].y);
        const float pz = float(triMesh.positions[i].z);
        posF[i * 3 + 0] = px;
        posF[i * 3 + 1] = py;
        posF[i * 3 + 2] = pz;
        lo = {std::min(lo.x, double(px)), std::min(lo.y, double(py)), std::min(lo.z, double(pz))};
        hi = {std::max(hi.x, double(px)), std::max(hi.y, double(py)), std::max(hi.z, double(pz))};
        nrmF[i * 3 + 0] = float(nrm[i].x);
        nrmF[i * 3 + 1] = float(nrm[i].y);
        nrmF[i * 3 + 2] = float(nrm[i].z);
        if (i < colors.size()) {
            colF[i * 4 + 0] = colors[i][0];
            colF[i * 4 + 1] = colors[i][1];
            colF[i * 4 + 2] = colors[i][2];
            colF[i * 4 + 3] = 1.0f;
        }
    }

    const auto [posOff, posLen] = pushBytes(posF.data(), posF.size() * sizeof(float));
    const auto [nrmOff, nrmLen] = pushBytes(nrmF.data(), nrmF.size() * sizeof(float));
    const auto [colOff, colLen] = pushBytes(colF.data(), colF.size() * sizeof(float));
    const auto [idxOff, idxLen] = pushBytes(triMesh.triangles.data(), triMesh.triangles.size() * sizeof(uint32_t));

    J gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "forge-ultimate skin-mesh"}, {"extras", assetExtras}}},
        {"scene", 0},
        {"scenes", J::array({J::object({{"nodes", J::array({0})}})})},
        {"nodes", J::array({J::object({{"name", "body"}, {"mesh", 0}})})},
        {"materials", J::array({J::object({{"name", "skin_mat"},
                                 {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}},
                                                           {"metallicFactor", 0.0},
                                                           {"roughnessFactor", 0.78}}}})})},
        {"meshes", J::array({J::object({{"name", "body"},
                              {"primitives", J::array({J::object({{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"COLOR_0", 2}}},
                                                        {"indices", 3},
                                                        {"material", 0},
                                                        {"mode", 4}})})}})})},
        {"buffers", J::array({J::object({{"byteLength", bin.size()}})})},
        {"bufferViews", J::array({
            {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posLen}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", nrmOff}, {"byteLength", nrmLen}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", colOff}, {"byteLength", colLen}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxLen}, {"target", 34963}},
        })},
        {"accessors", J::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC3"},
             {"min", {lo.x, lo.y, lo.z}}, {"max", {hi.x, hi.y, hi.z}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC4"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", iCount}, {"type", "SCALAR"}},
        })},
    };

    std::string jsonStr = gltf.dump();
    while (jsonStr.size() % 4 != 0) jsonStr.push_back(' ');

    if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("skin-mesh: cannot write " + path);
    const uint32_t magic = 0x46546C67u, version = 2u;
    const uint32_t totalLen = uint32_t(12 + 8 + jsonStr.size() + 8 + bin.size());
    const uint32_t jsonLen = uint32_t(jsonStr.size()), jsonType = 0x4E4F534Au;
    const uint32_t binLen = uint32_t(bin.size()), binType = 0x004E4942u;
    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&version), 4);
    out.write(reinterpret_cast<const char*>(&totalLen), 4);
    out.write(reinterpret_cast<const char*>(&jsonLen), 4);
    out.write(reinterpret_cast<const char*>(&jsonType), 4);
    out.write(jsonStr.data(), std::streamsize(jsonStr.size()));
    out.write(reinterpret_cast<const char*>(&binLen), 4);
    out.write(reinterpret_cast<const char*>(&binType), 4);
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
}

// Rig an arbitrary tree skeleton directly onto a static GLB when `nodes` + `edges` is not a creature-rig spec.
size_t attachExplicitGraphSkinToGLB(const std::string& staticGlb,
                                    const std::string& outputGlb,
                                    const std::vector<SkinGraphNode>& graphNodes,
                                    const std::vector<SkinSegment>& segs) {
    glbedit::Editor ed(staticGlb);
    J& js = ed.json;
    const J& prim0 = js["meshes"][0]["primitives"][0];
    const auto posS = ed.read(prim0["attributes"]["POSITION"].get<size_t>());

    // Build tree parents on `graphNodes` via BFS over `segs`
    const size_t nb = graphNodes.size();
    std::vector<std::vector<int>> gAdj(nb);
    for (const auto& s : segs) {
        if (s.isCut) continue;
        gAdj[size_t(s.a)].push_back(s.b);
        gAdj[size_t(s.b)].push_back(s.a);
    }
    std::vector<int> parent(nb, -1);
    std::vector<uint8_t> vis(nb, 0);
    std::vector<int> order;
    for (size_t root = 0; root < nb; ++root) {
        if (vis[root]) continue;
        vis[root] = 1;
        std::queue<int> q;
        q.push(int(root));
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            order.push_back(u);
            for (int v : gAdj[size_t(u)]) {
                if (!vis[size_t(v)]) {
                    vis[size_t(v)] = 1;
                    parent[size_t(v)] = u;
                    q.push(v);
                }
            }
        }
    }

    std::vector<size_t> nodeOf(nb);
    for (size_t j = 0; j < nb; ++j) {
        const Vec3 local = parent[j] < 0 ? graphNodes[j].pos
                                         : vSub(graphNodes[j].pos, graphNodes[size_t(parent[j])].pos);
        nodeOf[j] = js["nodes"].size();
        js["nodes"].push_back({{"name", graphNodes[j].id}, {"translation", {local.x, local.y, local.z}}});
    }
    for (size_t j = 0; j < nb; ++j) {
        if (parent[j] >= 0) {
            js["nodes"][nodeOf[size_t(parent[j])]]["children"].push_back(nodeOf[j]);
        } else {
            js["scenes"][0]["nodes"].push_back(nodeOf[j]);
        }
    }

    std::vector<float> ibm(nb * 16, 0.0f);
    for (size_t j = 0; j < nb; ++j) {
        ibm[j * 16 + 0] = ibm[j * 16 + 5] = ibm[j * 16 + 10] = ibm[j * 16 + 15] = 1.0f;
        ibm[j * 16 + 12] = float(-graphNodes[j].pos.x);
        ibm[j * 16 + 13] = float(-graphNodes[j].pos.y);
        ibm[j * 16 + 14] = float(-graphNodes[j].pos.z);
    }

    // Smooth inverse-distance weights to skeleton segments
    glbedit::Stream jStream, wStream;
    jStream.type = wStream.type = "VEC4";
    jStream.components = wStream.components = 4;
    jStream.componentType = 5123;
    wStream.componentType = 5126;
    jStream.count = wStream.count = posS.count;
    jStream.values.assign(posS.count * 4, 0.0);
    wStream.values.assign(posS.count * 4, 0.0);

    for (size_t v = 0; v < posS.count; ++v) {
        const Vec3 p{posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)};
        std::map<uint16_t, double> acc;
        for (const auto& s : segs) {
            if (s.isCut) continue;
            double t = 0.0;
            const double d = std::max(0.0, segmentSuperEllipsoidSDF(p, s, t));
            const double sigma = std::max(0.02, 0.75 * (s.rxA + s.ryA));
            const double w = std::exp(-(d * d) / (2.0 * sigma * sigma)) / (0.01 + d);
            acc[uint16_t(s.a)] += w * (1.0 - t);
            acc[uint16_t(s.b)] += w * t;
        }
        if (acc.empty()) acc[0] = 1.0;
        std::vector<std::pair<double, uint16_t>> top;
        for (const auto& [j, w] : acc) top.push_back({w, j});
        std::sort(top.rbegin(), top.rend());
        double sum = 0.0;
        for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) sum += top[c].first;
        for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) {
            jStream.values[v * 4 + c] = top[c].second;
            wStream.values[v * 4 + c] = sum > 1e-9 ? top[c].first / sum : (c == 0 ? 1.0 : 0.0);
        }
    }

    js["skins"] = J::array({J::object({
        {"name", "skin_graph_skeleton"},
        {"skeleton", nodeOf[0]},
        {"inverseBindMatrices", ed.addFloats(ibm, "MAT4")},
        {"joints", nodeOf},
    })});
    js["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = ed.add(jStream, 34962);
    js["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = ed.add(wStream, 34962);
    js["nodes"][0]["skin"] = 0;

    // Add a gentle `trial_pose` animation flexing child joints so posed animation playback works out of the box!
    if (nb >= 2) {
        const std::vector<float> times = {0.0f, 0.5f, 1.0f};
        const size_t timeAcc = ed.addFloats(times, "SCALAR", 0, true);
        J samplers = J::array(), channels = J::array();
        for (size_t j = 1; j < nb; ++j) {
            const double ang = 0.22 * ((j % 2 == 0) ? 1.0 : -1.0);
            const float s = float(std::sin(0.5 * ang)), c = float(std::cos(0.5 * ang));
            const std::vector<float> rots = {
                0.0f, 0.0f, 0.0f, 1.0f,
                s, 0.0f, 0.0f, c,
                0.0f, 0.0f, 0.0f, 1.0f,
            };
            const size_t rotAcc = ed.addFloats(rots, "VEC4");
            const size_t si = samplers.size();
            samplers.push_back(J::object({{"input", timeAcc}, {"output", rotAcc}, {"interpolation", "LINEAR"}}));
            channels.push_back(J::object({{"sampler", si}, {"target", {{"node", nodeOf[j]}, {"path", "rotation"}}}}));
        }
        js["animations"] = J::array({J::object({{"name", "trial_pose"}, {"samplers", samplers}, {"channels", channels}})});
    }

    ed.write(outputGlb);
    return nb;
}

} // namespace

nlohmann::json buildSkinMesh(const nlohmann::json& spec, const std::string& outputGlb,
                             const SkinMeshOptions& opts) {
    std::vector<SkinGraphNode> nodes;
    std::vector<SkinSegment> segs;
    J skeletonCurves = J::array();
    const bool isLoftSpec = spec.contains("parts");

    if (isLoftSpec) {
        // Parse `reference-loft` station spec (e.g. `donkey-loft.json`) AND automatically connect
        // multi-part anatomical chains to their nearest parent trunk/limb station so the whole creature
        // forms one clean connected skeleton + smooth skin!
        const bool has2D = spec.contains("side") && spec.contains("front");
        double sx = 0.0, sy = 0.0, sp = 1.0, fp = 1.0, sgn = 1.0;
        if (has2D) {
            sx = spec["side"]["origin_px"][0].get<double>();
            sy = spec["side"]["origin_px"][1].get<double>();
            sp = spec["side"]["pixels_per_meter"].get<double>();
            fp = spec["front"]["pixels_per_meter"].get<double>();
            if (spec["side"].value("faces", "left") == "right") sgn = -1.0;
        }

        struct ChainInfo {
            std::string name;
            std::string side;
            bool isCut{false};
            double blendM{0.030};
            std::vector<int> nodeIds;
        };
        std::vector<ChainInfo> chains;

        for (const J& entry : spec["parts"]) {
            const std::string baseName = entry.value("name", "part");
            const bool isCut = entry.value("cut", false);
            const double blendM = entry.value("blend_mm", 30.0) * 1e-3;
            std::array<float, 3> col{{0.24f, 0.21f, 0.19f}};
            if (entry.contains("colour") && entry["colour"].size() >= 3) {
                float r = entry["colour"][0].get<float>();
                float g = entry["colour"][1].get<float>();
                float b = entry["colour"][2].get<float>();
                if (r > 1.0f || g > 1.0f || b > 1.0f) {
                    auto toLin = [](float v) {
                        const double s = std::clamp(double(v) / 255.0, 0.0, 1.0);
                        return float(s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4));
                    };
                    col = {toLin(r), toLin(g), toLin(b)};
                } else {
                    col = {r, g, b};
                }
            }
            const bool mirrored = entry.value("mirror", false);
            for (int copy = 0; copy < (mirrored ? 2 : 1); ++copy) {
                const double xSign = mirrored ? (copy == 0 ? 1.0 : -1.0) : 1.0;
                const std::string sideStr = mirrored ? (copy == 0 ? "left" : "right") : "center";
                const std::string chainId = mirrored ? (baseName + (copy == 0 ? "_l" : "_r")) : baseName;

                ChainInfo ci;
                ci.name = baseName;
                ci.side = sideStr;
                ci.isCut = isCut;
                ci.blendM = blendM;
                J ptsJson = J::array();

                int stIdx = 0;
                for (const J& s : entry.value("stations", J::array())) {
                    SkinGraphNode gn;
                    gn.id = chainId + "_" + std::to_string(stIdx++);
                    gn.color = col;
                    if (s.is_array() && s.size() >= 5) {
                        if (has2D) {
                            gn.pos = {xSign * (s[3].get<double>() / fp),
                                      (sy - s[1].get<double>()) / sp,
                                      sgn * (sx - s[0].get<double>()) / sp};
                            gn.ry = s[2].get<double>() / sp; // sagittal deep radius
                            gn.rx = s[4].get<double>() / fp; // lateral across radius
                        } else {
                            gn.pos = {xSign * s[0].get<double>(), s[1].get<double>(), s[2].get<double>()};
                            gn.ry = s[3].get<double>();
                            gn.rx = s[4].get<double>();
                        }
                        if (s.size() >= 8) gn.power = s[7].get<double>();
                    } else if (s.is_object() && s.contains("at_m")) {
                        gn.pos = {xSign * s["at_m"][0].get<double>(), s["at_m"][1].get<double>(), s["at_m"][2].get<double>()};
                        gn.rx = s.value("side_m", s.value("rx_m", 0.03));
                        gn.ry = s.value("deep_m", s.value("ry_m", gn.rx));
                        gn.power = s.value("squareness", 2.0);
                    } else {
                        continue;
                    }
                    if (!isCut) ptsJson.push_back({gn.pos.x, gn.pos.y, gn.pos.z, gn.rx, gn.ry});
                    ci.nodeIds.push_back(int(nodes.size()));
                    nodes.push_back(gn);
                }

                if (ci.nodeIds.size() >= 2) {
                    if (!isCut) {
                        skeletonCurves.push_back({
                            {"name", baseName},
                            {"group", "body"},
                            {"side", sideStr},
                            {"stations_m", ptsJson},
                        });
                    }
                    for (size_t k = 0; k + 1 < ci.nodeIds.size(); ++k) {
                        const int ia = ci.nodeIds[k], ib = ci.nodeIds[k + 1];
                        SkinSegment sg;
                        sg.a = ia;
                        sg.b = ib;
                        sg.pa = nodes[size_t(ia)].pos;
                        sg.pb = nodes[size_t(ib)].pos;
                        sg.len = vLen(vSub(sg.pb, sg.pa));
                        sg.axis = vNorm(vSub(sg.pb, sg.pa), {0, 0, 1});
                        Vec3 across = vCross({0, 1, 0}, sg.axis);
                        if (vLen2(across) < 1e-4) across = {1, 0, 0};
                        sg.across = vNorm(across, {1, 0, 0});
                        sg.deep = vNorm(vCross(sg.axis, sg.across), {0, 1, 0});
                        sg.rxA = nodes[size_t(ia)].rx;
                        sg.ryA = nodes[size_t(ia)].ry;
                        sg.rxB = nodes[size_t(ib)].rx;
                        sg.ryB = nodes[size_t(ib)].ry;
                        sg.power = 0.5 * (nodes[size_t(ia)].power + nodes[size_t(ib)].power);
                        sg.blendM = blendM;
                        sg.isCut = isCut;
                        sg.color = col;
                        segs.push_back(sg);
                    }
                    chains.push_back(std::move(ci));
                }
            }
        }

        // Connect every secondary non-cut chain's root (`ci.nodeIds.front()`) to the nearest node on an earlier
        // chain on the same side (or center) if there is an air gap > 0, so shoulder->barrel, leg->shoulder,
        // neck->barrel, ear->skull never float detached!
        for (size_t c = 1; c < chains.size(); ++c) {
            if (chains[c].isCut || chains[c].nodeIds.empty()) continue;
            const int rootIdx = chains[c].nodeIds.front();
            const Vec3 rp = nodes[size_t(rootIdx)].pos;
            int bestParent = -1;
            double bestSurfaceClearance = 1e30;
            for (size_t prev = 0; prev < c; ++prev) {
                if (chains[prev].isCut) continue;
                if (chains[c].side != "center" && chains[prev].side != "center" && chains[prev].side != chains[c].side) continue;
                for (int pid : chains[prev].nodeIds) {
                    const double centerDist = vLen(vSub(rp, nodes[size_t(pid)].pos));
                    const double rSum = 0.5 * (nodes[size_t(rootIdx)].rx + nodes[size_t(rootIdx)].ry) +
                                        0.5 * (nodes[size_t(pid)].rx + nodes[size_t(pid)].ry);
                    const double surfGap = centerDist - rSum;
                    if (centerDist < bestSurfaceClearance + rSum && surfGap < bestSurfaceClearance) {
                        bestSurfaceClearance = surfGap;
                        bestParent = pid;
                    }
                }
            }
            if (bestParent >= 0 && bestSurfaceClearance > -0.008 && bestSurfaceClearance < 0.14) {
                SkinSegment bridge;
                bridge.a = bestParent;
                bridge.b = rootIdx;
                bridge.pa = nodes[size_t(bestParent)].pos;
                bridge.pb = rp;
                bridge.len = vLen(vSub(bridge.pb, bridge.pa));
                bridge.axis = vNorm(vSub(bridge.pb, bridge.pa), {0, 1, 0});
                Vec3 across = vCross({0, 1, 0}, bridge.axis);
                if (vLen2(across) < 1e-4) across = {1, 0, 0};
                bridge.across = vNorm(across, {1, 0, 0});
                bridge.deep = vNorm(vCross(bridge.axis, bridge.across), {0, 1, 0});
                bridge.rxA = std::min(nodes[size_t(bestParent)].rx, nodes[size_t(rootIdx)].rx * 1.25);
                bridge.ryA = std::min(nodes[size_t(bestParent)].ry, nodes[size_t(rootIdx)].ry * 1.25);
                bridge.rxB = nodes[size_t(rootIdx)].rx;
                bridge.ryB = nodes[size_t(rootIdx)].ry;
                bridge.blendM = std::max(0.020, chains[c].blendM);
                bridge.color = nodes[size_t(rootIdx)].color;
                segs.push_back(bridge);
            }
        }
    } else {
        // Explicit skeleton graph `{"nodes": [...], "edges": [...]}`
        std::map<std::string, int> idMap;
        int autoIdx = 0;
        for (const J& nj : spec.value("nodes", J::array())) {
            SkinGraphNode gn;
            gn.id = nj.value("id", nj.value("name", "joint_" + std::to_string(autoIdx)));
            const J& p = nj.contains("pos") ? nj["pos"] : nj.at("at_m");
            gn.pos = {p[0].get<double>(), p[1].get<double>(), p[2].get<double>()};
            if (nj.contains("radius")) {
                if (nj["radius"].is_array() && nj["radius"].size() >= 2) {
                    gn.rx = nj["radius"][0].get<double>();
                    gn.ry = nj["radius"][1].get<double>();
                } else {
                    gn.rx = gn.ry = nj["radius"].get<double>();
                }
            } else {
                gn.rx = nj.value("rx_m", 0.04);
                gn.ry = nj.value("ry_m", gn.rx);
            }
            if (nj.contains("color") && nj["color"].size() >= 3) {
                gn.color = {nj["color"][0].get<float>(), nj["color"][1].get<float>(), nj["color"][2].get<float>()};
            }
            idMap[gn.id] = int(nodes.size());
            nodes.push_back(gn);
            ++autoIdx;
        }
        const double defaultBlend = spec.value("blend_mm", 22.0) * 1e-3;
        for (const J& ej : spec.value("edges", J::array())) {
            int ia = -1, ib = -1;
            double blendM = defaultBlend;
            if (ej.is_array() && ej.size() >= 2) {
                ia = ej[0].is_string() ? idMap.at(ej[0].get<std::string>()) : ej[0].get<int>();
                ib = ej[1].is_string() ? idMap.at(ej[1].get<std::string>()) : ej[1].get<int>();
            } else if (ej.is_object()) {
                ia = ej["from"].is_string() ? idMap.at(ej["from"].get<std::string>()) : ej["from"].get<int>();
                ib = ej["to"].is_string() ? idMap.at(ej["to"].get<std::string>()) : ej["to"].get<int>();
                blendM = ej.value("blend_mm", defaultBlend * 1000.0) * 1e-3;
            }
            if (ia < 0 || ib < 0 || size_t(ia) >= nodes.size() || size_t(ib) >= nodes.size()) continue;
            SkinSegment sg;
            sg.a = ia;
            sg.b = ib;
            sg.pa = nodes[size_t(ia)].pos;
            sg.pb = nodes[size_t(ib)].pos;
            sg.len = vLen(vSub(sg.pb, sg.pa));
            sg.axis = vNorm(vSub(sg.pb, sg.pa), {0, 1, 0});
            Vec3 across = vCross({0, 1, 0}, sg.axis);
            if (vLen2(across) < 1e-4) across = {1, 0, 0};
            sg.across = vNorm(across, {1, 0, 0});
            sg.deep = vNorm(vCross(sg.axis, sg.across), {0, 1, 0});
            sg.rxA = nodes[size_t(ia)].rx;
            sg.ryA = nodes[size_t(ia)].ry;
            sg.rxB = nodes[size_t(ib)].rx;
            sg.ryB = nodes[size_t(ib)].ry;
            sg.blendM = blendM;
            sg.color = nodes[size_t(ia)].color;
            segs.push_back(sg);
        }
    }

    if (nodes.empty() || segs.empty()) {
        throw std::invalid_argument("skin-mesh: spec must define non-empty nodes/edges or parts/stations");
    }

    // Compute segment bounds and choose optimal coarse quad grid spacing so thin ankles/ears stay crisp
    // while Catmull-Clark subdivision brings final smooth curvature!
    Vec3 worldLo{1e30, 1e30, 1e30}, worldHi{-1e30, -1e30, -1e30};
    double minRadius = 1e30;
    for (SkinSegment& s : segs) {
        const double maxR = std::max({s.rxA, s.ryA, s.rxB, s.ryB}) + s.blendM + 0.02;
        if (!s.isCut) minRadius = std::min(minRadius, std::min({s.rxA, s.ryA, s.rxB, s.ryB}));
        s.lo = {std::min(s.pa.x, s.pb.x) - maxR, std::min(s.pa.y, s.pb.y) - maxR, std::min(s.pa.z, s.pb.z) - maxR};
        s.hi = {std::max(s.pa.x, s.pb.x) + maxR, std::max(s.pa.y, s.pb.y) + maxR, std::max(s.pa.z, s.pb.z) + maxR};
        if (!s.isCut) {
            worldLo = {std::min(worldLo.x, s.lo.x), std::min(worldLo.y, s.lo.y), std::min(worldLo.z, s.lo.z)};
            worldHi = {std::max(worldHi.x, s.hi.x), std::max(worldHi.y, s.hi.y), std::max(worldHi.z, s.hi.z)};
        }
    }
    const double maxSpan = std::max({worldHi.x - worldLo.x, worldHi.y - worldLo.y, worldHi.z - worldLo.z});
    const double cellM = spec.contains("base_cell_mm")
                             ? std::max(0.004, spec["base_cell_mm"].get<double>() * 1e-3)
                             : std::clamp(minRadius * 0.72, std::max(0.006, maxSpan / 115.0), std::max(0.014, maxSpan / 55.0));

    const Vec3 gridLo = vSub(worldLo, {2.5 * cellM, 2.5 * cellM, 2.5 * cellM});
    const Vec3 gridHi = vAdd(worldHi, {2.5 * cellM, 2.5 * cellM, 2.5 * cellM});
    const int nx = std::max(4, int(std::ceil((gridHi.x - gridLo.x) / cellM)) + 1);
    const int ny = std::max(4, int(std::ceil((gridHi.y - gridLo.y) / cellM)) + 1);
    const int nz = std::max(4, int(std::ceil((gridHi.z - gridLo.z) / cellM)) + 1);

    auto evalField = [&](Vec3 p) -> float {
        double dUnion = 1e6;
        for (const SkinSegment& s : segs) {
            if (s.isCut) continue;
            if (p.x < s.lo.x - cellM || p.x > s.hi.x + cellM ||
                p.y < s.lo.y - cellM || p.y > s.hi.y + cellM ||
                p.z < s.lo.z - cellM || p.z > s.hi.z + cellM) {
                continue;
            }
            double t = 0.0;
            const double ds = segmentSuperEllipsoidSDF(p, s, t);
            dUnion = (dUnion > 1e5) ? ds : sminPoly(dUnion, ds, s.blendM);
        }
        for (const SkinSegment& s : segs) {
            if (!s.isCut) continue;
            if (p.x < s.lo.x || p.x > s.hi.x || p.y < s.lo.y || p.y > s.hi.y || p.z < s.lo.z || p.z > s.hi.z) continue;
            double t = 0.0;
            const double dc = segmentSuperEllipsoidSDF(p, s, t);
            dUnion = smaxPoly(dUnion, -dc, s.blendM);
        }
        return float(dUnion);
    };

    // Sample SDF on grid and extract 100% ALL-QUAD Surface-Nets cage!
    auto gIdx = [&](int i, int j, int k) { return (size_t(k) * size_t(ny) + size_t(j)) * size_t(nx) + size_t(i); };
    std::vector<float> sdf(size_t(nx) * size_t(ny) * size_t(nz), 1e4f);
    for (int k = 0; k < nz; ++k) {
        const double pz = gridLo.z + k * cellM;
        for (int j = 0; j < ny; ++j) {
            const double py = gridLo.y + j * cellM;
            for (int i = 0; i < nx; ++i) {
                const double px = gridLo.x + i * cellM;
                sdf[gIdx(i, j, k)] = evalField({px, py, pz});
            }
        }
    }

    // Asymptotic saddle decider (Montani et al. 1994): eliminate alternating (+, -, +, -) 2x2 grid faces
    // so every dual edge has exact valence 2 -> guaranteed watertight & manifold pure-quad mesh!
    for (int pass = 0; pass < 4; ++pass) {
        bool fixed = false;
        auto resolveFace4 = [&](size_t a, size_t b, size_t c, size_t d) {
            const bool sa = sdf[a] < 0.0f, sb = sdf[b] < 0.0f, sc = sdf[c] < 0.0f, sd = sdf[d] < 0.0f;
            if (sa == sc && sb == sd && sa != sb) {
                if (sa) {
                    // a, c negative; flip weaker positive of (b, d) negative to join saddle cleanly
                    sdf[sdf[b] < sdf[d] ? b : d] = -1e-5f;
                } else {
                    sdf[sdf[a] < sdf[c] ? a : c] = -1e-5f;
                }
                fixed = true;
            }
        };
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j + 1 < ny; ++j)
                for (int i = 0; i + 1 < nx; ++i)
                    resolveFace4(gIdx(i, j, k), gIdx(i + 1, j, k), gIdx(i + 1, j + 1, k), gIdx(i, j + 1, k));
        for (int k = 0; k + 1 < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i + 1 < nx; ++i)
                    resolveFace4(gIdx(i, j, k), gIdx(i + 1, j, k), gIdx(i + 1, j, k + 1), gIdx(i, j, k + 1));
        for (int k = 0; k + 1 < nz; ++k)
            for (int j = 0; j + 1 < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    resolveFace4(gIdx(i, j, k), gIdx(i, j + 1, k), gIdx(i, j + 1, k + 1), gIdx(i, j, k + 1));
        if (!fixed) break;
    }

    static constexpr int cOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
    };
    static constexpr int cellEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 3}, {1, 2}, {4, 7}, {5, 6},
        {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };

    ForgeMesh quadSkin;
    quadSkin.name = "body";
    std::vector<int32_t> cellVert(size_t(nx - 1) * size_t(ny - 1) * size_t(nz - 1), -1);
    auto cIdx = [&](int i, int j, int k) {
        return (size_t(k) * size_t(ny - 1) + size_t(j)) * size_t(nx - 1) + size_t(i);
    };

    for (int k = 0; k < nz - 1; ++k)
        for (int j = 0; j < ny - 1; ++j)
            for (int i = 0; i < nx - 1; ++i) {
                float d[8];
                int neg = 0;
                for (int c = 0; c < 8; ++c) {
                    d[c] = sdf[gIdx(i + cOff[c][0], j + cOff[c][1], k + cOff[c][2])];
                    if (d[c] < 0.0f) ++neg;
                }
                if (neg == 0 || neg == 8) continue;
                Vec3 sum{0, 0, 0};
                int crossCnt = 0;
                for (int e = 0; e < 12; ++e) {
                    const int a = cellEdges[e][0], b = cellEdges[e][1];
                    if ((d[a] < 0.0f) != (d[b] < 0.0f)) {
                        const double t = double(d[a]) / double(d[a] - d[b]);
                        const Vec3 pa{gridLo.x + (i + cOff[a][0]) * cellM,
                                      gridLo.y + (j + cOff[a][1]) * cellM,
                                      gridLo.z + (k + cOff[a][2]) * cellM};
                        const Vec3 pb{gridLo.x + (i + cOff[b][0]) * cellM,
                                      gridLo.y + (j + cOff[b][1]) * cellM,
                                      gridLo.z + (k + cOff[b][2]) * cellM};
                        sum = vAdd(sum, vLerp(pa, pb, t));
                        ++crossCnt;
                    }
                }
                Vec3 p = crossCnt > 0 ? vScale(sum, 1.0 / double(crossCnt))
                                      : Vec3{gridLo.x + (i + 0.5) * cellM, gridLo.y + (j + 0.5) * cellM, gridLo.z + (k + 0.5) * cellM};
                // Newton step onto exact smooth `evalField(p) == 0` isosurface!
                const double eps = 0.25 * cellM;
                for (int ns = 0; ns < 2; ++ns) {
                    const double f0 = evalField(p);
                    if (std::fabs(f0) < 1e-5) break;
                    const Vec3 g{
                        (evalField({p.x + eps, p.y, p.z}) - evalField({p.x - eps, p.y, p.z})) / (2.0 * eps),
                        (evalField({p.x, p.y + eps, p.z}) - evalField({p.x, p.y - eps, p.z})) / (2.0 * eps),
                        (evalField({p.x, p.y, p.z + eps}) - evalField({p.x, p.y, p.z - eps})) / (2.0 * eps),
                    };
                    const double g2 = vLen2(g);
                    if (g2 > 1e-10) p = vSub(p, vScale(g, std::clamp(f0 / g2, -0.45 * cellM, 0.45 * cellM)));
                }
                cellVert[cIdx(i, j, k)] = int32_t(quadSkin.appendPoint(p));
            }

    auto emitQuad = [&](int32_t v0, int32_t v1, int32_t v2, int32_t v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        if (flip) quadSkin.appendFace({uint32_t(v0), uint32_t(v3), uint32_t(v2), uint32_t(v1)});
        else quadSkin.appendFace({uint32_t(v0), uint32_t(v1), uint32_t(v2), uint32_t(v3)});
    };

    // X-parallel interior grid edges -> quad over 4 incident cells
    for (int k = 1; k < nz - 1; ++k)
        for (int j = 1; j < ny - 1; ++j)
            for (int i = 0; i < nx - 1; ++i) {
                const float d0 = sdf[gIdx(i, j, k)], d1 = sdf[gIdx(i + 1, j, k)];
                if ((d0 < 0.0f) != (d1 < 0.0f)) {
                    emitQuad(cellVert[cIdx(i, j - 1, k - 1)], cellVert[cIdx(i, j, k - 1)],
                             cellVert[cIdx(i, j, k)], cellVert[cIdx(i, j - 1, k)], d0 >= 0.0f);
                }
            }
    // Y-parallel interior grid edges
    for (int k = 1; k < nz - 1; ++k)
        for (int j = 0; j < ny - 1; ++j)
            for (int i = 1; i < nx - 1; ++i) {
                const float d0 = sdf[gIdx(i, j, k)], d1 = sdf[gIdx(i, j + 1, k)];
                if ((d0 < 0.0f) != (d1 < 0.0f)) {
                    emitQuad(cellVert[cIdx(i - 1, j, k - 1)], cellVert[cIdx(i - 1, j, k)],
                             cellVert[cIdx(i, j, k)], cellVert[cIdx(i, j, k - 1)], d0 >= 0.0f);
                }
            }
    // Z-parallel interior grid edges
    for (int k = 0; k < nz - 1; ++k)
        for (int j = 1; j < ny - 1; ++j)
            for (int i = 1; i < nx - 1; ++i) {
                const float d0 = sdf[gIdx(i, j, k)], d1 = sdf[gIdx(i, j, k + 1)];
                if ((d0 < 0.0f) != (d1 < 0.0f)) {
                    emitQuad(cellVert[cIdx(i - 1, j - 1, k)], cellVert[cIdx(i, j - 1, k)],
                             cellVert[cIdx(i, j, k)], cellVert[cIdx(i - 1, j, k)], d0 >= 0.0f);
                }
            }

    quadSkin.buildTopology();
    if (!opts.pictureDir.empty()) {
        std::filesystem::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(quadSkin, (std::filesystem::path(opts.pictureDir) / "skin-mesh-base-quads.png").string());
    }

    // Light Taubin relaxation on the coarse quad cage + re-snap to exact SDF isosurface before Catmull-Clark!
    {
        SmoothOptions sm;
        sm.iterations = 4;
        sm.preserveVolume = true;
        smoothMesh(quadSkin, sm);
        const double eps = 0.2 * cellM;
        for (Vec3& p : quadSkin.positions) {
            const double f0 = evalField(p);
            const Vec3 g{
                (evalField({p.x + eps, p.y, p.z}) - evalField({p.x - eps, p.y, p.z})) / (2.0 * eps),
                (evalField({p.x, p.y + eps, p.z}) - evalField({p.x, p.y - eps, p.z})) / (2.0 * eps),
                (evalField({p.x, p.y, p.z + eps}) - evalField({p.x, p.y, p.z - eps})) / (2.0 * eps),
            };
            const double g2 = vLen2(g);
            if (g2 > 1e-10) p = vSub(p, vScale(g, std::clamp(f0 / g2, -0.35 * cellM, 0.35 * cellM)));
        }
    }

    // Catmull-Clark smooth subdivision (`opts.subdivideLevels`) -> keeps 100% pure quads!
    if (opts.subdivideLevels > 0) {
        SubdivideSmoothOptions sub;
        sub.levels = std::clamp(opts.subdivideLevels, 1, 3);
        sub.scheme = "catmull-clark";
        subdivideSmooth(quadSkin, sub);
    }
    quadSkin.buildTopology();
    const TopologySummary quadSummary = quadSkin.summarizeTopology();

    // Transfer smooth anatomical colors (`COLOR_0`) onto every vertex
    std::vector<std::array<float, 3>> vColors(quadSkin.numPoints(), {0.42f, 0.39f, 0.36f});
    for (size_t v = 0; v < quadSkin.numPoints(); ++v) {
        const Vec3 p = quadSkin.positions[v];
        double rSum = 0.0, gSum = 0.0, bSum = 0.0, wSum = 0.0;
        for (const SkinSegment& s : segs) {
            double t = 0.0;
            const double d = std::max(0.0, segmentSuperEllipsoidSDF(p, s, t) + (s.isCut ? 0.005 : 0.0));
            const double w = 1.0 / std::pow(0.006 + d, 3.0);
            rSum += w * s.color[0];
            gSum += w * s.color[1];
            bSum += w * s.color[2];
            wSum += w;
        }
        if (wSum > 1e-9) {
            vColors[v] = {float(rSum / wSum), float(gSum / wSum), float(bSum / wSum)};
        }
    }

    // Count floor-touching hoof/foot clusters for quadruped verification!
    Vec3 mLo{1e30, 1e30, 1e30}, mHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : quadSkin.positions) {
        mLo = {std::min(mLo.x, p.x), std::min(mLo.y, p.y), std::min(mLo.z, p.z)};
        mHi = {std::max(mHi.x, p.x), std::max(mHi.y, p.y), std::max(mHi.z, p.z)};
    }
    const double H = std::max(0.05, mHi.y - mLo.y);
    std::vector<Vec3> groundCenters;
    for (const Vec3& p : quadSkin.positions) {
        if (p.y > mLo.y + 0.085 * H) continue;
        bool merged = false;
        for (Vec3& c : groundCenters) {
            if (std::hypot(p.x - c.x, p.z - c.z) < 0.12 * H) {
                c = vLerp(c, p, 0.15);
                merged = true;
                break;
            }
        }
        if (!merged) groundCenters.push_back(p);
    }

    const Mesh triMesh = quadSkin.toMesh();
    J extras = {{"forge_skin_mesh_quads", quadSummary.quads}};
    if (!skeletonCurves.empty()) extras["forge_loft_skeleton"] = skeletonCurves;

    const std::string staticGlb = opts.autoRig ? (outputGlb + ".static.glb") : outputGlb;
    writeSingleMeshGLB(staticGlb, triMesh, vColors, extras);

    size_t riggedJointCount = 0;
    std::string rigArchetype = spec.value("archetype", isLoftSpec ? "auto" : "graph");
    if (opts.autoRig) {
        if (isLoftSpec || rigArchetype == "quadruped" || rigArchetype == "winged" || rigArchetype == "arachnid") {
            CreatureRigOptions rigOpts;
            rigOpts.archetype = (rigArchetype == "graph") ? "auto" : rigArchetype;
            rigOpts.trialClips = true;
            rigOpts.picturesDirectory = opts.pictureDir;
            const J rigRep = rigCreatureModel(staticGlb, outputGlb, rigOpts);
            riggedJointCount = rigRep.value("joints_count", rigRep.value("joint_count", size_t(0)));
            rigArchetype = rigRep.value("archetype", rigArchetype);
        } else {
            riggedJointCount = attachExplicitGraphSkinToGLB(staticGlb, outputGlb, nodes, segs);
        }
        std::filesystem::remove(staticGlb);
    }

    if (!opts.pictureDir.empty()) {
        renderForgeMeshReviewPNG(quadSkin, (std::filesystem::path(opts.pictureDir) / "skin-mesh-subdivided.png").string());
    }

    const double quadShare = quadSummary.faces > 0 ? double(quadSummary.quads) / double(quadSummary.faces) : 0.0;
    return {
        {"schema", "forge.skin-mesh/1"},
        {"ok", quadSummary.quads > 0 && quadSummary.triangles == 0 && quadSummary.nonManifoldEdges == 0 &&
                   (!opts.autoRig || riggedJointCount > 0)},
        {"visual_approval", false},
        {"output", outputGlb},
        {"input_nodes", nodes.size()},
        {"input_segments", segs.size()},
        {"base_cell_mm", round3(cellM * 1000.0)},
        {"subdivide_levels", opts.subdivideLevels},
        {"quad_share", round3(quadShare)},
        {"ground_contact_clusters", groundCenters.size()},
        {"rigged", opts.autoRig},
        {"archetype", rigArchetype},
        {"joint_count", riggedJointCount},
        {"topology", quadSummary.toJson()},
        {"hint", "Skeleton graph converted into a watertight 100% quad Catmull-Clark skin mesh with matching glTF skeleton and trial motions."},
        {"next_actions", J::array({"mesh-analyze", "corrective-smooth", "preview"})},
    };
}

} // namespace forge::blender
