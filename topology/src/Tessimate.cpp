#include "forge/blender/Tessimate.hpp"
#include "SurfaceBVH.hpp"
#include "RemeshCommon.hpp"
#include "forge/Parallel.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace forge::blender {
namespace {

using J = nlohmann::json;
using namespace surf;
using namespace remesh;

double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
uint64_t ekey(uint32_t a, uint32_t b) { return a < b ? (uint64_t(a) << 32 | b) : (uint64_t(b) << 32 | a); }
uint32_t ekeyA(uint64_t k) { return uint32_t(k >> 32); }
uint32_t ekeyB(uint64_t k) { return uint32_t(k & 0xffffffffu); }

// Triangle working mesh with vertex -> triangle lists. Simple and robust; every op re-checks its edge.
struct Work {
    std::vector<Vec3> P;
    std::vector<int32_t> orig;     // source point index, or -1 for a point made here
    std::vector<uint8_t> locked;   // never moves, never removed (local-mode border, non-manifold)
    std::vector<uint8_t> vAlive;
    std::vector<double> L;         // target edge length at the point (metres)
    std::vector<std::array<uint32_t, 3>> T;
    std::vector<uint8_t> tAlive;
    std::vector<int32_t> srcFace;  // source face each triangle came from
    std::vector<std::vector<uint32_t>> VT;
    std::unordered_set<uint64_t> feature;

    uint32_t addVert(Vec3 p, int32_t o, double l) {
        P.push_back(p);
        orig.push_back(o);
        locked.push_back(0);
        vAlive.push_back(1);
        L.push_back(l);
        VT.emplace_back();
        return uint32_t(P.size() - 1);
    }
    uint32_t addTri(uint32_t a, uint32_t b, uint32_t c, int32_t sf) {
        T.push_back({a, b, c});
        tAlive.push_back(1);
        srcFace.push_back(sf);
        const uint32_t t = uint32_t(T.size() - 1);
        VT[a].push_back(t);
        VT[b].push_back(t);
        VT[c].push_back(t);
        return t;
    }
    void killTri(uint32_t t) {
        if (!tAlive[t]) return;
        tAlive[t] = 0;
        for (uint32_t v : T[t]) {
            auto& l = VT[v];
            l.erase(std::remove(l.begin(), l.end(), t), l.end());
        }
    }
    static bool has(const std::array<uint32_t, 3>& t, uint32_t v) { return t[0] == v || t[1] == v || t[2] == v; }
    void trisOfEdge(uint32_t a, uint32_t b, std::vector<uint32_t>& out) const {
        out.clear();
        for (uint32_t t : VT[a])
            if (has(T[t], b)) out.push_back(t);
    }
    void neighbors(uint32_t v, std::vector<uint32_t>& out) const {
        out.clear();
        for (uint32_t t : VT[v])
            for (uint32_t u : T[t])
                if (u != v) out.push_back(u);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
    Vec3 triNormal(const std::array<uint32_t, 3>& t) const {
        return vCross(vSub(P[t[1]], P[t[0]]), vSub(P[t[2]], P[t[0]]));
    }
    // 0 = free, 1 = on a feature line (exactly two feature edges), 2 = corner / fixed
    int featureClass(uint32_t v, std::vector<uint32_t>& scratch) const {
        if (locked[v]) return 2;
        neighbors(v, scratch);
        int n = 0;
        for (uint32_t u : scratch)
            if (feature.count(ekey(v, u))) ++n;
        return n == 0 ? 0 : (n == 2 ? 1 : 2);
    }
    std::vector<uint64_t> edgeList() const {
        std::vector<uint64_t> e;
        e.reserve(T.size() * 3 / 2 + 8);
        for (size_t t = 0; t < T.size(); ++t) {
            if (!tAlive[t]) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = T[t][size_t(k)], b = T[t][size_t((k + 1) % 3)];
                e.push_back(ekey(a, b));
            }
        }
        std::sort(e.begin(), e.end());
        e.erase(std::unique(e.begin(), e.end()), e.end());
        return e;
    }
    double len(uint32_t a, uint32_t b) const { return vLen(vSub(P[a], P[b])); }
    double target(uint32_t a, uint32_t b) const { return 0.5 * (L[a] + L[b]); }
};

struct OpCounts {
    size_t splits{0}, collapses{0}, flips{0}, angleFlips{0};
};

bool splitEdge(Work& w, uint32_t a, uint32_t b, std::vector<uint32_t>& ts) {
    if (w.locked[a] && w.locked[b]) return false;
    w.trisOfEdge(a, b, ts);
    if (ts.empty() || ts.size() > 2) return false;
    const uint32_t m = w.addVert(vScale(vAdd(w.P[a], w.P[b]), 0.5), -1, 0.5 * (w.L[a] + w.L[b]));
    const std::vector<uint32_t> old = ts;
    for (uint32_t t : old) {
        const auto tri = w.T[t];
        int k = 0;
        for (; k < 3; ++k) {
            const uint32_t p = tri[size_t(k)], q = tri[size_t((k + 1) % 3)];
            if ((p == a && q == b) || (p == b && q == a)) break;
        }
        const uint32_t p = tri[size_t(k)], q = tri[size_t((k + 1) % 3)], c = tri[size_t((k + 2) % 3)];
        const int32_t sf = w.srcFace[t];
        w.killTri(t);
        w.addTri(p, m, c, sf);
        w.addTri(m, q, c, sf);
    }
    if (w.feature.erase(ekey(a, b))) {
        w.feature.insert(ekey(a, m));
        w.feature.insert(ekey(m, b));
    }
    return true;
}

// Collapse a into b. Botsch & Kobbelt rules plus link condition, fold-over and long-edge guards.
bool collapseEdge(Work& w, uint32_t a, uint32_t b, double hiFactor, double maxErr, std::vector<uint32_t>& ts,
                  std::vector<uint32_t>& na, std::vector<uint32_t>& nb, std::vector<uint32_t>& scratch) {
    if (w.locked[a]) return false;
    const int ca = w.featureClass(a, scratch), cb = w.featureClass(b, scratch);
    if (ca == 2) return false;
    const bool edgeIsFeature = w.feature.count(ekey(a, b)) > 0;
    if (ca == 1 && !edgeIsFeature) return false;
    if (ca == 0 && edgeIsFeature) return false;
    w.trisOfEdge(a, b, ts);
    if (ts.empty() || ts.size() > 2) return false;
    w.neighbors(a, na);
    w.neighbors(b, nb);
    // Link condition: common neighbours are exactly the opposite corners of the edge's triangles.
    std::vector<uint32_t> common;
    std::set_intersection(na.begin(), na.end(), nb.begin(), nb.end(), std::back_inserter(common));
    std::vector<uint32_t> opp;
    for (uint32_t t : ts)
        for (uint32_t v : w.T[t])
            if (v != a && v != b) opp.push_back(v);
    std::sort(opp.begin(), opp.end());
    if (common != opp) return false;
    for (uint32_t c : opp) {
        w.neighbors(c, scratch);
        if (scratch.size() <= 3) return false; // would leave a valence-2 spike
    }
    const Vec3 np = (ca == 0 && cb == 0 && !w.locked[b]) ? vScale(vAdd(w.P[a], w.P[b]), 0.5) : w.P[b];
    for (uint32_t x : na) {
        if (x == b) continue;
        if (vLen(vSub(np, w.P[x])) > hiFactor * w.target(b, x)) return false;
    }
    // Moving b (midpoint case) must not fold b's own triangles either.
    auto foldCheck = [&](uint32_t v) {
        for (uint32_t t : w.VT[v]) {
            if (Work::has(w.T[t], a) && Work::has(w.T[t], b)) continue;
            const Vec3 n0 = w.triNormal(w.T[t]);
            auto tri = w.T[t];
            for (auto& u : tri)
                if (u == a || u == b) u = uint32_t(-1);
            Vec3 q[3];
            for (int k = 0; k < 3; ++k) q[k] = tri[size_t(k)] == uint32_t(-1) ? np : w.P[w.T[t][size_t(k)]];
            const Vec3 n1 = vCross(vSub(q[1], q[0]), vSub(q[2], q[0]));
            const double l0 = vLen(n0), l1 = vLen(n1);
            if (l1 < 1e-14) return false;
            if (l0 < 1e-14) continue; // already degenerate: no normal to keep, and collapsing is what repairs it
            if (vDot(n0, n1) / (l0 * l1) < 0.25) return false;
        }
        return true;
    };
    if (!foldCheck(a) || !foldCheck(b)) return false;
    // Shape guard: the removed point (and b's old spot, if b moves) must stay within maxErr of the new fan.
    auto fanDistance = [&](Vec3 q, uint32_t v) {
        double best = 1e30;
        for (uint32_t t : w.VT[v]) {
            if (Work::has(w.T[t], a) && Work::has(w.T[t], b)) continue;
            Vec3 c[3];
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = w.T[t][size_t(k)];
                c[k] = (u == a || u == b) ? np : w.P[u];
            }
            Vec3 cp;
            std::array<double, 3> bary;
            closestPointOnTriangle(q, c[0], c[1], c[2], cp, bary);
            best = std::min(best, vLen(vSub(q, cp)));
        }
        return best;
    };
    if (fanDistance(w.P[a], a) > maxErr) return false;
    if ((np.x != w.P[b].x || np.y != w.P[b].y || np.z != w.P[b].z) && fanDistance(w.P[b], b) > maxErr) return false;

    for (uint32_t t : std::vector<uint32_t>(ts)) w.killTri(t);
    const std::vector<uint32_t> rest = w.VT[a];
    for (uint32_t t : rest) {
        for (auto& u : w.T[t])
            if (u == a) u = b;
        w.VT[b].push_back(t);
    }
    w.VT[a].clear();
    w.vAlive[a] = 0;
    w.P[b] = np;
    w.feature.erase(ekey(a, b));
    for (uint32_t x : na) {
        if (x == b) continue;
        if (w.feature.erase(ekey(a, x))) w.feature.insert(ekey(b, x));
    }
    return true;
}

bool flipEdge(Work& w, uint32_t a, uint32_t b, std::vector<uint32_t>& ts, std::vector<uint32_t>& scratch) {
    if (w.feature.count(ekey(a, b))) return false;
    w.trisOfEdge(a, b, ts);
    if (ts.size() != 2) return false;
    auto third = [&](uint32_t t) {
        for (uint32_t v : w.T[t])
            if (v != a && v != b) return v;
        return uint32_t(-1);
    };
    const uint32_t c = third(ts[0]), d = third(ts[1]);
    if (c == d || c == uint32_t(-1) || d == uint32_t(-1)) return false;
    w.trisOfEdge(c, d, scratch);
    if (!scratch.empty()) return false;
    std::vector<uint32_t> nn;
    auto val = [&](uint32_t v) {
        w.neighbors(v, nn);
        return int(nn.size());
    };
    auto tgt = [&](uint32_t v) { return w.featureClass(v, nn) == 0 ? 6 : 4; };
    const int va = val(a), vb = val(b), vc = val(c), vd = val(d);
    if (va <= 3 || vb <= 3) return false;
    const int ta = tgt(a), tb = tgt(b), tc = tgt(c), td = tgt(d);
    const int before = std::abs(va - ta) + std::abs(vb - tb) + std::abs(vc - tc) + std::abs(vd - td);
    const int after = std::abs(va - 1 - ta) + std::abs(vb - 1 - tb) + std::abs(vc + 1 - tc) + std::abs(vd + 1 - td);
    if (after >= before) return false;
    // Orientation: find which triangle runs a->b.
    const auto t0 = w.T[ts[0]];
    bool aToB = false;
    for (int k = 0; k < 3; ++k)
        if (t0[size_t(k)] == a && t0[size_t((k + 1) % 3)] == b) aToB = true;
    const uint32_t cAB = aToB ? c : d; // apex of the triangle running a->b
    const uint32_t cBA = aToB ? d : c;
    // New triangles (a, cBA, cAB) and (cBA, b, cAB) keep the orientation of (a,b,cAB) + (b,a,cBA).
    const std::array<uint32_t, 3> n1 = {a, cBA, cAB}, n2 = {cBA, b, cAB};
    const Vec3 o0 = w.triNormal(w.T[ts[0]]), o1 = w.triNormal(w.T[ts[1]]);
    const Vec3 oSum = vAdd(o0, o1);
    const Vec3 m1 = w.triNormal(n1), m2 = w.triNormal(n2);
    if (vLen(m1) < 1e-14 || vLen(m2) < 1e-14) return false;
    if (vDot(m1, oSum) <= 0.0 || vDot(m2, oSum) <= 0.0) return false;
    if (vDot(vUnit(m1), vUnit(m2)) < 0.5) return false; // keep the surface: no flips across a fold
    const int32_t sf = w.srcFace[ts[0]];
    w.killTri(ts[0]);
    w.killTri(ts[1]);
    w.addTri(n1[0], n1[1], n1[2], sf);
    w.addTri(n2[0], n2[1], n2[2], sf);
    return true;
}


bool delaunayFlip(Work& w, uint32_t a, uint32_t b, std::vector<uint32_t>& ts, std::vector<uint32_t>& scratch) {
    if (w.feature.count(ekey(a, b))) return false;
    w.trisOfEdge(a, b, ts);
    if (ts.size() != 2) return false;
    auto third = [&](uint32_t t) {
        for (uint32_t v : w.T[t])
            if (v != a && v != b) return v;
        return uint32_t(-1);
    };
    const uint32_t c = third(ts[0]), d = third(ts[1]);
    if (c == d) return false;
    const double opp = cornerAngle(w.P[c], w.P[a], w.P[b]) + cornerAngle(w.P[d], w.P[a], w.P[b]);
    if (opp <= M_PI + 1e-3) return false;
    w.trisOfEdge(c, d, scratch);
    if (!scratch.empty()) return false;
    std::vector<uint32_t> nn;
    w.neighbors(a, nn);
    if (nn.size() <= 3) return false;
    w.neighbors(b, nn);
    if (nn.size() <= 3) return false;
    const auto t0 = w.T[ts[0]];
    bool aToB = false;
    for (int k = 0; k < 3; ++k)
        if (t0[size_t(k)] == a && t0[size_t((k + 1) % 3)] == b) aToB = true;
    const uint32_t cAB = aToB ? c : d, cBA = aToB ? d : c;
    const std::array<uint32_t, 3> n1 = {a, cBA, cAB}, n2 = {cBA, b, cAB};
    const Vec3 oSum = vAdd(w.triNormal(w.T[ts[0]]), w.triNormal(w.T[ts[1]]));
    const Vec3 m1 = w.triNormal(n1), m2 = w.triNormal(n2);
    if (vLen(m1) < 1e-14 || vLen(m2) < 1e-14) return false;
    if (vDot(m1, oSum) <= 0.0 || vDot(m2, oSum) <= 0.0) return false;
    if (vDot(vUnit(m1), vUnit(m2)) < 0.7) return false;
    const int32_t sf = w.srcFace[ts[0]];
    w.killTri(ts[0]);
    w.killTri(ts[1]);
    w.addTri(n1[0], n1[1], n1[2], sf);
    w.addTri(n2[0], n2[1], n2[2], sf);
    return true;
}

struct SourceSampler {
    const ForgeMesh* src;
    const SurfaceProjectorBVH* bvh;
    const AttributeLayer* density;
    double minD, maxD, L0;
    double sizeAt(Vec3 p, Vec3* projected) const {
        const auto hit = bvh->closest(p);
        if (projected) *projected = hit.point;
        double d = 1.0;
        if (density && !density->fdata.empty()) {
            const auto& tr = bvh->tris[hit.triIdx];
            d = hit.bary[0] * density->fdata[tr.v0] + hit.bary[1] * density->fdata[tr.v1] + hit.bary[2] * density->fdata[tr.v2];
        }
        d = std::clamp(d, minD, maxD);
        return L0 / std::sqrt(d);
    }
};

void relax(Work& w, const SourceSampler& smp, bool project) {
    const size_t n = w.P.size();
    std::vector<Vec3> next = w.P;
    std::vector<int> cls(n, 2);
    {
        std::vector<uint32_t> s;
        for (size_t v = 0; v < n; ++v)
            if (w.vAlive[v] && !w.VT[v].empty()) cls[v] = w.featureClass(uint32_t(v), s);
    }
    parallelFor(n, [&](size_t v) {
        if (!w.vAlive[v] || w.VT[v].empty() || cls[v] == 2) return;
        const Vec3 p = w.P[v];
        if (cls[v] == 0) {
            Vec3 c{}, nrm{};
            double area = 0.0;
            for (uint32_t t : w.VT[v]) {
                const auto& tr = w.T[t];
                const Vec3 tn = w.triNormal(tr);
                const double a = vLen(tn);
                c = vAdd(c, vScale(vScale(vAdd(vAdd(w.P[tr[0]], w.P[tr[1]]), w.P[tr[2]]), 1.0 / 3.0), a));
                nrm = vAdd(nrm, tn);
                area += a;
            }
            if (area < 1e-18) return;
            c = vScale(c, 1.0 / area);
            const Vec3 nu = vUnit(nrm);
            const Vec3 d = vSub(c, p);
            Vec3 q = vAdd(p, vSub(d, vScale(nu, vDot(d, nu))));
            if (project) q = smp.bvh->closestAligned(q, nu).point;
            next[v] = q;
        } else {
            // On a feature line: slide toward the middle of its two feature neighbours, along the line.
            std::vector<uint32_t> nb, fn;
            w.neighbors(uint32_t(v), nb);
            for (uint32_t u : nb)
                if (w.feature.count(ekey(uint32_t(v), u))) fn.push_back(u);
            if (fn.size() != 2) return;
            const Vec3 mid = vScale(vAdd(w.P[fn[0]], w.P[fn[1]]), 0.5);
            const Vec3 dir = vUnit(vSub(w.P[fn[1]], w.P[fn[0]]));
            Vec3 q = vAdd(p, vScale(dir, 0.5 * vDot(vSub(mid, p), dir)));
            if (project) {
                Vec3 pr;
                smp.sizeAt(q, &pr);
                q = pr;
            }
            next[v] = q;
        }
    });
    w.P = std::move(next);
}

void updateSizes(Work& w, const SourceSampler& smp) {
    parallelFor(w.P.size(), [&](size_t v) {
        if (w.vAlive[v]) w.L[v] = smp.sizeAt(w.P[v], nullptr);
    });
}





} // namespace

J tessimate(ForgeMesh& mesh, const TessimateOptions& opts, const std::string& pictureDir) {
    const auto t0 = std::chrono::steady_clock::now();
    if (mesh.numFaces() == 0) throw std::invalid_argument("tessimate requires a non-empty mesh");
    if (opts.targetEdgeMm <= 0.0) throw std::invalid_argument("tessimate: --edge-mm must be > 0");
    mesh.buildTopology();
    const ForgeMesh src = mesh; // untouched source for projection and attributes
    const TopologySummary before = src.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(src, (std::filesystem::path(pictureDir) / "before-tessimate.png").string());

    const bool local = !opts.region.empty();
    std::vector<uint8_t> inRegion(src.numPoints(), 1);
    if (local) {
        bool found = false;
        for (const auto& r : src.listRegions()) found = found || r == opts.region;
        if (!found) throw std::invalid_argument("tessimate: no region named '" + opts.region + "'");
        inRegion = src.getRegionMask(AttrDomain::Point, opts.region);
    }
    std::vector<uint8_t> faceInWork(src.numFaces(), 0);
    for (size_t f = 0; f < src.numFaces(); ++f) {
        bool all = true;
        for (uint32_t c = src.faceOffsets[f]; c < src.faceOffsets[f + 1]; ++c) all = all && inRegion[src.cornerVerts[c]];
        faceInWork[f] = all ? 1 : 0;
    }

    const SurfaceProjectorBVH bvh(src);
    const AttributeLayer* dens = opts.densityAttr.empty() ? nullptr : src.findAttribute(AttrDomain::Point, opts.densityAttr);
    const SourceSampler smp{&src, &bvh, dens, opts.minDensity, opts.maxDensity, opts.targetEdgeMm * 0.001};

    // Build the working triangles. Global mode welds coincident points (GLB splits them at UV seams).
    Work w;
    std::vector<int32_t> srcToWork(src.numPoints(), -1);
    std::vector<uint32_t> weldOf(src.numPoints());
    std::iota(weldOf.begin(), weldOf.end(), 0u);
    size_t welded = 0;
    if (!local) {
        struct H {
            size_t operator()(const Vec3& p) const {
                const auto h = [](double d) { return std::hash<double>()(d); };
                return h(p.x) * 73856093u ^ h(p.y) * 19349663u ^ h(p.z) * 83492791u;
            }
        };
        struct E {
            bool operator()(const Vec3& a, const Vec3& b) const { return a.x == b.x && a.y == b.y && a.z == b.z; }
        };
        std::unordered_map<Vec3, uint32_t, H, E> seen;
        for (uint32_t i = 0; i < src.numPoints(); ++i) {
            auto [it, inserted] = seen.emplace(src.positions[i], i);
            if (!inserted) {
                weldOf[i] = it->second;
                ++welded;
            }
        }
    }
    std::vector<uint8_t> touchesOutside(src.numPoints(), 0);
    for (size_t f = 0; f < src.numFaces(); ++f)
        if (!faceInWork[f])
            for (uint32_t c = src.faceOffsets[f]; c < src.faceOffsets[f + 1]; ++c) touchesOutside[src.cornerVerts[c]] = 1;
    auto workVert = [&](uint32_t sp) {
        const uint32_t k = weldOf[sp];
        if (srcToWork[k] < 0) {
            srcToWork[k] = int32_t(w.addVert(src.positions[k], int32_t(k), opts.targetEdgeMm * 0.001));
            if (touchesOutside[k]) w.locked[size_t(srcToWork[k])] = 1;
        }
        return uint32_t(srcToWork[k]);
    };
    for (size_t f = 0; f < src.numFaces(); ++f) {
        if (!faceInWork[f]) continue;
        const uint32_t s = src.faceOffsets[f], e = src.faceOffsets[f + 1];
        if (e - s < 3) continue;
        const uint32_t v0 = workVert(src.cornerVerts[s]);
        for (uint32_t c = s + 1; c + 1 < e; ++c) {
            const uint32_t v1 = workVert(src.cornerVerts[c]), v2 = workVert(src.cornerVerts[c + 1]);
            if (v0 == v1 || v1 == v2 || v0 == v2) continue;
            w.addTri(v0, v1, v2, int32_t(f));
        }
    }
    if (w.T.empty()) throw std::invalid_argument("tessimate: the region holds no whole faces");

    // Group key per source face (material + face regions) for keeping borders.
    std::vector<std::string> groupKey(src.numFaces());
    if (opts.keepGroupBorders) {
        const auto* mat = src.findAttribute(AttrDomain::Face, "material");
        std::vector<const AttributeLayer*> faceRegions;
        for (const auto& [k, a] : src.attributes)
            if (a.domain == AttrDomain::Face && a.name.rfind("region:", 0) == 0) faceRegions.push_back(&a);
        for (size_t f = 0; f < src.numFaces(); ++f) {
            std::string g = mat && f < mat->sdata.size() ? mat->sdata[f] : std::string();
            for (const auto* r : faceRegions) g += (f < r->idata.size() && r->idata[f]) ? '1' : '0';
            groupKey[f] = g;
        }
    }

    // Initial features: boundary, non-manifold, hard dihedral, group border.
    std::unordered_set<uint64_t> dihedralOnly;
    size_t droppedShortRidges = 0;
    {
        const double cosLimit = std::cos(opts.featureAngleDeg * M_PI / 180.0);
        std::vector<uint32_t> ts;
        for (uint64_t k : w.edgeList()) {
            const uint32_t a = ekeyA(k), b = ekeyB(k);
            w.trisOfEdge(a, b, ts);
            if (ts.size() == 1) {
                w.feature.insert(k);
            } else if (ts.size() > 2) {
                w.feature.insert(k);
                w.locked[a] = w.locked[b] = 1;
            } else {
                const Vec3 n0 = vUnit(w.triNormal(w.T[ts[0]])), n1 = vUnit(w.triNormal(w.T[ts[1]]));
                const bool hard = vDot(n0, n1) < cosLimit;
                const bool border = opts.keepGroupBorders && groupKey[size_t(w.srcFace[ts[0]])] != groupKey[size_t(w.srcFace[ts[1]])];
                if (border) w.feature.insert(k);
                else if (hard) dihedralOnly.insert(k);
            }
        }
        // Hard edges from the dihedral test are kept only as chains at least `minChain` long: sculpted noise makes
        // many short ridges, and keeping those blocks collapses and leaves slivers.
        const double minChain = std::max(opts.featureMinChainMm * 0.001, 2.0 * opts.targetEdgeMm * 0.001);
        std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
        auto allFeature = [&](uint64_t k) { return w.feature.count(k) || dihedralOnly.count(k); };
        for (uint64_t k : dihedralOnly) {
            adj[ekeyA(k)].push_back(ekeyB(k));
            adj[ekeyB(k)].push_back(ekeyA(k));
        }
        auto degree = [&](uint32_t v) {
            std::vector<uint32_t> nb;
            w.neighbors(v, nb);
            int d = 0;
            for (uint32_t u : nb) d += allFeature(ekey(v, u)) ? 1 : 0;
            return d;
        };
        std::unordered_set<uint64_t> visited;
        for (uint64_t k0 : dihedralOnly) {
            if (visited.count(k0)) continue;
            // Walk the chain both ways through degree-2 points.
            std::vector<uint64_t> chain = {k0};
            visited.insert(k0);
            double length = w.len(ekeyA(k0), ekeyB(k0));
            for (uint32_t start : {ekeyA(k0), ekeyB(k0)}) {
                uint32_t prev = start == ekeyA(k0) ? ekeyB(k0) : ekeyA(k0), cur = start;
                while (degree(cur) == 2) {
                    uint32_t nxt = uint32_t(-1);
                    for (uint32_t u : adj[cur])
                        if (u != prev && !visited.count(ekey(cur, u))) nxt = u;
                    if (nxt == uint32_t(-1)) break;
                    const uint64_t kk = ekey(cur, nxt);
                    visited.insert(kk);
                    chain.push_back(kk);
                    length += w.len(cur, nxt);
                    prev = cur;
                    cur = nxt;
                }
            }
            if (length >= minChain)
                for (uint64_t kk : chain) w.feature.insert(kk);
            else
                droppedShortRidges += chain.size();
        }
    }
    const size_t featuresBefore = w.feature.size();
    updateSizes(w, smp);

    OpCounts ops;
    std::vector<uint32_t> ts, na, nb, scratch;
    const double hi = 4.0 / 3.0, lo = 4.0 / 5.0;
    for (int it = 0; it < opts.iterations; ++it) {
        // 1. split long edges, longest first
        {
            auto edges = w.edgeList();
            std::vector<std::pair<double, uint64_t>> longE;
            for (uint64_t k : edges) {
                const double r = w.len(ekeyA(k), ekeyB(k)) / w.target(ekeyA(k), ekeyB(k));
                if (r > hi) longE.push_back({r, k});
            }
            std::sort(longE.begin(), longE.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            for (const auto& [r, k] : longE)
                if (splitEdge(w, ekeyA(k), ekeyB(k), ts)) ++ops.splits;
        }
        updateSizes(w, smp);
        // 2. collapse short edges, shortest first
        {
            auto edges = w.edgeList();
            std::vector<std::pair<double, uint64_t>> shortE;
            for (uint64_t k : edges) {
                const double r = w.len(ekeyA(k), ekeyB(k)) / w.target(ekeyA(k), ekeyB(k));
                if (r < lo) shortE.push_back({r, k});
            }
            std::sort(shortE.begin(), shortE.end());
            for (const auto& [r, k] : shortE) {
                const uint32_t a = ekeyA(k), b = ekeyB(k);
                if (!w.vAlive[a] || !w.vAlive[b]) continue;
                if (w.len(a, b) >= lo * w.target(a, b)) continue;
                const double maxErr = opts.maxErrorMm > 0.0 ? opts.maxErrorMm * 0.001 : 0.2 * w.target(a, b);
                if (collapseEdge(w, a, b, hi, maxErr, ts, na, nb, scratch) || collapseEdge(w, b, a, hi, maxErr, ts, na, nb, scratch))
                    ++ops.collapses;
            }
        }
        // 3. flip toward valence 6 (4 on features)
        for (uint64_t k : w.edgeList()) {
            const uint32_t a = ekeyA(k), b = ekeyB(k);
            if (!w.vAlive[a] || !w.vAlive[b]) continue;
            if (flipEdge(w, a, b, ts, scratch)) ++ops.flips;
        }
        // 3b. angle flips: an edge whose two opposite angles sum past 180 degrees is flipped (Delaunay), unless kept
        for (uint64_t k : w.edgeList()) {
            const uint32_t a = ekeyA(k), b = ekeyB(k);
            if (!w.vAlive[a] || !w.vAlive[b]) continue;
            if (delaunayFlip(w, a, b, ts, scratch)) ++ops.angleFlips;
        }
        // 4. tangential relaxation + projection back onto the source surface
        relax(w, smp, opts.projectToSource);
        relax(w, smp, opts.projectToSource);
        updateSizes(w, smp);
    }

    // Assemble the output ForgeMesh.
    ForgeMesh out;
    out.name = src.name;
    std::vector<int32_t> outOrig, outSrcFace;
    std::vector<int32_t> workToOut(w.P.size(), -1);
    std::vector<int32_t> srcToOut(src.numPoints(), -1);
    auto emitSrcPoint = [&](uint32_t sp) {
        if (srcToOut[sp] < 0) {
            srcToOut[sp] = int32_t(out.appendPoint(src.positions[sp]));
            outOrig.push_back(int32_t(sp));
        }
        return uint32_t(srcToOut[sp]);
    };
    for (size_t f = 0; f < src.numFaces(); ++f) { // faces outside the region, unchanged
        if (faceInWork[f]) continue;
        std::vector<uint32_t> vs;
        for (uint32_t c = src.faceOffsets[f]; c < src.faceOffsets[f + 1]; ++c) vs.push_back(emitSrcPoint(src.cornerVerts[c]));
        out.appendFace(vs);
        outSrcFace.push_back(int32_t(f));
    }
    for (size_t t = 0; t < w.T.size(); ++t) {
        if (!w.tAlive[t]) continue;
        std::vector<uint32_t> vs;
        for (uint32_t v : w.T[t]) {
            if (workToOut[v] < 0) {
                const int32_t o = w.orig[v];
                const bool unmoved = o >= 0 && w.P[v].x == src.positions[size_t(o)].x && w.P[v].y == src.positions[size_t(o)].y &&
                                     w.P[v].z == src.positions[size_t(o)].z;
                if (o >= 0 && local) {
                    workToOut[v] = int32_t(emitSrcPoint(uint32_t(o)));
                    out.positions[size_t(workToOut[v])] = w.P[v];
                    if (!unmoved) outOrig[size_t(workToOut[v])] = -1; // moved point: reproject its attributes
                } else {
                    workToOut[v] = int32_t(out.appendPoint(w.P[v]));
                    outOrig.push_back(unmoved && o >= 0 && !local && welded == 0 ? o : -1);
                }
            }
            vs.push_back(uint32_t(workToOut[v]));
        }
        out.appendFace(vs);
        outSrcFace.push_back(w.srcFace[t]);
    }
    out.attributes.clear(); // appendFace may have made "material"; transfer rebuilds every layer from the source
    out.buildTopology();
    for (auto& [k, a] : out.attributes) a.resize(out.domainSize(a.domain));
    transferAttributes(src, bvh, out, outOrig, outSrcFace);
    { // mark the edges kept as features (hard edges, group borders, boundaries) for later tools
        std::vector<int32_t> outToWork(out.numPoints(), -1);
        for (size_t v = 0; v < workToOut.size(); ++v)
            if (workToOut[v] >= 0) outToWork[size_t(workToOut[v])] = int32_t(v);
        AttributeLayer& fe = out.ensureAttribute(AttrDomain::Edge, "feature", AttrType::Bool);
        for (size_t e = 0; e < out.numEdges(); ++e) {
            const int32_t a = outToWork[out.edges[e].v0], b = outToWork[out.edges[e].v1];
            fe.idata[e] = (a >= 0 && b >= 0 && w.feature.count(ekey(uint32_t(a), uint32_t(b)))) ? 1 : 0;
        }
    }
    // Edge attributes (creases) survive on edges whose two points are unchanged source points.
    for (const auto& [key, a] : src.attributes) {
        if (a.domain != AttrDomain::Edge || a.name == "feature") continue;
        AttributeLayer& d = out.ensureAttribute(AttrDomain::Edge, a.name, a.type);
        const int comps = std::max(1, attrComponents(a.type));
        for (size_t e = 0; e < out.numEdges(); ++e) {
            const int32_t o0 = outOrig[out.edges[e].v0], o1 = outOrig[out.edges[e].v1];
            if (o0 < 0 || o1 < 0) continue;
            const int32_t se = src.findEdge(uint32_t(o0), uint32_t(o1));
            if (se < 0) continue;
            for (int c = 0; c < comps; ++c)
                if (!a.fdata.empty()) d.fdata[e * size_t(comps) + size_t(c)] = a.fdata[size_t(se) * size_t(comps) + size_t(c)];
            if (!a.idata.empty()) d.idata[e] = a.idata[size_t(se)];
        }
    }
    out.modified = true;

    // Measure: edge length against the size asked for, triangle quality, valence, deviation from the source.
    std::vector<double> ratio, minAngle;
    size_t val6 = 0, interior = 0;
    {
        std::vector<double> Lout(out.numPoints());
        parallelFor(out.numPoints(), [&](size_t i) { Lout[i] = smp.sizeAt(out.positions[i], nullptr); });
        for (const auto& e : out.edges)
            ratio.push_back(vLen(vSub(out.positions[e.v0], out.positions[e.v1])) / (0.5 * (Lout[e.v0] + Lout[e.v1])));
        for (size_t f = 0; f < out.numFaces(); ++f) {
            if (out.faceDegree(uint32_t(f)) != 3) continue;
            const uint32_t s = out.faceOffsets[f];
            const Vec3 a = out.positions[out.cornerVerts[s]], b = out.positions[out.cornerVerts[s + 1]], c = out.positions[out.cornerVerts[s + 2]];
            auto ang = [](Vec3 p, Vec3 q, Vec3 r) {
                const Vec3 u = vUnit(vSub(q, p)), v = vUnit(vSub(r, p));
                return std::acos(std::clamp(vDot(u, v), -1.0, 1.0)) * 180.0 / M_PI;
            };
            minAngle.push_back(std::min({ang(a, b, c), ang(b, c, a), ang(c, a, b)}));
        }
        for (size_t i = 0; i < out.numPoints(); ++i) {
            bool boundary = false;
            for (uint32_t e : out.pointEdges[i]) boundary = boundary || out.edges[e].valence != 2;
            if (boundary || out.pointEdges[i].empty()) continue;
            ++interior;
            if (out.pointEdges[i].size() == 6) ++val6;
        }
    }
    std::vector<double> dev(out.numPoints());
    parallelFor(out.numPoints(), [&](size_t i) { dev[i] = std::sqrt(bvh.closest(out.positions[i]).dist2) * 1000.0; });
    { // and the other way: how far the source surface is from the result (catches cut corners and lost thin parts)
        const SurfaceProjectorBVH outBvh(out);
        std::vector<double> back(src.numPoints());
        parallelFor(src.numPoints(), [&](size_t i) { back[i] = std::sqrt(outBvh.closest(src.positions[i]).dist2) * 1000.0; });
        dev.insert(dev.end(), back.begin(), back.end());
    }
    const double maxDev = dev.empty() ? 0.0 : *std::max_element(dev.begin(), dev.end());
    const double meanDev = dev.empty() ? 0.0 : std::accumulate(dev.begin(), dev.end(), 0.0) / double(dev.size());

    const double folded = foldedFaceShare(out, bvh);
    mesh = std::move(out);
    const TopologySummary after = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-tessimate.png").string());
    const double p50 = percentile(ratio, 0.5), p10 = percentile(ratio, 0.1), p90 = percentile(ratio, 0.9);
    const double minAngP5 = percentile(minAngle, 0.05);
    const bool sizeOk = p50 > 0.8 && p50 < 1.25 && p10 > 0.55 && p90 < 1.6;
    const bool ok = after.faces > 0 && sizeOk && after.nonManifoldEdges <= before.nonManifoldEdges && folded < 0.005;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string hint;
    if (!sizeOk) hint = "Edge lengths are off the size asked for (see edge_length_vs_target); raise --iterations or check the density attribute range.";
    else if (welded > 0 && src.findAttribute(AttrDomain::Point, "uv")) hint = "Remeshed to the size field. UV seams were welded, so UVs are smeared at seams: run unwrap before texturing.";
    else hint = "Remeshed to the size field with hard edges and group borders kept.";
    return {
        {"schema", "forge.tessimate/1"},
        {"ok", ok},
        {"mode", local ? "local" : "global"},
        {"region", opts.region},
        {"target_edge_mm", opts.targetEdgeMm},
        {"density_attribute", dens ? opts.densityAttr : std::string()},
        {"density_range", J::array({opts.minDensity, opts.maxDensity})},
        {"iterations", opts.iterations},
        {"ops", {{"splits", ops.splits}, {"collapses", ops.collapses}, {"flips", ops.flips}, {"angle_flips", ops.angleFlips}}},
        {"short_ridges_dropped", droppedShortRidges},
        {"welded_seam_points", welded},
        {"feature_edges", {{"before", featuresBefore}, {"after", w.feature.size()}}},
        {"edge_length_vs_target", {{"p10", r3(p10)}, {"median", r3(p50)}, {"p90", r3(p90)}}},
        {"min_angle_deg", {{"p5", r3(minAngP5)}, {"median", r3(percentile(minAngle, 0.5))}}},
        {"valence6_share", interior ? r3(double(val6) / double(interior)) : 0.0},
        {"folded_face_share", std::round(folded * 1e5) / 1e5},
        {"max_deviation_mm", r3(maxDev)},
        {"mean_deviation_mm", r3(meanDev)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"source_warnings", sourceWarnings(before)},
        {"seconds", r3(secs)},
        {"threads", parallelThreadCount()},
        {"hint", hint},
        {"next_actions", J::array({"density-remesh", "subdivide --smooth", "sculpt", "unwrap"})},
    };
}


// Edmonds' blossom augmenting paths on a general graph (here: triangles, joined across shared edges).
// Starts from the greedy matching in `mate` and adds augmenting paths. Each search is capped at `nodeCap` tree nodes
// so odd components (no partner possible) do not cost a whole-graph search per leftover triangle.
size_t augmentMatching(const std::vector<std::vector<int32_t>>& g, std::vector<int32_t>& mate, size_t nodeCap = 6000) {
    const size_t n = g.size();
    std::vector<int32_t> par(n, -1), base(n), stamp(n, 0), lcaMark(n, 0), bl(n, 0);
    std::vector<uint8_t> used(n, 0);
    std::vector<int32_t> tree, queue;
    int lcaClock = 0, blClock = 0;
    for (size_t i = 0; i < n; ++i) base[i] = int32_t(i);
    auto lca = [&](int32_t a, int32_t b) {
        ++lcaClock;
        for (;;) {
            a = base[size_t(a)];
            lcaMark[size_t(a)] = lcaClock;
            if (mate[size_t(a)] < 0) break;
            a = par[size_t(mate[size_t(a)])];
        }
        for (;;) {
            b = base[size_t(b)];
            if (lcaMark[size_t(b)] == lcaClock) return b;
            b = par[size_t(mate[size_t(b)])];
        }
    };
    auto markPath = [&](int32_t v, int32_t b, int32_t child) {
        while (base[size_t(v)] != b) {
            bl[size_t(base[size_t(v)])] = blClock;
            bl[size_t(base[size_t(mate[size_t(v)])])] = blClock;
            par[size_t(v)] = child;
            child = mate[size_t(v)];
            v = par[size_t(mate[size_t(v)])];
        }
    };
    auto findPath = [&](int32_t root) -> int32_t {
        for (int32_t v : tree) {
            used[size_t(v)] = 0;
            par[size_t(v)] = -1;
            base[size_t(v)] = v;
        }
        tree.clear();
        queue.clear();
        auto touch = [&](int32_t v) {
            if (stamp[size_t(v)] != root + 1) {
                stamp[size_t(v)] = root + 1;
                tree.push_back(v);
            }
        };
        touch(root);
        used[size_t(root)] = 1;
        queue.push_back(root);
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            if (tree.size() > nodeCap) return -1;
            const int32_t v = queue[qi];
            for (int32_t to : g[size_t(v)]) {
                touch(to);
                if (base[size_t(v)] == base[size_t(to)] || mate[size_t(v)] == to) continue;
                if (to == root || (mate[size_t(to)] >= 0 && par[size_t(mate[size_t(to)])] >= 0)) {
                    const int32_t cur = lca(v, to);
                    ++blClock;
                    markPath(v, cur, to);
                    markPath(to, cur, v);
                    for (int32_t i : std::vector<int32_t>(tree)) {
                        if (bl[size_t(base[size_t(i)])] == blClock) {
                            base[size_t(i)] = cur;
                            if (!used[size_t(i)]) {
                                used[size_t(i)] = 1;
                                queue.push_back(i);
                            }
                        }
                    }
                } else if (par[size_t(to)] < 0) {
                    par[size_t(to)] = v;
                    if (mate[size_t(to)] < 0) return to;
                    const int32_t m = mate[size_t(to)];
                    touch(m);
                    used[size_t(m)] = 1;
                    queue.push_back(m);
                }
            }
        }
        return -1;
    };
    size_t added = 0;
    for (size_t r = 0; r < n; ++r) {
        if (mate[r] >= 0 || g[r].empty()) continue;
        int32_t v = findPath(int32_t(r));
        if (v < 0) continue;
        while (v >= 0) {
            const int32_t pv = par[size_t(v)], ppv = mate[size_t(pv)];
            mate[size_t(v)] = pv;
            mate[size_t(pv)] = v;
            v = ppv;
        }
        ++added;
    }
    return added;
}

J fieldRemeshOnce(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir, double forcedEdgeM);

J densityRemeshOnce(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir, double forcedEdgeM) {
    if (o.method == "field") {
        if (o.integerOffsets || !o.tryIntegerOffsets) return fieldRemeshOnce(mesh, o, pictureDir, forcedEdgeM);
        // Extract both ways and keep the integer-offset result only when it is better: fewer irregular points, no
        // more folds, shape within 10% (the tear solve helps some surfaces and not others; this never makes one worse).
        ForgeMesh plainMesh = mesh, intMesh = mesh;
        J plain = fieldRemeshOnce(plainMesh, o, pictureDir, forcedEdgeM);
        DensityRemeshOptions oi = o;
        oi.integerOffsets = true;
        J withInt = fieldRemeshOnce(intMesh, oi, "", forcedEdgeM);
        const bool useInt =
            withInt["after"]["boundary_edges"].get<size_t>() <= plain["after"]["boundary_edges"].get<size_t>() &&
            withInt["irregular_vertex_share"].get<double>() < plain["irregular_vertex_share"].get<double>() &&
            withInt["folded_face_share"].get<double>() <= plain["folded_face_share"].get<double>() + 1e-9 &&
            withInt["mean_deviation_mm"].get<double>() <= 1.1 * plain["mean_deviation_mm"].get<double>() + 0.02;
        J& chosen = useInt ? withInt : plain;
        mesh = useInt ? std::move(intMesh) : std::move(plainMesh);
        chosen["integer_offsets"] = {{"used", useInt},
                                     {"irregular", {plain["irregular_vertex_share"], withInt["irregular_vertex_share"]}},
                                     {"folded", {plain["folded_face_share"], withInt["folded_face_share"]}},
                                     {"mean_deviation_mm", {plain["mean_deviation_mm"], withInt["mean_deviation_mm"]}}};
        return chosen;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (mesh.numFaces() == 0) throw std::invalid_argument("density-remesh requires a non-empty mesh");
    mesh.buildTopology();
    const ForgeMesh src = mesh;
    const TopologySummary before = src.summarizeTopology();
    const SurfaceProjectorBVH srcBvh(src);
    const AttributeLayer* dens = o.densityAttr.empty() ? nullptr : src.findAttribute(AttrDomain::Point, o.densityAttr);
    auto clampD = [&](double d) { return std::clamp(d, o.minDensity, o.maxDensity); };

    // Quad edge where density = 1. With --quads N: each quad covers about L^2 / density of surface.
    double weightedArea = 0.0;
    for (size_t f = 0; f < src.numFaces(); ++f) {
        double fd = 1.0;
        if (dens) {
            fd = 0.0;
            const uint32_t s = src.faceOffsets[f], e = src.faceOffsets[f + 1];
            for (uint32_t c = s; c < e; ++c) fd += clampD(dens->fdata[src.cornerVerts[c]]);
            fd /= double(e - s);
        }
        weightedArea += src.faceArea(uint32_t(f)) * fd;
    }
    double L = o.targetEdgeMm * 0.001;
    if (forcedEdgeM > 0.0) L = forcedEdgeM;
    else if (o.targetQuads > 0) L = std::sqrt(weightedArea / double(o.targetQuads));
    if (L <= 0.0) throw std::invalid_argument("density-remesh: edge size must be > 0");

    // 1. adaptive triangles at twice the quad size
    ForgeMesh tri = src;
    TessimateOptions to;
    const bool splitMethod = o.method == "split";
    if (!splitMethod && o.method != "match") throw std::invalid_argument("density-remesh: --method is match, split or field");
    to.targetEdgeMm = (splitMethod ? 2.0 : 1.0) * L * 1000.0;
    to.densityAttr = o.densityAttr;
    to.minDensity = o.minDensity;
    to.maxDensity = o.maxDensity;
    to.featureAngleDeg = o.featureAngleDeg;
    to.keepGroupBorders = o.keepGroupBorders;
    to.iterations = o.tessimateIterations;
    to.maxErrorMm = o.maxErrorMm > 0.0 ? o.maxErrorMm : 0.0;
    const J triRep = tessimate(tri, to);
    tri.buildTopology();
    const AttributeLayer* fe = tri.findAttribute(AttrDomain::Edge, "feature");
    auto isFeature = [&](size_t e) { return fe && e < fe->idata.size() && fe->idata[e]; };

    // 2. pair triangles into the squarest quads
    std::vector<std::array<int32_t, 2>> edgeFaces(tri.numEdges(), {-1, -1});
    for (size_t f = 0; f < tri.numFaces(); ++f)
        for (uint32_t c = tri.faceOffsets[f]; c < tri.faceOffsets[f + 1]; ++c) {
            auto& ef = edgeFaces[tri.cornerEdges[c]];
            if (ef[0] < 0) ef[0] = int32_t(f);
            else if (ef[1] < 0) ef[1] = int32_t(f);
        }
    auto faceVerts = [&](size_t f) {
        const uint32_t s = tri.faceOffsets[f];
        return std::array<uint32_t, 3>{tri.cornerVerts[s], tri.cornerVerts[s + 1], tri.cornerVerts[s + 2]};
    };
    struct Cand {
        double score;
        uint32_t e;
    };
    // Quad loop for the two triangles of edge (a,b): a -> d -> b -> c, where (a,b,c) runs a->b.
    auto quadOf = [&](uint32_t e, std::array<uint32_t, 4>& q) {
        const auto [f1, f2] = edgeFaces[e];
        const uint32_t a0 = tri.edges[e].v0, b0 = tri.edges[e].v1;
        const auto t1 = faceVerts(size_t(f1)), t2 = faceVerts(size_t(f2));
        uint32_t a = a0, b = b0;
        bool forward = false;
        for (int k = 0; k < 3; ++k)
            if (t1[size_t(k)] == a0 && t1[size_t((k + 1) % 3)] == b0) forward = true;
        if (!forward) std::swap(a, b);
        uint32_t c = 0, d = 0;
        for (uint32_t v : t1)
            if (v != a && v != b) c = v;
        for (uint32_t v : t2)
            if (v != a && v != b) d = v;
        q = {a, d, b, c};
        return forward ? std::pair<int32_t, int32_t>{f1, f2} : std::pair<int32_t, int32_t>{f1, f2};
    };
    auto quadScore = [&](const std::array<uint32_t, 4>& q) {
        double worst = 0.0;
        for (int k = 0; k < 4; ++k) {
            const Vec3 p = tri.positions[q[size_t(k)]], nx = tri.positions[q[size_t((k + 1) % 4)]], pv = tri.positions[q[size_t((k + 3) % 4)]];
            worst = std::max(worst, std::abs(cornerAngle(p, nx, pv) * 180.0 / M_PI - 90.0));
        }
        return worst;
    };
    std::vector<Cand> cands;
    for (uint32_t e = 0; e < tri.numEdges(); ++e) {
        const auto [f1, f2] = edgeFaces[e];
        if (f1 < 0 || f2 < 0 || tri.edges[e].valence != 2 || isFeature(e)) continue;
        if (tri.faceDegree(uint32_t(f1)) != 3 || tri.faceDegree(uint32_t(f2)) != 3) continue;
        const Vec3 n1 = tri.faceNormal(uint32_t(f1)), n2 = tri.faceNormal(uint32_t(f2));
        if (vDot(n1, n2) < std::cos(40.0 * M_PI / 180.0)) continue;
        std::array<uint32_t, 4> q;
        quadOf(e, q);
        if (q[1] == q[3]) continue; // both triangles share their third point (a fold): no quad there
        const double sc = quadScore(q);
        if (sc < 55.0) cands.push_back({sc, e});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });
    std::vector<int32_t> pairEdge(tri.numFaces(), -1);
    size_t paired = 0;
    for (const auto& cd : cands) {
        const auto [f1, f2] = edgeFaces[cd.e];
        if (pairEdge[size_t(f1)] >= 0 || pairEdge[size_t(f2)] >= 0) continue;
        pairEdge[size_t(f1)] = pairEdge[size_t(f2)] = int32_t(cd.e);
        ++paired;
    }

    size_t augmented = 0, acrossKept = 0;
    if (!splitMethod) {
        // Edmonds augmenting paths: first over good, unkept edges; then over any shared edge.
        std::vector<int32_t> mate(tri.numFaces(), -1);
        for (size_t f = 0; f < tri.numFaces(); ++f)
            if (pairEdge[f] >= 0) {
                const auto [f1, f2] = edgeFaces[size_t(pairEdge[f])];
                mate[size_t(f1)] = f2;
                mate[size_t(f2)] = f1;
            }
        for (int tier = 0; tier < 2; ++tier) {
            std::vector<std::vector<int32_t>> g(tri.numFaces());
            for (uint32_t e = 0; e < tri.numEdges(); ++e) {
                const auto [f1, f2] = edgeFaces[e];
                if (f1 < 0 || f2 < 0 || tri.edges[e].valence != 2) continue;
                if (tri.faceDegree(uint32_t(f1)) != 3 || tri.faceDegree(uint32_t(f2)) != 3) continue;
                std::array<uint32_t, 4> qv;
                quadOf(e, qv);
                if (qv[1] == qv[3]) continue;
                if (tier == 0 && (isFeature(e) || quadScore(qv) > 80.0)) continue;
                g[size_t(f1)].push_back(f2);
                g[size_t(f2)].push_back(f1);
            }
            augmented += augmentMatching(g, mate);
        }
        std::fill(pairEdge.begin(), pairEdge.end(), -1);
        paired = 0;
        for (size_t f = 0; f < tri.numFaces(); ++f) {
            const int32_t m = mate[f];
            if (m < 0 || size_t(m) < f) continue;
            // shared edge of f and m
            int32_t shared = -1;
            for (uint32_t c = tri.faceOffsets[f]; c < tri.faceOffsets[f + 1]; ++c) {
                const uint32_t e = tri.cornerEdges[c];
                if ((edgeFaces[e][0] == int32_t(f) && edgeFaces[e][1] == m) || (edgeFaces[e][1] == int32_t(f) && edgeFaces[e][0] == m)) shared = int32_t(e);
            }
            if (shared < 0) continue;
            pairEdge[f] = pairEdge[size_t(m)] = shared;
            if (isFeature(size_t(shared))) ++acrossKept;
            ++paired;
        }
    }

    // 3. split every face so everything is a quad
    ForgeMesh q;
    q.name = src.name;
    q.positions = tri.positions;
    const std::vector<Vec3> triNrm = tri.computePointNormals();
    std::vector<int32_t> edgeMid(tri.numEdges(), -1);
    std::unordered_set<uint64_t> qFeature;
    auto mid = [&](uint32_t a, uint32_t b) {
        const int32_t e = tri.findEdge(a, b);
        if (e < 0) throw std::logic_error("density-remesh: missing edge");
        if (edgeMid[size_t(e)] < 0) {
            const Vec3 m = vScale(vAdd(tri.positions[a], tri.positions[b]), 0.5);
            edgeMid[size_t(e)] = int32_t(q.appendPoint(srcBvh.closestAligned(m, vUnit(vAdd(triNrm[a], triNrm[b]))).point));
            if (isFeature(size_t(e))) {
                qFeature.insert(ekey(a, uint32_t(edgeMid[size_t(e)])));
                qFeature.insert(ekey(b, uint32_t(edgeMid[size_t(e)])));
            }
        }
        return uint32_t(edgeMid[size_t(e)]);
    };
    auto centre = [&](std::initializer_list<uint32_t> vs) {
        Vec3 c{}, nn{};
        for (uint32_t v : vs) {
            c = vAdd(c, tri.positions[v]);
            nn = vAdd(nn, triNrm[v]);
        }
        return q.appendPoint(srcBvh.closestAligned(vScale(c, 1.0 / double(vs.size())), vUnit(nn)).point);
    };
    std::vector<int32_t> qFromTri;
    std::vector<uint8_t> done(tri.numFaces(), 0);
    size_t leftoverTris = 0, borderSplits = 0;
    if (!splitMethod) {
        for (size_t e = 0; e < tri.numEdges(); ++e)
            if (isFeature(e)) qFeature.insert(ekey(tri.edges[e].v0, tri.edges[e].v1));
        for (size_t f = 0; f < tri.numFaces(); ++f) {
            if (done[f]) continue;
            if (pairEdge[f] >= 0) {
                std::array<uint32_t, 4> qv;
                quadOf(uint32_t(pairEdge[f]), qv);
                const auto [f1, f2] = edgeFaces[size_t(pairEdge[f])];
                done[size_t(f1)] = done[size_t(f2)] = 1;
                if (qv[1] == qv[3]) { // safety: never write a quad that uses a point twice
                    q.appendFace({faceVerts(size_t(f1))[0], faceVerts(size_t(f1))[1], faceVerts(size_t(f1))[2]});
                    q.appendFace({faceVerts(size_t(f2))[0], faceVerts(size_t(f2))[1], faceVerts(size_t(f2))[2]});
                    qFromTri.push_back(f1);
                    qFromTri.push_back(f2);
                    leftoverTris += 2;
                    continue;
                }
                qFeature.erase(ekey(tri.edges[size_t(pairEdge[f])].v0, tri.edges[size_t(pairEdge[f])].v1)); // now a diagonal
                q.appendFace({qv[0], qv[1], qv[2], qv[3]});
                qFromTri.push_back(int32_t(f));
                continue;
            }
            done[f] = 1;
            const auto t = faceVerts(f);
            int bk = -1; // a border edge to split turns the triangle into a quad
            for (int k = 0; k < 3; ++k) {
                const int32_t e = tri.findEdge(t[size_t(k)], t[size_t((k + 1) % 3)]);
                if (e >= 0 && tri.edges[size_t(e)].valence == 1) bk = k;
            }
            if (bk >= 0) {
                const uint32_t x = t[size_t(bk)], y = t[size_t((bk + 1) % 3)], z = t[size_t((bk + 2) % 3)];
                const uint32_t m = mid(x, y);
                q.appendFace({x, m, y, z});
                qFromTri.push_back(int32_t(f));
                ++borderSplits;
            } else {
                q.appendFace({t[0], t[1], t[2]});
                qFromTri.push_back(int32_t(f));
                ++leftoverTris;
            }
        }
    }
    for (size_t f = 0; f < tri.numFaces(); ++f) {
        if (done[f]) continue;
        if (pairEdge[f] >= 0) {
            std::array<uint32_t, 4> qv;
            quadOf(uint32_t(pairEdge[f]), qv);
            const auto [f1, f2] = edgeFaces[size_t(pairEdge[f])];
            done[size_t(f1)] = done[size_t(f2)] = 1;
            const uint32_t a = qv[0], d = qv[1], b = qv[2], c = qv[3];
            const uint32_t mad = mid(a, d), mdb = mid(d, b), mbc = mid(b, c), mca = mid(c, a);
            const uint32_t ctr = centre({a, d, b, c});
            for (const auto& face : {std::array<uint32_t, 4>{a, mad, ctr, mca}, std::array<uint32_t, 4>{mad, d, mdb, ctr},
                                     std::array<uint32_t, 4>{ctr, mdb, b, mbc}, std::array<uint32_t, 4>{mca, ctr, mbc, c}}) {
                q.appendFace({face[0], face[1], face[2], face[3]});
                qFromTri.push_back(int32_t(f));
            }
        } else {
            done[f] = 1;
            ++leftoverTris;
            const auto t = faceVerts(f);
            const uint32_t x = t[0], y = t[1], z = t[2];
            const uint32_t mxy = mid(x, y), myz = mid(y, z), mzx = mid(z, x);
            const uint32_t ctr = centre({x, y, z});
            for (const auto& face : {std::array<uint32_t, 4>{x, mxy, ctr, mzx}, std::array<uint32_t, 4>{mxy, y, myz, ctr},
                                     std::array<uint32_t, 4>{ctr, myz, z, mzx}}) {
                q.appendFace({face[0], face[1], face[2], face[3]});
                qFromTri.push_back(int32_t(f));
            }
        }
    }
    q.attributes.clear();
    q.buildTopology();

    // 4. relax along the surface; points on kept edges slide along them, corners stay
    for (int it = 0; it < o.relaxIterations; ++it) {
        const auto nrm = q.computePointNormals();
        std::vector<Vec3> next = q.positions;
        parallelFor(q.numPoints(), [&](size_t i) {
            if (q.pointEdges[i].empty()) return;
            std::vector<uint32_t> fn;
            bool boundary = false;
            for (uint32_t e : q.pointEdges[i]) {
                const uint32_t j = q.edges[e].v0 == i ? q.edges[e].v1 : q.edges[e].v0;
                if (q.edges[e].valence != 2) boundary = true;
                if (qFeature.count(ekey(uint32_t(i), j))) fn.push_back(j);
            }
            const Vec3 p = q.positions[i];
            Vec3 target;
            if (fn.empty() && !boundary) {
                Vec3 avg{};
                for (uint32_t e : q.pointEdges[i]) avg = vAdd(avg, q.positions[q.edges[e].v0 == i ? q.edges[e].v1 : q.edges[e].v0]);
                avg = vScale(avg, 1.0 / double(q.pointEdges[i].size()));
                const Vec3 dlt = vSub(avg, p);
                target = vAdd(p, vSub(dlt, vScale(nrm[i], vDot(dlt, nrm[i]))));
            } else if (fn.size() == 2) {
                const Vec3 m = vScale(vAdd(q.positions[fn[0]], q.positions[fn[1]]), 0.5);
                const Vec3 dir = vUnit(vSub(q.positions[fn[1]], q.positions[fn[0]]));
                target = vAdd(p, vScale(dir, 0.5 * vDot(vSub(m, p), dir)));
            } else {
                return; // corner or open border without a kept chain: stay
            }
            next[i] = srcBvh.closestAligned(vAdd(p, vScale(vSub(target, p), 0.6)), nrm[i]).point;
        });
        q.positions = std::move(next);
    }

    // Attributes: points from the original surface, faces from the triangle they came from.
    {
        const std::vector<int32_t> noOrig(q.numPoints(), -1), noFace(q.numFaces(), -1);
        transferAttributes(src, srcBvh, q, noOrig, noFace);
        for (const auto& [key, a] : tri.attributes) {
            if (a.domain != AttrDomain::Face) continue;
            AttributeLayer& d = q.ensureAttribute(AttrDomain::Face, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t f = 0; f < q.numFaces(); ++f) {
                const size_t sf = size_t(qFromTri[f]);
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) d.fdata[f * size_t(comps) + size_t(c)] = a.fdata[sf * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) d.idata[f] = a.idata[sf];
                if (!a.sdata.empty()) d.sdata[f] = a.sdata[sf];
            }
        }
        AttributeLayer& qfe = q.ensureAttribute(AttrDomain::Edge, "feature", AttrType::Bool);
        for (size_t e = 0; e < q.numEdges(); ++e) qfe.idata[e] = qFeature.count(ekey(q.edges[e].v0, q.edges[e].v1)) ? 1 : 0;
    }

    // Measure.
    const TopologySummary after = q.summarizeTopology();
    size_t interior = 0, irregular = 0;
    for (size_t i = 0; i < q.numPoints(); ++i) {
        bool boundary = false;
        for (uint32_t e : q.pointEdges[i]) boundary = boundary || q.edges[e].valence != 2;
        if (boundary || q.pointEdges[i].empty()) continue;
        ++interior;
        if (q.pointEdges[i].size() != 4) ++irregular;
    }
    std::vector<double> angDev;
    for (size_t f = 0; f < q.numFaces(); ++f) {
        if (q.faceDegree(uint32_t(f)) != 4) continue;
        const uint32_t s = q.faceOffsets[f];
        for (int k = 0; k < 4; ++k) {
            const Vec3 p = q.positions[q.cornerVerts[s + uint32_t(k)]];
            const Vec3 nx = q.positions[q.cornerVerts[s + uint32_t((k + 1) % 4)]], pv = q.positions[q.cornerVerts[s + uint32_t((k + 3) % 4)]];
            angDev.push_back(std::abs(cornerAngle(p, nx, pv) * 180.0 / M_PI - 90.0));
        }
    }
    std::vector<double> ratio;
    {
        std::vector<double> Lp(q.numPoints(), L);
        if (dens)
            parallelFor(q.numPoints(), [&](size_t i) {
                const auto hit = srcBvh.closest(q.positions[i]);
                const auto& tr = srcBvh.tris[hit.triIdx];
                const double d = hit.bary[0] * dens->fdata[tr.v0] + hit.bary[1] * dens->fdata[tr.v1] + hit.bary[2] * dens->fdata[tr.v2];
                Lp[i] = L / std::sqrt(clampD(d));
            });
        for (const auto& e : q.edges) ratio.push_back(vLen(vSub(q.positions[e.v0], q.positions[e.v1])) / (0.5 * (Lp[e.v0] + Lp[e.v1])));
    }
    std::vector<double> dev(q.numPoints());
    parallelFor(q.numPoints(), [&](size_t i) { dev[i] = std::sqrt(srcBvh.closest(q.positions[i]).dist2) * 1000.0; });
    {
        const SurfaceProjectorBVH qBvh(q);
        std::vector<double> back(src.numPoints());
        parallelFor(src.numPoints(), [&](size_t i) { back[i] = std::sqrt(qBvh.closest(src.positions[i]).dist2) * 1000.0; });
        dev.insert(dev.end(), back.begin(), back.end());
    }
    const double maxDev = dev.empty() ? 0.0 : *std::max_element(dev.begin(), dev.end());
    const double meanDev = dev.empty() ? 0.0 : std::accumulate(dev.begin(), dev.end(), 0.0) / double(dev.size());
    const double folded = foldedFaceShare(q, srcBvh);
    const double irregularShare = interior ? double(irregular) / double(interior) : 0.0;
    const double quadShare = after.faces ? double(after.quads) / double(after.faces) : 0.0;
    q.modified = true;
    mesh = std::move(q);
    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(src, (std::filesystem::path(pictureDir) / "before-density-remesh.png").string());
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-density-remesh.png").string());
    }
    const double p50 = percentile(ratio, 0.5);
    const bool ok = after.faces > 0 && quadShare >= (splitMethod ? 0.999 : 0.995) && p50 > 0.75 && p50 < 1.3 && folded < 0.005;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    J rep = {
        {"schema", "forge.density-remesh/1"},
        {"ok", ok},
        {"quad_edge_mm", r3(L * 1000.0)},
        {"target_quads", o.targetQuads},
        {"quads", after.quads},
        {"quad_count_vs_target", o.targetQuads > 0 ? r3(double(after.quads) / double(o.targetQuads)) : 0.0},
        {"density_attribute", dens ? o.densityAttr : std::string()},
        {"quad_share", r3(quadShare)},
        {"irregular_vertex_share", r3(irregularShare)},
        {"folded_face_share", std::round(folded * 1e5) / 1e5},
        {"corner_angle_off_90_deg", {{"median", r3(percentile(angDev, 0.5))}, {"p90", r3(percentile(angDev, 0.9))}}},
        {"edge_length_vs_target", {{"p10", r3(percentile(ratio, 0.1))}, {"median", r3(p50)}, {"p90", r3(percentile(ratio, 0.9))}}},
        {"paired_triangles_share", tri.numFaces() ? r3(2.0 * double(paired) / double(tri.numFaces())) : 0.0},
        {"leftover_triangles", leftoverTris},
        {"method", splitMethod ? "split" : "match"},
        {"augmented_pairs", augmented},
        {"pairs_across_kept_edges", acrossKept},
        {"border_splits", borderSplits},
        {"kept_edge_count", qFeature.size()},
        {"max_deviation_mm", r3(maxDev)},
        {"mean_deviation_mm", r3(meanDev)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"source_warnings", sourceWarnings(before)},
        {"triangle_stage", {{"faces", triRep["after"]["faces"]}, {"min_angle_deg", triRep["min_angle_deg"]}}},
        {"seconds", r3(secs)},
        {"next_actions", J::array({"subdivide --smooth", "layer-rig", "unwrap"})},
    };
    rep["hint"] = folded >= 0.005 ? "Some faces fold against the original surface: details are finer than the quads. Lower --edge-mm or raise density there."
                : !ok ? "Not all quads or edge sizes off target; check the density range and the kept-edge count."
                      : (irregularShare > 0.3 ? "All quads at the size asked for. Many irregular vertices: fine for sculpting and baking, "
                                                "check deformation at joints before rigging."
                                              : "All quads at the size asked for, with kept edges as loops.");
    return rep;
}

J densityRemeshCounted(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir);

// `auto`: run field and match, keep field (cleaner edge flow) unless it folds more or loses clearly more shape.
J densityRemeshAuto(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir) {
    DensityRemeshOptions of = o, om = o;
    of.method = "field";
    om.method = "match";
    ForgeMesh mf = mesh, mm = mesh;
    J rf = densityRemeshCounted(mf, of, pictureDir);
    J rm = densityRemeshCounted(mm, om, pictureDir);
    const double ff = rf["folded_face_share"].get<double>(), fm = rm["folded_face_share"].get<double>();
    const double df = rf["mean_deviation_mm"].get<double>(), dm = rm["mean_deviation_mm"].get<double>();
    // Folds are visible damage, average shape loss is resolution: when the fold shares differ clearly, the one that
    // folds less wins unless it loses far more shape; otherwise field wins unless it loses clearly more shape.
    const bool foldsDiffer = std::abs(ff - fm) > 0.01;
    // A result that introduces non-manifold edges or opens holes the source did not have loses outright.
    const size_t srcOpen = rf["before"]["boundary_edges"].get<size_t>();
    const bool fieldNm = rf["after"]["non_manifold_edges"].get<size_t>() > 0;
    const bool matchNm = rm["after"]["non_manifold_edges"].get<size_t>() > 0;
    const bool fieldHoles = rf["after"]["boundary_edges"].get<size_t>() > srcOpen;
    const bool matchHoles = rm["after"]["boundary_edges"].get<size_t>() > srcOpen;
    bool useField;
    if (fieldNm != matchNm) useField = !fieldNm;
    else if (fieldHoles != matchHoles) useField = !fieldHoles;
    else if (foldsDiffer) useField = ff < fm ? df <= 3.0 * dm + 0.5 : !(dm <= 3.0 * df + 0.5);
    else useField = df <= 1.5 * dm + 0.2;
    const bool foldOk = !foldsDiffer || ff < fm;
    J chosen = useField ? rf : rm;
    mesh = useField ? std::move(mf) : std::move(mm);
    chosen["method"] = std::string("auto:") + (useField ? "field" : "match");
    chosen["auto_choice"] = {
        {"field", {{"irregular_vertex_share", rf["irregular_vertex_share"]}, {"folded_face_share", ff}, {"mean_deviation_mm", df}, {"non_manifold_edges", rf["after"]["non_manifold_edges"]}}},
        {"match", {{"irregular_vertex_share", rm["irregular_vertex_share"]}, {"folded_face_share", fm}, {"mean_deviation_mm", dm}, {"non_manifold_edges", rm["after"]["non_manifold_edges"]}}},
        {"why", fieldNm != matchNm ? std::string(useField ? "field" : "match") + ": the other one produced non-manifold edges"
                : fieldHoles != matchHoles ? std::string(useField ? "field" : "match") + ": the other one opened holes the source does not have"
                : useField ? (foldsDiffer ? "field: folds fewer faces (" + std::to_string(ff) + " vs " + std::to_string(fm) + ") with cleaner edge flow"
                                        : std::string("field: cleaner edge flow with no more folding and similar shape"))
                : !foldOk ? "match: field folded more faces (" + std::to_string(ff) + " vs " + std::to_string(fm) + ")"
                          : "match: field lost more shape (mean " + std::to_string(df) + " mm vs " + std::to_string(dm) + " mm); "
                            "for a rig or level base, --method field and put the detail back with levels + project"}};
    return chosen;
}

namespace {
// Keep the x >= 0 side of a mesh; faces crossing x = 0 are clipped (new points on the plane, shared between faces).
ForgeMesh keepPositiveX(const ForgeMesh& m) {
    ForgeMesh out = m; // keep attributes layout; rebuild faces
    out.faceOffsets = {0};
    out.cornerVerts.clear();
    for (auto& [k, a] : out.attributes)
        if (a.domain != AttrDomain::Point) a.resize(0);
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> cut;
    const double eps = 1e-9;
    auto onPlane = [&](uint32_t a, uint32_t b) {
        const auto key = std::minmax(a, b);
        auto it = cut.find(key);
        if (it != cut.end()) return it->second;
        const double xa = out.positions[a].x, xb = out.positions[b].x;
        const double t = xa / (xa - xb);
        const uint32_t v = out.appendInterpolatedPoint({{a, 1.0 - t}, {b, t}});
        out.positions[v].x = 0.0;
        cut.emplace(key, v);
        return v;
    };
    std::vector<int32_t> keptFrom;
    for (size_t f = 0; f < m.numFaces(); ++f) {
        std::vector<uint32_t> poly(m.cornerVerts.begin() + m.faceOffsets[f], m.cornerVerts.begin() + m.faceOffsets[f + 1]);
        std::vector<uint32_t> clipped;
        for (size_t k = 0; k < poly.size(); ++k) {
            const uint32_t a = poly[k], b = poly[(k + 1) % poly.size()];
            const bool ina = m.positions[a].x >= -eps, inb = m.positions[b].x >= -eps;
            if (ina) clipped.push_back(a);
            if (ina != inb && std::abs(m.positions[a].x) > eps && std::abs(m.positions[b].x) > eps) clipped.push_back(onPlane(a, b));
        }
        if (clipped.size() < 3) continue;
        out.faceOffsets.push_back(out.faceOffsets.back() + uint32_t(clipped.size()));
        out.cornerVerts.insert(out.cornerVerts.end(), clipped.begin(), clipped.end());
        keptFrom.push_back(int32_t(f));
    }
    for (auto& [k, a] : out.attributes) { // face attributes follow the faces kept
        if (a.domain != AttrDomain::Face) continue;
        const AttributeLayer& src = m.attributes.at(k);
        const int comps = std::max(1, attrComponents(a.type));
        a.resize(keptFrom.size());
        for (size_t f = 0; f < keptFrom.size(); ++f) {
            const size_t s0 = size_t(keptFrom[f]);
            for (int c = 0; c < comps; ++c)
                if (!src.fdata.empty()) a.fdata[f * size_t(comps) + size_t(c)] = src.fdata[s0 * size_t(comps) + size_t(c)];
            if (!src.idata.empty()) a.idata[f] = src.idata[s0];
            if (!src.sdata.empty()) a.sdata[f] = src.sdata[s0];
        }
    }
    for (auto it = out.attributes.begin(); it != out.attributes.end();) // edge / corner data does not survive the cut
        it = (it->second.domain == AttrDomain::Edge || it->second.domain == AttrDomain::Corner) ? out.attributes.erase(it) : std::next(it);
    // drop points no face uses (the -x side)
    std::vector<int32_t> remap(out.numPoints(), -1);
    ForgeMesh c;
    c.name = out.name;
    for (uint32_t v : out.cornerVerts)
        if (remap[v] < 0) remap[v] = int32_t(c.appendPoint(out.positions[v]));
    std::vector<uint32_t> order(c.numPoints());
    for (size_t v = 0; v < remap.size(); ++v)
        if (remap[v] >= 0) order[size_t(remap[v])] = uint32_t(v);
    if (!out.skinJoints.empty())
        for (uint32_t v : order) {
            c.skinJoints.push_back(out.skinJoints[v]);
            c.skinWeights.push_back(out.skinWeights[v]);
        }
    for (const auto& [k, a] : out.attributes) {
        if (a.domain == AttrDomain::Face) {
            c.attributes[k] = a;
            continue;
        }
        AttributeLayer& d = c.ensureAttribute(AttrDomain::Point, a.name, a.type);
        const int comps = std::max(1, attrComponents(a.type));
        for (size_t i = 0; i < order.size(); ++i) {
            for (int q = 0; q < comps; ++q)
                if (!a.fdata.empty()) d.fdata[i * size_t(comps) + size_t(q)] = a.fdata[order[i] * size_t(comps) + size_t(q)];
            if (!a.idata.empty()) d.idata[i] = a.idata[order[i]];
            if (!a.sdata.empty()) d.sdata[i] = a.sdata[order[i]];
        }
    }
    c.faceOffsets = out.faceOffsets;
    for (uint32_t v : out.cornerVerts) c.cornerVerts.push_back(uint32_t(remap[v]));
    c.buildTopology();
    return c;
}
} // namespace

J densityRemeshPlain(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir) {
    const bool hadNormals = mesh.hasAttribute(AttrDomain::Point, "normal");
    J r = o.method == "auto" ? densityRemeshAuto(mesh, o, pictureDir) : densityRemeshCounted(mesh, o, pictureDir);
    r["faces_rewound"] = remesh::orientFacesConsistently(mesh); // every face agrees with its neighbours, outward
    if (o.sourceShading && hadNormals && mesh.hasAttribute(AttrDomain::Point, "normal")) {
        auto& lock = mesh.ensureAttribute(AttrDomain::Point, "custom_normals_locked", AttrType::Bool);
        std::fill(lock.idata.begin(), lock.idata.end(), 1);
        r["source_shading"] = true;
    } else {
        mesh.attributes.erase(ForgeMesh::attrKey(AttrDomain::Point, "custom_normals_locked"));
        r["source_shading"] = false;
    }
    return r;
}

J densityRemesh(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir) {
    if (o.symmetry.empty()) return densityRemeshPlain(mesh, o, pictureDir);
    if (o.symmetry != "x") throw std::invalid_argument("density-remesh --symmetry: only x (mirror across x = 0) for now");
    mesh.buildTopology();
    const ForgeMesh full = mesh;
    const SurfaceProjectorBVH fullBvh(full);
    // How symmetric is the source? mirrored points measured against the source surface.
    double asym = 0.0;
    {
        std::vector<double> d(full.numPoints());
        parallelFor(full.numPoints(), [&](size_t i) {
            const Vec3 p = full.positions[i];
            d[i] = std::sqrt(fullBvh.closest({-p.x, p.y, p.z}).dist2) * 1000.0;
        });
        for (double v : d) asym = std::max(asym, v);
    }
    ForgeMesh half = keepPositiveX(full);
    if (half.numFaces() == 0) throw std::invalid_argument("density-remesh --symmetry x: nothing on the +x side");
    DensityRemeshOptions oh = o;
    oh.symmetry.clear();
    if (oh.targetQuads > 0) oh.targetQuads = std::max(1, oh.targetQuads / 2);
    J rep = densityRemeshPlain(half, oh, "");
    half.buildTopology();
    // snap the cut border onto the plane, then mirror and weld along it
    const double L = rep.value("quad_edge_mm", o.targetEdgeMm) * 0.001;
    // whole border loops that lie along the plane (mean |x| small) are the cut: every point of such a loop snaps
    std::vector<uint8_t> onPlane(half.numPoints(), 0);
    {
        std::vector<std::vector<uint32_t>> bnb(half.numPoints());
        for (const auto& e : half.edges)
            if (e.valence == 1) {
                bnb[e.v0].push_back(e.v1);
                bnb[e.v1].push_back(e.v0);
            }
        std::vector<uint8_t> seen(half.numPoints(), 0);
        for (uint32_t s0 = 0; s0 < half.numPoints(); ++s0) {
            if (seen[s0] || bnb[s0].empty()) continue;
            std::vector<uint32_t> comp, stack = {s0};
            seen[s0] = 1;
            while (!stack.empty()) {
                const uint32_t v = stack.back();
                stack.pop_back();
                comp.push_back(v);
                for (uint32_t u : bnb[v])
                    if (!seen[u]) {
                        seen[u] = 1;
                        stack.push_back(u);
                    }
            }
            double meanX = 0.0;
            for (uint32_t v : comp) meanX += std::abs(half.positions[v].x);
            meanX /= double(comp.size());
            if (meanX < 0.3 * L)
                for (uint32_t v : comp) onPlane[v] = 1;
        }
    }
    for (size_t v = 0; v < half.numPoints(); ++v)
        if (onPlane[v]) half.positions[v].x = 0.0;
    ForgeMesh out;
    out.name = full.name;
    out.positions = half.positions;
    std::vector<uint32_t> mirrorOf(half.numPoints());
    for (size_t v = 0; v < half.numPoints(); ++v) {
        if (onPlane[v]) {
            mirrorOf[v] = uint32_t(v);
        } else {
            const Vec3 p = half.positions[v];
            mirrorOf[v] = out.appendPoint({-p.x, p.y, p.z});
        }
    }
    for (size_t f = 0; f < half.numFaces(); ++f) {
        std::vector<uint32_t> poly(half.cornerVerts.begin() + half.faceOffsets[f], half.cornerVerts.begin() + half.faceOffsets[f + 1]);
        out.appendFace(poly);
        std::vector<uint32_t> m;
        for (auto it = poly.rbegin(); it != poly.rend(); ++it) m.push_back(mirrorOf[*it]);
        out.appendFace(m);
    }
    out.attributes.clear();
    out.buildTopology();
    {
        std::vector<int32_t> noOrig(out.numPoints(), -1), faceSrc(out.numFaces(), -1);
        parallelFor(out.numFaces(), [&](size_t f) { faceSrc[f] = int32_t(fullBvh.tris[fullBvh.closest(out.faceCentroid(uint32_t(f))).triIdx].face); });
        transferAttributes(full, fullBvh, out, noOrig, faceSrc); // both sides read their own side of the source (skin too)
    }
    double mirrorErr = 0.0; // exact by construction; measured anyway
    for (size_t v = 0; v < half.numPoints(); ++v) {
        const Vec3 a = out.positions[v], b = out.positions[mirrorOf[v]];
        mirrorErr = std::max(mirrorErr, std::abs(a.x + b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z));
    }
    const TopologySummary after = out.summarizeTopology();
    out.modified = true;
    mesh = std::move(out);
    rep["symmetry"] = {{"axis", "x"},
                       {"mirror_error_mm", r3(mirrorErr * 1000.0)},
                       {"points_on_plane", std::count(onPlane.begin(), onPlane.end(), 1)},
                       {"source_asymmetry_max_mm", r3(asym)},
                       {"note", asym > 2.0 * L * 1000.0 * 0.25 ? "the source is not symmetric; the result follows its +x side"
                                                            : "the source is symmetric"}};
    rep["quads"] = after.quads;
    rep["after"] = after.toJson();
    rep["quad_share"] = after.faces ? r3(double(after.quads) / double(after.faces)) : 0.0;
    if (o.targetQuads > 0) rep["quad_count_vs_target"] = r3(double(after.quads) / double(o.targetQuads));
    if (!pictureDir.empty()) renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-density-remesh.png").string());
    return rep;
}

J densityRemeshCounted(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir) {
    if (o.targetQuads <= 0) return densityRemeshOnce(mesh, o, pictureDir, 0.0);
    // ZRemesher-style count: run once, rescale the edge by the miss, run again (at most twice more).
    ForgeMesh trial = mesh;
    J rep = densityRemeshOnce(trial, o, "", 0.0);
    double L = rep["quad_edge_mm"].get<double>() * 0.001;
    int passes = 1;
    for (; passes < 3; ++passes) {
        const double ratio = double(rep["quads"].get<size_t>()) / double(o.targetQuads);
        if (std::abs(ratio - 1.0) <= 0.05) break;
        L *= std::sqrt(ratio);
        trial = mesh;
        rep = densityRemeshOnce(trial, o, "", L);
    }
    if (!pictureDir.empty()) { // redo the last pass with pictures (same input, same result)
        trial = mesh;
        rep = densityRemeshOnce(trial, o, pictureDir, L);
    }
    mesh = std::move(trial);
    rep["count_passes"] = passes;
    return rep;
}

} // namespace forge::blender
