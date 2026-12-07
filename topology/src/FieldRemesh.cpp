// Field-aligned quad remeshing (density-remesh --method field), after Jakob, Tarini, Panozzo, Sorkine-Hornung (2015)
// "Instant Field-Aligned Meshes": a smooth 4-RoSy direction field and a position field that snaps every point of a
// dense triangle mesh to a lattice following that field; points on the same lattice spot become one output point,
// points one lattice step apart are joined, faces are traced around them. Clean-room from the paper; the lattice
// spacing follows the density field (our addition), and kept edges and guide curves fix the directions.
#include "RemeshCommon.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/Tessimate.hpp"
#include <chrono>
#include <map>
#include <queue>
#include <tuple>
#include <filesystem>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {

using namespace remesh;
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
constexpr std::pair<uint32_t, uint32_t> edgeKey(uint32_t a, uint32_t b) {
    return a < b ? std::pair<uint32_t, uint32_t>{a, b} : std::pair<uint32_t, uint32_t>{b, a};
}

struct Pair {
    Vec3 a, b;
};

// 4-RoSy compatibility: the representatives of q0 and q1 (each up to 90-degree turns) that agree best.
Pair compatOrient(Vec3 q0, Vec3 n0, Vec3 q1, Vec3 n1) {
    const Vec3 A[2] = {q0, vCross(n0, q0)}, B[2] = {q1, vCross(n1, q1)};
    double best = -1.0;
    int bi = 0, bj = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const double d = std::abs(vDot(A[i], B[j]));
            if (d > best) {
                best = d;
                bi = i;
                bj = j;
            }
        }
    const double sgn = vDot(A[bi], B[bj]) < 0.0 ? -1.0 : 1.0;
    return {A[bi], vScale(B[bj], sgn)};
}

Vec3 middlePoint(Vec3 p0, Vec3 n0, Vec3 p1, Vec3 n1) {
    const double n0p0 = vDot(n0, p0), n0p1 = vDot(n0, p1), n1p0 = vDot(n1, p0), n1p1 = vDot(n1, p1), n0n1 = vDot(n0, n1);
    const double denom = 1.0 / (1.0 - n0n1 * n0n1 + 1e-4);
    const double l0 = 2.0 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * denom;
    const double l1 = 2.0 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * denom;
    return vSub(vScale(vAdd(p0, p1), 0.5), vScale(vAdd(vScale(n0, l0), vScale(n1, l1)), 0.25));
}

Vec3 latticeFloor(Vec3 o, Vec3 q, Vec3 t, Vec3 p, double s) {
    const Vec3 d = vSub(p, o);
    return vAdd(o, vAdd(vScale(q, std::floor(vDot(q, d) / s) * s), vScale(t, std::floor(vDot(t, d) / s) * s)));
}
Vec3 latticeRound(Vec3 o, Vec3 q, Vec3 t, Vec3 p, double s) {
    const Vec3 d = vSub(p, o);
    return vAdd(o, vAdd(vScale(q, std::round(vDot(q, d) / s) * s), vScale(t, std::round(vDot(t, d) / s) * s)));
}

// Nearest pair of lattice points of i and j around the middle of their tangent planes.
Pair compatPos(Vec3 vi, Vec3 ni, Vec3 qi, Vec3 oi, Vec3 vj, Vec3 nj, Vec3 qj, Vec3 oj, double s) {
    const Pair qc = compatOrient(qi, ni, qj, nj);
    const Vec3 ti = vCross(ni, qc.a), tj = vCross(nj, qc.b);
    const Vec3 mid = middlePoint(vi, ni, vj, nj);
    const Vec3 bi = latticeFloor(oi, qc.a, ti, mid, s), bj = latticeFloor(oj, qc.b, tj, mid, s);
    double best = 1e300;
    Pair out{bi, bj};
    for (int a = 0; a < 4; ++a) {
        const Vec3 pa = vAdd(bi, vAdd(vScale(qc.a, (a & 1) * s), vScale(ti, ((a >> 1) & 1) * s)));
        for (int b = 0; b < 4; ++b) {
            const Vec3 pb = vAdd(bj, vAdd(vScale(qc.b, (b & 1) * s), vScale(tj, ((b >> 1) & 1) * s)));
            const Vec3 d = vSub(pa, pb);
            const double e = vDot(d, d);
            if (e < best) {
                best = e;
                out = {pa, pb};
            }
        }
    }
    return out;
}

// Quarter turns k (0..3) that best carry q1 (in n1's plane) onto q0, after the frames are aligned.
int rosyIndex(Vec3 q0, Vec3 n0, Vec3 q1, Vec3 n1) {
    // rotate n1's frame onto n0 (shortest rotation), then compare
    const Vec3 axis = vCross(n1, n0);
    const double sn = vLen(axis), cs = vDot(n1, n0);
    Vec3 q = q1;
    if (sn > 1e-12) {
        const Vec3 k = vScale(axis, 1.0 / sn);
        q = vAdd(vAdd(vScale(q1, cs), vScale(vCross(k, q1), sn)), vScale(k, vDot(k, q1) * (1.0 - cs)));
    }
    const Vec3 t0 = vCross(n0, q0);
    const double ang = std::atan2(vDot(q, t0), vDot(q, q0));
    return int(std::lround(ang / (M_PI / 2.0))) & 3;
}

struct DSU {
    std::vector<uint32_t> p;
    explicit DSU(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t find(uint32_t x) {
        while (p[x] != x) x = p[x] = p[p[x]];
        return x;
    }
    void unite(uint32_t a, uint32_t b) { p[find(a)] = find(b); }
};

double distToSegment(Vec3 p, Vec3 a, Vec3 b, Vec3* tangent) {
    const Vec3 ab = vSub(b, a);
    const double l2 = vDot(ab, ab);
    const double t = l2 > 0 ? std::clamp(vDot(vSub(p, a), ab) / l2, 0.0, 1.0) : 0.0;
    if (tangent) *tangent = vUnit(ab);
    return vLen(vSub(p, vAdd(a, vScale(ab, t))));
}

// One level of the multi-resolution hierarchy (Jakob et al. 2015, sec. 5): neighbours are paired greedily
// (closest normals first); each pair becomes one coarse point.
struct Level {
    std::vector<Vec3> V, N;
    std::vector<double> S, area;
    std::vector<uint8_t> fixedQ;
    std::vector<Vec3> fixedDir;
    std::vector<std::vector<uint32_t>> nb;
    std::vector<uint32_t> parent; // fine point -> coarse point of the next level
};

Level coarsen(Level& fine) {
    const size_t n = fine.V.size();
    std::vector<std::tuple<double, uint32_t, uint32_t>> cand;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j : fine.nb[i])
            if (i < j) cand.push_back({-vDot(fine.N[i], fine.N[j]), i, j});
    std::sort(cand.begin(), cand.end());
    std::vector<int64_t> mate(n, -1);
    for (const auto& [score, i, j] : cand)
        if (mate[i] < 0 && mate[j] < 0) {
            mate[i] = j;
            mate[j] = i;
        }
    Level c;
    fine.parent.assign(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        if (mate[i] >= 0 && uint32_t(mate[i]) < i) continue;
        const uint32_t id = uint32_t(c.V.size());
        const uint32_t j = mate[i] >= 0 ? uint32_t(mate[i]) : i;
        const double ai = fine.area[i], aj = j != i ? fine.area[j] : 0.0;
        const double w = ai + aj > 0 ? ai / (ai + aj) : 1.0;
        c.V.push_back(vAdd(vScale(fine.V[i], w), vScale(fine.V[j], 1.0 - w)));
        c.N.push_back(vUnit(vAdd(vScale(fine.N[i], ai), vScale(fine.N[j], aj))));
        c.S.push_back(std::min(fine.S[i], fine.S[j]));
        c.area.push_back(ai + aj);
        const bool fx = fine.fixedQ[i] || fine.fixedQ[j];
        c.fixedQ.push_back(fx ? 1 : 0);
        c.fixedDir.push_back(fine.fixedQ[i] ? fine.fixedDir[i] : fine.fixedDir[j]);
        fine.parent[i] = id;
        fine.parent[j] = id;
    }
    c.nb.resize(c.V.size());
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j : fine.nb[i]) {
            const uint32_t a = fine.parent[i], b = fine.parent[j];
            if (a != b) c.nb[a].push_back(b);
        }
    for (auto& l : c.nb) {
        std::sort(l.begin(), l.end());
        l.erase(std::unique(l.begin(), l.end()), l.end());
    }
    return c;
}

void smoothOrientations(const Level& L, std::vector<Vec3>& Q, int iterations) {
    const size_t n = L.V.size();
    for (int it = 0; it < iterations; ++it)
        for (size_t i = 0; i < n; ++i) {
            if (L.fixedQ[i] || L.nb[i].empty()) continue;
            Vec3 q = Q[i];
            double ws = 0.0;
            for (uint32_t j : L.nb[i]) {
                const Pair c = compatOrient(q, L.N[i], Q[j], L.N[j]);
                q = vAdd(vScale(c.a, ws), c.b);
                q = vSub(q, vScale(L.N[i], vDot(L.N[i], q)));
                const double l = vLen(q);
                if (l > 1e-12) q = vScale(q, 1.0 / l);
                ws += 1.0;
            }
            Q[i] = q;
        }
}

void smoothPositions(const Level& L, const std::vector<Vec3>& Q, std::vector<Vec3>& O, int iterations) {
    const size_t n = L.V.size();
    for (int it = 0; it < iterations; ++it)
        for (size_t i = 0; i < n; ++i) {
            if (L.nb[i].empty()) continue;
            Vec3 oi = O[i];
            double ws = 0.0;
            for (uint32_t j : L.nb[i]) {
                const double s = 0.5 * (L.S[i] + L.S[j]);
                const Pair c = compatPos(L.V[i], L.N[i], Q[i], oi, L.V[j], L.N[j], Q[j], O[j], s);
                oi = vScale(vAdd(vScale(c.a, ws), c.b), 1.0 / (ws + 1.0));
                ws += 1.0;
            }
            oi = vSub(oi, vScale(L.N[i], vDot(L.N[i], vSub(oi, L.V[i]))));
            if (L.fixedQ[i]) { // on a kept edge or guide: a lattice line runs through this point, so an edge loop follows it
                const Vec3 t = vCross(L.N[i], Q[i]);
                oi = vSub(oi, vScale(t, vDot(t, vSub(oi, L.V[i]))));
            }
            O[i] = latticeRound(oi, Q[i], vCross(L.N[i], Q[i]), L.V[i], L.S[i]);
        }
}

// Integer lattice offsets (QuadriFlow-style, Huang et al. 2018, clean-room and simplified): every dense edge
// carries the whole number of lattice steps between its ends, in its first point's frame. Around a triangle the
// offsets must sum to zero; a non-zero sum is a tear. Tears are moved across edges (changing that edge's offset by
// exactly the amount) along the shortest path to another tear, an open border or a direction singularity, where
// they cancel or leave. Extraction then reads the offsets: 0 = same lattice spot, 1 step = an edge.
struct I2 {
    long x{0}, y{0};
    bool zero() const { return x == 0 && y == 0; }
};
I2 rotI(I2 v, int k) { // quarter turns, counter-clockwise
    for (int i = 0; i < ((k % 4) + 4) % 4; ++i) v = {-v.y, v.x};
    return v;
}
I2 addI(I2 a, I2 b) { return {a.x + b.x, a.y + b.y}; }
I2 negI(I2 a) { return {-a.x, -a.y}; }

struct OffsetSolve {
    size_t tearsBefore{0}, tearsAfter{0}, moves{0};
};

} // namespace

J fieldRemeshOnce(ForgeMesh& mesh, const DensityRemeshOptions& o, const std::string& pictureDir, double forcedEdgeM) {
    const auto t0 = std::chrono::steady_clock::now();
    if (mesh.numFaces() == 0) throw std::invalid_argument("density-remesh --method field: empty mesh");
    mesh.buildTopology();
    const ForgeMesh src = mesh;
    const TopologySummary before = src.summarizeTopology();
    const SurfaceProjectorBVH srcBvh(src);
    const AttributeLayer* dens = o.densityAttr.empty() ? nullptr : src.findAttribute(AttrDomain::Point, o.densityAttr);
    auto clampD = [&](double d) { return std::clamp(d, o.minDensity, o.maxDensity); };
    double weightedArea = 0.0;
    for (size_t f = 0; f < src.numFaces(); ++f) {
        double fd = 1.0;
        if (dens) {
            fd = 0.0;
            for (uint32_t c = src.faceOffsets[f]; c < src.faceOffsets[f + 1]; ++c) fd += clampD(dens->fdata[src.cornerVerts[c]]);
            fd /= double(src.faceDegree(uint32_t(f)));
        }
        weightedArea += src.faceArea(uint32_t(f)) * fd;
    }
    double L = o.targetEdgeMm * 0.001;
    if (forcedEdgeM > 0.0) L = forcedEdgeM;
    else if (o.targetQuads > 0) L = std::sqrt(weightedArea / double(o.targetQuads));

    // 1. dense triangles at half the final quad size (the field lattice is twice the quad size; the last split halves it)
    ForgeMesh tri = src;
    TessimateOptions to;
    to.targetEdgeMm = 0.5 * L * 1000.0; // about 18 points per lattice cell, so the extraction sees every cell
    to.densityAttr = o.densityAttr;
    to.minDensity = o.minDensity;
    to.maxDensity = o.maxDensity;
    to.featureAngleDeg = o.featureAngleDeg;
    to.keepGroupBorders = o.keepGroupBorders;
    to.iterations = o.tessimateIterations;
    to.maxErrorMm = o.maxErrorMm;
    tessimate(tri, to);
    tri.buildTopology();
    const size_t n = tri.numPoints();
    const std::vector<Vec3> V = tri.positions;
    const std::vector<Vec3> N = tri.computePointNormals();
    std::vector<std::vector<uint32_t>> nb(n);
    for (const auto& e : tri.edges) {
        nb[e.v0].push_back(e.v1);
        nb[e.v1].push_back(e.v0);
    }
    const AttributeLayer* td = o.densityAttr.empty() ? nullptr : tri.findAttribute(AttrDomain::Point, o.densityAttr);
    std::vector<double> S(n, 2.0 * L);
    if (td)
        for (size_t i = 0; i < n; ++i) S[i] = 2.0 * L / std::sqrt(clampD(td->fdata[i]));

    // 2. direction field, fixed along kept edges and near guide curves
    std::vector<Vec3> Q(n);
    std::vector<uint8_t> fixedQ(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const Vec3 ref = std::abs(N[i].y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Q[i] = vUnit(vSub(ref, vScale(N[i], vDot(ref, N[i]))));
    }
    if (const auto* fe = tri.findAttribute(AttrDomain::Edge, "feature")) {
        std::vector<Vec3> acc(n, Vec3{});
        for (size_t e = 0; e < tri.numEdges(); ++e) {
            if (e >= fe->idata.size() || !fe->idata[e]) continue;
            const uint32_t a = tri.edges[e].v0, b = tri.edges[e].v1;
            Vec3 d = vUnit(vSub(V[b], V[a]));
            for (uint32_t v : {a, b}) {
                if (fixedQ[v] && vDot(acc[v], d) < 0) d = vScale(d, -1.0);
                acc[v] = vAdd(acc[v], d);
                fixedQ[v] = 1;
            }
        }
        for (size_t i = 0; i < n; ++i)
            if (fixedQ[i]) {
                const Vec3 t = vSub(acc[i], vScale(N[i], vDot(acc[i], N[i])));
                if (vLen(t) > 1e-9) Q[i] = vUnit(t);
                else fixedQ[i] = 0;
            }
    }
    size_t guidedPoints = 0;
    for (const auto& curve : o.guides)
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k + 1 < curve.size(); ++k) {
                Vec3 tan;
                if (distToSegment(V[i], curve[k], curve[k + 1], &tan) < 0.5 * S[i]) {
                    const Vec3 t = vSub(tan, vScale(N[i], vDot(tan, N[i])));
                    if (vLen(t) > 1e-9) {
                        Q[i] = vUnit(t);
                        fixedQ[i] = 1;
                        ++guidedPoints;
                    }
                    break;
                }
            }
    // Solve both fields coarse-to-fine on a pairing hierarchy, so the field is consistent across the whole surface.
    std::vector<Level> levels(1);
    {
        Level& L0 = levels[0];
        L0.V = V;
        L0.N = N;
        L0.S = S;
        L0.nb = nb;
        L0.fixedQ = fixedQ;
        L0.fixedDir = Q;
        L0.area.assign(n, 0.0);
        for (size_t f = 0; f < tri.numFaces(); ++f) {
            const double a = tri.faceArea(uint32_t(f)) / double(tri.faceDegree(uint32_t(f)));
            for (uint32_t c = tri.faceOffsets[f]; c < tri.faceOffsets[f + 1]; ++c) L0.area[tri.cornerVerts[c]] += a;
        }
        while (levels.back().V.size() > 64 && levels.size() < 24) {
            Level next = coarsen(levels.back());
            if (next.V.size() >= levels.back().V.size()) break;
            levels.push_back(std::move(next));
        }
    }
    // Starting directions on the coarsest level: carried outward from fixed points (or one seed) across the graph,
    // breadth first, each point taking its neighbour's direction in its own tangent plane. A start without seams.
    std::vector<Vec3> coarseStart;
    {
        const Level& C = levels.back();
        const size_t m = C.V.size();
        coarseStart.assign(m, Vec3{});
        std::vector<uint8_t> done(m, 0);
        std::vector<uint32_t> queue;
        for (uint32_t i = 0; i < m; ++i)
            if (C.fixedQ[i]) {
                coarseStart[i] = C.fixedDir[i];
                done[i] = 1;
                queue.push_back(i);
            }
        auto spread = [&]() {
            for (size_t qi = 0; qi < queue.size(); ++qi) {
                const uint32_t v = queue[qi];
                for (uint32_t u : C.nb[v]) {
                    if (done[u]) continue;
                    Vec3 q = vSub(coarseStart[v], vScale(C.N[u], vDot(coarseStart[v], C.N[u])));
                    if (vLen(q) < 1e-9) q = vCross(C.N[u], std::abs(C.N[u].x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
                    coarseStart[u] = vUnit(q);
                    done[u] = 1;
                    queue.push_back(u);
                }
            }
            queue.clear();
        };
        spread(); // from the fixed points
        for (uint32_t seed = 0; seed < m; ++seed) { // each piece no fixed point reached gets its own seed
            if (done[seed]) continue;
            coarseStart[seed] = std::abs(C.N[seed].y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            coarseStart[seed] = vUnit(vSub(coarseStart[seed], vScale(C.N[seed], vDot(coarseStart[seed], C.N[seed]))));
            done[seed] = 1;
            queue.push_back(seed);
            spread();
        }
    }
    std::vector<Vec3> Qc;
    for (int lv = int(levels.size()) - 1; lv >= 0; --lv) {
        const Level& L = levels[size_t(lv)];
        std::vector<Vec3> Ql(L.V.size());
        for (size_t i = 0; i < L.V.size(); ++i) {
            Vec3 q = L.fixedQ[i] ? L.fixedDir[i] : (lv + 1 < int(levels.size()) ? Qc[levels[size_t(lv)].parent[i]] : Q[std::min(i, Q.size() - 1)]);
            if (lv + 1 == int(levels.size()) && !L.fixedQ[i]) q = coarseStart[i];
            q = vSub(q, vScale(L.N[i], vDot(q, L.N[i])));
            if (vLen(q) < 1e-9) q = vCross(L.N[i], std::abs(L.N[i].x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
            Ql[i] = vUnit(q);
        }
        smoothOrientations(L, Ql, lv == 0 ? 80 : 30);
        Qc = std::move(Ql);
    }
    Q = Qc;
    std::vector<std::vector<Vec3>> Qlv(levels.size());
    Qlv[0] = Q;
    for (size_t lv = 1; lv < levels.size(); ++lv) { // restrict the final field to the coarse levels for the position solve
        Qlv[lv].assign(levels[lv].V.size(), Vec3{});
        const auto& par = levels[lv - 1].parent;
        for (size_t i = 0; i < par.size(); ++i) Qlv[lv][par[i]] = vAdd(Qlv[lv][par[i]], Qlv[lv - 1][i]);
        for (size_t i = 0; i < Qlv[lv].size(); ++i) {
            const Vec3 nn = levels[lv].N[i];
            Vec3 q = Qlv[lv][i];
            q = vSub(q, vScale(nn, vDot(q, nn)));
            Qlv[lv][i] = vLen(q) > 1e-9 ? vUnit(q) : vCross(nn, std::abs(nn.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
        }
        // a coarse point's children may disagree by 90 degrees; re-smooth briefly at this level
        smoothOrientations(levels[lv], Qlv[lv], 4);
    }
    std::vector<Vec3> Oc;
    for (int lv = int(levels.size()) - 1; lv >= 0; --lv) {
        const Level& L = levels[size_t(lv)];
        std::vector<Vec3> Ol(L.V.size());
        for (size_t i = 0; i < L.V.size(); ++i) {
            Vec3 o = lv + 1 < int(levels.size()) ? Oc[levels[size_t(lv)].parent[i]] : L.V[i];
            o = vSub(o, vScale(L.N[i], vDot(L.N[i], vSub(o, L.V[i]))));
            Ol[i] = o;
        }
        smoothPositions(L, lv == 0 ? Q : Qlv[size_t(lv)], Ol, lv == 0 ? 120 : 40);
        Oc = std::move(Ol);
    }
    std::vector<Vec3> O = Oc;

    size_t singularities = 0; // faces where the four-way field turns: a perfect torus has none, a sphere 8
    for (size_t f = 0; f < tri.numFaces(); ++f) {
        const uint32_t s0 = tri.faceOffsets[f], deg = tri.faceDegree(uint32_t(f));
        int sum = 0;
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t a = tri.cornerVerts[s0 + k], b = tri.cornerVerts[s0 + (k + 1) % deg];
            sum += rosyIndex(Q[a], N[a], Q[b], N[b]);
        }
        if (sum % 4 != 0) ++singularities;
    }

    size_t latticeTears = 0; // neighbours whose lattices do not line up (position-field singularities)
    for (const auto& e : tri.edges) {
        const double sp = 0.5 * (S[e.v0] + S[e.v1]);
        const Pair c = compatPos(V[e.v0], N[e.v0], Q[e.v0], O[e.v0], V[e.v1], N[e.v1], Q[e.v1], O[e.v1], sp);
        if (vLen(vSub(c.a, c.b)) > 0.3 * sp) ++latticeTears;
    }

    // 4. extraction: same lattice spot -> one point; one step apart -> an edge
    DSU dsu(n);
    struct Ed {
        double err;
        uint32_t i, j;
    };
    std::vector<Ed> collapse;
    std::vector<std::pair<uint32_t, uint32_t>> stepEdges;
    // frames: q axis and t = n x q; frameRot(i, j) = quarter turns taking coordinates in j's frame to i's frame
    std::vector<Vec3> Tq(n);
    for (size_t i = 0; i < n; ++i) Tq[i] = vCross(N[i], Q[i]);
    auto frameRot = [&](uint32_t i, uint32_t j) {
        const double x = vDot(Q[j], Q[i]), y = vDot(Q[j], Tq[i]);
        if (std::abs(x) >= std::abs(y)) return x >= 0 ? 0 : 2;
        return y >= 0 ? 1 : 3;
    };
    const size_t ne = tri.numEdges();
    std::vector<I2> off(ne);
    std::vector<std::array<double, 2>> cont(ne); // the field's own (fractional) offset, before rounding
    for (size_t e = 0; e < ne; ++e) {
        const uint32_t i = tri.edges[e].v0, j = tri.edges[e].v1;
        const double s = 0.5 * (S[i] + S[j]);
        const Vec3 d = vSub(O[j], O[i]);
        cont[e] = {vDot(Q[i], d) / s, vDot(Tq[i], d) / s};
        off[e] = {std::lround(cont[e][0]), std::lround(cont[e][1])};
    }
    // faces: corners, edge per side, and whether the direction field turns inside (singular)
    const size_t nfT = tri.numFaces();
    std::vector<std::array<uint32_t, 3>> fc(nfT);
    std::vector<std::array<uint32_t, 3>> fe(nfT);
    std::vector<uint8_t> singular(nfT, 0);
    std::vector<std::array<int32_t, 2>> edgeFace(ne, {-1, -1});
    for (size_t f = 0; f < nfT; ++f) {
        const uint32_t s0 = tri.faceOffsets[f];
        for (int k = 0; k < 3; ++k) {
            fc[f][size_t(k)] = tri.cornerVerts[s0 + uint32_t(k)];
            fe[f][size_t(k)] = tri.cornerEdges[s0 + uint32_t(k)];
            auto& ef = edgeFace[fe[f][size_t(k)]];
            (ef[0] < 0 ? ef[0] : ef[1]) = int32_t(f);
        }
        const int turn = frameRot(fc[f][0], fc[f][1]) + frameRot(fc[f][1], fc[f][2]) + frameRot(fc[f][2], fc[f][0]);
        singular[f] = (turn % 4) != 0;
    }
    // a face's view of one of its sides: the side's offset, directed along the face, in the frame of corner 0
    auto sideTerm = [&](size_t f, int k, I2 value) {
        const uint32_t a = fc[f][size_t(k)], b = fc[f][size_t((k + 1) % 3)], c0 = fc[f][0];
        const size_t e = fe[f][size_t(k)];
        // stored in the frame of the edge's first point; a side running against the stored direction is negated
        if (tri.edges[e].v0 == a) return rotI(value, frameRot(c0, a));
        return negI(rotI(value, frameRot(c0, b)));
    };
    auto charge = [&](size_t f) {
        I2 c;
        for (int k = 0; k < 3; ++k) c = addI(c, sideTerm(f, k, off[fe[f][size_t(k)]]));
        return c;
    };
    OffsetSolve solve;
    std::vector<I2> ch(nfT);
    for (size_t f = 0; f < nfT; ++f) {
        ch[f] = singular[f] ? I2{} : charge(f);
        if (!ch[f].zero()) ++solve.tearsBefore;
    }
    // Cancel tears in pairs, QuadriFlow-style (min-cost flow, here as globally cheapest-first shortest paths).
    // Moving a tear across an edge changes that edge's integer offset by the amount that zeroes the tear; the cost is
    // how much further the integer offset then sits from the field's own fractional value, so cheap moves cross edges
    // whose rounding was nearly a coin toss. Two tears pair only when they cancel exactly; paths avoid direction
    // singularities. Edge changes add linearly, so overlapping paths keep every other face's sum at zero.
    // faces on or next to a direction singularity: paths keep off them (offsets there are ambiguous)
    std::vector<uint8_t> nearSingular(nfT, 0);
    for (size_t f = 0; f < nfT; ++f) {
        if (!singular[f]) continue;
        nearSingular[f] = 1;
        for (int k = 0; k < 3; ++k) {
            const size_t e = fe[f][size_t(k)];
            for (int side = 0; side < 2; ++side)
                if (edgeFace[e][size_t(side)] >= 0) nearSingular[size_t(edgeFace[e][size_t(side)])] = 1;
        }
    }
    struct Step {
        size_t edge;
        I2 delta;
    };
    auto moveAcross = [&](uint32_t f, size_t e, I2 carried, I2& delta, I2& arriving) {
        int k = 0;
        while (fe[f][size_t(k)] != e) ++k;
        const I2 ex = sideTerm(f, k, {1, 0}), ey = sideTerm(f, k, {0, 1});
        const I2 want = negI(carried);
        delta = {ex.x * want.x + ex.y * want.y, ey.x * want.x + ey.y * want.y};
        const int32_t g = edgeFace[e][0] == int32_t(f) ? edgeFace[e][1] : edgeFace[e][0];
        int kg = 0;
        while (fe[size_t(g)][size_t(kg)] != e) ++kg;
        arriving = sideTerm(size_t(g), kg, delta);
    };
    auto stepCost = [&](size_t e, I2 delta) {
        const double ox = double(off[e].x), oy = double(off[e].y);
        const double before = std::abs(ox - cont[e][0]) + std::abs(oy - cont[e][1]);
        const double after = std::abs(ox + double(delta.x) - cont[e][0]) + std::abs(oy + double(delta.y) - cont[e][1]);
        return std::max(0.0, after - before) + 0.05; // small length term: shorter paths first
    };
    constexpr double maxPathCost = 8.0;
    // Dijkstra from tear f0 over the dual graph; returns reachable partner tears (cost) and, when `target` is set,
    // the steps to it.
    auto search = [&](uint32_t f0, int64_t target, std::vector<std::pair<double, uint32_t>>* partners, std::vector<Step>* path) {
        std::unordered_map<uint32_t, double> dist;
        std::unordered_map<uint32_t, I2> carried;
        std::unordered_map<uint32_t, std::pair<uint32_t, Step>> parent;
        using QE = std::pair<double, uint32_t>;
        std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
        dist[f0] = 0.0;
        carried[f0] = ch[f0];
        pq.push({0.0, f0});
        size_t popped = 0;
        while (!pq.empty() && popped < 6000) {
            const auto [dcur, f] = pq.top();
            pq.pop();
            if (dcur > dist[f]) continue;
            ++popped;
            if (f != f0 && !ch[f].zero()) { // arrived at a tear: does it cancel?
                const I2 sum = addI(ch[f], carried[f]);
                if (sum.zero()) {
                    if (partners) partners->push_back({dcur, f});
                    if (target == int64_t(f)) {
                        for (uint32_t g = f; g != f0; g = parent[g].first) path->push_back(parent[g].second);
                        return;
                    }
                }
                continue; // never route through another tear
            }
            for (int k = 0; k < 3; ++k) {
                const size_t e = fe[f][size_t(k)];
                const int32_t g = edgeFace[e][0] == int32_t(f) ? edgeFace[e][1] : edgeFace[e][0];
                if (g < 0 || nearSingular[size_t(g)]) continue;
                I2 delta, arriving;
                moveAcross(f, e, carried[f], delta, arriving);
                const double nd = dcur + stepCost(e, delta);
                if (nd > maxPathCost) continue;
                auto it = dist.find(uint32_t(g));
                if (it != dist.end() && it->second <= nd) continue;
                dist[uint32_t(g)] = nd;
                carried[uint32_t(g)] = arriving;
                parent[uint32_t(g)] = {f, {e, delta}};
                pq.push({nd, uint32_t(g)});
            }
        }
    };
    if (o.integerOffsets) {
        std::vector<std::tuple<double, uint32_t, uint32_t>> candidates;
        for (size_t f = 0; f < nfT; ++f) {
            if (ch[f].zero() || std::labs(ch[f].x) + std::labs(ch[f].y) != 1) continue; // larger ones come from folds
            std::vector<std::pair<double, uint32_t>> partners;
            search(uint32_t(f), -1, &partners, nullptr);
            for (const auto& [c, g] : partners)
                if (g > f) candidates.push_back({c, uint32_t(f), g});
        }
        std::sort(candidates.begin(), candidates.end());
        std::vector<uint8_t> paired(nfT, 0);
        for (const auto& [c, a, b] : candidates) {
            if (paired[a] || paired[b] || ch[a].zero() || ch[b].zero()) continue;
            std::vector<Step> path;
            search(a, int64_t(b), nullptr, &path); // re-run: earlier pairs may have changed costs or charges
            if (path.empty()) continue;
            for (const Step& st : path) {
                off[st.edge] = addI(off[st.edge], st.delta);
                ++solve.moves;
            }
            for (const Step& st : path)
                for (int side = 0; side < 2; ++side) {
                    const int32_t g = edgeFace[st.edge][size_t(side)];
                    if (g >= 0) ch[size_t(g)] = singular[size_t(g)] ? I2{} : charge(size_t(g));
                }
            paired[a] = paired[b] = 1;
        }
    }
    for (size_t f = 0; f < nfT; ++f)
        if (!singular[f] && !charge(f).zero()) ++solve.tearsAfter;
    // Re-solve the lattice positions so neighbours sit exactly their integer offset apart (weak pull to where they
    // were), so the extracted points agree with the corrected offsets.
    if (o.integerOffsets) {
        std::vector<std::vector<std::pair<uint32_t, Vec3>>> want(n); // neighbour j, 3D step i -> j
        for (size_t e = 0; e < ne; ++e) {
            const uint32_t i = tri.edges[e].v0, j = tri.edges[e].v1;
            const double s = 0.5 * (S[i] + S[j]);
            const Vec3 dij = vScale(vAdd(vScale(Q[i], double(off[e].x)), vScale(Tq[i], double(off[e].y))), s);
            const I2 back = negI(rotI(off[e], frameRot(j, i)));
            const Vec3 dji = vScale(vAdd(vScale(Q[j], double(back.x)), vScale(Tq[j], double(back.y))), s);
            want[i].push_back({j, dij});
            want[j].push_back({i, dji});
        }
        const std::vector<Vec3> O0 = O;
        for (int it = 0; it < 80; ++it) {
            std::vector<Vec3> next = O;
            parallelFor(n, [&](size_t i) {
                if (want[i].empty()) return;
                Vec3 acc{};
                for (const auto& [j, d] : want[i]) acc = vAdd(acc, vSub(O[j], d));
                acc = vScale(acc, 1.0 / double(want[i].size()));
                next[i] = vAdd(vScale(acc, 0.9), vScale(O0[i], 0.1));
            });
            O = std::move(next);
        }
    }
    for (size_t e = 0; e < ne; ++e) {
        const uint32_t i = tri.edges[e].v0, j = tri.edges[e].v1;
        const long rank = std::labs(off[e].x) + std::labs(off[e].y);
        if (rank == 0) collapse.push_back({vLen(vSub(O[j], O[i])), i, j});
        else if (rank == 1) stepEdges.push_back({i, j});
    }
    std::sort(collapse.begin(), collapse.end(), [](const Ed& x, const Ed& y) { return x.err < y.err; });
    // Join only groups whose lattice positions agree (within half a step): one inconsistent edge must not bridge
    // two lattice cells, which would drop a lattice point and leave triangles around it.
    std::vector<Vec3> gSum(O.begin(), O.end());
    std::vector<double> gCnt(n, 1.0);
    size_t refusedMerges = 0;
    for (const auto& c : collapse) {
        const uint32_t ri = dsu.find(c.i), rj = dsu.find(c.j);
        if (ri == rj) continue;
        const Vec3 pi = vScale(gSum[ri], 1.0 / gCnt[ri]), pj = vScale(gSum[rj], 1.0 / gCnt[rj]);
        if (vLen(vSub(pi, pj)) > 0.5 * 0.5 * (S[c.i] + S[c.j])) {
            ++refusedMerges;
            continue;
        }
        dsu.unite(ri, rj);
        const uint32_t r = dsu.find(ri), other = r == ri ? rj : ri;
        gSum[r] = vAdd(gSum[r], gSum[other]);
        gCnt[r] += gCnt[other];
    }
    std::unordered_map<uint32_t, uint32_t> clusterId;
    std::vector<Vec3> cPos, cNrm, cQ;
    std::vector<int> cCount;
    for (size_t i = 0; i < n; ++i) {
        if (nb[i].empty()) continue;
        const uint32_t r = dsu.find(uint32_t(i));
        auto [it, fresh] = clusterId.emplace(r, uint32_t(cPos.size()));
        if (fresh) {
            cPos.push_back(Vec3{});
            cNrm.push_back(Vec3{});
            cQ.push_back(Q[i]);
            cCount.push_back(0);
        }
        const uint32_t c = it->second;
        cPos[c] = vAdd(cPos[c], O[i]);
        cNrm[c] = vAdd(cNrm[c], N[i]);
        ++cCount[c];
    }
    const size_t nc = cPos.size();
    for (size_t c = 0; c < nc; ++c) {
        cNrm[c] = vUnit(cNrm[c]);
        cPos[c] = srcBvh.closestAligned(vScale(cPos[c], 1.0 / cCount[c]), cNrm[c]).point;
    }
    std::vector<std::set<uint32_t>> cAdj(nc);
    size_t graphEdgesRemoved = 0;
    for (const auto& [i, j] : stepEdges) {
        const uint32_t a = clusterId[dsu.find(i)], b = clusterId[dsu.find(j)];
        if (a == b) continue;
        cAdj[a].insert(b);
        cAdj[b].insert(a);
    }

    // Clean the graph: in each of its four field directions (+-q, +-t) a lattice point keeps only its nearest
    // neighbour; an edge stays if either end keeps it (requiring both left more holes and pentagons).
    {
        std::vector<std::set<uint32_t>> keep(nc);
        for (size_t c = 0; c < nc; ++c) {
            const Vec3 nrm = cNrm[c], qa = vUnit(vSub(cQ[c], vScale(nrm, vDot(cQ[c], nrm)))), qb = vCross(nrm, qa);
            int64_t best[4] = {-1, -1, -1, -1};
            double bestD[4] = {1e30, 1e30, 1e30, 1e30};
            for (uint32_t d : cAdj[c]) {
                const Vec3 v = vSub(cPos[d], cPos[c]);
                const double ang = std::atan2(vDot(v, qb), vDot(v, qa));
                const int sector = int(std::lround(ang / (M_PI / 2.0))) & 3;
                const double len = vLen(v);
                if (len < bestD[sector]) {
                    bestD[sector] = len;
                    best[sector] = d;
                }
            }
            for (int k = 0; k < 4; ++k)
                if (best[k] >= 0) keep[c].insert(uint32_t(best[k]));
        }
        size_t removed = 0;
        for (size_t c = 0; c < nc; ++c)
            for (auto it = cAdj[c].begin(); it != cAdj[c].end();) {
                if (!keep[c].count(*it) && !keep[*it].count(uint32_t(c))) {
                    it = cAdj[c].erase(it);
                    ++removed;
                } else {
                    ++it;
                }
            }
        graphEdgesRemoved = removed / 2;
    }

    // 5. faces: walk the graph around each point in angular order
    std::vector<std::vector<uint32_t>> order(nc);
    for (size_t c = 0; c < nc; ++c) {
        const Vec3 nrm = cNrm[c], qa = vUnit(vSub(cQ[c], vScale(nrm, vDot(cQ[c], nrm)))), qb = vCross(nrm, qa);
        std::vector<std::pair<double, uint32_t>> ang;
        for (uint32_t d : cAdj[c]) {
            const Vec3 v = vSub(cPos[d], cPos[c]);
            ang.push_back({std::atan2(vDot(v, qb), vDot(v, qa)), d});
        }
        std::sort(ang.begin(), ang.end());
        for (const auto& a : ang) order[c].push_back(a.second);
    }
    auto nextAround = [&](uint32_t at, uint32_t from) -> int64_t { // neighbour of `at` just before `from` (clockwise)
        const auto& o2 = order[at];
        for (size_t k = 0; k < o2.size(); ++k)
            if (o2[k] == from) return o2[(k + o2.size() - 1) % o2.size()];
        return -1;
    };
    std::set<std::pair<uint32_t, uint32_t>> used;
    std::vector<std::vector<uint32_t>> faces;
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t d : order[c]) {
            if (used.count({uint32_t(c), d})) continue;
            std::vector<uint32_t> face = {uint32_t(c)};
            uint32_t prev = uint32_t(c), cur = d;
            bool ok = true;
            while (cur != c) {
                if (face.size() > 6) {
                    ok = false;
                    break;
                }
                face.push_back(cur);
                const int64_t nx = nextAround(cur, prev);
                if (nx < 0) {
                    ok = false;
                    break;
                }
                prev = cur;
                cur = uint32_t(nx);
            }
            if (!ok || face.size() < 3) continue;
            for (size_t k = 0; k < face.size(); ++k) used.insert({face[k], face[(k + 1) % face.size()]});
            faces.push_back(face);
        }
    // keep faces that agree with the surface; the walk's handedness is decided by the majority
    auto faceAgree = [&](const std::vector<uint32_t>& f) {
        Vec3 nn{}, nsum{};
        for (size_t k = 0; k < f.size(); ++k) {
            nn = vAdd(nn, vCross(cPos[f[k]], cPos[f[(k + 1) % f.size()]]));
            nsum = vAdd(nsum, cNrm[f[k]]);
        }
        return vDot(nn, nsum);
    };
    size_t pos = 0, neg = 0;
    for (const auto& f : faces) (faceAgree(f) > 0 ? pos : neg)++;
    const bool flipWalk = neg > pos;
    ForgeMesh qd;
    qd.name = src.name;
    qd.positions = cPos;
    std::map<std::pair<uint32_t, uint32_t>, int> edgeUse;
    size_t dropped = 0;
    for (auto f : faces) {
        if (flipWalk) std::reverse(f.begin(), f.end());
        if (faceAgree(f) <= 0) {
            ++dropped;
            continue;
        }
        bool clash = false;
        for (size_t k = 0; k < f.size(); ++k)
            if (edgeUse[{f[k], f[(k + 1) % f.size()]}] > 0) clash = true;
        if (clash) {
            ++dropped;
            continue;
        }
        for (size_t k = 0; k < f.size(); ++k) ++edgeUse[{f[k], f[(k + 1) % f.size()]}];
        qd.appendFace(f);
    }
    qd.buildTopology();
    // Pairs of neighbouring non-quad lattice faces whose joined outline has 4, 6 or 8 corners (triangle+triangle,
    // triangle+pentagon, pentagon+pentagon) are re-split into 1, 2 or 3 quads along the squarest diagonals.
    size_t trianglePairsMerged = 0;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<std::vector<uint32_t>> fv(qd.numFaces());
        for (size_t f = 0; f < qd.numFaces(); ++f)
            fv[f].assign(qd.cornerVerts.begin() + qd.faceOffsets[f], qd.cornerVerts.begin() + qd.faceOffsets[f + 1]);
        std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeFaces;
        for (size_t f = 0; f < fv.size(); ++f)
            for (size_t k = 0; k < fv[f].size(); ++k) edgeFaces[std::minmax(fv[f][k], fv[f][(k + 1) % fv[f].size()])].push_back(uint32_t(f));
        auto quadWorst = [&](const std::array<uint32_t, 4>& q) {
            double worst = 0.0;
            for (int k = 0; k < 4; ++k)
                worst = std::max(worst, std::abs(cornerAngle(qd.positions[q[size_t(k)]], qd.positions[q[size_t((k + 1) % 4)]],
                                                             qd.positions[q[size_t((k + 3) % 4)]]) * 180.0 / M_PI - 90.0));
            return worst;
        };
        // split a polygon outline (4, 6 or 8 corners) into quads; returns the worst corner error
        auto splitOutline = [&](const std::vector<uint32_t>& poly, std::vector<std::array<uint32_t, 4>>& out) {
            const size_t m = poly.size();
            double best = 1e9;
            std::vector<std::array<uint32_t, 4>> bestQ;
            for (size_t r = 0; r < (m == 4 ? 1 : m / 2); ++r) {
                std::vector<std::array<uint32_t, 4>> qs;
                auto P = [&](size_t k) { return poly[(r + k) % m]; };
                if (m == 4) qs = {{P(0), P(1), P(2), P(3)}};
                else if (m == 6) qs = {{P(0), P(1), P(2), P(3)}, {P(0), P(3), P(4), P(5)}};
                else if (m == 8) qs = {{P(0), P(1), P(2), P(3)}, {P(0), P(3), P(4), P(7)}, {P(4), P(5), P(6), P(7)}};
                double w = 0.0;
                for (const auto& q : qs) w = std::max(w, quadWorst(q));
                if (w < best) {
                    best = w;
                    bestQ = qs;
                }
            }
            out = bestQ;
            return best;
        };
        struct C {
            double score;
            uint32_t f1, f2;
            std::vector<std::array<uint32_t, 4>> quads;
        };
        std::vector<C> cands;
        // single faces with 6 or 8 corners: two or three quads with a missing edge
        std::vector<std::pair<uint32_t, std::vector<std::array<uint32_t, 4>>>> singles;
        for (size_t f = 0; f < fv.size(); ++f) {
            if (fv[f].size() != 6 && fv[f].size() != 8) continue;
            std::vector<std::array<uint32_t, 4>> qs;
            if (splitOutline(fv[f], qs) < 60.0) singles.push_back({uint32_t(f), qs});
        }
        for (const auto& [e, fs] : edgeFaces) {
            if (fs.size() != 2) continue;
            const auto &A = fv[fs[0]], &B = fv[fs[1]];
            if (A.size() == 4 || B.size() == 4) continue;
            const size_t m = A.size() + B.size() - 2;
            if (m != 4 && m != 6 && m != 8) continue;
            // outline: A from the shared edge's far end around to its near end, then B's other corners
            size_t ka = 0;
            while (edgeKey(A[ka], A[(ka + 1) % A.size()]) != e) ++ka;
            std::vector<uint32_t> poly;
            for (size_t k = 0; k < A.size(); ++k) poly.push_back(A[(ka + 1 + k) % A.size()]); // A[ka+1] ... A[ka]
            size_t kb = 0;
            while (edgeKey(B[kb], B[(kb + 1) % B.size()]) != e) ++kb;
            for (size_t k = 2; k < B.size(); ++k) poly.push_back(B[(kb + k) % B.size()]);
            std::vector<uint32_t> u = poly;
            std::sort(u.begin(), u.end());
            if (std::unique(u.begin(), u.end()) != u.end()) continue;
            std::vector<std::array<uint32_t, 4>> qs;
            const double w = splitOutline(poly, qs);
            if (w < 55.0) cands.push_back({w, fs[0], fs[1], qs});
        }
        std::sort(cands.begin(), cands.end(), [](const C& x, const C& y) { return x.score < y.score; });
        std::vector<uint8_t> gone(fv.size(), 0);
        std::vector<std::array<uint32_t, 4>> extra;
        size_t mergedNow = 0;
        for (const auto& [f, qs] : singles) {
            gone[f] = 1;
            extra.insert(extra.end(), qs.begin(), qs.end());
            ++mergedNow;
        }
        for (const auto& cd : cands) {
            if (gone[cd.f1] || gone[cd.f2]) continue;
            gone[cd.f1] = gone[cd.f2] = 1;
            extra.insert(extra.end(), cd.quads.begin(), cd.quads.end());
            ++mergedNow;
        }
        if (!mergedNow) break;
        trianglePairsMerged += mergedNow;
        ForgeMesh merged;
        merged.name = qd.name;
        merged.positions = qd.positions;
        for (size_t f = 0; f < fv.size(); ++f)
            if (!gone[f]) merged.appendFace(fv[f]);
        for (const auto& q4 : extra) merged.appendFace({q4[0], q4[1], q4[2], q4[3]});
        merged.buildTopology();
        qd = std::move(merged);
    }
    // Defect cancellation: a triangle walks across quads toward the nearest other odd face (each step re-splits
    // triangle + quad into quad + triangle one face further on); triangle + triangle -> quad, triangle + pentagon ->
    // two quads. Each cancelled pair removes two irregular points from the final mesh.
    size_t defectsCancelled = 0;
    std::map<std::string, int> why;
    const std::vector<Vec3> qdNrmPre = [&] {
        std::vector<Vec3> v(qd.numPoints());
        for (size_t i = 0; i < v.size(); ++i) v[i] = i < nc ? cNrm[i] : srcBvh.tris[srcBvh.closest(qd.positions[i]).triIdx].n;
        return v;
    }();
    {
        std::vector<std::vector<uint32_t>> F(qd.numFaces());
        for (size_t f = 0; f < qd.numFaces(); ++f) F[f].assign(qd.cornerVerts.begin() + qd.faceOffsets[f], qd.cornerVerts.begin() + qd.faceOffsets[f + 1]);
        std::vector<uint8_t> dead(F.size(), 0);
        std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> EF;
        auto addFace = [&](uint32_t f) {
            for (size_t k = 0; k < F[f].size(); ++k) EF[std::minmax(F[f][k], F[f][(k + 1) % F[f].size()])].push_back(f);
        };
        auto removeFace = [&](uint32_t f) {
            for (size_t k = 0; k < F[f].size(); ++k) {
                auto& l = EF[std::minmax(F[f][k], F[f][(k + 1) % F[f].size()])];
                l.erase(std::remove(l.begin(), l.end(), f), l.end());
            }
            dead[f] = 1;
        };
        for (uint32_t f = 0; f < F.size(); ++f) addFace(f);
        auto neighbours = [&](uint32_t f) {
            std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>> out;
            for (size_t k = 0; k < F[f].size(); ++k) {
                const auto e = std::minmax(F[f][k], F[f][(k + 1) % F[f].size()]);
                const auto& l = EF[e];
                if (l.size() == 2) out.push_back({l[0] == f ? l[1] : l[0], e});
            }
            return out;
        };
        auto outline = [&](uint32_t fa, uint32_t fb, std::pair<uint32_t, uint32_t> e) { // union of two faces
            const auto &A = F[fa], &B = F[fb];
            size_t ka = 0;
            while (edgeKey(A[ka], A[(ka + 1) % A.size()]) != e) ++ka;
            std::vector<uint32_t> poly;
            for (size_t k = 0; k < A.size(); ++k) poly.push_back(A[(ka + 1 + k) % A.size()]);
            size_t kb = 0;
            while (edgeKey(B[kb], B[(kb + 1) % B.size()]) != e) ++kb;
            for (size_t k = 2; k < B.size(); ++k) poly.push_back(B[(kb + k) % B.size()]);
            return poly;
        };
        auto quadErr = [&](const std::vector<uint32_t>& q) {
            double w = 0.0;
            for (size_t k = 0; k < q.size(); ++k)
                w = std::max(w, std::abs(cornerAngle(qd.positions[q[k]], qd.positions[q[(k + 1) % q.size()]], qd.positions[q[(k + q.size() - 1) % q.size()]]) *
                                             180.0 / M_PI - (q.size() == 4 ? 90.0 : 60.0)));
            return w;
        };
        // a new face is acceptable if it is a proper convex shape facing the same way as the surface; the final
        // relaxation squares it up
        auto validFace = [&](const std::vector<uint32_t>& q) {
            Vec3 nn{}, ns{};
            for (size_t k = 0; k < q.size(); ++k) {
                nn = vAdd(nn, vCross(qd.positions[q[k]], qd.positions[q[(k + 1) % q.size()]]));
                ns = vAdd(ns, qdNrmPre[q[k]]);
                const double ang = cornerAngle(qd.positions[q[k]], qd.positions[q[(k + 1) % q.size()]], qd.positions[q[(k + q.size() - 1) % q.size()]]) * 180.0 / M_PI;
                if (ang < 10.0 || ang > 170.0) return false;
            }
            return vDot(nn, ns) > 0.0;
        };
        auto distinct = [](const std::vector<uint32_t>& v) {
            std::vector<uint32_t> u = v;
            std::sort(u.begin(), u.end());
            return std::unique(u.begin(), u.end()) == u.end();
        };
        for (uint32_t t0 = 0; t0 < F.size(); ++t0) {
            if (dead[t0] || F[t0].size() != 3) continue;
            // breadth-first through quads to the nearest other odd face
            std::map<uint32_t, uint32_t> from;
            std::vector<uint32_t> bfs = {t0};
            from[t0] = t0;
            int64_t target = -1;
            for (size_t qi = 0; qi < bfs.size() && target < 0 && bfs.size() < 200; ++qi) {
                for (const auto& [g, e] : neighbours(bfs[qi])) {
                    if (dead[g] || from.count(g)) continue;
                    from[g] = bfs[qi];
                    if (F[g].size() == 3 || F[g].size() == 5) {
                        target = g;
                        break;
                    }
                    if (F[g].size() == 4) bfs.push_back(g);
                }
            }
            if (target < 0) {
                ++why["no_target"];
                continue;
            }
            std::vector<uint32_t> path; // t0 ... target
            for (uint32_t g = uint32_t(target); g != t0; g = from[g]) path.push_back(g);
            path.push_back(t0);
            std::reverse(path.begin(), path.end());
            if (path.size() > 8) {
                ++why["too_far"];
                continue;
            }
            // walk: the triangle (cur) moves across each quad of the path
            uint32_t cur = t0;
            bool ok = true;
            std::vector<uint32_t> made;
            for (size_t k = 1; k + 1 < path.size() && ok; ++k) {
                const uint32_t qf = path[k], next = path[k + 1];
                std::pair<uint32_t, uint32_t> eTQ{}, eQN{};
                bool f1 = false, f2 = false;
                for (const auto& [g, e] : neighbours(cur))
                    if (g == qf) eTQ = e, f1 = true;
                for (const auto& [g, e] : neighbours(qf))
                    if (g == next) eQN = e, f2 = true;
                if (!f1 || !f2) {
                    ++why["lost_path"];
                    ok = false;
                    break;
                }
                const auto poly = outline(cur, qf, eTQ); // 5 corners
                if (poly.size() != 5 || !distinct(poly)) {
                    ++why["bad_union"];
                    ok = false;
                    break;
                }
                // the new triangle must hold edge eQN; two ways to cut the pentagon so it does
                size_t ke = 0;
                while (ke < 5 && edgeKey(poly[ke], poly[(ke + 1) % 5]) != eQN) ++ke;
                if (ke == 5) {
                    ++why["edge_not_on_outline"];
                    ok = false;
                    break;
                }
                auto P = [&](long i) { return poly[size_t(((i % 5) + 5) % 5)]; };
                const std::vector<uint32_t> triA = {P(long(ke)), P(long(ke) + 1), P(long(ke) + 2)}, quadA = {P(long(ke) + 2), P(long(ke) + 3), P(long(ke) + 4), P(long(ke))};
                const std::vector<uint32_t> triB = {P(long(ke) - 1), P(long(ke)), P(long(ke) + 1)}, quadB = {P(long(ke) + 1), P(long(ke) + 2), P(long(ke) + 3), P(long(ke) - 1)};
                const bool useA = std::max(quadErr(quadA), quadErr(triA)) <= std::max(quadErr(quadB), quadErr(triB));
                const auto& nt = useA ? triA : triB;
                const auto& nq = useA ? quadA : quadB;
                if (quadErr(nq) > 60.0 || !validFace(nq) || !validFace(nt)) {
                    ++why["bad_quad_on_walk"];
                    ok = false;
                    break;
                }
                removeFace(cur);
                removeFace(qf);
                F.push_back(nq);
                dead.push_back(0);
                addFace(uint32_t(F.size() - 1));
                made.push_back(uint32_t(F.size() - 1));
                F.push_back(nt);
                dead.push_back(0);
                addFace(uint32_t(F.size() - 1));
                cur = uint32_t(F.size() - 1);
            }
            if (!ok) continue; // faces already changed stay valid (a triangle moved part way)
            // cancel: triangle + triangle -> quad; triangle + pentagon -> two quads
            const uint32_t tg = uint32_t(target);
            std::pair<uint32_t, uint32_t> eLast{};
            bool adj = false;
            for (const auto& [g, e] : neighbours(cur))
                if (g == tg) eLast = e, adj = true;
            if (!adj || dead[tg]) continue;
            const auto poly = outline(cur, tg, eLast);
            if (!distinct(poly)) continue;
            std::vector<std::vector<uint32_t>> repl;
            if (poly.size() == 4) {
                if (quadErr(poly) < 60.0 && validFace(poly)) repl.push_back(poly);
            } else if (poly.size() == 6) {
                double best = 1e9;
                for (size_t r = 0; r < 3; ++r) {
                    auto P = [&](size_t i) { return poly[(r + i) % 6]; };
                    const std::vector<uint32_t> q1 = {P(0), P(1), P(2), P(3)}, q2 = {P(0), P(3), P(4), P(5)};
                    const double w = std::max(quadErr(q1), quadErr(q2));
                    if (w < best) {
                        best = w;
                        repl = {q1, q2};
                    }
                }
                if (best > 60.0 || repl.empty() || !validFace(repl[0]) || !validFace(repl[1])) repl.clear();
            }
            if (repl.empty()) {
                ++why[poly.size() == 4 || poly.size() == 6 ? "bad_quad_at_end" : "odd_end"];
                continue;
            }
            removeFace(cur);
            removeFace(tg);
            for (const auto& r : repl) {
                F.push_back(r);
                dead.push_back(0);
                addFace(uint32_t(F.size() - 1));
            }
            ++defectsCancelled;
        }
        if (defectsCancelled) {
            ForgeMesh rebuilt;
            rebuilt.name = qd.name;
            rebuilt.positions = qd.positions;
            for (size_t f = 0; f < F.size(); ++f)
                if (!dead[f]) rebuilt.appendFace(F[f]);
            rebuilt.buildTopology();
            qd = std::move(rebuilt);
        }
    }
    const TopologySummary qdSum = qd.summarizeTopology();
    const double quadDominantShare = qdSum.faces ? double(qdSum.quads) / double(qdSum.faces) : 0.0;
    std::map<std::string, size_t> degreeCount;
    for (size_t f = 0; f < qd.numFaces(); ++f) ++degreeCount[std::to_string(qd.faceDegree(uint32_t(f)))];

    // 6. fill holes the extraction left (borders the source does not have), then split every face into quads.
    // First, an edge shared by three or more lattice faces keeps only the two that face along the surface; the rest
    // are dropped and become ordinary holes (a non-manifold edge leaves border points with an odd number of border
    // edges, which no loop walk can close).
    size_t nonManifoldFacesDropped = 0;
    size_t holesFilled = 0;
    for (int round = 0; round < 3; ++round) {
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<std::vector<uint32_t>> edgeFaces(qd.numEdges());
        for (size_t f = 0; f < qd.numFaces(); ++f)
            for (uint32_t c = qd.faceOffsets[f]; c < qd.faceOffsets[f + 1]; ++c) edgeFaces[qd.cornerEdges[c]].push_back(uint32_t(f));
        auto agreement = [&](uint32_t f) {
            Vec3 nw{}, nn{};
            const uint32_t s0 = qd.faceOffsets[f], s1 = qd.faceOffsets[f + 1];
            for (uint32_t c = s0; c < s1; ++c) {
                const uint32_t a = qd.cornerVerts[c], b = qd.cornerVerts[c + 1 < s1 ? c + 1 : s0];
                nw = vAdd(nw, vCross(qd.positions[a], qd.positions[b]));
                nn = vAdd(nn, cNrm[a < nc ? a : 0]);
            }
            return vDot(vUnit(nw), vUnit(nn));
        };
        std::vector<uint8_t> drop(qd.numFaces(), 0);
        bool any = false;
        for (size_t f = 0; f < qd.numFaces(); ++f) { // a face that repeats a point (uses an edge twice) is never valid
            std::vector<uint32_t> u(qd.cornerVerts.begin() + qd.faceOffsets[f], qd.cornerVerts.begin() + qd.faceOffsets[f + 1]);
            std::sort(u.begin(), u.end());
            if (std::unique(u.begin(), u.end()) != u.end()) drop[f] = 1, any = true;
        }
        for (auto& fs : edgeFaces) {
            std::sort(fs.begin(), fs.end());
            fs.erase(std::unique(fs.begin(), fs.end()), fs.end());
            if (fs.size() <= 2) continue;
            std::vector<std::pair<double, uint32_t>> scored;
            for (uint32_t f : fs)
                if (!drop[f]) scored.push_back({agreement(f), f});
            std::sort(scored.rbegin(), scored.rend());
            for (size_t k = 2; k < scored.size(); ++k) {
                drop[scored[k].second] = 1;
                any = true;
            }
        }
        if (!any) break;
        ForgeMesh rebuilt;
        rebuilt.name = qd.name;
        rebuilt.positions = qd.positions;
        for (size_t f = 0; f < qd.numFaces(); ++f) {
            if (drop[f]) {
                ++nonManifoldFacesDropped;
                continue;
            }
            rebuilt.appendFace(std::vector<uint32_t>(qd.cornerVerts.begin() + qd.faceOffsets[f], qd.cornerVerts.begin() + qd.faceOffsets[f + 1]));
        }
        rebuilt.buildTopology();
        qd = std::move(rebuilt);
    }
    {
        // Border edges as an undirected graph (a flipped lattice face reverses the border's direction, so a directed
        // walk would dead-end); each loop is walked by consuming edges, so loops that touch at a point stay separate.
        std::map<uint32_t, std::vector<std::pair<uint32_t, size_t>>> adj;
        std::vector<uint8_t> usedB(qd.numEdges(), 0);
        for (size_t e = 0; e < qd.numEdges(); ++e)
            if (qd.edges[e].valence == 1) {
                adj[qd.edges[e].v0].push_back({qd.edges[e].v1, e});
                adj[qd.edges[e].v1].push_back({qd.edges[e].v0, e});
            }
        const bool srcClosed = before.boundaryEdges == 0;
        // Track live undirected edge incidences so hole-fill faces never introduce valence > 2 edges or duplicate chords.
        std::map<std::pair<uint32_t, uint32_t>, int> edgeUse;
        for (const auto& e : qd.edges) edgeUse[std::minmax(e.v0, e.v1)] = int(e.valence);
        auto canAddPoly = [&](const std::vector<uint32_t>& poly) {
            if (poly.size() < 3) return false;
            std::set<std::pair<uint32_t, uint32_t>> localE;
            for (size_t k = 0; k < poly.size(); ++k) {
                const uint32_t a = poly[k], b = poly[(k + 1) % poly.size()];
                if (a == b) return false;
                const auto ek = std::minmax(a, b);
                if (!localE.insert(ek).second) return false;
                auto it = edgeUse.find(ek);
                if (it != edgeUse.end() && it->second >= 2) return false;
            }
            return true;
        };
        auto commitPoly = [&](const std::vector<uint32_t>& poly) {
            qd.appendFace(poly);
            for (size_t k = 0; k < poly.size(); ++k) ++edgeUse[std::minmax(poly[k], poly[(k + 1) % poly.size()])];
        };
        std::vector<std::vector<uint32_t>> openChains;
        auto fillLoop = [&](std::vector<uint32_t> loop) {
                double perim = 0.0;
                for (size_t k = 0; k < loop.size(); ++k) perim += vLen(vSub(qd.positions[loop[k]], qd.positions[loop[(k + 1) % loop.size()]]));
                if (!srcClosed && perim > 12.0 * 2.0 * L) return false; // a real border of an open source stays open
                // split a loop that passes a point twice into simple loops (else that point's spoke has four faces)
                std::vector<std::vector<uint32_t>> simpleLoops;
                {
                    std::vector<uint32_t> stack;
                    std::map<uint32_t, size_t> at;
                    for (uint32_t w : loop) {
                        auto it = at.find(w);
                        if (it != at.end()) {
                            std::vector<uint32_t> sub(stack.begin() + std::ptrdiff_t(it->second), stack.end());
                            for (size_t k = it->second + 1; k < stack.size(); ++k) at.erase(stack[k]);
                            stack.resize(it->second + 1);
                            if (sub.size() >= 3) simpleLoops.push_back(sub);
                            continue;
                        }
                        at[w] = stack.size();
                        stack.push_back(w);
                    }
                    if (stack.size() >= 3) simpleLoops.push_back(stack);
                }
                bool anyAdded = false;
                for (const auto& sl : simpleLoops) {
                    if (sl.size() <= 6 && canAddPoly(sl)) {
                        commitPoly(sl);
                        anyAdded = true;
                        continue;
                    }
                    // Safe center-fan fill: check perimeter edges are all still <= 1 before adding the fan hub.
                    bool rimOk = true;
                    for (size_t k = 0; k < sl.size(); ++k) {
                        auto it = edgeUse.find(std::minmax(sl[k], sl[(k + 1) % sl.size()]));
                        if (it != edgeUse.end() && it->second >= 2) {
                            rimOk = false;
                            break;
                        }
                    }
                    if (!rimOk) continue;
                    Vec3 c{}, nn{};
                    for (uint32_t w : sl) {
                        c = vAdd(c, qd.positions[w]);
                        nn = vAdd(nn, cNrm[w < nc ? w : 0]);
                    }
                    const uint32_t ctr = qd.appendPoint(srcBvh.closestAligned(vScale(c, 1.0 / double(sl.size())), vUnit(nn)).point);
                    for (size_t k = 0; k < sl.size(); ++k) {
                        const std::vector<uint32_t> triF = {sl[k], sl[(k + 1) % sl.size()], ctr};
                        if (canAddPoly(triF)) {
                            commitPoly(triF);
                            anyAdded = true;
                        }
                    }
                }
                return anyAdded;
        };
        for (auto& [start, outs] : adj) {
            for (size_t first = 0; first < outs.size(); ++first) {
                if (usedB[outs[first].second]) continue;
                std::vector<uint32_t> loop = {start};
                usedB[outs[first].second] = 1;
                uint32_t v = outs[first].first;
                bool closed = v == start;
                while (!closed && loop.size() < 4096) {
                    loop.push_back(v);
                    bool moved = false;
                    for (auto& [w, e] : adj[v]) {
                        if (usedB[e]) continue;
                        usedB[e] = 1;
                        v = w;
                        moved = true;
                        break;
                    }
                    if (!moved) break;
                    closed = v == start;
                }
                // patch winding: agree with the surface normal around the loop
                if (closed && loop.size() >= 3) {
                    Vec3 area{}, nn{};
                    for (size_t k = 0; k < loop.size(); ++k) {
                        area = vAdd(area, vCross(qd.positions[loop[k]], qd.positions[loop[(k + 1) % loop.size()]]));
                        nn = vAdd(nn, cNrm[loop[k] < nc ? loop[k] : 0]);
                    }
                    if (vDot(area, nn) < 0.0) std::reverse(loop.begin(), loop.end());
                }
                if (!closed || loop.size() < 3) {
                    if (!closed && loop.size() >= 2) openChains.push_back(loop);
                    continue;
                }
                if (fillLoop(loop)) ++holesFilled;
            }
        }
        // chains that stop at an odd border point: join them end to end through shared points, then fill
        for (bool joined = true; joined;) {
            joined = false;
            for (size_t i = 0; i < openChains.size() && !joined; ++i)
                for (size_t j = 0; j < openChains.size() && !joined; ++j) {
                    if (i == j || openChains[i].empty() || openChains[j].empty()) continue;
                    auto& A = openChains[i];
                    auto& B = openChains[j];
                    if (A.back() == B.back()) std::reverse(B.begin(), B.end());
                    else if (A.front() == B.front()) std::reverse(A.begin(), A.end());
                    else if (A.front() == B.back()) std::swap(A, B);
                    if (A.back() != B.front()) continue;
                    A.insert(A.end(), B.begin() + 1, B.end());
                    B.clear();
                    joined = true;
                }
        }
        for (auto& ch2 : openChains) {
            if (ch2.size() < 3) continue;
            if (ch2.front() != ch2.back()) continue; // only chains that really meet (a closing edge could exist already)
            ch2.pop_back();
            if (ch2.size() >= 3 && fillLoop(ch2)) ++holesFilled;
        }
        qd.buildTopology();
    }
    {
        size_t b1 = 0, b3 = 0;
        for (size_t e = 0; e < qd.numEdges(); ++e) {
            b1 += qd.edges[e].valence == 1;
            b3 += qd.edges[e].valence > 2;
        }
        if (b3 == 0 && (b1 == 0 || before.boundaryEdges > 0)) break;
    }
    }
    // Final post-fill non-manifold guarantee + loose point compaction before quad splitting so `q` never inherits
    // residual valence > 2 edges or unreferenced vertices from pruned lattice faces.
    for (int pass = 0; pass < 6; ++pass) {
        bool anyNm = false;
        for (size_t e = 0; e < qd.numEdges(); ++e)
            if (qd.edges[e].valence > 2) {
                anyNm = true;
                break;
            }
        if (!anyNm) break;
        std::vector<std::vector<uint32_t>> edgeFaces(qd.numEdges());
        for (size_t f = 0; f < qd.numFaces(); ++f)
            for (uint32_t c = qd.faceOffsets[f]; c < qd.faceOffsets[f + 1]; ++c) edgeFaces[qd.cornerEdges[c]].push_back(uint32_t(f));
        std::vector<uint8_t> drop(qd.numFaces(), 0);
        for (size_t e = 0; e < qd.numEdges(); ++e) {
            if (edgeFaces[e].size() <= 2) continue;
            std::vector<std::pair<double, uint32_t>> scored;
            for (uint32_t f : edgeFaces[e]) {
                Vec3 nw{}, nn{};
                const uint32_t s0 = qd.faceOffsets[f], s1 = qd.faceOffsets[f + 1];
                for (uint32_t c = s0; c < s1; ++c) {
                    const uint32_t a = qd.cornerVerts[c], b = qd.cornerVerts[c + 1 < s1 ? c + 1 : s0];
                    nw = vAdd(nw, vCross(qd.positions[a], qd.positions[b]));
                    nn = vAdd(nn, cNrm[a < nc ? a : 0]);
                }
                const double agree = (vLen(nw) > 1e-12 && vLen(nn) > 1e-12) ? std::abs(vDot(vUnit(nw), vUnit(nn))) : 0.0;
                scored.push_back({agree, f});
            }
            std::sort(scored.rbegin(), scored.rend());
            for (size_t k = 2; k < scored.size(); ++k) drop[scored[k].second] = 1;
        }
        ForgeMesh rebuilt;
        rebuilt.name = qd.name;
        rebuilt.positions = qd.positions;
        for (size_t f = 0; f < qd.numFaces(); ++f) {
            if (drop[f]) {
                ++nonManifoldFacesDropped;
                continue;
            }
            rebuilt.appendFace(std::vector<uint32_t>(qd.cornerVerts.begin() + qd.faceOffsets[f], qd.cornerVerts.begin() + qd.faceOffsets[f + 1]));
        }
        rebuilt.buildTopology();
        qd = std::move(rebuilt);
    }
    {
        std::vector<int32_t> remap(qd.numPoints(), -1);
        for (uint32_t v : qd.cornerVerts) remap[v] = 1;
        std::vector<Vec3> compactPos;
        compactPos.reserve(qd.numPoints());
        for (size_t i = 0; i < qd.numPoints(); ++i)
            if (remap[i] >= 0) {
                remap[i] = int32_t(compactPos.size());
                compactPos.push_back(qd.positions[i]);
            }
        if (compactPos.size() < qd.numPoints()) {
            qd.positions = std::move(compactPos);
            for (uint32_t& v : qd.cornerVerts) v = uint32_t(remap[v]);
            qd.buildTopology();
        }
    }
    const std::vector<Vec3> qdNrm = qd.computePointNormals();
    ForgeMesh q;
    q.name = src.name;
    q.positions = qd.positions;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> mids;
    auto mid = [&](uint32_t a, uint32_t b) {
        const auto key = std::minmax(a, b);
        auto it = mids.find(key);
        if (it != mids.end()) return it->second;
        const Vec3 m = vScale(vAdd(qd.positions[a], qd.positions[b]), 0.5);
        const uint32_t id = q.appendPoint(srcBvh.closestAligned(m, vUnit(vAdd(qdNrm[a], qdNrm[b]))).point);
        mids.emplace(key, id);
        return id;
    };
    for (size_t f = 0; f < qd.numFaces(); ++f) {
        const uint32_t s0 = qd.faceOffsets[f], deg = qd.faceDegree(uint32_t(f));
        Vec3 c{}, nn{};
        for (uint32_t k = 0; k < deg; ++k) {
            c = vAdd(c, qd.positions[qd.cornerVerts[s0 + k]]);
            nn = vAdd(nn, qdNrm[qd.cornerVerts[s0 + k]]);
        }
        const uint32_t ctr = q.appendPoint(srcBvh.closestAligned(vScale(c, 1.0 / deg), vUnit(nn)).point);
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t vc = qd.cornerVerts[s0 + k], vn = qd.cornerVerts[s0 + (k + 1) % deg], vp = qd.cornerVerts[s0 + (k + deg - 1) % deg];
            q.appendFace({vc, mid(vc, vn), ctr, mid(vp, vc)});
        }
    }
    q.buildTopology();
    for (int it = 0; it < o.relaxIterations; ++it) { // relax along the surface; open borders stay
        const auto nrm = q.computePointNormals();
        std::vector<Vec3> next = q.positions;
        parallelFor(q.numPoints(), [&](size_t i) {
            if (q.pointEdges[i].empty()) return;
            Vec3 avg{};
            for (uint32_t e : q.pointEdges[i]) {
                if (q.edges[e].valence != 2) return;
                avg = vAdd(avg, q.positions[q.edges[e].v0 == i ? q.edges[e].v1 : q.edges[e].v0]);
            }
            avg = vScale(avg, 1.0 / double(q.pointEdges[i].size()));
            const Vec3 d = vSub(avg, q.positions[i]);
            next[i] = srcBvh.closestAligned(vAdd(q.positions[i], vScale(vSub(d, vScale(nrm[i], vDot(d, nrm[i]))), 0.6)), nrm[i]).point;
        });
        q.positions = std::move(next);
    }
    {
        std::vector<int32_t> noOrig(q.numPoints(), -1), faceSrc(q.numFaces(), -1);
        parallelFor(q.numFaces(), [&](size_t f) { faceSrc[f] = int32_t(srcBvh.tris[srcBvh.closest(q.faceCentroid(uint32_t(f))).triIdx].face); });
        transferAttributes(src, srcBvh, q, noOrig, faceSrc);
    }

    // measure (same report fields as the match method)
    const TopologySummary after = q.summarizeTopology();
    size_t interior = 0, irregular = 0;
    for (size_t i = 0; i < q.numPoints(); ++i) {
        bool boundary = false;
        for (uint32_t e : q.pointEdges[i]) boundary = boundary || q.edges[e].valence != 2;
        if (boundary || q.pointEdges[i].empty()) continue;
        ++interior;
        if (q.pointEdges[i].size() != 4) ++irregular;
    }
    std::vector<double> angDev, ratio, dev(q.numPoints());
    for (size_t f = 0; f < q.numFaces(); ++f) {
        if (q.faceDegree(uint32_t(f)) != 4) continue;
        const uint32_t s0 = q.faceOffsets[f];
        for (int k = 0; k < 4; ++k)
            angDev.push_back(std::abs(cornerAngle(q.positions[q.cornerVerts[s0 + uint32_t(k)]], q.positions[q.cornerVerts[s0 + uint32_t((k + 1) % 4)]],
                                                  q.positions[q.cornerVerts[s0 + uint32_t((k + 3) % 4)]]) *
                                          180.0 / M_PI -
                                      90.0));
    }
    std::vector<double> Lp(q.numPoints(), L);
    if (dens)
        parallelFor(q.numPoints(), [&](size_t i) {
            const auto hit = srcBvh.closest(q.positions[i]);
            const auto& tr = srcBvh.tris[hit.triIdx];
            Lp[i] = L / std::sqrt(clampD(hit.bary[0] * dens->fdata[tr.v0] + hit.bary[1] * dens->fdata[tr.v1] + hit.bary[2] * dens->fdata[tr.v2]));
        });
    for (const auto& e : q.edges) ratio.push_back(vLen(vSub(q.positions[e.v0], q.positions[e.v1])) / (0.5 * (Lp[e.v0] + Lp[e.v1])));
    parallelFor(q.numPoints(), [&](size_t i) { dev[i] = std::sqrt(srcBvh.closest(q.positions[i]).dist2) * 1000.0; });
    {
        const SurfaceProjectorBVH qb(q);
        std::vector<double> back(src.numPoints());
        parallelFor(src.numPoints(), [&](size_t i) { back[i] = std::sqrt(qb.closest(src.positions[i]).dist2) * 1000.0; });
        dev.insert(dev.end(), back.begin(), back.end());
    }
    const double folded = foldedFaceShare(q, srcBvh);
    const double irregularShare = interior ? double(irregular) / double(interior) : 0.0;
    const double quadShare = after.faces ? double(after.quads) / double(after.faces) : 0.0;
    const double maxDev = dev.empty() ? 0.0 : *std::max_element(dev.begin(), dev.end());
    const double meanDev = dev.empty() ? 0.0 : std::accumulate(dev.begin(), dev.end(), 0.0) / double(dev.size());
    q.modified = true;
    mesh = std::move(q);
    if (!pictureDir.empty()) {
        renderForgeMeshReviewPNG(src, (std::filesystem::path(pictureDir) / "before-density-remesh.png").string());
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-density-remesh.png").string());
    }
    const double p50 = percentile(ratio, 0.5);
    const bool holesOk = after.boundaryEdges <= before.boundaryEdges + before.boundaryEdges / 10 + 8;
    const bool ok = after.faces > 0 && after.nonManifoldEdges == 0 && after.loosePoints == 0 && quadShare >= 0.999 && p50 > 0.75 && p50 < 1.3 && folded < 0.005 && holesOk;
    J rep = {
        {"schema", "forge.density-remesh/1"},
        {"ok", ok},
        {"method", "field"},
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
        {"field", {{"points", n}, {"lattice_points", nc}, {"quad_dominant_share", r3(quadDominantShare)}, {"faces_dropped", dropped},
                   {"holes_filled", holesFilled}, {"non_manifold_faces_dropped", nonManifoldFacesDropped}, {"guided_points", guidedPoints}, {"singularities", singularities}, {"lattice_tears", latticeTears}, {"tears_before", solve.tearsBefore}, {"tears_after", solve.tearsAfter}, {"offset_moves", solve.moves}, {"dense_edges", tri.numEdges()}, {"graph_edges_removed", graphEdgesRemoved}, {"lattice_face_sides", degreeCount}, {"triangle_pairs_merged", trianglePairsMerged}, {"defects_cancelled", defectsCancelled}, {"defect_walk_stops", why}, {"refused_merges", refusedMerges}, {"hierarchy_levels", levels.size()}, {"walk_flipped", flipWalk}}},
        {"max_deviation_mm", r3(maxDev)},
        {"mean_deviation_mm", r3(meanDev)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"source_warnings", sourceWarnings(before)},
        {"seconds", r3(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count())},
        {"next_actions", J::array({"subdivide --smooth", "levels --add", "unwrap"})},
    };
    rep["hint"] = !holesOk ? "The field left open gaps; try --method match, or a smaller --edge-mm."
                  : folded >= 0.005 ? "Some faces fold against the original: details are finer than the quads; raise density there."
                  : ok ? "All quads laid out along a smooth direction field." : "Check quad_share and edge sizes.";
    return rep;
}

} // namespace forge::blender
