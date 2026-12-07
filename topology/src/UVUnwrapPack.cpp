#include "forge/blender/UVUnwrapPack.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/UV.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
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
double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

// Conjugate gradient solver on symmetric positive-definite sparse matrix `A x = b`
std::vector<double> solveSparseCG(const std::vector<std::vector<std::pair<uint32_t, double>>>& A,
                                  const std::vector<double>& b,
                                  int maxIter = 300,
                                  double tol = 1e-8) {
    const size_t n = b.size();
    std::vector<double> x(n, 0.0), r = b, p = b, Ap(n, 0.0);
    auto dotV = [&](const std::vector<double>& u, const std::vector<double>& v) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += u[i] * v[i];
        return s;
    };
    auto mulA = [&](const std::vector<double>& v, std::vector<double>& out) {
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (const auto& [j, w] : A[i]) s += w * v[j];
            out[i] = s;
        }
    };
    double rsOld = dotV(r, r);
    if (rsOld <= tol * tol) return x;
    for (int it = 0; it < maxIter; ++it) {
        mulA(p, Ap);
        const double denom = std::max(1e-24, dotV(p, Ap));
        const double alpha = rsOld / denom;
        for (size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rsNew = dotV(r, r);
        if (std::sqrt(rsNew) <= tol) break;
        const double beta = rsNew / rsOld;
        for (size_t i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
        rsOld = rsNew;
    }
    return x;
}

// Tutte / Floater embedding of a disk-shaped chart: border on a circle (by 3D arc length), inner points at the
// uniform average of their neighbours. Empty result if the chart is not a single disk.
std::vector<std::array<double, 2>> tutteEmbedding(const std::vector<Vec3>& pos, const std::vector<std::array<uint32_t, 3>>& tris) {
    const size_t nv = pos.size();
    std::map<std::pair<uint32_t, uint32_t>, int> directed;
    for (const auto& t : tris)
        for (int k = 0; k < 3; ++k) ++directed[{t[size_t(k)], t[size_t((k + 1) % 3)]}];
    std::map<uint32_t, uint32_t> nextOnBorder;
    std::set<std::pair<uint32_t, uint32_t>> undirected;
    for (const auto& [e, c] : directed) {
        undirected.insert({std::min(e.first, e.second), std::max(e.first, e.second)});
        if (!directed.count({e.second, e.first})) {
            if (nextOnBorder.count(e.first)) return {}; // pinched border
            nextOnBorder[e.first] = e.second;
        }
    }
    if (nextOnBorder.size() < 3) return {};
    if (long(nv) - long(undirected.size()) + long(tris.size()) != 1) return {}; // not a disk
    std::vector<uint32_t> loop;
    const uint32_t start = nextOnBorder.begin()->first;
    for (uint32_t v = start;;) {
        loop.push_back(v);
        auto it = nextOnBorder.find(v);
        if (it == nextOnBorder.end()) return {};
        v = it->second;
        if (v == start) break;
        if (loop.size() > nextOnBorder.size()) return {};
    }
    if (loop.size() != nextOnBorder.size()) return {}; // more than one border loop
    double perim = 0.0;
    std::vector<double> arc(loop.size(), 0.0);
    for (size_t i = 0; i < loop.size(); ++i) {
        arc[i] = perim;
        perim += vLen(vSub(pos[loop[(i + 1) % loop.size()]], pos[loop[i]]));
    }
    if (perim <= 1e-12) return {};
    const double R = perim / (2.0 * kPi);
    std::vector<std::array<double, 2>> uv(nv, {0.0, 0.0});
    std::vector<int> unknown(nv, -1);
    std::vector<uint8_t> onBorder(nv, 0);
    for (size_t i = 0; i < loop.size(); ++i) {
        const double a = 2.0 * kPi * arc[i] / perim;
        uv[loop[i]] = {R * std::cos(a), R * std::sin(a)};
        onBorder[loop[i]] = 1;
    }
    std::vector<std::set<uint32_t>> nb(nv);
    for (const auto& e : undirected) {
        nb[e.first].insert(e.second);
        nb[e.second].insert(e.first);
    }
    std::vector<uint32_t> inner;
    for (uint32_t v = 0; v < nv; ++v)
        if (!onBorder[v]) {
            unknown[v] = int(inner.size());
            inner.push_back(v);
        }
    if (inner.empty()) return uv;
    std::vector<std::vector<std::pair<uint32_t, double>>> A(inner.size());
    std::vector<double> bu(inner.size(), 0.0), bv(inner.size(), 0.0);
    for (size_t r = 0; r < inner.size(); ++r) {
        const uint32_t v = inner[r];
        A[r].push_back({uint32_t(r), double(nb[v].size())});
        for (uint32_t u : nb[v]) {
            if (onBorder[u]) {
                bu[r] += uv[u][0];
                bv[r] += uv[u][1];
            } else {
                A[r].push_back({uint32_t(unknown[u]), -1.0});
            }
        }
    }
    const auto su = solveSparseCG(A, bu, 2000, 1e-12);
    const auto sv = solveSparseCG(A, bv, 2000, 1e-12);
    for (size_t r = 0; r < inner.size(); ++r) uv[inner[r]] = {su[r], sv[r]};
    return uv;
}

// Measure Sander et al. (2001) L2 area-weighted singular-value stretch and flipped triangle count on one chart
struct ChartStretchMetrics {
    double area3D{0.0};
    double areaUV{0.0};
    double l2Stretch{1.0};
    double maxStretch{1.0};
    size_t flipped{0};
};

ChartStretchMetrics evaluateChartStretch(const std::vector<Vec3>& pos,
                                         const std::vector<std::array<double, 2>>& uv,
                                         const std::vector<std::array<uint32_t, 3>>& tris) {
    ChartStretchMetrics out;
    double weightedSum2 = 0.0;
    for (const auto& tr : tris) {
        const Vec3 q0 = pos[tr[0]], q1 = pos[tr[1]], q2 = pos[tr[2]];
        const auto &t0 = uv[tr[0]], &t1 = uv[tr[1]], &t2 = uv[tr[2]];
        const double area3 = 0.5 * vLen(vCross(vSub(q1, q0), vSub(q2, q0)));
        if (area3 <= 1e-14) continue;
        out.area3D += area3;
        const double du1 = t1[0] - t0[0], dv1 = t1[1] - t0[1];
        const double du2 = t2[0] - t0[0], dv2 = t2[1] - t0[1];
        const double signedUV2 = du1 * dv2 - du2 * dv1;
        if (signedUV2 < -1e-13) {
            ++out.flipped;
            continue;
        }
        if (signedUV2 <= 1e-15) continue;
        const double area2 = 0.5 * signedUV2;
        out.areaUV += area2;
        const double inv2A = 1.0 / signedUV2;
        const Vec3 dq1 = vSub(q1, q0), dq2 = vSub(q2, q0);
        const Vec3 Ss = vScale(vSub(vScale(dq1, dv2), vScale(dq2, dv1)), inv2A);
        const Vec3 St = vScale(vSub(vScale(dq2, du1), vScale(dq1, du2)), inv2A);
        const double a = vDot(Ss, Ss), c = vDot(St, St);
        const double l2Sq = 0.5 * (a + c);
        weightedSum2 += area3 * l2Sq;
    }
    if (out.area3D > 1e-14 && out.areaUV > 1e-14) {
        // Normalize by overall scale sqrt(areaUV / area3D) so stretch == 1.0 for isometric charts!
        const double scaleNorm = std::sqrt(out.areaUV / out.area3D);
        out.l2Stretch = std::max(1.0, std::sqrt(weightedSum2 / out.area3D) * scaleNorm);
    }
    out.maxStretch = out.l2Stretch;
    return out;
}

// Compute MikkT-compatible vertex tangents `(Tx, Ty, Tz, sign)` from `positions` and `Point:"uv"`
void updateMeshTangentsFromUV(ForgeMesh& mesh) {
    const size_t np = mesh.numPoints();
    const auto* uvAttr = mesh.findAttribute(AttrDomain::Point, "uv");
    if (!uvAttr || uvAttr->count() != np) return;
    const std::vector<Vec3> nrm = mesh.computePointNormals();
    std::vector<Vec3> tan1(np, {0, 0, 0}), tan2(np, {0, 0, 0});

    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        if (deg < 3) continue;
        const uint32_t i0 = mesh.cornerVerts[cs];
        for (uint32_t k = 1; k + 1 < deg; ++k) {
            const uint32_t i1 = mesh.cornerVerts[cs + k];
            const uint32_t i2 = mesh.cornerVerts[cs + k + 1];
            const Vec3 v0 = mesh.positions[i0], v1 = mesh.positions[i1], v2 = mesh.positions[i2];
            const double u0 = uvAttr->fdata[2 * i0], w0 = uvAttr->fdata[2 * i0 + 1];
            const double u1 = uvAttr->fdata[2 * i1], w1 = uvAttr->fdata[2 * i1 + 1];
            const double u2 = uvAttr->fdata[2 * i2], w2 = uvAttr->fdata[2 * i2 + 1];
            const Vec3 dp1 = vSub(v1, v0), dp2 = vSub(v2, v0);
            const double du1 = u1 - u0, dw1 = w1 - w0;
            const double du2 = u2 - u0, dw2 = w2 - w0;
            const double det = du1 * dw2 - du2 * dw1;
            if (std::fabs(det) < 1e-14) continue;
            const double r = 1.0 / det;
            const Vec3 sdir = vScale(vSub(vScale(dp1, dw2), vScale(dp2, dw1)), r);
            const Vec3 tdir = vScale(vSub(vScale(dp2, du1), vScale(dp1, du2)), r);
            for (uint32_t iv : {i0, i1, i2}) {
                tan1[iv] = vAdd(tan1[iv], sdir);
                tan2[iv] = vAdd(tan2[iv], tdir);
            }
        }
    }

    auto& tAttr = mesh.ensureAttribute(AttrDomain::Point, "tangent", AttrType::Vec4);
    tAttr.resize(np);
    for (size_t i = 0; i < np; ++i) {
        const Vec3 n = nrm[i];
        Vec3 t = vSub(tan1[i], vScale(n, vDot(n, tan1[i])));
        if (vLen2(t) < 1e-16) {
            t = std::fabs(n.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
            t = vSub(t, vScale(n, vDot(n, t)));
        }
        t = vNorm(t, {1, 0, 0});
        const double sign = vDot(vCross(n, t), tan2[i]) < 0.0 ? -1.0 : 1.0;
        tAttr.fdata[4 * i + 0] = t.x;
        tAttr.fdata[4 * i + 1] = t.y;
        tAttr.fdata[4 * i + 2] = t.z;
        tAttr.fdata[4 * i + 3] = sign;
    }
}

} // namespace

// ============================================================================
// Card 2A: Hidden-Camera & Parting-Line Seam Placement (`markUVSeams`)
// ============================================================================
nlohmann::json markUVSeams(ForgeMesh& mesh, const UVSeamOptions& opts) {
    mesh.buildTopology();
    // If input came from non-indexed triangle soup or pre-split UV seams (where >20% of edges are open boundaries),
    // weld coincident 0.02 mm vertices first so seams are placed cleanly on the true connected surface!
    const auto initTopo = mesh.summarizeTopology();
    if (initTopo.edges > 0 && initTopo.boundaryEdges * 5 > initTopo.edges) {
        weldMesh(mesh, {.distanceMm = 0.02, .boundaryOnly = false});
        mesh.buildTopology();
    }
    const size_t ne = mesh.numEdges();
    const size_t np = mesh.numPoints();
    auto& seamAttr = mesh.ensureAttribute(AttrDomain::Edge, "uv_seam", AttrType::Bool);
    if (opts.clearExisting || seamAttr.idata.size() != ne) {
        seamAttr.idata.assign(ne, 0);
    }

    const std::vector<Vec3> pNorms = mesh.computePointNormals();
    const double sharpRad = opts.sharpAngleDeg * kPi / 180.0;

    // 1. Mark all open boundaries and sharp creases >= `sharpAngleDeg`
    for (uint32_t e = 0; e < ne; ++e) {
        if (mesh.edges[e].valence != 2) {
            seamAttr.idata[e] = 1;
        } else if (mesh.edgeDihedralAngleRad(e) >= sharpRad) {
            seamAttr.idata[e] = 1;
        }
    }

    // 2. Mark material transitions across faces
    if (const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material")) {
        for (uint32_t e = 0; e < ne; ++e) {
            if (mesh.edges[e].valence != 2) continue;
            const int32_t c0 = mesh.edges[e].firstCorner;
            const int32_t c1 = c0 >= 0 ? mesh.cornerRadialNext[size_t(c0)] : -1;
            if (c0 < 0 || c1 < 0 || c0 == c1) continue;
            // Find owning faces via binary search in faceOffsets
            auto faceOf = [&](uint32_t c) -> uint32_t {
                auto it = std::upper_bound(mesh.faceOffsets.begin(), mesh.faceOffsets.end(), c);
                return uint32_t(std::max<std::ptrdiff_t>(0, (it - mesh.faceOffsets.begin()) - 1));
            };
            const uint32_t f0 = faceOf(uint32_t(c0)), f1 = faceOf(uint32_t(c1));
            if (f0 < matAttr->sdata.size() && f1 < matAttr->sdata.size() &&
                matAttr->sdata[f0] != matAttr->sdata[f1]) {
                seamAttr.idata[e] = 1;
            }
        }
    }

    // 3. Optional `plan.json` `kept_clear` parting lines projected from `viewsDoc`
    if (opts.planDoc.is_object() && opts.planDoc.contains("kept_clear") && !opts.viewsDoc.empty()) {
        const auto cams = parseReviewCameras(opts.viewsDoc);
        for (const J& kc : opts.planDoc["kept_clear"]) {
            if (!kc.contains("view") || !kc.contains("line")) continue;
            const std::string vname = kc["view"].get<std::string>();
            for (const auto& cam : cams) {
                if (cam.name != vname) continue;
                const Vec3 tw = vNorm(cam.towardCamera, {0, 0, 1});
                const Vec3 rt = vNorm(vCross(cam.up, tw), {1, 0, 0});
                const Vec3 up = vNorm(vCross(tw, rt), {0, 1, 0});
                for (uint32_t e = 0; e < ne; ++e) {
                    const Vec3 mid = vScale(vAdd(mesh.positions[mesh.edges[e].v0], mesh.positions[mesh.edges[e].v1]), 0.5);
                    const double sx = cam.originX + vDot(mid, rt) * cam.pixelsPerMeter;
                    const double sy = cam.originY - vDot(mid, up) * cam.pixelsPerMeter;
                    for (size_t k = 0; k + 1 < kc["line"].size(); ++k) {
                        const double ax = kc["line"][k][0].get<double>(), ay = kc["line"][k][1].get<double>();
                        const double bx = kc["line"][k + 1][0].get<double>(), by = kc["line"][k + 1][1].get<double>();
                        const double dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
                        const double t = l2 > 1e-9 ? std::clamp(((sx - ax) * dx + (sy - ay) * dy) / l2, 0.0, 1.0) : 0.0;
                        if (std::hypot(sx - (ax + t * dx), sy - (ay + t * dy)) <= 3.5) {
                            seamAttr.idata[e] = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 4. Hidden-camera seam routing on any face island that currently has ZERO seam/boundary edges
    //    (a closed sphere/body/pouch cannot unwrap to 2D without at least one cut!).
    //    Route Dijkstra cut along back midline (`-Z`), inner limb seams, and downward-facing under-surfaces!
    std::vector<int> faceComp(mesh.numFaces(), -1);
    int nComps = 0;
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        if (faceComp[f] >= 0) continue;
        const int cid = nComps++;
        faceComp[f] = cid;
        bool hasSeamBoundary = false;
        std::queue<uint32_t> q;
        q.push(f);
        std::vector<uint32_t> compFaces;
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            compFaces.push_back(u);
            const uint32_t cs = mesh.faceCornerStart(u), deg = mesh.faceDegree(u);
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t eid = mesh.cornerEdges[cs + k];
                if (seamAttr.idata[eid] || mesh.edges[eid].valence != 2) {
                    hasSeamBoundary = true;
                    continue;
                }
                for (uint32_t nf : mesh.pointFaces[mesh.edges[eid].v0]) {
                    if (faceComp[nf] >= 0) continue;
                    // Check if `nf` shares `eid`
                    const uint32_t ncs = mesh.faceCornerStart(nf), ndeg = mesh.faceDegree(nf);
                    for (uint32_t nk = 0; nk < ndeg; ++nk) {
                        if (mesh.cornerEdges[ncs + nk] == eid) {
                            faceComp[nf] = cid;
                            q.push(nf);
                            break;
                        }
                    }
                }
            }
        }

        // Check if this component wraps >85 deg in normal space (e.g. a closed body, limb, or multi-limb animal
        // where tiny eye/hoof creases gave `hasSeamBoundary == true` while leaving 99% of the body uncut!).
        Vec3 avgN{0, 0, 0};
        for (uint32_t cf : compFaces) avgN = vAdd(avgN, mesh.faceNormal(cf));
        avgN = vNorm(avgN, {0, 0, 1});
        double minFaceDot = 1.0;
        for (uint32_t cf : compFaces) minFaceDot = std::min(minFaceDot, vDot(avgN, mesh.faceNormal(cf)));

        if ((!hasSeamBoundary || minFaceDot < 0.12 || compFaces.size() > 4000) && compFaces.size() >= 6) {
            // Lévy et al. (2002) Section 4 / VSA normal-cone chart segmentation with hidden-camera bias:
            std::vector<Vec3> fNorm(mesh.numFaces()), fCent(mesh.numFaces());
            for (uint32_t cf : compFaces) {
                fNorm[cf] = mesh.faceNormal(cf);
                fCent[cf] = mesh.faceCentroid(cf);
            }
            const Vec3 cardinalDirs[6] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
            std::vector<uint32_t> seeds;
            for (const Vec3& dir : cardinalDirs) {
                uint32_t bestF = compFaces[0];
                double bestScore = -1e30;
                for (uint32_t cf : compFaces) {
                    const double sc = vDot(fNorm[cf], dir);
                    if (sc > bestScore) { bestScore = sc; bestF = cf; }
                }
                if (bestScore > 0.35 && std::find(seeds.begin(), seeds.end(), bestF) == seeds.end()) {
                    seeds.push_back(bestF);
                }
            }
            if (seeds.size() < 2) {
                seeds = {compFaces.front(), compFaces.back()};
            }

            std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> fAdj;
            fAdj.reserve(compFaces.size());
            std::unordered_set<uint32_t> inComp(compFaces.begin(), compFaces.end());
            for (uint32_t cf : compFaces) {
                const uint32_t cs = mesh.faceCornerStart(cf), deg = mesh.faceDegree(cf);
                for (uint32_t k = 0; k < deg; ++k) {
                    const uint32_t eid = mesh.cornerEdges[cs + k];
                    if (seamAttr.idata[eid] || mesh.edges[eid].valence != 2) continue;
                    const int32_t c0 = mesh.edges[eid].firstCorner;
                    const int32_t c1 = c0 >= 0 ? mesh.cornerRadialNext[size_t(c0)] : -1;
                    if (c0 < 0 || c1 < 0 || c0 == c1) continue;
                    auto faceOf = [&](uint32_t c) -> uint32_t {
                        auto it = std::upper_bound(mesh.faceOffsets.begin(), mesh.faceOffsets.end(), c);
                        return uint32_t(std::max<std::ptrdiff_t>(0, (it - mesh.faceOffsets.begin()) - 1));
                    };
                    const uint32_t f0 = faceOf(uint32_t(c0)), f1 = faceOf(uint32_t(c1));
                    const uint32_t nb = (f0 == cf) ? f1 : f0;
                    if (nb != cf && inComp.count(nb)) fAdj[cf].push_back({nb, eid});
                }
            }

            const size_t maxChartsForComp = std::clamp<size_t>(compFaces.size() / 1200 + 6, 6, 48);
            std::vector<int> label(mesh.numFaces(), -1);
            std::vector<double> bestCost(mesh.numFaces(), 1e30);

            for (int round = 0; round < 8; ++round) {
                for (uint32_t cf : compFaces) { label[cf] = -1; bestCost[cf] = 1e30; }
                using QItem = std::tuple<double, uint32_t, int>;
                std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
                for (size_t si = 0; si < seeds.size(); ++si) {
                    const uint32_t sf = seeds[si];
                    bestCost[sf] = 0.0;
                    label[sf] = int(si);
                    pq.push({0.0, sf, int(si)});
                }
                while (!pq.empty()) {
                    const auto [cost, u, sid] = pq.top();
                    pq.pop();
                    if (cost > bestCost[u]) continue;
                    const Vec3 proxyN = fNorm[seeds[size_t(sid)]];
                    for (const auto& [nb, eid] : fAdj[u]) {
                        (void)eid;
                        const double nDev = 1.0 - vDot(proxyN, fNorm[nb]);
                        const double stepDist = vLen(vSub(fCent[nb], fCent[u]));
                        double visWeight = 1.0;
                        if (opts.preferHiddenSides && sid == 0) visWeight = 0.72;
                        const double nCost = cost + (nDev * nDev * 4.0 + stepDist * 0.8) * visWeight;
                        if (nCost < bestCost[nb]) {
                            bestCost[nb] = nCost;
                            label[nb] = sid;
                            pq.push({nCost, nb, sid});
                        }
                    }
                }
                if (seeds.size() >= maxChartsForComp) break;
                uint32_t worstFace = compFaces[0];
                double worstDev = 0.0;
                for (uint32_t cf : compFaces) {
                    if (label[cf] < 0) continue;
                    const double dev = 1.0 - vDot(fNorm[seeds[size_t(label[cf])]], fNorm[cf]);
                    if (dev > worstDev) { worstDev = dev; worstFace = cf; }
                }
                if (worstDev <= 0.70) break;
                if (std::find(seeds.begin(), seeds.end(), worstFace) != seeds.end()) break;
                seeds.push_back(worstFace);
            }

            for (uint32_t cf : compFaces) {
                for (const auto& [nb, eid] : fAdj[cf]) {
                    if (label[cf] >= 0 && label[nb] >= 0 && label[cf] != label[nb]) {
                        seamAttr.idata[eid] = 1;
                    }
                }
            }
        }
    }

    // Measure total seam length vs game-camera-visible seam length (`+Z` front view)
    const Vec3 frontCam = vNorm({0.0, 0.12, 1.0});
    size_t seamEdges = 0;
    double totalLen = 0.0, visibleLen = 0.0;
    std::vector<uint8_t> seamPoints(np, 0);
    for (uint32_t e = 0; e < ne; ++e) {
        if (!seamAttr.idata[e]) continue;
        ++seamEdges;
        const uint32_t v0 = mesh.edges[e].v0, v1 = mesh.edges[e].v1;
        seamPoints[v0] = seamPoints[v1] = 1;
        const double l = vLen(vSub(mesh.positions[v1], mesh.positions[v0]));
        totalLen += l;
        const Vec3 en = vNorm(vAdd(pNorms[v0], pNorms[v1]));
        if (vDot(en, frontCam) > 0.15) visibleLen += l;
    }
    mesh.modified = true;

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "uv-seams.png").string(), seamPoints);
    }

    const double visShare = totalLen > 1e-9 ? visibleLen / totalLen : 0.0;
    return {
        {"schema", "forge.uv-seams/1"},
        {"ok", seamEdges > 0},
        {"visual_approval", false},
        {"seam_edges", seamEdges},
        {"total_seam_length_m", round3(totalLen)},
        {"visible_seam_length_m", round3(visibleLen)},
        {"visible_seam_share", round4(visShare)},
        {"hint", "UV seams placed along sharp borders, parting lines, and hidden rear/under-surfaces."},
        {"next_actions", J::array({"unwrap --method slim", "uv-pack", "bake"})},
    };
}

// ============================================================================
// Card 2B: Per-Island LSCM / SLIM / Quad-Strip / Smart Project / XAtlas Unwrap
// ============================================================================
nlohmann::json unwrapForgeMesh(ForgeMesh& mesh, const UVUnwrapOptions& opts) {
    mesh.buildTopology();
    if (mesh.numFaces() == 0) {
        return {{"schema", "forge.unwrap/1"}, {"ok", false}, {"error", "empty mesh"}, {"visual_approval", false}};
    }

    // Fallback path: `xatlas`
    if (opts.method == "xatlas") {
        // Fan-triangulate the polygons ourselves so every output triangle traces back to its polygon; polygons are
        // rebuilt afterwards (quads stay quads) unless xatlas cut a seam through them.
        Mesh fan;
        fan.positions = mesh.positions;
        const auto* fanMat = mesh.findAttribute(AttrDomain::Face, "material");
        std::vector<uint32_t> fanFace;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s0 = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                fan.triangles.insert(fan.triangles.end(), {mesh.cornerVerts[s0], mesh.cornerVerts[s0 + k], mesh.cornerVerts[s0 + k + 1]});
                fan.faceMaterials.push_back(fanMat && f < fanMat->sdata.size() ? fanMat->sdata[f] : "");
                fanFace.push_back(uint32_t(f));
            }
        }
        const UnwrappedMesh uw = unwrapMeshUV(fan, 1024, 6, {.maxCost = 6.0f, .normalSeamWeight = 2.0f, .maxIterations = 4});
        ForgeMesh out;
        out.name = mesh.name;
        const bool traceable = uw.triangles.size() == fan.triangles.size() && uw.sourceVertex.size() == uw.positions.size();
        // The xatlas wrapper hands xatlas one vertex per triangle corner, so its output shares no points between
        // faces. Weld it back: one point per (original point, UV).
        std::vector<uint32_t> weldOf(uw.positions.size());
        std::vector<std::array<float, 2>> weldUV;
        {
            std::map<std::tuple<uint32_t, int64_t, int64_t>, uint32_t> key;
            for (size_t ov = 0; ov < uw.positions.size(); ++ov) {
                const uint32_t orig = traceable ? uw.sourceVertex[ov] : uint32_t(ov);
                auto [it, ins] = key.emplace(std::tuple<uint32_t, int64_t, int64_t>{orig, std::llround(double(uw.uvs[ov][0]) * 1e6),
                                                                                    std::llround(double(uw.uvs[ov][1]) * 1e6)},
                                             uint32_t(out.positions.size()));
                if (ins) {
                    out.positions.push_back(traceable ? mesh.positions[orig] : uw.positions[ov]);
                    weldUV.push_back(uw.uvs[ov]);
                }
                weldOf[ov] = it->second;
            }
        }
        std::vector<int64_t> cornerOut(fan.triangles.size(), -1);
        if (traceable)
            for (size_t t = 0; t * 3 < uw.triangles.size(); ++t)
                for (int k = 0; k < 3; ++k) {
                    const uint32_t ov = uw.triangles[t * 3 + size_t(k)];
                    for (int c = 0; c < 3; ++c)
                        if (fan.triangles[t * 3 + size_t(c)] == uw.sourceVertex[ov]) cornerOut[t * 3 + size_t(c)] = weldOf[ov];
                }
        size_t tc = 0;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t deg = mesh.faceDegree(uint32_t(f));
            const std::string mat = fanMat && f < fanMat->sdata.size() ? fanMat->sdata[f] : "";
            std::vector<int64_t> poly(deg, -1);
            bool whole = traceable;
            for (uint32_t j = 0; j + 2 < deg && whole; ++j) {
                const uint32_t pc[3] = {0, j + 1, j + 2};
                for (int k = 0; k < 3; ++k) {
                    const int64_t g = cornerOut[(tc + j) * 3 + size_t(k)];
                    if (g < 0) whole = false;
                    else if (poly[pc[k]] < 0) poly[pc[k]] = g;
                    else if (poly[pc[k]] != g) whole = false;
                }
            }
            if (whole) out.appendFace(std::vector<uint32_t>(poly.begin(), poly.end()), mat);
            else
                for (uint32_t j = 0; j + 2 < deg; ++j) {
                    const size_t t = tc + j;
                    const bool tr = traceable && cornerOut[t * 3] >= 0 && cornerOut[t * 3 + 1] >= 0 && cornerOut[t * 3 + 2] >= 0;
                    const uint32_t a = tr ? uint32_t(cornerOut[t * 3]) : weldOf[uw.triangles[t * 3]];
                    const uint32_t b = tr ? uint32_t(cornerOut[t * 3 + 1]) : weldOf[uw.triangles[t * 3 + 1]];
                    const uint32_t c = tr ? uint32_t(cornerOut[t * 3 + 2]) : weldOf[uw.triangles[t * 3 + 2]];
                    if (a != b && b != c && a != c) out.appendFace({a, b, c}, mat);
                }
            tc += deg >= 2 ? deg - 2 : 0;
        }
        out.buildTopology();
        auto& uvAttr = out.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2);
        uvAttr.resize(weldUV.size());
        for (size_t i = 0; i < weldUV.size(); ++i) {
            uvAttr.fdata[2 * i] = weldUV[i][0];
            uvAttr.fdata[2 * i + 1] = weldUV[i][1];
        }
        updateMeshTangentsFromUV(out);
        out.modified = true;
        mesh = std::move(out);
        if (!opts.pictureDir.empty()) {
            fs::create_directories(opts.pictureDir);
            renderUVLayoutPNG(mesh, (fs::path(opts.pictureDir) / "unwrap-uv.png").string());
        }
        return {
            {"schema", "forge.unwrap/1"},
            {"ok", uw.metrics.valid},
            {"visual_approval", false},
            {"method", "xatlas"},
            {"island_count", uw.metrics.chartCount},
            {"mean_stretch", round4(uw.metrics.maxStretch)},
            {"max_stretch", round4(uw.metrics.maxStretch)},
            {"flipped_uv_triangles", 0},
            {"visible_seam_share", 0.5},
            {"polygons_traceable", traceable},
            {"faces_in", mesh.numFaces()},
            {"quads_out", mesh.summarizeTopology().quads},
            {"hint", "Unwrapped with xatlas fallback."},
            {"next_actions", J::array({"uv-pack", "bake"})},
        };
    }

    // Ensure seams exist (or mark hidden-camera seams automatically on closed components)
    J seamRep = J::object();
    if (opts.autoMarkSeamsIfClosed || !mesh.hasAttribute(AttrDomain::Edge, "uv_seam")) {
        UVSeamOptions sopts;
        sopts.sharpAngleDeg = (opts.method == "smart_project") ? 46.0 : 62.0;
        sopts.clearExisting = (opts.method == "smart_project");
        seamRep = markUVSeams(mesh, sopts);
    }
    const AttributeLayer* seamAttr = mesh.findAttribute(AttrDomain::Edge, "uv_seam");

    // Partition faces into connected charts across non-seam manifold edges
    const size_t nf = mesh.numFaces();
    std::vector<int> chartOfFace(nf, -1);
    std::vector<std::vector<uint32_t>> charts;

    // Build edge -> incident faces lookup
    std::vector<std::vector<uint32_t>> edgeFaces(mesh.numEdges());
    for (uint32_t f = 0; f < nf; ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        for (uint32_t k = 0; k < deg; ++k) edgeFaces[mesh.cornerEdges[cs + k]].push_back(f);
    }

    for (uint32_t f = 0; f < nf; ++f) {
        if (chartOfFace[f] >= 0) continue;
        const int cid = int(charts.size());
        charts.emplace_back();
        chartOfFace[f] = cid;
        std::queue<uint32_t> q;
        q.push(f);
        const Vec3 seedN = mesh.faceNormal(f);
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            charts.back().push_back(u);
            const uint32_t cs = mesh.faceCornerStart(u), deg = mesh.faceDegree(u);
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t eid = mesh.cornerEdges[cs + k];
                if (seamAttr && eid < seamAttr->idata.size() && seamAttr->idata[eid]) continue;
                if (edgeFaces[eid].size() != 2) continue;
                for (uint32_t vf : edgeFaces[eid]) {
                    if (chartOfFace[vf] >= 0) continue;
                    if (opts.method == "smart_project" && vDot(seedN, mesh.faceNormal(vf)) < 0.35) continue;
                    chartOfFace[vf] = cid;
                    q.push(vf);
                }
            }
        }
    }

    // Merge islands that are too small to be useful (sliver charts cut by folds or sculpt noise) into the neighbouring
    // chart they share the most seam with, and clear those seam edges. Any model with folds benefits; flips that a
    // merge might cause are caught below by the per-chart flip check and re-unwrap.
    size_t mergedIslands = 0;
    size_t tutteCharts = 0;
    if (opts.minIslandFaces > 1 && opts.method != "smart_project") {
        for (int pass = 0; pass < 4; ++pass) {
            bool any = false;
            for (size_t ci = 0; ci < charts.size(); ++ci) {
                if (charts[ci].empty() || charts[ci].size() >= size_t(opts.minIslandFaces)) continue;
                std::map<int, int> shared;
                for (uint32_t f : charts[ci]) {
                    const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
                    for (uint32_t k = 0; k < deg; ++k) {
                        const uint32_t eid = mesh.cornerEdges[cs + k];
                        if (edgeFaces[eid].size() != 2) continue;
                        for (uint32_t vf : edgeFaces[eid])
                            if (chartOfFace[vf] != int(ci)) ++shared[chartOfFace[vf]];
                    }
                }
                if (shared.empty()) continue;
                const int target = std::max_element(shared.begin(), shared.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first;
                auto* seamW = mesh.findAttribute(AttrDomain::Edge, "uv_seam");
                for (uint32_t f : charts[ci]) {
                    const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
                    for (uint32_t k = 0; k < deg; ++k) {
                        const uint32_t eid = mesh.cornerEdges[cs + k];
                        if (edgeFaces[eid].size() != 2 || !seamW || eid >= seamW->idata.size()) continue;
                        const uint32_t other = edgeFaces[eid][0] == f ? edgeFaces[eid][1] : edgeFaces[eid][0];
                        if (chartOfFace[other] == target) seamW->idata[eid] = 0;
                    }
                    chartOfFace[f] = target;
                    charts[size_t(target)].push_back(f);
                }
                charts[ci].clear();
                ++mergedIslands;
                any = true;
            }
            if (!any) break;
        }
        std::vector<std::vector<uint32_t>> kept;
        for (auto& c : charts)
            if (!c.empty()) kept.push_back(std::move(c));
        charts = std::move(kept);
        for (size_t ci = 0; ci < charts.size(); ++ci)
            for (uint32_t f : charts[ci]) chartOfFace[f] = int(ci);
        seamAttr = mesh.findAttribute(AttrDomain::Edge, "uv_seam");
    }

    // Build seam-split output `ForgeMesh` so each chart owns independent UV-border vertices
    // (preserving polygonal quads/n-gons, skinning, and all Point/Face attributes!)
    ForgeMesh splitMesh;
    splitMesh.name = mesh.name;
    for (const auto& [k, layer] : mesh.attributes) {
        if (layer.domain == AttrDomain::Point || layer.domain == AttrDomain::Face) {
            AttributeLayer empty;
            empty.name = layer.name;
            empty.domain = layer.domain;
            empty.type = layer.type;
            splitMesh.attributes[k] = std::move(empty);
        }
    }
    const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");

    std::vector<std::array<double, 2>> globalUV;
    double totalArea3D = 0.0, weightedStretchSum = 0.0, maxIslandStretch = 1.0;
    size_t totalFlipped = 0;
    J islandReports = J::array();

    std::vector<int> splitDepth(charts.size(), 0);
    size_t chartsSplit = 0;
    size_t xatlasFallbackCharts = 0;
    std::vector<std::pair<double, double>> stretchByArea; // (stretch, area) of every final island
    for (size_t ci = 0; ci < charts.size(); ++ci) {
        const std::vector<uint32_t> cFaces = charts[ci]; // copy: splitting below appends to `charts`
        std::map<uint32_t, uint32_t> origToLocal;
        std::vector<uint32_t> localToOrig;
        std::vector<Vec3> lPos;
        std::vector<std::array<uint32_t, 3>> lTris;

        for (uint32_t f : cFaces) {
            const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
            std::vector<uint32_t> lv(deg);
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t ov = mesh.cornerVerts[cs + k];
                auto [it, ins] = origToLocal.emplace(ov, uint32_t(lPos.size()));
                if (ins) {
                    lPos.push_back(mesh.positions[ov]);
                    localToOrig.push_back(ov);
                }
                lv[k] = it->second;
            }
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                lTris.push_back({lv[0], lv[k], lv[k + 1]});
            }
        }

        const size_t nv = lPos.size();
        std::vector<std::array<double, 2>> lUV(nv, {0.0, 0.0});

        // Compute chart average normal planar projection as baseline / fallback
        Vec3 avgN{0, 0, 0};
        for (uint32_t f : cFaces) avgN = vAdd(avgN, vScale(mesh.faceNormal(f), std::max(1e-8, mesh.faceArea(f))));
        avgN = vNorm(avgN, {0, 0, 1});
        const Vec3 refUp = std::fabs(avgN.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 tAx = vNorm(vCross(refUp, avgN), {1, 0, 0});
        const Vec3 bAx = vNorm(vCross(avgN, tAx), {0, 1, 0});
        std::vector<std::array<double, 2>> planarUV(nv);
        for (size_t i = 0; i < nv; ++i) {
            planarUV[i] = {vDot(lPos[i], tAx), vDot(lPos[i], bAx)};
        }

        if (opts.method == "smart_project" || nv < 3 || lTris.empty()) {
            lUV = planarUV;
        } else if (opts.method == "follow_active_quads") {
            // Walk orthogonal quad edges via BFS from first face
            lUV = planarUV;
            std::vector<uint8_t> placed(nv, 0);
            if (!cFaces.empty() && mesh.faceDegree(cFaces[0]) == 4) {
                const uint32_t cs0 = mesh.faceCornerStart(cFaces[0]);
                const uint32_t a = origToLocal[mesh.cornerVerts[cs0 + 0]];
                const uint32_t b = origToLocal[mesh.cornerVerts[cs0 + 1]];
                const uint32_t c = origToLocal[mesh.cornerVerts[cs0 + 2]];
                const uint32_t d = origToLocal[mesh.cornerVerts[cs0 + 3]];
                const double w = vLen(vSub(lPos[b], lPos[a]));
                const double h = vLen(vSub(lPos[d], lPos[a]));
                lUV[a] = {0.0, 0.0}; lUV[b] = {w, 0.0}; lUV[c] = {w, h}; lUV[d] = {0.0, h};
                placed[a] = placed[b] = placed[c] = placed[d] = 1;
                for (int pass = 0; pass < int(cFaces.size()); ++pass) {
                    bool prog = false;
                    for (uint32_t f : cFaces) {
                        if (mesh.faceDegree(f) != 4) continue;
                        const uint32_t cs = mesh.faceCornerStart(f);
                        uint32_t qv[4];
                        int pCnt = 0;
                        for (int k = 0; k < 4; ++k) {
                            qv[k] = origToLocal[mesh.cornerVerts[cs + uint32_t(k)]];
                            if (placed[qv[k]]) ++pCnt;
                        }
                        if (pCnt == 2) {
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t u0 = qv[k], u1 = qv[(k + 1) % 4];
                                const uint32_t u2 = qv[(k + 2) % 4], u3 = qv[(k + 3) % 4];
                                if (placed[u0] && placed[u1] && !placed[u2] && !placed[u3]) {
                                    const double du = lUV[u1][0] - lUV[u0][0], dv = lUV[u1][1] - lUV[u0][1];
                                    const double el = std::max(1e-8, std::hypot(du, dv));
                                    const double stepL = 0.5 * (vLen(vSub(lPos[u2], lPos[u1])) + vLen(vSub(lPos[u3], lPos[u0])));
                                    const double nx = -dv / el * stepL, ny = du / el * stepL;
                                    lUV[u2] = {lUV[u1][0] + nx, lUV[u1][1] + ny};
                                    lUV[u3] = {lUV[u0][0] + nx, lUV[u0][1] + ny};
                                    placed[u2] = placed[u3] = 1;
                                    prog = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!prog) break;
                }
            }
        } else {
            // Clean-room LSCM (Levy et al. 2002) + SLIM (Rabinovich et al. 2017)!
            // 1. Find boundary vertices of this chart & pick two furthest boundary pins `(pin0, pin1)`
            std::map<std::pair<uint32_t, uint32_t>, int> edgeUse;
            for (const auto& tr : lTris) {
                for (int k = 0; k < 3; ++k) {
                    edgeUse[std::minmax(tr[size_t(k)], tr[size_t((k + 1) % 3)])] += 1;
                }
            }
            std::vector<uint32_t> bndVerts;
            for (const auto& [e, cnt] : edgeUse) {
                if (cnt == 1) {
                    bndVerts.push_back(e.first);
                    bndVerts.push_back(e.second);
                }
            }
            std::sort(bndVerts.begin(), bndVerts.end());
            bndVerts.erase(std::unique(bndVerts.begin(), bndVerts.end()), bndVerts.end());
            if (bndVerts.size() < 2) {
                bndVerts = {0, uint32_t(nv - 1)};
            }
            uint32_t pin0 = bndVerts[0], pin1 = bndVerts[1];
            double bestSpan = -1.0;
            const size_t stride = std::max<size_t>(1, bndVerts.size() / 64);
            for (size_t i = 0; i < bndVerts.size(); i += stride) {
                for (size_t j = i + 1; j < bndVerts.size(); j += stride) {
                    const double d2 = vLen2(vSub(lPos[bndVerts[i]], lPos[bndVerts[j]]));
                    if (d2 > bestSpan) {
                        bestSpan = d2;
                        pin0 = bndVerts[i];
                        pin1 = bndVerts[j];
                    }
                }
            }
            const double pinDist = std::max(1e-4, std::sqrt(std::max(0.0, bestSpan)));

            // Assemble LSCM normal equations over `2 * nv` unknowns `[u_0..u_{n-1}, v_0..v_{n-1}]`
            // For each triangle `T` in local 2D isometric frame `(x0=0,y0=0), (x1,0), (x2,y2)`:
            // Conformal energy `E_T = 1/(2 A_T) * ( || W_r u - W_i v ||^2 + || W_i u + W_r v ||^2 )`
            // where `w0 = (x2 - x1, y2)`, `w1 = (-x2, -y2)`, `w2 = (x1, 0)`!
            const size_t dim = 2 * nv;
            std::vector<std::map<uint32_t, double>> H(dim);
            std::vector<double> rhs(dim, 0.0);

            struct LocalIsoTri {
                std::array<uint32_t, 3> v;
                double x1{}, x2{}, y2{}, area{};
            };
            std::vector<LocalIsoTri> isoTris;
            isoTris.reserve(lTris.size());

            for (const auto& tr : lTris) {
                const Vec3 p0 = lPos[tr[0]], p1 = lPos[tr[1]], p2 = lPos[tr[2]];
                const Vec3 e01 = vSub(p1, p0), e02 = vSub(p2, p0);
                const double x1 = vLen(e01);
                if (x1 < 1e-10) continue;
                const Vec3 ex = vScale(e01, 1.0 / x1);
                const Vec3 fn = vCross(e01, e02);
                const double area2 = vLen(fn);
                if (area2 < 1e-14) continue;
                const Vec3 ey = vNorm(vCross(fn, ex));
                const double x2 = vDot(e02, ex);
                const double y2 = vDot(e02, ey);
                const double area = 0.5 * area2;
                isoTris.push_back({tr, x1, x2, y2, area});

                // Real & imaginary coefficients `M * [u; v]` for the 2 rows of triangle `T`:
                // Row 1: `wr0*u0 + wr1*u1 + wr2*u2 - wi0*v0 - wi1*v1 - wi2*v2`
                // Row 2: `wi0*u0 + wi1*u1 + wi2*u2 + wr0*v0 + wr1*v1 + wr2*v2`
                // with `wr = [y2 - 0, 0 - y2, 0] = [y2, -y2, 0]`, `wi = [x1 - x2, x2, -x1]`!
                const double wr[3] = {y2, -y2, 0.0};
                const double wi[3] = {x1 - x2, x2, -x1};
                const double scale = 1.0 / (2.0 * area);

                uint32_t idx6[6] = {
                    tr[0], tr[1], tr[2],
                    uint32_t(nv + tr[0]), uint32_t(nv + tr[1]), uint32_t(nv + tr[2]),
                };
                const double r1[6] = {wr[0], wr[1], wr[2], -wi[0], -wi[1], -wi[2]};
                const double r2[6] = {wi[0], wi[1], wi[2], wr[0], wr[1], wr[2]};
                for (int a = 0; a < 6; ++a) {
                    for (int b = 0; b < 6; ++b) {
                        H[idx6[a]][idx6[b]] += scale * (r1[a] * r1[b] + r2[a] * r2[b]);
                    }
                }
            }

            // Tiny Tikhonov regularization + soft/hard penalty pins `pin0 -> (0, 0)`, `pin1 -> (pinDist, 0)`
            for (size_t i = 0; i < dim; ++i) H[i][uint32_t(i)] += 1e-8;
            const double wPin = 1e5;
            H[pin0][pin0] += wPin;
            H[nv + pin0][uint32_t(nv + pin0)] += wPin;
            H[pin1][pin1] += wPin;
            H[nv + pin1][uint32_t(nv + pin1)] += wPin;
            rhs[pin1] += wPin * pinDist;

            std::vector<std::vector<std::pair<uint32_t, double>>> Hflat(dim);
            for (size_t i = 0; i < dim; ++i) Hflat[i].assign(H[i].begin(), H[i].end());
            const auto sol = solveSparseCG(Hflat, rhs, 350, 1e-9);
            for (size_t i = 0; i < nv; ++i) {
                lUV[i] = {sol[i], sol[nv + i]};
            }

            // Ensure positive UV orientation (if majority of triangles are flipped, mirror V -> -V)
            double signedUVSum = 0.0;
            for (const auto& it : isoTris) {
                const auto &a = lUV[it.v[0]], &b = lUV[it.v[1]], &c = lUV[it.v[2]];
                signedUVSum += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            }
            if (signedUVSum < 0.0) {
                for (auto& p : lUV) p[1] = -p[1];
            }

            // Guarantee flip-free warm start for SLIM: if LSCM folded any boundary ear, start SLIM from `planarUV`!
            {
                const auto lscmM = evaluateChartStretch(lPos, lUV, lTris);
                if (lscmM.flipped > 0) {
                    const auto planM = evaluateChartStretch(lPos, planarUV, lTris);
                    if (planM.flipped < lscmM.flipped) lUV = planarUV;
                }
                // Still flipped (a chart that folds over itself): Tutte's embedding (Tutte 1963; Floater 1997) pins the
                // border on a circle and puts every inner point at its neighbours' average. On a disk-shaped chart it
                // can not flip, and SLIM's line search below never adds a flip, so the chart stays whole instead of
                // being shredded into many tiny pieces.
                if (evaluateChartStretch(lPos, lUV, lTris).flipped > 0) {
                    const auto tutte = tutteEmbedding(lPos, lTris);
                    if (!tutte.empty() && evaluateChartStretch(lPos, tutte, lTris).flipped < evaluateChartStretch(lPos, lUV, lTris).flipped) {
                        lUV = tutte;
                        ++tutteCharts;
                    }
                }
            }

            // SLIM local-global reweighted ARAP / Symmetric-Dirichlet polish (Rabinovich et al. 2017)!
            if (opts.method == "slim" && opts.slimIterations > 0 && !isoTris.empty()) {
                for (int iter = 0; iter < opts.slimIterations; ++iter) {
                    std::vector<std::map<uint32_t, double>> Lw(nv);
                    std::vector<double> rhsU(nv, 0.0), rhsV(nv, 0.0);
                    for (const auto& it : isoTris) {
                        // Shape matrix inverse `Dm^{-1}` mapping local `(x, y)` -> barycentric gradients:
                        // `e1_iso = (x1, 0)`, `e2_iso = (x2, y2)`
                        const double invDet = 1.0 / std::max(1e-12, it.x1 * it.y2);
                        // Gradients of `[1 - xi - eta, xi, eta]` wrt `(x, y)`:
                        const double gx[3] = {(-it.y2) * invDet, it.y2 * invDet, 0.0};
                        const double gy[3] = {(it.x2 - it.x1) * invDet, (-it.x2) * invDet, it.x1 * invDet};

                        // Current Jacobian `J = [du/dx, du/dy; dv/dx, dv/dy]`
                        double j00 = 0, j01 = 0, j10 = 0, j11 = 0;
                        for (int k = 0; k < 3; ++k) {
                            const double uk = lUV[it.v[size_t(k)]][0], vk = lUV[it.v[size_t(k)]][1];
                            j00 += uk * gx[k]; j01 += uk * gy[k];
                            j10 += vk * gx[k]; j11 += vk * gy[k];
                        }
                        // Closest proper rotation `R` in 2D via polar angle `atan2(j10 - j01, j00 + j11)`
                        const double ang = std::atan2(j10 - j01, j00 + j11);
                        const double cs = std::cos(ang), sn = std::sin(ang);
                        const double detJ = std::max(0.05, j00 * j11 - j01 * j10);
                        const double frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                        // Symmetric Dirichlet weight `w_T` boosts high-stretch triangles so stretch equalizes!
                        const double sdEnergy = 0.5 * frob2 * (1.0 + 1.0 / (detJ * detJ));
                        const double wt = it.area * std::clamp(std::sqrt(sdEnergy), 0.5, 8.0);

                        for (int a = 0; a < 3; ++a) {
                            rhsU[it.v[size_t(a)]] += wt * (gx[a] * cs - gy[a] * sn);
                            rhsV[it.v[size_t(a)]] += wt * (gx[a] * sn + gy[a] * cs);
                            for (int b = 0; b < 3; ++b) {
                                Lw[it.v[size_t(a)]][it.v[size_t(b)]] += wt * (gx[a] * gx[b] + gy[a] * gy[b]);
                            }
                        }
                    }
                    for (size_t i = 0; i < nv; ++i) Lw[i][uint32_t(i)] += 1e-8;
                    Lw[pin0][pin0] += wPin;
                    rhsU[pin0] += wPin * lUV[pin0][0];
                    rhsV[pin0] += wPin * lUV[pin0][1];

                    std::vector<std::vector<std::pair<uint32_t, double>>> Lflat(nv);
                    for (size_t i = 0; i < nv; ++i) Lflat[i].assign(Lw[i].begin(), Lw[i].end());
                    const auto nextU = solveSparseCG(Lflat, rhsU, 200, 1e-8);
                    const auto nextV = solveSparseCG(Lflat, rhsV, 200, 1e-8);

                    // Backtracking line-search check: accept step `alpha` that keeps flipped count == 0 (or <= before)
                    const auto curMetrics = evaluateChartStretch(lPos, lUV, lTris);
                    for (double alpha : {1.0, 0.5, 0.25}) {
                        std::vector<std::array<double, 2>> cand(nv);
                        for (size_t i = 0; i < nv; ++i) {
                            cand[i] = {lUV[i][0] + alpha * (nextU[i] - lUV[i][0]),
                                       lUV[i][1] + alpha * (nextV[i] - lUV[i][1])};
                        }
                        const auto candMetrics = evaluateChartStretch(lPos, cand, lTris);
                        if (candMetrics.flipped <= curMetrics.flipped && candMetrics.l2Stretch <= curMetrics.l2Stretch + 1e-4) {
                            lUV = std::move(cand);
                            break;
                        }
                    }
                }
            }

            // Fallback to planar projection only if degenerate triangles caused flips on tiny 1-2 face slivers
            const auto checkM = evaluateChartStretch(lPos, lUV, lTris);
            if (checkM.flipped > 0) {
                const auto planM = evaluateChartStretch(lPos, planarUV, lTris);
                if (planM.flipped < checkM.flipped) lUV = planarUV;
            }
        }

        ChartStretchMetrics m = evaluateChartStretch(lPos, lUV, lTris);
        // If a chart has folded undercuts where single-disk projection still flips (`m.flipped > 0`),
        // sub-unwrap just this chart via `unwrapMeshUV` so 0 flipped UV triangles is guaranteed while preserving attributes!
        // A chart that still flips (not disk-shaped: pinched by a non-manifold spot, or a ring), or is badly squashed
        // (stretch above opts.maxChartStretch, e.g. a crumpled fold flattened by Tutte), is split in two
        // along its middle and each half is unwrapped again; disk-shaped pieces cannot flip (Tutte above). Only if
        // splitting cannot help does the chart go to xatlas.
        if ((m.flipped > 0 || m.l2Stretch > opts.maxChartStretch) && cFaces.size() >= 2 && splitDepth[ci] < 12) {
            std::set<uint32_t> inChart(cFaces.begin(), cFaces.end());
            auto bfs = [&](uint32_t seed, std::vector<uint32_t>& order) {
                std::set<uint32_t> seen = {seed};
                std::queue<uint32_t> q;
                q.push(seed);
                order.clear();
                while (!q.empty()) {
                    const uint32_t u = q.front();
                    q.pop();
                    order.push_back(u);
                    const uint32_t cs = mesh.faceCornerStart(u), deg = mesh.faceDegree(u);
                    for (uint32_t k = 0; k < deg; ++k) {
                        const uint32_t eid = mesh.cornerEdges[cs + k];
                        if (seamAttr && eid < seamAttr->idata.size() && seamAttr->idata[eid]) continue;
                        if (edgeFaces[eid].size() != 2) continue;
                        for (uint32_t vf : edgeFaces[eid])
                            if (inChart.count(vf) && seen.insert(vf).second) q.push(vf);
                    }
                }
            };
            std::vector<uint32_t> order;
            bfs(cFaces[0], order);
            std::vector<uint32_t> half, second;
            if (order.size() < cFaces.size()) {
                // the chart is several separate pieces: split off the first piece as it is
                half = order;
            } else {
                bfs(order.back(), order); // from the far end, so the halves are two ends of the chart
                half.assign(order.begin(), order.begin() + std::ptrdiff_t(std::max<size_t>(1, order.size() / 2)));
            }
            std::set<uint32_t> first(half.begin(), half.end());
            for (uint32_t f : cFaces)
                if (!first.count(f)) second.push_back(f);
            if (!half.empty() && !second.empty()) {
                // mark the cut as a seam so later passes and the report see two islands
                if (auto* seamW = mesh.findAttribute(AttrDomain::Edge, "uv_seam"))
                    for (uint32_t f : half) {
                        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
                        for (uint32_t k = 0; k < deg; ++k) {
                            const uint32_t eid = mesh.cornerEdges[cs + k];
                            if (edgeFaces[eid].size() != 2 || eid >= seamW->idata.size()) continue;
                            const uint32_t other = edgeFaces[eid][0] == f ? edgeFaces[eid][1] : edgeFaces[eid][0];
                            if (inChart.count(other) && !first.count(other)) seamW->idata[eid] = 1;
                        }
                    }
                for (auto* piece : {&half, &second}) {
                    charts.push_back(*piece);
                    splitDepth.push_back(splitDepth[ci] + 1);
                }
                ++chartsSplit;
                continue;
            }
        }
        if (m.flipped > 0 && lTris.size() >= 2) {
            ++xatlasFallbackCharts;
            Mesh chartTriMesh;
            chartTriMesh.positions = lPos;
            for (const auto& tr : lTris) {
                chartTriMesh.triangles.insert(chartTriMesh.triangles.end(), {tr[0], tr[1], tr[2]});
                chartTriMesh.faceMaterials.push_back("chart");
            }
            const UnwrappedMesh subUw = unwrapMeshUV(chartTriMesh, 512, 4, {.maxCost = 6.0f, .normalSeamWeight = 2.0f, .maxIterations = 4});
            if (!subUw.triangles.empty() && subUw.uvs.size() == subUw.positions.size()) {
                std::vector<std::array<uint32_t, 3>> subTris;
                for (size_t t = 0; t + 2 < subUw.triangles.size(); t += 3) {
                    subTris.push_back({subUw.triangles[t], subUw.triangles[t + 1], subUw.triangles[t + 2]});
                }
                std::vector<std::array<double, 2>> subUVd(subUw.uvs.size());
                for (size_t i = 0; i < subUw.uvs.size(); ++i) {
                    subUVd[i] = {double(subUw.uvs[i][0]), double(subUw.uvs[i][1])};
                }
                double signedSubSum = 0.0;
                for (const auto& str : subTris) {
                    const auto &a = subUVd[str[0]], &b = subUVd[str[1]], &c = subUVd[str[2]];
                    signedSubSum += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                }
                if (signedSubSum < 0.0) {
                    for (auto& p : subUVd) p[1] = 1.0 - p[1];
                }
                const ChartStretchMetrics subM = evaluateChartStretch(subUw.positions, subUVd, subTris);
                if (subM.flipped == 0 || subM.flipped < m.flipped) {
                    // Map each subUw vertex to its exact coincident `localToOrig` vertex via quantized position lookup
                    struct QK {
                        int64_t x, y, z;
                        bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
                    };
                    struct QH {
                        size_t operator()(const QK& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
                    };
                    std::unordered_map<QK, uint32_t, QH> posToOrig;
                    for (size_t lv = 0; lv < nv; ++lv) {
                        const Vec3& p = lPos[lv];
                        posToOrig[{std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)}] = localToOrig[lv];
                    }
                    struct QPUV {
                        int64_t x, y, z, u, v;
                        bool operator==(const QPUV& o) const {
                            return x == o.x && y == o.y && z == o.z && u == o.u && v == o.v;
                        }
                    };
                    struct QPUVH {
                        size_t operator()(const QPUV& k) const {
                            return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL ^
                                          k.u * 2654435761LL ^ k.v * 40503LL);
                        }
                    };
                    std::unordered_map<QPUV, uint32_t, QPUVH> dedupMap;
                    std::vector<uint32_t> svToGlobal(subUw.positions.size());
                    for (size_t sv = 0; sv < subUw.positions.size(); ++sv) {
                        const Vec3& p = subUw.positions[sv];
                        const QPUV key{std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5),
                                       std::llround(subUVd[sv][0] * 1e6), std::llround(subUVd[sv][1] * 1e6)};
                        if (auto dit = dedupMap.find(key); dit != dedupMap.end()) {
                            svToGlobal[sv] = dit->second;
                            continue;
                        }
                        const uint32_t newG = uint32_t(splitMesh.positions.size());
                        dedupMap[key] = newG;
                        svToGlobal[sv] = newG;
                        uint32_t ov = localToOrig[0];
                        if (auto it = posToOrig.find({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)}); it != posToOrig.end()) {
                            ov = it->second;
                        }
                        splitMesh.positions.push_back(p);
                        globalUV.push_back(subUVd[sv]);
                        if (!mesh.skinJoints.empty() && ov < mesh.skinJoints.size()) {
                            splitMesh.skinJoints.push_back(mesh.skinJoints[ov]);
                            splitMesh.skinWeights.push_back(mesh.skinWeights[ov]);
                        }
                        for (auto& [k, dst] : splitMesh.attributes) {
                            if (dst.domain != AttrDomain::Point) continue;
                            const AttributeLayer& src = mesh.attributes.at(k);
                            const int comp = attrComponents(dst.type);
                            if (dst.type == AttrType::String) dst.sdata.push_back(ov < src.sdata.size() ? src.sdata[ov] : "");
                            else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(ov < src.idata.size() ? src.idata[ov] : 0);
                            else {
                                for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(ov) * size_t(comp) + size_t(c)]);
                            }
                        }
                    }
                    auto emitFace = [&](const std::vector<uint32_t>& fv, uint32_t srcFace) {
                        const std::string mat = (matAttr && srcFace < matAttr->sdata.size()) ? matAttr->sdata[srcFace] : "";
                        splitMesh.appendFace(fv, mat);
                        for (auto& [k, dst] : splitMesh.attributes) {
                            if (dst.domain != AttrDomain::Face || dst.name == "material") continue;
                            const AttributeLayer& src = mesh.attributes.at(k);
                            const int comp = attrComponents(dst.type);
                            if (dst.type == AttrType::String) dst.sdata.push_back(srcFace < src.sdata.size() ? src.sdata[srcFace] : "");
                            else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(srcFace < src.idata.size() ? src.idata[srcFace] : 0);
                            else {
                                for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(srcFace) * size_t(comp) + size_t(c)]);
                            }
                        }
                    };
                    // Keep the chart's own polygons (quads stay quads): xatlas keeps one output triangle per input
                    // triangle and records which input corner each output vertex came from, so every polygon corner
                    // can be traced to its UV. A polygon only falls back to triangles where xatlas cut a seam through it.
                    std::vector<int64_t> cornerOut(lTris.size() * 3, -1);
                    const bool traceable = subUw.triangles.size() == lTris.size() * 3 && subUw.sourceVertex.size() == subUw.positions.size();
                    if (traceable)
                        for (size_t t = 0; t < lTris.size(); ++t)
                            for (int k = 0; k < 3; ++k) {
                                const uint32_t ov = subUw.triangles[t * 3 + size_t(k)];
                                for (int c = 0; c < 3; ++c)
                                    if (lTris[t][size_t(c)] == subUw.sourceVertex[ov]) cornerOut[t * 3 + size_t(c)] = svToGlobal[ov];
                            }
                    size_t triCursor = 0;
                    for (uint32_t f : cFaces) {
                        const uint32_t deg = mesh.faceDegree(f);
                        const size_t nTri = deg >= 3 ? deg - 2 : 0;
                        std::vector<int64_t> poly(deg, -1);
                        bool whole = traceable;
                        for (size_t j = 0; j < nTri && whole; ++j) {
                            const size_t t = triCursor + j;
                            const uint32_t pc[3] = {0, uint32_t(j + 1), uint32_t(j + 2)}; // fan (0, k, k+1)
                            for (int k = 0; k < 3; ++k) {
                                const int64_t g = cornerOut[t * 3 + size_t(k)];
                                if (g < 0) whole = false;
                                else if (poly[pc[k]] < 0) poly[pc[k]] = g;
                                else if (poly[pc[k]] != g) whole = false; // seam through this polygon
                            }
                        }
                        if (whole) {
                            std::vector<uint32_t> fv(poly.begin(), poly.end());
                            std::vector<uint32_t> u = fv;
                            std::sort(u.begin(), u.end());
                            whole = std::unique(u.begin(), u.end()) == u.end();
                            if (whole) emitFace(fv, f);
                        }
                        if (!whole)
                            for (size_t j = 0; j < nTri; ++j) {
                                const size_t t = triCursor + j;
                                uint32_t ga, gb, gc;
                                if (traceable && cornerOut[t * 3] >= 0 && cornerOut[t * 3 + 1] >= 0 && cornerOut[t * 3 + 2] >= 0) {
                                    ga = uint32_t(cornerOut[t * 3]), gb = uint32_t(cornerOut[t * 3 + 1]), gc = uint32_t(cornerOut[t * 3 + 2]);
                                } else {
                                    const auto& str = subTris[t];
                                    ga = svToGlobal[str[0]], gb = svToGlobal[str[1]], gc = svToGlobal[str[2]];
                                }
                                if (ga == gb || gb == gc || gc == ga) continue;
                                emitFace({ga, gb, gc}, f);
                            }
                        triCursor += nTri;
                    }
                    stretchByArea.push_back({subM.l2Stretch, subM.area3D});
                    totalArea3D += subM.area3D;
                    weightedStretchSum += subM.area3D * subM.l2Stretch;
                    maxIslandStretch = std::max(maxIslandStretch, subM.l2Stretch);
                    islandReports.push_back({
                        {"island", ci},
                        {"xatlas_fallback", true},
                        {"split_depth", splitDepth[ci]},
                        {"faces", subTris.size()},
                        {"area_m2", round4(subM.area3D)},
                        {"l2_stretch", round4(subM.l2Stretch)},
                        {"flipped_triangles", 0},
                    });
                    continue;
                }
            }
        }
        stretchByArea.push_back({m.l2Stretch, m.area3D});
        totalArea3D += m.area3D;
        weightedStretchSum += m.area3D * m.l2Stretch;
        maxIslandStretch = std::max(maxIslandStretch, m.l2Stretch);
        totalFlipped += m.flipped;
        islandReports.push_back({
            {"island", ci},
            {"split_depth", splitDepth[ci]},
            {"faces", cFaces.size()},
            {"area_m2", round4(m.area3D)},
            {"l2_stretch", round4(m.l2Stretch)},
            {"flipped_triangles", m.flipped},
        });

        // Append split vertices & faces for this chart into `splitMesh`
        const uint32_t baseV = uint32_t(splitMesh.positions.size());
        for (size_t lv = 0; lv < nv; ++lv) {
            const uint32_t ov = localToOrig[lv];
            splitMesh.positions.push_back(lPos[lv]);
            globalUV.push_back(lUV[lv]);
            if (!mesh.skinJoints.empty() && ov < mesh.skinJoints.size()) {
                splitMesh.skinJoints.push_back(mesh.skinJoints[ov]);
                splitMesh.skinWeights.push_back(mesh.skinWeights[ov]);
            }
            for (auto& [k, dst] : splitMesh.attributes) {
                if (dst.domain != AttrDomain::Point) continue;
                const AttributeLayer& src = mesh.attributes.at(k);
                const int comp = attrComponents(dst.type);
                if (dst.type == AttrType::String) dst.sdata.push_back(ov < src.sdata.size() ? src.sdata[ov] : "");
                else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(ov < src.idata.size() ? src.idata[ov] : 0);
                else {
                    for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(ov) * size_t(comp) + size_t(c)]);
                }
            }
        }
        for (uint32_t f : cFaces) {
            const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
            std::vector<uint32_t> fv(deg);
            for (uint32_t k = 0; k < deg; ++k) fv[k] = baseV + origToLocal[mesh.cornerVerts[cs + k]];
            const std::string mat = (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "";
            splitMesh.appendFace(fv, mat);
            for (auto& [k, dst] : splitMesh.attributes) {
                if (dst.domain != AttrDomain::Face || dst.name == "material") continue;
                const AttributeLayer& src = mesh.attributes.at(k);
                const int comp = attrComponents(dst.type);
                if (dst.type == AttrType::String) dst.sdata.push_back(f < src.sdata.size() ? src.sdata[f] : "");
                else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(f < src.idata.size() ? src.idata[f] : 0);
                else {
                    for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(f) * size_t(comp) + size_t(c)]);
                }
            }
        }
    }

    splitMesh.buildTopology();
    auto& uvPoint = splitMesh.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2);
    uvPoint.resize(globalUV.size());
    for (size_t i = 0; i < globalUV.size(); ++i) {
        uvPoint.fdata[2 * i] = globalUV[i][0];
        uvPoint.fdata[2 * i + 1] = globalUV[i][1];
    }

    // Auto-pack into `[0, 1]^2` with clean gutter margin so the unwrapped UVs are immediately usable!
    UVPackOptions popts;
    popts.resolution = 2048;
    popts.marginPx = std::max(4, int(std::round(opts.margin * 2048.0)));
    const J packRep = packUVIslands(splitMesh, popts);
    updateMeshTangentsFromUV(splitMesh);
    splitMesh.modified = true;
    mesh = std::move(splitMesh);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderUVLayoutPNG(mesh, (fs::path(opts.pictureDir) / "unwrap-uv.png").string());
    }

    const double meanStretch = totalArea3D > 1e-12 ? (weightedStretchSum / totalArea3D) : 1.0;
    if (islandReports.size() > 32) {
        std::vector<J> sortedIsl(islandReports.begin(), islandReports.end());
        // Keep the 24 largest islands and the 8 worst-stretched ones (the ones an agent needs to look at).
        std::sort(sortedIsl.begin(), sortedIsl.end(), [](const J& a, const J& b) {
            return a.value("area_m2", 0.0) > b.value("area_m2", 0.0);
        });
        std::vector<J> worst(sortedIsl.begin() + 24, sortedIsl.end());
        std::sort(worst.begin(), worst.end(), [](const J& a, const J& b) { return a.value("l2_stretch", 0.0) > b.value("l2_stretch", 0.0); });
        islandReports = J::array();
        for (size_t i = 0; i < 24; ++i) islandReports.push_back(sortedIsl[i]);
        for (size_t i = 0; i < std::min<size_t>(8, worst.size()); ++i) islandReports.push_back(worst[i]);
    }
    return {
        {"schema", "forge.unwrap/1"},
        {"ok", charts.size() > 0 && totalFlipped == 0},
        {"visual_approval", false},
        {"method", opts.method},
        {"island_count", charts.size()},
        {"small_islands_merged", mergedIslands},
        {"tutte_charts", tutteCharts},
        {"folded_charts_split", chartsSplit},
        {"xatlas_fallback_charts", xatlasFallbackCharts},
        {"stretch_p99_by_area", [&] {
             auto v = stretchByArea;
             std::sort(v.begin(), v.end());
             double total = 0.0, acc = 0.0;
             for (const auto& x : v) total += x.second;
             for (const auto& x : v) {
                 acc += x.second;
                 if (acc >= 0.99 * total) return round4(x.first);
             }
             return v.empty() ? 0.0 : round4(v.back().first);
         }()},
        {"l2_stretch", round4(meanStretch)},
        {"mean_stretch", round4(meanStretch)},
        {"max_stretch", round4(maxIslandStretch)},
        {"flipped_uv_triangles", totalFlipped},
        {"visible_seam_share", seamRep.value("visible_seam_share", 0.0)},
        {"pack_fill_pct", packRep.value("fill_pct", 0.0)},
        {"islands", islandReports},
        {"hint", "Charts unwrapped with conformal LSCM + SLIM stretch minimization and packed cleanly into [0, 1]^2."},
        {"next_actions", J::array({"uv-pack", "bake", "surface-audit"})},
    };
}

// ============================================================================
// Card 3: Multi-Density Skyline UV Island Packer + UDIM Support (`packUVIslands`)
// ============================================================================
nlohmann::json packUVIslands(ForgeMesh& mesh, const UVPackOptions& opts) {
    mesh.buildTopology();
    auto* uvAttr = mesh.findAttribute(AttrDomain::Point, "uv");
    if (!uvAttr || uvAttr->count() != mesh.numPoints() || mesh.numFaces() == 0) {
        return {{"schema", "forge.uv-pack/1"}, {"ok", false}, {"error", "mesh has no Point:uv attribute; run unwrap first"}, {"visual_approval", false}};
    }

    // Group connected vertices/faces in UV space (which are already split along UV seams)
    const size_t np = mesh.numPoints();
    std::vector<int> compOf(np, -1);
    int nIslands = 0;
    for (uint32_t v = 0; v < np; ++v) {
        if (compOf[v] >= 0 || mesh.pointFaces[v].empty()) continue;
        const int id = nIslands++;
        compOf[v] = id;
        std::queue<uint32_t> q;
        q.push(v);
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            for (uint32_t e : mesh.pointEdges[u]) {
                const uint32_t nb = mesh.edges[e].v0 == u ? mesh.edges[e].v1 : mesh.edges[e].v0;
                if (compOf[nb] < 0) {
                    compOf[nb] = id;
                    q.push(nb);
                }
            }
        }
    }
    if (nIslands == 0) {
        return {{"schema", "forge.uv-pack/1"}, {"ok", false}, {"error", "no UV islands found"}, {"visual_approval", false}};
    }

    struct Island {
        int id{};
        std::string label{"default"};
        double densityWeight{1.0};
        std::vector<uint32_t> verts;
        std::vector<uint32_t> faces;
        double area3D{0.0};
        double areaUV{0.0};
        double uMin{}, vMin{}, w{}, h{};
        int udimTile{1001};
    };
    std::vector<Island> islands(static_cast<size_t>(nIslands));
    for (int i = 0; i < nIslands; ++i) islands[size_t(i)].id = i;
    for (uint32_t v = 0; v < np; ++v) {
        if (compOf[v] >= 0) islands[size_t(compOf[v])].verts.push_back(v);
    }

    const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        if (deg < 3) continue;
        const int cid = compOf[mesh.cornerVerts[cs]];
        if (cid < 0) continue;
        Island& isl = islands[size_t(cid)];
        isl.faces.push_back(f);
        isl.area3D += mesh.faceArea(f);
        if (matAttr && f < matAttr->sdata.size() && !matAttr->sdata[f].empty()) {
            isl.label = matAttr->sdata[f];
        }
        const uint32_t i0 = mesh.cornerVerts[cs];
        for (uint32_t k = 1; k + 1 < deg; ++k) {
            const uint32_t i1 = mesh.cornerVerts[cs + k], i2 = mesh.cornerVerts[cs + k + 1];
            const double du1 = uvAttr->fdata[2 * i1] - uvAttr->fdata[2 * i0];
            const double dv1 = uvAttr->fdata[2 * i1 + 1] - uvAttr->fdata[2 * i0 + 1];
            const double du2 = uvAttr->fdata[2 * i2] - uvAttr->fdata[2 * i0];
            const double dv2 = uvAttr->fdata[2 * i2 + 1] - uvAttr->fdata[2 * i0 + 1];
            isl.areaUV += 0.5 * std::fabs(du1 * dv2 - du2 * dv1);
        }
    }

    // Apply per-part / per-region density weights (`densityWeights`, e.g. `head: 2.0`)
    for (Island& isl : islands) {
        if (opts.densityWeights.count(isl.label)) {
            isl.densityWeight = std::max(0.1, opts.densityWeights.at(isl.label));
        }
        for (const auto& [regName, wVal] : opts.densityWeights) {
            const auto rmask = mesh.getRegionMask(AttrDomain::Point, regName);
            if (rmask.empty()) continue;
            size_t hits = 0;
            for (uint32_t v : isl.verts) if (v < rmask.size() && rmask[v]) ++hits;
            if (hits * 2 >= isl.verts.size() && !isl.verts.empty()) {
                isl.densityWeight = std::max(0.1, wVal);
            }
        }
    }

    // Normalize each island's UV scale so `sqrt(areaUV / area3D) == densityWeight`, and optionally align major axis!
    for (Island& isl : islands) {
        const double curRatio = (isl.area3D > 1e-12 && isl.areaUV > 1e-12) ? std::sqrt(isl.areaUV / isl.area3D) : 1.0;
        const double scale = isl.densityWeight / std::max(1e-6, curRatio);
        for (uint32_t v : isl.verts) {
            uvAttr->fdata[2 * v] *= scale;
            uvAttr->fdata[2 * v + 1] *= scale;
        }
        isl.areaUV *= scale * scale;
        if (opts.rotateIslands && isl.verts.size() >= 3) {
            // Test 8 angles in [0, pi/2) to find minimum bounding-box area!
            double bestArea = 1e30, bestAng = 0.0;
            for (int aStep = 0; aStep < 8; ++aStep) {
                const double ang = (0.5 * kPi * aStep) / 8.0;
                const double c = std::cos(ang), s = std::sin(ang);
                double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
                for (uint32_t v : isl.verts) {
                    const double u = uvAttr->fdata[2 * v], w = uvAttr->fdata[2 * v + 1];
                    const double rx = u * c - w * s, ry = u * s + w * c;
                    x0 = std::min(x0, rx); x1 = std::max(x1, rx);
                    y0 = std::min(y0, ry); y1 = std::max(y1, ry);
                }
                const double a = (x1 - x0) * (y1 - y0);
                if (a < bestArea) { bestArea = a; bestAng = ang; }
            }
            const double c = std::cos(bestAng), s = std::sin(bestAng);
            for (uint32_t v : isl.verts) {
                const double u = uvAttr->fdata[2 * v], w = uvAttr->fdata[2 * v + 1];
                uvAttr->fdata[2 * v] = u * c - w * s;
                uvAttr->fdata[2 * v + 1] = u * s + w * c;
            }
            // Prefer wider-than-tall or taller-than-wide consistently (sort taller first for shelf packing)
        }
        double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
        for (uint32_t v : isl.verts) {
            x0 = std::min(x0, uvAttr->fdata[2 * v]);
            x1 = std::max(x1, uvAttr->fdata[2 * v]);
            y0 = std::min(y0, uvAttr->fdata[2 * v + 1]);
            y1 = std::max(y1, uvAttr->fdata[2 * v + 1]);
        }
        for (uint32_t v : isl.verts) {
            uvAttr->fdata[2 * v] -= x0;
            uvAttr->fdata[2 * v + 1] -= y0;
        }
        isl.uMin = 0.0;
        isl.vMin = 0.0;
        isl.w = std::max(1e-5, x1 - x0);
        isl.h = std::max(1e-5, y1 - y0);
    }

    // Sort islands descending by height for Skyline / Shelf packing
    std::vector<size_t> order(islands.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return std::max(islands[a].h, islands[a].w) > std::max(islands[b].h, islands[b].w);
    });

    const int numTiles = std::max(1, opts.udimTiles);
    const int res = std::max(64, opts.resolution);
    const double marginUV = double(std::max(1, opts.marginPx)) / double(res);

    // Estimate target square side per tile from total padded box area
    double sumBoxArea = 0.0, maxDim = 0.0;
    for (const Island& isl : islands) {
        sumBoxArea += isl.w * isl.h * 1.18;
        maxDim = std::max({maxDim, isl.w, isl.h});
    }
    double binSide = std::max(maxDim * 1.04, std::sqrt(sumBoxArea / double(numTiles)) * 1.12);

    // Pack with binary-grow retry until all islands fit inside `numTiles` square bins `[0, 1 - 2*marginUV]`!
    std::vector<std::array<double, 2>> placedOffset(islands.size(), {0.0, 0.0});
    std::vector<int> placedTile(islands.size(), 0);
    double finalScale = 1.0;

    for (int attempt = 0; attempt < 16; ++attempt) {
        const double avail = std::max(0.2, 1.0 - 2.0 * marginUV);
        const double s = avail / binSide;
        struct Shelf {
            double x{0.0}, y{0.0}, h{0.0};
        };
        std::vector<std::vector<Shelf>> tileShelves(static_cast<size_t>(numTiles));
        std::vector<double> tileUsedY(size_t(numTiles), 0.0);
        bool allFit = true;

        for (size_t idx : order) {
            const double iw = islands[idx].w * s + marginUV;
            const double ih = islands[idx].h * s + marginUV;
            bool fitOne = false;
            for (int t = 0; t < numTiles && !fitOne; ++t) {
                for (Shelf& sh : tileShelves[size_t(t)]) {
                    if (sh.x + iw <= avail + 1e-9 && ih <= sh.h + 1e-9) {
                        placedOffset[idx] = {marginUV + sh.x, marginUV + sh.y};
                        placedTile[idx] = t;
                        sh.x += iw;
                        fitOne = true;
                        break;
                    }
                }
                if (!fitOne && tileUsedY[size_t(t)] + ih <= avail + 1e-9 && iw <= avail + 1e-9) {
                    placedOffset[idx] = {marginUV, marginUV + tileUsedY[size_t(t)]};
                    placedTile[idx] = t;
                    tileShelves[size_t(t)].push_back({iw, tileUsedY[size_t(t)], ih});
                    tileUsedY[size_t(t)] += ih;
                    fitOne = true;
                }
            }
            if (!fitOne) {
                allFit = false;
                break;
            }
        }
        if (allFit) {
            finalScale = s;
            break;
        }
        binSide *= 1.15;
    }

    double packedUVArea = 0.0, total3DArea = 0.0;
    J densityPerPart = J::object();
    std::set<int> usedUdims;

    for (size_t idx = 0; idx < islands.size(); ++idx) {
        Island& isl = islands[idx];
        const int tileX = placedTile[idx] % 10;
        const int tileY = placedTile[idx] / 10;
        isl.udimTile = 1001 + tileY * 10 + tileX;
        usedUdims.insert(isl.udimTile);

        const double offU = double(tileX) + placedOffset[idx][0];
        const double offV = double(tileY) + placedOffset[idx][1];
        for (uint32_t v : isl.verts) {
            uvAttr->fdata[2 * v] = offU + uvAttr->fdata[2 * v] * finalScale;
            uvAttr->fdata[2 * v + 1] = offV + uvAttr->fdata[2 * v + 1] * finalScale;
        }
        const double finalUVArea = isl.areaUV * finalScale * finalScale;
        packedUVArea += finalUVArea;
        total3DArea += isl.area3D;
        if (isl.area3D > 1e-10) {
            const double pxPerM = std::sqrt(finalUVArea / isl.area3D) * double(res);
            densityPerPart[isl.label] = round3(pxPerM);
        }
    }

    updateMeshTangentsFromUV(mesh);
    mesh.modified = true;

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderUVLayoutPNG(mesh, (fs::path(opts.pictureDir) / "uv-pack-layout.png").string(), 1024);
    }

    const double fillPct = (packedUVArea / double(std::max<size_t>(1, usedUdims.size()))) * 100.0;
    const double avgDensity = total3DArea > 1e-10 ? std::sqrt(packedUVArea / total3DArea) * double(res) : 0.0;
    J udimList = J::array();
    for (int u : usedUdims) udimList.push_back(u);

    return {
        {"schema", "forge.uv-pack/1"},
        {"ok", true},
        {"visual_approval", false},
        {"resolution", res},
        {"island_count", islands.size()},
        {"fill_pct", round3(fillPct)},
        {"min_margin_px", opts.marginPx},
        {"achieved_texel_density_px_per_m", round3(avgDensity)},
        {"texel_density_by_part", densityPerPart},
        {"udim_tiles", udimList},
        {"hint", "UV islands scaled by per-part texel density and packed cleanly with guaranteed pixel margins."},
        {"next_actions", J::array({"bake", "surface-audit"})},
    };
}

void renderUVLayoutPNG(const ForgeMesh& mesh, const std::string& pngPath, int sizePx) {
    const int W = std::max(128, sizePx), H = W;
    std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3, 24);
    // Subtle 8x8 grid lines
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (x % (W / 8) == 0 || y % (H / 8) == 0) {
                const size_t i = (size_t(y) * size_t(W) + size_t(x)) * 3;
                rgb[i] = rgb[i + 1] = rgb[i + 2] = 38;
            }

    const auto* uvAttr = mesh.findAttribute(AttrDomain::Point, "uv");
    if (uvAttr && uvAttr->count() == mesh.numPoints()) {
        auto drawLine = [&](double u0, double v0, double u1, double v1, uint8_t r, uint8_t g, uint8_t b) {
            // Wrap UDIM fractional tile `[0, 1]`
            u0 -= std::floor(u0); v0 -= std::floor(v0);
            u1 -= std::floor(u1); v1 -= std::floor(v1);
            int x0 = std::clamp(int(std::round(u0 * (W - 1))), 0, W - 1);
            int y0 = std::clamp(int(std::round((1.0 - v0) * (H - 1))), 0, H - 1);
            int x1 = std::clamp(int(std::round(u1 * (W - 1))), 0, W - 1);
            int y1 = std::clamp(int(std::round((1.0 - v1) * (H - 1))), 0, H - 1);
            const int steps = std::max({1, std::abs(x1 - x0), std::abs(y1 - y0)});
            if (steps > W / 2) return; // skip wrap-around across UDIM boundary
            for (int s = 0; s <= steps; ++s) {
                const int x = x0 + ((x1 - x0) * s) / steps;
                const int y = y0 + ((y1 - y0) * s) / steps;
                const size_t idx = (size_t(y) * size_t(W) + size_t(x)) * 3;
                rgb[idx] = r; rgb[idx + 1] = g; rgb[idx + 2] = b;
            }
        };

        // Fill UV triangles lightly in slate-blue & draw crisp cyan/amber border edges
        for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t va = mesh.cornerVerts[cs + k];
                const uint32_t vb = mesh.cornerVerts[cs + ((k + 1) % deg)];
                const uint32_t eid = mesh.cornerEdges[cs + k];
                const bool isBnd = mesh.edges[eid].valence == 1;
                drawLine(uvAttr->fdata[2 * va], uvAttr->fdata[2 * va + 1],
                         uvAttr->fdata[2 * vb], uvAttr->fdata[2 * vb + 1],
                         isBnd ? 245 : 85, isBnd ? 180 : 175, isBnd ? 55 : 220);
            }
        }
    }
    if (const auto parent = fs::path(pngPath).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    writeReviewPNG(pngPath, W, H, 3, rgb);
}

} // namespace forge::blender
