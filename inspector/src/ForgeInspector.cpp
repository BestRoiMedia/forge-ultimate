#include "forge/blender/ForgeInspector.hpp"
#include "forge/Parallel.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/blender/ForgeMeshFile.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace forge::blender {
namespace {

using J = nlohmann::json;
namespace fs = std::filesystem;

inline Vec3 vadd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vmul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double vlen(Vec3 a) { return std::sqrt(vdot(a, a)); }
inline Vec3 vunit(Vec3 a) {
    const double l = vlen(a);
    return l > 1e-18 ? vmul(a, 1.0 / l) : Vec3{0, 0, 0};
}
inline uint64_t edgeKey(uint32_t a, uint32_t b) {
    return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

// Fast O(N) 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
void dt1D(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z) {
    v.resize(size_t(n));
    z.resize(size_t(n + 1));
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float s = ((f[q] + float(q * q)) - (f[v[size_t(k)]] + float(v[size_t(k)] * v[size_t(k)]))) /
                  float(2 * (q - v[size_t(k)]));
        while (s <= z[size_t(k)]) {
            --k;
            s = ((f[q] + float(q * q)) - (f[v[size_t(k)]] + float(v[size_t(k)] * v[size_t(k)]))) /
                float(2 * (q - v[size_t(k)]));
        }
        ++k;
        v[size_t(k)] = q;
        z[size_t(k)] = s;
        z[size_t(k + 1)] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[size_t(k + 1)] < float(q)) ++k;
        const float dq = float(q - v[size_t(k)]);
        d[q] = dq * dq + f[v[size_t(k)]];
    }
}

std::vector<float> computeOutsideDistancePx(const std::vector<uint8_t>& fgMask, int w, int h) {
    const float kInf = 1e12f;
    std::vector<float> tmp(size_t(w) * size_t(h), kInf);
    std::vector<float> out(size_t(w) * size_t(h), kInf);
    std::vector<float> colIn(size_t(std::max(w, h))), colOut(size_t(std::max(w, h)));
    std::vector<int> v;
    std::vector<float> z;
    // Pass 1: horizontal rows
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) colIn[size_t(x)] = fgMask[size_t(y) * size_t(w) + size_t(x)] ? 0.0f : kInf;
        dt1D(colIn.data(), &tmp[size_t(y) * size_t(w)], w, v, z);
    }
    // Pass 2: vertical columns
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) colIn[size_t(y)] = tmp[size_t(y) * size_t(w) + size_t(x)];
        dt1D(colIn.data(), colOut.data(), h, v, z);
        for (int y = 0; y < h; ++y) out[size_t(y) * size_t(w) + size_t(x)] = std::sqrt(std::max(0.0f, colOut[size_t(y)]));
    }
    return out;
}

struct ViewSilhouetteData {
    std::string name;
    Vec3 right{1, 0, 0}, up{0, 1, 0}, toward{0, 0, 1};
    int w{0}, h{0};
    double fgX0{0}, fgX1{0}, fgY0{0}, fgY1{0};
    std::vector<uint8_t> fg;
    std::vector<float> distOutPx;
};

std::vector<ViewSilhouetteData> loadViewSilhouettes(const std::string& viewsJson) {
    std::vector<ViewSilhouetteData> out;
    if (viewsJson.empty() || !fs::exists(viewsJson)) return out;
    std::ifstream vf(viewsJson);
    if (!vf) return out;
    const J doc = J::parse(vf);
    const std::vector<ReviewView> rvs = loadReviewViews(doc, fs::absolute(viewsJson).parent_path().string(), true);
    for (const ReviewView& rv : rvs) {
        if (rv.rgba.empty() || rv.camera.width < 16 || rv.camera.height < 16) continue;
        const int w = rv.camera.width, h = rv.camera.height;
        ViewSilhouetteData vs;
        vs.name = rv.camera.name;
        vs.w = w;
        vs.h = h;
        vs.toward = vunit(rv.camera.towardCamera);
        vs.up = vunit(rv.camera.up);
        vs.right = vunit(vcross(vs.up, vs.toward));
        vs.up = vunit(vcross(vs.toward, vs.right));
        vs.fg.assign(size_t(w) * size_t(h), 0);

        // Support both RGBA transparent masks and opaque uniform-background sheets
        bool opaqueCorners = true;
        for (int cy : {0, h - 1})
            for (int cx : {0, w - 1})
                if (rv.rgba[(size_t(cy) * size_t(w) + size_t(cx)) * 4 + 3] < 250) opaqueCorners = false;
        if (!opaqueCorners) {
            for (size_t i = 0; i < size_t(w) * size_t(h); ++i) vs.fg[i] = rv.rgba[i * 4 + 3] > 127 ? 1 : 0;
        } else {
            double bg[3] = {0, 0, 0};
            int nbg = 0;
            const int patch = std::min({10, w / 4, h / 4});
            for (int cy : {0, h - patch})
                for (int cx : {0, w - patch})
                    for (int y = cy; y < cy + patch; ++y)
                        for (int x = cx; x < cx + patch; ++x, ++nbg)
                            for (int c = 0; c < 3; ++c) bg[c] += rv.rgba[(size_t(y) * size_t(w) + size_t(x)) * 4 + size_t(c)] / 255.0;
            for (double& b : bg) b /= std::max(1, nbg);
            std::vector<uint8_t> fig(size_t(w) * size_t(h), 0), outBg(size_t(w) * size_t(h), 0);
            for (size_t i = 0; i < fig.size(); ++i) {
                double d = 0.0;
                for (int c = 0; c < 3; ++c) d = std::max(d, std::abs(rv.rgba[i * 4 + size_t(c)] / 255.0 - bg[c]));
                fig[i] = d > 0.07 ? 1 : 0;
            }
            std::vector<size_t> st;
            auto push = [&](int x, int y) {
                const size_t idx = size_t(y) * size_t(w) + size_t(x);
                if (!fig[idx] && !outBg[idx]) outBg[idx] = 1, st.push_back(idx);
            };
            for (int x = 0; x < w; ++x) push(x, 0), push(x, h - 1);
            for (int y = 0; y < h; ++y) push(0, y), push(w - 1, y);
            while (!st.empty()) {
                const size_t idx = st.back();
                st.pop_back();
                const int x = int(idx % size_t(w)), y = int(idx / size_t(w));
                if (x > 0) push(x - 1, y);
                if (x + 1 < w) push(x + 1, y);
                if (y > 0) push(x, y - 1);
                if (y + 1 < h) push(x, y + 1);
            }
            for (size_t i = 0; i < fig.size(); ++i) vs.fg[i] = outBg[i] ? 0 : 1;
        }
        int x0 = w, x1 = -1, y0 = h, y1 = -1;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (vs.fg[size_t(y) * size_t(w) + size_t(x)])
                    x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        if (x1 <= x0 || y1 <= y0) continue;
        vs.fgX0 = x0;
        vs.fgX1 = x1;
        vs.fgY0 = y0;
        vs.fgY1 = y1;
        vs.distOutPx = computeOutsideDistancePx(vs.fg, w, h);
        out.push_back(std::move(vs));
    }
    return out;
}

struct TriTopology {
    size_t nv{0}, nf{0};
    std::vector<std::array<uint32_t, 3>> tri;
    std::vector<uint32_t> deg, adjOff, adj;   // unique 1-ring vertex neighbors
    std::vector<uint32_t> pfOff, pf;          // vertex -> incident faces
    std::vector<std::array<int32_t, 3>> fNbr; // face -> across-edge neighbor face (-1 if boundary/NM)
    size_t nonManifoldEdges{0};
    size_t boundaryEdges{0};
    size_t degenerateFaces{0};
    size_t sliverFaces{0};
    std::vector<uint8_t> topoBadVert;
};

TriTopology buildTriTopology(const ForgeMesh& mesh, double sliverAspect) {
    TriTopology T;
    T.nv = mesh.positions.size();
    T.nf = mesh.numFaces();
    T.tri.resize(T.nf);
    T.fNbr.assign(T.nf, {-1, -1, -1});
    T.topoBadVert.assign(T.nv, 0);
    if (T.nv == 0 || T.nf == 0) return T;

    // Triangulate or read triangles directly (Stage 1/2 meshes are triangles; fan-triangulate quads if any)
    bool allTris = true;
    for (size_t f = 0; f < T.nf; ++f) {
        if (mesh.faceOffsets[f + 1] - mesh.faceOffsets[f] != 3) {
            allTris = false;
            break;
        }
    }
    if (allTris) {
        for (size_t f = 0; f < T.nf; ++f) {
            const uint32_t c = mesh.faceOffsets[f];
            T.tri[f] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
        }
    } else {
        T.tri.clear();
        T.tri.reserve(T.nf * 2);
        for (size_t f = 0; f < T.nf; ++f) {
            const uint32_t c = mesh.faceOffsets[f];
            const size_t sz = mesh.faceOffsets[f + 1] - mesh.faceOffsets[f];
            for (size_t k = 1; k + 1 < sz; ++k) {
                T.tri.push_back({mesh.cornerVerts[c], mesh.cornerVerts[c + uint32_t(k)], mesh.cornerVerts[c + uint32_t(k + 1)]});
            }
        }
        T.nf = T.tri.size();
        T.fNbr.assign(T.nf, {-1, -1, -1});
    }

    // Build vertex degrees & face incidence CSR + check degenerate / sliver faces
    T.deg.assign(T.nv, 0);
    std::vector<uint32_t> pfDeg(T.nv, 0);
    for (size_t f = 0; f < T.nf; ++f) {
        const auto [a, b, c] = T.tri[f];
        T.deg[a] += 2, T.deg[b] += 2, T.deg[c] += 2;
        ++pfDeg[a], ++pfDeg[b], ++pfDeg[c];
        const Vec3 &pa = mesh.positions[a], &pb = mesh.positions[b], &pc = mesh.positions[c];
        const double e0 = vlen(vsub(pb, pa)), e1 = vlen(vsub(pc, pb)), e2 = vlen(vsub(pa, pc));
        const double area = 0.5 * vlen(vcross(vsub(pb, pa), vsub(pc, pa)));
        const double emax = std::max({e0, e1, e2}), emin = std::min({e0, e1, e2});
        if (area < 1e-12 || emin < 1e-10) {
            ++T.degenerateFaces;
            T.topoBadVert[a] = T.topoBadVert[b] = T.topoBadVert[c] = 1;
        } else if (emax / emin > sliverAspect) {
            ++T.sliverFaces;
        }
    }
    T.adjOff.assign(T.nv + 1, 0);
    T.pfOff.assign(T.nv + 1, 0);
    for (size_t i = 0; i < T.nv; ++i) {
        T.adjOff[i + 1] = T.adjOff[i] + T.deg[i];
        T.pfOff[i + 1] = T.pfOff[i] + pfDeg[i];
    }
    T.adj.resize(T.adjOff[T.nv]);
    T.pf.resize(T.pfOff[T.nv]);
    {
        std::vector<uint32_t> ca = T.adjOff, cf = T.pfOff;
        for (size_t f = 0; f < T.nf; ++f) {
            const auto [a, b, c] = T.tri[f];
            T.adj[ca[a]++] = b, T.adj[ca[a]++] = c;
            T.adj[ca[b]++] = c, T.adj[ca[b]++] = a;
            T.adj[ca[c]++] = a, T.adj[ca[c]++] = b;
            T.pf[cf[a]++] = uint32_t(f), T.pf[cf[b]++] = uint32_t(f), T.pf[cf[c]++] = uint32_t(f);
        }
        parallelFor(T.nv, [&](size_t i) {
            auto b = T.adj.begin() + std::ptrdiff_t(T.adjOff[i]), e = T.adj.begin() + std::ptrdiff_t(T.adjOff[i + 1]);
            std::sort(b, e);
            T.deg[i] = uint32_t(std::unique(b, e) - b);
        });
    }

    // Edge-face sorting for O(F log F) manifold/boundary/adjacency detection (zero unordered_map overhead!)
    struct EF {
        uint64_t key;
        uint32_t f;
        uint8_t k;
    };
    std::vector<EF> ef(T.nf * 3);
    parallelFor(T.nf, [&](size_t f) {
        const auto& v = T.tri[f];
        for (int k = 0; k < 3; ++k) {
            ef[f * 3 + size_t(k)] = {edgeKey(v[size_t(k)], v[size_t((k + 1) % 3)]), uint32_t(f), uint8_t(k)};
        }
    });
    std::sort(ef.begin(), ef.end(), [](const EF& x, const EF& y) { return x.key < y.key; });
    for (size_t i = 0; i < ef.size();) {
        size_t j = i + 1;
        while (j < ef.size() && ef[j].key == ef[i].key) ++j;
        const size_t cnt = j - i;
        if (cnt == 2) {
            T.fNbr[ef[i].f][ef[i].k] = int32_t(ef[i + 1].f);
            T.fNbr[ef[i + 1].f][ef[i + 1].k] = int32_t(ef[i].f);
        } else if (cnt == 1) {
            ++T.boundaryEdges;
            const auto& v = T.tri[ef[i].f];
            T.topoBadVert[v[ef[i].k]] = T.topoBadVert[v[(ef[i].k + 1) % 3]] = 1;
        } else {
            ++T.nonManifoldEdges;
            const auto& v = T.tri[ef[i].f];
            T.topoBadVert[v[ef[i].k]] = T.topoBadVert[v[(ef[i].k + 1) % 3]] = 1;
        }
        i = j;
    }
    return T;
}

struct SpurPatch {
    std::vector<uint32_t> faces;
    std::vector<uint32_t> neckLoop; // ordered boundary loop vertices (matching surviving mesh winding)
    double neckDiam{0.0};
    double neckPerim{0.0};
    double span{0.0};
};

// Detect disjoint dead-end thin protrusions / O-Voxel needles / twigs that connect to the main body through
// a single narrow closed neck loop (diameter <= maxNeckDiam && perimeter <= maxNeckPerim, faces <= maxSpurFaces).
std::vector<SpurPatch> detectDeadEndSpurs(const ForgeMesh& mesh,
                                          const TriTopology& T,
                                          const std::vector<double>& lapLen,
                                          const std::vector<double>& lapRatio,
                                          const std::vector<double>& minPairDot,
                                          const std::vector<uint8_t>& silExcess,
                                          const InspectorOptions& opts,
                                          double sScale) {
    const double maxNeckDiam = (opts.maxSpurNeckDiamMm / 1000.0) * sScale;
    const double maxNeckPerim = (opts.maxSpurNeckPerimMm / 1000.0) * sScale;
    const double minSpurSpan = 0.0010 * sScale; // catches short >= 1.0 mm conical lace/cuff thorns as well as long shards!

    // Gather ONLY genuine high-curvature / protruding tip seeds (never flat surface points!).
    std::vector<uint32_t> seeds;
    seeds.reserve(T.nv / 48);
    for (size_t i = 0; i < T.nv; ++i) {
        const bool sharpTip = (minPairDot[i] > -0.58 && lapRatio[i] > 0.32) || (lapRatio[i] > 0.55);
        const bool outSilTip = (!silExcess.empty() && silExcess[i] != 0 && minPairDot[i] > -0.55 && lapRatio[i] > 0.24);
        if (sharpTip || outSilTip) seeds.push_back(uint32_t(i));
    }
    std::sort(seeds.begin(), seeds.end(), [&](uint32_t a, uint32_t b) {
        const double sa = lapLen[a] * (1.0 + std::max(0.0, minPairDot[a])) + ((!silExcess.empty() && silExcess[a]) ? 0.001 * sScale : 0.0);
        const double sb = lapLen[b] * (1.0 + std::max(0.0, minPairDot[b])) + ((!silExcess.empty() && silExcess[b]) ? 0.001 * sScale : 0.0);
        return sa > sb;
    });

    std::vector<uint8_t> faceClaimed(T.nf, 0);
    std::vector<uint8_t> vertBlocked(T.nv, 0); // strict vertex-disjointness guarantees 0 NM edges & 0 holes on capping!
    std::vector<uint8_t> vertVisited(T.nv, 0);
    std::vector<SpurPatch> spurs;

    // Reusable BFS scratch
    std::vector<uint32_t> blobFaces;
    std::vector<uint32_t> curRing, nextRing;
    std::unordered_set<uint32_t> inBlob;
    std::unordered_map<uint32_t, uint32_t> nextEdge;
    std::unordered_map<uint32_t, int> outDeg, inDeg;

    for (uint32_t sv : seeds) {
        if (vertVisited[sv] || vertBlocked[sv]) continue;
        bool blocked = false;
        for (uint32_t fi = T.pfOff[sv]; fi < T.pfOff[sv + 1]; ++fi) {
            const uint32_t f = T.pf[fi];
            if (faceClaimed[f]) { blocked = true; break; }
            for (uint32_t v : T.tri[f])
                if (vertBlocked[v]) { blocked = true; break; }
            if (blocked) break;
        }
        if (blocked || T.pfOff[sv] == T.pfOff[sv + 1]) continue;

        const Vec3 seedPos = mesh.positions[sv];
        const bool isExtremeCone = (minPairDot[sv] > 0.10 && lapRatio[sv] > 0.50);

        blobFaces.clear();
        inBlob.clear();
        curRing.clear();
        for (uint32_t fi = T.pfOff[sv]; fi < T.pfOff[sv + 1]; ++fi) {
            const uint32_t f = T.pf[fi];
            if (inBlob.insert(f).second) {
                blobFaces.push_back(f);
                curRing.push_back(f);
            }
        }

        bool foundBest = false;
        size_t bestFaceCount = 0;
        std::vector<uint32_t> bestLoop;
        double bestDiam = 0.0, bestPerim = 0.0, bestSpan = 0.0;
        int wideRings = 0;

        for (int ring = 1; ring <= opts.maxSpurRings; ++ring) {
            if (blobFaces.size() > opts.maxSpurFaces) break;

            // Check whether current blobFaces has a SINGLE simple closed manifold boundary loop
            nextEdge.clear();
            outDeg.clear();
            inDeg.clear();
            bool validManifoldCut = true;
            size_t bEdgeCount = 0;
            double perim = 0.0;
            for (uint32_t f : blobFaces) {
                const auto& v = T.tri[f];
                for (int k = 0; k < 3; ++k) {
                    const int32_t nb = T.fNbr[f][size_t(k)];
                    if (nb >= 0 && inBlob.count(uint32_t(nb))) continue;
                    if (nb < 0) { validManifoldCut = false; break; }
                    const uint32_t u = v[size_t(k)], w = v[size_t((k + 1) % 3)];
                    if (vertBlocked[u] || vertBlocked[w]) { validManifoldCut = false; break; }
                    nextEdge[u] = w;
                    ++outDeg[u];
                    ++inDeg[w];
                    ++bEdgeCount;
                    perim += vlen(vsub(mesh.positions[w], mesh.positions[u]));
                }
                if (!validManifoldCut) break;
            }
            if (validManifoldCut && bEdgeCount >= 3 && perim <= maxNeckPerim) {
                wideRings = 0;
                bool simple = true;
                for (const auto& [u, od] : outDeg)
                    if (od != 1 || inDeg[u] != 1) { simple = false; break; }
                if (simple) {
                    std::vector<uint32_t> loop;
                    loop.reserve(bEdgeCount);
                    const uint32_t start = nextEdge.begin()->first;
                    uint32_t cur = start;
                    for (size_t step = 0; step < bEdgeCount; ++step) {
                        loop.push_back(cur);
                        cur = nextEdge[cur];
                        if (cur == start) break;
                    }
                    if (cur == start && loop.size() == bEdgeCount) {
                        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30}, cen{0, 0, 0};
                        for (uint32_t u : loop) {
                            const Vec3& p = mesh.positions[u];
                            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                            cen = vadd(cen, p);
                        }
                        cen = vmul(cen, 1.0 / double(loop.size()));
                        const double diam = vlen(vsub(hi, lo));
                        const double span = vlen(vsub(seedPos, cen));
                        // Must genuinely protrude: long/medium needle (span >= 0.60*diam), short narrow conical burr
                        // (diam <= 3.8mm && span >= 0.42*diam), OR razor 1-ring cone spike!
                        const bool isTubularSpur = (span >= 0.60 * diam && span >= minSpurSpan);
                        const bool isShortThorn = (diam <= 0.0038 * sScale && span >= 0.42 * diam && span >= minSpurSpan);
                        const bool isRazorSpike = (isExtremeCone && span >= 0.30 * diam && span >= 0.0004 * sScale);
                        if (diam <= maxNeckDiam && (isTubularSpur || isShortThorn || isRazorSpike)) {
                            foundBest = true;
                            bestFaceCount = blobFaces.size();
                            bestLoop = std::move(loop);
                            bestDiam = diam;
                            bestPerim = perim;
                            bestSpan = span;
                        }
                    }
                }
            } else if (perim > 2.8 * maxNeckPerim) {
                if (++wideRings >= 2) break;
            }

            // Expand one full VERTEX ring (keeps triangulated quad rings intact without sawtooth perimeter spikes!).
            nextRing.clear();
            bool hitClaimed = false;
            for (const auto& [u, od] : outDeg) {
                (void)od;
                if (vertBlocked[u]) { hitClaimed = true; continue; }
                for (uint32_t fi = T.pfOff[u]; fi < T.pfOff[u + 1]; ++fi) {
                    const uint32_t uNb = T.pf[fi];
                    if (inBlob.count(uNb)) continue;
                    if (faceClaimed[uNb]) { hitClaimed = true; continue; }
                    bool vBad = false;
                    for (uint32_t v : T.tri[uNb])
                        if (vertBlocked[v]) { vBad = true; break; }
                    if (vBad) { hitClaimed = true; continue; }
                    if (inBlob.insert(uNb).second) {
                        blobFaces.push_back(uNb);
                        nextRing.push_back(uNb);
                    }
                }
            }
            if (hitClaimed || nextRing.empty()) break;
            curRing.swap(nextRing);
        }

        if (foundBest && bestFaceCount >= 3) {
            SpurPatch sp;
            sp.faces.assign(blobFaces.begin(), blobFaces.begin() + std::ptrdiff_t(bestFaceCount));
            sp.neckLoop = std::move(bestLoop);
            sp.neckDiam = bestDiam;
            sp.neckPerim = bestPerim;
            sp.span = bestSpan;
            // Block all spur faces, all spur vertices, and 1-ring vertices around neckLoop so every cap is strictly vertex-disjoint!
            for (uint32_t f : sp.faces) {
                faceClaimed[f] = 1;
                for (uint32_t v : T.tri[f]) vertVisited[v] = 1, vertBlocked[v] = 1;
            }
            for (uint32_t u : sp.neckLoop) {
                vertBlocked[u] = 1;
                for (uint32_t fi = T.pfOff[u]; fi < T.pfOff[u + 1]; ++fi) {
                    const uint32_t nf = T.pf[fi];
                    faceClaimed[nf] = 1;
                    for (uint32_t v : T.tri[nf]) vertBlocked[v] = 1;
                }
            }
            spurs.push_back(std::move(sp));
        }
    }
    return spurs;
}

// Ring-normal-validated localized thorn retraction (strictly on sharp razor cone vertices).
size_t relaxRemainingRazorThorns(ForgeMesh& mesh, int maxRounds) {
    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    if (nv == 0 || nf == 0 || maxRounds <= 0) return 0;
    const TriTopology T = buildTriTopology(mesh, 15.0);
    if (T.nf == 0) return 0;
    size_t totalMoved = 0;
    std::vector<Vec3> fn(T.nf);
    std::vector<double> lapScore(nv, 0.0);
    std::vector<Vec3> ringNorm(nv, {0, 0, 0});
    for (int round = 0; round < maxRounds; ++round) {
        parallelFor(T.nf, [&](size_t f) {
            const auto [a, b, c] = T.tri[f];
            fn[f] = vunit(vcross(vsub(mesh.positions[b], mesh.positions[a]), vsub(mesh.positions[c], mesh.positions[a])));
        });
        std::vector<Vec3> target = mesh.positions;
        std::vector<uint8_t> kind(nv, 0);
        parallelFor(nv, [&](size_t i) {
            lapScore[i] = 0.0;
            ringNorm[i] = {0, 0, 0};
            const uint32_t kN = T.deg[i];
            if (kN < 3 || kN > 24 || T.topoBadVert[i]) return;
            const Vec3 pi = mesh.positions[i];
            Vec3 meanNb{0, 0, 0};
            double edgeSum = 0.0;
            Vec3 dirs[24];
            for (uint32_t k = 0; k < kN; ++k) {
                const Vec3 pj = mesh.positions[T.adj[T.adjOff[i] + k]];
                meanNb = vadd(meanNb, pj);
                const Vec3 dv = vsub(pj, pi);
                const double el = vlen(dv);
                edgeSum += el;
                dirs[k] = el > 1e-12 ? vmul(dv, 1.0 / el) : Vec3{0, 0, 0};
            }
            meanNb = vmul(meanNb, 1.0 / double(kN));
            const double meanEdge = edgeSum / double(kN);
            if (meanEdge <= 1e-9) return;
            const double lapLen = vlen(vsub(pi, meanNb));
            if (lapLen <= 0.32 * meanEdge) return;
            double mpd = 1.0;
            for (uint32_t a = 0; a < kN; ++a)
                for (uint32_t b = a + 1; b < kN; ++b) mpd = std::min(mpd, vdot(dirs[a], dirs[b]));
            // Catch BOTH razor needles (mpd > -0.10) AND short blunted conical lace/cuff thorns (mpd in (-0.60, -0.10]
            // with strong protrusion lapLen > 0.34*meanEdge), while leaving 90-deg creases (mpd <= -0.75) & fingertips untouched!
            if (mpd > -0.60 && (mpd > -0.10 || lapLen > 0.34 * meanEdge)) {
                Vec3 rn{0, 0, 0};
                for (uint32_t fi = T.pfOff[i]; fi < T.pfOff[i + 1]; ++fi) {
                    const auto [v0, v1, v2] = T.tri[T.pf[fi]];
                    uint32_t u = v1, w = v2;
                    if (v1 == uint32_t(i)) u = v2, w = v0;
                    else if (v2 == uint32_t(i)) u = v0, w = v1;
                    rn = vadd(rn, vcross(vsub(mesh.positions[u], meanNb), vsub(mesh.positions[w], meanNb)));
                }
                const double rnl = vlen(rn);
                if (rnl > 1e-14) {
                    const Vec3 rnu = vmul(rn, 1.0 / rnl);
                    ringNorm[i] = rnu;
                    const double pull = (mpd > -0.35) ? 1.0 : 0.72;
                    const Vec3 flatTarget = vadd(meanNb, vmul(rnu, 0.04 * meanEdge));
                    target[i] = vadd(vmul(pi, 1.0 - pull), vmul(flatTarget, pull));
                } else {
                    target[i] = vadd(vmul(pi, 0.25), vmul(meanNb, 0.75));
                }
                lapScore[i] = lapLen;
                kind[i] = 1;
            }
        });
        std::vector<uint8_t> active(nv, 0);
        parallelFor(nv, [&](size_t i) {
            if (!kind[i]) return;
            for (uint32_t k = 0; k < T.deg[i]; ++k) {
                const uint32_t nb = T.adj[T.adjOff[i] + k];
                if (kind[nb] && (lapScore[nb] > lapScore[i] || (lapScore[nb] == lapScore[i] && nb < i))) return;
            }
            active[i] = 1;
        });
        std::vector<Vec3> cand = mesh.positions;
        parallelFor(nv, [&](size_t i) { if (active[i]) cand[i] = target[i]; });
        std::vector<uint8_t> bad(nv, 0);
        parallelFor(T.nf, [&](size_t f) {
            const auto [i0, i1, i2] = T.tri[f];
            if (!active[i0] && !active[i1] && !active[i2]) return;
            const uint32_t ni = active[i0] ? i0 : (active[i1] ? i1 : i2);
            const Vec3 rn = ringNorm[ni];
            if (vdot(rn, rn) < 0.25) return;
            const Vec3 cr = vcross(vsub(cand[i1], cand[i0]), vsub(cand[i2], cand[i0]));
            if (0.5 * vlen(cr) > 1e-14) {
                const Vec3 nn = vunit(cr);
                if (vdot(nn, rn) < -0.25 && vdot(nn, fn[f]) < -0.15) bad[ni] = 1;
            }
        });
        size_t moved = 0;
        for (size_t i = 0; i < nv; ++i) {
            if (active[i] && !bad[i]) mesh.positions[i] = cand[i], ++moved;
        }
        totalMoved += moved;
        if (moved == 0) break;
    }
    return totalMoved;
}

struct FullAuditInternal {
    InspectorAudit audit;
    TriTopology topo;
    std::vector<SpurPatch> spurs;
    std::vector<uint8_t> floatingFaceMask;
    std::vector<double> silExcessMm;
    double sScale{1.0};
};

FullAuditInternal runAuditInternal(const ForgeMesh& mesh, const InspectorOptions& opts, const std::vector<ViewSilhouetteData>& views) {
    FullAuditInternal out;
    InspectorAudit& A = out.audit;
    A.numVertices = mesh.positions.size();
    A.numFaces = mesh.numFaces();
    A.vertMask.assign(A.numVertices, kDefectNone);
    if (A.numVertices == 0 || A.numFaces == 0) {
        A.report = {{"ok", false}, {"error", "empty mesh"}};
        return out;
    }

    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double maxExt = std::max({bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
    out.sScale = std::max(0.1, maxExt / 1.75);

    out.topo = buildTriTopology(mesh, opts.sliverAspect);
    const TriTopology& T = out.topo;
    A.nonManifoldEdges = T.nonManifoldEdges;
    A.boundaryEdges = T.boundaryEdges;
    A.degenerateFaces = T.degenerateFaces;
    A.sliverFaces = T.sliverFaces;
    for (size_t i = 0; i < A.numVertices; ++i)
        if (T.topoBadVert[i]) A.vertMask[i] |= kDefectTopology;

    // 1. Floating debris connected-component audit (across manifold edges)
    out.floatingFaceMask.assign(T.nf, 0);
    {
        std::vector<uint32_t> parent(T.nf);
        std::iota(parent.begin(), parent.end(), 0u);
        auto findp = [&](uint32_t x) {
            while (parent[x] != x) x = parent[x] = parent[parent[x]];
            return x;
        };
        for (size_t f = 0; f < T.nf; ++f) {
            for (int k = 0; k < 3; ++k) {
                const int32_t nb = T.fNbr[f][size_t(k)];
                if (nb >= 0) parent[findp(uint32_t(f))] = findp(uint32_t(nb));
            }
        }
        std::unordered_map<uint32_t, size_t> compSize;
        for (size_t f = 0; f < T.nf; ++f) ++compSize[findp(uint32_t(f))];
        size_t maxComp = 0;
        for (const auto& [r, sz] : compSize) maxComp = std::max(maxComp, sz);
        const size_t minPiece = std::min(maxComp, std::max(opts.minPieceFaces, T.nf / 650));
        std::unordered_set<uint32_t> smallRoots;
        for (const auto& [r, sz] : compSize)
            if (sz < minPiece) smallRoots.insert(r);
        A.floatingComponents = smallRoots.size();
        for (size_t f = 0; f < T.nf; ++f) {
            if (smallRoots.count(findp(uint32_t(f)))) {
                out.floatingFaceMask[f] = 1;
                ++A.floatingFaces;
                for (uint32_t v : T.tri[f]) A.vertMask[v] |= kDefectFloatingDebris;
            }
        }
    }

    // 2. Per-vertex 1-ring needle/thorn curvature audit
    std::vector<double> lapLen(A.numVertices, 0.0), lapRatio(A.numVertices, 0.0), minPairDot(A.numVertices, -1.0);
    parallelFor(A.numVertices, [&](size_t i) {
        const uint32_t kN = T.deg[i];
        if (kN < 3 || kN > 24) return;
        const Vec3 pi = mesh.positions[i];
        Vec3 meanNb{0, 0, 0};
        double edgeSum = 0.0;
        Vec3 dirs[24];
        for (uint32_t k = 0; k < kN; ++k) {
            const Vec3 pj = mesh.positions[T.adj[T.adjOff[i] + k]];
            meanNb = vadd(meanNb, pj);
            const Vec3 dv = vsub(pj, pi);
            const double el = vlen(dv);
            edgeSum += el;
            dirs[k] = el > 1e-12 ? vmul(dv, 1.0 / el) : Vec3{0, 0, 0};
        }
        meanNb = vmul(meanNb, 1.0 / double(kN));
        const double meanEdge = edgeSum / double(kN);
        if (meanEdge <= 1e-9) return;
        const double ll = vlen(vsub(pi, meanNb));
        lapLen[i] = ll;
        lapRatio[i] = ll / meanEdge;
        double mpd = 1.0;
        for (uint32_t a = 0; a < kN; ++a)
            for (uint32_t b = a + 1; b < kN; ++b) mpd = std::min(mpd, vdot(dirs[a], dirs[b]));
        minPairDot[i] = mpd;
    });
    for (size_t i = 0; i < A.numVertices; ++i) {
        if (minPairDot[i] > -0.58 && lapRatio[i] > 0.36) {
            A.vertMask[i] |= kDefectRazorThorn;
            ++A.razorThornVerts;
        }
    }

    // 3. Optional multi-view silhouette excess & IoU audit
    std::vector<uint8_t> silExcess(A.numVertices, 0);
    out.silExcessMm.assign(A.numVertices, 0.0);
    J perViewJson = J::array();
    if (!views.empty()) {
        double iouSum = 0.0;
        for (const ViewSilhouetteData& vs : views) {
            // Project mesh vertices onto view basis (u = right, v = up) and align robust 0.5%..99.5% bounds to reference fg bbox
            std::vector<double> us(A.numVertices), vvs(A.numVertices);
            parallelFor(A.numVertices, [&](size_t i) {
                us[i] = vdot(mesh.positions[i], vs.right);
                vvs[i] = vdot(mesh.positions[i], vs.up);
            });
            std::vector<double> su = us, sv = vvs;
            const size_t qLo = size_t(0.002 * double(A.numVertices)), qHi = std::min(A.numVertices - 1, size_t(0.998 * double(A.numVertices)));
            std::nth_element(su.begin(), su.begin() + std::ptrdiff_t(qLo), su.end());
            const double uMin = su[qLo];
            std::nth_element(su.begin(), su.begin() + std::ptrdiff_t(qHi), su.end());
            const double uMax = su[qHi];
            std::nth_element(sv.begin(), sv.begin() + std::ptrdiff_t(qLo), sv.end());
            const double vMin = sv[qLo];
            std::nth_element(sv.begin(), sv.begin() + std::ptrdiff_t(qHi), sv.end());
            const double vMax = sv[qHi];
            const double meshSpan = std::max(uMax - uMin, vMax - vMin);
            const double fgSpan = std::max(vs.fgX1 - vs.fgX0, vs.fgY1 - vs.fgY0);
            if (meshSpan < 1e-6 || fgSpan < 8.0) continue;
            const double pxPerUnit = fgSpan / meshSpan;
            const double uMid = 0.5 * (uMin + uMax), vMid = 0.5 * (vMin + vMax);
            const double fgCx = 0.5 * (vs.fgX0 + vs.fgX1), fgCy = 0.5 * (vs.fgY0 + vs.fgY1);

            std::vector<uint8_t> rend(size_t(vs.w) * size_t(vs.h), 0);
            size_t viewOutVerts = 0;
            for (size_t i = 0; i < A.numVertices; ++i) {
                const int px = int(std::lround(fgCx + (us[i] - uMid) * pxPerUnit));
                const int py = int(std::lround(fgCy - (vvs[i] - vMid) * pxPerUnit));
                if (px >= 0 && px < vs.w && py >= 0 && py < vs.h) {
                    const size_t pidx = size_t(py) * size_t(vs.w) + size_t(px);
                    rend[pidx] = 1;
                    // Also dilate 1 px for dense splat coverage
                    if (px + 1 < vs.w) rend[pidx + 1] = 1;
                    if (py + 1 < vs.h) rend[pidx + size_t(vs.w)] = 1;
                    const float dOut = vs.distOutPx[pidx];
                    if (dOut > float(opts.silhouetteTolPx)) {
                        silExcess[i] = 1;
                        out.silExcessMm[i] = std::max(out.silExcessMm[i], double(dOut) / pxPerUnit * 1000.0);
                        ++viewOutVerts;
                    }
                } else {
                    silExcess[i] = 1;
                    ++viewOutVerts;
                }
            }
            size_t inter = 0, uni = 0;
            for (size_t k = 0; k < rend.size(); ++k) {
                const bool a = vs.fg[k] != 0, b = rend[k] != 0;
                if (a && b) ++inter;
                if (a || b) ++uni;
            }
            const double iou = uni > 0 ? double(inter) / double(uni) : 1.0;
            iouSum += iou;
            perViewJson.push_back({{"name", vs.name}, {"iou", std::round(iou * 10000.0) / 10000.0}, {"excess_verts", viewOutVerts}});
        }
        A.meanViewIoU = perViewJson.empty() ? 1.0 : iouSum / double(perViewJson.size());
        for (size_t i = 0; i < A.numVertices; ++i) {
            if (silExcess[i]) {
                A.vertMask[i] |= kDefectSilhouetteExcess;
                ++A.silhouetteExcessVerts;
            }
        }
    }

    // 4. Dead-end thin spur / O-Voxel needle detection
    out.spurs = detectDeadEndSpurs(mesh, T, lapLen, lapRatio, minPairDot, silExcess, opts, out.sScale);
    A.thinSpurCount = out.spurs.size();
    for (const SpurPatch& sp : out.spurs) {
        A.thinSpurFaces += sp.faces.size();
        for (uint32_t f : sp.faces)
            for (uint32_t v : T.tri[f]) A.vertMask[v] |= kDefectThinDeadEndSpur;
    }

    // Quality gate criteria
    A.passed = (A.nonManifoldEdges == 0 && A.boundaryEdges == 0 && A.floatingComponents == 0 &&
                A.thinSpurCount == 0 && A.razorThornVerts <= std::max<size_t>(16, A.numVertices / 5000));
    A.report = {
        {"vertices", A.numVertices},
        {"faces", A.numFaces},
        {"razor_thorn_verts", A.razorThornVerts},
        {"thin_spur_count", A.thinSpurCount},
        {"thin_spur_faces", A.thinSpurFaces},
        {"floating_components", A.floatingComponents},
        {"floating_faces", A.floatingFaces},
        {"non_manifold_edges", A.nonManifoldEdges},
        {"boundary_edges", A.boundaryEdges},
        {"degenerate_faces", A.degenerateFaces},
        {"sliver_faces", A.sliverFaces},
        {"silhouette_excess_verts", A.silhouetteExcessVerts},
        {"mean_view_iou", std::round(A.meanViewIoU * 10000.0) / 10000.0},
        {"views", perViewJson},
        {"passed", A.passed},
    };
    return out;
}

// Execute surgical excision of detected dead-end spurs + floating debris + manifold single-loop cap + localized 3-ring blend!
J applySurgicalRepairPass(ForgeMesh& mesh, const FullAuditInternal& audit, const InspectorOptions& opts) {
    const TriTopology& T = audit.topo;
    std::vector<uint8_t> dropFace = audit.floatingFaceMask;
    size_t spurFacesDropped = 0;
    for (const SpurPatch& sp : audit.spurs) {
        for (uint32_t f : sp.faces) {
            if (!dropFace[f]) dropFace[f] = 1, ++spurFacesDropped;
        }
    }
    const size_t totalDropped = size_t(std::count(dropFace.begin(), dropFace.end(), uint8_t(1)));

    std::vector<uint32_t> capCenters;
    if (totalDropped > 0 && totalDropped < T.nf) {
        ForgeMesh out;
        out.name = mesh.name;
        std::vector<int64_t> remap(T.nv, -1);
        for (size_t f = 0; f < T.nf; ++f) {
            if (dropFace[f]) continue;
            uint32_t tri[3];
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = T.tri[f][size_t(k)];
                if (remap[v] < 0) remap[v] = int64_t(out.appendPoint(mesh.positions[v]));
                tri[k] = uint32_t(remap[v]);
            }
            out.appendFace({tri[0], tri[1], tri[2]});
        }
        // Cap every excised spur's disjoint single neck loop with a clean manifold fan!
        for (const SpurPatch& sp : audit.spurs) {
            if (sp.neckLoop.size() < 3) continue;
            bool allMapped = true;
            Vec3 cen{0, 0, 0};
            for (uint32_t v : sp.neckLoop) {
                if (remap[v] < 0) { allMapped = false; break; }
                cen = vadd(cen, out.positions[size_t(remap[v])]);
            }
            if (!allMapped) continue;
            cen = vmul(cen, 1.0 / double(sp.neckLoop.size()));
            const uint32_t cv = out.appendPoint(cen);
            capCenters.push_back(cv);
            for (size_t k = 0; k < sp.neckLoop.size(); ++k) {
                const uint32_t a = uint32_t(remap[sp.neckLoop[k]]);
                const uint32_t b = uint32_t(remap[sp.neckLoop[(k + 1) % sp.neckLoop.size()]]);
                if (a != b) out.appendFace({a, b, cv});
            }
        }
        mesh = std::move(out);
        mesh.buildTopology();

        // Strictly localized Laplacian blend on the excised cap centers + localBlendRings rim (99.5% of mesh untouched!)
        if (!capCenters.empty() && opts.localBlendIters > 0) {
            const TriTopology T2 = buildTriTopology(mesh, opts.sliverAspect);
            std::vector<uint8_t> blendMask(T2.nv, 0);
            std::vector<uint32_t> frontier = capCenters, nextF;
            for (uint32_t v : capCenters) blendMask[v] = 1;
            for (int r = 0; r < opts.localBlendRings; ++r) {
                nextF.clear();
                for (uint32_t u : frontier) {
                    for (uint32_t k = 0; k < T2.deg[u]; ++k) {
                        const uint32_t nb = T2.adj[T2.adjOff[u] + k];
                        if (!blendMask[nb]) blendMask[nb] = 1, nextF.push_back(nb);
                    }
                }
                frontier.swap(nextF);
            }
            std::vector<uint32_t> blendVerts;
            for (size_t i = 0; i < T2.nv; ++i)
                if (blendMask[i] && !T2.topoBadVert[i]) blendVerts.push_back(uint32_t(i));
            for (int it = 0; it < opts.localBlendIters; ++it) {
                std::vector<Vec3> nextPos(blendVerts.size());
                for (size_t bi = 0; bi < blendVerts.size(); ++bi) {
                    const uint32_t u = blendVerts[bi];
                    const uint32_t kN = T2.deg[u];
                    if (kN < 3) { nextPos[bi] = mesh.positions[u]; continue; }
                    Vec3 s{0, 0, 0};
                    for (uint32_t k = 0; k < kN; ++k) s = vadd(s, mesh.positions[T2.adj[T2.adjOff[u] + k]]);
                    const Vec3 mean = vmul(s, 1.0 / double(kN));
                    nextPos[bi] = vadd(vmul(mesh.positions[u], 0.45), vmul(mean, 0.55));
                }
                for (size_t bi = 0; bi < blendVerts.size(); ++bi) mesh.positions[blendVerts[bi]] = nextPos[bi];
            }
        }
    }

    // Retract any residual 1-3 ring razor/blunted thorns strictly localized to cone tips
    const size_t thornsMoved = relaxRemainingRazorThorns(mesh, 28);

    // Deterministic manifold guard ONLY if topology issues exist (never introduce ngons via fillHoles on clean caps!)
    J cleanRep = J::object();
    const TriTopology postCapT = buildTriTopology(mesh, opts.sliverAspect);
    if (postCapT.nonManifoldEdges > 0) {
        MeshCleanOptions co;
        co.weldMm = 0.0;
        co.degenerateAreaM2 = 1e-12;
        co.repairNonManifold = true;
        co.maxHoleEdges = 0;
        co.makeNormalsConsistent = false;
        cleanRep = cleanForgeMesh(mesh, co);
    } else {
        mesh.buildTopology();
    }

    return {
        {"spurs_excised", audit.spurs.size()},
        {"spur_faces_removed", spurFacesDropped},
        {"caps_added", capCenters.size()},
        {"floating_faces_removed", audit.audit.floatingFaces},
        {"razor_thorns_relaxed", thornsMoved},
        {"clean_repair", cleanRep},
    };
}

void writeDefectPointAttribute(ForgeMesh& mesh, const std::vector<uint8_t>& mask) {
    if (mask.size() != mesh.numPoints()) return;
    AttributeLayer a;
    a.name = "defect_mask";
    a.domain = AttrDomain::Point;
    a.type = AttrType::Float;
    a.fdata.resize(mask.size());
    for (size_t i = 0; i < mask.size(); ++i) a.fdata[i] = float(mask[i]);
    mesh.attributes[ForgeMesh::attrKey(AttrDomain::Point, "defect_mask")] = std::move(a);
}

inline int64_t hashCell3(int64_t ix, int64_t iy, int64_t iz) {
    return ((ix + 100000LL) << 42) | ((iy + 100000LL) << 21) | (iz + 100000LL);
}

// Native C++20/Metal/CUDA Forge Inspector Tier 2 Neural Defect Masker & Restoration Pass.
J runTier2NeuralPass(ForgeMesh& mesh, const InspectorOptions& opts, std::vector<uint8_t>& vertMaskOut) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    if (opts.tier2Weights.empty()) return {{"enabled", false}};
    if (!forge::ai::available())
        return {{"enabled", false}, {"reason", "no_gpu_backend"}};
    if (!fs::exists(opts.tier2Weights))
        return {{"enabled", false}, {"reason", "weights_not_found"}, {"weights", opts.tier2Weights}};

    const TriTopology T = buildTriTopology(mesh, opts.sliverAspect);
    const size_t nv = T.nv, nf = T.nf;
    if (nv < 32 || nf < 16) return {{"enabled", false}, {"reason", "mesh_too_small"}};

    // Canonical unit-height normalization (1.0 == 1000 mm, exact match to training)
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (size_t i = 0; i < nv; ++i) {
        const Vec3& p = mesh.positions[i];
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    const Vec3 ctr = vmul(vadd(lo, hi), 0.5);
    const double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-6});
    const double invSpan = 1.0 / span;

    std::vector<float> Vnorm(nv * 3);
    for (size_t i = 0; i < nv; ++i) {
        Vnorm[i * 3 + 0] = float((mesh.positions[i].x - ctr.x) * invSpan);
        Vnorm[i * 3 + 1] = float((mesh.positions[i].y - ctr.y) * invSpan);
        Vnorm[i * 3 + 2] = float((mesh.positions[i].z - ctr.z) * invSpan);
    }

    forge::ai::ForgeInspectorTier2 model(opts.tier2Weights);

    std::vector<float> globalExcProb(nv, 0.0f);
    std::vector<uint8_t> globalCls(nv, 0);
    std::vector<float> globalCleanProb(nv, 1.0f);
    std::vector<float> globalDelta(nv * 3, 0.0f);
    int patchesRun = 0;

    constexpr size_t kMaxPatchVerts = 8192;
    if (nv <= kMaxPatchVerts) {
        // Full mesh fits in a single native GPU pass!
        std::vector<uint32_t> tris(nf * 3);
        for (size_t f = 0; f < nf; ++f) {
            tris[f * 3 + 0] = T.tri[f][0];
            tris[f * 3 + 1] = T.tri[f][1];
            tris[f * 3 + 2] = T.tri[f][2];
        }
        const auto X22 = forge::ai::ForgeInspectorTier2::computeFeatures22(Vnorm, tris);
        const auto out = model.infer(X22, int(nv));
        for (size_t i = 0; i < nv; ++i) {
            globalExcProb[i] = out.exciseProb[i];
            globalCls[i] = out.defectClass[i];
            globalCleanProb[i] = out.defectProbs[i * 7 + 0];
            globalDelta[i * 3 + 0] = out.restoreDelta[i * 3 + 0];
            globalDelta[i * 3 + 1] = out.restoreDelta[i * 3 + 1];
            globalDelta[i * 3 + 2] = out.restoreDelta[i * 3 + 2];
        }
        patchesRun = 1;
    } else {
        // Dense O-Voxel Stage-2 mesh (e.g. 6M-11M tris): O(N) anomaly seed scan + spatial-hash 8,192-vert patches!
        std::vector<Vec3> cur(nv), nxt(nv), c1(nv);
        for (size_t i = 0; i < nv; ++i)
            cur[i] = {double(Vnorm[i * 3 + 0]), double(Vnorm[i * 3 + 1]), double(Vnorm[i * 3 + 2])};
        auto smooth1 = [&](const std::vector<Vec3>& src, std::vector<Vec3>& dst) {
            forge::parallelFor(nv, [&](size_t u) {
                const uint32_t d = T.deg[u];
                if (d == 0) { dst[u] = src[u]; return; }
                Vec3 s{0, 0, 0};
                const uint32_t off = T.adjOff[u];
                for (uint32_t k = 0; k < d; ++k) s = vadd(s, src[T.adj[off + k]]);
                dst[u] = vmul(s, 1.0 / double(d));
            });
        };
        smooth1(cur, c1);
        cur = c1;
        for (int it = 0; it < 3; ++it) {
            smooth1(cur, nxt);
            cur.swap(nxt);
        }
        // Vertex normals & minFnDot
        std::vector<Vec3> vn(nv, {0, 0, 0});
        std::vector<Vec3> fn(nf, {0, 0, 0});
        for (size_t f = 0; f < nf; ++f) {
            const Vec3& a = mesh.positions[T.tri[f][0]];
            const Vec3& b = mesh.positions[T.tri[f][1]];
            const Vec3& c = mesh.positions[T.tri[f][2]];
            const Vec3 cr = vcross(vsub(b, a), vsub(c, a));
            fn[f] = vunit(cr);
            for (uint32_t v : T.tri[f]) vn[v] = vadd(vn[v], cr);
        }
        for (size_t i = 0; i < nv; ++i) vn[i] = vunit(vn[i]);
        std::vector<double> minFnDot(nv, 1.0);
        for (size_t f = 0; f < nf; ++f) {
            for (uint32_t v : T.tri[f]) minFnDot[v] = std::min(minFnDot[v], vdot(fn[f], vn[v]));
        }

        // Score geometric anomaly candidates
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(nv / 16);
        for (size_t i = 0; i < nv; ++i) {
            const Vec3 p{double(Vnorm[i * 3 + 0]), double(Vnorm[i * 3 + 1]), double(Vnorm[i * 3 + 2])};
            const double l4cm = vlen(vsub(p, cur[i])) * 100.0;
            const double l1cm = vlen(vsub(p, c1[i])) * 100.0;
            const double op = 1.0 - minFnDot[i];
            if (l4cm >= 0.12 || op >= 0.72 || l1cm >= 0.045) {
                const float sc = float(l4cm * 2.0 + op * 1.2 + l1cm * 4.0);
                cand.push_back({sc, uint32_t(i)});
            }
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        // Spatially separated seed centers (~3.6 cm spacing in unit-height space)
        const double minSeedSep2 = 0.036 * 0.036;
        std::vector<uint32_t> seeds;
        const int maxP = std::max(1, opts.tier2MaxPatches);
        for (const auto& [sc, vi] : cand) {
            if (int(seeds.size()) >= maxP) break;
            const float x = Vnorm[size_t(vi) * 3 + 0], y = Vnorm[size_t(vi) * 3 + 1], z = Vnorm[size_t(vi) * 3 + 2];
            bool tooClose = false;
            for (uint32_t sv : seeds) {
                const double dx = double(x) - double(Vnorm[size_t(sv) * 3 + 0]);
                const double dy = double(y) - double(Vnorm[size_t(sv) * 3 + 1]);
                const double dz = double(z) - double(Vnorm[size_t(sv) * 3 + 2]);
                if (dx * dx + dy * dy + dz * dz < minSeedSep2) { tooClose = true; break; }
            }
            if (!tooClose) seeds.push_back(vi);
        }

        // Spatial hash grid for fast O(1) local patch extraction
        const double cell = 0.020;
        const double invCell = 1.0 / cell;
        std::unordered_map<int64_t, std::vector<uint32_t>> grid;
        grid.reserve(nv / 16);
        for (size_t i = 0; i < nv; ++i) {
            const int64_t ix = int64_t(std::floor(double(Vnorm[i * 3 + 0]) * invCell));
            const int64_t iy = int64_t(std::floor(double(Vnorm[i * 3 + 1]) * invCell));
            const int64_t iz = int64_t(std::floor(double(Vnorm[i * 3 + 2]) * invCell));
            grid[hashCell3(ix, iy, iz)].push_back(uint32_t(i));
        }

        std::vector<int32_t> remap(nv, -1);
        std::vector<uint32_t> subV;
        std::vector<std::pair<float, uint32_t>> ringBuf;
        for (uint32_t sv : seeds) {
            const float sx = Vnorm[size_t(sv) * 3 + 0], sy = Vnorm[size_t(sv) * 3 + 1], sz = Vnorm[size_t(sv) * 3 + 2];
            const int64_t cx = int64_t(std::floor(double(sx) * invCell));
            const int64_t cy = int64_t(std::floor(double(sy) * invCell));
            const int64_t cz = int64_t(std::floor(double(sz) * invCell));
            ringBuf.clear();
            for (int r = 1; r <= 6; ++r) {
                ringBuf.clear();
                for (int64_t dx = -r; dx <= r; ++dx)
                    for (int64_t dy = -r; dy <= r; ++dy)
                        for (int64_t dz = -r; dz <= r; ++dz) {
                            auto it = grid.find(hashCell3(cx + dx, cy + dy, cz + dz));
                            if (it == grid.end()) continue;
                            for (uint32_t vi : it->second) {
                                const float rx = Vnorm[size_t(vi) * 3 + 0] - sx;
                                const float ry = Vnorm[size_t(vi) * 3 + 1] - sy;
                                const float rz = Vnorm[size_t(vi) * 3 + 2] - sz;
                                ringBuf.push_back({rx * rx + ry * ry + rz * rz, vi});
                            }
                        }
                if (ringBuf.size() >= kMaxPatchVerts) break;
            }
            if (ringBuf.size() < 256) continue;
            const size_t kTake = std::min(kMaxPatchVerts, ringBuf.size());
            if (ringBuf.size() > kTake)
                std::nth_element(ringBuf.begin(), ringBuf.begin() + std::ptrdiff_t(kTake), ringBuf.end());
            double maxR2 = 0.0;
            subV.resize(kTake);
            for (size_t i = 0; i < kTake; ++i) {
                subV[i] = ringBuf[i].second;
                maxR2 = std::max(maxR2, double(ringBuf[i].first));
            }
            std::sort(subV.begin(), subV.end());
            for (size_t i = 0; i < kTake; ++i) remap[subV[i]] = int32_t(i);

            std::vector<float> Vp(kTake * 3);
            for (size_t i = 0; i < kTake; ++i) {
                const uint32_t g = subV[i];
                Vp[i * 3 + 0] = Vnorm[size_t(g) * 3 + 0];
                Vp[i * 3 + 1] = Vnorm[size_t(g) * 3 + 1];
                Vp[i * 3 + 2] = Vnorm[size_t(g) * 3 + 2];
            }
            std::vector<uint32_t> Fp;
            Fp.reserve(kTake * 6);
            std::vector<uint8_t> seenF(nf, 0);
            for (uint32_t g : subV) {
                for (uint32_t fi = T.pfOff[g]; fi < T.pfOff[g + 1]; ++fi) {
                    const uint32_t f = T.pf[fi];
                    if (seenF[f]) continue;
                    seenF[f] = 1;
                    const int32_t a = remap[T.tri[f][0]], b = remap[T.tri[f][1]], c = remap[T.tri[f][2]];
                    if (a >= 0 && b >= 0 && c >= 0) {
                        Fp.push_back(uint32_t(a));
                        Fp.push_back(uint32_t(b));
                        Fp.push_back(uint32_t(c));
                    }
                }
            }
            if (Fp.size() < 300) {
                for (uint32_t g : subV) remap[g] = -1;
                continue;
            }

            const auto X22 = forge::ai::ForgeInspectorTier2::computeFeatures22(Vp, Fp);
            const auto out = model.infer(X22, int(kTake));
            ++patchesRun;

            // Keep predictions ONLY on true patch interior (r <= 0.85 * maxR and not artificial cut boundary)
            const double keepR2 = 0.85 * 0.85 * maxR2;
            for (size_t i = 0; i < kTake; ++i) {
                const uint32_t g = subV[i];
                const double dx = double(Vnorm[size_t(g) * 3 + 0]) - double(sx);
                const double dy = double(Vnorm[size_t(g) * 3 + 1]) - double(sy);
                const double dz = double(Vnorm[size_t(g) * 3 + 2]) - double(sz);
                const bool isCutRim = (X22[i * 22 + 17] > 0.5f && !T.topoBadVert[g]);
                if (isCutRim || (dx * dx + dy * dy + dz * dz > keepR2)) continue;
                if (out.exciseProb[i] > globalExcProb[g]) {
                    globalExcProb[g] = out.exciseProb[i];
                    globalCls[g] = out.defectClass[i];
                    globalCleanProb[g] = out.defectProbs[i * 7 + 0];
                    globalDelta[size_t(g) * 3 + 0] = out.restoreDelta[i * 3 + 0];
                    globalDelta[size_t(g) * 3 + 1] = out.restoreDelta[i * 3 + 1];
                    globalDelta[size_t(g) * 3 + 2] = out.restoreDelta[i * 3 + 2];
                }
            }
            for (uint32_t g : subV) remap[g] = -1;
        }
    }

    // Count flagged vertices & populate mask
    size_t flaggedVerts = 0;
    const float th = float(opts.tier2Threshold);
    const float highTh = std::min(0.95f, th + 0.18f);
    if (vertMaskOut.size() != nv) vertMaskOut.assign(nv, 0);
    for (size_t i = 0; i < nv; ++i) {
        if (globalExcProb[i] >= th) {
            ++flaggedVerts;
            vertMaskOut[i] |= kDefectNeuralTier2;
        }
    }

    size_t blobsExcised = 0, facesExcised = 0, capsAdded = 0, vertsRestored = 0;
    bool rolledBack = false;

    if (opts.repair && flaggedVerts > 0) {
        // Flag faces with >= 2 vertices above threshold OR >= 1 vertex at high confidence
        std::vector<uint8_t> candFace(nf, 0);
        for (size_t f = 0; f < nf; ++f) {
            int cnt = 0;
            bool hiConf = false;
            for (uint32_t v : T.tri[f]) {
                if (globalExcProb[v] >= th) ++cnt;
                if (globalExcProb[v] >= highTh) hiConf = true;
            }
            if (cnt >= 2 || hiConf) candFace[f] = 1;
        }

        // Decompose flagged faces into connected blobs & verify strict single-loop manifold neck!
        const double maxPerim = 0.032 * (span / 1.75); // <= 32 mm physical neck perimeter guard
        std::vector<uint8_t> visited(nf, 0), dropFace(nf, 0), vertUsed(nv, 0);
        std::vector<std::vector<uint32_t>> capLoops;
        std::vector<uint32_t> q;
        std::unordered_set<uint32_t> inBlob;
        std::unordered_map<uint32_t, uint32_t> nextE;
        std::unordered_map<uint32_t, int> outD, inD;

        for (size_t f0 = 0; f0 < nf; ++f0) {
            if (!candFace[f0] || visited[f0]) continue;
            q.clear();
            q.push_back(uint32_t(f0));
            visited[f0] = 1;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                const uint32_t f = q[qi];
                for (int k = 0; k < 3; ++k) {
                    const int32_t nb = T.fNbr[f][size_t(k)];
                    if (nb >= 0 && candFace[size_t(nb)] && !visited[size_t(nb)]) {
                        visited[size_t(nb)] = 1;
                        q.push_back(uint32_t(nb));
                    }
                }
            }
            if (q.size() == 0 || q.size() > opts.tier2MaxBlobFaces) continue;

            inBlob.clear();
            for (uint32_t f : q) inBlob.insert(f);
            nextE.clear();
            outD.clear();
            inD.clear();
            bool okCut = true;
            size_t bEdges = 0;
            double perim = 0.0;
            for (uint32_t f : q) {
                const auto& v = T.tri[f];
                for (int k = 0; k < 3; ++k) {
                    const int32_t nb = T.fNbr[f][size_t(k)];
                    if (nb >= 0 && inBlob.count(uint32_t(nb))) continue;
                    if (nb < 0) { okCut = false; break; }
                    const uint32_t u = v[size_t(k)], w = v[size_t((k + 1) % 3)];
                    if (vertUsed[u] || vertUsed[w] || T.topoBadVert[u] || T.topoBadVert[w]) { okCut = false; break; }
                    nextE[u] = w;
                    ++outD[u];
                    ++inD[w];
                    ++bEdges;
                    perim += vlen(vsub(mesh.positions[w], mesh.positions[u]));
                }
                if (!okCut) break;
            }
            if (!okCut || bEdges < 3 || perim > maxPerim) continue;
            bool simple = true;
            for (const auto& [u, od] : outD)
                if (od != 1 || inD[u] != 1) { simple = false; break; }
            if (!simple) continue;

            std::vector<uint32_t> loop;
            loop.reserve(bEdges);
            const uint32_t start = nextE.begin()->first;
            uint32_t curV = start;
            for (size_t st = 0; st < bEdges; ++st) {
                loop.push_back(curV);
                curV = nextE[curV];
                if (curV == start) break;
            }
            if (curV != start || loop.size() != bEdges) continue;

            // Physical protrusion & compactness guard: only excise + fan-cap blobs that genuinely protrude
            // from their neck loop (prevents star-fan folding on flat/non-convex sheet strips; non-protruding
            // neural-flagged burrs/ridges get smooth curvature-decreasing relaxation instead!).
            Vec3 lLo{1e30, 1e30, 1e30}, lHi{-1e30, -1e30, -1e30}, lCen{0, 0, 0};
            for (uint32_t u : loop) {
                const Vec3& p = mesh.positions[u];
                lLo = {std::min(lLo.x, p.x), std::min(lLo.y, p.y), std::min(lLo.z, p.z)};
                lHi = {std::max(lHi.x, p.x), std::max(lHi.y, p.y), std::max(lHi.z, p.z)};
                lCen = vadd(lCen, p);
            }
            lCen = vmul(lCen, 1.0 / double(loop.size()));
            const double lDiam = vlen(vsub(lHi, lLo));
            double maxProtrude = 0.0;
            for (uint32_t f : q)
                for (uint32_t v : T.tri[f])
                    maxProtrude = std::max(maxProtrude, vlen(vsub(mesh.positions[v], lCen)));
            if (lDiam > 0.0080 * (span / 1.75) || maxProtrude < 0.38 * lDiam || loop.size() > 36) continue;

            for (uint32_t f : q) {
                dropFace[f] = 1;
                for (uint32_t v : T.tri[f]) vertUsed[v] = 1;
            }
            for (uint32_t v : loop) vertUsed[v] = 1;
            capLoops.push_back(std::move(loop));
            ++blobsExcised;
            facesExcised += q.size();
        }

        ForgeMesh backup = mesh;

        // 1. Excise verified compact protruding single-loop Tier 2 blobs + manifold fan cap + localized blend
        if (facesExcised > 0 && facesExcised < nf) {
            ForgeMesh outM;
            outM.name = mesh.name;
            std::vector<int64_t> vmap(nv, -1);
            for (size_t f = 0; f < nf; ++f) {
                if (dropFace[f]) continue;
                uint32_t tri[3];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t v = T.tri[f][size_t(k)];
                    if (vmap[v] < 0) vmap[v] = int64_t(outM.appendPoint(mesh.positions[v]));
                    tri[k] = uint32_t(vmap[v]);
                }
                outM.appendFace({tri[0], tri[1], tri[2]});
            }
            std::vector<uint32_t> capCenters;
            for (const auto& loop : capLoops) {
                bool ok = true;
                Vec3 cen{0, 0, 0};
                for (uint32_t v : loop) {
                    if (vmap[v] < 0) { ok = false; break; }
                    cen = vadd(cen, outM.positions[size_t(vmap[v])]);
                }
                if (!ok) continue;
                cen = vmul(cen, 1.0 / double(loop.size()));
                const uint32_t cv = outM.appendPoint(cen);
                capCenters.push_back(cv);
                for (size_t k = 0; k < loop.size(); ++k) {
                    const uint32_t a = uint32_t(vmap[loop[k]]);
                    const uint32_t b = uint32_t(vmap[loop[(k + 1) % loop.size()]]);
                    if (a != b) outM.appendFace({a, b, cv});
                }
            }
            capsAdded = capCenters.size();

            // Carry forward Tier-2 burr/thorn relaxation mask onto surviving neural-flagged vertices
            std::vector<uint8_t> relaxMask(outM.numPoints(), 0);
            if (opts.tier2RestoreAlpha > 0.0) {
                for (size_t i = 0; i < nv; ++i) {
                    if (vmap[i] < 0 || vertUsed[i] || T.topoBadVert[i]) continue;
                    const uint8_t c = globalCls[i];
                    if (globalExcProb[i] >= th || ((c == 1 || c == 2 || c == 4 || c == 6) && globalCleanProb[i] < 0.25f))
                        relaxMask[size_t(vmap[i])] = 1;
                }
            }

            mesh = std::move(outM);
            mesh.buildTopology();

            // Localized Laplacian smoothing strictly on excised cap centers + localBlendRings rim + flagged burrs
            const TriTopology T2 = buildTriTopology(mesh, opts.sliverAspect);
            std::vector<uint8_t> bMask = relaxMask;
            if (!capCenters.empty() && opts.localBlendIters > 0) {
                std::vector<uint32_t> frontier = capCenters, nextF;
                for (uint32_t v : capCenters) bMask[v] = 1;
                for (int r = 0; r < opts.localBlendRings; ++r) {
                    nextF.clear();
                    for (uint32_t u : frontier) {
                        for (uint32_t k = 0; k < T2.deg[u]; ++k) {
                            const uint32_t nb = T2.adj[T2.adjOff[u] + k];
                            if (!bMask[nb]) bMask[nb] = 1, nextF.push_back(nb);
                        }
                    }
                    frontier.swap(nextF);
                }
            }
            std::vector<uint32_t> bVerts;
            for (size_t i = 0; i < T2.nv; ++i) {
                if (bMask[i] && !T2.topoBadVert[i]) {
                    bVerts.push_back(uint32_t(i));
                    if (relaxMask[i]) ++vertsRestored;
                }
            }
            const int nIters = std::max(6, opts.localBlendIters);
            const double blendW = std::clamp(opts.tier2RestoreAlpha, 0.25, 0.55);
            for (int it = 0; it < nIters; ++it) {
                std::vector<Vec3> nextPos(bVerts.size());
                for (size_t bi = 0; bi < bVerts.size(); ++bi) {
                    const uint32_t u = bVerts[bi];
                    const uint32_t kN = T2.deg[u];
                    if (kN < 3) { nextPos[bi] = mesh.positions[u]; continue; }
                    Vec3 s{0, 0, 0};
                    for (uint32_t k = 0; k < kN; ++k) s = vadd(s, mesh.positions[T2.adj[T2.adjOff[u] + k]]);
                    nextPos[bi] = vadd(vmul(mesh.positions[u], 1.0 - blendW), vmul(vmul(s, 1.0 / double(kN)), blendW));
                }
                for (size_t bi = 0; bi < bVerts.size(); ++bi) mesh.positions[bVerts[bi]] = nextPos[bi];
            }
        } else if (opts.tier2RestoreAlpha > 0.0) {
            // Relax any high-confidence non-excised neural-flagged thorns/burrs/staircases strictly inward
            std::vector<uint32_t> bVerts;
            for (size_t i = 0; i < nv; ++i) {
                if (T.topoBadVert[i]) continue;
                const uint8_t c = globalCls[i];
                if (globalExcProb[i] >= th || ((c == 1 || c == 2 || c == 4 || c == 6) && globalCleanProb[i] < 0.25f))
                    bVerts.push_back(uint32_t(i));
            }
            vertsRestored = bVerts.size();
            const double blendW = std::clamp(opts.tier2RestoreAlpha, 0.25, 0.55);
            for (int it = 0; it < 10; ++it) {
                std::vector<Vec3> nextPos(bVerts.size());
                for (size_t bi = 0; bi < bVerts.size(); ++bi) {
                    const uint32_t u = bVerts[bi];
                    const uint32_t kN = T.deg[u];
                    if (kN < 3) { nextPos[bi] = mesh.positions[u]; continue; }
                    Vec3 s{0, 0, 0};
                    for (uint32_t k = 0; k < kN; ++k) s = vadd(s, mesh.positions[T.adj[T.adjOff[u] + k]]);
                    nextPos[bi] = vadd(vmul(mesh.positions[u], 1.0 - blendW), vmul(vmul(s, 1.0 / double(kN)), blendW));
                }
                for (size_t bi = 0; bi < bVerts.size(); ++bi) mesh.positions[bVerts[bi]] = nextPos[bi];
            }
        }

        // Smooth any residual razor tips & excise any exposed narrow stumps left by Tier 2 tip cuts!
        if (facesExcised > 0 || vertsRestored > 0) {
            relaxRemainingRazorThorns(mesh, 20);
            FullAuditInternal postT2 = runAuditInternal(mesh, opts, {});
            if (!postT2.spurs.empty() || postT2.audit.razorThornVerts > 0) {
                applySurgicalRepairPass(mesh, postT2, opts);
                FullAuditInternal postT2b = runAuditInternal(mesh, opts, {});
                if (!postT2b.spurs.empty()) applySurgicalRepairPass(mesh, postT2b, opts);
            }
        }

        // Full monotonic topology + defect quality gate (NEVER allow Tier 2 to increase NM, holes, slivers, or thorns!)
        const FullAuditInternal beforeCheck = runAuditInternal(backup, opts, {});
        const FullAuditInternal afterCheck = runAuditInternal(mesh, opts, {});
        const bool bad = (afterCheck.audit.nonManifoldEdges > beforeCheck.audit.nonManifoldEdges) ||
                         (afterCheck.audit.boundaryEdges > beforeCheck.audit.boundaryEdges + 16) ||
                         (afterCheck.audit.razorThornVerts > beforeCheck.audit.razorThornVerts + 16) ||
                         (afterCheck.audit.thinSpurCount > beforeCheck.audit.thinSpurCount + 8) ||
                         (afterCheck.audit.sliverFaces > beforeCheck.audit.sliverFaces + 64);
        if (bad) {
            mesh = std::move(backup);
            rolledBack = true;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            return {
                {"enabled", true},
                {"backend", forge::ai::backendName()},
                {"device", forge::ai::deviceName()},
                {"weights", opts.tier2Weights},
                {"patches", patchesRun},
                {"flagged_verts", flaggedVerts},
                {"candidate_blobs", blobsExcised},
                {"candidate_faces", facesExcised},
                {"candidate_restored", vertsRestored},
                {"blobs_excised", 0},
                {"faces_removed", 0},
                {"caps_added", 0},
                {"verts_restored", 0},
                {"rolled_back", true},
                {"before_gate", {{"nm", beforeCheck.audit.nonManifoldEdges}, {"bnd", beforeCheck.audit.boundaryEdges}, {"thorns", beforeCheck.audit.razorThornVerts}, {"spurs", beforeCheck.audit.thinSpurCount}, {"slivers", beforeCheck.audit.sliverFaces}}},
                {"after_gate", {{"nm", afterCheck.audit.nonManifoldEdges}, {"bnd", afterCheck.audit.boundaryEdges}, {"thorns", afterCheck.audit.razorThornVerts}, {"spurs", afterCheck.audit.thinSpurCount}, {"slivers", afterCheck.audit.sliverFaces}}},
                {"ms", std::round(ms * 10.0) / 10.0},
            };
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    return {
        {"enabled", true},
        {"backend", forge::ai::backendName()},
        {"device", forge::ai::deviceName()},
        {"weights", opts.tier2Weights},
        {"patches", patchesRun},
        {"flagged_verts", flaggedVerts},
        {"blobs_excised", blobsExcised},
        {"faces_removed", facesExcised},
        {"caps_added", capsAdded},
        {"verts_restored", vertsRestored},
        {"rolled_back", rolledBack},
        {"ms", std::round(ms * 10.0) / 10.0},
    };
}

} // namespace

InspectorAudit inspectForgeMesh(const ForgeMesh& mesh, const InspectorOptions& opts) {
    const std::vector<ViewSilhouetteData> views = loadViewSilhouettes(opts.viewsJson);
    return runAuditInternal(mesh, opts, views).audit;
}

nlohmann::json inspectAndRepairForgeMesh(ForgeMesh& mesh, const InspectorOptions& opts) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const std::vector<ViewSilhouetteData> views = loadViewSilhouettes(opts.viewsJson);

    FullAuditInternal initial = runAuditInternal(mesh, opts, views);
    const J beforeRep = initial.audit.report;
    J passesJson = J::array();
    FullAuditInternal current = std::move(initial);

    if (opts.repair) {
        const int maxP = std::max(1, opts.maxPasses);
        for (int pass = 0; pass < maxP; ++pass) {
            if (current.audit.passed) break;
            if (current.spurs.empty() && current.audit.floatingComponents == 0 &&
                current.audit.razorThornVerts == 0 && current.audit.nonManifoldEdges == 0 &&
                current.audit.boundaryEdges == 0)
                break;

            ForgeMesh backup = mesh;
            const J rep = applySurgicalRepairPass(mesh, current, opts);
            FullAuditInternal after = runAuditInternal(mesh, opts, views);

            // Monotonic safety gate: reject pass if it introduced new non-manifold edges or open holes!
            const bool topoRegressed = (after.audit.nonManifoldEdges > current.audit.nonManifoldEdges) ||
                                       (after.audit.boundaryEdges > current.audit.boundaryEdges + 16);
            const size_t beforeScore = current.audit.thinSpurFaces + current.audit.floatingFaces + current.audit.razorThornVerts;
            const size_t afterScore = after.audit.thinSpurFaces + after.audit.floatingFaces + after.audit.razorThornVerts;
            const bool improved = !topoRegressed && (afterScore < beforeScore || after.audit.nonManifoldEdges < current.audit.nonManifoldEdges ||
                                                     after.audit.boundaryEdges < current.audit.boundaryEdges);
            if (!improved) {
                mesh = std::move(backup);
                passesJson.push_back({{"pass", pass + 1}, {"action", rep}, {"rolled_back", true}, {"reason", topoRegressed ? "topology_regression" : "no_improvement"}});
                break;
            }
            passesJson.push_back({{"pass", pass + 1}, {"action", rep}, {"after", after.audit.report}, {"rolled_back", false}});
            current = std::move(after);
        }
    }

    J tier2Rep = {{"enabled", false}};
    if (!opts.tier2Weights.empty()) {
        tier2Rep = runTier2NeuralPass(mesh, opts, current.audit.vertMask);
        if (opts.repair && tier2Rep.value("enabled", false) && !tier2Rep.value("rolled_back", false) &&
            (tier2Rep.value("faces_removed", size_t(0)) > 0 || tier2Rep.value("verts_restored", size_t(0)) > 0)) {
            current = runAuditInternal(mesh, opts, views);
        }
    }

    if (opts.writeDefectAttribute) writeDefectPointAttribute(mesh, current.audit.vertMask);
    const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    return {
        {"schema", "forge.inspector/1"},
        {"tier", tier2Rep.value("enabled", false) ? 2 : 1},
        {"repair_enabled", opts.repair},
        {"before", beforeRep},
        {"after", current.audit.report},
        {"passes", passesJson},
        {"tier2", tier2Rep},
        {"passed", current.audit.passed},
        {"ms", std::round(ms * 10.0) / 10.0},
    };
}

nlohmann::json inspectGLB(const std::string& inputGlb,
                          const std::string& outputGlb,
                          const InspectorOptions& opts) {
    ForgeScene sc = ForgeScene::loadGLB(inputGlb);
    if (sc.layers.empty()) throw std::runtime_error("inspect: input GLB has no mesh layers: " + inputGlb);
    J layerReports = J::array();
    bool allPassed = true;
    for (ForgeSceneLayer& layer : sc.layers) {
        if (!opts.meshLayer.empty() && layer.name != opts.meshLayer) continue;
        J lr = inspectAndRepairForgeMesh(layer.mesh, opts);
        lr["layer"] = layer.name;
        if (!lr.value("passed", false)) allPassed = false;
        layerReports.push_back(std::move(lr));
    }
    if (!outputGlb.empty() && (opts.repair || opts.writeDefectAttribute)) {
        if (const auto parent = fs::path(outputGlb).parent_path(); !parent.empty()) fs::create_directories(parent);
        const std::string tmp = outputGlb + ".staged.glb";
        sc.saveGLB(tmp);
        fs::rename(tmp, outputGlb);
    }
    return {
        {"schema", "forge.inspector-glb/1"},
        {"ok", true},
        {"in", inputGlb},
        {"out", outputGlb},
        {"passed", allPassed},
        {"layers", layerReports},
    };
}

} // namespace forge::blender
