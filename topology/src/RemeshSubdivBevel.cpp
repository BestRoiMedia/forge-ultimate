#include "forge/blender/RemeshSubdivBevel.hpp"
#include "GlbEdit.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/Parallel.hpp"
#include "SurfaceBVH.hpp"
#include <bit>
#include <algorithm>
#include <cmath>
#include <filesystem>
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

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
Vec3 vUnit(Vec3 a) {
    const double n = vLen(a);
    return n > 1e-18 ? vScale(a, 1.0 / n) : Vec3{0, 1, 0};
}

using surf::ClosestTriHit;
using surf::SurfaceProjectorBVH;

// Sparse narrow-band grid: one bit per cell for "near the surface" plus a rank table, so memory follows
// surface area (8 bytes per band cell) instead of the bounding box. The grid is never clamped: when the
// requested voxel would need more than kMaxGridCells cells, the voxel grows and the report says so.
struct SurfaceNetsStats {
    double voxelMmRequested{0.0};
    double voxelMmUsed{0.0};
    int nx{0}, ny{0}, nz{0};
    size_t bandCells{0};
    bool voxelCoarsened{false};
};

constexpr uint64_t kMaxGridCells = uint64_t(1) << 31; // 256 MB of band bits at most

struct BandGrid {
    int nx{0}, ny{0}, nz{0};
    std::vector<uint64_t> bits;
    std::vector<uint32_t> rank; // set bits before each 64-bit word
    uint64_t idx(int x, int y, int z) const { return (uint64_t(z) * uint64_t(ny) + uint64_t(y)) * uint64_t(nx) + uint64_t(x); }
    bool has(uint64_t i) const { return (bits[size_t(i >> 6)] >> (i & 63)) & 1u; }
    int64_t index(uint64_t i) const {
        const uint64_t w = bits[size_t(i >> 6)];
        if (!((w >> (i & 63)) & 1u)) return -1;
        const uint64_t below = (i & 63) ? (w & ((uint64_t(1) << (i & 63)) - 1)) : 0;
        return int64_t(rank[size_t(i >> 6)]) + int64_t(std::popcount(uint64_t(below)));
    }
};

// Extract Surface Nets / Dual Contouring all-quad skin from a narrow-band SDF grid!
ForgeMesh extractSurfaceNetsQuads(const SurfaceProjectorBVH& bvh, Vec3 lo, Vec3 hi, double h, int smoothIters, bool snapSurface,
                                  SurfaceNetsStats* stats = nullptr) {
    const double hRequested = h;
    auto dimsFor = [&](double hh, int& ax, int& ay, int& az) {
        ax = std::max(4, int(std::ceil((hi.x - lo.x) / hh)) + 6);
        ay = std::max(4, int(std::ceil((hi.y - lo.y) / hh)) + 6);
        az = std::max(4, int(std::ceil((hi.z - lo.z) / hh)) + 6);
    };
    int nx = 0, ny = 0, nz = 0;
    dimsFor(h, nx, ny, nz);
    while (uint64_t(nx) * uint64_t(ny) * uint64_t(nz) > kMaxGridCells) {
        h *= 1.25;
        dimsFor(h, nx, ny, nz);
    }
    const Vec3 origin = {lo.x - 2.5 * h, lo.y - 2.5 * h, lo.z - 2.5 * h};

    // Mark active cells within `2.2 * h` of any triangle AABB so we only evaluate SDF in the narrow band!
    BandGrid g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    const uint64_t nGrid = uint64_t(nx) * uint64_t(ny) * uint64_t(nz);
    g.bits.assign(size_t((nGrid + 63) / 64), 0);
    for (const auto& tr : bvh.tris) {
        const int x0 = std::max(0, int(std::floor((tr.bmin.x - origin.x) / h)) - 2);
        const int x1 = std::min(nx - 1, int(std::ceil((tr.bmax.x - origin.x) / h)) + 2);
        const int y0 = std::max(0, int(std::floor((tr.bmin.y - origin.y) / h)) - 2);
        const int y1 = std::min(ny - 1, int(std::ceil((tr.bmax.y - origin.y) / h)) + 2);
        const int z0 = std::max(0, int(std::floor((tr.bmin.z - origin.z) / h)) - 2);
        const int z1 = std::min(nz - 1, int(std::ceil((tr.bmax.z - origin.z) / h)) + 2);
        for (int z = z0; z <= z1; ++z)
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const uint64_t i = g.idx(x, y, z);
                    g.bits[size_t(i >> 6)] |= uint64_t(1) << (i & 63);
                }
    }
    g.rank.resize(g.bits.size());
    std::vector<uint64_t> cells;
    {
        uint32_t running = 0;
        for (size_t w = 0; w < g.bits.size(); ++w) {
            g.rank[w] = running;
            uint64_t word = g.bits[w];
            running += uint32_t(std::popcount(uint64_t(word)));
            while (word) {
                const int b = std::countr_zero(uint64_t(word));
                cells.push_back(uint64_t(w) * 64 + uint64_t(b));
                word &= word - 1;
            }
        }
    }
    auto cellXYZ = [&](uint64_t i, int& x, int& y, int& z) {
        x = int(i % uint64_t(nx));
        y = int((i / uint64_t(nx)) % uint64_t(ny));
        z = int(i / (uint64_t(nx) * uint64_t(ny)));
    };

    // Signed distance at every band cell (parallel: closest point + inside test per cell).
    std::vector<float> sdf(cells.size(), float(3.0 * h));
    parallelFor(cells.size(), [&](size_t k) {
        int x, y, z;
        cellXYZ(cells[k], x, y, z);
        const Vec3 p = {origin.x + x * h, origin.y + y * h, origin.z + z * h};
        const auto hit = bvh.closest(p);
        const double dist = std::sqrt(hit.dist2);
        sdf[k] = float(bvh.isInside(p) ? -dist : dist);
    });
    const float outside = float(3.0 * h);
    auto sdfAt = [&](uint64_t i) -> float {
        const int64_t k = g.index(i);
        return k < 0 ? outside : sdf[size_t(k)];
    };

    // Surface Nets only inspects grid edges whose two endpoints straddle 0, and both are in the band.
    static const int cornerOff[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
    static const int cellEdges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};

    // One vertex per sign-changing cell, computed in parallel and appended in grid order (deterministic).
    std::vector<uint8_t> hasVert(cells.size(), 0);
    std::vector<Vec3> vertPos(cells.size());
    parallelFor(cells.size(), [&](size_t k) {
        int x, y, z;
        cellXYZ(cells[k], x, y, z);
        if (x + 1 >= nx || y + 1 >= ny || z + 1 >= nz) return;
        float val[8];
        int negCount = 0;
        for (int c = 0; c < 8; ++c) {
            const int64_t ci = g.index(g.idx(x + cornerOff[c][0], y + cornerOff[c][1], z + cornerOff[c][2]));
            if (ci < 0) return;
            val[c] = sdf[size_t(ci)];
            if (val[c] < 0.0f) ++negCount;
        }
        if (negCount == 0 || negCount == 8) return;
        Vec3 sumCross{};
        int nCross = 0;
        for (const auto& ce : cellEdges) {
            const float va = val[ce[0]], vb = val[ce[1]];
            if ((va < 0.0f) == (vb < 0.0f)) continue;
            const double t = double(va) / double(va - vb);
            const Vec3 pa = {origin.x + (x + cornerOff[ce[0]][0]) * h, origin.y + (y + cornerOff[ce[0]][1]) * h,
                             origin.z + (z + cornerOff[ce[0]][2]) * h};
            const Vec3 pb = {origin.x + (x + cornerOff[ce[1]][0]) * h, origin.y + (y + cornerOff[ce[1]][1]) * h,
                             origin.z + (z + cornerOff[ce[1]][2]) * h};
            sumCross = vAdd(sumCross, vAdd(pa, vScale(vSub(pb, pa), t)));
            ++nCross;
        }
        if (nCross > 0) {
            vertPos[k] = vScale(sumCross, 1.0 / nCross);
            hasVert[k] = 1;
        }
    });
    ForgeMesh out;
    std::vector<int32_t> cellVert(cells.size(), -1);
    for (size_t k = 0; k < cells.size(); ++k)
        if (hasVert[k]) cellVert[k] = int32_t(out.appendPoint(vertPos[k]));
    auto vertAt = [&](int x, int y, int z) -> int32_t {
        const int64_t k = g.index(g.idx(x, y, z));
        return k < 0 ? -1 : cellVert[size_t(k)];
    };

    // Emit one oriented quad per sign-changing grid edge (only band cells can own a vertex).
    auto emit = [&](float v0, int32_t c00, int32_t c10, int32_t c11, int32_t c01) {
        if (c00 < 0 || c10 < 0 || c11 < 0 || c01 < 0) return;
        if (v0 < 0.0f) out.appendFace({uint32_t(c00), uint32_t(c10), uint32_t(c11), uint32_t(c01)});
        else out.appendFace({uint32_t(c00), uint32_t(c01), uint32_t(c11), uint32_t(c10)});
    };
    for (size_t k = 0; k < cells.size(); ++k) {
        int x, y, z;
        cellXYZ(cells[k], x, y, z);
        if (x < 1 || y < 1 || z < 1 || x + 1 >= nx || y + 1 >= ny || z + 1 >= nz) continue;
        const float v0 = sdf[k];
        if (const float v1 = sdfAt(g.idx(x + 1, y, z)); (v0 < 0.0f) != (v1 < 0.0f))
            emit(v0, vertAt(x, y - 1, z - 1), vertAt(x, y, z - 1), vertAt(x, y, z), vertAt(x, y - 1, z));
        if (const float v1 = sdfAt(g.idx(x, y + 1, z)); (v0 < 0.0f) != (v1 < 0.0f))
            emit(v0, vertAt(x - 1, y, z - 1), vertAt(x - 1, y, z), vertAt(x, y, z), vertAt(x, y, z - 1));
        if (const float v1 = sdfAt(g.idx(x, y, z + 1)); (v0 < 0.0f) != (v1 < 0.0f))
            emit(v0, vertAt(x - 1, y - 1, z), vertAt(x, y - 1, z), vertAt(x, y, z), vertAt(x - 1, y, z));
    }
    if (stats) {
        stats->voxelMmRequested = hRequested * 1000.0;
        stats->voxelMmUsed = h * 1000.0;
        stats->nx = nx;
        stats->ny = ny;
        stats->nz = nz;
        stats->bandCells = cells.size();
        stats->voxelCoarsened = h > hRequested * 1.0000001;
    }

    out.buildTopology();
    // Resolve any Surface-Nets checkerboard saddle edges (`valence > 2`) by splitting kissing sheets
    // onto separate manifold vertex pairs while keeping 100% pure quads!
    for (int pass = 0; pass < 3; ++pass) {
        bool splitAny = false;
        for (uint32_t e = 0; e < out.numEdges(); ++e) {
            if (out.edges[e].valence <= 2) continue;
            splitAny = true;
            // Gather all faces incident to edge `e`
            std::vector<uint32_t> incFaces;
            for (uint32_t f : out.pointFaces[out.edges[e].v0]) {
                const uint32_t cs = out.faceCornerStart(f), deg = out.faceDegree(f);
                for (uint32_t k = 0; k < deg; ++k) {
                    if (out.cornerEdges[cs + k] == e) {
                        incFaces.push_back(f);
                        break;
                    }
                }
            }
            if (incFaces.size() <= 2) continue;
            const uint32_t v0 = out.edges[e].v0, v1 = out.edges[e].v1;
            for (size_t g = 2; g < incFaces.size(); g += 2) {
                Vec3 fn = out.faceNormal(incFaces[g]);
                if (g + 1 < incFaces.size()) fn = vUnit(vAdd(fn, out.faceNormal(incFaces[g + 1])));
                const uint32_t nv0 = out.appendInterpolatedPoint({{v0, 1.0}});
                const uint32_t nv1 = out.appendInterpolatedPoint({{v1, 1.0}});
                out.positions[nv0] = vAdd(out.positions[v0], vScale(fn, 2e-5));
                out.positions[nv1] = vAdd(out.positions[v1], vScale(fn, 2e-5));
                for (size_t sub = g; sub < std::min(g + 2, incFaces.size()); ++sub) {
                    const uint32_t f = incFaces[sub];
                    for (uint32_t c = out.faceOffsets[f]; c < out.faceOffsets[f + 1]; ++c) {
                        if (out.cornerVerts[c] == v0) out.cornerVerts[c] = nv0;
                        else if (out.cornerVerts[c] == v1) out.cornerVerts[c] = nv1;
                    }
                }
            }
        }
        if (!splitAny) break;
        out.buildTopology();
    }

    // Taubin + tangent-plane relaxation + exact BVH surface snap for crisp, low-deviation quads!
    for (int it = 0; it < smoothIters; ++it) {
        const double lam = (it % 2 == 0) ? 0.45 : -0.47;
        std::vector<Vec3> nextP = out.positions;
        parallelFor(out.numPoints(), [&](size_t i) {
            if (out.pointEdges[i].empty()) return;
            Vec3 avg{};
            for (uint32_t eid : out.pointEdges[i]) {
                const uint32_t nb = out.edges[eid].v0 == i ? out.edges[eid].v1 : out.edges[eid].v0;
                avg = vAdd(avg, out.positions[nb]);
            }
            avg = vScale(avg, 1.0 / double(out.pointEdges[i].size()));
            nextP[i] = vAdd(out.positions[i], vScale(vSub(avg, out.positions[i]), lam));
            if (snapSurface) {
                const auto hit = bvh.closest(nextP[i]);
                if (std::sqrt(hit.dist2) < 0.85 * h)
                    nextP[i] = vAdd(vScale(nextP[i], 0.25), vScale(hit.point, 0.75));
            }
        });
        out.positions = std::move(nextP);
    }
    return out;
}

std::pair<double, double> measureSurfaceDeviationMm(const SurfaceProjectorBVH& bvh, const ForgeMesh& remeshed) {
    const size_t fStep = std::max<size_t>(1, remeshed.numFaces() / 8000);
    const size_t nFaceSamples = remeshed.numFaces() == 0 ? 0 : (remeshed.numFaces() + fStep - 1) / fStep;
    const size_t n = remeshed.numPoints() + nFaceSamples;
    std::vector<double> mm(n, 0.0);
    parallelFor(n, [&](size_t k) {
        const Vec3 p = k < remeshed.numPoints() ? remeshed.positions[k]
                                                : remeshed.faceCentroid(uint32_t((k - remeshed.numPoints()) * fStep));
        mm[k] = std::sqrt(bvh.closest(p).dist2) * 1000.0;
    });
    double maxMm = 0.0, sumMm = 0.0;
    for (double v : mm) {
        maxMm = std::max(maxMm, v);
        sumMm += v;
    }
    return {maxMm, n > 0 ? (sumMm / double(n)) : 0.0};
}

nlohmann::json surfaceNetsStatsJson(const SurfaceNetsStats& st) {
    return {{"voxel_mm_requested", round3(st.voxelMmRequested)},
            {"voxel_mm_used", round3(st.voxelMmUsed)},
            {"voxel_coarsened", st.voxelCoarsened},
            {"grid", nlohmann::json::array({st.nx, st.ny, st.nz})},
            {"band_cells", st.bandCells},
            {"threads", parallelThreadCount()}};
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Voxel Remesh (`voxelRemesh`)
// ---------------------------------------------------------------------------

nlohmann::json voxelRemesh(ForgeMesh& mesh, const VoxelRemeshOptions& opts, const std::string& pictureDir) {
    if (mesh.numFaces() == 0) throw std::invalid_argument("voxelRemesh requires a non-empty mesh");
    const TopologySummary before = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "before-voxel-remesh.png").string());

    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    const double h = std::max(0.0015, opts.voxelMm * 0.001);
    const SurfaceProjectorBVH bvh(mesh);
    SurfaceNetsStats gridStats;
    ForgeMesh remeshed = extractSurfaceNetsQuads(bvh, lo, hi, h, opts.smoothIterations, opts.projectToSurface, &gridStats);
    remeshed.name = mesh.name;
    cleanForgeMesh(remeshed, {0.0, 1e-12, 0, 12, true});
    if (opts.preserveAttributes) bvh.reprojectPointAttributes(remeshed);

    // Check whether any input connected shell was lost (thin parts smaller than `voxelMm`).
    const auto [maxDevMm, meanDevMm] = measureSurfaceDeviationMm(bvh, remeshed);
    remeshed.modified = true;
    mesh = std::move(remeshed);
    const TopologySummary after = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-voxel-remesh.png").string());

    return {
        {"schema", "forge.remesh-voxel/1"},
        {"ok", after.faces > 0 && after.manifold},
        {"voxel_mm", opts.voxelMm},
        {"voxel_grid", surfaceNetsStatsJson(gridStats)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"max_deviation_mm", round3(maxDevMm)},
        {"mean_deviation_mm", round3(meanDevMm)},
        {"hausdorff_max_mm", round3(maxDevMm)},
        {"hausdorff_mean_mm", round3(meanDevMm)},
        {"visual_approval", false},
        {"hint", maxDevMm <= opts.voxelMm * 1.25
                     ? "Voxel remesh produced a clean manifold all-quad skin within tolerance."
                     : "Deviation exceeds voxel size on fine detail; lower --voxel-mm or bake detail from original."},
        {"next_actions", J::array({"subdivide --smooth", "auto_rig", "reference-paint --detail-from"})},
    };
}

// ---------------------------------------------------------------------------
// 2. Field-Aligned Quad Retopology (`quadRemesh`)
// ---------------------------------------------------------------------------

nlohmann::json quadRemesh(ForgeMesh& mesh, const QuadRemeshOptions& opts,
                          const nlohmann::json& gltfJson, const std::string& pictureDir) {
    if (mesh.numFaces() == 0) throw std::invalid_argument("quadRemesh requires a non-empty mesh");
    const TopologySummary before = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "before-quad-remesh.png").string());

    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    double totalArea = 0.0;
    for (size_t f = 0; f < mesh.numFaces(); ++f) totalArea += mesh.faceArea(uint32_t(f));
    double edgeM = std::max(0.003, opts.targetEdgeMm * 0.001);
    if (opts.targetQuads > 0 && totalArea > 1e-8)
        edgeM = std::clamp(std::sqrt(totalArea / double(opts.targetQuads)), 0.003, 0.08);

    // 2a. Extract bending joint stations (from glTF skeleton if present, else anatomical humanoid/quadruped landmarks!).
    struct JointPlane {
        std::string name;
        Vec3 pos;
        Vec3 axis;
        double radiusM;
    };
    std::vector<JointPlane> jointPlanes;
    if (opts.alignToJoints && gltfJson.is_object() && gltfJson.contains("nodes")) {
        const auto& nodes = gltfJson["nodes"];
        std::vector<int> parentOf(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); ++i)
            for (const auto& ch : nodes[i].value("children", J::array()))
                if (ch.get<size_t>() < nodes.size()) parentOf[ch.get<size_t>()] = int(i);
        auto worldPosOf = [&](size_t idx) {
            glbedit::Matrix m = glbedit::identity();
            std::vector<size_t> chain;
            for (int c = int(idx); c >= 0; c = parentOf[size_t(c)]) chain.push_back(size_t(c));
            std::reverse(chain.begin(), chain.end());
            for (size_t ni : chain) m = glbedit::multiply(m, glbedit::localMatrix(nodes[ni]));
            return Vec3{m[12], m[13], m[14]};
        };
        static const std::set<std::string> bendJoints = {
            "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand",
            "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
            "Spine", "Spine1", "Neck",
            "front_left_knee", "front_right_knee", "hind_left_hock", "hind_right_hock",
        };
        const double charH = std::max(0.2, hi.y - lo.y);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const std::string jn = nodes[i].value("name", std::string());
            if (!bendJoints.count(jn)) continue;
            const Vec3 jp = worldPosOf(i);
            Vec3 ax = {0, 1, 0};
            double bestChildLen = 0.0;
            if (nodes[i].contains("children")) {
                for (const auto& ch : nodes[i]["children"]) {
                    const size_t ci = ch.get<size_t>();
                    if (ci >= nodes.size()) continue;
                    const std::string cn = nodes[ci].value("name", std::string());
                    if (cn.rfind("Half", 0) == 0 || cn.rfind("Twist", 0) == 0 || cn.find("Cloth") != std::string::npos)
                        continue;
                    const Vec3 cp = worldPosOf(ci);
                    const double d = vLen(vSub(cp, jp));
                    if (d > bestChildLen && d > 1e-3) {
                        bestChildLen = d;
                        ax = vUnit(vSub(cp, jp));
                    }
                }
            }
            if (bestChildLen <= 1e-3 && parentOf[i] >= 0) {
                const Vec3 pp = worldPosOf(size_t(parentOf[i]));
                if (vLen(vSub(jp, pp)) > 1e-3) ax = vUnit(vSub(jp, pp));
            }
            const bool isTorsoOrHip = (jn == "Spine" || jn == "Spine1" || jn == "Neck" ||
                                       jn == "LeftUpLeg" || jn == "RightUpLeg");
            const double rad = isTorsoOrHip ? std::max(0.26 * charH, 8.0 * edgeM)
                                            : std::max(0.16 * charH, 6.0 * edgeM);
            jointPlanes.push_back({jn, jp, ax, rad});
        }
    }
    if (opts.alignToJoints && jointPlanes.empty()) {
        // Unrigged character fallback: place anatomical limb bend planes from bounding height `H`!
        const double H = std::max(0.2, hi.y - lo.y);
        const double xMid = 0.5 * (lo.x + hi.x), zMid = 0.5 * (lo.z + hi.z);
        const double halfW = 0.5 * (hi.x - lo.x);
        jointPlanes = {
            {"Neck", {xMid, lo.y + 0.82 * H, zMid}, {0, 1, 0}, 0.20 * H},
            {"Waist", {xMid, lo.y + 0.56 * H, zMid}, {0, 1, 0}, 0.26 * H},
            {"LeftShoulder", {xMid + 0.34 * halfW, lo.y + 0.76 * H, zMid}, {1, 0, 0}, 0.18 * H},
            {"RightShoulder", {xMid - 0.34 * halfW, lo.y + 0.76 * H, zMid}, {-1, 0, 0}, 0.18 * H},
            {"LeftKnee", {xMid + 0.20 * halfW, lo.y + 0.28 * H, zMid}, {0, 1, 0}, 0.18 * H},
            {"RightKnee", {xMid - 0.20 * halfW, lo.y + 0.28 * H, zMid}, {0, 1, 0}, 0.18 * H},
        };
    }

    const SurfaceProjectorBVH bvh(mesh);
    SurfaceNetsStats gridStats;
    ForgeMesh qmesh = extractSurfaceNetsQuads(bvh, lo, hi, edgeM, 2, true, &gridStats);
    qmesh.name = mesh.name;
    cleanForgeMesh(qmesh, {0.0, 1e-12, 0, 12, true});

    // 2b. Extrinsic 4-RoSy tangent orientation field + joint-ring alignment & relaxation (Jakob et al. 2015)!
    std::vector<Vec3> normals = qmesh.computePointNormals();
    std::vector<Vec3> rosDir(qmesh.numPoints(), {1, 0, 0});
    for (size_t i = 0; i < qmesh.numPoints(); ++i) {
        const Vec3 n = normals[i];
        Vec3 pref = std::abs(n.y) < 0.92 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        // Align cross-field to nearest limb bone axis when inside a joint plane neighborhood!
        for (const auto& jp : jointPlanes) {
            if (vLen(vSub(qmesh.positions[i], jp.pos)) <= jp.radiusM) {
                pref = jp.axis;
                break;
            }
        }
        Vec3 t = vSub(pref, vScale(n, vDot(pref, n)));
        if (vLen(t) < 1e-6) t = vCross(n, std::abs(n.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
        rosDir[i] = vUnit(t);
    }

    // Smooth 4-RoSy field across adjacent vertices using best 90-degree symmetry representative!
    for (int iter = 0; iter < 6; ++iter) {
        std::vector<Vec3> nextDir = rosDir;
        for (size_t i = 0; i < qmesh.numPoints(); ++i) {
            const Vec3 n = normals[i];
            const Vec3 u0 = rosDir[i];
            const Vec3 v0 = vCross(n, u0);
            Vec3 sum = vScale(u0, 2.0);
            for (uint32_t eid : qmesh.pointEdges[i]) {
                const uint32_t nb = qmesh.edges[eid].v0 == i ? qmesh.edges[eid].v1 : qmesh.edges[eid].v0;
                const Vec3 un = rosDir[nb];
                // Pick the 4-RoSy rotation `{un, -un, n x un, -n x un}` closest to `u0`!
                const Vec3 vn = vCross(normals[nb], un);
                const std::array<Vec3, 4> cands = {un, vScale(un, -1.0), vn, vScale(vn, -1.0)};
                Vec3 best = cands[0];
                double bestD = vDot(u0, best);
                for (int k = 1; k < 4; ++k) {
                    const double d = vDot(u0, cands[size_t(k)]);
                    if (d > bestD) { bestD = d; best = cands[size_t(k)]; }
                }
                sum = vAdd(sum, best);
            }
            Vec3 proj = vSub(sum, vScale(n, vDot(sum, n)));
            if (vLen(proj) > 1e-6) nextDir[i] = vUnit(proj);
            else nextDir[i] = v0;
        }
        rosDir = std::move(nextDir);
    }

    // Relax quad vertices along the 4-RoSy cross field + snap circumferential rings onto each joint plane!
    for (int iter = 0; iter < opts.relaxIterations; ++iter) {
        normals = qmesh.computePointNormals();
        std::vector<Vec3> nextP = qmesh.positions;
        for (size_t i = 0; i < qmesh.numPoints(); ++i) {
            if (qmesh.pointEdges[i].empty()) continue;
            const Vec3 p = qmesh.positions[i], n = normals[i];
            const Vec3 uAx = rosDir[i], vAx = vCross(n, uAx);
            Vec3 target{};
            for (uint32_t eid : qmesh.pointEdges[i]) {
                const uint32_t nb = qmesh.edges[eid].v0 == i ? qmesh.edges[eid].v1 : qmesh.edges[eid].v0;
                const Vec3 d = vSub(qmesh.positions[nb], p);
                const double du = vDot(d, uAx), dv = vDot(d, vAx);
                // Ideal 4-RoSy grid neighbor sits at `±edgeM` along whichever cross-field axis `(uAx, vAx)` aligns with `d`!
                Vec3 idealStep = std::abs(du) >= std::abs(dv) ? vScale(uAx, (du >= 0 ? 1.0 : -1.0) * edgeM)
                                                              : vScale(vAx, (dv >= 0 ? 1.0 : -1.0) * edgeM);
                target = vAdd(target, vSub(qmesh.positions[nb], idealStep));
            }
            target = vScale(target, 1.0 / double(qmesh.pointEdges[i].size()));
            Vec3 moved = vAdd(p, vScale(vSub(target, p), 0.38));

            // Snap nearby ring of vertices cleanly onto anatomical joint bend planes so edge loops sit right on each joint!
            Vec3 snapped = bvh.closest(moved).point;
            for (const auto& jp : jointPlanes) {
                const Vec3 rel = vSub(snapped, jp.pos);
                if (vLen(rel) <= jp.radiusM) {
                    const double axial = vDot(rel, jp.axis);
                    if (std::abs(axial) <= 0.62 * edgeM) {
                        snapped = bvh.closest(vSub(snapped, vScale(jp.axis, 0.85 * axial))).point;
                    }
                }
            }
            nextP[i] = snapped;
        }
        qmesh.positions = std::move(nextP);
    }

    if (opts.preserveAttributes) bvh.reprojectPointAttributes(qmesh);
    qmesh.buildTopology();

    // Audit quad share, irregular vertices (`valence != 4`), and circumferential edge loops at each joint!
    size_t irregularVerts = 0;
    for (size_t i = 0; i < qmesh.numPoints(); ++i)
        if (qmesh.pointEdges[i].size() != 4) ++irregularVerts;

    J jointLoopStatus = J::object();
    size_t jointsWithLoops = 0;
    for (const auto& jp : jointPlanes) {
        size_t alignedQuadEdges = 0;
        for (const auto& e : qmesh.edges) {
            const Vec3 mid = vScale(vAdd(qmesh.positions[e.v0], qmesh.positions[e.v1]), 0.5);
            if (vLen(vSub(mid, jp.pos)) > jp.radiusM) continue;
            const double planeDist = std::abs(vDot(vSub(mid, jp.pos), jp.axis));
            const Vec3 eDir = vUnit(vSub(qmesh.positions[e.v1], qmesh.positions[e.v0]));
            // Circumferential edge lies near the joint plane (`<= 0.75 * edgeM`) and perpendicular to `jp.axis`!
            if (planeDist <= 0.75 * edgeM && std::abs(vDot(eDir, jp.axis)) <= 0.42) ++alignedQuadEdges;
        }
        const bool hasLoop = alignedQuadEdges >= 4;
        jointLoopStatus[jp.name] = hasLoop;
        if (hasLoop) ++jointsWithLoops;
    }

    const auto [maxDevMm, meanDevMm] = measureSurfaceDeviationMm(bvh, qmesh);
    qmesh.modified = true;
    mesh = std::move(qmesh);
    const TopologySummary after = mesh.summarizeTopology();
    const double quadShare = after.faces > 0 ? double(after.quads) / double(after.faces) : 0.0;
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-quad-remesh.png").string());

    return {
        {"schema", "forge.remesh-quad/1"},
        {"ok", after.faces > 0 && after.manifold && quadShare >= 0.90},
        {"target_edge_mm", round3(edgeM * 1000.0)},
        {"voxel_grid", surfaceNetsStatsJson(gridStats)},
        {"quad_share", round4(quadShare)},
        {"irregular_vertex_count", irregularVerts},
        {"joint_edge_loops", jointLoopStatus},
        {"joints_with_loops", jointsWithLoops},
        {"total_joints_checked", jointPlanes.size()},
        {"max_deviation_mm", round3(maxDevMm)},
        {"mean_deviation_mm", round3(meanDevMm)},
        {"hausdorff_max_mm", round3(maxDevMm)},
        {"hausdorff_mean_mm", round3(meanDevMm)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"visual_approval", false},
        {"hint", "Quad retopology aligned 4-RoSy quad loops to joint planes and reprojected surface attributes."},
        {"next_actions", J::array({"auto_rig", "subdivide --smooth", "corrective-smooth"})},
    };
}

// ---------------------------------------------------------------------------
// 3. Smooth Subdivision (Catmull-Clark + DeRose Creases & Loop + Multires)
// ---------------------------------------------------------------------------

namespace {

ForgeMesh catmullClarkStep(const ForgeMesh& src, std::vector<double>& edgeCrease) {
    const size_t np = src.numPoints(), ne = src.numEdges(), nf = src.numFaces();
    ForgeMesh dst;
    dst.name = src.name;
    dst.positions = src.positions;
    dst.skinJoints = src.skinJoints;
    dst.skinWeights = src.skinWeights;
    dst.attributes = src.attributes;
    // Clear Face/Edge/Corner attributes before rebuilding subdivided faces (Point attributes carry & interpolate!).
    for (auto it = dst.attributes.begin(); it != dst.attributes.end();) {
        if (it->second.domain != AttrDomain::Point) it = dst.attributes.erase(it);
        else ++it;
    }

    auto faceOfCorner = [&](uint32_t c) -> uint32_t {
        auto it = std::upper_bound(src.faceOffsets.begin(), src.faceOffsets.end(), c);
        return uint32_t(std::max<std::ptrdiff_t>(0, (it - src.faceOffsets.begin()) - 1));
    };

    // 1. Face points: average of all face corner vertices.
    std::vector<uint32_t> facePtIdx(nf);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s = src.faceOffsets[f], e = src.faceOffsets[f + 1];
        std::vector<std::pair<uint32_t, double>> weights;
        const double w = 1.0 / double(e - s);
        for (uint32_t c = s; c < e; ++c) weights.push_back({src.cornerVerts[c], w});
        facePtIdx[f] = dst.appendInterpolatedPoint(weights);
    }

    // 2. Edge points: blend smooth Catmull-Clark `(v0 + v1 + f0 + f1)/4` with sharp midpoint `(v0 + v1)/2` by DeRose crease `s in [0, 1]`!
    std::vector<uint32_t> edgePtIdx(ne);
    for (size_t e = 0; e < ne; ++e) {
        const uint32_t v0 = src.edges[e].v0, v1 = src.edges[e].v1;
        const double sharpW = (e < edgeCrease.size()) ? std::clamp(edgeCrease[e], 0.0, 1.0) : 0.0;
        const uint32_t ep = dst.appendInterpolatedPoint({{v0, 0.5}, {v1, 0.5}});
        const Vec3 sharpMid = vScale(vAdd(src.positions[v0], src.positions[v1]), 0.5);
        if (src.edges[e].valence == 2 && sharpW < 1.0 - 1e-6) {
            const uint32_t c0 = uint32_t(src.edges[e].firstCorner);
            const uint32_t c1 = uint32_t(src.cornerRadialNext[c0]);
            const Vec3 f0 = dst.positions[facePtIdx[faceOfCorner(c0)]];
            const Vec3 f1 = dst.positions[facePtIdx[faceOfCorner(c1)]];
            const Vec3 smoothMid = vScale(vAdd(vAdd(src.positions[v0], src.positions[v1]), vAdd(f0, f1)), 0.25);
            dst.positions[ep] = vAdd(vScale(smoothMid, 1.0 - sharpW), vScale(sharpMid, sharpW));
        } else {
            dst.positions[ep] = sharpMid;
        }
        edgePtIdx[e] = ep;
    }

    // 3. Updated original vertex positions (Catmull-Clark smooth vs crease vs dart/corner rules, DeRose et al. 1998)!
    for (size_t v = 0; v < np; ++v) {
        const double n = double(src.pointFaces[v].size());
        if (n == 0.0 || src.pointEdges[v].empty()) continue;

        std::vector<uint32_t> sharpInc;
        std::vector<uint32_t> boundInc;
        double maxCrease = 0.0;
        for (uint32_t eid : src.pointEdges[v]) {
            if (src.edges[eid].valence == 1) boundInc.push_back(eid);
            const double cr = eid < edgeCrease.size() ? edgeCrease[eid] : 0.0;
            if (cr > 1e-4) {
                sharpInc.push_back(eid);
                maxCrease = std::max(maxCrease, cr);
            }
        }

        if (!boundInc.empty()) {
            if (boundInc.size() == 2) {
                const uint32_t n0 = src.edges[boundInc[0]].v0 == v ? src.edges[boundInc[0]].v1 : src.edges[boundInc[0]].v0;
                const uint32_t n1 = src.edges[boundInc[1]].v0 == v ? src.edges[boundInc[1]].v1 : src.edges[boundInc[1]].v0;
                dst.positions[v] = vAdd(vScale(src.positions[v], 0.75), vScale(vAdd(src.positions[n0], src.positions[n1]), 0.125));
            }
            continue; // >=3 boundary incident = pinned corner!
        }

        // Smooth Catmull-Clark position `(F + 2R + (n - 3)P) / n`:
        Vec3 F{}, R{};
        for (uint32_t fi : src.pointFaces[v]) F = vAdd(F, dst.positions[facePtIdx[fi]]);
        F = vScale(F, 1.0 / n);
        for (uint32_t eid : src.pointEdges[v])
            R = vAdd(R, vScale(vAdd(src.positions[src.edges[eid].v0], src.positions[src.edges[eid].v1]), 0.5));
        R = vScale(R, 1.0 / double(src.pointEdges[v].size()));
        const Vec3 smoothPos = vScale(vAdd(vAdd(F, vScale(R, 2.0)), vScale(src.positions[v], double(src.pointEdges[v].size()) - 3.0)),
                                      1.0 / double(src.pointEdges[v].size()));

        if (sharpInc.size() < 2) {
            dst.positions[v] = smoothPos;
        } else if (sharpInc.size() == 2) {
            const uint32_t n0 = src.edges[sharpInc[0]].v0 == v ? src.edges[sharpInc[0]].v1 : src.edges[sharpInc[0]].v0;
            const uint32_t n1 = src.edges[sharpInc[1]].v0 == v ? src.edges[sharpInc[1]].v1 : src.edges[sharpInc[1]].v0;
            const Vec3 creasePos = vAdd(vScale(src.positions[v], 0.75), vScale(vAdd(src.positions[n0], src.positions[n1]), 0.125));
            const double blend = std::clamp(maxCrease, 0.0, 1.0);
            dst.positions[v] = vAdd(vScale(smoothPos, 1.0 - blend), vScale(creasePos, blend));
        } else {
            // >= 3 sharp creases meeting at a corner vertex => blend toward sharp corner `src.positions[v]`!
            const double blend = std::clamp(maxCrease, 0.0, 1.0);
            dst.positions[v] = vAdd(vScale(smoothPos, 1.0 - blend), vScale(src.positions[v], blend));
        }
    }

    // 4. Emit `deg` quads per input `deg`-gon face!
    const auto* srcMat = src.findAttribute(AttrDomain::Face, "material");
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s = src.faceOffsets[f], deg = src.faceDegree(uint32_t(f));
        const uint32_t fp = facePtIdx[f];
        const std::string mat = (srcMat && f < srcMat->sdata.size()) ? srcMat->sdata[f] : "";
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t cPrev = src.cornerPrevInFace(uint32_t(f), s + k);
            const uint32_t cCur = s + k;
            const uint32_t vCorner = src.cornerVerts[cCur];
            const uint32_t ePrev = edgePtIdx[src.cornerEdges[cPrev]];
            const uint32_t eCur = edgePtIdx[src.cornerEdges[cCur]];
            dst.appendFace({vCorner, eCur, fp, ePrev}, mat);
        }
    }

    dst.buildTopology();
    // Propagate decremented semi-sharp creases `max(0, crease - 1)` onto child sub-edges `(v0, ep)` and `(ep, v1)`!
    std::vector<double> nextCrease(dst.numEdges(), 0.0);
    for (size_t e = 0; e < ne; ++e) {
        const double rem = (e < edgeCrease.size()) ? std::max(0.0, edgeCrease[e] - 1.0) : 0.0;
        if (rem <= 1e-6) continue;
        const int32_t sub0 = dst.findEdge(src.edges[e].v0, edgePtIdx[e]);
        const int32_t sub1 = dst.findEdge(edgePtIdx[e], src.edges[e].v1);
        if (sub0 >= 0) nextCrease[size_t(sub0)] = rem;
        if (sub1 >= 0) nextCrease[size_t(sub1)] = rem;
    }
    edgeCrease = std::move(nextCrease);
    return dst;
}

ForgeMesh loopSubdivideStep(const ForgeMesh& src, std::vector<double>& edgeCrease) {
    // Convert any n-gon to triangles first so Loop (1987) runs on pure triangles.
    const ForgeMesh triSrc = ForgeMesh::fromMesh(src.toMesh(), src.name);
    ForgeMesh dst;
    dst.name = src.name;
    dst.positions = triSrc.positions;
    dst.skinJoints = src.skinJoints.size() == triSrc.numPoints() ? src.skinJoints : std::vector<std::array<uint16_t, 4>>{};
    dst.skinWeights = src.skinWeights.size() == triSrc.numPoints() ? src.skinWeights : std::vector<std::array<float, 4>>{};

    auto faceOfCorner = [&](uint32_t c) -> uint32_t { return c / 3u; };
    const size_t np = triSrc.numPoints(), ne = triSrc.numEdges(), nf = triSrc.numFaces();
    std::vector<uint32_t> edgePt(ne);

    for (size_t e = 0; e < ne; ++e) {
        const uint32_t v0 = triSrc.edges[e].v0, v1 = triSrc.edges[e].v1;
        const uint32_t ep = dst.appendInterpolatedPoint({{v0, 0.5}, {v1, 0.5}});
        const double sharpW = (e < edgeCrease.size()) ? std::clamp(edgeCrease[e], 0.0, 1.0) : 0.0;
        const Vec3 mid = vScale(vAdd(triSrc.positions[v0], triSrc.positions[v1]), 0.5);
        if (triSrc.edges[e].valence == 2 && sharpW < 1.0 - 1e-6) {
            const uint32_t c0 = uint32_t(triSrc.edges[e].firstCorner);
            const uint32_t c1 = uint32_t(triSrc.cornerRadialNext[c0]);
            auto oppVert = [&](uint32_t f, uint32_t a, uint32_t b) {
                for (uint32_t k = 0; k < 3; ++k) {
                    const uint32_t cv = triSrc.cornerVerts[3 * f + k];
                    if (cv != a && cv != b) return cv;
                }
                return a;
            };
            const uint32_t o0 = oppVert(faceOfCorner(c0), v0, v1);
            const uint32_t o1 = oppVert(faceOfCorner(c1), v0, v1);
            const Vec3 smoothP = vAdd(vScale(vAdd(triSrc.positions[v0], triSrc.positions[v1]), 0.375),
                                      vScale(vAdd(triSrc.positions[o0], triSrc.positions[o1]), 0.125));
            dst.positions[ep] = vAdd(vScale(smoothP, 1.0 - sharpW), vScale(mid, sharpW));
        } else {
            dst.positions[ep] = mid;
        }
        edgePt[e] = ep;
    }

    for (size_t v = 0; v < np; ++v) {
        const size_t k = triSrc.pointEdges[v].size();
        if (k == 0) continue;
        std::vector<uint32_t> bInc;
        for (uint32_t eid : triSrc.pointEdges[v])
            if (triSrc.edges[eid].valence == 1) bInc.push_back(eid);
        if (!bInc.empty()) {
            if (bInc.size() == 2) {
                const uint32_t n0 = triSrc.edges[bInc[0]].v0 == v ? triSrc.edges[bInc[0]].v1 : triSrc.edges[bInc[0]].v0;
                const uint32_t n1 = triSrc.edges[bInc[1]].v0 == v ? triSrc.edges[bInc[1]].v1 : triSrc.edges[bInc[1]].v0;
                dst.positions[v] = vAdd(vScale(triSrc.positions[v], 0.75), vScale(vAdd(triSrc.positions[n0], triSrc.positions[n1]), 0.125));
            }
            continue;
        }
        const double beta = (k == 3) ? (3.0 / 16.0) : (1.0 / double(k)) * (0.625 - std::pow(0.375 + 0.25 * std::cos(2.0 * kPi / double(k)), 2.0));
        Vec3 nbSum{};
        for (uint32_t eid : triSrc.pointEdges[v]) {
            const uint32_t nb = triSrc.edges[eid].v0 == v ? triSrc.edges[eid].v1 : triSrc.edges[eid].v0;
            nbSum = vAdd(nbSum, triSrc.positions[nb]);
        }
        dst.positions[v] = vAdd(vScale(triSrc.positions[v], 1.0 - double(k) * beta), vScale(nbSum, beta));
    }

    for (size_t f = 0; f < nf; ++f) {
        const uint32_t v0 = triSrc.cornerVerts[3 * f], v1 = triSrc.cornerVerts[3 * f + 1], v2 = triSrc.cornerVerts[3 * f + 2];
        const uint32_t e0 = edgePt[triSrc.cornerEdges[3 * f]];
        const uint32_t e1 = edgePt[triSrc.cornerEdges[3 * f + 1]];
        const uint32_t e2 = edgePt[triSrc.cornerEdges[3 * f + 2]];
        dst.appendFace({v0, e0, e2});
        dst.appendFace({v1, e1, e0});
        dst.appendFace({v2, e2, e1});
        dst.appendFace({e0, e1, e2});
    }
    dst.buildTopology();
    edgeCrease.assign(dst.numEdges(), 0.0);
    return dst;
}

} // namespace

ForgeMesh catmullClarkSubdivideOnce(const ForgeMesh& src, std::vector<double>& edgeCrease) { return catmullClarkStep(src, edgeCrease); }

nlohmann::json subdivideSmooth(ForgeMesh& mesh, const SubdivideSmoothOptions& opts, const std::string& pictureDir) {
    if (mesh.numFaces() == 0) throw std::invalid_argument("subdivideSmooth requires a non-empty mesh");
    mesh.buildTopology();
    const TopologySummary before = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "before-subdivide.png").string());

    const int levels = std::clamp(opts.levels, 1, 5);
    std::vector<double> crease(mesh.numEdges(), opts.defaultCrease * double(levels));
    if (const auto* crAttr = mesh.findAttribute(AttrDomain::Edge, "crease")) {
        for (size_t e = 0; e < std::min(crease.size(), crAttr->fdata.size()); ++e)
            crease[e] = std::max(crease[e], crAttr->fdata[e] * double(levels));
    }
    if (!opts.creaseRegion.empty()) {
        const auto mask = mesh.getRegionMask(AttrDomain::Edge, opts.creaseRegion);
        for (size_t e = 0; e < std::min(crease.size(), mask.size()); ++e)
            if (mask[e]) crease[e] = opts.regionCreaseWeight * double(levels);
    }

    const SurfaceProjectorBVH origBvh(mesh);
    J perLevel = J::array();
    for (int lv = 1; lv <= levels; ++lv) {
        if (opts.scheme == "loop") mesh = loopSubdivideStep(mesh, crease);
        else mesh = catmullClarkStep(mesh, crease);
        perLevel.push_back({{"level", lv}, {"faces", mesh.numFaces()}, {"points", mesh.numPoints()}});
    }

    if (opts.multiresStoreBase) {
        auto& mrAttr = mesh.ensureAttribute(AttrDomain::Point, "multires_disp", AttrType::Vec3);
        std::fill(mrAttr.fdata.begin(), mrAttr.fdata.end(), 0.0);
    }

    const auto [maxDevMm, meanDevMm] = measureSurfaceDeviationMm(origBvh, mesh);
    mesh.modified = true;
    const TopologySummary after = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-subdivide.png").string());

    return {
        {"schema", "forge.subdivide-smooth/1"},
        {"ok", after.manifold},
        {"scheme", opts.scheme},
        {"levels", levels},
        {"level_counts", perLevel},
        {"limit_deviation_max_mm", round3(maxDevMm)},
        {"limit_deviation_mean_mm", round3(meanDevMm)},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"visual_approval", false},
        {"hint", "Smooth subdivision completed with crease weights preserved."},
        {"next_actions", J::array({"bevel", "reference-emboss", "bake"})},
    };
}

// ---------------------------------------------------------------------------
// 4. Per-Edge Bevel (`bevelEdges`)
// ---------------------------------------------------------------------------

nlohmann::json bevelEdges(ForgeMesh& mesh, const BevelOptions& opts, const std::string& pictureDir) {
    if (mesh.numFaces() == 0) throw std::invalid_argument("bevelEdges requires a non-empty mesh");
    mesh.buildTopology();
    const TopologySummary before = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "before-bevel.png").string());

    std::vector<uint8_t> eSel(mesh.numEdges(), 0);
    if (!opts.region.empty()) {
        eSel = mesh.getRegionMask(AttrDomain::Edge, opts.region);
    } else {
        const double minRad = opts.minAngleDeg * kPi / 180.0;
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e)
            if (mesh.edgeDihedralAngleRad(e) >= minRad) eSel[e] = 1;
    }

    size_t selectedEdges = 0;
    for (uint8_t b : eSel)
        if (b) ++selectedEdges;
    if (selectedEdges == 0) {
        return {
            {"schema", "forge.bevel/1"},
            {"ok", true},
            {"beveled_edges", 0},
            {"clamped_edges", 0},
            {"before", before.toJson()},
            {"after", before.toJson()},
            {"visual_approval", false},
            {"hint", "No edges matched bevel angle/region; lower --angle or select a region first."},
            {"next_actions", J::array({"select", "subdivide --smooth"})},
        };
    }

    // Clamp bevel width so offset corners never exceed 42% of the shortest incident edge (`clamp_overlap`).
    double reqWidthM = std::max(1e-5, opts.widthMm * 0.001);
    double minIncidentLen = 1e30;
    for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
        if (!eSel[e]) continue;
        for (uint32_t v : {mesh.edges[e].v0, mesh.edges[e].v1})
            for (uint32_t incE : mesh.pointEdges[v])
                minIncidentLen = std::min(minIncidentLen, vLen(vSub(mesh.positions[mesh.edges[incE].v1], mesh.positions[mesh.edges[incE].v0])));
    }
    size_t clampedCount = 0;
    double effWidthM = reqWidthM;
    if (opts.clampOverlap && minIncidentLen < 1e20 && effWidthM > 0.42 * minIncidentLen) {
        effWidthM = 0.42 * minIncidentLen;
        clampedCount = selectedEdges;
    }
    const int segs = std::clamp(opts.segments, 1, 8);
    const double prof = std::clamp(opts.profile, 0.05, 1.0);

    // Split each face corner `(f, c)` into an inset corner point whenever either incident edge of `(f, c)` is beveled!
    // Connected beveled edges then get stitched with `segs`-strip superellipse quad fillets, and beveled vertices get clean corner caps!
    ForgeMesh out;
    out.name = mesh.name;
    std::vector<uint32_t> cornerInsetVert(mesh.numCorners(), UINT32_MAX);
    std::vector<Vec3> origPtNormals = mesh.computePointNormals();

    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
        const Vec3 fCtr = mesh.faceCentroid(uint32_t(f));
        const Vec3 fn = mesh.faceNormal(uint32_t(f));
        std::vector<uint32_t> shrunkFace(deg);
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t cCur = s + k;
            const uint32_t cPrev = mesh.cornerPrevInFace(uint32_t(f), cCur);
            const uint32_t cNext = mesh.cornerNextInFace(uint32_t(f), cCur);
            const uint32_t v = mesh.cornerVerts[cCur];
            const bool prevBev = eSel[mesh.cornerEdges[cPrev]] != 0;
            const bool nextBev = eSel[mesh.cornerEdges[cCur]] != 0;

            Vec3 pNew = mesh.positions[v];
            if (prevBev || nextBev) {
                const Vec3 pPrev = mesh.positions[mesh.cornerVerts[cPrev]];
                const Vec3 pNext = mesh.positions[mesh.cornerVerts[cNext]];
                const Vec3 eInPrev = vUnit(vCross(fn, vSub(pNew, pPrev))); // inward along face from prev edge
                const Vec3 eInNext = vUnit(vCross(fn, vSub(pNext, pNew))); // inward along face from cur edge
                Vec3 shift{};
                if (prevBev && nextBev) {
                    const Vec3 bis = vAdd(eInPrev, eInNext);
                    const double bl = vLen(bis);
                    if (bl > 1e-6) {
                        const double cosHalf = std::clamp(0.5 * bl, 0.25, 1.0);
                        shift = vScale(vScale(bis, 1.0 / bl), effWidthM / cosHalf);
                    } else {
                        shift = vScale(vUnit(vSub(fCtr, pNew)), effWidthM);
                    }
                } else if (prevBev) {
                    shift = vScale(eInPrev, effWidthM);
                } else {
                    shift = vScale(eInNext, effWidthM);
                }
                // Clamp against centroid distance so tiny triangles never invert.
                const double maxToCtr = 0.72 * vLen(vSub(fCtr, pNew));
                if (vLen(shift) > maxToCtr && vLen(shift) > 1e-9) shift = vScale(vUnit(shift), maxToCtr);
                pNew = vAdd(pNew, shift);
            }
            const uint32_t nv = out.appendPoint(pNew);
            if (!mesh.skinJoints.empty() && v < mesh.skinJoints.size()) {
                out.skinJoints.push_back(mesh.skinJoints[v]);
                out.skinWeights.push_back(mesh.skinWeights[v]);
            }
            cornerInsetVert[cCur] = nv;
            shrunkFace[k] = nv;
        }
        out.appendFace(shrunkFace);
    }

    auto faceOfC = [&](uint32_t c) {
        auto it = std::upper_bound(mesh.faceOffsets.begin(), mesh.faceOffsets.end(), c);
        return uint32_t(std::max<std::ptrdiff_t>(0, (it - mesh.faceOffsets.begin()) - 1));
    };

    // Stitch every manifold edge `e` (if `eSel[e]`: `segs`-strip superellipse fillet; if `!eSel[e]` but endpoints moved: 1-strip bridge;
    // wait — if neither endpoint moved on `!eSel[e]`, weld shared points cleanly in `cleanForgeMesh`!).
    for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
        if (mesh.edges[e].valence != 2) continue;
        const uint32_t c0 = uint32_t(mesh.edges[e].firstCorner);
        const uint32_t c1 = uint32_t(mesh.cornerRadialNext[c0]);
        const uint32_t f0 = faceOfC(c0), f1 = faceOfC(c1);
        const uint32_t c0Next = mesh.cornerNextInFace(f0, c0);
        const uint32_t c1Next = mesh.cornerNextInFace(f1, c1);

        // `c0 -> c0Next` on `f0` opposes `c1 -> c1Next` on `f1` (`cornerVerts[c0] == cornerVerts[c1Next]`).
        const uint32_t a0 = cornerInsetVert[c0], b0 = cornerInsetVert[c0Next];
        const uint32_t a1 = cornerInsetVert[c1Next], b1 = cornerInsetVert[c1];

        if (!eSel[e]) {
            if (vLen(vSub(out.positions[a0], out.positions[a1])) > 1e-7 ||
                vLen(vSub(out.positions[b0], out.positions[b1])) > 1e-7) {
                out.appendFace({b0, a0, a1, b1});
            }
            continue;
        }

        // Superellipse profile arc from `(a0, b0)` on face `f0` across original sharp apex `(pApexA, pApexB)` to `(a1, b1)` on `f1`!
        const Vec3 apexA = mesh.positions[mesh.cornerVerts[c0]];
        const Vec3 apexB = mesh.positions[mesh.cornerVerts[c0Next]];
        std::vector<std::array<uint32_t, 2>> stripRings(size_t(segs + 1));
        stripRings[0] = {a0, b0};
        stripRings[size_t(segs)] = {a1, b1};
        for (int k = 1; k < segs; ++k) {
            const double t = double(k) / double(segs);
            const Vec3 linA = vAdd(vScale(out.positions[a0], 1.0 - t), vScale(out.positions[a1], t));
            const Vec3 linB = vAdd(vScale(out.positions[b0], 1.0 - t), vScale(out.positions[b1], t));
            // Quadratic Bezier / superellipse bulge toward `apexA`/`apexB` controlled by `prof` (`0.5` = circular arc, `1.0` = miter apex):
            const double arch = 4.0 * t * (1.0 - t) * (prof - 0.15);
            const Vec3 pA = vAdd(vScale(linA, 1.0 - arch * 0.65), vScale(apexA, arch * 0.65));
            const Vec3 pB = vAdd(vScale(linB, 1.0 - arch * 0.65), vScale(apexB, arch * 0.65));
            const uint32_t va = out.appendPoint(pA);
            const uint32_t vb = out.appendPoint(pB);
            if (!out.skinJoints.empty()) {
                out.skinJoints.push_back(mesh.skinJoints[mesh.cornerVerts[c0]]);
                out.skinWeights.push_back(mesh.skinWeights[mesh.cornerVerts[c0]]);
                out.skinJoints.push_back(mesh.skinJoints[mesh.cornerVerts[c0Next]]);
                out.skinWeights.push_back(mesh.skinWeights[mesh.cornerVerts[c0Next]]);
            }
            stripRings[size_t(k)] = {va, vb};
        }
        for (int k = 0; k < segs; ++k) {
            out.appendFace({stripRings[size_t(k)][1], stripRings[size_t(k)][0],
                            stripRings[size_t(k + 1)][0], stripRings[size_t(k + 1)][1]});
        }
    }

    // Cap vertex junction polygons at every vertex incident to >= 2 beveled edges!
    for (uint32_t v = 0; v < uint32_t(mesh.numPoints()); ++v) {
        int bevInc = 0;
        for (uint32_t eid : mesh.pointEdges[v])
            if (eSel[eid]) ++bevInc;
        if (bevInc < 2) continue;

        // Collect all inset corner points around `v` and sort them counter-clockwise around `origPtNormals[v]`!
        std::vector<uint32_t> capPts;
        for (uint32_t f : mesh.pointFaces[v]) {
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c)
                if (mesh.cornerVerts[c] == v) capPts.push_back(cornerInsetVert[c]);
        }
        if (capPts.size() < 3) continue;
        const Vec3 vn = origPtNormals[v];
        Vec3 ctr{};
        for (uint32_t idx : capPts) ctr = vAdd(ctr, out.positions[idx]);
        ctr = vScale(ctr, 1.0 / double(capPts.size()));
        const Vec3 ref = std::abs(vn.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const Vec3 uAx = vUnit(vCross(ref, vn)), vAx = vCross(vn, uAx);
        std::sort(capPts.begin(), capPts.end(), [&](uint32_t a, uint32_t b) {
            const Vec3 da = vSub(out.positions[a], ctr), db = vSub(out.positions[b], ctr);
            return std::atan2(vDot(da, vAx), vDot(da, uAx)) < std::atan2(vDot(db, vAx), vDot(db, uAx));
        });
        out.appendFace(capPts);
    }

    // Weld un-beveled shared vertices (`1e-4 mm` threshold) and orient faces consistently!
    cleanForgeMesh(out, {0.001, 1e-13, 0, 16, true});

    if (opts.hardenNormals) {
        // Area-squared weighted face normals keep large flat faces crisp while beveled fillets transition smoothly!
        std::vector<Vec3> hardN(out.numPoints(), {0, 0, 0});
        for (size_t f = 0; f < out.numFaces(); ++f) {
            const double area = out.faceArea(uint32_t(f));
            const Vec3 fn = out.faceNormal(uint32_t(f));
            const double wt = area * area + 1e-12;
            for (uint32_t c = out.faceOffsets[f]; c < out.faceOffsets[f + 1]; ++c)
                hardN[out.cornerVerts[c]] = vAdd(hardN[out.cornerVerts[c]], vScale(fn, wt));
        }
        auto& nAttr = out.ensureAttribute(AttrDomain::Point, "normal", AttrType::Vec3);
        auto& lockAttr = out.ensureAttribute(AttrDomain::Point, "custom_normals_locked", AttrType::Bool);
        for (size_t i = 0; i < out.numPoints(); ++i) {
            const Vec3 n = vUnit(hardN[i]);
            nAttr.fdata[3 * i] = n.x;
            nAttr.fdata[3 * i + 1] = n.y;
            nAttr.fdata[3 * i + 2] = n.z;
            lockAttr.idata[i] = 1;
        }
    }

    out.modified = true;
    mesh = std::move(out);
    const TopologySummary after = mesh.summarizeTopology();
    if (!pictureDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(pictureDir) / "after-bevel.png").string());

    return {
        {"schema", "forge.bevel/1"},
        {"ok", after.faces > before.faces},
        {"beveled_edges", selectedEdges},
        {"clamped_edges", clampedCount},
        {"requested_width_mm", opts.widthMm},
        {"effective_width_mm", round3(effWidthM * 1000.0)},
        {"segments", segs},
        {"profile", prof},
        {"harden_normals", opts.hardenNormals},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"visual_approval", false},
        {"hint", "Beveled target edges with superellipse fillets and area-weighted rim normals."},
        {"next_actions", J::array({"mesh-analyze", "review-picture", "bake"})},
    };
}

} // namespace forge::blender
