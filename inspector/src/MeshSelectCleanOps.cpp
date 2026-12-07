#include "forge/blender/MeshSelectCleanOps.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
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

uint32_t cornerFace(const ForgeMesh& m, uint32_t c) {
    auto it = std::upper_bound(m.faceOffsets.begin(), m.faceOffsets.end(), c);
    return uint32_t(std::max<std::ptrdiff_t>(0, (it - m.faceOffsets.begin()) - 1));
}

bool pointInPoly2D(const std::vector<std::array<double, 2>>& poly, double x, double y) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const auto& a = poly[j];
        const auto& b = poly[i];
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) in = !in;
    }
    return in;
}

double segSegDist2D(std::array<double, 2> a, std::array<double, 2> b,
                    std::array<double, 2> c, std::array<double, 2> d, double* outT = nullptr) {
    const double rX = b[0] - a[0], rY = b[1] - a[1];
    const double sX = d[0] - c[0], sY = d[1] - c[1];
    const double denom = rX * sY - rY * sX;
    if (std::abs(denom) > 1e-12) {
        const double t = ((c[0] - a[0]) * sY - (c[1] - a[1]) * sX) / denom;
        const double u = ((c[0] - a[0]) * rY - (c[1] - a[1]) * rX) / denom;
        if (t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0) {
            if (outT) *outT = t;
            return 0.0;
        }
    }
    auto ptSeg = [](std::array<double, 2> p, std::array<double, 2> p0, std::array<double, 2> p1) {
        const double dx = p1[0] - p0[0], dy = p1[1] - p0[1];
        const double l2 = dx * dx + dy * dy;
        const double t = l2 > 1e-12 ? std::clamp(((p[0] - p0[0]) * dx + (p[1] - p0[1]) * dy) / l2, 0.0, 1.0) : 0.0;
        return std::hypot(p[0] - (p0[0] + t * dx), p[1] - (p0[1] + t * dy));
    };
    if (outT) *outT = 0.5;
    return std::min({ptSeg(a, c, d), ptSeg(b, c, d), ptSeg(c, a, b), ptSeg(d, a, b)});
}

// Lightweight median-split AABB BVH over triangles for fast ray thickness & self-intersection queries.
struct TriBVH {
    struct TriRec {
        uint32_t v0, v1, v2, srcFace;
        Vec3 a, b, c;
        Vec3 bmin, bmax, centroid;
    };
    struct Node {
        Vec3 bmin, bmax;
        int left{-1}, right{-1};
        int start{0}, count{0};
    };
    std::vector<TriRec> tris;
    std::vector<Node> nodes;

    void build(const ForgeMesh& fm) {
        tris.clear();
        nodes.clear();
        for (size_t f = 0; f < fm.numFaces(); ++f) {
            const uint32_t s = fm.faceOffsets[f], e = fm.faceOffsets[f + 1];
            if (e - s < 3) continue;
            const uint32_t v0 = fm.cornerVerts[s];
            for (uint32_t c = s + 1; c + 1 < e; ++c) {
                const uint32_t v1 = fm.cornerVerts[c], v2 = fm.cornerVerts[c + 1];
                const Vec3 A = fm.positions[v0], B = fm.positions[v1], C = fm.positions[v2];
                TriRec tr{v0, v1, v2, uint32_t(f), A, B, C,
                          {std::min({A.x, B.x, C.x}), std::min({A.y, B.y, C.y}), std::min({A.z, B.z, C.z})},
                          {std::max({A.x, B.x, C.x}), std::max({A.y, B.y, C.y}), std::max({A.z, B.z, C.z})},
                          {(A.x + B.x + C.x) / 3.0, (A.y + B.y + C.y) / 3.0, (A.z + B.z + C.z) / 3.0}};
                tris.push_back(tr);
            }
        }
        if (!tris.empty()) buildNode(0, int(tris.size()));
    }

    int buildNode(int start, int count) {
        const int idx = int(nodes.size());
        nodes.push_back({});
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (int i = start; i < start + count; ++i) {
            lo = {std::min(lo.x, tris[size_t(i)].bmin.x), std::min(lo.y, tris[size_t(i)].bmin.y), std::min(lo.z, tris[size_t(i)].bmin.z)};
            hi = {std::max(hi.x, tris[size_t(i)].bmax.x), std::max(hi.y, tris[size_t(i)].bmax.y), std::max(hi.z, tris[size_t(i)].bmax.z)};
        }
        nodes[size_t(idx)].bmin = lo;
        nodes[size_t(idx)].bmax = hi;
        if (count <= 8) {
            nodes[size_t(idx)].start = start;
            nodes[size_t(idx)].count = count;
            return idx;
        }
        const Vec3 ext = vSub(hi, lo);
        const int axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2);
        const int mid = start + count / 2;
        std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + start + count,
                         [&](const TriRec& p, const TriRec& q) {
                             const double vp = axis == 0 ? p.centroid.x : (axis == 1 ? p.centroid.y : p.centroid.z);
                             const double vq = axis == 0 ? q.centroid.x : (axis == 1 ? q.centroid.y : q.centroid.z);
                             return vp < vq;
                         });
        const int l = buildNode(start, mid - start);
        const int r = buildNode(mid, start + count - mid);
        nodes[size_t(idx)].left = l;
        nodes[size_t(idx)].right = r;
        return idx;
    }

    double rayHit(Vec3 orig, Vec3 dir, uint32_t ignoreFace, double tMin = 1e-5, double tMax = 1e20) const {
        if (nodes.empty()) return -1.0;
        double bestT = tMax;
        bool hit = false;
        std::vector<int> stack = {0};
        while (!stack.empty()) {
            const int ni = stack.back();
            stack.pop_back();
            const Node& nd = nodes[size_t(ni)];
            // Slab test
            double lo = tMin, hi = bestT;
            const double origA[3] = {orig.x, orig.y, orig.z};
            const double dirA[3] = {dir.x, dir.y, dir.z};
            const double b0[3] = {nd.bmin.x, nd.bmin.y, nd.bmin.z};
            const double b1[3] = {nd.bmax.x, nd.bmax.y, nd.bmax.z};
            bool boxOk = true;
            for (int k = 0; k < 3; ++k) {
                if (std::abs(dirA[k]) < 1e-15) {
                    if (origA[k] < b0[k] || origA[k] > b1[k]) { boxOk = false; break; }
                } else {
                    double t0 = (b0[k] - origA[k]) / dirA[k], t1 = (b1[k] - origA[k]) / dirA[k];
                    if (t0 > t1) std::swap(t0, t1);
                    lo = std::max(lo, t0);
                    hi = std::min(hi, t1);
                    if (lo > hi) { boxOk = false; break; }
                }
            }
            if (!boxOk) continue;
            if (nd.count > 0) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    const auto& tr = tris[size_t(i)];
                    if (tr.srcFace == ignoreFace) continue;
                    const Vec3 e1 = vSub(tr.b, tr.a), e2 = vSub(tr.c, tr.a);
                    const Vec3 h = vCross(dir, e2);
                    const double det = vDot(e1, h);
                    if (std::abs(det) < 1e-14) continue;
                    const double invDet = 1.0 / det;
                    const Vec3 s = vSub(orig, tr.a);
                    const double u = invDet * vDot(s, h);
                    if (u < 0.0 || u > 1.0) continue;
                    const Vec3 q = vCross(s, e1);
                    const double v = invDet * vDot(dir, q);
                    if (v < 0.0 || u + v > 1.0) continue;
                    const double t = invDet * vDot(e2, q);
                    if (t >= tMin && t < bestT) {
                        bestT = t;
                        hit = true;
                    }
                }
            } else {
                if (nd.left >= 0) stack.push_back(nd.left);
                if (nd.right >= 0) stack.push_back(nd.right);
            }
        }
        return hit ? bestT : -1.0;
    }
};

// Exact non-adjacent triangle-triangle intersection test (Möller 1997 interval overlap).
bool triTriIntersectNonAdjacent(const TriBVH::TriRec& T1, const TriBVH::TriRec& T2) {
    if (T1.srcFace == T2.srcFace) return false;
    // Skip triangles sharing any topological vertex.
    const uint32_t v1[3] = {T1.v0, T1.v1, T1.v2}, v2[3] = {T2.v0, T2.v1, T2.v2};
    for (uint32_t a : v1)
        for (uint32_t b : v2)
            if (a == b) return false;
    if (T1.bmax.x < T2.bmin.x || T1.bmin.x > T2.bmax.x ||
        T1.bmax.y < T2.bmin.y || T1.bmin.y > T2.bmax.y ||
        T1.bmax.z < T2.bmin.z || T1.bmin.z > T2.bmax.z)
        return false;

    auto segHitTri = [](Vec3 p0, Vec3 p1, const TriBVH::TriRec& T) -> bool {
        const Vec3 dir = vSub(p1, p0);
        const Vec3 e1 = vSub(T.b, T.a), e2 = vSub(T.c, T.a);
        const Vec3 h = vCross(dir, e2);
        const double det = vDot(e1, h);
        if (std::abs(det) < 1e-14) return false;
        const double inv = 1.0 / det;
        const Vec3 s = vSub(p0, T.a);
        const double u = inv * vDot(s, h);
        if (u < 1e-5 || u > 1.0 - 1e-5) return false;
        const Vec3 q = vCross(s, e1);
        const double v = inv * vDot(dir, q);
        if (v < 1e-5 || u + v > 1.0 - 1e-5) return false;
        const double t = inv * vDot(e2, q);
        return t > 1e-5 && t < 1.0 - 1e-5;
    };
    return segHitTri(T1.a, T1.b, T2) || segHitTri(T1.b, T1.c, T2) || segHitTri(T1.c, T1.a, T2) ||
           segHitTri(T2.a, T2.b, T1) || segHitTri(T2.b, T2.c, T1) || segHitTri(T2.c, T2.a, T1);
}

} // namespace

void renderForgeMeshReviewPNG(const ForgeMesh& mesh, const std::string& pngPath,
                              const std::vector<uint8_t>& highlightPointMask,
                              const std::vector<float>& scalarHeatPoint,
                              double yawDeg, double pitchDeg) {
    if (pngPath.empty() || mesh.numFaces() == 0) return;
    const Mesh tri = mesh.toMesh();
    const ReviewScene scene = reviewSceneFromMesh(tri, mesh.name);
    ReviewPictureOptions opts;
    opts.yawDeg = yawDeg;
    opts.pitchDeg = pitchDeg;
    opts.width = 720;
    opts.height = 840;
    opts.clay = true;
    const ReviewCamera cam = reviewPictureCamera(scene, opts);
    const ReviewRaster ras = rasterizeReview(scene, cam);
    const std::vector<uint8_t> clay = shadeReviewClay(scene, cam, ras, opts.keyCamera);

    std::vector<uint8_t> rgb(clay.size() * 3, 248);
    for (size_t i = 0; i < clay.size(); ++i) {
        if (!ras.covered(int(i % size_t(opts.width)), int(i / size_t(opts.width)))) {
            rgb[3 * i] = 244; rgb[3 * i + 1] = 245; rgb[3 * i + 2] = 243;
            continue;
        }
        double r = clay[i], g = clay[i], b = clay[i];
        const uint32_t t = ras.tri[i];
        const float w1 = ras.bary[2 * i], w2 = ras.bary[2 * i + 1], w0 = 1.f - w1 - w2;
        const uint32_t i0 = scene.triangles[3 * t], i1 = scene.triangles[3 * t + 1], i2 = scene.triangles[3 * t + 2];
        if (!highlightPointMask.empty()) {
            const double sel = (i0 < highlightPointMask.size() ? highlightPointMask[i0] * w0 : 0.f) +
                               (i1 < highlightPointMask.size() ? highlightPointMask[i1] * w1 : 0.f) +
                               (i2 < highlightPointMask.size() ? highlightPointMask[i2] * w2 : 0.f);
            if (sel > 0.15) {
                const double a = std::clamp(sel * 0.68, 0.0, 0.72);
                r = r * (1.0 - a) + 255.0 * a;
                g = g * (1.0 - a) + 168.0 * a;
                b = b * (1.0 - a) + 36.0 * a;
            }
        }
        if (!scalarHeatPoint.empty()) {
            const double heat = std::clamp(
                double((i0 < scalarHeatPoint.size() ? scalarHeatPoint[i0] * w0 : 0.f) +
                       (i1 < scalarHeatPoint.size() ? scalarHeatPoint[i1] * w1 : 0.f) +
                       (i2 < scalarHeatPoint.size() ? scalarHeatPoint[i2] * w2 : 0.f)),
                0.0, 1.0);
            if (heat > 0.02) {
                const double a = std::clamp(heat * 0.80, 0.0, 0.82);
                r = r * (1.0 - a) + 245.0 * a;
                g = g * (1.0 - a) + 52.0 * a;
                b = b * (1.0 - a) + 64.0 * a;
            }
        }
        rgb[3 * i] = uint8_t(std::clamp(std::lround(r), 0L, 255L));
        rgb[3 * i + 1] = uint8_t(std::clamp(std::lround(g), 0L, 255L));
        rgb[3 * i + 2] = uint8_t(std::clamp(std::lround(b), 0L, 255L));
    }
    std::filesystem::create_directories(std::filesystem::path(pngPath).parent_path());
    writeReviewPNG(pngPath, opts.width, opts.height, 3, rgb);
}

// ---------------------------------------------------------------------------
// 1. Named Region Selection (`selectMeshRegion`)
// ---------------------------------------------------------------------------

nlohmann::json selectMeshRegion(ForgeMesh& mesh, const nlohmann::json& spec,
                                const nlohmann::json& gltfJson,
                                const nlohmann::json& viewsDoc,
                                const std::string& viewsBaseDir,
                                const std::string& highlightPngPath) {
    mesh.buildTopology();
    const std::string regName = spec.value("name", std::string("selected"));
    const AttrDomain domain = parseDomain(spec.value("domain", std::string("point")));
    const std::string mode = spec.value("by", spec.value("mode", std::string("box")));

    std::vector<uint8_t> pMask(mesh.numPoints(), 0);
    std::vector<uint8_t> eMask(mesh.numEdges(), 0);
    std::vector<uint8_t> fMask(mesh.numFaces(), 0);

    if (mode == "all") {
        std::fill(pMask.begin(), pMask.end(), 1);
        std::fill(eMask.begin(), eMask.end(), 1);
        std::fill(fMask.begin(), fMask.end(), 1);
    } else if (mode == "box") {
        const auto b = spec.at("box").get<std::array<double, 6>>();
        for (size_t i = 0; i < mesh.numPoints(); ++i) {
            const Vec3& p = mesh.positions[i];
            if (p.x >= b[0] && p.x <= b[3] && p.y >= b[1] && p.y <= b[4] && p.z >= b[2] && p.z <= b[5]) pMask[i] = 1;
        }
    } else if (mode == "sphere") {
        const auto c = spec.at("center").get<std::array<double, 3>>();
        const double rad = spec.at("radius").get<double>();
        for (size_t i = 0; i < mesh.numPoints(); ++i)
            if (vLen(vSub(mesh.positions[i], {c[0], c[1], c[2]})) <= rad) pMask[i] = 1;
    } else if (mode == "material") {
        const std::string targetMat = spec.at("material").get<std::string>();
        if (const auto* mat = mesh.findAttribute(AttrDomain::Face, "material")) {
            for (size_t f = 0; f < std::min(mesh.numFaces(), mat->sdata.size()); ++f)
                if (mat->sdata[f] == targetMat) fMask[f] = 1;
        }
    } else if (mode == "attribute") {
        const std::string aName = spec.at("attribute").get<std::string>();
        const double lo = spec.value("min", -1e30), hi = spec.value("max", 1e30);
        if (const auto* attr = mesh.findAttribute(domain, aName)) {
            const size_t n = mesh.domainSize(domain);
            std::vector<uint8_t> m(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const double val = (attr->type == AttrType::Int || attr->type == AttrType::Bool)
                                       ? double(attr->idata[i])
                                       : attr->fdata[i * size_t(attrComponents(attr->type))];
                if (val >= lo && val <= hi) m[i] = 1;
            }
            if (domain == AttrDomain::Point) pMask = m;
            else if (domain == AttrDomain::Edge) eMask = m;
            else if (domain == AttrDomain::Face) fMask = m;
        }
    } else if (mode == "edge_angle") {
        const double minRad = spec.value("min_deg", 30.0) * kPi / 180.0;
        const double maxRad = spec.value("max_deg", 180.0) * kPi / 180.0;
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            const double ang = mesh.edgeDihedralAngleRad(e);
            if (ang >= minRad && ang <= maxRad) eMask[e] = 1;
        }
    } else if (mode == "boundary" || mode == "non_manifold") {
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            if (mode == "boundary" && mesh.edges[e].valence == 1) eMask[e] = 1;
            if (mode == "non_manifold" && mesh.edges[e].valence != 2) eMask[e] = 1;
        }
    } else if (mode == "outline") {
        const std::string vName = spec.at("view").get<std::string>();
        const auto polySheet = spec.at("outline").get<std::vector<std::array<double, 2>>>();
        const auto views = loadReviewViews(viewsDoc, viewsBaseDir, false);
        const ReviewView* rv = nullptr;
        for (const auto& v : views)
            if (v.camera.name == vName) rv = &v;
        if (!rv) throw std::invalid_argument("select outline: unknown view " + vName);
        const Vec3 tw = vUnit(rv->camera.towardCamera);
        const Vec3 rt = vUnit(vCross(rv->camera.up, tw));
        const Vec3 up = vCross(tw, rt);
        const bool frontFacingOnly = spec.value("visible_only", true);
        const std::vector<Vec3> pNorms = mesh.computePointNormals();
        for (size_t i = 0; i < mesh.numPoints(); ++i) {
            if (frontFacingOnly && vDot(pNorms[i], tw) < -0.15) continue;
            const double sx = rv->cropX + rv->camera.originX + rv->camera.pixelsPerMeter * vDot(mesh.positions[i], rt);
            const double sy = rv->cropY + rv->camera.originY - rv->camera.pixelsPerMeter * vDot(mesh.positions[i], up);
            if (pointInPoly2D(polySheet, sx, sy)) pMask[i] = 1;
        }
    } else if (mode == "loop" || mode == "ring") {
        // Walk quad edge loop (through valence-4 vertices) or quad edge ring (across opposite edges of quads)!
        uint32_t seedEdge = 0;
        if (spec.contains("seed_edge")) {
            seedEdge = spec.at("seed_edge").get<uint32_t>();
        } else if (spec.contains("near_point")) {
            const auto np = spec.at("near_point").get<std::array<double, 3>>();
            const Vec3 target{np[0], np[1], np[2]};
            double bestD = 1e30;
            for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
                const Vec3 mid = vScale(vAdd(mesh.positions[mesh.edges[e].v0], mesh.positions[mesh.edges[e].v1]), 0.5);
                const double d = vLen(vSub(mid, target));
                if (d < bestD) { bestD = d; seedEdge = e; }
            }
        }
        if (seedEdge < mesh.numEdges()) {
            std::queue<uint32_t> q;
            q.push(seedEdge);
            eMask[seedEdge] = 1;
            while (!q.empty()) {
                const uint32_t ce = q.front();
                q.pop();
                if (mode == "ring") {
                    // Across every incident quad face, step to the opposite edge (`+2` in face corner order).
                    int32_t curC = mesh.edges[ce].firstCorner;
                    for (uint32_t step = 0; step < mesh.edges[ce].valence && curC >= 0; ++step) {
                        const uint32_t f = cornerFace(mesh, uint32_t(curC));
                        if (mesh.faceDegree(f) == 4) {
                            const uint32_t s = mesh.faceOffsets[f];
                            const uint32_t oppC = s + ((uint32_t(curC) - s + 2) % 4);
                            const uint32_t oppE = mesh.cornerEdges[oppC];
                            if (!eMask[oppE]) {
                                eMask[oppE] = 1;
                                q.push(oppE);
                            }
                        }
                        curC = mesh.cornerRadialNext[size_t(curC)];
                    }
                } else {
                    // Edge loop: through interior valence-4 vertices, pick the edge that shares NO face with `ce`!
                    std::set<uint32_t> ceFaces;
                    int32_t curC = mesh.edges[ce].firstCorner;
                    for (uint32_t step = 0; step < mesh.edges[ce].valence && curC >= 0; ++step) {
                        ceFaces.insert(cornerFace(mesh, uint32_t(curC)));
                        curC = mesh.cornerRadialNext[size_t(curC)];
                    }
                    for (uint32_t v : {mesh.edges[ce].v0, mesh.edges[ce].v1}) {
                        if (mesh.pointEdges[v].size() != 4) continue;
                        for (uint32_t candE : mesh.pointEdges[v]) {
                            if (candE == ce || eMask[candE]) continue;
                            bool sharesFace = false;
                            int32_t cc = mesh.edges[candE].firstCorner;
                            for (uint32_t s = 0; s < mesh.edges[candE].valence && cc >= 0; ++s) {
                                if (ceFaces.count(cornerFace(mesh, uint32_t(cc)))) sharesFace = true;
                                cc = mesh.cornerRadialNext[size_t(cc)];
                            }
                            if (!sharesFace) {
                                eMask[candE] = 1;
                                q.push(candE);
                            }
                        }
                    }
                }
            }
        }
    } else if (mode == "island") {
        uint32_t seedP = spec.value("seed_point", 0u);
        if (spec.contains("near_point")) {
            const auto np = spec.at("near_point").get<std::array<double, 3>>();
            const Vec3 target{np[0], np[1], np[2]};
            double bestD = 1e30;
            for (uint32_t i = 0; i < uint32_t(mesh.numPoints()); ++i) {
                const double d = vLen(vSub(mesh.positions[i], target));
                if (d < bestD) { bestD = d; seedP = i; }
            }
        }
        if (seedP < mesh.numPoints()) {
            std::queue<uint32_t> q;
            q.push(seedP);
            pMask[seedP] = 1;
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                for (uint32_t eid : mesh.pointEdges[u]) {
                    const uint32_t v = mesh.edges[eid].v0 == u ? mesh.edges[eid].v1 : mesh.edges[eid].v0;
                    if (!pMask[v]) {
                        pMask[v] = 1;
                        q.push(v);
                    }
                }
            }
        }
    } else if (mode == "shortest_path") {
        auto nearestVert = [&](const J& pt) {
            const Vec3 t{pt[0].get<double>(), pt[1].get<double>(), pt[2].get<double>()};
            uint32_t best = 0;
            double bestD = 1e30;
            for (uint32_t i = 0; i < uint32_t(mesh.numPoints()); ++i) {
                const double d = vLen(vSub(mesh.positions[i], t));
                if (d < bestD) { bestD = d; best = i; }
            }
            return best;
        };
        const uint32_t src = spec.contains("from_point") ? spec.at("from_point").get<uint32_t>() : nearestVert(spec.at("from"));
        const uint32_t dst = spec.contains("to_point") ? spec.at("to_point").get<uint32_t>() : nearestVert(spec.at("to"));
        std::vector<double> dist(mesh.numPoints(), 1e30);
        std::vector<int32_t> prevV(mesh.numPoints(), -1), prevE(mesh.numPoints(), -1);
        using QN = std::pair<double, uint32_t>;
        std::priority_queue<QN, std::vector<QN>, std::greater<QN>> pq;
        dist[src] = 0.0;
        pq.push({0.0, src});
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u] + 1e-12) continue;
            if (u == dst) break;
            for (uint32_t eid : mesh.pointEdges[u]) {
                const uint32_t v = mesh.edges[eid].v0 == u ? mesh.edges[eid].v1 : mesh.edges[eid].v0;
                const double w = vLen(vSub(mesh.positions[v], mesh.positions[u]));
                if (d + w < dist[v]) {
                    dist[v] = d + w;
                    prevV[v] = int32_t(u);
                    prevE[v] = int32_t(eid);
                    pq.push({dist[v], v});
                }
            }
        }
        for (int32_t cur = int32_t(dst); cur >= 0; cur = prevV[size_t(cur)]) {
            pMask[size_t(cur)] = 1;
            if (prevE[size_t(cur)] >= 0) eMask[size_t(prevE[size_t(cur)])] = 1;
        }
    } else if (mode == "mirror") {
        const std::string srcReg = spec.value("source_region", regName);
        const auto base = mesh.getRegionMask(AttrDomain::Point, srcReg);
        const double tol = spec.value("tolerance_m", 0.006);
        const bool keepOriginal = spec.value("extend", true);
        if (keepOriginal) pMask = base;
        for (size_t i = 0; i < mesh.numPoints(); ++i) {
            if (!base[i]) continue;
            const Vec3 mir = {-mesh.positions[i].x, mesh.positions[i].y, mesh.positions[i].z};
            for (size_t j = 0; j < mesh.numPoints(); ++j)
                if (vLen(vSub(mesh.positions[j], mir)) <= tol) pMask[j] = 1;
        }
    } else if (mode == "grow" || mode == "shrink") {
        const std::string srcReg = spec.value("source_region", regName);
        pMask = mesh.getRegionMask(AttrDomain::Point, srcReg);
        const int rings = std::max(1, spec.value("rings", 1));
        for (int r = 0; r < rings; ++r) {
            std::vector<uint8_t> next = pMask;
            for (uint32_t u = 0; u < uint32_t(mesh.numPoints()); ++u) {
                for (uint32_t eid : mesh.pointEdges[u]) {
                    const uint32_t v = mesh.edges[eid].v0 == u ? mesh.edges[eid].v1 : mesh.edges[eid].v0;
                    if (mode == "grow" && pMask[u]) next[v] = 1;
                    if (mode == "shrink" && !pMask[v]) next[u] = 0;
                }
            }
            pMask = std::move(next);
        }
    } else if (mode == "joint_distance") {
        const std::string jointName = spec.at("joint").get<std::string>();
        const double radiusM = spec.value("radius", 0.08);
        Vec3 jointWorld{};
        bool foundJoint = false;
        if (gltfJson.is_object() && gltfJson.contains("nodes")) {
            const auto& nodes = gltfJson["nodes"];
            std::vector<int> parentOf(nodes.size(), -1);
            for (size_t i = 0; i < nodes.size(); ++i)
                for (const auto& ch : nodes[i].value("children", J::array()))
                    if (ch.get<size_t>() < nodes.size()) parentOf[ch.get<size_t>()] = int(i);
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (nodes[i].value("name", std::string()) != jointName) continue;
                glbedit::Matrix worldM = glbedit::identity();
                std::vector<size_t> chain;
                for (int cur = int(i); cur >= 0; cur = parentOf[size_t(cur)]) chain.push_back(size_t(cur));
                std::reverse(chain.begin(), chain.end());
                for (size_t ni : chain) worldM = glbedit::multiply(worldM, glbedit::localMatrix(nodes[ni]));
                jointWorld = {worldM[12], worldM[13], worldM[14]};
                foundJoint = true;
                break;
            }
        }
        if (!foundJoint && spec.contains("joint_pos")) {
            const auto jp = spec.at("joint_pos").get<std::array<double, 3>>();
            jointWorld = {jp[0], jp[1], jp[2]};
            foundJoint = true;
        }
        if (!foundJoint) throw std::invalid_argument("select joint_distance: joint not found " + jointName);
        for (size_t i = 0; i < mesh.numPoints(); ++i)
            if (vLen(vSub(mesh.positions[i], jointWorld)) <= radiusM) pMask[i] = 1;
    } else {
        throw std::invalid_argument("Unknown select mode '" + mode + "'");
    }

    // Propagate selection to the requested target `domain` + `pMask` for review picture highlighting!
    auto anySet = [](const std::vector<uint8_t>& v) { return std::find(v.begin(), v.end(), 1) != v.end(); };
    if (anySet(eMask) && !anySet(pMask)) {
        for (size_t e = 0; e < mesh.numEdges(); ++e)
            if (eMask[e]) pMask[mesh.edges[e].v0] = pMask[mesh.edges[e].v1] = 1;
    }
    if (anySet(fMask) && !anySet(pMask)) {
        for (size_t f = 0; f < mesh.numFaces(); ++f)
            if (fMask[f])
                for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) pMask[mesh.cornerVerts[c]] = 1;
    }
    if (!anySet(eMask) && anySet(pMask)) {
        for (size_t e = 0; e < mesh.numEdges(); ++e)
            if (pMask[mesh.edges[e].v0] && pMask[mesh.edges[e].v1]) eMask[e] = 1;
    }
    if (!anySet(fMask) && anySet(pMask)) {
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            bool allIn = mesh.faceDegree(uint32_t(f)) >= 3;
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c)
                if (!pMask[mesh.cornerVerts[c]]) allIn = false;
            if (allIn) fMask[f] = 1;
        }
    }

    const std::vector<uint8_t>& chosen = (domain == AttrDomain::Edge) ? eMask : (domain == AttrDomain::Face ? fMask : pMask);
    mesh.setRegionMask(domain, regName, chosen);
    mesh.modified = true;

    size_t selCount = 0;
    for (uint8_t b : chosen)
        if (b) ++selCount;
    double selArea = 0.0;
    for (size_t f = 0; f < mesh.numFaces(); ++f)
        if (fMask[f]) selArea += mesh.faceArea(uint32_t(f));

    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30}, normalAvg{};
    for (size_t i = 0; i < mesh.numPoints(); ++i) {
        if (!pMask[i]) continue;
        const Vec3& p = mesh.positions[i];
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    const auto pNorms = mesh.computePointNormals();
    for (size_t i = 0; i < mesh.numPoints(); ++i)
        if (pMask[i]) normalAvg = vAdd(normalAvg, pNorms[i]);
    if (lo.x > hi.x) lo = hi = {};

    double bestYaw = 25.0;
    if (vLen(normalAvg) > 1e-6) bestYaw = std::atan2(normalAvg.x, normalAvg.z) * 180.0 / kPi;
    if (!highlightPngPath.empty()) renderForgeMeshReviewPNG(mesh, highlightPngPath, pMask, {}, bestYaw, 14.0);

    return {
        {"schema", "forge.mesh-select/1"},
        {"ok", true},
        {"region", regName},
        {"domain", domainName(domain)},
        {"mode", mode},
        {"selected_count", selCount},
        {"total_count", chosen.size()},
        {"selected_points", std::count(pMask.begin(), pMask.end(), 1)},
        {"selected_edges", std::count(eMask.begin(), eMask.end(), 1)},
        {"selected_faces", std::count(fMask.begin(), fMask.end(), 1)},
        {"selected_area_m2", round4(selArea)},
        {"bounds_min_m", {round4(lo.x), round4(lo.y), round4(lo.z)}},
        {"bounds_max_m", {round4(hi.x), round4(hi.y), round4(hi.z)}},
        {"picture", highlightPngPath},
        {"visual_approval", false},
        {"hint", selCount > 0 ? ("Stored region:" + regName + " (" + std::to_string(selCount) + " " + domainName(domain) + "s).")
                              : "Selection matched 0 elements; widen bounds/tolerance or check view name."},
        {"next_actions", J::array({"mesh-ops", "bevel", "smooth", "subdivide"})},
    };
}

// ---------------------------------------------------------------------------
// 2. Topological Editing Operators (`applyMeshTopologyOp`)
// ---------------------------------------------------------------------------

nlohmann::json applyMeshTopologyOp(ForgeMesh& mesh, const std::string& op, const nlohmann::json& spec,
                                   const nlohmann::json& viewsDoc, const std::string& viewsBaseDir) {
    mesh.buildTopology();
    const TopologySummary before = mesh.summarizeTopology();
    const std::string regionName = spec.value("region", std::string());

    auto faceMaskOrAll = [&]() {
        if (regionName.empty()) return std::vector<uint8_t>(mesh.numFaces(), 1);
        return mesh.getRegionMask(AttrDomain::Face, regionName);
    };
    auto edgeMaskOrAll = [&]() {
        if (regionName.empty()) return std::vector<uint8_t>(mesh.numEdges(), 1);
        return mesh.getRegionMask(AttrDomain::Edge, regionName);
    };

    if (op == "extrude_faces") {
        const auto fSel = faceMaskOrAll();
        const double distM = spec.value("offset", spec.value("distance_mm", 5.0) * (spec.contains("offset") ? 1.0 : 0.001));
        Vec3 fixedDir{};
        const bool hasDir = spec.contains("direction") && spec.at("direction").size() == 3;
        if (hasDir) fixedDir = {spec["direction"][0].get<double>(), spec["direction"][1].get<double>(), spec["direction"][2].get<double>()};

        // Duplicate all points belonging to selected faces and average selected face normals per extruded vertex.
        std::map<uint32_t, uint32_t> topVert;
        std::map<uint32_t, Vec3> nSum;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            if (!fSel[f]) continue;
            const Vec3 fn = mesh.faceNormal(uint32_t(f));
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
                const uint32_t v = mesh.cornerVerts[c];
                nSum[v] = vAdd(nSum[v], fn);
            }
        }
        for (const auto& [v, ns] : nSum) {
            const uint32_t nv = mesh.appendInterpolatedPoint({{v, 1.0}});
            const Vec3 move = hasDir ? vScale(vUnit(fixedDir), distM) : vScale(vUnit(ns), distM);
            mesh.positions[nv] = vAdd(mesh.positions[nv], move);
            topVert[v] = nv;
        }
        // Boundary half-edges of the selected region `(fSel[f] == 1 && (valence == 1 || !fSel[neighbor]))` spawn side quads!
        struct SideWall { uint32_t v0, v1, tv1, tv0; };
        std::vector<SideWall> walls;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            if (!fSel[f]) continue;
            const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
            for (uint32_t c = s; c < e; ++c) {
                const uint32_t eid = mesh.cornerEdges[c];
                bool onRegionBorder = (mesh.edges[eid].valence == 1);
                if (!onRegionBorder) {
                    int32_t rc = mesh.edges[eid].firstCorner;
                    for (uint32_t k = 0; k < mesh.edges[eid].valence && rc >= 0; ++k) {
                        const uint32_t of = cornerFace(mesh, uint32_t(rc));
                        if (!fSel[of]) onRegionBorder = true;
                        rc = mesh.cornerRadialNext[size_t(rc)];
                    }
                }
                if (onRegionBorder) {
                    const uint32_t va = mesh.cornerVerts[c];
                    const uint32_t vb = mesh.cornerVerts[(c + 1 < e) ? (c + 1) : s];
                    walls.push_back({va, vb, topVert.at(vb), topVert.at(va)});
                }
            }
            for (uint32_t c = s; c < e; ++c) mesh.cornerVerts[c] = topVert.at(mesh.cornerVerts[c]);
        }
        for (const auto& w : walls) mesh.appendFace({w.v0, w.v1, w.tv1, w.tv0});
        mesh.modified = true;
    } else if (op == "inset") {
        const auto fSel = faceMaskOrAll();
        const double thickM = spec.value("thickness", spec.value("thickness_mm", 2.0) * (spec.contains("thickness") ? 1.0 : 0.001));
        const double depthM = spec.value("depth", spec.value("depth_mm", 0.0) * (spec.contains("depth") ? 1.0 : 0.001));
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
            std::vector<uint32_t> orig(e - s);
            for (uint32_t k = 0; k < e - s; ++k) orig[k] = mesh.cornerVerts[s + k];
            if (!fSel[f] || orig.size() < 3) {
                next.appendFace(orig);
                continue;
            }
            const Vec3 ctr = mesh.faceCentroid(uint32_t(f));
            const Vec3 fn = mesh.faceNormal(uint32_t(f));
            std::vector<uint32_t> inner(orig.size());
            for (size_t k = 0; k < orig.size(); ++k) {
                const Vec3 p = mesh.positions[orig[k]];
                const Vec3 toC = vSub(ctr, p);
                const double dist = vLen(toC);
                const double t = dist > 1e-9 ? std::clamp(thickM / dist, 0.05, 0.85) : 0.5;
                const uint32_t iv = next.appendPoint(vAdd(vAdd(p, vScale(toC, t)), vScale(fn, depthM)));
                if (!next.skinJoints.empty() && orig[k] < mesh.skinJoints.size()) {
                    next.skinJoints[iv] = mesh.skinJoints[orig[k]];
                    next.skinWeights[iv] = mesh.skinWeights[orig[k]];
                }
                inner[k] = iv;
            }
            for (size_t k = 0; k < orig.size(); ++k) {
                const size_t kn = (k + 1) % orig.size();
                next.appendFace({orig[k], orig[kn], inner[kn], inner[k]});
            }
            next.appendFace(inner);
        }
        mesh = std::move(next);
        mesh.modified = true;
    } else if (op == "loop_cut") {
        // Walk a quad ring from `seed_edge` and split every ring edge & quad into `cuts + 1` strips!
        const int cuts = std::clamp(spec.value("cuts", 1), 1, 16);
        const double slide = std::clamp(spec.value("slide", 0.0), -0.85, 0.85);
        J ringSpec = {{"name", "__loop_cut_ring"}, {"domain", "edge"}, {"by", "ring"}};
        if (spec.contains("seed_edge")) ringSpec["seed_edge"] = spec["seed_edge"];
        if (spec.contains("near_point")) ringSpec["near_point"] = spec["near_point"];
        selectMeshRegion(mesh, ringSpec);
        const auto ringMask = mesh.getRegionMask(AttrDomain::Edge, "__loop_cut_ring");

        // Orient every ring edge consistently around quads and create `cuts` interior points on each ring edge.
        std::map<uint32_t, std::vector<uint32_t>> edgeMidPts; // ordered from `edges[e].v0` -> `edges[e].v1`
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            if (!ringMask[e]) continue;
            std::vector<uint32_t> pts(static_cast<size_t>(cuts));
            for (int k = 0; k < cuts; ++k) {
                double t = double(k + 1) / double(cuts + 1);
                t = std::clamp(t + slide * 0.45 * std::min(t, 1.0 - t), 0.05, 0.95);
                pts[size_t(k)] = mesh.appendInterpolatedPoint({{mesh.edges[e].v0, 1.0 - t}, {mesh.edges[e].v1, t}});
            }
            edgeMidPts[e] = std::move(pts);
        }
        auto chainOnDirectedEdge = [&](uint32_t va, uint32_t vb, uint32_t eid) {
            std::vector<uint32_t> seq = {va};
            auto it = edgeMidPts.find(eid);
            if (it != edgeMidPts.end()) {
                if (va == mesh.edges[eid].v0) seq.insert(seq.end(), it->second.begin(), it->second.end());
                else seq.insert(seq.end(), it->second.rbegin(), it->second.rend());
            }
            seq.push_back(vb);
            return seq;
        };

        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            if (deg == 4) {
                const uint32_t e0 = mesh.cornerEdges[s], e1 = mesh.cornerEdges[s + 1];
                const uint32_t e2 = mesh.cornerEdges[s + 2], e3 = mesh.cornerEdges[s + 3];
                const uint32_t v0 = mesh.cornerVerts[s], v1 = mesh.cornerVerts[s + 1];
                const uint32_t v2 = mesh.cornerVerts[s + 2], v3 = mesh.cornerVerts[s + 3];
                if (edgeMidPts.count(e0) && edgeMidPts.count(e2) && !edgeMidPts.count(e1) && !edgeMidPts.count(e3)) {
                    const auto bot = chainOnDirectedEdge(v0, v1, e0);
                    const auto top = chainOnDirectedEdge(v3, v2, e2);
                    for (size_t k = 0; k + 1 < bot.size(); ++k) next.appendFace({bot[k], bot[k + 1], top[k + 1], top[k]});
                    continue;
                }
                if (edgeMidPts.count(e1) && edgeMidPts.count(e3) && !edgeMidPts.count(e0) && !edgeMidPts.count(e2)) {
                    const auto right = chainOnDirectedEdge(v1, v2, e1);
                    const auto left = chainOnDirectedEdge(v0, v3, e3);
                    for (size_t k = 0; k + 1 < right.size(); ++k) next.appendFace({left[k], right[k], right[k + 1], left[k + 1]});
                    continue;
                }
            }
            // Any face partially bordering a split edge gets subdivided vertices inserted along its boundary n-gon.
            std::vector<uint32_t> poly;
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t va = mesh.cornerVerts[s + k];
                const uint32_t vb = mesh.cornerVerts[s + ((k + 1) % deg)];
                const auto ch = chainOnDirectedEdge(va, vb, mesh.cornerEdges[s + k]);
                for (size_t i = 0; i + 1 < ch.size(); ++i) poly.push_back(ch[i]);
            }
            next.appendFace(poly);
        }
        mesh = std::move(next);
        mesh.modified = true;
    } else if (op == "fill_hole" || op == "grid_fill") {
        const int maxSides = spec.value("max_sides", 64);
        // Walk directed boundary half-edge loops (`edges[e].valence == 1`).
        std::map<uint32_t, uint32_t> nextBoundaryVert;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t eid = mesh.cornerEdges[s + k];
                if (mesh.edges[eid].valence == 1) {
                    const uint32_t va = mesh.cornerVerts[s + k];
                    const uint32_t vb = mesh.cornerVerts[s + ((k + 1) % deg)];
                    // Boundary cap traverses opposite direction `(vb -> va)` to keep outward normal consistent!
                    nextBoundaryVert[vb] = va;
                }
            }
        }
        std::set<uint32_t> visited;
        for (const auto& [startV, secondV] : nextBoundaryVert) {
            if (visited.count(startV)) continue;
            std::vector<uint32_t> loop;
            uint32_t cur = startV;
            while (!visited.count(cur) && nextBoundaryVert.count(cur)) {
                visited.insert(cur);
                loop.push_back(cur);
                cur = nextBoundaryVert[cur];
            }
            if (cur == startV && int(loop.size()) >= 3 && int(loop.size()) <= maxSides) {
                if (op == "grid_fill" && loop.size() >= 6 && loop.size() % 2 == 0) {
                    // Structured Coons bilinear quad grid when loop has `2*(nx + ny)` vertices!
                    const int half = int(loop.size() / 2);
                    const int nx = std::max(1, half / 2), ny = std::max(1, half - nx);
                    if (2 * (nx + ny) == int(loop.size())) {
                        std::vector<std::vector<uint32_t>> grid(size_t(ny + 1), std::vector<uint32_t>(size_t(nx + 1), 0));
                        for (int i = 0; i <= nx; ++i) grid[0][size_t(i)] = loop[size_t(i)];
                        for (int j = 0; j <= ny; ++j) grid[size_t(j)][size_t(nx)] = loop[size_t(nx + j)];
                        for (int i = 0; i <= nx; ++i) grid[size_t(ny)][size_t(nx - i)] = loop[size_t(nx + ny + i)];
                        for (int j = 0; j < ny; ++j) grid[size_t(ny - j)][0] = loop[size_t(2 * nx + ny + j)];
                        for (int j = 1; j < ny; ++j) {
                            const double v = double(j) / ny;
                            for (int i = 1; i < nx; ++i) {
                                const double u = double(i) / nx;
                                const Vec3 c00 = mesh.positions[grid[0][0]], c10 = mesh.positions[grid[0][size_t(nx)]];
                                const Vec3 c01 = mesh.positions[grid[size_t(ny)][0]], c11 = mesh.positions[grid[size_t(ny)][size_t(nx)]];
                                const Vec3 lu = vAdd(vScale(mesh.positions[grid[0][size_t(i)]], 1.0 - v),
                                                     vScale(mesh.positions[grid[size_t(ny)][size_t(i)]], v));
                                const Vec3 lv = vAdd(vScale(mesh.positions[grid[size_t(j)][0]], 1.0 - u),
                                                     vScale(mesh.positions[grid[size_t(j)][size_t(nx)]], u));
                                const Vec3 bl = vAdd(vScale(vAdd(vScale(c00, 1.0 - u), vScale(c10, u)), 1.0 - v),
                                                     vScale(vAdd(vScale(c01, 1.0 - u), vScale(c11, u)), v));
                                grid[size_t(j)][size_t(i)] = mesh.appendPoint(vSub(vAdd(lu, lv), bl));
                            }
                        }
                        for (int j = 0; j < ny; ++j)
                            for (int i = 0; i < nx; ++i)
                                mesh.appendFace({grid[size_t(j)][size_t(i)], grid[size_t(j)][size_t(i + 1)],
                                                 grid[size_t(j + 1)][size_t(i + 1)], grid[size_t(j + 1)][size_t(i)]});
                        continue;
                    }
                }
                mesh.appendFace(loop);
            }
        }
        mesh.modified = true;
    } else if (op == "bridge") {
        // Bridge two open boundary edge loops (`region_a` and `region_b`, or the 2 open boundary loops on the mesh)!
        std::vector<std::vector<uint32_t>> loops;
        std::map<uint32_t, uint32_t> nextB;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t eid = mesh.cornerEdges[s + k];
                if (mesh.edges[eid].valence == 1)
                    nextB[mesh.cornerVerts[s + ((k + 1) % deg)]] = mesh.cornerVerts[s + k];
            }
        }
        std::set<uint32_t> vis;
        for (const auto& [sv, nv] : nextB) {
            if (vis.count(sv)) continue;
            std::vector<uint32_t> lp;
            uint32_t cur = sv;
            while (!vis.count(cur) && nextB.count(cur)) {
                vis.insert(cur);
                lp.push_back(cur);
                cur = nextB[cur];
            }
            if (cur == sv && lp.size() >= 3) loops.push_back(std::move(lp));
        }
        if (loops.size() >= 2 && loops[0].size() == loops[1].size()) {
            auto L0 = loops[0];
            auto L1 = loops[1];
            std::reverse(L1.begin(), L1.end()); // opposing boundary orientation
            const int n = int(L0.size());
            // Minimize twist between L0[k] and L1[(k + shift) % n]
            int bestShift = 0;
            double bestCost = 1e30;
            for (int sh = 0; sh < n; ++sh) {
                double cost = 0.0;
                for (int k = 0; k < n; ++k)
                    cost += vLen(vSub(mesh.positions[L0[size_t(k)]], mesh.positions[L1[size_t((k + sh) % n)]]));
                if (cost < bestCost) { bestCost = cost; bestShift = sh; }
            }
            const int twist = spec.value("twist", 0);
            const int segs = std::clamp(spec.value("segments", 1), 1, 16);
            std::vector<std::vector<uint32_t>> rings(size_t(segs + 1), std::vector<uint32_t>(size_t(n)));
            for (int k = 0; k < n; ++k) {
                rings[0][size_t(k)] = L0[size_t(k)];
                rings[size_t(segs)][size_t(k)] = L1[size_t(((k + bestShift + twist) % n + n) % n)];
            }
            for (int s = 1; s < segs; ++s) {
                const double t = double(s) / segs;
                for (int k = 0; k < n; ++k)
                    rings[size_t(s)][size_t(k)] = mesh.appendInterpolatedPoint({{rings[0][size_t(k)], 1.0 - t}, {rings[size_t(segs)][size_t(k)], t}});
            }
            for (int s = 0; s < segs; ++s)
                for (int k = 0; k < n; ++k) {
                    const int kn = (k + 1) % n;
                    mesh.appendFace({rings[size_t(s)][size_t(k)], rings[size_t(s)][size_t(kn)],
                                     rings[size_t(s + 1)][size_t(kn)], rings[size_t(s + 1)][size_t(k)]});
                }
            mesh.modified = true;
        }
    } else if (op == "dissolve" || op == "tris_to_quads") {
        const double maxAngleRad = spec.value("max_angle_deg", op == "tris_to_quads" ? 35.0 : 15.0) * kPi / 180.0;
        const auto eSel = edgeMaskOrAll();
        std::vector<uint32_t> candEdges;
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            if (!eSel[e] || mesh.edges[e].valence != 2) continue;
            if (mesh.edgeDihedralAngleRad(e) <= maxAngleRad) candEdges.push_back(e);
        }
        std::sort(candEdges.begin(), candEdges.end(), [&](uint32_t a, uint32_t b) {
            return mesh.edgeDihedralAngleRad(a) < mesh.edgeDihedralAngleRad(b);
        });
        std::vector<uint8_t> faceConsumed(mesh.numFaces(), 0);
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;

        for (uint32_t e : candEdges) {
            const uint32_t c0 = uint32_t(mesh.edges[e].firstCorner);
            const uint32_t c1 = uint32_t(mesh.cornerRadialNext[c0]);
            const uint32_t f0 = cornerFace(mesh, c0), f1 = cornerFace(mesh, c1);
            if (f0 == f1 || faceConsumed[f0] || faceConsumed[f1]) continue;
            if (op == "tris_to_quads" && (mesh.faceDegree(f0) != 3 || mesh.faceDegree(f1) != 3)) continue;
            // Splice `f0` and `f1` across shared edge `e = (va, vb)`:
            std::vector<uint32_t> merged;
            const uint32_t s0 = mesh.faceOffsets[f0], e0Off = mesh.faceOffsets[f0 + 1];
            const uint32_t s1 = mesh.faceOffsets[f1], e1Off = mesh.faceOffsets[f1 + 1];
            const uint32_t c1Next = mesh.cornerNextInFace(f1, c1);
            for (uint32_t c = s0; c < e0Off; ++c) {
                merged.push_back(mesh.cornerVerts[c]);
                if (c == c0) {
                    // Walk f1's interior vertices strictly after `c1Next` around back to `c1`.
                    for (uint32_t step = 1; step + 1 < (e1Off - s1); ++step) {
                        const uint32_t fc = s1 + ((c1Next - s1 + step) % (e1Off - s1));
                        merged.push_back(mesh.cornerVerts[fc]);
                    }
                }
            }
            if (merged.size() >= 3) {
                next.appendFace(merged);
                faceConsumed[f0] = faceConsumed[f1] = 1;
            }
        }
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            if (faceConsumed[f]) continue;
            std::vector<uint32_t> fv;
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) fv.push_back(mesh.cornerVerts[c]);
            next.appendFace(fv);
        }
        mesh = std::move(next);
        mesh.modified = true;
    } else if (op == "edge_collapse") {
        const auto eSel = edgeMaskOrAll();
        std::vector<uint32_t> remap(mesh.numPoints());
        std::iota(remap.begin(), remap.end(), 0u);
        auto findR = [&](auto&& self, uint32_t u) -> uint32_t {
            return remap[u] == u ? u : (remap[u] = self(self, remap[u]));
        };
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            if (!eSel[e]) continue;
            const uint32_t u = findR(findR, mesh.edges[e].v0), v = findR(findR, mesh.edges[e].v1);
            if (u == v) continue;
            mesh.positions[u] = vScale(vAdd(mesh.positions[u], mesh.positions[v]), 0.5);
            remap[v] = u;
        }
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            std::vector<uint32_t> fv;
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
                const uint32_t rv = findR(findR, mesh.cornerVerts[c]);
                if (fv.empty() || fv.back() != rv) fv.push_back(rv);
            }
            if (fv.size() >= 2 && fv.front() == fv.back()) fv.pop_back();
            if (fv.size() >= 3) next.appendFace(fv);
        }
        mesh = std::move(next);
        cleanForgeMesh(mesh, {0.0, 1e-12, 0, 0, false});
        mesh.modified = true;
    } else if (op == "knife") {
        // Project a calibrated 2D drawing line (`view`, `outline`) onto front-facing edges & split crossed faces!
        const std::string vName = spec.at("view").get<std::string>();
        const auto poly = spec.at("outline").get<std::vector<std::array<double, 2>>>();
        if (poly.size() < 2) throw std::invalid_argument("knife requires >= 2 polyline points");
        const auto views = loadReviewViews(viewsDoc, viewsBaseDir, false);
        const ReviewView* rv = nullptr;
        for (const auto& v : views)
            if (v.camera.name == vName) rv = &v;
        if (!rv) throw std::invalid_argument("knife: unknown view " + vName);
        const Vec3 tw = vUnit(rv->camera.towardCamera);
        const Vec3 rt = vUnit(vCross(rv->camera.up, tw));
        const Vec3 up = vCross(tw, rt);
        auto projPt = [&](Vec3 p) -> std::array<double, 2> {
            return {rv->cropX + rv->camera.originX + rv->camera.pixelsPerMeter * vDot(p, rt),
                    rv->cropY + rv->camera.originY - rv->camera.pixelsPerMeter * vDot(p, up)};
        };

        std::map<uint32_t, uint32_t> cutEdgeVert;
        const auto pNorms = mesh.computePointNormals();
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            const uint32_t va = mesh.edges[e].v0, vb = mesh.edges[e].v1;
            if (vDot(pNorms[va], tw) < -0.05 && vDot(pNorms[vb], tw) < -0.05) continue;
            const auto pa = projPt(mesh.positions[va]), pb = projPt(mesh.positions[vb]);
            for (size_t k = 0; k + 1 < poly.size(); ++k) {
                double tEdge = 0.5;
                if (segSegDist2D(pa, pb, poly[k], poly[k + 1], &tEdge) == 0.0) {
                    tEdge = std::clamp(tEdge, 0.08, 0.92);
                    cutEdgeVert[e] = mesh.appendInterpolatedPoint({{va, 1.0 - tEdge}, {vb, tEdge}});
                    break;
                }
            }
        }
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            std::vector<uint32_t> ring;
            std::vector<size_t> cutPositions;
            for (uint32_t k = 0; k < deg; ++k) {
                ring.push_back(mesh.cornerVerts[s + k]);
                const uint32_t eid = mesh.cornerEdges[s + k];
                if (cutEdgeVert.count(eid)) {
                    cutPositions.push_back(ring.size());
                    ring.push_back(cutEdgeVert[eid]);
                }
            }
            if (cutPositions.size() == 2) {
                const size_t i0 = cutPositions[0], i1 = cutPositions[1];
                std::vector<uint32_t> fA, fB;
                for (size_t idx = i0; idx <= i1; ++idx) fA.push_back(ring[idx]);
                for (size_t idx = i1; idx < ring.size(); ++idx) fB.push_back(ring[idx]);
                for (size_t idx = 0; idx <= i0; ++idx) fB.push_back(ring[idx]);
                if (fA.size() >= 3) next.appendFace(fA);
                if (fB.size() >= 3) next.appendFace(fB);
            } else {
                next.appendFace(ring);
            }
        }
        mesh = std::move(next);
        mesh.modified = true;
    } else if (op == "bisect" || op == "symmetrize") {
        Vec3 planeN{1, 0, 0};
        double planeOff = 0.0;
        bool clearNeg = false, clearPos = false, doMirror = (op == "symmetrize");
        if (op == "bisect") {
            if (spec.contains("normal")) {
                const auto nv = spec.at("normal").get<std::array<double, 3>>();
                planeN = vUnit({nv[0], nv[1], nv[2]});
            }
            planeOff = spec.value("offset", 0.0);
            clearNeg = spec.value("clear_inner", false);
            clearPos = spec.value("clear_outer", false);
        } else {
            const std::string dir = spec.value("direction", std::string("+x_to_-x"));
            planeN = {1, 0, 0};
            planeOff = 0.0;
            if (dir == "-x_to_+x") clearPos = true;
            else clearNeg = true;
        }

        std::vector<double> sd(mesh.numPoints());
        for (size_t i = 0; i < mesh.numPoints(); ++i) sd[i] = vDot(mesh.positions[i], planeN) - planeOff;

        std::map<uint32_t, uint32_t> crossVert;
        for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e) {
            const uint32_t va = mesh.edges[e].v0, vb = mesh.edges[e].v1;
            if ((sd[va] < -1e-7 && sd[vb] > 1e-7) || (sd[va] > 1e-7 && sd[vb] < -1e-7)) {
                const double t = sd[va] / (sd[va] - sd[vb]);
                const uint32_t nv = mesh.appendInterpolatedPoint({{va, 1.0 - t}, {vb, t}});
                sd.push_back(0.0);
                crossVert[e] = nv;
            }
        }
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (size_t f = 0; f < mesh.numFaces(); ++f) {
            const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
            std::vector<uint32_t> polyPos, polyNeg;
            for (uint32_t k = 0; k < deg; ++k) {
                const uint32_t va = mesh.cornerVerts[s + k];
                const uint32_t eid = mesh.cornerEdges[s + k];
                if (sd[va] >= -1e-7) polyPos.push_back(va);
                if (sd[va] <= 1e-7) polyNeg.push_back(va);
                if (crossVert.count(eid)) {
                    polyPos.push_back(crossVert[eid]);
                    polyNeg.push_back(crossVert[eid]);
                }
            }
            if (!clearPos && polyPos.size() >= 3) next.appendFace(polyPos);
            if (!clearNeg && polyNeg.size() >= 3) next.appendFace(polyNeg);
        }
        if (doMirror) {
            const size_t keepFaces = next.numFaces();
            std::map<uint32_t, uint32_t> mirVert;
            for (size_t i = 0; i < next.numPoints(); ++i) {
                if (std::abs(vDot(next.positions[i], planeN) - planeOff) <= 1e-6) {
                    mirVert[uint32_t(i)] = uint32_t(i); // weld seam directly on symmetry plane!
                }
            }
            for (size_t f = 0; f < keepFaces; ++f) {
                const uint32_t s = next.faceOffsets[f], e = next.faceOffsets[f + 1];
                std::vector<uint32_t> mf;
                for (uint32_t c = s; c < e; ++c) {
                    const uint32_t v = next.cornerVerts[c];
                    if (!mirVert.count(v)) {
                        const Vec3 p = next.positions[v];
                        const double d = vDot(p, planeN) - planeOff;
                        const uint32_t mv = next.appendInterpolatedPoint({{v, 1.0}});
                        next.positions[mv] = vSub(p, vScale(planeN, 2.0 * d));
                        mirVert[v] = mv;
                    }
                    mf.push_back(mirVert[v]);
                }
                std::reverse(mf.begin(), mf.end());
                next.appendFace(mf);
            }
        }
        mesh = std::move(next);
        cleanForgeMesh(mesh, {0.01, 1e-12, 0, spec.value("fill", false) ? 64 : 0, false});
        mesh.modified = true;
    } else {
        throw std::invalid_argument("Unknown mesh-ops topology operation '" + op + "'");
    }

    mesh.buildTopology();
    const TopologySummary after = mesh.summarizeTopology();
    return {
        {"schema", "forge.mesh-ops/1"},
        {"ok", true},
        {"op", op},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"faces_delta", int64_t(after.faces) - int64_t(before.faces)},
        {"points_delta", int64_t(after.points) - int64_t(before.points)},
        {"visual_approval", false},
        {"hint", after.manifold ? ("Topology op '" + op + "' completed cleanly with 0 non-manifold edges.")
                                : ("Topology op '" + op + "' left non-manifold edges; consider running mesh-clean.")},
        {"next_actions", J::array({"mesh-clean", "mesh-analyze", "subdivide", "bevel"})},
    };
}

// ---------------------------------------------------------------------------
// 3. Clean & Analyze (`cleanForgeMesh`, `analyzeForgeMesh`)
// ---------------------------------------------------------------------------

nlohmann::json cleanForgeMesh(ForgeMesh& mesh, const MeshCleanOptions& opts, const std::string& beforeAfterDir) {
    mesh.buildTopology();
    const TopologySummary before = mesh.summarizeTopology();
    if (!beforeAfterDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(beforeAfterDir) / "before-clean.png").string());

    // 3a. Spatial-hash vertex welding within `opts.weldMm * 0.001`.
    const double cellM = std::max(0.0, opts.weldMm * 0.001);
    std::vector<uint32_t> vRemap(mesh.numPoints(), UINT32_MAX);
    std::vector<Vec3> weldedPos;
    std::vector<std::array<uint16_t, 4>> weldedJoints;
    std::vector<std::array<float, 4>> weldedWeights;
    const bool hasSkin = (mesh.skinJoints.size() == mesh.numPoints() && mesh.skinWeights.size() == mesh.numPoints());
    size_t weldedVertices = 0;

    if (cellM > 0.0) {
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
        for (size_t i = 0; i < mesh.numPoints(); ++i) {
            const Vec3& p = mesh.positions[i];
            const CellKey ck{int64_t(std::floor(p.x / cellM)), int64_t(std::floor(p.y / cellM)), int64_t(std::floor(p.z / cellM))};
            uint32_t match = UINT32_MAX;
            for (int dz = -1; dz <= 1 && match == UINT32_MAX; ++dz)
                for (int dy = -1; dy <= 1 && match == UINT32_MAX; ++dy)
                    for (int dx = -1; dx <= 1 && match == UINT32_MAX; ++dx) {
                        auto it = buckets.find({ck.x + dx, ck.y + dy, ck.z + dz});
                        if (it == buckets.end()) continue;
                        for (uint32_t cand : it->second)
                            if (vLen(vSub(weldedPos[cand], p)) <= cellM) {
                                match = cand;
                                break;
                            }
                    }
            if (match != UINT32_MAX) {
                vRemap[i] = match;
                ++weldedVertices;
            } else {
                const uint32_t nid = uint32_t(weldedPos.size());
                weldedPos.push_back(p);
                if (hasSkin) {
                    weldedJoints.push_back(mesh.skinJoints[i]);
                    weldedWeights.push_back(mesh.skinWeights[i]);
                }
                vRemap[i] = nid;
                buckets[ck].push_back(nid);
            }
        }
    } else {
        weldedPos = mesh.positions;
        weldedJoints = mesh.skinJoints;
        weldedWeights = mesh.skinWeights;
        std::iota(vRemap.begin(), vRemap.end(), 0u);
    }

    // 3b. Rebuild faces, dropping repeated corners, duplicate faces, and degenerate zero-area faces.
    ForgeMesh cleaned;
    cleaned.name = mesh.name;
    cleaned.positions = std::move(weldedPos);
    cleaned.skinJoints = std::move(weldedJoints);
    cleaned.skinWeights = std::move(weldedWeights);
    const auto* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
    size_t dissolvedDegenerate = 0;
    std::set<std::vector<uint32_t>> seenFaceKeys;

    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        std::vector<uint32_t> fv;
        for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
            const uint32_t rv = vRemap[mesh.cornerVerts[c]];
            if (fv.empty() || fv.back() != rv) fv.push_back(rv);
        }
        while (fv.size() >= 2 && fv.front() == fv.back()) fv.pop_back();
        if (fv.size() < 3) {
            ++dissolvedDegenerate;
            continue;
        }
        if (opts.repairNonManifold) {
            std::vector<uint32_t> key = fv;
            std::sort(key.begin(), key.end());
            key.erase(std::unique(key.begin(), key.end()), key.end());
            if (key.size() < 3 || !seenFaceKeys.insert(key).second) {
                ++dissolvedDegenerate;
                continue;
            }
        }
        const uint32_t nf = cleaned.appendFace(fv, (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "");
        if (cleaned.faceArea(nf) <= opts.degenerateAreaM2) {
            cleaned.cornerVerts.resize(cleaned.faceOffsets[nf]);
            cleaned.faceOffsets.pop_back();
            ++dissolvedDegenerate;
        }
    }
    cleaned.buildTopology();

    // 3b2. Deterministic non-manifold edge repair: for any edge shared by >2 faces, retain the 2 faces
    // with the strongest manifold-neighbor support & area, pruning spurious internal fins / pinch flaps.
    size_t removedNonManifoldFaces = 0;
    auto pruneNonManifoldPass = [&](ForgeMesh& m) {
        for (int pass = 0; pass < 8; ++pass) {
            bool anyNm = false;
            for (size_t e = 0; e < m.numEdges(); ++e) {
                if (m.edges[e].valence > 2) {
                    anyNm = true;
                    break;
                }
            }
            if (!anyNm) break;
            std::vector<std::vector<uint32_t>> edgeFaces(m.numEdges());
            for (uint32_t f = 0; f < uint32_t(m.numFaces()); ++f)
                for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c) edgeFaces[m.cornerEdges[c]].push_back(f);
            std::vector<double> fArea(m.numFaces(), 0.0);
            std::vector<int> fManifoldEdges(m.numFaces(), 0);
            for (uint32_t f = 0; f < uint32_t(m.numFaces()); ++f) {
                fArea[f] = m.faceArea(f);
                for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c)
                    if (m.edges[m.cornerEdges[c]].valence == 2) ++fManifoldEdges[f];
            }
            std::vector<uint8_t> drop(m.numFaces(), 0);
            for (size_t e = 0; e < m.numEdges(); ++e) {
                if (edgeFaces[e].size() <= 2) continue;
                std::vector<uint32_t> inc = edgeFaces[e];
                std::sort(inc.begin(), inc.end(), [&](uint32_t a, uint32_t b) {
                    if (fManifoldEdges[a] != fManifoldEdges[b]) return fManifoldEdges[a] > fManifoldEdges[b];
                    return fArea[a] > fArea[b];
                });
                for (size_t k = 2; k < inc.size(); ++k) drop[inc[k]] = 1;
            }
            ForgeMesh next;
            next.name = m.name;
            next.positions = m.positions;
            next.skinJoints = m.skinJoints;
            next.skinWeights = m.skinWeights;
            const auto* mMat = m.findAttribute(AttrDomain::Face, "material");
            for (uint32_t f = 0; f < uint32_t(m.numFaces()); ++f) {
                if (drop[f]) {
                    ++removedNonManifoldFaces;
                    continue;
                }
                std::vector<uint32_t> fv(m.cornerVerts.begin() + m.faceOffsets[f], m.cornerVerts.begin() + m.faceOffsets[f + 1]);
                next.appendFace(fv, (mMat && f < mMat->sdata.size()) ? mMat->sdata[f] : "");
            }
            next.buildTopology();
            m = std::move(next);
        }
    };
    if (opts.repairNonManifold && cleaned.numFaces() > 0) pruneNonManifoldPass(cleaned);

    // 3c. Remove tiny disconnected face islands (`opts.minIslandFaces`) + compact loose points.
    size_t removedIslandFaces = 0;
    if (opts.minIslandFaces > 1 && cleaned.numFaces() > 0) {
        std::vector<int> fComp(cleaned.numFaces(), -1);
        std::vector<std::vector<uint32_t>> comps;
        for (uint32_t f = 0; f < uint32_t(cleaned.numFaces()); ++f) {
            if (fComp[f] >= 0) continue;
            const int cid = int(comps.size());
            comps.push_back({});
            std::queue<uint32_t> q;
            q.push(f);
            fComp[f] = cid;
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                comps.back().push_back(u);
                for (uint32_t c = cleaned.faceOffsets[u]; c < cleaned.faceOffsets[u + 1]; ++c) {
                    const uint32_t eid = cleaned.cornerEdges[c];
                    int32_t rc = cleaned.edges[eid].firstCorner;
                    for (uint32_t k = 0; k < cleaned.edges[eid].valence && rc >= 0; ++k) {
                        const uint32_t vf = cornerFace(cleaned, uint32_t(rc));
                        if (fComp[vf] < 0) {
                            fComp[vf] = cid;
                            q.push(vf);
                        }
                        rc = cleaned.cornerRadialNext[size_t(rc)];
                    }
                }
            }
        }
        ForgeMesh kept;
        kept.name = cleaned.name;
        kept.positions = cleaned.positions;
        kept.skinJoints = cleaned.skinJoints;
        kept.skinWeights = cleaned.skinWeights;
        for (uint32_t f = 0; f < uint32_t(cleaned.numFaces()); ++f) {
            if (int(comps[size_t(fComp[f])].size()) < opts.minIslandFaces) {
                ++removedIslandFaces;
                continue;
            }
            std::vector<uint32_t> fv;
            for (uint32_t c = cleaned.faceOffsets[f]; c < cleaned.faceOffsets[f + 1]; ++c) fv.push_back(cleaned.cornerVerts[c]);
            kept.appendFace(fv);
        }
        cleaned = std::move(kept);
        cleaned.buildTopology();
    }

    // Compact any loose unreferenced vertices!
    size_t deletedLoosePoints = 0;
    {
        std::vector<int32_t> usedMap(cleaned.numPoints(), -1);
        for (uint32_t v : cleaned.cornerVerts) usedMap[v] = 1;
        std::vector<Vec3> cPos;
        std::vector<std::array<uint16_t, 4>> cJ;
        std::vector<std::array<float, 4>> cW;
        const bool cSkin = (cleaned.skinJoints.size() == cleaned.numPoints());
        for (size_t i = 0; i < cleaned.numPoints(); ++i) {
            if (usedMap[i] < 0) {
                ++deletedLoosePoints;
                continue;
            }
            usedMap[i] = int32_t(cPos.size());
            cPos.push_back(cleaned.positions[i]);
            if (cSkin) {
                cJ.push_back(cleaned.skinJoints[i]);
                cW.push_back(cleaned.skinWeights[i]);
            }
        }
        if (deletedLoosePoints > 0) {
            cleaned.positions = std::move(cPos);
            cleaned.skinJoints = std::move(cJ);
            cleaned.skinWeights = std::move(cW);
            for (uint32_t& v : cleaned.cornerVerts) v = uint32_t(usedMap[v]);
            cleaned.buildTopology();
        }
    }

    // 3d. Consistent outward winding per manifold component (BFS across shared edges + positive signed volume!).
    size_t flippedFaces = 0;
    if (opts.makeNormalsConsistent && cleaned.numFaces() > 0) {
        std::vector<int8_t> flip(cleaned.numFaces(), 0);
        std::vector<uint8_t> vis(cleaned.numFaces(), 0);
        auto nextVertInFace = [&](uint32_t f, uint32_t c) { return cleaned.cornerVerts[cleaned.cornerNextInFace(f, c)]; };
        for (uint32_t root = 0; root < uint32_t(cleaned.numFaces()); ++root) {
            if (vis[root]) continue;
            std::vector<uint32_t> shell;
            std::queue<uint32_t> q;
            q.push(root);
            vis[root] = 1;
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                shell.push_back(u);
                for (uint32_t c = cleaned.faceOffsets[u]; c < cleaned.faceOffsets[u + 1]; ++c) {
                    const uint32_t eid = cleaned.cornerEdges[c];
                    if (cleaned.edges[eid].valence != 2) continue;
                    const uint32_t c0 = uint32_t(cleaned.edges[eid].firstCorner);
                    const uint32_t c1 = uint32_t(cleaned.cornerRadialNext[c0]);
                    const uint32_t otherC = (cornerFace(cleaned, c0) == u) ? c1 : c0;
                    const uint32_t myC = (cornerFace(cleaned, c0) == u) ? c0 : c1;
                    const uint32_t vf = cornerFace(cleaned, otherC);
                    if (vis[vf]) continue;
                    // Same edge traversal `(va -> vb)` in both faces means opposite orientation => flip one!
                    const bool sameDir = (cleaned.cornerVerts[myC] == cleaned.cornerVerts[otherC] &&
                                          nextVertInFace(u, myC) == nextVertInFace(vf, otherC));
                    flip[vf] = sameDir ? int8_t(1 - flip[u]) : flip[u];
                    vis[vf] = 1;
                    q.push(vf);
                }
            }
            // Check signed volume of this oriented shell; if negative, invert the whole shell!
            double vol6 = 0.0;
            for (uint32_t f : shell) {
                const uint32_t s = cleaned.faceOffsets[f], e = cleaned.faceOffsets[f + 1];
                std::vector<uint32_t> fv(e - s);
                for (uint32_t k = 0; k < e - s; ++k) fv[k] = cleaned.cornerVerts[s + k];
                if (flip[f]) std::reverse(fv.begin(), fv.end());
                const Vec3 a = cleaned.positions[fv[0]];
                for (size_t k = 1; k + 1 < fv.size(); ++k) {
                    const Vec3 b = cleaned.positions[fv[k]], c = cleaned.positions[fv[k + 1]];
                    vol6 += vDot(a, vCross(b, c));
                }
            }
            if (vol6 < -1e-12)
                for (uint32_t f : shell) flip[f] = int8_t(1 - flip[f]);
        }
        for (uint32_t f = 0; f < uint32_t(cleaned.numFaces()); ++f) {
            if (!flip[f]) continue;
            std::reverse(cleaned.cornerVerts.begin() + cleaned.faceOffsets[f],
                         cleaned.cornerVerts.begin() + cleaned.faceOffsets[f + 1]);
            ++flippedFaces;
        }
        if (flippedFaces > 0) cleaned.buildTopology();
    }

    // 3e. Close small boundary holes (`opts.maxHoleEdges`).
    size_t holesFilled = 0;
    if (opts.maxHoleEdges >= 3 && cleaned.summarizeTopology().boundaryEdges > 0) {
        const size_t facesBeforeFill = cleaned.numFaces();
        applyMeshTopologyOp(cleaned, "fill_hole", {{"max_sides", opts.maxHoleEdges}});
        holesFilled = cleaned.numFaces() - facesBeforeFill;
        if (opts.repairNonManifold && holesFilled > 0) {
            cleaned.buildTopology();
            pruneNonManifoldPass(cleaned);
        }
    }

    cleaned.buildTopology();
    cleaned.modified = true;
    mesh = std::move(cleaned);
    const TopologySummary after = mesh.summarizeTopology();
    if (!beforeAfterDir.empty())
        renderForgeMeshReviewPNG(mesh, (std::filesystem::path(beforeAfterDir) / "after-clean.png").string());

    return {
        {"schema", "forge.mesh-clean/1"},
        {"ok", after.manifold},
        {"welded_points", weldedVertices},
        {"dissolved_degenerate_faces", dissolvedDegenerate},
        {"removed_non_manifold_faces", removedNonManifoldFaces},
        {"removed_island_faces", removedIslandFaces},
        {"deleted_loose_points", deletedLoosePoints},
        {"flipped_inconsistent_faces", flippedFaces},
        {"holes_filled", holesFilled},
        {"before", before.toJson()},
        {"after", after.toJson()},
        {"visual_approval", false},
        {"hint", after.watertight ? "Mesh is clean, manifold, and watertight."
                                  : (after.manifold ? "Mesh is clean and manifold (has open boundary rims)."
                                                    : "Non-manifold edges remain; inspect with mesh-analyze.")},
        {"next_actions", J::array({"mesh-analyze", "remesh", "subdivide"})},
    };
}

nlohmann::json analyzeForgeMesh(const ForgeMesh& inputMesh, const MeshAnalyzeOptions& opts, const std::string& heatMapDir) {
    ForgeMesh mesh = inputMesh;
    mesh.buildTopology();
    const TopologySummary topo = mesh.summarizeTopology();

    TriBVH bvh;
    bvh.build(mesh);

    // 1. Inward-ray wall thickness across faces.
    std::vector<double> faceThickMm;
    std::vector<float> thinPointHeat(mesh.numPoints(), 0.f);
    size_t thinWallFaces = 0;
    const size_t faceStride = std::max<size_t>(1, mesh.numFaces() / 4000);
    for (size_t f = 0; f < mesh.numFaces(); f += faceStride) {
        const Vec3 ctr = mesh.faceCentroid(uint32_t(f));
        const Vec3 inward = vScale(mesh.faceNormal(uint32_t(f)), -1.0);
        const double hitM = bvh.rayHit(vAdd(ctr, vScale(inward, 1e-4)), inward, uint32_t(f), 1e-4, 2.0);
        if (hitM > 0.0) {
            const double mm = hitM * 1000.0;
            faceThickMm.push_back(mm);
            if (mm < opts.thinWallThresholdMm) {
                ++thinWallFaces;
                const float h = float(std::clamp(1.0 - mm / std::max(0.1, opts.thinWallThresholdMm), 0.0, 1.0));
                for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c)
                    thinPointHeat[mesh.cornerVerts[c]] = std::max(thinPointHeat[mesh.cornerVerts[c]], h);
            }
        }
    }
    std::sort(faceThickMm.begin(), faceThickMm.end());
    const double minThickMm = faceThickMm.empty() ? 0.0 : faceThickMm.front();
    const double p05ThickMm = faceThickMm.empty() ? 0.0 : faceThickMm[faceThickMm.size() / 20];
    double meanThickMm = 0.0;
    for (double v : faceThickMm) meanThickMm += v;
    if (!faceThickMm.empty()) meanThickMm /= double(faceThickMm.size());

    // 2. Non-adjacent triangle-triangle self-intersection count via BVH AABB pruning.
    std::set<std::pair<uint32_t, uint32_t>> selfHitFaces;
    std::vector<float> intersectHeat(mesh.numPoints(), 0.f);
    if (!bvh.nodes.empty() && bvh.tris.size() <= 120000) {
        for (size_t i = 0; i < bvh.tris.size(); ++i) {
            const auto& T1 = bvh.tris[i];
            std::vector<int> stack = {0};
            while (!stack.empty()) {
                const int ni = stack.back();
                stack.pop_back();
                const auto& nd = bvh.nodes[size_t(ni)];
                if (T1.bmax.x < nd.bmin.x || T1.bmin.x > nd.bmax.x ||
                    T1.bmax.y < nd.bmin.y || T1.bmin.y > nd.bmax.y ||
                    T1.bmax.z < nd.bmin.z || T1.bmin.z > nd.bmax.z)
                    continue;
                if (nd.count > 0) {
                    for (int j = nd.start; j < nd.start + nd.count; ++j) {
                        if (size_t(j) <= i) continue;
                        const auto& T2 = bvh.tris[size_t(j)];
                        if (triTriIntersectNonAdjacent(T1, T2)) {
                            const uint32_t a = std::min(T1.srcFace, T2.srcFace), b = std::max(T1.srcFace, T2.srcFace);
                            selfHitFaces.insert({a, b});
                            for (uint32_t v : {T1.v0, T1.v1, T1.v2, T2.v0, T2.v1, T2.v2}) intersectHeat[v] = 1.0f;
                        }
                    }
                } else {
                    if (nd.left >= 0) stack.push_back(nd.left);
                    if (nd.right >= 0) stack.push_back(nd.right);
                }
            }
        }
    }

    // 3. Quad planarity distortion, sharp edges, and overhang faces.
    const double sharpRad = opts.sharpAngleDeg * kPi / 180.0;
    size_t sharpEdges = 0;
    for (uint32_t e = 0; e < uint32_t(mesh.numEdges()); ++e)
        if (mesh.edgeDihedralAngleRad(e) >= sharpRad) ++sharpEdges;

    double maxQuadDistortionDeg = 0.0;
    size_t overhangFaces = 0;
    const double overhangCos = std::cos((90.0 - opts.overhangDeg) * kPi / 180.0);
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const Vec3 fn = mesh.faceNormal(uint32_t(f));
        if (-fn.y > overhangCos) ++overhangFaces;
        if (mesh.faceDegree(uint32_t(f)) == 4) {
            const uint32_t s = mesh.faceOffsets[f];
            const Vec3 a = mesh.positions[mesh.cornerVerts[s]], b = mesh.positions[mesh.cornerVerts[s + 1]];
            const Vec3 c = mesh.positions[mesh.cornerVerts[s + 2]], d = mesh.positions[mesh.cornerVerts[s + 3]];
            const Vec3 n1 = vUnit(vCross(vSub(b, a), vSub(c, a)));
            const Vec3 n2 = vUnit(vCross(vSub(c, a), vSub(d, a)));
            const double warpDeg = std::acos(std::clamp(vDot(n1, n2), -1.0, 1.0)) * 180.0 / kPi;
            maxQuadDistortionDeg = std::max(maxQuadDistortionDeg, warpDeg);
        }
    }

    J pictures = J::object();
    if (!heatMapDir.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(heatMapDir);
        const std::string wallPng = (fs::path(heatMapDir) / "thin-walls.png").string();
        const std::string selfPng = (fs::path(heatMapDir) / "self-intersections.png").string();
        renderForgeMeshReviewPNG(mesh, wallPng, {}, thinPointHeat, 25.0, 14.0);
        renderForgeMeshReviewPNG(mesh, selfPng, {}, intersectHeat, 25.0, 14.0);
        pictures = {{"thin_walls", wallPng}, {"self_intersections", selfPng}};
    }

    const bool ok = topo.manifold && selfHitFaces.empty();
    const double thinShare = topo.faces > 0 ? double(thinWallFaces * faceStride) / double(topo.faces) : 0.0;
    return {
        {"schema", "forge.mesh-analyze/1"},
        {"ok", ok},
        {"topology", topo.toJson()},
        {"wall_thickness_mm", {{"min", round3(minThickMm)}, {"p05", round3(p05ThickMm)}, {"mean", round3(meanThickMm)}, {"thin_faces", thinWallFaces * faceStride}}},
        {"min_wall_thickness_mm", round3(minThickMm)},
        {"thin_wall_face_share", round4(thinShare)},
        {"self_intersecting_face_pairs", selfHitFaces.size()},
        {"self_intersecting_faces", selfHitFaces.size()},
        {"sharp_edges", sharpEdges},
        {"max_quad_nonplanarity_deg", round3(maxQuadDistortionDeg)},
        {"overhang_faces", overhangFaces},
        {"pictures", pictures},
        {"visual_approval", false},
        {"hint", ok ? "Mesh passed manifold and self-intersection checks."
                    : "Mesh has non-manifold edges or self-intersections; run mesh-clean or voxel remesh."},
        {"next_actions", J::array({"mesh-clean", "remesh --voxel", "remesh --quad"})},
    };
}

} // namespace forge::blender
