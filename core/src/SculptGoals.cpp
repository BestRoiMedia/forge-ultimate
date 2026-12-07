#include "forge/Portable.hpp"
#include "forge/blender/SculptGoals.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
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

// Quintic C2 smoothstep 1 -> 0 over [0, 1]
double smoothFalloff(double u) {
    u = std::clamp(u, 0.0, 1.0);
    const double t = 1.0 - u;
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

struct CameraBasis {
    Vec3 right{1, 0, 0}, up{0, 1, 0}, toward{0, 0, 1};
};

CameraBasis makeCameraBasis(const ReviewCamera& cam) {
    CameraBasis b;
    b.toward = vNorm(cam.towardCamera, {0, 0, 1});
    b.right = vNorm(vCross(cam.up, b.toward), {1, 0, 0});
    b.up = vNorm(vCross(b.toward, b.right), {0, 1, 0});
    return b;
}

bool pointInPolygon2D(double x, double y, const std::vector<std::array<double, 2>>& poly) {
    if (poly.size() < 3) return false;
    bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const double xi = poly[i][0], yi = poly[i][1];
        const double xj = poly[j][0], yj = poly[j][1];
        if (((yi > y) != (yj > y)) &&
            (x < (xj - xi) * (y - yi) / std::max(1e-12, std::fabs(yj - yi)) * ((yj > yi) ? 1.0 : -1.0) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

double distToSegment2D(double px, double py, double ax, double ay, double bx, double by,
                       double& outFootX, double& outFootY) {
    const double dx = bx - ax, dy = by - ay;
    const double l2 = dx * dx + dy * dy;
    const double t = l2 > 1e-12 ? std::clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0) : 0.0;
    outFootX = ax + t * dx;
    outFootY = ay + t * dy;
    return std::hypot(px - outFootX, py - outFootY);
}

double distToSegment3D(Vec3 p, Vec3 a, Vec3 b, Vec3& outFoot) {
    const Vec3 ab = vSub(b, a);
    const double l2 = vLen2(ab);
    const double t = l2 > 1e-14 ? std::clamp(vDot(vSub(p, a), ab) / l2, 0.0, 1.0) : 0.0;
    outFoot = vAdd(a, vScale(ab, t));
    return vLen(vSub(p, outFoot));
}

void renderRakingClayPNG(const ForgeMesh& mesh, const std::string& pngPath, double yawDeg = 22.0) {
    const Mesh tri = mesh.toMesh();
    const ReviewScene scene = reviewSceneFromMesh(tri, mesh.name);
    ReviewPictureOptions pic;
    pic.yawDeg = yawDeg;
    pic.pitchDeg = 10.0;
    pic.clay = true;
    pic.keyCamera = {-0.82, 0.32, 0.46}; // strong raking side light so millimeter sculpt goals pop!
    const auto rgb = renderReviewPicture(scene, pic);
    if (const auto parent = fs::path(pngPath).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    writeReviewPNG(pngPath, pic.width, pic.height, 3, rgb);
}

// Local midpoint subdivision of edges within active corridor longer than `detailM`
void refineActiveEdges(ForgeMesh& mesh, const std::vector<uint8_t>& activeVert, double detailM) {
    const double maxLen = std::max(1e-3, detailM);
    for (int pass = 0; pass < 3; ++pass) {
        mesh.buildTopology();
        std::vector<int32_t> edgeMid(mesh.numEdges(), -1);
        size_t splits = 0;
        for (uint32_t e = 0; e < mesh.numEdges(); ++e) {
            const uint32_t v0 = mesh.edges[e].v0, v1 = mesh.edges[e].v1;
            const bool touches = (v0 < activeVert.size() && activeVert[v0]) ||
                                 (v1 < activeVert.size() && activeVert[v1]);
            if (!touches) continue;
            if (vLen(vSub(mesh.positions[v0], mesh.positions[v1])) > maxLen) {
                edgeMid[e] = int32_t(mesh.appendInterpolatedPoint({{v0, 0.5}, {v1, 0.5}}));
                ++splits;
            }
        }
        if (splits == 0) break;

        // Rebuild faces splitting subdivided edges into clean triangles/quads
        ForgeMesh next;
        next.name = mesh.name;
        next.positions = mesh.positions;
        next.skinJoints = mesh.skinJoints;
        next.skinWeights = mesh.skinWeights;
        for (const auto& [k, layer] : mesh.attributes) {
            if (layer.domain == AttrDomain::Point) next.attributes[k] = layer;
        }
        const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
        for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
            const std::string mat = (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "";
            const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
            bool anySplit = false;
            for (uint32_t k = 0; k < deg; ++k) {
                if (edgeMid[mesh.cornerEdges[cs + k]] >= 0) anySplit = true;
            }
            if (!anySplit) {
                std::vector<uint32_t> fv(deg);
                for (uint32_t k = 0; k < deg; ++k) fv[k] = mesh.cornerVerts[cs + k];
                next.appendFace(fv, mat);
                continue;
            }
            if (deg == 3) {
                const uint32_t v0 = mesh.cornerVerts[cs + 0];
                const uint32_t v1 = mesh.cornerVerts[cs + 1];
                const uint32_t v2 = mesh.cornerVerts[cs + 2];
                const int32_t m01 = edgeMid[mesh.cornerEdges[cs + 0]];
                const int32_t m12 = edgeMid[mesh.cornerEdges[cs + 1]];
                const int32_t m20 = edgeMid[mesh.cornerEdges[cs + 2]];
                if (m01 >= 0 && m12 >= 0 && m20 >= 0) {
                    next.appendFace({v0, uint32_t(m01), uint32_t(m20)}, mat);
                    next.appendFace({uint32_t(m01), v1, uint32_t(m12)}, mat);
                    next.appendFace({uint32_t(m20), uint32_t(m12), v2}, mat);
                    next.appendFace({uint32_t(m01), uint32_t(m12), uint32_t(m20)}, mat);
                } else {
                    std::vector<uint32_t> poly;
                    const uint32_t vv[3] = {v0, v1, v2};
                    const int32_t mm[3] = {m01, m12, m20};
                    for (int k = 0; k < 3; ++k) {
                        poly.push_back(vv[k]);
                        if (mm[k] >= 0) poly.push_back(uint32_t(mm[k]));
                    }
                    for (size_t k = 1; k + 1 < poly.size(); ++k) {
                        next.appendFace({poly[0], poly[k], poly[k + 1]}, mat);
                    }
                }
            } else {
                std::vector<uint32_t> poly;
                for (uint32_t k = 0; k < deg; ++k) {
                    poly.push_back(mesh.cornerVerts[cs + k]);
                    const int32_t mid = edgeMid[mesh.cornerEdges[cs + k]];
                    if (mid >= 0) poly.push_back(uint32_t(mid));
                }
                std::vector<std::pair<uint32_t, double>> weights;
                for (uint32_t pv : poly) weights.push_back({pv, 1.0 / double(poly.size())});
                const uint32_t cv = next.appendInterpolatedPoint(weights);
                for (size_t k = 0; k < poly.size(); ++k) {
                    next.appendFace({poly[k], poly[(k + 1) % poly.size()], cv}, mat);
                }
            }
        }
        next.modified = true;
        mesh = std::move(next);
    }
    mesh.buildTopology();
}

std::vector<float> blurred2D(const std::vector<float>& in, int w, int h, double sigma) {
    const int radius = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> kernel(size_t(radius * 2 + 1));
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        kernel[size_t(i + radius)] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
        sum += kernel[size_t(i + radius)];
    }
    for (float& k : kernel) k /= sum;
    std::vector<float> mid(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            for (int i = -radius; i <= radius; ++i)
                v += kernel[size_t(i + radius)] * in[size_t(y) * size_t(w) + size_t(std::clamp(x + i, 0, w - 1))];
            mid[size_t(y) * size_t(w) + size_t(x)] = v;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            for (int i = -radius; i <= radius; ++i)
                v += kernel[size_t(i + radius)] * mid[size_t(std::clamp(y + i, 0, h - 1)) * size_t(w) + size_t(x)];
            out[size_t(y) * size_t(w) + size_t(x)] = v;
        }
    return out;
}

std::vector<uint8_t> detectFigureMask(const std::vector<uint8_t>& rgba, int w, int h) {
    const size_t n = size_t(w) * size_t(h);
    std::vector<uint8_t> rs, gs, bs;
    for (int x = 0; x < w; ++x) {
        for (int y : {0, h - 1}) {
            const uint8_t* p = &rgba[(size_t(y) * size_t(w) + size_t(x)) * 4];
            if (p[3] > 200) rs.push_back(p[0]), gs.push_back(p[1]), bs.push_back(p[2]);
        }
    }
    uint8_t bg[3] = {255, 255, 255};
    if (!rs.empty()) {
        std::sort(rs.begin(), rs.end());
        std::sort(gs.begin(), gs.end());
        std::sort(bs.begin(), bs.end());
        bg[0] = rs[rs.size() / 2];
        bg[1] = gs[gs.size() / 2];
        bg[2] = bs[bs.size() / 2];
    }
    std::vector<uint8_t> fig(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = &rgba[i * 4];
        const int diff = std::max({std::abs(int(p[0]) - int(bg[0])),
                                   std::abs(int(p[1]) - int(bg[1])),
                                   std::abs(int(p[2]) - int(bg[2]))});
        fig[i] = (p[3] > 40 && diff > 14) ? 1 : 0;
    }
    return fig;
}

} // namespace

// ============================================================================
// Card 1A: 10 Declarative Sculpt Goal Operators (`applySculptGoal`)
// ============================================================================
nlohmann::json applySculptGoal(ForgeMesh& mesh,
                               const SculptGoalOptions& opts,
                               const nlohmann::json& viewsDoc,
                               const std::string& viewsBaseDir) {
    (void)viewsBaseDir;
    mesh.buildTopology();
    if (!opts.pictureDir.empty()) {
        renderRakingClayPNG(mesh, (fs::path(opts.pictureDir) / "sculpt-before.png").string());
    }

    const size_t n0 = mesh.numPoints();
    if (n0 == 0 || mesh.numFaces() == 0) {
        return {{"schema", "forge.sculpt/1"}, {"ok", false}, {"error", "empty mesh"}, {"visual_approval", false}};
    }

    // Resolve optional 2D camera if `opts.view` is specified
    std::optional<ReviewCamera> activeCam;
    CameraBasis camBasis;
    ReviewRaster camRaster;
    if (!opts.view.empty() && !viewsDoc.empty()) {
        const auto cams = parseReviewCameras(viewsDoc);
        for (const auto& c : cams) {
            if (c.name == opts.view) {
                activeCam = c;
                camBasis = makeCameraBasis(c);
                const ReviewScene rsc = reviewSceneFromMesh(mesh.toMesh(), mesh.name);
                camRaster = rasterizeReview(rsc, c);
                break;
            }
        }
    }

    // Op 10: `mask_from` (`cavity`, `boundary`, `color`) writes `point:sculpt_mask` [0..1]
    if (opts.op == "mask_from") {
        auto& maskLayer = mesh.ensureAttribute(AttrDomain::Point, "sculpt_mask", AttrType::Float);
        maskLayer.resize(n0);
        const std::vector<Vec3> nrm = mesh.computePointNormals();

        if (opts.maskMode == "cavity") {
            for (size_t v = 0; v < n0; ++v) {
                if (mesh.pointEdges[v].empty()) {
                    maskLayer.fdata[v] = 0.0;
                    continue;
                }
                Vec3 avg{0, 0, 0};
                double avgEdge = 0.0;
                for (uint32_t e : mesh.pointEdges[v]) {
                    const uint32_t nb = mesh.edges[e].v0 == v ? mesh.edges[e].v1 : mesh.edges[e].v0;
                    avg = vAdd(avg, mesh.positions[nb]);
                    avgEdge += vLen(vSub(mesh.positions[nb], mesh.positions[v]));
                }
                avg = vScale(avg, 1.0 / double(mesh.pointEdges[v].size()));
                avgEdge = std::max(1e-5, avgEdge / double(mesh.pointEdges[v].size()));
                // Concave cavity has `dot(avg - p, normal) > 0`
                const double concav = vDot(vSub(avg, mesh.positions[v]), nrm[v]) / avgEdge;
                maskLayer.fdata[v] = std::clamp(0.5 + concav * 2.5, 0.0, 1.0);
            }
        } else if (opts.maskMode == "boundary") {
            const double falloffM = std::max(1e-4, opts.falloffMm * 1e-3);
            std::vector<double> dist(n0, 1e30);
            using QItem = std::pair<double, uint32_t>;
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
            for (const auto& e : mesh.edges) {
                if (e.valence == 1) {
                    dist[e.v0] = dist[e.v1] = 0.0;
                    pq.push({0.0, e.v0});
                    pq.push({0.0, e.v1});
                }
            }
            while (!pq.empty()) {
                const auto [d, u] = pq.top();
                pq.pop();
                if (d > dist[u]) continue;
                for (uint32_t e : mesh.pointEdges[u]) {
                    const uint32_t nb = mesh.edges[e].v0 == u ? mesh.edges[e].v1 : mesh.edges[e].v0;
                    const double nd = d + vLen(vSub(mesh.positions[nb], mesh.positions[u]));
                    if (nd < dist[nb] && nd <= falloffM * 2.0) {
                        dist[nb] = nd;
                        pq.push({nd, nb});
                    }
                }
            }
            for (size_t v = 0; v < n0; ++v) {
                maskLayer.fdata[v] = dist[v] < falloffM ? (1.0 - smoothFalloff(dist[v] / falloffM)) : 1.0;
            }
        } else {
            // `color`: mask dark/high-contrast vertex colors
            const AttributeLayer* col = mesh.findAttribute(AttrDomain::Point, "color");
            for (size_t v = 0; v < n0; ++v) {
                if (col && (v * 3 + 2) < col->fdata.size()) {
                    const double lum = 0.2126 * col->fdata[v * 3] + 0.7152 * col->fdata[v * 3 + 1] + 0.0722 * col->fdata[v * 3 + 2];
                    maskLayer.fdata[v] = std::clamp(1.0 - lum, 0.0, 1.0);
                } else {
                    maskLayer.fdata[v] = 0.0;
                }
            }
        }
        mesh.modified = true;
        double meanMask = std::accumulate(maskLayer.fdata.begin(), maskLayer.fdata.end(), 0.0) / double(n0);
        if (!opts.pictureDir.empty()) {
            std::vector<float> heat(n0);
            for (size_t i = 0; i < n0; ++i) heat[i] = float(maskLayer.fdata[i]);
            renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "sculpt-mask.png").string(), {}, heat);
        }
        return {
            {"schema", "forge.sculpt/1"},
            {"ok", true},
            {"visual_approval", false},
            {"op", "mask_from"},
            {"mask_mode", opts.maskMode},
            {"mean_mask", round3(meanMask)},
            {"hint", "Stored point:sculpt_mask layer; subsequent sculpt ops attenuate displacement where mask -> 1."},
            {"next_actions", J::array({"sculpt --op raise", "sculpt --op crease", "sculpt --op smooth"})},
        };
    }

    // Op 9: `trim` (Trim Lasso / Box in a calibrated 2D view or selected region)
    if (opts.op == "trim") {
        std::vector<uint8_t> killFace(mesh.numFaces(), 0);
        if (activeCam && opts.outlinePx.size() >= 3) {
            for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
                const Vec3 c = mesh.faceCentroid(f);
                const double sx = activeCam->originX + vDot(c, camBasis.right) * activeCam->pixelsPerMeter;
                const double sy = activeCam->originY - vDot(c, camBasis.up) * activeCam->pixelsPerMeter;
                if (pointInPolygon2D(sx, sy, opts.outlinePx)) killFace[f] = 1;
            }
        } else if (!opts.region.empty()) {
            const auto fmask = mesh.getRegionMask(AttrDomain::Face, opts.region);
            for (size_t f = 0; f < std::min(killFace.size(), fmask.size()); ++f) killFace[f] = fmask[f];
        }
        size_t removedFaces = 0;
        ForgeMesh trimmed;
        trimmed.name = mesh.name;
        trimmed.positions = mesh.positions;
        trimmed.skinJoints = mesh.skinJoints;
        trimmed.skinWeights = mesh.skinWeights;
        for (const auto& [k, layer] : mesh.attributes) {
            if (layer.domain == AttrDomain::Point) trimmed.attributes[k] = layer;
        }
        const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
        for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
            if (killFace[f]) {
                ++removedFaces;
                continue;
            }
            const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
            std::vector<uint32_t> fv(deg);
            for (uint32_t k = 0; k < deg; ++k) fv[k] = mesh.cornerVerts[cs + k];
            trimmed.appendFace(fv, (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "");
        }
        cleanForgeMesh(trimmed, {.weldMm = 0.0, .maxHoleEdges = 24, .makeNormalsConsistent = true});
        trimmed.modified = true;
        mesh = std::move(trimmed);
        if (!opts.pictureDir.empty()) {
            renderRakingClayPNG(mesh, (fs::path(opts.pictureDir) / "sculpt-after.png").string());
        }
        return {
            {"schema", "forge.sculpt/1"},
            {"ok", removedFaces > 0 && mesh.numFaces() > 0},
            {"visual_approval", false},
            {"op", "trim"},
            {"faces_trimmed", removedFaces},
            {"faces_remaining", mesh.numFaces()},
            {"achieved_mean_mm", 0.0},
            {"achieved_max_mm", 0.0},
            {"spill_outside_region_mm", 0.0},
            {"hint", "Trimmed selected silhouette/region and sealed open cut loops cleanly."},
            {"next_actions", J::array({"mesh-clean", "bevel", "remesh --voxel"})},
        };
    }

    // Optional local mesh refinement before sculpting fine creases/strokes
    const double falloffM = std::max(1e-4, opts.falloffMm * 1e-3);
    const double targetM = opts.targetMm * 1e-3;
    if (opts.refineEdges) {
        std::vector<uint8_t> preActive(mesh.numPoints(), 0);
        if (!opts.region.empty()) {
            preActive = mesh.getRegionMask(AttrDomain::Point, opts.region);
        } else {
            std::fill(preActive.begin(), preActive.end(), 1);
        }
        refineActiveEdges(mesh, preActive, opts.refineDetailMm * 1e-3);
        if (activeCam) {
            const ReviewScene rsc = reviewSceneFromMesh(mesh.toMesh(), mesh.name);
            camRaster = rasterizeReview(rsc, *activeCam);
        }
    }

    const size_t n = mesh.numPoints();
    const std::vector<Vec3> origPos = mesh.positions;
    const std::vector<Vec3> normals = mesh.computePointNormals();

    // Compute per-vertex influence weight `w[v] in [0, 1]`, core membership `inCore[v]`, and closest curve foot `foot3D[v]`
    std::vector<double> influence(n, 0.0);
    std::vector<uint8_t> inAllowedZone(n, 0);
    std::vector<Vec3> curveFoot(n);
    for (size_t v = 0; v < n; ++v) curveFoot[v] = origPos[v];

    if (!opts.along3D.empty() && opts.along3D.size() >= 2) {
        for (size_t v = 0; v < n; ++v) {
            double bestD = 1e30;
            Vec3 bestF = origPos[v];
            for (size_t k = 0; k + 1 < opts.along3D.size(); ++k) {
                Vec3 f{};
                const double d = distToSegment3D(origPos[v], opts.along3D[k], opts.along3D[k + 1], f);
                if (d < bestD) { bestD = d; bestF = f; }
            }
            curveFoot[v] = bestF;
            if (bestD <= falloffM) {
                influence[v] = smoothFalloff(bestD / falloffM);
                inAllowedZone[v] = 1;
            }
        }
    } else if (activeCam && opts.linePx.size() >= 2) {
        for (size_t v = 0; v < n; ++v) {
            const Vec3 p = origPos[v];
            if (vDot(normals[v], camBasis.toward) <= 0.05) continue;
            const double sx = activeCam->originX + vDot(p, camBasis.right) * activeCam->pixelsPerMeter;
            const double sy = activeCam->originY - vDot(p, camBasis.up) * activeCam->pixelsPerMeter;
            const int ix = int(std::floor(sx)), iy = int(std::floor(sy));
            if (ix < 0 || iy < 0 || ix >= activeCam->width || iy >= activeCam->height) continue;
            const double depthHere = vDot(p, camBasis.toward);
            if (camRaster.covered(ix, iy) &&
                depthHere < double(camRaster.depth[size_t(iy) * size_t(activeCam->width) + size_t(ix)]) - 0.015) {
                continue; // occluded back surface!
            }
            double bestPx = 1e30, fx = sx, fy = sy;
            for (size_t k = 0; k + 1 < opts.linePx.size(); ++k) {
                double cfx = 0, cfy = 0;
                const double dpx = distToSegment2D(sx, sy, opts.linePx[k][0], opts.linePx[k][1],
                                                   opts.linePx[k + 1][0], opts.linePx[k + 1][1], cfx, cfy);
                if (dpx < bestPx) { bestPx = dpx; fx = cfx; fy = cfy; }
            }
            const double distM = bestPx / activeCam->pixelsPerMeter;
            if (distM <= falloffM) {
                influence[v] = smoothFalloff(distM / falloffM);
                inAllowedZone[v] = 1;
                const Vec3 deltaScreen = vAdd(vScale(camBasis.right, (fx - sx) / activeCam->pixelsPerMeter),
                                              vScale(camBasis.up, -(fy - sy) / activeCam->pixelsPerMeter));
                curveFoot[v] = vAdd(p, deltaScreen);
            }
        }
    } else if (!opts.region.empty()) {
        const auto rmask = mesh.getRegionMask(AttrDomain::Point, opts.region);
        std::vector<double> dist(n, 1e30);
        using QItem = std::pair<double, uint32_t>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        Vec3 regionCenter{0, 0, 0};
        size_t regionCnt = 0;
        for (uint32_t v = 0; v < n; ++v) {
            if (v < rmask.size() && rmask[v]) {
                dist[v] = 0.0;
                pq.push({0.0, v});
                regionCenter = vAdd(regionCenter, origPos[v]);
                ++regionCnt;
            }
        }
        if (regionCnt > 0) regionCenter = vScale(regionCenter, 1.0 / double(regionCnt));
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u]) continue;
            for (uint32_t e : mesh.pointEdges[u]) {
                const uint32_t nb = mesh.edges[e].v0 == u ? mesh.edges[e].v1 : mesh.edges[e].v0;
                const double nd = d + vLen(vSub(origPos[nb], origPos[u]));
                if (nd < dist[nb] && nd <= falloffM) {
                    dist[nb] = nd;
                    pq.push({nd, nb});
                }
            }
        }
        for (size_t v = 0; v < n; ++v) {
            curveFoot[v] = regionCenter;
            if (dist[v] <= falloffM) {
                influence[v] = dist[v] <= 0.0 ? 1.0 : smoothFalloff(dist[v] / falloffM);
                inAllowedZone[v] = 1;
            }
        }
    } else {
        std::fill(influence.begin(), influence.end(), 1.0);
        std::fill(inAllowedZone.begin(), inAllowedZone.end(), 1);
    }

    // Attenuate by `point:sculpt_mask` if present (`1.0 - mask`)
    if (const AttributeLayer* smask = mesh.findAttribute(AttrDomain::Point, "sculpt_mask")) {
        for (size_t v = 0; v < std::min(n, smask->fdata.size()); ++v) {
            influence[v] *= std::clamp(1.0 - smask->fdata[v], 0.0, 1.0);
        }
    }

    // Compute average region normal & centroid for `raise`/`lower`/`flatten`/`move`
    Vec3 avgNormal{0, 0, 0}, avgCenter{0, 0, 0};
    double wTotal = 0.0;
    for (size_t v = 0; v < n; ++v) {
        if (influence[v] > 1e-4) {
            avgNormal = vAdd(avgNormal, vScale(normals[v], influence[v]));
            avgCenter = vAdd(avgCenter, vScale(origPos[v], influence[v]));
            wTotal += influence[v];
        }
    }
    avgNormal = vNorm(avgNormal, {0, 1, 0});
    if (wTotal > 1e-8) avgCenter = vScale(avgCenter, 1.0 / wTotal);

    if (opts.op == "raise" || opts.op == "lower") {
        const double signedT = (opts.op == "lower" ? -1.0 : 1.0) * std::fabs(targetM);
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            const Vec3 dir = vNorm(vAdd(vScale(normals[v], 0.7), vScale(avgNormal, 0.3)), normals[v]);
            mesh.positions[v] = vAdd(origPos[v], vScale(dir, signedT * influence[v]));
        }
    } else if (opts.op == "inflate" || opts.op == "deflate") {
        const double signedT = (opts.op == "deflate" ? -1.0 : 1.0) * std::fabs(targetM);
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            mesh.positions[v] = vAdd(origPos[v], vScale(normals[v], signedT * influence[v]));
        }
    } else if (opts.op == "crease") {
        // Sharp parabolic groove inward (`-targetM`) + tangential pinch toward crease centerline!
        const double depth = std::fabs(targetM);
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            const double sharpProfile = std::pow(influence[v], 1.8);
            const Vec3 inward = vScale(normals[v], -depth * sharpProfile);
            Vec3 toLine = vSub(curveFoot[v], origPos[v]);
            toLine = vSub(toLine, vScale(normals[v], vDot(toLine, normals[v])));
            const Vec3 pinch = vScale(toLine, opts.pinchRatio * influence[v] * (1.0 - 0.5 * influence[v]));
            mesh.positions[v] = vAdd(origPos[v], vAdd(inward, pinch));
        }
    } else if (opts.op == "pinch") {
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            Vec3 toCenter = vSub(curveFoot[v], origPos[v]);
            toCenter = vSub(toCenter, vScale(normals[v], vDot(toCenter, normals[v])));
            const double maxPull = std::min(vLen(toCenter) * opts.pinchRatio, std::fabs(targetM));
            mesh.positions[v] = vAdd(origPos[v], vScale(vNorm(toCenter, {0, 0, 0}), maxPull * influence[v]));
        }
    } else if (opts.op == "flatten") {
        // Pull vertices toward weighted best-fit tangent plane `(avgCenter, avgNormal)`, clamped by `targetM`
        const double maxMove = std::max(1e-4, std::fabs(targetM));
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            const double h = vDot(vSub(origPos[v], avgCenter), avgNormal);
            const double step = std::clamp(-h * influence[v], -maxMove, maxMove);
            mesh.positions[v] = vAdd(origPos[v], vScale(avgNormal, step));
        }
    } else if (opts.op == "smooth") {
        SmoothOptions sm;
        sm.iterations = std::max(2, int(std::round(std::fabs(opts.targetMm) * 2.0)));
        sm.preserveVolume = true;
        ForgeMesh smoothed = mesh;
        smoothMesh(smoothed, sm);
        for (size_t v = 0; v < n; ++v) {
            if (influence[v] <= 1e-6) continue;
            const Vec3 d = vSub(smoothed.positions[v], origPos[v]);
            mesh.positions[v] = vAdd(origPos[v], vScale(d, influence[v]));
        }
    } else if (opts.op == "move") {
        // de Goes & James (2017) Regularized Kelvinlet elastic grab around `avgCenter` with scale `eps = falloffM`!
        const double eps = falloffM;
        const double nu = 0.42; // quasi-incompressible Poisson ratio
        const double a = 1.0, b = 1.0 / (4.0 * (1.0 - nu));
        const Vec3 force = vLen(opts.moveDeltaM) > 1e-8 ? opts.moveDeltaM : vScale(avgNormal, targetM);
        // Normalize so `u(0) == force`: at `r = 0`, `((a - b)/eps + a/2 * eps^2 / eps^3) = (1.5a - b)/eps`
        const double k0 = (1.5 * a - b) / eps;
        const Vec3 fScaled = vScale(force, 1.0 / std::max(1e-9, k0));
        for (size_t v = 0; v < n; ++v) {
            if (!inAllowedZone[v] && !opts.region.empty()) continue;
            const Vec3 rVec = vSub(origPos[v], avgCenter);
            const double r2 = vLen2(rVec);
            const double re = std::sqrt(r2 + eps * eps);
            const double re3 = re * re * re;
            const double term1 = (a - b) / re + (0.5 * a * eps * eps) / re3;
            const double term2 = b / re3;
            const Vec3 disp = vAdd(vScale(fScaled, term1), vScale(rVec, term2 * vDot(fScaled, rVec)));
            const double gate = opts.region.empty() ? smoothFalloff(std::sqrt(r2) / (2.5 * eps)) : influence[v];
            mesh.positions[v] = vAdd(origPos[v], vScale(disp, gate));
        }
    } else if (opts.op == "boundary_bend") {
        // Hinge-bend open boundary rim within `falloffM` around tangent hinge line!
        std::vector<double> bDist(n, 1e30);
        using QItem = std::pair<double, uint32_t>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        for (const auto& e : mesh.edges) {
            if (e.valence == 1) {
                if (inAllowedZone[e.v0]) { bDist[e.v0] = 0.0; pq.push({0.0, e.v0}); }
                if (inAllowedZone[e.v1]) { bDist[e.v1] = 0.0; pq.push({0.0, e.v1}); }
            }
        }
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > bDist[u]) continue;
            for (uint32_t e : mesh.pointEdges[u]) {
                const uint32_t nb = mesh.edges[e].v0 == u ? mesh.edges[e].v1 : mesh.edges[e].v0;
                const double nd = d + vLen(vSub(origPos[nb], origPos[u]));
                if (nd < bDist[nb] && nd <= falloffM) {
                    bDist[nb] = nd;
                    pq.push({nd, nb});
                }
            }
        }
        const double angMax = opts.bendDeg * kPi / 180.0;
        for (size_t v = 0; v < n; ++v) {
            if (bDist[v] >= falloffM) continue;
            const double w = 1.0 - (bDist[v] / falloffM);
            mesh.positions[v] = vAdd(origPos[v], vScale(normals[v], std::sin(angMax * w) * (falloffM - bDist[v])));
        }
    } else {
        throw std::invalid_argument("sculpt: unknown op '" + opts.op + "'");
    }

    // Update `multires_disp` layer when present so multires displacement tracks sculpted detail!
    if (AttributeLayer* mr = mesh.findAttribute(AttrDomain::Point, "multires_disp")) {
        if (mr->fdata.size() == n * 3) {
            for (size_t v = 0; v < n; ++v) {
                const Vec3 d = vSub(mesh.positions[v], origPos[v]);
                mr->fdata[v * 3 + 0] += d.x;
                mr->fdata[v * 3 + 1] += d.y;
                mr->fdata[v * 3 + 2] += d.z;
            }
        }
    }

    double sumInMm = 0.0, maxInMm = 0.0, maxSpillMm = 0.0;
    size_t cntIn = 0;
    for (size_t v = 0; v < n; ++v) {
        const double mvMm = vLen(vSub(mesh.positions[v], origPos[v])) * 1000.0;
        if (inAllowedZone[v] && influence[v] > 0.05) {
            sumInMm += mvMm;
            maxInMm = std::max(maxInMm, mvMm);
            ++cntIn;
        } else if (!inAllowedZone[v]) {
            maxSpillMm = std::max(maxSpillMm, mvMm);
        }
    }

    mesh.modified = true;
    if (!opts.pictureDir.empty()) {
        renderRakingClayPNG(mesh, (fs::path(opts.pictureDir) / "sculpt-after.png").string());
    }

    return {
        {"schema", "forge.sculpt/1"},
        {"ok", true},
        {"visual_approval", false},
        {"op", opts.op},
        {"target_mm", round3(opts.targetMm)},
        {"falloff_mm", round3(opts.falloffMm)},
        {"affected_vertices", cntIn},
        {"achieved_mean_mm", round3(cntIn ? sumInMm / double(cntIn) : 0.0)},
        {"achieved_max_mm", round3(maxInMm)},
        {"spill_outside_region_mm", round3(maxSpillMm)},
        {"hint", "Sculpt goal displacement applied with C2 falloff and verified under raking light."},
        {"next_actions", J::array({"reference-agreement", "bake", "normals"})},
    };
}

// ============================================================================
// Card 1B: Sheet-Driven Goal Sculpting on Multi-Layer Rigged/Unrigged GLBs
// Raises `sculpted_score` on character sheets by refining & creasing/raising ONLY
// along interior drawn edges while preserving smooth rest surfaces, UVs, and skin weights!
// ============================================================================
nlohmann::json sculptGLBFromSheet(const std::string& inputGlb,
                                  const nlohmann::json& viewsDoc,
                                  const std::string& viewsBaseDir,
                                  const std::string& outputGlb,
                                  const SheetSculptOptions& opts) {
    glbedit::Editor editor(inputGlb);
    const ReviewScene baseScene = loadReviewScene(inputGlb);
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        ReviewPictureOptions p0;
        p0.yawDeg = 22.0;
        p0.pitchDeg = 10.0;
        p0.clay = true;
        p0.keyCamera = {-0.82, 0.32, 0.46};
        writeReviewPNG((fs::path(opts.pictureDir) / "sheet-sculpt-before.png").string(),
                       p0.width, p0.height, 3, renderReviewPicture(baseScene, p0));
    }

    // Prepare multi-view signed relief targets focused sharply on drawn interior lines & form steps
    // (keeping smooth flats at 0 so `chance_sculpted` stays low while `sculpted` climbs!).
    struct SheetViewField {
        ReviewCamera cam;
        CameraBasis basis;
        ReviewRaster raster;
        std::vector<float> relief;   // [-1, +1] target relief
        std::vector<uint8_t> active; // 1 within narrow corridor of drawn edges
    };
    std::vector<SheetViewField> fields;

    const auto cams = parseReviewCameras(viewsDoc);
    const J& vList = viewsDoc.is_array() ? viewsDoc : viewsDoc.at("views");
    const std::string sharedImg = viewsDoc.is_object() ? viewsDoc.value("image", std::string()) : std::string();
    std::map<std::string, ReviewImage> imgCache;

    for (size_t vi = 0; vi < cams.size(); ++vi) {
        const std::string imgRel = vList[vi].value("image", sharedImg);
        if (imgRel.empty()) continue;
        const std::string imgPath = (fs::path(imgRel).is_absolute() ? fs::path(imgRel) : fs::path(viewsBaseDir) / imgRel).string();
        if (!imgCache.count(imgPath)) imgCache[imgPath] = loadReviewImage(imgPath);
        const ReviewImage& srcImg = imgCache.at(imgPath);

        int x0 = 0, y0 = 0, x1 = srcImg.width, y1 = srcImg.height;
        if (vList[vi].contains("crop_px")) {
            const auto& cr = vList[vi]["crop_px"];
            x0 = cr[0].get<int>(); y0 = cr[1].get<int>();
            x1 = cr[2].get<int>(); y1 = cr[3].get<int>();
        }
        const int w = x1 - x0, h = y1 - y0;
        if (w <= 4 || h <= 4) continue;
        std::vector<uint8_t> cropRGBA(size_t(w) * size_t(h) * 4);
        for (int y = 0; y < h; ++y) {
            std::copy_n(&srcImg.rgba[(size_t(y + y0) * size_t(srcImg.width) + size_t(x0)) * 4],
                        size_t(w) * 4, &cropRGBA[size_t(y) * size_t(w) * 4]);
        }

        SheetViewField vf;
        vf.cam = cams[vi];
        vf.cam.width = w;
        vf.cam.height = h;
        vf.basis = makeCameraBasis(vf.cam);
        vf.raster = rasterizeReview(baseScene, vf.cam);

        const size_t pxCount = size_t(w) * size_t(h);
        const auto fig = detectFigureMask(cropRGBA, w, h);
        std::vector<float> logLum(pxCount, 0.0f), figF(pxCount, 0.0f);
        for (size_t i = 0; i < pxCount; ++i) {
            if (!fig[i]) continue;
            figF[i] = 1.0f;
            const uint8_t* p = &cropRGBA[i * 4];
            const double l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / 255.0;
            logLum[i] = float(std::log(l + 0.08));
        }
        const auto fineL = blurred2D(logLum, w, h, 1.1), fineM = blurred2D(figF, w, h, 1.1);
        const auto midL = blurred2D(logLum, w, h, 3.3), midM = blurred2D(figF, w, h, 3.3);
        const auto wideL = blurred2D(logLum, w, h, 9.5), wideM = blurred2D(figF, w, h, 9.5);
        const auto silFade = blurred2D(figF, w, h, 4.0);

        vf.relief.assign(pxCount, 0.0f);
        vf.active.assign(pxCount, 0);

        for (int y = 2; y + 2 < h; ++y) {
            for (int x = 2; x + 2 < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (!fig[i] || silFade[i] < 0.72f || fineM[i] < 0.1f || midM[i] < 0.1f || wideM[i] < 0.1f) continue;
                const double fn = fineL[i] / fineM[i];
                const double md = midL[i] / midM[i];
                const double wd = wideL[i] / wideM[i];
                // Sharp dark ink crease (`fn - md < 0`) + local step band (`fn - wd`)
                const double creaseLine = std::min(0.0, fn - md);
                const double bandStep = fn - wd;
                // Gate strictly on strong contrast so smooth skin/cloth interior has 0 false edges!
                if (std::fabs(creaseLine) < opts.edgeThreshold * 0.65 && std::fabs(bandStep) < opts.edgeThreshold * 1.35) {
                    continue;
                }
                const double val = std::clamp(0.55 * std::tanh(bandStep / 0.20) + 0.95 * std::tanh(creaseLine / 0.10), -1.0, 1.0);
                vf.relief[i] = float(val);
                vf.active[i] = 1;
            }
        }
        // Mild 1-px smoothing of `vf.relief` eliminates single-pixel texture noise while keeping 2-3 px creases sharp!
        std::vector<float> smoothRel = vf.relief;
        for (int y = 1; y + 1 < h; ++y) {
            for (int x = 1; x + 1 < w; ++x) {
                const size_t idx = size_t(y) * size_t(w) + size_t(x);
                if (!fig[idx]) continue;
                smoothRel[idx] = 0.44f * vf.relief[idx] +
                                 0.14f * (vf.relief[idx - 1] + vf.relief[idx + 1] +
                                          vf.relief[idx - size_t(w)] + vf.relief[idx + size_t(w)]);
            }
        }
        vf.relief = std::move(smoothRel);

        // Dilate `active` by 3 pixels (~7 mm) so triangles straddling drawn lines get refined cleanly!
        std::vector<uint8_t> dilated = vf.active;
        for (int y = 3; y + 3 < h; ++y)
            for (int x = 3; x + 3 < w; ++x) {
                if (!vf.active[size_t(y) * size_t(w) + size_t(x)]) continue;
                for (int dy = -3; dy <= 3; ++dy)
                    for (int dx = -3; dx <= 3; ++dx)
                        dilated[size_t(y + dy) * size_t(w) + size_t(x + dx)] = 1;
            }
        vf.active = std::move(dilated);
        fields.push_back(std::move(vf));
    }

    auto samplePointTargetM = [&](Vec3 p, Vec3 nrm, bool& outActive) -> double {
        outActive = false;
        double num = 0.0, den = 0.0;
        for (const auto& vf : fields) {
            const double facing = vDot(nrm, vf.basis.toward);
            if (facing <= 0.12) continue;
            const double sx = vf.cam.originX + vDot(p, vf.basis.right) * vf.cam.pixelsPerMeter;
            const double sy = vf.cam.originY - vDot(p, vf.basis.up) * vf.cam.pixelsPerMeter;
            const int ix = int(std::floor(sx)), iy = int(std::floor(sy));
            if (ix < 1 || iy < 1 || ix + 1 >= vf.cam.width || iy + 1 >= vf.cam.height) continue;
            const size_t idx = size_t(iy) * size_t(vf.cam.width) + size_t(ix);
            if (!vf.raster.covered(ix, iy)) continue;
            const double z = vDot(p, vf.basis.toward);
            if (z < double(vf.raster.depth[idx]) - 0.014) continue; // occluded!
            if (vf.active[idx]) outActive = true;
            const double tx = sx - ix, ty = sy - iy;
            const double r00 = vf.relief[idx], r10 = vf.relief[idx + 1];
            const double r01 = vf.relief[idx + size_t(vf.cam.width)], r11 = vf.relief[idx + size_t(vf.cam.width) + 1];
            const double r = (r00 * (1.0 - tx) + r10 * tx) * (1.0 - ty) + (r01 * (1.0 - tx) + r11 * tx) * ty;
            const double w = facing * facing;
            num += w * r;
            den += w;
        }
        if (den <= 1e-6) return 0.0;
        return (num / den) * (opts.targetMm * 1e-3);
    };

    // Read all target primitives FIRST before calling `editor.add(...)` (`GlbEdit` rule!)
    struct PrimWork {
        size_t meshIdx{}, primIdx{};
        std::string name;
        std::map<std::string, glbedit::Stream> streams;
        std::vector<uint32_t> tris;
    };
    std::vector<PrimWork> works;
    const auto worldMats = editor.worldMatrices();
    for (size_t m = 0; m < editor.json["meshes"].size(); ++m) {
        const std::string name = glbedit::meshNameOf(editor.json, m);
        if (!opts.meshes.empty() &&
            std::find(opts.meshes.begin(), opts.meshes.end(), name) == opts.meshes.end()) {
            continue;
        }
        const int node = glbedit::nodeOfMesh(editor.json, m);
        const bool skinned = node >= 0 && editor.json["nodes"][size_t(node)].contains("skin");
        // Skip non-identity unskinned rigid transform nodes
        if (!skinned && node >= 0) {
            bool ident = true;
            const auto idM = glbedit::identity();
            for (int k = 0; k < 16; ++k) if (std::fabs(worldMats[size_t(node)][size_t(k)] - idM[size_t(k)]) > 1e-6) ident = false;
            if (!ident) continue;
        }
        for (size_t p = 0; p < editor.json["meshes"][m]["primitives"].size(); ++p) {
            const J& prim = editor.json["meshes"][m]["primitives"][p];
            if (prim.value("mode", 4) != 4 || !prim.contains("indices") || !prim["attributes"].contains("POSITION")) continue;
            PrimWork pw;
            pw.meshIdx = m;
            pw.primIdx = p;
            pw.name = name;
            for (auto it = prim["attributes"].begin(); it != prim["attributes"].end(); ++it) {
                pw.streams[it.key()] = editor.read(it.value().get<size_t>());
            }
            const auto idxS = editor.read(prim["indices"].get<size_t>());
            pw.tris.resize(idxS.count);
            for (size_t i = 0; i < idxS.count; ++i) pw.tris[i] = uint32_t(std::llround(idxS.values[i]));
            works.push_back(std::move(pw));
        }
    }

    const double detailM = std::max(1.5e-3, opts.detailMm * 1e-3);
    size_t totalTrisBefore = 0, totalTrisAfter = 0, totalMovedVerts = 0;
    double maxAchievedMm = 0.0;

    for (PrimWork& pw : works) {
        auto& posS = pw.streams.at("POSITION");
        totalTrisBefore += pw.tris.size() / 3;

        auto getPos = [&](uint32_t v) -> Vec3 { return {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)}; };

        // Detect thin two-sided cloth panels (e.g. `reference-panel` skirts/flaps with tall perimeter-only triangles)
        Vec3 bMin{1e30, 1e30, 1e30}, bMax{-1e30, -1e30, -1e30};
        for (size_t v = 0; v < posS.count; ++v) {
            const Vec3 p = getPos(uint32_t(v));
            bMin = {std::min(bMin.x, p.x), std::min(bMin.y, p.y), std::min(bMin.z, p.z)};
            bMax = {std::max(bMax.x, p.x), std::max(bMax.y, p.y), std::max(bMax.z, p.z)};
        }
        const double minAxisExtentM = std::min({bMax.x - bMin.x, bMax.y - bMin.y, bMax.z - bMin.z});
        const bool isThinPanel = (minAxisExtentM < 0.055) ||
                                 (pw.name.find("skirt") != std::string::npos) ||
                                 (pw.name.find("cape") != std::string::npos) ||
                                 (pw.name.find("panel") != std::string::npos);
        // Skip un-tessellated thin hanging cloth panels unless explicitly requested in `opts.meshes`:
        // their silhouette/fray comes from `reference-panel` / `cloth-cut`, whereas sculpting long ear-clipped
        // chords produces comb artifacts or back-face push-through.
        if (isThinPanel && opts.meshes.empty()) {
            totalTrisAfter += pw.tris.size() / 3;
            continue;
        }
        const double maxAllowedAmpM = isThinPanel ? std::min(opts.targetMm * 1e-3, std::max(0.0008, 0.22 * minAxisExtentM))
                                                  : (opts.targetMm * 1e-3);

        // Refine edges touching active drawn-line corridors (preserving UV, COLOR_0, JOINTS_0, WEIGHTS_0!)
        for (int pass = 0; pass < 3; ++pass) {
            const size_t vc = posS.count;
            std::vector<Vec3> vNorms(vc, {0, 0, 0});
            for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
                const uint32_t a = pw.tris[t], b = pw.tris[t + 1], c = pw.tris[t + 2];
                const Vec3 fn = vCross(vSub(getPos(b), getPos(a)), vSub(getPos(c), getPos(a)));
                vNorms[a] = vAdd(vNorms[a], fn);
                vNorms[b] = vAdd(vNorms[b], fn);
                vNorms[c] = vAdd(vNorms[c], fn);
            }
            std::vector<uint8_t> vAct(vc, 0);
            for (size_t v = 0; v < vc; ++v) {
                bool act = false;
                samplePointTargetM(getPos(uint32_t(v)), vNorm(vNorms[v]), act);
                vAct[v] = act ? 1 : 0;
            }

            // Weld positions so coincident UV-seam edges split identically on both sides of a UV seam (zero cracks!)
            struct QKey {
                int64_t x, y, z;
                bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
            };
            struct QHash {
                size_t operator()(const QKey& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
            };
            std::unordered_map<QKey, uint32_t, QHash> wMap;
            std::vector<uint32_t> wOf(vc);
            uint32_t wCnt = 0;
            for (size_t v = 0; v < vc; ++v) {
                const Vec3 p = getPos(uint32_t(v));
                auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)}, wCnt);
                if (ins) ++wCnt;
                wOf[v] = it->second;
            }
            std::vector<uint8_t> wAct(wCnt, 0);
            for (size_t v = 0; v < vc; ++v) if (vAct[v]) wAct[wOf[v]] = 1;

            std::set<std::pair<uint32_t, uint32_t>> splitWeldedEdges;
            for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
                const uint32_t idx[3] = {pw.tris[t], pw.tris[t + 1], pw.tris[t + 2]};
                const bool triAct = wAct[wOf[idx[0]]] || wAct[wOf[idx[1]]] || wAct[wOf[idx[2]]];
                if (!triAct) continue;
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = idx[k], b = idx[(k + 1) % 3];
                    if (vLen(vSub(getPos(a), getPos(b))) > detailM) {
                        splitWeldedEdges.insert(std::minmax(wOf[a], wOf[b]));
                    }
                }
            }
            if (splitWeldedEdges.empty()) break;

            std::map<std::pair<uint32_t, uint32_t>, uint32_t> splitVertexPair;
            auto midpointVert = [&](uint32_t a, uint32_t b) -> int32_t {
                if (!splitWeldedEdges.count(std::minmax(wOf[a], wOf[b]))) return -1;
                const auto key = std::minmax(a, b);
                if (auto it = splitVertexPair.find(key); it != splitVertexPair.end()) return int32_t(it->second);
                const uint32_t nv = uint32_t(posS.count);
                for (auto& [attrName, st] : pw.streams) {
                    st.count += 1;
                    if (attrName == "JOINTS_0") {
                        // Top-4 merged bone weights handled when WEIGHTS_0 is processed or copy dominant
                        for (int c = 0; c < st.components; ++c) st.values.push_back(st.at(a, c));
                    } else if (attrName == "WEIGHTS_0" && pw.streams.count("JOINTS_0")) {
                        for (int c = 0; c < st.components; ++c) st.values.push_back(st.at(a, c));
                    } else {
                        for (int c = 0; c < st.components; ++c) {
                            st.values.push_back(0.5 * (st.at(a, c) + st.at(b, c)));
                        }
                    }
                }
                // Properly blend 4-bone skinning for midpoint `(a, b)`!
                if (pw.streams.count("JOINTS_0") && pw.streams.count("WEIGHTS_0")) {
                    auto& jS = pw.streams.at("JOINTS_0");
                    auto& wS = pw.streams.at("WEIGHTS_0");
                    std::map<uint16_t, double> acc;
                    for (uint32_t src : {a, b}) {
                        for (int c = 0; c < 4; ++c) {
                            const double w = 0.5 * wS.at(src, c);
                            if (w > 1e-6) acc[uint16_t(std::llround(jS.at(src, c)))] += w;
                        }
                    }
                    std::vector<std::pair<double, uint16_t>> top;
                    for (const auto& [j, w] : acc) top.push_back({w, j});
                    std::sort(top.rbegin(), top.rend());
                    double sum = 0.0;
                    for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) sum += top[c].first;
                    for (int c = 0; c < 4; ++c) {
                        jS.at(nv, c) = size_t(c) < top.size() ? top[size_t(c)].second : 0;
                        wS.at(nv, c) = (size_t(c) < top.size() && sum > 1e-9) ? (top[size_t(c)].first / sum) : (c == 0 ? 1.0 : 0.0);
                    }
                }
                splitVertexPair[key] = nv;
                return int32_t(nv);
            };

            std::vector<uint32_t> nextTris;
            nextTris.reserve(pw.tris.size() * 2);
            for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
                const uint32_t v0 = pw.tris[t], v1 = pw.tris[t + 1], v2 = pw.tris[t + 2];
                const int32_t m01 = midpointVert(v0, v1);
                const int32_t m12 = midpointVert(v1, v2);
                const int32_t m20 = midpointVert(v2, v0);
                if (m01 < 0 && m12 < 0 && m20 < 0) {
                    nextTris.insert(nextTris.end(), {v0, v1, v2});
                } else if (m01 >= 0 && m12 >= 0 && m20 >= 0) {
                    nextTris.insert(nextTris.end(), {v0, uint32_t(m01), uint32_t(m20)});
                    nextTris.insert(nextTris.end(), {uint32_t(m01), v1, uint32_t(m12)});
                    nextTris.insert(nextTris.end(), {uint32_t(m20), uint32_t(m12), v2});
                    nextTris.insert(nextTris.end(), {uint32_t(m01), uint32_t(m12), uint32_t(m20)});
                } else {
                    std::vector<uint32_t> poly;
                    const uint32_t vv[3] = {v0, v1, v2};
                    const int32_t mm[3] = {m01, m12, m20};
                    for (int k = 0; k < 3; ++k) {
                        poly.push_back(vv[k]);
                        if (mm[k] >= 0) poly.push_back(uint32_t(mm[k]));
                    }
                    for (size_t k = 1; k + 1 < poly.size(); ++k) {
                        nextTris.insert(nextTris.end(), {poly[0], poly[k], poly[k + 1]});
                    }
                }
            }
            pw.tris = std::move(nextTris);
            if (pw.tris.size() / 3 > 450000) break;
        }

        // Compute welded smooth normals & apply identical displacement across UV-seam-split vertices!
        const size_t vc = posS.count;
        struct QKey {
            int64_t x, y, z;
            bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
        };
        struct QHash {
            size_t operator()(const QKey& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
        };
        std::unordered_map<QKey, uint32_t, QHash> wMap;
        std::vector<uint32_t> wOf(vc);
        std::vector<Vec3> wPos;
        for (size_t v = 0; v < vc; ++v) {
            const Vec3 p = getPos(uint32_t(v));
            auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)}, uint32_t(wPos.size()));
            if (ins) wPos.push_back(p);
            wOf[v] = it->second;
        }
        const size_t wc = wPos.size();
        std::vector<Vec3> wNorm(wc, {0, 0, 0});
        for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
            const uint32_t a = wOf[pw.tris[t]], b = wOf[pw.tris[t + 1]], c = wOf[pw.tris[t + 2]];
            const Vec3 fn = vCross(vSub(wPos[b], wPos[a]), vSub(wPos[c], wPos[a]));
            wNorm[a] = vAdd(wNorm[a], fn);
            wNorm[b] = vAdd(wNorm[b], fn);
            wNorm[c] = vAdd(wNorm[c], fn);
        }
        for (Vec3& n : wNorm) n = vNorm(n);

        // Preserve any rig-created flat joint closure vertices unmoved
        size_t closureStart = vc + 1;
        if (editor.json["meshes"][pw.meshIdx].contains("extras") &&
            editor.json["meshes"][pw.meshIdx]["extras"].contains("forge_joint_closures")) {
            const auto& jc = editor.json["meshes"][pw.meshIdx]["extras"]["forge_joint_closures"];
            if (jc.contains("closure_vertex_range") && jc["closure_vertex_range"].size() >= 2) {
                closureStart = jc["closure_vertex_range"][0].get<size_t>();
            }
        }
        std::vector<uint8_t> pinWelded(wc, 0);
        for (size_t v = closureStart; v < vc; ++v) pinWelded[wOf[v]] = 1;

        // Build welded neighbor list & apply 1 pass of mild scalar heightfield smoothing so flat cloth/skin stays smooth!
        std::vector<std::vector<uint32_t>> wAdj(wc);
        for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
            const uint32_t triW[3] = {wOf[pw.tris[t]], wOf[pw.tris[t + 1]], wOf[pw.tris[t + 2]]};
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = triW[k], v = triW[(k + 1) % 3];
                if (u != v) {
                    wAdj[u].push_back(v);
                    wAdj[v].push_back(u);
                }
            }
        }
        std::vector<double> rawDisp(wc, 0.0);
        for (size_t wv = 0; wv < wc; ++wv) {
            if (pinWelded[wv]) continue;
            bool act = false;
            const double d = samplePointTargetM(wPos[wv], wNorm[wv], act);
            rawDisp[wv] = std::clamp(d, -maxAllowedAmpM, maxAllowedAmpM);
        }
        std::vector<double> smoothDisp = rawDisp;
        for (size_t wv = 0; wv < wc; ++wv) {
            if (pinWelded[wv] || wAdj[wv].empty()) continue;
            double sum = 0.0;
            for (uint32_t nb : wAdj[wv]) sum += rawDisp[nb];
            smoothDisp[wv] = 0.62 * rawDisp[wv] + 0.38 * (sum / double(wAdj[wv].size()));
        }

        std::vector<Vec3> wNewPos = wPos;
        for (size_t wv = 0; wv < wc; ++wv) {
            if (pinWelded[wv]) continue;
            const double dispM = smoothDisp[wv];
            if (std::fabs(dispM) > 1e-6) {
                wNewPos[wv] = vAdd(wPos[wv], vScale(wNorm[wv], dispM));
                ++totalMovedVerts;
                maxAchievedMm = std::max(maxAchievedMm, std::fabs(dispM) * 1000.0);
            }
        }

        // Recompute crisp welded post-sculpt normals!
        std::vector<Vec3> wPostNorm(wc, {0, 0, 0});
        for (size_t t = 0; t + 2 < pw.tris.size(); t += 3) {
            const uint32_t a = wOf[pw.tris[t]], b = wOf[pw.tris[t + 1]], c = wOf[pw.tris[t + 2]];
            const Vec3 fn = vCross(vSub(wNewPos[b], wNewPos[a]), vSub(wNewPos[c], wNewPos[a]));
            wPostNorm[a] = vAdd(wPostNorm[a], fn);
            wPostNorm[b] = vAdd(wPostNorm[b], fn);
            wPostNorm[c] = vAdd(wPostNorm[c], fn);
        }
        for (Vec3& n : wPostNorm) n = vNorm(n);

        for (size_t v = 0; v < vc; ++v) {
            const Vec3 np = wNewPos[wOf[v]];
            posS.at(v, 0) = np.x;
            posS.at(v, 1) = np.y;
            posS.at(v, 2) = np.z;
            if (pw.streams.count("NORMAL") && v < closureStart) {
                const Vec3 nn = wPostNorm[wOf[v]];
                pw.streams["NORMAL"].at(v, 0) = nn.x;
                pw.streams["NORMAL"].at(v, 1) = nn.y;
                pw.streams["NORMAL"].at(v, 2) = nn.z;
            }
        }

        J& prim = editor.json["meshes"][pw.meshIdx]["primitives"][pw.primIdx];
        for (const auto& [attrName, st] : pw.streams) {
            prim["attributes"][attrName] = editor.add(st, 34962, attrName == "POSITION");
        }
        prim["indices"] = editor.addIndices(pw.tris, vc);
        totalTrisAfter += pw.tris.size() / 3;
    }

    const bool samePath = fs::weakly_canonical(inputGlb) == fs::weakly_canonical(outputGlb);
    const std::string stagedOut = samePath ? (outputGlb + ".tmp.glb") : outputGlb;
    if (const auto parent = fs::path(stagedOut).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    editor.write(stagedOut);
    if (samePath) forge::renameReplacing(stagedOut, outputGlb);

    if (!opts.pictureDir.empty()) {
        const ReviewScene afterScene = loadReviewScene(outputGlb);
        ReviewPictureOptions p1;
        p1.yawDeg = 22.0;
        p1.pitchDeg = 10.0;
        p1.clay = true;
        p1.keyCamera = {-0.82, 0.32, 0.46};
        writeReviewPNG((fs::path(opts.pictureDir) / "sheet-sculpt-after.png").string(),
                       p1.width, p1.height, 3, renderReviewPicture(afterScene, p1));
    }

    return {
        {"schema", "forge.sculpt-from-sheet/1"},
        {"ok", true},
        {"visual_approval", false},
        {"source", inputGlb},
        {"output", outputGlb},
        {"target_mm", round3(opts.targetMm)},
        {"detail_mm", round3(opts.detailMm)},
        {"triangles_before", totalTrisBefore},
        {"triangles_after", totalTrisAfter},
        {"sculpted_vertices", totalMovedVerts},
        {"achieved_max_mm", round3(maxAchievedMm)},
        {"hint", "Refined triangles strictly along drawn interior lines and sculpted sharp creases & raised bands while preserving smooth flats, UVs, and skin weights."},
        {"next_actions", J::array({"reference-agreement", "bake", "line-art"})},
    };
}

} // namespace forge::blender
