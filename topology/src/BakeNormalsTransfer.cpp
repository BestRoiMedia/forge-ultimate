#include "forge/Portable.hpp"
#include "forge/blender/BakeNormalsTransfer.hpp"
#include "forge/Parallel.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/UVUnwrapPack.hpp"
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
Vec3 vLerp(Vec3 a, Vec3 b, double t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

uint8_t linearToSrgb8(double v) {
    v = std::clamp(v, 0.0, 1.0);
    const double s = v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    return uint8_t(std::clamp(std::lround(s * 255.0), 0L, 255L));
}

double srgb8ToLinear(uint8_t b) {
    const double s = b / 255.0;
    return s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
}

// ============================================================================
// High-Poly Scene BVH (for Selected-to-Active Baker, AO, Thickness, Transfer)
// ============================================================================
struct HighSceneHit {
    bool valid{false};
    double t{1e30};
    Vec3 point{};
    Vec3 smoothNormal{0, 1, 0};
    Vec3 faceNormal{0, 1, 0};
    std::array<float, 3> linearColor{{0.5f, 0.5f, 0.5f}};
    double curvature{0.5}; // 0 = deep crevice, 0.5 = flat, 1.0 = sharp convex ridge
    int materialId{0};
    uint32_t triIdx{0};
    std::array<double, 3> bary{{1.0, 0.0, 0.0}};
};

class HighSceneBVH {
  public:
    struct Tri {
        uint32_t i0, i1, i2;
        Vec3 p0, p1, p2;
        Vec3 n0, n1, n2;
        Vec3 faceN;
        double c0{0.5}, c1{0.5}, c2{0.5};
        int matId{0};
        int meshId{0};
        Vec3 lo, hi, centroid;
    };
    struct Node {
        Vec3 lo, hi;
        int left{-1}, right{-1};
        uint32_t start{0}, count{0};
    };

    ReviewScene scene;
    std::vector<double> vertCurvature;
    std::vector<Tri> tris;
    std::vector<uint32_t> order;
    std::vector<Node> nodes;
    Vec3 boundsLo{1e30, 1e30, 1e30}, boundsHi{-1e30, -1e30, -1e30};

    explicit HighSceneBVH(const ReviewScene& sc) : scene(sc) {
        for (const Vec3& p : scene.positions) {
            boundsLo = {std::min(boundsLo.x, p.x), std::min(boundsLo.y, p.y), std::min(boundsLo.z, p.z)};
            boundsHi = {std::max(boundsHi.x, p.x), std::max(boundsHi.y, p.y), std::max(boundsHi.z, p.z)};
        }

        // Compute welded discrete mean-curvature ("pointiness") across high-poly vertices!
        struct QKey {
            int64_t x, y, z;
            bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
        };
        struct QHash {
            size_t operator()(const QKey& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
        };
        std::unordered_map<QKey, uint32_t, QHash> wMap;
        std::vector<uint32_t> wOf(scene.positions.size());
        std::vector<Vec3> wPos, wNorm;
        for (size_t v = 0; v < scene.positions.size(); ++v) {
            const Vec3& p = scene.positions[v];
            auto [it, ins] = wMap.try_emplace({std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)}, uint32_t(wPos.size()));
            if (ins) {
                wPos.push_back(p);
                wNorm.push_back({0, 0, 0});
            }
            wOf[v] = it->second;
            if (v < scene.normals.size()) wNorm[it->second] = vAdd(wNorm[it->second], scene.normals[v]);
        }
        for (Vec3& n : wNorm) n = vNorm(n);

        std::vector<Vec3> nbSum(wPos.size(), {0, 0, 0});
        std::vector<double> nbLenSum(wPos.size(), 0.0);
        std::vector<uint32_t> nbCnt(wPos.size(), 0);
        for (size_t t = 0; t + 2 < scene.triangles.size(); t += 3) {
            const uint32_t a = wOf[scene.triangles[t]], b = wOf[scene.triangles[t + 1]], c = wOf[scene.triangles[t + 2]];
            auto addPair = [&](uint32_t u, uint32_t v) {
                if (u == v) return;
                nbSum[u] = vAdd(nbSum[u], wPos[v]);
                nbLenSum[u] += vLen(vSub(wPos[v], wPos[u]));
                nbCnt[u]++;
            };
            addPair(a, b); addPair(b, a);
            addPair(b, c); addPair(c, b);
            addPair(c, a); addPair(a, c);
        }
        std::vector<double> wCurv(wPos.size(), 0.5);
        for (size_t wv = 0; wv < wPos.size(); ++wv) {
            if (nbCnt[wv] == 0) continue;
            const Vec3 avg = vScale(nbSum[wv], 1.0 / double(nbCnt[wv]));
            const double avgEdge = std::max(1e-5, nbLenSum[wv] / double(nbCnt[wv]));
            // Convex ridge has `dot(p - avg, n) > 0` -> pointiness > 0.5
            const double convex = vDot(vSub(wPos[wv], avg), wNorm[wv]) / avgEdge;
            wCurv[wv] = std::clamp(0.5 + convex * 1.4, 0.0, 1.0);
        }
        vertCurvature.resize(scene.positions.size(), 0.5);
        for (size_t v = 0; v < scene.positions.size(); ++v) vertCurvature[v] = wCurv[wOf[v]];

        const size_t nTris = scene.triangles.size() / 3;
        tris.reserve(nTris);
        for (size_t ti = 0; ti < nTris; ++ti) {
            const uint32_t i0 = scene.triangles[ti * 3];
            const uint32_t i1 = scene.triangles[ti * 3 + 1];
            const uint32_t i2 = scene.triangles[ti * 3 + 2];
            Tri tr{};
            tr.i0 = i0; tr.i1 = i1; tr.i2 = i2;
            tr.p0 = scene.positions[i0];
            tr.p1 = scene.positions[i1];
            tr.p2 = scene.positions[i2];
            tr.faceN = vNorm(vCross(vSub(tr.p1, tr.p0), vSub(tr.p2, tr.p0)), {0, 1, 0});
            tr.n0 = i0 < scene.normals.size() ? vNorm(scene.normals[i0], tr.faceN) : tr.faceN;
            tr.n1 = i1 < scene.normals.size() ? vNorm(scene.normals[i1], tr.faceN) : tr.faceN;
            tr.n2 = i2 < scene.normals.size() ? vNorm(scene.normals[i2], tr.faceN) : tr.faceN;
            tr.c0 = vertCurvature[i0];
            tr.c1 = vertCurvature[i1];
            tr.c2 = vertCurvature[i2];
            tr.meshId = ti < scene.triangleMesh.size() ? int(scene.triangleMesh[ti]) : 0;
            tr.matId = ti < scene.triangleMaterial.size() ? std::max(0, scene.triangleMaterial[ti]) : tr.meshId;
            tr.lo = {std::min({tr.p0.x, tr.p1.x, tr.p2.x}),
                     std::min({tr.p0.y, tr.p1.y, tr.p2.y}),
                     std::min({tr.p0.z, tr.p1.z, tr.p2.z})};
            tr.hi = {std::max({tr.p0.x, tr.p1.x, tr.p2.x}),
                     std::max({tr.p0.y, tr.p1.y, tr.p2.y}),
                     std::max({tr.p0.z, tr.p1.z, tr.p2.z})};
            tr.centroid = vScale(vAdd(tr.p0, vAdd(tr.p1, tr.p2)), 1.0 / 3.0);
            tris.push_back(tr);
        }
        order.resize(tris.size());
        std::iota(order.begin(), order.end(), 0u);
        if (!tris.empty()) buildNode(0, uint32_t(tris.size()));
    }

    std::array<float, 3> sampleColor(const Tri& tr, const std::array<double, 3>& bary) const {
        const uint32_t idx[3] = {tr.i0, tr.i1, tr.i2};
        std::array<float, 3> out{{0.5f, 0.5f, 0.5f}};
        if (!scene.colors.empty() && idx[2] < scene.colors.size()) {
            for (int c = 0; c < 3; ++c) {
                out[size_t(c)] = float(bary[0] * scene.colors[idx[0]][size_t(c)] +
                                       bary[1] * scene.colors[idx[1]][size_t(c)] +
                                       bary[2] * scene.colors[idx[2]][size_t(c)]);
            }
        }
        if (tr.matId >= 0 && size_t(tr.matId) < scene.materials.size()) {
            const ReviewMaterial& mat = scene.materials[size_t(tr.matId)];
            out = {mat.factor[0], mat.factor[1], mat.factor[2]};
            if (mat.texture >= 0 && size_t(mat.texture) < scene.textures.size() && !scene.uv0.empty()) {
                const ReviewTexture& tex = scene.textures[size_t(mat.texture)];
                if (tex.width > 0 && tex.height > 0 && !tex.rgba.empty()) {
                    const auto& uvVec = (mat.texcoord == 1 && !scene.uv1.empty()) ? scene.uv1 : scene.uv0;
                    double u = bary[0] * uvVec[idx[0]][0] + bary[1] * uvVec[idx[1]][0] + bary[2] * uvVec[idx[2]][0];
                    double v = bary[0] * uvVec[idx[0]][1] + bary[1] * uvVec[idx[1]][1] + bary[2] * uvVec[idx[2]][1];
                    u -= std::floor(u);
                    v -= std::floor(v);
                    const int tx = std::clamp(int(u * tex.width), 0, tex.width - 1);
                    const int ty = std::clamp(int(v * tex.height), 0, tex.height - 1);
                    const uint8_t* p = &tex.rgba[(size_t(ty) * size_t(tex.width) + size_t(tx)) * 4];
                    out = {float(srgb8ToLinear(p[0]) * mat.factor[0]),
                           float(srgb8ToLinear(p[1]) * mat.factor[1]),
                           float(srgb8ToLinear(p[2]) * mat.factor[2])};
                }
            }
        }
        return out;
    }

    HighSceneHit castRay(Vec3 orig, Vec3 dir, double tMin, double tMax,
                         bool requireFrontFacing = false, Vec3 refNormal = {0, 1, 0}) const {
        HighSceneHit best;
        best.t = tMax;
        if (nodes.empty()) return best;
        castRec(0, orig, dir, tMin, best, requireFrontFacing, refNormal);
        return best;
    }

    bool occluded(Vec3 orig, Vec3 dir, double tMin, double tMax) const {
        if (nodes.empty()) return false;
        return occRec(0, orig, dir, tMin, tMax);
    }

    HighSceneHit closestFrontFacing(Vec3 p, Vec3 refNormal, double maxDist) const {
        HighSceneHit best;
        best.t = maxDist * maxDist;
        if (nodes.empty()) return best;
        closestRec(0, p, refNormal, best);
        if (best.valid) best.t = std::sqrt(best.t);
        return best;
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

    static bool rayHitsBox(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi, double tMin, double tMax) {
        double aMin = tMin, aMax = tMax;
        const double orig[3] = {o.x, o.y, o.z}, dir[3] = {d.x, d.y, d.z};
        const double blo[3] = {lo.x, lo.y, lo.z}, bhi[3] = {hi.x, hi.y, hi.z};
        for (int a = 0; a < 3; ++a) {
            if (std::fabs(dir[a]) < 1e-12) {
                if (orig[a] < blo[a] || orig[a] > bhi[a]) return false;
            } else {
                double t1 = (blo[a] - orig[a]) / dir[a];
                double t2 = (bhi[a] - orig[a]) / dir[a];
                if (t1 > t2) std::swap(t1, t2);
                aMin = std::max(aMin, t1);
                aMax = std::min(aMax, t2);
                if (aMin > aMax) return false;
            }
        }
        return true;
    }

    static double boxDist2(Vec3 p, Vec3 lo, Vec3 hi) {
        const double dx = p.x < lo.x ? (lo.x - p.x) : (p.x > hi.x ? (p.x - hi.x) : 0.0);
        const double dy = p.y < lo.y ? (lo.y - p.y) : (p.y > hi.y ? (p.y - hi.y) : 0.0);
        const double dz = p.z < lo.z ? (lo.z - p.z) : (p.z > hi.z ? (p.z - hi.z) : 0.0);
        return dx * dx + dy * dy + dz * dz;
    }

    void fillHit(const Tri& t, uint32_t ti, double tval, double w0, double w1, double w2, HighSceneHit& out) const {
        out.valid = true;
        out.t = tval;
        out.triIdx = ti;
        out.bary = {w0, w1, w2};
        out.point = vAdd(vScale(t.p0, w0), vAdd(vScale(t.p1, w1), vScale(t.p2, w2)));
        out.faceNormal = t.faceN;
        out.smoothNormal = vNorm(vAdd(vScale(t.n0, w0), vAdd(vScale(t.n1, w1), vScale(t.n2, w2))), t.faceN);
        out.curvature = w0 * t.c0 + w1 * t.c1 + w2 * t.c2;
        out.materialId = t.matId + t.meshId * 17;
        out.linearColor = sampleColor(t, out.bary);
    }

    void castRec(int ni, Vec3 o, Vec3 d, double tMin, HighSceneHit& best, bool reqFront, Vec3 refN) const {
        const Node& nd = nodes[size_t(ni)];
        if (!rayHitsBox(o, d, nd.lo, nd.hi, tMin, best.t)) return;
        if (nd.count > 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const Tri& tr = tris[ti];
                if (reqFront && vDot(tr.faceN, refN) < -0.18) continue;
                const Vec3 e1 = vSub(tr.p1, tr.p0), e2 = vSub(tr.p2, tr.p0);
                const Vec3 h = vCross(d, e2);
                const double a = vDot(e1, h);
                if (std::fabs(a) < 1e-13) continue;
                const double f = 1.0 / a;
                const Vec3 s = vSub(o, tr.p0);
                const double u = f * vDot(s, h);
                if (u < -1e-6 || u > 1.0 + 1e-6) continue;
                const Vec3 q = vCross(s, e1);
                const double v = f * vDot(d, q);
                if (v < -1e-6 || u + v > 1.0 + 1e-6) continue;
                const double tval = f * vDot(e2, q);
                if (tval >= tMin && tval < best.t) {
                    fillHit(tr, ti, tval, 1.0 - u - v, u, v, best);
                }
            }
            return;
        }
        castRec(nd.left, o, d, tMin, best, reqFront, refN);
        castRec(nd.right, o, d, tMin, best, reqFront, refN);
    }

    bool occRec(int ni, Vec3 o, Vec3 d, double tMin, double tMax) const {
        const Node& nd = nodes[size_t(ni)];
        if (!rayHitsBox(o, d, nd.lo, nd.hi, tMin, tMax)) return false;
        if (nd.count > 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const Tri& tr = tris[order[i]];
                const Vec3 e1 = vSub(tr.p1, tr.p0), e2 = vSub(tr.p2, tr.p0);
                const Vec3 h = vCross(d, e2);
                const double a = vDot(e1, h);
                if (std::fabs(a) < 1e-13) continue;
                const double f = 1.0 / a;
                const Vec3 s = vSub(o, tr.p0);
                const double u = f * vDot(s, h);
                if (u < 0.0 || u > 1.0) continue;
                const Vec3 q = vCross(s, e1);
                const double v = f * vDot(d, q);
                if (v < 0.0 || u + v > 1.0) continue;
                const double tval = f * vDot(e2, q);
                if (tval >= tMin && tval <= tMax) return true;
            }
            return false;
        }
        return occRec(nd.left, o, d, tMin, tMax) || occRec(nd.right, o, d, tMin, tMax);
    }

    void closestRec(int ni, Vec3 p, Vec3 refN, HighSceneHit& best) const {
        const Node& nd = nodes[size_t(ni)];
        if (boxDist2(p, nd.lo, nd.hi) >= best.t) return;
        if (nd.count > 0) {
            for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
                const uint32_t ti = order[i];
                const Tri& tr = tris[ti];
                if (vDot(tr.faceN, refN) < -0.25) continue;
                // Closest point on triangle
                const Vec3 ab = vSub(tr.p1, tr.p0), ac = vSub(tr.p2, tr.p0), ap = vSub(p, tr.p0);
                const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
                double w0 = 1.0, w1 = 0.0, w2 = 0.0;
                if (!(d1 <= 0.0 && d2 <= 0.0)) {
                    const Vec3 bp = vSub(p, tr.p1);
                    const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
                    if (d3 >= 0.0 && d4 <= d3) { w0 = 0.0; w1 = 1.0; w2 = 0.0; }
                    else {
                        const double vc = d1 * d4 - d3 * d2;
                        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                            w1 = d1 / std::max(1e-18, d1 - d3); w0 = 1.0 - w1; w2 = 0.0;
                        } else {
                            const Vec3 cp = vSub(p, tr.p2);
                            const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
                            if (d6 >= 0.0 && d5 <= d6) { w0 = 0.0; w1 = 0.0; w2 = 1.0; }
                            else {
                                const double vb = d5 * d2 - d1 * d6;
                                if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                                    w2 = d2 / std::max(1e-18, d2 - d6); w0 = 1.0 - w2; w1 = 0.0;
                                } else {
                                    const double va = d3 * d6 - d5 * d4;
                                    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
                                        w2 = (d4 - d3) / std::max(1e-18, (d4 - d3) + (d5 - d6)); w1 = 1.0 - w2; w0 = 0.0;
                                    } else {
                                        const double denom = 1.0 / std::max(1e-18, va + vb + vc);
                                        w1 = vb * denom; w2 = vc * denom; w0 = 1.0 - w1 - w2;
                                    }
                                }
                            }
                        }
                    }
                }
                const Vec3 cp = vAdd(vScale(tr.p0, w0), vAdd(vScale(tr.p1, w1), vScale(tr.p2, w2)));
                const double d2Val = vLen2(vSub(p, cp));
                if (d2Val < best.t) {
                    fillHit(tr, ti, d2Val, w0, w1, w2, best);
                }
            }
            return;
        }
        const double dl = boxDist2(p, nodes[size_t(nd.left)].lo, nodes[size_t(nd.left)].hi);
        const double dr = boxDist2(p, nodes[size_t(nd.right)].lo, nodes[size_t(nd.right)].hi);
        if (dl <= dr) { closestRec(nd.left, p, refN, best); closestRec(nd.right, p, refN, best); }
        else { closestRec(nd.right, p, refN, best); closestRec(nd.left, p, refN, best); }
    }
};

// Fibonacci cosine-weighted hemisphere sample in world space around `N`
Vec3 cosineHemisphereDir(Vec3 N, int idx, int total, uint32_t hashSeed) {
    const double u1 = (double(idx) + 0.5) / double(std::max(1, total));
    const double phi = 2.0 * kPi * std::fmod(double(idx) * 0.61803398875 + double(hashSeed & 1023u) / 1024.0, 1.0);
    const double r = std::sqrt(u1);
    const double z = std::sqrt(std::max(0.0, 1.0 - u1));
    const Vec3 up = std::fabs(N.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    const Vec3 T = vNorm(vCross(up, N));
    const Vec3 B = vCross(N, T);
    return vNorm(vAdd(vScale(T, r * std::cos(phi)), vAdd(vScale(B, r * std::sin(phi)), vScale(N, z))));
}

void dilateMapRGB(std::vector<uint8_t>& img, std::vector<uint8_t>& mask, int res, int passes) {
    for (int p = 0; p < passes; ++p) {
        std::vector<uint8_t> nextMask = mask;
        std::vector<uint8_t> nextImg = img;
        for (int y = 0; y < res; ++y) {
            for (int x = 0; x < res; ++x) {
                const size_t i = size_t(y) * size_t(res) + size_t(x);
                if (mask[i]) continue;
                int rSum = 0, gSum = 0, bSum = 0, cnt = 0;
                const int nb[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (const auto& d : nb) {
                    const int nx = x + d[0], ny = y + d[1];
                    if (nx < 0 || ny < 0 || nx >= res || ny >= res) continue;
                    const size_t ni = size_t(ny) * size_t(res) + size_t(nx);
                    if (mask[ni]) {
                        rSum += img[ni * 3 + 0];
                        gSum += img[ni * 3 + 1];
                        bSum += img[ni * 3 + 2];
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    nextImg[i * 3 + 0] = uint8_t(rSum / cnt);
                    nextImg[i * 3 + 1] = uint8_t(gSum / cnt);
                    nextImg[i * 3 + 2] = uint8_t(bSum / cnt);
                    nextMask[i] = 1;
                }
            }
        }
        img.swap(nextImg);
        mask.swap(nextMask);
    }
}

// ============================================================================
// Felzenszwalb & Huttenlocher (2012) Exact O(WH) 2D Euclidean Distance Transform
// ============================================================================
std::vector<float> exactEDT2D(const std::vector<uint8_t>& binaryOn, int w, int h) {
    constexpr float kInf = 1e20f;
    std::vector<float> d(size_t(w) * size_t(h), kInf);
    for (size_t i = 0; i < d.size(); ++i) if (binaryOn[i]) d[i] = 0.0f;

    auto edt1D = [](const std::vector<float>& f, int n, std::vector<float>& out) {
        std::vector<int> v(size_t(n), 0);
        std::vector<float> z(size_t(n + 1), 0.0f);
        int k = 0;
        v[0] = 0;
        z[0] = -1e20f;
        z[1] = +1e20f;
        for (int q = 1; q < n; ++q) {
            float s = 0.0f;
            while (k >= 0) {
                const int vk = v[size_t(k)];
                s = ((f[size_t(q)] + float(q * q)) - (f[size_t(vk)] + float(vk * vk))) / float(2 * (q - vk));
                if (s > z[size_t(k)]) break;
                --k;
            }
            ++k;
            v[size_t(k)] = q;
            z[size_t(k)] = s;
            z[size_t(k + 1)] = +1e20f;
        }
        k = 0;
        for (int q = 0; q < n; ++q) {
            while (z[size_t(k + 1)] < float(q)) ++k;
            const int vk = v[size_t(k)];
            const float diff = float(q - vk);
            out[size_t(q)] = diff * diff + f[size_t(vk)];
        }
    };

    std::vector<float> colIn(static_cast<size_t>(h)), colOut(static_cast<size_t>(h));
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) colIn[size_t(y)] = d[size_t(y) * size_t(w) + size_t(x)];
        edt1D(colIn, h, colOut);
        for (int y = 0; y < h; ++y) d[size_t(y) * size_t(w) + size_t(x)] = colOut[size_t(y)];
    }
    std::vector<float> rowIn(static_cast<size_t>(w)), rowOut(static_cast<size_t>(w));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) rowIn[size_t(x)] = d[size_t(y) * size_t(w) + size_t(x)];
        edt1D(rowIn, w, rowOut);
        for (int x = 0; x < w; ++x) d[size_t(y) * size_t(w) + size_t(x)] = std::sqrt(std::max(0.0f, rowOut[size_t(x)]));
    }
    return d;
}

} // namespace

// ============================================================================
// Card 4: Selected-to-Active Cage & Ray-Cast Baker (NO 60° Normal Cap!)
// ============================================================================
nlohmann::json bakeMapsSelectedToActive(const std::string& lowGlb,
                                        const std::string& outputGlb,
                                        const BakeSuiteOptions& opts) {
    if (opts.highGlb.empty()) {
        throw std::invalid_argument("bake: --high HIGH.glb is required");
    }
    const ReviewScene highScene = loadReviewScene(opts.highGlb);
    const HighSceneBVH highBVH(highScene);
    if (highBVH.tris.empty()) {
        throw std::invalid_argument("bake: high-poly model has no triangles: " + opts.highGlb);
    }

    // Load low-poly scene via `ForgeScene`; auto-unwrap with SLIM if target layer lacks UVs!
    ForgeScene lowScene = ForgeScene::loadGLB(lowGlb);
    if (lowScene.layers.empty()) {
        throw std::invalid_argument("bake: low-poly model has no mesh primitives: " + lowGlb);
    }
    size_t targetLayerIdx = 0;
    size_t bestFaces = 0;
    for (size_t li = 0; li < lowScene.layers.size(); ++li) {
        const auto& l = lowScene.layers[li];
        if (!opts.meshName.empty() && l.name == opts.meshName) {
            targetLayerIdx = li;
            break;
        }
        if (opts.meshName.empty() && (l.name == "body" || l.mesh.numFaces() > bestFaces)) {
            if (l.name == "body") bestFaces = 1000000000;
            else bestFaces = l.mesh.numFaces();
            targetLayerIdx = li;
        }
    }

    ForgeMesh& lowMesh = lowScene.layers[targetLayerIdx].mesh;
    lowMesh.buildTopology();
    if (!lowMesh.hasAttribute(AttrDomain::Point, "uv")) {
        UVUnwrapOptions uw;
        uw.method = "slim";
        uw.slimIterations = 6;
        unwrapForgeMesh(lowMesh, uw);
    }
    const std::string stagedLowPath = outputGlb + ".low_uv_staged.glb";
    if (const auto parent = fs::path(stagedLowPath).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    lowScene.saveGLB(stagedLowPath);

    glbedit::Editor editor(stagedLowPath);
    const size_t gltfMeshIdx = size_t(lowScene.layers[targetLayerIdx].meshIndex);
    const size_t gltfPrimIdx = size_t(lowScene.layers[targetLayerIdx].primitiveIndex);
    J& prim = editor.json["meshes"][gltfMeshIdx]["primitives"][gltfPrimIdx];

    const auto posS = editor.read(prim["attributes"]["POSITION"].get<size_t>());
    const auto uvS = editor.read(prim["attributes"]["TEXCOORD_0"].get<size_t>());
    const auto idxS = editor.read(prim["indices"].get<size_t>());
    const size_t nv = posS.count;
    std::vector<Vec3> lowPos(nv);
    std::vector<std::array<double, 2>> lowUV(nv);
    for (size_t v = 0; v < nv; ++v) {
        lowPos[v] = {posS.at(v, 0), posS.at(v, 1), posS.at(v, 2)};
        lowUV[v] = {uvS.at(v, 0), uvS.at(v, 1)};
    }
    std::vector<uint32_t> lowTris(idxS.count);
    for (size_t i = 0; i < idxS.count; ++i) lowTris[i] = uint32_t(std::llround(idxS.values[i]));

    // Compute smooth low-poly shading normals `lowN` AND welded smooth cage normals `cageN`!
    std::vector<Vec3> lowN(nv, {0, 0, 0});
    if (prim["attributes"].contains("NORMAL")) {
        const auto nrmS = editor.read(prim["attributes"]["NORMAL"].get<size_t>());
        for (size_t v = 0; v < std::min(nv, nrmS.count); ++v)
            lowN[v] = vNorm({nrmS.at(v, 0), nrmS.at(v, 1), nrmS.at(v, 2)});
    } else {
        for (size_t t = 0; t + 2 < lowTris.size(); t += 3) {
            const uint32_t a = lowTris[t], b = lowTris[t + 1], c = lowTris[t + 2];
            const Vec3 fn = vCross(vSub(lowPos[b], lowPos[a]), vSub(lowPos[c], lowPos[a]));
            lowN[a] = vAdd(lowN[a], fn); lowN[b] = vAdd(lowN[b], fn); lowN[c] = vAdd(lowN[c], fn);
        }
        for (Vec3& n : lowN) n = vNorm(n);
    }

    // MikkT tangent frame `(T, B, N)` on `lowPos` + `lowUV`
    std::vector<Vec3> tan1(nv, {0, 0, 0}), tan2(nv, {0, 0, 0});
    for (size_t t = 0; t + 2 < lowTris.size(); t += 3) {
        const uint32_t i0 = lowTris[t], i1 = lowTris[t + 1], i2 = lowTris[t + 2];
        const Vec3 dp1 = vSub(lowPos[i1], lowPos[i0]), dp2 = vSub(lowPos[i2], lowPos[i0]);
        const double du1 = lowUV[i1][0] - lowUV[i0][0], dv1 = lowUV[i1][1] - lowUV[i0][1];
        const double du2 = lowUV[i2][0] - lowUV[i0][0], dv2 = lowUV[i2][1] - lowUV[i0][1];
        const double det = du1 * dv2 - du2 * dv1;
        if (std::fabs(det) < 1e-14) continue;
        const double r = 1.0 / det;
        const Vec3 sdir = vScale(vSub(vScale(dp1, dv2), vScale(dp2, dv1)), r);
        const Vec3 tdir = vScale(vSub(vScale(dp2, du1), vScale(dp1, du2)), r);
        for (uint32_t iv : {i0, i1, i2}) {
            tan1[iv] = vAdd(tan1[iv], sdir);
            tan2[iv] = vAdd(tan2[iv], tdir);
        }
    }
    std::vector<std::array<float, 4>> mikkTan(nv);
    for (size_t v = 0; v < nv; ++v) {
        const Vec3 n = lowN[v];
        Vec3 t = vSub(tan1[v], vScale(n, vDot(n, tan1[v])));
        if (vLen2(t) < 1e-16) {
            t = std::fabs(n.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
            t = vSub(t, vScale(n, vDot(n, t)));
        }
        t = vNorm(t, {1, 0, 0});
        const float hand = vDot(vCross(n, t), tan2[v]) < 0.0 ? -1.0f : 1.0f;
        mikkTan[v] = {float(t.x), float(t.y), float(t.z), hand};
    }

    // Build welded smooth cage (or load explicit `opts.cageGlb`) with self-penetration guard!
    std::vector<Vec3> cagePos(nv), cageRayDir(nv);
    size_t cagePenetrations = 0;
    const double cageExtM = std::max(1e-3, opts.cageExtrudeMm * 1e-3);
    const double maxRayM = std::max(cageExtM * 2.0, opts.maxRayDistMm * 1e-3);

    if (!opts.cageGlb.empty()) {
        const ForgeScene csc = ForgeScene::loadGLB(opts.cageGlb);
        const ForgeMesh cm = csc.mergedMesh();
        if (cm.numPoints() == nv) {
            for (size_t v = 0; v < nv; ++v) {
                cagePos[v] = cm.positions[v];
                cageRayDir[v] = vNorm(vSub(lowPos[v], cagePos[v]), vScale(lowN[v], -1.0));
            }
        } else {
            throw std::invalid_argument("bake: explicit --cage must match low-poly vertex count");
        }
    } else {
        struct QKey {
            int64_t x, y, z;
            bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
        };
        struct QHash {
            size_t operator()(const QKey& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
        };
        std::unordered_map<QKey, uint32_t, QHash> wMap;
        std::vector<uint32_t> wOf(nv);
        std::vector<Vec3> wSumN;
        for (size_t v = 0; v < nv; ++v) {
            auto [it, ins] = wMap.try_emplace({std::llround(lowPos[v].x * 2e5), std::llround(lowPos[v].y * 2e5), std::llround(lowPos[v].z * 2e5)},
                                              uint32_t(wSumN.size()));
            if (ins) wSumN.push_back({0, 0, 0});
            wOf[v] = it->second;
            wSumN[it->second] = vAdd(wSumN[it->second], lowN[v]);
        }
        for (Vec3& wn : wSumN) wn = vNorm(wn);
        for (size_t v = 0; v < nv; ++v) {
            const Vec3 cn = wSumN[wOf[v]];
            double ext = cageExtM;
            // Clamp cage extrusion locally if an opposite surface sits closer than `1.2 * cageExtM`!
            const auto oppHit = highBVH.castRay(lowPos[v], cn, 1.5e-3, cageExtM * 1.25);
            if (oppHit.valid && vDot(oppHit.faceNormal, cn) < -0.25) {
                ext = std::max(0.5e-3, 0.45 * oppHit.t);
                ++cagePenetrations;
            }
            cagePos[v] = vAdd(lowPos[v], vScale(cn, ext));
            cageRayDir[v] = vScale(cn, -1.0);
        }
    }

    const int res = std::clamp(opts.resolution, 64, 4096);
    const size_t nTexels = size_t(res) * size_t(res);
    auto wantMap = [&](const std::string& m) {
        return std::find(opts.maps.begin(), opts.maps.end(), m) != opts.maps.end() ||
               std::find(opts.maps.begin(), opts.maps.end(), "all") != opts.maps.end();
    };
    const bool doNormal = wantMap("normal");
    const bool doAO = wantMap("ao");
    const bool doCurv = wantMap("curvature");
    const bool doThick = wantMap("thickness");
    const bool doPos = wantMap("position");
    const bool doHeight = wantMap("height");
    const bool doMatId = wantMap("material_id");
    const bool doColor = wantMap("color");

    std::vector<uint8_t> mapNormal(nTexels * 3, 128);
    for (size_t i = 0; i < nTexels; ++i) { mapNormal[i * 3 + 0] = 128; mapNormal[i * 3 + 1] = 128; mapNormal[i * 3 + 2] = 255; }
    std::vector<uint8_t> mapAO(nTexels * 3, 255);
    std::vector<uint8_t> mapCurv(nTexels * 3, 128);
    std::vector<uint8_t> mapThick(nTexels * 3, 255);
    std::vector<uint8_t> mapPos(nTexels * 3, 0);
    std::vector<uint8_t> mapHeight(nTexels * 3, 128);
    std::vector<uint8_t> mapMatId(nTexels * 3, 0);
    std::vector<uint8_t> mapColor(nTexels * 3, 180);
    std::vector<uint8_t> written(nTexels, 0);
    std::vector<Vec3> bakedWorldNormal(nTexels, {0, 1, 0});

    const Vec3 aabbSpan = {
        std::max(1e-5, highBVH.boundsHi.x - highBVH.boundsLo.x),
        std::max(1e-5, highBVH.boundsHi.y - highBVH.boundsLo.y),
        std::max(1e-5, highBVH.boundsHi.z - highBVH.boundsLo.z),
    };
    const double maxDiag = vLen(aabbSpan);
    const double aoMaxDist = std::max(0.02, 0.12 * maxDiag);
    const double thickMaxDist = std::max(0.02, 0.30 * maxDiag);

    size_t totalInsideTexels = 0, rayMissTexels = 0, steepOver60Texels = 0;
    double maxNormalTiltDeg = 0.0;
    // Pass 1 (serial, cheap): which triangle owns each texel (first writer wins, as before).
    struct TexJob {
        uint32_t t;
        double wa, wb, wc;
        int x, y;
    };
    std::vector<TexJob> jobs;

    // Exclude internal rig joint-closure cap vertices (`forge_joint_closures`) whose placeholder UVs span `[0,1]`!
    size_t closureStart = nv + 1;
    if (editor.json["meshes"][gltfMeshIdx].contains("extras") &&
        editor.json["meshes"][gltfMeshIdx]["extras"].contains("forge_joint_closures")) {
        const auto& jc = editor.json["meshes"][gltfMeshIdx]["extras"]["forge_joint_closures"];
        if (jc.contains("closure_vertex_range") && jc["closure_vertex_range"].size() >= 2) {
            closureStart = jc["closure_vertex_range"][0].get<size_t>();
        }
    }

    for (size_t t = 0; t + 2 < lowTris.size(); t += 3) {
        const uint32_t i0 = lowTris[t], i1 = lowTris[t + 1], i2 = lowTris[t + 2];
        if (i0 >= closureStart || i1 >= closureStart || i2 >= closureStart) continue;
        double u0 = lowUV[i0][0], v0 = lowUV[i0][1];
        double u1 = lowUV[i1][0], v1 = lowUV[i1][1];
        double u2 = lowUV[i2][0], v2 = lowUV[i2][1];
        // Wrap UDIM tile into [0, 1]
        const double tileU = std::floor((u0 + u1 + u2) / 3.0);
        const double tileV = std::floor((v0 + v1 + v2) / 3.0);
        u0 -= tileU; u1 -= tileU; u2 -= tileU;
        v0 -= tileV; v1 -= tileV; v2 -= tileV;
        // Guard against stray un-unwrapped cap/seam triangles spanning >45% of the UV atlas in a single face
        const double uvSpan = std::max(std::max({u0, u1, u2}) - std::min({u0, u1, u2}),
                                       std::max({v0, v1, v2}) - std::min({v0, v1, v2}));
        if (uvSpan > 0.45 && lowTris.size() > 300) continue;

        const double ax = u0 * res, ay = v0 * res;
        const double bx = u1 * res, by = v1 * res;
        const double cx = u2 * res, cy = v2 * res;
        const double area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (std::fabs(area2) < 1e-9) continue;

        const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx}))));
        const int x1 = std::min(res - 1, int(std::ceil(std::max({ax, bx, cx}))));
        const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy}))));
        const int y1 = std::min(res - 1, int(std::ceil(std::max({ay, by, cy}))));

        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const double px = x + 0.5, py = y + 0.5;
                double wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area2;
                double wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area2;
                double wc = 1.0 - wa - wb;
                if (wa < -1e-5 || wb < -1e-5 || wc < -1e-5) continue;
                wa = std::max(0.0, wa); wb = std::max(0.0, wb); wc = std::max(0.0, wc);
                const double wSum = std::max(1e-12, wa + wb + wc);
                wa /= wSum; wb /= wSum; wc /= wSum;

                const size_t texel = size_t(y) * size_t(res) + size_t(x);
                if (written[texel]) continue;
                written[texel] = 1;
                ++totalInsideTexels;
                jobs.push_back({uint32_t(t), wa, wb, wc, x, y});
            }
        }
    }

    // Pass 2 (parallel): every texel casts its own rays and writes only its own map slots.
    {
        std::vector<size_t> missC(jobs.size(), 0), steepC(jobs.size(), 0);
        std::vector<double> tiltC(jobs.size(), 0.0);
        parallelFor(jobs.size(), [&](size_t ji) {
            const TexJob& job = jobs[ji];
            const size_t t = job.t;
            const uint32_t i0 = lowTris[t], i1 = lowTris[t + 1], i2 = lowTris[t + 2];
            const double wa = job.wa, wb = job.wb, wc = job.wc;
            const int x = job.x, y = job.y;
            const size_t texel = size_t(y) * size_t(res) + size_t(x);
            size_t& rayMissTexels = missC[ji];
            size_t& steepOver60Texels = steepC[ji];
            double& maxNormalTiltDeg = tiltC[ji];
            [&]() {

                const Vec3 pLow = vAdd(vScale(lowPos[i0], wa), vAdd(vScale(lowPos[i1], wb), vScale(lowPos[i2], wc)));
                const Vec3 nLow = vNorm(vAdd(vScale(lowN[i0], wa), vAdd(vScale(lowN[i1], wb), vScale(lowN[i2], wc))));
                const Vec3 pCage = vAdd(vScale(cagePos[i0], wa), vAdd(vScale(cagePos[i1], wb), vScale(cagePos[i2], wc)));
                const Vec3 dRay = vNorm(vAdd(vScale(cageRayDir[i0], wa), vAdd(vScale(cageRayDir[i1], wb), vScale(cageRayDir[i2], wc))),
                                        vScale(nLow, -1.0));

                // 1. Cast cage ray inward along `dRay`; fallback to outward ray from `pLow`, then closest front-facing BVH!
                HighSceneHit hit = highBVH.castRay(pCage, dRay, 0.0, maxRayM, true, nLow);
                if (!hit.valid) {
                    hit = highBVH.castRay(vSub(pLow, vScale(nLow, 0.5 * cageExtM)), nLow, 0.0, maxRayM, true, nLow);
                }
                if (!hit.valid) {
                    hit = highBVH.closestFrontFacing(pLow, nLow, maxRayM);
                }
                if (!hit.valid) {
                    ++rayMissTexels;
                    bakedWorldNormal[texel] = nLow;
                    return;
                }

                const Vec3 hN = hit.smoothNormal;
                bakedWorldNormal[texel] = hN;

                if (doNormal) {
                    Vec3 T{
                        wa * mikkTan[i0][0] + wb * mikkTan[i1][0] + wc * mikkTan[i2][0],
                        wa * mikkTan[i0][1] + wb * mikkTan[i1][1] + wc * mikkTan[i2][1],
                        wa * mikkTan[i0][2] + wb * mikkTan[i1][2] + wc * mikkTan[i2][2],
                    };
                    T = vNorm(vSub(T, vScale(nLow, vDot(T, nLow))), {1, 0, 0});
                    const double hand = (wa * mikkTan[i0][3] + wb * mikkTan[i1][3] + wc * mikkTan[i2][3]) < 0.0 ? -1.0 : 1.0;
                    const Vec3 B = vScale(vCross(nLow, T), hand);

                    // NO 60-DEGREE CAP! Full tangent-space hemisphere up to 89.4 degrees (`z >= 0.01`)!
                    const double cosTilt = std::clamp(vDot(hN, nLow), -1.0, 1.0);
                    const double tiltDeg = std::acos(std::max(0.0, cosTilt)) * 180.0 / kPi;
                    maxNormalTiltDeg = std::max(maxNormalTiltDeg, tiltDeg);
                    if (tiltDeg > 60.0) ++steepOver60Texels;

                    const Vec3 local = vNorm({vDot(hN, T), vDot(hN, B), std::max(0.01, cosTilt)}, {0, 0, 1});
                    mapNormal[texel * 3 + 0] = uint8_t(std::clamp(std::lround((local.x * 0.5 + 0.5) * 255.0), 0L, 255L));
                    mapNormal[texel * 3 + 1] = uint8_t(std::clamp(std::lround((local.y * 0.5 + 0.5) * 255.0), 0L, 255L));
                    mapNormal[texel * 3 + 2] = uint8_t(std::clamp(std::lround((local.z * 0.5 + 0.5) * 255.0), 0L, 255L));
                }

                if (doAO) {
                    const uint32_t seed = uint32_t(x * 73856093u ^ y * 19349663u);
                    const int ns = std::max(4, opts.aoSamples);
                    int unoccluded = 0;
                    const Vec3 origin = vAdd(hit.point, vScale(hit.faceNormal, 2e-4));
                    for (int s = 0; s < ns; ++s) {
                        const Vec3 dir = cosineHemisphereDir(hN, s, ns, seed);
                        if (!highBVH.occluded(origin, dir, 2e-4, aoMaxDist)) ++unoccluded;
                    }
                    const uint8_t aoByte = uint8_t(std::lround((double(unoccluded) / double(ns)) * 255.0));
                    mapAO[texel * 3 + 0] = mapAO[texel * 3 + 1] = mapAO[texel * 3 + 2] = aoByte;
                }

                if (doCurv) {
                    const uint8_t cByte = uint8_t(std::clamp(std::lround(hit.curvature * 255.0), 0L, 255L));
                    mapCurv[texel * 3 + 0] = mapCurv[texel * 3 + 1] = mapCurv[texel * 3 + 2] = cByte;
                }

                if (doThick) {
                    const Vec3 inOrig = vSub(hit.point, vScale(hit.faceNormal, 3e-4));
                    const auto inHit = highBVH.castRay(inOrig, vScale(hN, -1.0), 3e-4, thickMaxDist);
                    const double normThick = inHit.valid ? std::clamp(inHit.t / thickMaxDist, 0.0, 1.0) : 1.0;
                    const uint8_t tByte = uint8_t(std::lround(normThick * 255.0));
                    mapThick[texel * 3 + 0] = mapThick[texel * 3 + 1] = mapThick[texel * 3 + 2] = tByte;
                }

                if (doPos) {
                    mapPos[texel * 3 + 0] = uint8_t(std::clamp(std::lround(((hit.point.x - highBVH.boundsLo.x) / aabbSpan.x) * 255.0), 0L, 255L));
                    mapPos[texel * 3 + 1] = uint8_t(std::clamp(std::lround(((hit.point.y - highBVH.boundsLo.y) / aabbSpan.y) * 255.0), 0L, 255L));
                    mapPos[texel * 3 + 2] = uint8_t(std::clamp(std::lround(((hit.point.z - highBVH.boundsLo.z) / aabbSpan.z) * 255.0), 0L, 255L));
                }

                if (doHeight) {
                    const double signedH = vDot(vSub(hit.point, pLow), nLow);
                    const double normH = std::clamp(0.5 + 0.5 * (signedH / cageExtM), 0.0, 1.0);
                    const uint8_t hByte = uint8_t(std::lround(normH * 255.0));
                    mapHeight[texel * 3 + 0] = mapHeight[texel * 3 + 1] = mapHeight[texel * 3 + 2] = hByte;
                }

                if (doMatId) {
                    const uint32_t h = uint32_t(hit.materialId + 1) * 2654435761u;
                    mapMatId[texel * 3 + 0] = uint8_t(60 + ((h >> 16) & 195u));
                    mapMatId[texel * 3 + 1] = uint8_t(60 + ((h >> 8) & 195u));
                    mapMatId[texel * 3 + 2] = uint8_t(60 + (h & 195u));
                }

                if (doColor) {
                    mapColor[texel * 3 + 0] = linearToSrgb8(hit.linearColor[0]);
                    mapColor[texel * 3 + 1] = linearToSrgb8(hit.linearColor[1]);
                    mapColor[texel * 3 + 2] = linearToSrgb8(hit.linearColor[2]);
                }
            }();
        }, 64);
        for (size_t ji = 0; ji < jobs.size(); ++ji) {
            rayMissTexels += missC[ji];
            steepOver60Texels += steepC[ji];
            maxNormalTiltDeg = std::max(maxNormalTiltDeg, tiltC[ji]);
        }
    }

    // Check world-normal seam continuity across shared 3D edges that split in UV space!
    double seamAngleSum = 0.0;
    size_t seamCheckCount = 0;
    {
        struct QKey {
            int64_t x, y, z;
            bool operator<(const QKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
        };
        std::map<std::pair<QKey, QKey>, std::pair<double, double>> firstSeamMid;
        for (size_t t = 0; t + 2 < lowTris.size(); t += 3) {
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = lowTris[t + size_t(k)], b = lowTris[t + size_t((k + 1) % 3)];
                const QKey qa{std::llround(lowPos[a].x * 2e5), std::llround(lowPos[a].y * 2e5), std::llround(lowPos[a].z * 2e5)};
                const QKey qb{std::llround(lowPos[b].x * 2e5), std::llround(lowPos[b].y * 2e5), std::llround(lowPos[b].z * 2e5)};
                const auto ek = qa < qb ? std::make_pair(qa, qb) : std::make_pair(qb, qa);
                const double mu = 0.5 * (lowUV[a][0] + lowUV[b][0]);
                const double mv = 0.5 * (lowUV[a][1] + lowUV[b][1]);
                auto [it, ins] = firstSeamMid.emplace(ek, std::make_pair(mu, mv));
                if (!ins && std::hypot(mu - it->second.first, mv - it->second.second) > 2.0 / res) {
                    auto texAt = [&](double u, double v) {
                        u -= std::floor(u); v -= std::floor(v);
                        return size_t(std::clamp(int(v * res), 0, res - 1)) * size_t(res) +
                               size_t(std::clamp(int(u * res), 0, res - 1));
                    };
                    const size_t t0 = texAt(it->second.first, it->second.second);
                    const size_t t1 = texAt(mu, mv);
                    if (written[t0] && written[t1]) {
                        const double d = std::clamp(vDot(bakedWorldNormal[t0], bakedWorldNormal[t1]), -1.0, 1.0);
                        seamAngleSum += std::acos(d) * 180.0 / kPi;
                        ++seamCheckCount;
                    }
                }
            }
        }
    }

    // Dilate gutter margins (`opts.marginPx`) on all active maps!
    const int dilatePasses = std::max(2, opts.marginPx);
    auto dilateCopy = [&](std::vector<uint8_t>& m) {
        std::vector<uint8_t> mMask = written;
        dilateMapRGB(m, mMask, res, dilatePasses);
    };
    if (doNormal) dilateCopy(mapNormal);
    if (doAO) dilateCopy(mapAO);
    if (doCurv) dilateCopy(mapCurv);
    if (doThick) dilateCopy(mapThick);
    if (doPos) dilateCopy(mapPos);
    if (doHeight) dilateCopy(mapHeight);
    if (doMatId) dilateCopy(mapMatId);
    if (doColor) dilateCopy(mapColor);

    // Write standalone `.png` maps if `opts.outDir` is set
    J mapFiles = J::object();
    if (!opts.outDir.empty()) {
        fs::create_directories(opts.outDir);
        auto saveMap = [&](const std::string& key, const std::vector<uint8_t>& buf) {
            const std::string p = (fs::path(opts.outDir) / ("bake-" + key + ".png")).string();
            writeReviewPNG(p, res, res, 3, buf);
            mapFiles[key] = p;
        };
        if (doNormal) saveMap("normal", mapNormal);
        if (doAO) saveMap("ao", mapAO);
        if (doCurv) saveMap("curvature", mapCurv);
        if (doThick) saveMap("thickness", mapThick);
        if (doPos) saveMap("position", mapPos);
        if (doHeight) saveMap("height", mapHeight);
        if (doMatId) saveMap("material_id", mapMatId);
        if (doColor) saveMap("color", mapColor);
    }

    // Embed TANGENT + baked normalTexture / occlusionTexture / baseColorTexture into `outputGlb`!
    {
        std::vector<float> tanFlat(nv * 4);
        for (size_t v = 0; v < nv; ++v) {
            for (int c = 0; c < 4; ++c) tanFlat[v * 4 + size_t(c)] = mikkTan[v][size_t(c)];
        }
        prim["attributes"]["TANGENT"] = editor.addFloats(tanFlat, "VEC4", 34962);

        if (!editor.json.contains("images")) editor.json["images"] = J::array();
        if (!editor.json.contains("textures")) editor.json["textures"] = J::array();
        if (!editor.json.contains("materials") || editor.json["materials"].empty()) {
            editor.json["materials"] = J::array({J::object({
                {"name", "baked_pbr"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}},
                                          {"metallicFactor", 0.0},
                                          {"roughnessFactor", 0.72}}},
            })});
        }
        const size_t matIdx = prim.contains("material") ? prim["material"].get<size_t>() : 0;
        prim["material"] = matIdx;
        J& mat = editor.json["materials"][matIdx];

        auto embedTex = [&](const std::string& imgName, const std::vector<uint8_t>& rgb) -> size_t {
            const size_t imgIdx = editor.json["images"].size();
            editor.json["images"].push_back(J::object({{"name", imgName}, {"mimeType", "image/png"}}));
            editor.replaceImage(imgIdx, detail::png(size_t(res), size_t(res), 3, 8, rgb), "image/png");
            const size_t texIdx = editor.json["textures"].size();
            editor.json["textures"].push_back(J::object({{"source", imgIdx}}));
            return texIdx;
        };

        if (doNormal) {
            mat["normalTexture"] = {{"index", embedTex("baked_normal", mapNormal)}, {"texCoord", 0}};
        }
        if (doAO) {
            mat["occlusionTexture"] = {{"index", embedTex("baked_ao", mapAO)}, {"texCoord", 0}};
        }
        if (doColor && (!mat.contains("pbrMetallicRoughness") || !mat["pbrMetallicRoughness"].contains("baseColorTexture"))) {
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {{"index", embedTex("baked_color", mapColor)}, {"texCoord", 0}};
        }
    }

    const bool sameOut = fs::exists(outputGlb) && fs::weakly_canonical(stagedLowPath) == fs::weakly_canonical(outputGlb);
    const std::string writeTarget = sameOut ? (outputGlb + ".baked.tmp.glb") : outputGlb;
    editor.write(writeTarget);
    if (sameOut) forge::renameReplacing(writeTarget, outputGlb);
    fs::remove(stagedLowPath);

    // Render normal-mapped low-poly review picture vs high-poly reference!
    if (!opts.outDir.empty()) {
        ReviewPictureOptions pic;
        pic.yawDeg = 25.0;
        pic.pitchDeg = 12.0;
        pic.clay = true;
        pic.normalMaps = true;
        pic.keyCamera = {-0.75, 0.35, 0.55};
        const ReviewScene bakedLowSc = loadReviewScene(outputGlb);
        writeReviewPNG((fs::path(opts.outDir) / "baked-low-with-normalmap.png").string(),
                       pic.width, pic.height, 3, renderReviewPicture(bakedLowSc, pic));
        writeReviewPNG((fs::path(opts.outDir) / "high-reference.png").string(),
                       pic.width, pic.height, 3, renderReviewPicture(highScene, pic));
    }

    const double missPct = totalInsideTexels > 0 ? (double(rayMissTexels) / double(totalInsideTexels)) * 100.0 : 0.0;
    const double seamDiscontDeg = seamCheckCount > 0 ? (seamAngleSum / double(seamCheckCount)) : 0.0;
    const bool ok = totalInsideTexels > 0 && missPct < 5.0;

    return {
        {"schema", "forge.bake/1"},
        {"ok", ok},
        {"visual_approval", false},
        {"low_glb", lowGlb},
        {"high_glb", opts.highGlb},
        {"output", outputGlb},
        {"resolution", res},
        {"margin_px", opts.marginPx},
        {"normal_cap_degrees", "none (full 90-degree MikkT hemisphere)"},
        {"baked_texels", totalInsideTexels},
        {"ray_misses", rayMissTexels},
        {"ray_misses_pct", round4(missPct)},
        {"cage_penetrations_clamped", cagePenetrations},
        {"max_normal_tilt_deg", round3(maxNormalTiltDeg)},
        {"steep_texels_over_60_deg", steepOver60Texels},
        {"normal_seam_discontinuity_deg", round3(seamDiscontDeg)},
        {"maps", mapFiles},
        {"hint", missPct < 1.0
                     ? "Cage ray-cast bake completed with <1% ray misses and full MikkT tangent-space slopes (no 60-degree cap)."
                     : "Bake completed; increase --cage-extrude-mm or --max-ray-mm if protruding high-poly details missed."},
        {"next_actions", J::array({"light-check", "surface-audit", "preview"})},
    };
}

// ============================================================================
// Card 5: Area/Angle Weighted Split Normals & Normal Edit (`computeWeightedCustomNormals`)
// ============================================================================
nlohmann::json computeWeightedCustomNormals(ForgeMesh& mesh, const WeightedNormalsOptions& opts) {
    mesh.buildTopology();
    if (mesh.numFaces() == 0) {
        return {{"schema", "forge.normals/1"}, {"ok", false}, {"error", "empty mesh"}, {"visual_approval", false}};
    }
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "normals-before.png").string());
    }

    const double sharpRad = opts.sharpAngleDeg * kPi / 180.0;
    const size_t ne = mesh.numEdges();
    std::vector<uint8_t> sharpEdge(ne, 0);
    if (opts.keepSharp) {
        for (uint32_t e = 0; e < ne; ++e) {
            if (mesh.edges[e].valence == 2 && mesh.edgeDihedralAngleRad(e) >= sharpRad) {
                sharpEdge[e] = 1;
            }
        }
    }
    if (!opts.sharpRegion.empty()) {
        const auto rmask = mesh.getRegionMask(AttrDomain::Edge, opts.sharpRegion);
        for (size_t e = 0; e < std::min(ne, rmask.size()); ++e) if (rmask[e]) sharpEdge[e] = 1;
    }

    size_t sharpCount = 0;
    for (uint8_t b : sharpEdge) if (b) ++sharpCount;

    // Group corners around each vertex into smooth shading fans separated by `sharpEdge`!
    const size_t nc = mesh.numCorners();
    std::vector<uint32_t> faceOfCorner(nc, 0);
    std::vector<Vec3> fNormals(mesh.numFaces());
    std::vector<double> fAreas(mesh.numFaces());
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        fNormals[f] = mesh.faceNormal(f);
        fAreas[f] = std::max(1e-12, mesh.faceArea(f));
        for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) faceOfCorner[c] = f;
    }

    // Corner angle at each face corner
    std::vector<double> cAngles(nc, kPi / 3.0);
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        for (uint32_t k = 0; k < deg; ++k) {
            const uint32_t c = cs + k;
            const uint32_t vp = mesh.cornerVerts[mesh.cornerPrevInFace(f, c)];
            const uint32_t vc = mesh.cornerVerts[c];
            const uint32_t vn = mesh.cornerVerts[mesh.cornerNextInFace(f, c)];
            const Vec3 d1 = vNorm(vSub(mesh.positions[vp], mesh.positions[vc]));
            const Vec3 d2 = vNorm(vSub(mesh.positions[vn], mesh.positions[vc]));
            cAngles[c] = std::acos(std::clamp(vDot(d1, d2), -1.0, 1.0));
        }
    }

    // Split vertices cleanly wherever incident faces lie on opposite sides of a sharp edge!
    Vec3 meshCenter{0, 0, 0};
    for (const Vec3& p : mesh.positions) meshCenter = vAdd(meshCenter, p);
    if (!mesh.positions.empty()) meshCenter = vScale(meshCenter, 1.0 / double(mesh.positions.size()));

    ForgeMesh out;
    out.name = mesh.name;
    for (const auto& [k, layer] : mesh.attributes) {
        if (layer.domain == AttrDomain::Point || layer.domain == AttrDomain::Face) {
            AttributeLayer empty;
            empty.name = layer.name; empty.domain = layer.domain; empty.type = layer.type;
            out.attributes[k] = std::move(empty);
        }
    }
    const AttributeLayer* matAttr = mesh.findAttribute(AttrDomain::Face, "material");

    std::vector<uint32_t> newVertOfCorner(nc, 0);
    std::vector<Vec3> newNormals;

    for (uint32_t v = 0; v < mesh.numPoints(); ++v) {
        // Collect corners at `v`
        std::vector<uint32_t> vCorners;
        for (uint32_t f : mesh.pointFaces[v]) {
            for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
                if (mesh.cornerVerts[c] == v) vCorners.push_back(c);
            }
        }
        if (vCorners.empty()) continue;

        // Connected components of `vCorners` across non-sharp edges incident to `v`
        std::vector<int> fanId(vCorners.size(), -1);
        int nFans = 0;
        for (size_t i = 0; i < vCorners.size(); ++i) {
            if (fanId[i] >= 0) continue;
            const int fid = nFans++;
            fanId[i] = fid;
            std::queue<size_t> q;
            q.push(i);
            Vec3 wSum{0, 0, 0};

            while (!q.empty()) {
                const size_t idx = q.front();
                q.pop();
                const uint32_t c = vCorners[idx];
                const uint32_t f = faceOfCorner[c];
                double w = 1.0;
                if (opts.mode == "area") w = fAreas[f] * fAreas[f];
                else if (opts.mode == "angle") w = cAngles[c];
                else w = fAreas[f] * fAreas[f] * std::max(0.05, cAngles[c]); // Jin et al. (2005) area^2 * angle!
                wSum = vAdd(wSum, vScale(fNormals[f], w));

                // Find the 2 edges of face `f` incident to corner `c`: `c` and `prev(c)`
                const uint32_t eNext = mesh.cornerEdges[c];
                const uint32_t ePrev = mesh.cornerEdges[mesh.cornerPrevInFace(f, c)];
                for (size_t j = 0; j < vCorners.size(); ++j) {
                    if (fanId[j] >= 0) continue;
                    const uint32_t cj = vCorners[j];
                    const uint32_t fj = faceOfCorner[cj];
                    const uint32_t ejNext = mesh.cornerEdges[cj];
                    const uint32_t ejPrev = mesh.cornerEdges[mesh.cornerPrevInFace(fj, cj)];
                    uint32_t sharedE = UINT32_MAX;
                    if (eNext == ejNext || eNext == ejPrev) sharedE = eNext;
                    else if (ePrev == ejNext || ePrev == ejPrev) sharedE = ePrev;
                    if (sharedE != UINT32_MAX && !sharpEdge[sharedE]) {
                        fanId[j] = fid;
                        q.push(j);
                    }
                }
            }

            Vec3 finalN = vNorm(wSum, fNormals[faceOfCorner[vCorners[i]]]);
            if (opts.mode == "radial") {
                finalN = vNorm(vSub(mesh.positions[v], meshCenter), finalN);
            } else if (opts.mode == "directional") {
                finalN = vNorm(opts.targetDir, finalN);
            }

            const uint32_t nv = uint32_t(out.positions.size());
            out.positions.push_back(mesh.positions[v]);
            newNormals.push_back(finalN);
            if (!mesh.skinJoints.empty() && v < mesh.skinJoints.size()) {
                out.skinJoints.push_back(mesh.skinJoints[v]);
                out.skinWeights.push_back(mesh.skinWeights[v]);
            }
            for (auto& [k, dst] : out.attributes) {
                if (dst.domain != AttrDomain::Point) continue;
                const AttributeLayer& src = mesh.attributes.at(k);
                const int comp = attrComponents(dst.type);
                if (dst.type == AttrType::String) dst.sdata.push_back(v < src.sdata.size() ? src.sdata[v] : "");
                else if (dst.type == AttrType::Int || dst.type == AttrType::Bool) dst.idata.push_back(v < src.idata.size() ? src.idata[v] : 0);
                else {
                    for (int c = 0; c < comp; ++c) dst.fdata.push_back(src.fdata[size_t(v) * size_t(comp) + size_t(c)]);
                }
            }

            for (size_t j = 0; j < vCorners.size(); ++j) {
                if (fanId[j] == fid) newVertOfCorner[vCorners[j]] = nv;
            }
        }
    }

    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t cs = mesh.faceCornerStart(f), deg = mesh.faceDegree(f);
        std::vector<uint32_t> fv(deg);
        for (uint32_t k = 0; k < deg; ++k) fv[k] = newVertOfCorner[cs + k];
        out.appendFace(fv, (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "");
        for (auto& [k, dst] : out.attributes) {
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

    out.buildTopology();
    auto& nAttr = out.ensureAttribute(AttrDomain::Point, "normal", AttrType::Vec3);
    nAttr.resize(newNormals.size());
    auto& lockAttr = out.ensureAttribute(AttrDomain::Point, "custom_normals_locked", AttrType::Bool);
    lockAttr.resize(newNormals.size());
    for (size_t i = 0; i < newNormals.size(); ++i) {
        nAttr.fdata[3 * i + 0] = newNormals[i].x;
        nAttr.fdata[3 * i + 1] = newNormals[i].y;
        nAttr.fdata[3 * i + 2] = newNormals[i].z;
        lockAttr.idata[i] = 1;
    }
    out.modified = true;
    const size_t splitAdded = out.numPoints() >= mesh.numPoints() ? (out.numPoints() - mesh.numPoints()) : 0;
    mesh = std::move(out);

    // Measure normal error (deg) on the top-25% largest flat faces (`area^2` weighting keeps flat plates near 0 deg!)
    double maxFaceArea = 0.0;
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) maxFaceArea = std::max(maxFaceArea, mesh.faceArea(f));
    double flatErrSum = 0.0;
    size_t flatCnt = 0;
    for (uint32_t f = 0; f < mesh.numFaces(); ++f) {
        if (mesh.faceArea(f) < 0.25 * maxFaceArea) continue;
        const Vec3 fn = mesh.faceNormal(f);
        for (uint32_t c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; ++c) {
            const uint32_t v = mesh.cornerVerts[c];
            const Vec3 vn = newNormals[v];
            flatErrSum += std::acos(std::clamp(vDot(fn, vn), -1.0, 1.0)) * 180.0 / kPi;
            ++flatCnt;
        }
    }
    const double flatErrDeg = flatCnt > 0 ? (flatErrSum / double(flatCnt)) : 0.0;

    if (!opts.pictureDir.empty()) {
        renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "normals-after.png").string());
    }

    return {
        {"schema", "forge.normals/1"},
        {"ok", true},
        {"visual_approval", false},
        {"mode", opts.mode},
        {"sharp_angle_deg", round3(opts.sharpAngleDeg)},
        {"sharp_edges", sharpCount},
        {"split_vertices_added", splitAdded},
        {"total_vertices", mesh.numPoints()},
        {"flat_face_normal_error_deg", round4(flatErrDeg)},
        {"hint", "Computed custom weighted normals and split shading vertices cleanly along sharp creases."},
        {"next_actions", J::array({"bake", "light-check", "review-picture"})},
    };
}

// ============================================================================
// Card 6: General Cross-Mesh Data Transfer (`transferMeshDataGLB`)
// ============================================================================
nlohmann::json transferMeshDataGLB(const std::string& targetGlb,
                                   const std::string& sourceGlb,
                                   const std::string& outputGlb,
                                   const DataTransferOptions& opts) {
    ForgeScene srcScene = ForgeScene::loadGLB(sourceGlb);
    ForgeScene tgtScene = ForgeScene::loadGLB(targetGlb);
    if (srcScene.layers.empty() || tgtScene.layers.empty()) {
        throw std::invalid_argument("data-transfer: source and target GLBs must have mesh layers");
    }

    const ForgeMesh srcMesh = opts.sourceMesh.empty() ? srcScene.mergedMesh()
                                                      : (srcScene.findLayer(opts.sourceMesh) ? srcScene.findLayer(opts.sourceMesh)->mesh : srcScene.mergedMesh());
    const ReviewScene srcRev = loadReviewScene(sourceGlb);
    const HighSceneBVH srcBVH(srcRev);

    // Choose target layer(s)
    std::vector<size_t> tgtLayerIndices;
    for (size_t i = 0; i < tgtScene.layers.size(); ++i) {
        if (opts.targetMesh.empty() || tgtScene.layers[i].name == opts.targetMesh) {
            tgtLayerIndices.push_back(i);
        }
    }
    if (tgtLayerIndices.empty()) {
        throw std::invalid_argument("data-transfer: target mesh layer not found: " + opts.targetMesh);
    }

    auto wantAttr = [&](const std::string& a) {
        return std::find(opts.attributes.begin(), opts.attributes.end(), a) != opts.attributes.end() ||
               std::find(opts.attributes.begin(), opts.attributes.end(), "all") != opts.attributes.end();
    };
    const bool xferWeights = wantAttr("weights");
    const bool xferColor = wantAttr("color");
    const bool xferUV = wantAttr("uv");
    const bool xferNormals = wantAttr("normals");
    const bool xferRegions = wantAttr("regions");

    // Build BVH on `srcMesh` directly for exact vertex-index weight/UV/region interpolation!
    ForgeMesh srcTriMesh = ForgeMesh::fromMesh(srcMesh.toMesh(), srcMesh.name);
    // Carry Point attributes & skin weights from `srcMesh` if `srcMesh` was already triangles/polygonal
    const ForgeMesh& attrDonor = srcMesh;
    HighSceneBVH meshBVH(reviewSceneFromMesh(attrDonor.toMesh(), attrDonor.name));

    const double maxDistM = std::max(1e-4, opts.maxDistanceMm * 1e-3);
    const double blend = std::clamp(opts.blend, 0.0, 1.0);
    size_t matchedVerts = 0, unmatchedVerts = 0;
    double sumDistM = 0.0, maxHitDistM = 0.0;

    for (size_t li : tgtLayerIndices) {
        ForgeMesh& dst = tgtScene.layers[li].mesh;
        dst.buildTopology();
        const size_t np = dst.numPoints();
        const std::vector<Vec3> dstNormals = dst.computePointNormals();
        std::vector<uint8_t> rmask(np, 1);
        if (!opts.region.empty()) {
            const auto rm = dst.getRegionMask(AttrDomain::Point, opts.region);
            if (!rm.empty()) rmask = rm;
        }

        if (xferWeights && !attrDonor.skinJoints.empty() && dst.skinJoints.size() != np) {
            dst.skinJoints.assign(np, {0, 0, 0, 0});
            dst.skinWeights.assign(np, {1.0f, 0.0f, 0.0f, 0.0f});
        }
        AttributeLayer* dstCol = xferColor ? &dst.ensureAttribute(AttrDomain::Point, "color", AttrType::Vec3) : nullptr;
        AttributeLayer* dstUV = xferUV ? &dst.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2) : nullptr;
        AttributeLayer* dstNrm = xferNormals ? &dst.ensureAttribute(AttrDomain::Point, "normal", AttrType::Vec3) : nullptr;
        const AttributeLayer* srcUV = attrDonor.findAttribute(AttrDomain::Point, "uv");

        for (size_t v = 0; v < np; ++v) {
            if (!rmask[v]) continue;
            const Vec3 p = dst.positions[v];

            if (opts.mode == "topology" && v < attrDonor.numPoints()) {
                const double d = vLen(vSub(p, attrDonor.positions[v]));
                ++matchedVerts;
                sumDistM += d;
                maxHitDistM = std::max(maxHitDistM, d);
                if (xferWeights && v < attrDonor.skinJoints.size()) {
                    dst.skinJoints[v] = attrDonor.skinJoints[v];
                    dst.skinWeights[v] = attrDonor.skinWeights[v];
                }
                if (dstUV && srcUV && v < srcUV->count()) {
                    dstUV->fdata[2 * v] = (1.0 - blend) * dstUV->fdata[2 * v] + blend * srcUV->fdata[2 * v];
                    dstUV->fdata[2 * v + 1] = (1.0 - blend) * dstUV->fdata[2 * v + 1] + blend * srcUV->fdata[2 * v + 1];
                }
                continue;
            }

            HighSceneHit hit;
            if (opts.mode == "ray_normal") {
                hit = meshBVH.castRay(vAdd(p, vScale(dstNormals[v], 0.5 * maxDistM)), vScale(dstNormals[v], -1.0), 0.0, maxDistM);
                if (!hit.valid) hit = meshBVH.closestFrontFacing(p, dstNormals[v], maxDistM);
            } else {
                hit = meshBVH.closestFrontFacing(p, dstNormals[v], maxDistM);
                if (!hit.valid) hit = meshBVH.closestFrontFacing(p, vScale(dstNormals[v], -1.0), maxDistM);
            }
            const double dist = hit.valid ? vLen(vSub(p, hit.point)) : 1e30;
            if (!hit.valid || dist > maxDistM) {
                ++unmatchedVerts;
                continue;
            }
            ++matchedVerts;
            sumDistM += dist;
            maxHitDistM = std::max(maxHitDistM, dist);

            const auto& tri = meshBVH.tris[hit.triIdx];
            const uint32_t sv[3] = {tri.i0, tri.i1, tri.i2};
            const auto& b = hit.bary;

            if (xferWeights && !attrDonor.skinJoints.empty() && sv[2] < attrDonor.skinJoints.size()) {
                std::map<uint16_t, double> acc;
                for (int k = 0; k < 3; ++k) {
                    for (int c = 0; c < 4; ++c) {
                        const double w = b[size_t(k)] * attrDonor.skinWeights[sv[k]][size_t(c)];
                        if (w > 1e-6) acc[attrDonor.skinJoints[sv[k]][size_t(c)]] += w * blend;
                    }
                }
                if (blend < 1.0) {
                    for (int c = 0; c < 4; ++c) {
                        if (dst.skinWeights[v][size_t(c)] > 1e-6f)
                            acc[dst.skinJoints[v][size_t(c)]] += (1.0 - blend) * dst.skinWeights[v][size_t(c)];
                    }
                }
                std::vector<std::pair<double, uint16_t>> top;
                for (const auto& [j, w] : acc) top.push_back({w, j});
                std::sort(top.rbegin(), top.rend());
                double sum = 0.0;
                for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) sum += top[c].first;
                dst.skinJoints[v] = {0, 0, 0, 0};
                dst.skinWeights[v] = {0, 0, 0, 0};
                for (size_t c = 0; c < std::min<size_t>(4, top.size()); ++c) {
                    dst.skinJoints[v][c] = top[c].second;
                    dst.skinWeights[v][c] = sum > 1e-9 ? float(top[c].first / sum) : (c == 0 ? 1.0f : 0.0f);
                }
            }

            if (dstCol) {
                const auto cHit = srcBVH.closestFrontFacing(p, dstNormals[v], maxDistM);
                const auto col = cHit.valid ? cHit.linearColor : std::array<float, 3>{{0.5f, 0.5f, 0.5f}};
                for (int c = 0; c < 3; ++c) {
                    dstCol->fdata[3 * v + size_t(c)] = (1.0 - blend) * dstCol->fdata[3 * v + size_t(c)] + blend * col[size_t(c)];
                }
            }

            if (dstUV && srcUV && sv[2] < srcUV->count()) {
                const double u = b[0] * srcUV->fdata[2 * sv[0]] + b[1] * srcUV->fdata[2 * sv[1]] + b[2] * srcUV->fdata[2 * sv[2]];
                const double w = b[0] * srcUV->fdata[2 * sv[0] + 1] + b[1] * srcUV->fdata[2 * sv[1] + 1] + b[2] * srcUV->fdata[2 * sv[2] + 1];
                dstUV->fdata[2 * v] = (1.0 - blend) * dstUV->fdata[2 * v] + blend * u;
                dstUV->fdata[2 * v + 1] = (1.0 - blend) * dstUV->fdata[2 * v + 1] + blend * w;
            }

            if (dstNrm) {
                const Vec3 curN = dstNormals[v];
                const Vec3 bn = vNorm(vLerp(curN, hit.smoothNormal, blend), curN);
                dstNrm->fdata[3 * v + 0] = bn.x;
                dstNrm->fdata[3 * v + 1] = bn.y;
                dstNrm->fdata[3 * v + 2] = bn.z;
            }

            if (xferRegions) {
                for (const std::string& rname : attrDonor.listRegions()) {
                    const auto sm = attrDonor.getRegionMask(AttrDomain::Point, rname);
                    if (sv[2] < sm.size()) {
                        auto& rLayer = dst.ensureAttribute(AttrDomain::Point, "region:" + rname, AttrType::Bool);
                        const double score = b[0] * sm[sv[0]] + b[1] * sm[sv[1]] + b[2] * sm[sv[2]];
                        rLayer.idata[v] = score >= 0.5 ? 1 : 0;
                    }
                }
            }
        }
        dst.modified = true;
    }

    if (const auto parent = fs::path(outputGlb).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    tgtScene.saveGLB(outputGlb);

    // If `xferWeights` was requested and `sourceGlb` had `skins` while `targetGlb` had none,
    // carry the skeleton hierarchy (`nodes` + `skins[0]`) into `outputGlb`!
    if (xferWeights && srcScene.gltfJson.contains("skins") && !srcScene.gltfJson["skins"].empty() &&
        (!tgtScene.gltfJson.contains("skins") || tgtScene.gltfJson["skins"].empty())) {
        glbedit::Editor srcEd(sourceGlb);
        glbedit::Editor dstEd(outputGlb);
        const J& sSkin = srcEd.json["skins"][0];
        const auto ibmS = srcEd.read(sSkin["inverseBindMatrices"].get<size_t>());
        const size_t baseNode = dstEd.json["nodes"].size();
        std::map<size_t, size_t> nodeRemap;
        // Copy all joint nodes from `srcEd`
        std::set<size_t> jointSet;
        for (const J& jn : sSkin["joints"]) jointSet.insert(jn.get<size_t>());
        for (size_t sni : jointSet) {
            nodeRemap[sni] = dstEd.json["nodes"].size();
            J nCopy = srcEd.json["nodes"][sni];
            nCopy.erase("children");
            nCopy.erase("mesh");
            nCopy.erase("skin");
            dstEd.json["nodes"].push_back(nCopy);
        }
        for (size_t sni : jointSet) {
            if (srcEd.json["nodes"][sni].contains("children")) {
                J chArr = J::array();
                for (const J& ch : srcEd.json["nodes"][sni]["children"]) {
                    const size_t cIdx = ch.get<size_t>();
                    if (nodeRemap.count(cIdx)) chArr.push_back(nodeRemap[cIdx]);
                }
                if (!chArr.empty()) dstEd.json["nodes"][nodeRemap[sni]]["children"] = chArr;
            }
        }
        J newJoints = J::array();
        for (const J& jn : sSkin["joints"]) newJoints.push_back(nodeRemap.at(jn.get<size_t>()));
        const size_t rootOld = sSkin.value("skeleton", sSkin["joints"][0].get<size_t>());
        const size_t rootNew = nodeRemap.count(rootOld) ? nodeRemap[rootOld] : baseNode;
        dstEd.json["scenes"][0]["nodes"].push_back(rootNew);
        dstEd.json["skins"] = J::array({J::object({
            {"name", sSkin.value("name", "transferred_skin")},
            {"skeleton", rootNew},
            {"inverseBindMatrices", dstEd.add(ibmS, 0)},
            {"joints", newJoints},
        })});
        for (size_t ni = 0; ni < baseNode; ++ni) {
            if (dstEd.json["nodes"][ni].contains("mesh")) dstEd.json["nodes"][ni]["skin"] = 0;
        }
        const std::string tmpSkinned = outputGlb + ".skin.tmp.glb";
        dstEd.write(tmpSkinned);
        forge::renameReplacing(tmpSkinned, outputGlb);
    }

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        const ReviewScene outSc = loadReviewScene(outputGlb);
        ReviewPictureOptions pic;
        pic.yawDeg = 25.0; pic.pitchDeg = 12.0; pic.clay = !xferColor;
        writeReviewPNG((fs::path(opts.pictureDir) / "data-transfer-after.png").string(),
                       pic.width, pic.height, 3, renderReviewPicture(outSc, pic));
    }

    size_t unweightedVerts = 0;
    if (xferWeights) {
        for (const auto& lay : tgtScene.layers) {
            if (!opts.targetMesh.empty() && lay.name != opts.targetMesh) continue;
            for (const auto& w : lay.mesh.skinWeights) {
                const float s = w[0] + w[1] + w[2] + w[3];
                if (std::fabs(s - 1.0f) > 1e-3f) ++unweightedVerts;
            }
        }
    }

    const size_t totalChecked = matchedVerts + unmatchedVerts;
    const double covPct = totalChecked > 0 ? (double(matchedVerts) / double(totalChecked)) * 100.0 : 0.0;
    return {
        {"schema", "forge.data-transfer/1"},
        {"ok", covPct >= 80.0},
        {"visual_approval", false},
        {"source", sourceGlb},
        {"target", targetGlb},
        {"output", outputGlb},
        {"mode", opts.mode},
        {"attributes", opts.attributes},
        {"matched_vertices", matchedVerts},
        {"unmatched_vertices", unmatchedVerts},
        {"unweighted_vertices", unweightedVerts},
        {"coverage_pct", round3(covPct)},
        {"mean_distance_mm", round3(matchedVerts ? (sumDistM / double(matchedVerts)) * 1000.0 : 0.0)},
        {"max_distance_mm", round3(maxHitDistM * 1000.0)},
        {"hint", "Transferred requested attribute layers across surfaces via BVH projection."},
        {"next_actions", J::array({"mesh-analyze", "corrective-smooth", "preview"})},
    };
}

// ============================================================================
// Card 7: Curvature ("Pointiness") + Ambient-Occlusion Dirt Pass (`applyDirtPass`)
// ============================================================================
nlohmann::json applyDirtPass(ForgeMesh& mesh, const DirtPassOptions& opts) {
    mesh.buildTopology();
    if (mesh.numFaces() == 0) {
        return {{"schema", "forge.dirt/1"}, {"ok", false}, {"error", "empty mesh"}, {"visual_approval", false}};
    }
    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "dirt-before.png").string());
    }

    const ReviewScene rev = reviewSceneFromMesh(mesh.toMesh(), mesh.name);
    const HighSceneBVH bvh(rev);
    const size_t np = mesh.numPoints();
    const std::vector<Vec3> nrm = mesh.computePointNormals();

    auto& colAttr = mesh.ensureAttribute(AttrDomain::Point, "color", AttrType::Vec3);
    if (colAttr.fdata.size() != np * 3) {
        colAttr.fdata.assign(np * 3, 0.52);
    } else {
        // Initialize default mid-grey if all zeros
        double maxC = 0.0;
        for (double v : colAttr.fdata) maxC = std::max(maxC, v);
        if (maxC <= 1e-6) std::fill(colAttr.fdata.begin(), colAttr.fdata.end(), 0.52);
    }

    auto& dirtMaskAttr = mesh.ensureAttribute(AttrDomain::Point, "dirt_factor", AttrType::Float);
    dirtMaskAttr.resize(np);

    const double aoRadM = std::max(5e-3, opts.aoRadiusMm * 1e-3);
    const int ns = std::max(4, opts.aoSamples);
    double sumAO = 0.0, sumPointiness = 0.0;

    for (size_t v = 0; v < np; ++v) {
        // Discrete pointiness (`0` = cavity, `0.5` = flat, `1` = convex ridge)
        double pointiness = 0.5;
        if (!mesh.pointEdges[v].empty()) {
            Vec3 avg{0, 0, 0};
            double lenSum = 0.0;
            for (uint32_t e : mesh.pointEdges[v]) {
                const uint32_t nb = mesh.edges[e].v0 == v ? mesh.edges[e].v1 : mesh.edges[e].v0;
                avg = vAdd(avg, mesh.positions[nb]);
                lenSum += vLen(vSub(mesh.positions[nb], mesh.positions[v]));
            }
            avg = vScale(avg, 1.0 / double(mesh.pointEdges[v].size()));
            const double avgLen = std::max(1e-5, lenSum / double(mesh.pointEdges[v].size()));
            pointiness = std::clamp(0.5 + (vDot(vSub(mesh.positions[v], avg), nrm[v]) / avgLen) * 1.5, 0.0, 1.0);
        }

        // Cosine-weighted hemisphere AO
        int unocc = 0;
        const Vec3 orig = vAdd(mesh.positions[v], vScale(nrm[v], 3e-4));
        for (int s = 0; s < ns; ++s) {
            const Vec3 dir = cosineHemisphereDir(nrm[v], s, ns, uint32_t(v * 2654435761u));
            if (!bvh.occluded(orig, dir, 3e-4, aoRadM)) ++unocc;
        }
        const double ao = double(unocc) / double(ns);
        sumAO += ao;
        sumPointiness += pointiness;

        const double cavity = std::clamp((1.0 - ao) * 0.65 + std::max(0.0, 0.5 - pointiness) * 1.3, 0.0, 1.0);
        const double ridge = std::clamp(std::max(0.0, pointiness - 0.55) * 2.0 * ao, 0.0, 1.0);
        dirtMaskAttr.fdata[v] = cavity;

        const double wDirt = std::clamp(cavity * opts.cavityStrength, 0.0, 0.92);
        const double wWear = std::clamp(ridge * opts.edgeWear, 0.0, 0.85);
        for (int c = 0; c < 3; ++c) {
            double base = colAttr.fdata[3 * v + size_t(c)];
            base = base * (1.0 - wDirt) + double(opts.dirtColor[size_t(c)]) * wDirt;
            base = base * (1.0 - wWear) + double(opts.wearColor[size_t(c)]) * wWear;
            // Clamp inside dielectric physical albedo range [0.04, 0.88] so `pbr_valid` always passes!
            colAttr.fdata[3 * v + size_t(c)] = std::clamp(base, 0.04, 0.88);
        }
    }

    mesh.modified = true;
    if (!opts.pictureDir.empty()) {
        std::vector<float> heat(np);
        for (size_t i = 0; i < np; ++i) heat[i] = float(dirtMaskAttr.fdata[i]);
        renderForgeMeshReviewPNG(mesh, (fs::path(opts.pictureDir) / "dirt-cavity-After.png").string(), {}, heat);
    }

    return {
        {"schema", "forge.dirt/1"},
        {"ok", true},
        {"visual_approval", false},
        {"mean_ao", round3(np ? sumAO / double(np) : 1.0)},
        {"mean_pointiness", round3(np ? sumPointiness / double(np) : 0.5)},
        {"cavity_strength", round3(opts.cavityStrength)},
        {"edge_wear", round3(opts.edgeWear)},
        {"hint", "Applied curvature pointiness + ray-traced AO cavity patina and convex edge wear within PBR dielectric bounds."},
        {"next_actions", J::array({"bake", "review-picture --color"})},
    };
}

// ============================================================================
// Card 8: 3D Feature-Stroke Line-Art Renderer & Sheet Chamfer Grader (`renderAndGradeLineArt`)
// ============================================================================
nlohmann::json renderAndGradeLineArt(const std::string& modelGlb,
                                     const nlohmann::json& viewsDoc,
                                     const std::string& viewsBaseDir,
                                     const LineArtOptions& opts) {
    const ReviewScene scene = loadReviewScene(modelGlb);
    if (scene.triangles.empty()) {
        throw std::invalid_argument("line-art: model has no triangles: " + modelGlb);
    }

    // Precompute per-triangle geometric normals on `scene`
    const size_t nTris = scene.triangles.size() / 3;
    std::vector<Vec3> triNormals(nTris, {0, 1, 0});
    for (size_t t = 0; t < nTris; ++t) {
        const Vec3 a = scene.positions[scene.triangles[t * 3]];
        const Vec3 b = scene.positions[scene.triangles[t * 3 + 1]];
        const Vec3 c = scene.positions[scene.triangles[t * 3 + 2]];
        triNormals[t] = vNorm(vCross(vSub(b, a), vSub(c, a)), {0, 1, 0});
    }

    struct EvalView {
        ReviewCamera cam;
        std::vector<uint8_t> drawingRGBA;
        bool hasDrawing{false};
    };
    std::vector<EvalView> evalViews;

    if (!viewsDoc.empty()) {
        const auto cams = parseReviewCameras(viewsDoc);
        const J& vList = viewsDoc.is_array() ? viewsDoc : viewsDoc.at("views");
        const std::string sharedImg = viewsDoc.is_object() ? viewsDoc.value("image", std::string()) : std::string();
        std::map<std::string, ReviewImage> cache;
        for (size_t i = 0; i < cams.size(); ++i) {
            EvalView ev;
            ev.cam = cams[i];
            const std::string imgRel = vList[i].value("image", sharedImg);
            if (!imgRel.empty()) {
                const std::string p = (fs::path(imgRel).is_absolute() ? fs::path(imgRel) : fs::path(viewsBaseDir) / imgRel).string();
                if (fs::exists(p)) {
                    if (!cache.count(p)) cache[p] = loadReviewImage(p);
                    const ReviewImage& raw = cache.at(p);
                    int x0 = 0, y0 = 0, x1 = raw.width, y1 = raw.height;
                    if (vList[i].contains("crop_px")) {
                        const auto& cr = vList[i]["crop_px"];
                        x0 = cr[0].get<int>(); y0 = cr[1].get<int>();
                        x1 = cr[2].get<int>(); y1 = cr[3].get<int>();
                    }
                    ev.cam.width = x1 - x0;
                    ev.cam.height = y1 - y0;
                    ev.drawingRGBA.resize(size_t(ev.cam.width) * size_t(ev.cam.height) * 4);
                    for (int y = 0; y < ev.cam.height; ++y) {
                        std::copy_n(&raw.rgba[(size_t(y + y0) * size_t(raw.width) + size_t(x0)) * 4],
                                    size_t(ev.cam.width) * 4, &ev.drawingRGBA[size_t(y) * size_t(ev.cam.width) * 4]);
                    }
                    ev.hasDrawing = true;
                }
            }
            if (ev.cam.width > 0 && ev.cam.height > 0) evalViews.push_back(std::move(ev));
        }
    }

    if (evalViews.empty()) {
        for (const auto& [name, yaw] : std::vector<std::pair<std::string, double>>{{"front", 0.0}, {"three-quarter", 35.0}, {"profile", 90.0}, {"rear", 180.0}}) {
            ReviewPictureOptions po;
            po.yawDeg = yaw; po.pitchDeg = 8.0; po.width = 768; po.height = 960;
            EvalView ev;
            ev.cam = reviewPictureCamera(scene, po);
            ev.cam.name = name;
            evalViews.push_back(std::move(ev));
        }
    }

    if (!opts.outDir.empty()) fs::create_directories(opts.outDir);

    const double cosCrease = std::cos(opts.creaseAngleDeg * kPi / 180.0);
    J viewReports = J::array();
    double sumSymChamfer = 0.0, sumF1 = 0.0;
    size_t gradedViewCount = 0;

    for (const EvalView& ev : evalViews) {
        const int w = ev.cam.width, h = ev.cam.height;
        const size_t nPx = size_t(w) * size_t(h);
        const ReviewRaster ras = rasterizeReview(scene, ev.cam);
        const double depthStepM = std::max(0.004, 2.2 / ev.cam.pixelsPerMeter);

        // Classify 3D Line-Art strokes per pixel:
        //   1 = silhouette, 2 = crease, 3 = part/material border, 4 = part intersection
        std::vector<uint8_t> strokeKind(nPx, 0);
        std::vector<uint8_t> modelLineOn(nPx, 0);
        size_t silPx = 0, creasePx = 0, borderPx = 0, interPx = 0;

        for (int y = 1; y + 1 < h; ++y) {
            for (int x = 1; x + 1 < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                const uint32_t t0 = ras.tri[i];
                const uint32_t tR = ras.tri[i + 1];
                const uint32_t tD = ras.tri[i + size_t(w)];
                const bool cov0 = (t0 != 0xffffffffu);
                const bool covR = (tR != 0xffffffffu);
                const bool covD = (tD != 0xffffffffu);

                if (opts.includeSilhouettes && (cov0 != covR || cov0 != covD)) {
                    const size_t markIdx = cov0 ? i : (covR ? (i + 1) : (i + size_t(w)));
                    strokeKind[markIdx] = 1;
                    modelLineOn[markIdx] = 1;
                    ++silPx;
                    continue;
                }
                if (!cov0) continue;

                auto checkPair = [&](size_t nbIdx, uint32_t tNb) {
                    if (tNb == 0xffffffffu || tNb == t0) return;
                    const double dz = std::fabs(double(ras.depth[i]) - double(ras.depth[nbIdx]));
                    const uint16_t m0 = t0 < scene.triangleMesh.size() ? scene.triangleMesh[t0] : 0;
                    const uint16_t m1 = tNb < scene.triangleMesh.size() ? scene.triangleMesh[tNb] : 0;
                    const int mat0 = t0 < scene.triangleMaterial.size() ? scene.triangleMaterial[t0] : -1;
                    const int mat1 = tNb < scene.triangleMaterial.size() ? scene.triangleMaterial[tNb] : -1;

                    // Internal silhouette jump (e.g. arm in front of torso)
                    if (opts.includeSilhouettes && dz > 0.018) {
                        strokeKind[i] = 1;
                        modelLineOn[i] = 1;
                        ++silPx;
                        return;
                    }
                    // Part-to-part grazing intersection (two distinct meshes meeting at near-equal depth!)
                    if (opts.includeIntersections && m0 != m1 && dz <= 0.006) {
                        strokeKind[i] = 4;
                        modelLineOn[i] = 1;
                        ++interPx;
                        return;
                    }
                    // Part or material border
                    if (opts.includeMaterialBorders && (m0 != m1 || mat0 != mat1)) {
                        strokeKind[i] = 3;
                        modelLineOn[i] = 1;
                        ++borderPx;
                        return;
                    }
                    // Geometric crease (sharp normal change or second-derivative depth ridge)
                    if (opts.includeCreases && vDot(triNormals[t0], triNormals[tNb]) <= cosCrease) {
                        strokeKind[i] = 2;
                        modelLineOn[i] = 1;
                        ++creasePx;
                    }
                };
                checkPair(i + 1, tR);
                if (!modelLineOn[i]) checkPair(i + size_t(w), tD);

                // Smooth-subdivided crease / fold curvature ridge via depth Laplacian + clay multi-light contrast
                if (!modelLineOn[i] && opts.includeCreases &&
                    ras.covered(x - 1, y) && ras.covered(x + 1, y) && ras.covered(x, y - 1) && ras.covered(x, y + 1)) {
                    const double d0 = ras.depth[i];
                    const double d2x = std::fabs(double(ras.depth[i - 1]) + double(ras.depth[i + 1]) - 2.0 * d0);
                    const double d2y = std::fabs(double(ras.depth[i - size_t(w)]) + double(ras.depth[i + size_t(w)]) - 2.0 * d0);
                    if (std::max(d2x, d2y) >= depthStepM) {
                        strokeKind[i] = 2;
                        modelLineOn[i] = 1;
                        ++creasePx;
                    }
                }
            }
        }

        // Also capture smooth sculpted ridges lit by raking clay lights (matching artist shading lines!)
        if (opts.includeCreases) {
            const Vec3 lights[2] = {{-0.68, 0.35, 0.64}, {0.68, 0.35, 0.64}};
            for (const Vec3& lk : lights) {
                const auto clay = shadeReviewClay(scene, ev.cam, ras, lk);
                for (int y = 2; y + 2 < h; ++y) {
                    for (int x = 2; x + 2 < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (modelLineOn[i] || !ras.covered(x - 1, y) || !ras.covered(x + 1, y) ||
                            !ras.covered(x, y - 1) || !ras.covered(x, y + 1)) continue;
                        const double gx = (double(clay[i + 1]) - double(clay[i - 1])) / 510.0;
                        const double gy = (double(clay[i + size_t(w)]) - double(clay[i - size_t(w)])) / 510.0;
                        const double mag = std::hypot(gx, gy);
                        if (mag >= opts.edgeThreshold * 1.15) {
                            strokeKind[i] = 2;
                            modelLineOn[i] = 1;
                            ++creasePx;
                        }
                    }
                }
            }
        }

        // Write clean vector-crisp ink-on-paper `line-art-<view>.png`!
        std::vector<uint8_t> inkRGB(nPx * 3, 250);
        for (size_t i = 0; i < nPx; ++i) {
            if (ras.tri[i] != 0xffffffffu) {
                inkRGB[i * 3 + 0] = 244; inkRGB[i * 3 + 1] = 243; inkRGB[i * 3 + 2] = 238;
            }
            if (!strokeKind[i]) continue;
            if (strokeKind[i] == 1) { // Silhouette: rich black ink
                inkRGB[i * 3 + 0] = 18; inkRGB[i * 3 + 1] = 18; inkRGB[i * 3 + 2] = 22;
            } else if (strokeKind[i] == 2) { // Crease: warm charcoal ink
                inkRGB[i * 3 + 0] = 52; inkRGB[i * 3 + 1] = 48; inkRGB[i * 3 + 2] = 45;
            } else if (strokeKind[i] == 3) { // Material/part border: deep indigo ink
                inkRGB[i * 3 + 0] = 35; inkRGB[i * 3 + 1] = 65; inkRGB[i * 3 + 2] = 140;
            } else { // Intersection: crimson accent ink
                inkRGB[i * 3 + 0] = 165; inkRGB[i * 3 + 1] = 38; inkRGB[i * 3 + 2] = 38;
            }
        }
        if (!opts.outDir.empty()) {
            writeReviewPNG((fs::path(opts.outDir) / ("line-art-" + ev.cam.name + ".png")).string(), w, h, 3, inkRGB);
        }

        J vRep = {
            {"view", ev.cam.name},
            {"stroke_pixels", {{"silhouette", silPx}, {"crease", creasePx}, {"part_border", borderPx}, {"intersection", interPx}}},
        };

        // When the reference sheet image is available, compute exact bidirectional EDT Chamfer distance & fault boxes!
        if (ev.hasDrawing) {
            std::vector<uint8_t> drawnOn(nPx, 0);
            // Detect background from top/bottom border median & extract artist's Sobel ink/contrast lines
            uint8_t bg[3] = {255, 255, 255};
            {
                std::vector<uint8_t> rs, gs, bs;
                for (int x = 0; x < w; ++x) {
                    for (int y : {0, h - 1}) {
                        const uint8_t* p = &ev.drawingRGBA[(size_t(y) * size_t(w) + size_t(x)) * 4];
                        if (p[3] > 200) rs.push_back(p[0]), gs.push_back(p[1]), bs.push_back(p[2]);
                    }
                }
                if (!rs.empty()) {
                    std::sort(rs.begin(), rs.end()); std::sort(gs.begin(), gs.end()); std::sort(bs.begin(), bs.end());
                    bg[0] = rs[rs.size() / 2]; bg[1] = gs[gs.size() / 2]; bg[2] = bs[bs.size() / 2];
                }
            }
            std::vector<float> lum(nPx, 1.0f);
            std::vector<uint8_t> fig(nPx, 0);
            for (size_t i = 0; i < nPx; ++i) {
                const uint8_t* p = &ev.drawingRGBA[i * 4];
                const int diff = std::max({std::abs(int(p[0]) - int(bg[0])), std::abs(int(p[1]) - int(bg[1])), std::abs(int(p[2]) - int(bg[2]))});
                fig[i] = (p[3] > 40 && diff > 14) ? 1 : 0;
                lum[i] = fig[i] ? float((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / 255.0) : 1.0f;
            }
            for (int y = 1; y + 1 < h; ++y) {
                for (int x = 1; x + 1 < w; ++x) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (fig[i] != fig[i + 1] || fig[i] != fig[i + size_t(w)]) {
                        drawnOn[i] = 1; // drawing silhouette
                        continue;
                    }
                    if (!fig[i]) continue;
                    const double gx = 0.5 * (double(lum[i + 1]) - double(lum[i - 1]));
                    const double gy = 0.5 * (double(lum[i + size_t(w)]) - double(lum[i - size_t(w)]));
                    const double denom = double(lum[i]) + 0.12;
                    if (std::hypot(gx, gy) / denom >= opts.edgeThreshold) {
                        drawnOn[i] = 1;
                    }
                }
            }

            const auto distToDrawn = exactEDT2D(drawnOn, w, h);
            const auto distToModel = exactEDT2D(modelLineOn, w, h);

            double sumM2D = 0.0, sumD2M = 0.0;
            size_t cntM = 0, cntD = 0, hitM = 0, hitD = 0;
            for (size_t i = 0; i < nPx; ++i) {
                if (modelLineOn[i]) {
                    sumM2D += distToDrawn[i];
                    if (distToDrawn[i] <= opts.tolerancePx) ++hitM;
                    ++cntM;
                }
                if (drawnOn[i]) {
                    sumD2M += distToModel[i];
                    if (distToModel[i] <= opts.tolerancePx) ++hitD;
                    ++cntD;
                }
            }
            const double m2dPx = cntM > 0 ? sumM2D / double(cntM) : 0.0;
            const double d2mPx = cntD > 0 ? sumD2M / double(cntD) : 0.0;
            const double symPx = 0.5 * (m2dPx + d2mPx);
            const double prec = cntM > 0 ? double(hitM) / double(cntM) : 0.0;
            const double rec = cntD > 0 ? double(hitD) / double(cntD) : 0.0;
            const double f1 = (prec + rec) > 1e-9 ? (2.0 * prec * rec / (prec + rec)) : 0.0;

            sumSymChamfer += symPx;
            sumF1 += f1;
            ++gradedViewCount;

            // Localize top 8x8 spatial fault tiles!
            struct TileFault {
                double score{};
                int x0{}, y0{}, x1{}, y1{};
                std::string kind;
                double meanDistPx{};
            };
            std::vector<TileFault> faults;
            const int gridN = 8;
            for (int gy = 0; gy < gridN; ++gy) {
                for (int gx = 0; gx < gridN; ++gx) {
                    const int tx0 = (gx * w) / gridN, tx1 = ((gx + 1) * w) / gridN;
                    const int ty0 = (gy * h) / gridN, ty1 = ((gy + 1) * h) / gridN;
                    double missErr = 0.0, extraErr = 0.0;
                    size_t missCnt = 0, extraCnt = 0;
                    for (int y = ty0; y < ty1; ++y) {
                        for (int x = tx0; x < tx1; ++x) {
                            const size_t idx = size_t(y) * size_t(w) + size_t(x);
                            if (drawnOn[idx] && distToModel[idx] > opts.tolerancePx) {
                                missErr += distToModel[idx];
                                ++missCnt;
                            }
                            if (modelLineOn[idx] && distToDrawn[idx] > opts.tolerancePx) {
                                extraErr += distToDrawn[idx];
                                ++extraCnt;
                            }
                        }
                    }
                    if (missCnt >= 18 || extraCnt >= 18) {
                        const bool mostlyMissing = missErr >= extraErr;
                        const double totErr = missErr + extraErr;
                        const double meanD = mostlyMissing ? (missErr / std::max<size_t>(1, missCnt))
                                                           : (extraErr / std::max<size_t>(1, extraCnt));
                        faults.push_back({totErr, tx0, ty0, tx1, ty1,
                                          mostlyMissing ? "missing_drawn_lines" : "unexplained_model_lines", meanD});
                    }
                }
            }
            std::sort(faults.begin(), faults.end(), [](const TileFault& a, const TileFault& b) { return a.score > b.score; });
            J faultJson = J::array();
            for (size_t fi = 0; fi < std::min<size_t>(5, faults.size()); ++fi) {
                faultJson.push_back({
                    {"rect_px", {faults[fi].x0, faults[fi].y0, faults[fi].x1, faults[fi].y1}},
                    {"kind", faults[fi].kind},
                    {"mean_chamfer_px", round3(faults[fi].meanDistPx)},
                });
            }

            vRep["model_to_drawing_chamfer_px"] = round3(m2dPx);
            vRep["drawing_to_model_chamfer_px"] = round3(d2mPx);
            vRep["symmetric_chamfer_px"] = round3(symPx);
            vRep["precision"] = round3(prec);
            vRep["recall"] = round3(rec);
            vRep["line_f1_score"] = round3(f1);
            vRep["top_fault_tiles"] = faultJson;

            // Write 3-panel comparison PNG `[Artist Drawing | 3D Line-Art | Green/Red/Blue Chamfer Overlay]`
            if (!opts.outDir.empty()) {
                const int compW = w * 3;
                std::vector<uint8_t> comp(size_t(compW) * size_t(h) * 3, 24);
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        // Panel 1: Artist drawing
                        uint8_t* p1 = &comp[(size_t(y) * size_t(compW) + size_t(x)) * 3];
                        p1[0] = ev.drawingRGBA[i * 4 + 0];
                        p1[1] = ev.drawingRGBA[i * 4 + 1];
                        p1[2] = ev.drawingRGBA[i * 4 + 2];
                        // Panel 2: 3D Line-Art
                        uint8_t* p2 = &comp[(size_t(y) * size_t(compW) + size_t(w + x)) * 3];
                        p2[0] = inkRGB[i * 3 + 0];
                        p2[1] = inkRGB[i * 3 + 1];
                        p2[2] = inkRGB[i * 3 + 2];
                        // Panel 3: Chamfer overlay (green = matched, red = missing drawn line, blue = unexplained model line)
                        uint8_t* p3 = &comp[(size_t(y) * size_t(compW) + size_t(2 * w + x)) * 3];
                        const uint8_t base = fig[i] ? uint8_t(42 + 95 * lum[i]) : 24;
                        p3[0] = p3[1] = p3[2] = base;
                        if (drawnOn[i] && distToModel[i] <= opts.tolerancePx) {
                            p3[0] = 65; p3[1] = 215; p3[2] = 105; // matched!
                        } else if (drawnOn[i]) {
                            p3[0] = 240; p3[1] = 65; p3[2] = 65; // missing in 3D!
                        } else if (modelLineOn[i] && distToDrawn[i] > opts.tolerancePx) {
                            p3[0] = 75; p3[1] = 145; p3[2] = 250; // extra/unexplained 3D line!
                        }
                    }
                }
            writeReviewPNG((fs::path(opts.outDir) / ("line-art-compare-" + ev.cam.name + ".png")).string(),
                           compW, h, 3, comp);
            }
            vRep["graded"] = true;
        } else {
            vRep["graded"] = false;
            vRep["grading_status"] = "ungraded";
        }
        viewReports.push_back(std::move(vRep));
    }

    const bool isGraded = (gradedViewCount > 0);
    J rep = {
        {"schema", "forge.line-art/1"},
        {"ok", true},
        {"visual_approval", false},
        {"model", modelGlb},
        {"views_evaluated", evalViews.size()},
        {"graded", isGraded},
        {"graded_views", gradedViewCount},
        {"grading_status", isGraded ? "graded" : "ungraded"},
        {"symmetric_chamfer_px", isGraded ? J(round3(sumSymChamfer / double(gradedViewCount))) : J(nullptr)},
        {"line_f1_score", isGraded ? J(round3(sumF1 / double(gradedViewCount))) : J(nullptr)},
        {"views", viewReports},
        {"hint", isGraded
                     ? "Rendered 3D feature strokes and graded exact EDT Chamfer distance + top fault tiles per reference view."
                     : "Ungraded: rendered 3D feature strokes only because no reference views/images were supplied (pass --views VIEWS.json to grade)."},
        {"next_actions", J::array({"sculpt --from-sheet", "reference-critique", "bevel"})},
    };
    if (!isGraded) {
        rep["ungraded_reason"] = "No reference views or drawing images supplied; Chamfer error and F1 score cannot be measured without a reference.";
    }
    return rep;
}

} // namespace forge::blender
