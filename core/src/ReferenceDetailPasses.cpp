#include "forge/ReferenceFinish.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Stream;
using V = std::array<double, 3>;
using XY = std::array<double, 2>;
using Tri = std::array<uint32_t, 3>;

V vSub(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V vAdd(V a, V b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V vScale(V a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double vDot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V vCross(V a, V b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V vUnit(V a) {
    const double l = std::sqrt(vDot(a, a));
    return l > 1e-15 ? V{a[0] / l, a[1] / l, a[2] / l} : V{0, 0, 1};
}
double smoothRamp(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}
double gaussian(double d, double sigma) {
    return sigma > 1e-12 ? std::exp(-0.5 * (d * d) / (sigma * sigma)) : 0.0;
}

struct SheetBasis {
    V right{1, 0, 0}, up{0, 1, 0}, toward{0, 0, 1};
    XY origin{0, 0};
    double ppm{400.0};

    XY project(V p) const {
        return {origin[0] + vDot(p, right) * ppm, origin[1] - vDot(p, up) * ppm};
    }
    double depth(V p) const { return vDot(p, toward); }
};

SheetBasis resolveViewBasis(const J& viewsDoc, const std::string& baseDir, const std::string& viewName,
                            const J& spec, const char* originKey = "origin_px", const char* ppmKey = "pixels_per_m") {
    SheetBasis b;
    bool foundView = false;
    if (viewsDoc.is_object() && viewsDoc.contains("views")) {
        const auto loaded = loadReviewViews(viewsDoc, baseDir, false);
        for (const auto& rv : loaded) {
            if (rv.camera.name == viewName) {
                const V tw = vUnit({rv.camera.towardCamera.x, rv.camera.towardCamera.y, rv.camera.towardCamera.z});
                const V upIn = {rv.camera.up.x, rv.camera.up.y, rv.camera.up.z};
                const V rt = vUnit(vCross(upIn, tw));
                b.toward = tw;
                b.right = rt;
                b.up = vCross(tw, rt);
                b.origin = {rv.camera.originX + rv.cropX, rv.camera.originY + rv.cropY};
                b.ppm = rv.camera.pixelsPerMeter;
                foundView = true;
                break;
            }
        }
    }
    if (!foundView) {
        if (viewName == "rear") {
            b.toward = {0, 0, -1};
            b.right = {-1, 0, 0};
        } else if (viewName == "profile") {
            b.toward = {1, 0, 0};
            b.right = {0, 0, -1};
        }
    }
    if (spec.contains(originKey) && spec.at(originKey).is_array() && spec.at(originKey).size() == 2) {
        b.origin = {spec.at(originKey)[0].get<double>(), spec.at(originKey)[1].get<double>()};
    } else if (spec.contains("camera_origin_px") && spec.at("camera_origin_px").size() == 2) {
        b.origin = {spec.at("camera_origin_px")[0].get<double>(), spec.at("camera_origin_px")[1].get<double>()};
    } else if (spec.contains("origin") && spec.at("origin").size() == 2) {
        b.origin = {spec.at("origin")[0].get<double>(), spec.at("origin")[1].get<double>()};
    }
    if (spec.contains(ppmKey)) b.ppm = spec.at(ppmKey).get<double>();
    else if (spec.contains("pixels_per_meter")) b.ppm = spec.at("pixels_per_meter").get<double>();
    if (b.ppm <= 0) throw std::invalid_argument("Invalid pixels_per_m in detail pass");
    return b;
}

double pointSegmentDist(XY p, XY a, XY b) {
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    const double l2 = dx * dx + dy * dy;
    const double t = l2 > 1e-12 ? std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2, 0.0, 1.0) : 0.0;
    return std::hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

double polylineDist(XY p, const std::vector<XY>& poly, bool closed) {
    double best = std::numeric_limits<double>::infinity();
    if (poly.size() < 2) return best;
    for (size_t i = 0; i + 1 < poly.size(); ++i) best = std::min(best, pointSegmentDist(p, poly[i], poly[i + 1]));
    if (closed && poly.size() >= 3) best = std::min(best, pointSegmentDist(p, poly.back(), poly.front()));
    return best;
}

double signedPolygonDist(XY p, const std::vector<XY>& poly) {
    bool inside = false;
    double best2 = std::numeric_limits<double>::infinity();
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const XY a = poly[j], b = poly[i];
        const double dx = b[0] - a[0], dy = b[1] - a[1];
        const double t = std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / std::max(1e-12, dx * dx + dy * dy), 0.0, 1.0);
        const double ex = p[0] - a[0] - dx * t, ey = p[1] - a[1] - dy * t;
        best2 = std::min(best2, ex * ex + ey * ey);
        if ((a[1] > p[1]) != (b[1] > p[1]) && p[0] < (p[1] - a[1]) * dx / dy + a[0]) inside = !inside;
    }
    return (inside ? 1.0 : -1.0) * std::sqrt(best2);
}

// Rig-aware + static-compatible vertex bundle for local conforming edge refinement and Jacobian frame updates.
struct SurfaceVertex {
    V p{}, n{0, 0, 1}, t{1, 0, 0};
    double hand{1.0};
    XY uv0{}, uv1{};
    std::array<int, 4> joints{{0, 0, 0, 0}};
    std::array<double, 4> weights{{1.0, 0.0, 0.0, 0.0}};
};

struct EditableSurface {
    bool hasTangent{false}, hasUv0{false}, hasUv1{false}, hasSkin{false};
    Stream posS, normS, tanS, uv0S, uv1S, jointS, weightS, idxS;
    std::vector<SurfaceVertex> verts;
    std::vector<Tri> tris;
    bool hasClosureMeta = false;
    J closureMeta = nullptr;
    std::vector<int8_t> triClosureSide; // 0 = original curved skin, +1 = left closure, -1 = right closure, 2 = center closure
    std::vector<std::string> triClosureRole;

    static EditableSurface load(Editor& ed, const J& prim, const J* meshJson = nullptr) {
        EditableSurface s;
        const auto& att = prim.at("attributes");
        s.posS = ed.read(att.at("POSITION"));
        s.normS = ed.read(att.at("NORMAL"));
        s.idxS = ed.read(prim.at("indices"));
        if (att.contains("TANGENT")) {
            s.hasTangent = true;
            s.tanS = ed.read(att.at("TANGENT"));
        }
        if (att.contains("TEXCOORD_0")) {
            s.hasUv0 = true;
            s.uv0S = ed.read(att.at("TEXCOORD_0"));
        }
        if (att.contains("TEXCOORD_1")) {
            s.hasUv1 = true;
            s.uv1S = ed.read(att.at("TEXCOORD_1"));
        }
        if (att.contains("JOINTS_0") && att.contains("WEIGHTS_0")) {
            s.hasSkin = true;
            s.jointS = ed.read(att.at("JOINTS_0"));
            s.weightS = ed.read(att.at("WEIGHTS_0"));
        }
        s.verts.resize(s.posS.count);
        for (size_t i = 0; i < s.posS.count; ++i) {
            auto& v = s.verts[i];
            for (int k = 0; k < 3; ++k) {
                v.p[size_t(k)] = s.posS.at(i, k);
                v.n[size_t(k)] = s.normS.at(i, k);
                if (s.hasTangent) v.t[size_t(k)] = s.tanS.at(i, k);
            }
            if (s.hasTangent) v.hand = s.tanS.at(i, 3);
            if (s.hasUv0) v.uv0 = {s.uv0S.at(i, 0), s.uv0S.at(i, 1)};
            if (s.hasUv1) v.uv1 = {s.uv1S.at(i, 0), s.uv1S.at(i, 1)};
            if (s.hasSkin) {
                for (int k = 0; k < 4; ++k) {
                    v.joints[size_t(k)] = int(std::lround(s.jointS.at(i, k)));
                    v.weights[size_t(k)] = s.weightS.at(i, k);
                }
            }
        }
        s.tris.resize(s.idxS.count / 3);
        for (size_t i = 0; i < s.tris.size(); ++i) {
            s.tris[i] = {uint32_t(s.idxS.at(3 * i, 0)), uint32_t(s.idxS.at(3 * i + 1, 0)), uint32_t(s.idxS.at(3 * i + 2, 0))};
        }
        if (meshJson && meshJson->contains("extras") && (*meshJson)["extras"].is_object() &&
            (*meshJson)["extras"].contains("forge_joint_closures")) {
            const J& jc = (*meshJson)["extras"]["forge_joint_closures"];
            if (jc.contains("closed_surface_faces") && jc["closed_surface_faces"].size() == 2) {
                const size_t f0 = jc["closed_surface_faces"][0].get<size_t>();
                const size_t f1 = std::min(s.tris.size(), jc["closed_surface_faces"][1].get<size_t>());
                if (f0 < f1) {
                    s.hasClosureMeta = true;
                    s.closureMeta = jc;
                    s.triClosureSide.assign(s.tris.size(), 0);
                    s.triClosureRole.assign(s.tris.size(), "");
                    const auto sides = jc.value("face_sides", std::vector<int>{});
                    const auto roles = jc.value("face_roles", std::vector<std::string>{});
                    for (size_t f = f0; f < f1; ++f) {
                        const size_t k = f - f0;
                        int sd = (k < sides.size()) ? sides[k] : 2;
                        if (sd == 0) sd = 2;
                        s.triClosureSide[f] = int8_t(sd);
                        s.triClosureRole[f] = (k < roles.size()) ? roles[k] : std::string("closure");
                    }
                }
            }
        }
        return s;
    }

    SurfaceVertex midpoint(const SurfaceVertex& a, const SurfaceVertex& b) const {
        SurfaceVertex v{};
        for (size_t k = 0; k < 3; ++k) {
            v.p[k] = double(float(0.5 * (a.p[k] + b.p[k])));
            v.n[k] = 0.5 * (a.n[k] + b.n[k]);
            v.t[k] = 0.5 * (a.t[k] + b.t[k]);
        }
        v.n = vUnit(v.n);
        if (hasTangent) {
            const double along = vDot(v.n, v.t);
            v.t = vSub(v.t, vScale(v.n, along));
            const double tl = std::sqrt(vDot(v.t, v.t));
            v.t = tl > 1e-8 ? vScale(v.t, 1.0 / tl) : vUnit(a.t);
            v.hand = a.hand;
        }
        v.uv0 = {0.5 * (a.uv0[0] + b.uv0[0]), 0.5 * (a.uv0[1] + b.uv0[1])};
        v.uv1 = {0.5 * (a.uv1[0] + b.uv1[0]), 0.5 * (a.uv1[1] + b.uv1[1])};
        if (hasSkin) {
            std::map<int, double> inf;
            for (const auto* src : {&a, &b})
                for (size_t k = 0; k < 4; ++k)
                    if (src->weights[k] > 0) inf[src->joints[k]] += 0.5 * src->weights[k];
            std::vector<std::pair<int, double>> ranked(inf.begin(), inf.end());
            std::stable_sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) { return lhs.second > rhs.second; });
            double sum = 0;
            v.joints = {0, 0, 0, 0};
            v.weights = {0, 0, 0, 0};
            for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) {
                v.joints[k] = ranked[k].first;
                v.weights[k] = ranked[k].second;
                sum += ranked[k].second;
            }
            if (sum > 0)
                for (double& w : v.weights) w /= sum;
            else
                v.weights[0] = 1.0;
        }
        return v;
    }

    template <typename EdgePredicate>
    void refine(double maxEdgeM, int maxPasses, EdgePredicate&& shouldSplit) {
        using GeomEdge = std::pair<V, V>;
        const double limit2 = maxEdgeM * maxEdgeM;
        for (int pass = 0; pass < maxPasses; ++pass) {
            std::set<GeomEdge> split;
            for (const auto& t : tris) {
                for (size_t i = 0; i < 3; ++i) {
                    const V a = verts[t[i]].p, b = verts[t[(i + 1) % 3]].p;
                    const V ab = vSub(a, b);
                    if (vDot(ab, ab) <= limit2) continue;
                    bool requested = false;
                    if constexpr (std::is_invocable_v<EdgePredicate, const SurfaceVertex&, const SurfaceVertex&>)
                        requested = shouldSplit(verts[t[i]], verts[t[(i + 1) % 3]]);
                    else
                        requested = shouldSplit(a, b);
                    if (requested) split.insert(std::minmax(a, b));
                }
            }
            if (split.empty()) return;
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> ids;
            std::vector<Tri> next;
            std::vector<int8_t> nextSide;
            std::vector<std::string> nextRole;
            next.reserve(tris.size() + split.size() * 2);
            if (hasClosureMeta) {
                nextSide.reserve(tris.size() + split.size() * 2);
                nextRole.reserve(tris.size() + split.size() * 2);
            }
            auto emitTri = [&](const Tri& tri, size_t srcIdx) {
                next.push_back(tri);
                if (hasClosureMeta) {
                    nextSide.push_back(triClosureSide[srcIdx]);
                    nextRole.push_back(triClosureRole[srcIdx]);
                }
            };
            for (size_t ti = 0; ti < tris.size(); ++ti) {
                const auto& t = tris[ti];
                int m[3] = {-1, -1, -1};
                int n = 0;
                for (size_t i = 0; i < 3; ++i) {
                    const uint32_t a = t[i], b = t[(i + 1) % 3];
                    if (!split.count(std::minmax(verts[a].p, verts[b].p))) continue;
                    const auto key = std::minmax(a, b);
                    auto found = ids.find(key);
                    if (found == ids.end()) {
                        const uint32_t mid = uint32_t(verts.size());
                        verts.push_back(midpoint(verts[a], verts[b]));
                        found = ids.emplace(key, mid).first;
                    }
                    m[i] = int(found->second);
                    ++n;
                }
                if (n == 0) {
                    emitTri(t, ti);
                    continue;
                }
                if (n == 3) {
                    for (size_t i = 0; i < 3; ++i) emitTri({t[i], uint32_t(m[i]), uint32_t(m[(i + 2) % 3])}, ti);
                    emitTri({uint32_t(m[0]), uint32_t(m[1]), uint32_t(m[2])}, ti);
                    continue;
                }
                size_t k = 0;
                while (m[k] < 0 || (n == 2 && m[(k + 1) % 3] < 0)) ++k;
                const uint32_t a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3], ab = uint32_t(m[k]);
                if (n == 1) {
                    emitTri({a, ab, c}, ti);
                    emitTri({ab, b, c}, ti);
                    continue;
                }
                const uint32_t bc = uint32_t(m[(k + 1) % 3]);
                emitTri({ab, b, bc}, ti);
                const V d = vSub(verts[ab].p, verts[c].p), e = vSub(verts[a].p, verts[bc].p);
                if (vDot(d, d) < vDot(e, e)) {
                    emitTri({a, ab, c}, ti);
                    emitTri({ab, bc, c}, ti);
                } else {
                    emitTri({a, ab, bc}, ti);
                    emitTri({a, bc, c}, ti);
                }
            }
            tris = std::move(next);
            if (hasClosureMeta) {
                triClosureSide = std::move(nextSide);
                triClosureRole = std::move(nextRole);
            }
        }
    }

    template <typename WarpFn>
    size_t applyJacobianWarp(WarpFn&& warp, double* minAlong = nullptr, double* maxAlong = nullptr, V measureAxis = {0, 0, 1},
                             size_t* outReversedFaces = nullptr) {
        std::vector<V> beforePos(verts.size());
        for (size_t i = 0; i < verts.size(); ++i) beforePos[i] = verts[i].p;

        auto countFlips = [&](const std::vector<V>& candPos, const std::vector<uint8_t>& moved) -> size_t {
            size_t flips = 0;
            for (const auto& tri : tris) {
                if (!moved[tri[0]] && !moved[tri[1]] && !moved[tri[2]]) continue;
                const V oldN = vCross(vSub(beforePos[tri[1]], beforePos[tri[0]]), vSub(beforePos[tri[2]], beforePos[tri[0]]));
                if (vDot(oldN, oldN) <= 1e-18) continue;
                const V newN = vCross(vSub(candPos[tri[1]], candPos[tri[0]]), vSub(candPos[tri[2]], candPos[tri[0]]));
                if (vDot(oldN, newN) <= 0.0) ++flips;
            }
            return flips;
        };

        // Guard thin faces against orientation reversal by damping displacement scale if any modified triangle flips.
        double dampScale = 1.0;
        std::vector<V> targetPos(verts.size());
        std::vector<uint8_t> movedMask(verts.size(), 0);
        size_t flips = 0;
        for (int attempt = 0; attempt < 6; ++attempt) {
            std::fill(movedMask.begin(), movedMask.end(), 0);
            for (size_t vi = 0; vi < verts.size(); ++vi) {
                const V p = beforePos[vi];
                V raw{};
                if constexpr (std::is_invocable_v<WarpFn, V, const SurfaceVertex&>)
                    raw = warp(p, verts[vi]);
                else
                    raw = warp(p);
                const V d = vScale(vSub(raw, p), dampScale);
                targetPos[vi] = vAdd(p, d);
                if (targetPos[vi] != p) movedMask[vi] = 1;
            }
            flips = countFlips(targetPos, movedMask);
            if (flips == 0) break;
            dampScale *= 0.72;
        }
        if (outReversedFaces) *outReversedFaces = flips;

        size_t changed = 0;
        const double step = 0.00005;
        for (size_t vi = 0; vi < verts.size(); ++vi) {
            auto& vtx = verts[vi];
            const V p = beforePos[vi];
            auto mapPoint = [&](const V& point) {
                V raw{};
                if constexpr (std::is_invocable_v<WarpFn, V, const SurfaceVertex&>)
                    raw = warp(point, vtx);
                else
                    raw = warp(point);
                return vAdd(point, vScale(vSub(raw, point), dampScale));
            };
            const V after = targetPos[vi];
            if (after == p) continue;
            std::array<V, 3> grad{};
            for (size_t k = 0; k < 3; ++k) {
                V a = p, b = p;
                a[k] += step;
                b[k] -= step;
                grad[k] = vScale(vSub(mapPoint(a), mapPoint(b)), 1.0 / (2.0 * step));
            }
            const std::array<V, 3> co = {vCross(grad[1], grad[2]), vCross(grad[2], grad[0]), vCross(grad[0], grad[1])};
            V n{}, t{};
            for (size_t k = 0; k < 3; ++k)
                for (size_t m = 0; m < 3; ++m) {
                    n[k] += co[m][k] * vtx.n[m];
                    if (hasTangent) t[k] += grad[m][k] * vtx.t[m];
                }
            n = vUnit(n);
            vtx.n = n;
            if (hasTangent) {
                const double along = vDot(n, t);
                t = vSub(t, vScale(n, along));
                const double tl = std::sqrt(vDot(t, t));
                if (tl > 1e-8) vtx.t = vScale(t, 1.0 / tl);
            }
            const double delta = vDot(vSub(after, p), measureAxis);
            if (minAlong) *minAlong = std::min(*minAlong, delta);
            if (maxAlong) *maxAlong = std::max(*maxAlong, delta);
            vtx.p = after;
            ++changed;
        }
        return changed;
    }

    void writeBack(Editor& ed, J& prim, J* meshJson = nullptr) {
        auto reset = [&](Stream& s) {
            s.count = verts.size();
            s.values.clear();
        };
        reset(posS);
        reset(normS);
        if (hasTangent) reset(tanS);
        if (hasUv0) reset(uv0S);
        if (hasUv1) reset(uv1S);
        if (hasSkin) {
            reset(jointS);
            reset(weightS);
        }
        for (const auto& q : verts) {
            posS.values.insert(posS.values.end(), q.p.begin(), q.p.end());
            normS.values.insert(normS.values.end(), q.n.begin(), q.n.end());
            if (hasTangent) {
                tanS.values.insert(tanS.values.end(), q.t.begin(), q.t.end());
                tanS.values.push_back(q.hand);
            }
            if (hasUv0) uv0S.values.insert(uv0S.values.end(), q.uv0.begin(), q.uv0.end());
            if (hasUv1) uv1S.values.insert(uv1S.values.end(), q.uv1.begin(), q.uv1.end());
            if (hasSkin) {
                for (int j : q.joints) jointS.values.push_back(double(j));
                weightS.values.insert(weightS.values.end(), q.weights.begin(), q.weights.end());
            }
        }
        std::vector<uint32_t> idx;
        idx.reserve(tris.size() * 3);
        for (const auto& t : tris) idx.insert(idx.end(), t.begin(), t.end());
        auto& att = prim["attributes"];
        att["POSITION"] = ed.add(posS, 34962, true);
        att["NORMAL"] = ed.add(normS, 34962);
        if (hasTangent) att["TANGENT"] = ed.add(tanS, 34962);
        if (hasUv0) att["TEXCOORD_0"] = ed.add(uv0S, 34962);
        if (hasUv1) att["TEXCOORD_1"] = ed.add(uv1S, 34962);
        if (hasSkin) {
            att["JOINTS_0"] = ed.add(jointS, 34962);
            att["WEIGHTS_0"] = ed.add(weightS, 34962);
        }
        prim["indices"] = ed.addIndices(idx, verts.size());
        if (hasClosureMeta && meshJson) {
            size_t firstCap = tris.size(), lastCap = 0;
            std::vector<int> outSides;
            std::vector<std::string> outRoles;
            for (size_t ti = 0; ti < tris.size(); ++ti) {
                if (triClosureSide[ti] != 0) {
                    firstCap = std::min(firstCap, ti);
                    lastCap = std::max(lastCap, ti + 1);
                }
            }
            if (firstCap < lastCap) {
                for (size_t ti = firstCap; ti < lastCap; ++ti) {
                    const int sd = triClosureSide[ti] == 2 ? 0 : int(triClosureSide[ti]);
                    outSides.push_back(sd);
                    outRoles.push_back(triClosureRole[ti]);
                }
                closureMeta["original_skin_face_count"] = firstCap;
                closureMeta["closed_surface_faces"] = {firstCap, lastCap};
                closureMeta["face_sides"] = std::move(outSides);
                closureMeta["face_roles"] = std::move(outRoles);
                (*meshJson)["extras"]["forge_joint_closures"] = closureMeta;
            }
        }
    }
};

// Apply a point warp; if it would turn any face inside out, retry at 70% strength (up to five times) instead of
// failing the build. Finer or more even bodies (subdivision levels, normals-fit) make full-strength relief fold more
// often; a slightly gentler fold is better than no model.
template <class F>
size_t warpGently(EditableSurface& surf, F&& warp, double* minAlong, double* maxAlong, size_t* reversed, double* strengthUsed) {
    const EditableSurface before = surf;
    double s = 1.0;
    size_t changed = 0;
    for (int attempt = 0; attempt < 6; ++attempt) {
        *reversed = 0;
        changed = surf.applyJacobianWarp(
            [&](V p) {
                const V q = warp(p);
                return V{p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s, p[2] + (q[2] - p[2]) * s};
            },
            minAlong, maxAlong, {0, 0, 1}, reversed);
        if (*reversed == 0 || attempt == 5) break;
        surf = before;
        s *= 0.7;
    }
    if (strengthUsed) *strengthUsed = s;
    return changed;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Scute / Plate Seam Refinement & Channel Relief
// ---------------------------------------------------------------------------
nlohmann::json applyScuteRelief(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyScuteRelief requires a non-empty spec");
    Editor ed(inputGlb);
    const std::string meshName = spec.is_object() ? spec.value("mesh", std::string("body")) : std::string("body");

    struct ScuteFootprint {
        std::string name;
        std::vector<XY> poly;
        std::array<double, 4> bounds{1e9, 1e9, -1e9, -1e9};
        double riseM{0.0}, shoulderPx{8.0};
        size_t count{0};
        double peakM{0.0};

        explicit ScuteFootprint(std::string n, std::vector<XY> p, double rise, double sh)
            : name(std::move(n)), poly(std::move(p)), riseM(rise), shoulderPx(sh) {
            if (poly.size() < 3) throw std::invalid_argument("scute_relief plate polygon needs >= 3 points");
            for (const XY& q : poly) {
                bounds[0] = std::min(bounds[0], q[0]);
                bounds[1] = std::min(bounds[1], q[1]);
                bounds[2] = std::max(bounds[2], q[0]);
                bounds[3] = std::max(bounds[3], q[1]);
            }
        }
        bool near(XY p, double margin = 0.0) const {
            return p[0] >= bounds[0] - margin && p[1] >= bounds[1] - margin &&
                   p[0] <= bounds[2] + margin && p[1] <= bounds[3] + margin;
        }
    };

    struct ScuteViewSpec {
        std::string name;
        SheetBasis basis;
        double featherPx{7.5};
        std::array<double, 2> depthFadeM{0.11, 0.175};
        std::vector<ScuteFootprint> scutes;
        std::vector<ScuteFootprint> excludes;
        std::vector<std::vector<XY>> seams;
        std::array<double, 4> seamBounds{1e9, 1e9, -1e9, -1e9};
    };

    std::vector<ScuteViewSpec> scuteViews;
    if (spec.is_object() && spec.contains("views") && spec.at("views").is_array()) {
        for (const auto& v : spec.at("views")) {
            ScuteViewSpec sv;
            sv.name = v.at("name").get<std::string>();
            sv.basis = resolveViewBasis(views, baseDir, sv.name, v, "origin", "pixels_per_m");
            if (v.contains("direction")) {
                const double dir = v.at("direction").get<double>();
                sv.basis.toward = {0.0, 0.0, dir >= 0.0 ? 1.0 : -1.0};
                sv.basis.right = {dir >= 0.0 ? 1.0 : -1.0, 0.0, 0.0};
                sv.basis.up = {0.0, 1.0, 0.0};
            }
            sv.featherPx = v.value("occlusion_feather_px", 7.5);
            if (v.contains("depth_fade_m") && v.at("depth_fade_m").size() == 2) {
                sv.depthFadeM = v.at("depth_fade_m").get<std::array<double, 2>>();
            }
            if (v.contains("exclude")) {
                for (const auto& ex : v.at("exclude")) {
                    const auto poly = (ex.is_object() && ex.contains("polygon")) ? ex.at("polygon").get<std::vector<XY>>()
                                                                                 : ex.get<std::vector<XY>>();
                    sv.excludes.emplace_back("exclude", poly, 0.0, 1.0);
                }
            }
            if (v.contains("plates")) {
                for (const auto& pl : v.at("plates")) {
                    sv.scutes.emplace_back(pl.value("name", std::string("plate")),
                                           pl.at("polygon").get<std::vector<XY>>(),
                                           pl.at("rise_mm").get<double>() * 0.001,
                                           pl.value("shoulder_px", 8.0));
                }
            }
            if (v.contains("seams")) {
                for (const auto& s : v.at("seams")) {
                    auto line = s.get<std::vector<XY>>();
                    for (const XY& pt : line) {
                        sv.seamBounds[0] = std::min(sv.seamBounds[0], pt[0]);
                        sv.seamBounds[1] = std::min(sv.seamBounds[1], pt[1]);
                        sv.seamBounds[2] = std::max(sv.seamBounds[2], pt[0]);
                        sv.seamBounds[3] = std::max(sv.seamBounds[3], pt[1]);
                    }
                    sv.seams.push_back(std::move(line));
                }
            }
            scuteViews.push_back(std::move(sv));
        }
    } else {
        ScuteViewSpec sv;
        sv.name = spec.value("view", std::string("rear"));
        sv.basis = resolveViewBasis(views, baseDir, sv.name, spec);
        sv.featherPx = spec.value("occlusion_feather_px", 5.0);
        sv.depthFadeM = spec.value("toward_fade_m", std::array<double, 2>{0.02, 0.09});
        if (spec.contains("perimeter")) {
            sv.scutes.emplace_back("perimeter", spec.at("perimeter").get<std::vector<XY>>(),
                                   spec.value("crown_mm", 1.8) * 0.001, spec.value("crown_band_px", 15.0));
        }
        if (spec.contains("exclude")) {
            for (const auto& ex : spec.at("exclude")) {
                const auto poly = (ex.is_object() && ex.contains("polygon")) ? ex.at("polygon").get<std::vector<XY>>()
                                                                             : ex.get<std::vector<XY>>();
                sv.excludes.emplace_back("exclude", poly, 0.0, 1.0);
            }
        }
        if (spec.contains("seams")) {
            for (const auto& s : spec.at("seams")) {
                auto line = s.get<std::vector<XY>>();
                for (const XY& pt : line) {
                    sv.seamBounds[0] = std::min(sv.seamBounds[0], pt[0]);
                    sv.seamBounds[1] = std::min(sv.seamBounds[1], pt[1]);
                    sv.seamBounds[2] = std::max(sv.seamBounds[2], pt[0]);
                    sv.seamBounds[3] = std::max(sv.seamBounds[3], pt[1]);
                }
                sv.seams.push_back(std::move(line));
            }
        }
        scuteViews.push_back(std::move(sv));
    }

    const double maxEdgeM = spec.is_object() ? spec.value("max_edge_mm", 8.0) * 0.001 : 0.008;
    const int refinePasses = spec.is_object() ? spec.value("subdivide_passes", 3) : 3;

    auto rotateBetween = [](V v, V a, V b) -> V {
        a = vUnit(a);
        b = vUnit(b);
        const double d = vDot(a, b);
        if (d < -0.9999 || vDot(a, a) < 0.99 || vDot(b, b) < 0.99) return v;
        const V axis = vCross(a, b), c1 = vCross(axis, v), c2 = vCross(axis, c1);
        for (size_t k = 0; k < 3; ++k) v[k] += c1[k] + c2[k] / (1.0 + d);
        return vUnit(v);
    };

    bool foundMesh = false;
    size_t oldFaces = 0, newFaces = 0, changedVerts = 0;
    for (auto& mesh : ed.json.at("meshes")) {
        if (mesh.value("name", std::string()) != meshName) continue;
        foundMesh = true;
        auto& prim = mesh.at("primitives").at(0);
        EditableSurface surf = EditableSurface::load(ed, prim, &mesh);
        oldFaces = surf.tris.size();

        surf.refine(maxEdgeM, refinePasses, [&](V a, V b) {
            for (const auto& sv : scuteViews) {
                if (sv.seams.empty()) continue;
                if (std::max(sv.basis.depth(a), sv.basis.depth(b)) < sv.depthFadeM[0] + 0.02) continue;
                const XY pa = sv.basis.project(a), pb = sv.basis.project(b);
                const XY mid = {0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])};
                const double margin = 12.0 + 0.5 * std::hypot(pb[0] - pa[0], pb[1] - pa[1]);
                if (mid[0] < sv.seamBounds[0] - margin || mid[0] > sv.seamBounds[2] + margin ||
                    mid[1] < sv.seamBounds[1] - margin || mid[1] > sv.seamBounds[3] + margin)
                    continue;
                for (const auto& line : sv.seams)
                    if (polylineDist(mid, line, false) < margin) return true;
            }
            return false;
        });
        newFaces = surf.tris.size();

        std::vector<V> before(surf.verts.size()), after(surf.verts.size());
        for (size_t i = 0; i < surf.verts.size(); ++i) {
            const V v = before[i] = surf.verts[i].p;
            V delta{0, 0, 0};
            for (auto& sv : scuteViews) {
                const double dToward = sv.basis.depth(v);
                const double side = smoothRamp((dToward - sv.depthFadeM[0]) / std::max(1e-5, sv.depthFadeM[1] - sv.depthFadeM[0]));
                if (side <= 0.0) continue;
                const XY uv = sv.basis.project(v);
                double guard = 1.0;
                for (const auto& ex : sv.excludes)
                    if (ex.near(uv, sv.featherPx))
                        guard = std::min(guard, smoothRamp(-signedPolygonDist(uv, ex.poly) / std::max(0.5, sv.featherPx)));
                if (guard <= 0.0) continue;

                double peak = 0.0;
                for (auto& sc : sv.scutes) {
                    if (!sc.near(uv)) continue;
                    const double d = signedPolygonDist(uv, sc.poly);
                    if (d <= 0.0) continue;
                    const double profile = 0.70 * smoothRamp(d / sc.shoulderPx) + 0.30 * smoothRamp(d / (sc.shoulderPx * 3.6));
                    const double h = side * guard * sc.riseM * profile;
                    if (h > 1e-7) {
                        sc.count++;
                        sc.peakM = std::max(sc.peakM, h);
                    }
                    peak = std::max(peak, h);
                }
                if (!sv.seams.empty() && uv[0] >= sv.seamBounds[0] - 16.0 && uv[0] <= sv.seamBounds[2] + 16.0 &&
                    uv[1] >= sv.seamBounds[1] - 16.0 && uv[1] <= sv.seamBounds[3] + 16.0) {
                    double dist = 1e6;
                    for (const auto& line : sv.seams) dist = std::min(dist, polylineDist(uv, line, false));
                    if (dist < 15.0) {
                        const double trough = std::exp(-0.5 * std::pow(dist / 2.30, 2.0));
                        const double shoulder = std::exp(-0.5 * std::pow((dist - 5.8) / 2.35, 2.0));
                        peak += guard * side * (0.0040 * shoulder - 0.0039 * trough) * smoothRamp((15.0 - dist) / 4.0);
                    }
                }
                delta = vAdd(delta, vScale(sv.basis.toward, peak));
            }
            after[i] = {double(float(v[0] + delta[0])), double(float(v[1] + delta[1])), double(float(v[2] + delta[2]))};
            if (after[i] != before[i]) ++changedVerts;
        }

        std::map<V, std::array<V, 2>> faceNormals;
        std::set<V> affected;
        for (const auto& t : surf.tris) {
            const uint32_t a = t[0], b = t[1], c = t[2];
            const V oldFace = vCross(vSub(before[b], before[a]), vSub(before[c], before[a]));
            const V newFace = vCross(vSub(after[b], after[a]), vSub(after[c], after[a]));
            for (uint32_t id : {a, b, c}) {
                auto& sums = faceNormals[before[id]];
                sums[0] = vAdd(sums[0], oldFace);
                sums[1] = vAdd(sums[1], newFace);
                if (oldFace != newFace) affected.insert(before[id]);
            }
        }
        for (size_t i = 0; i < surf.verts.size(); ++i) {
            surf.verts[i].p = after[i];
            if (!affected.count(before[i])) continue;
            const auto& sums = faceNormals.at(before[i]);
            surf.verts[i].n = rotateBetween(surf.verts[i].n, sums[0], sums[1]);
            if (surf.hasTangent) surf.verts[i].t = rotateBetween(surf.verts[i].t, sums[0], sums[1]);
        }
        surf.writeBack(ed, prim, &mesh);
        mesh["extras"]["forge_scute_relief"] = true;
    }
    if (!foundMesh || !changedVerts) throw std::runtime_error("scute_relief: no vertices modified on " + meshName);

    J plateReports = J::array();
    for (const auto& sv : scuteViews)
        for (const auto& sc : sv.scutes)
            plateReports.push_back({{"view", sv.name}, {"name", sc.name}, {"changed_vertices", sc.count}, {"max_displacement_mm", sc.peakM * 1000.0}});

    ed.write(outputGlb);
    return {{"schema", "forge.scute-relief/1"},
            {"ok", true},
            {"mesh", meshName},
            {"old_faces", oldFaces},
            {"new_faces", newFaces},
            {"changed_vertex_records", changedVerts},
            {"plates", plateReports}};
}

// ---------------------------------------------------------------------------
// 2. Hood / Rim Brow Welt & Underside Recess
// ---------------------------------------------------------------------------
nlohmann::json applyHoodOpenings(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                 const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyHoodOpenings requires a non-empty spec");
    const J items = spec.is_array() ? spec : J::array({spec});
    Editor ed(inputGlb);
    J reports = J::array();

    for (const auto& item : items) {
        const std::string meshName = item.value("mesh", std::string("body"));
        const std::string viewName = item.value("view", std::string("front"));
        const SheetBasis basis = resolveViewBasis(views, baseDir, viewName, item);
        const auto border = item.at("opening").get<std::vector<XY>>();
        const auto guardPoly = (item.contains("guard") ? item.at("guard") : item.at("muzzle_guard")).get<std::vector<XY>>();
        if (border.size() < 3 || guardPoly.size() < 3) throw std::invalid_argument("hood_openings requires opening and guard polygons");

        double xmin = 1e9, ymin = 1e9, xmax = -1e9, ymax = -1e9;
        for (const XY& pt : border) {
            xmin = std::min(xmin, pt[0]);
            xmax = std::max(xmax, pt[0]);
            ymin = std::min(ymin, pt[1]);
            ymax = std::max(ymax, pt[1]);
        }

        const std::array<double, 2> zFade = item.value("front_fade_z_m", std::array<double, 2>{0.02, 0.085});
        const std::array<double, 2> yFade = item.value("root_fade_y_px", std::array<double, 2>{ymax - 8.0, ymax + 16.0});
        const double lipM = item.at("lip_mm").get<double>() * 0.001;
        const double insetM = item.at("underhang_mm").get<double>() * 0.001;
        const double widthPx = item.value("return_width_px", 9.0);
        if (zFade[0] >= zFade[1] || yFade[0] >= yFade[1] || widthPx <= 0)
            throw std::invalid_argument("Invalid hood_openings fade/width parameters");

        auto shiftAt = [&](V v) -> double {
            const double dToward = basis.depth(v);
            const XY p = basis.project(v);
            if (dToward <= zFade[0] || p[1] < ymin - 40.0 || p[1] >= yFade[1] || p[0] < xmin - 45.0 || p[0] > xmax + 45.0)
                return 0.0;
            const double d = signedPolygonDist(p, border);
            if (d < -11.0 || d > 37.0) return 0.0;
            const double support = smoothRamp((dToward - zFade[0]) / (zFade[1] - zFade[0])) *
                                   smoothRamp((yFade[1] - p[1]) / (yFade[1] - yFade[0]));
            const double headGuard = smoothRamp(-signedPolygonDist(p, guardPoly) / 5.0);
            const double welt = lipM * std::exp(-0.5 * std::pow((d + 2.0) / 2.45, 2.0));
            const double ret = insetM * smoothRamp((d + 0.3) / 4.3) *
                               std::exp(-0.5 * std::pow((d - 5.0) / widthPx, 2.0)) *
                               smoothRamp((37.0 - d) / 7.0);
            return support * (welt - headGuard * ret);
        };

        auto rotateFrameVec = [](Stream& s, size_t idx, V before, V after) {
            before = vUnit(before);
            after = vUnit(after);
            const V a = vCross(before, after);
            V v = {s.at(idx, 0), s.at(idx, 1), s.at(idx, 2)};
            const V t = vCross(a, v), u = vCross(a, t);
            const double k = 1.0 + vDot(before, after);
            if (k < 1e-6) return;
            for (size_t j = 0; j < 3; ++j) v[j] += t[j] + u[j] / k;
            v = vUnit(v);
            for (int j = 0; j < 3; ++j) s.at(idx, j) = v[size_t(j)];
        };

        size_t changed = 0;
        double minShift = 0.0, maxShift = 0.0;
        for (auto& m : ed.json.at("meshes")) {
            if (m.value("name", std::string()) != meshName) continue;
            for (auto& prim : m.at("primitives")) {
                auto& attr = prim.at("attributes");
                auto p = ed.read(attr.at("POSITION"));
                auto n = ed.read(attr.at("NORMAL"));
                auto indices = ed.read(prim.at("indices"));
                auto q = p;
                std::optional<Stream> t;
                if (attr.contains("TANGENT")) t = ed.read(attr.at("TANGENT"));
                std::map<V, std::array<V, 2>> normalSums;
                std::set<V> touched;
                for (size_t i = 0; i < p.count; ++i) {
                    const V pv = {p.at(i, 0), p.at(i, 1), p.at(i, 2)};
                    const double dz = shiftAt(pv);
                    if (std::abs(dz) < 1e-8) continue;
                    const V qv = vAdd(pv, vScale(basis.toward, dz));
                    for (int k = 0; k < 3; ++k) q.at(i, k) = qv[size_t(k)];
                    ++changed;
                    minShift = std::min(minShift, dz);
                    maxShift = std::max(maxShift, dz);
                }
                for (size_t i = 0; i + 2 < indices.count; i += 3) {
                    const size_t ia = size_t(indices.at(i, 0)), ib = size_t(indices.at(i + 1, 0)), ic = size_t(indices.at(i + 2, 0));
                    const V pa = {p.at(ia, 0), p.at(ia, 1), p.at(ia, 2)};
                    const V pb = {p.at(ib, 0), p.at(ib, 1), p.at(ib, 2)};
                    const V pc = {p.at(ic, 0), p.at(ic, 1), p.at(ic, 2)};
                    const V qa = {q.at(ia, 0), q.at(ia, 1), q.at(ia, 2)};
                    const V qb = {q.at(ib, 0), q.at(ib, 1), q.at(ib, 2)};
                    const V qc = {q.at(ic, 0), q.at(ic, 1), q.at(ic, 2)};
                    const V oldN = vCross(vSub(pb, pa), vSub(pc, pa));
                    const V curN = vCross(vSub(qb, qa), vSub(qc, qa));
                    for (const V& key : {pa, pb, pc}) {
                        if (oldN != curN) touched.insert(key);
                        auto& sums = normalSums[key];
                        sums[0] = vAdd(sums[0], oldN);
                        sums[1] = vAdd(sums[1], curN);
                    }
                }
                for (size_t i = 0; i < p.count; ++i) {
                    const V pv = {p.at(i, 0), p.at(i, 1), p.at(i, 2)};
                    if (!touched.count(pv)) continue;
                    const auto& sums = normalSums.at(pv);
                    rotateFrameVec(n, i, sums[0], sums[1]);
                    if (t) rotateFrameVec(*t, i, sums[0], sums[1]);
                }
                attr["POSITION"] = ed.add(q, 34962, true);
                attr["NORMAL"] = ed.add(n, 34962);
                if (t) attr["TANGENT"] = ed.add(*t, 34962);
            }
            m["extras"]["forge_hood_opening"] = true;
        }
        if (!changed) throw std::runtime_error("hood_openings did not intersect mesh " + meshName);
        reports.push_back({{"mesh", meshName},
                           {"changed_vertex_records", changed},
                           {"largest_inset_mm", -1000.0 * minShift},
                           {"largest_lip_buildup_mm", 1000.0 * maxShift}});
    }

    ed.write(outputGlb);
    return {{"schema", "forge.hood-openings/1"}, {"ok", true}, {"openings", reports}};
}

// ---------------------------------------------------------------------------
// 3. Circumferential Limb Wraps & Gathers
// ---------------------------------------------------------------------------
nlohmann::json applyLimbWraps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                              const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyLimbWraps requires a non-empty spec");
    if (spec.is_array()) {
        J passes = J::array();
        std::string curIn = inputGlb;
        const std::filesystem::path outP(outputGlb);
        const std::string tmpPath = (outP.parent_path() / (outP.stem().string() + "-wrap-tmp.glb")).string();
        for (size_t i = 0; i < spec.size(); ++i) {
            const std::string dst = (i + 1 == spec.size()) ? outputGlb : tmpPath;
            passes.push_back(applyLimbWraps(curIn, views, baseDir, spec[i], dst));
            curIn = dst;
        }
        if (spec.size() > 1 && std::filesystem::exists(tmpPath)) std::filesystem::remove(tmpPath);
        return {{"schema", "forge.limb-wraps/1"}, {"ok", true}, {"passes", passes}};
    }
    const std::string meshName = spec.value("mesh", std::string("body"));
    const SheetBasis frontBasis = resolveViewBasis(views, baseDir, spec.value("view", std::string("front")), spec);
    const double ppm = spec.value("pixels_per_m", frontBasis.ppm);
    const double originY = spec.value("origin_y", frontBasis.origin[1]);
    const double edgeM = spec.value("edge_mm", 3.5) * 0.001;

    struct ReturnLine {
        std::array<double, 4> row{};
        double lip{}, cut{}, width{}, innerFade{};
        double at(double sine, double cosine) const {
            const double mean = 0.25 * (row[0] + row[1] + row[2] + row[3]);
            const double twice = 0.25 * (row[0] + row[2] - row[1] - row[3]);
            return mean + 0.5 * (row[0] - row[2]) * cosine + 0.5 * (row[1] - row[3]) * sine + twice * (cosine * cosine - sine * sine);
        }
    };
    struct LimbSpec {
        int sign{1};
        std::vector<std::array<double, 5>> sections;
        std::vector<ReturnLine> returns;
        double minRow{1e9}, maxRow{-1e9};

        std::array<double, 5> sectionAt(double row) const {
            auto it = std::upper_bound(sections.begin(), sections.end(), row,
                                       [](double r, const std::array<double, 5>& s) { return r < s[0]; });
            const size_t hi = std::clamp<size_t>(size_t(it - sections.begin()), 1, sections.size() - 1);
            const auto& a = sections[hi - 1];
            const auto& b = sections[hi];
            const double t = std::clamp((row - a[0]) / std::max(1e-9, b[0] - a[0]), 0.0, 1.0);
            std::array<double, 5> out{};
            for (size_t i = 0; i < 5; ++i) out[i] = a[i] + t * (b[i] - a[i]);
            return out;
        }
    };

    const auto& limbsJson = spec.contains("limbs") ? spec.at("limbs") : spec.at("legs");
    std::vector<LimbSpec> limbs;
    double globalMinRow = 1e9, globalMaxRow = -1e9;
    for (const auto& item : limbsJson) {
        LimbSpec l;
        l.sign = item.value("x_sign", 1);
        l.sections = item.at("sections").get<std::vector<std::array<double, 5>>>();
        if (l.sections.size() < 2) throw std::invalid_argument("limb_wraps needs >= 2 cross-sections per limb");
        for (const auto& s : l.sections) {
            l.minRow = std::min(l.minRow, s[0]);
            l.maxRow = std::max(l.maxRow, s[0]);
        }
        double maxBandPx = 4.0;
        for (const auto& r : item.at("returns")) {
            ReturnLine rl;
            rl.row = r.at("source_rows").get<std::array<double, 4>>();
            rl.lip = r.at("lip_mm").get<double>() * 0.001;
            rl.cut = r.at("recess_mm").get<double>() * 0.001;
            rl.width = r.at("width_px").get<double>();
            rl.innerFade = r.value("inner_fade", 0.0);
            maxBandPx = std::max(maxBandPx, rl.width * 4.0);
            l.returns.push_back(rl);
        }
        l.minRow -= maxBandPx;
        l.maxRow += maxBandPx;
        globalMinRow = std::min(globalMinRow, l.minRow);
        globalMaxRow = std::max(globalMaxRow, l.maxRow);
        limbs.push_back(std::move(l));
    }
    if (limbs.empty()) throw std::invalid_argument("limb_wraps needs at least one limb");

    auto evalOffset = [&](V p, double margin, bool proximityOnly) -> V {
        const double row = originY - p[1] * ppm;
        if (row < globalMinRow - margin || row > globalMaxRow + margin) return {};
        // Select matching limb by nearest normalized cross-section radius (supports 1, 2, or 4 limbs).
        const LimbSpec* bestLimb = nullptr;
        double bestRadius = 1e9;
        for (const auto& candidate : limbs) {
            if (limbs.size() == 2 && p[0] * candidate.sign <= 0 && std::abs(p[0]) >= 0.025) continue;
            if (row < candidate.minRow - margin || row > candidate.maxRow + margin) continue;
            const auto s = candidate.sectionAt(row);
            const double rx = (p[0] - s[1]) / std::max(1e-6, s[3]);
            const double rz = (p[2] - s[2]) / std::max(1e-6, s[4]);
            const double rad = std::hypot(rx, rz);
            if (rad < bestRadius) {
                bestRadius = rad;
                bestLimb = &candidate;
            }
        }
        if (!bestLimb || bestRadius < 0.48 || bestRadius > 1.60) return {};
        const auto s = bestLimb->sectionAt(row);
        const double x = (p[0] - s[1]) / s[3] / bestRadius;
        const double z = (p[2] - s[2]) / s[4] / bestRadius;
        double lateral = 0.0, down = 0.0;
        for (const auto& line : bestLimb->returns) {
            const double d = row - line.at(x, z);
            if (std::abs(d) > line.width * 3.6 + margin) continue;
            if (proximityOnly) return {1.0, 0.0, 0.0};
            const double curve = gaussian(d + line.width * 0.96, line.width);
            const double strength = 1.0 - line.innerFade * smoothRamp((1.0 - bestLimb->sign * x) * 0.5);
            lateral += strength * (line.lip * curve - line.cut * gaussian(d - 1.0, line.width * 0.52));
            down += strength * 0.18 * line.lip * curve;
        }
        const double gate = smoothRamp((bestRadius - 0.48) / 0.18);
        const V outward = vUnit({x / s[3], 0.0, z / s[4]});
        return {outward[0] * lateral * gate, -down * gate, outward[2] * lateral * gate};
    };

    Editor ed(inputGlb);
    auto& ms = ed.json.at("meshes");
    auto it = std::find_if(ms.begin(), ms.end(), [&](const J& m) { return m.value("name", std::string()) == meshName; });
    if (it == ms.end()) throw std::invalid_argument("limb_wraps: unknown mesh " + meshName);
    auto& prim = it->at("primitives").at(0);
    EditableSurface surf = EditableSurface::load(ed, prim, &(*it));
    const size_t oldFaces = surf.tris.size(), oldVerts = surf.verts.size();

    // A fitted spatial ellipse can overlap the torso near the elbow. Restrict
    // both subdivision and displacement to the reviewed skin ownership.
    std::set<int> owners;
    if (spec.contains("owner_joints")) {
        if (!surf.hasSkin) throw std::invalid_argument("owner_joints requires skinned mesh");
        auto remaining = spec.at("owner_joints").get<std::set<std::string>>();
        if (remaining.empty()) throw std::invalid_argument("owner_joints needs at least one joint name");
        const int meshIndex = int(std::distance(ms.begin(), it));
        std::set<int> skinIndices;
        for (const auto& node : ed.json.at("nodes"))
            if (node.value("mesh", -1) == meshIndex) skinIndices.insert(node.value("skin", -1));
        if (skinIndices.size() != 1 || *skinIndices.begin() < 0)
            throw std::invalid_argument("owner_joints needs one unambiguous skin for this mesh's instances");
        const auto& joints = ed.json.at("skins").at(size_t(*skinIndices.begin())).at("joints");
        const auto requested = remaining;
        for (size_t k = 0; k < joints.size(); ++k) {
            const auto& node = ed.json.at("nodes").at(joints[k].get<size_t>());
            const std::string name = node.value("name", std::string{});
            if (!requested.count(name)) continue;
            owners.insert(int(k));
            remaining.erase(name);
        }
        if (!remaining.empty()) throw std::invalid_argument("Missing required owner joint: " + *remaining.begin());
    } else if (spec.contains("owner_joint_substrings") && surf.hasSkin) {
        const auto substrs = spec.at("owner_joint_substrings").get<std::vector<std::string>>();
        const auto exclSubstrs = spec.value("owner_joint_exclude_substrings", std::vector<std::string>{});
        const int meshIndex = int(std::distance(ms.begin(), it));
        for (const auto& node : ed.json.value("nodes", J::array())) {
            if (node.value("mesh", -1) != meshIndex || node.value("skin", -1) < 0) continue;
            const auto& joints = ed.json.at("skins").at(size_t(node.at("skin").get<int>())).at("joints");
            for (size_t k = 0; k < joints.size(); ++k) {
                const std::string name = ed.json.at("nodes").at(joints[k].get<size_t>()).value("name", std::string{});
                bool excluded = false;
                for (const auto& ex : exclSubstrs)
                    if (!ex.empty() && name.find(ex) != std::string::npos) excluded = true;
                if (excluded) continue;
                for (const auto& sub : substrs)
                    if (!sub.empty() && name.find(sub) != std::string::npos) owners.insert(int(k));
            }
            break;
        }
    }
    auto ownership = [&](const SurfaceVertex& vert) {
        if (owners.empty()) return 1.0;
        double weight = 0.0;
        for (size_t j = 0; j < vert.weights.size(); ++j)
            if (owners.count(vert.joints[j])) weight += vert.weights[j];
        return smoothRamp((weight - 0.28) / 0.41);
    };
    size_t protectedOriginalVerts = 0;
    for (size_t vi = 0; vi < oldVerts; ++vi)
        if (ownership(surf.verts[vi]) == 0.0) ++protectedOriginalVerts;

    surf.refine(edgeM, 5, [&](const SurfaceVertex& v, const SurfaceVertex& w) {
        if (!ownership(v) || !ownership(w)) return false;
        const V& a = v.p;
        const V& b = w.p;
        const V mid = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
        const V ab = vSub(a, b);
        return evalOffset(mid, 0.5 * ppm * std::sqrt(vDot(ab, ab)) + 1.0, true)[0] > 0.0;
    });

    double minDepth = 0.0, maxDepth = 0.0;
    size_t reversedFaces = 0;
    // On a finer or more even body the full wrap relief can turn a face inside out; try again at 70% strength
    // (up to five times) instead of stopping the build, and report the strength used.
    const EditableSurface unwarped = surf;
    double wrapStrength = 1.0;
    size_t changed = 0;
    for (int attempt = 0; attempt < 6; ++attempt) {
        reversedFaces = 0;
        changed = surf.applyJacobianWarp(
            [&](V p, const SurfaceVertex& vert) { return vAdd(p, vScale(evalOffset(p, 0.0, false), ownership(vert) * wrapStrength)); },
            &minDepth, &maxDepth, {0, 0, 1}, &reversedFaces);
        if (reversedFaces == 0 || attempt == 5) break;
        surf = unwarped;
        wrapStrength *= 0.7;
    }
    if (!changed) throw std::runtime_error("limb_wraps missed the target surface on " + meshName);
    if (reversedFaces > 0) throw std::runtime_error("limb_wraps reversed " + std::to_string(reversedFaces) + " faces on " + meshName);
    surf.writeBack(ed, prim, &(*it));
    (*it)["extras"]["forge_limb_wraps"] = true;
    ed.write(outputGlb);
    return {{"schema", "forge.limb-wraps/1"},
            {"ok", true},
            {"mesh", meshName},
            {"old_faces", oldFaces},
            {"added_faces", surf.tris.size() - oldFaces},
            {"added_vertices", surf.verts.size() - oldVerts},
            {"shaped_vertices", changed},
            {"protected_zero_ownership_vertices", protectedOriginalVerts},
            {"wrap_strength", wrapStrength},
            {"reversed_faces", reversedFaces}};
}

// ---------------------------------------------------------------------------
// 4. Multi-View Conforming Cloth / Scarf Folds
// ---------------------------------------------------------------------------
nlohmann::json applyConformingFolds(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                    const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyConformingFolds requires a non-empty spec");
    const std::string meshName = spec.value("mesh", spec.value("owner", std::string("body")));

    // Mode A: Multi-view frontmost-depth-gated garment ridge & flank tracks (`tracks` map OR `views` array).
    const bool hasTrackMap = (spec.contains("tracks") && spec.at("tracks").is_object());
    const bool hasTrackViewsArr = (spec.contains("views") && spec.at("views").is_array());
    if ((hasTrackMap || hasTrackViewsArr) && views.is_object() && views.contains("views")) {
        Editor ed(inputGlb);
        auto& ms = ed.json.at("meshes");
        auto it = std::find_if(ms.begin(), ms.end(), [&](const J& m) { return m.value("name", std::string()) == meshName; });
        if (it == ms.end()) throw std::invalid_argument("conforming_folds: unknown mesh " + meshName);
        auto& prim = it->at("primitives").at(0);
        EditableSurface surf = EditableSurface::load(ed, prim, &(*it));

        double yLo = 1e9, yHi = -1e9;
        for (const auto& vtx : surf.verts) {
            yLo = std::min(yLo, vtx.p[1]);
            yHi = std::max(yHi, vtx.p[1]);
        }
        const double bodyH = std::max(0.25, yHi - yLo);
        const std::array<double, 2> defaultYBounds = {yLo + 0.72 * bodyH, yLo + 0.96 * bodyH};
        const std::array<double, 2> yBounds = spec.contains("y_bounds_m")
                                                  ? spec.at("y_bounds_m").get<std::array<double, 2>>()
                                                  : spec.value("vertical_bounds_m", defaultYBounds);
        const double ridgeSigma = spec.value("ridge_sigma_px", 2.9);
        const double troughSigma = spec.value("trough_sigma_px", 3.4);
        const double troughOffset = spec.value("trough_offset_px", 4.6);
        const double troughGain = spec.value("trough_gain", 0.42);
        const double reqAmpMm = spec.value("amplitude_mm", 3.4);

        struct TrackCam {
            double cosine{}, sine{}, ox{}, oy{}, ppm{};
            int x0{}, y0{}, w{}, h{};
            double gain{1.0};
            std::vector<std::vector<XY>> tracks;
            std::vector<float> depth;
            V project(V p) const { return {ox + ppm * (p[0] * cosine - p[2] * sine), oy - ppm * p[1], p[0] * sine + p[2] * cosine}; }
            void raster(V a, V b, V c) {
                a = project(a); b = project(b); c = project(c);
                const int minX = std::max(x0, int(std::floor(std::min({a[0], b[0], c[0]}))));
                const int maxX = std::min(x0 + w - 1, int(std::ceil(std::max({a[0], b[0], c[0]}))));
                const int minY = std::max(y0, int(std::floor(std::min({a[1], b[1], c[1]}))));
                const int maxY = std::min(y0 + h - 1, int(std::ceil(std::max({a[1], b[1], c[1]}))));
                const double ax = b[0] - a[0], ay = b[1] - a[1], bx = c[0] - a[0], by = c[1] - a[1];
                const double den = ax * by - ay * bx;
                if (std::abs(den) < 1e-9) return;
                for (int y = minY; y <= maxY; ++y)
                    for (int x = minX; x <= maxX; ++x) {
                        const double u = ((x - a[0]) * by - (y - a[1]) * bx) / den;
                        const double v = (ax * (y - a[1]) - ay * (x - a[0])) / den;
                        if (u < -0.001 || v < -0.001 || 1.0 - u - v < -0.001) continue;
                        auto& val = depth[size_t(y - y0) * size_t(w) + size_t(x - x0)];
                        val = std::max(val, float(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])));
                    }
            }
            double fieldAt(V p, double rSig, double tSig, double tOff, double tGain) const {
                const V q = project(p);
                const int x = int(std::lround(q[0])) - x0, y = int(std::lround(q[1])) - y0;
                if (x < 0 || y < 0 || x >= w || y >= h) return 0.0;
                const double gap = depth[size_t(y) * size_t(w) + size_t(x)] - q[2];
                const double exposure = 1.0 - smoothRamp((gap - 0.004) / 0.019);
                if (exposure <= 0.0) return 0.0;
                double field = 0.0;
                for (const auto& tr : tracks) {
                    if (tr.size() < 2) continue;
                    double best = 1e9, sd = 0.0;
                    for (size_t k = 1; k < tr.size(); ++k) {
                        const XY& a = tr[k - 1];
                        const XY& b = tr[k];
                        const double dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
                        if (l2 < 1e-9) continue;
                        const double fx = q[0] - a[0], fy = q[1] - a[1];
                        const double u = std::clamp((fx * dx + fy * dy) / l2, 0.0, 1.0);
                        const double d = std::hypot(fx - u * dx, fy - u * dy);
                        if (d < best) { best = d; sd = std::copysign(d, dx * fy - dy * fx); }
                    }
                    const double loX = std::min(tr.front()[0], tr.back()[0]);
                    const double hiX = std::max(tr.front()[0], tr.back()[0]);
                    const double edgeFade = (hiX - loX > 12.0)
                                                ? smoothRamp((q[0] - loX) / 8.0) * smoothRamp((hiX - q[0]) / 8.0)
                                                : 1.0;
                    if (edgeFade > 0.0 && best < 18.0) {
                        field += edgeFade * (gaussian(sd, rSig) - tGain * gaussian(sd - tOff, tSig));
                    }
                }
                return field * exposure;
            }
        };

        std::vector<TrackCam> cams;
        bool inferredOpposite = false;
        const J viewGainObj = spec.value("view_gain", J::object());
        std::map<std::string, std::vector<std::vector<XY>>> tracksByView;
        std::map<std::string, double> gainByView;
        if (hasTrackMap) {
            for (auto vit = spec["tracks"].begin(); vit != spec["tracks"].end(); ++vit) {
                tracksByView[vit.key()] = vit.value().get<std::vector<std::vector<XY>>>();
                gainByView[vit.key()] = viewGainObj.value(vit.key(), 1.0);
            }
        } else if (hasTrackViewsArr) {
            for (const auto& vd : spec["views"]) {
                if (!vd.is_object() || !vd.contains("name") || !vd.contains("tracks")) continue;
                const std::string vn = vd.at("name").get<std::string>();
                tracksByView[vn] = vd.at("tracks").get<std::vector<std::vector<XY>>>();
                gainByView[vn] = vd.value("gain", viewGainObj.value(vn, 1.0));
            }
        }
        for (const auto& v : views.at("views")) {
            const std::string vn = v.at("name").get<std::string>();
            auto trIt = tracksByView.find(vn);
            if (trIt == tracksByView.end() || trIt->second.empty()) continue;
            const auto& trks = trIt->second;
            const double ang = v.at("yaw_deg").get<double>() * std::acos(-1.0) / 180.0;
            const auto box = v.at("crop_px").get<std::array<int, 4>>();
            const double ox = v.at("origin_px")[0].get<double>();
            const double oy = v.at("origin_px")[1].get<double>();
            const double vppm = v.at("pixels_per_meter").get<double>();
            const int cy0 = std::max(0, int(std::floor(oy - (yBounds[1] + 0.05) * vppm)));
            const int cy1 = std::min(box[3], int(std::ceil(oy - (yBounds[0] - 0.05) * vppm)));
            if (cy1 <= cy0 + 4) continue;
            TrackCam cam{std::cos(ang), std::sin(ang), ox, oy, vppm, box[0], cy0, std::max(4, box[2] - box[0]), cy1 - cy0,
                         gainByView[vn], trks, {}};
            cam.depth.assign(size_t(cam.w) * size_t(cam.h), -1e6f);
            cams.push_back(cam);
            if (vn == "profile" && spec.value("infer_opposite_profile", true)) {
                TrackCam opp = cam;
                opp.sine = -cam.sine;
                opp.cosine = 0.0;
                opp.gain = viewGainObj.value("unseen_profile", 0.55 * cam.gain);
                for (auto& t : opp.tracks) {
                    for (auto& pt : t) pt[0] = 2.0 * opp.ox - pt[0];
                    std::reverse(t.begin(), t.end());
                }
                opp.depth.assign(size_t(opp.w) * size_t(opp.h), -1e6f);
                cams.push_back(std::move(opp));
                inferredOpposite = true;
            }
        }
        if (cams.empty()) {
            ed.write(outputGlb);
            return {{"schema", "forge.conforming-folds/1"}, {"ok", true}, {"skipped", "no_matching_track_views"}};
        }
        // Rasterize all scene meshes into each camera's Z-buffer so foreground straps/hoods occlude underlying cloth cleanly.
        for (const auto& m : ms) {
            for (const auto& pr : m.at("primitives")) {
                if (!pr["attributes"].contains("POSITION") || !pr.contains("indices")) continue;
                const auto pS = ed.read(pr["attributes"]["POSITION"]);
                const auto fS = ed.read(pr["indices"]);
                for (size_t i = 0; i + 2 < fS.count; i += 3) {
                    auto pt = [&](size_t k) -> V {
                        const size_t vi = size_t(fS.at(i + k, 0));
                        return {pS.at(vi, 0), pS.at(vi, 1), pS.at(vi, 2)};
                    };
                    const V a = pt(0), b = pt(1), c = pt(2);
                    if (std::max({a[1], b[1], c[1]}) < yBounds[0] - 0.04 || std::min({a[1], b[1], c[1]}) > yBounds[1] + 0.04) continue;
                    for (auto& cam : cams) cam.raster(a, b, c);
                }
            }
        }

        double maxPeakMm = 0.0;
        size_t reversedFaces = 0;
        double foldStrength = 1.0;
        const size_t changed = warpGently(surf,
            [&](V pt) -> V {
                if (pt[1] <= yBounds[0] || pt[1] >= yBounds[1]) return pt;
                const V dir = vUnit({pt[0], 0.0, pt[2] - 0.012});
                double weighted = 0.0, wSum = 0.0;
                for (const auto& cam : cams) {
                    const double facing = std::max(0.0, dir[0] * cam.sine + dir[2] * cam.cosine);
                    const double w = std::pow(facing, 6.0);
                    wSum += w;
                    if (w > 5e-5) weighted += w * cam.gain * cam.fieldAt(pt, ridgeSigma, troughSigma, troughOffset, troughGain);
                }
                if (wSum <= 1e-8) return pt;
                const double ySpan = std::max(0.04, yBounds[1] - yBounds[0]);
                const double bound = smoothRamp((pt[1] - yBounds[0]) / (0.10 * ySpan)) *
                                     smoothRamp((yBounds[1] - pt[1]) / (0.12 * ySpan));
                const double delta = std::clamp(weighted / wSum, -1.0, 1.0) * reqAmpMm * 0.001 * bound;
                if (std::abs(delta) < 2e-5) return pt;
                maxPeakMm = std::max(maxPeakMm, std::abs(delta) * 1000.0);
                return vAdd(pt, vScale(dir, delta));
            },
            nullptr, nullptr, &reversedFaces, &foldStrength);
        if (reversedFaces > 0) throw std::runtime_error("conforming_folds reversed " + std::to_string(reversedFaces) + " faces on " + meshName);
        if (changed > 0) {
            surf.writeBack(ed, prim, &(*it));
            (*it)["extras"]["forge_conforming_folds"] = true;
        }
        ed.write(outputGlb);
        return {{"schema", "forge.conforming-folds/1"},
                {"ok", true},
                {"mesh", meshName},
                {"preserved_topology", true},
                {"shaped_vertices", changed},
                {"reversed_faces", reversedFaces},
                {"requested_amplitude_mm", reqAmpMm},
                {"max_absolute_motion_mm", maxPeakMm},
                {"profile_opposite_inferred", inferredOpposite}};
    }

    const SheetBasis frontBasis = resolveViewBasis(views, baseDir, spec.value("view", std::string("front")), spec);
    const double ppm = spec.value("pixels_per_m", frontBasis.ppm);
    const XY frontOrigin = spec.contains("origin_px") ? spec.at("origin_px").get<XY>() : frontBasis.origin;
    const std::array<double, 2> frontFade = spec.value("front_depth_fade_m", std::array<double, 2>{0.06, 0.12});
    const double edgeM = spec.value("target_edge_mm", 7.5) * 0.001;
    const double scale = spec.value("scale", 1.0);

    struct FoldCurve {
        std::vector<XY> seam;
        std::vector<double> slopes;
        double width{}, center{}, crest{}, groove{}, down{}, taper{};
        explicit FoldCurve(const J& def)
            : seam(def.at("seam").get<std::vector<XY>>()),
              width(def.at("crest_width_px").get<double>()),
              center(def.at("crest_offset_px").get<double>()),
              crest(def.at("crest_mm").get<double>()),
              groove(def.at("return_mm").get<double>()),
              down(def.value("roll_down_mm", 0.0)),
              taper(def.at("taper_px").get<double>()) {
            if (seam.size() < 2 || width < 1.0 || taper <= 0.0) throw std::invalid_argument("Invalid conforming_folds seam");
            for (size_t i = 0; i < seam.size(); ++i) {
                if (i && seam[i][0] <= seam[i - 1][0]) throw std::invalid_argument("conforming_folds seam must increase in x");
                const size_t a = i ? i - 1 : i, b = std::min(i + 1, seam.size() - 1);
                slopes.push_back((seam[b][1] - seam[a][1]) / (seam[b][0] - seam[a][0]));
            }
        }
        XY path(double x) const {
            auto end = std::upper_bound(seam.begin(), seam.end(), x, [](double value, const XY& pt) { return value < pt[0]; });
            const size_t k = end == seam.end() ? seam.size() - 2 : size_t(std::max<std::ptrdiff_t>(0, end - seam.begin() - 1));
            const double w = seam[k + 1][0] - seam[k][0], t = (x - seam[k][0]) / w;
            const double y0 = seam[k][1], y1 = seam[k + 1][1], m0 = slopes[k] * w, m1 = slopes[k + 1] * w;
            const double a = 2 * y0 - 2 * y1 + m0 + m1, b = -3 * y0 + 3 * y1 - 2 * m0 - m1;
            return {((a * t + b) * t + m0) * t + y0, ((3 * a * t + 2 * b) * t + m0) / w};
        }
        bool within(XY pt, double margin) const {
            if (pt[0] < seam.front()[0] - margin || pt[0] > seam.back()[0] + margin) return false;
            const auto q = path(std::clamp(pt[0], seam.front()[0], seam.back()[0]));
            return std::abs(pt[1] - q[0]) / std::hypot(1.0, q[1]) < 3.2 * width + center + margin;
        }
        XY offset(XY pt) const {
            if (!within(pt, 0.0)) return {0.0, 0.0};
            const auto q = path(pt[0]);
            const double dist = (pt[1] - q[0]) / std::hypot(1.0, q[1]);
            const double fade = smoothRamp(std::min(pt[0] - seam.front()[0], seam.back()[0] - pt[0]) / taper);
            const double roll = gaussian(dist + center, width);
            const double under = gaussian(dist - 0.9, 0.47 * width);
            return {fade * down * roll, fade * (crest * roll - groove * under)};
        }
    };

    std::vector<FoldCurve> frontFolds, profileFolds;
    for (const auto& f : spec.at("folds")) frontFolds.emplace_back(f);
    XY profileOrigin{};
    double sideNear = 0.0, sideFar = 0.0;
    if (spec.contains("profile")) {
        const auto& pv = spec.at("profile");
        const SheetBasis profBasis = resolveViewBasis(views, baseDir, "profile", pv);
        profileOrigin = pv.contains("origin_px") ? pv.at("origin_px").get<XY>() : profBasis.origin;
        sideNear = pv.at("lateral_fade_m")[0].get<double>();
        sideFar = pv.at("lateral_fade_m")[1].get<double>();
        for (const auto& f : pv.at("folds")) profileFolds.emplace_back(f);
    }

    auto projectFront = [&](V p) -> XY { return {frontOrigin[0] + p[0] * ppm, frontOrigin[1] - p[1] * ppm}; };
    auto projectSide = [&](V p) -> XY { return {profileOrigin[0] - p[2] * ppm, profileOrigin[1] - p[1] * ppm}; };

    auto touches = [&](XY A, XY B, const std::vector<FoldCurve>& curves) {
        const XY mid = {0.5 * (A[0] + B[0]), 0.5 * (A[1] + B[1])};
        const double margin = 0.5 * std::hypot(A[0] - B[0], A[1] - B[1]) + 1.0;
        return std::any_of(curves.begin(), curves.end(), [&](const FoldCurve& f) { return f.within(mid, margin); });
    };

    auto warp = [&](V p) -> V {
        V out = p;
        auto shape = [&](const std::vector<FoldCurve>& curves, XY at, double mask, size_t axis, double dir) {
            if (mask <= 0.0) return;
            XY off{0.0, 0.0};
            for (const auto& f : curves) {
                const XY d = f.offset(at);
                off[0] += d[0];
                off[1] += d[1];
            }
            out[1] -= mask * 0.001 * scale * off[0];
            out[axis] += mask * 0.001 * scale * dir * off[1];
        };
        shape(frontFolds, projectFront(p), smoothRamp((p[2] - frontFade[0]) / (frontFade[1] - frontFade[0])), 2, 1.0);
        if (!profileFolds.empty()) {
            shape(profileFolds, projectSide(p), smoothRamp((std::abs(p[0]) - sideNear) / (sideFar - sideNear)), 0,
                  p[0] < 0 ? -1.0 : 1.0);
        }
        return out;
    };

    Editor ed(inputGlb);
    auto& ms = ed.json.at("meshes");
    auto it = std::find_if(ms.begin(), ms.end(), [&](const J& m) { return m.value("name", std::string()) == meshName; });
    if (it == ms.end()) throw std::invalid_argument("conforming_folds: unknown mesh " + meshName);
    auto& prim = it->at("primitives").at(0);
    EditableSurface surf = EditableSurface::load(ed, prim, &(*it));
    const size_t oldFaces = surf.tris.size(), oldVerts = surf.verts.size();

    surf.refine(edgeM, 5, [&](V a, V b) {
        if (std::max(a[2], b[2]) >= frontFade[0] && touches(projectFront(a), projectFront(b), frontFolds)) return true;
        return !profileFolds.empty() && std::max(std::abs(a[0]), std::abs(b[0])) >= sideNear &&
               touches(projectSide(a), projectSide(b), profileFolds);
    });

    double minDepth = 0.0, maxDepth = 0.0;
    size_t reversedFaces = 0;
    double foldStrength = 1.0;
    const size_t changed = warpGently(surf, warp, &minDepth, &maxDepth, &reversedFaces, &foldStrength);
    if (!changed) throw std::runtime_error("conforming_folds missed the target surface on " + meshName);
    if (reversedFaces > 0) throw std::runtime_error("conforming_folds reversed " + std::to_string(reversedFaces) + " faces on " + meshName);
    surf.writeBack(ed, prim, &(*it));
    (*it)["extras"]["forge_conforming_folds"] = true;
    ed.write(outputGlb);
    return {{"schema", "forge.conforming-folds/1"},
            {"ok", true},
            {"mesh", meshName},
            {"old_faces", oldFaces},
            {"added_faces", surf.tris.size() - oldFaces},
            {"added_vertices", surf.verts.size() - oldVerts},
            {"shaped_vertices", changed},
            {"reversed_faces", reversedFaces},
            {"peak_forward_mm", maxDepth * 1000.0},
            {"peak_return_mm", minDepth * 1000.0}};
}

// ---------------------------------------------------------------------------
// 5. Crowned Anatomical / Armor Plate Facets with Occluder Protection
// ---------------------------------------------------------------------------
nlohmann::json applyPlateFacets(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyPlateFacets requires a non-empty spec");
    const std::string meshName = spec.value("mesh", std::string("body"));
    const std::string viewName = spec.value("view", std::string("front"));
    const SheetBasis basis = resolveViewBasis(views, baseDir, viewName, spec);
    const double edgeM = spec.value("target_edge_mm", 4.5) * 0.001;
    const double strength = spec.value("strength", 1.0);

    struct PolyBox {
        std::vector<XY> pts;
        double xmin{1e9}, ymin{1e9}, xmax{-1e9}, ymax{-1e9};
        explicit PolyBox(std::vector<XY> p) : pts(std::move(p)) {
            if (pts.size() < 3) throw std::invalid_argument("plate_facets polygon needs >= 3 points");
            for (const XY& q : pts) {
                xmin = std::min(xmin, q[0]);
                xmax = std::max(xmax, q[0]);
                ymin = std::min(ymin, q[1]);
                ymax = std::max(ymax, q[1]);
            }
        }
        bool near(XY p, double margin) const {
            return p[0] >= xmin - margin && p[0] <= xmax + margin && p[1] >= ymin - margin && p[1] <= ymax + margin;
        }
        double distance(XY p) const { return signedPolygonDist(p, pts); }
    };

    std::vector<PolyBox> plates, guards;
    for (const auto& p : spec.at("plates")) plates.emplace_back(p.at("polygon").get<std::vector<XY>>());
    if (spec.contains("occluders")) {
        for (const auto& g : spec.at("occluders")) guards.emplace_back(g.get<std::vector<XY>>());
    }
    if (plates.empty()) throw std::invalid_argument("plate_facets needs at least one plate");

    Editor ed(inputGlb);
    auto& ms = ed.json.at("meshes");
    auto it = std::find_if(ms.begin(), ms.end(), [&](const J& m) { return m.value("name", std::string()) == meshName; });
    if (it == ms.end()) throw std::invalid_argument("plate_facets: unknown mesh " + meshName);
    auto& prim = it->at("primitives").at(0);
    EditableSurface surf = EditableSurface::load(ed, prim, &(*it));
    const size_t oldFaces = surf.tris.size(), oldVerts = surf.verts.size();

    // Determine view-facing depth gate either from explicit `depth_fade_m: [start, span]` or automatically from visible plate surface.
    double fadeStartM = 0.143, fadeSpanM = 0.055;
    if (spec.contains("depth_fade_m") && spec.at("depth_fade_m").size() == 2) {
        fadeStartM = spec.at("depth_fade_m")[0].get<double>();
        fadeSpanM = std::max(1e-4, spec.at("depth_fade_m")[1].get<double>() - fadeStartM);
    } else {
        std::vector<double> frontDepths;
        for (const auto& vtx : surf.verts) {
            const double d = basis.depth(vtx.p);
            if (d <= 0.0) continue;
            const XY at = basis.project(vtx.p);
            for (const auto& pl : plates) {
                if (pl.near(at, 0.0) && pl.distance(at) >= 0.0) {
                    frontDepths.push_back(d);
                    break;
                }
            }
        }
        if (!frontDepths.empty()) {
            std::sort(frontDepths.begin(), frontDepths.end());
            const double p75 = frontDepths[frontDepths.size() * 3 / 4];
            fadeStartM = std::max(0.01, p75 - 0.065);
            fadeSpanM = 0.055;
        }
    }

    auto protection = [&](XY p) -> double {
        double val = 1.0;
        for (const auto& g : guards)
            if (g.near(p, 6.5)) val = std::min(val, smoothRamp(-g.distance(p) / 6.5));
        return val;
    };

    surf.refine(edgeM, 5, [&](V a, V b) {
        if (std::max(basis.depth(a), basis.depth(b)) <= fadeStartM) return false;
        const XY l = basis.project(a), r = basis.project(b);
        const XY m = {0.5 * (l[0] + r[0]), 0.5 * (l[1] + r[1])};
        const double rad = 0.5 * std::hypot(r[0] - l[0], r[1] - l[1]);
        if (!std::any_of(plates.begin(), plates.end(), [&](const PolyBox& f) { return f.near(m, rad + 5.5); })) return false;
        for (const auto& g : guards)
            if (g.near(m, 0.0) && g.distance(m) > rad + 1.0) return false;
        return true;
    });

    double minDisp = 0.0, maxDisp = 0.0;
    const size_t changed = surf.applyJacobianWarp(
        [&](V p) -> V {
            const double dToward = basis.depth(p);
            if (dToward <= fadeStartM) return p;
            const XY at = basis.project(p);
            const double barrier = protection(at);
            if (barrier <= 0.0) return p;
            double surface = 0.0, shellReturn = 0.0;
            for (const auto& plate : plates) {
                if (!plate.near(at, 5.5)) continue;
                const double d = plate.distance(at);
                if (d < -5.5) continue;
                const double x = (at[0] - plate.xmin) / std::max(1e-6, plate.xmax - plate.xmin);
                const double y = (at[1] - plate.ymin) / std::max(1e-6, plate.ymax - plate.ymin);
                const double bottom = smoothRamp((y - 0.63) / 0.28);
                const double outer = std::clamp(std::abs(2.0 * x - 1.0), 0.0, 1.0);
                const double belly = std::max(0.0, 1.0 - std::pow(std::abs((x - 0.48) / 0.65), 1.6) - 0.47 * std::pow((y - 0.57) / 0.64, 2.0));
                const double volume = (2.6 + 6.0 * belly + 2.3 * (1.0 - outer) * y) * smoothRamp((d + 0.4) / 7.0);
                const double lip = (1.8 + 5.5 * bottom) * gaussian(d - 2.15, 1.8) * smoothRamp((d + 1.0) / 2.0);
                surface = std::max(surface, volume + lip);
                const double floor = (1.5 + 2.7 * bottom) * gaussian(d + 1.4, 1.75) * smoothRamp((5.5 + d) / 2.0);
                shellReturn = std::max(shellReturn, floor);
            }
            const double delta = 0.001 * strength * barrier * smoothRamp((dToward - fadeStartM) / fadeSpanM) * (surface - shellReturn);
            return vAdd(p, vScale(basis.toward, delta));
        },
        &minDisp, &maxDisp, basis.toward);

    if (!changed) throw std::runtime_error("plate_facets missed the target surface on " + meshName);
    surf.writeBack(ed, prim, &(*it));
    (*it)["extras"]["forge_plate_facets"] = true;
    ed.write(outputGlb);
    return {{"schema", "forge.plate-facets/1"},
            {"ok", true},
            {"mesh", meshName},
            {"old_faces", oldFaces},
            {"added_faces", surf.tris.size() - oldFaces},
            {"added_vertices", surf.verts.size() - oldVerts},
            {"shaped_vertices", changed},
            {"peak_buildup_mm", maxDisp * 1000.0},
            {"peak_channel_mm", minDisp * 1000.0}};
}

// ---------------------------------------------------------------------------
// 6. Tracked Joint-Closure Visibility Inspection & Geometry-Derived Repair
// ---------------------------------------------------------------------------
nlohmann::json applyJointClosureRepair(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                       const nlohmann::json& rawSpec, const std::string& outputGlb) {
    (void)baseDir;
    const J& spec = (rawSpec.is_object() && rawSpec.contains("joint_closure_repairs")) ? rawSpec.at("joint_closure_repairs") : rawSpec;
    Editor ed(inputGlb);
    const std::string meshName = spec.is_object() ? spec.value("mesh", std::string("body")) : std::string("body");
    auto& meshes = ed.json.at("meshes");
    auto it = std::find_if(meshes.begin(), meshes.end(), [&](const J& m) { return m.value("name", std::string()) == meshName; });
    if (it == meshes.end() || it->at("primitives").size() != 1) throw std::runtime_error("closure-repair: missing skinned mesh " + meshName);
    auto& mesh = *it;
    if (mesh.contains("extras") && mesh["extras"].is_object() && mesh["extras"].contains("forge_underarm_closure")) {
        throw std::runtime_error("Underarm correction already applied");
    }

    using Window4 = std::array<double, 4>;
    auto read3 = [](const Stream& s, size_t i) -> V { return {s.at(i, 0), s.at(i, 1), s.at(i, 2)}; };
    auto write3 = [](Stream& s, size_t i, V v) {
        for (size_t k = 0; k < 3; ++k) s.at(i, k) = v[k];
    };
    auto window4 = [](const Window4& w, double x) {
        return smoothRamp((x - w[0]) / std::max(1e-9, w[1] - w[0])) *
               smoothRamp((w[3] - x) / std::max(1e-9, w[3] - w[2]));
    };
    auto pctOf = [](std::vector<double> vals, double q) -> double {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const double pos = std::clamp(q, 0.0, 1.0) * double(vals.size() - 1);
        const size_t lo = size_t(std::floor(pos)), hi = std::min(vals.size() - 1, lo + 1);
        const double f = pos - double(lo);
        return vals[lo] * (1.0 - f) + vals[hi] * f;
    };

    auto& primitive = mesh.at("primitives").at(0);
    auto& attrs = primitive.at("attributes");
    Stream indices = ed.read(primitive.at("indices"));
    std::map<std::string, Stream> streams;
    for (auto a = attrs.begin(); a != attrs.end(); ++a) streams[a.key()] = ed.read(a.value());
    Stream& p = streams.at("POSITION");
    if (!streams.count("NORMAL")) {
        Stream genN;
        genN.type = "VEC3";
        genN.components = 3;
        genN.componentType = 5126;
        genN.count = p.count;
        genN.values.assign(p.count * 3, 0.0);
        for (size_t f = 0; f + 2 < indices.count; f += 3) {
            const size_t i0 = size_t(indices.at(f, 0)), i1 = size_t(indices.at(f + 1, 0)), i2 = size_t(indices.at(f + 2, 0));
            const V fn = vCross(vSub(read3(p, i1), read3(p, i0)), vSub(read3(p, i2), read3(p, i0)));
            for (size_t vi : {i0, i1, i2})
                for (size_t k = 0; k < 3; ++k) genN.values[vi * 3 + k] += fn[k];
        }
        for (size_t vi = 0; vi < p.count; ++vi) {
            const V u = vUnit({genN.values[vi * 3], genN.values[vi * 3 + 1], genN.values[vi * 3 + 2]});
            for (size_t k = 0; k < 3; ++k) genN.values[vi * 3 + k] = (vDot(u, u) > 0.5) ? u[k] : (k == 2 ? 1.0 : 0.0);
        }
        streams["NORMAL"] = std::move(genN);
    }
    Stream& n = streams.at("NORMAL");
    const bool hasTan = streams.count("TANGENT") > 0;

    // Mode A: Explicit reviewed fixture recipe (e.g. `Round 3/arm/underarm.json`) — exact reproduction!
    const bool explicitFixture = spec.is_object() && spec.contains("closed_surface_faces") &&
                                 spec.contains("lateral_m") && spec.contains("height_m") &&
                                 spec.contains("front_m") && spec.contains("rise_m") && spec.contains("side");
    if (explicitFixture) {
        const auto limits = spec.at("closed_surface_faces").get<std::array<size_t, 2>>();
        if (spec.contains("face_count") && indices.count / 3 != spec.at("face_count").get<size_t>()) {
            throw std::runtime_error("Fixture closure range disagrees with topology");
        }
        if (limits[1] > indices.count / 3 || limits[0] >= limits[1]) {
            throw std::runtime_error("Fixture closure range out of bounds");
        }
        const Window4 lateral = spec.at("lateral_m").get<Window4>();
        const Window4 height = spec.at("height_m").get<Window4>();
        const Window4 front = spec.at("front_m").get<Window4>();
        const int side = spec.at("side").get<int>();
        const double rise = spec.at("rise_m").get<double>();
        const double core = spec.value("guard_core_radius_m", 0.002);
        const double fade = spec.value("guard_fade_radius_m", 0.026);
        const double minDot = spec.value("minimum_dot", 0.42);
        const double guardHeight = spec.at("protected_slice_top_m").get<double>();

        std::vector<std::array<double, 2>> pinList;
        auto evalOffset = [&](V pt) -> double {
            const double val = double(side) * rise * window4(lateral, double(side) * pt[0]) * window4(height, pt[1]) * window4(front, pt[2]);
            if (val == 0.0) return 0.0;
            double mask = 1.0;
            for (const auto& pin : pinList) {
                const double rad = std::hypot(pt[1] - pin[0], pt[2] - pin[1]);
                mask = std::min(mask, smoothRamp((rad - core) / std::max(1e-9, fade - core)));
            }
            return val * mask;
        };

        std::set<std::array<double, 2>> pins;
        for (size_t f = 0; f < indices.count; f += 3) {
            V a[3];
            for (int k = 0; k < 3; ++k) a[k] = read3(p, size_t(indices.at(f + size_t(k), 0)));
            if (std::min({a[0][1], a[1][1], a[2][1]}) > guardHeight) continue;
            for (const auto& pt : a)
                if (evalOffset(pt) != 0.0) pins.insert({pt[1], pt[2]});
        }
        pinList.assign(pins.begin(), pins.end());

        auto evalGrad = [&](V pt) -> V {
            constexpr double h = 0.00005;
            V g{};
            for (size_t k = 0; k < 3; ++k) {
                V a = pt, b = pt;
                a[k] += h;
                b[k] -= h;
                g[k] = (evalOffset(a) - evalOffset(b)) / (2.0 * h);
            }
            return g;
        };

        size_t moved = 0, corrected = 0, cloned = 0;
        double minDet = 1.0, maxShift = 0.0;
        for (size_t i = 0; i < p.count; ++i) {
            const V xyz = read3(p, i);
            const double delta = evalOffset(xyz);
            if (delta == 0.0) continue;
            const V grad = evalGrad(xyz);
            const double det = 1.0 + grad[0];
            minDet = std::min(minDet, det);
            if (det < 0.15) throw std::runtime_error("Warp would collapse the arm");
            V N = read3(n, i);
            N[0] /= det;
            N[1] -= grad[1] * N[0];
            N[2] -= grad[2] * N[0];
            write3(n, i, vUnit(N));
            if (hasTan) {
                Stream& tan = streams.at("TANGENT");
                V T = read3(tan, i);
                T[0] += vDot(grad, T);
                write3(tan, i, vUnit(T));
            }
            p.at(i, 0) += delta;
            ++moved;
            maxShift = std::max(maxShift, std::abs(delta));
        }

        for (size_t f = limits[0]; f < limits[1]; ++f) {
            std::array<size_t, 3> tri;
            for (size_t k = 0; k < 3; ++k) tri[k] = size_t(indices.at(f * 3 + k, 0));
            const V a = read3(p, tri[0]), b = read3(p, tri[1]), c = read3(p, tri[2]);
            if (a[0] * side < 0 || b[0] * side < 0 || c[0] * side < 0) continue;
            const V raw = vCross(vSub(b, a), vSub(c, a));
            if (vDot(raw, raw) < 1e-22) continue;
            const V geometric = vUnit(raw);
            bool changedFace = false;
            for (size_t k = 0; k < 3; ++k) {
                const size_t src = tri[k];
                V N = read3(n, src);
                const double agree = vDot(geometric, N);
                if (agree >= minDot) continue;
                const double orientation = agree < 0.0 ? -1.0 : 1.0;
                for (size_t axis = 0; axis < 3; ++axis) N[axis] *= orientation;
                const double strength = std::max(0.0, minDot - std::abs(agree));
                for (size_t axis = 0; axis < 3; ++axis) N[axis] += strength * geometric[axis];
                N = vUnit(N);
                V T{1, 0, 0};
                if (hasTan) {
                    T = read3(streams.at("TANGENT"), src);
                    const double proj = vDot(T, N);
                    for (size_t axis = 0; axis < 3; ++axis) T[axis] -= proj * N[axis];
                    if (vDot(T, T) < 1e-8) T = vCross(std::abs(N[2]) < 0.8 ? V{0, 0, 1} : V{0, 1, 0}, N);
                    T = vUnit(T);
                }
                const size_t dst = p.count;
                for (auto& [sname, s] : streams) {
                    std::vector<double> copy(s.values.begin() + std::ptrdiff_t(src * s.components),
                                             s.values.begin() + std::ptrdiff_t((src + 1) * s.components));
                    s.values.insert(s.values.end(), copy.begin(), copy.end());
                    ++s.count;
                }
                write3(n, dst, N);
                if (hasTan) {
                    Stream& tan = streams.at("TANGENT");
                    write3(tan, dst, T);
                    tan.at(dst, 3) *= orientation;
                }
                indices.at(f * 3 + k, 0) = double(dst);
                changedFace = true;
                ++cloned;
            }
            if (changedFace) ++corrected;
        }
        for (auto& [sname, s] : streams) attrs[sname] = ed.add(s, 34962, sname == "POSITION");
        primitive["indices"] = ed.add(indices, 34963);
        mesh["extras"]["forge_underarm_closure"] = {{"corners", cloned}, {"faces", corrected}};
        ed.write(outputGlb);
        return {{"schema", "forge.joint-closure-repair/1"},
                {"ok", true},
                {"mode", "fixture"},
                {"moved_vertex_records", moved},
                {"guarded_projected_corners", pins.size()},
                {"corrected_faces", corrected},
                {"separate_shading_corners", cloned},
                {"peak_lateral_growth_mm", 1000.0 * maxShift},
                {"minimum_warp_jacobian", minDet}};
    }

    // Mode B: Normal First-Run Geometry-Derived Repair!
    // Uses `forge_joint_closures` tracked by `LayerRig.cpp` + lowered/raised visibility rays + skeleton + carrier contact planes.
    if (!mesh.contains("extras") || !mesh["extras"].is_object() || !mesh["extras"].contains("forge_joint_closures")) {
        ed.write(outputGlb);
        return {{"schema", "forge.joint-closure-repair/1"}, {"ok", true}, {"mode", "auto_geometry"}, {"skipped", "no_tracked_joint_closures"}};
    }
    const J& jc = mesh["extras"]["forge_joint_closures"];
    const auto capRange = jc.at("closed_surface_faces").get<std::array<size_t, 2>>();
    const size_t capStart = capRange[0], capEnd = std::min(indices.count / 3, capRange[1]);
    if (capStart >= capEnd) {
        ed.write(outputGlb);
        return {{"schema", "forge.joint-closure-repair/1"}, {"ok", true}, {"mode", "auto_geometry"}, {"skipped", "empty_closure_range"}};
    }

    // Read skeleton joint heights (shoulder, elbow, spine) if rigged
    double leftShoulderY = 1.40, rightShoulderY = 1.40, spine1Y = 1.22;
    V leftArmRest{0.24, 1.40, 0.02}, rightArmRest{-0.24, 1.40, 0.02};
    int leftArmJoint = -1, rightArmJoint = -1;
    std::set<int> leftArmSubtree, rightArmSubtree;
    if (ed.json.contains("skins") && !ed.json["skins"].empty()) {
        const auto& sk = ed.json["skins"][0];
        const Stream ibm = ed.read(sk.at("inverseBindMatrices"));
        const auto& joints = sk.at("joints");
        std::map<int, int> nodeToJoint;
        for (size_t ji = 0; ji < joints.size(); ++ji) {
            const int ni = joints[ji].get<int>();
            nodeToJoint[ni] = int(ji);
            const std::string jName = ed.json["nodes"][size_t(ni)].value("name", std::string());
            // Extract rest joint position from inverse of column-major rigid IBM: R^T * (-t)
            V rPos{0, 0, 0};
            if (ji < ibm.count) {
                const double m00 = ibm.at(ji, 0), m01 = ibm.at(ji, 1), m02 = ibm.at(ji, 2);
                const double m10 = ibm.at(ji, 4), m11 = ibm.at(ji, 5), m12 = ibm.at(ji, 6);
                const double m20 = ibm.at(ji, 8), m21 = ibm.at(ji, 9), m22 = ibm.at(ji, 10);
                const double tx = ibm.at(ji, 12), ty = ibm.at(ji, 13), tz = ibm.at(ji, 14);
                rPos = {-(m00 * tx + m01 * ty + m02 * tz),
                        -(m10 * tx + m11 * ty + m12 * tz),
                        -(m20 * tx + m21 * ty + m22 * tz)};
            }
            if (jName == "LeftArm") { leftShoulderY = rPos[1]; leftArmRest = rPos; leftArmJoint = int(ji); }
            else if (jName == "RightArm") { rightShoulderY = rPos[1]; rightArmRest = rPos; rightArmJoint = int(ji); }
            else if (jName == "Spine1") { spine1Y = rPos[1]; }
        }
        auto collectSubtree = [&](auto& self, int nodeIdx, std::set<int>& out) -> void {
            if (auto itJ = nodeToJoint.find(nodeIdx); itJ != nodeToJoint.end()) out.insert(itJ->second);
            const auto& nd = ed.json["nodes"][size_t(nodeIdx)];
            if (nd.contains("children"))
                for (const auto& ch : nd["children"]) self(self, ch.get<int>(), out);
        };
        if (leftArmJoint >= 0) collectSubtree(collectSubtree, joints[size_t(leftArmJoint)].get<int>(), leftArmSubtree);
        if (rightArmJoint >= 0) collectSubtree(collectSubtree, joints[size_t(rightArmJoint)].get<int>(), rightArmSubtree);
    }

    // Collect other scene meshes (cowls, sleeves, carriers, pouches) so visibility checks include real occluders!
    struct SceneTri {
        std::array<V, 3> pts;
        bool isBodyClosure{false};
        bool isBodySkin{false};
        int side{0};
        size_t bodyFaceIdx{0};
    };
    auto buildSceneTris = [&](bool raisedArms) {
        std::vector<SceneTri> out;
        auto poseVertex = [&](V pt, const Stream* jS, const Stream* wS, size_t vi) -> V {
            if (!raisedArms || !jS || !wS || (leftArmJoint < 0 && rightArmJoint < 0)) return pt;
            double wL = 0.0, wR = 0.0;
            for (size_t k = 0; k < 4; ++k) {
                const int jid = int(std::lround(jS->at(vi, k)));
                const double wt = wS->at(vi, k);
                if (wt <= 0.0) continue;
                if (leftArmSubtree.count(jid)) wL += wt;
                if (rightArmSubtree.count(jid)) wR += wt;
            }
            if (wL <= 1e-5 && wR <= 1e-5) return pt;
            auto rotZ = [](V v, V pivot, double deg) -> V {
                const double r = deg * M_PI / 180.0, cs = std::cos(r), sn = std::sin(r);
                const double dx = v[0] - pivot[0], dy = v[1] - pivot[1];
                return {pivot[0] + dx * cs - dy * sn, pivot[1] + dx * sn + dy * cs, v[2]};
            };
            const V rest = pt;
            const V pL = rotZ(pt, leftArmRest, 55.0);
            const V pR = rotZ(pt, rightArmRest, -55.0);
            const double wStay = std::max(0.0, 1.0 - wL - wR);
            return {wStay * rest[0] + wL * pL[0] + wR * pR[0],
                    wStay * rest[1] + wL * pL[1] + wR * pR[1],
                    wStay * rest[2] + wL * pL[2] + wR * pR[2]};
        };

        const Stream* bodyJ = streams.count("JOINTS_0") ? &streams.at("JOINTS_0") : nullptr;
        const Stream* bodyW = streams.count("WEIGHTS_0") ? &streams.at("WEIGHTS_0") : nullptr;
        for (size_t f = 0; f < indices.count / 3; ++f) {
            const size_t i0 = size_t(indices.at(3 * f, 0)), i1 = size_t(indices.at(3 * f + 1, 0)), i2 = size_t(indices.at(3 * f + 2, 0));
            const V a = poseVertex(read3(p, i0), bodyJ, bodyW, i0);
            const V b = poseVertex(read3(p, i1), bodyJ, bodyW, i1);
            const V c = poseVertex(read3(p, i2), bodyJ, bodyW, i2);
            const bool isCap = (f >= capStart && f < capEnd);
            int sd = 0;
            if (a[0] >= 0 && b[0] >= 0 && c[0] >= 0) sd = 1;
            else if (a[0] <= 0 && b[0] <= 0 && c[0] <= 0) sd = -1;
            out.push_back({{a, b, c}, isCap, !isCap, sd, f});
        }
        for (const auto& om : meshes) {
            if (om.value("name", std::string()) == meshName) continue;
            for (const auto& pr : om.at("primitives")) {
                if (!pr.contains("indices") || !pr.at("attributes").contains("POSITION")) continue;
                const Stream op = ed.read(pr.at("attributes").at("POSITION"));
                const Stream oi = ed.read(pr.at("indices"));
                const bool oSkin = pr.at("attributes").contains("JOINTS_0") && pr.at("attributes").contains("WEIGHTS_0");
                Stream oj, ow;
                if (oSkin) {
                    oj = ed.read(pr.at("attributes").at("JOINTS_0"));
                    ow = ed.read(pr.at("attributes").at("WEIGHTS_0"));
                }
                for (size_t f = 0; f + 2 < oi.count; f += 3) {
                    const size_t i0 = size_t(oi.at(f, 0)), i1 = size_t(oi.at(f + 1, 0)), i2 = size_t(oi.at(f + 2, 0));
                    const V a = poseVertex(read3(op, i0), oSkin ? &oj : nullptr, oSkin ? &ow : nullptr, i0);
                    const V b = poseVertex(read3(op, i1), oSkin ? &oj : nullptr, oSkin ? &ow : nullptr, i1);
                    const V c = poseVertex(read3(op, i2), oSkin ? &oj : nullptr, oSkin ? &ow : nullptr, i2);
                    out.push_back({{a, b, c}, false, false, 0, 0});
                }
            }
        }
        return out;
    };

    struct SideVisibilityAudit {
        size_t loweredClosurePx{0};
        size_t loweredInvertedPx{0};
        size_t loweredOverSkinPx{0};
        size_t raisedClosurePx{0};
        size_t raisedInvertedPx{0};
        std::vector<V> overSkinWorldPts;
        std::vector<double> overSkinRayGapsM;
    };

    auto inspectSide = [&](int side, const std::vector<SceneTri>& restTris, const std::vector<SceneTri>& raisedTris) -> SideVisibilityAudit {
        SideVisibilityAudit res;
        const double shoulderY = (side > 0) ? leftShoulderY : rightShoulderY;
        const double yLo = spine1Y - 0.04, yHi = shoulderY + 0.03;
        const double yawDeg = (side < 0) ? 60.0 : -60.0; // 60° oblique looking into the right (-X) vs left (+X) underarm
        const double rad = yawDeg * M_PI / 180.0, cs = std::cos(rad), sn = std::sin(rad);
        constexpr int W = 200, H = 140;

        auto rasterPass = [&](const std::vector<SceneTri>& tris, bool recordOverSkin, size_t& outCapPx, size_t& outInvPx) {
            std::vector<double> zbuf(W * H, -1e9), skinZbuf(W * H, -1e9);
            std::vector<uint8_t> isCapHit(W * H, 0), isInvHit(W * H, 0);
            std::vector<V> hitWorld(W * H, {0, 0, 0});
            for (const auto& st : tris) {
                const auto& pts = st.pts;
                if (std::max({pts[0][1], pts[1][1], pts[2][1]}) < yLo || std::min({pts[0][1], pts[1][1], pts[2][1]}) > yHi) continue;
                std::array<double, 3> sx{}, sy{}, rz{};
                for (size_t k = 0; k < 3; ++k) {
                    const double rx = pts[k][0] * cs + pts[k][2] * sn;
                    rz[k] = -pts[k][0] * sn + pts[k][2] * cs;
                    sx[k] = (rx + 0.35) / 0.70 * W;
                    sy[k] = (yHi - pts[k][1]) / std::max(0.05, yHi - yLo) * H;
                }
                const int x0 = std::max(0, int(std::ceil(std::min({sx[0], sx[1], sx[2]}))));
                const int x1 = std::min(W - 1, int(std::floor(std::max({sx[0], sx[1], sx[2]}))));
                const int y0 = std::max(0, int(std::ceil(std::min({sy[0], sy[1], sy[2]}))));
                const int y1 = std::min(H - 1, int(std::floor(std::max({sy[0], sy[1], sy[2]}))));
                if (x0 > x1 || y0 > y1) continue;
                const double ax = sx[1] - sx[0], bx = sx[2] - sx[0], ay = sy[1] - sy[0], by = sy[2] - sy[0];
                const double det = ax * by - ay * bx;
                if (std::abs(det) < 1e-9) continue;
                bool capInv = false;
                if (st.isBodyClosure && st.side == side) {
                    const size_t f = st.bodyFaceIdx;
                    const V fn = vUnit(vCross(vSub(pts[1], pts[0]), vSub(pts[2], pts[0])));
                    V snMean{0, 0, 0};
                    for (size_t k = 0; k < 3; ++k) snMean = vAdd(snMean, read3(n, size_t(indices.at(3 * f + k, 0))));
                    capInv = (vDot(fn, snMean) < 0.0);
                }
                const bool curvedArmSkin = st.isBodySkin && (pts[0][0] * side > 0.16 && pts[1][0] * side > 0.16 && pts[2][0] * side > 0.16);
                for (int py = y0; py <= y1; ++py) {
                    for (int px = x0; px <= x1; ++px) {
                        const double gx = px - sx[0], gy = py - sy[0];
                        const double u = (gx * by - gy * bx) / det, v = (ax * gy - ay * gx) / det;
                        if (u < -1e-6 || v < -1e-6 || u + v > 1.000001) continue;
                        const double d = rz[0] + (rz[1] - rz[0]) * u + (rz[2] - rz[0]) * v;
                        const size_t idxPx = size_t(py) * W + size_t(px);
                        if (curvedArmSkin && d > skinZbuf[idxPx]) skinZbuf[idxPx] = d;
                        if (d > zbuf[idxPx]) {
                            zbuf[idxPx] = d;
                            const bool onSideCap = st.isBodyClosure && st.side == side;
                            isCapHit[idxPx] = onSideCap ? 1 : 0;
                            isInvHit[idxPx] = (onSideCap && capInv) ? 1 : 0;
                            if (onSideCap && recordOverSkin) {
                                for (size_t c = 0; c < 3; ++c)
                                    hitWorld[idxPx][c] = pts[0][c] + (pts[1][c] - pts[0][c]) * u + (pts[2][c] - pts[0][c]) * v;
                            }
                        }
                    }
                }
            }
            outCapPx = 0;
            outInvPx = 0;
            for (size_t i = 0; i < W * H; ++i) {
                if (!isCapHit[i]) continue;
                ++outCapPx;
                if (isInvHit[i]) ++outInvPx;
                if (recordOverSkin && skinZbuf[i] > -1e8 && (zbuf[i] - skinZbuf[i]) > 0.0 && (zbuf[i] - skinZbuf[i]) < 0.05) {
                    ++res.loweredOverSkinPx;
                    res.overSkinWorldPts.push_back(hitWorld[i]);
                    res.overSkinRayGapsM.push_back(zbuf[i] - skinZbuf[i]);
                }
            }
        };

        rasterPass(restTris, true, res.loweredClosurePx, res.loweredInvertedPx);
        rasterPass(raisedTris, false, res.raisedClosurePx, res.raisedInvertedPx);
        return res;
    };

    const auto restBefore = buildSceneTris(false);
    const auto raisedBefore = buildSceneTris(true);

    // Derive upper torso equipment contact plane (`protected_slice_top_m`) directly from attached carriers / bands!
    double derivedGuardTopM = -1e9;
    if (views.is_object() && views.contains("attachment_bands")) {
        for (const auto& bSpec : views.at("attachment_bands")) {
            const double yc = bSpec.value("height_m", 0.0);
            const double wm = bSpec.value("width_mm", 0.0) * 0.001;
            if (yc > 0.5 && yc < std::min(leftShoulderY, rightShoulderY) - 0.10) {
                derivedGuardTopM = std::max(derivedGuardTopM, yc + 0.32 * wm + 0.0001);
            }
        }
    }
    if (derivedGuardTopM < -1e8) {
        for (const auto& om : meshes) {
            const std::string mName = om.value("name", std::string());
            if (mName.rfind("Carrier_", 0) != 0 && mName.rfind("Back_retainer_", 0) != 0) continue;
            const Stream op = ed.read(om.at("primitives").at(0).at("attributes").at("POSITION"));
            double yMin = 1e9, yMax = -1e9;
            for (size_t vi = 0; vi < op.count; ++vi) {
                yMin = std::min(yMin, op.at(vi, 1));
                yMax = std::max(yMax, op.at(vi, 1));
            }
            const double yc = 0.5 * (yMin + yMax);
            if (yc < std::min(leftShoulderY, rightShoulderY) - 0.10) {
                derivedGuardTopM = std::max(derivedGuardTopM, yc + 0.32 * (yMax - yMin) + 0.001);
            }
        }
    }

    const double minDot = spec.is_object() ? spec.value("minimum_dot", 0.42) : 0.42;
    const double coreRad = spec.is_object() ? spec.value("guard_core_radius_m", 0.002) : 0.002;
    const double fadeRad = spec.is_object() ? spec.value("guard_fade_radius_m", 0.026) : 0.026;

    size_t totalMoved = 0, totalCorrected = 0, totalCloned = 0, totalPins = 0;
    double globalMinDet = 1.0, globalMaxShift = 0.0;
    int underarmRiseScaled = 0; // sides whose rise was lowered to keep the warp from folding
    J sideReports = J::object();

    for (int side : {-1, 1}) {
        const std::string sideKey = (side < 0) ? "right" : "left";
        const SideVisibilityAudit beforeAudit = inspectSide(side, restBefore, raisedBefore);
        const bool needsVolumeRestore = beforeAudit.loweredOverSkinPx >= 45 && !beforeAudit.overSkinWorldPts.empty();
        // Always: the final seam check counts inverted closure pixels from six views, more than this side's two arm poses
        // see, and the repair only re-points closure-face shading normals more than ~65 degrees off their own triangle
        // (a no-op on a clean closure).
        const bool needsShadingFix = true;

        J sRep = {{"before_lowered_closure_px", beforeAudit.loweredClosurePx},
                  {"before_lowered_inverted_px", beforeAudit.loweredInvertedPx},
                  {"before_lowered_over_skin_px", beforeAudit.loweredOverSkinPx},
                  {"before_raised_closure_px", beforeAudit.raisedClosurePx},
                  {"before_raised_inverted_px", beforeAudit.raisedInvertedPx},
                  {"volume_restored", needsVolumeRestore},
                  {"shading_repaired", needsShadingFix}};

        if (needsVolumeRestore) {
            std::vector<double> ax, ay, az;
            for (const V& q : beforeAudit.overSkinWorldPts) {
                ax.push_back(std::abs(q[0]));
                ay.push_back(q[1]);
                az.push_back(q[2]);
            }
            const double x05 = pctOf(ax, 0.05), x95 = pctOf(ax, 0.95);
            const double y05 = pctOf(ay, 0.05), y25 = pctOf(ay, 0.25), y85 = pctOf(ay, 0.85), y95 = pctOf(ay, 0.95);
            const double z05 = pctOf(az, 0.05), z85 = pctOf(az, 0.85), z95 = pctOf(az, 0.95);
            const double rayGapMax = pctOf(beforeAudit.overSkinRayGapsM, 1.0);

            // Measure upper-arm outer skin extent and contralateral healthy arm comparison directly from original skin triangles!
            std::vector<double> thisArmX, otherArmX, thisArmZ;
            for (size_t f = 0; f < capStart; ++f) {
                const V a = read3(p, size_t(indices.at(3 * f, 0)));
                const V b = read3(p, size_t(indices.at(3 * f + 1, 0)));
                const V c = read3(p, size_t(indices.at(3 * f + 2, 0)));
                const V cen = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0};
                if (cen[1] < y05 || cen[1] > y95) continue;
                if (cen[0] * side > 0.16) {
                    thisArmX.push_back(std::abs(cen[0]));
                    thisArmZ.push_back(cen[2]);
                } else if (cen[0] * (-side) > 0.16 && cen[2] >= z05 - 0.02 && cen[2] <= z95) {
                    otherArmX.push_back(std::abs(cen[0]));
                }
            }
            std::vector<double> thisArmFrontX;
            for (size_t f = 0; f < capStart; ++f) {
                const V a = read3(p, size_t(indices.at(3 * f, 0)));
                const V b = read3(p, size_t(indices.at(3 * f + 1, 0)));
                const V c = read3(p, size_t(indices.at(3 * f + 2, 0)));
                const V cen = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0};
                if (cen[1] >= y25 && cen[1] <= y85 && cen[2] >= z05 - 0.02 && cen[2] <= z95 && cen[0] * side > 0.16) {
                    thisArmFrontX.push_back(std::abs(cen[0]));
                }
            }

            const double armOuterP80 = thisArmX.empty() ? (x95 + 0.08) : pctOf(thisArmX, 0.80);
            const double armZMin = thisArmZ.empty() ? -0.10 : pctOf(thisArmZ, 0.05);
            const double contraDeficit = (!otherArmX.empty() && !thisArmFrontX.empty())
                                             ? std::max(0.0, pctOf(otherArmX, 0.50) - pctOf(thisArmFrontX, 0.50))
                                             : 0.0;
            const double shoulderY = (side > 0) ? leftShoulderY : rightShoulderY;
            const double guardHeight = (derivedGuardTopM > -1e8) ? std::min(derivedGuardTopM, y05 - 0.015) : (y05 - 0.045);

            const Window4 lateral = {x05 - 0.042, x05, std::max(x95 + 0.030, 0.5 * (x95 + armOuterP80)), armOuterP80 + 0.008};
            const Window4 height = {std::max(guardHeight + 0.040, y05 - 0.009), y25, y85, std::min(shoulderY - 0.007, y95 + 0.053)};
            const Window4 front = {std::min(-0.10, armZMin - 0.02), z05 - 0.004, z85, z95 + 0.031};
            const double rayNeeded = (rayGapMax + 0.006) / std::sin(60.0 * M_PI / 180.0);
            double rise = std::clamp(contraDeficit > 0.005 ? 0.5 * (rayNeeded + contraDeficit) : rayNeeded, 0.008, 0.028);

            std::vector<std::array<double, 2>> pinList;
            auto evalOffset = [&](V pt) -> double {
                const double val = double(side) * rise * window4(lateral, double(side) * pt[0]) * window4(height, pt[1]) * window4(front, pt[2]);
                if (val == 0.0) return 0.0;
                double mask = 1.0;
                for (const auto& pin : pinList) {
                    const double rad = std::hypot(pt[1] - pin[0], pt[2] - pin[1]);
                    mask = std::min(mask, smoothRamp((rad - coreRad) / std::max(1e-9, fadeRad - coreRad)));
                }
                return val * mask;
            };

            std::set<std::array<double, 2>> pins;
            for (size_t f = 0; f < indices.count; f += 3) {
                V a[3];
                for (int k = 0; k < 3; ++k) a[k] = read3(p, size_t(indices.at(f + size_t(k), 0)));
                if (std::min({a[0][1], a[1][1], a[2][1]}) > guardHeight) continue;
                for (const auto& pt : a)
                    if (evalOffset(pt) != 0.0) pins.insert({pt[1], pt[2]});
            }
            pinList.assign(pins.begin(), pins.end());
            totalPins += pins.size();

            auto evalGrad = [&](V pt) -> V {
                constexpr double h = 0.00005;
                V g{};
                for (size_t k = 0; k < 3; ++k) {
                    V a = pt, b = pt;
                    a[k] += h;
                    b[k] -= h;
                    g[k] = (evalOffset(a) - evalOffset(b)) / (2.0 * h);
                }
                return g;
            };

            // Measure the warp first: on a finer or more even mesh the pin mask is steeper, so the full rise could fold
            // the surface. Scale the rise down just enough to keep the Jacobian at 0.2 or more instead of stopping.
            {
                double minDet = 1.0;
                for (size_t i = 0; i < p.count; ++i) {
                    const V xyz = read3(p, i);
                    if (evalOffset(xyz) == 0.0) continue;
                    minDet = std::min(minDet, 1.0 + evalGrad(xyz)[0]);
                }
                if (minDet < 0.2) {
                    const double scale = std::clamp(0.8 / std::max(1e-6, 1.0 - minDet), 0.05, 1.0); // det - 1 scales with rise
                    rise *= scale;
                    ++underarmRiseScaled;
                }
            }
            for (size_t i = 0; i < p.count; ++i) {
                const V xyz = read3(p, i);
                const double delta = evalOffset(xyz);
                if (delta == 0.0) continue;
                const V grad = evalGrad(xyz);
                const double det = 1.0 + grad[0];
                globalMinDet = std::min(globalMinDet, det);
                if (det < 0.15) throw std::runtime_error("Derived underarm warp would collapse the arm");
                V N = read3(n, i);
                N[0] /= det;
                N[1] -= grad[1] * N[0];
                N[2] -= grad[2] * N[0];
                write3(n, i, vUnit(N));
                if (hasTan) {
                    Stream& tan = streams.at("TANGENT");
                    V T = read3(tan, i);
                    T[0] += vDot(grad, T);
                    write3(tan, i, vUnit(T));
                }
                p.at(i, 0) += delta;
                ++totalMoved;
                globalMaxShift = std::max(globalMaxShift, std::abs(delta));
            }

            sRep["derived_parameters"] = {{"lateral_m", lateral},
                                          {"height_m", height},
                                          {"front_m", front},
                                          {"rise_m", rise},
                                          {"protected_slice_top_m", guardHeight},
                                          {"contralateral_deficit_mm", contraDeficit * 1000.0},
                                          {"ray_gap_max_mm", rayGapMax * 1000.0},
                                          {"guarded_projected_corners", pins.size()}};
        }

        if (needsShadingFix) {
            for (size_t f = capStart; f < capEnd; ++f) {
                std::array<size_t, 3> tri;
                for (size_t k = 0; k < 3; ++k) tri[k] = size_t(indices.at(f * 3 + k, 0));
                const V a = read3(p, tri[0]), b = read3(p, tri[1]), c = read3(p, tri[2]);
                if (a[0] * side < 0 || b[0] * side < 0 || c[0] * side < 0) continue;
                const V raw = vCross(vSub(b, a), vSub(c, a));
                if (vDot(raw, raw) < 1e-22) continue;
                const V geometric = vUnit(raw);
                bool changedFace = false;
                for (size_t k = 0; k < 3; ++k) {
                    const size_t src = tri[k];
                    V N = read3(n, src);
                    const double agree = vDot(geometric, N);
                    if (agree >= minDot) continue;
                    const double orientation = agree < 0.0 ? -1.0 : 1.0;
                    for (size_t axis = 0; axis < 3; ++axis) N[axis] *= orientation;
                    const double strength = std::max(0.0, minDot - std::abs(agree));
                    for (size_t axis = 0; axis < 3; ++axis) N[axis] += strength * geometric[axis];
                    N = vUnit(N);
                    V T{1, 0, 0};
                    if (hasTan) {
                        T = read3(streams.at("TANGENT"), src);
                        const double proj = vDot(T, N);
                        for (size_t axis = 0; axis < 3; ++axis) T[axis] -= proj * N[axis];
                        if (vDot(T, T) < 1e-8) T = vCross(std::abs(N[2]) < 0.8 ? V{0, 0, 1} : V{0, 1, 0}, N);
                        T = vUnit(T);
                    }
                    const size_t dst = p.count;
                    for (auto& [sname, s] : streams) {
                        std::vector<double> copy(s.values.begin() + std::ptrdiff_t(src * s.components),
                                                 s.values.begin() + std::ptrdiff_t((src + 1) * s.components));
                        s.values.insert(s.values.end(), copy.begin(), copy.end());
                        ++s.count;
                    }
                    write3(n, dst, N);
                    if (hasTan) {
                        Stream& tan = streams.at("TANGENT");
                        write3(tan, dst, T);
                        tan.at(dst, 3) *= orientation;
                    }
                    indices.at(f * 3 + k, 0) = double(dst);
                    changedFace = true;
                    ++totalCloned;
                }
                if (changedFace) ++totalCorrected;
            }
        }
        sideReports[sideKey] = std::move(sRep);
    }

    // Re-verify lowered and raised poses after repair!
    const auto restAfter = buildSceneTris(false);
    const auto raisedAfter = buildSceneTris(true);
    for (int side : {-1, 1}) {
        const std::string sideKey = (side < 0) ? "right" : "left";
        const SideVisibilityAudit afterAudit = inspectSide(side, restAfter, raisedAfter);
        sideReports[sideKey]["after_lowered_closure_px"] = afterAudit.loweredClosurePx;
        sideReports[sideKey]["after_lowered_inverted_px"] = afterAudit.loweredInvertedPx;
        sideReports[sideKey]["after_lowered_over_skin_px"] = afterAudit.loweredOverSkinPx;
        sideReports[sideKey]["after_raised_closure_px"] = afterAudit.raisedClosurePx;
        sideReports[sideKey]["after_raised_inverted_px"] = afterAudit.raisedInvertedPx;
    }

    if (totalMoved > 0 || totalCloned > 0) {
        for (auto& [sname, s] : streams) attrs[sname] = ed.add(s, 34962, sname == "POSITION");
        primitive["indices"] = ed.add(indices, 34963);
    }
    mesh["extras"]["forge_underarm_closure"] = {{"mode", "auto_geometry"},
                                                {"moved_vertices", totalMoved},
                                                {"corners", totalCloned},
                                                {"faces", totalCorrected},
                                                {"sides", sideReports}};
    ed.write(outputGlb);
    return {{"schema", "forge.joint-closure-repair/1"},
            {"ok", true},
            {"mode", "auto_geometry"},
            {"moved_vertex_records", totalMoved},
            {"guarded_projected_corners", totalPins},
            {"corrected_faces", totalCorrected},
            {"separate_shading_corners", totalCloned},
            {"peak_lateral_growth_mm", 1000.0 * globalMaxShift},
            {"minimum_warp_jacobian", globalMinDet},
            {"underarm_rise_scaled_sides", underarmRiseScaled},
            {"sides", sideReports}};
}

} // namespace forge
