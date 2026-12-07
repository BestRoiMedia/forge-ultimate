#include "forge/Portable.hpp"
#include "forge/ReferenceGarment.hpp"
#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "forge/ClothFray.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct Pt2 {
    double x{};
    double y{};
};
Pt2 operator+(Pt2 a, Pt2 b) { return {a.x + b.x, a.y + b.y}; }
Pt2 operator-(Pt2 a, Pt2 b) { return {a.x - b.x, a.y - b.y}; }
Pt2 operator*(Pt2 a, double s) { return {a.x * s, a.y * s}; }
double dot2(Pt2 a, Pt2 b) { return a.x * b.x + a.y * b.y; }
double cross2(Pt2 a, Pt2 b) { return a.x * b.y - a.y * b.x; }
double len2(Pt2 a) { return std::hypot(a.x, a.y); }

Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
Vec3 norm3(Vec3 a, Vec3 fallback = {0.0, 0.0, 1.0}) {
    const double l = len3(a);
    return l > 1e-12 ? mul3(a, 1.0 / l) : fallback;
}

constexpr std::pair<uint32_t, uint32_t> edgeKey(uint32_t a, uint32_t b) {
    return a < b ? std::pair<uint32_t, uint32_t>{a, b} : std::pair<uint32_t, uint32_t>{b, a};
}

double quinticStep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

void writeJSONAtomically(const fs::path& target, const J& payload) {
    if (target.has_parent_path())
        fs::create_directories(target.parent_path());
    std::string pattern = target.string() + ".XXXXXX";
    if (!forge::makeUniqueFile(pattern))
        throw std::runtime_error("Cannot stage JSON report beside " + target.string());
    const fs::path stage(pattern);
    try {
        std::ofstream out(stage, std::ios::trunc);
        out << payload.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Failed writing JSON report " + target.string());
        forge::renameReplacing(stage, target);
    } catch (...) {
        std::error_code ec;
        fs::remove(stage, ec);
        throw;
    }
}

struct OrthoView {
    std::string id{"front"};
    Pt2 originPx{249.0, 864.0};
    double pxPerM{471.3483146};
    Vec3 toward{0.0, 0.0, 1.0};
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right{1.0, 0.0, 0.0};

    static OrthoView fromJSON(const J& v) {
        OrthoView o;
        o.id = v.value("id", "front");
        const J& cam = v.contains("camera") ? v.at("camera") : v;
        o.originPx = {cam.at("origin_px")[0].get<double>(), cam.at("origin_px")[1].get<double>()};
        o.pxPerM = cam.at("pixels_per_meter").get<double>();
        if (!(o.pxPerM > 1.0))
            throw std::invalid_argument("OrthoView pixels_per_meter must be > 1");
        const auto& tw = cam.at("toward_camera");
        const auto upA = cam.value("up", J::array({0.0, 1.0, 0.0}));
        o.toward = norm3({tw[0].get<double>(), tw[1].get<double>(), tw[2].get<double>()});
        const Vec3 upIn = norm3({upA[0].get<double>(), upA[1].get<double>(), upA[2].get<double>()});
        o.right = norm3(cross3(upIn, o.toward));
        o.up = cross3(o.toward, o.right);
        return o;
    }

    Pt2 project(Vec3 p) const {
        return {originPx.x + pxPerM * dot3(right, p), originPx.y - pxPerM * dot3(up, p)};
    }

    Vec3 unproject(Pt2 px, double depthAlongToward) const {
        const double uM = (px.x - originPx.x) / pxPerM;
        const double vM = (originPx.y - px.y) / pxPerM;
        return add3(add3(mul3(right, uM), mul3(up, vM)), mul3(toward, depthAlongToward));
    }

    double depthToward(Vec3 p) const { return dot3(toward, p); }
};

std::map<std::string, OrthoView> parseViewsMap(const J& viewsSpec) {
    std::map<std::string, OrthoView> out;
    if (viewsSpec.is_array()) {
        for (const auto& v : viewsSpec) {
            auto ov = OrthoView::fromJSON(v);
            out[ov.id] = ov;
        }
    } else if (viewsSpec.is_object()) {
        if (viewsSpec.contains("views"))
            return parseViewsMap(viewsSpec.at("views"));
        for (const auto& [k, v] : viewsSpec.items()) {
            J copy = v;
            if (!copy.contains("id"))
                copy["id"] = k;
            out[k] = OrthoView::fromJSON(copy);
        }
    }
    if (out.empty())
        out["front"] = OrthoView{};
    return out;
}

double pointToSegmentDist(Pt2 p, Pt2 a, Pt2 b, double& outT) {
    const Pt2 ab = b - a;
    const double l2 = dot2(ab, ab);
    outT = l2 > 1e-12 ? std::clamp(dot2(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    return len2(p - (a + ab * outT));
}

bool segmentsProperlyIntersect2D(Pt2 a, Pt2 b, Pt2 c, Pt2 d) {
    const auto orient = [](Pt2 p, Pt2 q, Pt2 r) { return cross2(q - p, r - p); };
    const double o1 = orient(a, b, c), o2 = orient(a, b, d);
    const double o3 = orient(c, d, a), o4 = orient(c, d, b);
    return (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9);
}

enum class EdgeRole : uint8_t { FreeHem = 0, Attached = 1, Slit = 2 };

EdgeRole roleFromString(const std::string& s) {
    if (s == "attached" || s == "attach" || s == "belt" || s == "pinned")
        return EdgeRole::Attached;
    if (s == "slit" || s == "side_slit" || s == "parting")
        return EdgeRole::Slit;
    return EdgeRole::FreeHem;
}

struct PanelPlanarMesh {
    std::vector<Pt2> ptsPx;
    std::vector<std::array<uint32_t, 3>> tris; // CCW in world (right, up) space!
    std::vector<uint32_t> boundaryVerts;       // Ordered CCW in world (right, up) space
    std::vector<EdgeRole> boundaryEdgeRoles;   // Role of edge boundaryVerts[i] -> boundaryVerts[(i+1)%B]
};

// Triangulates a simple 2D polygon with resampled boundary and refined isotropic interior vertices
// while strictly preserving the exact boundary loop (zero T-junctions, guaranteed 2-manifold).
PanelPlanarMesh triangulatePanelPolygon2D(const std::vector<Pt2>& rawPolyPx,
                                          const std::vector<EdgeRole>& rawSegRoles,
                                          double targetEdgePx) {
    const size_t nRaw = rawPolyPx.size();
    if (nRaw < 3)
        throw std::invalid_argument("Garment panel outline_px requires at least 3 vertices");
    targetEdgePx = std::clamp(targetEdgePx, 1.2, 40.0);

    // Convert pixel Y-down to world-aligned 2D (x = px.x, y = -px.y) so CCW matches +toward normal!
    struct WPt {
        double x{}, y{};
    };
    std::vector<WPt> loop;
    std::vector<EdgeRole> roles;
    for (size_t i = 0; i < nRaw; ++i) {
        const Pt2 a = rawPolyPx[i];
        const Pt2 b = rawPolyPx[(i + 1) % nRaw];
        const EdgeRole role = i < rawSegRoles.size() ? rawSegRoles[i] : EdgeRole::FreeHem;
        const double segLen = len2(b - a);
        const int steps = std::max(1, int(std::ceil(segLen / targetEdgePx)));
        for (int s = 0; s < steps; ++s) {
            const double t = double(s) / double(steps);
            const Pt2 p = a + (b - a) * t;
            loop.push_back({p.x, -p.y});
            roles.push_back(role);
        }
    }

    // Signed area in world-aligned (x, -y): ensure CCW (> 0)
    double signedArea2 = 0.0;
    for (size_t i = 0; i < loop.size(); ++i) {
        const auto& p = loop[i];
        const auto& q = loop[(i + 1) % loop.size()];
        signedArea2 += p.x * q.y - q.x * p.y;
    }
    if (std::abs(signedArea2) < 1e-6)
        throw std::invalid_argument("Degenerate zero-area garment panel outline");
    if (signedArea2 < 0.0) {
        std::reverse(loop.begin(), loop.end());
        // Reversing vertex order shifts segment role k (was k -> k+1) to reverse edge
        const size_t B = roles.size();
        std::vector<EdgeRole> revRoles(B);
        for (size_t i = 0; i < B; ++i) {
            // New edge i goes from old (B-1-i) to old (B-2-i), which was old segment (B-2-i)
            revRoles[i] = roles[(B + B - 2 - i) % B];
        }
        roles = std::move(revRoles);
    }

    // Check self-intersections on resampled boundary
    const size_t B = loop.size();
    for (size_t i = 0; i < B; ++i) {
        const Pt2 a{loop[i].x, loop[i].y}, b{loop[(i + 1) % B].x, loop[(i + 1) % B].y};
        for (size_t j = i + 2; j < B; ++j) {
            if (i == 0 && j + 1 == B)
                continue;
            const Pt2 c{loop[j].x, loop[j].y}, d{loop[(j + 1) % B].x, loop[(j + 1) % B].y};
            if (segmentsProperlyIntersect2D(a, b, c, d))
                throw std::invalid_argument("Garment panel outline_px self-intersects");
        }
    }

    // Ear-clipping triangulation of simple CCW polygon
    std::vector<uint32_t> active(B);
    std::iota(active.begin(), active.end(), 0u);
    std::vector<std::array<uint32_t, 3>> tris;
    tris.reserve(B - 2);

    auto triArea2 = [&](uint32_t ia, uint32_t ib, uint32_t ic) {
        const auto &a = loop[ia], &b = loop[ib], &c = loop[ic];
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    auto ptInTri = [&](WPt p, WPt a, WPt b, WPt c) {
        const double c1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        const double c2 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x);
        const double c3 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x);
        return c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9;
    };

    int guard = 0;
    while (active.size() > 3 && guard < int(B * B + 32)) {
        ++guard;
        bool clipped = false;
        double bestMinAngleScore = -1.0;
        size_t bestIdx = 0;
        for (size_t k = 0; k < active.size(); ++k) {
            const uint32_t prev = active[(k + active.size() - 1) % active.size()];
            const uint32_t curr = active[k];
            const uint32_t next = active[(k + 1) % active.size()];
            const double a2 = triArea2(prev, curr, next);
            if (a2 <= 1e-8)
                continue;
            bool anyInside = false;
            for (uint32_t other : active) {
                if (other == prev || other == curr || other == next)
                    continue;
                if (ptInTri(loop[other], loop[prev], loop[curr], loop[next])) {
                    anyInside = true;
                    break;
                }
            }
            if (anyInside)
                continue;
            const double l0 = std::hypot(loop[curr].x - loop[prev].x, loop[curr].y - loop[prev].y);
            const double l1 = std::hypot(loop[next].x - loop[curr].x, loop[next].y - loop[curr].y);
            const double l2 = std::hypot(loop[prev].x - loop[next].x, loop[prev].y - loop[next].y);
            const double score = a2 / std::max(1e-9, l0 * l0 + l1 * l1 + l2 * l2);
            if (score > bestMinAngleScore) {
                bestMinAngleScore = score;
                bestIdx = k;
                clipped = true;
            }
        }
        if (!clipped) {
            // Fallback: clip largest positive-area ear
            for (size_t k = 0; k < active.size(); ++k) {
                const uint32_t prev = active[(k + active.size() - 1) % active.size()];
                const uint32_t curr = active[k];
                const uint32_t next = active[(k + 1) % active.size()];
                if (triArea2(prev, curr, next) > 1e-11) {
                    bestIdx = k;
                    clipped = true;
                    break;
                }
            }
            if (!clipped)
                break;
        }
        const uint32_t prev = active[(bestIdx + active.size() - 1) % active.size()];
        const uint32_t curr = active[bestIdx];
        const uint32_t next = active[(bestIdx + 1) % active.size()];
        tris.push_back({prev, curr, next});
        active.erase(active.begin() + long(bestIdx));
    }
    if (active.size() == 3)
        tris.push_back({active[0], active[1], active[2]});

    // Protect boundary edges so refinement never splits the perimeter loop
    std::set<std::pair<uint32_t, uint32_t>> boundaryEdgeSet;
    for (size_t i = 0; i < B; ++i)
        boundaryEdgeSet.insert(std::minmax(uint32_t(i), uint32_t((i + 1) % B)));

    // Iteratively refine interior edges > 1.25 * targetEdgePx + Lawson Delaunay flips + Laplacian relax
    const double splitThresh = targetEdgePx * 1.28;
    for (int pass = 0; pass < 12 && loop.size() < 18000; ++pass) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midMap;
        for (const auto& t : tris) {
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = t[size_t(e)], v = t[size_t((e + 1) % 3)];
                const auto key = std::minmax(u, v);
                if (boundaryEdgeSet.contains(key) || midMap.contains(key))
                    continue;
                const double len = std::hypot(loop[u].x - loop[v].x, loop[u].y - loop[v].y);
                if (len > splitThresh) {
                    const uint32_t mid = uint32_t(loop.size());
                    loop.push_back({0.5 * (loop[u].x + loop[v].x), 0.5 * (loop[u].y + loop[v].y)});
                    midMap[key] = mid;
                }
            }
        }
        if (midMap.empty())
            break;

        std::vector<std::array<uint32_t, 3>> nextTris;
        nextTris.reserve(tris.size() * 2);
        for (const auto& t : tris) {
            const uint32_t v0 = t[0], v1 = t[1], v2 = t[2];
            const auto i01 = midMap.find(std::minmax(v0, v1));
            const auto i12 = midMap.find(std::minmax(v1, v2));
            const auto i20 = midMap.find(std::minmax(v2, v0));
            const int sc = int(i01 != midMap.end()) + int(i12 != midMap.end()) +
                           int(i20 != midMap.end());
            if (sc == 0) {
                nextTris.push_back(t);
            } else if (sc == 3) {
                const uint32_t m01 = i01->second, m12 = i12->second, m20 = i20->second;
                nextTris.push_back({v0, m01, m20});
                nextTris.push_back({m01, v1, m12});
                nextTris.push_back({m20, m12, v2});
                nextTris.push_back({m01, m12, m20});
            } else if (sc == 1) {
                uint32_t a = v0, b = v1, c = v2, mab = 0;
                if (i01 != midMap.end()) {
                    mab = i01->second;
                } else if (i12 != midMap.end()) {
                    a = v1;
                    b = v2;
                    c = v0;
                    mab = i12->second;
                } else {
                    a = v2;
                    b = v0;
                    c = v1;
                    mab = i20->second;
                }
                nextTris.push_back({a, mab, c});
                nextTris.push_back({mab, b, c});
            } else {
                uint32_t a = v0, b = v1, c = v2, mab = 0, mbc = 0;
                if (i01 == midMap.end()) {
                    a = v1;
                    b = v2;
                    c = v0;
                    mab = i12->second;
                    mbc = i20->second;
                } else if (i12 == midMap.end()) {
                    a = v2;
                    b = v0;
                    c = v1;
                    mab = i20->second;
                    mbc = i01->second;
                } else {
                    mab = i01->second;
                    mbc = i12->second;
                }
                nextTris.push_back({mab, b, mbc});
                const double d1 = std::hypot(loop[a].x - loop[mbc].x, loop[a].y - loop[mbc].y);
                const double d2 = std::hypot(loop[c].x - loop[mab].x, loop[c].y - loop[mab].y);
                if (d1 <= d2) {
                    nextTris.push_back({a, mab, mbc});
                    nextTris.push_back({a, mbc, c});
                } else {
                    nextTris.push_back({a, mab, c});
                    nextTris.push_back({mab, mbc, c});
                }
            }
        }
        tris = std::move(nextTris);

        // Edge flips on interior edges to maximize minimum angles (Delaunay condition)
        for (int flipIter = 0; flipIter < 2; ++flipIter) {
            std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> edgeTris;
            for (size_t ti = 0; ti < tris.size(); ++ti) {
                for (int e = 0; e < 3; ++e) {
                    const auto key = std::minmax(tris[ti][size_t(e)], tris[ti][size_t((e + 1) % 3)]);
                    if (!boundaryEdgeSet.contains(key))
                        edgeTris[key].push_back(ti);
                }
            }
            for (const auto& [key, adj] : edgeTris) {
                if (adj.size() != 2)
                    continue;
                const size_t t0 = adj[0], t1 = adj[1];
                // Find directed edge (u -> v) in t0 and opposite vertices c, d
                uint32_t u = 0, v = 0, c = 0, d = 0;
                bool found0 = false, found1 = false;
                for (int e = 0; e < 3; ++e) {
                    const uint32_t a = tris[t0][size_t(e)], b = tris[t0][size_t((e + 1) % 3)];
                    if (edgeKey(a, b) == key) {
                        u = a;
                        v = b;
                        c = tris[t0][size_t((e + 2) % 3)];
                        found0 = true;
                        break;
                    }
                }
                for (int e = 0; e < 3; ++e) {
                    const uint32_t a = tris[t1][size_t(e)], b = tris[t1][size_t((e + 1) % 3)];
                    if (a == v && b == u) {
                        d = tris[t1][size_t((e + 2) % 3)];
                        found1 = true;
                        break;
                    }
                }
                if (!found0 || !found1 || c == d)
                    continue;
                // Check convex quad (c, u, d, v) and shorter diagonal
                if (triArea2(c, u, d) > 1e-7 && triArea2(d, v, c) > 1e-7) {
                    const double curLen2 = (loop[u].x - loop[v].x) * (loop[u].x - loop[v].x) +
                                           (loop[u].y - loop[v].y) * (loop[u].y - loop[v].y);
                    const double altLen2 = (loop[c].x - loop[d].x) * (loop[c].x - loop[d].x) +
                                           (loop[c].y - loop[d].y) * (loop[c].y - loop[d].y);
                    if (altLen2 < curLen2 * 0.92) {
                        tris[t0] = {c, u, d};
                        tris[t1] = {d, v, c};
                    }
                }
            }
        }

        // Gentle interior Laplacian smoothing (preserving positive triangle orientation)
        std::vector<std::vector<uint32_t>> vAdj(loop.size());
        std::vector<std::vector<size_t>> vTris(loop.size());
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = tris[ti][size_t(e)], b = tris[ti][size_t((e + 1) % 3)];
                vAdj[a].push_back(b);
                vTris[a].push_back(ti);
            }
        }
        for (size_t vi = B; vi < loop.size(); ++vi) {
            if (vAdj[vi].empty())
                continue;
            double sx = 0.0, sy = 0.0;
            for (uint32_t nb : vAdj[vi]) {
                sx += loop[nb].x;
                sy += loop[nb].y;
            }
            const WPt old = loop[vi];
            loop[vi] = {0.5 * old.x + 0.5 * (sx / double(vAdj[vi].size())),
                        0.5 * old.y + 0.5 * (sy / double(vAdj[vi].size()))};
            bool ok = true;
            for (size_t ti : vTris[vi]) {
                if (triArea2(tris[ti][0], tris[ti][1], tris[ti][2]) <= 1e-7) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                loop[vi] = old;
        }
    }

    PanelPlanarMesh out;
    out.ptsPx.reserve(loop.size());
    for (const auto& p : loop)
        out.ptsPx.push_back({p.x, -p.y});
    out.tris = std::move(tris);
    out.boundaryVerts.resize(B);
    std::iota(out.boundaryVerts.begin(), out.boundaryVerts.end(), 0u);
    out.boundaryEdgeRoles = std::move(roles);
    return out;
}

// Rasterized orthographic front-depth field with horizontal crotch-gap bridging so panels spanning
// across two separate thighs drape smoothly from thigh to thigh instead of collapsing into empty air!
struct DrapeEnvelopeGrid {
    int x0{}, y0{}, gw{}, gh{};
    double binPx{2.5};
    std::vector<float> rawDepth;
    std::vector<float> bridgedDepth;

    void build(const Mesh& collider, const OrthoView& vw, double stepPx = 2.5) {
        binPx = std::max(1.0, stepPx);
        if (collider.triangles.empty())
            return;
        double minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
        std::vector<Pt2> proj(collider.positions.size());
        std::vector<float> dep(collider.positions.size());
        for (size_t i = 0; i < collider.positions.size(); ++i) {
            proj[i] = vw.project(collider.positions[i]);
            dep[i] = float(vw.depthToward(collider.positions[i]));
            minX = std::min(minX, proj[i].x);
            maxX = std::max(maxX, proj[i].x);
            minY = std::min(minY, proj[i].y);
            maxY = std::max(maxY, proj[i].y);
        }
        x0 = int(std::floor(minX / binPx)) - 4;
        y0 = int(std::floor(minY / binPx)) - 4;
        gw = std::clamp(int(std::ceil(maxX / binPx)) - x0 + 8, 1, 2048);
        gh = std::clamp(int(std::ceil(maxY / binPx)) - y0 + 8, 1, 2048);
        const float negInf = -std::numeric_limits<float>::infinity();
        rawDepth.assign(size_t(gw) * gh, negInf);

        for (size_t f = 0; f + 2 < collider.triangles.size(); f += 3) {
            const uint32_t i0 = collider.triangles[f], i1 = collider.triangles[f + 1],
                           i2 = collider.triangles[f + 2];
            const Pt2 a = proj[i0], b = proj[i1], c = proj[i2];
            const double den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
            if (std::abs(den) < 1e-10)
                continue;
            const int gx0 = std::clamp(int(std::floor(std::min({a.x, b.x, c.x}) / binPx)) - x0, 0, gw - 1);
            const int gx1 = std::clamp(int(std::ceil(std::max({a.x, b.x, c.x}) / binPx)) - x0, 0, gw - 1);
            const int gy0 = std::clamp(int(std::floor(std::min({a.y, b.y, c.y}) / binPx)) - y0, 0, gh - 1);
            const int gy1 = std::clamp(int(std::ceil(std::max({a.y, b.y, c.y}) / binPx)) - y0, 0, gh - 1);
            for (int gy = gy0; gy <= gy1; ++gy) {
                const double py = (gy + y0 + 0.5) * binPx;
                for (int gx = gx0; gx <= gx1; ++gx) {
                    const double px = (gx + x0 + 0.5) * binPx;
                    const double w0 = ((b.y - c.y) * (px - c.x) + (c.x - b.x) * (py - c.y)) / den;
                    const double w1 = ((c.y - a.y) * (px - c.x) + (a.x - c.x) * (py - c.y)) / den;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
                        const float z = float(w0 * dep[i0] + w1 * dep[i1] + w2 * dep[i2]);
                        float& cell = rawDepth[size_t(gy) * gw + gx];
                        cell = std::max(cell, z);
                    }
                }
            }
        }

        // Build row-wise taut horizontal bridge across inter-thigh gaps + smooth 2D Gaussian relax
        // (never falling below rawDepth!) so cloth bridges smoothly across separate legs.
        bridgedDepth = rawDepth;
        for (int gy = 0; gy < gh; ++gy) {
            int firstValid = -1, lastValid = -1;
            for (int gx = 0; gx < gw; ++gx) {
                if (std::isfinite(rawDepth[size_t(gy) * gw + gx])) {
                    if (firstValid < 0)
                        firstValid = gx;
                    lastValid = gx;
                }
            }
            if (firstValid < 0)
                continue;
            // Upper convex hull / taut string across each horizontal scanline [firstValid..lastValid]
            int prevValid = firstValid;
            for (int gx = firstValid + 1; gx <= lastValid; ++gx) {
                if (std::isfinite(rawDepth[size_t(gy) * gw + gx])) {
                    if (gx > prevValid + 1) {
                        const float zA = rawDepth[size_t(gy) * gw + prevValid];
                        const float zB = rawDepth[size_t(gy) * gw + gx];
                        for (int k = prevValid + 1; k < gx; ++k) {
                            const float t = float(k - prevValid) / float(gx - prevValid);
                            // Slight natural catenary sag (4 mm max) across inter-thigh gap
                            const float sag = 0.004f * 4.0f * t * (1.0f - t);
                            bridgedDepth[size_t(gy) * gw + k] = (1.0f - t) * zA + t * zB - sag;
                        }
                    }
                    prevValid = gx;
                }
            }
            // Extrapolate outer edges horizontally up to 24 cells for wide curling panel corners
            const float zLeft = bridgedDepth[size_t(gy) * gw + firstValid];
            const float zRight = bridgedDepth[size_t(gy) * gw + lastValid];
            for (int k = std::max(0, firstValid - 28); k < firstValid; ++k)
                bridgedDepth[size_t(gy) * gw + k] =
                    zLeft - 0.0025f * float(firstValid - k); // wrap around hip side!
            for (int k = lastValid + 1; k <= std::min(gw - 1, lastValid + 28); ++k)
                bridgedDepth[size_t(gy) * gw + k] = zRight - 0.0025f * float(k - lastValid);
        }

        // Smooth bridgedDepth while strictly clamping >= rawDepth so cloth never dips inside collider!
        for (int iter = 0; iter < 10; ++iter) {
            std::vector<float> next = bridgedDepth;
            for (int gy = 1; gy + 1 < gh; ++gy) {
                for (int gx = 1; gx + 1 < gw; ++gx) {
                    double sum = 0.0;
                    int cnt = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const float v = bridgedDepth[size_t(gy + dy) * gw + (gx + dx)];
                            if (std::isfinite(v)) {
                                const int w = (dx == 0 && dy == 0) ? 4 : 1;
                                sum += w * v;
                                cnt += w;
                            }
                        }
                    }
                    if (cnt > 0) {
                        const float sm = float(sum / cnt);
                        const float raw = rawDepth[size_t(gy) * gw + gx];
                        next[size_t(gy) * gw + gx] = std::isfinite(raw) ? std::max(raw, sm) : sm;
                    }
                }
            }
            bridgedDepth = std::move(next);
        }
    }

    double sampleSmoothDepth(Pt2 px, double fallbackZ = 0.16) const {
        if (gw <= 0 || gh <= 0)
            return fallbackZ;
        const double fx = px.x / binPx - 0.5 - x0;
        const double fy = px.y / binPx - 0.5 - y0;
        const int ix = std::clamp(int(std::floor(fx)), 0, gw - 1);
        const int iy = std::clamp(int(std::floor(fy)), 0, gh - 1);
        const int ix1 = std::min(gw - 1, ix + 1);
        const int iy1 = std::min(gh - 1, iy + 1);
        const double tx = std::clamp(fx - ix, 0.0, 1.0);
        const double ty = std::clamp(fy - iy, 0.0, 1.0);
        const float v00 = bridgedDepth[size_t(iy) * gw + ix];
        const float v10 = bridgedDepth[size_t(iy) * gw + ix1];
        const float v01 = bridgedDepth[size_t(iy1) * gw + ix];
        const float v11 = bridgedDepth[size_t(iy1) * gw + ix1];
        if (!std::isfinite(v00) || !std::isfinite(v10) || !std::isfinite(v01) || !std::isfinite(v11)) {
            for (float v : {v00, v10, v01, v11})
                if (std::isfinite(v))
                    return double(v);
            return fallbackZ;
        }
        const double top = (1.0 - tx) * v00 + tx * v10;
        const double bot = (1.0 - tx) * v01 + tx * v11;
        return (1.0 - ty) * top + ty * bot;
    }

    double sampleRawMaxNeighborhood(Pt2 px, int rad = 1) const {
        if (gw <= 0 || gh <= 0)
            return -std::numeric_limits<double>::infinity();
        const int cx = int(std::floor(px.x / binPx)) - x0;
        const int cy = int(std::floor(px.y / binPx)) - y0;
        float best = -std::numeric_limits<float>::infinity();
        for (int dy = -rad; dy <= rad; ++dy) {
            const int yy = cy + dy;
            if (yy < 0 || yy >= gh)
                continue;
            for (int dx = -rad; dx <= rad; ++dx) {
                const int xx = cx + dx;
                if (xx < 0 || xx >= gw)
                    continue;
                best = std::max(best, rawDepth[size_t(yy) * gw + xx]);
            }
        }
        return double(best);
    }
};

// Generates a smooth watertight lofted trouser thigh or pelvic saddle solid
Mesh buildLoftedTubeSolid(int rings, int segs,
                          const std::function<void(double t, Vec3& center, double& rx, double& rz,
                                                   double& superExp,
                                                   std::function<double(double)>& radialMod)>& evalRing) {
    Mesh m;
    m.positions.reserve(size_t(rings) * segs + 2);
    for (int r = 0; r < rings; ++r) {
        const double t = double(r) / double(rings - 1);
        Vec3 c{};
        double rx = 0.1, rz = 0.1, superExp = 1.0;
        std::function<double(double)> modFn;
        evalRing(t, c, rx, rz, superExp, modFn);
        for (int j = 0; j < segs; ++j) {
            const double ang = (2.0 * std::numbers::pi * j) / double(segs);
            const double ca = std::cos(ang), sa = std::sin(ang);
            const double sx = std::copysign(std::pow(std::abs(ca), superExp), ca);
            const double sz = std::copysign(std::pow(std::abs(sa), superExp), sa);
            const double extra = modFn ? modFn(ang) : 0.0;
            m.positions.push_back({c.x + (rx + extra) * sx, c.y, c.z + (rz + extra) * sz});
        }
    }
    // Bottom & top center caps for guaranteed 2-manifold watertightness
    Vec3 cBot{}, cTop{};
    double dummyA, dummyB, dummyC;
    std::function<double(double)> dummyFn;
    evalRing(0.0, cBot, dummyA, dummyB, dummyC, dummyFn);
    evalRing(1.0, cTop, dummyA, dummyB, dummyC, dummyFn);
    const uint32_t botCapIdx = uint32_t(m.positions.size());
    m.positions.push_back(cBot);
    const uint32_t topCapIdx = uint32_t(m.positions.size());
    m.positions.push_back(cTop);

    for (int r = 0; r + 1 < rings; ++r) {
        for (int j = 0; j < segs; ++j) {
            const int j1 = (j + 1) % segs;
            const uint32_t a = uint32_t(r * segs + j);
            const uint32_t b = uint32_t(r * segs + j1);
            const uint32_t c = uint32_t((r + 1) * segs + j1);
            const uint32_t d = uint32_t((r + 1) * segs + j);
            // Outward normal: as ang goes 0 (+X) -> pi/2 (+Z), b - a points +Z, d - a points +Y;
            // (+Y) x (+Z) = +X outward -> winding (a, d, c) and (a, c, b)!
            m.triangles.insert(m.triangles.end(), {a, d, c, a, c, b});
        }
    }
    // Bottom cap (normal -Y)
    for (int j = 0; j < segs; ++j) {
        const uint32_t a = uint32_t(j);
        const uint32_t b = uint32_t((j + 1) % segs);
        m.triangles.insert(m.triangles.end(), {botCapIdx, a, b});
    }
    // Top cap (normal +Y)
    const uint32_t topBase = uint32_t((rings - 1) * segs);
    for (int j = 0; j < segs; ++j) {
        const uint32_t a = topBase + uint32_t(j);
        const uint32_t b = topBase + uint32_t((j + 1) % segs);
        m.triangles.insert(m.triangles.end(), {topCapIdx, b, a});
    }
    m.faceMaterials.assign(m.triangles.size() / 3, "trouser_fabric");
    m.faceIDs.resize(m.faceMaterials.size());
    std::iota(m.faceIDs.begin(), m.faceIDs.end(), 0u);
    m.cutFaces.assign(m.faceMaterials.size(), 0);
    return m;
}

struct GLBAttr {
    size_t width{};
    std::vector<float> values;
};

GLBAttr unpackAttr(const cgltf_data& doc, size_t accIdx) {
    const auto& a = doc.accessors[accIdx];
    GLBAttr out{cgltf_num_components(a.type), {}};
    out.values.resize(a.count * out.width);
    if (cgltf_accessor_unpack_floats(&a, out.values.data(), out.values.size()) != out.values.size())
        throw std::invalid_argument("Unreadable GLB vertex attribute in reference-garment");
    return out;
}

// Excises the fused skirt/tunic-pelvis band on a body mesh while preserving 100% of vertex
// attributes (UVs, normals, tangents) on surviving faces and small detached accessory components!
void exciseFusedTunicBandWithAttrs(Mesh& mesh, std::map<std::string, GLBAttr>& attrs,
                                   const J& underbodySpec, size_t& outExcisedTris,
                                   size_t& outProtectedCompVerts) {
    outExcisedTris = 0;
    outProtectedCompVerts = 0;
    if (mesh.triangles.empty())
        return;

    const double beltY = underbodySpec.value("belt_bottom_y_m", 0.932);
    const double kneeY = underbodySpec.value("knee_top_y_m", 0.495);
    const double maxHipHalfX = underbodySpec.value("max_hip_half_width_m", 0.308);
    const double pouchInnerX = underbodySpec.value("pouch_inner_x_m", 0.182);
    const double pouchBottomY = underbodySpec.value("pouch_bottom_y_m", 0.864);
    const double rearKeepZ = underbodySpec.value("rear_keep_z_m", -0.35);

    struct AABB {
        Vec3 lo{}, hi{};
    };
    std::vector<AABB> preserveBoxes;
    if (underbodySpec.contains("preserve_zones")) {
        for (const auto& pz : underbodySpec.at("preserve_zones")) {
            preserveBoxes.push_back(
                {{pz.at("min")[0].get<double>(), pz.at("min")[1].get<double>(),
                  pz.at("min")[2].get<double>()},
                 {pz.at("max")[0].get<double>(), pz.at("max")[1].get<double>(),
                  pz.at("max")[2].get<double>()}});
        }
    }

    // 1. Identify welded connected components so detached belt accessories (nunchaku, chains) stay untouched
    using WKey = std::tuple<int64_t, int64_t, int64_t>;
    std::map<WKey, size_t> weldMap;
    std::vector<size_t> vWeld(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        const auto& p = mesh.positions[i];
        const WKey k{int64_t(std::llround(p.x * 1e5)), int64_t(std::llround(p.y * 1e5)),
                     int64_t(std::llround(p.z * 1e5))};
        auto [it, ins] = weldMap.emplace(k, weldMap.size());
        (void)ins;
        vWeld[i] = it->second;
    }
    const size_t nWeld = weldMap.size();
    std::vector<std::vector<size_t>> wAdj(nWeld);
    for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
        const size_t a = vWeld[mesh.triangles[f]], b = vWeld[mesh.triangles[f + 1]],
                     c = vWeld[mesh.triangles[f + 2]];
        wAdj[a].push_back(b);
        wAdj[b].push_back(a);
        wAdj[b].push_back(c);
        wAdj[c].push_back(b);
        wAdj[c].push_back(a);
        wAdj[a].push_back(c);
    }
    std::vector<int> wComp(nWeld, -1);
    std::vector<size_t> compSizes;
    for (size_t w = 0; w < nWeld; ++w) {
        if (wComp[w] >= 0)
            continue;
        const int cid = int(compSizes.size());
        size_t sz = 0;
        std::queue<size_t> q;
        q.push(w);
        wComp[w] = cid;
        while (!q.empty()) {
            const size_t cur = q.front();
            q.pop();
            ++sz;
            for (size_t nb : wAdj[cur]) {
                if (wComp[nb] < 0) {
                    wComp[nb] = cid;
                    q.push(nb);
                }
            }
        }
        compSizes.push_back(sz);
    }
    size_t mainComp = 0;
    for (size_t c = 1; c < compSizes.size(); ++c)
        if (compSizes[c] > compSizes[mainComp])
            mainComp = c;

    // Smooth scalar excision field phiPos(p): > 0 means inside the fused skirt-pelvis zone to replace!
    auto evalPhiPos = [&](Vec3 p) -> double {
        for (const auto& b : preserveBoxes) {
            if (p.x >= b.lo.x && p.x <= b.hi.x && p.y >= b.lo.y && p.y <= b.hi.y &&
                p.z >= b.lo.z && p.z <= b.hi.z)
                return -1.0;
        }
        const double pouchBlend = quinticStep((std::abs(p.x) - pouchInnerX) / 0.020);
        const double localTopY = beltY * (1.0 - pouchBlend) + pouchBottomY * pouchBlend;
        const double dyTop = localTopY - p.y;
        const double dyBot = p.y - kneeY;
        const double dxSide = maxHipHalfX - std::abs(p.x);
        const double dzRear = p.z - rearKeepZ;
        return std::min({dyTop, dyBot, dxSide, dzRear});
    };

    std::vector<bool> isProtectedVert(mesh.positions.size(), false);
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        const size_t cid = size_t(wComp[vWeld[i]]);
        if (cid != mainComp && compSizes[cid] < compSizes[mainComp] * 0.65) {
            isProtectedVert[i] = true;
            ++outProtectedCompVerts;
        }
    }

    // Coarse-box bootstrap: if a long main-body edge (> 4cm) crosses through the excision box while
    // both endpoints sit outside, split it so phi == 0 clipping sees the interior!
    for (int pass = 0; pass < 4; ++pass) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> splitMap;
        for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
            const uint32_t tri[3] = {mesh.triangles[f], mesh.triangles[f + 1], mesh.triangles[f + 2]};
            if (isProtectedVert[tri[0]] || isProtectedVert[tri[1]] || isProtectedVert[tri[2]])
                continue;
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = tri[e], v = tri[(e + 1) % 3];
                const auto key = std::minmax(u, v);
                if (splitMap.contains(key))
                    continue;
                const Vec3 pa = mesh.positions[u], pb = mesh.positions[v];
                if (len3(sub3(pb, pa)) < 0.04)
                    continue;
                bool touchesInside = false;
                for (double s : {0.25, 0.5, 0.75}) {
                    if (evalPhiPos(add3(mul3(pa, 1.0 - s), mul3(pb, s))) > -0.02) {
                        touchesInside = true;
                        break;
                    }
                }
                if (touchesInside && (evalPhiPos(pa) <= 0.0 || evalPhiPos(pb) <= 0.0)) {
                    const uint32_t mid = uint32_t(mesh.positions.size());
                    mesh.positions.push_back(mul3(add3(pa, pb), 0.5));
                    isProtectedVert.push_back(false);
                    for (auto& [aname, att] : attrs) {
                        const size_t w = att.width;
                        for (size_t c = 0; c < w; ++c)
                            att.values.push_back(0.5f * (att.values[u * w + c] + att.values[v * w + c]));
                    }
                    splitMap[key] = mid;
                }
            }
        }
        if (splitMap.empty())
            break;
        std::vector<uint32_t> nextTris;
        nextTris.reserve(mesh.triangles.size() * 2);
        for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
            const uint32_t v0 = mesh.triangles[f], v1 = mesh.triangles[f + 1], v2 = mesh.triangles[f + 2];
            const auto i01 = splitMap.find(std::minmax(v0, v1));
            const auto i12 = splitMap.find(std::minmax(v1, v2));
            const auto i20 = splitMap.find(std::minmax(v2, v0));
            const int sc = int(i01 != splitMap.end()) + int(i12 != splitMap.end()) + int(i20 != splitMap.end());
            if (sc == 0) {
                nextTris.insert(nextTris.end(), {v0, v1, v2});
            } else if (sc == 3) {
                const uint32_t m01 = i01->second, m12 = i12->second, m20 = i20->second;
                nextTris.insert(nextTris.end(), {v0, m01, m20, m01, v1, m12, m20, m12, v2, m01, m12, m20});
            } else if (sc == 1) {
                uint32_t a = v0, b = v1, c = v2, mab = 0;
                if (i01 != splitMap.end()) {
                    mab = i01->second;
                } else if (i12 != splitMap.end()) {
                    a = v1; b = v2; c = v0; mab = i12->second;
                } else {
                    a = v2; b = v0; c = v1; mab = i20->second;
                }
                nextTris.insert(nextTris.end(), {a, mab, c, mab, b, c});
            } else {
                uint32_t a = v0, b = v1, c = v2, mab = 0, mbc = 0;
                if (i01 == splitMap.end()) {
                    a = v1; b = v2; c = v0; mab = i12->second; mbc = i20->second;
                } else if (i12 == splitMap.end()) {
                    a = v2; b = v0; c = v1; mab = i20->second; mbc = i01->second;
                } else {
                    mab = i01->second; mbc = i12->second;
                }
                nextTris.insert(nextTris.end(), {mab, b, mbc, a, mab, mbc, a, mbc, c});
            }
        }
        mesh.triangles = std::move(nextTris);
    }

    std::vector<double> phi(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i)
        phi[i] = isProtectedVert[i] ? -1.0 : evalPhiPos(mesh.positions[i]);

    // Clip triangles cleanly along phi == 0 so top/bottom seams are razor-straight with interpolated UVs!
    std::vector<Vec3> newPos = mesh.positions;
    std::map<std::string, GLBAttr> newAttrs = attrs;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> cutVertCache;

    auto getCutVertex = [&](uint32_t u, uint32_t v) -> uint32_t {
        const auto key = std::minmax(u, v);
        if (auto it = cutVertCache.find(key); it != cutVertCache.end())
            return it->second;
        const double pu = phi[u], pv = phi[v];
        const double t = std::abs(pu - pv) > 1e-12 ? std::clamp(pu / (pu - pv), 0.0, 1.0) : 0.5;
        const uint32_t idx = uint32_t(newPos.size());
        newPos.push_back(add3(mul3(mesh.positions[u], 1.0 - t), mul3(mesh.positions[v], t)));
        for (auto& [aname, att] : newAttrs) {
            const auto& src = attrs.at(aname);
            const size_t w = src.width;
            for (size_t c = 0; c < w; ++c) {
                const float val = float((1.0 - t) * src.values[u * w + c] + t * src.values[v * w + c]);
                att.values.push_back(val);
            }
            if (aname == "NORMAL") {
                const Vec3 n = norm3(
                    {att.values[idx * w + 0], att.values[idx * w + 1], att.values[idx * w + 2]});
                att.values[idx * w + 0] = float(n.x);
                att.values[idx * w + 1] = float(n.y);
                att.values[idx * w + 2] = float(n.z);
            }
        }
        cutVertCache[key] = idx;
        return idx;
    };

    std::vector<uint32_t> keptTris;
    keptTris.reserve(mesh.triangles.size());
    for (size_t f = 0; f + 2 < mesh.triangles.size(); f += 3) {
        const uint32_t tri[3] = {mesh.triangles[f], mesh.triangles[f + 1], mesh.triangles[f + 2]};
        const bool out0 = phi[tri[0]] > 0.0, out1 = phi[tri[1]] > 0.0, out2 = phi[tri[2]] > 0.0;
        const int nExcise = int(out0) + int(out1) + int(out2);
        if (nExcise == 0) {
            keptTris.insert(keptTris.end(), {tri[0], tri[1], tri[2]});
        } else if (nExcise == 3) {
            ++outExcisedTris;
        } else if (nExcise == 2) {
            // 1 vertex kept (phi <= 0), 2 excised -> 1 clipped triangle
            ++outExcisedTris;
            int k = !out0 ? 0 : (!out1 ? 1 : 2);
            const uint32_t a = tri[k], b = tri[(k + 1) % 3], c = tri[(k + 2) % 3];
            const uint32_t ab = getCutVertex(a, b);
            const uint32_t ac = getCutVertex(a, c);
            keptTris.insert(keptTris.end(), {a, ab, ac});
        } else {
            // 2 vertices kept, 1 vertex excised -> quad split into 2 triangles
            ++outExcisedTris;
            int ex = out0 ? 0 : (out1 ? 1 : 2);
            const uint32_t a = tri[ex], b = tri[(ex + 1) % 3], c = tri[(ex + 2) % 3];
            const uint32_t ab = getCutVertex(a, b);
            const uint32_t ac = getCutVertex(a, c);
            keptTris.insert(keptTris.end(), {ab, b, c, ab, c, ac});
        }
    }

    // Compact unreferenced vertices cleanly
    std::vector<int32_t> remap(newPos.size(), -1);
    std::vector<Vec3> compactPos;
    std::map<std::string, GLBAttr> compactAttrs;
    for (const auto& [aname, att] : newAttrs)
        compactAttrs.emplace(aname, GLBAttr{att.width, {}});

    for (uint32_t& vi : keptTris) {
        if (remap[vi] < 0) {
            remap[vi] = int32_t(compactPos.size());
            compactPos.push_back(newPos[vi]);
            for (auto& [aname, catt] : compactAttrs) {
                const auto& src = newAttrs.at(aname);
                for (size_t c = 0; c < src.width; ++c)
                    catt.values.push_back(src.values[vi * src.width + c]);
            }
        }
        vi = uint32_t(remap[vi]);
    }
    mesh.positions = std::move(compactPos);
    mesh.triangles = std::move(keptTris);
    attrs = std::move(compactAttrs);
}

void buildSeparatedTrousersAndPelvis(const J& underbodySpec, const Mesh* refBody,
                                     Mesh& outLeftThigh, Mesh& outRightThigh, Mesh& outPelvis) {
    const double beltY = underbodySpec.value("belt_bottom_y_m", 0.932);
    const double crotchY = underbodySpec.value("crotch_arch_y_m", 0.785);
    const double kneeY = underbodySpec.value("knee_top_y_m", 0.495);
    const double maxHipHalfX = underbodySpec.value("max_hip_half_width_m", 0.308);

    double hipCenterX = underbodySpec.value("hip_center_x_m", 0.146);
    double hipCenterZ = underbodySpec.value("hip_center_z_m", 0.004);
    double hipRx = underbodySpec.value("hip_rx_m", 0.134);
    double hipRz = underbodySpec.value("hip_rz_m", 0.158);

    // Auto-measure exact left/right knee-wrap cross-sections from refBody when available so the
    // separated trousers meet the knee wraps with zero step discontinuity on any character!
    struct LegSlice {
        double cx{0.188}, cz{0.015}, rx{0.104}, rz{0.136};
    };
    LegSlice kneeL{underbodySpec.value("knee_center_x_m", 0.188),
                   underbodySpec.value("knee_center_z_m", 0.015),
                   underbodySpec.value("knee_rx_m", 0.104),
                   underbodySpec.value("knee_rz_m", 0.136)};
    LegSlice kneeR = kneeL;
    kneeR.cx = -kneeL.cx;

    if (refBody && !refBody->positions.empty() && underbodySpec.value("auto_fit_knee_seam", true)) {
        auto measureKneeLeg = [&](double sign, LegSlice& sl) {
            double xLo = 1e9, xHi = -1e9, zLo = 1e9, zHi = -1e9;
            size_t cnt = 0;
            for (const auto& p : refBody->positions) {
                if (std::abs(p.y - (kneeY - 0.014)) <= 0.016 && sign * p.x > 0.025 &&
                    std::abs(p.x) <= maxHipHalfX + 0.03) {
                    xLo = std::min(xLo, p.x);
                    xHi = std::max(xHi, p.x);
                    zLo = std::min(zLo, p.z);
                    zHi = std::max(zHi, p.z);
                    ++cnt;
                }
            }
            if (cnt >= 12) {
                sl.cx = 0.5 * (xLo + xHi);
                sl.cz = 0.5 * (zLo + zHi);
                sl.rx = 0.5 * (xHi - xLo) * 0.99;
                sl.rz = 0.5 * (zHi - zLo) * 0.99;
            }
        };
        measureKneeLeg(+1.0, kneeL);
        measureKneeLeg(-1.0, kneeR);
    }

    const double billowM = underbodySpec.value("mid_billow_m", 0.022);
    const double gatherMm = underbodySpec.value("gather_above_knee_mm", 13.5);
    const int gatherFolds = std::max(2, underbodySpec.value("gather_folds", 5));

    auto makeThigh = [&](double sideSign, const LegSlice& kn) -> Mesh {
        // sideSign = +1 for left thigh (+X), -1 for right thigh (-X)
        const double yBot = kneeY - 0.020;
        const double yTop = beltY + 0.016;
        return buildLoftedTubeSolid(
            44, 56, [&](double t, Vec3& c, double& rx, double& rz, double& superExp,
                        std::function<double(double)>& modFn) {
                const double y = yBot + t * (yTop - yBot);
                const double u = std::clamp((y - kneeY) / std::max(0.05, beltY - kneeY), 0.0, 1.0);

                // Match exact knee center (kn.cx, kn.cz) for y <= kneeY so cuff is C1-flush!
                const double cx = kn.cx + (sideSign * hipCenterX - kn.cx) * quinticStep(u);
                const double cz = kn.cz + (hipCenterZ - kn.cz) * quinticStep(u) +
                                  0.008 * std::sin(std::numbers::pi * u);
                c = {cx, y, cz};

                const double billowBell = std::sin(std::numbers::pi * std::pow(u, 0.78));
                const double blousePeak =
                    (gatherMm * 0.001) * quinticStep(u / 0.065) * (1.0 - quinticStep((u - 0.075) / 0.16));

                const double baseRx = kn.rx + (hipRx - kn.rx) * quinticStep(u) + billowM * billowBell +
                                      blousePeak * 0.92;
                const double baseRz = kn.rz + (hipRz - kn.rz) * quinticStep(u) +
                                      billowM * 0.85 * billowBell + blousePeak * 1.05;

                // Ensure inner wall |cx| - rx stays >= 24mm below crotchY, blending smoothly above knee
                const double belowCrotch =
                    quinticStep(u / 0.08) * (1.0 - quinticStep((y - crotchY) / 0.045));
                const double maxAllowedRx =
                    belowCrotch > 1e-4 ? (std::abs(cx) - 0.026 * belowCrotch) : 10.0;
                rx = std::min(baseRx, std::max(0.065, maxAllowedRx));
                rz = baseRz;
                // Match knee superellipse roundness cleanly at bottom cuff
                superExp = 0.96 - 0.04 * quinticStep(u / 0.15);

                const double gatherEnv =
                    quinticStep(u / 0.045) * (1.0 - quinticStep((u - 0.065) / 0.22));
                const double drapeEnv = std::sin(std::numbers::pi * u);
                modFn = [=](double ang) {
                    const double bunch =
                        (gatherMm * 0.00032) * gatherEnv *
                        (0.6 * std::cos(gatherFolds * ang + sideSign * 4.5 * u) +
                         0.4 * std::sin((gatherFolds + 2) * ang - 7.0 * u));
                    const double crease =
                        0.0036 * drapeEnv * std::cos(3.0 * ang - sideSign * 0.55);
                    return bunch + crease;
                };
            });
    };

    outLeftThigh = makeThigh(+1.0, kneeL);
    outRightThigh = makeThigh(-1.0, kneeR);

    // Smooth rounded pelvic saddle / waist underbody from crotchY up to beltY + 0.024
    // Recessed slightly behind thigh fronts (hipRz * 0.92) so thighs lead naturally with no central block!
    const double pBot = crotchY + 0.002;
    const double pTop = beltY + 0.024;
    outPelvis = buildLoftedTubeSolid(
        24, 52, [&](double t, Vec3& c, double& rx, double& rz, double& superExp,
                    std::function<double(double)>& modFn) {
            const double y = pBot + t * (pTop - pBot);
            const double archOpen = quinticStep(t / 0.32);
            c = {0.0, y, -0.012 + 0.010 * t};
            rx = 0.035 + (hipCenterX + hipRx * 0.94 - 0.035) * archOpen;
            rz = 0.088 + (hipRz * 0.92 - 0.088) * archOpen;
            superExp = 1.0; // Pure smooth anatomical ellipse (never boxy!)
            modFn = [=](double ang) {
                const double glute = (std::sin(ang) < 0.0)
                                         ? 0.016 * std::pow(-std::sin(ang), 1.4) *
                                               std::abs(std::cos(ang * 1.0))
                                         : 0.0;
                return glute * archOpen;
            };
        });
}

// Appends a standalone Mesh into a GLB JSON + binary buffer with smooth crease-aware normals,
// tangents, planar UVs, and optional neutral material index, returning the new mesh index.
size_t appendStandaloneMeshToGLB(J& doc, std::vector<uint8_t>& bin, const Mesh& mesh,
                                 const std::string& name, int materialIdx = -1) {
    // Compute crease-aware smooth normals (cos >= 0.35) so outer/inner cloth faces shade smoothly
    // while the 3mm hem rim edge stays crisp!
    using WKey = std::tuple<int64_t, int64_t, int64_t>;
    std::map<WKey, size_t> wMap;
    std::vector<size_t> vWeld(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        const auto& p = mesh.positions[i];
        const WKey k{int64_t(std::llround(p.x * 1e6)), int64_t(std::llround(p.y * 1e6)),
                     int64_t(std::llround(p.z * 1e6))};
        auto [it, ins] = wMap.emplace(k, wMap.size());
        (void)ins;
        vWeld[i] = it->second;
    }
    const size_t nf = mesh.triangles.size() / 3;
    std::vector<Vec3> fNorm(nf);
    std::vector<std::vector<size_t>> wFaces(wMap.size());
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t a = mesh.triangles[3 * f], b = mesh.triangles[3 * f + 1],
                       c = mesh.triangles[3 * f + 2];
        fNorm[f] = norm3(cross3(sub3(mesh.positions[b], mesh.positions[a]),
                                sub3(mesh.positions[c], mesh.positions[a])),
                         {0.0, 1.0, 0.0});
        wFaces[vWeld[a]].push_back(f);
        wFaces[vWeld[b]].push_back(f);
        wFaces[vWeld[c]].push_back(f);
    }

    // Split vertices where crease angle exceeds ~68 degrees so GLB normal shading is razor-crisp on hem walls!
    std::vector<float> posF, normF, tanF, uvF;
    std::vector<uint32_t> idxOut(nf * 3);
    posF.reserve(nf * 9);
    normF.reserve(nf * 9);
    tanF.reserve(nf * 12);
    uvF.reserve(nf * 6);

    std::array<float, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    std::map<std::tuple<size_t, int64_t, int64_t, int64_t>, uint32_t> splitVertCache;

    for (size_t f = 0; f < nf; ++f) {
        const Vec3 fn = fNorm[f];
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = mesh.triangles[3 * f + size_t(k)];
            Vec3 sn{0, 0, 0};
            for (size_t adjF : wFaces[vWeld[vi]]) {
                if (dot3(fn, fNorm[adjF]) >= 0.38)
                    sn = add3(sn, fNorm[adjF]);
            }
            sn = norm3(sn, fn);
            const auto cKey = std::make_tuple(vWeld[vi], int64_t(std::llround(sn.x * 1e4)),
                                              int64_t(std::llround(sn.y * 1e4)),
                                              int64_t(std::llround(sn.z * 1e4)));
            auto it = splitVertCache.find(cKey);
            if (it != splitVertCache.end()) {
                idxOut[3 * f + size_t(k)] = it->second;
                continue;
            }
            const uint32_t outIdx = uint32_t(posF.size() / 3);
            splitVertCache[cKey] = outIdx;
            idxOut[3 * f + size_t(k)] = outIdx;

            const Vec3 p = mesh.positions[vi];
            const float px = float(p.x), py = float(p.y), pz = float(p.z);
            posF.insert(posF.end(), {px, py, pz});
            lo = {std::min(lo[0], px), std::min(lo[1], py), std::min(lo[2], pz)};
            hi = {std::max(hi[0], px), std::max(hi[1], py), std::max(hi[2], pz)};

            normF.insert(normF.end(), {float(sn.x), float(sn.y), float(sn.z)});
            const Vec3 tg =
                norm3(cross3(std::abs(sn.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, sn), {1, 0, 0});
            tanF.insert(tanF.end(), {float(tg.x), float(tg.y), float(tg.z), 1.0f});
            uvF.insert(uvF.end(), {float(p.x * 1.5 + 0.5), float(1.0 - p.y * 1.0)});
        }
    }

    const size_t posAcc = detail::appendClothAccessor(doc, bin, posF, 3);
    doc.at("accessors").at(posAcc)["min"] = {lo[0], lo[1], lo[2]};
    doc.at("accessors").at(posAcc)["max"] = {hi[0], hi[1], hi[2]};
    const size_t normAcc = detail::appendClothAccessor(doc, bin, normF, 3);
    const size_t tanAcc = detail::appendClothAccessor(doc, bin, tanF, 4);
    const size_t uvAcc = detail::appendClothAccessor(doc, bin, uvF, 2);
    const size_t idxAcc = detail::appendClothAccessor(doc, bin, idxOut, 1, true);

    J prim = {{"attributes",
               {{"POSITION", posAcc}, {"NORMAL", normAcc}, {"TANGENT", tanAcc}, {"TEXCOORD_0", uvAcc}}},
              {"indices", idxAcc},
              {"mode", 4}};
    if (materialIdx >= 0)
        prim["material"] = materialIdx;

    doc["meshes"].push_back({{"name", name}, {"primitives", J::array({std::move(prim)})}});
    return doc["meshes"].size() - 1;
}

int ensureNeutralClothMaterialGLB(J& doc, const std::string& matName,
                                  std::array<double, 4> baseColor = {0.23, 0.20, 0.17, 1.0},
                                  double roughness = 0.88) {
    if (!doc.contains("materials"))
        doc["materials"] = J::array();
    for (size_t i = 0; i < doc["materials"].size(); ++i) {
        if (doc["materials"][i].value("name", "") == matName)
            return int(i);
    }
    doc["materials"].push_back(
        {{"name", matName},
         {"doubleSided", false},
         {"pbrMetallicRoughness",
          {{"baseColorFactor", {baseColor[0], baseColor[1], baseColor[2], baseColor[3]}},
           {"metallicFactor", 0.02},
           {"roughnessFactor", roughness}}}});
    return int(doc["materials"].size() - 1);
}

} // namespace

Mesh separateOccludedUnderbodyMesh(const Mesh& bodyInput, const nlohmann::json& underbodySpec,
                                   Mesh* outLeftThigh, Mesh* outRightThigh, Mesh* outPelvis,
                                   nlohmann::json* outDiagnostics) {
    Mesh editedBody = bodyInput;
    std::map<std::string, GLBAttr> emptyAttrs;
    size_t excisedTris = 0, protectedVerts = 0;
    exciseFusedTunicBandWithAttrs(editedBody, emptyAttrs, underbodySpec, excisedTris,
                                  protectedVerts);

    Mesh leftT, rightT, pelvis;
    buildSeparatedTrousersAndPelvis(underbodySpec, &bodyInput, leftT, rightT, pelvis);

    if (outDiagnostics) {
        *outDiagnostics = {{"excised_fused_triangles", excisedTris},
                           {"protected_accessory_vertices", protectedVerts},
                           {"left_thigh_triangles", leftT.triangles.size() / 3},
                           {"right_thigh_triangles", rightT.triangles.size() / 3},
                           {"pelvis_triangles", pelvis.triangles.size() / 3},
                           {"left_thigh_watertight", inspect(leftT).watertight},
                           {"right_thigh_watertight", inspect(rightT).watertight},
                           {"pelvis_watertight", inspect(pelvis).watertight}};
    }
    if (outLeftThigh)
        *outLeftThigh = std::move(leftT);
    if (outRightThigh)
        *outRightThigh = std::move(rightT);
    if (outPelvis)
        *outPelvis = std::move(pelvis);
    return editedBody;
}

Mesh buildGarmentPanelMesh(const nlohmann::json& panelSpec, const nlohmann::json& viewsSpec,
                           const Mesh* underbodyCollider, const std::string& baseDir,
                           nlohmann::json* outDiagnostics) {
    (void)baseDir;
    const auto views = parseViewsMap(viewsSpec);
    const std::string viewId = panelSpec.value("view", "front");
    if (!views.contains(viewId))
        throw std::invalid_argument("Unknown view '" + viewId + "' in garment panel");
    const OrthoView& vw = views.at(viewId);

    const auto& outArr = panelSpec.at("outline_px");
    if (!outArr.is_array() || outArr.size() < 3)
        throw std::invalid_argument("Garment panel requires outline_px array of >= 3 [x, y] points");
    std::vector<Pt2> rawPoly;
    rawPoly.reserve(outArr.size());
    for (const auto& pt : outArr)
        rawPoly.push_back({pt.at(0).get<double>(), pt.at(1).get<double>()});

    const size_t nRaw = rawPoly.size();
    std::vector<EdgeRole> segRoles(nRaw, EdgeRole::FreeHem);

    // Semantic edge tagging: either explicit edge_roles array, segment index ranges, or automatic
    // top-seam / vertical-slit / lower-hem classification when roles: "auto".
    if (panelSpec.contains("edge_roles") && panelSpec.at("edge_roles").is_array()) {
        const auto& er = panelSpec.at("edge_roles");
        for (size_t i = 0; i < std::min(nRaw, er.size()); ++i)
            segRoles[i] = roleFromString(er[i].get<std::string>());
    } else if (panelSpec.contains("edges") && panelSpec.at("edges").is_object()) {
        const auto& ed = panelSpec.at("edges");
        auto applyRoleList = [&](const char* key, EdgeRole role) {
            if (!ed.contains(key))
                return;
            for (const auto& idx : ed.at(key)) {
                const int k = idx.get<int>();
                if (k >= 0 && size_t(k) < nRaw)
                    segRoles[size_t(k)] = role;
            }
        };
        applyRoleList("attached", EdgeRole::Attached);
        applyRoleList("slit", EdgeRole::Slit);
        applyRoleList("free_hem", EdgeRole::FreeHem);
    } else {
        // Automatic geometric boundary role inference: top-most horizontal-ish segments = attached!
        double minY = 1e9, maxY = -1e9;
        for (const auto& p : rawPoly) {
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }
        const double hSpan = std::max(1.0, maxY - minY);
        for (size_t i = 0; i < nRaw; ++i) {
            const Pt2 a = rawPoly[i], b = rawPoly[(i + 1) % nRaw];
            const Pt2 mid = (a + b) * 0.5;
            const Pt2 d = b - a;
            if (mid.y <= minY + 0.14 * hSpan && std::abs(d.x) >= 0.45 * std::abs(d.y))
                segRoles[i] = EdgeRole::Attached;
            else if (std::abs(d.y) > 1.8 * std::abs(d.x) && mid.y < minY + 0.72 * hSpan)
                segRoles[i] = EdgeRole::Slit;
            else
                segRoles[i] = EdgeRole::FreeHem;
        }
    }

    bool hasAttached = false;
    for (auto r : segRoles)
        if (r == EdgeRole::Attached)
            hasAttached = true;
    if (!hasAttached)
        segRoles[0] = EdgeRole::Attached;

    const double maxEdgeMm = std::clamp(panelSpec.value("max_edge_mm", 4.5), 2.0, 20.0);
    const double targetEdgePx = std::max(1.5, maxEdgeMm * 0.001 * vw.pxPerM);
    PanelPlanarMesh planar = triangulatePanelPolygon2D(rawPoly, segRoles, targetEdgePx);

    // Collect attached, slit, and free_hem boundary segments on the resampled perimeter
    const size_t B = planar.boundaryVerts.size();
    std::vector<std::pair<Pt2, Pt2>> attachedSegs, slitSegs, hemSegs;
    double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (const auto& p : planar.ptsPx) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    for (size_t i = 0; i < B; ++i) {
        const Pt2 a = planar.ptsPx[planar.boundaryVerts[i]];
        const Pt2 b = planar.ptsPx[planar.boundaryVerts[(i + 1) % B]];
        const EdgeRole r = planar.boundaryEdgeRoles[i];
        if (r == EdgeRole::Attached)
            attachedSegs.emplace_back(a, b);
        else if (r == EdgeRole::Slit)
            slitSegs.emplace_back(a, b);
        else
            hemSegs.emplace_back(a, b);
    }

    DrapeEnvelopeGrid env;
    if (underbodyCollider && !underbodyCollider->triangles.empty())
        env.build(*underbodyCollider, vw, std::max(1.8, 0.003 * vw.pxPerM));

    const double thicknessMm = std::clamp(panelSpec.value("thickness_mm", 3.2), 1.2, 12.0);
    const double thicknessM = thicknessMm * 0.001;
    const double beltTuckMm = panelSpec.value("belt_tuck_mm", 0.5);
    const double baseClearanceMm = panelSpec.value("base_clearance_mm", 4.5);
    const double curlMm = panelSpec.value("curl_mm", 14.0);
    const double pointCurlMm = panelSpec.value("point_curl_mm", 10.0);
    const std::string curlSide = panelSpec.value("curl_side", "right"); // "left", "right", "slit", "both"
    const double fallbackDepthM = panelSpec.value("fallback_depth_m", 0.165);
    const double wrapCurvature = panelSpec.value("wrap_curvature", 0.18);

    // Precompute belt-pinch vertical flutes
    struct PinchFlute {
        Pt2 anchorPx;
        Pt2 dirPx; // downward unit vector
        double lengthPx;
        double widthMm;
        double ampMm;
    };
    std::vector<PinchFlute> pinchFlutes;
    const double hSpanPx = std::max(8.0, maxY - minY);
    const double wSpanPx = std::max(8.0, maxX - minX);

    if (panelSpec.contains("pinch_folds") && panelSpec.at("pinch_folds").is_array()) {
        for (const auto& pf : panelSpec.at("pinch_folds")) {
            const Pt2 a{pf.at("start_px")[0].get<double>(), pf.at("start_px")[1].get<double>()};
            const Pt2 b{pf.at("end_px")[0].get<double>(), pf.at("end_px")[1].get<double>()};
            const double len = std::max(4.0, len2(b - a));
            pinchFlutes.push_back({a, (b - a) * (1.0 / len), len, pf.value("width_mm", 16.0),
                                   pf.value("amplitude_mm", 6.5)});
        }
    } else {
        const int nPinch = std::clamp(panelSpec.value("auto_pinch_folds", 3), 0, 8);
        for (int k = 0; k < nPinch; ++k) {
            const double u = (k + 0.8) / (nPinch + 0.6);
            const double ax = minX + u * wSpanPx;
            const double fanX = (u - 0.5) * 0.18 * wSpanPx;
            const Pt2 a{ax, minY + 2.0};
            const Pt2 b{ax + fanX, minY + hSpanPx * (0.68 + 0.10 * ((k % 2) ? 1.0 : -1.0))};
            const double len = std::max(4.0, len2(b - a));
            pinchFlutes.push_back({a, (b - a) * (1.0 / len), len, 15.0,
                                   (k % 2 == 0) ? 6.2 : 4.8});
        }
    }

    // Precompute thigh-catch diagonal folds
    struct CatchFold {
        Pt2 aPx, bPx;
        double widthMm;
        double leftRollMm;
        double rightCreaseMm;
    };
    std::vector<CatchFold> catchFolds;
    if (panelSpec.contains("catch_folds") && panelSpec.at("catch_folds").is_array()) {
        for (const auto& cf : panelSpec.at("catch_folds")) {
            catchFolds.push_back(
                {{cf.at("start_px")[0].get<double>(), cf.at("start_px")[1].get<double>()},
                 {cf.at("end_px")[0].get<double>(), cf.at("end_px")[1].get<double>()},
                 cf.value("width_mm", 14.0),
                 cf.value("roll_mm", 6.5),
                 cf.value("crease_mm", 3.2)});
        }
    } else if (panelSpec.value("auto_catch_folds", true)) {
        // Seed two short diagonal catch folds where the hanging panel catches across the thigh!
        const bool leansLeft = (curlSide == "left");
        const Pt2 s1{leansLeft ? (maxX - 0.18 * wSpanPx) : (minX + 0.18 * wSpanPx),
                     minY + 0.34 * hSpanPx};
        const Pt2 e1{leansLeft ? (minX + 0.22 * wSpanPx) : (maxX - 0.22 * wSpanPx),
                     minY + 0.64 * hSpanPx};
        catchFolds.push_back({s1, e1, 14.0, 5.8, 2.8});
    }

    const size_t nV = planar.ptsPx.size();
    std::vector<Vec3> outerPos(nV);
    double maxCurlOutMm = 0.0;

    for (size_t i = 0; i < nV; ++i) {
        const Pt2 p = planar.ptsPx[i];

        // Distance from attached seam
        double distAttachPx = 1e9;
        for (const auto& seg : attachedSegs) {
            double t = 0.0;
            distAttachPx = std::min(distAttachPx, pointToSegmentDist(p, seg.first, seg.second, t));
        }
        const double uAttach = std::clamp(distAttachPx / hSpanPx, 0.0, 1.0);
        const double freeRelease = quinticStep(uAttach / 0.15);

        // Lateral normalized coordinate across panel [0 = minX, 1 = maxX]
        const double uAcross = std::clamp((p.x - minX) / wSpanPx, 0.0, 1.0);

        // Rest-vs-curl lateral weight: one side rests close against the thigh while the free slit
        // edge / point curls gently away to open parallax!
        double latCurl = 0.0;
        if (curlSide == "right") {
            latCurl = quinticStep((uAcross - 0.32) / 0.68);
        } else if (curlSide == "left") {
            latCurl = quinticStep((0.68 - uAcross) / 0.68);
        } else if (curlSide == "slit" && !slitSegs.empty()) {
            double dSlitPx = 1e9;
            for (const auto& seg : slitSegs) {
                double t = 0.0;
                dSlitPx = std::min(dSlitPx, pointToSegmentDist(p, seg.first, seg.second, t));
            }
            latCurl = 1.0 - quinticStep(dSlitPx / (0.45 * wSpanPx));
        } else {
            latCurl = 4.0 * (uAcross - 0.5) * (uAcross - 0.5);
        }

        const double tipWeight = quinticStep((uAttach - 0.55) / 0.45);
        const double curlOffsetMm =
            freeRelease * (baseClearanceMm + curlMm * latCurl * (0.35 + 0.65 * uAttach) +
                           pointCurlMm * tipWeight) +
            (1.0 - freeRelease) * beltTuckMm;
        maxCurlOutMm = std::max(maxCurlOutMm, curlOffsetMm);

        // Belt-pinch vertical flutes
        double foldReliefMm = 0.0;
        for (const auto& pf : pinchFlutes) {
            const Pt2 rel = p - pf.anchorPx;
            const double along = dot2(rel, pf.dirPx);
            if (along <= 0.0 || along >= pf.lengthPx)
                continue;
            const double perpPx = cross2(pf.dirPx, rel);
            const double perpMm = (perpPx / vw.pxPerM) * 1000.0;
            if (std::abs(perpMm) >= pf.widthMm * 1.5)
                continue;
            const double s = along / pf.lengthPx;
            const double envAlong =
                quinticStep(s / 0.12) * (1.0 - quinticStep((s - 0.35) / 0.65));
            const double w = perpMm / pf.widthMm;
            // Raised central pleat flanked by subtle pinched troughs
            const double wave = std::cos(std::numbers::pi * std::clamp(w, -1.0, 1.0)) *
                                std::exp(-1.2 * w * w);
            foldReliefMm += pf.ampMm * envAlong * wave;
        }

        // Thigh-catch diagonal folds (asymmetric roll + tucked crease)
        for (const auto& cf : catchFolds) {
            double segT = 0.0;
            const double dPx = pointToSegmentDist(p, cf.aPx, cf.bPx, segT);
            const double dMm = (dPx / vw.pxPerM) * 1000.0;
            if (dMm >= cf.widthMm * 1.8)
                continue;
            const Pt2 dir = cf.bPx - cf.aPx;
            const double side = (dir.x * (p.y - cf.aPx.y) - dir.y * (p.x - cf.aPx.x)) >= 0.0 ? 1.0 : -1.0;
            const double endW = quinticStep(segT / 0.18) * quinticStep((1.0 - segT) / 0.18);
            if (dMm <= cf.widthMm * 0.42) {
                const double q = dMm / (cf.widthMm * 0.42);
                foldReliefMm += -cf.rightCreaseMm * (1.0 - q * q) * endW;
            } else if (side > 0.0) {
                const double u = (dMm - cf.widthMm * 0.42) / (cf.widthMm * 1.38);
                foldReliefMm += cf.leftRollMm * std::sin(std::numbers::pi * std::clamp(u, 0.0, 1.0)) * endW;
            }
        }
        foldReliefMm *= quinticStep(uAttach / 0.06); // Keep belt attachment seam crisp!

        // Base surface depth from underbody collider (or gentle cylindrical wrap when standalone)
        double baseDepthM = fallbackDepthM - wrapCurvature * std::pow(uAcross - 0.5, 2.0);
        if (underbodyCollider && !underbodyCollider->triangles.empty()) {
            baseDepthM = env.sampleSmoothDepth(p, baseDepthM);
        }

        // Guarantee strict outer-minus-thickness clearance over raw underbody triangles across the whole panel!
        double targetOuterDepthM = baseDepthM + thicknessM + (curlOffsetMm + foldReliefMm) * 0.001;
        if (underbodyCollider && !underbodyCollider->triangles.empty()) {
            const double rawZ = env.sampleRawMaxNeighborhood(p, 1);
            if (std::isfinite(rawZ)) {
                const double minOuterZ = rawZ + thicknessM + 0.0028 * (0.25 + 0.75 * freeRelease);
                targetOuterDepthM = std::max(targetOuterDepthM, minOuterZ);
            }
        }

        outerPos[i] = vw.unproject(p, targetOuterDepthM);
    }

    // Light tangential smoothing of outerPos on interior vertices (preserving boundary crispness)
    std::vector<std::vector<uint32_t>> vAdj(nV);
    for (const auto& t : planar.tris) {
        for (int e = 0; e < 3; ++e)
            vAdj[t[size_t(e)]].push_back(t[size_t((e + 1) % 3)]);
    }
    for (int sm = 0; sm < 2; ++sm) {
        std::vector<Vec3> next = outerPos;
        for (size_t vi = B; vi < nV; ++vi) {
            if (vAdj[vi].empty())
                continue;
            Vec3 acc{0, 0, 0};
            for (uint32_t nb : vAdj[vi])
                acc = add3(acc, outerPos[nb]);
            acc = mul3(acc, 1.0 / double(vAdj[vi].size()));
            next[vi] = add3(mul3(outerPos[vi], 0.65), mul3(acc, 0.35));
            if (underbodyCollider && !underbodyCollider->triangles.empty()) {
                const Pt2 p = planar.ptsPx[vi];
                const double rawZ = env.sampleRawMaxNeighborhood(p, 1);
                if (std::isfinite(rawZ)) {
                    const double curZ = vw.depthToward(next[vi]);
                    const double minZ = rawZ + thicknessM + 0.0020;
                    if (curZ < minZ)
                        next[vi] = add3(next[vi], mul3(vw.toward, minZ - curZ));
                }
            }
        }
        outerPos = std::move(next);
    }

    // Compute smooth outward normals for exact thickness offset to the real underside face!
    std::vector<Vec3> outNorm(nV, {0, 0, 0});
    for (const auto& t : planar.tris) {
        const Vec3 fn = cross3(sub3(outerPos[t[1]], outerPos[t[0]]),
                               sub3(outerPos[t[2]], outerPos[t[0]]));
        outNorm[t[0]] = add3(outNorm[t[0]], fn);
        outNorm[t[1]] = add3(outNorm[t[1]], fn);
        outNorm[t[2]] = add3(outNorm[t[2]], fn);
    }
    std::vector<Vec3> innerPos(nV);
    for (size_t i = 0; i < nV; ++i) {
        Vec3 n = norm3(outNorm[i], vw.toward);
        if (dot3(n, vw.toward) < 0.15)
            n = norm3(add3(mul3(n, 0.4), mul3(vw.toward, 0.6)), vw.toward);
        innerPos[i] = sub3(outerPos[i], mul3(n, thicknessM));
    }

    // Assemble watertight 2-sided shell: [0..nV-1] outer, [nV..2*nV-1] inner underside + rim wall!
    Mesh panelMesh;
    panelMesh.positions.reserve(nV * 2);
    panelMesh.positions.insert(panelMesh.positions.end(), outerPos.begin(), outerPos.end());
    panelMesh.positions.insert(panelMesh.positions.end(), innerPos.begin(), innerPos.end());

    const size_t nTri2D = planar.tris.size();
    panelMesh.triangles.reserve((nTri2D * 2 + B * 2) * 3);
    panelMesh.faceMaterials.reserve(nTri2D * 2 + B * 2);

    // Outer face (+toward)
    for (const auto& t : planar.tris) {
        panelMesh.triangles.insert(panelMesh.triangles.end(), {t[0], t[1], t[2]});
        panelMesh.faceMaterials.push_back("garment_outer");
    }
    // Inner underside face (-toward, reversed winding!)
    const uint32_t off = uint32_t(nV);
    for (const auto& t : planar.tris) {
        panelMesh.triangles.insert(panelMesh.triangles.end(), {off + t[0], off + t[2], off + t[1]});
        panelMesh.faceMaterials.push_back("garment_underside");
    }
    // Stitched perimeter rim wall (CCW boundary u -> v means outer (u, v) and inner (off+u, off+v)
    // need winding (u, off+u, off+v) and (u, off+v, v) so normal points outward!)
    size_t attachedRimFaces = 0, slitRimFaces = 0, freeHemRimFaces = 0;
    for (size_t i = 0; i < B; ++i) {
        const uint32_t u = planar.boundaryVerts[i];
        const uint32_t v = planar.boundaryVerts[(i + 1) % B];
        const EdgeRole role = planar.boundaryEdgeRoles[i];
        const std::string mat = (role == EdgeRole::FreeHem)
                                    ? "cloth_cut_edge"
                                    : (role == EdgeRole::Attached ? "garment_attached_rim"
                                                                  : "garment_slit_rim");
        panelMesh.triangles.insert(panelMesh.triangles.end(),
                                   {u, off + u, off + v, u, off + v, v});
        panelMesh.faceMaterials.push_back(mat);
        panelMesh.faceMaterials.push_back(mat);
        if (role == EdgeRole::Attached)
            attachedRimFaces += 2;
        else if (role == EdgeRole::Slit)
            slitRimFaces += 2;
        else
            freeHemRimFaces += 2;
    }

    panelMesh.faceIDs.resize(panelMesh.faceMaterials.size());
    std::iota(panelMesh.faceIDs.begin(), panelMesh.faceIDs.end(), 0u);
    panelMesh.cutFaces.assign(panelMesh.faceMaterials.size(), 0);
    for (size_t f = 0; f < panelMesh.faceMaterials.size(); ++f)
        if (panelMesh.faceMaterials[f] == "cloth_cut_edge")
            panelMesh.cutFaces[f] = 1;

    // Optional inline hem fray strands along free_hem segments (after large shapes & folds read!)
    size_t frayTrianglesAdded = 0;
    if (panelSpec.contains("fray") && panelSpec.at("fray").is_object() && !hemSegs.empty()) {
        const auto& fr = panelSpec.at("fray");
        if (fr.value("enabled", true)) {
            J frayGuide = {{"version", 1}, {"seed", fr.value("seed", 107)}, {"groups", J::array()}};
            // Build contiguous free_hem boundary runs so fray paths never bridge across slits
            std::vector<std::vector<Vec3>> runs;
            std::vector<Vec3> curRun;
            for (size_t i = 0; i < B; ++i) {
                if (planar.boundaryEdgeRoles[i] == EdgeRole::FreeHem) {
                    const uint32_t u = planar.boundaryVerts[i];
                    const uint32_t v = planar.boundaryVerts[(i + 1) % B];
                    const Vec3 mu = mul3(add3(outerPos[u], innerPos[u]), 0.5);
                    const Vec3 mv = mul3(add3(outerPos[v], innerPos[v]), 0.5);
                    if (curRun.empty())
                        curRun.push_back(mu);
                    if (len3(sub3(mv, curRun.back())) >= 0.005)
                        curRun.push_back(mv);
                } else if (!curRun.empty()) {
                    if (curRun.size() >= 2)
                        runs.push_back(std::move(curRun));
                    curRun.clear();
                }
            }
            if (curRun.size() >= 2)
                runs.push_back(std::move(curRun));

            for (size_t ri = 0; ri < runs.size(); ++ri) {
                J pathArr = J::array();
                for (const auto& hp : runs[ri])
                    pathArr.push_back({hp.x, hp.y, hp.z});
                frayGuide["groups"].push_back(
                    {{"name", panelSpec.value("id", "panel") + "_fray_" + std::to_string(ri)},
                     {"path_m", std::move(pathArr)},
                     {"direction", fr.value("direction", J::array({0.0, -1.0, 0.12}))},
                     {"spacing_m", fr.value("spacing_m", 0.009)},
                     {"max_snap_m", fr.value("max_snap_m", 0.030)},
                     {"length_m", fr.value("length_m", J::array({0.010, 0.024}))},
                     {"radius_m", fr.value("radius_m", J::array({0.0008, 0.0016}))},
                     {"ribbon_ratio", fr.value("ribbon_ratio", 0.42)},
                     {"curl", fr.value("curl", 0.28)},
                     {"cluster_size", fr.value("cluster_size", 3)}});
            }
            if (!frayGuide["groups"].empty()) {
                J frayRep;
                Mesh frayOnly = makeClothFray(panelMesh, frayGuide, &frayRep);
                frayTrianglesAdded = frayOnly.triangles.size() / 3;
                if (!frayOnly.triangles.empty()) {
                    const uint32_t baseV = uint32_t(panelMesh.positions.size());
                    panelMesh.positions.insert(panelMesh.positions.end(), frayOnly.positions.begin(),
                                               frayOnly.positions.end());
                    for (uint32_t idx : frayOnly.triangles)
                        panelMesh.triangles.push_back(baseV + idx);
                    panelMesh.faceMaterials.insert(panelMesh.faceMaterials.end(),
                                                   frayTrianglesAdded, "cloth_fray_strand");
                    panelMesh.faceIDs.resize(panelMesh.faceMaterials.size());
                    std::iota(panelMesh.faceIDs.begin(), panelMesh.faceIDs.end(), 0u);
                    panelMesh.cutFaces.resize(panelMesh.faceMaterials.size(), 0);
                }
            }
        }
    }

    const Metrics met = inspect(panelMesh);
    if (outDiagnostics) {
        *outDiagnostics = {{"id", panelSpec.value("id", "panel")},
                           {"view", viewId},
                           {"vertices", panelMesh.positions.size()},
                           {"triangles", panelMesh.triangles.size() / 3},
                           {"watertight", met.watertight},
                           {"thickness_mm", thicknessMm},
                           {"max_curl_offset_mm", maxCurlOutMm},
                           {"attached_rim_faces", attachedRimFaces},
                           {"slit_rim_faces", slitRimFaces},
                           {"free_hem_rim_faces", freeHemRimFaces},
                           {"fray_triangles_added", frayTrianglesAdded},
                           {"pinch_fold_count", pinchFlutes.size()},
                           {"catch_fold_count", catchFolds.size()}};
    }
    return panelMesh;
}

Mesh applyDeclarativeGarmentPanels(const Mesh& baseInput, const nlohmann::json& nodeParams,
                                   const std::string& recipeDir, nlohmann::json* outDiagnostics) {
    const fs::path dir = recipeDir.empty() ? fs::current_path() : fs::path(recipeDir);
    J guide;
    if (nodeParams.contains("guides") && nodeParams.at("guides").is_string()) {
        const fs::path gp = (dir / nodeParams.at("guides").get<std::string>()).lexically_normal();
        std::ifstream in(gp);
        if (!in)
            throw std::runtime_error("Cannot open garment_panels guide: " + gp.string());
        guide = J::parse(in);
    } else {
        throw std::invalid_argument("garment_panels requires guides: \"path/to/guide.json\"");
    }

    std::vector<Mesh> parts;
    Mesh collider = baseInput;
    J underDiag;
    if (guide.contains("underbody") && guide.at("underbody").is_object()) {
        Mesh lThigh, rThigh, pelv;
        Mesh bodyExcised = separateOccludedUnderbodyMesh(baseInput, guide.at("underbody"), &lThigh,
                                                         &rThigh, &pelv, &underDiag);
        parts.push_back(std::move(bodyExcised));
        parts.push_back(lThigh);
        parts.push_back(rThigh);
        parts.push_back(pelv);
        collider = combineDisjointMeshes({lThigh, rThigh, pelv});
    } else {
        parts.push_back(baseInput);
    }

    J panelDiags = J::array();
    for (const auto& ps : guide.at("panels")) {
        J pd;
        parts.push_back(buildGarmentPanelMesh(ps, guide, &collider, dir.string(), &pd));
        panelDiags.push_back(std::move(pd));
    }
    if (outDiagnostics) {
        *outDiagnostics = {{"underbody", underDiag}, {"panels", std::move(panelDiags)}};
    }
    return combineDisjointMeshes(parts);
}

nlohmann::json applyReferenceGarmentGLB(const std::string& inputGLB, const nlohmann::json& guide,
                                        const std::string& outputGLB, const std::string& baseDir,
                                        const std::string& integrityContract,
                                        const std::string& outReportPath) {
    if (fs::exists(inputGLB) && fs::exists(outputGLB) && fs::equivalent(inputGLB, outputGLB))
        throw std::invalid_argument("reference-garment output path must differ from input GLB");

    auto data = detail::readSceneDocument(inputGLB);
    if (!data->bin || data->buffers_count != 1 || data->buffers[0].uri)
        throw std::invalid_argument("reference-garment requires a self-contained single-buffer GLB");

    J doc = J::parse(data->json, data->json + data->json_size);
    const auto* rawBin = static_cast<const uint8_t*>(data->bin);
    std::vector<uint8_t> bin(rawBin, rawBin + data->buffers[0].size);

    const std::string targetMeshName = guide.value("body_mesh", "body");
    size_t bodyMeshIdx = doc.at("meshes").size();
    for (size_t i = 0; i < doc.at("meshes").size(); ++i) {
        if (doc.at("meshes")[i].value("name", "") == targetMeshName) {
            bodyMeshIdx = i;
            break;
        }
    }
    if (bodyMeshIdx == doc.at("meshes").size() && !doc.at("meshes").empty())
        bodyMeshIdx = 0;
    if (bodyMeshIdx >= doc.at("meshes").size())
        throw std::invalid_argument("GLB contains no meshes for reference-garment");

    // Extract bodyMesh + attributes
    auto& bodyPrim = doc.at("meshes").at(bodyMeshIdx).at("primitives").at(0);
    auto& bodyBindings = bodyPrim.at("attributes");
    const GLBAttr posAttr = unpackAttr(*data, bodyBindings.at("POSITION").get<size_t>());
    Mesh bodyMesh;
    bodyMesh.positions.reserve(posAttr.values.size() / 3);
    for (size_t i = 0; i < posAttr.values.size() / 3; ++i)
        bodyMesh.positions.push_back(
            {posAttr.values[3 * i], posAttr.values[3 * i + 1], posAttr.values[3 * i + 2]});
    if (bodyPrim.contains("indices")) {
        const auto& ia = data->accessors[bodyPrim.at("indices").get<size_t>()];
        bodyMesh.triangles.resize(ia.count);
        cgltf_accessor_unpack_indices(&ia, bodyMesh.triangles.data(), 4, ia.count);
    } else {
        bodyMesh.triangles.resize(bodyMesh.positions.size());
        std::iota(bodyMesh.triangles.begin(), bodyMesh.triangles.end(), 0u);
    }
    std::map<std::string, GLBAttr> bodyAttrs;
    for (const auto& [name, accIdx] : bodyBindings.items()) {
        if (name == "POSITION")
            continue;
        bodyAttrs.emplace(name, unpackAttr(*data, accIdx.get<size_t>()));
    }

    // Measure center crotch raycast front Z at X=0 across Y in [yLo..yHi]
    auto measureCenterCrotchFrontZ = [](const Mesh& m, double yLo, double yHi) {
        double maxZ = -1e9;
        for (int s = 0; s <= 12; ++s) {
            const double py = yLo + (yHi - yLo) * (double(s) / 12.0);
            const double px = 0.0;
            for (size_t f = 0; f + 2 < m.triangles.size(); f += 3) {
                const Vec3 a = m.positions[m.triangles[f]];
                const Vec3 b = m.positions[m.triangles[f + 1]];
                const Vec3 c = m.positions[m.triangles[f + 2]];
                if (std::min({a.x, b.x, c.x}) > px || std::max({a.x, b.x, c.x}) < px ||
                    std::min({a.y, b.y, c.y}) > py || std::max({a.y, b.y, c.y}) < py)
                    continue;
                const double den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
                if (std::abs(den) < 1e-12)
                    continue;
                const double w0 = ((b.y - c.y) * (px - c.x) + (c.x - b.x) * (py - c.y)) / den;
                const double w1 = ((c.y - a.y) * (px - c.x) + (a.x - c.x) * (py - c.y)) / den;
                const double w2 = 1.0 - w0 - w1;
                if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4)
                    maxZ = std::max(maxZ, w0 * a.z + w1 * b.z + w2 * c.z);
            }
        }
        return maxZ;
    };
    const double shelfZBefore = measureCenterCrotchFrontZ(bodyMesh, 0.54, 0.72);

    const size_t sceneIdx = doc.value("scene", size_t(0));
    auto& rootNodes = doc.at("scenes").at(sceneIdx).at("nodes");
    const int trouserMatIdx =
        ensureNeutralClothMaterialGLB(doc, "forge_trouser_cloth", {0.20, 0.18, 0.16, 1.0}, 0.90);
    const int panelMatIdx =
        ensureNeutralClothMaterialGLB(doc, "forge_garment_panel", {0.25, 0.22, 0.19, 1.0}, 0.86);

    Mesh underbodyCollider = bodyMesh;
    J underbodyReport = nullptr;

    if (guide.contains("underbody") && guide.at("underbody").is_object() &&
        guide.at("underbody").value("enabled", true)) {
        const J& uSpec = guide.at("underbody");
        const Mesh origBodyRef = bodyMesh;
        size_t excisedTris = 0, protectedVerts = 0;
        exciseFusedTunicBandWithAttrs(bodyMesh, bodyAttrs, uSpec, excisedTris, protectedVerts);

        // Write updated bodyMesh back into doc/bin
        std::vector<float> outPos;
        outPos.reserve(bodyMesh.positions.size() * 3);
        std::array<float, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
        for (const auto& p : bodyMesh.positions) {
            const float px = float(p.x), py = float(p.y), pz = float(p.z);
            outPos.insert(outPos.end(), {px, py, pz});
            lo = {std::min(lo[0], px), std::min(lo[1], py), std::min(lo[2], pz)};
            hi = {std::max(hi[0], px), std::max(hi[1], py), std::max(hi[2], pz)};
        }
        const size_t newPosAcc = detail::appendClothAccessor(doc, bin, outPos, 3);
        doc.at("accessors").at(newPosAcc)["min"] = {lo[0], lo[1], lo[2]};
        doc.at("accessors").at(newPosAcc)["max"] = {hi[0], hi[1], hi[2]};
        bodyBindings["POSITION"] = newPosAcc;
        for (const auto& [aname, att] : bodyAttrs)
            bodyBindings[aname] = detail::appendClothAccessor(doc, bin, att.values, att.width);
        bodyPrim["indices"] = detail::appendClothAccessor(doc, bin, bodyMesh.triangles, 1, true);

        Mesh leftThigh, rightThigh, pelvis;
        buildSeparatedTrousersAndPelvis(uSpec, &origBodyRef, leftThigh, rightThigh, pelvis);

        const size_t mPelvis =
            appendStandaloneMeshToGLB(doc, bin, pelvis, "pelvis_underbody", trouserMatIdx);
        const size_t mLeft =
            appendStandaloneMeshToGLB(doc, bin, leftThigh, "trouser_thigh_left", trouserMatIdx);
        const size_t mRight =
            appendStandaloneMeshToGLB(doc, bin, rightThigh, "trouser_thigh_right", trouserMatIdx);

        const size_t nPelvis = doc["nodes"].size();
        doc["nodes"].push_back({{"name", "pelvis_underbody"}, {"mesh", mPelvis}});
        const size_t nLeft = doc["nodes"].size();
        doc["nodes"].push_back({{"name", "trouser_thigh_left"}, {"mesh", mLeft}});
        const size_t nRight = doc["nodes"].size();
        doc["nodes"].push_back({{"name", "trouser_thigh_right"}, {"mesh", mRight}});
        const size_t nGroup = doc["nodes"].size();
        doc["nodes"].push_back(
            {{"name", "waist_underbody"}, {"children", J::array({nPelvis, nLeft, nRight})}});
        rootNodes.push_back(nGroup);

        // Drape panels over the clean anatomical underbody ({pelvis, leftThigh, rightThigh}) so
        // panels tuck cleanly behind belt buckles, pouches, and baldric hardware without step cliffs!
        underbodyCollider = combineDisjointMeshes({pelvis, leftThigh, rightThigh});

        const Mesh afterUnder = combineDisjointMeshes({bodyMesh, pelvis, leftThigh, rightThigh});
        const double shelfZAfter = measureCenterCrotchFrontZ(
            afterUnder, uSpec.value("knee_top_y_m", 0.495) + 0.04,
            uSpec.value("crotch_arch_y_m", 0.785) - 0.03);
        const bool crotchOpen = shelfZAfter < -1e5;

        underbodyReport = {{"excised_fused_triangles", excisedTris},
                           {"protected_accessory_vertices", protectedVerts},
                           {"crotch_open_below_arch", crotchOpen},
                           {"center_ledge_front_z_before_m",
                            shelfZBefore > -1e5 ? J(shelfZBefore) : J(nullptr)},
                           {"center_ledge_front_z_after_m",
                            crotchOpen ? J(nullptr) : J(shelfZAfter)},
                           {"left_thigh_watertight", inspect(leftThigh).watertight},
                           {"right_thigh_watertight", inspect(rightThigh).watertight},
                           {"pelvis_watertight", inspect(pelvis).watertight}};
    }

    const fs::path dir =
        baseDir.empty() ? fs::absolute(inputGLB).parent_path() : fs::path(baseDir);
    J panelsReport = J::array();
    std::vector<size_t> panelNodeIndices;
    if (guide.contains("panels") && guide.at("panels").is_array()) {
        for (const auto& ps : guide.at("panels")) {
            const std::string pName =
                ps.value("id", "garment_panel_" + std::to_string(panelNodeIndices.size()));
            J pDiag;
            Mesh panelMesh =
                buildGarmentPanelMesh(ps, guide, &underbodyCollider, dir.string(), &pDiag);
            const size_t mIdx =
                appendStandaloneMeshToGLB(doc, bin, panelMesh, pName, panelMatIdx);
            const size_t nIdx = doc["nodes"].size();
            doc["nodes"].push_back({{"name", pName}, {"mesh", mIdx}});
            panelNodeIndices.push_back(nIdx);
            panelsReport.push_back(std::move(pDiag));
        }
    }
    if (!panelNodeIndices.empty()) {
        const size_t gIdx = doc["nodes"].size();
        doc["nodes"].push_back({{"name", "waist_garment"}, {"children", panelNodeIndices}});
        rootNodes.push_back(gIdx);
    }

    doc.at("buffers").at(0)["byteLength"] = bin.size();

    J report = {{"ok", true},
                {"schema", "forge.reference-garment/1"},
                {"body_mesh", doc.at("meshes").at(bodyMeshIdx).value("name", "")},
                {"underbody", underbodyReport},
                {"panel_count", panelsReport.size()},
                {"panels", panelsReport},
                {"output_written", false}};

    auto validate = [&](const std::string& stagedPath) {
        if (!integrityContract.empty()) {
            auto audit = auditSurfaceGeometry(stagedPath, integrityContract);
            const bool ok = audit.at("ok").get<bool>();
            report["integrity"] = std::move(audit);
            return ok;
        }
        return true;
    };

    if (!detail::writeEmbeddedGLB(doc, bin, outputGLB, validate)) {
        report["ok"] = false;
        if (!outReportPath.empty())
            writeJSONAtomically(fs::absolute(outReportPath), report);
        return report;
    }

    report["output_written"] = true;
    report["output"] = fs::absolute(outputGLB).lexically_normal().string();
    if (!outReportPath.empty())
        writeJSONAtomically(fs::absolute(outReportPath), report);
    return report;
}

} // namespace forge
