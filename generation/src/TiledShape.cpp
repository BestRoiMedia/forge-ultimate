// Tiled shape (see ShapeFromImage.hpp): Forge's guide model + the drawing -> one closed, detailed surface, entirely in
// Forge (replaces tools/sheet_shape/{sample_surface,tiled_shape,tiled_extract}.py and their Blender/Python steps).
#include "forge/ai/ShapeFromImage.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/Parallel.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/FlexDualGrid.hpp"
#include "RayTriBVH.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace forge::ai {
using blender::ForgeMesh;
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {

constexpr double kPi = 3.14159265358979323846;

// A region that needs its own, closer look: a hand (from the rig) or a long rigid prop (a weapon), in the guide's frame.
struct DetailBox {
    std::string name, kind;
    Vec3 lo, hi;
};
struct Surface {
    std::vector<float> pn;      // x y z nx ny nz, TripoSG frame
    std::vector<uint32_t> vis;  // per point: bit v set when view v sees it (a ray toward that view's camera escapes)
    std::vector<uint8_t> hard;  // per point: it lies on a hard part of the guide (strap, buckle, pouch, weapon)
    std::vector<DetailBox> details;
    Vec3 centre;                // tsg = (gltf - centre) * scale
    double scale{1};
};

std::string lower(std::string x) {
    std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return x;
}

// Per layer: is it cloth (most of its vertices led by a cloth bone)? The largest layer is the body.
std::vector<uint8_t> clothLayers(const blender::ForgeScene& sc) {
    std::vector<std::string> jointNames;
    if (sc.gltfJson.contains("skins") && !sc.gltfJson["skins"].empty())
        for (const auto& j : sc.gltfJson["skins"][0]["joints"]) jointNames.push_back(lower(sc.gltfJson["nodes"][j.get<size_t>()].value("name", std::string())));
    std::vector<uint8_t> cloth(sc.layers.size(), 0);
    for (size_t i = 0; i < sc.layers.size(); ++i) {
        const auto& m = sc.layers[i].mesh;
        if (lower(sc.layers[i].name).find("cloth") != std::string::npos) cloth[i] = 1;
        if (jointNames.empty() || m.skinJoints.size() != m.positions.size() || m.skinWeights.size() != m.positions.size()) continue;
        size_t n = 0;
        for (size_t v = 0; v < m.positions.size(); ++v) {
            int best = 0;
            for (int k = 1; k < 4; ++k)
                if (m.skinWeights[v][k] > m.skinWeights[v][best]) best = k;
            const size_t j = m.skinJoints[v][best];
            n += j < jointNames.size() && jointNames[j].rfind("cloth", 0) == 0;
        }
        if (n * 2 > m.positions.size()) cloth[i] = 1;
    }
    return cloth;
}
size_t biggestLayer(const blender::ForgeScene& sc) {
    size_t biggest = 0;
    for (size_t i = 1; i < sc.layers.size(); ++i)
        if (sc.layers[i].mesh.positions.size() > sc.layers[biggest].mesh.positions.size()) biggest = i;
    return biggest;
}

// Hands and the head from the rig (vertices whose strongest bone is a *hand* bone or its fingers, or the head bone) and
// weapons from the parts (a separate rigid part at least 25 cm long and 3 x longer than wide). Overlapping props merge.
std::vector<DetailBox> findDetailRegions(const blender::ForgeScene& sc, double cy, double sy, const std::set<std::string>& planProps) {
    std::vector<DetailBox> out;
    auto rot = [&](const Vec3& p) { return Vec3{cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z}; };
    auto grow = [](DetailBox& b, const Vec3& p) {
        b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)};
        b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)};
    };
    // hands
    std::vector<std::string> jointGroup; // per skin joint: "lefthand"-style group, or empty
    if (sc.gltfJson.contains("skins") && !sc.gltfJson["skins"].empty()) {
        const auto& nodes = sc.gltfJson["nodes"];
        for (const auto& j : sc.gltfJson["skins"][0]["joints"]) {
            const std::string nm = lower(nodes[j.get<size_t>()].value("name", std::string()));
            const size_t h = nm.find("hand");
            if (h != std::string::npos) jointGroup.push_back(nm.substr(0, h + 4));
            else if (nm.find("head") != std::string::npos && nm.find("end") == std::string::npos) jointGroup.push_back("head");
            else jointGroup.push_back(std::string());
        }
    }
    std::map<std::string, std::vector<Vec3>> groupPts;
    for (const auto& layer : sc.layers) {
        const auto& m = layer.mesh;
        if (jointGroup.empty() || m.skinJoints.size() != m.positions.size() || m.skinWeights.size() != m.positions.size()) continue;
        for (size_t v = 0; v < m.positions.size(); ++v) {
            int best = 0;
            for (int k = 1; k < 4; ++k)
                if (m.skinWeights[v][k] > m.skinWeights[v][best]) best = k;
            const size_t j = m.skinJoints[v][best];
            if (m.skinWeights[v][best] < 0.5f || j >= jointGroup.size() || jointGroup[j].empty()) continue;
            groupPts[jointGroup[j]].push_back(rot(m.positions[v]));
        }
    }
    for (auto& [k, pts] : groupPts) {
        if (pts.size() < 100) continue;
        auto median = [&](int a) {
            std::vector<double> c;
            for (const Vec3& p : pts) c.push_back(a == 0 ? p.x : a == 1 ? p.y : p.z);
            std::nth_element(c.begin(), c.begin() + ptrdiff_t(c.size() / 2), c.end());
            return c[c.size() / 2];
        };
        const Vec3 med{median(0), median(1), median(2)};
        const double r = k == "head" ? 0.35 : 0.2;
        DetailBox b{k, k == "head" ? "head" : "hand", {1e30, 1e30, 1e30}, {-1e30, -1e30, -1e30}};
        size_t kept = 0;
        for (const Vec3& p : pts)
            if ((p.x - med.x) * (p.x - med.x) + (p.y - med.y) * (p.y - med.y) + (p.z - med.z) * (p.z - med.z) < r * r) grow(b, p), ++kept;
        if (kept >= 100) out.push_back(b);
    }
    const size_t biggest = biggestLayer(sc);
    const std::vector<uint8_t> cloth = clothLayers(sc);
    std::vector<DetailBox> props, fittings;
    for (size_t i = 0; i < sc.layers.size(); ++i) {
        if (i == biggest || cloth[i] || sc.layers[i].mesh.positions.size() < 20) continue;
        DetailBox b{sc.layers[i].name, "fitting", {1e30, 1e30, 1e30}, {-1e30, -1e30, -1e30}};
        for (const Vec3& p : sc.layers[i].mesh.positions) grow(b, rot(p));
        const double e = std::max({b.hi.x - b.lo.x, b.hi.y - b.lo.y, b.hi.z - b.lo.z});
        if (e >= 0.02 && e <= 0.09) fittings.push_back(b);
    }
    for (size_t i = 0; i < sc.layers.size(); ++i) {
        if (i == biggest || sc.layers[i].mesh.positions.size() < 50) continue;
        if (!planProps.empty() && !planProps.count(sc.layers[i].name)) continue;
        DetailBox b{sc.layers[i].name, "prop", {1e30, 1e30, 1e30}, {-1e30, -1e30, -1e30}};
        for (const Vec3& p : sc.layers[i].mesh.positions) grow(b, rot(p));
        double e[3] = {b.hi.x - b.lo.x, b.hi.y - b.lo.y, b.hi.z - b.lo.z};
        std::sort(e, e + 3);
        if (e[2] >= 0.25 && e[2] >= 3 * e[1]) {
            const double ex = b.hi.x - b.lo.x, ey = b.hi.y - b.lo.y, ez = b.hi.z - b.lo.z;
            if (ey >= ex && ey >= ez) b.lo.y -= 0.3 * ey, b.hi.y += 0.3 * ey;
            else if (ex >= ez) b.lo.x -= 0.3 * ex, b.hi.x += 0.3 * ex;
            else b.lo.z -= 0.3 * ez, b.hi.z += 0.3 * ez;
            props.push_back(b);
        }
    }
    for (bool merged = true; merged;) {
        merged = false;
        for (size_t a = 0; a < props.size() && !merged; ++a)
            for (size_t b = a + 1; b < props.size() && !merged; ++b) {
                const DetailBox &A = props[a], &B = props[b];
                const bool overlap = A.lo.x <= B.hi.x + 0.02 && B.lo.x <= A.hi.x + 0.02 && A.lo.y <= B.hi.y && B.lo.y <= A.hi.y && A.lo.z <= B.hi.z + 0.02 &&
                                     B.lo.z <= A.hi.z + 0.02;
                if (!overlap) continue;
                DetailBox m{A.name + "+" + B.name, "prop", A.lo, A.hi};
                grow(m, B.lo), grow(m, B.hi);
                props[a] = m, props.erase(props.begin() + ptrdiff_t(b)), merged = true;
            }
    }
    for (bool merged = true; merged;) { // touching fittings share one region
        merged = false;
        for (size_t a = 0; a < fittings.size() && !merged; ++a)
            for (size_t b = a + 1; b < fittings.size() && !merged; ++b) {
                const DetailBox &A = fittings[a], &B = fittings[b];
                if (A.lo.x <= B.hi.x + 0.01 && B.lo.x <= A.hi.x + 0.01 && A.lo.y <= B.hi.y + 0.01 && B.lo.y <= A.hi.y + 0.01 && A.lo.z <= B.hi.z + 0.01 &&
                    B.lo.z <= A.hi.z + 0.01) {
                    DetailBox m{A.name + "+" + B.name, "fitting", A.lo, A.hi};
                    grow(m, B.lo), grow(m, B.hi);
                    fittings[a] = m, fittings.erase(fittings.begin() + ptrdiff_t(b)), merged = true;
                }
            }
    }
    out.insert(out.end(), props.begin(), props.end());
    out.insert(out.end(), fittings.begin(), fittings.end());
    return out;
}

// Smoothly calibrate guide Z-depth slices against any lateral profile view (|sin(yaw)| > 0.90) in views.json so
// over-extruded procedural back shells/weapons align upright with the profile silhouette, and extend short rear
// staffs/scabbards up to the profile rear-gear silhouette top when clearly visible.
void calibrateGuideScene(blender::ForgeScene& sc, const ReviewImage& sheet, const J& viewsDoc, J& rep);

// Points and normals on the guide's outer surface (a point is kept when a ray along its normal escapes), in TripoSG's
// frame: centred on the bounding box, height mapped to `height`.
Surface sampleOuterSurface(const blender::ForgeScene& sc, int count, double yawDeg, double height, const std::vector<Vec3>& viewDirs,
                           const std::set<std::string>& planProps) {
    std::vector<Vec3> V;
    std::vector<std::array<uint32_t, 3>> T;
    std::vector<uint8_t> triHard;
    const double cy = std::cos(yawDeg * kPi / 180), sy = std::sin(yawDeg * kPi / 180);
    const std::vector<uint8_t> clothL = clothLayers(sc);
    const size_t bodyL = biggestLayer(sc);
    for (size_t li = 0; li < sc.layers.size(); ++li) {
        const auto& layer = sc.layers[li];
        const uint8_t isHard = li != bodyL && !clothL[li];
        const std::string lname = lower(layer.name);
        if (lname.rfind("icosphere", 0) == 0 || lname.rfind("bone", 0) == 0) continue;
        const ForgeMesh& m = layer.mesh;
        const uint32_t base = uint32_t(V.size());
        for (const Vec3& p : m.positions) V.push_back({cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z}); // yaw about +y
        for (size_t f = 0; f < m.numFaces(); ++f) {
            const uint32_t c0 = m.faceOffsets[f], deg = m.faceDegree(uint32_t(f));
            for (uint32_t k = 1; k + 1 < deg; ++k)
                T.push_back({base + m.cornerVerts[c0], base + m.cornerVerts[c0 + k], base + m.cornerVerts[c0 + k + 1]}), triHard.push_back(isHard);
        }
    }
    if (T.empty()) throw std::invalid_argument("tiled-shape: the guide model has no triangles");
    std::vector<double> cum(T.size());
    std::vector<Vec3> nrm(T.size());
    double total = 0;
    for (size_t i = 0; i < T.size(); ++i) {
        const Vec3 &a = V[T[i][0]], &b = V[T[i][1]], &c = V[T[i][2]];
        const Vec3 u{b.x - a.x, b.y - a.y, b.z - a.z}, w{c.x - a.x, c.y - a.y, c.z - a.z};
        const Vec3 cr{u.y * w.z - u.z * w.y, u.z * w.x - u.x * w.z, u.x * w.y - u.y * w.x};
        const double len = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
        nrm[i] = len > 1e-18 ? Vec3{cr.x / len, cr.y / len, cr.z / len} : Vec3{0, 0, 0};
        total += len > 1e-12 ? 0.5 * len : 0.0;
        cum[i] = total;
    }
    const detail::RayTriBVH bvh(V, T);
    const size_t tries = size_t(count) * 3;
    std::vector<std::array<double, 6>> cand(tries);
    std::vector<uint8_t> candHard(tries, 0);
    std::vector<uint8_t> ok(tries, 0);
    {
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> U(0, 1);
        for (size_t i = 0; i < tries; ++i) {
            const size_t t = size_t(std::lower_bound(cum.begin(), cum.end(), U(rng) * total) - cum.begin());
            const size_t ti = std::min(t, T.size() - 1);
            double u = U(rng), v = U(rng);
            if (u + v > 1) u = 1 - u, v = 1 - v;
            const Vec3 &a = V[T[ti][0]], &b = V[T[ti][1]], &c = V[T[ti][2]];
            candHard[i] = triHard[ti];
            cand[i] = {a.x + (b.x - a.x) * u + (c.x - a.x) * v, a.y + (b.y - a.y) * u + (c.y - a.y) * v, a.z + (b.z - a.z) * u + (c.z - a.z) * v,
                       nrm[ti].x, nrm[ti].y, nrm[ti].z};
        }
    }
    parallelFor(tries, [&](size_t i) {
        const auto& c = cand[i];
        const Vec3 d{c[3], c[4], c[5]};
        if (d.x == 0 && d.y == 0 && d.z == 0) return;
        const Vec3 o{c[0] + d.x * 1e-4, c[1] + d.y * 1e-4, c[2] + d.z * 1e-4};
        ok[i] = bvh.countHits(o, d, 0.0, 10.0) == 0;
    });
    std::vector<std::array<double, 6>> kept;
    std::vector<uint8_t> keptHard;
    for (size_t i = 0; i < tries && int(kept.size()) < count; ++i)
        if (ok[i]) kept.push_back(cand[i]), keptHard.push_back(candHard[i]);
    std::vector<uint32_t> vis(kept.size(), 0);
    parallelFor(kept.size(), [&](size_t i) {
        const auto& c = kept[i];
        for (size_t v = 0; v < viewDirs.size() && v < 32; ++v) {
            const Vec3& d = viewDirs[v];
            if (c[3] * d.x + c[4] * d.y + c[5] * d.z <= 0.05) continue;
            const Vec3 o{c[0] + c[3] * 1e-4, c[1] + c[4] * 1e-4, c[2] + c[5] * 1e-4};
            if (bvh.countHits(o, d, 0.0, 10.0) == 0) vis[i] |= 1u << v;
        }
    });
    if (kept.size() < 1000) throw std::runtime_error("tiled-shape: too few outer-surface points on the guide");
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const auto& k : kept)
        lo = {std::min(lo.x, k[0]), std::min(lo.y, k[1]), std::min(lo.z, k[2])}, hi = {std::max(hi.x, k[0]), std::max(hi.y, k[1]), std::max(hi.z, k[2])};
    Surface s;
    s.centre = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2};
    s.scale = height / std::max(1e-9, hi.y - lo.y);
    s.vis = std::move(vis);
    s.hard = std::move(keptHard);
    s.details = findDetailRegions(sc, cy, sy, planProps);
    s.pn.reserve(kept.size() * 6);
    for (const auto& k : kept) {
        s.pn.push_back(float((k[0] - s.centre.x) * s.scale)), s.pn.push_back(float((k[1] - s.centre.y) * s.scale)), s.pn.push_back(float((k[2] - s.centre.z) * s.scale));
        s.pn.push_back(float(k[3])), s.pn.push_back(float(k[4])), s.pn.push_back(float(k[5]));
    }
    return s;
}

struct Tile {
    std::string name;
    std::array<double, 3> lo, hi, centre, ramp;
    std::array<std::array<bool, 2>, 3> open;
    double k{1};
    std::vector<float> pn; // tile points in the tile's [-1, 1] frame
    std::array<int, 4> cropPx{};
    int shape{-1};
    // which view of the drawing sculpts it: the tile is turned so that view faces TripoSG's camera (+z)
    int view{0};
    int groupViews{1};   // how many views sculpt this region (front/rear cross-fade when > 1)
    double boost{1};     // detail regions outweigh the coarse tiles inside their box
    std::string kind{"band"};
    double strength{-1}; // SDEdit strength for this region (< 0: the run's default)
    double cosY{1}, sinY{0};          // x' = c x - s z, z' = s x + c z (the view's image right is +x')
    std::array<double, 3> facing{0, 0, 1}; // towards that view's camera, in the guide's frame
};

// The drawing's figure in one view: RGBA panel with alpha from the background colour (sampled in the corners) and a
// flood fill from the border, so enclosed holes in the figure stay opaque.
struct Panel {
    int w{}, h{};
    std::vector<uint8_t> rgba;
};
Panel figurePanel(const ReviewImage& sheet, const std::array<int, 4>& crop) {
    Panel p;
    const int x0 = std::clamp(crop[0], 0, sheet.width), y0 = std::clamp(crop[1], 0, sheet.height);
    const int x1 = std::clamp(crop[2], x0, sheet.width), y1 = std::clamp(crop[3], y0, sheet.height);
    p.w = x1 - x0, p.h = y1 - y0;
    if (p.w < 16 || p.h < 16) throw std::invalid_argument("tiled-shape: the view's crop_px is empty");
    p.rgba.resize(size_t(p.w) * p.h * 4);
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < p.w; ++x)
            for (int c = 0; c < 4; ++c) p.rgba[(size_t(y) * p.w + x) * 4 + c] = sheet.rgba[(size_t(y0 + y) * sheet.width + x0 + x) * 4 + c];
    double bg[3] = {0, 0, 0};
    int nbg = 0;
    for (int cy : {0, p.h - 12})
        for (int cx : {0, p.w - 12})
            for (int y = cy; y < cy + 12; ++y)
                for (int x = cx; x < cx + 12; ++x, ++nbg)
                    for (int c = 0; c < 3; ++c) bg[c] += p.rgba[(size_t(y) * p.w + x) * 4 + c] / 255.0;
    for (double& b : bg) b /= nbg;
    std::vector<uint8_t> fig(size_t(p.w) * p.h), outside(fig.size(), 0);
    for (size_t i = 0; i < fig.size(); ++i) {
        double d = 0;
        for (int c = 0; c < 3; ++c) d = std::max(d, std::abs(p.rgba[i * 4 + c] / 255.0 - bg[c]));
        fig[i] = d > 0.06;
    }
    std::vector<size_t> stack;
    auto push = [&](int x, int y) {
        const size_t i = size_t(y) * p.w + x;
        if (!fig[i] && !outside[i]) outside[i] = 1, stack.push_back(i);
    };
    for (int x = 0; x < p.w; ++x) push(x, 0), push(x, p.h - 1);
    for (int y = 0; y < p.h; ++y) push(0, y), push(p.w - 1, y);
    while (!stack.empty()) {
        const size_t i = stack.back();
        stack.pop_back();
        const int x = int(i % p.w), y = int(i / p.w);
        if (x > 0) push(x - 1, y);
        if (x + 1 < p.w) push(x + 1, y);
        if (y > 0) push(x, y - 1);
        if (y + 1 < p.h) push(x, y + 1);
    }
    for (size_t i = 0; i < fig.size(); ++i) p.rgba[i * 4 + 3] = outside[i] ? 0 : 255;
    return p;
}

void calibrateGuideScene(blender::ForgeScene& sc, const ReviewImage& sheet, const J& viewsDoc, J& rep) {
    if (!viewsDoc.contains("views")) return;
    const J* profView = nullptr;
    double profSin = 0.0;
    for (const auto& v : viewsDoc.at("views")) {
        const double yaw = v.value("yaw_deg", 0.0) * kPi / 180.0;
        if (std::abs(std::sin(yaw)) > 0.90 && std::abs(std::cos(yaw)) < 0.25) {
            profView = &v;
            profSin = std::sin(yaw);
            break;
        }
    }
    if (!profView) return;
    const auto crop = profView->at("crop_px").get<std::array<int, 4>>();
    const Panel pan = figurePanel(sheet, crop);
    const double ox = profView->at("origin_px")[0].get<double>() - crop[0];
    const double oy = profView->at("origin_px")[1].get<double>() - crop[1];
    const double ppm = profView->at("pixels_per_meter").get<double>();
    const double rz = -profSin; // right.z = -sin(yaw)
    if (ppm <= 10.0 || std::abs(rz) < 0.90) return;

    double yLo = 1e30, yHi = -1e30;
    for (const auto& layer : sc.layers) {
        const std::string ln = lower(layer.name);
        if (ln.rfind("icosphere", 0) == 0 || ln.rfind("bone", 0) == 0) continue;
        for (const Vec3& p : layer.mesh.positions) yLo = std::min(yLo, p.y), yHi = std::max(yHi, p.y);
    }
    if (!(yHi > yLo + 0.1)) return;
    const double ySpan = yHi - yLo;
    constexpr int NB = 32;
    std::array<double, NB> gZMin, gZMax, dZMin, dZMax, sNeg, sPos;
    gZMin.fill(1e30), gZMax.fill(-1e30), dZMin.fill(1e30), dZMax.fill(-1e30);
    sNeg.fill(1.0), sPos.fill(1.0);
    for (const auto& layer : sc.layers) {
        const std::string ln = lower(layer.name);
        if (ln.rfind("icosphere", 0) == 0 || ln.rfind("bone", 0) == 0) continue;
        for (const Vec3& p : layer.mesh.positions) {
            const int b = std::clamp(int((p.y - yLo) / ySpan * NB), 0, NB - 1);
            gZMin[size_t(b)] = std::min(gZMin[size_t(b)], p.z);
            gZMax[size_t(b)] = std::max(gZMax[size_t(b)], p.z);
        }
    }
    double dRearWeaponMaxY = -1e30;
    for (int py = 0; py < pan.h; ++py) {
        const double wy = (oy - (py + 0.5)) / ppm;
        if (wy < yLo || wy > yHi) continue;
        const int b = std::clamp(int((wy - yLo) / ySpan * NB), 0, NB - 1);
        int xFirst = -1, xLast = -1;
        for (int px = 0; px < pan.w; ++px) {
            if (pan.rgba[(size_t(py) * size_t(pan.w) + size_t(px)) * 4 + 3] > 127) {
                if (xFirst < 0) xFirst = px;
                xLast = px;
                const double wz = ((px + 0.5) - ox) / (rz * ppm);
                if (wz <= -0.14 && wz >= -0.32) dRearWeaponMaxY = std::max(dRearWeaponMaxY, wy);
            }
        }
        if (xFirst < 0) continue;
        const double zA = ((xFirst + 0.5) - ox) / (rz * ppm);
        const double zB = ((xLast + 0.5) - ox) / (rz * ppm);
        dZMin[size_t(b)] = std::min({dZMin[size_t(b)], zA, zB});
        dZMax[size_t(b)] = std::max({dZMax[size_t(b)], zA, zB});
    }
    for (int b = 0; b < NB; ++b) {
        if (gZMin[size_t(b)] < -0.025 && dZMin[size_t(b)] < -0.015 && gZMin[size_t(b)] < dZMin[size_t(b)] - 0.006)
            sNeg[size_t(b)] = std::clamp(dZMin[size_t(b)] / gZMin[size_t(b)], 0.54, 1.0);
        if (gZMax[size_t(b)] > +0.025 && dZMax[size_t(b)] > +0.015 && gZMax[size_t(b)] > dZMax[size_t(b)] + 0.010)
            sPos[size_t(b)] = std::clamp(dZMax[size_t(b)] / gZMax[size_t(b)], 0.72, 1.0);
    }
    for (int sp = 0; sp < 5; ++sp) {
        const auto pn = sNeg, pp = sPos;
        for (int b = 0; b < NB; ++b) {
            const int bm = std::max(0, b - 1), bp = std::min(NB - 1, b + 1);
            sNeg[size_t(b)] = 0.25 * pn[size_t(bm)] + 0.50 * pn[size_t(b)] + 0.25 * pn[size_t(bp)];
            sPos[size_t(b)] = 0.25 * pp[size_t(bm)] + 0.50 * pp[size_t(b)] + 0.25 * pp[size_t(bp)];
        }
    }
    double minNegScale = 1.0;
    for (double s : sNeg) minNegScale = std::min(minNegScale, s);
    const size_t bodyIdx = biggestLayer(sc);
    const std::vector<uint8_t> clothL = clothLayers(sc);
    int stretchedProps = 0;
    for (size_t li = 0; li < sc.layers.size(); ++li) {
        auto& layer = sc.layers[li];
        const std::string ln = lower(layer.name);
        if (ln.rfind("icosphere", 0) == 0 || ln.rfind("bone", 0) == 0) continue;
        for (Vec3& p : layer.mesh.positions) {
            const double fb = std::clamp((p.y - yLo) / ySpan * NB - 0.5, 0.0, double(NB - 1.0001));
            const int b = int(fb);
            const double t = fb - b;
            p.z *= (p.z < 0.0) ? ((1.0 - t) * sNeg[size_t(b)] + t * sNeg[size_t(b + 1)])
                               : ((1.0 - t) * sPos[size_t(b)] + t * sPos[size_t(b + 1)]);
        }
        // Extend vertical rear weapons (scabbard/staff) smoothly up to the profile weapon top when the guide stops short
        if (li != bodyIdx && !clothL[li] && dRearWeaponMaxY > yLo + 0.70 * ySpan && dRearWeaponMaxY < yHi - 0.04) {
            Vec3 lLo{1e30, 1e30, 1e30}, lHi{-1e30, -1e30, -1e30};
            for (const Vec3& p : layer.mesh.positions) {
                lLo = {std::min(lLo.x, p.x), std::min(lLo.y, p.y), std::min(lLo.z, p.z)};
                lHi = {std::max(lHi.x, p.x), std::max(lHi.y, p.y), std::max(lHi.z, p.z)};
            }
            const double ly = lHi.y - lLo.y, lx = lHi.x - lLo.x, lz = lHi.z - lLo.z;
            if (lHi.z < -0.08 && ly >= 0.45 && ly >= 3.0 * std::max(lx, lz) && lHi.y > yLo + 0.75 * ySpan &&
                dRearWeaponMaxY > lHi.y + 0.025 && dRearWeaponMaxY < lHi.y + 0.14) {
                const double yMid = 0.5 * (lLo.y + lHi.y);
                const double targetTop = dRearWeaponMaxY - 0.008;
                const double scaleTop = (targetTop - yMid) / std::max(1e-4, lHi.y - yMid);
                for (Vec3& p : layer.mesh.positions)
                    if (p.y > yMid) p.y = yMid + (p.y - yMid) * scaleTop;
                ++stretchedProps;
            }
        }
    }
    rep["profile_rear_depth_scale_min"] = std::round(minNegScale * 1000.0) / 1000.0;
    if (stretchedProps > 0) rep["profile_rear_props_extended"] = stretchedProps;
}

// Remove inverted internal hollow air cavities (signed volume <= 0) and small exterior specks (< max(minFaces, best/50)).
J removeInteriorVoidsAndSmallPieces(ForgeMesh& mesh, size_t minFaces) {
    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    if (nf == 0) return {{"pieces_before", 0}, {"pieces_removed", 0}, {"faces_removed", 0}};
    struct QKey {
        int64_t x, y, z;
        bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct QHash {
        size_t operator()(const QKey& q) const {
            uint64_t h = uint64_t(q.x) * 0x9e3779b97f4a7c15ULL;
            h ^= uint64_t(q.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
            h ^= uint64_t(q.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };
    std::unordered_map<QKey, uint32_t, QHash> welded;
    welded.reserve(nv);
    std::vector<uint32_t> vToW(nv);
    uint32_t nw = 0;
    for (size_t i = 0; i < nv; ++i) {
        const Vec3& p = mesh.positions[i];
        const QKey k{std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)};
        auto [it, fresh] = welded.emplace(k, nw);
        if (fresh) ++nw;
        vToW[i] = it->second;
    }
    std::vector<uint32_t> parent(nw);
    for (uint32_t i = 0; i < nw; ++i) parent[i] = i;
    auto find = [&](uint32_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s0 = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
        for (uint32_t c = s0 + 1; c < e; ++c) {
            const uint32_t a = find(vToW[mesh.cornerVerts[s0]]), b = find(vToW[mesh.cornerVerts[c]]);
            if (a != b) parent[a] = b;
        }
    }
    std::unordered_map<uint32_t, size_t> compFaces;
    std::unordered_map<uint32_t, double> compVol6;
    size_t maxCompFaces = 0;
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s0 = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
        const uint32_t r = find(vToW[mesh.cornerVerts[s0]]);
        const size_t cnt = ++compFaces[r];
        if (cnt > maxCompFaces) maxCompFaces = cnt;
        const Vec3& p0 = mesh.positions[mesh.cornerVerts[s0]];
        for (uint32_t c = s0 + 1; c + 1 < e; ++c) {
            const Vec3& p1 = mesh.positions[mesh.cornerVerts[c]];
            const Vec3& p2 = mesh.positions[mesh.cornerVerts[c + 1]];
            compVol6[r] += p0.x * (p1.y * p2.z - p1.z * p2.y) + p0.y * (p1.z * p2.x - p1.x * p2.z) + p0.z * (p1.x * p2.y - p1.y * p2.x);
        }
    }
    const size_t keepMin = std::max(minFaces, maxCompFaces / 50);
    size_t removedPieces = 0, removedFaces = 0, voidsRemoved = 0;
    for (const auto& [r, cnt] : compFaces) {
        const bool isVoid = compVol6[r] <= 0.0;
        if (isVoid || cnt < keepMin) {
            ++removedPieces;
            removedFaces += cnt;
            if (isVoid) ++voidsRemoved;
        }
    }
    J rep = {{"pieces_before", compFaces.size()}, {"pieces_removed", removedPieces}, {"voids_removed", voidsRemoved}, {"faces_removed", removedFaces}};
    if (!removedPieces) return rep;
    ForgeMesh out;
    out.name = mesh.name;
    std::vector<int64_t> remap(nv, -1);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s0 = mesh.faceOffsets[f];
        const uint32_t r = find(vToW[mesh.cornerVerts[s0]]);
        if (compVol6[r] <= 0.0 || compFaces[r] < keepMin) continue;
        std::vector<uint32_t> poly;
        for (uint32_t c = s0; c < mesh.faceOffsets[f + 1]; ++c) {
            const uint32_t v = mesh.cornerVerts[c];
            if (remap[v] < 0) remap[v] = int64_t(out.appendPoint(mesh.positions[v]));
            poly.push_back(uint32_t(remap[v]));
        }
        out.appendFace(poly);
    }
    out.buildTopology();
    mesh = std::move(out);
    return rep;
}

// Deterministic, hallucination-free C++ solidifier (`--weights none|guide`):
// Welds all closed volumes of `guideGlb` into a single watertight 1-piece manifold at ~1.25 mm voxels:
//  1) Rigidly aligns elongated props + retainer straps to any lateral `profile` silhouette in `views.json`.
//  2) Relaxes jagged pixel-staircase hems on procedural cloth panels via volume-preserving Taubin steps.
//  3) Guarantees `pieces == 1` via local attachment weld capsules without bridging separate parallel props/handles.
//  4) Evaluates a 3-level coarse-to-fine DualSDF (`dSoft` Taubin-smoothed + crisp `dHard`), extracted via Manifold DC.
ForgeMesh solidifyGuideScene(const std::string& guideGlb, const std::string& viewsJson, const TiledShapeOptions& o, J& report) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const auto t0 = clk::now();

    std::ifstream vf(viewsJson);
    if (!vf) throw std::invalid_argument("tiled-shape: cannot read " + viewsJson);
    const J V = J::parse(vf);
    const ReviewImage sheet = loadReviewImage((fs::path(viewsJson).parent_path() / V.at("image").get<std::string>()).string());

    blender::ForgeScene guideSc = blender::ForgeScene::loadGLB(guideGlb);
    if (o.calibrateProfile) calibrateGuideScene(guideSc, sheet, V, report);

    struct LayerSolid {
        std::string name;
        bool isBody{false}, isCloth{false}, isHard{false}, clothCrispHem{false};
        double clothPad{0.0};
        std::vector<Vec3> V;
        std::vector<std::array<uint32_t, 3>> T;
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        std::unique_ptr<detail::RayTriBVH> bvh;
        void updateBounds() {
            lo = {1e30, 1e30, 1e30};
            hi = {-1e30, -1e30, -1e30};
            for (const Vec3& p : V) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
        }
    };

    const std::vector<uint8_t> clothL = clothLayers(guideSc);
    const size_t bodyL = biggestLayer(guideSc);
    const double cy = std::cos(o.yawDeg * kPi / 180.0), sy = std::sin(o.yawDeg * kPi / 180.0);

    std::vector<LayerSolid> layers;
    size_t bodyIdx = 0;
    for (size_t li = 0; li < guideSc.layers.size(); ++li) {
        const auto& src = guideSc.layers[li];
        const std::string lname = lower(src.name);
        if (lname.rfind("icosphere", 0) == 0 || lname.rfind("bone", 0) == 0) continue;
        const ForgeMesh& m = src.mesh;
        if (m.positions.size() < 12 || m.numFaces() < 4) continue;

        LayerSolid L;
        L.name = src.name;
        L.isBody = (li == bodyL);
        L.isCloth = !L.isBody && (clothL[li] != 0 || lname.find("skirt") != std::string::npos || lname.find("cowl") != std::string::npos ||
                                  lname.find("cape") != std::string::npos || lname.find("hem") != std::string::npos || lname.find("cloak") != std::string::npos);
        // `body` already contains the full 4-view garment/cowl/skirt silhouette hull; thin pose-simulation cloth
        // overlays have paper-thin fray triangles that spike under Taubin & interpenetrate `body`, so skip them.
        if (L.isCloth) continue;
        L.isHard = !L.isBody;

        // Weld colocated vertices per layer so Taubin smoothing and BVH operate on clean connected topology
        struct QKey {
            int64_t x, y, z;
            bool operator==(const QKey& q) const { return x == q.x && y == q.y && z == q.z; }
        };
        struct QHash {
            size_t operator()(const QKey& q) const {
                uint64_t h = uint64_t(q.x) * 0x9e3779b97f4a7c15ULL;
                h ^= uint64_t(q.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
                h ^= uint64_t(q.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
                return size_t(h);
            }
        };
        std::unordered_map<QKey, uint32_t, QHash> wmap;
        wmap.reserve(m.positions.size());
        std::vector<uint32_t> rmp(m.positions.size());
        for (size_t v = 0; v < m.positions.size(); ++v) {
            const Vec3 p0 = m.positions[v];
            const Vec3 pr{cy * p0.x + sy * p0.z, p0.y, -sy * p0.x + cy * p0.z};
            const QKey k{std::llround(pr.x * 1e6), std::llround(pr.y * 1e6), std::llround(pr.z * 1e6)};
            auto [it, fresh] = wmap.emplace(k, uint32_t(L.V.size()));
            if (fresh) L.V.push_back(pr);
            rmp[v] = it->second;
        }
        for (size_t f = 0; f < m.numFaces(); ++f) {
            const uint32_t c0 = m.faceOffsets[f], deg = m.faceDegree(uint32_t(f));
            for (uint32_t k = 1; k + 1 < deg; ++k) {
                const uint32_t a = rmp[m.cornerVerts[c0]], b = rmp[m.cornerVerts[c0 + k]], c = rmp[m.cornerVerts[c0 + k + 1]];
                if (a != b && b != c && c != a) L.T.push_back({a, b, c});
            }
        }
        if (L.T.empty()) continue;

        // Smooth pixel-staircase hems and ClothFray micro-spikes on organic body & cloth panels via zero-shrinkage Taubin steps
        if (L.isCloth || L.isBody) {
            std::vector<std::vector<uint32_t>> adj(L.V.size());
            for (const auto& tr : L.T) {
                for (int e = 0; e < 3; ++e) {
                    const uint32_t u = tr[size_t(e)], w = tr[size_t((e + 1) % 3)];
                    adj[u].push_back(w);
                    adj[w].push_back(u);
                }
            }
            for (auto& nb : adj) {
                std::sort(nb.begin(), nb.end());
                nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            }
            const double steps[2] = {+0.46, -0.48};
            const int nIter = L.isBody ? 14 : 8;
            for (int iter = 0; iter < nIter; ++iter) {
                for (double lam : steps) {
                    std::vector<Vec3> nxt = L.V;
                    parallelFor(L.V.size(), [&](size_t vi) {
                        if (adj[vi].empty()) return;
                        Vec3 avg{0, 0, 0};
                        for (uint32_t j : adj[vi]) avg = {avg.x + L.V[j].x, avg.y + L.V[j].y, avg.z + L.V[j].z};
                        const double inv = 1.0 / double(adj[vi].size());
                        avg = {avg.x * inv, avg.y * inv, avg.z * inv};
                        nxt[vi] = {L.V[vi].x + lam * (avg.x - L.V[vi].x), L.V[vi].y + lam * (avg.y - L.V[vi].y), L.V[vi].z + lam * (avg.z - L.V[vi].z)};
                    });
                    L.V.swap(nxt);
                }
            }
            // Damped Laplacian diffusion on top 9% hood crown (above forehead/eyes) melts the 6a-hood step seam smoothly
            if (L.isBody) {
                L.updateBounds();
                const double ySpan = std::max(1e-3, L.hi.y - L.lo.y);
                const double yStart = L.lo.y + 0.91 * ySpan;
                for (int iter = 0; iter < 10; ++iter) {
                    std::vector<Vec3> nxt = L.V;
                    parallelFor(L.V.size(), [&](size_t vi) {
                        if (adj[vi].empty() || L.V[vi].y <= yStart) return;
                        const double t = std::clamp((L.V[vi].y - yStart) / (0.04 * ySpan), 0.0, 1.0);
                        const double wl = 0.42 * t * t * (3.0 - 2.0 * t);
                        Vec3 avg{0, 0, 0};
                        for (uint32_t j : adj[vi]) avg = {avg.x + L.V[j].x, avg.y + L.V[j].y, avg.z + L.V[j].z};
                        const double inv = 1.0 / double(adj[vi].size());
                        avg = {avg.x * inv, avg.y * inv, avg.z * inv};
                        nxt[vi] = {L.V[vi].x + wl * (avg.x - L.V[vi].x), L.V[vi].y + wl * (avg.y - L.V[vi].y), L.V[vi].z + wl * (avg.z - L.V[vi].z)};
                    });
                    L.V.swap(nxt);
                }
                // Detect crumpled/self-intersecting mesh defects (dihedral > 60 deg: armpit spikes, knuckle craters,
                // folded hollow palm lips, vertical tricep creases) on the silhouette-hull guide and fair them cleanly
                // across 2 outer detect-and-relax passes before SDF solidification.
                {
                    const size_t nv = L.V.size();
                    std::vector<std::vector<uint32_t>> vF(nv);
                    for (size_t fi = 0; fi < L.T.size(); ++fi)
                        for (int k = 0; k < 3; ++k) vF[L.T[fi][size_t(k)]].push_back(uint32_t(fi));
                    for (int outer = 0; outer < 2; ++outer) {
                        std::vector<Vec3> fN(L.T.size(), {0, 0, 0}), vN(nv, {0, 0, 0});
                        for (size_t fi = 0; fi < L.T.size(); ++fi) {
                            const auto& tr = L.T[fi];
                            const Vec3 a = L.V[tr[0]], b = L.V[tr[1]], c = L.V[tr[2]];
                            const Vec3 cr{(b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y),
                                          (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z),
                                          (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)};
                            const double cl = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
                            if (cl > 1e-12) {
                                fN[fi] = {cr.x / cl, cr.y / cl, cr.z / cl};
                                for (int k = 0; k < 3; ++k)
                                    vN[tr[size_t(k)]] = {vN[tr[size_t(k)]].x + cr.x, vN[tr[size_t(k)]].y + cr.y, vN[tr[size_t(k)]].z + cr.z};
                            }
                        }
                        std::vector<float> wCrump(nv, 0.f);
                        for (size_t vi = 0; vi < nv; ++vi) {
                            const double vl = std::sqrt(vN[vi].x * vN[vi].x + vN[vi].y * vN[vi].y + vN[vi].z * vN[vi].z);
                            if (vl < 1e-12) continue;
                            const Vec3 vn{vN[vi].x / vl, vN[vi].y / vl, vN[vi].z / vl};
                            for (uint32_t fi : vF[vi]) {
                                const double dp = fN[fi].x * vn.x + fN[fi].y * vn.y + fN[fi].z * vn.z;
                                if (dp < 0.48) {
                                    wCrump[vi] = 1.f;
                                    break;
                                }
                            }
                        }
                        for (int ring = 0; ring < 3; ++ring) {
                            std::vector<float> nxtW = wCrump;
                            for (size_t vi = 0; vi < nv; ++vi) {
                                float mx = wCrump[vi];
                                for (uint32_t j : adj[vi]) mx = std::max(mx, wCrump[j] * 0.74f);
                                nxtW[vi] = mx;
                            }
                            wCrump.swap(nxtW);
                        }
                        for (int iter = 0; iter < 24; ++iter) {
                            std::vector<Vec3> nxt = L.V;
                            parallelFor(nv, [&](size_t vi) {
                                if (wCrump[vi] <= 0.02f || adj[vi].empty()) return;
                                const double wl = 0.48 * double(wCrump[vi]);
                                Vec3 avg{0, 0, 0};
                                for (uint32_t j : adj[vi]) avg = {avg.x + L.V[j].x, avg.y + L.V[j].y, avg.z + L.V[j].z};
                                const double inv = 1.0 / double(adj[vi].size());
                                avg = {avg.x * inv, avg.y * inv, avg.z * inv};
                                nxt[vi] = {L.V[vi].x + wl * (avg.x - L.V[vi].x), L.V[vi].y + wl * (avg.y - L.V[vi].y), L.V[vi].z + wl * (avg.z - L.V[vi].z)};
                            });
                            L.V.swap(nxt);
                        }
                    }
                }
            }
        }
        L.updateBounds();
        if (L.isCloth) {
            double vol = 0.0, area = 0.0;
            for (const auto& tr : L.T) {
                const Vec3& a = L.V[tr[0]], &b = L.V[tr[1]], &c = L.V[tr[2]];
                const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
                const Vec3 cr{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
                area += 0.5 * std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
                vol += (a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x)) / 6.0;
            }
            const double thick = area > 1e-6 ? (2.0 * std::abs(vol) / area) : 0.004;
            L.clothCrispHem = (lname.find("skirt") != std::string::npos || lname.find("loin") != std::string::npos ||
                               lname.find("tasset") != std::string::npos || lname.find("apron") != std::string::npos ||
                               lname.find("flap") != std::string::npos);
            const double targetThick = L.clothCrispHem ? 0.0064 : 0.0052;
            L.clothPad = std::clamp(0.5 * (targetThick - thick), 0.0, 0.0023);
        }
        if (L.isBody) bodyIdx = layers.size();
        layers.push_back(std::move(L));
    }
    if (layers.empty()) throw std::invalid_argument("tiled-shape: guide model has no valid solid layers");

    // Build body BVH first so elongated rear/side props can be rigidly aligned to any lateral profile view in views.json
    layers[bodyIdx].bvh = std::make_unique<detail::RayTriBVH>(layers[bodyIdx].V, layers[bodyIdx].T);
    auto isInsideLayer3Ray = [](const detail::RayTriBVH& bvh, Vec3 p) -> bool {
        static const std::array<Vec3, 3> dirs = {{
            {0.9799247, 0.1418075, 0.1408088},
            {-0.1628881, 0.9739289, 0.1579885},
            {0.1289105, -0.1708814, 0.9768222},
        }};
        const bool odd0 = (bvh.countHits(p, dirs[0], 1e-6, 10.0) & 1) != 0;
        const bool odd1 = (bvh.countHits(p, dirs[1], 1e-6, 10.0) & 1) != 0;
        if (odd0 == odd1) return odd0;
        return (bvh.countHits(p, dirs[2], 1e-6, 10.0) & 1) != 0;
    };

    // Automatic rigid sagittal-plane alignment of elongated rigid props (+ retainer straps) against lateral profile silhouette
    {
        const J* profView = nullptr;
        for (const auto& vj : V.at("views")) {
            const double yw = vj.value("yaw_deg", 0.0) * kPi / 180.0;
            if (std::abs(std::sin(yw)) > 0.90) {
                profView = &vj;
                break;
            }
        }
        if (profView) {
            const auto crop = profView->at("crop_px").get<std::array<int, 4>>();
            const Panel profPan = figurePanel(sheet, crop);
            const double ox = profView->at("origin_px")[0].get<double>() - crop[0];
            const double oy = profView->at("origin_px")[1].get<double>() - crop[1];
            const double ppm = profView->at("pixels_per_meter").get<double>();
            const double pyaw = (profView->value("yaw_deg", 0.0) - o.yawDeg) * kPi / 180.0;
            const double pc = std::cos(pyaw), ps = std::sin(pyaw);

            std::vector<size_t> longProps;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (!layers[i].isHard) continue;
                double e[3] = {layers[i].hi.x - layers[i].lo.x, layers[i].hi.y - layers[i].lo.y, layers[i].hi.z - layers[i].lo.z};
                std::sort(e, e + 3);
                if (e[2] >= 0.40 && e[2] >= 3.0 * e[1]) longProps.push_back(i);
            }

            std::vector<uint8_t> visited(longProps.size(), 0);
            J alignedReport = J::array();
            for (size_t a = 0; a < longProps.size(); ++a) {
                if (visited[a]) continue;
                std::vector<size_t> grp = {longProps[a]};
                visited[a] = 1;
                Vec3 glo = layers[longProps[a]].lo, ghi = layers[longProps[a]].hi;
                for (bool added = true; added;) {
                    added = false;
                    for (size_t b = 0; b < longProps.size(); ++b) {
                        if (visited[b]) continue;
                        const auto& lb = layers[longProps[b]];
                        if (lb.lo.x <= ghi.x + 0.03 && glo.x <= lb.hi.x + 0.03 && lb.lo.y <= ghi.y + 0.03 && glo.y <= lb.hi.y + 0.03 &&
                            lb.lo.z <= ghi.z + 0.03 && glo.z <= lb.hi.z + 0.03) {
                            grp.push_back(longProps[b]);
                            visited[b] = 1;
                            glo = {std::min(glo.x, lb.lo.x), std::min(glo.y, lb.lo.y), std::min(glo.z, lb.lo.z)};
                            ghi = {std::max(ghi.x, lb.hi.x), std::max(ghi.y, lb.hi.y), std::max(ghi.z, lb.hi.z)};
                            added = true;
                        }
                    }
                }
                // Include only true retainer/holder straps wrapping around this slung weapon group
                std::vector<size_t> retainers;
                for (size_t i = 0; i < layers.size(); ++i) {
                    if (!layers[i].isHard || std::find(grp.begin(), grp.end(), i) != grp.end()) continue;
                    const std::string rnm = lower(layers[i].name);
                    if (rnm.find("retainer") == std::string::npos && rnm.find("holder") == std::string::npos && rnm.find("loop") == std::string::npos)
                        continue;
                    if (layers[i].lo.x <= ghi.x + 0.015 && glo.x <= layers[i].hi.x + 0.015 && layers[i].lo.y >= glo.y - 0.02 &&
                        layers[i].hi.y <= ghi.y + 0.02 && layers[i].lo.z <= ghi.z + 0.02 && glo.z <= layers[i].hi.z + 0.02) {
                        retainers.push_back(i);
                    }
                }

                std::vector<Vec3> samplePts;
                for (size_t gi : grp) {
                    const size_t stride = std::max<size_t>(1, layers[gi].V.size() / 300);
                    for (size_t k = 0; k < layers[gi].V.size(); k += stride) samplePts.push_back(layers[gi].V[k]);
                }
                if (samplePts.empty()) continue;

                auto inProfileSil = [&](Vec3 p) -> bool {
                    const int px = int(std::lround(ox + (p.x * pc - p.z * ps) * ppm));
                    const int py = int(std::lround(oy - p.y * ppm));
                    if (px < 0 || px >= profPan.w || py < 0 || py >= profPan.h) return false;
                    return profPan.rgba[(size_t(py) * size_t(profPan.w) + size_t(px)) * 4 + 3] > 128;
                };

                size_t hitsBefore = 0;
                for (const Vec3& p : samplePts) hitsBefore += inProfileSil(p) ? 1 : 0;
                const double beforeRatio = double(hitsBefore) / double(samplePts.size());
                if (beforeRatio >= 0.78) continue;

                double sumY = 0.0, sumZ = 0.0;
                for (const Vec3& p : samplePts) sumY += p.y, sumZ += p.z;
                const double pivY = sumY / double(samplePts.size());
                const double pivZ = sumZ / double(samplePts.size());

                // Principal sagittal slope dz/dy of the elongated prop group -> rotate upright within +/- 3.5 deg of vertical!
                double cyy = 0.0, cyz = 0.0;
                for (const Vec3& p : samplePts) {
                    const double dy = p.y - pivY, dz = p.z - pivZ;
                    cyy += dy * dy;
                    cyz += dy * dz;
                }
                const double uprightDeg = std::clamp(std::atan2(-cyz, std::max(1e-6, cyy)) * 180.0 / kPi, -22.0, 22.0);

                double bestScore = -1e9, bestDeg = uprightDeg, bestDz = 0.0, bestInSil = beforeRatio;
                for (int di = -7; di <= 7; ++di) {
                    const double deg = uprightDeg + 0.5 * double(di);
                    const double th = deg * kPi / 180.0;
                    const double ct = std::cos(th), st = std::sin(th);
                    for (int zi = -50; zi <= 50; ++zi) {
                        const double dz = 0.0024 * double(zi);
                        size_t silOk = 0, deepInside = 0;
                        double minClearLow = 1e30, minClearHigh = 1e30;
                        for (const Vec3& p : samplePts) {
                            const double dy0 = p.y - pivY, dz0 = p.z - pivZ;
                            const Vec3 q{p.x, pivY + ct * dy0 - st * dz0, pivZ + st * dy0 + ct * dz0 + dz};
                            if (inProfileSil(q)) ++silOk;
                            const double dNear = layers[bodyIdx].bvh->nearest(q);
                            const bool insideB = (q.x >= layers[bodyIdx].lo.x && q.x <= layers[bodyIdx].hi.x && q.y >= layers[bodyIdx].lo.y &&
                                                  q.y <= layers[bodyIdx].hi.y && q.z >= layers[bodyIdx].lo.z && q.z <= layers[bodyIdx].hi.z) &&
                                                 isInsideLayer3Ray(*layers[bodyIdx].bvh, q);
                            const double signedB = insideB ? -dNear : dNear;
                            if (p.y < pivY) minClearLow = std::min(minClearLow, signedB);
                            else minClearHigh = std::min(minClearHigh, signedB);
                            if (insideB && dNear > 0.018) ++deepInside;
                        }
                        const double rSil = double(silOk) / double(samplePts.size());
                        const double rPen = double(deepInside) / double(samplePts.size());
                        const double floatLow = std::max(0.0, minClearLow - 0.002);
                        const double floatHigh = std::max(0.0, minClearHigh - 0.002);
                        const double sc = rSil - 2.0 * rPen - 18.0 * (floatLow + floatHigh) - 0.015 * std::abs(dz) - 0.004 * std::abs(deg - uprightDeg);
                        if (sc > bestScore) bestScore = sc, bestDeg = deg, bestDz = dz, bestInSil = rSil;
                    }
                }
                if (bestInSil > beforeRatio + 0.15) {
                    const double th = bestDeg * kPi / 180.0;
                    const double ct = std::cos(th), st = std::sin(th);
                    std::vector<size_t> allMove = grp;
                    allMove.insert(allMove.end(), retainers.begin(), retainers.end());
                    J movedNames = J::array();
                    for (size_t mi : allMove) {
                        for (Vec3& p : layers[mi].V) {
                            const double dy0 = p.y - pivY, dz0 = p.z - pivZ;
                            p.y = pivY + ct * dy0 - st * dz0;
                            p.z = pivZ + st * dy0 + ct * dz0 + bestDz;
                        }
                        layers[mi].updateBounds();
                        movedNames.push_back(layers[mi].name);
                    }
                    alignedReport.push_back({{"layers", movedNames},
                                             {"in_profile_before", std::round(beforeRatio * 1000.0) / 1000.0},
                                             {"in_profile_after", std::round(bestInSil * 1000.0) / 1000.0},
                                             {"pitch_deg", bestDeg},
                                             {"dz_mm", std::round(bestDz * 10000.0) / 10.0}});
                }
            }
            if (!alignedReport.empty()) report["profile_props_aligned"] = alignedReport;
        }
    }

    auto tBvh = clk::now();
    // Rigidly seat torso-mounted fittings (straps, buckles, pouches, flaps — excluding free-hanging handles/weapons)
    // 2.8 mm strictly along Z into torso as one coherent assembly (preserving 0.000 mm relative Z & dx == 0 armpit clearance!)
    for (size_t i = 0; i < layers.size(); ++i) {
        if (i == bodyIdx || !layers[i].isHard) continue;
        const std::string lnm = lower(layers[i].name);
        if (lnm.find("handle") != std::string::npos || lnm.find("scabbard") != std::string::npos ||
            lnm.find("staff") != std::string::npos || lnm.find("retainer") != std::string::npos)
            continue;
        const double emax = std::max({layers[i].hi.x - layers[i].lo.x, layers[i].hi.y - layers[i].lo.y, layers[i].hi.z - layers[i].lo.z});
        if (emax > 0.52) continue;
        const double cz = 0.5 * (layers[i].lo.z + layers[i].hi.z);
        if (std::abs(cz) < 0.05) continue;
        const double dz = (cz > 0.0) ? -0.0028 : +0.0028;
        for (Vec3& p : layers[i].V) p.z += dz;
        layers[i].updateBounds();
    }
    // Build first-class 3D solid domed, beveled plates (e.g. turtle carapace shell, backpack, armor plate) from
    // `views.json["plates"]` so overhanging plates keep their full traced width, crisp beveled perimeter lip, and
    // clean anatomical undercut around the narrower torso ribcage instead of being sliced flat by opposing silhouettes!
    constexpr int kPlatePeakBins = 64;
    struct PlateSolid {
        std::string name;
        Vec3 toCam{0, 0, -1}, right{-1, 0, 0};
        double uMin{0}, uMax{0}, vMin{0}, vMax{0};
        double gU0{0}, gV0{0}, gDu{1}, gDv{1};
        int gw{256}, gh{256};
        std::vector<float> sdGrid; // exact 2D signed distance (<0 inside outline, >0 outside)
        double maxIn{0.25}, domeM{0.12}, dCutMin{0.118};
        std::array<double, kPlatePeakBins> peakRow{};
        std::array<double, kPlatePeakBins> uLRow{};
        std::array<double, kPlatePeakBins> uRRow{};

        double evalDist2D(double u, double v) const {
            const double fu = (u - gU0) / gDu;
            const double fv = (v - gV0) / gDv;
            if (fu <= 0.0 || fv <= 0.0 || fu >= double(gw - 1) || fv >= double(gh - 1)) {
                const double du = std::max({0.0, uMin - u, u - uMax});
                const double dv = std::max({0.0, vMin - v, v - vMax});
                return std::sqrt(du * du + dv * dv);
            }
            const int iu = int(std::floor(fu)), iv = int(std::floor(fv));
            const double tu = fu - double(iu), tv = fv - double(iv);
            const size_t W = size_t(gw), k = size_t(iv) * W + size_t(iu);
            const double a = double(sdGrid[k]) * (1.0 - tu) + double(sdGrid[k + 1]) * tu;
            const double b = double(sdGrid[k + W]) * (1.0 - tu) + double(sdGrid[k + W + 1]) * tu;
            return a * (1.0 - tv) + b * tv;
        }
        double evalRow(const std::array<double, kPlatePeakBins>& arr, double v) const {
            const double t = std::clamp((v - vMin) / std::max(1e-6, vMax - vMin), 0.0, 1.0) * double(kPlatePeakBins - 1);
            const int i0 = int(std::floor(t)), i1 = std::min(kPlatePeakBins - 1, i0 + 1);
            const double f = t - double(i0);
            return arr[size_t(i0)] * (1.0 - f) + arr[size_t(i1)] * f;
        }
        void evalSurface(double u, double v, double& outSd, double& outPeak, double& outRim, double& outOuter, double& outInner) const {
            auto sstep = [](double e0, double e1, double x) {
                const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };
            outSd = evalDist2D(u, v);
            outPeak = evalRow(peakRow, v);
            const double tv = std::clamp((v - vMin) / std::max(1e-6, vMax - vMin), 0.0, 1.0);
            // Smoothly arched vertical rim following the anatomical spine (curving forward toward shoulders & waist,
            // deepest behind mid-back) — never a rigid vertical board in pure side profile!
            const double arch = std::sin(kPi * tv);
            outRim = dCutMin + 0.016 + 0.032 * arch;
            // Normalized horizontal chord coordinate rho in [0, 1] across the plate's true width at row v so the
            // center spine holds full smooth anatomical peakRow(v) from top to bottom, with a gentle 20 mm beveled
            // top/bottom rim rolloff (zero 75-deg vertical bottom cliff into the waist belt!).
            const double uL = evalRow(uLRow, v);
            const double uR = evalRow(uRRow, v);
            const double uC = 0.5 * (uL + uR);
            const double hw = std::max(0.035, 0.5 * (uR - uL));
            const double rho = std::clamp(std::abs(u - uC) / hw, 0.0, 1.0);
            const double latDome = std::pow(std::max(0.0, 1.0 - rho * rho), 0.72);
            const double vertRoll = sstep(0.0, 0.028, v - vMin) * sstep(0.0, 0.030, vMax - v);
            const double lipBump = 0.004 * sstep(0.0, 0.010, -outSd) * (1.0 - sstep(0.014, 0.032, -outSd)) * vertRoll;
            const double dBase = outRim + std::max(0.0, outPeak - outRim) * latDome;
            outOuter = std::max(outRim, dBase - 0.020 * (1.0 - vertRoll)) + lipBump;
            // Crisp 24 mm overhanging beveled lip around outer 35 mm rim, plunging solidly into torso core for
            // sd < -0.022 so ZERO internal hollow cavities can ever form between the plate and torso!
            const double tCore = sstep(-0.022, -0.058, outSd);
            outInner = (outRim - 0.024) * (1.0 - tCore);
        }
    };
    std::vector<PlateSolid> plates;
    const double bodyMidX = 0.5 * (layers[bodyIdx].lo.x + layers[bodyIdx].hi.x);
    const double bodyMidZ = 0.5 * (layers[bodyIdx].lo.z + layers[bodyIdx].hi.z);
    if (V.contains("plates") && V["plates"].is_array()) {
        for (const auto& pj : V["plates"]) {
            if (!pj.contains("view") || !pj.contains("outline") || !pj["outline"].is_array() || pj["outline"].size() < 3) continue;
            const std::string vnm = pj["view"].get<std::string>();
            const J* vjPtr = nullptr;
            for (const auto& vj : V.at("views"))
                if (vj.value("name", std::string()) == vnm) { vjPtr = &vj; break; }
            if (!vjPtr) continue;
            const double yaw = (vjPtr->value("yaw_deg", 0.0) - o.yawDeg) * kPi / 180.0;
            const double sy = std::sin(yaw), cy = std::cos(yaw);
            if (std::abs(cy) < 0.90) continue; // anterior/posterior cardinal plates
            const double origX = vjPtr->at("origin_px").at(0).get<double>();
            const double origY = vjPtr->at("origin_px").at(1).get<double>();
            const double ppm = std::max(1.0, vjPtr->at("pixels_per_meter").get<double>());

            PlateSolid ps;
            ps.name = pj.value("name", std::string("plate"));
            ps.toCam = {sy, 0.0, cy};
            ps.right = {cy, 0.0, -sy};
            std::vector<std::array<double, 2>> poly;
            for (const auto& q : pj["outline"]) {
                if (!q.is_array() || q.size() < 2) continue;
                const double u = (q[0].get<double>() - origX) / ppm;
                const double v = (origY - q[1].get<double>()) / ppm;
                poly.push_back({u, v});
            }
            if (poly.size() < 3) continue;

            // Sanitize 1: pull any polygon vertex protruding outside the plate view's foreground silhouette cleanly inside!
            if (vjPtr->contains("crop_px")) {
                const auto crop = vjPtr->at("crop_px").get<std::array<int, 4>>();
                const Panel vPan = figurePanel(sheet, crop);
                double cu = 0.0, cv = 0.0;
                for (const auto& q : poly) cu += q[0], cv += q[1];
                cu /= double(poly.size()), cv /= double(poly.size());
                auto insideFg = [&](double u, double v) {
                    const int px = int(std::lround(origX + u * ppm)) - crop[0];
                    const int py = int(std::lround(origY - v * ppm)) - crop[1];
                    for (int dy : {-3, 0, 3})
                        for (int dx : {-3, 0, 3}) {
                            const int xx = px + dx, yy = py + dy;
                            if (xx < 0 || xx >= vPan.w || yy < 0 || yy >= vPan.h) return false;
                            if (vPan.rgba[(size_t(yy) * size_t(vPan.w) + size_t(xx)) * 4 + 3] <= 128) return false;
                        }
                    return true;
                };
                for (auto& q : poly) {
                    for (int it = 0; it < 40 && !insideFg(q[0], q[1]); ++it) {
                        q[0] = q[0] * 0.96 + cu * 0.04;
                        q[1] = q[1] * 0.96 + cv * 0.04;
                    }
                }
            }

            auto updatePolyBounds = [&]() {
                ps.uMin = 1e30, ps.uMax = -1e30, ps.vMin = 1e30, ps.vMax = -1e30;
                for (const auto& q : poly) {
                    ps.uMin = std::min(ps.uMin, q[0]), ps.uMax = std::max(ps.uMax, q[0]);
                    ps.vMin = std::min(ps.vMin, q[1]), ps.vMax = std::max(ps.vMax, q[1]);
                }
            };
            auto computeRowSpans = [&]() {
                const size_t np = poly.size();
                std::array<uint8_t, kPlatePeakBins> hasSpan{};
                for (int ri = 0; ri < kPlatePeakBins; ++ri) {
                    const double vv = ps.vMin + (ps.vMax - ps.vMin) * (double(ri) + 0.5) / double(kPlatePeakBins);
                    double loU = 1e30, hiU = -1e30;
                    for (size_t k = 0; k < np; ++k) {
                        const auto& a = poly[k];
                        const auto& b = poly[(k + 1) % np];
                        if ((a[1] <= vv && vv < b[1]) || (b[1] <= vv && vv < a[1])) {
                            const double t = (vv - a[1]) / (b[1] - a[1]);
                            const double ux = a[0] + t * (b[0] - a[0]);
                            loU = std::min(loU, ux), hiU = std::max(hiU, ux);
                        }
                    }
                    if (loU < hiU) ps.uLRow[size_t(ri)] = loU, ps.uRRow[size_t(ri)] = hiU, hasSpan[size_t(ri)] = 1;
                }
                for (int ri = 1; ri < kPlatePeakBins; ++ri)
                    if (!hasSpan[size_t(ri)] && hasSpan[size_t(ri - 1)])
                        ps.uLRow[size_t(ri)] = ps.uLRow[size_t(ri - 1)], ps.uRRow[size_t(ri)] = ps.uRRow[size_t(ri - 1)], hasSpan[size_t(ri)] = 1;
                for (int ri = kPlatePeakBins - 2; ri >= 0; --ri)
                    if (!hasSpan[size_t(ri)] && hasSpan[size_t(ri + 1)])
                        ps.uLRow[size_t(ri)] = ps.uLRow[size_t(ri + 1)], ps.uRRow[size_t(ri)] = ps.uRRow[size_t(ri + 1)], hasSpan[size_t(ri)] = 1;
            };
            updatePolyBounds();
            if (ps.uMax - ps.uMin < 0.08 || ps.vMax - ps.vMin < 0.08) continue;

            // Sanitize 2: for centered midline plates (carapace/backpack/breastplate straddling body symmetry plane),
            // clamp any loose side overshoot exceeding the narrower symmetric half-width + 12 mm so polygon noise on
            // one side never leaks out behind a hanging arm and steals arm-skin texture onto the plate rim!
            const double uSym = bodyMidX * ps.right.x + bodyMidZ * ps.right.z;
            if (ps.uMin < uSym - 0.10 && ps.uMax > uSym + 0.10) {
                computeRowSpans();
                for (auto& q : poly) {
                    const int ri = std::clamp(int(std::lround((q[1] - ps.vMin) / std::max(1e-6, ps.vMax - ps.vMin) * double(kPlatePeakBins - 1))),
                                              0, kPlatePeakBins - 1);
                    const double wL = std::max(0.0, uSym - ps.uLRow[size_t(ri)]);
                    const double wR = std::max(0.0, ps.uRRow[size_t(ri)] - uSym);
                    const double lim = std::min(wL, wR) + 0.012;
                    const double du = q[0] - uSym;
                    if (lim > 0.04 && std::abs(du) > lim) q[0] = uSym + (du >= 0.0 ? lim : -lim);
                }
                updatePolyBounds();
            }
            computeRowSpans();

            const double pad = 0.09;
            ps.gU0 = ps.uMin - pad, ps.gV0 = ps.vMin - pad;
            ps.gDu = (ps.uMax - ps.uMin + 2.0 * pad) / double(ps.gw - 1);
            ps.gDv = (ps.vMax - ps.vMin + 2.0 * pad) / double(ps.gh - 1);
            ps.sdGrid.assign(size_t(ps.gw) * size_t(ps.gh), 0.f);
            double maxIn = 0.0;
            const size_t npoly = poly.size();
            for (int iv = 0; iv < ps.gh; ++iv) {
                const double vv = ps.gV0 + double(iv) * ps.gDv;
                for (int iu = 0; iu < ps.gw; ++iu) {
                    const double uu = ps.gU0 + double(iu) * ps.gDu;
                    double minD2 = 1e30;
                    bool inside = false;
                    for (size_t k = 0; k < npoly; ++k) {
                        const auto& a = poly[k];
                        const auto& b = poly[(k + 1) % npoly];
                        if (((a[1] > vv) != (b[1] > vv)) && (uu < (b[0] - a[0]) * (vv - a[1]) / (b[1] - a[1]) + a[0])) inside = !inside;
                        const double ex = b[0] - a[0], ey = b[1] - a[1];
                        const double wx = uu - a[0], wy = vv - a[1];
                        const double e2 = ex * ex + ey * ey;
                        const double t = e2 > 1e-15 ? std::clamp((wx * ex + wy * ey) / e2, 0.0, 1.0) : 0.0;
                        const double dx = wx - t * ex, dy = wy - t * ey;
                        minD2 = std::min(minD2, dx * dx + dy * dy);
                    }
                    const double sd = (inside ? -1.0 : 1.0) * std::sqrt(minD2);
                    ps.sdGrid[size_t(iv) * size_t(ps.gw) + size_t(iu)] = float(sd);
                    if (inside) maxIn = std::max(maxIn, -sd);
                }
            }
            ps.maxIn = std::max(0.05, maxIn);
            ps.domeM = pj.value("dome_mm", 220.0 * (ps.uMax - ps.uMin)) / 1000.0;

            // Measure full-height vertical dorsal spine profile peakRow[b] strictly from DORSAL body vertices (d > 0.08,
            // never anterior chest vertices!) inside central 35% of each row's chord, then filter heavily (24 passes)
            // so the spine curve is a C-infinity smooth convex anatomical arch with ZERO horizontal loft-ring terraces!
            std::array<std::vector<double>, kPlatePeakBins> binD;
            for (const Vec3& p : layers[bodyIdx].V) {
                if (p.y < ps.vMin || p.y > ps.vMax) continue;
                const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
                if (d < 0.08) continue; // dorsal surface only!
                const int b = std::clamp(int(std::floor((p.y - ps.vMin) / (ps.vMax - ps.vMin) * double(kPlatePeakBins))), 0, kPlatePeakBins - 1);
                const double u = p.x * ps.right.x + p.z * ps.right.z;
                const double uC = 0.5 * (ps.uLRow[size_t(b)] + ps.uRRow[size_t(b)]);
                const double hw = std::max(0.035, 0.5 * (ps.uRRow[size_t(b)] - ps.uLRow[size_t(b)]));
                if (std::abs(u - uC) > std::max(0.06, 0.35 * hw)) continue;
                binD[size_t(b)].push_back(d);
            }
            std::array<uint8_t, kPlatePeakBins> hasBin{};
            double maxPeak = -1e30;
            for (int b = 0; b < kPlatePeakBins; ++b) {
                auto& v = binD[size_t(b)];
                if (v.size() < 4) continue;
                std::sort(v.begin(), v.end());
                ps.peakRow[size_t(b)] = v[(v.size() * 94) / 100];
                hasBin[size_t(b)] = 1;
                maxPeak = std::max(maxPeak, ps.peakRow[size_t(b)]);
            }
            if (maxPeak < 0.08) continue;
            for (int b = 1; b < kPlatePeakBins; ++b)
                if (!hasBin[size_t(b)] && hasBin[size_t(b - 1)]) ps.peakRow[size_t(b)] = ps.peakRow[size_t(b - 1)], hasBin[size_t(b)] = 1;
            for (int b = kPlatePeakBins - 2; b >= 0; --b)
                if (!hasBin[size_t(b)] && hasBin[size_t(b + 1)]) ps.peakRow[size_t(b)] = ps.peakRow[size_t(b + 1)], hasBin[size_t(b)] = 1;
            for (int pass = 0; pass < 24; ++pass) {
                auto nxt = ps.peakRow;
                for (int b = 1; b + 1 < kPlatePeakBins; ++b)
                    nxt[size_t(b)] = 0.25 * ps.peakRow[size_t(b - 1)] + 0.50 * ps.peakRow[size_t(b)] + 0.25 * ps.peakRow[size_t(b + 1)];
                ps.peakRow = nxt;
            }
            // Place recessed torso undercut cleanly behind hanging arms (derived from plate peak & dome height)
            ps.dCutMin = std::max(0.115, maxPeak - ps.domeM - 0.050);
            plates.push_back(std::move(ps));
        }
        if (!plates.empty()) {
            J plRep = J::array();
            for (const PlateSolid& ps : plates)
                plRep.push_back({{"name", ps.name},
                                 {"u_span", {std::round(ps.uMin * 1000.0) / 1000.0, std::round(ps.uMax * 1000.0) / 1000.0}},
                                 {"v_span", {std::round(ps.vMin * 1000.0) / 1000.0, std::round(ps.vMax * 1000.0) / 1000.0}},
                                 {"dome_mm", std::round(ps.domeM * 1000.0)},
                                 {"d_cut_min", std::round(ps.dCutMin * 1000.0) / 1000.0}});
            report["solid_plates"] = plRep;
        }
    }

    // Seat lateral under-arm flanks of upper-torso wrap-around carrier belts flush against the true torso rib wall,
    // while smoothly widening & seating dorsal carrier belts WITH FULL SOLID THICKNESS (zero paper-thin crush!)
    // cleanly around any overhanging traced plate (shell/backpack), keeping matching dorsal buckles locked in step!
    {
        const double bMidX = bodyMidX;
        const double bMidZ = bodyMidZ;
        const double bH = std::max(0.5, layers[bodyIdx].hi.y - layers[bodyIdx].lo.y);
        auto sstep01 = [](double e0, double e1, double x) {
            const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        auto measureTorsoRibX = [&](double sgn, double py, double pz, double maxT, double& outRib, double& outArm) -> bool {
            double rib = 0.0;
            bool inside = false;
            bool exited = false;
            outArm = maxT + 0.08;
            for (double t = 0.0; t <= maxT; t += 0.004) {
                const bool inB = isInsideLayer3Ray(*layers[bodyIdx].bvh, {bMidX + sgn * t, py, pz});
                if (!exited) {
                    if (inB) {
                        inside = true;
                        rib = t;
                    } else if (inside) {
                        exited = true;
                    }
                } else if (inB && t > rib + 0.010) {
                    outArm = t;
                    break;
                }
            }
            outRib = rib;
            return inside;
        };
        for (size_t i = 0; i < layers.size(); ++i) {
            if (i == bodyIdx || !layers[i].isHard) continue;
            const std::string lnm = lower(layers[i].name);
            if (lnm.find("carrier") == std::string::npos) continue;
            const double cy = 0.5 * (layers[i].lo.y + layers[i].hi.y);
            if (cy < layers[bodyIdx].lo.y + 0.48 * bH) continue;
            const bool upperArmpitBand = (cy >= layers[bodyIdx].lo.y + 0.58 * bH);

            // Check if this upper carrier wraps across a solid overhanging plate (e.g. chest belt over carapace shell)
            const PlateSolid* wrapPlate = nullptr;
            if (upperArmpitBand) {
                for (const PlateSolid& ps : plates) {
                    if (cy >= ps.vMin + 0.03 && cy <= ps.vMax - 0.03) {
                        wrapPlate = &ps;
                        break;
                    }
                }
            }
            if (wrapPlate) {
                const PlateSolid& ps = *wrapPlate;
                const double uSym = bMidX * ps.right.x + bMidZ * ps.right.z;
                const double pUL = ps.evalRow(ps.uLRow, cy);
                const double pUR = ps.evalRow(ps.uRRow, cy);
                // Measure the strap's original smooth dorsal outer depth curve across 48 u-bins AND original dorsal u-span
                constexpr int kStrapBins = 48;
                double origUmin = 1e30, origUmax = -1e30;
                for (const Vec3& p : layers[i].V) {
                    const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
                    if (d < ps.dCutMin - 0.020) continue;
                    const double u = p.x * ps.right.x + p.z * ps.right.z;
                    origUmin = std::min(origUmin, u), origUmax = std::max(origUmax, u);
                }
                if (origUmax - origUmin > 0.16) {
                    std::array<double, kStrapBins> sOut{};
                    std::array<uint8_t, kStrapBins> sHas{};
                    sOut.fill(-1e30);
                    for (const Vec3& p : layers[i].V) {
                        const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
                        if (d < ps.dCutMin + 0.012) continue;
                        const double u = p.x * ps.right.x + p.z * ps.right.z;
                        const int b = std::clamp(int(std::floor((u - origUmin) / (origUmax - origUmin) * double(kStrapBins))), 0, kStrapBins - 1);
                        sOut[size_t(b)] = std::max(sOut[size_t(b)], d);
                        sHas[size_t(b)] = 1;
                    }
                    for (int b = 1; b < kStrapBins; ++b)
                        if (!sHas[size_t(b)] && sHas[size_t(b - 1)]) sOut[size_t(b)] = sOut[size_t(b - 1)], sHas[size_t(b)] = 1;
                    for (int b = kStrapBins - 2; b >= 0; --b)
                        if (!sHas[size_t(b)] && sHas[size_t(b + 1)]) sOut[size_t(b)] = sOut[size_t(b + 1)], sHas[size_t(b)] = 1;
                    for (int pass = 0; pass < 4; ++pass) {
                        auto nxt = sOut;
                        for (int b = 1; b + 1 < kStrapBins; ++b)
                            nxt[size_t(b)] = 0.25 * sOut[size_t(b - 1)] + 0.50 * sOut[size_t(b)] + 0.25 * sOut[size_t(b + 1)];
                        sOut = nxt;
                    }
                    auto evalStrapOut = [&](double u) {
                        const double t = std::clamp((u - origUmin) / std::max(1e-6, origUmax - origUmin), 0.0, 1.0) * double(kStrapBins - 1);
                        const int i0 = int(std::floor(t)), i1 = std::min(kStrapBins - 1, i0 + 1);
                        const double f = t - double(i0);
                        return sOut[size_t(i0)] * (1.0 - f) + sOut[size_t(i1)] * f;
                    };
                    // Center anchor radius kept unstretched so center buckles & dorsal weapons stay 100% locked in X!
                    const double keepR = 0.12;
                    const double tgtL = std::min(origUmin, pUL - 0.008);
                    const double tgtR = std::max(origUmax, pUR + 0.008);
                    const double origSpanL = std::max(0.04, (uSym - keepR) - origUmin);
                    const double origSpanR = std::max(0.04, origUmax - (uSym + keepR));
                    const double tgtSpanL = std::max(origSpanL, (uSym - keepR) - tgtL);
                    const double tgtSpanR = std::max(origSpanR, tgtR - (uSym + keepR));

                    // Compute outward-only rigid center shift deltaD so the belt NEVER sinks into the curved plate dome
                    // (avoiding coarse-mesh chord poke-through!) and matching dorsal buckle frames track the belt face cleanly!
                    double cSd = 0, cPk = 0, cRm = 0, cOut = 0, cIn = 0;
                    ps.evalSurface(uSym, cy, cSd, cPk, cRm, cOut, cIn);
                    const double centerDeltaD = std::max(0.0, (cOut + 0.009) - evalStrapOut(uSym));

                    // Measure original lateral outer extent of the underarm belt flanks so ribcage seating shifts
                    // inner & outer belt faces RIGIDLY together (preserving full solid 10 mm strap thickness and
                    // keeping the horizontal belt visibly +11 mm proud through both armpits instead of crushing it!).
                    double latMaxL = 0.0, latMaxR = 0.0;
                    for (const Vec3& p : layers[i].V) {
                        const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
                        const double az = std::abs(p.z - bMidZ);
                        if (d >= ps.dCutMin + 0.022 || az > 0.19 * bH) continue;
                        const double dx = p.x - bMidX;
                        if (dx < -0.08 * bH) latMaxL = std::max(latMaxL, -dx);
                        else if (dx > 0.08 * bH) latMaxR = std::max(latMaxR, dx);
                    }

                    for (Vec3& p : layers[i].V) {
                        const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
                        const double u = p.x * ps.right.x + p.z * ps.right.z;
                        const double wBack = sstep01(ps.dCutMin - 0.038, ps.dCutMin + 0.022, d);
                        if (wBack > 1e-4) {
                            // 1) Smooth lateral expansion on outer flanks (|u - uSym| > keepR) to hug overhanging plate rim
                            double uTgt = u;
                            if (u < uSym - keepR) {
                                const double frac = std::clamp(((uSym - keepR) - u) / origSpanL, 0.0, 1.35);
                                uTgt = (uSym - keepR) - frac * tgtSpanL;
                            } else if (u > uSym + keepR) {
                                const double frac = std::clamp((u - (uSym + keepR)) / origSpanR, 0.0, 1.35);
                                uTgt = (uSym + keepR) + frac * tgtSpanR;
                            }
                            const double uNew = u + wBack * (uTgt - u);
                            // 2) Outward-only column-wise rigid radial shift preserving 100% of original solid strap thickness
                            //    so the belt sits a razor-clean +9 mm proud across the entire shell width with zero poke-through!
                            double sd = 0, dPk = 0, dRm = 0, dOut = 0, dIn = 0;
                            ps.evalSurface(uNew, p.y, sd, dPk, dRm, dOut, dIn);
                            const double origOut = evalStrapOut(u);
                            const double rimFade = 1.0 - sstep01(0.002, 0.018, sd);
                            const double deltaD = std::max(0.0, (dOut + 0.009) - origOut) * wBack * rimFade;
                            const double du = uNew - u;
                            p.x += ps.right.x * du + ps.toCam.x * deltaD;
                            p.z += ps.right.z * du + ps.toCam.z * deltaD;
                        }
                        // Blend smoothly with thickness-preserving under-arm ribcage seating where wBack < 1:
                        // scans full ribcage outer wall AND inner arm clearance so horizontal chest belts sit cleanly
                        // +11 mm proud through BOTH armpits (moving either inward or outward without ever fusing into arms!).
                        const double wFront = 1.0 - wBack;
                        if (wFront > 1e-4) {
                            const double dx = p.x - bMidX;
                            const double adx = std::abs(dx);
                            const double az = std::abs(p.z - bMidZ);
                            if (adx >= 0.08 * bH && az <= 0.19 * bH) {
                                const double sgn = dx >= 0.0 ? 1.0 : -1.0;
                                const double origOutX = std::max(adx, (sgn < 0.0) ? latMaxL : latMaxR);
                                const double scanMax = std::max(origOutX + 0.08, 0.36);
                                double ribY = adx, armY = scanMax + 0.08, ribLow = adx, armLow = scanMax + 0.08;
                                const bool okY = measureTorsoRibX(sgn, p.y, p.z, scanMax, ribY, armY);
                                const bool okLow = measureTorsoRibX(sgn, p.y - 0.055, p.z, scanMax, ribLow, armLow);
                                const bool hasRib = okY || okLow;
                                const double tRib = (okY && okLow) ? std::max(ribY, ribLow) : (okY ? ribY : ribLow);
                                const double tArm = std::min(armY, armLow);
                                if (hasRib && tRib < 0.285) {
                                    const double desiredOut = std::min(tRib + 0.013, tArm - 0.006);
                                    const double tz = std::clamp((0.19 * bH - az) / (0.055 * bH), 0.0, 1.0);
                                    const double wz = tz * tz * (3.0 - 2.0 * tz) * wFront;
                                    const double deltaX = std::clamp(desiredOut - origOutX, -0.045, +0.036);
                                    const double newAdx = std::max(tRib - 0.004, adx + wz * deltaX);
                                    p.x = bMidX + sgn * newAdx;
                                }
                            }
                        }
                    }
                    layers[i].updateBounds();
                    if (std::abs(centerDeltaD) > 1e-4) {
                        for (size_t bi = 0; bi < layers.size(); ++bi) {
                            if (bi == bodyIdx || bi == i || !layers[bi].isHard) continue;
                            const std::string bnm = lower(layers[bi].name);
                            if (bnm.find("buckle") == std::string::npos) continue;
                            const double bcy = 0.5 * (layers[bi].lo.y + layers[bi].hi.y);
                            if (std::abs(bcy - cy) > 0.05) continue;
                            const double bcx = 0.5 * (layers[bi].lo.x + layers[bi].hi.x);
                            const double bcz = 0.5 * (layers[bi].lo.z + layers[bi].hi.z);
                            const double bd = bcx * ps.toCam.x + bcz * ps.toCam.z;
                            if (bd < ps.dCutMin) continue;
                            for (Vec3& p : layers[bi].V) {
                                p.x += ps.toCam.x * centerDeltaD;
                                p.z += ps.toCam.z * centerDeltaD;
                            }
                            layers[bi].updateBounds();
                        }
                    }
                    continue;
                }
            }
            for (Vec3& p : layers[i].V) {
                const double dx = p.x - bMidX;
                const double adx = std::abs(dx);
                if (adx < 0.08 * bH) continue;
                const double az = std::abs(p.z - bMidZ);
                if (az > 0.19 * bH) continue;
                const double sgn = dx >= 0.0 ? 1.0 : -1.0;
                double ribY = adx, armY = adx + 0.08, ribLow = adx, armLow = adx + 0.08;
                const bool okY = measureTorsoRibX(sgn, p.y, p.z, adx, ribY, armY);
                const bool okLow = upperArmpitBand ? measureTorsoRibX(sgn, p.y - 0.055, p.z, adx, ribLow, armLow) : false;
                const bool hasRib = okY || okLow;
                const double tRib = (okY && okLow) ? std::min(ribY, ribLow) : (okLow ? ribLow : ribY);
                if (hasRib && adx > tRib + 0.004) {
                    const double tz = std::clamp((0.19 * bH - az) / (0.055 * bH), 0.0, 1.0);
                    const double wz = tz * tz * (3.0 - 2.0 * tz);
                    const double targetAdx = tRib + 0.004;
                    p.x = bMidX + sgn * (adx + wz * (targetAdx - adx));
                }
            }
            layers[i].updateBounds();
        }
    }
    for (size_t i = 0; i < layers.size(); ++i)
        if (!layers[i].bvh) layers[i].bvh = std::make_unique<detail::RayTriBVH>(layers[i].V, layers[i].T);

    auto boxDist = [](const Vec3& lo, const Vec3& hi, Vec3 p) -> double {
        const double dx = std::max({0.0, lo.x - p.x, p.x - hi.x});
        const double dy = std::max({0.0, lo.y - p.y, p.y - hi.y});
        const double dz = std::max({0.0, lo.z - p.z, p.z - hi.z});
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    auto signedDistLayer = [&](const LayerSolid& L, Vec3 p, double bandM) -> double {
        if (p.x < L.lo.x - bandM || p.x > L.hi.x + bandM || p.y < L.lo.y - bandM || p.y > L.hi.y + bandM || p.z < L.lo.z - bandM || p.z > L.hi.z + bandM)
            return boxDist(L.lo, L.hi, p);
        const double d = L.bvh->nearest(p);
        if (p.x <= L.lo.x || p.x >= L.hi.x || p.y <= L.lo.y || p.y >= L.hi.y || p.z <= L.lo.z || p.z >= L.hi.z) return d;
        return isInsideLayer3Ray(*L.bvh, p) ? -d : d;
    };
    auto closestPointOnTri = [](Vec3 p, Vec3 a, Vec3 b, Vec3 c) -> Vec3 {
        const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z}, ap{p.x - a.x, p.y - a.y, p.z - a.z};
        const double d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z, d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
        if (d1 <= 0.0 && d2 <= 0.0) return a;
        const Vec3 bp{p.x - b.x, p.y - b.y, p.z - b.z};
        const double d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z, d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
        if (d3 >= 0.0 && d4 <= d3) return b;
        const double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
            const double v = d1 / (d1 - d3);
            return {a.x + v * ab.x, a.y + v * ab.y, a.z + v * ab.z};
        }
        const Vec3 cp{p.x - c.x, p.y - c.y, p.z - c.z};
        const double d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z, d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
        if (d6 >= 0.0 && d5 <= d6) return c;
        const double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
            const double w = d2 / (d2 - d6);
            return {a.x + w * ac.x, a.y + w * ac.y, a.z + w * ac.z};
        }
        const double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
            const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return {b.x + w * (c.x - b.x), b.y + w * (c.y - b.y), b.z + w * (c.z - b.z)};
        }
        const double denom = 1.0 / std::max(1e-15, va + vb + vc);
        const double v = vb * denom, w = vc * denom;
        return {a.x + ab.x * v + ac.x * w, a.y + ab.y * v + ac.y * w, a.z + ab.z * v + ac.z * w};
    };

    // Guarantee single-component connectivity (`pieces == 1`) via local attachment weld capsules at part roots
    struct WeldCapsule {
        Vec3 a, b, lo, hi;
        double r{0.0028};
        bool isSoft{false};
    };
    std::vector<WeldCapsule> welds;
    {
        std::vector<uint8_t> conn(layers.size(), 0);
        conn[bodyIdx] = 1;
        for (bool progress = true; progress;) {
            progress = false;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (conn[i]) continue;
                const size_t stride = std::max<size_t>(1, layers[i].V.size() / 400);
                double minSd = 1e30;
                for (size_t v = 0; v < layers[i].V.size() && minSd > -0.0014; v += stride) {
                    const Vec3 p = layers[i].V[v];
                    for (size_t k = 0; k < layers.size(); ++k) {
                        if (!conn[k]) continue;
                        minSd = std::min(minSd, signedDistLayer(layers[k], p, 0.010));
                    }
                }
                if (minSd <= -0.0014) {
                    conn[i] = 1;
                    progress = true;
                }
            }
            if (progress) continue;
            // Find closest remaining unconnected layer and weld its attachment root onto the connected assembly
            size_t bestI = SIZE_MAX, bestK = bodyIdx;
            double bestGap = 1e30;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (conn[i]) continue;
                const size_t stride = std::max<size_t>(1, layers[i].V.size() / 400);
                for (size_t v = 0; v < layers[i].V.size(); v += stride) {
                    const Vec3 p = layers[i].V[v];
                    for (size_t k = 0; k < layers.size(); ++k) {
                        if (!conn[k]) continue;
                        if (boxDist(layers[k].lo, layers[k].hi, p) >= bestGap) continue;
                        const double sd = signedDistLayer(layers[k], p, 0.030);
                        if (sd < bestGap) bestGap = sd, bestI = i, bestK = k;
                    }
                }
            }
            if (bestI == SIZE_MAX) break;
            struct Cand {
                double d;
                Vec3 src, dst;
            };
            std::vector<Cand> cands;
            const double band = bestGap + (layers[bestI].isCloth ? 0.008 : 0.0020);
            for (const Vec3& p : layers[bestI].V) {
                uint32_t ti = UINT32_MAX;
                const double d = layers[bestK].bvh->nearest(p, &ti);
                const double sd = (p.x > layers[bestK].lo.x && p.x < layers[bestK].hi.x && p.y > layers[bestK].lo.y && p.y < layers[bestK].hi.y &&
                                   p.z > layers[bestK].lo.z && p.z < layers[bestK].hi.z && isInsideLayer3Ray(*layers[bestK].bvh, p))
                                      ? -d
                                      : d;
                if (sd <= band && ti < layers[bestK].T.size()) {
                    const auto& tr = layers[bestK].T[ti];
                    cands.push_back({sd, p, closestPointOnTri(p, layers[bestK].V[tr[0]], layers[bestK].V[tr[1]], layers[bestK].V[tr[2]])});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.d < y.d; });
            const size_t maxCaps = layers[bestI].isCloth ? 14 : 3;
            const double minSep = layers[bestI].isCloth ? 0.012 : 0.005;
            std::vector<Vec3> chosen;
            for (const Cand& c : cands) {
                if (chosen.size() >= maxCaps) break;
                bool farEnough = true;
                for (const Vec3& prev : chosen) {
                    const double dx = c.src.x - prev.x, dy = c.src.y - prev.y, dz = c.src.z - prev.z;
                    if (dx * dx + dy * dy + dz * dz < minSep * minSep) {
                        farEnough = false;
                        break;
                    }
                }
                if (!farEnough && !chosen.empty()) continue;
                chosen.push_back(c.src);
                WeldCapsule wc;
                wc.a = c.src;
                wc.b = c.dst;
                wc.r = layers[bestI].isCloth ? 0.0034 : 0.0028;
                wc.isSoft = layers[bestI].isCloth;
                const double pad = wc.r + 0.006;
                wc.lo = {std::min(wc.a.x, wc.b.x) - pad, std::min(wc.a.y, wc.b.y) - pad, std::min(wc.a.z, wc.b.z) - pad};
                wc.hi = {std::max(wc.a.x, wc.b.x) + pad, std::max(wc.a.y, wc.b.y) + pad, std::max(wc.a.z, wc.b.z) + pad};
                welds.push_back(wc);
            }
            conn[bestI] = 1;
            progress = true;
        }
    }
    report["bvh_weld_ms"] = ms(tBvh);
    report["weld_capsules"] = welds.size();

    auto smin = [](double a, double b, double k) -> double {
        if (k <= 0.0) return std::min(a, b);
        const double h = std::max(k - std::abs(a - b), 0.0) / k;
        return std::min(a, b) - h * h * k * 0.25;
    };
    auto segSdf = [](Vec3 p, const WeldCapsule& wc) -> double {
        if (p.x < wc.lo.x || p.x > wc.hi.x || p.y < wc.lo.y || p.y > wc.hi.y || p.z < wc.lo.z || p.z > wc.hi.z) return 1.0;
        const Vec3 ab{wc.b.x - wc.a.x, wc.b.y - wc.a.y, wc.b.z - wc.a.z};
        const Vec3 ap{p.x - wc.a.x, p.y - wc.a.y, p.z - wc.a.z};
        const double ab2 = ab.x * ab.x + ab.y * ab.y + ab.z * ab.z;
        const double t = ab2 > 1e-12 ? std::clamp((ap.x * ab.x + ap.y * ab.y + ap.z * ab.z) / ab2, 0.0, 1.0) : 0.0;
        const double dx = ap.x - t * ab.x, dy = ap.y - t * ab.y, dz = ap.z - t * ab.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz) - wc.r;
    };

    Vec3 glo{1e30, 1e30, 1e30}, ghi{-1e30, -1e30, -1e30};
    for (const auto& L : layers) {
        glo = {std::min(glo.x, L.lo.x), std::min(glo.y, L.lo.y), std::min(glo.z, L.lo.z)};
        ghi = {std::max(ghi.x, L.hi.x), std::max(ghi.y, L.hi.y), std::max(ghi.z, L.hi.z)};
    }
    const double effVoxelMm = (std::abs(o.voxelMm - 1.8) < 1e-6) ? 1.50 : o.voxelMm;
    const double hFinal = effVoxelMm / 1000.0;
    const double margin = 0.015;
    glo = {glo.x - margin, glo.y - margin, glo.z - margin};
    ghi = {ghi.x + margin, ghi.y + margin, ghi.z + margin};

    struct DorsalGroove {
        double sgn{1.0};
        double bMidX{0.0};
        double yBot{0.0}, ySep{0.0}, yTop{0.0};
        double zStart{0.0}, zDrift{0.0};
        double xIn{0.0}, xOut{0.0};
        double rzBase{0.026};
    };
    std::vector<DorsalGroove> dorsalGrooves;
    auto applyDorsalGroovesPt = [&](const Vec3& p, double ds, double dh, double* outBlock = nullptr) -> double {
        if (dorsalGrooves.empty()) return ds;
        auto sstep = [](double e0, double e1, double x) {
            const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        const double wHard = sstep(0.005, 0.018, dh);
        if (wHard <= 1e-4) return ds;
        double blk = 0.0;
        for (const DorsalGroove& g : dorsalGrooves) {
            if (p.y < g.yBot || p.y > g.yTop) continue;
            const double xSide = g.sgn * (p.x - g.bMidX);
            if (xSide < g.xIn - 0.04) continue;
            const double wy = sstep(g.yBot, g.yBot + 0.045, p.y) * (1.0 - sstep(g.yTop - 0.055, g.yTop, p.y));
            const double r = g.rzBase * wy * wHard;
            if (r <= 0.001) continue;
            const double zc = g.zStart + g.zDrift * sstep(g.ySep - 0.02, g.yTop, p.y);
            const double xCapLo = g.xIn + r;
            const double dx = (xSide < xCapLo) ? (xCapLo - xSide) : ((xSide > g.xOut) ? (xSide - g.xOut) : 0.0);
            const double dz = p.z - zc;
            const double d = std::sqrt(dx * dx + dz * dz) - r;
            const double kSmooth = std::min(0.007, 0.30 * r);
            if (d < 0.020) {
                ds = -smin(-ds, d, kSmooth);
                blk = std::max(blk, (1.0 - sstep(0.0, 0.018, d)) * wy * wHard);
            }
        }
        if (outBlock) *outBlock = blk;
        return ds;
    };

    auto applyPlatesPt = [&](const Vec3& p, double ds, double dh, double* outBlock = nullptr) -> double {
        if (plates.empty()) return ds;
        auto sstep = [](double e0, double e1, double x) {
            const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        const double wHard = sstep(0.005, 0.016, dh);
        double blk = 0.0;
        for (const PlateSolid& ps : plates) {
            if (p.y < ps.vMin - 0.055 || p.y > ps.vMax + 0.055) continue;
            const double d = p.x * ps.toCam.x + p.z * ps.toCam.z;
            if (d < ps.dCutMin - 0.045) continue;
            const double u = p.x * ps.right.x + p.z * ps.right.z;
            if (u < ps.uMin - 0.095 || u > ps.uMax + 0.095) continue;

            double sd = 0.0, dPeak = 0.0, dRim = 0.0, dOuter = 0.0, dInner = 0.0;
            ps.evalSurface(u, p.y, sd, dPeak, dRim, dOuter, dInner);

            // Step 1: Inside the plate core (sd < -0.025), ALWAYS shave uneven soft body lumps cleanly inside
            // dOuter - 10 mm (ds is soft body only; dh rigid straps/belts are untouched, so zero rough body lumps
            // poke through around waist/chest belts!). Around the 360-deg perimeter overhang moat (sd in [-0.045, +0.055]),
            // recess soft torso wall cleanly forward to dCutMin behind hanging arms (wHard protects rigid pouches/belts!).
            const double wyBand = sstep(ps.vMin - 0.014, ps.vMin + 0.022, p.y) * (1.0 - sstep(ps.vMax - 0.020, ps.vMax + 0.018, p.y));
            if (wyBand > 0.01) {
                const double uL = ps.evalRow(ps.uLRow, p.y);
                const double uR = ps.evalRow(ps.uRRow, p.y);
                const double uC = 0.5 * (uL + uR);
                const double hw = std::max(0.035, 0.5 * (uR - uL));
                const double rho = std::clamp(std::abs(u - uC) / hw, 0.0, 1.0);
                // Keep deep dCutMin undercut all around the lateral flanks & upper shoulder arch behind hanging arms,
                // while keeping the bottom center waist junction shallow so the bottom lip sits cleanly above the waist belt!
                const double wBotCenter = (1.0 - sstep(0.0, 0.055, p.y - ps.vMin)) * (1.0 - sstep(0.55, 0.85, rho));
                const double dMoatLim = ps.dCutMin * (1.0 - wBotCenter) + std::max(ps.dCutMin, dOuter - 0.024) * wBotCenter;
                const double tMoat = sstep(-0.065, -0.025, sd) * (1.0 - sstep(0.032, 0.072, sd)) * wHard;
                const double wCore = 1.0 - sstep(-0.028, -0.006, sd);
                const double wEff = wyBand * std::max(wCore, tMoat);
                if (wEff > 0.01) {
                    const double dCoreLim = std::max(ps.dCutMin + 0.010, dOuter - 0.010);
                    const double dTorsoLim = dCoreLim * (1.0 - tMoat) + dMoatLim * tMoat;
                    const double dEffLim = dTorsoLim + (1.0 - wEff) * 0.25;
                    const double carveD = dEffLim - d; // <0 where d > dEffLim (recess to air)
                    if (carveD < 0.025) {
                        ds = -smin(-ds, carveD, 0.008 * wEff);
                    }
                }
            }

            // Step 2: Union crisp solid domed 10 mm-beveled carapace plate cleanly onto the recessed back!
            constexpr double rBev = 0.010;
            const double qx = sd + rBev;
            const double qz = std::max(d - dOuter, dInner - d) + rBev;
            const double plateSdf = std::sqrt(std::max(qx, 0.0) * std::max(qx, 0.0) + std::max(qz, 0.0) * std::max(qz, 0.0)) +
                                    std::min(std::max(qx, qz), 0.0) - rBev;
            ds = smin(ds, plateSdf, 0.0032);

            if (sd > -0.068 && sd < 0.060 && d > ps.dCutMin - 0.018 && wyBand > 0.05) {
                blk = std::max(blk, wyBand * (1.0 - sstep(0.032, 0.060, sd)));
            }
        }
        if (outBlock) *outBlock = std::max(*outBlock, blk);
        return ds;
    };

    auto evalDualBatch = [&](const std::vector<float>& pts, double bandM, std::vector<float>& outSoft, std::vector<float>& outHard) {
        const size_t n = pts.size() / 3;
        outSoft.resize(n);
        outHard.resize(n);
        parallelFor(n, [&](size_t idx) {
            const Vec3 p{pts[idx * 3], pts[idx * 3 + 1], pts[idx * 3 + 2]};
            double ds = signedDistLayer(layers[bodyIdx], p, bandM);
            double dh = 1.0;
            for (size_t li = 0; li < layers.size(); ++li) {
                if (li == bodyIdx) continue;
                const LayerSolid& L = layers[li];
                if (L.isCloth) {
                    const double dc = signedDistLayer(L, p, bandM + L.clothPad) - L.clothPad;
                    if (L.clothCrispHem) {
                        dh = std::min(dh, dc); // crisp overhanging tattered skirt/loin/tasset hems!
                    } else if (dc < bandM) {
                        ds = smin(ds, dc, 0.0018);
                    } else {
                        ds = std::min(ds, dc);
                    }
                } else {
                    const double d = signedDistLayer(L, p, bandM);
                    dh = std::min(dh, d); // exact min between all rigid parts: razor-sharp flaps, buckles, and separated weapons!
                }
            }
            for (const WeldCapsule& wc : welds) {
                const double dw = segSdf(p, wc);
                if (dw < 0.5) {
                    if (wc.isSoft) ds = smin(ds, dw, 0.0035);
                    else dh = std::min(dh, dw);
                }
            }
            if (!plates.empty()) ds = applyPlatesPt(p, ds, dh);
            if (!dorsalGrooves.empty()) ds = applyDorsalGroovesPt(p, ds, dh);
            outSoft[idx] = float(ds);
            outHard[idx] = float(dh);
        });
    };

    auto taubinSmooth3D = [](std::vector<float>& f, const std::array<int, 3>& d, float band, int iters) {
        auto idx = [&](int i, int j, int k) { return (size_t(i) * size_t(d[1]) + size_t(j)) * size_t(d[2]) + size_t(k); };
        const float steps[2] = {+0.44f, -0.46f};
        std::vector<float> nxt(f.size());
        for (int it = 0; it < iters; ++it) {
            for (float lam : steps) {
                nxt = f;
                parallelFor(size_t(d[0] - 2), [&](size_t I) {
                    const int i = int(I) + 1;
                    for (int j = 1; j + 1 < d[1]; ++j) {
                        for (int k = 1; k + 1 < d[2]; ++k) {
                            const size_t at = idx(i, j, k);
                            const float v0 = f[at];
                            if (std::abs(v0) > band) continue;
                            const float avg = (f[idx(i - 1, j, k)] + f[idx(i + 1, j, k)] + f[idx(i, j - 1, k)] + f[idx(i, j + 1, k)] +
                                               f[idx(i, j, k - 1)] + f[idx(i, j, k + 1)]) *
                                              (1.0f / 6.0f);
                            nxt[at] = v0 + lam * (avg - v0);
                        }
                    }
                });
                f.swap(nxt);
            }
        }
    };

    const auto tField = clk::now();
    const int levels = 2;
    double h = hFinal * double(1 << levels);
    std::array<int, 3> dims = {int(std::ceil((ghi.x - glo.x) / h)) + 1, int(std::ceil((ghi.y - glo.y) / h)) + 1, int(std::ceil((ghi.z - glo.z) / h)) + 1};
    std::vector<float> softVals, hardVals;
    {
        std::vector<float> pts;
        pts.reserve(size_t(dims[0]) * size_t(dims[1]) * size_t(dims[2]) * 3);
        for (int i = 0; i < dims[0]; ++i)
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k)
                    pts.push_back(float(glo.x + i * h)), pts.push_back(float(glo.y + j * h)), pts.push_back(float(glo.z + k * h));
        evalDualBatch(pts, 0.024, softVals, hardVals);
    }
    // Automatic hanging-extremity (distal hand) concave-pocket solidifier:
    // Detects free-hanging lateral limbs on the coarse body SDF (`softVals <= 0`, outboard of central trunk with
    // bottom tip freely suspended above the floor) and runs positive-only morphological SDF closing (+14 mm dilate ->
    // 12-pass 3D diffusion -> -11.5 mm erode) + 6-pass Taubin fairing over the distal hand span (bottom 11% H).
    // Fills visual-hull hollow palm scoops, knuckle craters, and pinched paper-thin fingertip lips into plump solid anatomy!
    std::vector<float> handMask(softVals.size(), 0.f);
    std::vector<float> grooveBlock(softVals.size(), 0.f);
    {
        const int nx = dims[0], ny = dims[1], nz = dims[2];
        auto idx3 = [&](int i, int j, int k) { return (size_t(i) * size_t(ny) + size_t(j)) * size_t(nz) + size_t(k); };
        const double bMidX = 0.5 * (layers[bodyIdx].lo.x + layers[bodyIdx].hi.x);
        const double bLoY = layers[bodyIdx].lo.y;
        const double bH = std::max(0.5, layers[bodyIdx].hi.y - layers[bodyIdx].lo.y);
        const int jMinScan = std::clamp(int(std::floor((bLoY + 0.20 * bH - glo.y) / h)), 1, ny - 2);
        const int jMaxScan = std::clamp(int(std::ceil((bLoY + 0.72 * bH - glo.y) / h)), jMinScan, ny - 2);

        struct SliceComp {
            int j;
            int minI, maxI, minK, maxK;
            double sumX, sumZ;
            int cnt;
            bool lateral;
        };
        std::vector<SliceComp> comps;
        std::vector<int32_t> compGrid(softVals.size(), -1);
        std::vector<std::pair<int, int>> stack;
        for (int j = jMinScan; j <= jMaxScan; ++j) {
            for (int i = 1; i + 1 < nx; ++i) {
                for (int k = 1; k + 1 < nz; ++k) {
                    const size_t o = idx3(i, j, k);
                    if (softVals[o] > 0.f || compGrid[o] >= 0) continue;
                    const int32_t cid = int32_t(comps.size());
                    SliceComp sc{j, i, i, k, k, 0.0, 0.0, 0, false};
                    compGrid[o] = cid;
                    stack.clear();
                    stack.push_back({i, k});
                    while (!stack.empty()) {
                        auto [ci, ck] = stack.back();
                        stack.pop_back();
                        sc.minI = std::min(sc.minI, ci), sc.maxI = std::max(sc.maxI, ci);
                        sc.minK = std::min(sc.minK, ck), sc.maxK = std::max(sc.maxK, ck);
                        sc.sumX += glo.x + double(ci) * h;
                        sc.sumZ += glo.z + double(ck) * h;
                        ++sc.cnt;
                        const int di[4] = {-1, 1, 0, 0}, dk[4] = {0, 0, -1, 1};
                        for (int d = 0; d < 4; ++d) {
                            const int ni = ci + di[d], nk = ck + dk[d];
                            if (ni <= 0 || ni + 1 >= nx || nk <= 0 || nk + 1 >= nz) continue;
                            const size_t no = idx3(ni, j, nk);
                            if (softVals[no] <= 0.f && compGrid[no] < 0) {
                                compGrid[no] = cid;
                                stack.push_back({ni, nk});
                            }
                        }
                    }
                    const double cx = sc.sumX / double(std::max(1, sc.cnt));
                    const double spanX = double(sc.maxI - sc.minI + 1) * h;
                    const double spanZ = double(sc.maxK - sc.minK + 1) * h;
                    sc.lateral = (sc.cnt >= 4) && (std::abs(cx - bMidX) > 0.145 * bH) && (std::max(spanX, spanZ) < 0.16 * bH);
                    comps.push_back(sc);
                }
            }
        }
        // Group adjacent lateral slice components vertically into 3D hanging limbs
        std::vector<int32_t> par(comps.size());
        for (size_t c = 0; c < comps.size(); ++c) par[c] = int32_t(c);
        auto findC = [&](int32_t a) {
            while (par[size_t(a)] != a) a = par[size_t(a)] = par[size_t(par[size_t(a)])];
            return a;
        };
        for (int j = jMinScan + 1; j <= jMaxScan; ++j)
            for (int i = 1; i + 1 < nx; ++i)
                for (int k = 1; k + 1 < nz; ++k) {
                    const int32_t a = compGrid[idx3(i, j, k)];
                    const int32_t b = compGrid[idx3(i, j - 1, k)];
                    if (a >= 0 && b >= 0 && comps[size_t(a)].lateral && comps[size_t(b)].lateral) {
                        const int32_t ra = findC(a), rb = findC(b);
                        if (ra != rb) par[size_t(ra)] = rb;
                    }
                }
        struct LimbBox {
            double yLo{1e30}, yHi{-1e30}, xLo{1e30}, xHi{-1e30}, zLo{1e30}, zHi{-1e30};
            int slices{0};
        };
        std::unordered_map<int32_t, LimbBox> limbs;
        for (size_t c = 0; c < comps.size(); ++c) {
            if (!comps[c].lateral) continue;
            const int32_t r = findC(int32_t(c));
            LimbBox& lb = limbs[r];
            const double y = glo.y + double(comps[c].j) * h;
            lb.yLo = std::min(lb.yLo, y), lb.yHi = std::max(lb.yHi, y);
            ++lb.slices;
        }
        std::vector<LimbBox> distalHands;
        for (const auto& [r, lb] : limbs) {
            if (lb.yLo <= bLoY + 0.28 * bH || (lb.yHi - lb.yLo) < 0.08 * bH) continue;
            LimbBox hb;
            hb.yLo = lb.yLo;
            hb.yHi = lb.yLo + 0.110 * bH;
            for (size_t c = 0; c < comps.size(); ++c) {
                if (!comps[c].lateral || findC(int32_t(c)) != r) continue;
                const double y = glo.y + double(comps[c].j) * h;
                if (y > hb.yHi + 0.015) continue;
                hb.xLo = std::min(hb.xLo, glo.x + double(comps[c].minI) * h);
                hb.xHi = std::max(hb.xHi, glo.x + double(comps[c].maxI) * h);
                hb.zLo = std::min(hb.zLo, glo.z + double(comps[c].minK) * h);
                hb.zHi = std::max(hb.zHi, glo.z + double(comps[c].maxK) * h);
            }
            if (hb.xLo < hb.xHi && hb.zLo < hb.zHi) distalHands.push_back(hb);

            // Fallback dorsal separation groove ONLY when no traced `views.json["plates"]` shell already defines the
            // overhanging carapace perimeter and torso undercut.
            if (plates.empty()) {
            const int jSep = std::clamp(int(std::lround((lb.yHi - glo.y) / h)), jMinScan, jMaxScan);
            const int jBandLo = std::max(jMinScan, jSep - std::max(4, int(std::lround(0.14 / h))));
            const int jBandHi = std::max(jBandLo, jSep - std::max(1, int(std::lround(0.03 / h))));
            double armSumX = 0.0, armInX = 1e30;
            int armCnt = 0;
            std::vector<double> sliceBackZ;
            for (size_t c = 0; c < comps.size(); ++c) {
                if (!comps[c].lateral || findC(int32_t(c)) != r) continue;
                if (comps[c].j < jBandLo || comps[c].j > jBandHi) continue;
                armSumX += comps[c].sumX;
                armCnt += comps[c].cnt;
                sliceBackZ.push_back(glo.z + double(comps[c].minK) * h);
            }
            if (armCnt > 0 && !sliceBackZ.empty()) {
                std::sort(sliceBackZ.begin(), sliceBackZ.end());
                const double armBackZ = sliceBackZ[sliceBackZ.size() / 2];
                const double sgn = (armSumX / double(armCnt) >= bMidX) ? 1.0 : -1.0;
                for (size_t c = 0; c < comps.size(); ++c) {
                    if (!comps[c].lateral || findC(int32_t(c)) != r) continue;
                    if (comps[c].j < jBandLo || comps[c].j > jBandHi) continue;
                    const double xi = (sgn > 0.0) ? (glo.x + double(comps[c].minI) * h - bMidX)
                                                  : (bMidX - (glo.x + double(comps[c].maxI) * h));
                    armInX = std::min(armInX, xi);
                }
                double trunkBackZ = 1e30;
                std::vector<double> sliceTrunkX;
                for (int j = jBandLo; j <= jBandHi; ++j) {
                    double rowOutX = 0.0;
                    for (int i = 1; i + 1 < nx; ++i)
                        for (int k = 1; k + 1 < nz; ++k) {
                            const int32_t cid = compGrid[idx3(i, j, k)];
                            if (cid < 0 || comps[size_t(cid)].lateral) continue;
                            const double z = glo.z + double(k) * h;
                            trunkBackZ = std::min(trunkBackZ, z);
                            if (z >= armBackZ - 0.075 && z <= armBackZ + 0.035) {
                                const double xs = sgn * (glo.x + double(i) * h - bMidX);
                                rowOutX = std::max(rowOutX, xs);
                            }
                        }
                    if (rowOutX > 0.05 * bH) sliceTrunkX.push_back(rowOutX);
                }
                double trunkOutX = 0.0;
                if (!sliceTrunkX.empty()) {
                    std::sort(sliceTrunkX.begin(), sliceTrunkX.end());
                    trunkOutX = sliceTrunkX[(sliceTrunkX.size() * 75) / 100];
                }
                if (trunkBackZ < 1e20 && (armBackZ - trunkBackZ) > 0.075 * bH && trunkOutX > 0.08 * bH) {
                    DorsalGroove dg;
                    dg.sgn = sgn;
                    dg.bMidX = bMidX;
                    dg.ySep = lb.yHi - 0.04;
                    dg.yBot = lb.yHi - 0.068 * bH;
                    dg.yTop = lb.yHi + 0.055 * bH;
                    dg.zStart = armBackZ - 0.024;
                    dg.zDrift = -0.018;
                    dg.xIn = std::max(0.098 * bH, trunkOutX - 0.020);
                    dg.xOut = std::max(armInX + 0.12, trunkOutX + 0.16);
                    dg.rzBase = 0.024;
                    dorsalGrooves.push_back(dg);
                }
            }
            }
        }
        if (!plates.empty()) {
            parallelFor(size_t(nx), [&](size_t I) {
                const int i = int(I);
                const double x = glo.x + double(i) * h;
                for (int j = 0; j < ny; ++j) {
                    const double y = glo.y + double(j) * h;
                    for (int k = 0; k < nz; ++k) {
                        const size_t o = idx3(i, j, k);
                        double blk = 0.0;
                        (void)applyPlatesPt({x, y, glo.z + double(k) * h}, softVals[o], hardVals[o], &blk);
                        grooveBlock[o] = std::max(grooveBlock[o], float(blk));
                    }
                }
            });
        }
        if (!dorsalGrooves.empty()) {
            parallelFor(size_t(nx), [&](size_t I) {
                const int i = int(I);
                const double x = glo.x + double(i) * h;
                for (int j = 0; j < ny; ++j) {
                    const double y = glo.y + double(j) * h;
                    for (int k = 0; k < nz; ++k) {
                        const size_t o = idx3(i, j, k);
                        double blk = 0.0;
                        softVals[o] = float(applyDorsalGroovesPt({x, y, glo.z + double(k) * h}, softVals[o], hardVals[o], &blk));
                        grooveBlock[o] = float(blk);
                    }
                }
            });
            J grRep = J::array();
            for (const DorsalGroove& dg : dorsalGrooves) {
                grRep.push_back({{"sgn", dg.sgn},
                                 {"y_sep", std::round(dg.ySep * 1000.0) / 1000.0},
                                 {"y_span", {std::round(dg.yBot * 1000.0) / 1000.0, std::round(dg.yTop * 1000.0) / 1000.0}},
                                 {"z_start", std::round(dg.zStart * 1000.0) / 1000.0},
                                 {"x_in", std::round(dg.xIn * 1000.0) / 1000.0}});
            }
            report["dorsal_shell_grooves"] = grRep;
        }
        if (!distalHands.empty()) {
            auto sstep = [](double e0, double e1, double x) {
                const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };
            parallelFor(size_t(nx), [&](size_t I) {
                const int i = int(I);
                const double x = glo.x + double(i) * h;
                for (int j = 0; j < ny; ++j) {
                    const double y = glo.y + double(j) * h;
                    for (int k = 0; k < nz; ++k) {
                        const double z = glo.z + double(k) * h;
                        float mw = 0.f;
                        for (const LimbBox& hb : distalHands) {
                            if (x < hb.xLo - 0.036 || x > hb.xHi + 0.036 || z < hb.zLo - 0.036 || z > hb.zHi + 0.036 ||
                                y < hb.yLo - 0.024 || y > hb.yHi + 0.008)
                                continue;
                            const double wy = sstep(hb.yLo - 0.024, hb.yLo - 0.008, y) * (1.0 - sstep(hb.yLo + 0.080 * bH, hb.yHi, y));
                            const double dx = std::max({0.0, hb.xLo - 0.022 - x, x - (hb.xHi + 0.022)});
                            const double dz = std::max({0.0, hb.zLo - 0.022 - z, z - (hb.zHi + 0.022)});
                            const double wr = 1.0 - sstep(0.0, 0.014, std::sqrt(dx * dx + dz * dz));
                            mw = std::max(mw, float(wy * wr));
                        }
                        handMask[idx3(i, j, k)] = mw;
                    }
                }
            });

            // Build cardinal orthographic silhouette panels from views.json so concave-pocket hand solidification
            // ONLY fills genuine interior visual-hull cavities (hollow palm scoop, thumb-base socket, knuckle craters)
            // and NEVER bridges open silhouette gaps between the thumb and fingers!
            struct CardSil {
                Panel pan;
                double ox, oy, ppm, c, s;
            };
            std::vector<CardSil> cardSils;
            for (const auto& vj : V.at("views")) {
                const double yawRad = (vj.value("yaw_deg", 0.0) - o.yawDeg) * kPi / 180.0;
                const double sy = std::sin(yawRad), cy = std::cos(yawRad);
                if (std::abs(2.0 * sy * cy) >= 0.25) continue; // cardinal ortho views only (0, +/-90, 180)
                const auto crop = vj.at("crop_px").get<std::array<int, 4>>();
                CardSil cs;
                cs.pan = figurePanel(sheet, crop);
                cs.ox = vj.at("origin_px")[0].get<double>() - double(crop[0]);
                cs.oy = vj.at("origin_px")[1].get<double>() - double(crop[1]);
                cs.ppm = vj.at("pixels_per_meter").get<double>();
                cs.c = cy, cs.s = sy;
                cardSils.push_back(std::move(cs));
            }
            auto inAllCardSils = [&](double x, double y, double z) -> bool {
                for (const CardSil& cs : cardSils) {
                    // Lateral profile views only constrain their photographed hemisphere (avoid clipping asymmetric far limbs).
                    if (std::abs(cs.s) >= 0.90 && (x - bMidX) * cs.s < 0.0) continue;
                    const int px = int(std::lround(cs.ox + (x * cs.c - z * cs.s) * cs.ppm));
                    const int py = int(std::lround(cs.oy - y * cs.ppm));
                    if (px < 1 || py < 1 || px + 1 >= cs.pan.w || py + 1 >= cs.pan.h) return false;
                    // Require opaque interior pixel (1-px margin preserves crisp open thumb-to-finger silhouette!)
                    const size_t W = size_t(cs.pan.w);
                    const size_t k = size_t(py) * W + size_t(px);
                    if (cs.pan.rgba[k * 4 + 3] <= 128 || cs.pan.rgba[(k - 1) * 4 + 3] <= 128 || cs.pan.rgba[(k + 1) * 4 + 3] <= 128 ||
                        cs.pan.rgba[(k - W) * 4 + 3] <= 128 || cs.pan.rgba[(k + W) * 4 + 3] <= 128)
                        return false;
                }
                return true;
            };
            std::vector<uint8_t> inSilGrid(softVals.size(), 0);
            parallelFor(size_t(nx), [&](size_t I) {
                const int i = int(I);
                const double x = glo.x + double(i) * h;
                for (int j = 0; j < ny; ++j) {
                    const double y = glo.y + double(j) * h;
                    for (int k = 0; k < nz; ++k) {
                        const size_t o = idx3(i, j, k);
                        if (handMask[o] <= 0.005f) continue;
                        inSilGrid[o] = inAllCardSils(x, y, glo.z + double(k) * h) ? 1 : 0;
                    }
                }
            });

            const std::vector<float> origHandSdf = softVals;
            std::vector<float> closedH = softVals;
            for (size_t o = 0; o < closedH.size(); ++o)
                if (handMask[o] > 0.005f) closedH[o] -= 0.0085f;
            for (int it = 0; it < 9; ++it) {
                std::vector<float> nxt = closedH;
                parallelFor(size_t(nx - 2), [&](size_t I) {
                    const int i = int(I) + 1;
                    for (int j = 1; j + 1 < ny; ++j)
                        for (int k = 1; k + 1 < nz; ++k) {
                            const size_t o = idx3(i, j, k);
                            if (handMask[o] <= 0.005f || std::abs(closedH[o]) > 0.042f) continue;
                            const float avg = (closedH[idx3(i - 1, j, k)] + closedH[idx3(i + 1, j, k)] + closedH[idx3(i, j - 1, k)] +
                                               closedH[idx3(i, j + 1, k)] + closedH[idx3(i, j, k - 1)] + closedH[idx3(i, j, k + 1)]) *
                                              (1.f / 6.f);
                            nxt[o] = closedH[o] + 0.44f * (avg - closedH[o]);
                        }
                });
                closedH.swap(nxt);
            }
            parallelFor(softVals.size(), [&](size_t o) {
                const float wm = handMask[o];
                if (wm <= 0.005f || !inSilGrid[o]) return; // NEVER fill open silhouette gaps (thumb-to-finger opening!)
                if (origHandSdf[o] > 0.0020f) return;      // NEVER bridge true air valleys between separate fingers!
                const float cVal = closedH[o] + 0.0074f;   // plump cylindrical finger fillet strictly without fusing fingers
                const float filled = std::min(softVals[o], cVal);
                softVals[o] = softVals[o] + wm * (filled - softVals[o]);
            });
            // Smooth silhouette- & air-gap-guarded Taubin fairing inside distal hand volume to round pinched fingers
            const float hSteps[2] = {+0.42f, -0.44f};
            for (int it = 0; it < 10; ++it) {
                for (float lam : hSteps) {
                    std::vector<float> nxt = softVals;
                    parallelFor(size_t(nx - 2), [&](size_t I) {
                        const int i = int(I) + 1;
                        for (int j = 1; j + 1 < ny; ++j)
                            for (int k = 1; k + 1 < nz; ++k) {
                                const size_t o = idx3(i, j, k);
                                const float wm = handMask[o];
                                if (wm <= 0.005f || std::abs(softVals[o]) > 0.028f) continue;
                                const float avg = (softVals[idx3(i - 1, j, k)] + softVals[idx3(i + 1, j, k)] + softVals[idx3(i, j - 1, k)] +
                                                   softVals[idx3(i, j + 1, k)] + softVals[idx3(i, j, k - 1)] + softVals[idx3(i, j, k + 1)]) *
                                                  (1.f / 6.f);
                                float cand = softVals[o] + (lam * wm) * (avg - softVals[o]);
                                if ((!inSilGrid[o] || origHandSdf[o] > 0.0020f) && softVals[o] > 0.f)
                                    cand = std::max(cand, origHandSdf[o] * 0.85f);
                                nxt[o] = cand;
                            }
                    });
                    softVals.swap(nxt);
                }
            }
            // Only keep handMask active inside silhouette-verified voxels so fine-level refinement preserves open thumb gap!
            for (size_t o = 0; o < handMask.size(); ++o)
                if (!inSilGrid[o]) handMask[o] = 0.f;
            report["distal_hands_solidified"] = distalHands.size();
        }
    }

    // Thickness-gated morphological SDF closing (+3.2 mm dilate -> smooth -> -3.2 mm erode):
    // seals grazing micro-pinholes & prop junctions on the torso/garments while skipping thin extremities
    // (fingers/thumbs with local core depth < 14 mm far from rigid props) so adjacent fingers never web together!
    {
        const std::vector<float> origSoft = softVals;
        // Separable 3-pass O(N) minimum filter (+/-3 coarse voxels = +/-18 mm) measures local interior core thickness.
        std::vector<float> minA(softVals.size()), minB(softVals.size()), coreMin(softVals.size());
        const int nx = dims[0], ny = dims[1], nz = dims[2];
        auto idx3 = [&](int i, int j, int k) { return (size_t(i) * size_t(ny) + size_t(j)) * size_t(nz) + size_t(k); };
        parallelFor(size_t(nx), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < ny; ++j)
                for (int k = 0; k < nz; ++k) {
                    float mv = 1e9f;
                    for (int d = -3; d <= 3; ++d) mv = std::min(mv, origSoft[idx3(i, j, std::clamp(k + d, 0, nz - 1))]);
                    minA[idx3(i, j, k)] = mv;
                }
        });
        parallelFor(size_t(nx), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < ny; ++j)
                for (int k = 0; k < nz; ++k) {
                    float mv = 1e9f;
                    for (int d = -3; d <= 3; ++d) mv = std::min(mv, minA[idx3(i, std::clamp(j + d, 0, ny - 1), k)]);
                    minB[idx3(i, j, k)] = mv;
                }
        });
        parallelFor(size_t(nx), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < ny; ++j)
                for (int k = 0; k < nz; ++k) {
                    float mv = 1e9f;
                    for (int d = -3; d <= 3; ++d) mv = std::min(mv, minB[idx3(std::clamp(i + d, 0, nx - 1), j, k)]);
                    coreMin[idx3(i, j, k)] = mv;
                }
        });
        for (float& sv : softVals) sv -= 0.0032f;
        taubinSmooth3D(softVals, dims, 0.026f, 5);
        for (float& sv : softVals) sv += 0.0032f;
        parallelFor(softVals.size(), [&](size_t o) {
            float wClose = 0.f;
            if (hardVals[o] < 0.018f) {
                wClose = 1.f;
            } else {
                const float t = std::clamp((-coreMin[o] - 0.010f) / 0.008f, 0.f, 1.f);
                wClose = t * t * (3.f - 2.f * t);
            }
            wClose *= (1.f - handMask[o]) * (1.f - grooveBlock[o]); // keep solidified hands & carved arm-shell separation grooves crisp!
            softVals[o] = origSoft[o] + wClose * (softVals[o] - origSoft[o]);
        });
    }

    size_t queried = softVals.size();
    for (int lev = 0; lev < levels; ++lev) {
        const std::array<int, 3> nd{2 * dims[0] - 1, 2 * dims[1] - 1, 2 * dims[2] - 1};
        auto cidx = [&](int i, int j, int k) { return (size_t(i) * size_t(dims[1]) + size_t(j)) * size_t(dims[2]) + size_t(k); };
        auto fidx = [&](int i, int j, int k) { return (size_t(i) * size_t(nd[1]) + size_t(j)) * size_t(nd[2]) + size_t(k); };
        std::vector<float> upSoft(size_t(nd[0]) * size_t(nd[1]) * size_t(nd[2]));
        std::vector<float> upHard(size_t(nd[0]) * size_t(nd[1]) * size_t(nd[2]));
        std::vector<float> upHand(size_t(nd[0]) * size_t(nd[1]) * size_t(nd[2]));
        parallelFor(size_t(nd[0]), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < nd[1]; ++j)
                for (int k = 0; k < nd[2]; ++k) {
                    const int a0 = i / 2, b0 = j / 2, c0 = k / 2;
                    const int a1 = std::min(a0 + (i & 1), dims[0] - 1), b1 = std::min(b0 + (j & 1), dims[1] - 1), c1 = std::min(c0 + (k & 1), dims[2] - 1);
                    const size_t o = fidx(i, j, k);
                    upSoft[o] = 0.125f * (softVals[cidx(a0, b0, c0)] + softVals[cidx(a1, b0, c0)] + softVals[cidx(a0, b1, c0)] + softVals[cidx(a1, b1, c0)] +
                                          softVals[cidx(a0, b0, c1)] + softVals[cidx(a1, b0, c1)] + softVals[cidx(a0, b1, c1)] + softVals[cidx(a1, b1, c1)]);
                    upHard[o] = 0.125f * (hardVals[cidx(a0, b0, c0)] + hardVals[cidx(a1, b0, c0)] + hardVals[cidx(a0, b1, c0)] + hardVals[cidx(a1, b1, c0)] +
                                          hardVals[cidx(a0, b0, c1)] + hardVals[cidx(a1, b0, c1)] + hardVals[cidx(a0, b1, c1)] + hardVals[cidx(a1, b1, c1)]);
                    upHand[o] = 0.125f * (handMask[cidx(a0, b0, c0)] + handMask[cidx(a1, b0, c0)] + handMask[cidx(a0, b1, c0)] + handMask[cidx(a1, b1, c0)] +
                                          handMask[cidx(a0, b0, c1)] + handMask[cidx(a1, b0, c1)] + handMask[cidx(a0, b1, c1)] + handMask[cidx(a1, b1, c1)]);
                }
        });

        const float nearBand = float(2.8 * h);
        std::vector<uint8_t> near(softVals.size(), 0);
        parallelFor(size_t(dims[0]), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k) {
                    const size_t at = cidx(i, j, k);
                    const float tot = float(smin(softVals[at], hardVals[at], 0.0018));
                    bool nr = std::abs(tot) < nearBand || std::abs(hardVals[at]) < nearBand;
                    for (int a = -1; a <= 1 && !nr; ++a)
                        for (int b = -1; b <= 1 && !nr; ++b)
                            for (int c = -1; c <= 1 && !nr; ++c) {
                                const int x = i + a, y = j + b, z = k + c;
                                if (x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2]) continue;
                                const size_t nb = cidx(x, y, z);
                                const float nbTot = float(smin(softVals[nb], hardVals[nb], 0.0018));
                                nr = (nbTot > 0.f) != (tot > 0.f);
                            }
                    near[at] = nr ? 1 : 0;
                }
        });

        h *= 0.5;
        std::vector<uint8_t> want(upSoft.size(), 0);
        for (int i = 0; i < dims[0]; ++i)
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k)
                    if (near[cidx(i, j, k)])
                        for (int a = -1; a <= 1; ++a)
                            for (int b = -1; b <= 1; ++b)
                                for (int c = -1; c <= 1; ++c) {
                                    const int x = 2 * i + a, y = 2 * j + b, z = 2 * k + c;
                                    if (x >= 0 && y >= 0 && z >= 0 && x < nd[0] && y < nd[1] && z < nd[2]) want[fidx(x, y, z)] = 1;
                                }

        std::vector<size_t> ids;
        std::vector<float> pts;
        const double evalBand = std::max(0.012, 3.5 * h);
        auto flushBatch = [&]() {
            if (ids.empty()) return;
            std::vector<float> bs, bh;
            evalDualBatch(pts, evalBand, bs, bh);
            for (size_t q = 0; q < ids.size(); ++q) {
                const size_t id = ids[q];
                const float baseBlend = (lev == 0) ? 0.50f : 0.45f;
                const float hm = upHand[id];
                const float blend = baseBlend * (1.f - 0.78f * hm);
                // Inside solidified distal hands, never allow raw BVH evaluation to re-dig a closed palm bowl or knuckle crater!
                const float targetS = (hm > 0.05f) ? (bs[q] + hm * (std::min(bs[q], upSoft[id]) - bs[q])) : bs[q];
                upSoft[id] = (1.0f - blend) * upSoft[id] + blend * targetS;
                upHard[id] = bh[q];
            }
            queried += ids.size();
            ids.clear(), pts.clear();
        };
        for (int i = 0; i < nd[0]; ++i) {
            for (int j = 0; j < nd[1]; ++j)
                for (int k = 0; k < nd[2]; ++k) {
                    const size_t id = fidx(i, j, k);
                    if (!want[id]) continue;
                    ids.push_back(id);
                    pts.push_back(float(glo.x + i * h)), pts.push_back(float(glo.y + j * h)), pts.push_back(float(glo.z + k * h));
                }
            if (ids.size() > 3'000'000) flushBatch();
        }
        flushBatch();
        softVals = std::move(upSoft);
        hardVals = std::move(upHard);
        handMask = std::move(upHand);
        dims = nd;
        taubinSmooth3D(softVals, dims, (lev == 0) ? 0.014f : 0.008f, (lev == 0) ? 3 : 2);
        // Extra fine-level hand/finger fairing strictly inside silhouette-verified handMask so fingers stay
        // plump, rounded, and silky-smooth at full 1.5 mm resolution without dulling any torso/prop details!
        {
            const float fSteps[2] = {+0.44f, -0.46f};
            const float fBand = (lev == 0) ? 0.018f : 0.010f;
            const int fnx = dims[0], fny = dims[1], fnz = dims[2];
            auto fi3 = [&](int i, int j, int k) { return (size_t(i) * size_t(fny) + size_t(j)) * size_t(fnz) + size_t(k); };
            std::vector<float> fnxt(softVals.size());
            for (int it = 0; it < 5; ++it) {
                for (float lam : fSteps) {
                    fnxt = softVals;
                    parallelFor(size_t(fnx - 2), [&](size_t I) {
                        const int i = int(I) + 1;
                        for (int j = 1; j + 1 < fny; ++j)
                            for (int k = 1; k + 1 < fnz; ++k) {
                                const size_t o = fi3(i, j, k);
                                const float wm = handMask[o];
                                if (wm <= 0.05f || std::abs(softVals[o]) > fBand) continue;
                                const float avg = (softVals[fi3(i - 1, j, k)] + softVals[fi3(i + 1, j, k)] + softVals[fi3(i, j - 1, k)] +
                                                   softVals[fi3(i, j + 1, k)] + softVals[fi3(i, j, k - 1)] + softVals[fi3(i, j, k + 1)]) *
                                                  (1.f / 6.f);
                                fnxt[o] = softVals[o] + (lam * wm) * (avg - softVals[o]);
                            }
                    });
                    softVals.swap(fnxt);
                }
            }
        }
    }

    std::vector<float> vals(softVals.size());
    parallelFor(vals.size(), [&](size_t i) { vals[i] = float(smin(softVals[i], hardVals[i], 0.0018)); });
    softVals = {};
    hardVals = {};
    handMask = {};
    report["field_ms"] = ms(tField), report["grid"] = dims, report["sdf_queries"] = queried, report["mode"] = "guide-solid";

    const auto tMesh = clk::now();
    blender::SampledField F;
    F.lo = glo, F.h = h, F.n[0] = dims[0], F.n[1] = dims[1], F.n[2] = dims[2];
    F.v = std::move(vals);
    ForgeMesh mesh = blender::sampledFieldToManifoldMesh(F, {}, "shape");
    F.v = {};
    if (std::abs(o.yawDeg) > 1e-9) {
        const double ucy = std::cos(-o.yawDeg * kPi / 180.0), usy = std::sin(-o.yawDeg * kPi / 180.0);
        for (Vec3& p : mesh.positions) p = {ucy * p.x + usy * p.z, p.y, -usy * p.x + ucy * p.z};
    }
    report["specks"] = removeInteriorVoidsAndSmallPieces(mesh, o.minPieceFaces);
    report["mesh_ms"] = ms(tMesh), report["triangles"] = mesh.numFaces(), report["total_ms"] = ms(t0);
    return mesh;
}

} // namespace

ForgeMesh tiledShape(const std::string& guideGlb, const std::string& viewsJson, const TiledShapeOptions& o, J& report) {
    const std::string wlow = lower(o.weightsDir);
    if (wlow == "none" || wlow == "off" || wlow == "guide" || wlow == "solid")
        return solidifyGuideScene(guideGlb, viewsJson, o, report);
    if (!available()) throw std::runtime_error("tiled-shape needs Forge's GPU inference engine; this build or machine has none");
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const auto t0 = clk::now();

    // 2. the drawing's views (default front and rear: each side of the figure is sculpted from the view that shows it)
    std::ifstream vf(viewsJson);
    if (!vf) throw std::invalid_argument("tiled-shape: cannot read " + viewsJson);
    const J V = J::parse(vf);
    const ReviewImage sheet = loadReviewImage((fs::path(viewsJson).parent_path() / V.at("image").get<std::string>()).string());
    struct ViewData {
        std::string name;
        Panel panel;
        double ox{}, oy{}, ppm{}, c{1}, s{0};
    };
    std::vector<ViewData> views;
    {
        std::string list = o.view;
        size_t pos = 0;
        while (pos <= list.size()) {
            const size_t comma = list.find(',', pos);
            const std::string nm = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            pos = comma == std::string::npos ? list.size() + 1 : comma + 1;
            if (nm.empty()) continue;
            const J* view = nullptr;
            for (const auto& v : V.at("views"))
                if (v.at("name") == nm) view = &v;
            if (!view) throw std::invalid_argument("tiled-shape: no view named '" + nm + "' in " + viewsJson);
            ViewData vd;
            vd.name = nm;
            const auto crop = (*view).at("crop_px").get<std::array<int, 4>>();
            vd.panel = figurePanel(sheet, crop);
            vd.ox = (*view).at("origin_px")[0].get<double>() - crop[0], vd.oy = (*view).at("origin_px")[1].get<double>() - crop[1];
            vd.ppm = (*view).at("pixels_per_meter").get<double>();
            const double yaw = (*view).value("yaw_deg", 0.0) * kPi / 180;
            vd.c = std::cos(yaw), vd.s = std::sin(yaw);
            views.push_back(std::move(vd));
        }
    }
    if (views.empty()) throw std::invalid_argument("tiled-shape: no views given");
    // 1. the guide's outer surface in TripoSG's frame, what each view sees, and the regions that need a closer look
    auto t = clk::now();
    std::vector<Vec3> viewDirs;
    for (const auto& vd : views) viewDirs.push_back({vd.s, 0.0, vd.c}); // toward each view's camera
    std::set<std::string> planProps; // the plan's props (views.json "props"): weapons, pouches...
    for (const auto& pr : V.value("props", J::array()))
        if (pr.contains("name")) planProps.insert(pr["name"].get<std::string>());
    blender::ForgeScene guideSc = blender::ForgeScene::loadGLB(guideGlb);
    if (o.calibrateProfile) calibrateGuideScene(guideSc, sheet, V, report);
    const Surface S = sampleOuterSurface(guideSc, o.surfacePoints, o.yawDeg, o.heightTsg, viewDirs, planProps);
    const double upm = S.scale;
    report["surface_points"] = S.pn.size() / 6, report["surface_ms"] = ms(t);

    auto toPx = [&](const ViewData& vd, const std::array<double, 3>& p) { // TripoSG frame -> that view's panel pixels
        const double gx = p[0] / upm + S.centre.x, gy = p[1] / upm + S.centre.y, gz = p[2] / upm + S.centre.z;
        return std::array<double, 2>{vd.ox + (gx * vd.c - gz * vd.s) * vd.ppm, vd.oy - gy * vd.ppm};
    };

    // 3. plan the tiles: bands of tileM overlapping by overlapM, split left/right where wider than splitWidthM
    const size_t np = S.pn.size() / 6;
    std::array<double, 3> lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (size_t i = 0; i < np; ++i)
        for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], double(S.pn[i * 6 + a])), hi[a] = std::max(hi[a], double(S.pn[i * 6 + a]));
    const double margin = 0.03 * upm, tile = o.tileM * upm, ov = o.overlapM * upm, H = hi[1] - lo[1];
    const int bands = std::max(1, int(std::ceil((H - ov) / (tile - ov))));
    const double bandH = (H + (bands - 1) * ov) / bands;
    // Band seams: each overlap blends two different sculpts, which can leave a step in a strap or belt. Each seam moves
    // up to 10 cm to where it crosses the least hard-part surface (straps, buckles, pouches, weapons) of the guide.
    std::vector<double> seam(size_t(std::max(0, bands - 1)));
    {
        std::vector<float> hardY;
        for (size_t i = 0; i < np; ++i)
            if (S.hard[i]) hardY.push_back(S.pn[i * 6 + 1]);
        std::sort(hardY.begin(), hardY.end());
        auto hardIn = [&](double a, double b) {
            return size_t(std::upper_bound(hardY.begin(), hardY.end(), float(b)) - std::lower_bound(hardY.begin(), hardY.end(), float(a)));
        };
        const double shift = 0.10 * upm;
        for (int b = 0; b + 1 < bands; ++b) {
            const double nominal = lo[1] + (b + 1) * (bandH - ov) + ov / 2; // middle of the nominal overlap
            double best = nominal;
            size_t bestN = SIZE_MAX;
            for (int k = -20; k <= 20; ++k) {
                const double c = nominal + shift * k / 20.0;
                const size_t n = hardIn(c - ov / 2, c + ov / 2) * 100 + size_t(std::abs(k)); // ties: stay near nominal
                if (n < bestN) bestN = n, best = c;
            }
            seam[size_t(b)] = best;
        }
        J seams = J::array();
        for (double c : seam) seams.push_back(c / upm + S.centre.y);
        report["band_seams_m"] = seams;
    }
    std::vector<Tile> tiles;
    for (int b = 0; b < bands; ++b) {
        const double ylo = b == 0 ? lo[1] : seam[size_t(b - 1)] - ov / 2, yhi = b == bands - 1 ? hi[1] : seam[size_t(b)] + ov / 2;
        double bx0 = 1e30, bx1 = -1e30;
        size_t inBand = 0;
        for (size_t i = 0; i < np; ++i)
            if (S.pn[i * 6 + 1] >= ylo && S.pn[i * 6 + 1] <= yhi) ++inBand, bx0 = std::min(bx0, double(S.pn[i * 6])), bx1 = std::max(bx1, double(S.pn[i * 6]));
        if (inBand < 500) continue;
        struct Part {
            double x0, x1;
            bool openL, openR;
        };
        std::vector<Part> parts{{bx0, bx1, true, true}};
        if (bx1 - bx0 > o.splitWidthM * upm) {
            const double mid = 0.5 * (bx0 + bx1);
            parts = {{bx0, mid + ov / 2, true, false}, {mid - ov / 2, bx1, false, true}};
        }
        for (const Part& pt : parts) {
            double z0 = 1e30, z1 = -1e30;
            size_t cnt = 0;
            for (size_t i = 0; i < np; ++i) {
                const float* q = &S.pn[i * 6];
                if (q[1] >= ylo && q[1] <= yhi && q[0] >= pt.x0 && q[0] <= pt.x1) ++cnt, z0 = std::min(z0, double(q[2])), z1 = std::max(z1, double(q[2]));
            }
            if (cnt < 500) continue;
            Tile T;
            T.lo = {pt.x0 - (pt.openL ? margin : 0), ylo - (b == 0 ? margin : 0), z0 - margin};
            T.hi = {pt.x1 + (pt.openR ? margin : 0), yhi + (b == bands - 1 ? margin : 0), z1 + margin};
            double ext = 0;
            for (int a = 0; a < 3; ++a) T.centre[a] = (T.lo[a] + T.hi[a]) / 2, ext = std::max(ext, T.hi[a] - T.lo[a]);
            T.k = 1.9 / ext;
            T.ramp = {ov, ov, 0.0};
            T.open = {{{pt.openL, pt.openR}, {b == 0, b == bands - 1}, {true, true}}};
            char nm[16];
            std::snprintf(nm, sizeof(nm), "tile%02d", int(tiles.size()));
            T.name = nm;
            for (size_t i = 0; i < np; ++i) {
                const float* q = &S.pn[i * 6];
                bool in = true;
                for (int a = 0; a < 3; ++a) in = in && q[a] >= T.lo[a] && q[a] <= T.hi[a];
                if (!in) continue;
                for (int a = 0; a < 3; ++a) T.pn.push_back(float((q[a] - T.centre[a]) * T.k));
                for (int a = 3; a < 6; ++a) T.pn.push_back(q[a]);
            }
            tiles.push_back(std::move(T));
        }
    }
    if (tiles.empty()) throw std::runtime_error("tiled-shape: no tiles (guide too small?)");
    {   // one copy of every region per view, turned to face that view's camera
        std::vector<Tile> all;
        for (size_t vi = 0; vi < views.size(); ++vi)
            for (const Tile& g : tiles) {
                const ViewData& vd = views[vi];
                Tile T = g;
                T.view = int(vi), T.cosY = vd.c, T.sinY = vd.s, T.facing = {vd.s, 0.0, vd.c}, T.groupViews = int(views.size());
                T.name = g.name + "-" + vd.name;
                for (size_t i = 0; i < T.pn.size(); i += 6)
                    for (int part = 0; part < 2; ++part) {
                        float* q = &T.pn[i + size_t(part) * 3];
                        const double x = q[0], z = q[2];
                        q[0] = float(vd.c * x - vd.s * z), q[2] = float(vd.s * x + vd.c * z);
                    }
                double px0 = 1e30, px1 = -1e30, py0 = 1e30, py1 = -1e30;
                for (int c = 0; c < 8; ++c) {
                    const auto pp = toPx(vd, {c & 1 ? T.hi[0] : T.lo[0], c & 2 ? T.hi[1] : T.lo[1], c & 4 ? T.hi[2] : T.lo[2]});
                    px0 = std::min(px0, pp[0]), px1 = std::max(px1, pp[0]), py0 = std::min(py0, pp[1]), py1 = std::max(py1, pp[1]);
                }
                T.cropPx = {std::max(0, int(px0)), std::max(0, int(py0)), std::min(vd.panel.w, int(px1) + 1), std::min(vd.panel.h, int(py1) + 1)};
                all.push_back(std::move(T));
            }
        tiles = std::move(all);
    }
    // detail regions: hands and long props, each sculpted only by the views that see it
    J detailReport = J::array();
    if (o.detail) {
        for (const DetailBox& d : S.details) {
            Tile T;
            T.kind = d.kind;
            T.name = d.kind + "-" + d.name;
            // the box grows by its fade width on every side, so the full-weight zone covers the whole feature (measured: a
            // fade across the nose left a spike)
            const double pad = 0.03 * upm;
            const double dl0[3] = {(d.lo.x - S.centre.x) * upm - pad, (d.lo.y - S.centre.y) * upm - pad, (d.lo.z - S.centre.z) * upm - pad};
            const double dh0[3] = {(d.hi.x - S.centre.x) * upm + pad, (d.hi.y - S.centre.y) * upm + pad, (d.hi.z - S.centre.z) * upm + pad};
            double ext = 0;
            for (int a = 0; a < 3; ++a) {
                T.ramp[a] = std::max(0.015 * upm, 0.2 * (dh0[a] - dl0[a]));
                T.lo[a] = dl0[a] - T.ramp[a], T.hi[a] = dh0[a] + T.ramp[a], T.centre[a] = (T.lo[a] + T.hi[a]) / 2;
                ext = std::max(ext, T.hi[a] - T.lo[a]);
                T.open[a] = {false, false};
            }
            // a weapon keeps the guide's measured shape (one drawing has no depth: rear-only weapons came out flat) and
            // only gains surface detail; hands and the head are re-sculpted like the bands
            T.strength = (d.kind == "prop" || d.kind == "fitting") ? o.propStrength : o.strength;
            T.k = 1.9 / ext;
            T.boost = o.detailBoost;
            std::vector<size_t> inside;
            std::vector<size_t> seen(views.size(), 0);
            for (size_t i = 0; i < np; ++i) {
                const float* q = &S.pn[i * 6];
                bool in = true;
                for (int a = 0; a < 3; ++a) in = in && q[a] >= T.lo[a] && q[a] <= T.hi[a];
                if (!in) continue;
                inside.push_back(i);
                for (size_t v = 0; v < views.size(); ++v) seen[v] += (S.vis[i] >> v) & 1u;
            }
            if (inside.size() < 300) continue;
            const size_t most = *std::max_element(seen.begin(), seen.end());
            std::vector<size_t> use;
            if (d.kind == "head" || d.kind == "limb") { // face/front wraps from front, hood/rear wraps from rear
                for (size_t v = 0; v < views.size(); ++v)
                    if (seen[v] >= std::max<size_t>(size_t(0.15 * double(inside.size())), most / 2) && seen[v] > 0) use.push_back(v);
            } else { // one view only: two different sculpts of a hand blend into ghost fingers
                use.push_back(size_t(std::max_element(seen.begin(), seen.end()) - seen.begin()));
            }
            J dr = {{"name", T.name}, {"points", inside.size()}, {"views", J::array()}};
            for (size_t v : use) {
                const ViewData& vd = views[v];
                Tile C = T;
                C.view = int(v), C.cosY = vd.c, C.sinY = vd.s, C.facing = {vd.s, 0.0, vd.c}, C.groupViews = int(use.size());
                C.name = T.name + "-" + vd.name;
                for (size_t i : inside) {
                    const float* q = &S.pn[i * 6];
                    const double x = (q[0] - T.centre[0]) * T.k, y = (q[1] - T.centre[1]) * T.k, z = (q[2] - T.centre[2]) * T.k;
                    C.pn.push_back(float(vd.c * x - vd.s * z)), C.pn.push_back(float(y)), C.pn.push_back(float(vd.s * x + vd.c * z));
                    C.pn.push_back(float(vd.c * q[3] - vd.s * q[5])), C.pn.push_back(q[4]), C.pn.push_back(float(vd.s * q[3] + vd.c * q[5]));
                }
                double px0 = 1e30, px1 = -1e30, py0 = 1e30, py1 = -1e30;
                for (int c = 0; c < 8; ++c) {
                    const auto pp = toPx(vd, {c & 1 ? C.hi[0] : C.lo[0], c & 2 ? C.hi[1] : C.lo[1], c & 4 ? C.hi[2] : C.lo[2]});
                    px0 = std::min(px0, pp[0]), px1 = std::max(px1, pp[0]), py0 = std::min(py0, pp[1]), py1 = std::max(py1, pp[1]);
                }
                C.cropPx = {std::max(0, int(px0)), std::max(0, int(py0)), std::min(vd.panel.w, int(px1) + 1), std::min(vd.panel.h, int(py1) + 1)};
                dr["views"].push_back(vd.name);
                tiles.push_back(std::move(C));
            }
            detailReport.push_back(dr);
        }
    }
    report["detail_regions"] = detailReport;
    const double faceRamp = 0.06 * upm; // front and rear passes cross-fade over 6 cm of depth (longer fades blend two sculpts into ghosts)

    // 4. per tile: camera-locked crop -> DINOv2; guide surface -> encoder; SDEdit from the guide at `strength`
    t = clk::now();
    const std::string dir = o.weightsDir;
    std::vector<std::vector<float>> tokens(tiles.size()), latents(tiles.size());
    std::vector<int> tokenCounts(tiles.size(), 257);
    std::vector<uint8_t> cachedTile(tiles.size(), 0);
    auto tileCachePath = [&](size_t i) -> std::string {
        if (o.latentCacheDir.empty()) return std::string();
        uint64_t hsh = 1469598103934665603ULL;
        auto mixBytes = [&](const void* p, size_t nb) {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t q = 0; q < nb; ++q) hsh = (hsh ^ b[q]) * 1099511628211ULL;
        };
        const double effStr = tiles[i].strength >= 0 ? tiles[i].strength : o.strength;
        mixBytes(tiles[i].name.data(), tiles[i].name.size());
        mixBytes(&o.seed, sizeof(o.seed));
        mixBytes(&o.steps, sizeof(o.steps));
        mixBytes(&o.guidance, sizeof(o.guidance));
        mixBytes(&effStr, sizeof(effStr));
        mixBytes(&tiles[i].k, sizeof(tiles[i].k));
        mixBytes(tiles[i].centre.data(), sizeof(tiles[i].centre));
        const size_t npts = tiles[i].pn.size();
        mixBytes(&npts, sizeof(npts));
        std::string safe = tiles[i].name;
        for (char& ch : safe)
            if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_') ch = '_';
        char hex[20];
        std::snprintf(hex, sizeof(hex), "_%016llx", static_cast<unsigned long long>(hsh));
        return (fs::path(o.latentCacheDir) / (safe + hex + ".lat")).string();
    };
    size_t cacheHits = 0;
    if (!o.latentCacheDir.empty()) {
        fs::create_directories(o.latentCacheDir);
        for (size_t i = 0; i < tiles.size(); ++i) {
            const std::string cp = tileCachePath(i);
            std::ifstream in(cp, std::ios::binary);
            if (!in) continue;
            in.seekg(0, std::ios::end);
            const std::streamoff sz = in.tellg();
            if (sz != std::streamoff(2048 * 64 * sizeof(float))) continue;
            in.seekg(0, std::ios::beg);
            latents[i].resize(2048 * 64);
            in.read(reinterpret_cast<char*>(latents[i].data()), sz);
            if (in) cachedTile[i] = 1, ++cacheHits;
        }
    }
    const bool anyUncached = cacheHits < tiles.size();
    if (anyUncached) {
        DinoV2Encoder enc(dir + "/image_encoder_dinov2/model.safetensors");
        for (size_t i = 0; i < tiles.size(); ++i) {
            if (cachedTile[i]) continue;
            Panel crop = views[size_t(tiles[i].view)].panel;
            const auto& r = tiles[i].cropPx;
            for (int y = 0; y < crop.h; ++y)
                for (int x = 0; x < crop.w; ++x)
                    if (x < r[0] || x >= r[2] || y < r[1] || y >= r[3]) crop.rgba[(size_t(y) * crop.w + x) * 4 + 3] = 0;
            int side = 0;
            const std::vector<uint8_t> img = prepareShapeImage(crop.rgba, crop.w, crop.h, side);
            tokens[i] = enc.encode(img, side, int(img.size() / 3 / size_t(side)), tokenCounts[i]);
        }
    }
    report["image_encoder_ms"] = ms(t);
    if (!o.latentCacheDir.empty()) report["latent_cache_hits"] = cacheHits;
    t = clk::now();
    if (anyUncached) {
        TripoSGEncoder enc(dir + "/vae/diffusion_pytorch_model.safetensors");
        for (size_t i = 0; i < tiles.size(); ++i) {
            if (cachedTile[i]) continue;
            latents[i] = enc.encode(tiles[i].pn, TripoSGEncoder::sampleQueries(tiles[i].pn, 2048, o.seed + i));
        }
    }
    report["shape_encoder_ms"] = ms(t);
    t = clk::now();
    auto startFor = [&](double strength, double& sigmaOut) {
        int st = 0;
        sigmaOut = 1;
        for (int i = 0; i < o.steps; ++i) {
            const double s = 1.0 - double(i) / o.steps;
            if (std::abs(s - strength) < std::abs(sigmaOut - strength) || i == 0) sigmaOut = s, st = i;
        }
        return st;
    };
    double sigma = 1;
    const int startStep = startFor(o.strength, sigma);
    if (anyUncached) {
        TripoSGFlow flow(dir + "/transformer/diffusion_pytorch_model.safetensors");
        for (size_t i = 0; i < tiles.size(); ++i) {
            if (cachedTile[i]) continue;
            std::mt19937_64 rng(o.seed * 1000003 + i);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            double sg = 1;
            const int st = startFor(tiles[i].strength >= 0 ? tiles[i].strength : o.strength, sg);
            std::vector<float> start(latents[i].size());
            for (size_t j = 0; j < start.size(); ++j) start[j] = float((1 - sg) * latents[i][j] + sg * nd(rng));
            latents[i] = flow.sample(start, tokens[i], tokenCounts[i], o.steps, o.guidance, st);
            const std::string cp = tileCachePath(i);
            if (!cp.empty()) {
                const std::string tmpCp = cp + ".tmp";
                std::ofstream out(tmpCp, std::ios::binary);
                out.write(reinterpret_cast<const char*>(latents[i].data()), std::streamsize(latents[i].size() * sizeof(float)));
                out.close();
                if (out) {
                    std::error_code ec;
                    fs::rename(tmpCp, cp, ec);
                }
            }
        }
    }
    report["flow_ms"] = ms(t), report["start_step"] = startStep, report["sigma"] = sigma;

    // 5. blended field, coarse to fine
    t = clk::now();
    TripoSGDecoder dec(dir + "/vae/diffusion_pytorch_model.safetensors");
    for (size_t i = 0; i < tiles.size(); ++i) tiles[i].shape = dec.addLatents(latents[i]);
    double kMean = 0;
    for (const Tile& T : tiles) kMean += T.k;
    kMean /= double(tiles.size());
    // blended signed field (global TripoSG units, positive outside) at global points
    auto field = [&](const std::vector<float>& pts) {
        const size_t n = pts.size() / 3;
        std::vector<double> num(n, 0), den(n, 0);
        for (const Tile& T : tiles) {
            std::vector<uint32_t> idx;
            std::vector<float> q, w;
            for (size_t i = 0; i < n; ++i) {
                const float* p = &pts[i * 3];
                bool in = true;
                for (int a = 0; a < 3; ++a) in = in && p[a] >= T.lo[a] && p[a] <= T.hi[a];
                if (!in) continue;
                double wt = 1;
                for (int a = 0; a < 3; ++a) {
                    if (T.ramp[a] <= 0) continue;
                    double dlo = (p[a] - T.lo[a]) / T.ramp[a], dhi = (T.hi[a] - p[a]) / T.ramp[a];
                    if (T.open[a][0]) dlo = 1;
                    if (T.open[a][1]) dhi = 1;
                    const double s = std::clamp(std::min(dlo, dhi), 0.0, 1.0);
                    wt *= s * s * (3 - 2 * s);
                }
                const double dx = p[0] - T.centre[0], dy = p[1] - T.centre[1], dz = p[2] - T.centre[2];
                if (T.groupViews > 1) { // this region's side: the view that shows it leads
                    const double s = std::clamp(0.5 + (dx * T.facing[0] + dz * T.facing[2]) / faceRamp, 0.0, 1.0);
                    wt *= s * s * (3 - 2 * s);
                }
                idx.push_back(uint32_t(i));
                w.push_back(float(std::max(wt, 1e-6) * T.boost));
                q.push_back(float((T.cosY * dx - T.sinY * dz) * T.k)), q.push_back(float(dy * T.k)), q.push_back(float((T.sinY * dx + T.cosY * dz) * T.k));
            }
            if (idx.empty()) continue;
            const std::vector<float> v = dec.query(q, T.shape);
            for (size_t j = 0; j < idx.size(); ++j) num[idx[j]] += double(w[j]) * v[j] / T.k, den[idx[j]] += w[j];
        }
        std::vector<float> out(n, 1.0f); // outside every tile: outside the shape
        for (size_t i = 0; i < n; ++i)
            if (den[i] > 0) out[i] = float(num[i] / den[i]);
        return out;
    };
    const double hFinal = o.voxelMm / 1000.0 * upm;
    const std::array<double, 3> glo{lo[0] - margin, lo[1] - margin, lo[2] - margin}, ghi{hi[0] + margin, hi[1] + margin, hi[2] + margin};
    const int levels = 2;
    double h = hFinal * (1 << levels);
    std::array<int, 3> dims;
    for (int a = 0; a < 3; ++a) dims[a] = int(std::ceil((ghi[a] - glo[a]) / h)) + 1;
    std::vector<float> vals;
    {
        std::vector<float> pts;
        pts.reserve(size_t(dims[0]) * dims[1] * dims[2] * 3);
        for (int i = 0; i < dims[0]; ++i)
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k)
                    pts.push_back(float(glo[0] + i * h)), pts.push_back(float(glo[1] + j * h)), pts.push_back(float(glo[2] + k * h));
        vals = field(pts);
    }
    size_t queried = vals.size();
    for (int lev = 0; lev < levels; ++lev) {
        const std::array<int, 3> nd{2 * dims[0] - 1, 2 * dims[1] - 1, 2 * dims[2] - 1};
        auto cidx = [&](int i, int j, int k) { return (size_t(i) * dims[1] + j) * dims[2] + k; };
        auto fidx = [&](int i, int j, int k) { return (size_t(i) * nd[1] + j) * nd[2] + k; };
        std::vector<float> up(size_t(nd[0]) * nd[1] * nd[2]);
        // trilinear upsample (align corners): fine node 2i is coarse node i
        parallelFor(size_t(nd[0]), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < nd[1]; ++j)
                for (int k = 0; k < nd[2]; ++k) {
                    const int a0 = i / 2, b0 = j / 2, c0 = k / 2, a1 = std::min(a0 + (i & 1), dims[0] - 1), b1 = std::min(b0 + (j & 1), dims[1] - 1),
                              c1 = std::min(c0 + (k & 1), dims[2] - 1);
                    up[fidx(i, j, k)] = 0.125f * (vals[cidx(a0, b0, c0)] + vals[cidx(a1, b0, c0)] + vals[cidx(a0, b1, c0)] + vals[cidx(a1, b1, c0)] +
                                                  vals[cidx(a0, b0, c1)] + vals[cidx(a1, b0, c1)] + vals[cidx(a0, b1, c1)] + vals[cidx(a1, b1, c1)]);
                }
        });
        // near coarse nodes: a sign change among the 3x3x3 neighbours, or |logit| < 1 (TripoSG's own band)
        std::vector<uint8_t> near(vals.size(), 0);
        parallelFor(size_t(dims[0]), [&](size_t I) {
            const int i = int(I);
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k) {
                    const float v = vals[cidx(i, j, k)];
                    bool nr = std::abs(v) * kMean < 1.0;
                    for (int a = -1; a <= 1 && !nr; ++a)
                        for (int b = -1; b <= 1 && !nr; ++b)
                            for (int c = -1; c <= 1 && !nr; ++c) {
                                const int x = i + a, y = j + b, z = k + c;
                                if (x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2]) continue;
                                nr = (vals[cidx(x, y, z)] > 0) != (v > 0);
                            }
                    near[cidx(i, j, k)] = nr;
                }
        });
        // their fine children, evaluated exactly (slab by slab to bound memory)
        h /= 2;
        std::vector<uint8_t> want(up.size(), 0);
        for (int i = 0; i < dims[0]; ++i)
            for (int j = 0; j < dims[1]; ++j)
                for (int k = 0; k < dims[2]; ++k)
                    if (near[cidx(i, j, k)])
                        for (int a = -1; a <= 1; ++a)
                            for (int b = -1; b <= 1; ++b)
                                for (int c = -1; c <= 1; ++c) {
                                    const int x = 2 * i + a, y = 2 * j + b, z = 2 * k + c;
                                    if (x >= 0 && y >= 0 && z >= 0 && x < nd[0] && y < nd[1] && z < nd[2]) want[fidx(x, y, z)] = 1;
                                }
        std::vector<size_t> ids;
        std::vector<float> pts;
        auto flushBatch = [&]() {
            if (ids.empty()) return;
            const std::vector<float> v = field(pts);
            for (size_t q = 0; q < ids.size(); ++q) up[ids[q]] = v[q];
            queried += ids.size();
            ids.clear(), pts.clear();
        };
        for (int i = 0; i < nd[0]; ++i) {
            for (int j = 0; j < nd[1]; ++j)
                for (int k = 0; k < nd[2]; ++k) {
                    const size_t id = fidx(i, j, k);
                    if (!want[id]) continue;
                    ids.push_back(id);
                    pts.push_back(float(glo[0] + i * h)), pts.push_back(float(glo[1] + j * h)), pts.push_back(float(glo[2] + k * h));
                }
            if (ids.size() > 4'000'000) flushBatch();
        }
        flushBatch();
        vals = std::move(up), dims = nd;
    }
    report["field_ms"] = ms(t), report["grid"] = dims, report["decoder_queries"] = queried;

    // 6. one manifold surface, in metres (glTF axes, the guide's yaw undone)
    t = clk::now();
    blender::SampledField F;
    F.lo = {glo[0], glo[1], glo[2]}, F.h = h, F.n[0] = dims[0], F.n[1] = dims[1], F.n[2] = dims[2];
    F.v = std::move(vals);
    ForgeMesh mesh = blender::sampledFieldToManifoldMesh(F, {}, "shape");
    F.v = {};
    const double cy = std::cos(-o.yawDeg * kPi / 180), sy = std::sin(-o.yawDeg * kPi / 180);
    for (Vec3& p : mesh.positions) {
        const Vec3 g{p.x / upm + S.centre.x, p.y / upm + S.centre.y, p.z / upm + S.centre.z};
        p = {cy * g.x + sy * g.z, g.y, -sy * g.x + cy * g.z};
    }
    // Remove inverted internal hollow cavity bubbles (signed volume <= 0) and exterior field specks.
    report["specks"] = removeInteriorVoidsAndSmallPieces(mesh, o.minPieceFaces);
    report["mesh_ms"] = ms(t), report["triangles"] = mesh.numFaces(), report["total_ms"] = ms(t0);
    report["device"] = deviceName(), report["backend"] = backendName();
    J tl = J::array();
    for (const Tile& T : tiles)
        tl.push_back({{"name", T.name}, {"kind", T.kind}, {"strength", T.strength >= 0 ? T.strength : o.strength}, {"view", views[size_t(T.view)].name}, {"box", {T.lo, T.hi}}, {"scale", T.k}, {"points", T.pn.size() / 6}, {"crop_px", T.cropPx}});
    report["tiles"] = tl;
    if (!o.debugDir.empty()) {
        fs::create_directories(o.debugDir);
        std::ofstream(fs::path(o.debugDir) / "tiles.json") << report.dump(1);
    }
    return mesh;
}

} // namespace forge::ai
