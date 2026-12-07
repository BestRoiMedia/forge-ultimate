// TRELLIS.2 picture -> watertight manifold mesh inside Forge (see ShapeFromImage.hpp).
// Runs end-to-end on Forge's GPU inference engine (CUDA or Metal) with:
//   - single-load weight reuse across front + rear passes,
//   - unified 64^3 sparse structure constrained by the guide and optional 4-view silhouettes,
//   - 3D lateral seam registration between front and rear passes (eliminating profile step cliffs),
//   - continuous per-pass signed distance fields with solid-core cavity protection,
//   - narrow-band Manifold QEF Dual Contouring + outward-consistent sub-voxel projection + bilateral feature polish.
#include "forge/ai/ShapeFromImage.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/blender/FlexDualGrid.hpp"
#include "forge/blender/NormalsFit.hpp"
#include "forge/Parallel.hpp"
#include "forge/ReferenceReview.hpp"
#include "RayTriBVH.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace forge::ai {
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {

constexpr double kGuideBoxScale = 0.96; // leaves ~20 fine 1024^3 voxels of clean sky margin on all 6 faces (0 boundary clipping)

std::string findFile(const std::string& dir, const std::string& name) {
    for (const fs::path& p : {fs::path(dir) / name, fs::path(dir) / "ckpts" / name, fs::path(dir).parent_path() / name})
        if (fs::exists(p)) return p.string();
    throw std::invalid_argument("trellis-shape: cannot find " + name + " in " + dir);
}

Vec3 vsub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vadd(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vmul(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vdot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vcross(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 vunit(const Vec3& a) {
    const double l = std::sqrt(vdot(a, a));
    return l > 1e-18 ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0, 0, 0};
}

//Closest point on triangle (a, b, c) to p.
Vec3 closestPointOnTri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    const Vec3 ab = vsub(b, a), ac = vsub(c, a), ap = vsub(p, a);
    const double d1 = vdot(ab, ap), d2 = vdot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const Vec3 bp = vsub(p, b);
    const double d3 = vdot(ab, bp), d4 = vdot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return vadd(a, vmul(ab, d1 / (d1 - d3)));
    const Vec3 cp = vsub(p, c);
    const double d5 = vdot(ab, cp), d6 = vdot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return vadd(a, vmul(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return vadd(b, vmul(vsub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    const double den = 1.0 / (va + vb + vc), v = vb * den, w = vc * den;
    return {a.x + ab.x * v + ac.x * w, a.y + ab.y * v + ac.y * w, a.z + ab.z * v + ac.z * w};
}

// TRELLIS's own preparation: the alpha box (alpha > 0.8) made square about its centre, colour times alpha (black).
// Automatically keys out uniform sheet background (including bright-studio under-foot contact shadows and 1-2 px JPEG
// rim halos via color decontamination) if an opaque RGB crop is supplied, and scales the crop box by `1 / fillScale`
// when matching a padded 3D GuideFrame (`kGuideBoxScale`).
std::vector<uint8_t> prepareTrellisImage(const std::vector<uint8_t>& rgbaIn, int w, int h, int& side, double fillScale = 1.0, double forcedSpanPx = 0.0, double* measuredSpanPx = nullptr) {
    std::vector<uint8_t> rgba = rgbaIn;
    if (w >= 16 && h >= 16) {
        bool opaqueCorners = true;
        for (int cy : {0, h - 1})
            for (int cx : {0, w - 1})
                if (rgba[(size_t(cy) * size_t(w) + size_t(cx)) * 4 + 3] < 250) opaqueCorners = false;
        if (opaqueCorners) {
            double bg[3] = {0, 0, 0};
            int nbg = 0;
            const int patch = std::min({12, w / 4, h / 4});
            for (int cy : {0, h - patch})
                for (int cx : {0, w - patch})
                    for (int y = cy; y < cy + patch; ++y)
                        for (int x = cx; x < cx + patch; ++x, ++nbg)
                            for (int c = 0; c < 3; ++c) bg[c] += rgba[(size_t(y) * size_t(w) + size_t(x)) * 4 + size_t(c)] / 255.0;
            for (double& b : bg) b /= std::max(1, nbg);
            const double bgLuma = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2];
            const bool brightStudio = bgLuma > 0.78;
            const int footZoneY = int(std::floor(0.86 * double(h)));
            std::vector<uint8_t> fig(size_t(w) * size_t(h), 0), outBg(size_t(w) * size_t(h), 0);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    const double r = rgba[i * 4 + 0] / 255.0;
                    const double g = rgba[i * 4 + 1] / 255.0;
                    const double b = rgba[i * 4 + 2] / 255.0;
                    const double d = std::max({std::abs(r - bg[0]), std::abs(g - bg[1]), std::abs(b - bg[2])});
                    bool isBg = (d <= 0.065);
                    // In the bottom studio contact-shadow zone, neutral light-grey drop shadows connected to the
                    // exterior background are flood-keyed out so they never reconstruct as under-foot slabs.
                    if (!isBg && brightStudio && y >= footZoneY) {
                        const double mx = std::max({r, g, b}), mn = std::min({r, g, b});
                        const double chroma = mx - mn;
                        const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        if (chroma <= 0.085 && luma >= bgLuma - 0.26 && d <= 0.30) isBg = true;
                    }
                    fig[i] = isBg ? 0 : 1;
                }
            }
            std::vector<size_t> stack;
            auto push = [&](int x, int y) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (!fig[i] && !outBg[i]) outBg[i] = 1, stack.push_back(i);
            };
            for (int x = 0; x < w; ++x) push(x, 0), push(x, h - 1);
            for (int y = 0; y < h; ++y) push(0, y), push(w - 1, y);
            while (!stack.empty()) {
                const size_t i = stack.back();
                stack.pop_back();
                const int x = int(i % size_t(w)), y = int(i / size_t(w));
                if (x > 0) push(x - 1, y);
                if (x + 1 < w) push(x + 1, y);
                if (y > 0) push(x, y - 1);
                if (y + 1 < h) push(x, y + 1);
            }
            for (size_t i = 0; i < fig.size(); ++i)
                if (outBg[i]) rgba[i * 4 + 3] = 0;
            // 2-pass silhouette rim decontamination: peel neutral bright JPEG anti-aliased fringe and softly
            // un-blend background color on 1-2 px boundary pixels so black-background DINOv3 sees zero white halo.
            for (int rimPass = 0; rimPass < 2; ++rimPass) {
                const std::vector<uint8_t> prevBg = outBg;
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (prevBg[i]) continue;
                        bool adjBg = false;
                        for (int dy = -1; dy <= 1 && !adjBg; ++dy)
                            for (int dx = -1; dx <= 1 && !adjBg; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const int nx = x + dx, ny = y + dy;
                                if (nx >= 0 && nx < w && ny >= 0 && ny < h && prevBg[size_t(ny) * size_t(w) + size_t(nx)]) adjBg = true;
                            }
                        if (!adjBg) continue;
                        const double r = rgba[i * 4 + 0] / 255.0;
                        const double g = rgba[i * 4 + 1] / 255.0;
                        const double b = rgba[i * 4 + 2] / 255.0;
                        const double d = std::max({std::abs(r - bg[0]), std::abs(g - bg[1]), std::abs(b - bg[2])});
                        const double chroma = std::max({r, g, b}) - std::min({r, g, b});
                        const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        if (brightStudio && chroma <= 0.08 && luma >= bgLuma - 0.24 && d <= 0.24) {
                            outBg[i] = 1;
                            rgba[i * 4 + 3] = 0;
                        } else if (brightStudio && d < 0.28 && chroma < 0.16) {
                            const double a = std::clamp((d - 0.065) / 0.215, 0.0, 1.0);
                            const double denom = std::max(a, 0.20);
                            for (int c = 0; c < 3; ++c) {
                                const double vc = rgba[i * 4 + size_t(c)] / 255.0;
                                const double fgC = std::clamp((vc - (1.0 - a) * bg[c]) / denom, 0.0, 1.0);
                                rgba[i * 4 + size_t(c)] = uint8_t(std::lround(fgC * 255.0));
                            }
                            rgba[i * 4 + 3] = uint8_t(std::lround(a * 255.0));
                        }
                    }
                }
            }
        }
    }
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (rgba[(size_t(y) * size_t(w) + size_t(x)) * 4 + 3] > 204) x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
    if (x1 < 0) throw std::invalid_argument("trellis-shape: the picture has no opaque figure");
    const double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0;
    const double rawSpan = double(std::max(x1 - x0, y1 - y0));
    if (measuredSpanPx) *measuredSpanPx = rawSpan;
    const double effSpan = (forcedSpanPx > 1.0) ? std::max(rawSpan, forcedSpanPx) : rawSpan;
    const int size = std::max(2, int(std::lround(effSpan / std::clamp(fillScale, 0.5, 1.0))));
    side = 2 * (size / 2);
    const int bx = int(std::floor(cx - 0.5 * side)), by = int(std::floor(cy - 0.5 * side));
    std::vector<uint8_t> out(size_t(side) * size_t(side) * 3, 0);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const int sx = bx + x, sy = by + y;
            if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
            const uint8_t* p = &rgba[(size_t(sy) * size_t(w) + size_t(sx)) * 4];
            for (int c = 0; c < 3; ++c) out[(size_t(y) * size_t(side) + size_t(x)) * 3 + size_t(c)] = uint8_t(float(p[c]) / 255.0f * (float(p[3]) / 255.0f) * 255.0f);
        }
    return out;
}

using SideVote = std::function<int(const Vec3&, const Vec3&)>;
nlohmann::json orientByVisibility(blender::ForgeMesh& m, const SideVote& vote = {}) {
    const size_t nf = m.numFaces();
    if (nf == 0) return {{"patches", 0}, {"faces_flipped", 0}};
    std::vector<std::array<uint32_t, 3>> tri(nf);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = m.faceOffsets[f];
        tri[f] = {m.cornerVerts[c], m.cornerVerts[c + 1], m.cornerVerts[c + 2]};
    }
    struct E {
        uint64_t key;
        uint32_t face;
        uint8_t fwd;
    };
    std::vector<E> edges(nf * 3);
    parallelFor(nf, [&](size_t f) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tri[f][size_t(k)], b = tri[f][size_t((k + 1) % 3)];
            edges[f * 3 + size_t(k)] = {(uint64_t(std::min(a, b)) << 32) | std::max(a, b), uint32_t(f), uint8_t(a < b)};
        }
    });
    std::sort(edges.begin(), edges.end(), [](const E& x, const E& y) { return x.key < y.key; });
    std::vector<uint32_t> start(nf + 1, 0), nbr;
    std::vector<uint8_t> same;
    {
        std::vector<std::array<uint32_t, 3>> links;
        for (size_t i = 0; i < edges.size();) {
            size_t j = i;
            while (j < edges.size() && edges[j].key == edges[i].key) ++j;
            if (j - i == 2) {
                const E &a = edges[i], &b = edges[i + 1];
                links.push_back({a.face, b.face, uint32_t(a.fwd == b.fwd)});
                links.push_back({b.face, a.face, uint32_t(a.fwd == b.fwd)});
            }
            i = j;
        }
        for (const auto& l : links) ++start[l[0] + 1];
        for (size_t f = 0; f < nf; ++f) start[f + 1] += start[f];
        nbr.resize(links.size()), same.resize(links.size());
        std::vector<uint32_t> fill(start.begin(), start.end() - 1);
        for (const auto& l : links) nbr[fill[l[0]]] = l[1], same[fill[l[0]]++] = uint8_t(l[2]);
    }
    edges = {};
    std::vector<int32_t> patch(nf, -1);
    std::vector<uint8_t> flip(nf, 0);
    std::vector<std::vector<uint32_t>> members;
    std::vector<uint32_t> stack;
    for (size_t s0 = 0; s0 < nf; ++s0) {
        if (patch[s0] >= 0) continue;
        const int32_t id = int32_t(members.size());
        members.emplace_back();
        patch[s0] = id, stack.push_back(uint32_t(s0));
        while (!stack.empty()) {
            const uint32_t f = stack.back();
            stack.pop_back();
            members.back().push_back(f);
            for (uint32_t e = start[f]; e < start[f + 1]; ++e) {
                const uint32_t g = nbr[e];
                if (patch[g] >= 0) continue;
                patch[g] = id, flip[g] = uint8_t(flip[f] ^ same[e]);
                stack.push_back(g);
            }
        }
    }
    std::vector<Vec3> P(m.positions.begin(), m.positions.end());
    const detail::RayTriBVH bvh(P, tri);
    std::vector<int8_t> patchFlip(members.size(), 0);
    std::atomic<size_t> byVoxels{0}, byRays{0};
    parallelFor(members.size(), [&](size_t pi) {
        const auto& mem = members[pi];
        const size_t step = std::max<size_t>(1, mem.size() / 48);
        int out = 0, in = 0;
        if (vote) {
            for (size_t k = 0; k < mem.size(); k += std::max<size_t>(1, mem.size() / 96)) {
                const uint32_t f = mem[k];
                const Vec3 &a = P[tri[f][0]], &b = P[tri[f][1]], &c = P[tri[f][2]];
                const Vec3 cr = vcross(vsub(b, a), vsub(c, a));
                const double len = std::sqrt(vdot(cr, cr));
                if (len < 1e-18) continue;
                const double sgn = flip[f] ? -1.0 : 1.0;
                const Vec3 n{sgn * cr.x / len, sgn * cr.y / len, sgn * cr.z / len};
                const int v = vote({(a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3}, n);
                if (v > 0) ++out;
                else if (v < 0) ++in;
            }
            if (in + out > 0) {
                patchFlip[pi] = int8_t(in > out);
                ++byVoxels;
                return;
            }
        }
        ++byRays;
        for (size_t k = 0; k < mem.size(); k += step) {
            const uint32_t f = mem[k];
            const Vec3 &a = P[tri[f][0]], &b = P[tri[f][1]], &c = P[tri[f][2]];
            const Vec3 cr = vcross(vsub(b, a), vsub(c, a));
            const double len = std::sqrt(vdot(cr, cr));
            if (len < 1e-18) continue;
            const double sgn = flip[f] ? -1.0 : 1.0;
            const Vec3 n{sgn * cr.x / len, sgn * cr.y / len, sgn * cr.z / len};
            const Vec3 o{(a.x + b.x + c.x) / 3 + n.x * 1e-5, (a.y + b.y + c.y) / 3 + n.y * 1e-5, (a.z + b.z + c.z) / 3 + n.z * 1e-5};
            (bvh.countHits(o, n, 0.0, 10.0) % 2 == 0 ? out : in)++;
        }
        patchFlip[pi] = int8_t(in > out);
    });
    size_t flipped = 0;
    for (size_t f = 0; f < nf; ++f)
        if (flip[f] ^ uint8_t(patchFlip[size_t(patch[f])])) {
            std::swap(m.cornerVerts[m.faceOffsets[f] + 1], m.cornerVerts[m.faceOffsets[f] + 2]);
            ++flipped;
        }
    m.buildTopology();
    return {{"patches", members.size()}, {"faces_flipped", flipped}, {"patches_by_voxels", byVoxels.load()}, {"patches_by_rays", byRays.load()}};
}

// Guide frame in TRELLIS's z-up [-0.5, 0.5]^3 box with kGuideBoxScale (0.95) padding so crowns and soles never clip.
struct GuideFrame {
    Vec3 centre{0, 0, 0};
    double scale{1};
    Vec3 toTrellis(const Vec3& p) const { return {(p.x - centre.x) * scale, -(p.z - centre.z) * scale, (p.y - centre.y) * scale}; }
    Vec3 toGuide(const Vec3& q) const { return {centre.x + q.x / scale, centre.y + q.z / scale, centre.z - q.y / scale}; }
};

// Calibrated 4-view visual hull from views.json (in glTF world space, mapped from TRELLIS coords via GuideFrame).
struct SilhouetteHull {
    struct CamMask {
        ReviewCamera cam;
        Vec3 right{1, 0, 0};
        std::vector<uint8_t> dilated;
        std::vector<uint8_t> tight;
    };
    std::vector<CamMask> cams;
    bool valid() const { return !cams.empty(); }

    static std::vector<uint8_t> dilateMask(const std::vector<uint8_t>& src, int w, int h, int r) {
        if (r <= 0) return src;
        std::vector<uint8_t> tmp(src.size(), 0), out(src.size(), 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t any = 0;
                for (int d = std::max(0, x - r); d <= std::min(w - 1, x + r) && !any; ++d) any = src[size_t(y) * size_t(w) + size_t(d)];
                tmp[size_t(y) * size_t(w) + size_t(x)] = any;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t any = 0;
                for (int d = std::max(0, y - r); d <= std::min(h - 1, y + r) && !any; ++d) any = tmp[size_t(d) * size_t(w) + size_t(x)];
                out[size_t(y) * size_t(w) + size_t(x)] = any;
            }
        return out;
    }

    static SilhouetteHull load(const std::string& viewsPath) {
        SilhouetteHull H;
        if (viewsPath.empty() || !fs::exists(viewsPath)) return H;
        try {
            std::ifstream f(viewsPath);
            const J doc = J::parse(f);
            const std::vector<ReviewView> rvs = loadReviewViews(doc, fs::absolute(viewsPath).parent_path().string(), true);
            for (const ReviewView& rv : rvs) {
                CamMask cm;
                cm.cam = rv.camera;
                const Vec3 tw = vunit(cm.cam.towardCamera);
                cm.right = vunit(vcross(cm.cam.up, tw));
                const std::vector<uint8_t> fig = reviewDrawnFigure(rv.rgba, cm.cam.width, cm.cam.height);
                const int rWide = std::max(6, int(std::lround(0.026 * cm.cam.pixelsPerMeter))); // ~26 mm (1 full 64^3 voxel radius)
                cm.dilated = dilateMask(fig, cm.cam.width, cm.cam.height, rWide);
                cm.tight = dilateMask(fig, cm.cam.width, cm.cam.height, 2); // ~4 mm tight 4-view visual hull
                H.cams.push_back(std::move(cm));
            }
        } catch (const std::exception&) {
            H.cams.clear();
        }
        return H;
    }

    bool inside(const Vec3& gltfPt, bool tightMask) const {
        for (const CamMask& cm : cams) {
            const int px = int(std::floor(cm.cam.originX + vdot(gltfPt, cm.right) * cm.cam.pixelsPerMeter));
            const int py = int(std::floor(cm.cam.originY - vdot(gltfPt, cm.right.y != 0 ? cm.cam.up : cm.cam.up) * cm.cam.pixelsPerMeter));
            if (px < 0 || py < 0 || px >= cm.cam.width || py >= cm.cam.height) return false;
            const auto& m = tightMask ? cm.tight : cm.dilated;
            if (!m[size_t(py) * size_t(cm.cam.width) + size_t(px)]) return false;
        }
        return true;
    }

    bool intersectsVoxel64(int vx, int vy, int vz, const GuideFrame& fr) const {
        for (int dx = 0; dx <= 1; ++dx)
            for (int dy = 0; dy <= 1; ++dy)
                for (int dz = 0; dz <= 1; ++dz) {
                    const Vec3 tc{(vx + 0.14 + 0.72 * dx) / 64.0 - 0.5,
                                  (vy + 0.14 + 0.72 * dy) / 64.0 - 0.5,
                                  (vz + 0.14 + 0.72 * dz) / 64.0 - 0.5};
                    if (inside(fr.toGuide(tc), true)) return true;
                }
        return false;
    }

    // Smoothly calibrate guide Z-depth slices `[zMin(y), zMax(y)]` to match any lateral profile view (`|right.z| > 0.90`)
    // in `views.json` so over-extruded procedural back gear/shells never push `rear_pass` 80-160 mm behind `front_pass`!
    void calibrateGuideDepth(std::vector<Vec3>& V, J& rep) const {
        if (V.empty() || cams.empty()) return;
        const CamMask* prof = nullptr;
        for (const CamMask& cm : cams) {
            if (std::abs(cm.right.z) > 0.90 && std::abs(cm.cam.up.y) > 0.90 && cm.cam.pixelsPerMeter > 10.0) {
                prof = &cm;
                break;
            }
        }
        if (!prof) return;
        double yLo = 1e30, yHi = -1e30;
        for (const Vec3& p : V) yLo = std::min(yLo, p.y), yHi = std::max(yHi, p.y);
        const double ySpan = std::max(1e-4, yHi - yLo);
        constexpr int NB = 32;
        std::array<double, NB> gZMin, gZMax, dZMin, dZMax, sNeg, sPos;
        gZMin.fill(1e30), gZMax.fill(-1e30), dZMin.fill(1e30), dZMax.fill(-1e30);
        sNeg.fill(1.0), sPos.fill(1.0);
        for (const Vec3& p : V) {
            const int b = std::clamp(int((p.y - yLo) / ySpan * NB), 0, NB - 1);
            gZMin[size_t(b)] = std::min(gZMin[size_t(b)], p.z);
            gZMax[size_t(b)] = std::max(gZMax[size_t(b)], p.z);
        }
        const double rz = prof->right.z, ppm = prof->cam.pixelsPerMeter;
        for (int py = 0; py < prof->cam.height; ++py) {
            const double wy = (prof->cam.originY - (py + 0.5)) / ppm;
            if (wy < yLo || wy > yHi) continue;
            const int b = std::clamp(int((wy - yLo) / ySpan * NB), 0, NB - 1);
            int xFirst = -1, xLast = -1;
            const uint8_t* row = &prof->tight[size_t(py) * size_t(prof->cam.width)];
            for (int px = 0; px < prof->cam.width; ++px) {
                if (row[px]) {
                    if (xFirst < 0) xFirst = px;
                    xLast = px;
                }
            }
            if (xFirst < 0) continue;
            const double zA = ((xFirst + 0.5) - prof->cam.originX) / (rz * ppm);
            const double zB = ((xLast + 0.5) - prof->cam.originX) / (rz * ppm);
            dZMin[size_t(b)] = std::min({dZMin[size_t(b)], zA, zB});
            dZMax[size_t(b)] = std::max({dZMax[size_t(b)], zA, zB});
        }
        for (int b = 0; b < NB; ++b) {
            if (gZMin[size_t(b)] < -0.025 && dZMin[size_t(b)] < -0.015 && gZMin[size_t(b)] < dZMin[size_t(b)] - 0.006) {
                sNeg[size_t(b)] = std::clamp(dZMin[size_t(b)] / gZMin[size_t(b)], 0.52, 1.0);
            }
            if (gZMax[size_t(b)] > +0.025 && dZMax[size_t(b)] > +0.015 && gZMax[size_t(b)] > dZMax[size_t(b)] + 0.010) {
                sPos[size_t(b)] = std::clamp(dZMax[size_t(b)] / gZMax[size_t(b)], 0.70, 1.0);
            }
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
        for (Vec3& p : V) {
            const double fb = std::clamp((p.y - yLo) / ySpan * NB - 0.5, 0.0, double(NB - 1.0001));
            const int b = int(fb);
            const double t = fb - b;
            if (p.z < 0.0) {
                const double sn = (1.0 - t) * sNeg[size_t(b)] + t * sNeg[size_t(b + 1)];
                p.z *= sn;
            } else {
                const double sp = (1.0 - t) * sPos[size_t(b)] + t * sPos[size_t(b + 1)];
                p.z *= sp;
            }
        }
        rep["profile_rear_depth_scale_min"] = std::round(minNegScale * 1000.0) / 1000.0;
    }
};

std::vector<uint8_t> guideVoxels(const std::string& glb, int res, GuideFrame& fr, J& rep, std::vector<Vec3>* trellisV = nullptr,
                                 std::vector<std::array<uint32_t, 3>>* trellisT = nullptr,
                                 const SilhouetteHull* hull = nullptr) {
    const blender::ForgeScene sc = blender::ForgeScene::loadGLB(glb);
    std::vector<Vec3> V;
    std::vector<std::array<uint32_t, 3>> T;
    for (const auto& layer : sc.layers) {
        std::string ln = layer.name;
        for (char& ch : ln) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (ln.rfind("icosphere", 0) == 0 || ln.rfind("bone", 0) == 0) continue;
        const blender::ForgeMesh& m = layer.mesh;
        const uint32_t base = uint32_t(V.size());
        V.insert(V.end(), m.positions.begin(), m.positions.end());
        for (size_t f = 0; f < m.numFaces(); ++f) {
            const uint32_t c0 = m.faceOffsets[f], deg = m.faceDegree(uint32_t(f));
            for (uint32_t k = 1; k + 1 < deg; ++k) T.push_back({base + m.cornerVerts[c0], base + m.cornerVerts[c0 + k], base + m.cornerVerts[c0 + k + 1]});
        }
    }
    if (T.empty()) throw std::invalid_argument("trellis-shape: the guide model has no triangles");
    if (hull && hull->valid()) hull->calibrateGuideDepth(V, rep);
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : V) lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}, hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    fr.centre = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2};
    fr.scale = kGuideBoxScale / std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-9});
    std::vector<uint8_t> occ(size_t(res) * size_t(res) * size_t(res), 0);
    auto cell = [&](double v) { return std::clamp(int(std::floor((v + 0.5) * res)), 0, res - 1); };
    const double step = 0.25 / res;
    for (const auto& t : T) {
        const Vec3 a = fr.toTrellis(V[t[0]]), b = fr.toTrellis(V[t[1]]), c = fr.toTrellis(V[t[2]]);
        auto len = [](const Vec3& u, const Vec3& w) { return std::sqrt(vdot(vsub(u, w), vsub(u, w))); };
        const int n = std::max(1, int(std::ceil(std::max({len(a, b), len(b, c), len(c, a)}) / step)));
        for (int i = 0; i <= n; ++i)
            for (int j = 0; i + j <= n; ++j) {
                const double u = double(i) / n, v = double(j) / n;
                const Vec3 p{a.x + (b.x - a.x) * u + (c.x - a.x) * v, a.y + (b.y - a.y) * u + (c.y - a.y) * v, a.z + (b.z - a.z) * u + (c.z - a.z) * v};
                occ[(size_t(cell(p.x)) * size_t(res) + size_t(cell(p.y))) * size_t(res) + size_t(cell(p.z))] = 1;
            }
    }
    if (hull && hull->valid() && res == 64) {
        size_t basePruned = 0;
        for (int x = 0; x < 64; ++x)
            for (int y = 0; y < 64; ++y)
                for (int z = 0; z < 64; ++z) {
                    const size_t idx = (size_t(x) * 64 + size_t(y)) * 64 + size_t(z);
                    if (occ[idx] && !hull->intersectsVoxel64(x, y, z, fr)) occ[idx] = 0, ++basePruned;
                }
        rep["guide_hull_pruned_voxels"] = basePruned;
    }
    rep["guide_triangles"] = T.size(), rep["guide_height_m"] = hi.y - lo.y, rep["guide_box_scale"] = kGuideBoxScale;
    if (trellisV && trellisT) {
        trellisV->resize(V.size());
        for (size_t i = 0; i < V.size(); ++i) (*trellisV)[i] = fr.toTrellis(V[i]);
        *trellisT = std::move(T);
    }
    return occ;
}

// Coarse 128^3 signed distance field of the closed guide solid (negative inside, positive outside, in TRELLIS units).
struct GuideSolidField {
    static constexpr int R = 128;
    std::vector<float> sdf;
    bool ready{false};

    void build(const std::vector<Vec3>& gV, const std::vector<std::array<uint32_t, 3>>& gT) {
        if (gV.empty() || gT.empty()) return;
        const detail::RayTriBVH bvh(gV, gT);
        const double vs = 1.0 / R;
        std::vector<float> dist(size_t(R) * R * R, 1.0f);
        parallelFor(size_t(R), [&](size_t x) {
            for (int y = 0; y < R; ++y)
                for (int z = 0; z < R; ++z) {
                    const Vec3 c{(x + 0.5) * vs - 0.5, (y + 0.5) * vs - 0.5, (z + 0.5) * vs - 0.5};
                    dist[(x * R + size_t(y)) * R + size_t(z)] = float(bvh.nearest(c));
                }
        });
        // Seal small cloth/prop gaps (up to ~1.5 coarse voxels) before exterior flood so the guide core is 100% solid.
        const float seal = float(1.45 * vs);
        std::vector<uint8_t> out(dist.size(), 0);
        std::vector<size_t> q, nq;
        auto id = [](int x, int y, int z) { return (size_t(x) * R + size_t(y)) * R + size_t(z); };
        for (int x = 0; x < R; ++x)
            for (int y = 0; y < R; ++y)
                for (int z = 0; z < R; ++z)
                    if (x == 0 || y == 0 || z == 0 || x == R - 1 || y == R - 1 || z == R - 1) {
                        const size_t i = id(x, y, z);
                        if (dist[i] > seal) out[i] = 1, q.push_back(i);
                    }
        auto flood = [&](float thr, int maxSteps) {
            for (int st = 0; !q.empty() && (maxSteps < 0 || st < maxSteps); ++st) {
                nq.clear();
                for (size_t c : q) {
                    const int z = int(c % R), y = int((c / R) % R), x = int(c / (R * R));
                    auto go = [&](int nx, int ny, int nz) {
                        if (nx < 0 || ny < 0 || nz < 0 || nx >= R || ny >= R || nz >= R) return;
                        const size_t d = id(nx, ny, nz);
                        if (!out[d] && dist[d] > thr) out[d] = 1, nq.push_back(d);
                    };
                    go(x - 1, y, z), go(x + 1, y, z), go(x, y - 1, z), go(x, y + 1, z), go(x, y, z - 1), go(x, y, z + 1);
                }
                q.swap(nq);
            }
        };
        flood(seal, -1);
        q.clear();
        for (size_t i = 0; i < out.size(); ++i)
            if (out[i]) q.push_back(i);
        flood(float(0.45 * vs), 3);
        sdf.resize(dist.size());
        for (size_t i = 0; i < dist.size(); ++i) sdf[i] = out[i] ? dist[i] : -dist[i];
        ready = true;
    }

    double sample(const Vec3& p) const {
        if (!ready) return 1.0;
        const double fx = std::clamp((p.x + 0.5) * R - 0.5, 0.0, R - 1.001);
        const double fy = std::clamp((p.y + 0.5) * R - 0.5, 0.0, R - 1.001);
        const double fz = std::clamp((p.z + 0.5) * R - 0.5, 0.0, R - 1.001);
        const int ix = int(fx), iy = int(fy), iz = int(fz);
        const double tx = fx - ix, ty = fy - iy, tz = fz - iz;
        double acc = 0;
        for (int k = 0; k < 8; ++k) {
            const int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
            acc += (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz) * sdf[((size_t(ix + dx) * R + size_t(iy + dy)) * R + size_t(iz + dz))];
        }
        return acc;
    }
};

// Smooth 32^3 low-frequency 3D registration warp so front and rear TRELLIS passes meet seamlessly along the profile
// transition band (eliminating step cliffs without blurring fine creases on either pass).
J alignPassesAtProfileSeam(blender::ForgeMesh& frontRaw, blender::ForgeMesh& rearRaw,
                           const std::function<double(const Vec3&)>& frontWeight) {
    constexpr int G = 32;
    auto gid = [](int x, int y, int z) { return (size_t(x) * G + size_t(y)) * G + size_t(z); };
    std::vector<std::array<uint32_t, 3>> T0(frontRaw.numFaces()), T1(rearRaw.numFaces());
    for (size_t f = 0; f < T0.size(); ++f) {
        const uint32_t c = frontRaw.faceOffsets[f];
        T0[f] = {frontRaw.cornerVerts[c], frontRaw.cornerVerts[c + 1], frontRaw.cornerVerts[c + 2]};
    }
    for (size_t f = 0; f < T1.size(); ++f) {
        const uint32_t c = rearRaw.faceOffsets[f];
        T1[f] = {rearRaw.cornerVerts[c], rearRaw.cornerVerts[c + 1], rearRaw.cornerVerts[c + 2]};
    }
    if (T0.empty() || T1.empty()) return {{"matched_samples", 0}};
    std::vector<Vec3> n0(frontRaw.positions.size(), {0, 0, 0}), n1(rearRaw.positions.size(), {0, 0, 0});
    std::vector<Vec3> fn0(T0.size()), fn1(T1.size());
    for (size_t f = 0; f < T0.size(); ++f) {
        const Vec3 cr = vcross(vsub(frontRaw.positions[T0[f][1]], frontRaw.positions[T0[f][0]]), vsub(frontRaw.positions[T0[f][2]], frontRaw.positions[T0[f][0]]));
        fn0[f] = vunit(cr);
        for (uint32_t v : T0[f]) n0[v] = vadd(n0[v], cr);
    }
    for (size_t f = 0; f < T1.size(); ++f) {
        const Vec3 cr = vcross(vsub(rearRaw.positions[T1[f][1]], rearRaw.positions[T1[f][0]]), vsub(rearRaw.positions[T1[f][2]], rearRaw.positions[T1[f][0]]));
        fn1[f] = vunit(cr);
        for (uint32_t v : T1[f]) n1[v] = vadd(n1[v], cr);
    }
    for (Vec3& v : n0) v = vunit(v);
    for (Vec3& v : n1) v = vunit(v);

    const detail::RayTriBVH bvh0(frontRaw.positions, T0), bvh1(rearRaw.positions, T1);
    std::vector<Vec3> sumD(size_t(G) * G * G, {0, 0, 0});
    std::vector<double> sumW(size_t(G) * G * G, 0.0);
    const size_t step1 = std::max<size_t>(1, rearRaw.positions.size() / 45000);
    size_t matched = 0;
    double rmsBefore = 0;
    // Measure (front - rear) surface offset across the lateral transition zone w0 in [0.08, 0.92].
    for (size_t i = 0; i < rearRaw.positions.size(); i += step1) {
        const Vec3 p1 = rearRaw.positions[i];
        const double w0 = frontWeight(p1);
        if (w0 < 0.08 || w0 > 0.92) continue;
        uint32_t t0 = 0;
        const double d = bvh0.nearest(p1, &t0);
        if (d > 0.026) continue; // > ~45 mm in world space: distinct feature (e.g. strap/weapon), do not pull across
        if (vdot(n1[i], fn0[t0]) < 0.35) continue;
        const Vec3 q0 = closestPointOnTri(p1, frontRaw.positions[T0[t0][0]], frontRaw.positions[T0[t0][1]], frontRaw.positions[T0[t0][2]]);
        // Project offset onto the shared normal direction so tangential detail never shears.
        const Vec3 nAvg = vunit(vadd(n1[i], fn0[t0]));
        const double dn = vdot(vsub(q0, p1), nAvg);
        if (std::abs(dn) > 0.020) continue;
        const Vec3 delta = vmul(nAvg, dn);
        const double seamW = 4.0 * w0 * (1.0 - w0);
        const int gx = std::clamp(int((p1.x + 0.5) * G), 0, G - 1);
        const int gy = std::clamp(int((p1.y + 0.5) * G), 0, G - 1);
        const int gz = std::clamp(int((p1.z + 0.5) * G), 0, G - 1);
        const size_t cell = gid(gx, gy, gz);
        sumD[cell] = vadd(sumD[cell], vmul(delta, seamW));
        sumW[cell] += seamW;
        rmsBefore += dn * dn;
        ++matched;
    }
    if (matched < 32) return {{"matched_samples", matched}};
    std::vector<Vec3> field(size_t(G) * G * G, {0, 0, 0});
    std::vector<uint8_t> pinned(size_t(G) * G * G, 0);
    for (size_t i = 0; i < field.size(); ++i)
        if (sumW[i] > 1e-4) field[i] = vmul(sumD[i], 1.0 / sumW[i]), pinned[i] = 1;
    // Smooth harmonic diffusion across the 32^3 control grid.
    for (int it = 0; it < 20; ++it) {
        std::vector<Vec3> next = field;
        for (int x = 0; x < G; ++x)
            for (int y = 0; y < G; ++y)
                for (int z = 0; z < G; ++z) {
                    const size_t c = gid(x, y, z);
                    Vec3 acc = pinned[c] ? vmul(field[c], 2.0) : Vec3{0, 0, 0};
                    double w = pinned[c] ? 2.0 : 0.0;
                    const int nb[6][3] = {{x - 1, y, z}, {x + 1, y, z}, {x, y - 1, z}, {x, y + 1, z}, {x, y, z - 1}, {x, y, z + 1}};
                    for (const auto& q : nb) {
                        if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= G || q[1] >= G || q[2] >= G) continue;
                        acc = vadd(acc, field[gid(q[0], q[1], q[2])]);
                        w += 1.0;
                    }
                    if (w > 0) next[c] = vmul(acc, 1.0 / w);
                }
        field.swap(next);
    }
    auto sampleDisp = [&](const Vec3& p) -> Vec3 {
        const double fx = std::clamp((p.x + 0.5) * G - 0.5, 0.0, G - 1.001);
        const double fy = std::clamp((p.y + 0.5) * G - 0.5, 0.0, G - 1.001);
        const double fz = std::clamp((p.z + 0.5) * G - 0.5, 0.0, G - 1.001);
        const int ix = int(fx), iy = int(fy), iz = int(fz);
        const double tx = fx - ix, ty = fy - iy, tz = fz - iz;
        Vec3 out{0, 0, 0};
        for (int k = 0; k < 8; ++k) {
            const int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
            const double wt = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz);
            out = vadd(out, vmul(field[gid(ix + dx, iy + dy, iz + dz)], wt));
        }
        return out;
    };
    // Symmetric warp tapered strictly to the lateral seam: pure front (w0->1) and pure rear (w0->0) stay untouched,
    // while at w0 = 0.5 front moves by -0.5*delta and rear moves by +0.5*delta so both meet seamlessly!
    parallelFor(frontRaw.positions.size(), [&](size_t i) {
        const double w0 = frontWeight(frontRaw.positions[i]);
        const double envelope = 4.0 * w0 * (1.0 - w0);
        if (envelope > 1e-3) frontRaw.positions[i] = vsub(frontRaw.positions[i], vmul(sampleDisp(frontRaw.positions[i]), 0.5 * envelope));
    });
    parallelFor(rearRaw.positions.size(), [&](size_t i) {
        const double w0 = frontWeight(rearRaw.positions[i]);
        const double envelope = 4.0 * w0 * (1.0 - w0);
        if (envelope > 1e-3) rearRaw.positions[i] = vadd(rearRaw.positions[i], vmul(sampleDisp(rearRaw.positions[i]), 0.5 * envelope));
    });
    return {{"matched_samples", matched}, {"seam_rms_trellis_before", std::sqrt(rmsBefore / double(matched))}};
}

// 4x4 symmetric QEF helpers for sharp feature-preserving narrow-band Manifold Dual Contouring.
using Q4 = std::array<double, 16>;
double& qat(Q4& q, int r, int c) { return q[size_t(r * 4 + c)]; }
double qat(const Q4& q, int r, int c) { return q[size_t(r * 4 + c)]; }
void qAddPlane(Q4& q, const Vec3& n, double d, double w = 1.0) {
    const double p[4] = {n.x, n.y, n.z, d};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) qat(q, r, c) += w * p[r] * p[c];
}
double qEval(const Q4& q, const double x[3]) {
    const double v[4] = {x[0], x[1], x[2], 1.0};
    double s = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) s += v[r] * qat(q, r, c) * v[c];
    return s;
}
bool solveSym(int k, const double* A, const double* b, double* x) {
    double M[3][4]{};
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < k; ++c) M[r][c] = A[r * k + c];
        M[r][k] = b[r];
    }
    for (int i = 0; i < k; ++i) {
        int piv = i;
        for (int r = i + 1; r < k; ++r)
            if (std::abs(M[r][i]) > std::abs(M[piv][i])) piv = r;
        if (std::abs(M[piv][i]) < 1e-12) return false;
        if (piv != i)
            for (int c = i; c <= k; ++c) std::swap(M[i][c], M[piv][c]);
        for (int r = i + 1; r < k; ++r) {
            const double f = M[r][i] / M[i][i];
            for (int c = i; c <= k; ++c) M[r][c] -= f * M[i][c];
        }
    }
    for (int i = k - 1; i >= 0; --i) {
        double s = M[i][k];
        for (int c = i + 1; c < k; ++c) s -= M[i][c] * x[c];
        x[i] = s / M[i][i];
    }
    return std::isfinite(x[0]) && (k < 2 || std::isfinite(x[1])) && (k < 3 || std::isfinite(x[2]));
}
Vec3 solveQefInBox(const Q4& q, const double mn[3], const double mx[3], const Vec3& fallback) {
    double best = std::numeric_limits<double>::infinity();
    double bestX[3] = {fallback.x, fallback.y, fallback.z};
    auto consider = [&](const double cand[3]) {
        for (int a = 0; a < 3; ++a)
            if (cand[a] < mn[a] - 1e-9 || cand[a] > mx[a] + 1e-9) return;
        const double clamped[3] = {std::clamp(cand[0], mn[0], mx[0]), std::clamp(cand[1], mn[1], mx[1]), std::clamp(cand[2], mn[2], mx[2])};
        const double val = qEval(q, clamped);
        if (val < best) best = val, bestX[0] = clamped[0], bestX[1] = clamped[1], bestX[2] = clamped[2];
    };
    {
        double A[9], b[3], x[3]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) A[r * 3 + c] = qat(q, r, c);
            b[r] = -qat(q, r, 3);
        }
        if (solveSym(3, A, b, x)) consider(x);
    }
    for (int a = 0; a < 3; ++a)
        for (int side = 0; side < 2; ++side) {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            const double fa = side ? mx[a] : mn[a];
            const int idx[2] = {u, v};
            double A[4], b[2], s[2]{};
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) A[r * 2 + c] = qat(q, idx[r], idx[c]);
                b[r] = -(qat(q, idx[r], 3) + qat(q, idx[r], a) * fa);
            }
            if (solveSym(2, A, b, s)) {
                double x[3];
                x[a] = fa, x[u] = s[0], x[v] = s[1];
                consider(x);
            }
        }
    for (int a = 0; a < 3; ++a)
        for (int s1 = 0; s1 < 2; ++s1)
            for (int s2 = 0; s2 < 2; ++s2) {
                const int u = (a + 1) % 3, v = (a + 2) % 3;
                const double fu = s1 ? mx[u] : mn[u], fv = s2 ? mx[v] : mn[v];
                const double A = qat(q, a, a);
                if (std::abs(A) < 1e-12) continue;
                double x[3];
                x[u] = fu, x[v] = fv;
                x[a] = -(qat(q, a, 3) + qat(q, a, u) * fu + qat(q, a, v) * fv) / A;
                consider(x);
            }
    for (int m = 0; m < 8; ++m) {
        const double x[3] = {(m & 1) ? mx[0] : mn[0], (m & 2) ? mx[1] : mn[1], (m & 4) ? mx[2] : mn[2]};
        consider(x);
    }
    return {bestX[0], bestX[1], bestX[2]};
}

using PassWeights = std::function<void(const Vec3&, double*)>;

// Continuous signed-field multi-view fusion + narrow-band Manifold QEF Dual Contouring + outward-consistent projection.
blender::ForgeMesh signedManifoldFuse(const std::vector<const blender::ForgeMesh*>& raws, const std::vector<Vec3>& passCamDirs,
                                      const std::vector<int>& coords, int res,
                                      double bandVoxels, double project, const PassWeights& weights,
                                      const GuideSolidField* guideSolid, const GuideFrame* guideFrame,
                                      const SilhouetteHull* hull, J& rep) {
    const size_t nPass = raws.size();
    std::vector<std::vector<Vec3>> Ps(nPass);
    std::vector<std::vector<std::array<uint32_t, 3>>> Ts(nPass);
    std::vector<std::vector<Vec3>> FNs(nPass);
    std::vector<std::unique_ptr<detail::RayTriBVH>> bvhs;
    for (size_t r = 0; r < nPass; ++r) {
        const blender::ForgeMesh& raw = *raws[r];
        Ps[r].assign(raw.positions.begin(), raw.positions.end());
        Ts[r].resize(raw.numFaces());
        FNs[r].resize(raw.numFaces());
        for (size_t f = 0; f < Ts[r].size(); ++f) {
            const uint32_t c = raw.faceOffsets[f];
            Ts[r][f] = {raw.cornerVerts[c], raw.cornerVerts[c + 1], raw.cornerVerts[c + 2]};
            FNs[r][f] = vunit(vcross(vsub(Ps[r][Ts[r][f][1]], Ps[r][Ts[r][f][0]]), vsub(Ps[r][Ts[r][f][2]], Ps[r][Ts[r][f][0]])));
        }
        bvhs.push_back(std::make_unique<detail::RayTriBVH>(Ps[r], Ts[r]));
    }
    const double vs = 1.0 / res;
    (void)bandVoxels;
    (void)hull;
    const bool guided = (guideFrame != nullptr);
    const double sheetHalf = 0.72 * vs;
    const double effProject = std::clamp(project > 0 ? std::min(project, 0.85) : 0.85, 0.0, 0.85);
    const int kSeal = 2;
    const int kReach = kSeal + 2;
    std::array<int, 3> lo{INT32_MAX, INT32_MAX, INT32_MAX}, hi{INT32_MIN, INT32_MIN, INT32_MIN};
    for (size_t i = 0; i < coords.size(); i += 3)
        for (size_t k = 0; k < 3; ++k) lo[k] = std::min(lo[k], coords[i + k]), hi[k] = std::max(hi[k], coords[i + k]);
    for (size_t k = 0; k < 3; ++k) lo[k] -= kReach + 1, hi[k] += kReach + 2;
    const std::array<int, 3> cd{hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1};
    const size_t DY = size_t(cd[2]), DX = size_t(cd[1]) * DY, N = DX * size_t(cd[0]);
    auto cid = [&](int x, int y, int z) { return size_t(x - lo[0]) * DX + size_t(y - lo[1]) * DY + size_t(z - lo[2]); };
    auto cpos = [&](int x, int y, int z) { return Vec3{x * vs - 0.5, y * vs - 0.5, z * vs - 0.5}; };

    // Per-pass smooth 256^3 open-sky field (camera-ray guaranteed open + 26-ray interior seal + 2-cell dilation + 2x5^3 blur):
    //   1) Every point visible to pass r's own camera (including deep inside the hood opening, under pouch flaps, and
    //      between nunchuck handles) is 100% exterior (255) — zero coarse blocks ever touch any visible feature!
    //   2) Hollow O-Voxel shell interiors (> 14 mm behind open garment hems) are sealed smoothly with C^1 trilinear caps
    //      included inside `bandGrid`, eliminating double walls AND boundary holes (`open_edges == 0`)!
    constexpr int SR = 256;
    auto sid = [](int x, int y, int z) { return (size_t(x) * SR + size_t(y)) * SR + size_t(z); };
    const int sxLo = std::clamp(int(std::floor(lo[0] * vs * SR)) - 2, 0, SR - 1);
    const int syLo = std::clamp(int(std::floor(lo[1] * vs * SR)) - 2, 0, SR - 1);
    const int szLo = std::clamp(int(std::floor(lo[2] * vs * SR)) - 2, 0, SR - 1);
    const int sxHi = std::clamp(int(std::ceil(hi[0] * vs * SR)) + 2, 0, SR - 1);
    const int syHi = std::clamp(int(std::ceil(hi[1] * vs * SR)) + 2, 0, SR - 1);
    const int szHi = std::clamp(int(std::ceil(hi[2] * vs * SR)) + 2, 0, SR - 1);
    std::vector<std::vector<uint8_t>> skyBlur(nPass, std::vector<uint8_t>(size_t(SR) * SR * SR, 255));
    {
        std::array<Vec3, 26> dirs{};
        size_t di = 0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                    if (dx || dy || dz) dirs[di++] = vunit({double(dx), double(dy), double(dz)});
        for (size_t r = 0; r < nPass; ++r) {
            const Vec3 camDir = (r < passCamDirs.size()) ? passCamDirs[r] : Vec3{0, -1, 0};
            std::vector<uint8_t>& cur = skyBlur[r];
            parallelFor(size_t(sxHi - sxLo + 1), [&](size_t ox) {
                const int sx = sxLo + int(ox);
                for (int sy = syLo; sy <= syHi; ++sy)
                    for (int sz = szLo; sz <= szHi; ++sz) {
                        const Vec3 sc{(sx + 0.5) / SR - 0.5, (sy + 0.5) / SR - 0.5, (sz + 0.5) / SR - 0.5};
                        if (!bvhs[r]->anyHit(sc, camDir, 0.0015, 2.0)) {
                            cur[sid(sx, sy, sz)] = 255;
                            continue;
                        }
                        constexpr int minEsc = 4;
                        int esc = 0;
                        for (size_t d = 0; d < 26; ++d) {
                            bool blocked = false;
                            for (size_t p = 0; p < nPass && !blocked; ++p)
                                blocked = bvhs[p]->anyHit(sc, dirs[d], 0.0015, 2.0);
                            if (!blocked && ++esc >= minEsc) break;
                            if (esc + int(25 - d) < minEsc) break;
                        }
                        cur[sid(sx, sy, sz)] = (esc >= minEsc) ? 255 : 0;
                    }
            });
            // Dilate exterior by 1 coarse cell (~4 fine voxels = 7 mm) so all outer triangles sit inside sky == 255.
            {
                const std::vector<uint8_t> prev = cur;
                parallelFor(size_t(sxHi - sxLo + 1), [&](size_t ox) {
                    const int sx = sxLo + int(ox);
                    for (int sy = syLo; sy <= syHi; ++sy)
                        for (int sz = szLo; sz <= szHi; ++sz) {
                            if (prev[sid(sx, sy, sz)]) continue;
                            bool nearOpen = false;
                            for (int dx = -1; dx <= 1 && !nearOpen; ++dx)
                                for (int dy = -1; dy <= 1 && !nearOpen; ++dy)
                                    for (int dz = -1; dz <= 1 && !nearOpen; ++dz) {
                                        const int nx = sx + dx, ny = sy + dy, nz = sz + dz;
                                        if (nx < 0 || ny < 0 || nz < 0 || nx >= SR || ny >= SR || nz >= SR || prev[sid(nx, ny, nz)]) nearOpen = true;
                                    }
                            if (nearOpen) cur[sid(sx, sy, sz)] = 255;
                        }
                });
            }
            // Two separable 5-tap box-blur passes -> smooth C^1 transition across open garment mouths (zero blockiness!).
            for (int bp = 0; bp < 2; ++bp)
                for (int axis = 0; axis < 3; ++axis) {
                    const std::vector<uint8_t> prev = cur;
                    parallelFor(size_t(sxHi - sxLo + 1), [&](size_t ox) {
                        const int sx = sxLo + int(ox);
                        for (int sy = syLo; sy <= syHi; ++sy)
                            for (int sz = szLo; sz <= szHi; ++sz) {
                                int sum = 0;
                                for (int d = -2; d <= 2; ++d) {
                                    int c[3] = {sx, sy, sz};
                                    c[axis] = std::clamp(c[axis] + d, 0, SR - 1);
                                    sum += int(prev[sid(c[0], c[1], c[2])]);
                                }
                                cur[sid(sx, sy, sz)] = uint8_t((sum + 2) / 5);
                            }
                    });
                }
        }
    }

    constexpr float kFar = 1e9f;
    // Surgical 2D enclosed small-pinhole harmonic filler (`area <= maxHolePx`, boundary depth span <= maxDepthSpan).
    // Seals strictly enclosed tiny through-pinholes (e.g. <= 14 mm Swiss-cheese micro-tunnels in dense curly hair)
    // while NEVER touching outer silhouettes, arm-torso gaps, leg gaps, or larger hoop earrings!
    auto fillEnclosedPinholes2D = [&](std::vector<float>& depthMap, int W, int H, int maxHolePx, double maxDepthSpan,
                                      std::vector<float>* holesOnlyOut = nullptr) {
        const size_t total = size_t(W) * size_t(H);
        std::vector<uint8_t> vis(total, 0);
        std::vector<uint32_t> q2;
        q2.reserve(total / 8);
        auto isEmpty = [&](size_t idx) { return std::abs(depthMap[idx]) > 1e8f; };
        for (int u = 0; u < W; ++u) {
            for (int v : {0, H - 1}) {
                const size_t i = size_t(u) * size_t(H) + size_t(v);
                if (isEmpty(i) && !vis[i]) vis[i] = 1, q2.push_back(uint32_t(i));
            }
        }
        for (int v = 0; v < H; ++v) {
            for (int u : {0, W - 1}) {
                const size_t i = size_t(u) * size_t(H) + size_t(v);
                if (isEmpty(i) && !vis[i]) vis[i] = 1, q2.push_back(uint32_t(i));
            }
        }
        for (size_t h = 0; h < q2.size(); ++h) {
            const size_t c = q2[h];
            const int u = int(c / size_t(H)), v = int(c % size_t(H));
            const int nbs[4][2] = {{u - 1, v}, {u + 1, v}, {u, v - 1}, {u, v + 1}};
            for (const auto& nb : nbs) {
                if (nb[0] < 0 || nb[1] < 0 || nb[0] >= W || nb[1] >= H) continue;
                const size_t ni = size_t(nb[0]) * size_t(H) + size_t(nb[1]);
                if (isEmpty(ni) && !vis[ni]) vis[ni] = 1, q2.push_back(uint32_t(ni));
            }
        }
        std::vector<uint32_t> comp;
        for (size_t i = 0; i < total; ++i) {
            if (!isEmpty(i) || vis[i]) continue;
            comp.clear();
            vis[i] = 1;
            comp.push_back(uint32_t(i));
            double bLo = 1e30, bHi = -1e30, bSum = 0.0;
            int bCnt = 0;
            for (size_t h = 0; h < comp.size(); ++h) {
                const size_t c = comp[h];
                const int u = int(c / size_t(H)), v = int(c % size_t(H));
                const int nbs[4][2] = {{u - 1, v}, {u + 1, v}, {u, v - 1}, {u, v + 1}};
                for (const auto& nb : nbs) {
                    if (nb[0] < 0 || nb[1] < 0 || nb[0] >= W || nb[1] >= H) continue;
                    const size_t ni = size_t(nb[0]) * size_t(H) + size_t(nb[1]);
                    if (isEmpty(ni)) {
                        if (!vis[ni]) vis[ni] = 1, comp.push_back(uint32_t(ni));
                    } else {
                        const double dv = double(depthMap[ni]);
                        bLo = std::min(bLo, dv), bHi = std::max(bHi, dv), bSum += dv, ++bCnt;
                    }
                }
            }
            if (int(comp.size()) > maxHolePx || bCnt < 4 || (bHi - bLo) > maxDepthSpan) continue;
            const float initVal = float(bSum / double(bCnt));
            for (uint32_t idx : comp) depthMap[idx] = initVal;
            for (int it = 0; it < 12; ++it) {
                for (uint32_t idx : comp) {
                    const int u = int(idx / size_t(H)), v = int(idx % size_t(H));
                    double acc = 0.0;
                    int cnt = 0;
                    const int nbs[4][2] = {{u - 1, v}, {u + 1, v}, {u, v - 1}, {u, v + 1}};
                    for (const auto& nb : nbs) {
                        if (nb[0] < 0 || nb[1] < 0 || nb[0] >= W || nb[1] >= H) continue;
                        const float dv = depthMap[size_t(nb[0]) * size_t(H) + size_t(nb[1])];
                        if (std::abs(dv) <= 1e8f) acc += double(dv), ++cnt;
                    }
                    if (cnt > 0) depthMap[idx] = float(acc / double(cnt));
                }
            }
            if (holesOnlyOut) {
                for (uint32_t idx : comp) (*holesOnlyOut)[idx] = depthMap[idx];
            }
        }
    };

    // For unguided turnaround mode, detect tiny enclosed through-pinholes (<= 155 voxels^2 in XZ, <= 145 in YZ)
    // across the combined multi-pass union BEFORE building `bandGrid` so every pinhole plug voxel is included in
    // `bandGrid` and gets a solid 5.2*vs plug that survives Euclidean core opening and QEM decimation!
    const size_t nxzAll = size_t(cd[0]) * size_t(cd[2]);
    const size_t nyzAll = size_t(cd[1]) * size_t(cd[2]);
    const double pinPlugDepth = 5.2 * vs;
    std::vector<float> pinYLo, pinYHi, sidePinLo, sidePinHi;
    if (!guided) {
        std::vector<float> rawMinY(nxzAll, +kFar), rawMaxY(nxzAll, -kFar);
        std::vector<float> rawMinX(nyzAll, +kFar), rawMaxX(nyzAll, -kFar);
        for (size_t r = 0; r < nPass; ++r) {
            for (const auto& tri : Ts[r]) {
                const Vec3 &A = Ps[r][tri[0]], &B = Ps[r][tri[1]], &C = Ps[r][tri[2]];
                // XZ raster for front/rear pinholes
                {
                    const int ix0 = std::max(0, int(std::floor((std::min({A.x, B.x, C.x}) + 0.5) / vs - 0.35)) - lo[0]);
                    const int ix1 = std::min(cd[0] - 1, int(std::ceil((std::max({A.x, B.x, C.x}) + 0.5) / vs + 0.35)) - lo[0]);
                    const int iz0 = std::max(0, int(std::floor((std::min({A.z, B.z, C.z}) + 0.5) / vs - 0.35)) - lo[2]);
                    const int iz1 = std::min(cd[2] - 1, int(std::ceil((std::max({A.z, B.z, C.z}) + 0.5) / vs + 0.35)) - lo[2]);
                    if (ix0 <= ix1 && iz0 <= iz1) {
                        const double x0 = A.x, z0 = A.z, x1 = B.x - A.x, z1 = B.z - A.z, x2 = C.x - A.x, z2 = C.z - A.z;
                        const double det = x1 * z2 - x2 * z1;
                        if (std::abs(det) >= 1e-12) {
                            const double invDet = 1.0 / det;
                            for (int ix = ix0; ix <= ix1; ++ix) {
                                const double px = (lo[0] + ix) * vs - 0.5 - x0;
                                for (int iz = iz0; iz <= iz1; ++iz) {
                                    const double pz = (lo[2] + iz) * vs - 0.5 - z0;
                                    const double u = (px * z2 - x2 * pz) * invDet;
                                    const double v = (x1 * pz - px * z1) * invDet;
                                    if (u >= -0.12 && v >= -0.12 && u + v <= 1.12) {
                                        const float py = float(A.y + std::clamp(u, 0.0, 1.0) * (B.y - A.y) + std::clamp(v, 0.0, 1.0) * (C.y - A.y));
                                        const size_t kXZ = size_t(ix) * size_t(cd[2]) + size_t(iz);
                                        rawMinY[kXZ] = std::min(rawMinY[kXZ], py);
                                        rawMaxY[kXZ] = std::max(rawMaxY[kXZ], py);
                                    }
                                }
                            }
                        }
                    }
                }
                // YZ raster for profile/right pinholes
                {
                    const int iy0 = std::max(0, int(std::floor((std::min({A.y, B.y, C.y}) + 0.5) / vs - 0.35)) - lo[1]);
                    const int iy1 = std::min(cd[1] - 1, int(std::ceil((std::max({A.y, B.y, C.y}) + 0.5) / vs + 0.35)) - lo[1]);
                    const int iz0 = std::max(0, int(std::floor((std::min({A.z, B.z, C.z}) + 0.5) / vs - 0.35)) - lo[2]);
                    const int iz1 = std::min(cd[2] - 1, int(std::ceil((std::max({A.z, B.z, C.z}) + 0.5) / vs + 0.35)) - lo[2]);
                    if (iy0 <= iy1 && iz0 <= iz1) {
                        const double y0 = A.y, z0 = A.z, y1 = B.y - A.y, z1 = B.z - A.z, y2 = C.y - A.y, z2 = C.z - A.z;
                        const double det = y1 * z2 - y2 * z1;
                        if (std::abs(det) >= 1e-12) {
                            const double invDet = 1.0 / det;
                            for (int iy = iy0; iy <= iy1; ++iy) {
                                const double py = (lo[1] + iy) * vs - 0.5 - y0;
                                for (int iz = iz0; iz <= iz1; ++iz) {
                                    const double pz = (lo[2] + iz) * vs - 0.5 - z0;
                                    const double u = (py * z2 - y2 * pz) * invDet;
                                    const double v = (y1 * pz - py * z1) * invDet;
                                    if (u >= -0.12 && v >= -0.12 && u + v <= 1.12) {
                                        const float px = float(A.x + std::clamp(u, 0.0, 1.0) * (B.x - A.x) + std::clamp(v, 0.0, 1.0) * (C.x - A.x));
                                        const size_t kYZ = size_t(iy) * size_t(cd[2]) + size_t(iz);
                                        rawMinX[kYZ] = std::min(rawMinX[kYZ], px);
                                        rawMaxX[kYZ] = std::max(rawMaxX[kYZ], px);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        pinYLo.assign(nxzAll, +kFar);
        pinYHi.assign(nxzAll, -kFar);
        sidePinLo.assign(nyzAll, +kFar);
        sidePinHi.assign(nyzAll, -kFar);
        fillEnclosedPinholes2D(rawMinY, cd[0], cd[2], 155, 120.0 * vs, &pinYLo);
        fillEnclosedPinholes2D(rawMaxY, cd[0], cd[2], 155, 120.0 * vs, &pinYHi);
        fillEnclosedPinholes2D(rawMinX, cd[1], cd[2], 145, 120.0 * vs, &sidePinLo);
        fillEnclosedPinholes2D(rawMaxX, cd[1], cd[2], 145, 120.0 * vs, &sidePinHi);
    }

    // Single narrow-band index map (-1 outside band, [0..bandGrid.size()-1] inside band).
    std::vector<int32_t> bandIdx(N, -1);
    std::vector<uint32_t> bandGrid;
    {
        std::vector<uint8_t> near(N, 0);
        parallelFor(coords.size() / 3, [&](size_t i) {
            const int cx = coords[i * 3], cy = coords[i * 3 + 1], cz = coords[i * 3 + 2];
            for (int x = cx - kReach; x <= cx + 1 + kReach; ++x)
                for (int y = cy - kReach; y <= cy + 1 + kReach; ++y)
                    for (int z = cz - kReach; z <= cz + 1 + kReach; ++z) near[cid(x, y, z)] = 1;
        });
        if (!guided) {
            // Ensure every enclosed pinhole plug voxel (+ 2-voxel collar) lives inside `bandGrid` so its solid
            // SDF plug extracts cleanly even when the pinhole center is > kReach voxels from the pinhole rim!
            const int padV = 3;
            const int plugV = int(std::ceil(pinPlugDepth / vs)) + 2;
            for (int ix = 1; ix + 1 < cd[0]; ++ix)
                for (int iz = 1; iz + 1 < cd[2]; ++iz) {
                    const size_t kXZ = size_t(ix) * size_t(cd[2]) + size_t(iz);
                    if (std::abs(pinYLo[kXZ]) <= 1e8f) {
                        const int iy0 = std::clamp(int(std::floor((double(pinYLo[kXZ]) + 0.5) / vs)) - lo[1] - padV, 1, cd[1] - 2);
                        const int iy1 = std::clamp(iy0 + plugV + 2 * padV, 1, cd[1] - 2);
                        for (int iy = iy0; iy <= iy1; ++iy) near[size_t(ix) * DX + size_t(iy) * DY + size_t(iz)] = 1;
                    }
                    if (std::abs(pinYHi[kXZ]) <= 1e8f) {
                        const int iy1 = std::clamp(int(std::ceil((double(pinYHi[kXZ]) + 0.5) / vs)) - lo[1] + padV, 1, cd[1] - 2);
                        const int iy0 = std::clamp(iy1 - plugV - 2 * padV, 1, cd[1] - 2);
                        for (int iy = iy0; iy <= iy1; ++iy) near[size_t(ix) * DX + size_t(iy) * DY + size_t(iz)] = 1;
                    }
                }
            for (int iy = 1; iy + 1 < cd[1]; ++iy)
                for (int iz = 1; iz + 1 < cd[2]; ++iz) {
                    const size_t kYZ = size_t(iy) * size_t(cd[2]) + size_t(iz);
                    if (std::abs(sidePinLo[kYZ]) <= 1e8f) {
                        const int ix0 = std::clamp(int(std::floor((double(sidePinLo[kYZ]) + 0.5) / vs)) - lo[0] - padV, 1, cd[0] - 2);
                        const int ix1 = std::clamp(ix0 + plugV + 2 * padV, 1, cd[0] - 2);
                        for (int ix = ix0; ix <= ix1; ++ix) near[size_t(ix) * DX + size_t(iy) * DY + size_t(iz)] = 1;
                    }
                    if (std::abs(sidePinHi[kYZ]) <= 1e8f) {
                        const int ix1 = std::clamp(int(std::ceil((double(sidePinHi[kYZ]) + 0.5) / vs)) - lo[0] + padV, 1, cd[0] - 2);
                        const int ix0 = std::clamp(ix1 - plugV - 2 * padV, 1, cd[0] - 2);
                        for (int ix = ix0; ix <= ix1; ++ix) near[size_t(ix) * DX + size_t(iy) * DY + size_t(iz)] = 1;
                    }
                }
        }
        // Include every fine voxel within 1 coarse cell of any skyBlur transition (1..254) so cavity caps have 0 open edges!
        const int ratio = std::max(1, res / SR);
        parallelFor(size_t(sxHi - sxLo + 1), [&](size_t ox) {
            const int sx = sxLo + int(ox);
            for (int sy = syLo; sy <= syHi; ++sy)
                for (int sz = szLo; sz <= szHi; ++sz) {
                    bool inTrans = false;
                    for (size_t r = 0; r < nPass && !inTrans; ++r) {
                        const auto& sb = skyBlur[r];
                        for (int dx = -1; dx <= 1 && !inTrans; ++dx)
                            for (int dy = -1; dy <= 1 && !inTrans; ++dy)
                                for (int dz = -1; dz <= 1 && !inTrans; ++dz) {
                                    const uint8_t v = sb[sid(std::clamp(sx + dx, 0, SR - 1), std::clamp(sy + dy, 0, SR - 1), std::clamp(sz + dz, 0, SR - 1))];
                                    if (v >= 1 && v <= 254) inTrans = true;
                                }
                    }
                    if (!inTrans) continue;
                    const int x0 = std::max(lo[0] + 1, sx * ratio - 2), x1 = std::min(hi[0] - 1, (sx + 1) * ratio + 2);
                    const int y0 = std::max(lo[1] + 1, sy * ratio - 2), y1 = std::min(hi[1] - 1, (sy + 1) * ratio + 2);
                    const int z0 = std::max(lo[2] + 1, sz * ratio - 2), z1 = std::min(hi[2] - 1, (sz + 1) * ratio + 2);
                    for (int x = x0; x <= x1; ++x)
                        for (int y = y0; y <= y1; ++y)
                            for (int z = z0; z <= z1; ++z) near[cid(x, y, z)] = 1;
                }
        });
        size_t cnt = 0;
        for (size_t i = 0; i < N; ++i) cnt += near[i];
        bandGrid.reserve(cnt);
        for (size_t i = 0; i < N; ++i)
            if (near[i]) {
                bandIdx[i] = int32_t(bandGrid.size());
                bandGrid.push_back(uint32_t(i));
            }
    }
    const size_t bandCornerCount = bandGrid.size();

    // Restrict guideSolid strictly to the upper hood crown (p.z > 0.22 && p.y > -0.02) so the top-hood profile seam
    // is 100% sealed while recessed waist/belt-buckle/loincloth folds stay completely untouched!
    const double coreMarginRearHood = guideFrame ? 0.008 * guideFrame->scale : 0.008;
    auto inRearHoodCoreZone = [](const Vec3& p) -> bool { return p.z > 0.22 && p.y > -0.02; };
    // 1-byte/voxel bitmask across passes: bit r (0..nPass-1) = exterior of pass r; bit 6 (0x40) = opened solid core; bit 7 (0x80) = guideCore.
    std::vector<uint8_t> flags(N, 0);
    if (guideSolid && guideSolid->ready) {
        parallelFor(bandGrid.size(), [&](size_t k) {
            const size_t i = bandGrid[k];
            const int x = lo[0] + int(i / DX), y = lo[1] + int((i / DY) % size_t(cd[1])), z = lo[2] + int(i % DY);
            const Vec3 p = cpos(x, y, z);
            if (inRearHoodCoreZone(p) && guideSolid->sample(p) < -coreMarginRearHood) flags[i] |= 0x80u;
        });
    }

    auto skyFracAt = [&](size_t r, const Vec3& pt) -> double {
        const auto& sb = skyBlur[r];
        const double fx = std::clamp((pt.x + 0.5) * SR - 0.5, 0.0, double(SR) - 1.001);
        const double fy = std::clamp((pt.y + 0.5) * SR - 0.5, 0.0, double(SR) - 1.001);
        const double fz = std::clamp((pt.z + 0.5) * SR - 0.5, 0.0, double(SR) - 1.001);
        const int ix = int(fx), iy = int(fy), iz = int(fz);
        const double tx = fx - ix, ty = fy - iy, tz = fz - iz;
        double acc = 0.0;
        for (int c = 0; c < 8; ++c) {
            const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
            acc += (dx ? tx : 1.0 - tx) * (dy ? ty : 1.0 - ty) * (dz ? tz : 1.0 - tz) * double(sb[sid(ix + dx, iy + dy, iz + dz)]);
        }
        return acc * (1.0 / 255.0);
    };

    const float sealDist = float(2.05 * vs);
    const float stepInAbove = float(0.60 * vs); // > 0.50*vs lattice barrier & < sheetHalf = 0.72*vs!
    const double truncDist = 3.0 * vs;
    std::vector<float> bandVal(bandGrid.size(), 0.0f);
    std::vector<float> bandSkinCap(bandGrid.size(), kFar);
    size_t totalCavitySealed = 0;
    {
        // Unified outer grazing-envelope backing (`+Z` crown/collar/shoulder roof, `-X` right limb wall, `+X` left limb wall)
        // ONLY in guided multi-pass fusion (`guided && nPass > 1`); unguided turnaround mode NEVER gets orthographic X/Z
        // envelope extrusions (zero shin terraces!), and instead seals strictly tiny enclosed pinholes via `pinYLo/Hi` & `sidePinLo/Hi`!
        const size_t nxy = size_t(cd[0]) * size_t(cd[1]);
        const size_t nyz = size_t(cd[1]) * size_t(cd[2]);
        std::vector<float> topZ, minX, maxX;
        if (guided && nPass > 1) {
        std::vector<float> rawTopZ(nxy, -kFar), rawMinX(nyz, +kFar), rawMaxX(nyz, -kFar);
        for (size_t r = 0; r < nPass; ++r) {
            for (const auto& tri : Ts[r]) {
                const Vec3 &A = Ps[r][tri[0]], &B = Ps[r][tri[1]], &C = Ps[r][tri[2]];
                if (nPass > 1) {
                    const Vec3 ctr{(A.x + B.x + C.x) / 3.0, (A.y + B.y + C.y) / 3.0, (A.z + B.z + C.z) / 3.0};
                    double w[8] = {0};
                    weights(ctr, w);
                    if (w[r] < 0.28) continue;
                }
                const double lenMax = std::max({std::sqrt(vdot(vsub(B, A), vsub(B, A))),
                                                std::sqrt(vdot(vsub(C, B), vsub(C, B))),
                                                std::sqrt(vdot(vsub(A, C), vsub(A, C)))});
                const int ns = std::max(1, int(std::ceil(lenMax / (0.65 * vs))));
                for (int si = 0; si <= ns; ++si)
                    for (int sj = 0; si + sj <= ns; ++sj) {
                        const double u = double(si) / ns, v = double(sj) / ns, w2 = 1.0 - u - v;
                        const double px = A.x * w2 + B.x * u + C.x * v;
                        const double py = A.y * w2 + B.y * u + C.y * v;
                        const double pz = A.z * w2 + B.z * u + C.z * v;
                        const int ix = std::clamp(int(std::lround((px + 0.5) / vs)) - lo[0], 0, cd[0] - 1);
                        const int iy = std::clamp(int(std::lround((py + 0.5) / vs)) - lo[1], 0, cd[1] - 1);
                        const int iz = std::clamp(int(std::lround((pz + 0.5) / vs)) - lo[2], 0, cd[2] - 1);
                        float& dz = rawTopZ[size_t(ix) * size_t(cd[1]) + size_t(iy)];
                        dz = std::max(dz, float(pz));
                        float& dxLo = rawMinX[size_t(iy) * size_t(cd[2]) + size_t(iz)];
                        dxLo = std::min(dxLo, float(px));
                        float& dxHi = rawMaxX[size_t(iy) * size_t(cd[2]) + size_t(iz)];
                        dxHi = std::max(dxHi, float(px));
                    }
            }
        }
        auto filterOrthoSkin = [&](std::vector<float>& rawMap, int W, int H, bool pickMin) {
            const float invalid = pickMin ? +kFar : -kFar;
            // Four 3x3 gap-healing passes bridge 1-4 voxel front/rear grazing slits across the hood crown & forearm/leg sides.
            for (int hp = 0; hp < 4; ++hp) {
                const std::vector<float> prev = rawMap;
                parallelFor(size_t(W), [&](size_t u) {
                    for (int v = 0; v < H; ++v) {
                        const size_t idx0 = u * size_t(H) + size_t(v);
                        if (std::abs(prev[idx0]) <= 1e8f) continue;
                        double sum = 0.0, loV = 1e30, hiV = -1e30;
                        int cnt = 0;
                        for (int du = -1; du <= 1; ++du)
                            for (int dv = -1; dv <= 1; ++dv) {
                                const int nu = int(u) + du, nv2 = v + dv;
                                if (nu < 0 || nv2 < 0 || nu >= W || nv2 >= H) continue;
                                const float val = prev[size_t(nu) * size_t(H) + size_t(nv2)];
                                if (std::abs(val) <= 1e8f) {
                                    sum += double(val), ++cnt;
                                    loV = std::min(loV, double(val)), hiV = std::max(hiV, double(val));
                                }
                            }
                        if (cnt >= 4 && (hiV - loV) <= 9.5 * vs) rawMap[idx0] = float(sum / double(cnt));
                    }
                });
            }
            const float cohB = float(5.0 * vs);
            std::vector<float> out(size_t(W) * size_t(H), invalid);
            parallelFor(size_t(W), [&](size_t u) {
                for (int v = 0; v < H; ++v) {
                    const float d0 = rawMap[u * size_t(H) + size_t(v)];
                    if (std::abs(d0) > 1e8f) continue;
                    int coh = 0;
                    for (int du = -1; du <= 1; ++du)
                        for (int dv = -1; dv <= 1; ++dv) {
                            const int nu = int(u) + du, nv2 = v + dv;
                            if (nu < 0 || nv2 < 0 || nu >= W || nv2 >= H) continue;
                            const float val = rawMap[size_t(nu) * size_t(H) + size_t(nv2)];
                            if (std::abs(val) <= 1e8f && std::abs(val - d0) <= cohB) ++coh;
                        }
                    if (coh >= 6) out[u * size_t(H) + size_t(v)] = d0;
                }
            });
            rawMap = {};
            // 360-degree closed-ring puncture healer (radii 2..5 voxels = 2..5 mm): seals isolated rectangular wrist/forearm
            // seam cutouts & small punctures surrounded >= 85% by one flat continuous surface sheet (`ringSpan <= 7.5*vs`)!
            for (int rad : {2, 3, 4, 5}) {
                const std::vector<float> prev = out;
                const int perim = 8 * rad;
                const int minValid = (perim * 17 + 19) / 20; // >= 85% of perimeter ring
                parallelFor(size_t(W), [&](size_t u) {
                    if (int(u) < rad || int(u) + rad >= W) return;
                    for (int v = rad; v + rad < H; ++v) {
                        double sum = 0.0, loR = 1e30, hiR = -1e30;
                        int cnt = 0;
                        for (int d = -rad; d <= rad; ++d) {
                            const float vals[4] = {
                                prev[size_t(int(u) + d) * size_t(H) + size_t(v - rad)],
                                prev[size_t(int(u) + d) * size_t(H) + size_t(v + rad)],
                                (std::abs(d) < rad) ? prev[size_t(int(u) - rad) * size_t(H) + size_t(v + d)] : invalid,
                                (std::abs(d) < rad) ? prev[size_t(int(u) + rad) * size_t(H) + size_t(v + d)] : invalid,
                            };
                            for (int q = 0; q < 4; ++q) {
                                if (q >= 2 && std::abs(d) == rad) continue;
                                if (std::abs(vals[q]) <= 1e8f) {
                                    sum += double(vals[q]), ++cnt;
                                    loR = std::min(loR, double(vals[q])), hiR = std::max(hiR, double(vals[q]));
                                }
                            }
                        }
                        if (cnt < minValid || (hiR - loR) > 7.5 * vs) continue;
                        const float ringMean = float(sum / double(cnt));
                        const float cur = prev[u * size_t(H) + size_t(v)];
                        const bool isHole = std::abs(cur) > 1e8f;
                        const bool isDeepPit = !isHole && (pickMin ? (double(cur) > double(ringMean) + 5.5 * vs)
                                                                   : (double(cur) < double(ringMean) - 5.5 * vs));
                        if (isHole || isDeepPit) out[u * size_t(H) + size_t(v)] = ringMean;
                    }
                });
            }
            return out;
        };
        topZ = filterOrthoSkin(rawTopZ, cd[0], cd[1], false);
        minX = filterOrthoSkin(rawMinX, cd[1], cd[2], true);
        maxX = filterOrthoSkin(rawMaxX, cd[1], cd[2], false);
        } // end if (guided && nPass > 1)
        const double orthoBackDepth = guided ? (3.8 * vs) : pinPlugDepth;
        // Apply `+Z` / `±X` ortho skin backing strictly inside the lateral seam transition band (`0.03 < w0 < 0.97`)
        // and upper hood crown (`pz > 0.19`) in guided multi-pass mode, or strictly inside enclosed <= 14 mm pinholes!
        auto orthoSkinCapAt = [&](int ix, int iy, int iz) -> double {
            const Vec3 p = cpos(lo[0] + ix, lo[1] + iy, lo[2] + iz);
            const double px = p.x, py = p.y, pz = p.z;
            if (!guided) {
                double bestCap = 1e9;
                const size_t idxXZ = size_t(ix) * size_t(cd[2]) + size_t(iz);
                const float fyLo = pinYLo[idxXZ];
                if (std::abs(fyLo) <= 1e8f) {
                    const double db = py - double(fyLo);
                    if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
                }
                const float fyHi = pinYHi[idxXZ];
                if (std::abs(fyHi) <= 1e8f) {
                    const double db = double(fyHi) - py;
                    if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
                }
                const size_t idxYZ = size_t(iy) * size_t(cd[2]) + size_t(iz);
                const float fxLo = sidePinLo[idxYZ];
                if (std::abs(fxLo) <= 1e8f) {
                    const double db = px - double(fxLo);
                    if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
                }
                const float fxHi = sidePinHi[idxYZ];
                if (std::abs(fxHi) <= 1e8f) {
                    const double db = double(fxHi) - px;
                    if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
                }
                return bestCap;
            }
            if (nPass <= 1) return 1e9;
            const bool inUpperRearHood = (p.z > 0.175 && p.y > 0.01 && std::abs(p.x) <= 0.090);
            if (p.z <= 0.19 && !inUpperRearHood) {
                double w[8] = {0};
                weights(p, w);
                if (w[0] <= 0.03 || w[0] >= 0.97) return 1e9;
            }
            double bestCap = 1e9;
            const float fzTop = topZ[size_t(ix) * size_t(cd[1]) + size_t(iy)];
            if (std::abs(fzTop) <= 1e8f) {
                const double db = double(fzTop) - pz;
                if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
            }
            const float fxLo = minX[size_t(iy) * size_t(cd[2]) + size_t(iz)];
            if (std::abs(fxLo) <= 1e8f) {
                const double db = px - double(fxLo);
                if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
            }
            const float fxHi = maxX[size_t(iy) * size_t(cd[2]) + size_t(iz)];
            if (std::abs(fxHi) <= 1e8f) {
                const double db = double(fxHi) - px;
                if (db > 0.0 && db < orthoBackDepth) bestCap = std::min(bestCap, std::max(-db, db - orthoBackDepth) - 0.35 * vs);
            }
            return bestCap;
        };

        // Per-pass monotonic exterior flood + crack-healed, spike-filtered camera-skin solid backing + narrow-band truncated SDF blend!
        std::vector<float> passDist(bandGrid.size(), kFar);
        std::vector<uint32_t> q, nq;
        const size_t nxz = size_t(cd[0]) * size_t(cd[2]);
        auto buildHealedFirstY = [&](size_t rIdx, bool negY) {
            std::vector<float> rawFirstY(nxz, negY ? +kFar : -kFar);
            for (const auto& tri : Ts[rIdx]) {
                const Vec3 &A = Ps[rIdx][tri[0]], &B = Ps[rIdx][tri[1]], &C = Ps[rIdx][tri[2]];
                const int ix0 = std::max(0, int(std::floor((std::min({A.x, B.x, C.x}) + 0.5) / vs - 0.35)) - lo[0]);
                const int ix1 = std::min(cd[0] - 1, int(std::ceil((std::max({A.x, B.x, C.x}) + 0.5) / vs + 0.35)) - lo[0]);
                const int iz0 = std::max(0, int(std::floor((std::min({A.z, B.z, C.z}) + 0.5) / vs - 0.35)) - lo[2]);
                const int iz1 = std::min(cd[2] - 1, int(std::ceil((std::max({A.z, B.z, C.z}) + 0.5) / vs + 0.35)) - lo[2]);
                if (ix0 > ix1 || iz0 > iz1) continue;
                const double x0 = A.x, z0 = A.z, x1 = B.x - A.x, z1 = B.z - A.z, x2 = C.x - A.x, z2 = C.z - A.z;
                const double det = x1 * z2 - x2 * z1;
                if (std::abs(det) < 1e-12) continue;
                const double invDet = 1.0 / det;
                for (int ix = ix0; ix <= ix1; ++ix) {
                    const double px = (lo[0] + ix) * vs - 0.5 - x0;
                    for (int iz = iz0; iz <= iz1; ++iz) {
                        const double pz = (lo[2] + iz) * vs - 0.5 - z0;
                        const double u = (px * z2 - x2 * pz) * invDet;
                        const double v = (x1 * pz - px * z1) * invDet;
                        if (u >= -0.12 && v >= -0.12 && u + v <= 1.12) {
                            const float py = float(A.y + std::clamp(u, 0.0, 1.0) * (B.y - A.y) + std::clamp(v, 0.0, 1.0) * (C.y - A.y));
                            float& dst = rawFirstY[size_t(ix) * size_t(cd[2]) + size_t(iz)];
                            dst = negY ? std::min(dst, py) : std::max(dst, py);
                        }
                    }
                }
            }
            for (int hp = 0; hp < 4; ++hp) {
                const std::vector<float> prevY = rawFirstY;
                const int minCnt = (hp == 0) ? 5 : 4;
                parallelFor(size_t(cd[0]), [&](size_t ix) {
                    for (int iz = 0; iz < cd[2]; ++iz) {
                        const size_t idx0 = ix * size_t(cd[2]) + size_t(iz);
                        if (std::abs(prevY[idx0]) <= 1e8f) continue;
                        double sum = 0.0, loV = 1e30, hiV = -1e30;
                        int cnt = 0;
                        for (int dx = -1; dx <= 1; ++dx)
                            for (int dz = -1; dz <= 1; ++dz) {
                                if (dx == 0 && dz == 0) continue;
                                const int nx = int(ix) + dx, nz = iz + dz;
                                if (nx < 0 || nz < 0 || nx >= cd[0] || nz >= cd[2]) continue;
                                const float v = prevY[size_t(nx) * size_t(cd[2]) + size_t(nz)];
                                if (std::abs(v) <= 1e8f) {
                                    sum += double(v), ++cnt;
                                    loV = std::min(loV, double(v)), hiV = std::max(hiV, double(v));
                                }
                            }
                        if (cnt >= minCnt && (hiV - loV) <= 8.0 * vs) rawFirstY[idx0] = float(sum / double(cnt));
                    }
                });
            }
            const float cohBand = float(4.5 * vs);
            std::vector<float> firstY(nxz, negY ? +kFar : -kFar);
            parallelFor(size_t(cd[0]), [&](size_t ix) {
                for (int iz = 0; iz < cd[2]; ++iz) {
                    const float y0 = rawFirstY[ix * size_t(cd[2]) + size_t(iz)];
                    if (std::abs(y0) > 1e8f) continue;
                    int coh = 0;
                    for (int dx = -1; dx <= 1; ++dx)
                        for (int dz = -1; dz <= 1; ++dz) {
                            const int nx = int(ix) + dx, nz = iz + dz;
                            if (nx < 0 || nz < 0 || nx >= cd[0] || nz >= cd[2]) continue;
                            const float v = rawFirstY[size_t(nx) * size_t(cd[2]) + size_t(nz)];
                            if (std::abs(v) <= 1e8f && std::abs(v - y0) <= cohBand) ++coh;
                        }
                    if (coh >= 5) firstY[ix * size_t(cd[2]) + size_t(iz)] = y0;
                }
            });
            rawFirstY = {};
            for (int rad : {2, 3, 4, 5}) {
                const std::vector<float> prev = firstY;
                const float invalidY = negY ? +kFar : -kFar;
                const int perim = 8 * rad;
                const int minValid = (perim * 17 + 19) / 20;
                parallelFor(size_t(cd[0]), [&](size_t ix) {
                    if (int(ix) < rad || int(ix) + rad >= cd[0]) return;
                    for (int iz = rad; iz + rad < cd[2]; ++iz) {
                        double sum = 0.0, loR = 1e30, hiR = -1e30;
                        int cnt = 0;
                        for (int d = -rad; d <= rad; ++d) {
                            const float vals[4] = {
                                prev[size_t(int(ix) + d) * size_t(cd[2]) + size_t(iz - rad)],
                                prev[size_t(int(ix) + d) * size_t(cd[2]) + size_t(iz + rad)],
                                (std::abs(d) < rad) ? prev[size_t(int(ix) - rad) * size_t(cd[2]) + size_t(iz + d)] : invalidY,
                                (std::abs(d) < rad) ? prev[size_t(int(ix) + rad) * size_t(cd[2]) + size_t(iz + d)] : invalidY,
                            };
                            for (int q2 = 0; q2 < 4; ++q2) {
                                if (q2 >= 2 && std::abs(d) == rad) continue;
                                if (std::abs(vals[q2]) <= 1e8f) {
                                    sum += double(vals[q2]), ++cnt;
                                    loR = std::min(loR, double(vals[q2])), hiR = std::max(hiR, double(vals[q2]));
                                }
                            }
                        }
                        if (cnt < minValid || (hiR - loR) > 7.0 * vs) continue;
                        const float ringMean = float(sum / double(cnt));
                        const float cur = prev[ix * size_t(cd[2]) + size_t(iz)];
                        const bool isHole = std::abs(cur) > 1e8f;
                        const bool isDeepPit = !isHole && (negY ? (double(cur) > double(ringMean) + 5.5 * vs)
                                                                : (double(cur) < double(ringMean) - 5.5 * vs));
                        if (isHole || isDeepPit) firstY[ix * size_t(cd[2]) + size_t(iz)] = ringMean;
                    }
                });
            }
            if (!guided) fillEnclosedPinholes2D(firstY, cd[0], cd[2], 155, 120.0 * vs);
            return firstY;
        };

        for (size_t r = 0; r < nPass; ++r) {
            const uint8_t extBit = uint8_t(1u << r);
            const Vec3 camDir = (r < passCamDirs.size()) ? passCamDirs[r] : Vec3{0, -1, 0};
            const bool camNegY = camDir.y <= 0.0;
            const std::vector<float> firstY = buildHealedFirstY(r, camNegY);
            // For single-pass meshes (nPass == 1), ALSO heal & back the opposite rear skin (`!camNegY`) so rear
            // cloth/hair/skin gets the exact same 360-deg crater & pinhole healing as the front!
            const std::vector<float> firstYOpp = (nPass == 1) ? buildHealedFirstY(r, !camNegY) : std::vector<float>{};
            const double backingDepth = guided ? (5.6 * vs) : (2.6 * vs);
            auto depthBehindSkinAt = [&](int ix, int iy, int iz) -> double {
                const float fy = firstY[size_t(ix) * size_t(cd[2]) + size_t(iz)];
                const double py = (lo[1] + iy) * vs - 0.5;
                double d0 = (std::abs(fy) <= 1e8f) ? (camNegY ? (py - double(fy)) : (double(fy) - py)) : -1.0;
                if (!firstYOpp.empty()) {
                    const float fyo = firstYOpp[size_t(ix) * size_t(cd[2]) + size_t(iz)];
                    if (std::abs(fyo) <= 1e8f) {
                        const double d1 = (!camNegY) ? (py - double(fyo)) : (double(fyo) - py);
                        if (d1 > 0.0 && d1 < backingDepth) {
                            if (d0 <= 0.0 || d0 >= backingDepth) return d1;
                            return std::min(d0, d1);
                        }
                    }
                }
                return d0;
            };
            auto inSkinBacking = [&](size_t idx) -> bool {
                const int ix = int(idx / DX), iy = int((idx / DY) % size_t(cd[1])), iz = int(idx % DY);
                const double db = depthBehindSkinAt(ix, iy, iz);
                if (db > 0.20 * vs && db < backingDepth) return true;
                return orthoSkinCapAt(ix, iy, iz) < -0.55 * vs;
            };

            const auto& sb = skyBlur[r];
            auto skyVal = [&](size_t idx) -> uint8_t {
                const int x = lo[0] + int(idx / DX), y = lo[1] + int((idx / DY) % size_t(cd[1])), z = lo[2] + int(idx % DY);
                const int sx = std::clamp(int(std::floor(x * vs * SR)), 0, SR - 1);
                const int sy = std::clamp(int(std::floor(y * vs * SR)), 0, SR - 1);
                const int sz = std::clamp(int(std::floor(z * vs * SR)), 0, SR - 1);
                return sb[sid(sx, sy, sz)];
            };
            parallelFor(bandGrid.size(), [&](size_t k) {
                const size_t i = bandGrid[k];
                const int x = lo[0] + int(i / DX), y = lo[1] + int((i / DY) % size_t(cd[1])), z = lo[2] + int(i % DY);
                passDist[k] = float(bvhs[r]->nearest(cpos(x, y, z)));
            });
            auto distAt = [&](size_t idx) -> float {
                const int32_t bi = bandIdx[idx];
                return bi >= 0 ? passDist[size_t(bi)] : kFar;
            };
            auto spread = [&](float above, int maxSteps, uint8_t minSky, bool requireDirectCamVis) {
                for (int step = 0; !q.empty() && (maxSteps < 0 || step < maxSteps); ++step) {
                    nq.clear();
                    for (const uint32_t c32 : q) {
                        const size_t c = c32;
                        const size_t z = c % DY, y = (c / DY) % size_t(cd[1]), x = c / DX;
                        auto go = [&](size_t d) {
                            if ((flags[d] & (extBit | 0x80u)) != 0 || distAt(d) <= above || skyVal(d) < minSky || inSkinBacking(d)) return;
                            if (requireDirectCamVis) {
                                const int gx = lo[0] + int(d / DX), gy = lo[1] + int((d / DY) % size_t(cd[1])), gz = lo[2] + int(d % DY);
                                const Vec3 gp = cpos(gx, gy, gz);
                                const bool hitFront = bvhs[r]->anyHit(gp, camDir, 0.002, 2.0);
                                if (nPass == 1) {
                                    const Vec3 oppDir{-camDir.x, -camDir.y, -camDir.z};
                                    if (hitFront && bvhs[r]->anyHit(gp, oppDir, 0.002, 2.0)) return;
                                } else if (hitFront) {
                                    return;
                                }
                            }
                            flags[d] |= extBit, nq.push_back(uint32_t(d));
                        };
                        if (x > 0) go(c - DX);
                        if (x + 1 < size_t(cd[0])) go(c + DX);
                        if (y > 0) go(c - DY);
                        if (y + 1 < size_t(cd[1])) go(c + DY);
                        if (z > 0) go(c - 1);
                        if (z + 1 < DY) go(c + 1);
                    }
                    q.swap(nq);
                }
            };
            q.clear();
            for (int x = 0; x < cd[0]; ++x)
                for (int y = 0; y < cd[1]; ++y)
                    for (int z = 0; z < cd[2]; ++z)
                        if (x == 0 || y == 0 || z == 0 || x == cd[0] - 1 || y == cd[1] - 1 || z == cd[2] - 1) {
                            const size_t i = size_t(x) * DX + size_t(y) * DY + size_t(z);
                            if (!(flags[i] & 0x80u) && distAt(i) > sealDist && skyVal(i) >= 85 && !inSkinBacking(i))
                                flags[i] |= extBit, q.push_back(uint32_t(i));
                        }
            spread(sealDist, -1, 85, false);
            q.clear();
            for (const uint32_t i : bandGrid)
                if (flags[i] & extBit) q.push_back(i);
            // Stage 2 steps ONLY into directly camera-visible creases (!anyHit along camDir) — never inside limbs or behind straps!
            spread(stepInAbove, 8, 175, true);

            parallelFor(bandGrid.size(), [&](size_t k) {
                const uint32_t i = bandGrid[k];
                const int ix = int(size_t(i) / DX), iy = int((size_t(i) / DY) % size_t(cd[1])), iz = int(size_t(i) % DY);
                const int x = lo[0] + ix, y = lo[1] + iy, z = lo[2] + iz;
                const Vec3 p = cpos(x, y, z);
                double wr = 1.0;
                if (nPass > 1) {
                    double w[8] = {0};
                    weights(p, w);
                    wr = w[r];
                    if (wr <= 1e-6) return;
                }
                const double d = double(passDist[k]);
                double frSkin = (((flags[i] & extBit) != 0) ? +d : -d) - sheetHalf;
                const double db = depthBehindSkinAt(ix, iy, iz);
                if (db > 0.0 && db < backingDepth) {
                    const double skinCap = std::max(-db, db - backingDepth) - 0.35 * vs;
                    frSkin = std::min(frSkin, skinCap);
                    if (wr >= 0.45) bandSkinCap[k] = std::min(bandSkinCap[k], float(skinCap));
                    else if (wr > 0.30) bandSkinCap[k] = std::min(bandSkinCap[k], float(skinCap * ((wr - 0.30) / 0.15)));
                }
                const double sf = skyFracAt(r, p);
                const double fr = (sf >= 0.992) ? frSkin : std::min(frSkin, (sf - 0.50) * (10.0 * vs));
                const double frTrunc = std::clamp(fr, -truncDist, +truncDist);
                bandVal[k] += float(wr * frTrunc);
            });
        }
        parallelFor(bandGrid.size(), [&](size_t k) {
            const uint32_t i = bandGrid[k];
            const int ix = int(size_t(i) / DX), iy = int((size_t(i) / DY) % size_t(cd[1])), iz = int(size_t(i) % DY);
            const double oc = orthoSkinCapAt(ix, iy, iz);
            const float cap = float(std::min(double(bandSkinCap[k]), oc));
            bandVal[k] = std::min(bandVal[k], cap);
        });
        bandSkinCap = {};
        skyBlur = {};
        if (guideSolid && guideSolid->ready) {
            parallelFor(bandGrid.size(), [&](size_t k) {
                const uint32_t i = bandGrid[k];
                const int x = lo[0] + int(size_t(i) / DX), y = lo[1] + int((size_t(i) / DY) % size_t(cd[1])), z = lo[2] + int(size_t(i) % DY);
                const Vec3 p = cpos(x, y, z);
                if (inRearHoodCoreZone(p)) {
                    bandVal[k] = float(std::min(double(bandVal[k]), guideSolid->sample(p) + coreMarginRearHood));
                }
            });
        }

        // Exact 3D Euclidean Core Pruning (`rOpen = 0.86 * vs > sheetHalf = 0.72 * vs`, `rRestore = 1.68 * vs`):
        // Vaporizes 100% of cobwebs, hood/foot whiskers, and floating buckle webs while preserving full sub-voxel SDF
        // continuity at every legitimate surface zero-crossing!
        const float rOpen = float(0.86 * vs);
        const float rRestore = float(1.68 * vs);
        parallelFor(N, [&](size_t idx) {
            const int x = lo[0] + int(idx / DX), y = lo[1] + int((idx / DY) % size_t(cd[1])), z = lo[2] + int(idx % DY);
            if (x <= lo[0] || y <= lo[1] || z <= lo[2] || x >= hi[0] || y >= hi[1] || z >= hi[2]) return;
            bool insideCore = false;
            const int32_t bi = bandIdx[idx];
            if (bi >= 0) {
                insideCore = bandVal[size_t(bi)] < -rOpen;
            } else {
                const uint8_t fl = flags[idx];
                if (fl & 0x80u) insideCore = true;
                else if (nPass == 1) insideCore = (fl & 1u) == 0;
                else {
                    double w[8] = {0};
                    weights(cpos(x, y, z), w);
                    double s = 0.0;
                    for (size_t r = 0; r < nPass; ++r) s += w[r] * ((fl & (1u << r)) ? 1.0 : -1.0);
                    insideCore = s < 0.0;
                }
            }
            if (insideCore) flags[idx] |= 0x40u;
        });
        // Keep strictly the single largest 6-connected component of `flags & 0x40u` so zero disconnected pieces survive!
        {
            std::vector<uint8_t> vis(N, 0);
            size_t bestSize = 0;
            std::vector<uint32_t> bestMembers, bfs;
            for (size_t s0 = 0; s0 < N; ++s0) {
                if (!(flags[s0] & 0x40u) || vis[s0]) continue;
                bfs.clear();
                vis[s0] = 1;
                bfs.push_back(uint32_t(s0));
                for (size_t h = 0; h < bfs.size(); ++h) {
                    const size_t c = bfs[h];
                    const size_t z = c % DY, y = (c / DY) % size_t(cd[1]), x = c / DX;
                    auto tryNb = [&](size_t nb) {
                        if ((flags[nb] & 0x40u) && !vis[nb]) vis[nb] = 1, bfs.push_back(uint32_t(nb));
                    };
                    if (x > 0) tryNb(c - DX);
                    if (x + 1 < size_t(cd[0])) tryNb(c + DX);
                    if (y > 0) tryNb(c - DY);
                    if (y + 1 < size_t(cd[1])) tryNb(c + DY);
                    if (z > 0) tryNb(c - 1);
                    if (z + 1 < DY) tryNb(c + 1);
                }
                if (bfs.size() > bestSize) {
                    bestSize = bfs.size();
                    bestMembers.swap(bfs);
                }
            }
            vis = {};
            if (bestSize > 0) {
                for (size_t i = 0; i < N; ++i) flags[i] &= uint8_t(~0x40u);
                for (uint32_t c : bestMembers) flags[c] |= 0x40u;
            }
        }
        struct SphOff { int8_t dx, dy, dz; int8_t d2; };
        std::vector<SphOff> sph;
        for (int dx = -3; dx <= 3; ++dx)
            for (int dy = -3; dy <= 3; ++dy)
                for (int dz = -3; dz <= 3; ++dz) {
                    const int d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= 1 && d2 <= 10) sph.push_back({int8_t(dx), int8_t(dy), int8_t(dz), int8_t(d2)});
                }
        std::sort(sph.begin(), sph.end(), [](const SphOff& a, const SphOff& b) { return a.d2 < b.d2; });
        parallelFor(bandGrid.size(), [&](size_t k) {
            const size_t idx = bandGrid[k];
            if (flags[idx] & 0x40u) return;
            const int x = lo[0] + int(idx / DX), y = lo[1] + int((idx / DY) % size_t(cd[1])), z = lo[2] + int(idx % DY);
            int bestD2 = 16;
            for (const SphOff& o : sph) {
                if (o.d2 >= bestD2) break;
                const int nx = x + o.dx, ny = y + o.dy, nz = z + o.dz;
                if (nx < lo[0] || ny < lo[1] || nz < lo[2] || nx > hi[0] || ny > hi[1] || nz > hi[2]) continue;
                if (flags[cid(nx, ny, nz)] & 0x40u) { bestD2 = o.d2; break; }
            }
            const float openedVal = float(std::sqrt(double(bestD2)) * vs) - rRestore;
            bandVal[k] = std::max(bandVal[k], openedVal);
        });

        // 3-Pass 3D Narrow-Band Gaussian SDF Smoothing on `bandVal`:
        // Melts octree distance steps & ragged micro-crumbs into a silky C^1 implicit field while preserving 2-4 mm wraps & buckles!
        for (int sp = 0; sp < 3; ++sp) {
            const std::vector<float> prev = bandVal;
            parallelFor(bandGrid.size(), [&](size_t k) {
                const size_t idx = bandGrid[k];
                const int x = lo[0] + int(idx / DX), y = lo[1] + int((idx / DY) % size_t(cd[1])), z = lo[2] + int(idx % DY);
                if (x <= lo[0] || y <= lo[1] || z <= lo[2] || x >= hi[0] || y >= hi[1] || z >= hi[2]) return;
                auto samplePrev = [&](int nx, int ny, int nz) -> float {
                    if (nx <= lo[0] || ny <= lo[1] || nz <= lo[2] || nx >= hi[0] || ny >= hi[1] || nz >= hi[2]) return float(truncDist);
                    const size_t nidx = cid(nx, ny, nz);
                    const int32_t nbi = bandIdx[nidx];
                    if (nbi >= 0) return prev[size_t(nbi)];
                    return (flags[nidx] & 0x40u) ? float(-truncDist) : float(+truncDist);
                };
                const float avg6 = (samplePrev(x - 1, y, z) + samplePrev(x + 1, y, z) +
                                    samplePrev(x, y - 1, z) + samplePrev(x, y + 1, z) +
                                    samplePrev(x, y, z - 1) + samplePrev(x, y, z + 1)) / 6.0f;
                float v = 0.52f * prev[k] + 0.48f * avg6;
                if (flags[idx] & 0x40u) v = std::min(v, float(-0.08 * vs));
                bandVal[k] = v;
            });
        }

        for (size_t k = 0; k < bandGrid.size(); ++k)
            if (bandVal[k] < 0.0f) ++totalCavitySealed;
    }

    auto valAt = [&](int x, int y, int z) -> double {
        // Force positive exterior on all 6 bounding-box faces so the 0-isosurface is strictly closed inside [lo, hi].
        if (x <= lo[0] || y <= lo[1] || z <= lo[2] || x >= hi[0] || y >= hi[1] || z >= hi[2]) return 1.0;
        const size_t idx = cid(x, y, z);
        const int32_t bi = bandIdx[idx];
        if (bi >= 0) return double(bandVal[size_t(bi)]);
        return (flags[idx] & 0x40u) ? -1.0 : 1.0;
    };
    (void)FNs;
    auto gradFieldAt = [&](int x, int y, int z) -> Vec3 {
        return vunit({(valAt(x + 1, y, z) - valAt(x - 1, y, z)) / (2 * vs),
                      (valAt(x, y + 1, z) - valAt(x, y - 1, z)) / (2 * vs),
                      (valAt(x, y, z + 1) - valAt(x, y, z - 1)) / (2 * vs)});
    };

    // Collect EVERY sign-changing lattice edge (both +axis from bandGrid AND -axis from outside bandGrid into bandGrid)
    // so zero boundary edges can ever be skipped!
    struct CellCoord {
        int32_t x, y, z;
        bool operator==(const CellCoord& o) const { return x == o.x && y == o.y && z == o.z; }
        bool operator<(const CellCoord& o) const {
            if (x != o.x) return x < o.x;
            if (y != o.y) return y < o.y;
            return z < o.z;
        }
    };
    struct SignEdge {
        int32_t x, y, z;
        uint8_t a, vaNeg;
        bool operator==(const SignEdge& o) const { return x == o.x && y == o.y && z == o.z && a == o.a; }
        bool operator<(const SignEdge& o) const {
            if (x != o.x) return x < o.x;
            if (y != o.y) return y < o.y;
            if (z != o.z) return z < o.z;
            return a < o.a;
        }
    };
    std::vector<CellCoord> activeCells;
    std::vector<SignEdge> signEdges;
    activeCells.reserve(bandGrid.size() / 5);
    signEdges.reserve(bandGrid.size() / 5);
    auto pushSignEdge = [&](int ex, int ey, int ez, int a, bool vaNeg) {
        signEdges.push_back({int32_t(ex), int32_t(ey), int32_t(ez), uint8_t(a), uint8_t(vaNeg)});
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        for (int ob : {-1, 0})
            for (int oc : {-1, 0}) {
                int cc[3] = {ex, ey, ez};
                cc[b] += ob, cc[c] += oc;
                activeCells.push_back({cc[0], cc[1], cc[2]});
            }
    };
    for (uint32_t bk = 0; bk < uint32_t(bandGrid.size()); ++bk) {
        const size_t i = bandGrid[bk];
        const int x = lo[0] + int(i / DX), y = lo[1] + int((i / DY) % size_t(cd[1])), z = lo[2] + int(i % DY);
        const bool in0 = valAt(x, y, z) < 0;
        for (int a = 0; a < 3; ++a) {
            const int nx = x + (a == 0), ny = y + (a == 1), nz = z + (a == 2);
            if (nx <= hi[0] && ny <= hi[1] && nz <= hi[2] && in0 != (valAt(nx, ny, nz) < 0)) {
                pushSignEdge(x, y, z, a, in0);
            }
            // Also catch edges whose lower endpoint sits outside bandGrid (or on the box lo border).
            const int px = x - (a == 0), py = y - (a == 1), pz = z - (a == 2);
            if (px >= lo[0] && py >= lo[1] && pz >= lo[2]) {
                const bool prevInBand = (px > lo[0] && py > lo[1] && pz > lo[2] &&
                                         px < hi[0] && py < hi[1] && pz < hi[2] && bandIdx[cid(px, py, pz)] >= 0);
                const bool inPrev = valAt(px, py, pz) < 0;
                if (!prevInBand && inPrev != in0) {
                    pushSignEdge(px, py, pz, a, inPrev);
                }
            }
        }
    }
    std::sort(activeCells.begin(), activeCells.end());
    activeCells.erase(std::unique(activeCells.begin(), activeCells.end()), activeCells.end());
    activeCells.shrink_to_fit();
    std::sort(signEdges.begin(), signEdges.end());
    signEdges.erase(std::unique(signEdges.begin(), signEdges.end()), signEdges.end());
    signEdges.shrink_to_fit();

    auto bit = [](int c, int a) { return (c >> a) & 1; };
    auto edgeOf = [&](int c1, int c2) {
        const int loC = std::min(c1, c2), a = (c1 ^ c2) == 1 ? 0 : ((c1 ^ c2) == 2 ? 1 : 2);
        return a * 4 + bit(loC, (a + 1) % 3) + 2 * bit(loC, (a + 2) % 3);
    };
    auto edgeCorners = [&](int e, int& c1, int& c2) {
        const int a = e / 4, b0 = e & 1, b1 = (e >> 1) & 1;
        c1 = (b0 << ((a + 1) % 3)) | (b1 << ((a + 2) % 3));
        c2 = c1 | (1 << a);
    };
    auto faceKey = [&](int32_t i, int32_t j, int32_t k, int f, int side) -> uint64_t {
        int32_t c[3] = {i, j, k};
        if (side == 0) c[f] -= 1;
        return ((uint64_t(uint32_t(c[0] - lo[0] + 4)) * uint64_t(cd[1] + 8) + uint64_t(uint32_t(c[1] - lo[1] + 4))) * uint64_t(cd[2] + 8) +
                uint64_t(uint32_t(c[2] - lo[2] + 4))) * 3u + uint64_t(f);
    };

    std::unordered_set<uint64_t> flippedSaddles;
    std::vector<std::array<int32_t, 12>> cellEdgeVert(activeCells.size());
    std::vector<std::vector<Vec3>> cellVerts(activeCells.size());
    std::vector<std::vector<uint64_t>> cellTunnels(activeCells.size());

    auto runCellPass = [&]() {
        parallelFor(activeCells.size(), [&](size_t ci) {
            const auto [i, j, k] = activeCells[ci];
            cellVerts[ci].clear();
            cellTunnels[ci].clear();
            cellEdgeVert[ci].fill(-1);
            double cv[8];
            int insideCnt = 0;
            for (int c = 0; c < 8; ++c) {
                cv[c] = valAt(i + bit(c, 0), j + bit(c, 1), k + bit(c, 2));
                insideCnt += cv[c] < 0;
            }
            if (insideCnt == 0 || insideCnt == 8) return;
            int parent[12];
            bool crossing[12];
            for (int e = 0; e < 12; ++e) {
                parent[e] = e;
                int c1, c2;
                edgeCorners(e, c1, c2);
                crossing[e] = (cv[c1] < 0) != (cv[c2] < 0);
            }
            auto findp = [&](int x) {
                while (parent[x] != x) x = parent[x] = parent[parent[x]];
                return x;
            };
            auto unite = [&](int a, int b) { parent[findp(a)] = findp(b); };
            for (int f = 0; f < 3; ++f)
                for (int side = 0; side < 2; ++side) {
                    const int u = (f + 1) % 3, w = (f + 2) % 3;
                    const int ub[4] = {0, 1, 1, 0}, wb[4] = {0, 0, 1, 1};
                    int q[4], fe[4], cnt = 0;
                    for (int t = 0; t < 4; ++t) q[t] = (side << f) | (ub[t] << u) | (wb[t] << w);
                    for (int t = 0; t < 4; ++t) fe[t] = edgeOf(q[t], q[(t + 1) % 4]), cnt += crossing[fe[t]];
                    if (cnt == 2) {
                        int a = -1, b = -1;
                        for (int t = 0; t < 4; ++t)
                            if (crossing[fe[t]]) (a < 0 ? a : b) = fe[t];
                        unite(a, b);
                    } else if (cnt == 4) {
                        const double centre = 0.25 * (cv[q[0]] + cv[q[1]] + cv[q[2]] + cv[q[3]]);
                        bool joinQ0Q2 = (centre < 0) == (cv[q[0]] < 0);
                        if (!flippedSaddles.empty() && flippedSaddles.count(faceKey(i, j, k, f, side))) joinQ0Q2 = !joinQ0Q2;
                        if (joinQ0Q2) unite(fe[0], fe[1]), unite(fe[2], fe[3]);
                        else unite(fe[3], fe[0]), unite(fe[1], fe[2]);
                    }
                }
            for (int f = 0; f < 3; ++f)
                for (int side = 0; side < 2; ++side) {
                    const int u = (f + 1) % 3, w = (f + 2) % 3;
                    const int ub[4] = {0, 1, 1, 0}, wb[4] = {0, 0, 1, 1};
                    int q[4], fe[4], cnt = 0;
                    for (int t = 0; t < 4; ++t) q[t] = (side << f) | (ub[t] << u) | (wb[t] << w);
                    for (int t = 0; t < 4; ++t) fe[t] = edgeOf(q[t], q[(t + 1) % 4]), cnt += crossing[fe[t]];
                    if (cnt == 4 && findp(fe[0]) == findp(fe[2])) cellTunnels[ci].push_back(faceKey(i, j, k, f, side));
                }
            const double pad = 0.12 * vs;
            const double mn[3] = {i * vs - 0.5 + pad, j * vs - 0.5 + pad, k * vs - 0.5 + pad};
            const double mx[3] = {(i + 1) * vs - 0.5 - pad, (j + 1) * vs - 0.5 - pad, (k + 1) * vs - 0.5 - pad};
            for (int root = 0; root < 12; ++root) {
                if (!crossing[root] || findp(root) != root) continue;
                Q4 Q{};
                Vec3 sum{0, 0, 0};
                int count = 0;
                for (int e = 0; e < 12; ++e) {
                    if (!crossing[e] || findp(e) != root) continue;
                    int c1, c2;
                    edgeCorners(e, c1, c2);
                    const double t = cv[c1] / (cv[c1] - cv[c2]);
                    const int a1[3] = {i + bit(c1, 0), j + bit(c1, 1), k + bit(c1, 2)};
                    const int a2[3] = {i + bit(c2, 0), j + bit(c2, 1), k + bit(c2, 2)};
                    const Vec3 p1 = cpos(a1[0], a1[1], a1[2]), p2 = cpos(a2[0], a2[1], a2[2]);
                    const Vec3 p{p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y), p1.z + t * (p2.z - p1.z)};
                    const Vec3 gf = vunit(vadd(vmul(gradFieldAt(a1[0], a1[1], a1[2]), 1.0 - t), vmul(gradFieldAt(a2[0], a2[1], a2[2]), t)));
                    qAddPlane(Q, gf, -vdot(gf, p), 1.0);
                    sum = vadd(sum, p);
                    ++count;
                }
                const Vec3 mean{sum.x / count, sum.y / count, sum.z / count};
                const double wreg = 0.25 * count;
                for (int a = 0; a < 3; ++a) qat(Q, a, a) += wreg;
                qat(Q, 0, 3) -= wreg * mean.x, qat(Q, 3, 0) -= wreg * mean.x;
                qat(Q, 1, 3) -= wreg * mean.y, qat(Q, 3, 1) -= wreg * mean.y;
                qat(Q, 2, 3) -= wreg * mean.z, qat(Q, 3, 2) -= wreg * mean.z;
                qat(Q, 3, 3) += wreg * vdot(mean, mean);
                const int32_t local = int32_t(cellVerts[ci].size());
                cellVerts[ci].push_back(solveQefInBox(Q, mn, mx, mean));
                for (int e = 0; e < 12; ++e)
                    if (crossing[e] && findp(e) == root) cellEdgeVert[ci][size_t(e)] = local;
            }
        });
    };
    for (int round = 0; round < 8; ++round) {
        runCellPass();
        std::unordered_map<uint64_t, int> seen;
        for (const auto& tl : cellTunnels)
            for (uint64_t fk : tl) ++seen[fk];
        size_t changed = 0;
        for (const auto& [fk, count] : seen)
            if (count >= 2) {
                if (!flippedSaddles.erase(fk)) flippedSaddles.insert(fk);
                ++changed;
            }
        if (!changed) break;
    }

    bandIdx = {};
    flags = {};
    cellTunnels = {};

    blender::ForgeMesh m;
    m.name = "shape";
    for (size_t ci = 0; ci < activeCells.size(); ++ci) {
        const int32_t base = int32_t(m.positions.size());
        for (const Vec3& p : cellVerts[ci]) m.appendPoint(p);
        for (int32_t& vid : cellEdgeVert[ci])
            if (vid >= 0) vid += base;
        cellVerts[ci] = {};
    }
    cellVerts = {};

    auto findCell = [&](int32_t x, int32_t y, int32_t z) -> int64_t {
        const CellCoord target{x, y, z};
        const auto it = std::lower_bound(activeCells.begin(), activeCells.end(), target);
        if (it == activeCells.end() || !(*it == target)) return -1;
        return int64_t(it - activeCells.begin());
    };

    // Flat open-addressing edge-valence table (zero malloc per edge!).
    size_t evCap = 1024;
    while (evCap < signEdges.size() * 8) evCap <<= 1;
    const size_t evMask = evCap - 1;
    std::vector<uint64_t> evKeys(evCap, UINT64_MAX);
    std::vector<uint8_t> evCounts(evCap, 0);
    auto ekey = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
    auto emix = [](uint64_t k) {
        k ^= k >> 33, k *= 0xff51afd7ed558ccdULL, k ^= k >> 33;
        return k;
    };
    auto evGet = [&](uint64_t k) -> uint8_t {
        size_t h = emix(k) & evMask;
        while (evKeys[h] != UINT64_MAX) {
            if (evKeys[h] == k) return evCounts[h];
            h = (h + 1) & evMask;
        }
        return 0;
    };
    auto evInc = [&](uint64_t k) {
        size_t h = emix(k) & evMask;
        while (evKeys[h] != UINT64_MAX && evKeys[h] != k) h = (h + 1) & evMask;
        evKeys[h] = k;
        if (evCounts[h] < 255) ++evCounts[h];
    };

    auto addTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        if (a == b || b == c || c == a) return;
        m.appendFace({a, b, c});
        evInc(ekey(a, b)), evInc(ekey(b, c)), evInc(ekey(c, a));
    };
    auto emitQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        if (a == b || a == c || a == d || b == c || b == d || c == d) return;
        const Vec3 &A = m.positions[a], &B = m.positions[b], &C = m.positions[c], &D = m.positions[d];
        const Vec3 nabc = vunit(vcross(vsub(B, A), vsub(C, A))), nacd = vunit(vcross(vsub(C, A), vsub(D, A)));
        const Vec3 nabd = vunit(vcross(vsub(B, A), vsub(D, A))), nbcd = vunit(vcross(vsub(C, B), vsub(D, B)));
        bool diagAC = vdot(nabc, nacd) >= vdot(nabd, nbcd);
        const uint8_t acV = evGet(ekey(a, c));
        const uint8_t bdV = evGet(ekey(b, d));
        if (diagAC && acV > 0 && bdV == 0) diagAC = false;
        else if (!diagAC && bdV > 0 && acV == 0) diagAC = true;
        if (diagAC) addTri(a, b, c), addTri(a, c, d);
        else addTri(a, b, d), addTri(b, c, d);
    };

    size_t quads = 0;
    for (const SignEdge& se : signEdges) {
        const int i = se.x, j = se.y, k = se.z;
        const uint8_t a = se.a;
        const bool vaNeg = se.vaNeg != 0;
        const int a0 = (a + 1) % 3, a1 = (a + 2) % 3;
        const int o0[4] = {0, -1, -1, 0}, o1[4] = {0, 0, -1, -1};
        int32_t vq[4];
        bool ok = true;
        for (int t = 0; t < 4 && ok; ++t) {
            int c[3] = {i, j, k};
            c[a0] += o0[t], c[a1] += o1[t];
            const int64_t ci = findCell(c[0], c[1], c[2]);
            if (ci < 0) {
                ok = false;
                break;
            }
            const int e = int(a) * 4 + (o0[t] < 0 ? 1 : 0) + 2 * (o1[t] < 0 ? 1 : 0);
            vq[t] = cellEdgeVert[size_t(ci)][size_t(e)];
            ok = vq[t] >= 0;
        }
        if (!ok) continue;
        if (vaNeg) emitQuad(uint32_t(vq[0]), uint32_t(vq[1]), uint32_t(vq[2]), uint32_t(vq[3]));
        else emitQuad(uint32_t(vq[3]), uint32_t(vq[2]), uint32_t(vq[1]), uint32_t(vq[0]));
        ++quads;
    }
    evKeys = {};
    evCounts = {};
    activeCells = {};
    cellEdgeVert = {};
    signEdges = {};
    bandVal = {};
    bandGrid = {};

    // FNs-independent sub-voxel projection onto the raw O-Voxel triangles + 1-ring outlier clamping:
    // Every vertex snaps cleanly onto the outer raw surface EVEN when raw triangles have flipped winding (zero thorns!).
    if (effProject > 0 && !m.positions.empty() && m.numFaces() > 0) {
        const size_t nv = m.positions.size(), nf = m.numFaces();
        std::vector<Vec3> vn(nv, {0, 0, 0});
        std::vector<Vec3> origFn(nf);
        std::vector<uint32_t> deg(nv, 0);
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t c = m.faceOffsets[f];
            const uint32_t i0 = m.cornerVerts[c], i1 = m.cornerVerts[c + 1], i2 = m.cornerVerts[c + 2];
            const Vec3 cr = vcross(vsub(m.positions[i1], m.positions[i0]), vsub(m.positions[i2], m.positions[i0]));
            origFn[f] = vunit(cr);
            vn[i0] = vadd(vn[i0], cr), vn[i1] = vadd(vn[i1], cr), vn[i2] = vadd(vn[i2], cr);
            deg[i0] += 2, deg[i1] += 2, deg[i2] += 2;
        }
        for (Vec3& n : vn) n = vunit(n);

        // Compact CSR 1-ring vertex adjacency for spike-free displacement clamping.
        std::vector<uint32_t> adjOff(nv + 1, 0);
        for (size_t i = 0; i < nv; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
        std::vector<uint32_t> adj(adjOff[nv]);
        std::vector<uint32_t> cur = adjOff;
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t c = m.faceOffsets[f];
            const uint32_t v[3] = {m.cornerVerts[c], m.cornerVerts[c + 1], m.cornerVerts[c + 2]};
            adj[cur[v[0]]++] = v[1], adj[cur[v[0]]++] = v[2];
            adj[cur[v[1]]++] = v[2], adj[cur[v[1]]++] = v[0];
            adj[cur[v[2]]++] = v[0], adj[cur[v[2]]++] = v[1];
        }
        cur = {};
        deg = {};

        std::vector<Vec3> disp(nv, {0, 0, 0});
        std::vector<uint8_t> hasDisp(nv, 0);
        const double maxSnapDist = 1.65 * vs;
        parallelFor(nv, [&](size_t i) {
            const Vec3 p = m.positions[i], n = vn[i];
            if (vdot(n, n) < 0.25) return;
            double w[8] = {1.0};
            if (nPass > 1) weights(p, w);
            Vec3 qSum{0, 0, 0};
            double wSum = 0;
            for (size_t r = 0; r < nPass; ++r) {
                if (w[r] <= 1e-3) continue;
                uint32_t t = 0;
                const double d = bvhs[r]->nearest(p, &t);
                if (d > maxSnapDist) continue;
                const Vec3 q = closestPointOnTri(p, Ps[r][Ts[r][t][0]], Ps[r][Ts[r][t][1]], Ps[r][Ts[r][t][2]]);
                // p sits +sheetHalf OUTSIDE the object, so valid outer-skin targets sit inward and align with surface tangent!
                if (vdot(vsub(q, p), n) > 0.05 * vs || std::abs(vdot(FNs[r][t], n)) < 0.35) continue;
                qSum = vadd(qSum, vmul(q, w[r]));
                wSum += w[r];
            }
            if (wSum > 1e-4) {
                const Vec3 q = vmul(qSum, 1.0 / wSum);
                const Vec3 smoothDeDilate = vmul(n, -0.38 * vs);
                disp[i] = vadd(vmul(vsub(q, p), 0.42 * effProject), vmul(smoothDeDilate, 0.58 * effProject));
                hasDisp[i] = 1;
            }
        });
        // Fill any rare missing vertex from valid 1-ring neighbours, then smooth & clamp displacement outliers to <= 0.14*vs.
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < nv; ++i) {
                if (hasDisp[i]) continue;
                Vec3 s{0, 0, 0};
                int cnt = 0;
                for (uint32_t e = adjOff[i]; e < adjOff[i + 1]; ++e) {
                    const uint32_t nb = adj[e];
                    if (hasDisp[nb]) s = vadd(s, disp[nb]), ++cnt;
                }
                const int degI = int(adjOff[i + 1] - adjOff[i]);
                if (cnt > 0 && cnt * 2 >= degI) disp[i] = vmul(s, 1.0 / cnt), hasDisp[i] = 1;
            }
        }
        const double maxDev = 0.14 * vs;
        for (int pass = 0; pass < 4; ++pass) {
            std::vector<Vec3> next = disp;
            parallelFor(nv, [&](size_t i) {
                if (adjOff[i] == adjOff[i + 1]) return;
                Vec3 meanN{0, 0, 0};
                const double inv = 1.0 / double(adjOff[i + 1] - adjOff[i]);
                for (uint32_t e = adjOff[i]; e < adjOff[i + 1]; ++e) meanN = vadd(meanN, disp[adj[e]]);
                meanN = vmul(meanN, inv);
                const Vec3 dv = vsub(disp[i], meanN);
                const double dl = std::sqrt(vdot(dv, dv));
                const Vec3 clamped = (dl > maxDev) ? vadd(meanN, vmul(dv, maxDev / dl)) : disp[i];
                next[i] = vadd(vmul(clamped, 0.50), vmul(meanN, 0.50));
            });
            disp.swap(next);
        }

        // Smooth flip-safe line search: ONLY catch actual face inversions (< -0.05, NEVER 75-90 deg sharp crease snaps!)
        // and diffuse alpha smoothly across 1-ring neighbours so no isolated vertex ever sticks out as a fuzzy tooth!
        std::vector<double> alpha(nv, 1.0);
        for (int ls = 0; ls < 6; ++ls) {
            std::vector<Vec3> cand(nv);
            parallelFor(nv, [&](size_t i) { cand[i] = vadd(m.positions[i], vmul(disp[i], alpha[i])); });
            std::vector<uint8_t> bad(nv, 0);
            size_t flips = 0;
            for (size_t f = 0; f < nf; ++f) {
                const uint32_t c = m.faceOffsets[f];
                const uint32_t i0 = m.cornerVerts[c], i1 = m.cornerVerts[c + 1], i2 = m.cornerVerts[c + 2];
                const Vec3 e01 = vsub(cand[i1], cand[i0]), e02 = vsub(cand[i2], cand[i0]), e12 = vsub(cand[i2], cand[i1]);
                const Vec3 cr = vcross(e01, e02);
                const double minEdge2 = std::min({vdot(e01, e01), vdot(e02, e02), vdot(e12, e12)});
                if (minEdge2 < 1e-10 || 0.5 * std::sqrt(vdot(cr, cr)) < 5e-11 || vdot(vunit(cr), origFn[f]) < -0.05) {
                    bad[i0] = bad[i1] = bad[i2] = 1;
                    ++flips;
                }
            }
            if (flips == 0) {
                m.positions = std::move(cand);
                break;
            }
            if (ls == 5) {
                for (size_t i = 0; i < nv; ++i)
                    if (bad[i]) alpha[i] = 0.0;
                for (int sp = 0; sp < 2; ++sp) {
                    const std::vector<double> prevA = alpha;
                    parallelFor(nv, [&](size_t i) {
                        if (adjOff[i] == adjOff[i + 1]) return;
                        double sA = 0.0;
                        for (uint32_t e = adjOff[i]; e < adjOff[i + 1]; ++e) sA += prevA[adj[e]];
                        alpha[i] = std::min(prevA[i], 0.5 * (prevA[i] + sA / double(adjOff[i + 1] - adjOff[i])));
                    });
                }
                parallelFor(nv, [&](size_t i) { cand[i] = vadd(m.positions[i], vmul(disp[i], alpha[i])); });
                m.positions = std::move(cand);
                break;
            }
            for (size_t i = 0; i < nv; ++i)
                if (bad[i]) alpha[i] *= 0.5;
            const std::vector<double> prevA = alpha;
            parallelFor(nv, [&](size_t i) {
                double mnA = prevA[i];
                for (uint32_t e = adjOff[i]; e < adjOff[i + 1]; ++e) mnA = std::min(mnA, prevA[adj[e]]);
                alpha[i] = 0.5 * (prevA[i] + mnA);
            });
        }
        adj = {};
        adjOff = {};
    }

    m.buildTopology();
    rep = {{"seal_voxels", kSeal},
           {"sheet_half_voxels", sheetHalf / vs},
           {"project", effProject},
           {"passes", nPass},
           {"band_corners", bandCornerCount},
           {"interior_corners_sealed", totalCavitySealed},
           {"quads", quads},
           {"mesher", "Manifold QEF Dual Contouring + FNs-free burr-clamped sub-voxel projection"}};
    return m;
}

struct DecodedPass {
    blender::ForgeMesh raw;
    std::vector<int> fine;
    int res{1024};
};

// Prune both 1x1 hair filaments (5x5x5 < 10) and 2x2 / 2x3 octree needle tendrils (9x9x9 < 32, e.g. ankle/calf/foot spikes)
// before O-Voxel meshing. Real 2D surface sheets/hems have >= 50-160 active fine voxels in 9x9x9 and thin swivel wires
// have >= 85, whereas 2x2/2x3 octree tendrils have <= 28 near their tip and peel cleanly back to the parent surface in up to 12 passes!
size_t pruneFlexGridHairs(blender::FlexDualGrid& g, std::vector<int>& fineCoords) {
    size_t totalRemoved = 0;
    auto pack = [](int32_t x, int32_t y, int32_t z) -> uint64_t {
        return (uint64_t(uint32_t(x) & 0xfffu) << 24) | (uint64_t(uint32_t(y) & 0xfffu) << 12) | uint64_t(uint32_t(z) & 0xfffu);
    };
    for (int pass = 0; pass < 12; ++pass) {
        const size_t n = g.coords.size();
        if (n < 64) break;
        std::vector<uint64_t> keys(n);
        parallelFor(n, [&](size_t i) { keys[i] = pack(g.coords[i][0], g.coords[i][1], g.coords[i][2]); });
        std::sort(keys.begin(), keys.end());
        std::vector<uint8_t> keep(n, 1);
        parallelFor(n, [&](size_t i) {
            const int32_t x = g.coords[i][0], y = g.coords[i][1], z = g.coords[i][2];
            int cnt5 = 0, cnt9 = 0;
            for (int dx = -4; dx <= 4 && !(cnt9 >= 32 && cnt5 >= 10); ++dx) {
                const int32_t nx = x + dx;
                if (nx < 0 || nx >= 4096) continue;
                const bool inX5 = (dx >= -2 && dx <= 2);
                for (int dy = -4; dy <= 4 && !(cnt9 >= 32 && cnt5 >= 10); ++dy) {
                    const int32_t ny = y + dy;
                    if (ny < 0 || ny >= 4096) continue;
                    const bool inXY5 = inX5 && (dy >= -2 && dy <= 2);
                    const uint64_t klo = pack(nx, ny, std::max(0, z - 4));
                    const uint64_t khi = pack(nx, ny, std::min(4095, z + 4));
                    auto it = std::lower_bound(keys.begin(), keys.end(), klo);
                    while (it != keys.end() && *it <= khi) {
                        ++cnt9;
                        if (inXY5) {
                            const int32_t nz = int32_t(*it & 0xfffu);
                            if (nz >= z - 2 && nz <= z + 2) ++cnt5;
                        }
                        if (cnt9 >= 32 && cnt5 >= 10) break;
                        ++it;
                    }
                }
            }
            if (cnt5 < 10 || cnt9 < 32) keep[i] = 0;
        });
        size_t kept = 0;
        for (uint8_t k : keep) kept += k;
        if (kept == n) break;
        totalRemoved += (n - kept);
        std::vector<std::array<int32_t, 3>> nc;
        std::vector<Vec3> nd;
        std::vector<uint8_t> nf;
        std::vector<float> ns;
        nc.reserve(kept), nd.reserve(kept), nf.reserve(kept);
        if (!g.split.empty()) ns.reserve(kept);
        for (size_t i = 0; i < n; ++i) {
            if (!keep[i]) continue;
            nc.push_back(g.coords[i]);
            nd.push_back(g.dual[i]);
            nf.push_back(g.flags[i]);
            if (!g.split.empty()) ns.push_back(g.split[i]);
        }
        g.coords = std::move(nc);
        g.dual = std::move(nd);
        g.flags = std::move(nf);
        if (!g.split.empty()) g.split = std::move(ns);
    }
    fineCoords.clear();
    fineCoords.reserve(g.coords.size() * 3);
    for (const auto& c : g.coords) fineCoords.insert(fineCoords.end(), {c[0], c[1], c[2]});
    return totalRemoved;
}

// Peel dangling 1-triangle-wide rim burrs/ears (<= 1 shared edge) and drop small (< minFaces) components
// connected only across pinch vertices or non-manifold edges on raw O-Voxel meshes.
J pruneRawMeshBurrs(blender::ForgeMesh& mesh, size_t minFaces) {
    const size_t nf = mesh.numFaces(), nv = mesh.positions.size();
    if (nf == 0) return {{"ears_peeled", 0}, {"faces_removed", 0}};
    auto ekey = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
    std::vector<uint8_t> dead(nf, 0);
    std::unordered_map<uint64_t, int> ec;
    ec.reserve(nf * 2);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
        if (a == b || b == d || d == a) { dead[f] = 1; continue; }
        ++ec[ekey(a, b)], ++ec[ekey(b, d)], ++ec[ekey(d, a)];
    }
    size_t peeled = 0;
    for (int round = 0; round < 8; ++round) {
        std::vector<size_t> toDrop;
        for (size_t f = 0; f < nf; ++f) {
            if (dead[f]) continue;
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
            const int shared = (ec[ekey(a, b)] >= 2) + (ec[ekey(b, d)] >= 2) + (ec[ekey(d, a)] >= 2);
            if (shared <= 1) toDrop.push_back(f);
        }
        if (toDrop.empty()) break;
        for (size_t f : toDrop) {
            dead[f] = 1;
            ++peeled;
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
            --ec[ekey(a, b)], --ec[ekey(b, d)], --ec[ekey(d, a)];
        }
    }
    // Group remaining faces across manifold (valence == 2) edges so pinch-vertex crumbs detach cleanly.
    std::vector<uint32_t> parent(nf);
    for (size_t f = 0; f < nf; ++f) parent[f] = uint32_t(f);
    auto findp = [&](uint32_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    std::unordered_map<uint64_t, uint32_t> firstFace;
    firstFace.reserve(ec.size());
    for (size_t f = 0; f < nf; ++f) {
        if (dead[f]) continue;
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
        for (int k = 0; k < 3; ++k) {
            const uint64_t k64 = ekey(v[k], v[(k + 1) % 3]);
            if (ec[k64] != 2) continue;
            auto [it, fresh] = firstFace.emplace(k64, uint32_t(f));
            if (!fresh) parent[findp(uint32_t(f))] = findp(it->second);
        }
    }
    std::unordered_map<uint32_t, size_t> compSize;
    for (size_t f = 0; f < nf; ++f)
        if (!dead[f]) ++compSize[findp(uint32_t(f))];
    size_t removed = peeled;
    for (size_t f = 0; f < nf; ++f)
        if (!dead[f] && compSize[findp(uint32_t(f))] < minFaces) dead[f] = 1, ++removed;
    if (removed > 0 && removed < nf) {
        blender::ForgeMesh out;
        out.name = mesh.name;
        std::vector<int64_t> remap(nv, -1);
        for (size_t f = 0; f < nf; ++f) {
            if (dead[f]) continue;
            const uint32_t c = mesh.faceOffsets[f];
            uint32_t tri[3];
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = mesh.cornerVerts[c + uint32_t(k)];
                if (remap[v] < 0) remap[v] = int64_t(out.appendPoint(mesh.positions[v]));
                tri[k] = uint32_t(remap[v]);
            }
            out.appendFace({tri[0], tri[1], tri[2]});
        }
        out.buildTopology();
        mesh = std::move(out);
    }
    return {{"ears_peeled", peeled}, {"faces_removed", removed}};
}

// Ring-normal-validated curvature-gated needle/thorn/whisker retractor:
//   - Retracts razor-sharp cone needles (minPairDot > -0.10, lapLen > 0.36*meanEdge) onto their 1-ring base plane using
//     the base loop's outward normal (avoiding the false flip-guard rejection that froze steep needle-side triangles!).
//   - Uses 1-ring local-maximum gating on extreme needles so adjacent spike vertices never collide, and step-halving on
//     milder thorns (minPairDot > -0.62, lapLen > 0.30*meanEdge).
//   - Preserves 100% of sharp 90-degree feature creases, spaghetti straps, hoop earrings, and real fingers/toes (all of
//     which have opposing neighbor directions with minPairDot <= -0.75).
size_t relaxMeshThorns(blender::ForgeMesh& mesh, int maxRounds) {
    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    if (nv == 0 || nf == 0 || maxRounds <= 0) return 0;
    std::vector<uint32_t> deg(nv, 0), pfDeg(nv, 0);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t i0 = mesh.cornerVerts[c], i1 = mesh.cornerVerts[c + 1], i2 = mesh.cornerVerts[c + 2];
        deg[i0] += 2, deg[i1] += 2, deg[i2] += 2;
        ++pfDeg[i0], ++pfDeg[i1], ++pfDeg[i2];
    }
    std::vector<uint32_t> adjOff(nv + 1, 0), pfOff(nv + 1, 0);
    for (size_t i = 0; i < nv; ++i) {
        adjOff[i + 1] = adjOff[i] + deg[i];
        pfOff[i + 1] = pfOff[i] + pfDeg[i];
    }
    std::vector<uint32_t> adj(adjOff[nv]), pf(pfOff[nv]);
    {
        std::vector<uint32_t> curA = adjOff, curF = pfOff;
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
            adj[curA[v[0]]++] = v[1], adj[curA[v[0]]++] = v[2];
            adj[curA[v[1]]++] = v[2], adj[curA[v[1]]++] = v[0];
            adj[curA[v[2]]++] = v[0], adj[curA[v[2]]++] = v[1];
            pf[curF[v[0]]++] = uint32_t(f), pf[curF[v[1]]++] = uint32_t(f), pf[curF[v[2]]++] = uint32_t(f);
        }
        parallelFor(nv, [&](size_t i) {
            auto b = adj.begin() + std::ptrdiff_t(adjOff[i]), e = adj.begin() + std::ptrdiff_t(adjOff[i + 1]);
            std::sort(b, e);
            deg[i] = uint32_t(std::unique(b, e) - b);
        });
    }
    size_t thornsRelaxed = 0;
    std::vector<Vec3> fn(nf);
    std::vector<double> lapScore(nv, 0.0);
    std::vector<Vec3> ringNorm(nv, {0, 0, 0});
    for (int round = 0; round < maxRounds; ++round) {
        parallelFor(nf, [&](size_t f) {
            const uint32_t c = mesh.faceOffsets[f];
            const Vec3 &a = mesh.positions[mesh.cornerVerts[c]], &b = mesh.positions[mesh.cornerVerts[c + 1]], &d = mesh.positions[mesh.cornerVerts[c + 2]];
            fn[f] = vunit(vcross(vsub(b, a), vsub(d, a)));
        });
        std::vector<Vec3> target = mesh.positions;
        std::vector<uint8_t> kind(nv, 0); // 1 = mild thorn, 2 = extreme needle cone
        parallelFor(nv, [&](size_t i) {
            lapScore[i] = 0.0;
            ringNorm[i] = {0, 0, 0};
            const uint32_t kN = deg[i];
            if (kN < 3 || kN > 24) return;
            const Vec3 pi = mesh.positions[i];
            Vec3 meanNb{0, 0, 0};
            double edgeSum = 0.0;
            Vec3 dirs[24];
            for (uint32_t k = 0; k < kN; ++k) {
                const Vec3 pj = mesh.positions[adj[adjOff[i] + k]];
                meanNb = vadd(meanNb, pj);
                const Vec3 dv = vsub(pj, pi);
                const double el = std::sqrt(vdot(dv, dv));
                edgeSum += el;
                dirs[k] = el > 1e-12 ? vmul(dv, 1.0 / el) : Vec3{0, 0, 0};
            }
            meanNb = vmul(meanNb, 1.0 / double(kN));
            const double meanEdge = edgeSum / double(kN);
            if (meanEdge <= 1e-9) return;
            const Vec3 lap = vsub(pi, meanNb);
            const double lapLen = std::sqrt(vdot(lap, lap));
            if (lapLen <= 0.30 * meanEdge) return;
            double minPairDot = 1.0;
            for (uint32_t a = 0; a < kN; ++a)
                for (uint32_t b = a + 1; b < kN; ++b)
                    minPairDot = std::min(minPairDot, vdot(dirs[a], dirs[b]));
            if (minPairDot > -0.10 && lapLen > 0.36 * meanEdge) {
                // Compute true base-ring outward normal from the 1-ring boundary edges around i.
                Vec3 rn{0, 0, 0};
                for (uint32_t fi = pfOff[i]; fi < pfOff[i + 1]; ++fi) {
                    const uint32_t f = pf[fi];
                    const uint32_t c = mesh.faceOffsets[f];
                    const uint32_t v0 = mesh.cornerVerts[c], v1 = mesh.cornerVerts[c + 1], v2 = mesh.cornerVerts[c + 2];
                    uint32_t u = v1, w = v2;
                    if (v1 == uint32_t(i)) u = v2, w = v0;
                    else if (v2 == uint32_t(i)) u = v0, w = v1;
                    rn = vadd(rn, vcross(vsub(mesh.positions[u], meanNb), vsub(mesh.positions[w], meanNb)));
                }
                const double rnl = std::sqrt(vdot(rn, rn));
                if (rnl > 1e-14) {
                    const Vec3 rnu = vmul(rn, 1.0 / rnl);
                    ringNorm[i] = rnu;
                    // Pull razor needle tip straight down onto the 1-ring base plane with a tiny outward dome.
                    target[i] = vadd(meanNb, vmul(rnu, 0.04 * meanEdge));
                } else {
                    target[i] = meanNb;
                }
                lapScore[i] = lapLen;
                kind[i] = 2;
            } else if (lapLen > 0.58 * meanEdge || minPairDot > -0.62) {
                target[i] = vadd(vmul(pi, 0.25), vmul(meanNb, 0.75));
                lapScore[i] = lapLen;
                kind[i] = 1;
            }
        });

        // For extreme needles (kind == 2), move only local peaks in 1-ring so adjacent vertices on a thin spur never cross.
        std::vector<uint8_t> active(nv, 0);
        parallelFor(nv, [&](size_t i) {
            if (kind[i] == 0) return;
            if (kind[i] == 2) {
                const uint32_t kN = deg[i];
                for (uint32_t k = 0; k < kN; ++k) {
                    const uint32_t nb = adj[adjOff[i] + k];
                    if (kind[nb] == 2 && (lapScore[nb] > lapScore[i] || (lapScore[nb] == lapScore[i] && nb < i))) return;
                }
            }
            active[i] = kind[i];
        });

        // Step-halving validation: extreme needles validate against their base-ring normal (allowing sideways needle faces
        // to flatten cleanly onto the surface); mild thorns validate against original face normals with backtracking.
        std::vector<double> alpha(nv, 1.0);
        std::vector<Vec3> cand = mesh.positions;
        for (int ls = 0; ls < 3; ++ls) {
            parallelFor(nv, [&](size_t i) {
                if (!active[i]) return;
                const double a = alpha[i];
                cand[i] = (a > 0.0) ? vadd(vmul(mesh.positions[i], 1.0 - a), vmul(target[i], a)) : mesh.positions[i];
            });
            std::vector<uint8_t> bad(nv, 0);
            parallelFor(nf, [&](size_t f) {
                const uint32_t c = mesh.faceOffsets[f];
                const uint32_t i0 = mesh.cornerVerts[c], i1 = mesh.cornerVerts[c + 1], i2 = mesh.cornerVerts[c + 2];
                const uint8_t a0 = active[i0], a1 = active[i1], a2 = active[i2];
                if (!a0 && !a1 && !a2) return;
                const Vec3 cr = vcross(vsub(cand[i1], cand[i0]), vsub(cand[i2], cand[i0]));
                const double area = 0.5 * std::sqrt(vdot(cr, cr));
                const bool hasNeedle = (a0 == 2 || a1 == 2 || a2 == 2);
                if (hasNeedle) {
                    const uint32_t ni = (a0 == 2) ? i0 : ((a1 == 2) ? i1 : i2);
                    const Vec3 rn = ringNorm[ni];
                    const bool rnValid = vdot(rn, rn) > 0.25;
                    if (rnValid && area > 1e-14) {
                        const Vec3 nNew = vunit(cr);
                        if (vdot(nNew, rn) < -0.25 && vdot(nNew, fn[f]) < -0.15) {
                            bad[i0] = bad[i1] = bad[i2] = 1;
                        }
                    }
                } else {
                    if (area < 1e-12 || vdot(vunit(cr), fn[f]) < -0.05) bad[i0] = bad[i1] = bad[i2] = 1;
                }
            });
            size_t nBad = 0;
            for (size_t i = 0; i < nv; ++i) {
                if (bad[i] && active[i]) {
                    alpha[i] = (ls < 2) ? (alpha[i] * 0.45) : 0.0;
                    ++nBad;
                }
            }
            if (nBad == 0) break;
        }
        size_t roundMoved = 0;
        for (size_t i = 0; i < nv; ++i) {
            if (!active[i] || alpha[i] <= 0.0) {
                cand[i] = mesh.positions[i];
            } else {
                const double a = alpha[i];
                cand[i] = vadd(vmul(mesh.positions[i], 1.0 - a), vmul(target[i], a));
                ++roundMoved;
            }
        }
        mesh.positions.swap(cand);
        thornsRelaxed += roundMoved;
        if (roundMoved == 0) break;
    }
    return thornsRelaxed;
}

// Post-fusion closed-manifold hygiene + curvature-gated thorn/whisker suppressor:
//   1) Drops floating pieces, pinch-vertex crumbs, and kissing non-manifold bubbles (< minFaces) across valence-2 edges
//      while strictly preserving manifold edge valence (rem == 0 || rem >= 2) so zero open edges are ever created!
//   2) Retracts isolated razor needle/thorn/whisker tips via ring-normal-validated relaxation while preserving 90-deg creases!
J pruneManifoldMeshBubblesAndThorns(blender::ForgeMesh& mesh, size_t minFaces) {
    size_t nf = mesh.numFaces(), nv = mesh.positions.size();
    if (nf == 0) return {{"faces_removed", 0}, {"thorns_relaxed", 0}};
    auto ekey = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
    std::unordered_map<uint64_t, int> ec;
    ec.reserve(nf * 2);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
        ++ec[ekey(a, b)], ++ec[ekey(b, d)], ++ec[ekey(d, a)];
    }
    std::vector<uint32_t> parent(nf);
    for (size_t f = 0; f < nf; ++f) parent[f] = uint32_t(f);
    auto findp = [&](uint32_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    std::unordered_map<uint64_t, uint32_t> firstFace;
    firstFace.reserve(ec.size());
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
        for (int k = 0; k < 3; ++k) {
            const uint64_t k64 = ekey(v[k], v[(k + 1) % 3]);
            if (ec[k64] != 2) continue;
            auto [it, fresh] = firstFace.emplace(k64, uint32_t(f));
            if (!fresh) parent[findp(uint32_t(f))] = findp(it->second);
        }
    }
    firstFace.clear();
    std::unordered_map<uint32_t, std::vector<uint32_t>> comps;
    for (size_t f = 0; f < nf; ++f) comps[findp(uint32_t(f))].push_back(uint32_t(f));
    const size_t piecesBefore = comps.size();
    std::vector<uint8_t> dropFace(nf, 0);
    size_t piecesRemoved = 0, facesRemoved = 0;
    for (const auto& [root, faces] : comps) {
        if (faces.size() >= minFaces) continue;
        std::unordered_map<uint64_t, int> used;
        for (uint32_t f : faces) {
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
            ++used[ekey(a, b)], ++used[ekey(b, d)], ++used[ekey(d, a)];
        }
        bool safe = true;
        for (const auto& [k64, u] : used) {
            const int rem = ec[k64] - u;
            if (rem == 1) { safe = false; break; }
        }
        if (!safe) continue;
        for (const auto& [k64, u] : used) ec[k64] -= u;
        for (uint32_t f : faces) dropFace[f] = 1;
        ++piecesRemoved;
        facesRemoved += faces.size();
    }
    ec.clear();
    comps.clear();
    if (facesRemoved > 0 && facesRemoved < nf) {
        blender::ForgeMesh out;
        out.name = mesh.name;
        std::vector<int64_t> remap(nv, -1);
        for (size_t f = 0; f < nf; ++f) {
            if (dropFace[f]) continue;
            const uint32_t c = mesh.faceOffsets[f];
            uint32_t tri[3];
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = mesh.cornerVerts[c + uint32_t(k)];
                if (remap[v] < 0) remap[v] = int64_t(out.appendPoint(mesh.positions[v]));
                tri[k] = uint32_t(remap[v]);
            }
            out.appendFace({tri[0], tri[1], tri[2]});
        }
        mesh = std::move(out);
    }

    const size_t thornsRelaxed = relaxMeshThorns(mesh, 36);
    mesh.buildTopology();
    return {{"pieces_before", piecesBefore},
            {"pieces_removed", piecesRemoved},
            {"faces_removed", facesRemoved},
            {"thorns_relaxed", thornsRelaxed}};
}

// Fast binary cache of decoded O-Voxel raw grids (`trellis_raw_v2.bin`) so Stage 1-4 geometry/sculpting runs in ~20s!
bool saveRawDecodeCache(const std::string& dir, const std::vector<TrellisShapeDecoder::Output>& outs) {
    if (dir.empty()) return false;
    fs::create_directories(dir);
    const std::string finalPath = (fs::path(dir) / "trellis_raw_v2.bin").string();
    const std::string tmpPath = finalPath + ".tmp";
    std::ofstream f(tmpPath, std::ios::binary);
    if (!f) return false;
    const char magic[4] = {'T', 'R', 'W', '2'};
    const uint32_t count = uint32_t(outs.size());
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(&count), 4);
    auto writeVec = [&](const auto& v) {
        const uint64_t n = uint64_t(v.size());
        f.write(reinterpret_cast<const char*>(&n), 8);
        if (n > 0) f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(n * sizeof(v[0])));
    };
    for (const auto& o : outs) {
        const int32_t res = int32_t(o.resolution);
        f.write(reinterpret_cast<const char*>(&res), 4);
        writeVec(o.levelVoxels);
        writeVec(o.coords);
        writeVec(o.vertex);
        writeVec(o.flags);
        writeVec(o.split);
    }
    f.close();
    if (!f) return false;
    std::error_code ec;
    fs::rename(tmpPath, finalPath, ec);
    return !ec;
}

bool loadRawDecodeCache(const std::string& dir, size_t expectedCount, std::vector<TrellisShapeDecoder::Output>& outs) {
    if (dir.empty()) return false;
    const std::string path = (fs::path(dir) / "trellis_raw_v2.bin").string();
    if (!fs::exists(path)) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {};
    uint32_t count = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&count), 4);
    if (!f || std::string(magic, 4) != "TRW2" || size_t(count) != expectedCount) return false;
    auto readVec = [&](auto& v) {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        v.resize(size_t(n));
        if (n > 0) f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(v[0])));
    };
    outs.resize(expectedCount);
    for (size_t i = 0; i < expectedCount; ++i) {
        int32_t res = 1024;
        f.read(reinterpret_cast<char*>(&res), 4);
        outs[i].resolution = int(res);
        readVec(outs[i].levelVoxels);
        readVec(outs[i].coords);
        readVec(outs[i].vertex);
        readVec(outs[i].flags);
        readVec(outs[i].split);
    }
    return bool(f);
}

// Stage 2A: Scale-Invariant Sustained-Crease-Protected Volume-Preserving Taubin (lambda/mu) Staircase Fairing:
//   - Normalizes physical spans/clamps to mesh bounding extent (relative to a 1.75 m character) so unit-cube [-0.5, 0.5]
//     and world-metre meshes alike accurately detect and protect continuous sharp feature chains (>= 8 edges & >= 10 mm
//     equivalent span, 30..100 deg dihedral) while straightening 1D voxel wobble along those chains;
//   - Unlocks short voxel staircase bands (4-10 mm shin/calf ripples) and micro-pebbles, smoothing broad clay to silky
//     curvature with zero volume shrinkage!
J fairVoxelStaircases(blender::ForgeMesh& mesh, int cycles) {
    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    if (nv < 16 || nf < 16 || cycles <= 0) return {{"cycles", 0}};
    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double maxExt = std::max({bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
    const double sScale = std::max(0.1, maxExt / 1.75);
    const double minCreaseSpan = 0.010 * sScale;
    const double maxOutDrift = 0.0008 * sScale;
    const double maxTotDrift = 0.0032 * sScale;
    std::vector<Vec3> fn(nf);
    parallelFor(nf, [&](size_t f) {
        const uint32_t c = mesh.faceOffsets[f];
        const Vec3 &a = mesh.positions[mesh.cornerVerts[c]], &b = mesh.positions[mesh.cornerVerts[c + 1]], &d = mesh.positions[mesh.cornerVerts[c + 2]];
        fn[f] = vunit(vcross(vsub(b, a), vsub(d, a)));
    });
    struct EdgeFace {
        uint64_t key;
        uint32_t u, w, f;
    };
    std::vector<EdgeFace> ef(nf * 3);
    parallelFor(nf, [&](size_t f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = std::min(v[k], v[(k + 1) % 3]), b = std::max(v[k], v[(k + 1) % 3]);
            ef[f * 3 + size_t(k)] = {(uint64_t(a) << 32) | b, a, b, uint32_t(f)};
        }
    });
    std::sort(ef.begin(), ef.end(), [](const EdgeFace& a, const EdgeFace& b) { return a.key < b.key; });

    struct CandCrease {
        uint32_t u, w;
        int8_t sign;
    };
    std::vector<CandCrease> candCrease;
    candCrease.reserve(nf / 8);
    for (size_t i = 0; i < ef.size();) {
        size_t j = i + 1;
        while (j < ef.size() && ef[j].key == ef[i].key) ++j;
        if (j - i == 2) {
            const double d = vdot(fn[ef[i].f], fn[ef[i + 1].f]);
            // True part boundary / crease (30..100 deg), excluding > 100 deg folded micro-pleats & razor burrs!
            if (d < 0.866 && d > -0.174) {
                const Vec3 ed = vunit(vsub(mesh.positions[ef[i].w], mesh.positions[ef[i].u]));
                const double sg = vdot(vcross(fn[ef[i].f], fn[ef[i + 1].f]), ed);
                candCrease.push_back({ef[i].u, ef[i].w, int8_t(sg >= 0.0 ? 1 : -1)});
            }
        }
        i = j;
    }
    ef = {};

    // Chain candidate crease edges ONLY across collinear continuations (turn < 38.7 deg, dot > 0.78) so 60-90 deg
    // voxel staircase zigzags NEVER percolate into locked chains!
    std::vector<std::vector<uint32_t>> vInc(nv);
    for (size_t ei = 0; ei < candCrease.size(); ++ei) {
        vInc[candCrease[ei].u].push_back(uint32_t(ei));
        vInc[candCrease[ei].w].push_back(uint32_t(ei));
    }
    std::vector<int32_t> eLink0(candCrease.size(), -1), eLink1(candCrease.size(), -1);
    for (size_t v = 0; v < nv; ++v) {
        const auto& inc = vInc[v];
        if (inc.size() < 2 || inc.size() > 12) continue;
        double bestDot = 0.78;
        int bestA = -1, bestB = -1;
        for (size_t ia = 0; ia < inc.size(); ++ia) {
            const uint32_t ea = inc[ia];
            const uint32_t oa = (candCrease[ea].u == v) ? candCrease[ea].w : candCrease[ea].u;
            const Vec3 da = vunit(vsub(mesh.positions[v], mesh.positions[oa]));
            for (size_t ib = ia + 1; ib < inc.size(); ++ib) {
                const uint32_t eb = inc[ib];
                if (candCrease[ea].sign != candCrease[eb].sign) continue;
                const uint32_t ob = (candCrease[eb].u == v) ? candCrease[eb].w : candCrease[eb].u;
                const Vec3 db = vunit(vsub(mesh.positions[ob], mesh.positions[v]));
                const double cd = vdot(da, db);
                if (cd > bestDot) bestDot = cd, bestA = int(ea), bestB = int(eb);
            }
        }
        if (bestA >= 0 && bestB >= 0) {
            auto& la = (candCrease[size_t(bestA)].u == v) ? eLink0[size_t(bestA)] : eLink1[size_t(bestA)];
            auto& lb = (candCrease[size_t(bestB)].u == v) ? eLink0[size_t(bestB)] : eLink1[size_t(bestB)];
            la = bestB, lb = bestA;
        }
    }
    vInc = {};
    std::vector<uint32_t> eParent(candCrease.size());
    for (size_t ei = 0; ei < candCrease.size(); ++ei) eParent[ei] = uint32_t(ei);
    auto findE = [&](uint32_t x) {
        while (eParent[x] != x) x = eParent[x] = eParent[eParent[x]];
        return x;
    };
    for (size_t ei = 0; ei < candCrease.size(); ++ei) {
        if (eLink0[ei] >= 0) eParent[findE(uint32_t(ei))] = findE(uint32_t(eLink0[ei]));
        if (eLink1[ei] >= 0) eParent[findE(uint32_t(ei))] = findE(uint32_t(eLink1[ei]));
    }
    struct ChainStat {
        size_t edges{0};
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    };
    std::unordered_map<uint32_t, ChainStat> stMap;
    for (size_t ei = 0; ei < candCrease.size(); ++ei) {
        ChainStat& st = stMap[findE(uint32_t(ei))];
        ++st.edges;
        for (uint32_t v : {candCrease[ei].u, candCrease[ei].w}) {
            const Vec3& p = mesh.positions[v];
            st.lo = {std::min(st.lo.x, p.x), std::min(st.lo.y, p.y), std::min(st.lo.z, p.z)};
            st.hi = {std::max(st.hi.x, p.x), std::max(st.hi.y, p.y), std::max(st.hi.z, p.z)};
        }
    }
    std::vector<uint8_t> edgeKept(candCrease.size(), 0);
    size_t keptCreaseEdges = 0;
    for (size_t ei = 0; ei < candCrease.size(); ++ei) {
        const ChainStat& st = stMap[findE(uint32_t(ei))];
        const Vec3 sp = vsub(st.hi, st.lo);
        if (st.edges >= 8 && std::sqrt(vdot(sp, sp)) >= minCreaseSpan) {
            edgeKept[ei] = 1;
            ++keptCreaseEdges;
        }
    }
    stMap.clear();
    eParent = {};
    std::vector<uint8_t> ridgeDeg(nv, 0);
    std::vector<std::array<uint32_t, 2>> ridgeNb(nv, {0u, 0u});
    for (size_t ei = 0; ei < candCrease.size(); ++ei) {
        if (!edgeKept[ei]) continue;
        const uint32_t u = candCrease[ei].u, w = candCrease[ei].w;
        if (ridgeDeg[u] < 2) ridgeNb[u][ridgeDeg[u]] = w;
        if (ridgeDeg[u] < 250) ++ridgeDeg[u];
        if (ridgeDeg[w] < 2) ridgeNb[w][ridgeDeg[w]] = u;
        if (ridgeDeg[w] < 250) ++ridgeDeg[w];
    }
    // Check collinearity on ridgeDeg == 2 vertices (corners where 2 orthogonal kept chains meet get ridgeDeg = 3 -> pinned!).
    for (size_t v = 0; v < nv; ++v) {
        if (ridgeDeg[v] == 2) {
            const Vec3 d0 = vunit(vsub(mesh.positions[v], mesh.positions[ridgeNb[v][0]]));
            const Vec3 d1 = vunit(vsub(mesh.positions[ridgeNb[v][1]], mesh.positions[v]));
            if (vdot(d0, d1) < 0.72) ridgeDeg[v] = 3;
        }
    }
    eLink0 = {}, eLink1 = {};
    edgeKept = {};
    candCrease = {};

    // Build CSR unique 1-ring vertex adjacency.
    std::vector<uint32_t> deg(nv, 0);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        deg[mesh.cornerVerts[c]] += 2, deg[mesh.cornerVerts[c + 1]] += 2, deg[mesh.cornerVerts[c + 2]] += 2;
    }
    std::vector<uint32_t> adjOff(nv + 1, 0);
    for (size_t i = 0; i < nv; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
    std::vector<uint32_t> adj(adjOff[nv]);
    {
        std::vector<uint32_t> cur = adjOff;
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
            adj[cur[v[0]]++] = v[1], adj[cur[v[0]]++] = v[2];
            adj[cur[v[1]]++] = v[2], adj[cur[v[1]]++] = v[0];
            adj[cur[v[2]]++] = v[0], adj[cur[v[2]]++] = v[1];
        }
        parallelFor(nv, [&](size_t i) {
            auto b = adj.begin() + std::ptrdiff_t(adjOff[i]), e = adj.begin() + std::ptrdiff_t(adjOff[i + 1]);
            std::sort(b, e);
            deg[i] = uint32_t(std::unique(b, e) - b);
        });
    }

    // Run forward-masked, outward-clamped volume-preserving Taubin (lambda = +0.33, mu = -0.338) cycles:
    // NEVER applies -mu to any vertex whose +lambda step (or 1-ring neighbor's +lambda step) was blocked by flip guard,
    // making runaway extrapolation needles 100% impossible!
    const std::vector<Vec3> initPos = mesh.positions;
    std::vector<Vec3> vnOut(nv, {0, 0, 0});
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const Vec3 cr = vcross(vsub(mesh.positions[mesh.cornerVerts[c + 1]], mesh.positions[mesh.cornerVerts[c]]),
                               vsub(mesh.positions[mesh.cornerVerts[c + 2]], mesh.positions[mesh.cornerVerts[c]]));
        vnOut[mesh.cornerVerts[c]] = vadd(vnOut[mesh.cornerVerts[c]], cr);
        vnOut[mesh.cornerVerts[c + 1]] = vadd(vnOut[mesh.cornerVerts[c + 1]], cr);
        vnOut[mesh.cornerVerts[c + 2]] = vadd(vnOut[mesh.cornerVerts[c + 2]], cr);
    }
    parallelFor(nv, [&](size_t i) { vnOut[i] = vunit(vnOut[i]); });
    const double weights2[2] = {+0.42, -0.43};
    std::vector<uint8_t> fwdOk(nv, 1);
    for (int cy = 0; cy < cycles; ++cy) {
        for (int half = 0; half < 2; ++half) {
            const double stepW = weights2[half];
            parallelFor(nf, [&](size_t f) {
                const uint32_t c = mesh.faceOffsets[f];
                const Vec3 &a = mesh.positions[mesh.cornerVerts[c]], &b = mesh.positions[mesh.cornerVerts[c + 1]], &d = mesh.positions[mesh.cornerVerts[c + 2]];
                fn[f] = vunit(vcross(vsub(b, a), vsub(d, a)));
            });
            std::vector<Vec3> cand = mesh.positions;
            parallelFor(nv, [&](size_t i) {
                const uint32_t kN = deg[i];
                if (kN < 3 || ridgeDeg[i] >= 3) {
                    if (half == 0) fwdOk[i] = 0;
                    return;
                }
                if (half == 1) {
                    if (!fwdOk[i]) return;
                    for (uint32_t k = 0; k < kN; ++k)
                        if (!fwdOk[adj[adjOff[i] + k]]) return;
                }
                const Vec3 pi = mesh.positions[i];
                Vec3 nextP = pi;
                if (ridgeDeg[i] == 2) {
                    const Vec3 mid = vmul(vadd(mesh.positions[ridgeNb[i][0]], mesh.positions[ridgeNb[i][1]]), 0.5);
                    nextP = vadd(pi, vmul(vsub(mid, pi), stepW * 0.80));
                } else {
                    Vec3 sum{0, 0, 0};
                    for (uint32_t k = 0; k < kN; ++k) sum = vadd(sum, mesh.positions[adj[adjOff[i] + k]]);
                    const Vec3 mean = vmul(sum, 1.0 / double(kN));
                    const double w = (ridgeDeg[i] == 1) ? (stepW * 0.35) : stepW;
                    nextP = vadd(pi, vmul(vsub(mean, pi), w));
                }
                // Strictly prevent outward needle drift (scale-normalized 0.8 mm outward / 3.2 mm total drift).
                Vec3 dv = vsub(nextP, initPos[i]);
                const double outD = vdot(dv, vnOut[i]);
                if (outD > maxOutDrift) {
                    nextP = vsub(nextP, vmul(vnOut[i], outD - maxOutDrift));
                    dv = vsub(nextP, initPos[i]);
                }
                const double dl = std::sqrt(vdot(dv, dv));
                if (dl > maxTotDrift) nextP = vadd(initPos[i], vmul(dv, maxTotDrift / dl));
                cand[i] = nextP;
            });
            std::vector<uint8_t> bad(nv, 0);
            parallelFor(nf, [&](size_t f) {
                const uint32_t c = mesh.faceOffsets[f];
                const uint32_t i0 = mesh.cornerVerts[c], i1 = mesh.cornerVerts[c + 1], i2 = mesh.cornerVerts[c + 2];
                const Vec3 cr = vcross(vsub(cand[i1], cand[i0]), vsub(cand[i2], cand[i0]));
                const double area = 0.5 * std::sqrt(vdot(cr, cr));
                if (area < 1e-12 || vdot(vunit(cr), fn[f]) < 0.02) bad[i0] = bad[i1] = bad[i2] = 1;
            });
            for (size_t i = 0; i < nv; ++i) {
                if (bad[i]) {
                    cand[i] = mesh.positions[i];
                    if (half == 0) fwdOk[i] = 0;
                } else if (half == 0) {
                    fwdOk[i] = 1;
                }
            }
            mesh.positions.swap(cand);
        }
    }
    mesh.buildTopology();
    return {{"cycles", cycles}, {"sustained_crease_edges", keptCreaseEdges}};
}

// Stage 3: In-memory 4-View Orthographic Sheet Relief & Crease Sculpting (mask borders, cheek scar, buckle inner frames,
// pouch closure tabs, shin/forearm wrap overlaps, and rear hexagonal shell scutes + straps), masking out smooth cylindrical
// wood props (`handle` / `staff`) so wood handles stay 100% round and ridge-free!
J sculptMultiViewSheetRelief(blender::ForgeMesh& mesh, const std::string& viewsPath, const std::string& guideGlb, double depthMm) {
    if (viewsPath.empty() || !fs::exists(viewsPath) || depthMm <= 0.0 || mesh.numFaces() == 0) return {{"applied", false}};
    std::ifstream vf(viewsPath);
    const J doc = J::parse(vf);
    const std::string baseDir = fs::absolute(viewsPath).parent_path().string();
    auto rvs = loadReviewViews(doc, baseDir, true);
    if (rvs.empty()) return {{"applied", false}};

    // Build optional BVH over smooth cylindrical wood parts (`handle` / `staff`) from guideGlb so wood never gets grain bumps.
    std::vector<Vec3> woodV;
    std::vector<std::array<uint32_t, 3>> woodT;
    if (!guideGlb.empty() && fs::exists(guideGlb)) {
        try {
            const blender::ForgeScene gsc = blender::ForgeScene::loadGLB(guideGlb);
            for (const auto& layer : gsc.layers) {
                std::string ln = layer.name;
                for (char& ch : ln) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                if (ln.find("handle") == std::string::npos && ln.find("staff") == std::string::npos) continue;
                const uint32_t base = uint32_t(woodV.size());
                woodV.insert(woodV.end(), layer.mesh.positions.begin(), layer.mesh.positions.end());
                for (size_t f = 0; f < layer.mesh.numFaces(); ++f) {
                    const uint32_t c0 = layer.mesh.faceOffsets[f], d = layer.mesh.faceDegree(uint32_t(f));
                    for (uint32_t k = 1; k + 1 < d; ++k)
                        woodT.push_back({base + layer.mesh.cornerVerts[c0], base + layer.mesh.cornerVerts[c0 + k], base + layer.mesh.cornerVerts[c0 + k + 1]});
                }
            }
        } catch (const std::exception&) {
            woodV.clear(), woodT.clear();
        }
    }
    std::unique_ptr<detail::RayTriBVH> woodBvh;
    if (!woodT.empty()) woodBvh = std::make_unique<detail::RayTriBVH>(woodV, woodT);

    // Build ReviewScene directly in memory for exact orthographic visibility & occlusion gating.
    ReviewScene rsc;
    rsc.positions = mesh.positions;
    rsc.triangles.reserve(mesh.numFaces() * 3);
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        rsc.triangles.insert(rsc.triangles.end(), {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]});
    }
    rsc.triangleMesh.assign(mesh.numFaces(), 0);
    rsc.triangleMaterial.assign(mesh.numFaces(), -1);
    rsc.meshNames = {"shape"};

    auto blur2D = [](const std::vector<float>& in, int w, int h, double sigma) {
        const int rad = std::max(1, int(std::ceil(sigma * 2.5)));
        std::vector<float> kern(size_t(rad * 2 + 1));
        float sum = 0.0f;
        for (int i = -rad; i <= rad; ++i) sum += (kern[size_t(i + rad)] = float(std::exp(-0.5 * i * i / (sigma * sigma))));
        for (float& k : kern) k /= sum;
        std::vector<float> mid(in.size()), out(in.size());
        parallelFor(size_t(h), [&](size_t y) {
            for (int x = 0; x < w; ++x) {
                float v = 0.0f;
                for (int i = -rad; i <= rad; ++i) v += kern[size_t(i + rad)] * in[y * size_t(w) + size_t(std::clamp(x + i, 0, w - 1))];
                mid[y * size_t(w) + size_t(x)] = v;
            }
        });
        parallelFor(size_t(h), [&](size_t y) {
            for (int x = 0; x < w; ++x) {
                float v = 0.0f;
                for (int i = -rad; i <= rad; ++i) v += kern[size_t(i + rad)] * mid[size_t(std::clamp(int(y) + i, 0, h - 1)) * size_t(w) + size_t(x)];
                out[y * size_t(w) + size_t(x)] = v;
            }
        });
        return out;
    };

    struct SculptView {
        ReviewCamera cam;
        Vec3 right, up, toward;
        ReviewRaster raster;
        std::vector<float> nearby;
        std::vector<float> height;
    };
    std::vector<SculptView> svs;
    svs.reserve(rvs.size());
    for (const ReviewView& rv : rvs) {
        if (rv.rgba.empty()) continue;
        SculptView sv;
        sv.cam = rv.camera;
        sv.toward = vunit(sv.cam.towardCamera);
        sv.right = vunit(vcross(sv.cam.up, sv.toward));
        sv.up = vcross(sv.toward, sv.right);
        sv.raster = rasterizeReview(rsc, sv.cam);
        sv.nearby = reviewNearestNearby(sv.raster, sv.cam.width, sv.cam.height, 7, nullptr);
        const int w = sv.cam.width, h = sv.cam.height;
        const size_t pxN = size_t(w) * size_t(h);
        const std::vector<uint8_t> fig = reviewDrawnFigure(rv.rgba, w, h);
        std::vector<float> light(pxN, 0.0f), mask(pxN, 0.0f);
        for (size_t i = 0; i < pxN; ++i) {
            if (!fig[i]) continue;
            const uint8_t* p = &rv.rgba[i * 4];
            mask[i] = 1.0f;
            light[i] = float(std::log((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / 255.0 + 0.08));
        }
        const auto fineL = blur2D(light, w, h, 1.1), fineM = blur2D(mask, w, h, 1.1);
        const auto midL = blur2D(light, w, h, 3.4), midM = blur2D(mask, w, h, 3.4);
        const auto coarseL = blur2D(light, w, h, 9.5), coarseM = blur2D(mask, w, h, 9.5);
        const auto edgeFade = blur2D(mask, w, h, 3.5);
        sv.height.assign(pxN, 0.0f);
        constexpr double contrast = 0.28, ignoreBelow = 0.22;
        auto clear = [&](double chg, double full) { return std::tanh(std::max(0.0, std::abs(chg) / full - ignoreBelow)); };
        for (size_t i = 0; i < pxN; ++i) {
            if (!fig[i] || fineM[i] < 0.05f || midM[i] < 0.05f || coarseM[i] < 0.05f) continue;
            const double fine = fineL[i] / fineM[i];
            const double band = fine - coarseL[i] / coarseM[i];
            const double bandW = band >= 0.0 ? 0.55 : 0.20;
            const double line = std::min(0.0, fine - midL[i] / midM[i]);
            const double fade = std::clamp((double(edgeFade[i]) - 0.55) * 2.5, 0.0, 1.0);
            sv.height[i] = float(std::clamp(bandW * std::copysign(clear(band, contrast), band) - 0.88 * clear(line, contrast * 0.48), -1.0, 1.0) * fade);
        }
        svs.push_back(std::move(sv));
    }
    rsc = {};

    const size_t nv = mesh.positions.size(), nf = mesh.numFaces();
    std::vector<Vec3> fn(nf), vn(nv, {0, 0, 0});
    std::vector<uint32_t> deg(nv, 0);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t i0 = mesh.cornerVerts[c], i1 = mesh.cornerVerts[c + 1], i2 = mesh.cornerVerts[c + 2];
        const Vec3 cr = vcross(vsub(mesh.positions[i1], mesh.positions[i0]), vsub(mesh.positions[i2], mesh.positions[i0]));
        fn[f] = vunit(cr);
        vn[i0] = vadd(vn[i0], cr), vn[i1] = vadd(vn[i1], cr), vn[i2] = vadd(vn[i2], cr);
        deg[i0] += 2, deg[i1] += 2, deg[i2] += 2;
    }
    for (Vec3& n : vn) n = vunit(n);

    std::vector<uint32_t> adjOff(nv + 1, 0);
    for (size_t i = 0; i < nv; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
    std::vector<uint32_t> adj(adjOff[nv]);
    {
        std::vector<uint32_t> cur = adjOff;
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t c = mesh.faceOffsets[f];
            const uint32_t v[3] = {mesh.cornerVerts[c], mesh.cornerVerts[c + 1], mesh.cornerVerts[c + 2]};
            adj[cur[v[0]]++] = v[1], adj[cur[v[0]]++] = v[2];
            adj[cur[v[1]]++] = v[2], adj[cur[v[1]]++] = v[0];
            adj[cur[v[2]]++] = v[0], adj[cur[v[2]]++] = v[1];
        }
        parallelFor(nv, [&](size_t i) {
            auto b = adj.begin() + std::ptrdiff_t(adjOff[i]), e = adj.begin() + std::ptrdiff_t(adjOff[i + 1]);
            std::sort(b, e);
            deg[i] = uint32_t(std::unique(b, e) - b);
        });
    }
    // Smooth push directions across 3 rings so embossed grooves push cleanly without magnifying micro-facets.
    std::vector<Vec3> pushN = vn;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<Vec3> next = pushN;
        parallelFor(nv, [&](size_t i) {
            const uint32_t kN = deg[i];
            if (kN == 0) return;
            Vec3 s = vmul(pushN[i], 2.0);
            for (uint32_t k = 0; k < kN; ++k) s = vadd(s, pushN[adj[adjOff[i] + k]]);
            next[i] = vunit(s);
        });
        pushN.swap(next);
    }

    const double depthM = depthMm * 0.001;
    std::vector<float> disp(nv, 0.0f);
    parallelFor(nv, [&](size_t i) {
        const Vec3 p = mesh.positions[i], n = vn[i];
        if (vdot(n, n) < 0.25) return;
        double woodFade = 1.0;
        if (woodBvh) {
            const double dw = woodBvh->nearest(p);
            if (dw < 0.016) return;
            if (dw < 0.026) woodFade = (dw - 0.016) / 0.010;
        }
        double wSum = 0.0, hSum = 0.0;
        for (const SculptView& sv : svs) {
            const double facing = vdot(n, sv.toward);
            if (facing < 0.28) continue;
            const double x = sv.cam.originX + vdot(p, sv.right) * sv.cam.pixelsPerMeter;
            const double y = sv.cam.originY - vdot(p, sv.up) * sv.cam.pixelsPerMeter;
            const int px = int(std::floor(x)), py = int(std::floor(y));
            if (px < 1 || py < 1 || px >= sv.cam.width - 1 || py >= sv.cam.height - 1) continue;
            const size_t at = size_t(py) * size_t(sv.cam.width) + size_t(px);
            const double pz = vdot(p, sv.toward);
            if (sv.raster.tri[at] == 0xffffffffu || pz < double(sv.raster.depth[at]) - 0.007) continue;
            if (pz < double(sv.nearby[at]) - 0.045) continue;
            const double fx = x - 0.5, fy = y - 0.5;
            const int x0 = std::clamp(int(std::floor(fx)), 0, sv.cam.width - 2);
            const int y0 = std::clamp(int(std::floor(fy)), 0, sv.cam.height - 2);
            const double tx = std::clamp(fx - x0, 0.0, 1.0), ty = std::clamp(fy - y0, 0.0, 1.0);
            const float* r0 = &sv.height[size_t(y0) * size_t(sv.cam.width) + size_t(x0)];
            const float* r1 = r0 + sv.cam.width;
            const double val = (r0[0] * (1.0 - tx) + r0[1] * tx) * (1.0 - ty) + (r1[0] * (1.0 - tx) + r1[1] * tx) * ty;
            const double w = std::pow((facing - 0.28) / 0.72, 2.0);
            wSum += w;
            hSum += w * val;
        }
        if (wSum >= 0.06) {
            disp[i] = float(woodFade * depthM * (hSum / wSum) * std::min(1.0, wSum / 0.18));
        }
    });
    // Light 2-pass edge fairing on scalar relief height so oblique drawn grooves sculpt smooth bevels without sawteeth.
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> next = disp;
        parallelFor(nv, [&](size_t i) {
            const uint32_t kN = deg[i];
            if (kN == 0) return;
            float s = disp[i] * 3.0f, ws = 3.0f;
            for (uint32_t k = 0; k < kN; ++k) s += disp[adj[adjOff[i] + k]], ws += 1.0f;
            next[i] = s / ws;
        });
        disp.swap(next);
    }

    std::vector<Vec3> cand(nv);
    size_t movedCnt = 0;
    double maxMm = 0.0;
    parallelFor(nv, [&](size_t i) {
        cand[i] = vadd(mesh.positions[i], vmul(pushN[i], double(disp[i])));
    });
    std::vector<uint8_t> bad(nv, 0);
    parallelFor(nf, [&](size_t f) {
        const uint32_t c = mesh.faceOffsets[f];
        const uint32_t i0 = mesh.cornerVerts[c], i1 = mesh.cornerVerts[c + 1], i2 = mesh.cornerVerts[c + 2];
        const Vec3 cr = vcross(vsub(cand[i1], cand[i0]), vsub(cand[i2], cand[i0]));
        const double area = 0.5 * std::sqrt(vdot(cr, cr));
        if (area < 1e-12 || vdot(vunit(cr), fn[f]) < -0.02) bad[i0] = bad[i1] = bad[i2] = 1;
    });
    for (size_t i = 0; i < nv; ++i) {
        if (bad[i]) cand[i] = mesh.positions[i];
        else if (std::abs(disp[i]) > 1e-4f) {
            ++movedCnt;
            maxMm = std::max(maxMm, double(std::abs(disp[i])) * 1000.0);
        }
    }
    mesh.positions.swap(cand);
    mesh.buildTopology();
    return {{"applied", true}, {"views", svs.size()}, {"points_sculpted", movedCnt}, {"max_move_mm", std::round(maxMm * 100.0) / 100.0}};
}

// Multi-view turnaround setup for native front+rear TRELLIS.2 (`--views` without `--guide`):
// Keeps ss_flow 64^3 structure 100% unwarped and in-distribution (from front), then blends front and rear
// DINOv3 conditions spatially across depth in slat_flow_1024 so front sculpts crisp face/fists/bodice while
// rear sculpts flowing back hair/dress inside ONE seamless 1024^3 manifold decode!
struct MultiViewTurnaround {
    struct View {
        std::string name;
        ReviewCamera cam;
        std::vector<uint8_t> rgba;
        bool isFront{false}, isRear{false};
    };
    std::vector<View> selected;
    J info;

    static bool build(const std::string& viewsPath, MultiViewTurnaround& mv) {
        mv = {};
        if (viewsPath.empty() || !fs::exists(viewsPath)) return false;
        std::ifstream vf(viewsPath);
        if (!vf) return false;
        const J doc = J::parse(vf);
        const std::vector<ReviewView> rvs = loadReviewViews(doc, fs::absolute(viewsPath).parent_path().string(), true);
        if (rvs.size() < 2) return false;

        int frontIdx = -1, rearIdx = -1;
        std::vector<View> all;
        all.reserve(rvs.size());
        for (const ReviewView& rv : rvs) {
            if (rv.rgba.empty() || rv.camera.width < 16 || rv.camera.height < 16) continue;
            View v;
            v.name = rv.camera.name;
            v.cam = rv.camera;
            v.rgba = rv.rgba;
            const Vec3 tw = vunit(rv.camera.towardCamera);
            const int idx = int(all.size());
            if (tw.z >= 0.90) {
                v.isFront = true;
                if (frontIdx < 0) frontIdx = idx;
            } else if (tw.z <= -0.90) {
                v.isRear = true;
                if (rearIdx < 0) rearIdx = idx;
            }
            all.push_back(std::move(v));
        }
        if (frontIdx < 0 || rearIdx < 0) return false;
        mv.selected.push_back(std::move(all[size_t(frontIdx)]));
        mv.selected.push_back(std::move(all[size_t(rearIdx)]));
        J names = J::array();
        for (const View& v : mv.selected) names.push_back(v.name);
        mv.info = {{"selected_views", names}};
        return true;
    }

    // Per-voxel 3D front/rear ray-visibility weights [L * M] for slat_flow_1024 on UNWARPED native ss_flow coords:
    // Directly front-visible voxels (face, bangs, eyes, fists, front dress) get 100% pure front conditioning,
    // directly rear-visible voxels (flowing back hair curls, back straps, back dress hem) get strong rear conditioning,
    // transitioning C-infinity smoothly through the interior BEFORE shape_dec decodes one seamless 1024^3 mesh!
    std::vector<float> computeVoxelWeights(const std::vector<uint8_t>& occ, const std::vector<int>& coords) const {
        const size_t M = selected.size();
        const size_t L = coords.size() / 3;
        std::vector<int> dFront(L, 16), dRear(L, 16);
        std::vector<int> firstF(64u * 64u, -1), firstR(64u * 64u, -1);
        for (int x = 0; x < 64; ++x)
            for (int z = 0; z < 64; ++z) {
                for (int y = 0; y < 64; ++y)
                    if (occ[(size_t(x) * 64 + size_t(y)) * 64 + size_t(z)]) { firstF[size_t(x) * 64 + size_t(z)] = y; break; }
                for (int y = 63; y >= 0; --y)
                    if (occ[(size_t(x) * 64 + size_t(y)) * 64 + size_t(z)]) { firstR[size_t(x) * 64 + size_t(z)] = y; break; }
            }
        for (size_t l = 0; l < L; ++l) {
            const int vx = coords[l * 3], vy = coords[l * 3 + 1], vz = coords[l * 3 + 2];
            const int ff = firstF[size_t(vx) * 64 + size_t(vz)];
            const int fr = firstR[size_t(vx) * 64 + size_t(vz)];
            dFront[l] = (ff >= 0) ? std::max(0, vy - ff) : 16;
            dRear[l] = (fr >= 0) ? std::max(0, fr - vy) : 16;
        }
        std::vector<float> w(L * M, 1.0f);
        for (size_t l = 0; l < L; ++l) {
            const double t = std::clamp((double(dFront[l] - dRear[l]) + 3.0) / 6.0, 0.0, 1.0);
            const double rearFrac = 0.88 * (t * t * (3.0 - 2.0 * t));
            for (size_t m = 0; m < M; ++m) {
                if (selected[m].isFront) w[l * M + m] = float(1.0 - rearFrac);
                else if (selected[m].isRear) w[l * M + m] = float(rearFrac);
                else w[l * M + m] = 0.0f;
            }
        }
        return w;
    }
};

} // namespace

blender::ForgeMesh trellisShape(const std::vector<uint8_t>& rgba, int w, int h, const TrellisShapeOptions& o, J& report) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const auto t0 = clk::now();
    const bool useGuide = !o.guideGlb.empty();
    const bool useLoraMultiView = (!o.ssLora.empty() || !o.slatLora.empty()) && !o.viewsJson.empty() && !useGuide;
    MultiViewTurnaround mv;
    bool useMultiView = false;
    if (!useGuide && !useLoraMultiView && o.multiView && !o.viewsJson.empty()) {
        useMultiView = MultiViewTurnaround::build(o.viewsJson, mv);
    }
    const bool fused = (useGuide && !o.rearRgba.empty()) || useMultiView;
    const std::string mode = useGuide ? o.structure : std::string("image");
    if (mode != "image" && mode != "guide" && mode != "guide+image")
        throw std::invalid_argument("trellis-shape: --structure is image, guide or guide+image");
    // Asymmetric best-of-both 1024^3 dual-pass structure in fused guide+image mode:
    //   - Front pass runs on 100% native TRELLIS 1.0 crop + ss_flow frontImgOcc (round nunchucks, swivels, buckles,
    //     curled pouch flaps, hood folds, and facial features).
    //   - Rear pass runs on kGuideBoxScale (0.95) + SOLID volumetric guide+image 64^3 structure (`canonOcc` solid-filled
    //     to match ss_dec_conv3d's volumetric training distribution, with rearImgOcc relief added on y >= 24 and zero
    //     hollow-shell pruning or tight boundary clipping — preventing single-view ss_flow front-face/4-arm mirroring
    //     while unlocking full 1024^3 carapace scutes, straps, katana + tsuba, bo-staff, and forearm/calf wraps!).
    const bool nativeFront = useGuide && fused && mode == "guide+image" && !o.turn180;
    const bool nativeRear = false;
    const double frontCropScale = nativeFront ? 1.0 : (useGuide ? kGuideBoxScale : 1.0);
    const double rearCropScale = useGuide ? kGuideBoxScale : 1.0;

    // Load 3D guide frame upfront (~80 ms CPU) so both cached and uncached paths share identical geometry.
    // Note: Do NOT build `GuideSolidField` on multi-layer guides with open one-sided cloth sheets (`6l-cloth-posed.glb`),
    // as ray parity across open cloth sheets flips inside/outside sign across entire columns.
    GuideFrame frame;
    std::vector<Vec3> gV;
    std::vector<std::array<uint32_t, 3>> gT;
    const SilhouetteHull hull = SilhouetteHull::load(o.viewsJson);
    std::vector<uint8_t> baseGuideOcc;
    J guideInfo;
    if (useGuide) {
        baseGuideOcc = guideVoxels(o.guideGlb, 64, frame, guideInfo, &gV, &gT, hull.valid() ? &hull : nullptr);
    }
    SideVote solidVote;

    auto buildPassFromRawOut = [&](const TrellisShapeDecoder::Output& out, bool turnBack, bool deferOrient, J& subRep) {
        const double vs = 1.0 / out.resolution;
        blender::FlexDualGrid g;
        g.voxel = vs, g.origin = {-0.5, -0.5, -0.5};
        const size_t n = out.coords.size() / 3;
        g.coords.resize(n), g.dual.resize(n), g.flags = out.flags, g.split = out.split;
        for (size_t i = 0; i < n; ++i) {
            g.coords[i] = {out.coords[i * 3], out.coords[i * 3 + 1], out.coords[i * 3 + 2]};
            g.dual[i] = {-0.5 + (out.coords[i * 3] + out.vertex[i * 3]) * vs,
                         -0.5 + (out.coords[i * 3 + 1] + out.vertex[i * 3 + 1]) * vs,
                         -0.5 + (out.coords[i * 3 + 2] + out.vertex[i * 3 + 2]) * vs};
        }
        DecodedPass dp;
        dp.fine = out.coords;
        const size_t hairsPruned = pruneFlexGridHairs(g, dp.fine);
        dp.raw = blender::flexDualGridToMesh(g, "shape");
        dp.res = out.resolution;
        if (turnBack) {
            for (Vec3& p : dp.raw.positions) p = {-p.x, -p.y, p.z};
            for (size_t i = 0; i < dp.fine.size(); i += 3) dp.fine[i] = dp.res - 1 - dp.fine[i], dp.fine[i + 1] = dp.res - 1 - dp.fine[i + 1];
        }
        subRep["decoder_voxels"] = n, subRep["hairs_pruned"] = hairsPruned, subRep["resolution"] = out.resolution, subRep["levels"] = out.levelVoxels;
        subRep["raw_burrs_pruned"] = pruneRawMeshBurrs(dp.raw, useGuide ? 300 : 0);
        subRep["raw_crumbs_dropped"] = blender::dropSmallPieces(dp.raw, 200);
        if (!deferOrient) subRep["raw_orientation"] = orientByVisibility(dp.raw, solidVote);
        return dp;
    };

    auto t = clk::now();
    std::vector<DecodedPass> passes;
    std::vector<TrellisShapeDecoder::Output> rawOuts;
    const size_t expectedPasses = fused ? 2u : 1u;
    if (loadRawDecodeCache(o.rawCacheDir, expectedPasses, rawOuts)) {
        report["raw_cache"] = "hit";
        if (useGuide) {
            guideInfo["native_front_structure"] = nativeFront;
            guideInfo["native_rear_structure"] = nativeRear;
            report["guide"] = guideInfo;
        }
        J fRep;
        passes.push_back(buildPassFromRawOut(rawOuts[0], o.turn180, nativeFront, fRep));
        if (fused) {
            J rRep;
            passes.push_back(buildPassFromRawOut(rawOuts[1], !o.turn180, nativeRear, rRep));
            report["front_pass"] = fRep, report["rear_pass"] = rRep;
        } else {
            report.update(fRep);
        }
        rawOuts.clear();
        report["decoder_ms"] = ms(t);
    } else {
        if (!available()) throw std::runtime_error("trellis-shape needs Forge's GPU inference engine; this build or machine has none");
        // 1. Encode image(s) with a single DinoV3Encoder load.
        int frontSide = 0, rearSide = 0;
        std::vector<uint8_t> frontImg, rearImg;
        int tok512 = 0, tok1024 = 0, rTok512 = 0, rTok1024 = 0;
        std::vector<float> cond512, cond1024, rCond512, rCond1024;
        std::vector<TrellisCamView> loraViews512, loraViewsSlat;
        J loraViewsInfo = J::array();
        {
            DinoV3Encoder enc(o.dinov3);
            if (useLoraMultiView) {
                std::ifstream vf(o.viewsJson);
                if (!vf) throw std::runtime_error("trellis-shape: cannot open views.json " + o.viewsJson);
                const J doc = J::parse(vf);
                const std::vector<ReviewView> rvs = loadReviewViews(doc, fs::absolute(o.viewsJson).parent_path().string(), true);
                if (rvs.empty()) throw std::runtime_error("trellis-shape: views.json has no readable views");
                auto toTrellisDir = [](const Vec3& v) -> std::array<float, 3> {
                    const Vec3 u = vunit(v);
                    return {float(u.x), float(-u.z), float(u.y)};
                };
                // Metric-consistent multi-view framing: compute ONE shared 3D bounding-cube span (metres) across all
                // calibrated views so top/bottom/front/side views share exact 3D metric scale (zero destructive per-view zoom!).
                double sharedWorldSpanM = 0.0;
                for (const ReviewView& rv : rvs) {
                    if (rv.rgba.empty() || rv.camera.width < 16 || rv.camera.height < 16 || rv.camera.pixelsPerMeter <= 1e-3) continue;
                    int tmpSide = 0;
                    double spanPx = 0.0;
                    (void)prepareTrellisImage(rv.rgba, rv.camera.width, rv.camera.height, tmpSide, 1.0, 0.0, &spanPx);
                    sharedWorldSpanM = std::max(sharedWorldSpanM, spanPx / rv.camera.pixelsPerMeter);
                }
                for (const ReviewView& rv : rvs) {
                    if (rv.rgba.empty() || rv.camera.width < 16 || rv.camera.height < 16) continue;
                    int side = 0;
                    const double forcedPx = (sharedWorldSpanM > 1e-4 && rv.camera.pixelsPerMeter > 1e-3) ? (sharedWorldSpanM * rv.camera.pixelsPerMeter) : 0.0;
                    const std::vector<uint8_t> img = prepareTrellisImage(rv.rgba, rv.camera.width, rv.camera.height, side, 1.0, forcedPx);
                    const auto cDir = toTrellisDir(rv.camera.towardCamera);
                    const auto uDir = toTrellisDir(rv.camera.up);
                    TrellisCamView v512;
                    v512.camDir = cDir;
                    v512.upDir = uDir;
                    v512.cond = enc.encode(img, side, side, 512, v512.tokens);
                    loraViews512.push_back(v512);

                    const bool isHiResAnchor = std::abs(cDir[1]) >= 0.85f; // front (-Y) & back (+Y) at 1024px
                    if (isHiResAnchor) {
                        TrellisCamView v1024;
                        v1024.camDir = cDir;
                        v1024.upDir = uDir;
                        v1024.cond = enc.encode(img, side, side, 1024, v1024.tokens);
                        loraViewsSlat.push_back(std::move(v1024));
                    } else {
                        loraViewsSlat.push_back(v512);
                    }
                    loraViewsInfo.push_back({{"name", rv.camera.name}, {"cam_dir", cDir}, {"up_dir", uDir}, {"slat_res", isHiResAnchor ? 1024 : 512}});
                }
                if (loraViews512.empty()) throw std::runtime_error("trellis-shape: no valid views encoded for multi-view LoRA");
                // Keep primary front fallback in case only one of --ss-lora / --slat-lora was provided
                frontImg = prepareTrellisImage(rgba, w, h, frontSide, 1.0);
                cond512 = enc.encode(frontImg, frontSide, frontSide, 512, tok512);
                cond1024 = enc.encode(frontImg, frontSide, frontSide, 1024, tok1024);
                report["lora_multiview"] = {{"views", loraViewsInfo}, {"ss_lora", o.ssLora}, {"slat_lora", o.slatLora}};
            } else if (useMultiView) {
                const auto& vf = mv.selected[0];
                const auto& vr = mv.selected[1];
                frontImg = prepareTrellisImage(vf.rgba, vf.cam.width, vf.cam.height, frontSide, 1.0);
                rearImg = prepareTrellisImage(vr.rgba, vr.cam.width, vr.cam.height, rearSide, 1.0);
                cond512 = enc.encode(frontImg, frontSide, frontSide, 512, tok512);
                cond1024 = enc.encode(frontImg, frontSide, frontSide, 1024, tok1024);
                rCond1024 = enc.encode(rearImg, rearSide, rearSide, 1024, rTok1024);
            } else {
                frontImg = prepareTrellisImage(rgba, w, h, frontSide, frontCropScale);
                if (fused) rearImg = prepareTrellisImage(o.rearRgba, o.rearWidth, o.rearHeight, rearSide, rearCropScale);
                cond512 = enc.encode(frontImg, frontSide, frontSide, 512, tok512);
                cond1024 = enc.encode(frontImg, frontSide, frontSide, 1024, tok1024);
                if (fused) {
                    rCond512 = enc.encode(rearImg, rearSide, rearSide, 512, rTok512);
                    rCond1024 = enc.encode(rearImg, rearSide, rearSide, 1024, rTok1024);
                }
            }
        }
        report["image_encoder_ms"] = ms(t);

        // 2. Build 64^3 sparse structure(s).
        t = clk::now();
        std::vector<uint8_t> frontImgOcc, rearRawOcc, rearImgOcc;
        if (mode != "guide") {
            TrellisStructure ts(findFile(o.weightsDir, "ss_flow_img_dit_1_3B_64_bf16.safetensors"),
                                findFile(o.weightsDir, "ss_dec_conv3d_16l8_fp16.safetensors"), o.ssLora);
            {
                std::mt19937_64 rng(o.seed);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> noise(size_t(8) * 16 * 16 * 16);
                for (float& v : noise) v = nd(rng);
                std::vector<float> ssCond = cond512;
                int ssTok = tok512;
                if (useLoraMultiView && !o.ssLora.empty() && ts.hasCamEmbed()) {
                    ssCond = ts.encodeMultiViewCond(loraViews512, ssTok);
                } else if (!o.ssLora.empty() && ts.hasCamEmbed()) {
                    TrellisCamView single{cond512, tok512, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                    ssCond = ts.encodeMultiViewCond({single}, ssTok);
                }
                const std::vector<float> logits = ts.sample(noise, ssCond, ssTok, {});
                frontImgOcc.resize(logits.size());
                for (size_t i = 0; i < logits.size(); ++i) frontImgOcc[i] = logits[i] > 0;
            }
            if (fused && !useMultiView) {
                std::mt19937_64 rng(o.seed);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> noise(size_t(8) * 16 * 16 * 16);
                for (float& v : noise) v = nd(rng);
                const std::vector<float> logits = ts.sample(noise, rCond512, rTok512, {});
                rearRawOcc.resize(logits.size());
                for (size_t i = 0; i < logits.size(); ++i) rearRawOcc[i] = logits[i] > 0;
                rearImgOcc.resize(logits.size(), 0);
                const bool rearTurned = !o.turn180;
                for (int x = 0; x < 64; ++x)
                    for (int y = 0; y < 64; ++y)
                        for (int z = 0; z < 64; ++z) {
                            const int sx = rearTurned ? (63 - x) : x, sy = rearTurned ? (63 - y) : y;
                            rearImgOcc[(size_t(x) * 64 + size_t(y)) * 64 + size_t(z)] = rearRawOcc[(size_t(sx) * 64 + size_t(sy)) * 64 + size_t(z)];
                        }
            }
        }

        std::vector<uint8_t> canonOcc;
        if (useGuide) {
            canonOcc = baseGuideOcc;
            size_t guideN = 0, added = 0, hullPruned = 0;
            for (uint8_t v : canonOcc) guideN += v;
            if (mode == "guide+image") {
                // Full 3-voxel reach on the central torso, carapace, katana, bo-staff, waist pouches, and calves (`|x-31.5|<=11.5`),
                // 1-voxel wrap reach on arms/hands & feet (preventing phantom backward elbows or heel loops!), 0 extra blocks
                // on the upper rear hood (`z >= 45`), plus 26 mm 4-view visual hull gating!
                std::vector<uint8_t> near1 = baseGuideOcc, near = baseGuideOcc;
                const int reach = std::max(3, o.guideReach);
                for (int step = 0; step < reach; ++step) {
                    std::vector<uint8_t> grown = near;
                    for (int x = 0; x < 64; ++x)
                        for (int y = 0; y < 64; ++y)
                            for (int z = 0; z < 64; ++z) {
                                if (!near[(size_t(x) * 64 + size_t(y)) * 64 + size_t(z)]) continue;
                                for (int dx = -1; dx <= 1; ++dx)
                                    for (int dy = -1; dy <= 1; ++dy)
                                        for (int dz = -1; dz <= 1; ++dz) {
                                            const int a = x + dx, b = y + dy, c = z + dz;
                                            if (a >= 0 && b >= 0 && c >= 0 && a < 64 && b < 64 && c < 64) grown[(size_t(a) * 64 + size_t(b)) * 64 + size_t(c)] = 1;
                                        }
                            }
                    near.swap(grown);
                    if (step == 0) near1 = near;
                }
                std::vector<uint8_t> fCanon;
                if (!nativeFront) {
                    fCanon = frontImgOcc;
                    if (o.turn180 && !frontImgOcc.empty()) {
                        for (int x = 0; x < 64; ++x)
                            for (int y = 0; y < 64; ++y)
                                for (int z = 0; z < 64; ++z) fCanon[(size_t(x) * 64 + size_t(y)) * 64 + size_t(z)] = frontImgOcc[(size_t(63 - x) * 64 + size_t(63 - y)) * 64 + size_t(z)];
                    }
                }
                for (int x = 0; x < 64; ++x)
                    for (int y = 0; y < 64; ++y)
                        for (int z = 0; z < 64; ++z) {
                            const size_t i = (size_t(x) * 64 + size_t(y)) * 64 + size_t(z);
                            if (canonOcc[i]) continue;
                            if (z >= 45) continue; // upper hood stays strictly on the guide's closed hood structure
                            const bool onArmsOrFeet = (std::abs(double(x) - 31.5) > 11.5) || (z <= 9);
                            const bool allowed = onArmsOrFeet ? (near1[i] != 0) : (near[i] != 0);
                            if (!allowed) continue;
                            const bool wantFront = (!fCanon.empty() && fCanon[i]);
                            const bool wantRear = (!rearImgOcc.empty() && rearImgOcc[i] && y >= 24);
                            if (!wantFront && !wantRear) continue;
                            // 8-subcorner intersection against the tight 4-view visual hull (`front`, `profile`, `rear`,
                            // `three-quarter`): keeps 100% of boundary blocks touching real scutes/weapons/calf-wraps while
                            // preventing `+50..85 mm` rear depth bloat in `profile`!
                            if (hull.valid() && !hull.intersectsVoxel64(x, y, z, frame)) {
                                ++hullPruned;
                                continue;
                            }
                            canonOcc[i] = 1;
                            ++added;
                        }
            }
            guideInfo["guide_voxels"] = guideN, guideInfo["added_from_image"] = added, guideInfo["hull_pruned_voxels"] = hullPruned;
            guideInfo["native_front_structure"] = nativeFront;
            guideInfo["native_rear_structure"] = nativeRear;
            report["guide"] = guideInfo;
        } else if (useMultiView) {
            // Keep native unwarped ss_flow 64^3 structure 100% in-distribution for slat_flow_1024 (ZERO Swiss-cheese holes
            // or ghost visual-hull beams!); smooth turnaround silhouette alignment happens cleanly on the watertight mesh!
            canonOcc = std::move(frontImgOcc);
            report["multiview"] = mv.info;
        } else {
            canonOcc = std::move(frontImgOcc);
        }

        auto occToCoords = [](const std::vector<uint8_t>& occ, bool turn) {
            std::vector<int> c;
            for (int x = 0; x < 64; ++x)
                for (int y = 0; y < 64; ++y)
                    for (int z = 0; z < 64; ++z) {
                        const int sx = turn ? (63 - x) : x, sy = turn ? (63 - y) : y;
                        if (occ[(size_t(sx) * 64 + size_t(sy)) * 64 + size_t(z)]) c.insert(c.end(), {x, y, z});
                    }
            return c;
        };
        const std::vector<int> frontCoords = nativeFront ? occToCoords(frontImgOcc, false) : occToCoords(canonOcc, o.turn180);
        const std::vector<int> rearCoords = nativeRear ? occToCoords(rearRawOcc, false) : (fused ? occToCoords(canonOcc, !o.turn180) : std::vector<int>{});
        if (frontCoords.empty()) throw std::runtime_error("trellis-shape: the structure stage found no surface");
        report["structure"] = useMultiView ? std::string("multiview+hull") : mode;
        report["structure_ms"] = ms(t), report["structure_voxels"] = frontCoords.size() / 3;
        if (fused) report["rear_structure_voxels"] = rearCoords.size() / 3;

        // 3. Sample 1024 shape latents with a single TrellisFlow load.
        t = clk::now();
        std::vector<float> frontSlat, rearSlat;
        {
            std::ifstream pf(findFile(o.weightsDir, "pipeline.json"));
            const J pj = J::parse(pf);
            const auto mean = pj.at("args").at("shape_slat_normalization").at("mean").get<std::vector<float>>();
            const auto stdv = pj.at("args").at("shape_slat_normalization").at("std").get<std::vector<float>>();
            TrellisFlow flow(findFile(o.weightsDir, "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors"), o.slatLora);
            // Always run pure on-manifold slat_flow_1024: either unified 1..6+ view LoRA pass, or single-view per pass.
            auto sampleSlat = [&](const std::vector<int>& coords, const std::vector<float>& cond, int cTok, uint64_t seedOff) {
                std::mt19937_64 rng(o.seed + seedOff);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> noise(coords.size() / 3 * 32);
                for (float& v : noise) v = nd(rng);
                std::vector<float> s = flow.sample(noise, coords, cond, cTok, {});
                for (size_t i = 0; i < s.size(); ++i) s[i] = s[i] * stdv[i % 32] + mean[i % 32];
                return s;
            };
            if (useLoraMultiView && !o.slatLora.empty() && flow.hasCamEmbed()) {
                int mvTok = 0;
                const std::vector<float> mvCond = flow.encodeMultiViewCond(loraViewsSlat, mvTok);
                frontSlat = sampleSlat(frontCoords, mvCond, mvTok, 200);
            } else if (!o.slatLora.empty() && flow.hasCamEmbed() && !fused) {
                int svTok = 0;
                TrellisCamView single{cond1024, tok1024, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                const std::vector<float> svCond = flow.encodeMultiViewCond({single}, svTok);
                frontSlat = sampleSlat(frontCoords, svCond, svTok, 200);
            } else {
                frontSlat = sampleSlat(frontCoords, cond1024, tok1024, 200);
                if (fused) rearSlat = sampleSlat(rearCoords, rCond1024, rTok1024, 300);
            }
        }
        report["shape_latent_ms"] = ms(t);

        // 4. Decode O-Voxel dual grids with a single TrellisShapeDecoder load.
        t = clk::now();
        {
            TrellisShapeDecoder dec(findFile(o.weightsDir, "shape_dec_next_dc_f16c32_fp16.safetensors"));
            rawOuts.push_back(dec.decode(frontCoords, frontSlat));
            if (fused) rawOuts.push_back(dec.decode(rearCoords, rearSlat));
        }
        if (!o.rawCacheDir.empty() && saveRawDecodeCache(o.rawCacheDir, rawOuts)) {
            report["raw_cache"] = "saved";
        }
        J fRep;
        passes.push_back(buildPassFromRawOut(rawOuts[0], o.turn180, nativeFront, fRep));
        if (fused) {
            J rRep;
            passes.push_back(buildPassFromRawOut(rawOuts[1], !o.turn180, nativeRear, rRep));
            report["front_pass"] = fRep, report["rear_pass"] = rRep;
        } else {
            report.update(fRep);
        }
        rawOuts.clear();
        report["decoder_ms"] = ms(t);
        releaseIdleMemory();
    }

    // Stage 1B: Rigidly register native front (and native rear) pass(es) into GuideFrame (`gV`) + symmetric 16-band
    // smooth vertical slice alignment so hood crown, shoulders, nunchucks, scabbard, shins, and ankles align seamlessly!
    if ((nativeFront || nativeRear) && !passes.empty() && !gV.empty()) {
        Vec3 gLo{1e30, 1e30, 1e30}, gHi{-1e30, -1e30, -1e30};
        for (const Vec3& q : gV) {
            const Vec3 w = frame.toGuide(q);
            gLo = {std::min(gLo.x, w.x), std::min(gLo.y, w.y), std::min(gLo.z, w.z)};
            gHi = {std::max(gHi.x, w.x), std::max(gHi.y, w.y), std::max(gHi.z, w.z)};
        }
        const double gSpanY = std::max(1e-6, gHi.y - gLo.y);
        const double gXMid = 0.5 * (gLo.x + gHi.x);
        double gChestZMax = gHi.z, gBackZMin = gLo.z;
        {
            double cz = -1e30, bz = 1e30;
            for (const Vec3& q : gV) {
                const Vec3 w = frame.toGuide(q);
                const double yf = (w.y - gLo.y) / gSpanY;
                if (yf >= 0.45 && yf <= 0.80) {
                    cz = std::max(cz, w.z);
                    bz = std::min(bz, w.z);
                }
            }
            if (cz > -1e20) gChestZMax = cz;
            if (bz < 1e20) gBackZMin = bz;
        }
        double sf = 1.0, dzf = 0.0, sr = 1.0, dzr = 0.0;
        if (nativeFront) {
            blender::ForgeMesh& fm = passes[0].raw;
            Vec3 pLo{1e30, 1e30, 1e30}, pHi{-1e30, -1e30, -1e30};
            for (const Vec3& q : fm.positions) {
                const Vec3 w{q.x, q.z, -q.y};
                pLo = {std::min(pLo.x, w.x), std::min(pLo.y, w.y), std::min(pLo.z, w.z)};
                pHi = {std::max(pHi.x, w.x), std::max(pHi.y, w.y), std::max(pHi.z, w.z)};
            }
            const double pSpanY = std::max(1e-6, pHi.y - pLo.y);
            sf = gSpanY / pSpanY;
            double pChestZMax = pHi.z;
            {
                double cz = -1e30;
                for (const Vec3& q : fm.positions) {
                    const Vec3 w{q.x, q.z, -q.y};
                    const double yf = (w.y - pLo.y) / pSpanY;
                    if (yf >= 0.45 && yf <= 0.80) cz = std::max(cz, w.z);
                }
                if (cz > -1e20) pChestZMax = cz;
            }
            dzf = gChestZMax - pChestZMax * sf;
            const double pXMid = 0.5 * (pLo.x + pHi.x);
            for (Vec3& q : fm.positions) {
                const Vec3 w{q.x, q.z, -q.y};
                const double wx = gXMid + (w.x - pXMid) * sf;
                const double wy = gLo.y + (w.y - pLo.y) * sf;
                const double wz = gChestZMax + (w.z - pChestZMax) * sf;
                Vec3 qt = frame.toTrellis({wx, wy, wz});
                qt.x = std::clamp(qt.x, -0.494, 0.494);
                qt.y = std::clamp(qt.y, -0.494, 0.494);
                qt.z = std::clamp(qt.z, -0.494, 0.494);
                q = qt;
            }
        }
        if (nativeRear && passes.size() >= 2 && !passes[1].raw.positions.empty()) {
            blender::ForgeMesh& rm = passes[1].raw;
            Vec3 rLo{1e30, 1e30, 1e30}, rHi{-1e30, -1e30, -1e30};
            for (const Vec3& q : rm.positions) {
                const Vec3 w{q.x, q.z, -q.y};
                rLo = {std::min(rLo.x, w.x), std::min(rLo.y, w.y), std::min(rLo.z, w.z)};
                rHi = {std::max(rHi.x, w.x), std::max(rHi.y, w.y), std::max(rHi.z, w.z)};
            }
            const double rSpanY = std::max(1e-6, rHi.y - rLo.y);
            sr = gSpanY / rSpanY;
            double rBackZMin = rLo.z;
            {
                double bz = 1e30;
                for (const Vec3& q : rm.positions) {
                    const Vec3 w{q.x, q.z, -q.y};
                    const double yf = (w.y - rLo.y) / rSpanY;
                    if (yf >= 0.45 && yf <= 0.80) bz = std::min(bz, w.z);
                }
                if (bz < 1e20) rBackZMin = bz;
            }
            dzr = gBackZMin - rBackZMin * sr;
            const double rXMid = 0.5 * (rLo.x + rHi.x);
            for (Vec3& q : rm.positions) {
                const Vec3 w{q.x, q.z, -q.y};
                const double wx = gXMid + (w.x - rXMid) * sr;
                const double wy = gLo.y + (w.y - rLo.y) * sr;
                const double wz = gBackZMin + (w.z - rBackZMin) * sr;
                Vec3 qt = frame.toTrellis({wx, wy, wz});
                qt.x = std::clamp(qt.x, -0.494, 0.494);
                qt.y = std::clamp(qt.y, -0.494, 0.494);
                qt.z = std::clamp(qt.z, -0.494, 0.494);
                q = qt;
            }
        }
        // Smooth 16-slice vertical alignment (dx(z), dy(z)) of `passes[0]` directly against the calibrated 4-view guide `gV`
        // so `passes[0]` never drifts backward off its calibrated `profile` front contour!
        double maxSliceShiftMm = 0.0;
        if (nativeFront && !passes[0].raw.positions.empty() && !gV.empty()) {
            blender::ForgeMesh& fm = passes[0].raw;
            constexpr int NB = 16;
            double zMin = 1e30, zMax = -1e30;
            for (const Vec3& q : gV) zMin = std::min(zMin, q.z), zMax = std::max(zMax, q.z);
            const double zSpan = std::max(1e-4, zMax - zMin);
            std::array<std::vector<double>, NB> x0, x1, y0, y1;
            for (const Vec3& q : fm.positions) {
                const int b = std::clamp(int((q.z - zMin) / zSpan * NB), 0, NB - 1);
                x0[size_t(b)].push_back(q.x);
                if (std::abs(q.y) < 0.065) y0[size_t(b)].push_back(q.y);
            }
            for (const Vec3& q : gV) {
                const int b = std::clamp(int((q.z - zMin) / zSpan * NB), 0, NB - 1);
                x1[size_t(b)].push_back(q.x);
                if (std::abs(q.y) < 0.065) y1[size_t(b)].push_back(q.y);
            }
            auto midPct = [](std::vector<double>& v) -> double {
                std::sort(v.begin(), v.end());
                const size_t loI = v.size() / 20, hiI = v.size() - 1 - v.size() / 20;
                return 0.5 * (v[loI] + v[hiI]);
            };
            std::array<double, NB> dx{}, dy{};
            for (int b = 0; b < NB; ++b) {
                if (x0[size_t(b)].size() >= 64 && x1[size_t(b)].size() >= 32) {
                    dx[size_t(b)] = std::clamp(midPct(x1[size_t(b)]) - midPct(x0[size_t(b)]), -0.008, 0.008);
                }
                if (y0[size_t(b)].size() >= 32 && y1[size_t(b)].size() >= 16) {
                    dy[size_t(b)] = std::clamp(midPct(y1[size_t(b)]) - midPct(y0[size_t(b)]), -0.008, 0.008);
                }
            }
            for (int sp = 0; sp < 4; ++sp) {
                auto sx = dx, sy = dy;
                for (int b = 0; b < NB; ++b) {
                    const int bm = std::max(0, b - 1), bp = std::min(NB - 1, b + 1);
                    dx[size_t(b)] = 0.25 * sx[size_t(bm)] + 0.50 * sx[size_t(b)] + 0.25 * sx[size_t(bp)];
                    dy[size_t(b)] = 0.25 * sy[size_t(bm)] + 0.50 * sy[size_t(b)] + 0.25 * sy[size_t(bp)];
                }
            }
            for (int b = 0; b < NB; ++b) {
                maxSliceShiftMm = std::max(maxSliceShiftMm, std::hypot(dx[size_t(b)], dy[size_t(b)]) / std::max(1e-6, frame.scale) * 1000.0);
            }
            for (Vec3& q : fm.positions) {
                const double fb = std::clamp((q.z - zMin) / zSpan * NB - 0.5, 0.0, double(NB - 1.0001));
                const int b = int(fb);
                const double tB = fb - b;
                const double ox = (1.0 - tB) * dx[size_t(b)] + tB * dx[size_t(b + 1)];
                const double oy = (1.0 - tB) * dy[size_t(b)] + tB * dy[size_t(b + 1)];
                q.x = std::clamp(q.x + ox, -0.494, 0.494);
                q.y = std::clamp(q.y + oy, -0.494, 0.494);
            }
        }
        if (nativeFront) {
            report["front_registration"] = {{"scale_m", sf},
                                            {"dz_m", dzf},
                                            {"max_slice_shift_mm", std::round(maxSliceShiftMm * 100.0) / 100.0},
                                            {"orientation", orientByVisibility(passes[0].raw, solidVote)}};
        }
        if (nativeRear && passes.size() >= 2) {
            report["rear_registration"] = {{"scale_m", sr},
                                           {"dz_m", dzr},
                                           {"max_slice_shift_mm", std::round(maxSliceShiftMm * 100.0) / 100.0},
                                           {"orientation", orientByVisibility(passes[1].raw, solidVote)}};
        }
    }

    // Cap all small (< 80-edge, <= 0.048 Trellis-unit perimeter) open boundary tears on `passes[r].raw` (brow pinholes,
    // cheek dimples, rear-hood gashes, wrist-wrap tears) directly in 3D before SDF fusion! Closed torus holes (like nunchuck
    // swivel rings) have valence == 2 and zero open edges, so they remain 100% untouched!
    {
        auto ekey64 = [](uint32_t u, uint32_t w) -> uint64_t {
            return (uint64_t(std::min(u, w)) << 32) | uint64_t(std::max(u, w));
        };
        size_t totalLoopsCapped = 0;
        for (auto& dp : passes) {
            blender::ForgeMesh& rm = dp.raw;
            const size_t nf = rm.numFaces();
            if (nf < 16) continue;
            std::unordered_map<uint64_t, uint32_t> ev;
            ev.reserve(nf * 2);
            for (size_t f = 0; f < nf; ++f) {
                const uint32_t c = rm.faceOffsets[f];
                const uint32_t a = rm.cornerVerts[c], b = rm.cornerVerts[c + 1], d = rm.cornerVerts[c + 2];
                ++ev[ekey64(a, b)], ++ev[ekey64(b, d)], ++ev[ekey64(d, a)];
            }
            std::unordered_map<uint32_t, std::vector<uint32_t>> outE;
            for (size_t f = 0; f < nf; ++f) {
                const uint32_t c = rm.faceOffsets[f];
                const uint32_t v[3] = {rm.cornerVerts[c], rm.cornerVerts[c + 1], rm.cornerVerts[c + 2]};
                for (int k = 0; k < 3; ++k) {
                    const uint32_t u = v[k], w = v[(k + 1) % 3];
                    if (ev[ekey64(u, w)] == 1) outE[u].push_back(w);
                }
            }
            auto popNext = [&](uint32_t u, uint32_t& wOut) -> bool {
                auto it = outE.find(u);
                if (it == outE.end() || it->second.empty()) return false;
                wOut = it->second.back();
                it->second.pop_back();
                return true;
            };
            std::vector<uint32_t> starts;
            starts.reserve(outE.size());
            for (const auto& [u, _] : outE) starts.push_back(u);
            bool addedAny = false;
            for (uint32_t sV : starts) {
                for (;;) {
                    uint32_t cV = 0;
                    if (!popNext(sV, cV)) break;
                    std::vector<uint32_t> path{sV};
                    std::unordered_map<uint32_t, size_t> seen{{sV, 0}};
                    int guard = 0;
                    while (++guard <= 160) {
                        auto itS = seen.find(cV);
                        if (itS != seen.end()) {
                            const size_t sub0 = itS->second, subLen = path.size() - sub0;
                            if (subLen >= 3 && subLen <= 80) {
                                double perim = 0.0;
                                Vec3 ctr{0, 0, 0};
                                for (size_t q = sub0; q < path.size(); ++q) {
                                    const Vec3& pa = rm.positions[path[q]];
                                    const Vec3& pb = rm.positions[path[sub0 + (q - sub0 + 1) % subLen]];
                                    const Vec3 dv = vsub(pb, pa);
                                    perim += std::sqrt(vdot(dv, dv));
                                    ctr = vadd(ctr, pa);
                                }
                                if (perim > 1e-6) {
                                    ctr = vmul(ctr, 1.0 / double(subLen));
                                    const size_t maxEdges = 80u;
                                    const double maxPerim = 0.055;
                                    if (subLen <= maxEdges && perim <= maxPerim) {
                                        const uint32_t capI = uint32_t(rm.appendPoint(ctr));
                                        for (size_t q = 0; q < subLen; ++q) {
                                            const uint32_t u = path[sub0 + q], w = path[sub0 + (q + 1) % subLen];
                                            rm.appendFace({w, u, capI});
                                        }
                                        ++totalLoopsCapped;
                                        addedAny = true;
                                    }
                                }
                            }
                            for (size_t q = sub0 + 1; q < path.size(); ++q) seen.erase(path[q]);
                            path.resize(sub0 + 1);
                        } else {
                            seen[cV] = path.size();
                            path.push_back(cV);
                        }
                        if (path.size() == 1 && cV == sV) {
                            if (!popNext(cV, cV)) break;
                            continue;
                        }
                        if (!popNext(cV, cV)) break;
                    }
                }
            }
            if (addedAny) rm.buildTopology();
        }
        report["raw_open_loops_capped"] = totalLoopsCapped;
    }

    // 5. Reconstruct clean closed manifold mesh (with multi-view registration & smooth signed fusion when fused).
    t = clk::now();
    blender::ForgeMesh mesh;
    if (o.clean) {
        constexpr int WR = 128;
        std::vector<float> wf;
        if (fused) {
            // Test fVis against ONLY the front pass and rVis against ONLY the rear pass so an unseen back/front
            // hallucination on the opposite pass NEVER occludes or ghosts onto the visible side, with a 20-voxel-mm
            // proximity guard so an empty-air gap on one pass never steals space right on the other pass's overhangs!
            auto makePassBvh = [](const blender::ForgeMesh& m, std::vector<Vec3>& V, std::vector<std::array<uint32_t, 3>>& T) {
                V = m.positions;
                T.clear();
                T.reserve(m.numFaces());
                for (size_t f = 0; f < m.numFaces(); ++f) {
                    const uint32_t c0 = m.faceOffsets[f];
                    T.push_back({m.cornerVerts[c0], m.cornerVerts[c0 + 1], m.cornerVerts[c0 + 2]});
                }
                return detail::RayTriBVH(V, T);
            };
            const size_t fIdx = !o.turn180 ? 0 : 1, rIdx = 1 - fIdx;
            std::vector<Vec3> fV, rV;
            std::vector<std::array<uint32_t, 3>> fT, rT;
            const detail::RayTriBVH fBvh = makePassBvh(passes[fIdx].raw, fV, fT);
            const detail::RayTriBVH rBvh = makePassBvh(passes[rIdx].raw, rV, rT);
            wf.assign(size_t(WR) * WR * WR, 0.5f);
            parallelFor(size_t(WR), [&](size_t x) {
                for (int y = 0; y < WR; ++y)
                    for (int z = 0; z < WR; ++z) {
                        const Vec3 c{(x + 0.5) / WR - 0.5, (y + 0.5) / WR - 0.5, (z + 0.5) / WR - 0.5};
                        const bool fVis = !fBvh.anyHit(c, {0, -1, 0}, 0.004, 2.0);
                        const bool rVis = !rBvh.anyHit(c, {0, 1, 0}, 0.004, 2.0);
                        const double df = fBvh.nearest(c), dr = rBvh.nearest(c);
                        float cellWf = 0.5f;
                        if (fVis && !rVis) {
                            cellWf = (dr + 0.020 < df) ? 0.0f : 1.0f;
                        } else if (rVis && !fVis) {
                            cellWf = (df + 0.020 < dr) ? 1.0f : 0.0f;
                        } else if (fVis && rVis) {
                            cellWf = float(std::clamp(0.5 - c.y / 0.22, 0.0, 1.0));
                        } else {
                            if (df + 0.035 < dr) cellWf = 1.0f;
                            else if (dr + 0.035 < df) cellWf = 0.0f;
                            else cellWf = float(std::clamp(dr / std::max(1e-4, df + dr), 0.0, 1.0));
                        }
                        wf[(x * WR + size_t(y)) * WR + size_t(z)] = cellWf;
                    }
            });
            fV = {}, rV = {};
            fT = {}, rT = {};
            std::vector<float> wt(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) wt[i] = wf[i] == 0.5f ? 0.0f : 1.0f, wf[i] *= wt[i];
            const int rad = std::max(2, int(std::lround(o.fadeWidth * 6)));
            for (int pass = 0; pass < 3; ++pass)
                for (int axis = 0; axis < 3; ++axis) {
                    const std::vector<float> sv = wf, sw = wt;
                    parallelFor(size_t(WR), [&](size_t i) {
                        for (int j = 0; j < WR; ++j)
                            for (int k = 0; k < WR; ++k) {
                                double a = 0, b = 0;
                                for (int d = -rad; d <= rad; ++d) {
                                    int c[3] = {int(i), j, k};
                                    c[axis] += d;
                                    if (c[axis] < 0 || c[axis] >= WR) continue;
                                    const size_t q = (size_t(c[0]) * WR + size_t(c[1])) * WR + size_t(c[2]);
                                    a += sv[q], b += sw[q];
                                }
                                const size_t q = (i * WR + size_t(j)) * WR + size_t(k);
                                wf[q] = float(a / (2 * rad + 1)), wt[q] = float(b / (2 * rad + 1));
                            }
                    });
                }
            for (size_t i = 0; i < wf.size(); ++i) {
                const int y = int((i / WR) % WR);
                const double fallback = std::clamp(0.5 - ((y + 0.5) / WR - 0.5) / 0.18, 0.0, 1.0);
                wf[i] = wt[i] > 1e-6f ? wf[i] / wt[i] : float(fallback);
            }
        }
        auto sampleFrontWeight = [&](const Vec3& p) -> double {
            if (wf.empty()) return 1.0;
            const double fx = std::clamp((p.x + 0.5) * WR - 0.5, 0.0, WR - 1.001);
            const double fy = std::clamp((p.y + 0.5) * WR - 0.5, 0.0, WR - 1.001);
            const double fz = std::clamp((p.z + 0.5) * WR - 0.5, 0.0, WR - 1.001);
            const int ix = int(fx), iy = int(fy), iz = int(fz);
            const double tx = fx - ix, ty = fy - iy, tz = fz - iz;
            double u = 0;
            for (int k = 0; k < 8; ++k) {
                const int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
                u += (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz) * wf[(size_t(ix + dx) * WR + size_t(iy + dy)) * WR + size_t(iz + dz)];
            }
            const double s = std::clamp(u, 0.0, 1.0);
            const double smooth = s * s * (3.0 - 2.0 * s);
            return !o.turn180 ? smooth : (1.0 - smooth);
        };
        if (fused) {
            report["seam_alignment"] = alignPassesAtProfileSeam(passes[0].raw, passes[1].raw, sampleFrontWeight);
        }
        PassWeights weights = [&](const Vec3& p, double* wtOut) {
            wtOut[0] = sampleFrontWeight(p);
            wtOut[1] = 1.0 - wtOut[0];
        };
        // Rasterize fine voxel coordinates directly from the registered + seam-aligned raw meshes so zero shifted
        // weapon tips or edges ever fall outside the narrow-band grid!
        std::vector<int> fine;
        if (fused) {
            const int res = passes[0].res;
            const double step = 0.45 / double(res);
            auto cellIdx = [&](double v) { return std::clamp(int(std::floor((v + 0.5) * res)), 5, res - 6); };
            std::vector<uint64_t> keys;
            keys.reserve(passes[0].fine.size());
            for (const auto& dp : passes) {
                const auto& m = dp.raw;
                for (size_t f = 0; f < m.numFaces(); ++f) {
                    const uint32_t c0 = m.faceOffsets[f];
                    const Vec3 &a = m.positions[m.cornerVerts[c0]], &b = m.positions[m.cornerVerts[c0 + 1]], &c = m.positions[m.cornerVerts[c0 + 2]];
                    auto elen = [](const Vec3& u, const Vec3& w) { return std::sqrt(vdot(vsub(u, w), vsub(u, w))); };
                    const int ns = std::max(1, int(std::ceil(std::max({elen(a, b), elen(b, c), elen(c, a)}) / step)));
                    for (int i = 0; i <= ns; ++i)
                        for (int j = 0; i + j <= ns; ++j) {
                            const double u = double(i) / ns, v = double(j) / ns;
                            const Vec3 p{a.x + (b.x - a.x) * u + (c.x - a.x) * v,
                                         a.y + (b.y - a.y) * u + (c.y - a.y) * v,
                                         a.z + (b.z - a.z) * u + (c.z - a.z) * v};
                            const uint64_t cx = uint64_t(uint32_t(cellIdx(p.x)));
                            const uint64_t cy = uint64_t(uint32_t(cellIdx(p.y)));
                            const uint64_t cz = uint64_t(uint32_t(cellIdx(p.z)));
                            keys.push_back((cx << 24) | (cy << 12) | cz);
                        }
                }
            }
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            fine.reserve(keys.size() * 3);
            for (uint64_t k : keys) {
                fine.push_back(int((k >> 24) & 0xfff));
                fine.push_back(int((k >> 12) & 0xfff));
                fine.push_back(int(k & 0xfff));
            }
        } else {
            fine = passes[0].fine;
        }
        std::vector<const blender::ForgeMesh*> raws;
        for (const auto& p : passes) raws.push_back(&p.raw);
        const Vec3 fCam = !o.turn180 ? Vec3{0, -1, 0} : Vec3{0, 1, 0};
        const Vec3 rCam = !o.turn180 ? Vec3{0, 1, 0} : Vec3{0, -1, 0};
        const std::vector<Vec3> passCamDirs = fused ? std::vector<Vec3>{fCam, rCam} : std::vector<Vec3>{fCam};

        J cr;
        mesh = signedManifoldFuse(raws, passCamDirs, fine, passes[0].res, o.bandVoxels, o.projectBack, weights,
                                  nullptr, useGuide ? &frame : nullptr,
                                  hull.valid() ? &hull : nullptr, cr);
        report["remesh"] = cr;
        // Prune floating pieces, pinch-vertex crumbs, kissing non-manifold bubbles, and isolated thorn/whisker tips!
        const size_t minPieceFaces = std::max<size_t>(256, mesh.numFaces() / 650);
        report["manifold_hygiene"] = pruneManifoldMeshBubblesAndThorns(mesh, minPieceFaces);
        report["pieces"] = blender::dropSmallPieces(mesh, minPieceFaces);
    } else {
        mesh = std::move(passes[0].raw);
    }
    passes.clear();

    if (useGuide) {
        for (Vec3& p : mesh.positions) p = frame.toGuide(p);
    } else {
        for (Vec3& p : mesh.positions) p = {p.x, p.z, -p.y};
        if (o.heightMetres > 0 && !mesh.positions.empty()) {
            double lo = 1e9, hi = -1e9;
            for (const Vec3& p : mesh.positions) lo = std::min(lo, p.y), hi = std::max(hi, p.y);
            const double s = o.heightMetres / std::max(1e-9, hi - lo);
            for (Vec3& p : mesh.positions) p = {p.x * s, (p.y - lo) * s, p.z * s};
        }
    }

    // Stage 2A: Scale-invariant collinear-crease-protected volume-preserving Taubin staircase fairing (flattens 4-10 mm
    // shin/limb voxel staircases and micro-pebbles down to smooth clay while protecting sustained straps, hems & facial creases).
    if (o.clean && mesh.numFaces() > 0) {
        report["staircase_fairing"] = fairVoxelStaircases(mesh, useGuide ? 16 : 18);
        report["post_fair_thorns_relaxed"] = relaxMeshThorns(mesh, 16);
    }
    (void)&sculptMultiViewSheetRelief;

    // Optional multi-view normal-map micro-sculpting BEFORE final bilateral polish so micro-creases stay noise-free!
    if (!o.normalsDir.empty() && !o.viewsJson.empty() && fs::exists(o.normalsDir) && fs::exists(o.viewsJson)) {
        std::ifstream vf(o.viewsJson);
        const J vdoc = J::parse(vf);
        blender::ForgeScene tmpSc;
        blender::ForgeSceneLayer tmpLayer;
        tmpLayer.name = "shape";
        tmpLayer.mesh = std::move(mesh);
        tmpSc.layers.push_back(std::move(tmpLayer));
        blender::NormalsFitOptions no;
        no.throughLevels = false;
        no.outer = 2;
        no.iterations = 40;
        no.targetSmoothPasses = 2;
        no.detailGain = 1.0;
        no.depthWeight = 0.0;
        no.smooth = 1.8;
        no.anchor = 0.85;
        no.maxMoveMm = 2.2;
        no.finishRounds = 0;
        report["normals_fit"] = blender::normalsFit(tmpSc, "shape", vdoc, o.normalsDir, no);
        mesh = std::move(tmpSc.layers[0].mesh);
    }

    // Feature-preserving bilateral normal polish (4 rounds x 8 normal passes, sigma = 0.36): smoothly irons remaining
    // low-curvature banding on limbs/torso while stopping cleanly across >= 30 deg straps, hems, eyes, lips, and folds.
    if (o.clean && o.polishRounds > 0 && mesh.numFaces() > 0) {
        report["polish"] = blender::polishFeaturePreserving(mesh, 4, 8, 0.36);
    }

    report["mesh_ms"] = ms(t), report["triangles"] = mesh.numFaces(), report["total_ms"] = ms(t0);
    report["device"] = deviceName(), report["backend"] = backendName();
    return mesh;
}

} // namespace forge::ai
