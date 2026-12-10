// normals-fit: shape a part so the surface seen from each calibrated sheet view has the normals predicted for that
// view (tools/sheet_normals: a monocular normal estimator run on the drawing). This is how image-to-3D tools get
// form detail (faces in hoods, folds, wraps, straps, toes) that outlines alone cannot give.
//
// Per face: the views that see it (z-buffer over every part, so props in front block) give a target normal (camera
// space -> world, weighted by facing^2). Points then move along those target normals only (feature-preserving
// vertex update, Sun et al. 2007), which keeps the tangential layout and does not shrink. On a part with
// subdivision levels the fit runs coarse to fine through the levels (big forms low, detail high) and is stored in
// them. Moves that would flip a face are undone; total movement is capped.
#include "forge/blender/NormalsFit.hpp"
#include "forge/Parallel.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/Multires.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;

Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dotv(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 crossv(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double lenv(Vec3 a) { return std::sqrt(dotv(a, a)); }
Vec3 unitv(Vec3 a) {
    const double l = lenv(a);
    return l > 1e-20 ? mul(a, 1.0 / l) : Vec3{0, 0, 0};
}

struct View {
    std::string name;
    int w{0}, h{0};
    double ox{0}, oy{0}, ppm{1}, mult{1};
    bool isOrtho{true};
    Vec3 toCam, right, up{0, 1, 0};
    std::vector<float> n; // w*h*3
    std::vector<float> pred; // predicted relative depth (0 near .. 1 far), w*h; empty = none
    std::vector<float> detail; // per pixel: how far (m, toward the camera) the drawing's fine form sits from the model
    // z-buffer
    std::vector<float> depth;
    std::vector<int32_t> id; // >=0 face of the part, -2 another part, -1 empty
    std::vector<uint8_t> occlEdge; // 1 near silhouette or depth-jump occlusion boundary
    void project(Vec3 p, double& x, double& y) const {
        x = ox + dotv(p, right) * ppm;
        y = oy - dotv(p, up) * ppm;
    }
    bool sample(double x, double y, Vec3& out) const {
        const double fx = x - 0.5, fy = y - 0.5;
        const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
        if (x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= h) return false;
        const double tx = fx - x0, ty = fy - y0;
        Vec3 acc{0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            const int xx = x0 + (k & 1), yy = y0 + (k >> 1);
            const float* q = &n[(size_t(yy) * size_t(w) + size_t(xx)) * 3];
            if (q[0] == 0 && q[1] == 0 && q[2] == 0) return false; // no information here
            const double wgt = ((k & 1) ? tx : 1 - tx) * ((k >> 1) ? ty : 1 - ty);
            acc = add(acc, mul(Vec3{q[0], q[1], q[2]}, wgt));
        }
        out = unitv(add(add(mul(right, acc.x), mul(up, acc.y)), mul(toCam, acc.z)));
        return lenv(out) > 0.5;
    }
};

std::string lowerExt(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return ext;
}

std::string resolveNormalMapPath(const std::string& dir, const std::string& viewName) {
    const std::string base = dir + "/" + viewName;
    for (const std::string& cand : {
             base + ".nrm",
             base + "_normal.png",
             base + "_normals.png",
             base + ".png",
             base + "_normal.webp",
             base + "_normal.jpg",
         }) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec)) return cand;
    }
    return "";
}

std::string resolveDepthMapPath(const std::string& dir, const std::string& viewName) {
    const std::string base = dir + "/" + viewName;
    for (const std::string& cand : {
             base + ".dep",
             base + "_depth.png",
             base + "_dep.png",
             base + "_depth.webp",
             base + "_depth.jpg",
         }) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec)) return cand;
    }
    return "";
}

void loadNrm(const std::string& path, View& v, bool flipNormalY = false) {
    if (lowerExt(path) == ".nrm") {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::invalid_argument("normals-fit: cannot read " + path);
        char magic[4];
        int32_t w, h;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&w), 4);
        f.read(reinterpret_cast<char*>(&h), 4);
        if (std::memcmp(magic, "FNRM", 4) != 0) throw std::invalid_argument("normals-fit: not a .nrm file: " + path);
        v.w = w, v.h = h;
        v.n.resize(size_t(w) * size_t(h) * 3);
        f.read(reinterpret_cast<char*>(v.n.data()), std::streamsize(v.n.size() * sizeof(float)));
        return;
    }

    // Standard RGB/RGBA camera-space normal image (e.g., Nano Banana 3, Blender, ZBrush, Marigold PNG).
    // Convention: RGB [0..255] -> [-1..+1] in camera space (+X right, +Y up unless flipNormalY, +Z toward camera).
    // Transparent pixels (alpha < 64) or pure black background (RGB <= 2) map to zero (unobserved background).
    const ReviewImage img = loadReviewImage(path);
    if (img.width <= 0 || img.height <= 0) throw std::invalid_argument("normals-fit: empty normal image: " + path);
    v.w = img.width;
    v.h = img.height;
    const size_t nPix = size_t(v.w) * size_t(v.h);
    v.n.assign(nPix * 3, 0.f);
    const float ySign = flipNormalY ? -1.0f : 1.0f;
    for (size_t i = 0; i < nPix; ++i) {
        const uint8_t r = img.rgba[i * 4 + 0];
        const uint8_t g = img.rgba[i * 4 + 1];
        const uint8_t b = img.rgba[i * 4 + 2];
        const uint8_t a = img.rgba[i * 4 + 3];
        if (a < 64 || (r <= 2 && g <= 2 && b <= 2)) continue;
        float nx = float(r) / 127.5f - 1.0f;
        float ny = ySign * (float(g) / 127.5f - 1.0f);
        float nz = float(b) / 127.5f - 1.0f;
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len < 0.15f || nz <= 0.02f) continue;
        v.n[i * 3 + 0] = nx / len;
        v.n[i * 3 + 1] = ny / len;
        v.n[i * 3 + 2] = nz / len;
    }
}

void loadDep(const std::string& path, View& v, bool depthBrightIsNear = true) {
    if (path.empty()) return;
    if (lowerExt(path) == ".dep") {
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        char magic[4];
        int32_t w, h;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&w), 4);
        f.read(reinterpret_cast<char*>(&h), 4);
        if (std::memcmp(magic, "FDEP", 4) != 0 || w != v.w || h != v.h)
            throw std::invalid_argument("normals-fit: depth map does not match its normal map: " + path);
        v.pred.resize(size_t(w) * size_t(h));
        f.read(reinterpret_cast<char*>(v.pred.data()), std::streamsize(v.pred.size() * sizeof(float)));
        return;
    }

    // Standard grayscale depth image (e.g., Nano Banana 3 metric depth PNG).
    // Converts to Forge's internal relative depth convention (0 = near camera .. 1 = far) and
    // bilinearly resamples if the image resolution differs slightly from the view's normal map.
    const ReviewImage img = loadReviewImage(path);
    if (img.width <= 0 || img.height <= 0 || v.w <= 0 || v.h <= 0) return;
    v.pred.resize(size_t(v.w) * size_t(v.h));
    auto sampleLuma = [&](int sx, int sy) -> float {
        sx = std::clamp(sx, 0, img.width - 1);
        sy = std::clamp(sy, 0, img.height - 1);
        const size_t idx = (size_t(sy) * size_t(img.width) + size_t(sx)) * 4;
        const uint8_t a = img.rgba[idx + 3];
        if (a < 64) return depthBrightIsNear ? 0.0f : 1.0f;
        const float r = float(img.rgba[idx + 0]) / 255.0f;
        const float g = float(img.rgba[idx + 1]) / 255.0f;
        const float b = float(img.rgba[idx + 2]) / 255.0f;
        return 0.299f * r + 0.587f * g + 0.114f * b;
    };
    for (int y = 0; y < v.h; ++y) {
        const double fy = (double(y) + 0.5) * double(img.height) / double(v.h) - 0.5;
        const int y0 = int(std::floor(fy)), y1 = y0 + 1;
        const float ty = float(fy - y0);
        for (int x = 0; x < v.w; ++x) {
            const double fx = (double(x) + 0.5) * double(img.width) / double(v.w) - 0.5;
            const int x0 = int(std::floor(fx)), x1 = x0 + 1;
            const float tx = float(fx - x0);
            const float l00 = sampleLuma(x0, y0), l10 = sampleLuma(x1, y0);
            const float l01 = sampleLuma(x0, y1), l11 = sampleLuma(x1, y1);
            const float lum = (l00 * (1.f - tx) + l10 * tx) * (1.f - ty) + (l01 * (1.f - tx) + l11 * tx) * ty;
            v.pred[size_t(y) * size_t(v.w) + size_t(x)] = depthBrightIsNear ? (1.0f - lum) : lum;
        }
    }
}

// Normalised Gaussian blur of values where mask > 0 (separable, radius 3 sigma).
std::vector<float> maskedBlur(const std::vector<float>& val, const std::vector<float>& mask, int w, int h, double sigma) {
    const int r = std::max(1, int(std::ceil(3 * sigma)));
    std::vector<double> k(size_t(2 * r + 1));
    for (int i = -r; i <= r; ++i) k[size_t(i + r)] = std::exp(-0.5 * i * i / (sigma * sigma));
    std::vector<float> a(val.size()), m(val.size()), a2(val.size()), m2(val.size());
    for (size_t i = 0; i < val.size(); ++i) a[i] = val[i] * mask[i], m[i] = mask[i];
    parallelFor(size_t(h), [&](size_t y) {
        for (int x = 0; x < w; ++x) {
            double sa = 0, sm = 0;
            for (int i = -r; i <= r; ++i) {
                const int xx = std::clamp(x + i, 0, w - 1);
                sa += k[size_t(i + r)] * a[y * size_t(w) + size_t(xx)];
                sm += k[size_t(i + r)] * m[y * size_t(w) + size_t(xx)];
            }
            a2[y * size_t(w) + size_t(x)] = float(sa), m2[y * size_t(w) + size_t(x)] = float(sm);
        }
    });
    std::vector<float> out(val.size());
    parallelFor(size_t(w), [&](size_t x) {
        for (int y = 0; y < h; ++y) {
            double sa = 0, sm = 0;
            for (int i = -r; i <= r; ++i) {
                const int yy = std::clamp(y + i, 0, h - 1);
                sa += k[size_t(i + r)] * a2[size_t(yy) * size_t(w) + x];
                sm += k[size_t(i + r)] * m2[size_t(yy) * size_t(w) + x];
            }
            out[size_t(y) * size_t(w) + x] = sm > 1e-6 ? float(sa / sm) : 0.f;
        }
    });
    return out;
}

// Strengthen the fine relief the map shows: n' = blur(n) + gain * (n - blur(n)), renormalised. Monocular normal
// predictors flatten small forms (a strap edge, a wrap band); measured against the Tripo control, the map carries
// about 0.6x the fine-normal energy a crisp sculpt has. Pixels without information stay without.
void emphasizeDetail(View& v, double gain, double radiusPx) {
    const size_t N = size_t(v.w) * size_t(v.h);
    std::vector<float> mask(N), ch(N);
    for (size_t i = 0; i < N; ++i) mask[i] = (v.n[i * 3] != 0 || v.n[i * 3 + 1] != 0 || v.n[i * 3 + 2] != 0) ? 1.f : 0.f;
    std::array<std::vector<float>, 3> blur;
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < N; ++i) ch[i] = v.n[i * 3 + size_t(c)];
        blur[size_t(c)] = maskedBlur(ch, mask, v.w, v.h, std::max(0.5, radiusPx / 2.0));
    }
    parallelFor(N, [&](size_t i) {
        if (mask[i] == 0) return;
        Vec3 n{0, 0, 0};
        double* d = &n.x;
        for (int c = 0; c < 3; ++c) {
            const double b = blur[size_t(c)][i];
            d[c] = b + gain * (double(v.n[i * 3 + size_t(c)]) - b);
        }
        n = unitv(n);
        if (n.z < 0.02) n = unitv(Vec3{n.x, n.y, 0.02}); // stays a surface that faces the camera
        v.n[i * 3] = float(n.x), v.n[i * 3 + 1] = float(n.y), v.n[i * 3 + 2] = float(n.z);
    });
}

// The drawing's fine form, per pixel, relative to the model as rasterized: align the predicted depth to the model's
// depth (scale and offset, refit without the worst 15%), take the difference, and keep only what is finer than
// `bandPx` (the outline-carved model is trusted for big forms).
void depthDetail(View& v, double bandPx, double maxDetailM) {
    v.detail.assign(size_t(v.w) * size_t(v.h), 0.f);
    if (v.pred.empty()) return;
    std::vector<size_t> px;
    for (size_t i = 0; i < v.pred.size(); ++i)
        if (v.id[i] >= 0 && !(v.n[i * 3] == 0 && v.n[i * 3 + 1] == 0 && v.n[i * 3 + 2] == 0)) px.push_back(i);
    if (px.size() < 200) return;
    double a = 0, b = 0;
    std::vector<uint8_t> use(px.size(), 1);
    for (int pass = 0; pass < 2; ++pass) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
        for (size_t k = 0; k < px.size(); ++k) {
            if (!use[k]) continue;
            const double x = v.pred[px[k]], y = v.depth[px[k]];
            sx += x, sy += y, sxx += x * x, sxy += x * y, n += 1;
        }
        const double det = n * sxx - sx * sx;
        if (std::abs(det) < 1e-18) return;
        b = (n * sxy - sx * sy) / det;
        a = (sy - b * sx) / n;
        std::vector<double> res(px.size());
        for (size_t k = 0; k < px.size(); ++k) res[k] = std::abs(a + b * v.pred[px[k]] - v.depth[px[k]]);
        std::vector<double> sorted = res;
        std::nth_element(sorted.begin(), sorted.begin() + std::ptrdiff_t(sorted.size() * 85 / 100), sorted.end());
        const double cut = sorted[sorted.size() * 85 / 100];
        for (size_t k = 0; k < px.size(); ++k) use[k] = res[k] <= cut;
    }
    if (b >= 0) return; // nearer must mean smaller predicted value; otherwise the map is unusable here
    // Scale from the normals, not from the big forms: the predicted depth's gradient must equal the slope its own
    // view's normal map implies (dz/dx = -nx/nz per metre). Least squares over pixels away from depth edges.
    std::vector<uint8_t> edge(v.pred.size(), 0);
    {
        const double pxM = 1.0 / v.ppm;
        for (int y = 1; y + 1 < v.h; ++y)
            for (int x = 1; x + 1 < v.w; ++x) {
                const size_t i = size_t(y) * size_t(v.w) + size_t(x);
                const double gm = std::max(std::abs(double(v.depth[i + 1]) - v.depth[i - 1]), std::abs(double(v.depth[i + size_t(v.w)]) - v.depth[i - size_t(v.w)])) / (2 * pxM);
                const double gp = std::max(std::abs(double(v.pred[i + 1]) - v.pred[i - 1]), std::abs(double(v.pred[i + size_t(v.w)]) - v.pred[i - size_t(v.w)])) * std::abs(b) / (2 * pxM);
                if (gm > 4.0 || gp > 4.0 || v.id[i] < 0 || v.id[i + 1] < 0 || v.id[i - 1] < 0 || v.id[i + size_t(v.w)] < 0 || v.id[i - size_t(v.w)] < 0) edge[i] = 1;
            }
        // widen (about 1 cm): outlines where the model and the drawing disagree give false steps
        const int widen = std::max(2, int(std::round(0.01 * v.ppm)));
        for (int pass = 0; pass < widen; ++pass) {
            std::vector<uint8_t> e2 = edge;
            for (int y = 1; y + 1 < v.h; ++y)
                for (int x = 1; x + 1 < v.w; ++x) {
                    const size_t i = size_t(y) * size_t(v.w) + size_t(x);
                    if (edge[i - 1] || edge[i + 1] || edge[i - size_t(v.w)] || edge[i + size_t(v.w)]) e2[i] = 1;
                }
            edge.swap(e2);
        }
        double sgg = 0, sgs = 0;
        for (int y = 1; y + 1 < v.h; ++y)
            for (int x = 1; x + 1 < v.w; ++x) {
                const size_t i = size_t(y) * size_t(v.w) + size_t(x);
                if (edge[i] || v.id[i] < 0) continue;
                const float* q = &v.n[i * 3];
                if (q[2] < 0.5f) continue;
                const double sx = -q[0] / q[2], sy = q[1] / q[2]; // depth change per metre right, and per metre down
                const double gx = (v.pred[i + 1] - v.pred[i - 1]) / (2 * pxM), gy = (v.pred[i + size_t(v.w)] - v.pred[i - size_t(v.w)]) / (2 * pxM);
                sgg += gx * gx + gy * gy;
                sgs += gx * sx + gy * sy;
            }
        if (sgg > 0) {
            const double bn = sgs / sgg;
            if (bn < 0) b = bn; // depth toward the camera grows as the prediction (0 near) falls
        }
    }
    std::vector<float> r(v.pred.size(), 0.f), m(v.pred.size(), 0.f);
    for (size_t i : px) {
        if (edge[i]) continue;
        r[i] = float(a + b * v.pred[i] - v.depth[i]);
        m[i] = 1.f;
    }
    const std::vector<float> low = maskedBlur(r, m, v.w, v.h, bandPx);
    for (size_t i : px)
        if (!edge[i]) v.detail[i] = float(std::clamp(double(r[i] - low[i]), -maxDetailM, maxDetailM));
}

// Fill the view's z-buffer: depth = distance toward the camera (bigger = nearer).
void rasterize(View& v, const std::vector<Vec3>& pts, const std::vector<std::array<uint32_t, 3>>& tris,
               const std::vector<int32_t>& triId) {
    v.depth.assign(size_t(v.w) * size_t(v.h), -std::numeric_limits<float>::infinity());
    v.id.assign(size_t(v.w) * size_t(v.h), -1);
    for (size_t t = 0; t < tris.size(); ++t) {
        double X[3], Y[3], Z[3];
        for (int k = 0; k < 3; ++k) {
            const Vec3 p = pts[tris[t][size_t(k)]];
            v.project(p, X[k], Y[k]);
            Z[k] = dotv(p, v.toCam);
        }
        const double area = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0]);
        if (std::abs(area) < 1e-12) continue;
        const int xa = std::max(0, int(std::floor(std::min({X[0], X[1], X[2]})))), xb = std::min(v.w - 1, int(std::ceil(std::max({X[0], X[1], X[2]}))));
        const int ya = std::max(0, int(std::floor(std::min({Y[0], Y[1], Y[2]})))), yb = std::min(v.h - 1, int(std::ceil(std::max({Y[0], Y[1], Y[2]}))));
        for (int y = ya; y <= yb; ++y)
            for (int x = xa; x <= xb; ++x) {
                const double px = x + 0.5, py = y + 0.5;
                const double w0 = ((X[1] - px) * (Y[2] - py) - (X[2] - px) * (Y[1] - py)) / area;
                const double w1 = ((X[2] - px) * (Y[0] - py) - (X[0] - px) * (Y[2] - py)) / area;
                const double w2 = 1 - w0 - w1;
                if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                const float z = float(w0 * Z[0] + w1 * Z[1] + w2 * Z[2]);
                const size_t at = size_t(y) * size_t(v.w) + size_t(x);
                if (z > v.depth[at]) {
                    v.depth[at] = z;
                    v.id[at] = triId[t];
                }
            }
    }
}

struct Welded {
    std::vector<Vec3> pts;
    std::vector<uint32_t> of; // layer point -> welded point
    std::vector<std::vector<uint32_t>> faces;
};

Welded weld(const ForgeMesh& m) {
    Welded w;
    struct QuantPos {
        int64_t x, y, z;
        bool operator==(const QuantPos& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct QuantPosHash {
        size_t operator()(const QuantPos& q) const {
            uint64_t h = uint64_t(q.x) * 0x9e3779b97f4a7c15ULL;
            h ^= uint64_t(q.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
            h ^= uint64_t(q.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };
    std::unordered_map<QuantPos, uint32_t, QuantPosHash> at;
    at.reserve(m.numPoints());
    w.of.resize(m.numPoints());
    for (size_t i = 0; i < m.numPoints(); ++i) {
        const Vec3 p = m.positions[i];
        const QuantPos key{std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)};
        auto [it, fresh] = at.emplace(key, uint32_t(w.pts.size()));
        if (fresh) w.pts.push_back(p);
        w.of[i] = it->second;
    }
    for (size_t f = 0; f < m.numFaces(); ++f) {
        std::vector<uint32_t> poly;
        for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c) poly.push_back(w.of[m.cornerVerts[c]]);
        w.faces.push_back(std::move(poly));
    }
    return w;
}

J fitOnce(ForgeMesh& mesh, const std::vector<Vec3>& occPts, const std::vector<std::array<uint32_t, 3>>& occTris,
          std::vector<View>& views, const NormalsFitOptions& o, double maxMoveM) {
    Welded W = weld(mesh);
    const size_t nf = W.faces.size(), np = W.pts.size();
    const std::vector<Vec3> start = W.pts;
    // triangle list for rasterizing: the part's faces (fan) plus the other parts
    std::vector<Vec3> rpts;
    std::vector<std::array<uint32_t, 3>> rtris;
    std::vector<int32_t> rid;
    auto buildRaster = [&]() {
        rpts = W.pts;
        rtris.clear();
        rid.clear();
        for (size_t f = 0; f < nf; ++f)
            for (size_t k = 1; k + 1 < W.faces[f].size(); ++k) {
                rtris.push_back({W.faces[f][0], W.faces[f][k], W.faces[f][k + 1]});
                rid.push_back(int32_t(f));
            }
        const uint32_t base = uint32_t(rpts.size());
        rpts.insert(rpts.end(), occPts.begin(), occPts.end());
        for (const auto& t : occTris) {
            rtris.push_back({t[0] + base, t[1] + base, t[2] + base});
            rid.push_back(-2);
        }
        parallelFor(views.size(), [&](size_t v) {
            rasterize(views[v], rpts, rtris, rid);
            View& vw = views[v];
            vw.occlEdge.assign(size_t(vw.w) * size_t(vw.h), 0);
            if (o.silhouetteErodePx > 0) {
                const int er = std::max(1, int(std::lround(o.silhouetteErodePx * vw.mult)));
                parallelFor(size_t(vw.h), [&](size_t y) {
                    for (int x = 0; x < vw.w; ++x) {
                        const size_t at = y * size_t(vw.w) + size_t(x);
                        if (vw.id[at] < 0) {
                            vw.occlEdge[at] = 1;
                            continue;
                        }
                        const float z0 = vw.depth[at];
                        bool jump = false;
                        for (int dy = -er; dy <= er && !jump; ++dy) {
                            const int yy = int(y) + dy;
                            if (yy < 0 || yy >= vw.h) { jump = true; break; }
                            for (int dx = -er; dx <= er; ++dx) {
                                const int xx = x + dx;
                                if (xx < 0 || xx >= vw.w) { jump = true; break; }
                                const size_t nbAt = size_t(yy) * size_t(vw.w) + size_t(xx);
                                if (vw.id[nbAt] < 0 || std::abs(vw.depth[nbAt] - z0) > 0.012f) {
                                    jump = true;
                                    break;
                                }
                            }
                        }
                        if (jump) vw.occlEdge[at] = 1;
                    }
                });
            }
        });
        for (View& v : views) {
            depthDetail(v, o.depthBandPx * v.ppm / 471.0, o.maxDetailMm / 1000.0);
            if (!o.debugDir.empty() && !v.detail.empty()) { // detail as 8-bit PGM: 128 = none, +-1 per 0.2 mm
                std::ofstream f(o.debugDir + "/detail-" + v.name + ".pgm", std::ios::binary);
                f << "P5\n" << v.w << " " << v.h << "\n255\n";
                for (float d : v.detail) f.put(char(uint8_t(std::clamp(128.0 + d * 5000.0, 0.0, 255.0))));
            }
        }
    };

    std::vector<Vec3> fn(nf), fc(nf), target(nf);
    std::vector<double> fa(nf), conf(nf);
    auto faceGeom = [&]() {
        parallelFor(nf, [&](size_t f) {
            const auto& poly = W.faces[f];
            Vec3 c{0, 0, 0}, nw{0, 0, 0};
            for (size_t k = 0; k < poly.size(); ++k) {
                c = add(c, W.pts[poly[k]]);
                nw = add(nw, crossv(W.pts[poly[k]], W.pts[poly[(k + 1) % poly.size()]]));
            }
            fc[f] = mul(c, 1.0 / double(poly.size()));
            fa[f] = 0.5 * lenv(nw);
            fn[f] = unitv(nw);
        });
    };
    size_t facesWithTarget = 0, flipsUndone = 0;
    double meanAngleBefore = 0, meanAngleAfter = 0;

    // Optional regional map-authority mask [0..1] derived from normalized character proportions so
    // Nano Banana normal/depth maps can drive full relief on hair, lace, clothing, and armor while
    // respecting Forge Ultimate's clean procedural hands, feet, smooth face oval, and inner limbs.
    const bool useRegionalAuth =
        (o.handsFeetWeight < 0.999) || (o.faceWeight < 0.999) || (o.innerLimbWeight < 0.999);
    double rXMin = 1e30, rXMax = -1e30, rYMin = 1e30, rYMax = -1e30;
    for (const Vec3& p : start) {
        rXMin = std::min(rXMin, p.x);
        rXMax = std::max(rXMax, p.x);
        rYMin = std::min(rYMin, p.y);
        rYMax = std::max(rYMax, p.y);
    }
    const double rXSym = 0.5 * (rXMin + rXMax);
    const double rBodyH = std::max(0.25, rYMax - rYMin);
    auto smoothstep01 = [](double e0, double e1, double x) -> double {
        const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    auto evalRegionalAuth = [&](const Vec3& p, const Vec3& n) -> double {
        if (!useRegionalAuth) return 1.0;
        const double yFrac = (p.y - rYMin) / rBodyH;
        const double xAbs = std::abs(p.x - rXSym) / rBodyH;
        const double inward = (p.x >= rXSym) ? -n.x : n.x;
        double auth = 1.0;
        if (o.handsFeetWeight < 0.999) {
            const double wHF = std::clamp(o.handsFeetWeight, 0.0, 1.0);
            const double fFoot = 1.0 - smoothstep01(0.062, 0.098, yFrac);
            const double fHandY = smoothstep01(0.28, 0.35, yFrac) * (1.0 - smoothstep01(0.55, 0.62, yFrac));
            const double fHandX = smoothstep01(0.175, 0.215, xAbs);
            const double mHF = std::max(fFoot, fHandY * fHandX);
            auth = std::min(auth, 1.0 - mHF * (1.0 - wHF));
        }
        if (o.innerLimbWeight < 0.999) {
            const double wIL = std::clamp(o.innerLimbWeight, 0.0, 1.0);
            const double fLegY = smoothstep01(0.05, 0.09, yFrac) * (1.0 - smoothstep01(0.44, 0.49, yFrac));
            const double fLegX = 1.0 - smoothstep01(0.060, 0.105, xAbs);
            const double fInLeg = fLegY * fLegX * smoothstep01(0.15, 0.48, inward);
            const double fArmY = smoothstep01(0.41, 0.46, yFrac) * (1.0 - smoothstep01(0.73, 0.78, yFrac));
            const double fArmX = smoothstep01(0.10, 0.145, xAbs);
            const double fInArm = fArmY * fArmX * smoothstep01(0.22, 0.52, std::max(inward, -n.y));
            const double mIL = std::max(fInLeg, fInArm);
            auth = std::min(auth, 1.0 - mIL * (1.0 - wIL));
        }
        if (o.faceWeight < 0.999) {
            const double wFC = std::clamp(o.faceWeight, 0.0, 1.0);
            const double fFaceY = smoothstep01(0.800, 0.828, yFrac) * (1.0 - smoothstep01(0.928, 0.955, yFrac));
            const double fFaceX = 1.0 - smoothstep01(0.042, 0.065, xAbs);
            const double fFaceZ = smoothstep01(0.28, 0.56, n.z);
            const double mFC = fFaceY * fFaceX * fFaceZ;
            auth = std::min(auth, 1.0 - mFC * (1.0 - wFC));
        }
        return std::clamp(auth, 0.0, 1.0);
    };

    auto computeTargets = [&](bool record, double strengthOverride = -1.0) {
        const double effStrength = strengthOverride >= 0.0 ? strengthOverride : o.strength;
        size_t with = 0;
        double angSum = 0, wSum = 0;
        for (size_t f = 0; f < nf; ++f) {
            const double faceAuth = (strengthOverride >= 0.0) ? 1.0 : evalRegionalAuth(fc[f], fn[f]);
            if (faceAuth <= 1e-4) {
                target[f] = fn[f];
                conf[f] = 0;
                continue;
            }
            Vec3 acc{0, 0, 0};
            double wt = 0;
            double bestGrazing = 0;
            double maxOrthoFacing = 0;
            if (o.dominantViewBlend) {
                for (const View& v : views) {
                    if (!v.isOrtho) continue;
                    const double facing = dotv(fn[f], v.toCam);
                    if (facing < o.minFacing) continue;
                    double x, y;
                    v.project(fc[f], x, y);
                    const int px = int(std::floor(x)), py = int(std::floor(y));
                    if (px < 0 || py < 0 || px >= v.w || py >= v.h) continue;
                    const size_t at = size_t(py) * size_t(v.w) + size_t(px);
                    if (v.id[at] == -2 || v.id[at] == -1 || (!v.occlEdge.empty() && v.occlEdge[at])) continue;
                    if (v.id[at] != int32_t(f) && double(v.depth[at]) - dotv(fc[f], v.toCam) > o.depthSlackMm / 1000.0) continue;
                    Vec3 nt;
                    if (!v.sample(x, y, nt) || dotv(nt, v.toCam) < 0.05) continue;
                    maxOrthoFacing = std::max(maxOrthoFacing, facing);
                }
            }
            for (const View& v : views) {
                if (o.dominantViewBlend && !v.isOrtho && maxOrthoFacing >= 0.52) continue;
                const double facing = dotv(fn[f], v.toCam);
                if (facing < o.minFacing) continue;
                double x, y;
                v.project(fc[f], x, y);
                const int px = int(std::floor(x)), py = int(std::floor(y));
                if (px < 0 || py < 0 || px >= v.w || py >= v.h) continue;
                const size_t at = size_t(py) * size_t(v.w) + size_t(px);
                // visible: this face, or a neighbour of the part at nearly the same depth (not a prop in front)
                if (v.id[at] == -2 || v.id[at] == -1) continue;
                if (!v.occlEdge.empty() && v.occlEdge[at]) continue;
                if (v.id[at] != int32_t(f) && double(v.depth[at]) - dotv(fc[f], v.toCam) > o.depthSlackMm / 1000.0) continue;
                Vec3 nt;
                if (!v.sample(x, y, nt)) continue;
                if (dotv(nt, v.toCam) < 0.05) continue; // a predicted normal facing away from its own camera is noise
                double w = facing * facing;
                if (o.dominantViewBlend) {
                    const double t = std::clamp((facing - o.minFacing) / 0.30, 0.0, 1.0);
                    const double g = t * t * (3.0 - 2.0 * t);
                    bestGrazing = std::max(bestGrazing, g);
                    const double f2 = facing * facing;
                    w = g * f2 * f2 * f2;
                }
                acc = add(acc, mul(nt, w));
                wt += w;
            }
            if (wt <= 0) {
                target[f] = fn[f];
                conf[f] = 0;
                continue;
            }
            const Vec3 t = unitv(acc);
            conf[f] = (o.dominantViewBlend ? bestGrazing : std::min(1.0, wt / 0.5)) * effStrength * faceAuth;
            target[f] = unitv(add(mul(fn[f], 1.0 - conf[f]), mul(t, conf[f])));
            ++with;
            if (record) {
                angSum += fa[f] * std::acos(std::clamp(dotv(fn[f], t), -1.0, 1.0));
                wSum += fa[f];
            }
        }
        facesWithTarget = with;
        return wSum > 0 ? angSum / wSum * 180.0 / M_PI : 0.0;
    };
    // point -> faces
    std::vector<std::vector<uint32_t>> pf(np);
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t p : W.faces[f]) pf[p].push_back(uint32_t(f));

    // faces sharing an edge, for smoothing the targets
    std::vector<std::vector<uint32_t>> ff(nf);
    {
        std::unordered_map<uint64_t, uint32_t> firstFace;
        for (size_t f = 0; f < nf; ++f) {
            const auto& poly = W.faces[f];
            for (size_t k = 0; k < poly.size(); ++k) {
                const uint32_t a = std::min(poly[k], poly[(k + 1) % poly.size()]), b = std::max(poly[k], poly[(k + 1) % poly.size()]);
                const uint64_t key = (uint64_t(a) << 32) | b;
                auto [it, fresh] = firstFace.emplace(key, uint32_t(f));
                if (!fresh) {
                    ff[f].push_back(it->second);
                    ff[it->second].push_back(uint32_t(f));
                }
            }
        }
    }
    // Edge-aware smoothing of the evidence (pixel noise out, real edges kept), then limit how far a target turns from
    // the current surface in one pass, so steep forms build up over passes instead of folding at once.
    auto conditionTargets = [&]() {
        for (int pass = 0; pass < o.targetSmoothPasses; ++pass) {
            std::vector<Vec3> next = target;
            parallelFor(nf, [&](size_t f) {
                if (conf[f] <= 0) return;
                Vec3 acc = mul(target[f], conf[f] * fa[f]);
                for (uint32_t g : ff[f]) {
                    if (conf[g] <= 0) continue;
                    const double sim = dotv(target[f], target[g]);
                    const double w = conf[g] * fa[g] * std::exp(-(1.0 - sim) / 0.15);
                    acc = add(acc, mul(target[g], w));
                }
                next[f] = unitv(acc);
            });
            target = std::move(next);
        }
        const double cosMax = std::cos(o.maxTurnDeg * M_PI / 180.0);
        parallelFor(nf, [&](size_t f) {
            const double c = dotv(target[f], fn[f]);
            if (c >= cosMax) return;
            // rotate fn toward target by maxTurn
            Vec3 perp = unitv(sub(target[f], mul(fn[f], c)));
            if (lenv(perp) < 0.5) return;
            const double ang = o.maxTurnDeg * M_PI / 180.0;
            target[f] = unitv(add(mul(fn[f], std::cos(ang)), mul(perp, std::sin(ang))));
        });
    };
    faceGeom();
    buildRaster();
    meanAngleBefore = computeTargets(true);
    conditionTargets();
    // neighbours (welded edges) for the smoothness term
    std::vector<std::vector<uint32_t>> nb(np);
    for (const auto& poly : W.faces)
        for (size_t k = 0; k < poly.size(); ++k) {
            const uint32_t a = poly[k], b = poly[(k + 1) % poly.size()];
            nb[a].push_back(b);
            nb[b].push_back(a);
        }
    for (auto& v : nb) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    double h2 = 0;
    {
        size_t cnt = 0;
        for (size_t i = 0; i < np; ++i)
            for (uint32_t j : nb[i]) {
                h2 += dotv(sub(W.pts[i], W.pts[j]), sub(W.pts[i], W.pts[j]));
                ++cnt;
            }
        h2 = cnt ? h2 / double(cnt) : 1e-6;
    }
    // position term from the depth detail: per point a 3x3 matrix M and vector q, (M x - q) pulls toward the target
    std::vector<std::array<double, 6>> PM(np);
    std::vector<Vec3> PQ(np);
    std::vector<Vec3> pn(np);
    size_t pointsWithDepth = 0;
    auto buildDepthTargets = [&]() {
        pointsWithDepth = 0;
        for (size_t i = 0; i < np; ++i) {
            Vec3 nn{0, 0, 0};
            for (uint32_t f : pf[i]) nn = add(nn, mul(fn[f], fa[f]));
            pn[i] = unitv(nn);
        }
        parallelFor(np, [&](size_t i) {
            std::array<double, 6> M{0, 0, 0, 0, 0, 0};
            Vec3 q{0, 0, 0};
            bool any = false;
            const double vertAuth = evalRegionalAuth(W.pts[i], pn[i]);
            if (vertAuth <= 1e-4) {
                PM[i] = M;
                PQ[i] = q;
                return;
            }
            // only the view that faces the point most squarely (views disagree slightly; several pull it apart)
            int best = -1;
            double bestFacing = o.minFacing;
            double maxOrtho = 0.0;
            if (o.dominantViewBlend) {
                for (size_t k = 0; k < views.size(); ++k)
                    if (!views[k].detail.empty() && views[k].isOrtho) maxOrtho = std::max(maxOrtho, dotv(pn[i], views[k].toCam));
            }
            for (size_t k = 0; k < views.size(); ++k) {
                if (o.dominantViewBlend && !views[k].isOrtho && maxOrtho >= 0.52) continue;
                if (!views[k].detail.empty() && dotv(pn[i], views[k].toCam) > bestFacing) bestFacing = dotv(pn[i], views[k].toCam), best = int(k);
            }
            const double depthScale = (o.anchorLengthM > 1e-4)
                                          ? (3.0 * (2.0 * M_PI / o.anchorLengthM) * (2.0 * M_PI / o.anchorLengthM))
                                          : (1.0 / h2);
            for (size_t k = 0; k < views.size(); ++k) {
                const View& v = views[k];
                if (v.detail.empty() || (o.depthBestView && int(k) != best)) continue;
                if (o.dominantViewBlend && !v.isOrtho && maxOrtho >= 0.52) continue;
                const double facing = dotv(pn[i], v.toCam);
                if (facing < o.minFacing) continue;
                double x, y;
                v.project(W.pts[i], x, y);
                const int px = int(std::floor(x)), py = int(std::floor(y));
                if (px < 0 || py < 0 || px >= v.w || py >= v.h) continue;
                const size_t at = size_t(py) * size_t(v.w) + size_t(px);
                if (v.id[at] < 0 || (!v.occlEdge.empty() && v.occlEdge[at])) continue;
                const double z = dotv(W.pts[i], v.toCam);
                if (std::abs(double(v.depth[at]) - z) > o.depthSlackMm / 1000.0) continue;
                if (v.detail[at] == 0.f) continue;
                const double w = o.depthWeight * vertAuth * facing * facing * depthScale;
                const Vec3 c = v.toCam;
                const double zt = z + double(v.detail[at]);
                M[0] += w * c.x * c.x, M[1] += w * c.x * c.y, M[2] += w * c.x * c.z;
                M[3] += w * c.y * c.y, M[4] += w * c.y * c.z, M[5] += w * c.z * c.z;
                q = add(q, mul(c, w * zt));
                any = true;
            }
            PM[i] = M;
            PQ[i] = q;
            (void)any;
        });
        for (size_t i = 0; i < np; ++i)
            if (PM[i][0] + PM[i][3] + PM[i][5] > 0) ++pointsWithDepth;
    };
    buildDepthTargets();
    // L x for the uniform Laplacian
    auto lap = [&](const std::vector<Vec3>& x, std::vector<Vec3>& y) {
        parallelFor(np, [&](size_t i) {
            if (nb[i].empty()) {
                y[i] = {0, 0, 0};
                return;
            }
            Vec3 m{0, 0, 0};
            for (uint32_t j : nb[i]) m = add(m, x[j]);
            y[i] = sub(x[i], mul(m, 1.0 / double(nb[i].size())));
        });
    };
    auto lapT = [&](const std::vector<Vec3>& y, std::vector<Vec3>& z) {
        parallelFor(np, [&](size_t i) {
            Vec3 s2 = y[i];
            for (uint32_t j : nb[i]) s2 = sub(s2, mul(y[j], 1.0 / double(nb[j].size())));
            z[i] = s2;
        });
    };
    std::vector<Vec3> startNrm(np);
    for (size_t i = 0; i < np; ++i) startNrm[i] = pn[i];
    const bool physAnchor = o.anchorLengthM > 1e-4;
    const double wNormAnchor = physAnchor ? (3.0 * (2.0 * M_PI / o.anchorLengthM) * (2.0 * M_PI / o.anchorLengthM) * o.anchor) : (o.anchor / h2);
    const double wTangAnchor = physAnchor ? std::max(wNormAnchor, 0.50 / h2) : (o.anchor / h2);
    auto anchorOp = [&](size_t i, const Vec3& v) -> Vec3 {
        if (!physAnchor || lenv(startNrm[i]) < 0.5) return mul(v, o.anchor / h2);
        const Vec3& n0 = startNrm[i];
        const double vn = dotv(v, n0);
        return add(mul(n0, wNormAnchor * vn), mul(sub(v, mul(n0, vn)), wTangAnchor));
    };
    std::vector<Vec3> L0(np), tmp(np);
    lap(start, L0);
    std::vector<Vec3> rhs(np);
    {
        std::vector<Vec3> LtL0(np);
        lapT(L0, LtL0);
        for (size_t i = 0; i < np; ++i) rhs[i] = mul(LtL0[i], o.smooth / h2);
        for (size_t i = 0; i < np; ++i) rhs[i] = add(rhs[i], anchorOp(i, start[i]));
    }
    const std::vector<Vec3> rhsBase = rhs;
    // A x: normal terms + smoothness + anchor
    auto applyA = [&](const std::vector<Vec3>& x, std::vector<Vec3>& out) {
        std::vector<Vec3> lx(np), ltlx(np);
        lap(x, lx);
        lapT(lx, ltlx);
        parallelFor(np, [&](size_t i) {
            Vec3 acc = add(mul(ltlx[i], o.smooth / h2), anchorOp(i, x[i]));
            const auto& M = PM[i];
            acc = add(acc, Vec3{M[0] * x[i].x + M[1] * x[i].y + M[2] * x[i].z, M[1] * x[i].x + M[3] * x[i].y + M[4] * x[i].z,
                                M[2] * x[i].x + M[4] * x[i].y + M[5] * x[i].z});
            for (uint32_t f : pf[i]) {
                if (conf[f] <= 0) continue;
                const auto& poly = W.faces[f];
                size_t k = 0;
                while (poly[k] != i) ++k;
                const double w = conf[f] / h2;
                for (uint32_t j : {poly[(k + 1) % poly.size()], poly[(k + poly.size() - 1) % poly.size()]})
                    acc = add(acc, mul(target[f], w * dotv(target[f], sub(x[i], x[j]))));
            }
            out[i] = acc;
        });
    };
    auto dotAll = [&](const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
        double s2 = 0;
        for (size_t i = 0; i < np; ++i) s2 += dotv(a[i], b[i]);
        return s2;
    };
    for (int outer = 0; outer < o.outer; ++outer) {
        if (outer > 0) {
            faceGeom();
            buildRaster();
            computeTargets(false);
            conditionTargets();
            buildDepthTargets();
        }
        for (size_t i = 0; i < np; ++i) rhs[i] = add(rhsBase[i], PQ[i]);
        // conjugate gradients from the current shape
        std::vector<Vec3> x = W.pts, r(np), pdir(np), Ap(np);
        applyA(x, Ap);
        for (size_t i = 0; i < np; ++i) r[i] = sub(rhs[i], Ap[i]);
        pdir = r;
        double rr = dotAll(r, r);
        const double rr0 = rr;
        for (int it = 0; it < o.iterations && rr > 1e-12 * rr0; ++it) {
            applyA(pdir, Ap);
            const double alpha = rr / std::max(1e-30, dotAll(pdir, Ap));
            for (size_t i = 0; i < np; ++i) {
                x[i] = add(x[i], mul(pdir[i], alpha));
                r[i] = sub(r[i], mul(Ap[i], alpha));
            }
            const double rr2 = dotAll(r, r);
            const double beta = rr2 / rr;
            rr = rr2;
            for (size_t i = 0; i < np; ++i) pdir[i] = add(r[i], mul(pdir[i], beta));
        }
        // cap the total move (scaled by regional authority so protected hands/feet stay locked), and keep faces from turning over
        for (size_t i = 0; i < np; ++i) {
            const Vec3 moved = sub(x[i], start[i]);
            const double ml = lenv(moved);
            const double lim = useRegionalAuth ? (maxMoveM * std::max(0.10, evalRegionalAuth(start[i], startNrm[i]))) : maxMoveM;
            if (ml > lim && ml > 1e-12) x[i] = add(start[i], mul(moved, lim / ml));
        }
        // Take the step, shrinking it where faces would turn over: points of a flipping face move half as far, a
        // few times over (a local line search; no point is frozen alone, so no spikes).
        std::vector<double> scale(np, 1.0);
        for (int ls = 0; ls < 6; ++ls) {
            std::vector<Vec3> y(np);
            for (size_t i = 0; i < np; ++i) y[i] = add(W.pts[i], mul(sub(x[i], W.pts[i]), scale[i]));
            size_t flips = 0;
            std::vector<uint8_t> bad(np, 0);
            for (size_t f = 0; f < nf; ++f) {
                const auto& poly = W.faces[f];
                Vec3 nw{0, 0, 0};
                for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(y[poly[k]], y[poly[(k + 1) % poly.size()]]));
                if (dotv(unitv(nw), fn[f]) < 0.1) {
                    ++flips;
                    for (uint32_t q : poly) bad[q] = 1;
                }
            }
            if (!flips || ls == 5) {
                if (flips) { // last resort: points still on a flipping face keep where they were
                    for (size_t i = 0; i < np; ++i)
                        if (bad[i]) y[i] = W.pts[i];
                    flipsUndone += flips;
                }
                W.pts = std::move(y);
                break;
            }
            // halve around bad faces, spreading one ring so the shrink is smooth
            std::vector<uint8_t> grow = bad;
            for (size_t i = 0; i < np; ++i)
                if (bad[i])
                    for (uint32_t j : nb[i]) grow[j] = 1;
            for (size_t i = 0; i < np; ++i)
                if (grow[i]) scale[i] *= 0.5;
        }
    }
    faceGeom();
    buildRaster();
    meanAngleAfter = computeTargets(true, 1.0);
    double maxMove = 0, meanMove = 0;
    for (size_t i = 0; i < np; ++i) {
        const double d = lenv(sub(W.pts[i], start[i]));
        maxMove = std::max(maxMove, d);
        meanMove += d;
    }
    for (size_t i = 0; i < mesh.numPoints(); ++i) mesh.positions[i] = W.pts[W.of[i]];
    mesh.buildTopology();
    mesh.modified = true;
    return {{"faces", nf},
            {"faces_seen", facesWithTarget},
            {"normal_error_deg_before", std::round(meanAngleBefore * 100) / 100},
            {"normal_error_deg_after", std::round(meanAngleAfter * 100) / 100},
            {"max_move_mm", std::round(maxMove * 1e5) / 100},
            {"mean_move_mm", std::round(meanMove / double(std::max<size_t>(1, np)) * 1e5) / 100},
            {"flip_undos", flipsUndone},
            {"points_with_depth", pointsWithDepth}};
}
// Feature-preserving denoise (bilateral normal filtering + vertex update, Zheng et al. 2011 / Sun et al. 2007):
// smooth within smooth regions, never across a crisp edge. Gives the "smooth between sharp edges" finish.
J denoiseFeaturePreserving(ForgeMesh& mesh, int rounds, int normalPasses, double sigmaN) {
    Welded W = weld(mesh);
    const size_t nf = W.faces.size(), np = W.pts.size();
    std::vector<std::vector<uint32_t>> pf(np), ff(nf);
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t p : W.faces[f]) pf[p].push_back(uint32_t(f));
    {
        std::unordered_map<uint64_t, uint32_t> first;
        for (size_t f = 0; f < nf; ++f) {
            const auto& poly = W.faces[f];
            for (size_t k = 0; k < poly.size(); ++k) {
                const uint32_t a = std::min(poly[k], poly[(k + 1) % poly.size()]), b = std::max(poly[k], poly[(k + 1) % poly.size()]);
                auto [it, fresh] = first.emplace((uint64_t(a) << 32) | b, uint32_t(f));
                if (!fresh) ff[f].push_back(it->second), ff[it->second].push_back(uint32_t(f));
            }
        }
    }
    std::vector<Vec3> fn(nf), fc(nf);
    std::vector<double> fa(nf);
    const std::vector<Vec3> start = W.pts;
    for (int r = 0; r < rounds; ++r) {
        parallelFor(nf, [&](size_t f) {
            const auto& poly = W.faces[f];
            Vec3 c{0, 0, 0}, nw{0, 0, 0};
            for (size_t k = 0; k < poly.size(); ++k) {
                c = add(c, W.pts[poly[k]]);
                nw = add(nw, crossv(W.pts[poly[k]], W.pts[poly[(k + 1) % poly.size()]]));
            }
            fc[f] = mul(c, 1.0 / double(poly.size()));
            fa[f] = 0.5 * lenv(nw);
            fn[f] = unitv(nw);
        });
        std::vector<Vec3> nt = fn;
        for (int pass = 0; pass < normalPasses; ++pass) {
            std::vector<Vec3> next(nf);
            parallelFor(nf, [&](size_t f) {
                Vec3 acc = mul(nt[f], fa[f]);
                for (uint32_t g : ff[f]) {
                    const double d = 1.0 - dotv(nt[f], nt[g]);
                    acc = add(acc, mul(nt[g], fa[g] * std::exp(-d * d / (2 * sigmaN * sigmaN))));
                }
                next[f] = unitv(acc);
            });
            nt.swap(next);
        }
        std::vector<Vec3> nextP = W.pts;
        parallelFor(np, [&](size_t i) {
            Vec3 d{0, 0, 0};
            double ws = 0;
            double minEdge = 1e30;
            for (uint32_t f : pf[i]) {
                d = add(d, mul(nt[f], fa[f] * dotv(nt[f], sub(fc[f], W.pts[i]))));
                ws += fa[f];
                const auto& poly = W.faces[f];
                for (size_t k = 0; k < poly.size(); ++k) {
                    if (poly[k] == uint32_t(i)) {
                        const uint32_t prev = poly[(k + poly.size() - 1) % poly.size()];
                        const uint32_t next = poly[(k + 1) % poly.size()];
                        minEdge = std::min(minEdge, lenv(sub(W.pts[prev], W.pts[i])));
                        minEdge = std::min(minEdge, lenv(sub(W.pts[next], W.pts[i])));
                    }
                }
            }
            if (ws > 0) {
                Vec3 step = mul(d, 0.45 / ws);
                const double sl = lenv(step);
                const double cap = (minEdge < 1e20) ? (0.28 * minEdge) : 0.0005;
                if (sl > cap && sl > 1e-12) step = mul(step, cap / sl);
                nextP[i] = add(W.pts[i], step);
            }
        });
        // Prevent degenerate or inverted triangles around overhangs/creases without freezing crease teeth.
        std::vector<uint8_t> bad(np, 0);
        parallelFor(nf, [&](size_t f) {
            const auto& poly = W.faces[f];
            Vec3 nw{0, 0, 0};
            for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(nextP[poly[k]], nextP[poly[(k + 1) % poly.size()]]));
            const double newArea = 0.5 * lenv(nw);
            if (newArea < 1e-12 || dotv(unitv(nw), fn[f]) < -0.05)
                for (uint32_t q : poly) bad[q] = 1;
        });
        for (size_t i = 0; i < np; ++i)
            if (bad[i]) nextP[i] = W.pts[i];
        W.pts.swap(nextP);
    }
    double maxMove = 0;
    for (size_t i = 0; i < np; ++i) maxMove = std::max(maxMove, lenv(sub(W.pts[i], start[i])));
    for (size_t i = 0; i < mesh.numPoints(); ++i) mesh.positions[i] = W.pts[W.of[i]];
    mesh.buildTopology();
    mesh.modified = true;
    return {{"rounds", rounds}, {"normal_passes", normalPasses}, {"sigma", sigmaN}, {"max_move_mm", std::round(maxMove * 1e5) / 100}};
}
} // namespace

J polishFeaturePreserving(ForgeMesh& mesh, int rounds, int normalPasses, double sigmaN) {
    return denoiseFeaturePreserving(mesh, rounds, normalPasses, sigmaN);
}

J normalsFit(ForgeScene& scene, const std::string& layerName, const J& viewsDoc, const std::string& normalsDir,
             const NormalsFitOptions& o) {
    ForgeSceneLayer* layer = scene.findLayer(layerName);
    if (!layer) throw std::invalid_argument("normals-fit: no layer " + layerName);
    std::vector<View> views;
    for (const auto& vj : viewsDoc.at("views")) {
        View v;
        v.name = vj.at("name").get<std::string>();
        const std::string path = resolveNormalMapPath(normalsDir, v.name);
        if (path.empty()) continue;
        loadNrm(path, v, o.flipNormalY);
        loadDep(resolveDepthMapPath(normalsDir, v.name), v, o.depthBrightIsNear);
        const auto crop = vj.at("crop_px");
        v.ox = vj.at("origin_px").at(0).get<double>() - crop.at(0).get<double>();
        v.oy = vj.at("origin_px").at(1).get<double>() - crop.at(1).get<double>();
        v.ppm = vj.at("pixels_per_meter").get<double>();
        // a normal map made at a multiple of the panel size: scale the camera with it
        const double cropW = crop.at(2).get<double>() - crop.at(0).get<double>();
        const double mult = cropW > 0 ? double(v.w) / cropW : 1.0;
        v.mult = mult;
        v.ox *= mult, v.oy *= mult, v.ppm *= mult;
        if (o.silhouetteErodePx > 0) {
            const int er = std::max(1, int(std::lround(o.silhouetteErodePx * mult)));
            std::vector<uint8_t> bg(size_t(v.w) * size_t(v.h), 0);
            for (size_t i = 0; i < bg.size(); ++i)
                bg[i] = (v.n[i * 3] == 0.f && v.n[i * 3 + 1] == 0.f && v.n[i * 3 + 2] == 0.f) ? 1 : 0;
            parallelFor(size_t(v.h), [&](size_t y) {
                for (int x = 0; x < v.w; ++x) {
                    const size_t at = y * size_t(v.w) + size_t(x);
                    if (bg[at]) continue;
                    bool nearBg = false;
                    for (int dy = -er; dy <= er && !nearBg; ++dy) {
                        const int yy = int(y) + dy;
                        if (yy < 0 || yy >= v.h) { nearBg = true; break; }
                        for (int dx = -er; dx <= er; ++dx) {
                            const int xx = x + dx;
                            if (xx < 0 || xx >= v.w || bg[size_t(yy) * size_t(v.w) + size_t(xx)]) { nearBg = true; break; }
                        }
                    }
                    if (nearBg) v.n[at * 3] = v.n[at * 3 + 1] = v.n[at * 3 + 2] = 0.f;
                }
            });
        }
        // blank the maps inside outlines of things this part is not (hanging cloth that does not exist yet)
        for (const auto& [viewName, outline] : o.ignoreOutlines) {
            if (viewName != v.name || outline.size() < 3) continue;
            std::vector<std::array<double, 2>> poly;
            for (const auto& q : outline) poly.push_back({(q[0] - crop.at(0).get<double>()) * mult, (q[1] - crop.at(1).get<double>()) * mult});
            double minY = 1e30, maxY = -1e30;
            for (const auto& q : poly) minY = std::min(minY, q[1]), maxY = std::max(maxY, q[1]);
            for (int y = std::max(0, int(minY)); y <= std::min(v.h - 1, int(maxY) + 1); ++y) {
                const double py = y + 0.5;
                std::vector<double> xs;
                for (size_t k = 0; k < poly.size(); ++k) {
                    const auto& a = poly[k];
                    const auto& b = poly[(k + 1) % poly.size()];
                    if ((a[1] <= py) != (b[1] <= py)) xs.push_back(a[0] + (py - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                }
                std::sort(xs.begin(), xs.end());
                for (size_t k = 0; k + 1 < xs.size(); k += 2)
                    for (int x = std::max(0, int(std::ceil(xs[k] - 0.5))); x <= std::min(v.w - 1, int(std::floor(xs[k + 1] - 0.5))); ++x) {
                        float* q = &v.n[(size_t(y) * size_t(v.w) + size_t(x)) * 3];
                        q[0] = q[1] = q[2] = 0.f;
                    }
            }
        }
        if (o.detailGain != 1.0) emphasizeDetail(v, o.detailGain, o.detailRadiusPx * mult);
        const double yaw = vj.value("yaw_deg", 0.0) * M_PI / 180.0;
        // the model faces +Z (glTF); a view at yaw turns toward the model's left (+X)
        v.toCam = {std::sin(yaw), 0, std::cos(yaw)};
        v.right = {std::cos(yaw), 0, -std::sin(yaw)};
        v.isOrtho = std::abs(2.0 * v.toCam.x * v.toCam.z) < 0.25;
        views.push_back(std::move(v));
    }
    if (views.empty()) throw std::invalid_argument("normals-fit: no <view>.nrm files in " + normalsDir);
    // every other layer occludes
    std::vector<Vec3> occPts;
    std::vector<std::array<uint32_t, 3>> occTris;
    for (const auto& l : scene.layers) {
        if (&l == layer) continue;
        const uint32_t base = uint32_t(occPts.size());
        occPts.insert(occPts.end(), l.mesh.positions.begin(), l.mesh.positions.end());
        for (size_t f = 0; f < l.mesh.numFaces(); ++f)
            for (uint32_t c = l.mesh.faceOffsets[f] + 1; c + 1 < l.mesh.faceOffsets[f + 1]; ++c)
                occTris.push_back({base + l.mesh.cornerVerts[l.mesh.faceOffsets[f]], base + l.mesh.cornerVerts[c], base + l.mesh.cornerVerts[c + 1]});
    }
    J rep = {{"schema", "forge.normals-fit/1"}, {"layer", layerName}, {"views", J::array()}};
    for (const auto& v : views) rep["views"].push_back(v.name);
    ForgeMesh& mesh = layer->mesh;
    const int levels = mesh.extras && mesh.extras->multires ? mesh.extras->multires->levels : 0;
    J perLevel = J::array();
    if (levels > 0 && o.throughLevels) {
        const int top = levels;
        for (int k = std::max(0, std::min(o.fromLevel, top)); k <= top; ++k) {
            multiresGoToLevel(mesh, k);
            // move limit shrinks with the level's edge length: coarse levels carry the big forms
            const double scale = std::pow(0.5, double(k - std::max(0, std::min(o.fromLevel, top))));
            NormalsFitOptions ok = o; // firm on coarse levels (hold the big shape), weak on fine ones (let detail form)
            const double dk = double(k - std::max(0, std::min(o.fromLevel, top)));
            ok.anchor = o.anchor * std::pow(o.anchorFalloff, dk);
            ok.smooth = o.smooth * std::pow(o.smoothFalloff, dk);
            // depth detail at this level's own scale: coarse levels take broad forms (a face set back in a hood),
            // fine levels only fine ones
            ok.depthBandPx = o.depthBandPx * std::pow(o.depthBandGrowth, double(top - k));
            J r = fitOnce(mesh, occPts, occTris, views, ok, std::max(o.maxMoveMm * scale, o.minMoveMm) / 1000.0);
            r["anchor"] = ok.anchor;
            r["smooth"] = ok.smooth;
            r["depth_band_px"] = ok.depthBandPx;
            r["level"] = k;
            perLevel.push_back(r);
            std::string why;
            multiresAbsorb(mesh, &why);
        }
        multiresGoToLevel(mesh, top);
    } else {
        J r = fitOnce(mesh, occPts, occTris, views, o, o.maxMoveMm / 1000.0);
        r["level"] = nullptr;
        perLevel.push_back(r);
    }
    rep["passes"] = perLevel;
    if (o.finishRounds > 0) rep["finish"] = denoiseFeaturePreserving(mesh, o.finishRounds, o.finishNormalPasses, o.finishSigma);
    rep["ok"] = true;
    return rep;
}

J sculptSheetNormalsPoisson(ForgeScene& scene, const std::string& layerName, const J& viewsDoc, const std::string& normalsDir,
                            double gainMed, double gainFine, const std::string& sheetPath) {
    ForgeSceneLayer* layer = scene.findLayer(layerName);
    if (!layer) throw std::invalid_argument("sculptSheetNormalsPoisson: no layer " + layerName);
    ForgeMesh& mesh = layer->mesh;
    Welded W = weld(mesh);
    const size_t nf = W.faces.size(), np = W.pts.size();
    if (nf == 0 || np == 0) return {{"ok", false}};

    ReviewImage sheetImg;
    bool hasSheetImg = false;
    if (!sheetPath.empty() && std::ifstream(sheetPath)) {
        try {
            sheetImg = loadReviewImage(sheetPath);
            hasSheetImg = (sheetImg.width > 16 && sheetImg.height > 16 && sheetImg.rgba.size() >= size_t(sheetImg.width) * size_t(sheetImg.height) * 4);
        } catch (...) {
            hasSheetImg = false;
        }
    }

    struct PView {
        View v;
        double cropX0{0}, cropY0{0};
        std::vector<float> heightM;
        std::vector<float> feather;
        std::vector<float> smoothField; // [0..1] target-normal local smoothness (1 = smooth skin/satin, 0 = crisp creases/armor)
        std::vector<float> luma;
        std::vector<float> rgb; // w*h*3 [0..1] reference sheet RGB for overhang chromaticity flood
    };
    std::vector<PView> pviews;
    for (const auto& vj : viewsDoc.at("views")) {
        PView pv;
        pv.v.name = vj.at("name").get<std::string>();
        const std::string path = resolveNormalMapPath(normalsDir, pv.v.name);
        if (path.empty()) continue;
        loadNrm(path, pv.v);
        const auto crop = vj.at("crop_px");
        const double cx0 = crop.at(0).get<double>(), cy0 = crop.at(1).get<double>();
        const double cx1 = crop.at(2).get<double>(), cy1 = crop.at(3).get<double>();
        pv.cropX0 = cx0, pv.cropY0 = cy0;
        pv.v.ox = vj.at("origin_px").at(0).get<double>() - cx0;
        pv.v.oy = vj.at("origin_px").at(1).get<double>() - cy0;
        pv.v.ppm = vj.at("pixels_per_meter").get<double>();
        const double cropW = cx1 - cx0, cropH = cy1 - cy0;
        const double mult = cropW > 0 ? double(pv.v.w) / cropW : 1.0;
        pv.v.mult = mult;
        pv.v.ox *= mult, pv.v.oy *= mult, pv.v.ppm *= mult;
        const double yaw = vj.value("yaw_deg", 0.0) * M_PI / 180.0;
        pv.v.toCam = {std::sin(yaw), 0, std::cos(yaw)};
        pv.v.right = {std::cos(yaw), 0, -std::sin(yaw)};
        pv.v.isOrtho = std::abs(2.0 * pv.v.toCam.x * pv.v.toCam.z) < 0.25;
        if (hasSheetImg && cropW > 4.0 && cropH > 4.0) {
            const size_t nPix = size_t(pv.v.w) * size_t(pv.v.h);
            pv.luma.assign(nPix, 0.f);
            pv.rgb.assign(nPix * 3, 0.f);
            parallelFor(size_t(pv.v.h), [&](size_t Y) {
                const double sy = cy0 + (double(Y) + 0.5) / double(pv.v.h) * cropH - 0.5;
                const int iy0 = std::clamp(int(std::floor(sy)), 0, sheetImg.height - 1);
                const int iy1 = std::min(iy0 + 1, sheetImg.height - 1);
                const double ty = std::clamp(sy - double(iy0), 0.0, 1.0);
                for (int x = 0; x < pv.v.w; ++x) {
                    const double sx = cx0 + (double(x) + 0.5) / double(pv.v.w) * cropW - 0.5;
                    const int ix0 = std::clamp(int(std::floor(sx)), 0, sheetImg.width - 1);
                    const int ix1 = std::min(ix0 + 1, sheetImg.width - 1);
                    const double tx = std::clamp(sx - double(ix0), 0.0, 1.0);
                    const uint8_t* p00 = &sheetImg.rgba[(size_t(iy0) * size_t(sheetImg.width) + size_t(ix0)) * 4];
                    const uint8_t* p10 = &sheetImg.rgba[(size_t(iy0) * size_t(sheetImg.width) + size_t(ix1)) * 4];
                    const uint8_t* p01 = &sheetImg.rgba[(size_t(iy1) * size_t(sheetImg.width) + size_t(ix0)) * 4];
                    const uint8_t* p11 = &sheetImg.rgba[(size_t(iy1) * size_t(sheetImg.width) + size_t(ix1)) * 4];
                    const double w00 = (1.0 - tx) * (1.0 - ty), w10 = tx * (1.0 - ty), w01 = (1.0 - tx) * ty, w11 = tx * ty;
                    const double r = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) / 255.0;
                    const double g = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) / 255.0;
                    const double b = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) / 255.0;
                    const size_t at = Y * size_t(pv.v.w) + size_t(x);
                    pv.rgb[at * 3] = float(r), pv.rgb[at * 3 + 1] = float(g), pv.rgb[at * 3 + 2] = float(b);
                    pv.luma[at] = float(0.2126 * r + 0.7152 * g + 0.0722 * b);
                }
            });
        }
        pviews.push_back(std::move(pv));
    }
    if (pviews.empty()) throw std::invalid_argument("sculptSheetNormalsPoisson: no <view>.nrm files in " + normalsDir);
    sheetImg = {};

    std::vector<std::array<uint32_t, 3>> rtris;
    std::vector<int32_t> rid;
    rtris.reserve(nf);
    rid.reserve(nf);
    for (size_t f = 0; f < nf; ++f) {
        for (size_t k = 1; k + 1 < W.faces[f].size(); ++k) {
            rtris.push_back({W.faces[f][0], W.faces[f][k], W.faces[f][k + 1]});
            rid.push_back(int32_t(f));
        }
    }

    auto solveSOR = [](int w, int h, const std::vector<uint8_t>& fg, const std::vector<uint8_t>& wx, const std::vector<uint8_t>& wy,
                       const std::vector<float>& gx, const std::vector<float>& gy, const std::vector<float>& feather,
                       double alpha, int iters) {
        std::vector<float> H(size_t(w) * size_t(h), 0.f);
        std::vector<float> rhs(size_t(w) * size_t(h), 0.f), invD(size_t(w) * size_t(h), 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y) * size_t(w) + size_t(x);
                if (!fg[at]) continue;
                const uint8_t eL = (x > 0) ? wx[at - 1] : 0;
                const uint8_t eR = (x + 1 < w) ? wx[at] : 0;
                const uint8_t eU = (y > 0) ? wy[at - size_t(w)] : 0;
                const uint8_t eD = (y + 1 < h) ? wy[at] : 0;
                const double deg = double(eL + eR + eU + eD);
                if (deg <= 0.0) continue;
                const double bndScreen = 0.45 * (1.0 - double(feather[at])) * (1.0 - double(feather[at]));
                invD[at] = float(1.0 / (alpha + bndScreen + deg));
                double b = 0.0;
                if (eL) b += gx[at - 1];
                if (eR) b -= gx[at];
                if (eU) b += gy[at - size_t(w)];
                if (eD) b -= gy[at];
                rhs[at] = float(b);
            }
        });
        const float omega = float(std::clamp(2.0 / (1.0 + std::sqrt(std::max(1e-5, alpha / (2.0 + 0.5 * alpha)))), 1.50, 1.88));
        for (int it = 0; it < iters; ++it) {
            for (int color = 0; color < 2; ++color) {
                parallelFor(size_t(h), [&](size_t Y) {
                    const int y = int(Y);
                    int x = (y + color) & 1;
                    for (; x < w; x += 2) {
                        const size_t at = size_t(y) * size_t(w) + size_t(x);
                        const float id = invD[at];
                        if (id == 0.f) continue;
                        float s = rhs[at];
                        if (x > 0 && wx[at - 1]) s += H[at - 1];
                        if (x + 1 < w && wx[at]) s += H[at + 1];
                        if (y > 0 && wy[at - size_t(w)]) s += H[at - size_t(w)];
                        if (y + 1 < h && wy[at]) s += H[at + size_t(w)];
                        H[at] += omega * (s * id - H[at]);
                    }
                });
            }
        }
        return H;
    };

    // Build vertex adjacency & smooth normals BEFORE view integration so we subtract exact base-mesh slopes!
    std::vector<std::vector<uint32_t>> pf(np), nb(np);
    for (size_t f = 0; f < nf; ++f) {
        const auto& poly = W.faces[f];
        for (size_t k = 0; k < poly.size(); ++k) {
            const uint32_t a = poly[k], b = poly[(k + 1) % poly.size()];
            pf[a].push_back(uint32_t(f));
            nb[a].push_back(b);
            nb[b].push_back(a);
        }
    }
    for (auto& adj : nb) {
        std::sort(adj.begin(), adj.end());
        adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
    }
    std::vector<Vec3> fn(nf);
    std::vector<double> fa(nf);
    parallelFor(nf, [&](size_t f) {
        const auto& poly = W.faces[f];
        Vec3 nw{0, 0, 0};
        for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(W.pts[poly[k]], W.pts[poly[(k + 1) % poly.size()]]));
        fa[f] = 0.5 * lenv(nw);
        fn[f] = unitv(nw);
    });
    std::vector<Vec3> vn(np), dispDir(np);
    parallelFor(np, [&](size_t i) {
        Vec3 s{0, 0, 0};
        for (uint32_t f : pf[i]) s = add(s, mul(fn[f], fa[f]));
        vn[i] = unitv(s);
    });
    dispDir = vn;
    for (int sp = 0; sp < 3; ++sp) {
        std::vector<Vec3> nxt(np);
        parallelFor(np, [&](size_t i) {
            Vec3 s = mul(dispDir[i], 2.0);
            for (uint32_t j : nb[i]) s = add(s, dispDir[j]);
            nxt[i] = unitv(s);
        });
        dispDir.swap(nxt);
    }

    double xMin = 1e30, xMax = -1e30, yMin = 1e30, yMax = -1e30;
    for (const Vec3& p : W.pts) {
        xMin = std::min(xMin, p.x), xMax = std::max(xMax, p.x);
        yMin = std::min(yMin, p.y), yMax = std::max(yMax, p.y);
    }
    const double xSym = 0.5 * (xMin + xMax);
    const double bodyH = std::max(0.25, yMax - yMin);
    double zHeadMax = -1e30;
    for (const Vec3& p : W.pts) {
        const double yf = (p.y - yMin) / bodyH;
        if (yf >= 0.84 && yf <= 0.94 && std::abs(p.x - xSym) <= 0.06 * bodyH) zHeadMax = std::max(zHeadMax, p.z);
    }
    bool hasAnteriorView = false;
    for (const PView& pv : pviews)
        if (pv.v.isOrtho && pv.v.toCam.z >= 0.90) hasAnteriorView = true;

    // Precompute average world X of every traced prop from anterior/posterior views so lateral normal maps
    // (`profile.nrm`) never sculpt far-hemisphere asymmetric weapons & retainer straps onto the naked near shell flank!
    std::unordered_map<std::string, double> propAvgX;
    if (viewsDoc.contains("props") && viewsDoc["props"].is_array()) {
        std::unordered_map<std::string, std::pair<double, double>> acc;
        for (const auto& pr : viewsDoc["props"]) {
            if (!pr.contains("name") || !pr.contains("view") || !pr.contains("outline")) continue;
            const std::string vnm = pr["view"].get<std::string>();
            const J* vjPtr = nullptr;
            for (const auto& vj : viewsDoc.at("views"))
                if (vj.value("name", std::string()) == vnm) { vjPtr = &vj; break; }
            if (!vjPtr) continue;
            const double yaw = vjPtr->value("yaw_deg", 0.0) * M_PI / 180.0;
            const double cz = std::cos(yaw);
            if (std::abs(cz) < 0.90) continue; // anterior/posterior views only
            const double origX = vjPtr->at("origin_px").at(0).get<double>();
            const double rawPpm = std::max(1.0, vjPtr->at("pixels_per_meter").get<double>());
            const std::string pnm = pr["name"].get<std::string>();
            auto& st = acc[pnm];
            for (const auto& q : pr["outline"]) {
                if (!q.is_array() || q.size() < 2) continue;
                st.first += ((q[0].get<double>() - origX) / rawPpm) * cz;
                st.second += 1.0;
            }
        }
        for (const auto& [nm, st] : acc)
            if (st.second >= 3.0) propAvgX[nm] = st.first / st.second;
    }

    for (PView& pv : pviews) {
        View& v = pv.v;
        rasterize(v, W.pts, rtris, rid);
        const int w = v.w, h = v.h;
        const size_t N = size_t(w) * size_t(h);
        // Tight outer-silhouette erosion (1.0*mult px) keeps full clay wrap relief all the way across the 45 deg
        // corner of narrow cylindrical limbs (forearms/calves) while internal depth cliffs keep full 5.0*mult guard!
        const int erBg = std::max(1, int(std::lround(1.0 * v.mult)));
        const int erOccl = std::max(2, int(std::lround(2.5 * v.mult)));

        // Mask far-hemisphere asymmetric dorsal props (e.g. -X katana/bo-staff drawn on +X profile) plus their
        // attached recessed-flank retainer straps BEFORE Poisson integration so zero cratering or strap waves bleed
        // onto the domed side of the carapace shell!
        std::vector<uint8_t> farPropMask(N, 0);
        if (v.isOrtho && std::abs(v.toCam.x) >= 0.90 && !propAvgX.empty() && viewsDoc.contains("props")) {
            const double sgnLat = v.toCam.x > 0.0 ? 1.0 : -1.0;
            bool anyFar = false;
            for (const auto& pr : viewsDoc["props"]) {
                if (!pr.contains("name") || !pr.contains("view") || !pr.contains("outline")) continue;
                if (pr["view"].get<std::string>() != v.name) continue;
                const auto it = propAvgX.find(pr["name"].get<std::string>());
                if (it == propAvgX.end() || it->second * sgnLat >= -0.05) continue;
                std::vector<std::array<double, 2>> poly;
                for (const auto& q : pr["outline"])
                    if (q.is_array() && q.size() >= 2)
                        poly.push_back({(q[0].get<double>() - pv.cropX0) * v.mult, (q[1].get<double>() - pv.cropY0) * v.mult});
                if (poly.size() < 3) continue;
                double minY = 1e30, maxY = -1e30;
                for (const auto& q : poly) minY = std::min(minY, q[1]), maxY = std::max(maxY, q[1]);
                for (int y = std::max(0, int(minY)); y <= std::min(h - 1, int(maxY) + 1); ++y) {
                    const double py = y + 0.5;
                    std::vector<double> xs;
                    for (size_t k = 0; k < poly.size(); ++k) {
                        const auto& a = poly[k];
                        const auto& b = poly[(k + 1) % poly.size()];
                        if ((a[1] <= py) != (b[1] <= py)) xs.push_back(a[0] + (py - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                    }
                    std::sort(xs.begin(), xs.end());
                    for (size_t k = 0; k + 1 < xs.size(); k += 2)
                        for (int x = std::max(0, int(std::ceil(xs[k] - 0.5))); x <= std::min(w - 1, int(std::floor(xs[k + 1] - 0.5))); ++x)
                            farPropMask[size_t(y) * size_t(w) + size_t(x)] = 1, anyFar = true;
                }
            }
            if (anyFar) {
                const int dilR = std::max(2, int(std::lround(5.0 * v.mult)));
                std::vector<uint8_t> grown(N, 0);
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        if (!farPropMask[size_t(y) * size_t(w) + size_t(x)]) continue;
                        for (int dy = -dilR; dy <= dilR; ++dy) {
                            const int yy = y + dy;
                            if (yy < 0 || yy >= h) continue;
                            for (int dx = -dilR; dx <= dilR; ++dx) {
                                const int xx = x + dx;
                                if (xx >= 0 && xx < w) grown[size_t(yy) * size_t(w) + size_t(xx)] = 1;
                            }
                        }
                    }
                // Walk horizontally from far-side dorsal prop strictly across recessed flank pixels (behind the
                // foreground arm depth cliff by >= 40 mm) to also mask horizontal mounting straps & rear shell rim,
                // stopping cold the instant v.depth rises onto the foreground arm, pouch, or hood!
                const int maxStrapWalk = std::max(12, int(std::lround(28.0 * v.mult)));
                const int frontDir = (v.right.z >= 0.0) ? 1 : -1;
                const int rearDir = -frontDir;
                farPropMask = grown;
                for (int y = 0; y < h; ++y) {
                    float rowMaxD = -1e9f;
                    bool hasSeed = false;
                    for (int x = 0; x < w; ++x) {
                        const size_t at = size_t(y) * size_t(w) + size_t(x);
                        if (v.id[at] >= 0) rowMaxD = std::max(rowMaxD, v.depth[at]);
                        if (grown[at]) hasSeed = true;
                    }
                    if (!hasSeed || rowMaxD < -1e8f) continue;
                    const float recCut = rowMaxD - 0.040f;
                    for (int x = 0; x < w; ++x) {
                        if (!grown[size_t(y) * size_t(w) + size_t(x)]) continue;
                        // Walk forward toward back-of-arm cliff across recessed shell flank only
                        for (int st = 1; st <= maxStrapWalk; ++st) {
                            const int nx = x + frontDir * st;
                            if (nx < 0 || nx >= w) break;
                            const size_t nat = size_t(y) * size_t(w) + size_t(nx);
                            if (v.id[nat] >= 0 && v.depth[nat] >= recCut) break;
                            farPropMask[nat] = 1;
                        }
                        // Walk backward to rear shell edge across recessed flank
                        for (int st = 1; st <= maxStrapWalk; ++st) {
                            const int nx = x + rearDir * st;
                            if (nx < 0 || nx >= w) break;
                            const size_t nat = size_t(y) * size_t(w) + size_t(nx);
                            if (v.id[nat] >= 0 && v.depth[nat] >= recCut) break;
                            farPropMask[nat] = 1;
                        }
                    }
                }
            }
        }

        std::vector<uint8_t> rawFg(N, 0), fg(N, 0);
        for (size_t i = 0; i < N; ++i)
            rawFg[i] = (!farPropMask[i] && v.id[i] >= 0 && (v.n[i * 3] != 0.f || v.n[i * 3 + 1] != 0.f || v.n[i * 3 + 2] != 0.f)) ? 1 : 0;
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y) * size_t(w) + size_t(x);
                if (!rawFg[at]) continue;
                bool ok = true;
                for (int dy = -erBg; dy <= erBg && ok; ++dy) {
                    const int yy = y + dy;
                    if (yy < 0 || yy >= h) { ok = false; break; }
                    for (int dx = -erBg; dx <= erBg; ++dx) {
                        const int xx = x + dx;
                        if (xx < 0 || xx >= w || !rawFg[size_t(yy) * size_t(w) + size_t(xx)]) { ok = false; break; }
                    }
                }
                if (ok) fg[at] = 1;
            }
        });

        // Surgical 3-pass 5x5 bilateral normal filter: wipes out <9 deg 2D painterly stain/grunge dimples on smooth
        // organic clay (muzzle, chin, hood crown, pouch fronts, fingers) while keeping >=15 deg wrap bands, stitches,
        // mask borders, buckles, pouch seams, and scutes 100% razor-sharp!
        std::vector<float> cleanN = v.n;
        for (int bp = 0; bp < 3; ++bp) {
            std::vector<float> nxtN = cleanN;
            parallelFor(size_t(h), [&](size_t Y) {
                const int y = int(Y);
                for (int x = 0; x < w; ++x) {
                    const size_t at = size_t(y) * size_t(w) + size_t(x);
                    if (!fg[at]) continue;
                    const Vec3 n0 = unitv({cleanN[at * 3], cleanN[at * 3 + 1], cleanN[at * 3 + 2]});
                    Vec3 acc = mul(n0, 1.5);
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int yy = y + dy;
                        if (yy < 0 || yy >= h) continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int xx = x + dx;
                            if (xx < 0 || xx >= w) continue;
                            const size_t nbAt = size_t(yy) * size_t(w) + size_t(xx);
                            if (!fg[nbAt]) continue;
                            if (std::abs(v.depth[nbAt] - v.depth[at]) > 0.010f) continue;
                            const Vec3 nn = unitv({cleanN[nbAt * 3], cleanN[nbAt * 3 + 1], cleanN[nbAt * 3 + 2]});
                            const double dCos = 1.0 - dotv(n0, nn);
                            if (dCos > 0.045) continue;
                            const double wSp = std::exp(-0.20 * double(dx * dx + dy * dy));
                            const double wNr = std::exp(-(dCos * dCos) / (2.0 * 0.0115 * 0.0115));
                            acc = add(acc, mul(nn, wSp * wNr));
                        }
                    }
                    const Vec3 u = unitv(acc);
                    nxtN[at * 3] = float(u.x), nxtN[at * 3 + 1] = float(u.y), nxtN[at * 3 + 2] = float(u.z);
                }
            });
            cleanN.swap(nxtN);
        }

        // Subtract macro (>35 mm) base-mesh slope (18*mult px) so smooth cylinders/domes never double-bulge and
        // visual-hull ridges never inject counter-scars, while 100% of wraps, mask, brow, grip rings, stitches, and scutes carve cleanly!
        const double ds = 1.0 / std::max(1.0, v.ppm);
        std::vector<float> baseSx(N, 0.f), baseSy(N, 0.f), fgMaskF(N, 0.f);
        parallelFor(N, [&](size_t i) {
            if (!fg[i] || v.id[i] < 0) return;
            const Vec3& bfn = fn[size_t(v.id[i])];
            const double bx = dotv(bfn, v.right);
            const double by = dotv(bfn, v.up);
            const double bz = std::max(dotv(bfn, v.toCam), 0.45);
            baseSx[i] = float(-ds * bx / bz);
            baseSy[i] = float(+ds * by / bz);
            fgMaskF[i] = 1.f;
        });
        baseSx = maskedBlur(baseSx, fgMaskF, w, h, 7.2 * v.mult);
        baseSy = maskedBlur(baseSy, fgMaskF, w, h, 7.2 * v.mult);

        std::vector<float> sx(N, 0.f), sy(N, 0.f);
        parallelFor(N, [&](size_t i) {
            if (!fg[i]) return;
            const Vec3 nm = unitv({cleanN[i * 3], cleanN[i * 3 + 1], cleanN[i * 3 + 2]});
            const double nz = std::max(nm.z, 0.42);
            const double gt = std::clamp((nm.z - 0.36) / 0.30, 0.0, 1.0);
            const double grazeFade = gt * gt * (3.0 - 2.0 * gt);
            sx[i] = float(grazeFade * (double(-ds * nm.x / nz) - double(baseSx[i])));
            sy[i] = float(grazeFade * (double(+ds * nm.y / nz) - double(baseSy[i])));
        });

        // Connect adjacent pixels ONLY when both are valid foreground and within 16 mm 1-px step (no bleeding across hanging parts,
        // while 60-80 deg sloped hood rims, eye sockets, straps, and pouch flaps stay 100% connected!)
        // Distinguish outer-silhouette jumps (isBgJump -> compact 2.5*mult ramp) from internal depth cliffs (isDepthJump -> 5.0*mult ramp).
        std::vector<uint8_t> wx(N, 0), wy(N, 0), isBgJump(N, 0), isDepthJump(N, 0);
        std::vector<float> gx(N, 0.f), gy(N, 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y) * size_t(w) + size_t(x);
                if (!fg[at]) {
                    isBgJump[at] = 1;
                    continue;
                }
                const float z0 = v.depth[at];
                if (x == 0 || x + 1 == w || y == 0 || y + 1 == h || !fg[at - 1] || !fg[at + 1] || !fg[at - size_t(w)] || !fg[at + size_t(w)]) {
                    isBgJump[at] = 1;
                } else if (std::abs(v.depth[at - 1] - z0) > 0.016f || std::abs(v.depth[at + 1] - z0) > 0.016f ||
                           std::abs(v.depth[at - size_t(w)] - z0) > 0.016f || std::abs(v.depth[at + size_t(w)] - z0) > 0.016f) {
                    isDepthJump[at] = 1;
                }
                if (x + 1 < w && fg[at + 1] && std::abs(v.depth[at + 1] - z0) <= 0.016f) {
                    wx[at] = 1;
                    gx[at] = 0.5f * (sx[at] + sx[at + 1]);
                }
                if (y + 1 < h && fg[at + size_t(w)] && std::abs(v.depth[at + size_t(w)] - z0) <= 0.016f) {
                    wy[at] = 1;
                    gy[at] = 0.5f * (sy[at] + sy[at + size_t(w)]);
                }
            }
        });

        // Outward-horizontal massive-cliff (>60 mm) air-gap-crossing chromaticity overhang flood on front/rear views:
        // tracks true foreground shell/weapon depth zFg, walks freely across 3D armpit air gaps (!covered inside the
        // 2D drawn silhouette), and halts the exact pixel the flood reaches the recessed upper arm's clean chromaticity.
        if (std::abs(v.toCam.z) >= 0.90) {
            const int maxFlood = std::max(18, int(std::lround(52.0 * v.mult)));
            const int maxDyFlood = std::max(4, int(std::lround(8.0 * v.mult)));
            const double minOutPx = 0.08 * bodyH * v.ppm;
            const int yMinArmBand = int(std::floor(v.oy - (yMin + 0.84 * bodyH) * v.ppm));
            const int yMaxArmBand = int(std::ceil(v.oy - (yMin + 0.62 * bodyH) * v.ppm));
            const int inScan = std::max(2, int(std::lround(5.0 * v.mult)));
            auto inDrawn = [&](size_t idx) -> bool {
                return v.n[idx * 3] != 0.f || v.n[idx * 3 + 1] != 0.f || v.n[idx * 3 + 2] != 0.f;
            };
            std::vector<uint8_t> visited(N, 0);
            if (!pv.rgb.empty()) {
                auto normChroma = [](float r, float g, float b) -> std::array<float, 3> {
                    const float s = std::max(r + g + b, 0.12f);
                    return {r / s, g / s, b / s};
                };
                struct FloodSeedC {
                    int x, y, seedY, outDir;
                    float zFg;
                    std::array<float, 3> fgRgb, fgCh, armCh;
                    bool hasDistinctArm;
                };
                std::vector<FloodSeedC> qCur;
                const int scanMax = std::max(28, int(std::lround(78.0 * v.mult)));
                for (int y = std::max(1, yMinArmBand); y < std::min(h - 1, yMaxArmBand); ++y)
                    for (int x = 1; x + 1 < w; ++x) {
                        if (std::abs(double(x) - v.ox) < minOutPx) continue;
                        const size_t at = size_t(y) * size_t(w) + size_t(x);
                        if (!inDrawn(at)) continue;
                        const int outDir = (double(x) >= v.ox) ? 1 : -1;
                        const int inX = x - outDir;
                        const size_t inNb = size_t(y) * size_t(w) + size_t(inX);
                        if (v.id[inNb] < 0) continue;
                        const float zIn = v.depth[inNb];
                        float zFg = zIn;
                        for (int k = 2; k <= inScan; ++k) {
                            const int kx = x - outDir * k;
                            if (kx >= 0 && kx < w) {
                                const size_t kat = size_t(y) * size_t(w) + size_t(kx);
                                if (v.id[kat] >= 0) zFg = std::max(zFg, v.depth[kat]);
                            }
                        }
                        if (v.id[at] >= 0) {
                            const float z0 = v.depth[at];
                            if (!(zFg - z0 > 0.060f && zIn - z0 > 0.020f)) continue;
                        }
                        float sr = 0.f, sg = 0.f, sb = 0.f, sc = 0.f;
                        for (int dy = -2; dy <= 2; ++dy)
                            for (int dx = -2; dx <= 2; ++dx) {
                                const int bx = std::clamp(inX + dx, 0, w - 1), by = std::clamp(y + dy, 0, h - 1);
                                const size_t bk = size_t(by) * size_t(w) + size_t(bx);
                                if (v.id[bk] < 0 || !inDrawn(bk) || v.depth[bk] < zIn - 0.035f) continue;
                                sr += pv.rgb[bk * 3], sg += pv.rgb[bk * 3 + 1], sb += pv.rgb[bk * 3 + 2], sc += 1.f;
                            }
                        if (sc <= 0.f) continue;
                        const std::array<float, 3> fgRgb{sr / sc, sg / sc, sb / sc};
                        const std::array<float, 3> fgCh = normChroma(fgRgb[0], fgRgb[1], fgRgb[2]);

                        std::vector<std::array<float, 3>> outerCols;
                        for (int st = 1; st <= scanMax; ++st) {
                            const int sx = x + outDir * st;
                            if (sx < 1 || sx + 1 >= w) break;
                            const size_t sk = size_t(y) * size_t(w) + size_t(sx);
                            if (!inDrawn(sk)) break;
                            if (v.id[sk] >= 0 && v.depth[sk] > zFg - 0.042f) break;
                            outerCols.push_back({pv.rgb[sk * 3], pv.rgb[sk * 3 + 1], pv.rgb[sk * 3 + 2]});
                        }
                        std::array<float, 3> armCh = fgCh;
                        bool hasDistinctArm = false;
                        if (outerCols.size() >= 16) {
                            const size_t i0 = (outerCols.size() * 62) / 100;
                            const size_t i1 = (outerCols.size() * 92) / 100;
                            if (i1 > i0) {
                                float ar = 0.f, ag = 0.f, ab = 0.f;
                                for (size_t q = i0; q < i1; ++q) ar += outerCols[q][0], ag += outerCols[q][1], ab += outerCols[q][2];
                                const float inv = 1.f / float(i1 - i0);
                                armCh = normChroma(ar * inv, ag * inv, ab * inv);
                                const float dc2 = (armCh[0] - fgCh[0]) * (armCh[0] - fgCh[0]) +
                                                  (armCh[1] - fgCh[1]) * (armCh[1] - fgCh[1]) +
                                                  (armCh[2] - fgCh[2]) * (armCh[2] - fgCh[2]);
                                const float armSat = std::max({armCh[0], armCh[1], armCh[2]}) - std::min({armCh[0], armCh[1], armCh[2]});
                                hasDistinctArm = (dc2 > 0.052f * 0.052f && armSat > 0.065f);
                            }
                        }
                        if (hasDistinctArm && v.id[at] >= 0) {
                            const auto pCh = normChroma(pv.rgb[at * 3], pv.rgb[at * 3 + 1], pv.rgb[at * 3 + 2]);
                            const float dc2 = (pCh[0] - armCh[0]) * (pCh[0] - armCh[0]) +
                                              (pCh[1] - armCh[1]) * (pCh[1] - armCh[1]) +
                                              (pCh[2] - armCh[2]) * (pCh[2] - armCh[2]);
                            const float lum = pv.rgb[at * 3] + pv.rgb[at * 3 + 1] + pv.rgb[at * 3 + 2];
                            if (lum > 0.11f && dc2 < 0.036f * 0.036f) continue;
                        }
                        visited[at] = 1;
                        if (fg[at]) isDepthJump[at] = 1;
                        qCur.push_back({x, y, y, outDir, zFg, fgRgb, fgCh, armCh, hasDistinctArm});
                    }
                const int sameStepCap = std::max(7, int(std::lround(14.0 * v.mult)));
                for (int step = 0; step < maxFlood && !qCur.empty(); ++step) {
                    std::vector<FloodSeedC> qNxt;
                    for (const FloodSeedC& cur : qCur) {
                        auto isArmPx = [&](int px, int py) {
                            const size_t pk = size_t(py) * size_t(w) + size_t(px);
                            const float r = pv.rgb[pk * 3], g = pv.rgb[pk * 3 + 1], b = pv.rgb[pk * 3 + 2];
                            if (r + g + b <= 0.11f) return false;
                            const auto c = normChroma(r, g, b);
                            const float dc2 = (c[0] - cur.armCh[0]) * (c[0] - cur.armCh[0]) +
                                              (c[1] - cur.armCh[1]) * (c[1] - cur.armCh[1]) +
                                              (c[2] - cur.armCh[2]) * (c[2] - cur.armCh[2]);
                            return dc2 < 0.036f * 0.036f;
                        };
                        const int dxy[3][2] = {{cur.outDir, 0}, {0, -1}, {0, 1}};
                        for (const auto& d : dxy) {
                            const int nx = cur.x + d[0], ny = cur.y + d[1];
                            if (nx < 1 || ny < 1 || nx + 1 >= w || ny + 1 >= h) continue;
                            if (std::abs(ny - cur.seedY) > maxDyFlood) continue;
                            const size_t nAt = size_t(ny) * size_t(w) + size_t(nx);
                            if (visited[nAt] || !inDrawn(nAt)) continue;
                            if (v.id[nAt] >= 0 && v.depth[nAt] > cur.zFg - 0.042f) continue;
                            if (cur.hasDistinctArm) {
                                const int nx2 = std::clamp(nx + cur.outDir, 1, w - 2);
                                if (v.id[nAt] >= 0 && isArmPx(nx, ny) && isArmPx(nx2, ny)) continue;
                            } else {
                                if (step > sameStepCap) continue;
                                const float r = pv.rgb[nAt * 3], g = pv.rgb[nAt * 3 + 1], b = pv.rgb[nAt * 3 + 2];
                                const auto c = normChroma(r, g, b);
                                const float dc2 = (c[0] - cur.fgCh[0]) * (c[0] - cur.fgCh[0]) +
                                                  (c[1] - cur.fgCh[1]) * (c[1] - cur.fgCh[1]) +
                                                  (c[2] - cur.fgCh[2]) * (c[2] - cur.fgCh[2]);
                                const float d2 = (r - cur.fgRgb[0]) * (r - cur.fgRgb[0]) +
                                                 (g - cur.fgRgb[1]) * (g - cur.fgRgb[1]) +
                                                 (b - cur.fgRgb[2]) * (b - cur.fgRgb[2]);
                                if (d2 > 0.22f * 0.22f || dc2 > 0.045f * 0.045f) continue;
                            }
                            visited[nAt] = 1;
                            if (fg[nAt]) isDepthJump[nAt] = 1;
                            qNxt.push_back({nx, ny, cur.seedY, cur.outDir, cur.zFg, cur.fgRgb, cur.fgCh, cur.armCh, cur.hasDistinctArm});
                        }
                    }
                    qCur = std::move(qNxt);
                }
            } else {
                struct FloodSeed {
                    int x, y, seedY, outDir;
                    float zFg, nxFg;
                };
                std::vector<FloodSeed> qCur;
                for (int y = std::max(1, yMinArmBand); y < std::min(h - 1, yMaxArmBand); ++y)
                    for (int x = 1; x + 1 < w; ++x) {
                        if (std::abs(double(x) - v.ox) < minOutPx) continue;
                        const size_t at = size_t(y) * size_t(w) + size_t(x);
                        if (!inDrawn(at)) continue;
                        const int outDir = (double(x) >= v.ox) ? 1 : -1;
                        const size_t inNb = (outDir > 0) ? (at - 1) : (at + 1);
                        if (v.id[inNb] < 0) continue;
                        const float zIn = v.depth[inNb];
                        float zFg = zIn;
                        for (int k = 2; k <= inScan; ++k) {
                            const int kx = x - outDir * k;
                            if (kx >= 0 && kx < w) {
                                const size_t kat = size_t(y) * size_t(w) + size_t(kx);
                                if (v.id[kat] >= 0) zFg = std::max(zFg, v.depth[kat]);
                            }
                        }
                        if (v.id[at] >= 0 && !(zFg - v.depth[at] > 0.060f && zIn - v.depth[at] > 0.020f)) continue;
                        visited[at] = 1;
                        if (fg[at]) isDepthJump[at] = 1;
                        qCur.push_back({x, y, y, outDir, zFg, cleanN[inNb * 3]});
                    }
                for (int step = 0; step < maxFlood && !qCur.empty(); ++step) {
                    std::vector<FloodSeed> qNxt;
                    for (const FloodSeed& cur : qCur) {
                        const size_t cAt = size_t(cur.y) * size_t(w) + size_t(cur.x);
                        const Vec3 nCur = unitv({cleanN[cAt * 3], cleanN[cAt * 3 + 1], cleanN[cAt * 3 + 2]});
                        const int dxy[3][2] = {{cur.outDir, 0}, {0, -1}, {0, 1}};
                        for (const auto& d : dxy) {
                            const int nx = cur.x + d[0], ny = cur.y + d[1];
                            if (nx < 1 || ny < 1 || nx + 1 >= w || ny + 1 >= h) continue;
                            if (std::abs(ny - cur.seedY) > maxDyFlood) continue;
                            const size_t nAt = size_t(ny) * size_t(w) + size_t(nx);
                            if (visited[nAt] || !inDrawn(nAt)) continue;
                            if (v.id[nAt] >= 0 && v.depth[nAt] > cur.zFg - 0.042f) continue;
                            const Vec3 nNb = unitv({cleanN[nAt * 3], cleanN[nAt * 3 + 1], cleanN[nAt * 3 + 2]});
                            if (std::abs(cur.nxFg) >= 0.12f && nNb.x * double(cur.nxFg) < -0.14) continue;
                            if (dotv(nCur, nNb) < 0.50) continue;
                            visited[nAt] = 1;
                            if (fg[nAt]) isDepthJump[nAt] = 1;
                            qNxt.push_back({nx, ny, cur.seedY, cur.outDir, cur.zFg, cur.nxFg});
                        }
                    }
                    qCur = std::move(qNxt);
                }
            }
        }

        const int rampBgPx = std::max(2, int(std::lround(2.5 * v.mult)));
        const int rampDepthPx = std::max(5, int(std::lround(5.0 * v.mult)));
        pv.feather.assign(N, 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y) * size_t(w) + size_t(x);
                if (!fg[at]) continue;
                double minBg2 = double((rampBgPx + 1) * (rampBgPx + 1));
                double minDep2 = double((rampDepthPx + 1) * (rampDepthPx + 1));
                for (int dy = -rampDepthPx; dy <= rampDepthPx; ++dy) {
                    const int yy = y + dy;
                    if (yy < 0 || yy >= h) {
                        minBg2 = std::min(minBg2, double(dy * dy));
                        continue;
                    }
                    for (int dx = -rampDepthPx; dx <= rampDepthPx; ++dx) {
                        const double d2 = double(dx * dx + dy * dy);
                        if (d2 >= minDep2 && d2 >= minBg2) continue;
                        const int xx = x + dx;
                        if (xx < 0 || xx >= w) {
                            minBg2 = std::min(minBg2, d2);
                            continue;
                        }
                        const size_t nbAt = size_t(yy) * size_t(w) + size_t(xx);
                        if (isBgJump[nbAt] && d2 < minBg2) minBg2 = d2;
                        if (isDepthJump[nbAt] && d2 < minDep2) minDep2 = d2;
                    }
                }
                const double tBg = std::clamp(std::sqrt(minBg2) / std::max(1.0, double(rampBgPx)), 0.0, 1.0);
                const double tDep = std::clamp((std::sqrt(minDep2) - double(erOccl) * 0.30) /
                                                   std::max(1.0, double(rampDepthPx) - double(erOccl) * 0.30),
                                               0.0, 1.0);
                const double fBg = tBg * tBg * (3.0 - 2.0 * tBg);
                const double fDep = tDep * tDep * (3.0 - 2.0 * tDep);
                pv.feather[at] = float(std::min(fBg, fDep));
            }
        });

        // Measure local target-normal smoothness directly from Marigold's cleaned normal map:
        // smooth organic skin/satin/plates (<6 deg 5x5 divergence) -> 1.0 (zero micro-chatter + silky bilateral clay polish),
        // crisp creases/wraps/hair-strands/straps/scutes (>16 deg divergence) -> 0.0 (100% razor-sharp carving!).
        pv.smoothField.assign(N, 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y) * size_t(w) + size_t(x);
                if (!fg[at]) continue;
                const Vec3 n0 = unitv({cleanN[at * 3], cleanN[at * 3 + 1], cleanN[at * 3 + 2]});
                double maxDev = 0.0;
                for (int dy = -2; dy <= 2; ++dy) {
                    const int yy = y + dy;
                    if (yy < 0 || yy >= h) continue;
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int xx = x + dx;
                        if (xx < 0 || xx >= w) continue;
                        const size_t nbAt = size_t(yy) * size_t(w) + size_t(xx);
                        if (!fg[nbAt] || std::abs(v.depth[nbAt] - v.depth[at]) > 0.010f) continue;
                        const Vec3 nn = unitv({cleanN[nbAt * 3], cleanN[nbAt * 3 + 1], cleanN[nbAt * 3 + 2]});
                        maxDev = std::max(maxDev, 1.0 - std::clamp(dotv(n0, nn), -1.0, 1.0));
                    }
                }
                // 1 - cos(6 deg) = 0.0055, 1 - cos(16 deg) = 0.0387
                const double t = std::clamp((0.0387 - maxDev) / (0.0387 - 0.0055), 0.0, 1.0);
                pv.smoothField[at] = float(t * t * (3.0 - 2.0 * t));
            }
        });
        pv.smoothField = maskedBlur(pv.smoothField, std::vector<float>(fg.begin(), fg.end()), w, h, 2.2 * v.mult);

        // 4-band Screened-Poisson height spectrum:
        // - hBroad (72 mm): brow ridge, eye sockets, mouth frown, deltoid/bicep form, cowl/skirt pleats, carapace scutes
        // - hMed   (24 mm): forearm & shin bandage wrap bands, hand armor plates, pouch flaps, strap loops
        // - hCrisp (7.5 mm): wrap overlap ledges, mask border, buckle bevels, nunchuck grip rings, katana diamond wrap
        // - hMicro (3.5 mm): sub-millimeter eyelid/mask/stitch/hem/scute edge crispness
        const double alphaBroad = std::pow(2.0 * M_PI * ds / 0.072, 2.0);
        const double alphaMed = std::pow(2.0 * M_PI * ds / 0.024, 2.0);
        const double alphaCrisp = std::pow(2.0 * M_PI * ds / 0.0075, 2.0);
        const double alphaMicro = std::pow(2.0 * M_PI * ds / 0.0035, 2.0);
        const std::vector<float> hBroad = solveSOR(w, h, fg, wx, wy, gx, gy, pv.feather, alphaBroad, 150);
        const std::vector<float> hMed = solveSOR(w, h, fg, wx, wy, gx, gy, pv.feather, alphaMed, 100);
        const std::vector<float> hCrisp = solveSOR(w, h, fg, wx, wy, gx, gy, pv.feather, alphaCrisp, 60);
        const std::vector<float> hMicro = solveSOR(w, h, fg, wx, wy, gx, gy, pv.feather, alphaMicro, 40);

        std::vector<float> combH(N, 0.f), maskF(N, 0.f);
        parallelFor(N, [&](size_t i) {
            if (!fg[i]) return;
            const double sm = std::clamp(double(pv.smoothField[i]), 0.0, 1.0);
            const double fineGate = 1.0 - 0.62 * sm * sm; // smooth skin/satin stays ripple-free; sharp creases keep 100%!
            const double b = 0.0075 * std::tanh(double(hBroad[i]) / 0.0075);
            const double m = 0.0068 * std::tanh(double(hMed[i]) / 0.0068);
            const double c = 0.0044 * std::tanh(double(hCrisp[i]) / 0.0044);
            const double u = 0.0028 * std::tanh(double(hMicro[i]) / 0.0028);
            combH[i] = float(gainMed * (1.22 * b + 2.34 * m) + (1.18 * gainFine * fineGate) * (2.78 * c + 2.64 * u));
            maskF[i] = 1.f;
        });
        const std::vector<float> dcLow = maskedBlur(combH, maskF, w, h, 26.0 * v.mult);
        pv.heightM.assign(N, 0.f);
        parallelFor(N, [&](size_t i) {
            if (fg[i]) pv.heightM[i] = (combH[i] - dcLow[i]) * pv.feather[i];
        });
    }

    // Sample multi-view zero-mean height field at each vertex:
    // - Cardinal orthographic views (front 0, profile +/-90, rear 180) are primary; oblique 3/4 views fill ONLY true blind spots (zero ghosting!)
    // - Smooth C1 facing ramp [0.18, 0.58] wraps cleanly around cylindrical forearms while keeping >80 deg walls sharp!
    std::vector<double> disp(np, 0.0);
    size_t displacedVerts = 0;
    auto sampleViewSmooth = [](const PView& pv, Vec3 p, Vec3 n, double& outH, double& outVis, double yShiftM = 0.0) -> bool {
        const double facing = dotv(n, pv.v.toCam);
        if (facing <= 0.18) return false;
        double x, y;
        pv.v.project(p, x, y);
        const double fx = x - 0.5, fy = y - 0.5;
        const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
        if (x0 < 0 || y0 < 0 || x0 + 1 >= pv.v.w || y0 + 1 >= pv.v.h) return false;
        const double tx = fx - x0, ty = fy - y0;
        const double zVert = dotv(p, pv.v.toCam);
        double hAcc = 0.0, fAcc = 0.0, minDz = 1e30;
        for (int k = 0; k < 4; ++k) {
            const int xx = x0 + (k & 1), yy = y0 + (k >> 1);
            const size_t at = size_t(yy) * size_t(pv.v.w) + size_t(xx);
            const double wgt = ((k & 1) ? tx : (1.0 - tx)) * ((k >> 1) ? ty : (1.0 - ty));
            hAcc += wgt * double(pv.heightM[at]);
            fAcc += wgt * double(pv.feather[at]);
            if (pv.v.id[at] >= 0) minDz = std::min(minDz, std::abs(double(pv.v.depth[at]) - zVert));
        }
        if (fAcc <= 1e-4 || minDz > 0.018) return false;
        const double slopeTan = std::sqrt(std::max(0.0, 1.0 - facing * facing)) / std::max(facing, 0.22);
        const double tol = 0.0050 + 0.0030 * std::min(slopeTan, 2.5);
        const double td = std::clamp(1.0 - (minDz - tol) / 0.008, 0.0, 1.0);
        const double wDepth = td * td * (3.0 - 2.0 * td);
        if (wDepth <= 1e-4) return false;
        const double tg = std::clamp((facing - 0.18) / 0.40, 0.0, 1.0);
        const double wGraz = tg * tg * (3.0 - 2.0 * tg);
        double shiftFade = 1.0;
        // For vertically aligned mirrored lateral views, sample heightM at y - yShiftM and fade smoothly if shifted
        // sample leaves valid interior (never snapping discontinuously back to unshifted heightM!).
        if (std::abs(yShiftM) > 1e-5) {
            const double fyS = fy + yShiftM * pv.v.ppm;
            const int sy0 = int(std::floor(fyS));
            if (sy0 < 0 || sy0 + 1 >= pv.v.h) return false;
            const double sty = fyS - double(sy0);
            double shAcc = 0.0, sfAcc = 0.0;
            for (int k = 0; k < 4; ++k) {
                const int xx = x0 + (k & 1), yy = sy0 + (k >> 1);
                const size_t at = size_t(yy) * size_t(pv.v.w) + size_t(xx);
                const double wgt = ((k & 1) ? tx : (1.0 - tx)) * ((k >> 1) ? sty : (1.0 - sty));
                shAcc += wgt * double(pv.heightM[at]);
                sfAcc += wgt * double(pv.feather[at]);
            }
            if (sfAcc <= 0.05) return false;
            const double ts = std::clamp((sfAcc - 0.05) / 0.40, 0.0, 1.0);
            shiftFade = ts * ts * (3.0 - 2.0 * ts);
            hAcc = shAcc;
        }
        outH = hAcc;
        outVis = wDepth * wGraz * fAcc * shiftFade;
        return outVis > 1e-4;
    };

    auto isCardinalOrtho = [](const PView& pv) -> bool {
        return pv.v.isOrtho && (std::abs(pv.v.toCam.z) >= 0.90 || std::abs(pv.v.toCam.x) >= 0.90);
    };

    // Detect any unphotographed cardinal lateral view (e.g. left profile +X without right profile -X) and align it
    // vertically per fine height slice (64 bins) using exact sheet luma (when available, matching paintFromReference!)
    // + normal height relief so mirrored wraps & bracers stay locked sub-millimeter 360 deg round!
    constexpr int kMirrorBins = 64;
    std::vector<uint8_t> allowMirror(pviews.size(), 0);
    std::vector<std::vector<double>> mirrorDyM(pviews.size());
    for (size_t vi = 0; vi < pviews.size(); ++vi) {
        if (!isCardinalOrtho(pviews[vi]) || std::abs(pviews[vi].v.toCam.x) < 0.90) continue;
        bool hasOpp = false;
        const Vec3 opp{-pviews[vi].v.toCam.x, pviews[vi].v.toCam.y, pviews[vi].v.toCam.z};
        for (size_t vj = 0; vj < pviews.size(); ++vj)
            if (vj != vi && dotv(pviews[vj].v.toCam, opp) > 0.90) hasOpp = true;
        if (hasOpp) continue;
        allowMirror[vi] = 1;
        mirrorDyM[vi].assign(size_t(kMirrorBins), 0.0);
        const double sgnLatX = pviews[vi].v.toCam.x > 0.0 ? 1.0 : -1.0;
        const bool useLuma = !pviews[vi].luma.empty();

        struct OvPt {
            Vec3 p, n;
            double sigDir;
        };
        std::vector<std::vector<OvPt>> binPts(static_cast<size_t>(kMirrorBins));
        const size_t stride = std::max<size_t>(1, np / 60000);
        for (size_t i = 0; i < np; i += stride) {
            const Vec3 p = W.pts[i], n = vn[i];
            if (-(p.x - xSym) * sgnLatX < 0.14 * bodyH) continue;
            const Vec3 nm{-n.x, n.y, n.z};
            if (dotv(nm, pviews[vi].v.toCam) < 0.20) continue;
            double numD = 0.0, denD = 0.0;
            for (size_t vj = 0; vj < pviews.size(); ++vj) {
                if (!isCardinalOrtho(pviews[vj]) || std::abs(pviews[vj].v.toCam.z) < 0.90) continue;
                double hv = 0.0, vis = 0.0;
                if (sampleViewSmooth(pviews[vj], p, n, hv, vis)) {
                    double sig = hv;
                    if (useLuma && !pviews[vj].luma.empty()) {
                        double sx, sy;
                        pviews[vj].v.project(p, sx, sy);
                        const int ix = std::clamp(int(std::floor(sx)), 0, pviews[vj].v.w - 1);
                        const int iy = std::clamp(int(std::floor(sy)), 0, pviews[vj].v.h - 1);
                        sig = double(pviews[vj].luma[size_t(iy) * size_t(pviews[vj].v.w) + size_t(ix)]);
                    }
                    const double f = dotv(n, pviews[vj].v.toCam);
                    const double w = vis * f * f;
                    numD += w * sig, denD += w;
                }
            }
            if (denD < 0.05) continue;
            const int b = std::clamp(int(std::floor((p.y - yMin) / bodyH * double(kMirrorBins))), 0, kMirrorBins - 1);
            binPts[size_t(b)].push_back({p, n, numD / denD});
        }
        std::vector<uint8_t> binValid(size_t(kMirrorBins), 0);
        for (int b = 0; b < kMirrorBins; ++b) {
            std::vector<OvPt> win;
            for (int db = -1; db <= 1; ++db) {
                const int bb = b + db;
                if (bb >= 0 && bb < kMirrorBins) win.insert(win.end(), binPts[size_t(bb)].begin(), binPts[size_t(bb)].end());
            }
            if (win.size() < 36) continue;
            double bestCorr = 0.20, bestDy = 0.0;
            for (int s = -38; s <= 38; ++s) {
                const double dy = double(s) * 0.0025; // +/-95 mm in 2.5 mm steps
                double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, cnt = 0;
                for (const OvPt& o : win) {
                    const Vec3 qm{2.0 * xSym - o.p.x, o.p.y, o.p.z}, nm{-o.n.x, o.n.y, o.n.z};
                    double sigM = 0.0;
                    if (useLuma) {
                        double sx, sy;
                        pviews[vi].v.project(qm, sx, sy);
                        const int ix = int(std::floor(sx - 0.5));
                        const int iy = int(std::floor(sy - 0.5 + dy * pviews[vi].v.ppm));
                        if (ix < 1 || iy < 1 || ix >= pviews[vi].v.w - 2 || iy >= pviews[vi].v.h - 2) continue;
                        const size_t at = size_t(iy) * size_t(pviews[vi].v.w) + size_t(ix);
                        if (pviews[vi].feather[at] < 0.25f) continue;
                        sigM = double(pviews[vi].luma[at]);
                    } else {
                        double hm = 0.0, vm = 0.0;
                        if (!sampleViewSmooth(pviews[vi], qm, nm, hm, vm, dy) || vm < 0.12) continue;
                        sigM = hm;
                    }
                    sa += o.sigDir, sb += sigM, saa += o.sigDir * o.sigDir, sbb += sigM * sigM, sab += o.sigDir * sigM, cnt += 1.0;
                }
                if (cnt < 24.0) continue;
                const double va = saa - sa * sa / cnt, vb = sbb - sb * sb / cnt;
                const double minVar = useLuma ? 1e-6 : 1e-9;
                if (va < minVar || vb < minVar) continue;
                const double corr = (sab - sa * sb / cnt) / std::sqrt(va * vb) - 0.06 * std::abs(dy) / 0.095;
                if (corr > bestCorr) bestCorr = corr, bestDy = dy;
            }
            if (bestCorr > 0.24) mirrorDyM[vi][size_t(b)] = bestDy, binValid[size_t(b)] = 1;
        }
        // Compact 2-pass smoothing + strict Lipschitz monotonicity clamp (|d(dy)/dy| <= 0.28):
        // guarantees y - dy(y) is strictly monotonic (zero vertical taffy stretch or folded ridges!) while keeping wraps aligned.
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> nxt = mirrorDyM[vi];
            std::vector<uint8_t> nxtV = binValid;
            for (int b = 0; b < kMirrorBins; ++b) {
                double sum = binValid[size_t(b)] ? 2.5 * mirrorDyM[vi][size_t(b)] : 0.0;
                double w = binValid[size_t(b)] ? 2.5 : 0.0;
                if (b > 0 && binValid[size_t(b - 1)]) sum += mirrorDyM[vi][size_t(b - 1)], w += 1.0;
                if (b + 1 < kMirrorBins && binValid[size_t(b + 1)]) sum += mirrorDyM[vi][size_t(b + 1)], w += 1.0;
                if (w > 0.0) nxt[size_t(b)] = sum / w, nxtV[size_t(b)] = 1;
            }
            mirrorDyM[vi].swap(nxt);
            binValid.swap(nxtV);
        }
        const double maxStep = 0.28 * (bodyH / double(kMirrorBins));
        for (int pass = 0; pass < 8; ++pass) {
            for (int b = 1; b < kMirrorBins; ++b)
                mirrorDyM[vi][size_t(b)] = std::clamp(mirrorDyM[vi][size_t(b)], mirrorDyM[vi][size_t(b - 1)] - maxStep,
                                                      mirrorDyM[vi][size_t(b - 1)] + maxStep);
            for (int b = kMirrorBins - 2; b >= 0; --b)
                mirrorDyM[vi][size_t(b)] = std::clamp(mirrorDyM[vi][size_t(b)], mirrorDyM[vi][size_t(b + 1)] - maxStep,
                                                      mirrorDyM[vi][size_t(b + 1)] + maxStep);
        }
    }

    auto evalMirrorDy = [&](size_t vi, double y) -> double {
        if (mirrorDyM[vi].empty()) return 0.0;
        const double u = std::clamp((y - yMin) / bodyH * double(kMirrorBins) - 0.5, 0.0, double(kMirrorBins - 1));
        const int i0 = int(std::floor(u)), i1 = std::min(kMirrorBins - 1, i0 + 1);
        const double t = u - double(i0);
        return mirrorDyM[vi][size_t(i0)] * (1.0 - t) + mirrorDyM[vi][size_t(i1)] * t;
    };

    std::vector<float> vertSmooth(np, 0.f);
    auto sampleViewRgb = [](const PView& pv, Vec3 p, double outRgb[3]) -> bool {
        if (pv.rgb.empty()) return false;
        double x, y;
        pv.v.project(p, x, y);
        const int ix = int(std::floor(x)), iy = int(std::floor(y));
        if (ix < 0 || iy < 0 || ix >= pv.v.w || iy >= pv.v.h) return false;
        const size_t at = (size_t(iy) * size_t(pv.v.w) + size_t(ix)) * 3;
        outRgb[0] = pv.rgb[at], outRgb[1] = pv.rgb[at + 1], outRgb[2] = pv.rgb[at + 2];
        return true;
    };
    auto sampleViewSmoothField = [](const PView& pv, Vec3 p) -> double {
        if (pv.smoothField.empty()) return 0.0;
        double x, y;
        pv.v.project(p, x, y);
        const int ix = std::clamp(int(std::floor(x)), 0, pv.v.w - 1);
        const int iy = std::clamp(int(std::floor(y)), 0, pv.v.h - 1);
        return double(pv.smoothField[size_t(iy) * size_t(pv.v.w) + size_t(ix)]);
    };

    // 3D Cross-View Lateral Consistency Scorer: when a turnaround sheet contains two opposite lateral views
    // (e.g. left profile + right profile), measure each lateral view's shared-surface RGB chromaticity conflict
    // against front+rear on the actual 3D mesh. If one side view is an artist-mirrored / contradictory drawing
    // (e.g. putting a thigh slit on the wrong leg or swapping extended/tucked foreground arms), demote it cleanly!
    std::vector<double> latTrust(pviews.size(), 1.0);
    J latConsistency = J::object();
    {
        std::vector<size_t> latIdx;
        for (size_t vi = 0; vi < pviews.size(); ++vi)
            if (isCardinalOrtho(pviews[vi]) && std::abs(pviews[vi].v.toCam.x) >= 0.90 && !pviews[vi].rgb.empty())
                latIdx.push_back(vi);
        if (latIdx.size() >= 2) {
            std::vector<size_t> sharedCnt(pviews.size(), 0), conflictCnt(pviews.size(), 0);
            const size_t stride = std::max<size_t>(1, np / 18000);
            for (size_t i = 0; i < np; i += stride) {
                const Vec3& p = W.pts[i];
                const Vec3& n = vn[i];
                double apR[3] = {0, 0, 0}, apW = 0.0;
                for (size_t vj = 0; vj < pviews.size(); ++vj) {
                    const PView& pv = pviews[vj];
                    if (!isCardinalOrtho(pv) || std::abs(pv.v.toCam.z) < 0.90 || pv.rgb.empty()) continue;
                    double hv = 0.0, vis = 0.0;
                    if (!sampleViewSmooth(pv, p, n, hv, vis)) continue;
                    const double eff = dotv(n, pv.v.toCam) * vis;
                    if (eff < 0.22) continue;
                    double c3[3];
                    if (sampleViewRgb(pv, p, c3)) {
                        apR[0] += eff * c3[0], apR[1] += eff * c3[1], apR[2] += eff * c3[2];
                        apW += eff;
                    }
                }
                if (apW < 0.22) continue;
                apR[0] /= apW, apR[1] /= apW, apR[2] /= apW;
                const double aS = apR[0] + apR[1] + apR[2] + 0.08;
                const double aChr[3] = {apR[0] / aS, apR[1] / aS, apR[2] / aS};
                const double aLum = 0.2126 * apR[0] + 0.7152 * apR[1] + 0.0722 * apR[2];
                for (size_t vi : latIdx) {
                    const PView& pv = pviews[vi];
                    double hv = 0.0, vis = 0.0;
                    if (!sampleViewSmooth(pv, p, n, hv, vis)) continue;
                    const double eff = dotv(n, pv.v.toCam) * vis;
                    if (eff < 0.22) continue;
                    double lc[3];
                    if (!sampleViewRgb(pv, p, lc)) continue;
                    const double lS = lc[0] + lc[1] + lc[2] + 0.08;
                    const double cd = std::abs(lc[0] / lS - aChr[0]) + std::abs(lc[1] / lS - aChr[1]) + std::abs(lc[2] / lS - aChr[2]);
                    const double lLum = 0.2126 * lc[0] + 0.7152 * lc[1] + 0.0722 * lc[2];
                    const double conf = std::max(cd * 1.45, std::abs(lLum - aLum) * 0.90);
                    ++sharedCnt[vi];
                    if (conf > 0.20) ++conflictCnt[vi];
                }
            }
            double bestRate = 1.0;
            for (size_t vi : latIdx)
                if (sharedCnt[vi] >= 40) bestRate = std::min(bestRate, double(conflictCnt[vi]) / double(sharedCnt[vi]));
            for (size_t vi : latIdx) {
                const double rate = sharedCnt[vi] >= 40 ? double(conflictCnt[vi]) / double(sharedCnt[vi]) : 0.0;
                if (sharedCnt[vi] >= 40 && rate > 0.14 && (rate > bestRate * 1.38 || rate - bestRate > 0.065)) {
                    latTrust[vi] = 0.0;
                }
                latConsistency[pviews[vi].v.name] = {{"shared", sharedCnt[vi]},
                                                     {"conflict_rate", std::round(rate * 10000.0) / 10000.0},
                                                     {"trust", latTrust[vi]}};
            }
        }
    }

    parallelFor(np, [&](size_t i) {
        const Vec3& p = W.pts[i];
        const Vec3& n = vn[i];
        double maxCardEff = 0.0, maxAntPostEff = 0.0, maxFrontEff = 0.0;
        double apRgb[3] = {0.0, 0.0, 0.0}, apRgbW = 0.0;
        for (size_t vi = 0; vi < pviews.size(); ++vi) {
            const PView& pv = pviews[vi];
            if (!isCardinalOrtho(pv)) continue;
            if (std::abs(pv.v.toCam.x) >= 0.90 && latTrust[vi] <= 1e-4) continue;
            double hv = 0.0, vis = 0.0;
            if (sampleViewSmooth(pv, p, n, hv, vis)) {
                const double eff = dotv(n, pv.v.toCam) * vis;
                maxCardEff = std::max(maxCardEff, eff);
                if (std::abs(pv.v.toCam.z) >= 0.90) {
                    maxAntPostEff = std::max(maxAntPostEff, eff);
                    if (pv.v.toCam.z >= 0.90) maxFrontEff = std::max(maxFrontEff, eff);
                    double c3[3];
                    if (eff > 0.08 && sampleViewRgb(pv, p, c3)) {
                        const double cw = eff * eff;
                        apRgb[0] += cw * c3[0], apRgb[1] += cw * c3[1], apRgb[2] += cw * c3[2];
                        apRgbW += cw;
                    }
                }
            }
            if (allowMirror[vi]) {
                const double sgnLatX = pv.v.toCam.x > 0.0 ? 1.0 : -1.0;
                const double sideT = std::clamp((-(p.x - xSym) * sgnLatX - 0.06 * bodyH) / (0.10 * bodyH), 0.0, 1.0);
                const double sideW = sideT * sideT * (3.0 - 2.0 * sideT);
                if (sideW > 1e-4) {
                    const double dy = evalMirrorDy(vi, p.y);
                    const Vec3 qm{2.0 * xSym - p.x, p.y, p.z}, nm{-n.x, n.y, n.z};
                    if (sampleViewSmooth(pv, qm, nm, hv, vis, dy))
                        maxCardEff = std::max(maxCardEff, sideW * dotv(nm, pv.v.toCam) * vis);
                }
            }
        }
        double apChr[3] = {0.0, 0.0, 0.0}, apLum = 0.0;
        const bool hasApRgb = apRgbW > 0.03;
        if (hasApRgb) {
            apRgb[0] /= apRgbW, apRgb[1] /= apRgbW, apRgb[2] /= apRgbW;
            const double s = apRgb[0] + apRgb[1] + apRgb[2] + 0.08;
            apChr[0] = apRgb[0] / s, apChr[1] = apRgb[1] / s, apChr[2] = apRgb[2] / s;
            apLum = 0.2126 * apRgb[0] + 0.7152 * apRgb[1] + 0.0722 * apRgb[2];
        }
        double num = 0.0, den = 0.0, bestVis = 0.0;
        double smNum = 0.0, smDen = 0.0;
        // Central trunk & head core: anterior/posterior views (front/rear) own face/eyes/mouth/chest/carapace
        // cleanly whenever they actually see the surface, AND front exclusively owns the anterior facial volume
        // across any head height (including characters with tall ponytails, hats, helmets, or horns!) so misaligned
        // lateral eyes/cheek scars/smirks never double-carve!
        const double coreU = std::clamp((0.165 * bodyH - std::abs(p.x - xSym)) / (0.050 * bodyH), 0.0, 1.0);
        const double coreT = coreU * coreU * (3.0 - 2.0 * coreU);
        const double apU = std::clamp((maxAntPostEff - 0.05) / 0.19, 0.0, 1.0);
        double faceFade = 1.0;
        if (hasAnteriorView) {
            auto sstep = [](double e0, double e1, double x) {
                const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };
            const double yFrac = (p.y - yMin) / bodyH;
            const double fyWide = sstep(0.70, 0.74, yFrac) * (1.0 - sstep(0.945, 0.975, yFrac));
            const double fxWide = 1.0 - sstep(0.080, 0.105, std::abs(p.x - xSym) / bodyH);
            const double fnFront = sstep(0.14, 0.34, n.z) * sstep(0.06, 0.18, maxFrontEff);
            double fzBox = 0.0;
            if (zHeadMax > -1e20) {
                const double fyFace = sstep(0.73, 0.76, yFrac) * (1.0 - sstep(0.928, 0.948, yFrac));
                const double fxFace = 1.0 - sstep(0.068, 0.085, std::abs(p.x - xSym) / bodyH);
                const double fzFace = 1.0 - sstep(0.060, 0.072, (zHeadMax - p.z) / bodyH);
                fzBox = fyFace * fxFace * fzFace;
            }
            faceFade = 1.0 - std::max(fyWide * fxWide * fnFront, fzBox);
        }
        const double latCoreFade = (1.0 - coreT * (apU * apU * (3.0 - 2.0 * apU))) * faceFade;
        for (size_t vi = 0; vi < pviews.size(); ++vi) {
            const PView& pv = pviews[vi];
            const bool isLat = std::abs(pv.v.toCam.x) >= 0.90;
            if (isLat && latTrust[vi] <= 1e-4) continue;
            double hv = 0.0, vis = 0.0;
            if (sampleViewSmooth(pv, p, n, hv, vis)) {
                double wKind = (std::abs(pv.v.toCam.z) > 0.90) ? 1.5 : (1.15 * latTrust[vi] * latCoreFade);
                if (isLat && hasApRgb) {
                    // Reject conflicting lateral-view relief (e.g. a mirrored side drawing putting a thigh slit or
                    // foreground hair over a surface that front/rear directly sees as a different material!).
                    double lc[3];
                    if (sampleViewRgb(pv, p, lc)) {
                        const double ls = lc[0] + lc[1] + lc[2] + 0.08;
                        const double cd = std::abs(lc[0] / ls - apChr[0]) + std::abs(lc[1] / ls - apChr[1]) + std::abs(lc[2] / ls - apChr[2]);
                        const double ll = 0.2126 * lc[0] + 0.7152 * lc[1] + 0.0722 * lc[2];
                        const double conf = std::max(cd * 1.45, std::abs(ll - apLum) * 0.90);
                        const double ct = std::clamp((conf - 0.13) / 0.12, 0.0, 1.0);
                        wKind *= (1.0 - 0.94 * ct * ct * (3.0 - 2.0 * ct));
                    }
                }
                if (!isCardinalOrtho(pv)) {
                    const double to = std::clamp((0.34 - maxCardEff) / 0.22, 0.0, 1.0);
                    wKind = 0.12 * to * to * (3.0 - 2.0 * to) * faceFade;
                }
                if (wKind > 1e-4) {
                    const double facing = dotv(n, pv.v.toCam);
                    const double f2 = facing * facing;
                    const double w = wKind * vis * f2 * f2 * facing; // crisp facing^5 bevels with clean 360 deg wrap continuity!
                    bestVis = std::max(bestVis, vis);
                    num += w * hv;
                    den += w;
                    smNum += w * sampleViewSmoothField(pv, p);
                    smDen += w;
                }
            }
            if (allowMirror[vi]) {
                const double sgnLatX = pv.v.toCam.x > 0.0 ? 1.0 : -1.0;
                const double sideT = std::clamp((-(p.x - xSym) * sgnLatX - 0.06 * bodyH) / (0.10 * bodyH), 0.0, 1.0);
                const double sideW = sideT * sideT * (3.0 - 2.0 * sideT);
                if (sideW > 1e-4) {
                    const double dy = evalMirrorDy(vi, p.y);
                    const Vec3 qm{2.0 * xSym - p.x, p.y, p.z}, nm{-n.x, n.y, n.z};
                    if (sampleViewSmooth(pv, qm, nm, hv, vis, dy)) {
                        const double facing = dotv(nm, pv.v.toCam);
                        const double f2 = facing * facing;
                        const double w = 1.25 * sideW * vis * f2 * f2 * facing;
                        bestVis = std::max(bestVis, sideW * vis);
                        num += w * hv;
                        den += w;
                        smNum += w * sampleViewSmoothField(pv, qm);
                        smDen += w;
                    }
                }
            }
        }
        if (smDen > 0.0) vertSmooth[i] = float(std::clamp(smNum / smDen, 0.0, 1.0));
        if (den > 0.0) {
            const double rawD = bestVis * (num / den);
            // Dead-zone linear + soft-knee cap: 100% uncompressed 1:1 relief up to +/-9 mm (full sharpness & detail_share
            // on wraps, pouches, stitches, and scutes!) while softly capping extreme blowups into [9..14 mm].
            const double aD = std::abs(rawD);
            disp[i] = (aD <= 0.009) ? rawD : std::copysign(0.009 + 0.005 * std::tanh((aD - 0.009) / 0.005), rawD);
        }
    });

    // Opposite-wall normal-verified 4 mm voxel thickness cap: only counts a hit when the voxel's surface normal
    // faces OPPOSITE to dispDir (dot < -0.35), so concave creases on the torso/shell/hood/pouches keep 100% full
    // detail_share while genuinely thin curled fingers, thumbs, and torn hems (<45 mm) can never crush or crater!
    {
        double zMin = 1e30, zMax = -1e30;
        for (const Vec3& p : W.pts) zMin = std::min(zMin, p.z), zMax = std::max(zMax, p.z);
        constexpr double kVox = 0.004;
        const Vec3 gLo{xMin - 0.008, yMin - 0.008, zMin - 0.008};
        const int gnx = std::max(4, int(std::ceil((xMax - xMin + 0.016) / kVox)) + 1);
        const int gny = std::max(4, int(std::ceil((yMax - yMin + 0.016) / kVox)) + 1);
        const int gnz = std::max(4, int(std::ceil((zMax - zMin + 0.016) / kVox)) + 1);
        const size_t nCells = size_t(gnx) * size_t(gny) * size_t(gnz);
        std::vector<float> occN(nCells * 3, 0.f);
        auto cellAt = [&](int ix, int iy, int iz) -> size_t { return (size_t(ix) * size_t(gny) + size_t(iy)) * size_t(gnz) + size_t(iz); };
        for (size_t i = 0; i < np; ++i) {
            const Vec3 p = W.pts[i], n = vn[i];
            const int ix = std::clamp(int(std::floor((p.x - gLo.x) / kVox)), 0, gnx - 1);
            const int iy = std::clamp(int(std::floor((p.y - gLo.y) / kVox)), 0, gny - 1);
            const int iz = std::clamp(int(std::floor((p.z - gLo.z) / kVox)), 0, gnz - 1);
            float* on = &occN[cellAt(ix, iy, iz) * 3];
            on[0] += float(n.x), on[1] += float(n.y), on[2] += float(n.z);
        }
        std::vector<float> thinMask(np, 0.f);
        parallelFor(np, [&](size_t i) {
            const Vec3 p = W.pts[i];
            const Vec3 dn = dispDir[i];
            const Vec3 dir = mul(dn, -1.0);
            double thick = 0.056;
            for (int step = 2; step <= 13; ++step) {
                const double t = double(step) * kVox; // 8 mm .. 52 mm
                const Vec3 q = add(p, mul(dir, t));
                const int ix = int(std::floor((q.x - gLo.x) / kVox));
                const int iy = int(std::floor((q.y - gLo.y) / kVox));
                const int iz = int(std::floor((q.z - gLo.z) / kVox));
                if (ix < 0 || iy < 0 || iz < 0 || ix >= gnx || iy >= gny || iz >= gnz) break;
                const float* on = &occN[cellAt(ix, iy, iz) * 3];
                const double l2 = double(on[0]) * on[0] + double(on[1]) * on[1] + double(on[2]) * on[2];
                if (l2 > 1e-8) {
                    const double dp = (double(on[0]) * dn.x + double(on[1]) * dn.y + double(on[2]) * dn.z) / std::sqrt(l2);
                    if (dp < -0.35) {
                        thick = t;
                        break;
                    }
                }
            }
            if (thick < 0.044) {
                const double ts = std::clamp((thick - 0.010) / 0.034, 0.0, 1.0);
                const double s = ts * ts * (3.0 - 2.0 * ts);
                const double limPos = 0.0005 + (0.0018 + 0.065 * thick) * s;
                // Tighter inward-carving cap on thin fingers/thumbs keeps solidified palms & knuckles plump (zero re-gouging!)
                const double lim = (disp[i] < 0.0) ? (0.62 * limPos) : limPos;
                disp[i] = lim * std::tanh(disp[i] / std::max(1e-6, lim));
                thinMask[i] = float(1.0 - s);
            }
        });
        for (int sp = 0; sp < 5; ++sp) {
            std::vector<double> nxt = disp;
            parallelFor(np, [&](size_t i) {
                if (thinMask[i] <= 0.05f || nb[i].empty()) return;
                double avg = 0.0;
                for (uint32_t j : nb[i]) avg += disp[j];
                avg /= double(nb[i].size());
                nxt[i] = disp[i] + (0.55 * double(thinMask[i])) * (avg - disp[i]);
            });
            disp.swap(nxt);
        }
    }

    // Crisp physical Lipschitz slope bound (|disp[j] - disp[i]| <= 0.78 * edgeLen, 4 passes) + 1-pass 0.36 mm
    // edge-preserving bilateral polish: keeps razor-sharp wraps, stitches, & scutes globally, while localized
    // flip-zone smoothing below removes any isolated recessed eyelid spikes without dulling the rest of the body!
    for (int lp = 0; lp < 4; ++lp) {
        std::vector<double> nxt = disp;
        parallelFor(np, [&](size_t i) {
            if (nb[i].empty()) return;
            const Vec3 pi = W.pts[i];
            double sumClamped = 0.0;
            bool clampedAny = false;
            for (uint32_t j : nb[i]) {
                const double el = std::max(2e-4, lenv(sub(W.pts[j], pi)));
                const double lim = 0.78 * el;
                const double diff = disp[i] - disp[j];
                if (std::abs(diff) > lim) {
                    clampedAny = true;
                    sumClamped += disp[j] + std::copysign(lim, diff);
                } else {
                    sumClamped += disp[i];
                }
            }
            if (clampedAny) nxt[i] = 0.45 * disp[i] + 0.55 * (sumClamped / double(nb[i].size()));
        });
        disp.swap(nxt);
    }
    {
        std::vector<double> nxt(np);
        parallelFor(np, [&](size_t i) {
            double s = disp[i] * 3.0, ws = 3.0;
            for (uint32_t j : nb[i]) {
                const double dd = (disp[j] - disp[i]) / 0.00036;
                const double w = std::exp(-0.5 * dd * dd);
                s += w * disp[j];
                ws += w;
            }
            nxt[i] = s / ws;
        });
        disp.swap(nxt);
    }
    for (double d : disp)
        if (std::abs(d) > 1e-6) ++displacedVerts;

    // Flip-safe line search application with smooth 2-ring damping propagation & spike-free localized relaxation
    std::vector<double> scale(np, 1.0);
    size_t flipsUndone = 0;
    for (int ls = 0; ls < 10; ++ls) {
        std::vector<Vec3> cand(np);
        parallelFor(np, [&](size_t i) { cand[i] = add(W.pts[i], mul(dispDir[i], disp[i] * scale[i])); });
        size_t flips = 0;
        std::vector<uint8_t> bad(np, 0);
        for (size_t f = 0; f < nf; ++f) {
            const auto& poly = W.faces[f];
            Vec3 nw{0, 0, 0};
            for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(cand[poly[k]], cand[poly[(k + 1) % poly.size()]]));
            const double aNew = 0.5 * lenv(nw);
            if (aNew < 2e-10 || dotv(unitv(nw), fn[f]) < 0.12) {
                ++flips;
                for (uint32_t q : poly) bad[q] = 1;
            }
        }
        if (!flips || ls == 9) {
            if (flips) {
                for (size_t i = 0; i < np; ++i)
                    if (bad[i]) scale[i] = 0.0;
                flipsUndone += flips;
            }
            // Smoothly relax displacement ONLY on vertices damped by flip-avoidance (and their 2-ring) so steep
            // shell grooves, belt edges, hood creases, and eye sockets never form isolated jagged sawtooth spikes!
            std::vector<uint8_t> damped(np, 0), damped2(np, 0);
            for (size_t i = 0; i < np; ++i)
                if (scale[i] < 0.99) {
                    damped[i] = 1;
                    for (uint32_t j : nb[i]) damped[j] = 1;
                }
            damped2 = damped;
            for (size_t i = 0; i < np; ++i)
                if (damped[i])
                    for (uint32_t j : nb[i]) damped2[j] = 1;
            std::vector<double> effD(np);
            for (size_t i = 0; i < np; ++i) effD[i] = disp[i] * scale[i];
            for (int rp = 0; rp < 4; ++rp) {
                std::vector<double> nxt = effD;
                parallelFor(np, [&](size_t i) {
                    if (!damped2[i] || nb[i].empty()) return;
                    double avg = 0.0;
                    for (uint32_t j : nb[i]) avg += effD[j];
                    avg /= double(nb[i].size());
                    const double blend = (scale[i] < 0.99) ? 0.60 : (damped[i] ? 0.40 : 0.22);
                    nxt[i] = effD[i] + blend * (avg - effD[i]);
                });
                effD.swap(nxt);
            }
            // Progressive flip-safe guard after local smoothing (blends back smoothly instead of snapping to spike!)
            for (int guard = 0; guard < 4; ++guard) {
                parallelFor(np, [&](size_t i) { cand[i] = add(W.pts[i], mul(dispDir[i], damped2[i] ? effD[i] : disp[i] * scale[i])); });
                std::vector<uint8_t> rbad(np, 0);
                bool anyBad = false;
                for (size_t f = 0; f < nf; ++f) {
                    const auto& poly = W.faces[f];
                    Vec3 nw{0, 0, 0};
                    for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(cand[poly[k]], cand[poly[(k + 1) % poly.size()]]));
                    const double aNew = 0.5 * lenv(nw);
                    if (aNew < 2e-10 || dotv(unitv(nw), fn[f]) < 0.12) {
                        anyBad = true;
                        for (uint32_t q : poly) rbad[q] = 1;
                    }
                }
                if (!anyBad) break;
                for (size_t i = 0; i < np; ++i)
                    if (rbad[i]) effD[i] = (guard == 3) ? (disp[i] * scale[i]) : (0.5 * (effD[i] + disp[i] * scale[i]));
            }
            parallelFor(np, [&](size_t i) { cand[i] = add(W.pts[i], mul(dispDir[i], damped2[i] ? effD[i] : disp[i] * scale[i])); });
            W.pts = std::move(cand);
            break;
        }
        std::vector<uint8_t> grow1 = bad, grow2(np, 0);
        for (size_t i = 0; i < np; ++i)
            if (bad[i])
                for (uint32_t j : nb[i]) grow1[j] = 1;
        for (size_t i = 0; i < np; ++i)
            if (grow1[i] && !bad[i])
                for (uint32_t j : nb[i]) grow2[j] = 1;
        for (size_t i = 0; i < np; ++i) {
            if (grow1[i]) scale[i] *= 0.5;
            else if (grow2[i]) scale[i] *= 0.78;
        }
    }

    // True Bilateral Face-Normal Filtering + Normal-Driven Vertex Fitting (Sun et al. / ZBrush "Polish by Features"):
    // 1) Bilaterally filters face normals across 1-ring neighbors (zero volume shrinkage, flattens <22 deg orange-peel
    //    Marigold lumps on cheeks, upper lip, chin, hood crown, pouch faces, fingers, and shell lip into silky clay,
    //    while sharpening >=24 deg structural creases, strap steps, wraps, mask borders, lips, and scutes!).
    // 2) Fits vertex positions to the filtered normals with strict zero-flip & non-zero-area guards.
    {
        std::vector<uint32_t> vfOff(np + 1, 0);
        for (size_t f = 0; f < nf; ++f)
            for (uint32_t q : W.faces[f]) ++vfOff[size_t(q) + 1];
        for (size_t i = 0; i < np; ++i) vfOff[i + 1] += vfOff[i];
        std::vector<uint32_t> vfList(vfOff[np], 0);
        std::vector<uint32_t> vfCur(vfOff.begin(), vfOff.end());
        for (size_t f = 0; f < nf; ++f)
            for (uint32_t q : W.faces[f]) vfList[vfCur[q]++] = uint32_t(f);

        std::vector<Vec3> fNorm(nf, {0, 0, 1}), origFn(nf, {0, 0, 1});
        std::vector<double> fArea(nf, 0.0);
        std::vector<float> faceSmooth(nf, 0.f);
        parallelFor(nf, [&](size_t f) {
            const auto& poly = W.faces[f];
            Vec3 nw{0, 0, 0};
            double sm = 0.0;
            for (size_t k = 0; k < poly.size(); ++k) {
                nw = add(nw, crossv(W.pts[poly[k]], W.pts[poly[(k + 1) % poly.size()]]));
                sm += double(vertSmooth[poly[k]]);
            }
            fArea[f] = std::max(1e-12, 0.5 * lenv(nw));
            fNorm[f] = origFn[f] = unitv(nw);
            faceSmooth[f] = float(sm / double(std::max<size_t>(1, poly.size())));
        });

        // Target-normal-guided Adaptive Bilateral Polish:
        // - Crisp detail areas (faceSmooth ~= 0: wraps, buckles, hair curls, scutes) keep exact 3-pass tight filter (dCos <= 0.032)
        // - Smooth organic areas (faceSmooth -> 1: human skin, cheeks, thighs, satin) expand to 10 passes (dCos <= 0.16) -> silky clay!
        for (int npass = 0; npass < 10; ++npass) {
            std::vector<Vec3> nxtFn(nf);
            parallelFor(nf, [&](size_t f) {
                const double sm = double(faceSmooth[f]);
                if (npass >= 3 && sm < 0.25) {
                    nxtFn[f] = fNorm[f];
                    return;
                }
                const double maxDCos = 0.032 + 0.128 * sm * sm;
                const double sig = 0.011 + 0.040 * sm * sm;
                const Vec3 nf0 = fNorm[f];
                Vec3 acc = mul(nf0, (0.55 - 0.32 * sm) * fArea[f]);
                for (uint32_t q : W.faces[f]) {
                    const uint32_t s0 = vfOff[q], s1 = vfOff[size_t(q) + 1];
                    for (uint32_t s = s0; s < s1; ++s) {
                        const uint32_t g = vfList[s];
                        if (g == f) continue;
                        const double dn = std::clamp(dotv(nf0, fNorm[g]), -1.0, 1.0);
                        const double dCos = 1.0 - dn;
                        if (dCos > maxDCos) continue;
                        const double w = fArea[g] * std::exp(-(dCos * dCos) / (2.0 * sig * sig));
                        acc = add(acc, mul(fNorm[g], w));
                    }
                }
                const Vec3 filtered = unitv(acc);
                if (npass >= 3) {
                    const double blend = std::clamp((sm - 0.25) / 0.45, 0.0, 1.0);
                    nxtFn[f] = unitv(add(mul(nf0, 1.0 - blend), mul(filtered, blend)));
                } else {
                    nxtFn[f] = filtered;
                }
            });
            fNorm.swap(nxtFn);
        }

        for (int vpass = 0; vpass < 6; ++vpass) {
            std::vector<Vec3> fCent(nf);
            parallelFor(nf, [&](size_t f) {
                const auto& poly = W.faces[f];
                Vec3 c{0, 0, 0};
                for (uint32_t q : poly) c = add(c, W.pts[q]);
                fCent[f] = mul(c, 1.0 / double(std::max<size_t>(1, poly.size())));
            });
            std::vector<Vec3> cand(np);
            parallelFor(np, [&](size_t i) {
                const uint32_t s0 = vfOff[i], s1 = vfOff[i + 1];
                if (s0 == s1) {
                    cand[i] = W.pts[i];
                    return;
                }
                const double sm = double(vertSmooth[i]);
                if (vpass >= 2 && sm < 0.25) {
                    cand[i] = W.pts[i];
                    return;
                }
                const double stepGain = (vpass < 2) ? (0.45 + 0.14 * sm) : (0.64 * std::clamp((sm - 0.25) / 0.45, 0.0, 1.0));
                const Vec3 pi = W.pts[i];
                Vec3 dispV{0, 0, 0};
                double wSum = 0.0;
                for (uint32_t s = s0; s < s1; ++s) {
                    const uint32_t f = vfList[s];
                    const double a = fArea[f];
                    const double proj = dotv(fNorm[f], sub(fCent[f], pi));
                    dispV = add(dispV, mul(fNorm[f], a * proj));
                    wSum += a;
                }
                cand[i] = wSum > 1e-12 ? add(pi, mul(dispV, stepGain / wSum)) : pi;
            });
            // Convergent strict flip & zero-area guard (re-checks neighbors after every revert so zero_area_faces == 0!)
            for (int guard = 0; guard < 12; ++guard) {
                bool anyBad = false;
                for (size_t f = 0; f < nf; ++f) {
                    const auto& poly = W.faces[f];
                    bool moved = false;
                    for (uint32_t q : poly)
                        if (cand[q].x != W.pts[q].x || cand[q].y != W.pts[q].y || cand[q].z != W.pts[q].z) { moved = true; break; }
                    if (!moved) continue;
                    Vec3 nw{0, 0, 0};
                    for (size_t k = 0; k < poly.size(); ++k) nw = add(nw, crossv(cand[poly[k]], cand[poly[(k + 1) % poly.size()]]));
                    const double aNew = 0.5 * lenv(nw);
                    if (aNew < std::max(5e-8, 0.20 * fArea[f]) || dotv(unitv(nw), origFn[f]) < 0.25) {
                        for (uint32_t q : poly) cand[q] = W.pts[q];
                        anyBad = true;
                    }
                }
                if (!anyBad) break;
            }
            W.pts = std::move(cand);
        }
    }

    double maxDispMm = 0.0, meanDispMm = 0.0;
    for (size_t i = 0; i < np; ++i) {
        const double mm = std::abs(disp[i] * scale[i]) * 1000.0;
        maxDispMm = std::max(maxDispMm, mm);
        meanDispMm += mm;
    }

    for (size_t i = 0; i < mesh.numPoints(); ++i) mesh.positions[i] = W.pts[W.of[i]];
    mesh.buildTopology();
    mesh.modified = true;

    J vnames = J::array();
    for (const auto& pv : pviews) vnames.push_back(pv.v.name);
    return {{"ok", true},
            {"views", vnames},
            {"lateral_consistency", latConsistency},
            {"displaced_vertices", displacedVerts},
            {"max_disp_mm", std::round(maxDispMm * 100.0) / 100.0},
            {"mean_disp_mm", std::round(meanDispMm / double(std::max<size_t>(1, np)) * 100.0) / 100.0},
            {"flip_undos", flipsUndone}};
}
} // namespace forge::blender
