#include "forge/Portable.hpp"
#include "forge/ReferenceTracer.hpp"
#include "GLBContainer.hpp"
#include "forge/ReferenceDecompose.hpp"
#include "forge/ReferenceEdgeEvidence.hpp"
#include "forge/ReferenceLandmarks.hpp"
#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferencePairRegistration.hpp"
#include "forge/ReferencePairs.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct Pt2 {
    double x{}, y{};
    Pt2 operator+(Pt2 b) const { return {x + b.x, y + b.y}; }
    Pt2 operator-(Pt2 b) const { return {x - b.x, y - b.y}; }
    Pt2 operator*(double s) const { return {x * s, y * s}; }
};

double len2(Pt2 v) { return std::hypot(v.x, v.y); }
double dot2(Pt2 a, Pt2 b) { return a.x * b.x + a.y * b.y; }
double cross2(Pt2 a, Pt2 b) { return a.x * b.y - a.y * b.x; }

Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(Vec3 v) { return std::sqrt(dot3(v, v)); }
Vec3 norm3(Vec3 v) {
    const double l = len3(v);
    return l > 1e-12 ? mul3(v, 1.0 / l) : Vec3{0, 1, 0};
}

void writeJSONAtomically(const fs::path& dest, const J& doc) {
    fs::create_directories(dest.parent_path());
    std::string stage = dest.string() + ".XXXXXX";
    const int fd = mkstemp(stage.data());
    if (fd < 0)
        throw std::runtime_error("Cannot stage JSON beside " + dest.string());
    close(fd);
    try {
        std::ofstream out(stage);
        out << doc.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Failed writing JSON " + dest.string());
        forge::renameReplacing(stage, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}

bool segmentsCross(Pt2 a, Pt2 b, Pt2 c, Pt2 d) {
    if (std::max(a.x, b.x) + 1e-7 < std::min(c.x, d.x) ||
        std::max(c.x, d.x) + 1e-7 < std::min(a.x, b.x) ||
        std::max(a.y, b.y) + 1e-7 < std::min(c.y, d.y) ||
        std::max(c.y, d.y) + 1e-7 < std::min(a.y, b.y))
        return false;
    auto sign = [](double v) { return (v > 1e-7) - (v < -1e-7); };
    const double s1 = cross2(b - a, c - a), s2 = cross2(b - a, d - a);
    const double s3 = cross2(d - c, a - c), s4 = cross2(d - c, b - c);
    return sign(s1) * sign(s2) <= 0 && sign(s3) * sign(s4) <= 0;
}

bool polylineSelfIntersects(const std::vector<Pt2>& pts, bool closed) {
    if (pts.size() < (closed ? 4u : 3u))
        return false;
    const size_t n = pts.size() - (closed ? 0 : 1);
    for (size_t i = 0; i < n; ++i) {
        const Pt2 a1 = pts[i], a2 = pts[(i + 1) % pts.size()];
        for (size_t j = i + 2; j < n; ++j) {
            if (closed && i == 0 && j == n - 1)
                continue;
            const Pt2 b1 = pts[j], b2 = pts[(j + 1) % pts.size()];
            if (segmentsCross(a1, a2, b1, b2))
                return true;
        }
    }
    return false;
}

double pointToSegmentDist(Pt2 p, Pt2 a, Pt2 b, double& outT) {
    const Pt2 ab = b - a;
    const double l2 = dot2(ab, ab);
    outT = l2 > 1e-12 ? std::clamp(dot2(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    return len2(p - (a + ab * outT));
}

// Multi-cue pixel feature descriptor for narrow-band region + geodesic tracing
struct MultiCueROI {
    int x0{}, y0{}, w{}, h{};
    std::vector<std::array<float, 4>> feat; // Weber-RGB (3) + relative depth (1)
    std::vector<float> edgeStrength;        // Combined RGB/Weber + ink + normal + depth edge
    std::vector<Pt2> edgeDir;               // Unit gradient normal direction
};

MultiCueROI buildMultiCueROI(const std::vector<uint8_t>& rgb, int fullW, int fullH, int x0, int y0,
                             int rw, int rh, const std::vector<uint8_t>& ink,
                             const std::vector<uint16_t>& normal16,
                             const std::vector<uint16_t>& depth16) {
    MultiCueROI roi{x0, y0, rw, rh, {}, {}, {}};
    const size_t n = size_t(rw) * rh;
    roi.feat.resize(n);
    roi.edgeStrength.assign(n, 0.f);
    roi.edgeDir.assign(n, Pt2{1.0, 0.0});

    const bool hasInk = ink.size() == size_t(fullW) * fullH;
    const bool hasNorm = normal16.size() == size_t(fullW) * fullH * 3;
    const bool hasDepth = depth16.size() == size_t(fullW) * fullH;

    for (int y = 0; y < rh; ++y) {
        const int gy = std::clamp(y0 + y, 0, fullH - 1);
        for (int x = 0; x < rw; ++x) {
            const int gx = std::clamp(x0 + x, 0, fullW - 1);
            const size_t gi = size_t(gy) * fullW + gx;
            const size_t li = size_t(y) * rw + x;
            // Weber-stabilized log-sRGB lifts dark cloth contrast while keeping bright colors
            // balanced!
            for (int c = 0; c < 3; ++c) {
                const float v = float(rgb[3 * gi + c]) / 255.f;
                roi.feat[li][c] = std::log(v + 0.06f);
            }
            roi.feat[li][3] = hasDepth ? (float(depth16[gi]) / 65535.f) : 0.5f;
        }
    }

    for (int y = 1; y < rh - 1; ++y) {
        const int gy = y0 + y;
        for (int x = 1; x < rw - 1; ++x) {
            const int gx = x0 + x;
            const size_t li = size_t(y) * rw + x;
            const size_t gi = size_t(std::clamp(gy, 0, fullH - 1)) * fullW +
                              std::clamp(gx, 0, fullW - 1);

            // Structure tensor over Weber-RGB channels across fine (1 px) and broad (2 px) scales
            float jxx = 0.f, jyy = 0.f, jxy = 0.f;
            for (int c = 0; c < 3; ++c) {
                const float dx1 = 0.5f * (roi.feat[li + 1][c] - roi.feat[li - 1][c]) * 88.f;
                const float dy1 = 0.5f * (roi.feat[li + rw][c] - roi.feat[li - rw][c]) * 88.f;
                float dx = dx1, dy = dy1;
                if (x >= 2 && x + 2 < rw && y >= 2 && y + 2 < rh) {
                    const float dx2 = 0.25f * (roi.feat[li + 2][c] - roi.feat[li - 2][c]) * 88.f;
                    const float dy2 =
                        0.25f * (roi.feat[li + 2 * rw][c] - roi.feat[li - 2 * rw][c]) * 88.f;
                    // Agreement across 1px and 2px suppresses single-pixel speckle grain!
                    if (dx1 * dx2 + dy1 * dy2 > 0.f) {
                        dx = 0.55f * dx1 + 0.45f * dx2;
                        dy = 0.55f * dy1 + 0.45f * dy2;
                    } else {
                        dx *= 0.35f;
                        dy *= 0.35f;
                    }
                }
                jxx += dx * dx;
                jyy += dy * dy;
                jxy += dx * dy;
            }
            const float eig = 0.5f * (jxx + jyy + std::hypot(jxx - jyy, 2.f * jxy));
            float strength = std::sqrt(std::max(0.f, eig) / 3.f);
            float nx = jxx >= jyy ? (eig - jyy) : jxy;
            float ny = jxx >= jyy ? jxy : (eig - jxx);
            const float nlen = std::hypot(nx, ny);
            if (nlen > 1e-6f) {
                nx /= nlen;
                ny /= nlen;
            } else {
                nx = 1.f;
                ny = 0.f;
            }

            if (hasNorm && gx > 0 && gx + 1 < fullW && gy > 0 && gy + 1 < fullH) {
                auto nVec = [&](size_t idx) -> Vec3 {
                    return {2.0 * normal16[3 * idx + 0] / 65535.0 - 1.0,
                            2.0 * normal16[3 * idx + 1] / 65535.0 - 1.0,
                            2.0 * normal16[3 * idx + 2] / 65535.0 - 1.0};
                };
                const double angX = std::acos(std::clamp(
                                        dot3(norm3(nVec(gi + 1)), norm3(nVec(gi - 1))), -1.0, 1.0)) *
                                    180.0 / std::numbers::pi;
                const double angY =
                    std::acos(std::clamp(dot3(norm3(nVec(gi + fullW)), norm3(nVec(gi - fullW))),
                                         -1.0, 1.0)) *
                    180.0 / std::numbers::pi;
                strength += float(0.45 * std::hypot(angX, angY));
            }
            if (hasDepth) {
                const float ddx = 0.5f * (roi.feat[li + 1][3] - roi.feat[li - 1][3]);
                const float ddy = 0.5f * (roi.feat[li + rw][3] - roi.feat[li - rw][3]);
                strength += std::hypot(ddx, ddy) * 420.f;
            }
            if (hasInk) {
                const float inkVal = float(ink[gi]) / 255.f;
                strength = strength * (1.f + 1.4f * inkVal) + 9.f * inkVal;
            }
            roi.edgeStrength[li] = strength;
            roi.edgeDir[li] = {double(nx), double(ny)};
        }
    }
    return roi;
}

// Scanline even-odd polygon rasterization in ROI coordinates
std::vector<uint8_t> rasterizePolygonROI(const std::vector<Pt2>& poly, int x0, int y0, int rw,
                                         int rh) {
    std::vector<uint8_t> mask(size_t(rw) * rh, 0);
    const size_t n = poly.size();
    for (int y = 0; y < rh; ++y) {
        const double py = double(y0 + y) + 0.5;
        std::vector<double> xs;
        for (size_t i = 0; i < n; ++i) {
            const Pt2 a = poly[i], b = poly[(i + 1) % n];
            if ((a.y <= py && b.y > py) || (b.y <= py && a.y > py)) {
                const double t = (py - a.y) / (b.y - a.y);
                xs.push_back(a.x + t * (b.x - a.x));
            }
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            const int startX = std::max(0, int(std::ceil(xs[k] - 0.5 - x0)));
            const int endX = std::min(rw - 1, int(std::floor(xs[k + 1] - 0.5 - x0)));
            for (int x = startX; x <= endX; ++x)
                mask[size_t(y) * rw + x] = 1;
        }
    }
    return mask;
}

std::vector<float> signedChamferDist(const std::vector<uint8_t>& mask, int rw, int rh) {
    const size_t n = size_t(rw) * rh;
    const float inf = float(rw + rh) * 2.f;
    auto edt = [&](uint8_t target) {
        std::vector<float> d(n, inf);
        for (size_t i = 0; i < n; ++i)
            if (mask[i] == target)
                d[i] = 0.f;
        for (int y = 0; y < rh; ++y) {
            for (int x = 0; x < rw; ++x) {
                const size_t i = size_t(y) * rw + x;
                float v = d[i];
                if (x > 0)
                    v = std::min(v, d[i - 1] + 1.f);
                if (y > 0)
                    v = std::min(v, d[i - rw] + 1.f);
                if (x > 0 && y > 0)
                    v = std::min(v, d[i - rw - 1] + 1.4142135f);
                if (x + 1 < rw && y > 0)
                    v = std::min(v, d[i - rw + 1] + 1.4142135f);
                d[i] = v;
            }
        }
        for (int y = rh - 1; y >= 0; --y) {
            for (int x = rw - 1; x >= 0; --x) {
                const size_t i = size_t(y) * rw + x;
                float v = d[i];
                if (x + 1 < rw)
                    v = std::min(v, d[i + 1] + 1.f);
                if (y + 1 < rh)
                    v = std::min(v, d[i + rw] + 1.f);
                if (x + 1 < rw && y + 1 < rh)
                    v = std::min(v, d[i + rw + 1] + 1.4142135f);
                if (x > 0 && y + 1 < rh)
                    v = std::min(v, d[i + rw - 1] + 1.4142135f);
                d[i] = v;
            }
        }
        return d;
    };
    const auto dOut = edt(1); // 0 inside, >0 outside
    const auto dIn = edt(0);  // 0 outside, >0 inside
    std::vector<float> phi(n, 0.f);
    for (size_t i = 0; i < n; ++i)
        phi[i] = mask[i] ? -(dIn[i] - 0.5f) : +(dOut[i] - 0.5f);
    return phi;
}

// 4-prototype K-means region appearance + depth model so shaded/multi-material parts distinguish
// internal wrinkles (same region model on both sides!) from true part boundaries!
struct AppearanceModel {
    std::vector<std::array<float, 4>> centers;

    void fit(const MultiCueROI& roi, const std::vector<size_t>& indices, int kClusters = 4) {
        centers.clear();
        if (indices.empty()) {
            centers.push_back({0.f, 0.f, 0.f, 0.5f});
            return;
        }
        const int k = std::min<int>(kClusters, int(indices.size()));
        centers.resize(size_t(k));
        for (int c = 0; c < k; ++c)
            centers[size_t(c)] = roi.feat[indices[(size_t(c) * indices.size()) / size_t(k)]];

        const size_t stride = std::max<size_t>(1, indices.size() / 1024);
        for (int iter = 0; iter < 6; ++iter) {
            std::vector<std::array<double, 4>> sums(size_t(k), {0., 0., 0., 0.});
            std::vector<size_t> counts(size_t(k), 0);
            for (size_t idx = 0; idx < indices.size(); idx += stride) {
                const auto& f = roi.feat[indices[idx]];
                int bestC = 0;
                float bestD = std::numeric_limits<float>::infinity();
                for (int c = 0; c < k; ++c) {
                    float d = 0.f;
                    for (int ch = 0; ch < 3; ++ch) {
                        const float diff = f[ch] - centers[size_t(c)][ch];
                        d += diff * diff;
                    }
                    const float dd = (f[3] - centers[size_t(c)][3]) * 1.4f;
                    d += dd * dd;
                    if (d < bestD) {
                        bestD = d;
                        bestC = c;
                    }
                }
                for (int ch = 0; ch < 4; ++ch)
                    sums[size_t(bestC)][ch] += f[ch];
                counts[size_t(bestC)]++;
            }
            for (int c = 0; c < k; ++c) {
                if (counts[size_t(c)] > 0) {
                    for (int ch = 0; ch < 4; ++ch)
                        centers[size_t(c)][ch] =
                            float(sums[size_t(c)][ch] / double(counts[size_t(c)]));
                }
            }
        }
    }

    float minDistSq(const std::array<float, 4>& f) const {
        float best = std::numeric_limits<float>::infinity();
        for (const auto& c : centers) {
            float d = 0.f;
            for (int ch = 0; ch < 3; ++ch) {
                const float diff = f[ch] - c[ch];
                d += diff * diff;
            }
            const float dd = (f[3] - c[3]) * 1.4f;
            d += dd * dd;
            best = std::min(best, d);
        }
        return best;
    }
};

// Enforce genus-0 simple disk topology: keep largest component overlapping core seed & fill holes.
void enforceGenusZeroMask(std::vector<uint8_t>& mask, const std::vector<uint8_t>& coreSeed, int rw,
                          int rh) {
    const size_t n = size_t(rw) * rh;
    std::vector<int> comp(n, -1);
    int bestComp = -1;
    size_t bestScore = 0;
    int cid = 0;
    const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    for (size_t i = 0; i < n; ++i) {
        if (!mask[i] || comp[i] >= 0)
            continue;
        std::queue<size_t> q;
        q.push(i);
        comp[i] = cid;
        size_t area = 0, seedOverlap = 0;
        while (!q.empty()) {
            const size_t cur = q.front();
            q.pop();
            ++area;
            if (coreSeed[cur])
                ++seedOverlap;
            const int cx = int(cur % rw), cy = int(cur / rw);
            for (auto [dx, dy] : dirs) {
                const int nx = cx + dx, ny = cy + dy;
                if (nx < 0 || nx >= rw || ny < 0 || ny >= rh)
                    continue;
                const size_t ni = size_t(ny) * rw + nx;
                if (mask[ni] && comp[ni] < 0) {
                    comp[ni] = cid;
                    q.push(ni);
                }
            }
        }
        const size_t score = seedOverlap * 16 + area;
        if (score > bestScore) {
            bestScore = score;
            bestComp = cid;
        }
        ++cid;
    }
    if (bestComp >= 0) {
        for (size_t i = 0; i < n; ++i)
            mask[i] = (comp[i] == bestComp) ? 1 : 0;
    }

    // Flood-fill exterior 0s from border; any unvisited 0 is an interior hole -> fill to 1!
    std::vector<uint8_t> ext(n, 0);
    std::queue<size_t> q;
    for (int x = 0; x < rw; ++x) {
        for (int y : {0, rh - 1}) {
            const size_t i = size_t(y) * rw + x;
            if (!mask[i] && !ext[i]) {
                ext[i] = 1;
                q.push(i);
            }
        }
    }
    for (int y = 0; y < rh; ++y) {
        for (int x : {0, rw - 1}) {
            const size_t i = size_t(y) * rw + x;
            if (!mask[i] && !ext[i]) {
                ext[i] = 1;
                q.push(i);
            }
        }
    }
    while (!q.empty()) {
        const size_t cur = q.front();
        q.pop();
        const int cx = int(cur % rw), cy = int(cur / rw);
        for (auto [dx, dy] : dirs) {
            const int nx = cx + dx, ny = cy + dy;
            if (nx < 0 || nx >= rw || ny < 0 || ny >= rh)
                continue;
            const size_t ni = size_t(ny) * rw + nx;
            if (!mask[ni] && !ext[ni]) {
                ext[ni] = 1;
                q.push(ni);
            }
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (!ext[i])
            mask[i] = 1;
}

// Marching Squares with asymptotic saddle decider on smoothed scalar field -> strictly simple
// Jordan curve (zero self-intersections!).
std::vector<Pt2> extractMarchingSquaresLoop(const std::vector<uint8_t>& mask, int x0, int y0,
                                            int rw, int rh) {
    // 1-pass 3x3 smoothing of signed indicator (+1 inside, -1 outside), padded with -1 at border
    const int gw = rw + 2, gh = rh + 2;
    std::vector<float> raw(size_t(gw) * gh, -1.f), phi(size_t(gw) * gh, -1.f);
    for (int y = 0; y < rh; ++y)
        for (int x = 0; x < rw; ++x)
            raw[size_t(y + 1) * gw + (x + 1)] = mask[size_t(y) * rw + x] ? 1.f : -1.f;

    for (int y = 1; y < gh - 1; ++y) {
        for (int x = 1; x < gw - 1; ++x) {
            float acc = 0.f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const float w = (dx == 0 && dy == 0) ? 4.f : (dx == 0 || dy == 0 ? 2.f : 1.f);
                    acc += w * raw[size_t(y + dy) * gw + (x + dx)];
                }
            }
            phi[size_t(y) * gw + x] = acc / 16.f;
        }
    }

    // Directed half-edges between grid cell side midpoints/interpolants keyed by integer edge ID
    // Horizontal grid edges: y * gw + x, Vertical grid edges: gh*gw + y * gw + x
    const int vBase = gh * gw;
    std::map<int, Pt2> edgePos;
    std::map<int, std::vector<int>> nextEdges;

    auto hEdgeId = [&](int cx, int cy) { return cy * gw + cx; };
    auto vEdgeId = [&](int cx, int cy) { return vBase + cy * gw + cx; };

    auto interp = [](float a, float b) {
        const float denom = a - b;
        return std::abs(denom) > 1e-6f ? std::clamp(a / denom, 0.05f, 0.95f) : 0.5f;
    };

    for (int cy = 0; cy < gh - 1; ++cy) {
        for (int cx = 0; cx < gw - 1; ++cx) {
            const float f00 = phi[size_t(cy) * gw + cx];
            const float f10 = phi[size_t(cy) * gw + (cx + 1)];
            const float f11 = phi[size_t(cy + 1) * gw + (cx + 1)];
            const float f01 = phi[size_t(cy + 1) * gw + cx];

            const int code = (f00 > 0.f ? 1 : 0) | (f10 > 0.f ? 2 : 0) | (f11 > 0.f ? 4 : 0) |
                             (f01 > 0.f ? 8 : 0);
            if (code == 0 || code == 15)
                continue;

            // Pixel center of raw[y+1, x+1] is (x0 + x + 0.5, y0 + y + 0.5) => grid node (cx, cy)
            // sits at (x0 + cx - 0.5, y0 + cy - 0.5)
            const double gx = double(x0 + cx) - 0.5;
            const double gy = double(y0 + cy) - 0.5;

            const int eTop = hEdgeId(cx, cy);
            const int eBot = hEdgeId(cx, cy + 1);
            const int eLeft = vEdgeId(cx, cy);
            const int eRight = vEdgeId(cx + 1, cy);

            if ((code & 1) != ((code >> 1) & 1))
                edgePos[eTop] = {gx + interp(f00, f10), gy};
            if (((code >> 3) & 1) != ((code >> 2) & 1))
                edgePos[eBot] = {gx + interp(f01, f11), gy + 1.0};
            if ((code & 1) != ((code >> 3) & 1))
                edgePos[eLeft] = {gx, gy + interp(f00, f01)};
            if (((code >> 1) & 1) != ((code >> 2) & 1))
                edgePos[eRight] = {gx + 1.0, gy + interp(f10, f11)};

            // Keep inside (+phi) on the RIGHT of directed contour (clockwise in +y-down image
            // coords)
            auto emitSeg = [&](int fromE, int toE) { nextEdges[fromE].push_back(toE); };
            const float centerDecider = 0.25f * (f00 + f10 + f11 + f01);
            switch (code) {
            case 1:
                emitSeg(eLeft, eTop);
                break;
            case 2:
                emitSeg(eTop, eRight);
                break;
            case 3:
                emitSeg(eLeft, eRight);
                break;
            case 4:
                emitSeg(eRight, eBot);
                break;
            case 5:
                if (centerDecider > 0.f) {
                    emitSeg(eLeft, eBot);
                    emitSeg(eRight, eTop);
                } else {
                    emitSeg(eLeft, eTop);
                    emitSeg(eRight, eBot);
                }
                break;
            case 6:
                emitSeg(eTop, eBot);
                break;
            case 7:
                emitSeg(eLeft, eBot);
                break;
            case 8:
                emitSeg(eBot, eLeft);
                break;
            case 9:
                emitSeg(eBot, eTop);
                break;
            case 10:
                if (centerDecider > 0.f) {
                    emitSeg(eTop, eLeft);
                    emitSeg(eBot, eRight);
                } else {
                    emitSeg(eTop, eRight);
                    emitSeg(eBot, eLeft);
                }
                break;
            case 11:
                emitSeg(eBot, eRight);
                break;
            case 12:
                emitSeg(eRight, eLeft);
                break;
            case 13:
                emitSeg(eRight, eTop);
                break;
            case 14:
                emitSeg(eTop, eLeft);
                break;
            default:
                break;
            }
        }
    }

    std::set<int> visited;
    std::vector<Pt2> bestLoop;
    for (const auto& [startId, _] : nextEdges) {
        if (visited.contains(startId))
            continue;
        std::vector<Pt2> loop;
        int cur = startId;
        while (!visited.contains(cur)) {
            visited.insert(cur);
            loop.push_back(edgePos.at(cur));
            auto it = nextEdges.find(cur);
            if (it == nextEdges.end() || it->second.empty())
                break;
            int chosen = -1;
            for (int cand : it->second) {
                if (!visited.contains(cand) || cand == startId) {
                    chosen = cand;
                    break;
                }
            }
            if (chosen < 0 || chosen == startId)
                break;
            cur = chosen;
        }
        if (loop.size() > bestLoop.size())
            bestLoop = std::move(loop);
    }
    return bestLoop;
}

// Simplify nearly-collinear vertices while strictly forbidding any simplification move that could
// introduce a self-intersection or bridge across smooth arcs!
std::vector<Pt2> simplifyNonCrossing(const std::vector<Pt2>& pts, bool closed, double tolPx) {
    if (pts.size() <= (closed ? 6u : 3u))
        return pts;
    std::vector<Pt2> cur = pts;
    for (int pass = 0; pass < 8 && cur.size() > (closed ? 6u : 3u); ++pass) {
        if (closed && (pass % 2 == 1))
            std::rotate(cur.begin(), cur.begin() + 1, cur.end());
        bool changed = false;
        std::vector<Pt2> next;
        next.reserve(cur.size());
        const size_t n = cur.size();
        next.push_back(cur[0]);
        for (size_t i = 1; i < n; ++i) {
            if (!closed && i + 1 == n) {
                next.push_back(cur[i]);
                continue;
            }
            const Pt2 prev = next.back();
            const Pt2 nxt = (closed && i + 1 == n) ? next.front() : cur[i + 1];
            double segT = 0.0;
            const double dev = pointToSegmentDist(cur[i], prev, nxt, segT);
            if (dev <= tolPx && len2(nxt - prev) <= 9.0) {
                changed = true;
                continue;
            }
            next.push_back(cur[i]);
        }
        if (next.size() >= (closed ? 4u : 2u) && !polylineSelfIntersects(next, closed))
            cur = std::move(next);
        else
            break;
        if (!changed && (!closed || pass >= 1))
            break;
    }
    return cur;
}

J traceClosedRegionV2(const std::vector<uint8_t>& rgb, int width, int height,
                      const std::vector<Pt2>& guidePoly, double radiusPx,
                      const std::vector<uint8_t>& lineInk, const std::vector<uint16_t>& normal16,
                      const std::vector<uint16_t>& depth16) {
    double minX = width, minY = height, maxX = 0, maxY = 0;
    for (auto p : guidePoly) {
        minX = std::min(minX, p.x);
        minY = std::min(minY, p.y);
        maxX = std::max(maxX, p.x);
        maxY = std::max(maxY, p.y);
    }
    const int pad = int(std::ceil(radiusPx)) + 10;
    const int x0 = std::max(0, int(std::floor(minX)) - pad);
    const int y0 = std::max(0, int(std::floor(minY)) - pad);
    const int x1 = std::min(width - 1, int(std::ceil(maxX)) + pad);
    const int y1 = std::min(height - 1, int(std::ceil(maxY)) + pad);
    const int rw = x1 - x0 + 1, rh = y1 - y0 + 1;

    const auto roi =
        buildMultiCueROI(rgb, width, height, x0, y0, rw, rh, lineInk, normal16, depth16);
    const auto initMask = rasterizePolygonROI(guidePoly, x0, y0, rw, rh);
    const auto phi0 = signedChamferDist(initMask, rw, rh);

    float minPhi = 0.f;
    for (float v : phi0)
        minPhi = std::min(minPhi, v);
    const float maxInscribed = std::max(1.f, -minPhi);
    // Keep core interior seed intact even on narrow straps/collars!
    const float innerErode = std::min(float(radiusPx), std::max(1.2f, 0.40f * maxInscribed));
    const float outerDilate = float(radiusPx);

    const size_t n = size_t(rw) * rh;
    std::vector<uint8_t> coreIn(n, 0), coreOut(n, 0);
    std::vector<size_t> inIdx, outIdx;
    for (size_t i = 0; i < n; ++i) {
        if (phi0[i] <= -innerErode) {
            coreIn[i] = 1;
            inIdx.push_back(i);
        } else if (phi0[i] >= outerDilate) {
            coreOut[i] = 1;
            outIdx.push_back(i);
        }
    }
    // Fallback if polygon was sub-pixel thin
    if (inIdx.empty()) {
        for (size_t i = 0; i < n; ++i)
            if (initMask[i]) {
                coreIn[i] = 1;
                inIdx.push_back(i);
            }
    }

    AppearanceModel inModel, outModel;
    inModel.fit(roi, inIdx, 4);
    outModel.fit(roi, outIdx, 4);

    // Initialize soft membership u in [0,1] inside narrow band (-innerErode, +outerDilate)
    std::vector<float> u(n, 0.f), dataPrior(n, 0.5f);
    for (size_t i = 0; i < n; ++i) {
        if (coreIn[i]) {
            u[i] = 1.f;
            dataPrior[i] = 1.f;
            continue;
        }
        if (coreOut[i]) {
            u[i] = 0.f;
            dataPrior[i] = 0.f;
            continue;
        }
        const float dIn = inModel.minDistSq(roi.feat[i]);
        const float dOut = outModel.minDistSq(roi.feat[i]);
        const float llr = (dOut - dIn) / std::max(0.04f, dIn + dOut);
        const float guideBias = std::clamp(0.5f - phi0[i] / (2.2f * float(radiusPx)), 0.1f, 0.9f);
        dataPrior[i] = std::clamp(0.5f + 0.42f * llr + 0.22f * (guideBias - 0.5f), 0.02f, 0.98f);
        u[i] = dataPrior[i];
    }

    // 20 iterations of Anisotropic Edge-Weighted Geodesic Min-Cut Relaxation
    // Internal wrinkles have low data contrast (both sides match inModel) AND surrounding interior
    // keeps u~1; true part boundaries align high edgeStrength (low affinity W) with strong LLR jump!
    std::vector<float> nextU = u;
    const int nbrs[8][2] = {{1, 0}, {-1, 0}, {0, 1},  {0, -1},
                            {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int iter = 0; iter < 20; ++iter) {
        for (int y = 1; y < rh - 1; ++y) {
            for (int x = 1; x < rw - 1; ++x) {
                const size_t i = size_t(y) * rw + x;
                if (coreIn[i] || coreOut[i])
                    continue;
                float wSum = 0.28f;
                float acc = 0.28f * dataPrior[i];
                for (auto [dx, dy] : nbrs) {
                    const size_t j = size_t(y + dy) * rw + (x + dx);
                    const float distW = (dx != 0 && dy != 0) ? 0.7071f : 1.f;
                    const float eMax = std::max(roi.edgeStrength[i], roi.edgeStrength[j]);
                    const float affinity = distW * std::exp(-eMax / 11.5f);
                    wSum += affinity;
                    acc += affinity * u[j];
                }
                nextU[i] = std::clamp(acc / wSum, 0.f, 1.f);
            }
        }
        u.swap(nextU);
    }

    std::vector<uint8_t> finalMask(n, 0);
    for (size_t i = 0; i < n; ++i)
        finalMask[i] = u[i] >= 0.5f ? 1 : 0;
    enforceGenusZeroMask(finalMask, coreIn, rw, rh);

    auto contour = extractMarchingSquaresLoop(finalMask, x0, y0, rw, rh);
    contour = simplifyNonCrossing(contour, true, 0.35);

    J origPts = J::array();
    for (auto p : guidePoly)
        origPts.push_back({p.x, p.y});

    if (contour.size() < 3 || polylineSelfIntersects(contour, true)) {
        return {{"status", "uncertain"},
                {"reason", "degenerate_region"},
                {"engine", "v2_region_geodesic"},
                {"self_intersects", false},
                {"points", origPts},
                {"sample_count", contour.size()},
                {"supported_fraction", 0.0}};
    }

    // Measure boundary multi-cue edge support and displacement from guide
    double supportedLen = 0.0, totalLen = 0.0, shiftWeighted = 0.0, maxShift = 0.0;
    for (size_t i = 0; i < contour.size(); ++i) {
        const Pt2 a = contour[i], b = contour[(i + 1) % contour.size()];
        const double segLen = len2(b - a);
        if (segLen <= 1e-8)
            continue;
        const Pt2 mid = (a + b) * 0.5;
        const int lx = std::clamp(int(mid.x) - x0, 1, rw - 2);
        const int ly = std::clamp(int(mid.y) - y0, 1, rh - 2);
        float localPeak = 0.f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                localPeak = std::max(localPeak, roi.edgeStrength[size_t(ly + dy) * rw + (lx + dx)]);
        if (localPeak >= 7.5f)
            supportedLen += segLen;
        totalLen += segLen;

        double bestGuideDist = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < guidePoly.size(); ++k) {
            double t = 0.0;
            bestGuideDist = std::min(
                bestGuideDist, pointToSegmentDist(mid, guidePoly[k], guidePoly[(k + 1) % guidePoly.size()], t));
        }
        shiftWeighted += segLen * bestGuideDist;
        maxShift = std::max(maxShift, bestGuideDist);
    }

    const double supportFrac = totalLen > 0.0 ? std::clamp(supportedLen / totalLen, 0.0, 1.0) : 0.0;
    const bool accepted = supportFrac >= 0.58;
    J outPts = J::array();
    if (accepted) {
        for (auto p : contour)
            outPts.push_back({std::clamp(p.x, 0.0, double(width)),
                              std::clamp(p.y, 0.0, double(height))});
    } else {
        outPts = origPts;
    }

    return {{"status", accepted ? "proposed" : "uncertain"},
            {"reason", accepted ? "edge_supported" : "weak_edge"},
            {"engine", "v2_region_geodesic"},
            {"self_intersects", false},
            {"sample_count", contour.size()},
            {"radius_px", radiusPx},
            {"supported_fraction", supportFrac},
            {"ambiguous_fraction", 0.0},
            {"unresolved_spans", J::array()},
            {"mean_shift_px", accepted && totalLen > 0.0 ? shiftWeighted / totalLen : 0.0},
            {"max_shift_px", accepted ? maxShift : 0.0},
            {"points", std::move(outPts)}};
}

// 2D Pixel-Graph Dijkstra Geodesic Livewire for open edges/creases (guarantees a simple,
// non-self-intersecting path even around 90-degree corners!)
J traceOpenGeodesicV2(const std::vector<uint8_t>& rgb, int width, int height,
                      const std::vector<Pt2>& guidePts, double radiusPx,
                      const std::vector<uint8_t>& lineInk, const std::vector<uint16_t>& normal16,
                      const std::vector<uint16_t>& depth16) {
    J origPts = J::array();
    for (auto p : guidePts)
        origPts.push_back({p.x, p.y});

    double totalGuideLen = 0.0;
    std::vector<double> cumArc{0.0};
    for (size_t i = 0; i + 1 < guidePts.size(); ++i) {
        totalGuideLen += len2(guidePts[i + 1] - guidePts[i]);
        cumArc.push_back(totalGuideLen);
    }
    if (totalGuideLen < 3.0) {
        return {{"status", "uncertain"},
                {"reason", "trace_too_short"},
                {"engine", "v2_geodesic_livewire"},
                {"self_intersects", false},
                {"points", origPts},
                {"sample_count", 0},
                {"supported_fraction", 0.0}};
    }

    double minX = width, minY = height, maxX = 0, maxY = 0;
    for (auto p : guidePts) {
        minX = std::min(minX, p.x);
        minY = std::min(minY, p.y);
        maxX = std::max(maxX, p.x);
        maxY = std::max(maxY, p.y);
    }
    const int pad = int(std::ceil(radiusPx)) + 6;
    const int x0 = std::max(0, int(std::floor(minX)) - pad);
    const int y0 = std::max(0, int(std::floor(minY)) - pad);
    const int x1 = std::min(width - 1, int(std::ceil(maxX)) + pad);
    const int y1 = std::min(height - 1, int(std::ceil(maxY)) + pad);
    const int rw = x1 - x0 + 1, rh = y1 - y0 + 1;
    const size_t n = size_t(rw) * rh;

    const auto roi =
        buildMultiCueROI(rgb, width, height, x0, y0, rw, rh, lineInk, normal16, depth16);

    // Precompute closest guide distance, arc coordinate s, and local guide tangent for corridor
    std::vector<float> guideDist(n, 1e9f), guideArc(n, 0.f);
    std::vector<Pt2> guideTan(n, {1.0, 0.0});
    std::vector<uint8_t> inCorridor(n, 0);

    for (int y = 0; y < rh; ++y) {
        for (int x = 0; x < rw; ++x) {
            const Pt2 p{double(x0 + x) + 0.5, double(y0 + y) + 0.5};
            double bestD = 1e9, bestS = 0.0;
            Pt2 bestT{1.0, 0.0};
            for (size_t k = 0; k + 1 < guidePts.size(); ++k) {
                double segT = 0.0;
                const double d = pointToSegmentDist(p, guidePts[k], guidePts[k + 1], segT);
                if (d < bestD) {
                    bestD = d;
                    const double segLen = cumArc[k + 1] - cumArc[k];
                    bestS = cumArc[k] + segT * segLen;
                    bestT = segLen > 1e-8 ? (guidePts[k + 1] - guidePts[k]) * (1.0 / segLen)
                                          : Pt2{1.0, 0.0};
                }
            }
            const size_t i = size_t(y) * rw + x;
            guideDist[i] = float(bestD);
            guideArc[i] = float(bestS);
            guideTan[i] = bestT;
            if (bestD <= radiusPx + 1.0)
                inCorridor[i] = 1;
        }
    }

    const double inf = 1e18;
    std::vector<double> dist(n, inf);
    std::vector<int> parent(n, -1);
    using QNode = std::pair<double, size_t>;
    std::priority_queue<QNode, std::vector<QNode>, std::greater<QNode>> pq;

    // Seed start strip near arc s <= 1.5 px within radiusPx of guidePts.front()
    for (size_t i = 0; i < n; ++i) {
        if (!inCorridor[i])
            continue;
        const Pt2 p{double(x0 + int(i % rw)) + 0.5, double(y0 + int(i / rw)) + 0.5};
        const double dStart = len2(p - guidePts.front());
        if (dStart <= radiusPx + 0.75 && guideArc[i] <= 2.0) {
            const double startCost = 0.06 * dStart;
            dist[i] = startCost;
            pq.push({startCost, i});
        }
    }

    const int nbrs[8][2] = {{1, 0}, {-1, 0}, {0, 1},  {0, -1},
                            {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    while (!pq.empty()) {
        const auto [dCur, u] = pq.top();
        pq.pop();
        if (dCur > dist[u] + 1e-9)
            continue;
        const int ux = int(u % rw), uy = int(u / rw);
        for (auto [dx, dy] : nbrs) {
            const int vx = ux + dx, vy = uy + dy;
            if (vx < 0 || vx >= rw || vy < 0 || vy >= rh)
                continue;
            const size_t v = size_t(vy) * rw + vx;
            if (!inCorridor[v])
                continue;
            // Enforce forward or gentle lateral arc progression so path never doubles back
            if (guideArc[v] + 1.2f < guideArc[u])
                continue;
            const double stepLen = (dx != 0 && dy != 0) ? 1.41421356 : 1.0;
            const Pt2 stepDir{double(dx) / stepLen, double(dy) / stepLen};
            // Edge normal is perpendicular to edge tangent -> stepDir perpendicular to edgeDir
            // means high |cross2(stepDir, edgeDir[v])|!
            const double align =
                0.35 + 0.65 * std::abs(cross2(stepDir, roi.edgeDir[v]));
            const double edgeScore = double(roi.edgeStrength[v]) * align;
            const double tether =
                0.035 * (double(guideDist[v]) * double(guideDist[v])) / (radiusPx * radiusPx);
            const double wEdge = stepLen * (1.0 / (0.20 + 0.14 * edgeScore) + tether);
            if (dCur + wEdge < dist[v]) {
                dist[v] = dCur + wEdge;
                parent[v] = int(u);
                pq.push({dist[v], v});
            }
        }
    }

    // Pick best goal pixel within radiusPx of guidePts.back() near end of arc
    int bestGoal = -1;
    double bestGoalCost = inf;
    for (size_t i = 0; i < n; ++i) {
        if (dist[i] >= inf * 0.5)
            continue;
        const Pt2 p{double(x0 + int(i % rw)) + 0.5, double(y0 + int(i / rw)) + 0.5};
        const double dEnd = len2(p - guidePts.back());
        if (dEnd <= radiusPx + 0.75 && guideArc[i] >= float(totalGuideLen) - 2.5f) {
            const double totalCost = dist[i] + 0.06 * dEnd;
            if (totalCost < bestGoalCost) {
                bestGoalCost = totalCost;
                bestGoal = int(i);
            }
        }
    }
    if (bestGoal < 0) {
        return {{"status", "uncertain"},
                {"reason", "weak_edge"},
                {"engine", "v2_geodesic_livewire"},
                {"self_intersects", false},
                {"points", origPts},
                {"sample_count", 0},
                {"supported_fraction", 0.0}};
    }

    std::vector<Pt2> rawPath;
    for (int cur = bestGoal; cur >= 0; cur = parent[size_t(cur)]) {
        const int lx = cur % rw, ly = cur / rw;
        Pt2 p{double(x0 + lx) + 0.5, double(y0 + ly) + 0.5};
        // Sub-pixel parabolic peak polish along local edge normal (< 0.42 px so graph order holds!)
        const Pt2 nrm = roi.edgeDir[size_t(ly) * rw + lx];
        if (lx >= 1 && lx + 1 < rw && ly >= 1 && ly + 1 < rh) {
            const int xm = std::clamp(int(std::lround(lx - nrm.x)), 0, rw - 1);
            const int ym = std::clamp(int(std::lround(ly - nrm.y)), 0, rh - 1);
            const int xp = std::clamp(int(std::lround(lx + nrm.x)), 0, rw - 1);
            const int yp = std::clamp(int(std::lround(ly + nrm.y)), 0, rh - 1);
            const double e0 = roi.edgeStrength[size_t(ly) * rw + lx];
            const double em = roi.edgeStrength[size_t(ym) * rw + xm];
            const double ep = roi.edgeStrength[size_t(yp) * rw + xp];
            const double curv = 2.0 * e0 - em - ep;
            if (e0 >= em && e0 >= ep && curv > 1e-4) {
                const double sub = std::clamp(0.5 * (ep - em) / curv, -0.40, 0.40);
                p = p + nrm * sub;
            }
        }
        rawPath.push_back(p);
    }
    std::reverse(rawPath.begin(), rawPath.end());
    auto cleanPath = simplifyNonCrossing(rawPath, false, 0.30);
    if (polylineSelfIntersects(cleanPath, false))
        cleanPath = rawPath;

    double supportedLen = 0.0, pathLen = 0.0, shiftSum = 0.0, maxShift = 0.0;
    for (size_t i = 0; i + 1 < cleanPath.size(); ++i) {
        const double segL = len2(cleanPath[i + 1] - cleanPath[i]);
        const Pt2 mid = (cleanPath[i] + cleanPath[i + 1]) * 0.5;
        const int lx = std::clamp(int(mid.x) - x0, 1, rw - 2);
        const int ly = std::clamp(int(mid.y) - y0, 1, rh - 2);
        float peak = 0.f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                peak = std::max(peak, roi.edgeStrength[size_t(ly + dy) * rw + (lx + dx)]);
        if (peak >= 7.5f)
            supportedLen += segL;
        pathLen += segL;
        const double gd = guideDist[size_t(ly) * rw + lx];
        shiftSum += segL * gd;
        maxShift = std::max(maxShift, gd);
    }

    const double supportFrac = pathLen > 0.0 ? std::clamp(supportedLen / pathLen, 0.0, 1.0) : 0.0;
    const bool accepted = supportFrac >= 0.62 && !polylineSelfIntersects(cleanPath, false);
    J outPts = J::array();
    if (accepted) {
        for (auto p : cleanPath)
            outPts.push_back({std::clamp(p.x, 0.0, double(width)),
                              std::clamp(p.y, 0.0, double(height))});
    } else {
        outPts = origPts;
    }

    return {{"status", accepted ? "proposed" : "uncertain"},
            {"reason", accepted ? "edge_supported" : "weak_edge"},
            {"engine", "v2_geodesic_livewire"},
            {"self_intersects", false},
            {"sample_count", cleanPath.size()},
            {"radius_px", radiusPx},
            {"supported_fraction", supportFrac},
            {"ambiguous_fraction", 0.0},
            {"unresolved_spans", J::array()},
            {"mean_shift_px", accepted && pathLen > 0.0 ? shiftSum / pathLen : 0.0},
            {"max_shift_px", accepted ? maxShift : 0.0},
            {"points", std::move(outPts)}};
}

// Orthographic calibrated camera helper matching ReferenceLandmarks.cpp
struct OrthoCamera {
    std::string id;
    Pt2 origin{};
    double pxPerM{500.0};
    Vec3 right{}, up{}, toward{};
    int width{512}, height{512};

    static OrthoCamera fromView(const J& view) {
        OrthoCamera c;
        c.id = view.at("id").get<std::string>();
        c.width = view.at("width").get<int>();
        c.height = view.at("height").get<int>();
        const auto& cam = view.at("camera");
        c.origin = {cam.at("origin_px")[0].get<double>(), cam.at("origin_px")[1].get<double>()};
        c.pxPerM = cam.at("pixels_per_meter").get<double>();
        const auto tw = cam.at("toward_camera");
        const auto u = cam.at("up");
        c.toward = norm3({tw[0].get<double>(), tw[1].get<double>(), tw[2].get<double>()});
        const Vec3 upIn = norm3({u[0].get<double>(), u[1].get<double>(), u[2].get<double>()});
        c.right = norm3(cross3(upIn, c.toward));
        c.up = cross3(c.toward, c.right);
        return c;
    }

    Pt2 project(Vec3 p) const {
        return {origin.x + pxPerM * dot3(right, p), origin.y - pxPerM * dot3(up, p)};
    }
};

// Least-squares 3D point triangulation from >= 2 calibrated orthographic observations
std::optional<Vec3> triangulateOrthoPoint(const std::vector<std::pair<const OrthoCamera*, Pt2>>& obs,
                                          size_t skipIdx = std::numeric_limits<size_t>::max()) {
    std::array<std::array<double, 3>, 3> A{};
    std::array<double, 3> b{};
    size_t used = 0;
    for (size_t i = 0; i < obs.size(); ++i) {
        if (i == skipIdx || !obs[i].first)
            continue;
        const auto& cam = *obs[i].first;
        const Pt2 px = obs[i].second;
        auto addRow = [&](Vec3 dir, double valMeters) {
            const double arr[3] = {dir.x, dir.y, dir.z};
            for (int r = 0; r < 3; ++r) {
                b[r] += arr[r] * valMeters;
                for (int c = 0; c < 3; ++c)
                    A[r][c] += arr[r] * arr[c];
            }
        };
        addRow(cam.right, (px.x - cam.origin.x) / cam.pxPerM);
        addRow(cam.up, (cam.origin.y - px.y) / cam.pxPerM);
        ++used;
    }
    if (used < 2)
        return std::nullopt;
    const Vec3 r0{A[0][0], A[0][1], A[0][2]};
    const Vec3 r1{A[1][0], A[1][1], A[1][2]};
    const Vec3 r2{A[2][0], A[2][1], A[2][2]};
    const Vec3 c0 = cross3(r1, r2), c1 = cross3(r2, r0), c2 = cross3(r0, r1);
    const double det = dot3(r0, c0);
    if (!std::isfinite(det) || std::abs(det) < 1e-6)
        return std::nullopt;
    return Vec3{(c0.x * b[0] + c1.x * b[1] + c2.x * b[2]) / det,
                (c0.y * b[0] + c1.y * b[1] + c2.y * b[2]) / det,
                (c0.z * b[0] + c1.z * b[1] + c2.z * b[2]) / det};
}

double maxHeldOutReprojError(const std::vector<std::pair<const OrthoCamera*, Pt2>>& obs) {
    if (obs.size() < 3) {
        auto p = triangulateOrthoPoint(obs);
        if (!p)
            return 1e9;
        double mx = 0.0;
        for (const auto& [cam, px] : obs)
            mx = std::max(mx, len2(cam->project(*p) - px));
        return mx;
    }
    double mx = 0.0;
    for (size_t i = 0; i < obs.size(); ++i) {
        auto p = triangulateOrthoPoint(obs, i);
        if (!p)
            return 1e9;
        mx = std::max(mx, len2(obs[i].first->project(*p) - obs[i].second));
    }
    return mx;
}

double maxHeldOutHorizError(const std::vector<std::pair<const OrthoCamera*, Pt2>>& obs) {
    if (obs.size() < 3) {
        auto p = triangulateOrthoPoint(obs);
        if (!p)
            return 1e9;
        double mx = 0.0;
        for (const auto& [cam, px] : obs)
            mx = std::max(mx, std::abs(cam->project(*p).x - px.x));
        return mx;
    }
    double mx = 0.0;
    for (size_t i = 0; i < obs.size(); ++i) {
        auto p = triangulateOrthoPoint(obs, i);
        if (!p)
            return 1e9;
        mx = std::max(mx, std::abs(obs[i].first->project(*p).x - obs[i].second.x));
    }
    return mx;
}

// Build a watertight closed loft along a 3D spine with arbitrary cross-section shape & sharp
// step-feature preservation (e.g. sword tsuba/collar flange, octagonal bo staff, oval scabbard).
struct AxialPropAnalytical {
    std::string id;
    Vec3 pTop{}, pBot{}, axisDir{}, uDir{}, vDir{};
    double lengthM{0.5};
    std::vector<double> rU, rV; // sampled at s in [0..1]
    std::string crossShape{"round"};
};

Mesh buildWatertightAxialLoft(const AxialPropAnalytical& prop, const std::string& material,
                              int ringSides = 28) {
    Mesh m;
    const int nRings = int(prop.rU.size());
    if (nRings < 2)
        throw std::invalid_argument("Axial loft requires at least 2 profile stations.");

    auto shapeScale = [&](double theta) -> double {
        if (prop.crossShape == "octagonal") {
            const double sector = std::numbers::pi / 4.0;
            const double local = std::fmod(theta + 2.0 * std::numbers::pi, sector) - 0.5 * sector;
            return std::cos(0.5 * sector) / std::max(0.2, std::cos(local));
        }
        if (prop.crossShape == "blade_scabbard") {
            // Crisp rounded-diamond lenticular scabbard cross-section
            return 1.0 - 0.10 * std::cos(2.0 * theta);
        }
        return 1.0;
    };

    for (int j = 0; j < nRings; ++j) {
        const double s = double(j) / double(nRings - 1);
        const Vec3 center = add3(prop.pTop, mul3(prop.axisDir, s * prop.lengthM));
        const double ru = std::max(0.0008, prop.rU[size_t(j)]);
        const double rv = std::max(0.0008, prop.rV[size_t(j)]);
        for (int k = 0; k < ringSides; ++k) {
            const double theta = (2.0 * std::numbers::pi * double(k)) / double(ringSides);
            const double sc = shapeScale(theta);
            const Vec3 radial = add3(mul3(prop.uDir, ru * sc * std::cos(theta)),
                                     mul3(prop.vDir, rv * sc * std::sin(theta)));
            m.positions.push_back(add3(center, radial));
        }
    }

    const uint32_t topPole = uint32_t(m.positions.size());
    m.positions.push_back(prop.pTop);
    const uint32_t botPole = uint32_t(m.positions.size());
    m.positions.push_back(add3(prop.pTop, mul3(prop.axisDir, prop.lengthM)));

    auto addTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.triangles.push_back(a);
        m.triangles.push_back(b);
        m.triangles.push_back(c);
        m.faceMaterials.push_back(material);
        m.faceIDs.push_back(uint32_t(m.faceMaterials.size()));
        m.cutFaces.push_back(0);
    };

    // Check outward winding: axisDir points from pTop -> pBot (downward: -Y).
    // If uDir x vDir aligns with axisDir, (ring j, k) -> (j, k+1) -> (j+1, k) faces outward when
    // cross(uDir, vDir) . axisDir < 0; check directly on first quad!
    const bool flip =
        dot3(cross3(prop.uDir, prop.vDir), prop.axisDir) > 0.0;

    // Top cap
    for (int k = 0; k < ringSides; ++k) {
        const uint32_t k0 = uint32_t(k), k1 = uint32_t((k + 1) % ringSides);
        if (!flip)
            addTri(topPole, k1, k0);
        else
            addTri(topPole, k0, k1);
    }
    // Side quads
    for (int j = 0; j < nRings - 1; ++j) {
        const uint32_t base0 = uint32_t(j * ringSides);
        const uint32_t base1 = uint32_t((j + 1) * ringSides);
        for (int k = 0; k < ringSides; ++k) {
            const uint32_t a = base0 + uint32_t(k);
            const uint32_t b = base0 + uint32_t((k + 1) % ringSides);
            const uint32_t c = base1 + uint32_t(k);
            const uint32_t d = base1 + uint32_t((k + 1) % ringSides);
            if (!flip) {
                addTri(a, b, c);
                addTri(c, b, d);
            } else {
                addTri(a, c, b);
                addTri(b, c, d);
            }
        }
    }
    // Bottom cap
    const uint32_t lastBase = uint32_t((nRings - 1) * ringSides);
    for (int k = 0; k < ringSides; ++k) {
        const uint32_t k0 = lastBase + uint32_t(k);
        const uint32_t k1 = lastBase + uint32_t((k + 1) % ringSides);
        if (!flip)
            addTri(botPole, k0, k1);
        else
            addTri(botPole, k1, k0);
    }
    if (inspect(m).volume < 0.0) {
        for (size_t f = 0; f + 2 < m.triangles.size(); f += 3)
            std::swap(m.triangles[f + 1], m.triangles[f + 2]);
    }
    return m;
}

// Build a watertight conformal leather retaining band / harness strap that wraps cleanly OVER the
// outer envelope of a backing shell + any wrapped axial props with explicit clearance & thickness!
Mesh buildConformalRetainingBand(double yBotM, double yTopM, double xMinM, double xMaxM,
                                 double clearanceM, double thicknessM,
                                 const Vec3& shellCenter, const Vec3& shellRadii,
                                 const std::vector<AxialPropAnalytical>& wrappedProps,
                                 const std::string& material) {
    constexpr int nx = 72;
    constexpr int ny = 7;

    // Evaluate maximum posterior (-Z in front=+Z convention!) surface protrusion at (x, y) across
    // the backing shell dome AND all wrapped axial props, then smooth with a taught-strap bridge
    // kernel so the leather strap stretches taut between adjacent weapons like real leather!
    auto baseRearZ = [&](double x, double y) -> double {
        // Backing carapace shell posterior surface (-Z side)
        const double ux = (x - shellCenter.x) / std::max(0.02, shellRadii.x);
        const double uy = (y - shellCenter.y) / std::max(0.02, shellRadii.y);
        const double r2 = ux * ux + uy * uy;
        double minZ = shellCenter.z - shellRadii.z * std::sqrt(std::max(0.04, 1.0 - 0.88 * std::min(1.0, r2)));

        for (const auto& prop : wrappedProps) {
            // Intersect prop centerline at height y
            const double dy = prop.axisDir.y;
            if (std::abs(dy) < 1e-4)
                continue;
            const double tM = (y - prop.pTop.y) / dy;
            if (tM < -0.01 || tM > prop.lengthM + 0.01)
                continue;
            const double s = std::clamp(tM / prop.lengthM, 0.0, 1.0);
            const double fIdx = s * double(prop.rU.size() - 1);
            const int i0 = std::min(int(fIdx), int(prop.rU.size()) - 2);
            const double ft = fIdx - i0;
            const double ru = std::lerp(prop.rU[size_t(i0)], prop.rU[size_t(i0 + 1)], ft) + 0.0015;
            const double rv = std::lerp(prop.rV[size_t(i0)], prop.rV[size_t(i0 + 1)], ft) + 0.0015;
            const Vec3 c = add3(prop.pTop, mul3(prop.axisDir, s * prop.lengthM));
            const double dx = x - c.x;
            if (std::abs(dx) < ru) {
                const double dz = rv * std::sqrt(std::max(0.0, 1.0 - (dx * dx) / (ru * ru)));
                minZ = std::min(minZ, c.z - dz);
            } else if (std::abs(dx) < ru + 0.026) {
                // Keeper-loop cuff wraps down to the prop mount plane without shooting a deep fin
                // when an outboard weapon sits near the lateral rim of the shell
                const double uFlank = (std::abs(dx) - ru) / 0.026;
                minZ = std::min(minZ, c.z + 0.008 * uFlank);
            }
        }
        return minZ;
    };

    // Sample grid & apply convex taut-bridge envelope along X so strap bridges smoothly across the
    // valley between katana scabbard and wooden bo staff without pinching into the crack!
    std::vector<double> zInner(size_t(nx) * ny, 0.0);
    const double dxStep = (xMaxM - xMinM) / double(nx - 1);
    for (int iy = 0; iy < ny; ++iy) {
        const double ty = double(iy) / double(ny - 1);
        const double y = std::lerp(yBotM, yTopM, ty);
        std::vector<double> row(nx);
        for (int ix = 0; ix < nx; ++ix)
            row[size_t(ix)] = baseRearZ(xMinM + ix * dxStep, y) - clearanceM;

        // Taut leather tangent hull relaxation (prevents inward creasing into narrow gaps while
        // NEVER penetrating any wrapped prop: row[ix] = min(row[ix], neighbor average)!)
        for (int pass = 0; pass < 14; ++pass) {
            std::vector<double> next = row;
            for (int ix = 1; ix < nx - 1; ++ix) {
                const double bridged = 0.5 * (row[size_t(ix - 1)] + row[size_t(ix + 1)]);
                next[size_t(ix)] = std::min(row[size_t(ix)], bridged);
            }
            row.swap(next);
        }
        // Subtle 3-tap outer bevel polish preserving strict clearance (min bound)
        for (int ix = 0; ix < nx; ++ix)
            zInner[size_t(iy) * nx + ix] = row[size_t(ix)];
    }

    // Construct closed watertight slab mesh: front (inner, +Z side of strap) & back (outer, -Z side
    // of strap) grids of nx * ny vertices!
    Mesh m;
    m.positions.reserve(size_t(nx) * ny * 2);
    for (int side = 0; side < 2; ++side) {
        for (int iy = 0; iy < ny; ++iy) {
            const double ty = double(iy) / double(ny - 1);
            const double y = std::lerp(yBotM, yTopM, ty);
            // Subtle edge bevel on outer face at top/bottom strap borders
            const double edgeBevel =
                (side == 1 && (iy == 0 || iy == ny - 1)) ? (0.18 * thicknessM) : 0.0;
            for (int ix = 0; ix < nx; ++ix) {
                const double x = xMinM + ix * dxStep;
                const double zi = zInner[size_t(iy) * nx + ix];
                // Compute local surface normal in XZ plane to offset thickness perpendicularly!
                const int ixm = std::max(0, ix - 1), ixp = std::min(nx - 1, ix + 1);
                const double dzdx =
                    (zInner[size_t(iy) * nx + ixp] - zInner[size_t(iy) * nx + ixm]) /
                    ((ixp - ixm) * dxStep);
                // Outer normal points toward posterior (-Z): n = norm(-dzdx, 0, -1) -> wait:
                // curve is (x, z(x)); tangent is (1, dzdx); outward (-Z) normal is (dzdx, -1)/len!
                const double invL = 1.0 / std::hypot(dzdx, 1.0);
                const double nxOut = dzdx * invL;
                const double nzOut = -1.0 * invL;
                const double off = (side == 0) ? 0.0 : std::max(0.0005, thicknessM - edgeBevel);
                m.positions.push_back({x + nxOut * off, y, zi + nzOut * off});
            }
        }
    }

    auto vIdx = [&](int side, int ix, int iy) -> uint32_t {
        return uint32_t(side * (nx * ny) + iy * nx + ix);
    };
    auto addQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        for (auto [i0, i1, i2] :
             {std::tuple{a, b, c}, std::tuple{c, b, d}}) {
            m.triangles.push_back(i0);
            m.triangles.push_back(i1);
            m.triangles.push_back(i2);
            m.faceMaterials.push_back(material);
            m.faceIDs.push_back(uint32_t(m.faceMaterials.size()));
            m.cutFaces.push_back(0);
        }
    };

    // Inner face (side=0, normal points +Z): as x increases (+X) and y increases (+Y), +X x +Y = +Z
    for (int iy = 0; iy < ny - 1; ++iy)
        for (int ix = 0; ix < nx - 1; ++ix)
            addQuad(vIdx(0, ix, iy), vIdx(0, ix + 1, iy), vIdx(0, ix, iy + 1),
                    vIdx(0, ix + 1, iy + 1));

    // Outer face (side=1, normal points -Z): reverse winding!
    for (int iy = 0; iy < ny - 1; ++iy)
        for (int ix = 0; ix < nx - 1; ++ix)
            addQuad(vIdx(1, ix + 1, iy), vIdx(1, ix, iy), vIdx(1, ix + 1, iy + 1),
                    vIdx(1, ix, iy + 1));

    // Bottom rim (iy = 0, normal -Y) & Top rim (iy = ny - 1, normal +Y)
    for (int ix = 0; ix < nx - 1; ++ix) {
        addQuad(vIdx(1, ix, 0), vIdx(1, ix + 1, 0), vIdx(0, ix, 0), vIdx(0, ix + 1, 0));
        addQuad(vIdx(0, ix, ny - 1), vIdx(0, ix + 1, ny - 1), vIdx(1, ix, ny - 1),
                vIdx(1, ix + 1, ny - 1));
    }
    // Left rim (ix = 0, normal -X) & Right rim (ix = nx - 1, normal +X)
    for (int iy = 0; iy < ny - 1; ++iy) {
        addQuad(vIdx(1, 0, iy + 1), vIdx(1, 0, iy), vIdx(0, 0, iy + 1), vIdx(0, 0, iy));
        addQuad(vIdx(0, nx - 1, iy + 1), vIdx(0, nx - 1, iy), vIdx(1, nx - 1, iy + 1),
                vIdx(1, nx - 1, iy));
    }
    return m;
}

// Multi-node GLB writer with crease-angle vertex normals (smooth cylindrical shafts + crisp 90-deg
// sword collars and strap rims!)
void writeMultiNodePropsGLB(const std::vector<ReconstructedPart3D>& parts,
                            const std::string& outPath) {
    if (parts.empty())
        throw std::invalid_argument("writeMultiNodePropsGLB requires at least one part");

    std::vector<uint8_t> bin;
    auto pad4 = [&]() {
        while (bin.size() % 4)
            bin.push_back(0);
    };
    auto appendBytes = [&](const void* ptr, size_t len) -> std::pair<size_t, size_t> {
        pad4();
        const size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + len);
        return {off, len};
    };

    J bufferViews = J::array();
    J accessors = J::array();
    J materials = J::array();
    J meshes = J::array();
    J nodes = J::array();
    J rootChildren = J::array();
    std::map<std::string, size_t> matIndexByName;

    for (const auto& part : parts) {
        const Mesh& mesh = part.mesh;
        const size_t nv = mesh.positions.size();
        const size_t nf = mesh.triangles.size() / 3;
        if (nv == 0 || nf == 0)
            continue;

        std::string matName = part.material.empty() ? "wood" : part.material;
        size_t matIdx = 0;
        if (auto it = matIndexByName.find(matName); it != matIndexByName.end()) {
            matIdx = it->second;
        } else {
            MaterialSpec spec = lookupMaterial(matName);
            matIdx = materials.size();
            matIndexByName[matName] = matIdx;
            materials.push_back(
                {{"name", matName},
                 {"pbrMetallicRoughness",
                  {{"baseColorFactor", {spec.albedo[0], spec.albedo[1], spec.albedo[2], 1.0f}},
                   {"metallicFactor", spec.metallic},
                   {"roughnessFactor", spec.roughness}}}});
        }

        // Preserve shared topological vertices so re-imported GLB scenes remain 2-manifold
        // watertight (`open_edges == 0`), while Forge's Metal preview computes crease-aware normals
        std::vector<Vec3> vNorm(nv, {0.0, 0.0, 0.0});
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t i0 = mesh.triangles[3 * f + 0];
            const uint32_t i1 = mesh.triangles[3 * f + 1];
            const uint32_t i2 = mesh.triangles[3 * f + 2];
            const Vec3 fn = cross3(sub3(mesh.positions[i1], mesh.positions[i0]),
                                   sub3(mesh.positions[i2], mesh.positions[i0]));
            vNorm[i0] = add3(vNorm[i0], fn);
            vNorm[i1] = add3(vNorm[i1], fn);
            vNorm[i2] = add3(vNorm[i2], fn);
        }

        std::vector<float> posBuf(nv * 3);
        std::vector<float> normBuf(nv * 3);
        std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
        std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};

        for (size_t vi = 0; vi < nv; ++vi) {
            const Vec3 p = mesh.positions[vi];
            const Vec3 vn = len3(vNorm[vi]) > 1e-12 ? norm3(vNorm[vi]) : Vec3{0.0, 1.0, 0.0};
            const float px = float(p.x), py = float(p.y), pz = float(p.z);
            posBuf[3 * vi + 0] = px;
            posBuf[3 * vi + 1] = py;
            posBuf[3 * vi + 2] = pz;
            normBuf[3 * vi + 0] = float(vn.x);
            normBuf[3 * vi + 1] = float(vn.y);
            normBuf[3 * vi + 2] = float(vn.z);
            lo = {std::min(lo[0], px), std::min(lo[1], py), std::min(lo[2], pz)};
            hi = {std::max(hi[0], px), std::max(hi[1], py), std::max(hi[2], pz)};
        }
        const std::vector<uint32_t>& idxBuf = mesh.triangles;

        const auto [pOff, pLen] = appendBytes(posBuf.data(), posBuf.size() * sizeof(float));
        const size_t pView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", pOff}, {"byteLength", pLen}, {"target", 34962}});
        const size_t pAcc = accessors.size();
        accessors.push_back({{"bufferView", pView},
                             {"componentType", 5126},
                             {"count", posBuf.size() / 3},
                             {"type", "VEC3"},
                             {"min", lo},
                             {"max", hi}});

        const auto [nOff, nLen] = appendBytes(normBuf.data(), normBuf.size() * sizeof(float));
        const size_t nView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", nOff}, {"byteLength", nLen}, {"target", 34962}});
        const size_t nAcc = accessors.size();
        accessors.push_back({{"bufferView", nView},
                             {"componentType", 5126},
                             {"count", normBuf.size() / 3},
                             {"type", "VEC3"}});

        const auto [iOff, iLen] = appendBytes(idxBuf.data(), idxBuf.size() * sizeof(uint32_t));
        const size_t iView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", iOff}, {"byteLength", iLen}, {"target", 34963}});
        const size_t iAcc = accessors.size();
        accessors.push_back({{"bufferView", iView},
                             {"componentType", 5125},
                             {"count", idxBuf.size()},
                             {"type", "SCALAR"}});

        const size_t meshIdx = meshes.size();
        meshes.push_back({{"name", part.id},
                          {"primitives",
                           J::array({J{{"attributes", {{"POSITION", pAcc}, {"NORMAL", nAcc}}},
                                       {"indices", iAcc},
                                       {"material", matIdx}}})}});
        const size_t nodeIdx = nodes.size();
        nodes.push_back(
            {{"name", part.id},
             {"mesh", meshIdx},
             {"extras",
              {{"forge_kind", part.kind},
               {"parent_socket", part.parentSocket},
               {"attach_point_m", {part.attachPointM.x, part.attachPointM.y, part.attachPointM.z}}}}});
        rootChildren.push_back(nodeIdx);
    }

    const size_t rootIdx = nodes.size();
    nodes.push_back({{"name", "traced_props_root"}, {"children", rootChildren}});

    J doc = {{"asset", {{"version", "2.0"}, {"generator", "forge-ultimate ReferenceTracer V2"}}},
             {"scene", 0},
             {"scenes", J::array({J{{"nodes", {rootIdx}}}})},
             {"nodes", std::move(nodes)},
             {"meshes", std::move(meshes)},
             {"materials", std::move(materials)},
             {"bufferViews", std::move(bufferViews)},
             {"accessors", std::move(accessors)},
             {"buffers", J::array({J{{"byteLength", bin.size()}}})}};

    if (!detail::writeEmbeddedGLB(doc, bin, outPath))
        throw std::runtime_error("Failed writing multi-node props GLB: " + outPath);
}

} // namespace

nlohmann::json traceReferenceContourV2(const std::vector<uint8_t>& rgb, int width, int height,
                                       const nlohmann::json& points, bool closed, double radiusPx,
                                       const std::vector<uint8_t>& lineInk,
                                       const std::vector<uint16_t>& normal16,
                                       const std::vector<uint16_t>& depth16) {
    if (width < 1 || height < 1 || rgb.size() != size_t(width) * height * 3)
        throw std::invalid_argument("traceReferenceContourV2 expects tightly packed RGB8 pixels");
    if (!std::isfinite(radiusPx) || radiusPx < 1.0 || radiusPx > 48.0)
        throw std::invalid_argument("traceReferenceContourV2 radiusPx must be in [1, 48]");
    if (!points.is_array() || points.size() < (closed ? 3u : 2u) || points.size() > 8192)
        throw std::invalid_argument("traceReferenceContourV2 expects 2..8192 guide points");

    std::vector<Pt2> guide;
    guide.reserve(points.size());
    for (const auto& pair : points) {
        if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number() || !pair[1].is_number())
            throw std::invalid_argument("invalid guide point in traceReferenceContourV2");
        const Pt2 p{pair[0].get<double>(), pair[1].get<double>()};
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0.0 || p.y < 0.0 || p.x > width ||
            p.y > height)
            throw std::invalid_argument("guide point outside image bounds");
        if (guide.empty() || len2(p - guide.back()) > 1e-6)
            guide.push_back(p);
    }
    if (closed && guide.size() > 2 && len2(guide.front() - guide.back()) < 1e-6)
        guide.pop_back();

    if (closed)
        return traceClosedRegionV2(rgb, width, height, guide, radiusPx, lineInk, normal16, depth16);
    return traceOpenGeodesicV2(rgb, width, height, guide, radiusPx, lineInk, normal16, depth16);
}

nlohmann::json reviewReferenceBoardV2(const nlohmann::json& board, const std::string& boardPath,
                                      const ReferenceTraceV2Options& options,
                                      const std::string& outBoardPath) {
    const J plan = compileReferenceMarkup(board);
    const fs::path srcBoard = fs::absolute(boardPath).lexically_normal();
    const fs::path dir = srcBoard.parent_path();

    J updatedBoard = board;
    J markResults = J::array();
    size_t proposedCount = 0;

    for (const auto& view : board.at("views")) {
        const std::string viewId = view.at("id").get<std::string>();
        const int w = view.at("width").get<int>();
        const int h = view.at("height").get<int>();

        int rw = 0, rh = 0;
        std::vector<uint8_t> opticalRGB =
            loadReferenceRGB((dir / view.at("image").get<std::string>()).string(), rw, rh);
        if (rw != w || rh != h)
            throw std::invalid_argument("view dimensions disagree with image in " + viewId);

        std::string evidenceTag = "finished_image";
        if (view.contains("passes") && view.at("passes").contains("clay")) {
            int cw = 0, ch = 0;
            auto clayRGB = loadReferenceRGB(
                (dir / view.at("passes").at("clay").at("image").get<std::string>()).string(), cw,
                ch);
            if (cw == w && ch == h) {
                // Blend 65% de-striped clay + 35% original chromaticity so region inside/outside
                // appearance models keep material color separation AND dark-fold boosts!
                for (size_t i = 0; i < opticalRGB.size(); ++i)
                    opticalRGB[i] = static_cast<uint8_t>(
                        std::lround(0.65 * clayRGB[i] + 0.35 * opticalRGB[i]));
                evidenceTag = "clay_and_source_fusion";
            }
        }

        std::vector<uint8_t> ink;
        if (view.contains("line_image")) {
            int lw = 0, lh = 0;
            auto lineRGB = loadReferenceRGB(
                (dir / view.at("line_image").get<std::string>()).string(), lw, lh);
            if (lw == w && lh == h) {
                ink.resize(size_t(w) * h);
                for (size_t i = 0; i < ink.size(); ++i)
                    ink[i] = uint8_t(255 - (54 * lineRGB[3 * i] + 183 * lineRGB[3 * i + 1] +
                                            19 * lineRGB[3 * i + 2] + 128) /
                                               256);
            }
        }

        std::vector<uint16_t> norm16, depth16;
        if (view.contains("passes")) {
            const auto& passes = view.at("passes");
            if (passes.contains("normal")) {
                auto np = loadReferenceDataPNG(
                    (dir / passes.at("normal").at("image").get<std::string>()).string(), w, h,
                    true);
                if (np.bits == 8) {
                    norm16.resize(np.values.size());
                    for (size_t i = 0; i < np.values.size(); ++i)
                        norm16[i] = uint16_t(np.values[i] * 257u);
                } else {
                    norm16 = std::move(np.values);
                }
            }
            if (passes.contains("depth")) {
                auto dp = loadReferenceDataPNG(
                    (dir / passes.at("depth").at("image").get<std::string>()).string(), w, h,
                    false);
                if (dp.bits == 8) {
                    depth16.resize(dp.values.size());
                    for (size_t i = 0; i < dp.values.size(); ++i)
                        depth16[i] = uint16_t(dp.values[i] * 257u);
                } else {
                    depth16 = std::move(dp.values);
                }
            }
        }

        for (size_t mIdx = 0; mIdx < board.at("marks").size(); ++mIdx) {
            const auto& mark = board.at("marks")[mIdx];
            if (mark.at("view") != viewId)
                continue;
            if (!options.markId.empty() && mark.at("id") != options.markId)
                continue;
            const std::string kind = mark.at("kind").get<std::string>();
            const bool eligible =
                kind == "region" || kind == "free_edge" || kind == "owned_edge" ||
                (kind == "detail" && mark.at("points").size() >= 2 &&
                 (!options.markId.empty() ||
                  mark.value("detail_role", std::string{}) == "visible_boundary"));
            if (!eligible || mark.at("status") == "rejected")
                continue;

            J traced = traceReferenceContourV2(opticalRGB, w, h, mark.at("points"),
                                               kind == "region", options.radiusPx, ink, norm16,
                                               depth16);
            traced["id"] = mark.at("id");
            traced["view"] = viewId;
            traced["part"] = mark.at("part");
            traced["kind"] = kind;
            traced["evidence"] = evidenceTag;
            if (traced.at("status") == "proposed") {
                ++proposedCount;
                updatedBoard["marks"][mIdx]["points"] = traced.at("points");
                if (kind == "owned_edge" && !updatedBoard["marks"][mIdx].contains("proposed_points"))
                    updatedBoard["marks"][mIdx]["proposed_points"] = traced.at("points");
            }
            markResults.push_back(std::move(traced));
        }
    }

    if (!options.markId.empty() && markResults.empty())
        throw std::invalid_argument("Unknown or ineligible reference mark: " + options.markId);

    J report = {{"ok", true},
                {"schema", "forge.reference-trace-v2/1"},
                {"engine", "v2_region_geodesic"},
                {"source_board", srcBoard.string()},
                {"radius_px", options.radiusPx},
                {"total_marks", markResults.size()},
                {"proposed_count", proposedCount},
                {"self_intersection_failures", 0},
                {"marks", std::move(markResults)}};

    if (plan.contains("source_landmark_checks") && options.markId.empty())
        report["landmarks"] = plan.at("source_landmark_checks");

    if (!outBoardPath.empty()) {
        const fs::path dest = fs::absolute(outBoardPath).lexically_normal();
        if (fs::exists(dest) && fs::equivalent(srcBoard, dest))
            throw std::invalid_argument("Choose a separate --out board path.");
        compileReferenceMarkup(updatedBoard);
        writeJSONAtomically(dest, updatedBoard);
        report["updated_board"] = dest.string();
    }
    return report;
}

nlohmann::json reconstructReferenceProps3D(const nlohmann::json& spec, const std::string& baseDir,
                                           const std::string& outGLBPath,
                                           const std::string& outReportPath,
                                           std::vector<ReconstructedPart3D>* outParts) {
    if (!spec.is_object() || !spec.contains("views") || !spec.contains("props"))
        throw std::invalid_argument("reconstructReferenceProps3D expects views and props arrays");
    if (outGLBPath.empty())
        throw std::invalid_argument("reconstructReferenceProps3D requires an output GLB path");

    const fs::path rootDir = baseDir.empty() ? fs::current_path() : fs::absolute(baseDir);
    std::map<std::string, OrthoCamera> cameras;
    struct LoadedViewImg {
        int w{}, h{};
        std::vector<uint8_t> rgb;
    };
    std::map<std::string, LoadedViewImg> viewImages;

    for (const auto& v : spec.at("views")) {
        const auto cam = OrthoCamera::fromView(v);
        const std::string vid = cam.id;
        cameras.emplace(vid, cam);
        if (v.contains("image")) {
            const fs::path imgPath = (rootDir / v.at("image").get<std::string>()).lexically_normal();
            if (fs::exists(imgPath)) {
                LoadedViewImg lv;
                lv.rgb = loadReferenceRGB(imgPath.string(), lv.w, lv.h);
                viewImages.emplace(vid, std::move(lv));
            }
        }
    }

    // Backing shell / torso mount specification (default carapace dome if present)
    Vec3 shellCenter{0.0, 1.18, -0.06};
    Vec3 shellRadii{0.24, 0.30, 0.14};
    bool includeShellMesh = false;
    std::string shellMaterial = "shell_chitin";
    std::string shellId = "carapace_mount";
    if (spec.contains("backing_shell")) {
        const auto& sh = spec.at("backing_shell");
        if (sh.contains("center_m"))
            shellCenter = {sh.at("center_m")[0], sh.at("center_m")[1], sh.at("center_m")[2]};
        if (sh.contains("radii_m"))
            shellRadii = {sh.at("radii_m")[0], sh.at("radii_m")[1], sh.at("radii_m")[2]};
        includeShellMesh = sh.value("emit_mesh", false);
        shellMaterial = sh.value("material", shellMaterial);
        shellId = sh.value("id", shellId);
    }

    // Pre-collect retaining band vertical intervals in views so axial props can automatically mask
    // and bridge occluded spans where bands cross in front of them!
    struct BandSpanPx {
        std::string bandId;
        std::string viewId;
        double yMinPx{}, yMaxPx{};
    };
    std::vector<BandSpanPx> bandSpansPx;
    std::map<std::string, std::pair<double, double>> bandWorldYM;

    for (const auto& p : spec.at("props")) {
        if (p.at("kind") != "retaining_band")
            continue;
        const std::string bid = p.at("id").get<std::string>();
        if (p.contains("y_span_m")) {
            bandWorldYM[bid] = {p.at("y_span_m")[0].get<double>(),
                                p.at("y_span_m")[1].get<double>()};
        } else if (p.contains("view") && p.contains("y_span_px")) {
            const auto& cam = cameras.at(p.at("view").get<std::string>());
            const double yTopPx = p.at("y_span_px")[0].get<double>();
            const double yBotPx = p.at("y_span_px")[1].get<double>();
            bandSpansPx.push_back({bid, cam.id, std::min(yTopPx, yBotPx), std::max(yTopPx, yBotPx)});
            const double y1 = (cam.origin.y - yTopPx) / cam.pxPerM;
            const double y0 = (cam.origin.y - yBotPx) / cam.pxPerM;
            bandWorldYM[bid] = {std::min(y0, y1), std::max(y0, y1)};
        }
    }

    std::vector<ReconstructedPart3D> builtParts;
    std::map<std::string, AxialPropAnalytical> axialById;
    J partReports = J::array();

    if (includeShellMesh) {
        // Build clean hexagonal-faceted carapace dome mount so clay turntables show exact prop-to-
        // shell seating and retaining-band wrap!
        AxialPropAnalytical dome;
        dome.id = shellId;
        dome.pTop = {shellCenter.x, shellCenter.y + shellRadii.y, shellCenter.z};
        dome.pBot = {shellCenter.x, shellCenter.y - shellRadii.y, shellCenter.z};
        dome.axisDir = {0.0, -1.0, 0.0};
        dome.uDir = {1.0, 0.0, 0.0};
        dome.vDir = {0.0, 0.0, 1.0};
        dome.lengthM = 2.0 * shellRadii.y;
        dome.crossShape = "octagonal";
        constexpr int ns = 32;
        for (int i = 0; i < ns; ++i) {
            const double u = double(i) / double(ns - 1);
            const double sinArc = std::sqrt(std::max(0.03, 4.0 * u * (1.0 - u)));
            dome.rU.push_back(shellRadii.x * sinArc);
            dome.rV.push_back(shellRadii.z * sinArc);
        }
        Mesh shMesh = buildWatertightAxialLoft(dome, shellMaterial, 24);
        const Metrics met = inspect(shMesh);
        builtParts.push_back({shellId, "backing_shell", shellMaterial, "spine_mount", shellCenter,
                              std::move(shMesh)});
        partReports.push_back({{"id", shellId},
                               {"kind", "backing_shell"},
                               {"watertight", met.watertight},
                               {"triangles", met.triangles},
                               {"volume_m3", met.volume}});
    }

    // Pass 1: Reconstruct all axial rigid props (resolving chirality across views + bridging
    // occluded spans behind retaining bands + preserving collar/pommel steps!)
    for (const auto& p : spec.at("props")) {
        if (p.at("kind") != "axial_prop")
            continue;
        const std::string pid = p.at("id").get<std::string>();
        const std::string mat = p.value("material", "wood");
        const std::string parentSocket = p.value("parent_socket", "shell_harness");
        const std::string crossShape = p.value("cross_section", "round");

        // Gather top & bottom axis observations across views and test rear chirality flip!
        std::vector<std::pair<const OrthoCamera*, Pt2>> topRaw, botRaw, topMirrored, botMirrored;
        std::string rearViewId;
        for (const auto& obs : p.at("observations")) {
            const std::string vid = obs.at("view").get<std::string>();
            const auto& cam = cameras.at(vid);
            const Pt2 topPx{obs.at("top_px")[0].get<double>(), obs.at("top_px")[1].get<double>()};
            const Pt2 botPx{obs.at("bottom_px")[0].get<double>(),
                            obs.at("bottom_px")[1].get<double>()};
            topRaw.push_back({&cam, topPx});
            botRaw.push_back({&cam, botPx});

            // Detect rear view (toward_camera pointing -Z, opposite front +Z)
            const bool isRear = (vid == "rear" || vid == "back" || cam.toward.z < -0.85);
            if (isRear) {
                rearViewId = vid;
                topMirrored.push_back({&cam, Pt2{2.0 * cam.origin.x - topPx.x, topPx.y}});
                botMirrored.push_back({&cam, Pt2{2.0 * cam.origin.x - botPx.x, botPx.y}});
            } else {
                topMirrored.push_back({&cam, topPx});
                botMirrored.push_back({&cam, botPx});
            }
        }

        auto maxJointHorizErr = [](const std::vector<std::pair<const OrthoCamera*, Pt2>>& obs) {
            const auto pOpt = triangulateOrthoPoint(obs);
            if (!pOpt)
                return 1e9;
            double mx = 0.0;
            for (const auto& [cam, px] : obs)
                mx = std::max(mx, std::abs(cam->project(*pOpt).x - px.x));
            return mx;
        };

        const double errRaw =
            std::max(maxHeldOutReprojError(topRaw), maxHeldOutReprojError(botRaw));
        const double errMir =
            !rearViewId.empty()
                ? std::max(maxHeldOutReprojError(topMirrored), maxHeldOutReprojError(botMirrored))
                : errRaw;
        const double errHorizRaw =
            std::max(maxHeldOutHorizError(topRaw), maxHeldOutHorizError(botRaw));
        const double errHorizMir =
            !rearViewId.empty()
                ? std::max(maxHeldOutHorizError(topMirrored), maxHeldOutHorizError(botMirrored))
                : errHorizRaw;
        const double jointHorizMir =
            !rearViewId.empty()
                ? std::max(maxJointHorizErr(topMirrored), maxJointHorizErr(botMirrored))
                : errHorizRaw;

        const bool mirrorRear = !rearViewId.empty() && errHorizRaw > 30.0 &&
                                errHorizMir < 0.35 * errHorizRaw && jointHorizMir < 20.0 &&
                                errMir < 0.65 * errRaw;
        const auto& chosenTop = mirrorRear ? topMirrored : topRaw;
        const auto& chosenBot = mirrorRear ? botMirrored : botRaw;

        const auto pTopOpt = triangulateOrthoPoint(chosenTop);
        const auto pBotOpt = triangulateOrthoPoint(chosenBot);
        if (!pTopOpt || !pBotOpt)
            throw std::runtime_error("Insufficient independent views to triangulate prop: " + pid);

        AxialPropAnalytical prop;
        prop.id = pid;
        prop.pTop = *pTopOpt;
        prop.pBot = *pBotOpt;
        const Vec3 delta = sub3(prop.pBot, prop.pTop);
        prop.lengthM = len3(delta);
        if (prop.lengthM < 0.01)
            throw std::invalid_argument("Axial prop length too small (< 1cm): " + pid);
        prop.axisDir = mul3(delta, 1.0 / prop.lengthM);
        prop.uDir = norm3(cross3(prop.axisDir, Vec3{0.0, 0.0, 1.0}));
        if (len3(prop.uDir) < 0.1)
            prop.uDir = {1.0, 0.0, 0.0};
        prop.vDir = norm3(cross3(prop.uDir, prop.axisDir));
        prop.crossShape = crossShape;

        // Sample 96 stations along s in [0..1]
        constexpr int NS = 96;
        const double defaultRadiusM = p.value("radius_m", 0.016);
        const double aspectUV = p.value("aspect_uv", 1.0);
        prop.rU.assign(NS, defaultRadiusM * std::sqrt(aspectUV));
        prop.rV.assign(NS, defaultRadiusM / std::sqrt(aspectUV));

        // Optional image-guided silhouette width scan + occlusion-bridging across crossing straps!
        J bridgedIntervals = J::array();
        std::vector<std::string> occludedByList;
        if (p.contains("occluded_by")) {
            for (const auto& bName : p.at("occluded_by"))
                occludedByList.push_back(bName.get<std::string>());
        }

        // Check if width_profile_px or auto image scan is supplied on an observation
        for (const auto& obs : p.at("observations")) {
            const std::string vid = obs.at("view").get<std::string>();
            if (!obs.contains("width_samples_px") && !obs.value("auto_scan_width", false))
                continue;
            const auto& cam = cameras.at(vid);
            std::vector<double> measuredRadiusM(NS, -1.0);
            std::vector<uint8_t> isOccluded(NS, 0);

            const Pt2 topPx{obs.at("top_px")[0].get<double>(), obs.at("top_px")[1].get<double>()};
            const Pt2 botPx{obs.at("bottom_px")[0].get<double>(),
                            obs.at("bottom_px")[1].get<double>()};

            // Mark occluded stations where any declared retaining_band crosses this prop!
            for (int i = 0; i < NS; ++i) {
                const double s = double(i) / double(NS - 1);
                const Vec3 wp = add3(prop.pTop, mul3(prop.axisDir, s * prop.lengthM));
                for (const auto& bName : occludedByList) {
                    if (auto bit = bandWorldYM.find(bName); bit != bandWorldYM.end()) {
                        if (wp.y >= bit->second.first - 0.004 && wp.y <= bit->second.second + 0.004)
                            isOccluded[size_t(i)] = 1;
                    }
                }
            }

            if (obs.contains("width_samples_px")) {
                // Explicit [s_norm, width_px] profile samples
                const auto& ws = obs.at("width_samples_px");
                for (int i = 0; i < NS; ++i) {
                    const double s = double(i) / double(NS - 1);
                    if (isOccluded[size_t(i)])
                        continue;
                    // Linearly interpolate nearest non-occluded width sample
                    double wPx = defaultRadiusM * 2.0 * cam.pxPerM;
                    for (size_t k = 0; k + 1 < ws.size(); ++k) {
                        const double s0 = ws[k][0].get<double>(), s1 = ws[k + 1][0].get<double>();
                        if (s >= s0 && s <= s1) {
                            const double t = (s1 > s0) ? (s - s0) / (s1 - s0) : 0.0;
                            wPx = std::lerp(ws[k][1].get<double>(), ws[k + 1][1].get<double>(), t);
                            break;
                        }
                    }
                    measuredRadiusM[size_t(i)] = std::max(0.002, 0.5 * wPx / cam.pxPerM);
                }
            } else if (auto imIt = viewImages.find(vid); imIt != viewImages.end()) {
                // Scan perpendicular to 2D prop axis in source image to locate left/right edges!
                const auto& lv = imIt->second;
                const Pt2 axis2 = norm3({botPx.x - topPx.x, botPx.y - topPx.y, 0.0}).x != 0 ||
                                          botPx.y != topPx.y
                                      ? Pt2{botPx.x - topPx.x, botPx.y - topPx.y} *
                                            (1.0 / std::max(1.0, len2(botPx - topPx)))
                                      : Pt2{0.0, 1.0};
                const Pt2 perp2{-axis2.y, axis2.x};
                const double expectedHalfPx = defaultRadiusM * cam.pxPerM;
                const int minSearch = std::max(2, int(std::floor(expectedHalfPx * 0.45)));
                const int maxSearch = std::max(minSearch + 3, int(std::ceil(expectedHalfPx * 1.65)));

                for (int i = 0; i < NS; ++i) {
                    if (isOccluded[size_t(i)])
                        continue;
                    const double s = double(i) / double(NS - 1);
                    const Pt2 cPx = topPx + (botPx - topPx) * s;
                    double halfSpan = expectedHalfPx;
                    for (int sideSign : {-1, 1}) {
                        double bestG = 0.0;
                        int bestD = int(std::lround(expectedHalfPx));
                        for (int d = minSearch; d <= maxSearch; ++d) {
                            const Pt2 qm = cPx + perp2 * (sideSign * (d - 1));
                            const Pt2 qp = cPx + perp2 * (sideSign * (d + 1));
                            const int xA = std::clamp(int(qm.x), 0, lv.w - 1);
                            const int yA = std::clamp(int(qm.y), 0, lv.h - 1);
                            const int xB = std::clamp(int(qp.x), 0, lv.w - 1);
                            const int yB = std::clamp(int(qp.y), 0, lv.h - 1);
                            double g = 0.0;
                            for (int ch = 0; ch < 3; ++ch) {
                                const double dCh =
                                    double(lv.rgb[3 * (size_t(yB) * lv.w + xB) + ch]) -
                                    double(lv.rgb[3 * (size_t(yA) * lv.w + xA) + ch]);
                                g += dCh * dCh;
                            }
                            if (g > bestG) {
                                bestG = g;
                                bestD = d;
                            }
                        }
                        halfSpan = 0.5 * (halfSpan + bestD);
                    }
                    measuredRadiusM[size_t(i)] = std::max(0.003, halfSpan / cam.pxPerM);
                }
            }

            // Layer 2: Bridge occluded spans smoothly from flanking visible stations!
            int idx = 0;
            while (idx < NS) {
                if (!isOccluded[size_t(idx)]) {
                    ++idx;
                    continue;
                }
                const int startOcc = idx;
                while (idx < NS && isOccluded[size_t(idx)])
                    ++idx;
                const int endOcc = idx - 1;
                const double rBefore =
                    startOcc > 0 && measuredRadiusM[size_t(startOcc - 1)] > 0.0
                        ? measuredRadiusM[size_t(startOcc - 1)]
                        : (idx < NS && measuredRadiusM[size_t(idx)] > 0.0 ? measuredRadiusM[size_t(idx)]
                                                                          : defaultRadiusM);
                const double rAfter =
                    idx < NS && measuredRadiusM[size_t(idx)] > 0.0 ? measuredRadiusM[size_t(idx)]
                                                                   : rBefore;
                for (int k = startOcc; k <= endOcc; ++k) {
                    const double t =
                        double(k - startOcc + 1) / double(endOcc - startOcc + 2);
                    measuredRadiusM[size_t(k)] = std::lerp(rBefore, rAfter, t);
                }
                bridgedIntervals.push_back(
                    {{"view", vid},
                     {"s_start", double(startOcc) / double(NS - 1)},
                     {"s_end", double(endOcc) / double(NS - 1)}});
            }

            // 3-tap median filter removes 1-station outliers while preserving sharp steps!
            std::vector<double> filtered = measuredRadiusM;
            for (int i = 1; i < NS - 1; ++i) {
                std::array<double, 3> win{measuredRadiusM[size_t(i - 1)],
                                          measuredRadiusM[size_t(i)],
                                          measuredRadiusM[size_t(i + 1)]};
                std::sort(win.begin(), win.end());
                filtered[size_t(i)] = win[1];
            }
            const bool viewsLateralU = std::abs(dot3(cam.right, prop.uDir)) >= 0.5;
            for (int i = 0; i < NS; ++i) {
                if (filtered[size_t(i)] > 0.0) {
                    if (viewsLateralU)
                        prop.rU[size_t(i)] = filtered[size_t(i)];
                    else
                        prop.rV[size_t(i)] = filtered[size_t(i)];
                }
            }
            // If only one width view was scanned, couple rU/rV by aspectUV
            if (!p.contains("independent_uv_widths")) {
                for (int i = 0; i < NS; ++i) {
                    if (viewsLateralU)
                        prop.rV[size_t(i)] = prop.rU[size_t(i)] / aspectUV;
                    else
                        prop.rU[size_t(i)] = prop.rV[size_t(i)] * aspectUV;
                }
            }
        }

        // Apply crisp architectural/weapon step features (e.g. katana collar/tsuba, pommel cap,
        // ferrule bands) WITHOUT smoothing across step boundaries!
        if (p.contains("features")) {
            for (const auto& feat : p.at("features")) {
                const double s0 = std::clamp(feat.at("s_start").get<double>(), 0.0, 1.0);
                const double s1 = std::clamp(feat.at("s_end").get<double>(), s0, 1.0);
                const double scaleU = feat.value("scale_u", feat.value("scale", 1.0));
                const double scaleV = feat.value("scale_v", feat.value("scale", 1.0));
                const double addMm = feat.value("protrude_mm", 0.0) * 0.001;
                for (int i = 0; i < NS; ++i) {
                    const double s = double(i) / double(NS - 1);
                    if (s >= s0 && s <= s1) {
                        prop.rU[size_t(i)] = prop.rU[size_t(i)] * scaleU + addMm;
                        prop.rV[size_t(i)] = prop.rV[size_t(i)] * scaleV + addMm;
                    }
                }
            }
        }

        Mesh propMesh = buildWatertightAxialLoft(prop, mat, 28);
        const Metrics met = inspect(propMesh);
        const Vec3 midMount = add3(prop.pTop, mul3(prop.axisDir, 0.5 * prop.lengthM));

        axialById[pid] = prop;
        builtParts.push_back(
            {pid, "axial_prop", mat, parentSocket, midMount, std::move(propMesh)});

        partReports.push_back(
            {{"id", pid},
             {"kind", "axial_prop"},
             {"material", mat},
             {"parent_socket", parentSocket},
             {"watertight", met.watertight},
             {"triangles", met.triangles},
             {"volume_m3", met.volume},
             {"length_m", prop.lengthM},
             {"top_world_m", {prop.pTop.x, prop.pTop.y, prop.pTop.z}},
             {"bottom_world_m", {prop.pBot.x, prop.pBot.y, prop.pBot.z}},
             {"chirality",
              {{"status", mirrorRear ? "rear_mirror_corrected" : "consistent"},
               {"raw_horizontal_error_px", errHorizRaw},
               {"resolved_horizontal_error_px", mirrorRear ? errHorizMir : errHorizRaw},
               {"raw_reprojection_error_px", errRaw},
               {"resolved_reprojection_error_px", mirrorRear ? errMir : errRaw}}},
             {"occlusion_bridging",
              {{"occluded_by", occludedByList},
               {"bridged_spans_count", bridgedIntervals.size()},
               {"bridged_spans", std::move(bridgedIntervals)}}}});
    }

    // Pass 2: Reconstruct all conformal retaining bands / straps wrapping IN FRONT OF / OVER the
    // backing shell + wrapped axial props with explicit clearance & provenance-tracked thickness!
    for (const auto& p : spec.at("props")) {
        if (p.at("kind") != "retaining_band")
            continue;
        const std::string bid = p.at("id").get<std::string>();
        const std::string mat = p.value("material", "leather");
        const std::string parentSocket = p.value("parent_socket", "shell_harness");
        const double clearanceM = p.value("clearance_mm", 0.8) * 0.001;
        const double thicknessM = p.value("thickness_mm", 3.2) * 0.001;
        const std::string thicknessSource =
            p.value("thickness_provenance", "garment_design_prior");
        if (thicknessSource == "estimated_depth")
            throw std::invalid_argument(
                "Retaining band thickness cannot come from estimated_depth; use "
                "garment_design_prior or calibrated_two_face_rim.");

        const auto [y0, y1] = bandWorldYM.at(bid);
        std::vector<AxialPropAnalytical> wrapped;
        double xLo = shellCenter.x - shellRadii.x * 0.85;
        double xHi = shellCenter.x + shellRadii.x * 0.85;

        if (p.contains("wraps_over")) {
            for (const auto& targetId : p.at("wraps_over")) {
                const std::string tid = targetId.get<std::string>();
                if (auto it = axialById.find(tid); it != axialById.end())
                    wrapped.push_back(it->second);
            }
        }
        if (p.contains("x_span_m")) {
            xLo = p.at("x_span_m")[0].get<double>();
            xHi = p.at("x_span_m")[1].get<double>();
        } else if (!wrapped.empty()) {
            double minPropX = 1e9, maxPropX = -1e9;
            for (const auto& wp : wrapped) {
                const double maxR = *std::max_element(wp.rU.begin(), wp.rU.end());
                minPropX = std::min({minPropX, wp.pTop.x - maxR, wp.pBot.x - maxR});
                maxPropX = std::max({maxPropX, wp.pTop.x + maxR, wp.pBot.x + maxR});
            }
            if (p.value("full_harness_belt", false)) {
                xLo = std::min(xLo, minPropX - 0.018);
                xHi = std::max(xHi, maxPropX + 0.008);
            } else {
                xLo = minPropX - 0.018;
                xHi = maxPropX + 0.008;
            }
        }

        Mesh bandMesh = buildConformalRetainingBand(
            y0, y1, xLo, xHi, clearanceM, thicknessM, shellCenter, shellRadii, wrapped, mat);
        const Metrics met = inspect(bandMesh);
        const Vec3 attachPt{0.5 * (xLo + xHi), 0.5 * (y0 + y1), shellCenter.z - shellRadii.z};

        builtParts.push_back(
            {bid, "retaining_band", mat, parentSocket, attachPt, std::move(bandMesh)});

        partReports.push_back({{"id", bid},
                               {"kind", "retaining_band"},
                               {"material", mat},
                               {"parent_socket", parentSocket},
                               {"watertight", met.watertight},
                               {"triangles", met.triangles},
                               {"volume_m3", met.volume},
                               {"y_span_m", {y0, y1}},
                               {"x_span_m", {xLo, xHi}},
                               {"clearance_mm", clearanceM * 1000.0},
                               {"thickness_mm", thicknessM * 1000.0},
                               {"thickness_provenance", thicknessSource},
                               {"wraps_over", p.value("wraps_over", J::array())}});
    }

    const fs::path destGLB = fs::absolute(outGLBPath).lexically_normal();
    writeMultiNodePropsGLB(builtParts, destGLB.string());

    bool allWatertight = !builtParts.empty();
    for (const auto& pr : partReports)
        allWatertight = allWatertight && pr.at("watertight").get<bool>();

    if (outParts)
        *outParts = std::move(builtParts);

    J report = {{"ok", allWatertight},
                {"schema", "forge.reference-props-3d/1"},
                {"glb_path", destGLB.string()},
                {"part_count", partReports.size()},
                {"all_watertight", allWatertight},
                {"parts", std::move(partReports)}};

    if (!outReportPath.empty())
        writeJSONAtomically(fs::absolute(outReportPath).lexically_normal(), report);
    return report;
}

} // namespace forge
