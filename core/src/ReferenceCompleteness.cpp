#include "forge/ReferenceCompleteness.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "RayTriBVH.hpp"
#include "forge/Portable.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/SurfaceCheck.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kNone = 0xffffffffu;

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vcross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double vlen(Vec3 a) { return std::sqrt(vdot(a, a)); }
Vec3 vunit(Vec3 a) {
    const double n = vlen(a);
    return n > 1e-18 ? a * (1.0 / n) : Vec3{0, 0, 1};
}
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
double r4(double v) { return std::round(v * 10000.0) / 10000.0; }
double srgbToLin(double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }
uint8_t linToSrgb8(double v) {
    v = std::clamp(v, 0.0, 1.0);
    const double s = v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    return uint8_t(std::lround(std::clamp(s, 0.0, 1.0) * 255.0));
}

size_t workerThreads() {
    if (const char* env = std::getenv("FORGE_THREADS")) {
        const int n = std::atoi(env);
        if (n >= 1 && n <= 64) return size_t(n);
    }
    return std::max<size_t>(1, std::min<size_t>(8, std::thread::hardware_concurrency()));
}

template <class Fn>
void parallelFor(size_t count, Fn&& fn) {
    if (count == 0) return;
    const size_t nt = std::min(workerThreads(), count);
    if (nt <= 1) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

// Compact 5x7 uppercase ASCII bitmap font for native zero-dependency contact sheet labels.
std::array<uint8_t, 7> glyph5x7(char c) {
    c = char(std::toupper(static_cast<unsigned char>(c)));
    switch (c) {
    case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
    case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
    case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
    case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
    case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
    case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
    case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case 'J': return {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C};
    case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
    case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
    case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
    case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
    case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
    case 'Q': return {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D};
    case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
    case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
    case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
    case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
    case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
    case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
    case 'Z': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F};
    case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
    case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case '2': return {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F};
    case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
    case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
    case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
    case '6': return {0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E};
    case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
    case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
    case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E};
    case '_': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
    case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    case '|': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
    case ':': return {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00};
    case '/': return {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
    case '%': return {0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13};
    default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    }
}

void drawTextRGB(std::vector<uint8_t>& img, int W, int H, int x0, int y0, const std::string& text,
                 std::array<uint8_t, 3> rgb, int scale = 2) {
    int cx = x0;
    for (char ch : text) {
        const auto g = glyph5x7(ch);
        for (int r = 0; r < 7; ++r) {
            for (int c = 0; c < 5; ++c) {
                if ((g[size_t(r)] & (1u << (4 - c))) == 0) continue;
                for (int sy = 0; sy < scale; ++sy) {
                    const int py = y0 + r * scale + sy;
                    if (py < 0 || py >= H) continue;
                    for (int sx = 0; sx < scale; ++sx) {
                        const int px = cx + c * scale + sx;
                        if (px < 0 || px >= W) continue;
                        const size_t o = (size_t(py) * size_t(W) + size_t(px)) * 3;
                        img[o] = rgb[0], img[o + 1] = rgb[1], img[o + 2] = rgb[2];
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

struct CornerShot {
    std::string id;
    int sheet; // 0=A, 1=B, 2=C, 3=D
    Vec3 centre;
    double yawDeg;
    double pitchDeg;
    double widthM;
};

struct Bounds {
    Vec3 lo{1e30, 1e30, 1e30};
    Vec3 hi{-1e30, -1e30, -1e30};
    Vec3 mid() const { return (lo + hi) * 0.5; }
    Vec3 span() const { return hi - lo; }
};

Bounds sceneBounds(const ReviewScene& sc) {
    Bounds b;
    for (const Vec3& p : sc.positions) {
        b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)};
        b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)};
    }
    if (sc.positions.empty()) {
        b.lo = {-0.5, 0.0, -0.5};
        b.hi = {0.5, 1.0, 0.5};
    }
    return b;
}

// Auto-frame 24 exhaustive 360-degree corners from ANY model's geometry bounds (zero character hardcoding!).
std::vector<CornerShot> build24CornerRig(const ReviewScene& sc, const Bounds& b) {
    const Vec3 mid = b.mid();
    const Vec3 sp = b.span();
    const double H = std::max(1e-3, sp.y);
    const double Wx = std::max(1e-3, sp.x);
    const double Wz = std::max(1e-3, sp.z);
    const double rad = std::max(Wx, Wz) * 0.5;

    // Pose-agnostic distal upper-limb extremity detector:
    // Checks whether upper-body arms/fists reach forward in a guard/action pose (fy in [0.54, 0.84])
    // OR hang laterally at waist height (fy in [0.34, 0.54], A-pose) so B1..B6 always frame true hands/fists!
    Vec3 extL{mid.x + 0.42 * Wx, b.lo.y + 0.44 * H, mid.z};
    Vec3 extR{mid.x - 0.42 * Wx, b.lo.y + 0.44 * H, mid.z};
    {
        double upperMaxZ = -1e30;
        for (const Vec3& p : sc.positions) {
            const double fy = (p.y - b.lo.y) / H;
            if (fy >= 0.56 && fy <= 0.83) upperMaxZ = std::max(upperMaxZ, p.z);
        }
        const bool forwardGuardPose = (upperMaxZ > mid.z + 0.28 * Wz);
        if (forwardGuardPose) {
            // Find forward-reaching left (+X) and right (-X) raised fists/hands in [0.56, 0.83] H
            std::vector<Vec3> candL, candR;
            double maxZL = -1e30, maxZR = -1e30;
            for (const Vec3& p : sc.positions) {
                const double fy = (p.y - b.lo.y) / H;
                if (fy < 0.56 || fy > 0.83) continue;
                if (p.x >= mid.x + 0.03 * Wx) maxZL = std::max(maxZL, p.z);
                if (p.x <= mid.x - 0.03 * Wx) maxZR = std::max(maxZR, p.z);
            }
            Vec3 sumL{0, 0, 0}, sumR{0, 0, 0};
            size_t nL = 0, nR = 0;
            for (const Vec3& p : sc.positions) {
                const double fy = (p.y - b.lo.y) / H;
                if (fy < 0.56 || fy > 0.83) continue;
                if (p.x >= mid.x + 0.03 * Wx && p.z >= maxZL - 0.065 * H) sumL = sumL + p, ++nL;
                if (p.x <= mid.x - 0.03 * Wx && p.z >= maxZR - 0.065 * H) sumR = sumR + p, ++nR;
            }
            if (nL >= 15) extL = sumL * (1.0 / double(nL));
            if (nR >= 15) extR = sumR * (1.0 / double(nR));
        } else {
            Vec3 sumL{0, 0, 0}, sumR{0, 0, 0};
            size_t nL = 0, nR = 0;
            for (const Vec3& p : sc.positions) {
                const double fy = (p.y - b.lo.y) / H;
                if (fy < 0.34 || fy > 0.54) continue;
                if (p.x > mid.x + 0.32 * Wx) sumL = sumL + p, ++nL;
                if (p.x < mid.x - 0.32 * Wx) sumR = sumR + p, ++nR;
            }
            if (nL >= 20) extL = sumL * (1.0 / double(nL));
            if (nR >= 20) extR = sumR * (1.0 / double(nR));
        }
    }

    const Vec3 topC{mid.x, b.lo.y + 0.89 * H, mid.z + 0.14 * Wz};
    const Vec3 crownC{mid.x, b.lo.y + 0.93 * H, mid.z};
    const double topW = std::max(0.22 * H, 0.45 * rad);
    const double extW = std::max(0.16 * H, 0.38 * rad);
    const double coreW = std::max(0.30 * H, 0.72 * rad);
    const double rearW = std::max(0.32 * H, 0.78 * rad);

    return {
        // Sheet A: Top / Head / Overhangs (6 corners)
        {"A1_TOP_FRONT",       0, topC,                                            0.0,   0.0, topW},
        {"A2_TOP_LEFT_45",     0, {mid.x + 0.03 * Wx, topC.y, mid.z + 0.08 * Wz},  45.0,  2.0, topW},
        {"A3_TOP_RIGHT_45",    0, {mid.x - 0.03 * Wx, topC.y, mid.z + 0.08 * Wz}, -45.0,  2.0, topW},
        {"A4_UNDER_OVERHANG",  0, {mid.x, b.lo.y + 0.86 * H, mid.z + 0.14 * Wz},   22.0, -32.0, topW},
        {"A5_TOP_CROWN",       0, crownC,                                           0.0,  68.0, topW * 1.15},
        {"A6_TOP_REAR",        0, {mid.x, b.lo.y + 0.89 * H, mid.z - 0.10 * Wz},  162.0,  8.0, topW * 1.15},

        // Sheet B: Left & Right Extremities / Hands / Outer Flanks (6 corners)
        {"B1_EXT_L_FRONT",     1, extL,                                            24.0, -18.0, extW},
        {"B2_EXT_L_DORSAL",    1, extL,                                           142.0,   4.0, extW},
        {"B3_EXT_L_SIDE",      1, extL,                                            86.0,   0.0, extW},
        {"B4_EXT_R_FRONT",     1, extR,                                           -24.0, -18.0, extW},
        {"B5_EXT_R_DORSAL",    1, extR,                                          -142.0,   4.0, extW},
        {"B6_EXT_R_SIDE",      1, extR,                                           -86.0,   0.0, extW},

        // Sheet C: Core Torso, Armpits & Hidden Pockets (6 corners)
        {"C1_CORE_L45",        2, {mid.x + 0.08 * Wx, b.lo.y + 0.69 * H, mid.z + 0.08 * Wz},  42.0,   2.0, coreW},
        {"C2_CORE_R45",        2, {mid.x - 0.08 * Wx, b.lo.y + 0.69 * H, mid.z + 0.08 * Wz}, -42.0,   2.0, coreW},
        {"C3_POCKET_L_INNER",  2, {mid.x + 0.24 * Wx, b.lo.y + 0.63 * H, mid.z},              32.0, -24.0, coreW * 0.85},
        {"C4_POCKET_R_INNER",  2, {mid.x - 0.24 * Wx, b.lo.y + 0.63 * H, mid.z},             -32.0, -24.0, coreW * 0.85},
        {"C5_LOWER_FRONT",     2, {mid.x, b.lo.y + 0.39 * H, mid.z + 0.04 * Wz},              18.0, -14.0, coreW * 0.92},
        {"C6_LOWER_REAR",      2, {mid.x, b.lo.y + 0.41 * H, mid.z - 0.05 * Wz},             -152.0, -14.0, coreW * 0.92},

        // Sheet D: Rear Overhangs, Lower Limbs & Base (6 corners)
        {"D1_REAR_R34",        3, {mid.x - 0.16 * Wx, b.lo.y + 0.65 * H, mid.z - 0.16 * Wz}, -146.0,  2.0, rearW},
        {"D2_REAR_LIP_LOW",    3, {mid.x, b.lo.y + 0.58 * H, mid.z - 0.18 * Wz},              150.0, -20.0, rearW * 0.95},
        {"D3_REAR_L34",        3, {mid.x + 0.16 * Wx, b.lo.y + 0.67 * H, mid.z - 0.14 * Wz},  136.0,  2.0, rearW},
        {"D4_REAR_LOWER",      3, {mid.x, b.lo.y + 0.25 * H, mid.z - 0.03 * Wz},              158.0,  2.0, rearW * 0.95},
        {"D5_BASE_FRONT",      3, {mid.x, b.lo.y + 0.09 * H, mid.z + 0.06 * Wz},               14.0, 12.0, rearW * 0.90},
        {"D6_BASE_SIDE",       3, {mid.x, b.lo.y + 0.10 * H, mid.z},                           72.0,  6.0, rearW * 0.85},
    };
}

struct MeshTopologyStats {
    size_t triangles{0};
    size_t zeroAreaFaces{0};
    size_t nonManifoldEdges{0};
    size_t openEdges{0};
    size_t flippedEdges{0};
    size_t pieces{0};
    double clayRoughnessFrac{0.0};
    double extremityHealth{1.0};
    std::vector<uint8_t> spikyVertexMask; // per ReviewScene vertex
};

MeshTopologyStats analyzeMeshGeometry(const ReviewScene& sc, const Bounds& b) {
    MeshTopologyStats st;
    const size_t nTri = sc.triangles.size() / 3;
    st.triangles = nTri;
    if (nTri == 0 || sc.positions.empty()) return st;

    // Weld colocated positions (1e-5 m) so UV seams don't look like open edges or broken pieces.
    struct QK {
        int64_t x, y, z;
        bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct QKH {
        size_t operator()(const QK& k) const {
            uint64_t h = uint64_t(k.x) * 0x9e3779b97f4a7c15ULL;
            h ^= uint64_t(k.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
            h ^= uint64_t(k.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };
    std::unordered_map<QK, uint32_t, QKH> wMap;
    wMap.reserve(sc.positions.size());
    std::vector<uint32_t> remap(sc.positions.size(), 0);
    std::vector<Vec3> wPos;
    wPos.reserve(sc.positions.size());
    for (size_t i = 0; i < sc.positions.size(); ++i) {
        const Vec3& p = sc.positions[i];
        const QK k{std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)};
        auto [it, fresh] = wMap.emplace(k, uint32_t(wPos.size()));
        if (fresh) wPos.push_back(p);
        remap[i] = it->second;
    }

    const size_t nw = wPos.size();
    std::vector<Vec3> fNorm(nTri, {0, 0, 1});
    std::vector<std::array<uint32_t, 3>> wTris(nTri);
    std::vector<uint32_t> parent(nw);
    std::iota(parent.begin(), parent.end(), 0u);
    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) parent[x] = parent[parent[x]], x = parent[x];
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b2) {
        a = findRoot(a), b2 = findRoot(b2);
        if (a != b2) parent[b2] = a;
    };

    struct EdgeInfo {
        uint32_t f0{UINT32_MAX}, f1{UINT32_MAX};
        uint16_t count{0};
        uint8_t dir0{0}, dir1{0}; // 1 if a < b in original winding
    };
    std::unordered_map<uint64_t, EdgeInfo> edges;
    edges.reserve(nTri * 2);

    for (size_t t = 0; t < nTri; ++t) {
        const uint32_t ra = sc.triangles[t * 3];
        const uint32_t rc = sc.triangles[t * 3 + 1];
        const uint32_t rd = sc.triangles[t * 3 + 2];
        const uint32_t a = remap[ra];
        const uint32_t c = remap[rc];
        const uint32_t d = remap[rd];
        wTris[t] = {a, c, d};
        const Vec3 cr = vcross(sc.positions[rc] - sc.positions[ra], sc.positions[rd] - sc.positions[ra]);
        const double area = 0.5 * vlen(cr);
        if (area < 1e-10) {
            ++st.zeroAreaFaces;
            continue;
        }
        fNorm[t] = cr * (0.5 / area);
        unite(a, c);
        unite(c, d);
        const uint32_t vs[3] = {a, c, d};
        for (int e = 0; e < 3; ++e) {
            const uint32_t u = vs[e], v = vs[(e + 1) % 3];
            if (u == v) continue;
            const uint32_t lo = std::min(u, v), hi = std::max(u, v);
            const uint64_t ek = (uint64_t(lo) << 32) | uint64_t(hi);
            auto& ei = edges[ek];
            if (ei.count == 0) ei.f0 = uint32_t(t), ei.dir0 = (u < v ? 1 : 0);
            else if (ei.count == 1) ei.f1 = uint32_t(t), ei.dir1 = (u < v ? 1 : 0);
            ++ei.count;
        }
    }

    std::vector<uint8_t> seenRoot(nw, 0);
    for (size_t t = 0; t < nTri; ++t) {
        const uint32_t r = findRoot(wTris[t][0]);
        if (!seenRoot[r]) seenRoot[r] = 1, ++st.pieces;
    }

    for (const auto& [ek, ei] : edges) {
        (void)ek;
        if (ei.count == 1) ++st.openEdges;
        else if (ei.count > 2) ++st.nonManifoldEdges;
        else if (ei.dir0 == ei.dir1) ++st.flippedEdges;
    }

    // Measure spiky dihedral chatter via 1-ring opposing face normal spread (catches pyramid/needle spikes as well as folds).
    std::vector<uint32_t> vfOff(nw + 1, 0);
    for (size_t t = 0; t < nTri; ++t)
        for (uint32_t q : wTris[t]) ++vfOff[size_t(q) + 1];
    for (size_t i = 0; i < nw; ++i) vfOff[i + 1] += vfOff[i];
    std::vector<uint32_t> vfList(vfOff[nw], 0);
    std::vector<uint32_t> vfCur(vfOff.begin(), vfOff.end());
    for (size_t t = 0; t < nTri; ++t)
        for (uint32_t q : wTris[t]) vfList[vfCur[q]++] = uint32_t(t);

    st.spikyVertexMask.assign(sc.positions.size(), 0);
    const Vec3 mid = b.mid();
    const Vec3 sp = b.span();
    const double H = std::max(1e-3, sp.y), Wx = std::max(1e-3, sp.x);
    std::vector<uint8_t> wSpiky(nw, 0);
    parallelFor(nw, [&](size_t i) {
        const uint32_t s0 = vfOff[i], s1 = vfOff[i + 1];
        if (s1 - s0 < 3) return;
        int sharpPairs = 0, totalPairs = 0;
        for (uint32_t a = s0; a < s1; ++a) {
            for (uint32_t b2 = a + 1; b2 < s1; ++b2) {
                ++totalPairs;
                if (vdot(fNorm[vfList[a]], fNorm[vfList[b2]]) < 0.35) ++sharpPairs;
            }
        }
        if (totalPairs > 0 && double(sharpPairs) / double(totalPairs) >= 0.25) wSpiky[i] = 1;
    });
    size_t roughVerts = 0, extTotal = 0, extSpiky = 0;
    for (size_t i = 0; i < nw; ++i) {
        if (wSpiky[i]) ++roughVerts;
        const double fy = (wPos[i].y - b.lo.y) / H;
        const bool isExt = (std::abs(wPos[i].x - mid.x) > 0.30 * Wx && fy > 0.30 && fy < 0.56) || fy < 0.10;
        if (isExt) {
            ++extTotal;
            if (wSpiky[i]) ++extSpiky;
        }
    }
    for (size_t i = 0; i < sc.positions.size(); ++i) st.spikyVertexMask[i] = wSpiky[remap[i]];

    st.clayRoughnessFrac = nw ? double(roughVerts) / double(nw) : 0.0;
    const double extSpikeFrac = extTotal ? double(extSpiky) / double(extTotal) : 0.0;
    st.extremityHealth = std::clamp(1.0 - 4.0 * extSpikeFrac, 0.0, 1.0);
    return st;
}

struct CornerMetrics {
    std::string id;
    int sheet{0};
    size_t coveredPx{0};
    double flatFillFrac{0.0};
    double colorBleedFrac{0.0};
    double ghostScore{0.0};
    double claySpikeFrac{0.0};
    double normalReliefFrac{0.0};
    double pinholeFrac{0.0};
    bool hasHotspot{false};
    Vec3 hotLo{1e30, 1e30, 1e30}, hotHi{-1e30, -1e30, -1e30};
    std::vector<uint8_t> clayRGB;
    std::vector<uint8_t> litRGB;
    std::vector<uint8_t> heatRGB;
    std::vector<std::array<float, 2>> flatUVs; // UV coordinates of flagged flat pixels for targeted repair
};

CornerMetrics inspectCorner(const ReviewScene& sc, const CornerShot& shot, int tilePx,
                            const std::vector<uint8_t>& spikyVertexMask) {
    CornerMetrics cm;
    cm.id = shot.id;
    cm.sheet = shot.sheet;

    ReviewPictureOptions clayOpt;
    clayOpt.yawDeg = shot.yawDeg;
    clayOpt.pitchDeg = shot.pitchDeg;
    clayOpt.centre = shot.centre;
    clayOpt.widthM = shot.widthM;
    clayOpt.width = tilePx;
    clayOpt.height = tilePx;
    clayOpt.clay = true;
    clayOpt.normalMaps = false;
    clayOpt.directPBR = false;

    ReviewPictureOptions litOpt = clayOpt;
    litOpt.clay = false;
    litOpt.normalMaps = true;
    litOpt.directPBR = false;

    const ReviewCamera cam = reviewPictureCamera(sc, clayOpt);
    const ReviewRaster raster = rasterizeReview(sc, cam);
    const std::vector<uint8_t> clayGrey = shadeReviewClay(sc, cam, raster, clayOpt.keyCamera);
    const std::vector<uint8_t> unlitColor = shadeReviewColor(sc, raster);
    cm.litRGB = renderReviewPicture(sc, litOpt);

    const int W = tilePx, H = tilePx;
    const size_t nPx = size_t(W) * size_t(H);
    cm.clayRGB.assign(nPx * 3, 28);
    cm.heatRGB.assign(nPx * 3, 20);
    for (size_t i = 0; i < nPx; ++i) {
        if (raster.tri[i] == kNone) continue;
        const uint8_t g = clayGrey[i];
        cm.clayRGB[i * 3] = g, cm.clayRGB[i * 3 + 1] = g, cm.clayRGB[i * 3 + 2] = g;
    }

    // Precompute interior mask (2 px inside silhouette & away from large depth cliffs) and luma/chroma.
    std::vector<uint8_t> interior(nPx, 0), cliff(nPx, 0);
    std::vector<float> lum(nPx, 0.f), chrR(nPx, 0.f), chrG(nPx, 0.f), clayL(nPx, 0.f);
    for (size_t i = 0; i < nPx; ++i) {
        if (raster.tri[i] == kNone) continue;
        const float r = unlitColor[i * 3] / 255.f;
        const float g = unlitColor[i * 3 + 1] / 255.f;
        const float b = unlitColor[i * 3 + 2] / 255.f;
        lum[i] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float s = r + g + b + 0.08f;
        chrR[i] = r / s;
        chrG[i] = g / s;
        clayL[i] = clayGrey[i] / 255.f;
    }
    const double depthJumpM = std::max(0.015, shot.widthM * 0.045);
    size_t pinholes = 0;
    for (int y = 2; y + 2 < H; ++y) {
        for (int x = 2; x + 2 < W; ++x) {
            const size_t i = size_t(y) * size_t(W) + size_t(x);
            if (raster.tri[i] == kNone) {
                // Detect 1-2 px enclosed pinholes completely surrounded by foreground!
                int covNb = 0;
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx)
                        if ((dx || dy) && raster.tri[size_t(y + dy) * size_t(W) + size_t(x + dx)] != kNone) ++covNb;
                if (covNb >= 21) ++pinholes;
                continue;
            }
            const float z0 = raster.depth[i];
            bool ok = true, isCliff = false;
            for (int dy = -2; dy <= 2 && ok; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const size_t j = size_t(y + dy) * size_t(W) + size_t(x + dx);
                    if (raster.tri[j] == kNone) {
                        ok = false;
                        break;
                    }
                    if (std::abs(double(raster.depth[j]) - double(z0)) > depthJumpM) {
                        isCliff = true;
                        ok = false;
                        break;
                    }
                }
            }
            interior[i] = ok ? 1 : 0;
            cliff[i] = isCliff ? 1 : 0;
        }
    }

    // Check if the scene actually has textures (if completely untextured clay, skip flat-texture penalty).
    bool hasTextures = false;
    for (const auto& mat : sc.materials)
        if (mat.texture >= 0) hasTextures = true;

    size_t nCov = 0, nInt = 0, nFlat = 0, nBleed = 0, nGhost = 0, nSpike = 0, nNrmRel = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * size_t(W) + size_t(x);
            if (raster.tri[i] == kNone) continue;
            ++nCov;
            const uint32_t t = raster.tri[i];
            const uint32_t v0 = sc.triangles[size_t(t) * 3];
            const uint32_t v1 = sc.triangles[size_t(t) * 3 + 1];
            const uint32_t v2 = sc.triangles[size_t(t) * 3 + 2];
            const double w0 = raster.bary[i * 2], w1 = raster.bary[i * 2 + 1], w2 = 1.0 - w0 - w1;

            bool flagFlat = false, flagBleed = false, flagSpike = false;
            if (spikyVertexMask.size() == sc.positions.size() &&
                (spikyVertexMask[v0] || spikyVertexMask[v1] || spikyVertexMask[v2])) {
                flagSpike = true;
                ++nSpike;
            }
            if (interior[i]) {
                ++nInt;
                // 1) Local 5x5 texture energy (flat-fill detector)
                if (hasTextures) {
                    double mL = 0, mL2 = 0, mR = 0, mR2 = 0, mG = 0, mG2 = 0;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const size_t row = size_t(y + dy) * size_t(W) + size_t(x);
                        for (int dx = -2; dx <= 2; ++dx) {
                            const size_t j = row + size_t(dx);
                            mL += lum[j], mL2 += lum[j] * lum[j];
                            mR += chrR[j], mR2 += chrR[j] * chrR[j];
                            mG += chrG[j], mG2 += chrG[j] * chrG[j];
                        }
                    }
                    const double inv = 1.0 / 25.0;
                    const double varL = std::max(0.0, mL2 * inv - (mL * inv) * (mL * inv));
                    const double varC = std::max(0.0, mR2 * inv - (mR * inv) * (mR * inv)) +
                                        std::max(0.0, mG2 * inv - (mG * inv) * (mG * inv));
                    const double texRms = std::sqrt(varL + 2.0 * varC);
                    // Only flag genuinely broken constant-color flat fills (texRms < 0.0022), NEVER clean smooth
                    // painted anime skin, satin, or sheer fabrics which naturally have gentle shading gradients!
                    if (texRms < 0.0022) {
                        flagFlat = true;
                        ++nFlat;
                        if (sc.uv0.size() == sc.positions.size()) {
                            const float u = float(w0 * sc.uv0[v0][0] + w1 * sc.uv0[v1][0] + w2 * sc.uv0[v2][0]);
                            const float v = float(w0 * sc.uv0[v0][1] + w1 * sc.uv0[v1][1] + w2 * sc.uv0[v2][1]);
                            cm.flatUVs.push_back({u, v});
                        }
                    }
                }
                // 2) Cross-material bleed / ghosting detector: sharp chroma jump on a flat un-creased face
                if (hasTextures) {
                    const double dcX = std::abs(chrR[i + 1] - chrR[i - 1]) + std::abs(chrG[i + 1] - chrG[i - 1]);
                    const double dcY = std::abs(chrR[i + size_t(W)] - chrR[i - size_t(W)]) +
                                       std::abs(chrG[i + size_t(W)] - chrG[i - size_t(W)]);
                    const double clayGrad = std::hypot(clayL[i + 1] - clayL[i - 1],
                                                       clayL[i + size_t(W)] - clayL[i - size_t(W)]);
                    const double cGrad = std::hypot(dcX, dcY);
                    if (cGrad > 0.14 && clayGrad < 0.03) {
                        flagBleed = true;
                        ++nBleed;
                    }
                    // Double-edge ghosting check (opposite-sign high chroma gradient 2 px apart on smooth clay)
                    if (cGrad > 0.08 && clayGrad < 0.05 && x >= 3 && x + 3 < W && y >= 3 && y + 3 < H) {
                        const double gx1 = (chrR[i + 1] - chrR[i - 1]) + (chrG[i + 1] - chrG[i - 1]);
                        const double gx2 = (chrR[i + 3] - chrR[i + 1]) + (chrG[i + 3] - chrG[i + 1]);
                        if (gx1 * gx2 < -0.0025) ++nGhost;
                    }
                }
                // 3) Lit normal-map micro-relief activity vs plain clay
                const double litL = (0.2126 * cm.litRGB[i * 3] + 0.7152 * cm.litRGB[i * 3 + 1] + 0.0722 * cm.litRGB[i * 3 + 2]) / 255.0;
                const double litR = (0.2126 * cm.litRGB[(i + 1) * 3] + 0.7152 * cm.litRGB[(i + 1) * 3 + 1] + 0.0722 * cm.litRGB[(i + 1) * 3 + 2]) / 255.0;
                const double litD = (0.2126 * cm.litRGB[(i + size_t(W)) * 3] + 0.7152 * cm.litRGB[(i + size_t(W)) * 3 + 1] + 0.0722 * cm.litRGB[(i + size_t(W)) * 3 + 2]) / 255.0;
                if (std::hypot(litR - litL, litD - litL) > 0.012) ++nNrmRel;
            }
            if (flagFlat || flagBleed || flagSpike) {
                const Vec3 p = sc.positions[v0] * w0 + sc.positions[v1] * w1 + sc.positions[v2] * w2;
                cm.hasHotspot = true;
                cm.hotLo = {std::min(cm.hotLo.x, p.x), std::min(cm.hotLo.y, p.y), std::min(cm.hotLo.z, p.z)};
                cm.hotHi = {std::max(cm.hotHi.x, p.x), std::max(cm.hotHi.y, p.y), std::max(cm.hotHi.z, p.z)};
            }

            // Compose Defect Confidence Heatmap pixel
            const double baseG = (0.2126 * cm.litRGB[i * 3] + 0.7152 * cm.litRGB[i * 3 + 1] + 0.0722 * cm.litRGB[i * 3 + 2]) * 0.55;
            double hr = baseG * 0.90, hg = std::min(255.0, baseG * 1.05 + 8.0), hb = baseG * 0.90;
            if (flagFlat) hr = 245.0, hg = 45.0, hb = 45.0;        // RED = flat textureless fill
            if (flagBleed) hr = 245.0, hg = 55.0, hb = 225.0;      // MAGENTA = color bleed / ghosting
            if (flagSpike) hr = 250.0, hg = 220.0, hb = 40.0;      // YELLOW = clay spike / roughness
            cm.heatRGB[i * 3] = uint8_t(std::clamp(hr, 0.0, 255.0));
            cm.heatRGB[i * 3 + 1] = uint8_t(std::clamp(hg, 0.0, 255.0));
            cm.heatRGB[i * 3 + 2] = uint8_t(std::clamp(hb, 0.0, 255.0));
        }
    }
    cm.coveredPx = nCov;
    cm.flatFillFrac = nInt ? double(nFlat) / double(nInt) : 0.0;
    cm.colorBleedFrac = nInt ? double(nBleed) / double(nInt) : 0.0;
    cm.ghostScore = nInt ? double(nGhost) / double(nInt) : 0.0;
    cm.claySpikeFrac = nCov ? double(nSpike) / double(nCov) : 0.0;
    cm.normalReliefFrac = nInt ? double(nNrmRel) / double(nInt) : 0.0;
    cm.pinholeFrac = nCov ? double(pinholes) / double(nCov) : 0.0;
    return cm;
}

void writeContactSheets(const std::vector<CornerMetrics>& corners, int tilePx, const std::string& outDir,
                        std::vector<std::string>& outPaths) {
    static const char* kSheetNames[4] = {
        "sheet_A_top_head.png",
        "sheet_B_extremities.png",
        "sheet_C_core_pockets.png",
        "sheet_D_rear_base.png",
    };
    const int hdr = 24;
    const int cols = 3; // Clay | Lit PBR | Defect Heatmap
    for (int s = 0; s < 4; ++s) {
        std::vector<const CornerMetrics*> rows;
        for (const auto& cm : corners)
            if (cm.sheet == s) rows.push_back(&cm);
        if (rows.empty()) continue;
        const int W = tilePx * cols;
        const int H = int(rows.size()) * (tilePx + hdr);
        std::vector<uint8_t> canvas(size_t(W) * size_t(H) * 3, 18);
        for (size_t r = 0; r < rows.size(); ++r) {
            const int y0 = int(r) * (tilePx + hdr);
            const CornerMetrics& cm = *rows[r];
            const std::vector<uint8_t>* panels[3] = {&cm.clayRGB, &cm.litRGB, &cm.heatRGB};
            const std::string labels[3] = {
                cm.id + " | CLAY",
                cm.id + " | TEX",
                cm.id + " | DEFECTS",
            };
            for (int c = 0; c < cols; ++c) {
                const int x0 = c * tilePx;
                const int scale = (int(labels[c].size()) * 12 > tilePx - 12) ? 1 : 2;
                const int ty = scale == 2 ? (y0 + 5) : (y0 + 8);
                drawTextRGB(canvas, W, H, x0 + 6, ty, labels[c], {232, 234, 238}, scale);
                const auto& src = *panels[c];
                for (int py = 0; py < tilePx; ++py) {
                    std::copy_n(&src[size_t(py) * size_t(tilePx) * 3], size_t(tilePx) * 3,
                                &canvas[(size_t(y0 + hdr + py) * size_t(W) + size_t(x0)) * 3]);
                }
            }
        }
        const std::string full = (fs::path(outDir) / kSheetNames[s]).string();
        writeReviewPNG(full, W, H, 3, canvas);
        outPaths.push_back(full);
    }
}

struct MaterialAoStats {
    bool hasOcclusionTexture{false};
    bool hasNormalTexture{false};
    double aoStd{0.0};
    double normalReliefStd{0.0};
    double coherenceScore{0.0};
};

MaterialAoStats inspectMaterialMaps(const std::string& glbPath) {
    MaterialAoStats ms;
    glbedit::Editor ed(glbPath);
    const J& mats = ed.json.value("materials", J::array());
    const J& texs = ed.json.value("textures", J::array());
    double bestAoStd = 0.0, bestNrmStd = 0.0;
    for (const auto& mat : mats) {
        if (mat.contains("occlusionTexture") && mat["occlusionTexture"].contains("index")) {
            ms.hasOcclusionTexture = true;
            const size_t ti = mat["occlusionTexture"]["index"].get<size_t>();
            if (ti < texs.size() && texs[ti].contains("source")) {
                ReviewImage im;
                const auto bytes = ed.imageBytes(texs[ti]["source"].get<size_t>());
                if (decodeReviewImage(bytes.data(), bytes.size(), im) && !im.rgba.empty()) {
                    const size_t n = size_t(im.width) * size_t(im.height);
                    const size_t stride = std::max<size_t>(1, n / 65536);
                    double s1 = 0, s2 = 0, cnt = 0;
                    for (size_t i = 0; i < n; i += stride) {
                        const double v = im.rgba[i * 4] / 255.0;
                        s1 += v, s2 += v * v, cnt += 1.0;
                    }
                    if (cnt > 1.0) {
                        const double mu = s1 / cnt;
                        bestAoStd = std::max(bestAoStd, std::sqrt(std::max(0.0, s2 / cnt - mu * mu)));
                    }
                }
            }
        }
        if (mat.contains("normalTexture") && mat["normalTexture"].contains("index")) {
            ms.hasNormalTexture = true;
            const size_t ti = mat["normalTexture"]["index"].get<size_t>();
            if (ti < texs.size() && texs[ti].contains("source")) {
                ReviewImage im;
                const auto bytes = ed.imageBytes(texs[ti]["source"].get<size_t>());
                if (decodeReviewImage(bytes.data(), bytes.size(), im) && !im.rgba.empty()) {
                    const size_t n = size_t(im.width) * size_t(im.height);
                    const size_t stride = std::max<size_t>(1, n / 65536);
                    double s1 = 0, s2 = 0, cnt = 0;
                    for (size_t i = 0; i < n; i += stride) {
                        const double dx = im.rgba[i * 4] / 127.5 - 1.0;
                        const double dy = im.rgba[i * 4 + 1] / 127.5 - 1.0;
                        const double m = std::hypot(dx, dy);
                        s1 += m, s2 += m * m, cnt += 1.0;
                    }
                    if (cnt > 1.0) {
                        const double mu = s1 / cnt;
                        bestNrmStd = std::max(bestNrmStd, std::sqrt(std::max(0.0, s2 / cnt - mu * mu)) + 0.5 * mu);
                    }
                }
            }
        }
    }
    ms.aoStd = bestAoStd;
    ms.normalReliefStd = bestNrmStd;
    const double aoScore = ms.hasOcclusionTexture ? std::clamp(bestAoStd / 0.045, 0.0, 1.0) : 0.0;
    const double nrmScore = ms.hasNormalTexture ? std::clamp(bestNrmStd / 0.040, 0.0, 1.0) : 0.0;
    ms.coherenceScore = 0.55 * aoScore + 0.45 * nrmScore;
    return ms;
}

// Targeted multi-pass completion repair:
//  1) Localized Bilateral Face-Normal Polish-by-Features on spiky/rough clay vertices (strictly zero-flip/zero-area!)
//  2) Real harvested material-swatch 3D triplanar albedo + tangent micro-normal re-synthesis on flagged flat UV texels!
//  3) Real 16-ray Fibonacci-hemisphere BVH Ambient Occlusion bake into ORM.R + occlusionTexture whenever missing/flat!
J applyTargetedCompletionRepair(const std::string& inGlb, const std::string& outGlb,
                                const std::vector<std::array<float, 2>>& flaggedFlatUVs,
                                bool needClayPolish, bool needTextureSynthesis, bool needAoBake) {
    glbedit::Editor ed(inGlb);
    J& meshes = ed.json["meshes"];
    if (!meshes.is_array() || meshes.empty()) throw std::runtime_error("complete-audit: GLB has no meshes");

    size_t clayVerticesPolished = 0;
    size_t flatTexelsRepainted = 0;
    bool aoBaked = false;

    // 1. Collect world-space geometry of primary textured/sculpted primitives for BVH AO + localized clay polish
    for (auto& mesh : meshes) {
        for (auto& prim : mesh.value("primitives", J::array())) {
            if (!prim.contains("attributes") || !prim["attributes"].contains("POSITION") || !prim.contains("indices"))
                continue;
            const auto posS = ed.read(prim["attributes"]["POSITION"]);
            const auto idxS = ed.read(prim["indices"]);
            const size_t nv = posS.count;
            const size_t nf = idxS.count / 3;
            if (nv < 4 || nf < 2) continue;

            std::vector<Vec3> pos(nv);
            Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            for (size_t i = 0; i < nv; ++i) {
                pos[i] = {posS.at(i, 0), posS.at(i, 1), posS.at(i, 2)};
                lo = {std::min(lo.x, pos[i].x), std::min(lo.y, pos[i].y), std::min(lo.z, pos[i].z)};
                hi = {std::max(hi.x, pos[i].x), std::max(hi.y, pos[i].y), std::max(hi.z, pos[i].z)};
            }
            const double bodyH = std::max(0.05, hi.y - lo.y);
            std::vector<std::array<uint32_t, 3>> tris(nf);
            for (size_t f = 0; f < nf; ++f) {
                tris[f] = {uint32_t(idxS.at(f * 3, 0)), uint32_t(idxS.at(f * 3 + 1, 0)), uint32_t(idxS.at(f * 3 + 2, 0))};
            }

            // Weld colocated vertices across UV seams
            struct QK {
                int64_t x, y, z;
                bool operator==(const QK& o) const { return x == o.x && y == o.y && z == o.z; }
            };
            struct QKH {
                size_t operator()(const QK& k) const {
                    uint64_t h = uint64_t(k.x) * 0x9e3779b97f4a7c15ULL;
                    h ^= uint64_t(k.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
                    h ^= uint64_t(k.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
                    return size_t(h);
                }
            };
            std::unordered_map<QK, uint32_t, QKH> wMap;
            wMap.reserve(nv);
            std::vector<uint32_t> remap(nv, 0);
            std::vector<Vec3> wPos;
            wPos.reserve(nv);
            for (size_t i = 0; i < nv; ++i) {
                const QK k{std::llround(pos[i].x * 1e5), std::llround(pos[i].y * 1e5), std::llround(pos[i].z * 1e5)};
                auto [it, fresh] = wMap.emplace(k, uint32_t(wPos.size()));
                if (fresh) wPos.push_back(pos[i]);
                remap[i] = it->second;
            }
            const size_t nw = wPos.size();
            std::vector<std::array<uint32_t, 3>> wTris(nf);
            for (size_t f = 0; f < nf; ++f)
                wTris[f] = {remap[tris[f][0]], remap[tris[f][1]], remap[tris[f][2]]};

            // A) Localized Bilateral Face-Normal Polish on spiky/rough vertices
            if (needClayPolish) {
                std::vector<uint32_t> vfOff(nw + 1, 0);
                for (size_t f = 0; f < nf; ++f)
                    for (uint32_t q : wTris[f]) ++vfOff[size_t(q) + 1];
                for (size_t i = 0; i < nw; ++i) vfOff[i + 1] += vfOff[i];
                std::vector<uint32_t> vfList(vfOff[nw], 0);
                std::vector<uint32_t> vfCur(vfOff.begin(), vfOff.end());
                for (size_t f = 0; f < nf; ++f)
                    for (uint32_t q : wTris[f]) vfList[vfCur[q]++] = uint32_t(f);

                std::vector<Vec3> fNorm(nf, {0, 0, 1}), origFn(nf, {0, 0, 1});
                std::vector<double> fArea(nf, 1e-12);
                parallelFor(nf, [&](size_t f) {
                    const Vec3 cr = vcross(wPos[wTris[f][1]] - wPos[wTris[f][0]], wPos[wTris[f][2]] - wPos[wTris[f][0]]);
                    const double a = 0.5 * vlen(cr);
                    fArea[f] = std::max(1e-12, a);
                    fNorm[f] = origFn[f] = (a > 1e-12 ? cr * (0.5 / a) : Vec3{0, 0, 1});
                });

                // Detect vertices with abnormal sharp dihedral chatter (>66 deg opposing face fold in 1-ring)
                std::vector<uint8_t> spikeV(nw, 0);
                parallelFor(nw, [&](size_t i) {
                    const uint32_t s0 = vfOff[i], s1 = vfOff[i + 1];
                    if (s1 - s0 < 3) return;
                    int sharpPairs = 0, totalPairs = 0;
                    for (uint32_t a = s0; a < s1; ++a) {
                        for (uint32_t b = a + 1; b < s1; ++b) {
                            ++totalPairs;
                            if (vdot(fNorm[vfList[a]], fNorm[vfList[b]]) < 0.40) ++sharpPairs;
                        }
                    }
                    if (totalPairs > 0 && double(sharpPairs) / double(totalPairs) >= 0.25) spikeV[i] = 1;
                });
                std::vector<uint8_t> polishMask = spikeV;
                for (size_t f = 0; f < nf; ++f) {
                    if (spikeV[wTris[f][0]] || spikeV[wTris[f][1]] || spikeV[wTris[f][2]]) {
                        for (uint32_t q : wTris[f]) polishMask[q] = 1;
                    }
                }
                size_t nMasked = 0;
                for (uint8_t m : polishMask) nMasked += m;
                if (nMasked > 0) {
                    for (int npass = 0; npass < 4; ++npass) {
                        std::vector<Vec3> nxtFn = fNorm;
                        parallelFor(nf, [&](size_t f) {
                            if (!polishMask[wTris[f][0]] && !polishMask[wTris[f][1]] && !polishMask[wTris[f][2]]) return;
                            const Vec3 nf0 = fNorm[f];
                            Vec3 acc = nf0 * (0.35 * fArea[f]);
                            for (uint32_t q : wTris[f]) {
                                for (uint32_t s = vfOff[q]; s < vfOff[size_t(q) + 1]; ++s) {
                                    const uint32_t g = vfList[s];
                                    if (g == f) continue;
                                    const double dCos = 1.0 - std::clamp(vdot(nf0, fNorm[g]), -1.0, 1.0);
                                    if (dCos > 0.25) continue;
                                    const double w = fArea[g] * std::exp(-(dCos * dCos) / (2.0 * 0.08 * 0.08));
                                    acc = acc + fNorm[g] * w;
                                }
                            }
                            nxtFn[f] = vunit(acc);
                        });
                        fNorm.swap(nxtFn);
                    }
                    for (int vpass = 0; vpass < 3; ++vpass) {
                        std::vector<Vec3> fCent(nf);
                        parallelFor(nf, [&](size_t f) {
                            fCent[f] = (wPos[wTris[f][0]] + wPos[wTris[f][1]] + wPos[wTris[f][2]]) * (1.0 / 3.0);
                        });
                        std::vector<Vec3> cand = wPos;
                        parallelFor(nw, [&](size_t i) {
                            if (!polishMask[i]) return;
                            const uint32_t s0 = vfOff[i], s1 = vfOff[i + 1];
                            if (s0 == s1) return;
                            const Vec3 pi = wPos[i];
                            Vec3 dispV{0, 0, 0};
                            double wSum = 0.0;
                            for (uint32_t s = s0; s < s1; ++s) {
                                const uint32_t f = vfList[s];
                                const double a = fArea[f];
                                dispV = dispV + fNorm[f] * (a * vdot(fNorm[f], fCent[f] - pi));
                                wSum += a;
                            }
                            if (wSum > 1e-12) cand[i] = pi + dispV * (0.55 / wSum);
                        });
                        for (int guard = 0; guard < 12; ++guard) {
                            bool anyBad = false;
                            for (size_t f = 0; f < nf; ++f) {
                                bool moved = false;
                                for (uint32_t q : wTris[f])
                                    if (cand[q].x != wPos[q].x || cand[q].y != wPos[q].y || cand[q].z != wPos[q].z) { moved = true; break; }
                                if (!moved) continue;
                                const Vec3 cr = vcross(cand[wTris[f][1]] - cand[wTris[f][0]], cand[wTris[f][2]] - cand[wTris[f][0]]);
                                const double aNew = 0.5 * vlen(cr);
                                if (aNew < std::max(5e-8, 0.20 * fArea[f]) || vdot(vunit(cr), origFn[f]) < 0.20) {
                                    for (uint32_t q : wTris[f]) cand[q] = wPos[q];
                                    anyBad = true;
                                }
                            }
                            if (!anyBad) break;
                        }
                        wPos.swap(cand);
                    }
                    // Write updated positions and recomputed smooth normals back to primitive
                    std::vector<Vec3> wSmoothN(nw, {0, 0, 0});
                    for (size_t f = 0; f < nf; ++f) {
                        const Vec3 cr = vcross(wPos[wTris[f][1]] - wPos[wTris[f][0]], wPos[wTris[f][2]] - wPos[wTris[f][0]]);
                        for (uint32_t q : wTris[f]) wSmoothN[q] = wSmoothN[q] + cr;
                    }
                    for (Vec3& n : wSmoothN) n = vunit(n);
                    std::vector<float> outPos(nv * 3), outNorm(nv * 3);
                    for (size_t i = 0; i < nv; ++i) {
                        pos[i] = wPos[remap[i]];
                        const Vec3& n = wSmoothN[remap[i]];
                        outPos[i * 3] = float(pos[i].x), outPos[i * 3 + 1] = float(pos[i].y), outPos[i * 3 + 2] = float(pos[i].z);
                        outNorm[i * 3] = float(n.x), outNorm[i * 3 + 1] = float(n.y), outNorm[i * 3 + 2] = float(n.z);
                    }
                    prim["attributes"]["POSITION"] = ed.addFloats(outPos, "VEC3", 34962, true);
                    prim["attributes"]["NORMAL"] = ed.addFloats(outNorm, "VEC3", 34962);
                    clayVerticesPolished += nMasked;
                }
            }

            // B) Material-Swatch Texture Re-Synthesis & Real 16-Ray BVH AO Bake
            if ((!needTextureSynthesis && !needAoBake) || !prim.contains("material") || !prim["attributes"].contains("TEXCOORD_0"))
                continue;
            const size_t matIdx = prim["material"].get<size_t>();
            if (matIdx >= ed.json["materials"].size()) continue;
            J& mat = ed.json["materials"][matIdx];
            const auto uvS = ed.read(prim["attributes"]["TEXCOORD_0"]);
            if (uvS.count != nv) continue;

            // Compute smooth welded normals for triplanar weights and BVH AO
            std::vector<Vec3> wNorm(nw, {0, 0, 0});
            for (size_t f = 0; f < nf; ++f) {
                const Vec3 cr = vcross(wPos[wTris[f][1]] - wPos[wTris[f][0]], wPos[wTris[f][2]] - wPos[wTris[f][0]]);
                for (uint32_t q : wTris[f]) wNorm[q] = wNorm[q] + cr;
            }
            for (Vec3& n : wNorm) n = vunit(n);

            // B1) Bake 16-ray Fibonacci-hemisphere BVH AO into ORM.R if missing or flat
            if (needAoBake) {
                detail::RayTriBVH bvh(wPos, wTris);
                std::vector<float> wAO(nw, 1.f);
                const double aoMax = 0.22 * bodyH;
                const double aoBias = std::max(0.0012, 0.0010 * bodyH);
                constexpr int kRays = 16;
                constexpr double kGolden = 2.39996322972865332;
                parallelFor(nw, [&](size_t v) {
                    const Vec3 n = wNorm[v];
                    const Vec3 up = std::abs(n.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                    const Vec3 t1 = vunit(vcross(up, n));
                    const Vec3 t2 = vcross(n, t1);
                    const Vec3 orig = wPos[v] + n * aoBias;
                    const double rot = double((v * 2654435761u) & 0xFFFFu) * (2.0 * kPi / 65536.0);
                    int open = 0;
                    for (int r = 0; r < kRays; ++r) {
                        const double u = (double(r) + 0.5) / double(kRays);
                        const double sinT = std::sqrt(1.0 - u), cosT = std::sqrt(u);
                        const double phi = rot + double(r) * kGolden;
                        const Vec3 dir = t1 * (sinT * std::cos(phi)) + t2 * (sinT * std::sin(phi)) + n * cosT;
                        if (!bvh.anyHit(orig, dir, 0.0, aoMax)) ++open;
                    }
                    wAO[v] = float(double(open) / double(kRays));
                });

                int ormW = 1024, ormH = 1024;
                std::vector<uint8_t> ormRgba;
                int ormTexIdx = -1, ormImgIdx = -1;
                if (mat.contains("pbrMetallicRoughness") && mat["pbrMetallicRoughness"].contains("metallicRoughnessTexture")) {
                    ormTexIdx = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"].get<int>();
                    if (ormTexIdx >= 0 && size_t(ormTexIdx) < ed.json["textures"].size()) {
                        ormImgIdx = ed.json["textures"][size_t(ormTexIdx)]["source"].get<int>();
                        ReviewImage im;
                        const auto bytes = ed.imageBytes(size_t(ormImgIdx));
                        if (decodeReviewImage(bytes.data(), bytes.size(), im) && im.width > 0 && im.height > 0) {
                            ormW = im.width, ormH = im.height, ormRgba = std::move(im.rgba);
                        }
                    }
                }
                if (ormRgba.empty()) {
                    ormRgba.assign(size_t(ormW) * size_t(ormH) * 4, 255);
                    for (size_t i = 0; i < size_t(ormW) * size_t(ormH); ++i) {
                        ormRgba[i * 4 + 0] = 255;
                        ormRgba[i * 4 + 1] = 196; // default matte roughness 0.77
                        ormRgba[i * 4 + 2] = 0;   // dielectric
                        ormRgba[i * 4 + 3] = 255;
                    }
                }
                std::vector<uint8_t> aoDone(size_t(ormW) * size_t(ormH), 0);
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t i0 = tris[f][0], i1 = tris[f][1], i2 = tris[f][2];
                    const double ax = uvS.at(i0, 0) * ormW, ay = uvS.at(i0, 1) * ormH;
                    const double bx = uvS.at(i1, 0) * ormW, by = uvS.at(i1, 1) * ormH;
                    const double cx = uvS.at(i2, 0) * ormW, cy = uvS.at(i2, 1) * ormH;
                    const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                    if (std::abs(area) < 1e-9) continue;
                    const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx}))));
                    const int x1 = std::min(ormW - 1, int(std::ceil(std::max({ax, bx, cx}))));
                    const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy}))));
                    const int y1 = std::min(ormH - 1, int(std::ceil(std::max({ay, by, cy}))));
                    const float a0 = wAO[remap[i0]], a1 = wAO[remap[i1]], a2 = wAO[remap[i2]];
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            const double px = x + 0.5, py = y + 0.5;
                            const double wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
                            const double wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
                            const double wc = 1.0 - wa - wb;
                            if (wa < -0.02 || wb < -0.02 || wc < -0.02) continue;
                            const size_t ti = size_t(y) * size_t(ormW) + size_t(x);
                            const float aoVal = std::clamp(0.32f + 0.68f * float(wa * a0 + wb * a1 + wc * a2), 0.30f, 1.0f);
                            ormRgba[ti * 4 + 0] = uint8_t(std::lround(aoVal * 255.0f));
                            aoDone[ti] = 1;
                        }
                    }
                }
                for (int dp = 0; dp < 8; ++dp) {
                    auto nxt = aoDone;
                    for (int y = 1; y + 1 < ormH; ++y)
                        for (int x = 1; x + 1 < ormW; ++x) {
                            const size_t ti = size_t(y) * size_t(ormW) + size_t(x);
                            if (aoDone[ti]) continue;
                            for (size_t nb : {ti - 1, ti + 1, ti - size_t(ormW), ti + size_t(ormW)}) {
                                if (aoDone[nb]) {
                                    ormRgba[ti * 4 + 0] = ormRgba[nb * 4 + 0];
                                    nxt[ti] = 1;
                                    break;
                                }
                            }
                        }
                    aoDone.swap(nxt);
                }
                auto ormPng = detail::png(size_t(ormW), size_t(ormH), 4, 8, ormRgba);
                if (ormImgIdx >= 0) {
                    ed.replaceImage(size_t(ormImgIdx), std::move(ormPng), "image/png");
                } else {
                    if (!ed.json.contains("images")) ed.json["images"] = J::array();
                    if (!ed.json.contains("textures")) ed.json["textures"] = J::array();
                    ed.json["images"].push_back({{"name", "baked_orm_ao"}, {"mimeType", "image/png"}});
                    ormImgIdx = int(ed.json["images"].size() - 1);
                    ed.replaceImage(size_t(ormImgIdx), std::move(ormPng), "image/png");
                    ed.json["textures"].push_back({{"source", ormImgIdx}});
                    ormTexIdx = int(ed.json["textures"].size() - 1);
                    mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {{"index", ormTexIdx}};
                }
                mat["occlusionTexture"] = {{"index", ormTexIdx}, {"strength", 0.65}};
                aoBaked = true;
            }

            // B2) Harvested Material-Swatch 3D Triplanar Re-Synthesis on flagged flat UV regions
            if (needTextureSynthesis && !flaggedFlatUVs.empty() &&
                mat.contains("pbrMetallicRoughness") && mat["pbrMetallicRoughness"].contains("baseColorTexture")) {
                const size_t colTexIdx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].get<size_t>();
                const size_t colImgIdx = ed.json["textures"].at(colTexIdx).at("source").get<size_t>();
                ReviewImage colIm;
                const auto colBytes = ed.imageBytes(colImgIdx);
                if (decodeReviewImage(colBytes.data(), colBytes.size(), colIm) && colIm.width >= 32 && colIm.height >= 32) {
                    const int TW = colIm.width, TH = colIm.height;
                    const size_t nTex = size_t(TW) * size_t(TH);
                    std::vector<uint8_t> flatMask(nTex, 0);
                    const int splatR = std::max(2, TW / 256);
                    for (const auto& uv : flaggedFlatUVs) {
                        const double u = uv[0] - std::floor(uv[0]);
                        const double v = uv[1] - std::floor(uv[1]);
                        const int cx = std::clamp(int(std::floor(u * TW)), 0, TW - 1);
                        const int cy = std::clamp(int(std::floor(v * TH)), 0, TH - 1);
                        for (int dy = -splatR; dy <= splatR; ++dy) {
                            const int yy = cy + dy;
                            if (yy < 0 || yy >= TH) continue;
                            for (int dx = -splatR; dx <= splatR; ++dx) {
                                const int xx = cx + dx;
                                if (xx >= 0 && xx < TW) flatMask[size_t(yy) * size_t(TW) + size_t(xx)] = 1;
                            }
                        }
                    }

                    // Rasterize world position & normal onto UV grid for seamless 3D triplanar painting
                    std::vector<float> uvPos(nTex * 3, 0.f), uvNrm(nTex * 3, 0.f);
                    std::vector<uint8_t> uvCov(nTex, 0);
                    for (size_t f = 0; f < nf; ++f) {
                        const uint32_t i0 = tris[f][0], i1 = tris[f][1], i2 = tris[f][2];
                        const double ax = uvS.at(i0, 0) * TW, ay = uvS.at(i0, 1) * TH;
                        const double bx = uvS.at(i1, 0) * TW, by = uvS.at(i1, 1) * TH;
                        const double cx = uvS.at(i2, 0) * TW, cy = uvS.at(i2, 1) * TH;
                        const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                        if (std::abs(area) < 1e-9) continue;
                        const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx}))));
                        const int x1 = std::min(TW - 1, int(std::ceil(std::max({ax, bx, cx}))));
                        const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy}))));
                        const int y1 = std::min(TH - 1, int(std::ceil(std::max({ay, by, cy}))));
                        const Vec3& p0 = pos[i0], &p1 = pos[i1], &p2 = pos[i2];
                        const Vec3& n0 = wNorm[remap[i0]], &n1 = wNorm[remap[i1]], &n2 = wNorm[remap[i2]];
                        for (int y = y0; y <= y1; ++y) {
                            for (int x = x0; x <= x1; ++x) {
                                const double px = x + 0.5, py = y + 0.5;
                                const double wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
                                const double wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
                                const double wc = 1.0 - wa - wb;
                                if (wa < -0.02 || wb < -0.02 || wc < -0.02) continue;
                                const size_t ti = size_t(y) * size_t(TW) + size_t(x);
                                const Vec3 at = p0 * wa + p1 * wb + p2 * wc;
                                const Vec3 n = vunit(n0 * wa + n1 * wb + n2 * wc);
                                uvPos[ti * 3] = float(at.x), uvPos[ti * 3 + 1] = float(at.y), uvPos[ti * 3 + 2] = float(at.z);
                                uvNrm[ti * 3] = float(n.x), uvNrm[ti * 3 + 1] = float(n.y), uvNrm[ti * 3 + 2] = float(n.z);
                                uvCov[ti] = 1;
                            }
                        }
                    }

                    // Harvest cleanest textured 32x32 exemplar swatch directly from unflagged textured UV regions!
                    std::vector<float> linRgb(nTex * 3, 0.f), logRgb(nTex * 3, 0.f);
                    parallelFor(nTex, [&](size_t i) {
                        for (int c = 0; c < 3; ++c) {
                            const float lv = float(std::max(0.005, srgbToLin(colIm.rgba[i * 4 + size_t(c)] / 255.0)));
                            linRgb[i * 3 + size_t(c)] = lv;
                            logRgb[i * 3 + size_t(c)] = std::log(lv);
                        }
                    });
                    constexpr int kSw = 32;
                    int bestX = -1, bestY = -1;
                    double bestScore = -1.0;
                    const int step = std::max(4, TW / 64);
                    for (int wy = 1; wy + kSw < TH - 1; wy += step) {
                        for (int wx = 1; wx + kSw < TW - 1; wx += step) {
                            bool clean = true;
                            double mean[3] = {0, 0, 0}, sq[3] = {0, 0, 0};
                            int cnt = 0;
                            for (int dy = 0; dy < kSw && clean; dy += 2) {
                                for (int dx = 0; dx < kSw; dx += 2) {
                                    const size_t p = size_t(wy + dy) * size_t(TW) + size_t(wx + dx);
                                    if (!uvCov[p] || flatMask[p]) {
                                        clean = false;
                                        break;
                                    }
                                    for (int c = 0; c < 3; ++c) {
                                        const float v = logRgb[p * 3 + size_t(c)];
                                        mean[c] += v, sq[c] += v * v;
                                    }
                                    ++cnt;
                                }
                            }
                            if (!clean || cnt < 64) continue;
                            double var = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                const double mu = mean[c] / cnt;
                                var += std::max(0.0, sq[c] / cnt - mu * mu);
                            }
                            const double rms = std::sqrt(var / 3.0);
                            // Pick a subtle, homogeneous fine-grain swatch (NEVER a high-contrast hair/lace outlier!)
                            if (rms > 0.018 && rms < 0.11) {
                                const double score = 1.0 / (0.015 + std::abs(rms - 0.045));
                                if (score > bestScore) {
                                    bestScore = score;
                                    bestX = wx, bestY = wy;
                                }
                            }
                        }
                    }

                    // Build variance-preserving seamless 32x32 swatch (or organic multi-octave fallback if entire map was flat)
                    std::vector<float> swHf(size_t(kSw * kSw * 3), 0.f);
                    if (bestX >= 0) {
                        std::vector<float> raw(size_t(kSw * kSw * 3), 0.f);
                        double mu[3] = {0, 0, 0};
                        for (int y = 0; y < kSw; ++y)
                            for (int x = 0; x < kSw; ++x) {
                                const size_t p = size_t(bestY + y) * size_t(TW) + size_t(bestX + x);
                                const size_t q = size_t(y) * size_t(kSw) + size_t(x);
                                for (int c = 0; c < 3; ++c) raw[q * 3 + size_t(c)] = logRgb[p * 3 + size_t(c)], mu[c] += raw[q * 3 + size_t(c)];
                            }
                        for (int q = 0; q < kSw * kSw; ++q)
                            for (int c = 0; c < 3; ++c) raw[size_t(q) * 3 + size_t(c)] -= float(mu[c] / double(kSw * kSw));
                        for (int y = 0; y < kSw; ++y) {
                            const float v = (float(y) + 0.5f) / float(kSw);
                            const float sv2 = std::sin(float(kPi) * v) * std::sin(float(kPi) * v), cv2 = 1.f - sv2;
                            const int yh = (y + kSw / 2) % kSw;
                            for (int x = 0; x < kSw; ++x) {
                                const float u = (float(x) + 0.5f) / float(kSw);
                                const float su2 = std::sin(float(kPi) * u) * std::sin(float(kPi) * u), cu2 = 1.f - su2;
                                const int xh = (x + kSw / 2) % kSw;
                                const float wA = su2 * sv2, wB = cu2 * cv2, wC = cu2 * sv2, wD = su2 * cv2;
                                const float invV = std::min(1.85f, 1.f / std::sqrt(std::max(1e-4f, wA * wA + wB * wB + wC * wC + wD * wD)));
                                const size_t qA = size_t(y) * size_t(kSw) + size_t(x);
                                const size_t qB = size_t(yh) * size_t(kSw) + size_t(xh);
                                const size_t qC = size_t(y) * size_t(kSw) + size_t(xh);
                                const size_t qD = size_t(yh) * size_t(kSw) + size_t(x);
                                for (int c = 0; c < 3; ++c) {
                                    const float val = (wA * raw[qA * 3 + size_t(c)] + wB * raw[qB * 3 + size_t(c)] +
                                                       wC * raw[qC * 3 + size_t(c)] + wD * raw[qD * 3 + size_t(c)]) * invV;
                                    swHf[qA * 3 + size_t(c)] = std::clamp(val, -0.10f, 0.10f);
                                }
                            }
                        }
                    } else {
                        for (int y = 0; y < kSw; ++y)
                            for (int x = 0; x < kSw; ++x) {
                                uint32_t h = uint32_t(x) * 374761393u ^ uint32_t(y) * 668265263u;
                                h = (h ^ (h >> 13)) * 1274126177u;
                                const float g = (float(h & 0xFFFFu) * (2.f / 65535.f) - 1.f) * 0.16f;
                                const size_t q = size_t(y) * size_t(kSw) + size_t(x);
                                swHf[q * 3] = g, swHf[q * 3 + 1] = g * 0.95f, swHf[q * 3 + 2] = g * 0.85f;
                            }
                    }

                    auto sampleSw = [&](float u, float v, float outH[3]) {
                        const float fx = (u - std::floor(u)) * float(kSw);
                        const float fy = (v - std::floor(v)) * float(kSw);
                        const int x0 = int(std::floor(fx)) & (kSw - 1), y0 = int(std::floor(fy)) & (kSw - 1);
                        const int x1 = (x0 + 1) & (kSw - 1), y1 = (y0 + 1) & (kSw - 1);
                        const float tx = fx - std::floor(fx), ty = fy - std::floor(fy);
                        const float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty), w01 = (1.f - tx) * ty, w11 = tx * ty;
                        const size_t i00 = size_t(y0) * size_t(kSw) + size_t(x0);
                        const size_t i10 = size_t(y0) * size_t(kSw) + size_t(x1);
                        const size_t i01 = size_t(y1) * size_t(kSw) + size_t(x0);
                        const size_t i11 = size_t(y1) * size_t(kSw) + size_t(x1);
                        for (int c = 0; c < 3; ++c)
                            outH[c] = w00 * swHf[i00 * 3 + size_t(c)] + w10 * swHf[i10 * 3 + size_t(c)] +
                                      w01 * swHf[i01 * 3 + size_t(c)] + w11 * swHf[i11 * 3 + size_t(c)];
                    };

                    const float invTile = 1.0f / std::max(0.032f, 0.055f * float(bodyH));
                    std::atomic<size_t> repainted{0};
                    parallelFor(nTex, [&](size_t i) {
                        if (!uvCov[i] || !flatMask[i]) return;
                        const float px = uvPos[i * 3], py = uvPos[i * 3 + 1], pz = uvPos[i * 3 + 2];
                        const float nx = uvNrm[i * 3], ny = uvNrm[i * 3 + 1], nz = uvNrm[i * 3 + 2];
                        float wx = nx * nx * nx * nx, wy = ny * ny * ny * ny, wz = nz * nz * nz * nz;
                        const float ws = wx + wy + wz;
                        if (ws > 1e-6f) wx /= ws, wy /= ws, wz /= ws;
                        else wx = wy = wz = 1.f / 3.f;
                        const float triB = std::min(1.38f, 1.f / std::sqrt(std::max(0.33f, wx * wx + wy * wy + wz * wz)));
                        float hx[3], hy[3], hz[3];
                        sampleSw(pz * invTile + 0.13f, py * invTile + 0.37f, hx);
                        sampleSw(px * invTile + 0.61f, pz * invTile + 0.23f, hy);
                        sampleSw(px * invTile + 0.41f, py * invTile + 0.79f, hz);
                        for (int c = 0; c < 3; ++c) {
                            const float det = std::clamp((wx * hx[c] + wy * hy[c] + wz * hz[c]) * triB, -0.10f, 0.10f);
                            const double outLin = std::clamp(double(linRgb[i * 3 + size_t(c)]) * std::exp(double(det)), 0.005, 0.96);
                            colIm.rgba[i * 4 + size_t(c)] = linToSrgb8(outLin);
                        }
                        repainted.fetch_add(1, std::memory_order_relaxed);
                    });
                    if (repainted.load() > 0) {
                        ed.replaceImage(colImgIdx, detail::png(size_t(TW), size_t(TH), 4, 8, colIm.rgba), "image/png");
                        flatTexelsRepainted += repainted.load();
                    }
                }
            }
        }
    }

    const std::string tmpOut = outGlb + ".complete.tmp.glb";
    if (const auto parent = fs::path(outGlb).parent_path(); !parent.empty()) fs::create_directories(parent);
    ed.write(tmpOut);
    forge::renameReplacing(tmpOut, outGlb);

    return {{"clay_vertices_polished", clayVerticesPolished},
            {"flat_texels_repainted", flatTexelsRepainted},
            {"ao_baked", aoBaked},
            {"output", outGlb}};
}

} // namespace

nlohmann::json auditAndCompleteModel(const std::string& glbPath, const CompletenessOptions& options) {
    if (!fs::exists(glbPath)) throw std::invalid_argument("complete-audit: model not found: " + glbPath);
    const int maxPasses = std::clamp(options.passes, 1, 4);
    const int tilePx = std::clamp(options.tileSizePx, 128, 640);
    if (!options.outDir.empty()) fs::create_directories(options.outDir);

    std::string activeModel = glbPath;
    std::string repairTarget = options.fixOutPath;
    if (repairTarget.empty() && maxPasses > 1) {
        const fs::path base = options.outDir.empty() ? fs::path(glbPath).parent_path() : fs::path(options.outDir);
        repairTarget = (base / (fs::path(glbPath).stem().string() + ".completed.glb")).string();
    }

    J passHistory = J::array();
    J finalReport;
    std::vector<std::string> latestSheets;

    for (int pass = 1; pass <= maxPasses; ++pass) {
        const ReviewScene scene = loadReviewScene(activeModel, true);
        const Bounds bounds = sceneBounds(scene);
        const std::vector<CornerShot> rig = build24CornerRig(scene, bounds);
        const MeshTopologyStats geom = analyzeMeshGeometry(scene, bounds);
        const MaterialAoStats matStats = inspectMaterialMaps(activeModel);
        const J surfCheck = checkSurface(activeModel);

        std::vector<CornerMetrics> corners(rig.size());
        parallelFor(rig.size(), [&](size_t i) {
            corners[i] = inspectCorner(scene, rig[i], tilePx, geom.spikyVertexMask);
        });

        // Aggregate 24-corner metrics (coverage-weighted)
        double totCov = 0, sumFlat = 0, sumBleed = 0, sumGhost = 0, sumSpike = 0, sumPin = 0, sumNrm = 0;
        std::vector<std::array<float, 2>> allFlatUVs;
        J hotspots = J::array();
        J perCorner = J::array();
        for (const auto& cm : corners) {
            const double w = double(cm.coveredPx);
            totCov += w;
            sumFlat += w * cm.flatFillFrac;
            sumBleed += w * cm.colorBleedFrac;
            sumGhost += w * cm.ghostScore;
            sumSpike += w * cm.claySpikeFrac;
            sumPin += w * cm.pinholeFrac;
            sumNrm += w * cm.normalReliefFrac;
            allFlatUVs.insert(allFlatUVs.end(), cm.flatUVs.begin(), cm.flatUVs.end());

            perCorner.push_back({
                {"id", cm.id},
                {"covered_px", cm.coveredPx},
                {"flat_fill_fraction", r4(cm.flatFillFrac)},
                {"color_bleed_seams", r4(cm.colorBleedFrac)},
                {"ghosting_score", r4(cm.ghostScore)},
                {"clay_roughness_artifacts", r4(cm.claySpikeFrac)},
                {"normal_relief_activity", r4(cm.normalReliefFrac)},
                {"pinhole_fraction", r4(cm.pinholeFrac)},
            });
            if (cm.hasHotspot && (cm.flatFillFrac > 0.08 || cm.colorBleedFrac > 0.05 || cm.claySpikeFrac > 0.06)) {
                hotspots.push_back({
                    {"corner", cm.id},
                    {"bbox_min_m", {r3(cm.hotLo.x), r3(cm.hotLo.y), r3(cm.hotLo.z)}},
                    {"bbox_max_m", {r3(cm.hotHi.x), r3(cm.hotHi.y), r3(cm.hotHi.z)}},
                    {"flat_fill_fraction", r4(cm.flatFillFrac)},
                    {"color_bleed_seams", r4(cm.colorBleedFrac)},
                    {"clay_roughness_artifacts", r4(cm.claySpikeFrac)},
                });
            }
        }
        const double invW = totCov > 0 ? 1.0 / totCov : 0.0;
        const double flatFill = sumFlat * invW;
        const double bleedSeams = sumBleed * invW;
        const double ghostScore = sumGhost * invW;
        const double clayRough = std::max(geom.clayRoughnessFrac, sumSpike * invW);
        const double pinholeMean = sumPin * invW;
        const double overhangSep = std::clamp(1.0 - 40.0 * pinholeMean - (geom.openEdges > 0 ? 0.25 : 0.0), 0.0, 1.0);
        const double aoMatCoh = std::clamp(0.65 * matStats.coherenceScore + 0.35 * std::clamp((sumNrm * invW) / 0.25, 0.0, 1.0), 0.0, 1.0);

        size_t surfaceHoles = 0;
        if (surfCheck.contains("parts") && surfCheck["parts"].is_array()) {
            for (const auto& pt : surfCheck["parts"]) surfaceHoles += pt.value("holes", size_t(0));
        }

        const bool meshClean = (surfaceHoles == 0 && geom.openEdges == 0 && geom.nonManifoldEdges == 0 &&
                                geom.flippedEdges == 0 && geom.zeroAreaFaces == 0 && geom.pieces == 1);
        const bool passFlat = flatFill <= 0.08;
        const bool passBleed = bleedSeams <= 0.05;
        const bool passGhost = ghostScore <= 0.06;
        const bool passClay = clayRough <= 0.06 && meshClean;
        const bool passExt = geom.extremityHealth >= 0.85;
        const bool passOverhang = overhangSep >= 0.75;
        const bool passAoMat = aoMatCoh >= 0.75;
        const bool ready = passFlat && passBleed && passGhost && passClay && passExt && passOverhang && passAoMat;

        latestSheets.clear();
        if (options.renderSheets && !options.outDir.empty()) {
            const std::string passDir = (maxPasses > 1)
                                            ? (fs::path(options.outDir) / ("pass-" + std::to_string(pass))).string()
                                            : options.outDir;
            fs::create_directories(passDir);
            writeContactSheets(corners, tilePx, passDir, latestSheets);
            // Also keep latest sheets directly at options.outDir root so AI agents always have fixed paths!
            if (passDir != options.outDir) {
                for (const auto& sp : latestSheets) {
                    std::error_code ec;
                    fs::copy_file(sp, fs::path(options.outDir) / fs::path(sp).filename(),
                                  fs::copy_options::overwrite_existing, ec);
                }
            }
        }

        J gates = {
            {"flat_fill_fraction", {{"value", r4(flatFill)}, {"threshold", "<= 0.08"}, {"pass", passFlat}}},
            {"color_bleed_seams", {{"value", r4(bleedSeams)}, {"threshold", "<= 0.05"}, {"pass", passBleed}}},
            {"ghosting_score", {{"value", r4(ghostScore)}, {"threshold", "<= 0.06"}, {"pass", passGhost}}},
            {"clay_roughness_artifacts", {{"value", r4(clayRough)}, {"threshold", "<= 0.06 and mesh_clean"}, {"pass", passClay}}},
            {"extremity_finger_health", {{"value", r4(geom.extremityHealth)}, {"threshold", ">= 0.85"}, {"pass", passExt}}},
            {"overhang_hem_separation", {{"value", r4(overhangSep)}, {"threshold", ">= 0.75"}, {"pass", passOverhang}}},
            {"ao_and_material_coherence", {{"value", r4(aoMatCoh)}, {"threshold", ">= 0.75"}, {"pass", passAoMat}}},
        };
        J meshHealth = {
            {"triangles", geom.triangles},
            {"holes", surfaceHoles},
            {"open_edges", geom.openEdges},
            {"non_manifold_edges", geom.nonManifoldEdges},
            {"flipped_edges", geom.flippedEdges},
            {"zero_area_faces", geom.zeroAreaFaces},
            {"pieces", geom.pieces},
            {"clean", meshClean},
        };
        J matHealth = {
            {"has_occlusion_texture", matStats.hasOcclusionTexture},
            {"has_normal_texture", matStats.hasNormalTexture},
            {"ao_std", r4(matStats.aoStd)},
            {"normal_relief_std", r4(matStats.normalReliefStd)},
        };

        J passEntry = {
            {"pass", pass},
            {"model", activeModel},
            {"ready_for_user", ready},
            {"gates", gates},
            {"mesh", meshHealth},
            {"material_maps", matHealth},
            {"hotspot_count", hotspots.size()},
            {"sheets", latestSheets},
        };

        const bool shouldRepair = (pass < maxPasses) && (!ready || options.forceRepair) && !repairTarget.empty();
        if (shouldRepair) {
            const bool needClay = !passClay || !passExt || clayRough > 0.002 || geom.extremityHealth < 0.99 || options.forceRepair;
            const bool needTex = !passFlat || !passBleed || (options.forceRepair && !allFlatUVs.empty());
            const bool needAo = !matStats.hasOcclusionTexture || matStats.aoStd < 0.015 || !passAoMat;
            passEntry["repair"] = applyTargetedCompletionRepair(activeModel, repairTarget, allFlatUVs, needClay, needTex, needAo);
            activeModel = repairTarget;
        }
        passHistory.push_back(passEntry);

        J sheetRootPaths = J::array();
        if (options.renderSheets && !options.outDir.empty()) {
            for (const char* nm : {"sheet_A_top_head.png", "sheet_B_extremities.png", "sheet_C_core_pockets.png", "sheet_D_rear_base.png"})
                sheetRootPaths.push_back((fs::path(options.outDir) / nm).string());
        }
        J failedGates = J::array();
        for (auto it = gates.begin(); it != gates.end(); ++it)
            if (!it.value().value("pass", false)) failedGates.push_back(it.key());

        J walkthrough = {
            {"step_1_inspect_sheets",
             "Open and visually inspect ALL 4 rendered 24-corner contact sheets (Clay | Lit PBR | Defect Heatmap) before approving the model: "
             "sheet_A_top_head.png (face/under-chin/crown), sheet_B_extremities.png (hands/fingers/dorsal/side), "
             "sheet_C_core_pockets.png (chest/armpits/crotch/inner thighs), sheet_D_rear_base.png (shell/overhangs/legs/feet)."},
            {"step_2_review_gates",
             failedGates.empty()
                 ? "All 7 objective completeness gates passed. Confirm visually across all 4 sheets that no subtle artifacts, ghosting, flat-filled patches, or unnatural fingers remain."
                 : "Failed gates require repair before showing the user: check `hotspots` for 3D bounding boxes and rerun `complete-audit --passes 2 --fix-out FIXED.glb` or fix the upstream geometry/paint pass."},
            {"step_3_iterate_before_user",
             ready ? "READY FOR USER (subject to visual sign-off on all 4 sheets)."
                   : "NOT READY FOR USER: fix failed gates and re-run `complete-audit` until ready_for_user == true."},
            {"contact_sheets", sheetRootPaths},
            {"failed_gates", failedGates},
        };

        finalReport = {
            {"schema", "forge.complete-audit/1"},
            {"ok", true},
            {"source_model", glbPath},
            {"final_model", activeModel},
            {"passes_run", pass},
            {"ready_for_user", ready},
            {"gates", gates},
            {"mesh", meshHealth},
            {"material_maps", matHealth},
            {"hotspots", hotspots},
            {"corners", perCorner},
            {"pass_history", passHistory},
            {"agent_walkthrough", walkthrough},
        };

        if (ready && !options.forceRepair) break;
    }

    if (!options.outDir.empty()) {
        std::ofstream out(fs::path(options.outDir) / "completeness-report.json");
        out << finalReport.dump(2) << "\n";
    }
    return finalReport;
}

} // namespace forge
