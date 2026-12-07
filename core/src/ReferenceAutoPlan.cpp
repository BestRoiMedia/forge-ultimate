#include "forge/ReferenceAutoPlan.hpp"
#include "BodySections.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace forge {
namespace {

using J = nlohmann::json;
using XY = std::array<double, 2>;
constexpr double kPi = 3.14159265358979323846;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
double round2(double v) { return std::round(v * 100.0) / 100.0; }

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 vUnit(Vec3 a) {
    const double n = std::sqrt(vDot(a, a));
    return n > 1e-18 ? vScale(a, 1.0 / n) : Vec3{0, 0, 1};
}

struct CamBasis {
    Vec3 right, up, toward;
};

CamBasis camBasisOf(const ReviewCamera& cam) {
    CamBasis b;
    b.toward = vUnit(cam.towardCamera);
    b.right = vUnit(vCross(cam.up, b.toward));
    b.up = vCross(b.toward, b.right);
    return b;
}

double cameraYawDeg(const ReviewCamera& cam) {
    return std::atan2(cam.towardCamera.x, cam.towardCamera.z) * 180.0 / kPi;
}

std::string lowerAscii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

struct Lab {
    float L{}, a{}, b{};
};

float srgbToLin(uint8_t u) {
    const float v = float(u) / 255.0f;
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

Lab rgbToLab(uint8_t r, uint8_t g, uint8_t b) {
    const float rl = srgbToLin(r), gl = srgbToLin(g), bl = srgbToLin(b);
    const float x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / 0.95047f;
    const float y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
    const float z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / 1.08883f;
    auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f); };
    const float fx = f(x), fy = f(y), fz = f(z);
    return {116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz)};
}

double labDist(Lab p, Lab q) {
    const double dL = p.L - q.L, da = 1.45 * double(p.a - q.a), db = 1.45 * double(p.b - q.b);
    return std::sqrt(dL * dL + da * da + db * db);
}

std::vector<float> blurFloat(const std::vector<float>& in, int w, int h, double sigma) {
    if (sigma <= 0.0 || w <= 0 || h <= 0) return in;
    const int rad = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> kern(size_t(rad * 2 + 1));
    float ksum = 0.f;
    for (int i = -rad; i <= rad; ++i) {
        kern[size_t(i + rad)] = float(std::exp(-0.5 * double(i * i) / (sigma * sigma)));
        ksum += kern[size_t(i + rad)];
    }
    for (float& v : kern) v /= ksum;
    std::vector<float> tmp(in.size(), 0.f), out(in.size(), 0.f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int k = -rad; k <= rad; ++k)
                acc += kern[size_t(k + rad)] * in[size_t(y) * size_t(w) + size_t(std::clamp(x + k, 0, w - 1))];
            tmp[size_t(y) * size_t(w) + size_t(x)] = acc;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int k = -rad; k <= rad; ++k)
                acc += kern[size_t(k + rad)] * tmp[size_t(std::clamp(y + k, 0, h - 1)) * size_t(w) + size_t(x)];
            out[size_t(y) * size_t(w) + size_t(x)] = acc;
        }
    return out;
}

std::vector<float> chamferToZero(const std::vector<uint8_t>& mask, int w, int h) {
    const float inf = 1e9f, d1 = 1.0f, d2 = 1.41421356f;
    std::vector<float> d(mask.size(), 0.f);
    for (size_t i = 0; i < mask.size(); ++i) d[i] = mask[i] ? inf : 0.f;
    auto at = [&](int x, int y) -> float { return (x < 0 || y < 0 || x >= w || y >= h) ? 0.f : d[size_t(y) * size_t(w) + size_t(x)]; };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float& v = d[size_t(y) * size_t(w) + size_t(x)];
            v = std::min({v, at(x - 1, y) + d1, at(x, y - 1) + d1, at(x - 1, y - 1) + d2, at(x + 1, y - 1) + d2});
        }
    for (int y = h - 1; y >= 0; --y)
        for (int x = w - 1; x >= 0; --x) {
            float& v = d[size_t(y) * size_t(w) + size_t(x)];
            v = std::min({v, at(x + 1, y) + d1, at(x, y + 1) + d1, at(x + 1, y + 1) + d2, at(x - 1, y + 1) + d2});
        }
    return d;
}

struct EdgeMaps {
    std::vector<Lab> lab;
    std::vector<float> L01;
    std::vector<float> edge;
    std::vector<float> gx, gy;
};

EdgeMaps computeEdgeMaps(const std::vector<uint8_t>& rgba, int w, int h) {
    EdgeMaps m;
    const size_t n = size_t(w) * size_t(h);
    m.lab.resize(n);
    m.L01.resize(n);
    std::vector<float> aCh(n), bCh(n);
    for (size_t i = 0; i < n; ++i) {
        const Lab c = rgbToLab(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]);
        m.lab[i] = c;
        m.L01[i] = std::clamp(c.L / 100.0f, 0.0f, 1.0f);
        aCh[i] = c.a;
        bCh[i] = c.b;
    }
    const auto Ls = blurFloat(m.L01, w, h, 0.9);
    const auto as = blurFloat(aCh, w, h, 1.0);
    const auto bs = blurFloat(bCh, w, h, 1.0);
    m.edge.assign(n, 0.f);
    m.gx.assign(n, 0.f);
    m.gy.assign(n, 0.f);
    for (int y = 1; y + 1 < h; ++y) {
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const float lx = 0.5f * (Ls[i + 1] - Ls[i - 1]);
            const float ly = 0.5f * (Ls[i + size_t(w)] - Ls[i - size_t(w)]);
            const float denom = Ls[i] + 0.12f;
            const float relL = std::hypot(lx, ly) / denom;
            const float cx = 0.5f * (as[i + 1] - as[i - 1]);
            const float cy = 0.5f * (as[i + size_t(w)] - as[i - size_t(w)]);
            const float dx = 0.5f * (bs[i + 1] - bs[i - 1]);
            const float dy = 0.5f * (bs[i + size_t(w)] - bs[i - size_t(w)]);
            const float relC = std::sqrt(cx * cx + cy * cy + dx * dx + dy * dy) / 38.0f;
            m.gx[i] = lx / denom;
            m.gy[i] = ly / denom;
            m.edge[i] = std::clamp(std::max(relL, 0.75f * relL + 0.55f * relC), 0.0f, 1.5f);
        }
    }
    return m;
}

bool pointInPolyXY(const std::vector<XY>& poly, double x, double y) {
    bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const XY& a = poly[j];
        const XY& b = poly[i];
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
    }
    return inside;
}

double ptSegDist(XY p, XY a, XY b) {
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    const double l2 = dx * dx + dy * dy;
    const double t = l2 > 1e-12 ? std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2, 0.0, 1.0) : 0.0;
    return std::hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

void rdpOpen(const std::vector<XY>& pts, size_t lo, size_t hi, double eps, std::vector<uint8_t>& keep) {
    if (hi <= lo + 1) return;
    double maxD = -1.0;
    size_t best = lo;
    for (size_t i = lo + 1; i < hi; ++i) {
        const double d = ptSegDist(pts[i], pts[lo], pts[hi]);
        if (d > maxD) {
            maxD = d;
            best = i;
        }
    }
    if (maxD > eps) {
        keep[best] = 1;
        rdpOpen(pts, lo, best, eps, keep);
        rdpOpen(pts, best, hi, eps, keep);
    }
}

std::vector<XY> simplifyOpenPolyline(const std::vector<XY>& pts, double eps) {
    if (pts.size() <= 2) return pts;
    std::vector<uint8_t> keep(pts.size(), 0);
    keep.front() = keep.back() = 1;
    rdpOpen(pts, 0, pts.size() - 1, eps, keep);
    std::vector<XY> out;
    for (size_t i = 0; i < pts.size(); ++i)
        if (keep[i]) out.push_back(pts[i]);
    return out;
}

std::vector<XY> simplifyClosedPolygon(const std::vector<XY>& loop, double eps) {
    if (loop.size() <= 6) return loop;
    size_t i0 = 0, i1 = loop.size() / 2;
    double bestSpan = -1.0;
    for (size_t i = 0; i < loop.size(); i += std::max<size_t>(1, loop.size() / 24)) {
        for (size_t j = i + 1; j < loop.size(); j += std::max<size_t>(1, loop.size() / 24)) {
            const double d = std::hypot(loop[j][0] - loop[i][0], loop[j][1] - loop[i][1]);
            if (d > bestSpan) {
                bestSpan = d;
                i0 = i;
                i1 = j;
            }
        }
    }
    std::vector<XY> half1, half2;
    for (size_t k = i0; k <= i1; ++k) half1.push_back(loop[k]);
    for (size_t k = i1; k < loop.size(); ++k) half2.push_back(loop[k]);
    for (size_t k = 0; k <= i0; ++k) half2.push_back(loop[k]);
    const auto s1 = simplifyOpenPolyline(half1, eps);
    const auto s2 = simplifyOpenPolyline(half2, eps);
    std::vector<XY> merged;
    for (size_t k = 0; k + 1 < s1.size(); ++k) merged.push_back(s1[k]);
    for (size_t k = 0; k + 1 < s2.size(); ++k) merged.push_back(s2[k]);
    if (merged.size() < 4 && loop.size() >= 4) {
        merged.clear();
        const size_t step = std::max<size_t>(1, loop.size() / 8);
        for (size_t k = 0; k < loop.size(); k += step) merged.push_back(loop[k]);
    }
    return merged;
}

// Extract the longest outer directed pixel-corner boundary loop around `mask == 1`.
std::vector<XY> traceBinaryMaskOuterContour(const std::vector<uint8_t>& mask, int w, int h, double offsetX, double offsetY) {
    const int gw = w + 1;
    // Directed half-edges on the (w+1) x (h+1) pixel corner lattice with `mask == 1` on the right/interior.
    std::map<int, std::vector<int>> adj;
    auto vid = [&](int x, int y) { return y * gw + x; };
    auto at = [&](int x, int y) -> bool { return x >= 0 && y >= 0 && x < w && y < h && mask[size_t(y) * size_t(w) + size_t(x)] != 0; };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (!at(x, y)) continue;
            if (!at(x, y - 1)) adj[vid(x, y)].push_back(vid(x + 1, y));         // top edge: right
            if (!at(x + 1, y)) adj[vid(x + 1, y)].push_back(vid(x + 1, y + 1)); // right edge: down
            if (!at(x, y + 1)) adj[vid(x + 1, y + 1)].push_back(vid(x, y + 1)); // bottom edge: left
            if (!at(x - 1, y)) adj[vid(x, y + 1)].push_back(vid(x, y));         // left edge: up
        }
    }
    std::set<std::pair<int, int>> used;
    std::vector<XY> bestLoop;
    double bestArea = -1.0;
    for (const auto& [startV, outs] : adj) {
        for (int secondV : outs) {
            if (used.count({startV, secondV})) continue;
            std::vector<XY> loop;
            int prev = startV, cur = secondV;
            used.insert({prev, cur});
            loop.push_back({offsetX + double(prev % gw), offsetY + double(prev / gw)});
            int guard = 0;
            while (cur != startV && guard++ < w * h * 4 + 32) {
                loop.push_back({offsetX + double(cur % gw), offsetY + double(cur / gw)});
                const auto it = adj.find(cur);
                if (it == adj.end() || it->second.empty()) break;
                int nextV = -1;
                // Prefer right-hand turn to keep outer Jordan loop non-crossing at saddle corners.
                const int dxIn = (cur % gw) - (prev % gw), dyIn = (cur / gw) - (prev / gw);
                int bestTurn = -99;
                for (int cand : it->second) {
                    if (used.count({cur, cand})) continue;
                    const int dxOut = (cand % gw) - (cur % gw), dyOut = (cand / gw) - (cur / gw);
                    const int crossZ = dxIn * dyOut - dyIn * dxOut;
                    const int dotZ = dxIn * dxOut + dyIn * dyOut;
                    const int rank = crossZ > 0 ? 3 : (dotZ > 0 ? 2 : (crossZ < 0 ? 1 : 0));
                    if (rank > bestTurn) {
                        bestTurn = rank;
                        nextV = cand;
                    }
                }
                if (nextV < 0) break;
                used.insert({cur, nextV});
                prev = cur;
                cur = nextV;
            }
            if (loop.size() >= 4 && cur == startV) {
                double area2 = 0.0;
                for (size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++)
                    area2 += loop[j][0] * loop[i][1] - loop[i][0] * loop[j][1];
                const double absA = 0.5 * std::abs(area2);
                if (absA > bestArea) {
                    bestArea = absA;
                    bestLoop = std::move(loop);
                }
            }
        }
    }
    return simplifyClosedPolygon(bestLoop, 1.55);
}

// Tiny 3x5 bitmap glyphs for crisp `[ID]` and `P1`/`P2` Set-of-Mark badges.
const char* glyph3x5(char c) {
    switch (c) {
        case '0': return "111101101101111";
        case '1': return "010110010010111";
        case '2': return "111001111100111";
        case '3': return "111001111001111";
        case '4': return "101101111001001";
        case '5': return "111100111001111";
        case '6': return "111100111101111";
        case '7': return "111001001001001";
        case '8': return "111101111101111";
        case '9': return "111101111001111";
        case 'P': return "111101111100100";
        case 'L': return "100100100100111";
        case 'R': return "110101110101101";
        default: return "000000000000000";
    }
}

void drawBadge(std::vector<uint8_t>& rgb, int W, int H, int cx, int cy, const std::string& text,
               std::array<uint8_t, 3> borderCol, int scale = 2) {
    const int charW = 3 * scale, charH = 5 * scale, gap = scale;
    const int textW = int(text.size()) * (charW + gap) - gap;
    const int padX = 2 * scale, padY = 2 * scale;
    const int x0 = std::clamp(cx - textW / 2 - padX, 1, std::max(1, W - textW - 2 * padX - 2));
    const int y0 = std::clamp(cy - charH / 2 - padY, 1, std::max(1, H - charH - 2 * padY - 2));
    const int x1 = std::min(W - 1, x0 + textW + 2 * padX);
    const int y1 = std::min(H - 1, y0 + charH + 2 * padY);

    auto setPx = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || y < 0 || x >= W || y >= H) return;
        uint8_t* p = &rgb[(size_t(y) * size_t(W) + size_t(x)) * 3];
        p[0] = r, p[1] = g, p[2] = b;
    };

    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const bool border = (x == x0 || x == x1 || y == y0 || y == y1);
            if (border) setPx(x, y, borderCol[0], borderCol[1], borderCol[2]);
            else setPx(x, y, 18, 20, 26);
        }
    }
    for (size_t i = 0; i < text.size(); ++i) {
        const char* g = glyph3x5(text[i]);
        const int gx0 = x0 + padX + int(i) * (charW + gap);
        const int gy0 = y0 + padY;
        for (int k = 0; k < 15; ++k) {
            if (g[k] != '1') continue;
            const int rx = (k % 3) * scale, ry = (k / 3) * scale;
            for (int sy = 0; sy < scale; ++sy)
                for (int sx = 0; sx < scale; ++sx) setPx(gx0 + rx + sx, gy0 + ry + sy, 252, 252, 255);
        }
    }
}

void drawLineRGB(std::vector<uint8_t>& rgb, int W, int H, int x0, int y0, int x1, int y1,
                 std::array<uint8_t, 3> col, int radius = 0) {
    const int steps = std::max(1, std::max(std::abs(x1 - x0), std::abs(y1 - y0)));
    for (int s = 0; s <= steps; ++s) {
        const int x = int(std::lround(x0 + (x1 - x0) * double(s) / steps));
        const int y = int(std::lround(y0 + (y1 - y0) * double(s) / steps));
        for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
                const int xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                uint8_t* p = &rgb[(size_t(yy) * size_t(W) + size_t(xx)) * 3];
                p[0] = col[0], p[1] = col[1], p[2] = col[2];
            }
    }
}

std::array<uint8_t, 3> paletteColor(int id) {
    static const std::array<std::array<uint8_t, 3>, 10> kColors = {{
        {255, 214, 64},  {84, 226, 255},  {255, 118, 118}, {126, 244, 148}, {226, 152, 255},
        {255, 174, 82},  {110, 184, 255}, {255, 134, 198}, {182, 240, 96},  {120, 242, 214},
    }};
    return kColors[size_t(std::max(0, id)) % kColors.size()];
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Height-Normalized Relief & Semantic Material-Class Lockout Presets
// ---------------------------------------------------------------------------

EquipmentReliefPreset equipmentReliefPreset(const std::string& rawKind, double heightM,
                                            double localContrast01, double reliefScale) {
    const std::string kind = lowerAscii(rawKind);
    const double sH = std::clamp(heightM / 1.78, 0.25, 3.0);
    const double cMod = std::clamp(0.82 + 0.36 * std::clamp(localContrast01, 0.0, 1.0), 0.75, 1.25);
    const double rScale = std::clamp(reliefScale, 0.25, 2.5);
    const double k = sH * cMod * rScale;

    if (kind == "carapace_scute" || kind == "scute_relief" || kind == "carapace")
        return {kind, round3(3.4 * k), round3(3.8 * k), round3(k)};
    if (kind == "armor_plate" || kind == "plate_facets" || kind == "plate")
        return {kind, round3(3.5 * k), round3(1.5 * k), round3(k)};
    if (kind == "leather_strap" || kind == "torso_strap" || kind == "strap")
        return {kind, round3(4.4 * k), round3(1.2 * sH), round3(k)};
    if (kind == "carrier_belt" || kind == "carrier_face" || kind == "belt")
        return {kind, round3(5.4 * k), round3(0.9 * sH), round3(k)};
    if (kind == "pouch_flap" || kind == "rolled_flap" || kind == "flap")
        return {kind, round3(4.6 * k), round3(2.4 * sH), round3(k)};
    if (kind == "limb_wrap" || kind == "cloth_wrap" || kind == "wrap")
        return {kind, round3(2.1 * k), round3(0.95 * k), round3(k)};
    if (kind == "hood_opening" || kind == "hood_recess" || kind == "hood")
        return {kind, round3(3.2 * k), round3(16.0 * k), round3(k)};
    if (kind == "conforming_cloth" || kind == "conforming_folds" || kind == "scarf")
        return {kind, round3(3.2 * k), round3(1.8 * k), round3(k)};
    if (kind == "buckle_hardware" || kind == "buckle" || kind == "hardware")
        return {kind, round3(5.0 * sH), round3(2.5 * sH), round3(sH)};
    if (kind == "retainer_loop" || kind == "retainer")
        return {kind, round3(4.8 * sH), round3(42.0 * sH), round3(sH)};
    if (kind == "rigid_pouch" || kind == "pouch")
        return {kind, round3(34.0 * k), round3(2.0 * sH), round3(k)};
    return {kind, round3(3.0 * k), round3(1.2 * k), round3(k)};
}

MaterialLockoutPreset materialLockoutPreset(const std::string& rawClass) {
    const std::string m = lowerAscii(rawClass);
    if (m == "brass_hardware" || m == "gold_hardware" || m == "bronze_hardware" || m == "brass" || m == "gold")
        return {m, "metal", 0.34, 0.85, 0.90, true};
    if (m == "steel_metal" || m == "iron_hardware" || m == "metal" || m == "steel" || m == "blade_metal")
        return {m, "metal", 0.30, 0.88, 0.92, true};
    if (m == "skin" || m == "olive_skin" || m == "flesh")
        return {m, "skin", 0.72, 0.0, 0.28, false};
    if (m == "eye_mask" || m == "scar" || m == "face_paint" || m == "facial_marking")
        return {m, "cloth", 0.56, 0.0, 0.34, false};
    if (m == "leather" || m == "strap_leather" || m == "pouch_leather")
        return {m, "leather", 0.68, 0.0, 0.46, false};
    if (m == "wood" || m == "wooden_staff")
        return {m, "wood", 0.74, 0.0, 0.30, false};
    if (m == "keratin_shell" || m == "carapace" || m == "shell" || m == "bone" || m == "horn")
        return {m, "bone", 0.60, 0.0, 0.42, false};
    if (m == "painted_plate" || m == "ochre_plate" || m == "lacquered_armor")
        return {m, "bone", 0.64, 0.0, 0.44, false};
    // Default dielectric cloth / matte surface: strictly non-metallic!
    return {m.empty() ? "cloth" : m, "cloth", 0.84, 0.0, 0.22, false};
}

// ---------------------------------------------------------------------------
// 2. Set-of-Mark Closed Region Decomposition (`segmentViewRegions`)
// ---------------------------------------------------------------------------

nlohmann::json segmentViewRegions(const ReviewView& view, int targetRegions,
                                  std::vector<int>* outLabelMap,
                                  const std::string& overlayPngPath, int overlayZoom) {
    const int w = view.camera.width, h = view.camera.height;
    if (w < 8 || h < 8 || view.rgba.size() != size_t(w) * size_t(h) * 4)
        throw std::invalid_argument("segmentViewRegions: invalid view dimensions or RGBA buffer");

    const std::vector<uint8_t> fig = reviewDrawnFigure(view.rgba, w, h);
    int figTop = h, figBot = 0, figLeft = w, figRight = 0;
    size_t figArea = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (fig[size_t(y) * size_t(w) + size_t(x)]) {
                figTop = std::min(figTop, y);
                figBot = std::max(figBot, y);
                figLeft = std::min(figLeft, x);
                figRight = std::max(figRight, x);
                ++figArea;
            }
    if (figArea < 32) {
        if (outLabelMap) outLabelMap->assign(size_t(w) * size_t(h), 0);
        return {{"view", view.camera.name}, {"region_count", 0}, {"regions", J::array()}};
    }

    const int figH = std::max(16, figBot - figTop + 1);
    const EdgeMaps em = computeEdgeMaps(view.rgba, w, h);
    const std::vector<float> distOut = chamferToZero(fig, w, h);

    // Seed SLIC-like superpixels on adaptive grid + high-contrast hardware/feature islands.
    const int step = std::clamp(int(std::lround(double(figH) / 28.0)), 10, 28);
    struct Cluster {
        double x{}, y{};
        Lab lab{};
        int count{};
    };
    std::vector<Cluster> clusters;
    for (int gy = figTop + step / 2; gy <= figBot; gy += step) {
        for (int gx = figLeft + step / 2; gx <= figRight; gx += step) {
            int bx = -1, by = -1;
            float bestE = 1e9f;
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    const int xx = std::clamp(gx + dx, 0, w - 1), yy = std::clamp(gy + dy, 0, h - 1);
                    const size_t i = size_t(yy) * size_t(w) + size_t(xx);
                    if (!fig[i]) continue;
                    if (em.edge[i] < bestE) {
                        bestE = em.edge[i];
                        bx = xx;
                        by = yy;
                    }
                }
            if (bx >= 0) {
                const Lab c = em.lab[size_t(by) * size_t(w) + size_t(bx)];
                clusters.push_back({double(bx), double(by), c, 1});
            }
        }
    }
    // Add seeds on small warm/metallic or dark-ring interior blobs so buckles/marks aren't missed.
    for (int gy = figTop + 6; gy <= figBot - 6; gy += std::max(6, step / 2)) {
        for (int gx = figLeft + 6; gx <= figRight - 6; gx += std::max(6, step / 2)) {
            const size_t i = size_t(gy) * size_t(w) + size_t(gx);
            if (!fig[i] || distOut[i] < 3.0f) continue;
            const Lab c = em.lab[i];
            const bool warmHighlight = (c.L > 48.0f && c.b > 16.0f && c.a > 2.0f);
            if (!warmHighlight) continue;
            bool nearSeed = false;
            for (const auto& cl : clusters)
                if (std::hypot(cl.x - gx, cl.y - gy) < step * 0.45) {
                    nearSeed = true;
                    break;
                }
            if (!nearSeed) clusters.push_back({double(gx), double(gy), c, 1});
        }
    }
    if (clusters.empty()) {
        for (int y = figTop; y <= figBot && clusters.empty(); ++y)
            for (int x = figLeft; x <= figRight && clusters.empty(); ++x)
                if (fig[size_t(y) * size_t(w) + size_t(x)])
                    clusters.push_back({double(x), double(y), em.lab[size_t(y) * size_t(w) + size_t(x)], 1});
    }

    const size_t Npx = size_t(w) * size_t(h);
    std::vector<int> labels(Npx, -1);
    const double invStep2 = std::pow(17.0 / double(step), 2.0);
    for (int iter = 0; iter < 5; ++iter) {
        std::vector<float> bestD(Npx, 1e30f);
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const auto& cl = clusters[ci];
            const int x0 = std::max(0, int(std::floor(cl.x - 2.0 * step)));
            const int x1 = std::min(w - 1, int(std::ceil(cl.x + 2.0 * step)));
            const int y0 = std::max(0, int(std::floor(cl.y - 2.0 * step)));
            const int y1 = std::min(h - 1, int(std::ceil(cl.y + 2.0 * step)));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const size_t p = size_t(y) * size_t(w) + size_t(x);
                    if (!fig[p]) continue;
                    const double dL = em.lab[p].L - cl.lab.L;
                    const double da = em.lab[p].a - cl.lab.a;
                    const double db = em.lab[p].b - cl.lab.b;
                    const double dxy2 = (x - cl.x) * (x - cl.x) + (y - cl.y) * (y - cl.y);
                    // Sample 3 chord points to penalize crossing strong ink/contrast boundaries.
                    float maxE = 0.f;
                    for (double t : {0.3, 0.55, 0.8}) {
                        const int mx = std::clamp(int(std::lround(cl.x + (x - cl.x) * t)), 0, w - 1);
                        const int my = std::clamp(int(std::lround(cl.y + (y - cl.y) * t)), 0, h - 1);
                        maxE = std::max(maxE, em.edge[size_t(my) * size_t(w) + size_t(mx)]);
                    }
                    const float cost = float(dL * dL + 2.1 * (da * da + db * db) + invStep2 * dxy2 + 280.0 * double(maxE * maxE));
                    if (cost < bestD[p]) {
                        bestD[p] = cost;
                        labels[p] = int(ci);
                    }
                }
            }
        }
        // Update cluster centers.
        std::vector<double> sx(clusters.size(), 0), sy(clusters.size(), 0), sL(clusters.size(), 0), sa(clusters.size(), 0), sb(clusters.size(), 0);
        std::vector<int> cnt(clusters.size(), 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t p = size_t(y) * size_t(w) + size_t(x);
                const int c = labels[p];
                if (c < 0) continue;
                sx[size_t(c)] += x;
                sy[size_t(c)] += y;
                sL[size_t(c)] += em.lab[p].L;
                sa[size_t(c)] += em.lab[p].a;
                sb[size_t(c)] += em.lab[p].b;
                cnt[size_t(c)] += 1;
            }
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            if (cnt[ci] > 0) {
                clusters[ci].x = sx[ci] / cnt[ci];
                clusters[ci].y = sy[ci] / cnt[ci];
                clusters[ci].lab = {float(sL[ci] / cnt[ci]), float(sa[ci] / cnt[ci]), float(sb[ci] / cnt[ci])};
                clusters[ci].count = cnt[ci];
            }
        }
    }

    // Assign any unreached `fig` pixels via BFS from labeled neighbors.
    std::queue<size_t> fillQ;
    for (size_t i = 0; i < Npx; ++i)
        if (fig[i] && labels[i] >= 0) fillQ.push(i);
    const int dx4[4] = {1, -1, 0, 0}, dy4[4] = {0, 0, 1, -1};
    while (!fillQ.empty()) {
        const size_t cur = fillQ.front();
        fillQ.pop();
        const int x = int(cur % size_t(w)), y = int(cur / size_t(w));
        for (int k = 0; k < 4; ++k) {
            const int nx = x + dx4[k], ny = y + dy4[k];
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            const size_t np = size_t(ny) * size_t(w) + size_t(nx);
            if (fig[np] && labels[np] < 0) {
                labels[np] = labels[cur];
                fillQ.push(np);
            }
        }
    }

    // Relabel into 4-connected components `1..C` (`0` = background) and absorb tiny speckles.
    std::vector<int> comp(Npx, 0);
    int numComp = 0;
    std::vector<int> compArea(1, 0);
    std::vector<Lab> compLab(1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t start = size_t(y) * size_t(w) + size_t(x);
            if (!fig[start] || comp[start] != 0) continue;
            const int srcL = labels[start];
            const int cid = ++numComp;
            std::queue<size_t> q;
            q.push(start);
            comp[start] = cid;
            int count = 0;
            double sL = 0, sa = 0, sb = 0;
            while (!q.empty()) {
                const size_t p = q.front();
                q.pop();
                ++count;
                sL += em.lab[p].L;
                sa += em.lab[p].a;
                sb += em.lab[p].b;
                const int px = int(p % size_t(w)), py = int(p / size_t(w));
                for (int k = 0; k < 4; ++k) {
                    const int nx = px + dx4[k], ny = py + dy4[k];
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                    const size_t np = size_t(ny) * size_t(w) + size_t(nx);
                    if (fig[np] && comp[np] == 0 && labels[np] == srcL) {
                        comp[np] = cid;
                        q.push(np);
                    }
                }
            }
            compArea.push_back(count);
            compLab.push_back({float(sL / count), float(sa / count), float(sb / count)});
        }
    }

    // Disjoint-set hierarchical RAG merger: absorb tiny islands first, then merge weak-boundary neighbors.
    std::vector<int> parent(size_t(numComp + 1));
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&](auto&& self, int u) -> int {
        return parent[size_t(u)] == u ? u : (parent[size_t(u)] = self(self, parent[size_t(u)]));
    };
    auto unite = [&](int u, int v) {
        u = findRoot(findRoot, u);
        v = findRoot(findRoot, v);
        if (u == v) return false;
        const double tot = double(compArea[size_t(u)] + compArea[size_t(v)]);
        compLab[size_t(u)] = {
            float((compLab[size_t(u)].L * compArea[size_t(u)] + compLab[size_t(v)].L * compArea[size_t(v)]) / tot),
            float((compLab[size_t(u)].a * compArea[size_t(u)] + compLab[size_t(v)].a * compArea[size_t(v)]) / tot),
            float((compLab[size_t(u)].b * compArea[size_t(u)] + compLab[size_t(v)].b * compArea[size_t(v)]) / tot),
        };
        compArea[size_t(u)] += compArea[size_t(v)];
        parent[size_t(v)] = u;
        return true;
    };

    const int minIslandArea = std::max(20, int(std::lround(double(figArea) * 0.00055)));
    int activeRegions = numComp;
    const int desiredRegions = std::clamp(targetRegions, 8, 90);

    for (int pass = 0; pass < 14 && activeRegions > desiredRegions; ++pass) {
        struct EdgeStat {
            double sumEdge{};
            double maxEdge{};
            int count{};
        };
        std::map<std::pair<int, int>, EdgeStat> rag;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int u = comp[size_t(y) * size_t(w) + size_t(x)] ? findRoot(findRoot, comp[size_t(y) * size_t(w) + size_t(x)]) : 0;
                if (!u) continue;
                for (int k : {0, 2}) { // right and down
                    const int nx = x + dx4[k], ny = y + dy4[k];
                    if (nx >= w || ny >= h) continue;
                    const int v = comp[size_t(ny) * size_t(w) + size_t(nx)] ? findRoot(findRoot, comp[size_t(ny) * size_t(w) + size_t(nx)]) : 0;
                    if (!v || u == v) continue;
                    const auto key = u < v ? std::make_pair(u, v) : std::make_pair(v, u);
                    const double e = 0.5 * double(em.edge[size_t(y) * size_t(w) + size_t(x)] + em.edge[size_t(ny) * size_t(w) + size_t(nx)]);
                    auto& st = rag[key];
                    st.sumEdge += e;
                    st.maxEdge = std::max(st.maxEdge, e);
                    st.count += 1;
                }
            }
        }
        struct CandMerge {
            double cost;
            int u, v;
            bool operator<(const CandMerge& o) const { return cost < o.cost; }
        };
        std::vector<CandMerge> merges;
        const bool tinyPass = (pass < 2);
        const double maxAllowedCost = tinyPass ? 1e9 : (0.68 + 0.085 * pass);
        for (const auto& [uv, st] : rag) {
            const int u = uv.first, v = uv.second;
            const int minA = std::min(compArea[size_t(u)], compArea[size_t(v)]);
            const double meanE = st.sumEdge / std::max(1, st.count);
            const double dCol = labDist(compLab[size_t(u)], compLab[size_t(v)]);
            if (tinyPass) {
                if (minA < minIslandArea) merges.push_back({meanE * 10.0 + dCol, u, v});
                continue;
            }
            // Protect distinct warm hardware buckles or sharp facial markings (`area >= 26` with strong boundary & color contrast).
            const Lab& smallC = compArea[size_t(u)] < compArea[size_t(v)] ? compLab[size_t(u)] : compLab[size_t(v)];
            const bool likelyHardwareOrMark = (minA >= 26 && minA <= 650) &&
                                              ((smallC.b > 15.0f && smallC.L > 44.0f && dCol > 13.0) || (meanE > 0.28 && dCol > 18.0));
            if (likelyHardwareOrMark && pass < 11) continue;
            const double sizeBonus = minA < minIslandArea * 2 ? -0.22 : 0.0;
            const double cost = 2.35 * meanE + 0.55 * st.maxEdge + dCol / 24.0 + sizeBonus;
            if (cost <= maxAllowedCost) merges.push_back({cost, u, v});
        }
        if (merges.empty()) continue;
        std::sort(merges.begin(), merges.end());
        int mergedThisPass = 0;
        const int maxMerges = tinyPass ? numComp : std::max(1, (activeRegions - desiredRegions + 1) / 2);
        std::vector<uint8_t> touchedRoot(size_t(numComp + 1), 0);
        for (const auto& m : merges) {
            if (!tinyPass && activeRegions <= desiredRegions) break;
            if (!tinyPass && mergedThisPass >= maxMerges) break;
            const int ru = findRoot(findRoot, m.u), rv = findRoot(findRoot, m.v);
            if (ru == rv) continue;
            if (tinyPass && std::min(compArea[size_t(ru)], compArea[size_t(rv)]) >= minIslandArea) continue;
            if (!tinyPass && (touchedRoot[size_t(ru)] || touchedRoot[size_t(rv)])) continue;
            if (unite(ru, rv)) {
                const int newRoot = findRoot(findRoot, ru);
                touchedRoot[size_t(ru)] = touchedRoot[size_t(rv)] = touchedRoot[size_t(newRoot)] = 1;
                --activeRegions;
                ++mergedThisPass;
            }
        }
    }

    // Collect final regions, sort deterministically (top-to-bottom centroid Y, then left-to-right X), and re-index `1..R`.
    struct RawReg {
        int root{};
        double sumX{}, sumY{};
        int area{};
    };
    std::map<int, RawReg> rawMap;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int c = comp[size_t(y) * size_t(w) + size_t(x)];
            if (!c) continue;
            const int r = findRoot(findRoot, c);
            auto& rr = rawMap[r];
            rr.root = r;
            rr.sumX += x;
            rr.sumY += y;
            rr.area += 1;
        }
    std::vector<RawReg> sortedRegs;
    for (const auto& [k, v] : rawMap) sortedRegs.push_back(v);
    std::sort(sortedRegs.begin(), sortedRegs.end(), [](const RawReg& a, const RawReg& b) {
        const double ay = a.sumY / a.area, by = b.sumY / b.area;
        if (std::abs(ay - by) > 6.0) return ay < by;
        return (a.sumX / a.area) < (b.sumX / b.area);
    });

    std::map<int, int> rootToFinal;
    for (size_t i = 0; i < sortedRegs.size(); ++i) rootToFinal[sortedRegs[i].root] = int(i + 1);

    std::vector<int> finalLabels(Npx, 0);
    for (size_t i = 0; i < Npx; ++i)
        if (comp[i]) finalLabels[i] = rootToFinal[findRoot(findRoot, comp[i])];

    const int R = int(sortedRegs.size());
    struct RegStats {
        int id{};
        int area{};
        int x0{1000000}, y0{1000000}, x1{-1}, y1{-1};
        double sumX{}, sumY{}, sumXX{}, sumYY{}, sumXY{};
        double sumR{}, sumG{}, sumB{};
        Lab sumLab{};
        std::vector<float> grads;
        int poleX{}, poleY{};
        float poleDist{-1.f};
    };
    std::vector<RegStats> stats(size_t(R + 1));
    for (int id = 1; id <= R; ++id) stats[size_t(id)].id = id;

    // Distance to region boundary for pole-of-inaccessibility badge placement.
    std::vector<uint8_t> sameNeighborInterior(Npx, 0);
    for (int y = 1; y + 1 < h; ++y)
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const int id = finalLabels[i];
            if (id > 0 && finalLabels[i - 1] == id && finalLabels[i + 1] == id &&
                finalLabels[i - size_t(w)] == id && finalLabels[i + size_t(w)] == id)
                sameNeighborInterior[i] = 1;
        }
    const std::vector<float> distRegBorder = chamferToZero(sameNeighborInterior, w, h);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            const int id = finalLabels[i];
            if (id <= 0) continue;
            auto& st = stats[size_t(id)];
            st.area += 1;
            st.x0 = std::min(st.x0, x);
            st.y0 = std::min(st.y0, y);
            st.x1 = std::max(st.x1, x);
            st.y1 = std::max(st.y1, y);
            st.sumX += x + 0.5;
            st.sumY += y + 0.5;
            st.sumXX += (x + 0.5) * (x + 0.5);
            st.sumYY += (y + 0.5) * (y + 0.5);
            st.sumXY += (x + 0.5) * (y + 0.5);
            st.sumR += view.rgba[4 * i];
            st.sumG += view.rgba[4 * i + 1];
            st.sumB += view.rgba[4 * i + 2];
            st.sumLab.L += em.lab[i].L;
            st.sumLab.a += em.lab[i].a;
            st.sumLab.b += em.lab[i].b;
            st.grads.push_back(em.edge[i]);
            if (distRegBorder[i] > st.poleDist) {
                st.poleDist = distRegBorder[i];
                st.poleX = x;
                st.poleY = y;
            }
        }
    }

    J regionsJson = J::array();
    std::vector<std::array<int, 2>> badgeCenters(size_t(R + 1));
    for (int id = 1; id <= R; ++id) {
        auto& st = stats[size_t(id)];
        if (st.area <= 0) continue;
        const double cx = st.sumX / st.area, cy = st.sumY / st.area;
        const double cxx = st.sumXX / st.area - cx * cx;
        const double cyy = st.sumYY / st.area - cy * cy;
        const double cxy = st.sumXY / st.area - cx * cy;
        const double tr = cxx + cyy;
        const double disc = std::sqrt(std::max(0.0, 0.25 * (cxx - cyy) * (cxx - cyy) + cxy * cxy));
        const double lam1 = std::max(0.25, 0.5 * tr + disc);
        const double lam2 = std::max(0.25, 0.5 * tr - disc);
        double ax = cxy, ay = lam1 - cxx;
        if (std::hypot(ax, ay) < 1e-6) {
            ax = cxx >= cyy ? 1.0 : 0.0;
            ay = cxx >= cyy ? 0.0 : 1.0;
        } else {
            const double al = std::hypot(ax, ay);
            ax /= al;
            ay /= al;
        }
        const double lengthPx = 3.46 * std::sqrt(lam1);
        const double widthPx = std::max(2.0, 3.46 * std::sqrt(lam2));
        const double elongation = lengthPx / widthPx;

        std::sort(st.grads.begin(), st.grads.end());
        const double p10G = st.grads.empty() ? 0.0 : st.grads[st.grads.size() / 10];
        const double p90G = st.grads.empty() ? 0.0 : st.grads[(st.grads.size() * 9) / 10];
        const double contrast01 = std::clamp((p90G - p10G) / 0.35, 0.0, 1.0);

        const int mr = int(std::lround(st.sumR / st.area));
        const int mg = int(std::lround(st.sumG / st.area));
        const int mb = int(std::lround(st.sumB / st.area));
        const Lab mLab = {st.sumLab.L / st.area, st.sumLab.a / st.area, st.sumLab.b / st.area};

        // Normalized height relative to figure floor/head (`0 = floor`, `1 = top`).
        const double yTopNorm = std::clamp(double(figBot - st.y0) / double(figH), 0.0, 1.2);
        const double yBotNorm = std::clamp(double(figBot - st.y1) / double(figH), -0.1, 1.1);
        const double yMidNorm = 0.5 * (yTopNorm + yBotNorm);
        const double xOffNorm = (cx - view.camera.originX) / double(figH);

        // Extract clean closed polygon in sheet coordinates.
        std::vector<uint8_t> regMask(Npx, 0);
        for (int y = st.y0; y <= st.y1; ++y)
            for (int x = st.x0; x <= st.x1; ++x)
                if (finalLabels[size_t(y) * size_t(w) + size_t(x)] == id) regMask[size_t(y) * size_t(w) + size_t(x)] = 1;
        const std::vector<XY> outlineSheet = traceBinaryMaskOuterContour(regMask, w, h, view.cropX, view.cropY);

        // Heuristic role & material suggestion (purely advisory for AI review; zero hardcoded coordinates).
        std::string sugMaterial = "cloth", sugKind = "resting_cloth";
        const bool warmGold = (mr - mb > 34 && mg - mb > 16 && mLab.L > 46.0f);
        const bool warmBrown = (mr > mg && mg >= mb - 6 && mr - mb > 18 && mLab.L >= 20.0f && mLab.L <= 62.0f);
        const bool oliveSkin = (mg >= mr - 8 && mg > mb + 10 && mLab.L >= 28.0f && mLab.L <= 68.0f);
        double surroundDeltaE = 0.0;
        if (st.area <= 520 && warmGold) {
            double oL = 0.0, oa = 0.0, ob = 0.0;
            int nSur = 0;
            for (int y = std::max(0, st.y0 - 3); y <= std::min(h - 1, st.y1 + 3); ++y) {
                for (int x = std::max(0, st.x0 - 3); x <= std::min(w - 1, st.x1 + 3); ++x) {
                    const size_t p = size_t(y) * size_t(w) + size_t(x);
                    if (!fig[p] || regMask[p]) continue;
                    bool adj = false;
                    for (int dy = -2; dy <= 2 && !adj; ++dy)
                        for (int dx = -2; dx <= 2 && !adj; ++dx) {
                            const int nx = std::clamp(x + dx, 0, w - 1), ny = std::clamp(y + dy, 0, h - 1);
                            if (regMask[size_t(ny) * size_t(w) + size_t(nx)]) adj = true;
                        }
                    if (adj) {
                        oL += em.lab[p].L; oa += em.lab[p].a; ob += em.lab[p].b;
                        ++nSur;
                    }
                }
            }
            if (nSur >= 6) {
                surroundDeltaE = labDist(mLab, {float(oL / nSur), float(oa / nSur), float(ob / nSur)});
            }
        }
        if (st.area <= 480 && warmGold && elongation < 2.6 && surroundDeltaE >= 13.5) {
            sugKind = "buckle_hardware";
            sugMaterial = "brass_hardware";
        } else if (elongation >= 3.2 && yMidNorm > 0.42) {
            if (view.camera.name == "rear" && yTopNorm > 0.78 && std::abs(ay) > 0.80) {
                sugKind = "inclined_weapon";
                sugMaterial = warmBrown ? "wood" : "leather";
            } else if (std::abs(ax) > 0.85 && yMidNorm >= 0.45 && yMidNorm <= 0.72) {
                sugKind = "carrier_belt";
                sugMaterial = "leather";
            } else {
                sugKind = "torso_strap";
                sugMaterial = "leather";
            }
        } else if (yMidNorm >= 0.44 && yMidNorm <= 0.68 && std::abs(xOffNorm) >= 0.04 &&
                   st.area >= int(figArea * 0.004) && st.area <= int(figArea * 0.045) && warmBrown) {
            sugKind = "rigid_pouch";
            sugMaterial = "leather";
        } else if (view.camera.name == "rear" && yMidNorm >= 0.50 && yMidNorm <= 0.84 && st.area >= int(figArea * 0.07)) {
            sugKind = "carapace_scute";
            sugMaterial = "keratin_shell";
        } else if (yMidNorm < 0.46 && mLab.L < 30.0f && st.area >= int(figArea * 0.02)) {
            sugKind = "hanging_cloth";
            sugMaterial = "dark_cloth";
        } else if (oliveSkin && (yMidNorm > 0.76 || std::abs(xOffNorm) > 0.12)) {
            sugKind = "body";
            sugMaterial = "skin";
        } else if (yMidNorm >= 0.52 && yMidNorm <= 0.78 && mLab.b > 18.0f && st.area >= int(figArea * 0.015)) {
            sugKind = "armor_plate";
            sugMaterial = "painted_plate";
        }

        badgeCenters[size_t(id)] = {st.poleX, st.poleY};
        regionsJson.push_back({
            {"id", id},
            {"view", view.camera.name},
            {"area_px", st.area},
            {"bbox_sheet_px", {view.cropX + st.x0, view.cropY + st.y0, view.cropX + st.x1 + 1, view.cropY + st.y1 + 1}},
            {"centroid_sheet_px", {round2(view.cropX + cx), round2(view.cropY + cy)}},
            {"label_anchor_sheet_px", {view.cropX + st.poleX, view.cropY + st.poleY}},
            {"principal_axis", {round3(ax), round3(ay)}},
            {"length_px", round2(lengthPx)},
            {"width_px", round2(widthPx)},
            {"elongation", round2(elongation)},
            {"height_norm", {round3(yBotNorm), round3(yTopNorm)}},
            {"x_offset_norm", round3(xOffNorm)},
            {"mean_srgb", {mr, mg, mb}},
            {"mean_lab", {round2(mLab.L), round2(mLab.a), round2(mLab.b)}},
            {"shading_contrast_01", round3(contrast01)},
            {"suggested_kind", sugKind},
            {"suggested_material", sugMaterial},
            {"outline_px", outlineSheet},
        });
    }

    if (!overlayPngPath.empty()) {
        const int zoom = std::clamp(overlayZoom, 1, 4);
        const int W = w * zoom, H = h * zoom;
        std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3, 245);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int sx = x / zoom, sy = y / zoom;
                const size_t si = size_t(sy) * size_t(w) + size_t(sx);
                uint8_t* dst = &rgb[(size_t(y) * size_t(W) + size_t(x)) * 3];
                const uint8_t* src = &view.rgba[4 * si];
                // Lightly soften background / boost region readability while preserving full color fidelity.
                for (int c = 0; c < 3; ++c)
                    dst[c] = fig[si] ? uint8_t(std::lround(0.84 * src[c] + 0.16 * 28.0)) : src[c];
            }
        }
        // Draw crisp inter-region boundaries.
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int sx = x / zoom, sy = y / zoom;
                const int l0 = finalLabels[size_t(sy) * size_t(w) + size_t(sx)];
                const int lr = (x + 1 < W) ? finalLabels[size_t(sy) * size_t(w) + size_t((x + 1) / zoom)] : l0;
                const int ld = (y + 1 < H) ? finalLabels[size_t((y + 1) / zoom) * size_t(w) + size_t(sx)] : l0;
                if (l0 != lr || l0 != ld) {
                    const auto col = paletteColor(std::max(l0, std::max(lr, ld)));
                    uint8_t* dst = &rgb[(size_t(y) * size_t(W) + size_t(x)) * 3];
                    dst[0] = col[0], dst[1] = col[1], dst[2] = col[2];
                }
            }
        }
        // Collision-nudge badge centers in zoomed space so adjacent small badges never cover each other.
        std::vector<std::array<int, 2>> placed;
        for (int id = 1; id <= R; ++id) {
            if (stats[size_t(id)].area <= 0) continue;
            const int origX = badgeCenters[size_t(id)][0] * zoom + zoom / 2;
            const int origY = badgeCenters[size_t(id)][1] * zoom + zoom / 2;
            int bx = origX, by = origY;
            for (int relax = 0; relax < 10; ++relax) {
                bool hit = false;
                for (const auto& q : placed) {
                    const int dx = bx - q[0], dy = by - q[1];
                    if (std::abs(dx) < 32 && std::abs(dy) < 22) {
                        bx = std::clamp(bx + (dx >= 0 ? 10 : -10), 18, W - 18);
                        by = std::clamp(by + (dy >= 0 ? 7 : -7), 14, H - 14);
                        hit = true;
                    }
                }
                if (!hit) break;
            }
            if (std::hypot(bx - origX, by - origY) > 6.0)
                drawLineRGB(rgb, W, H, origX, origY, bx, by, paletteColor(id), 1);
            drawBadge(rgb, W, H, bx, by, std::to_string(id), paletteColor(id), zoom);
            placed.push_back({bx, by});
        }
        std::filesystem::create_directories(std::filesystem::path(overlayPngPath).parent_path());
        writeReviewPNG(overlayPngPath, W, H, 3, rgb);
    }

    if (outLabelMap) *outLabelMap = std::move(finalLabels);
    return {
        {"view", view.camera.name},
        {"figure_bbox_local_px", {figLeft, figTop, figRight + 1, figBot + 1}},
        {"figure_height_px", figH},
        {"region_count", regionsJson.size()},
        {"overlay_png", overlayPngPath},
        {"regions", regionsJson},
    };
}

// ---------------------------------------------------------------------------
// 3. T-Junction & Double-T Amodal Continuation Overlap Graph (`inferViewOverlapGraph`)
// ---------------------------------------------------------------------------

nlohmann::json inferViewOverlapGraph(const ReviewView& view, const std::vector<int>& labelMap,
                                     const nlohmann::json& regionsJson,
                                     const std::string& crossingsOutDir) {
    const int w = view.camera.width, h = view.camera.height;
    if (int(labelMap.size()) != w * h)
        throw std::invalid_argument("inferViewOverlapGraph: labelMap size mismatch");

    const EdgeMaps em = computeEdgeMaps(view.rgba, w, h);
    int maxId = 0;
    for (int v : labelMap) maxId = std::max(maxId, v);
    if (maxId <= 1) {
        return {{"view", view.camera.name}, {"edges", J::array()}, {"amodal_links", J::array()}, {"order_back_to_front", J::array()}};
    }

    // 3a. Detect interior tri-junctions `(x, y)` where 3 distinct positive region labels meet in a 2x2 block.
    struct TriJunction {
        int x{}, y{};
        std::array<int, 3> regs{};
    };
    std::vector<TriJunction> junctions;
    for (int y = 2; y + 3 < h; ++y) {
        for (int x = 2; x + 3 < w; ++x) {
            std::array<int, 4> sq = {
                labelMap[size_t(y) * size_t(w) + size_t(x)],
                labelMap[size_t(y) * size_t(w) + size_t(x + 1)],
                labelMap[size_t(y + 1) * size_t(w) + size_t(x)],
                labelMap[size_t(y + 1) * size_t(w) + size_t(x + 1)],
            };
            std::sort(sq.begin(), sq.end());
            std::vector<int> uniq;
            for (int r : sq)
                if (r > 0 && (uniq.empty() || uniq.back() != r)) uniq.push_back(r);
            if (uniq.size() != 3) continue;
            std::array<int, 3> tri = {uniq[0], uniq[1], uniq[2]};
            bool dup = false;
            for (const auto& prev : junctions) {
                if (prev.regs == tri && std::hypot(prev.x - x, prev.y - y) < 8.0) {
                    dup = true;
                    break;
                }
            }
            if (!dup) junctions.push_back({x, y, tri});
        }
    }

    struct Vote {
        double weight{};
        int jx{}, jy{};
        std::string kind{"t_junction"};
    };
    std::map<std::pair<int, int>, Vote> votes; // (behind, in_front) -> Vote

    auto addVote = [&](int behind, int front, double wt, int jx, int jy, const std::string& kind) {
        if (behind <= 0 || front <= 0 || behind == front || wt <= 0.0) return;
        auto& v = votes[{behind, front}];
        if (wt > v.weight) {
            v.jx = jx;
            v.jy = jy;
            v.kind = kind;
        }
        v.weight += wt;
    };

    // Measure outward boundary ray tangent between regions (ra, rb) starting from (jx, jy).
    auto boundaryRay = [&](int jx, int jy, int ra, int rb, XY& outDir, double& outEdge) -> bool {
        double sx = 0.0, sy = 0.0, eSum = 0.0;
        int hits = 0;
        for (int dy = -9; dy <= 9; ++dy) {
            for (int dx = -9; dx <= 9; ++dx) {
                const double r = std::hypot(double(dx), double(dy));
                if (r < 2.0 || r > 9.2) continue;
                const int xx = jx + dx, yy = jy + dy;
                if (xx < 1 || yy < 1 || xx + 1 >= w || yy + 1 >= h) continue;
                bool hasA = false, hasB = false;
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int l = labelMap[size_t(yy + oy) * size_t(w) + size_t(xx + ox)];
                        if (l == ra) hasA = true;
                        if (l == rb) hasB = true;
                    }
                if (!hasA || !hasB) continue;
                const double e = 0.12 + double(em.edge[size_t(yy) * size_t(w) + size_t(xx)]);
                sx += (dx / r) * e;
                sy += (dy / r) * e;
                eSum += double(em.edge[size_t(yy) * size_t(w) + size_t(xx)]);
                ++hits;
            }
        }
        if (hits < 3 || std::hypot(sx, sy) < 1e-6) return false;
        const double l = std::hypot(sx, sy);
        outDir = {sx / l, sy / l};
        outEdge = eSum / hits;
        return true;
    };

    for (const auto& tj : junctions) {
        XY t01{}, t12{}, t02{};
        double e01 = 0, e12 = 0, e02 = 0;
        if (!boundaryRay(tj.x, tj.y, tj.regs[0], tj.regs[1], t01, e01) ||
            !boundaryRay(tj.x, tj.y, tj.regs[1], tj.regs[2], t12, e12) ||
            !boundaryRay(tj.x, tj.y, tj.regs[0], tj.regs[2], t02, e02))
            continue;

        const std::array<XY, 3> rays = {t01, t12, t02};
        const std::array<double, 3> edges = {e01, e12, e02};
        // Region k's boundary at the tri-junction consists of the two rays incident to region k:
        // reg[0] -> rays (0, 2); reg[1] -> rays (0, 1); reg[2] -> rays (1, 2).
        const std::array<std::array<int, 3>, 3> incident = {{{0, 2, 1}, {0, 1, 2}, {1, 2, 0}}};
        int bestK = -1;
        double bestScore = 0.0;
        for (int k = 0; k < 3; ++k) {
            const XY ra = rays[size_t(incident[size_t(k)][0])];
            const XY rb = rays[size_t(incident[size_t(k)][1])];
            const XY stem = rays[size_t(incident[size_t(k)][2])];
            const double barDot = ra[0] * rb[0] + ra[1] * rb[1]; // straight line => barDot ~ -1.0
            const double stemDot = std::abs(stem[0] * ra[0] + stem[1] * ra[1]);
            if (barDot > -0.80 || stemDot > 0.86) continue;
            const double straightness = (-barDot - 0.80) / 0.20;
            const double barEdge = 0.5 * (edges[size_t(incident[size_t(k)][0])] + edges[size_t(incident[size_t(k)][1])]);
            const double score = straightness * (0.4 + 1.8 * barEdge) * (1.1 - 0.5 * stemDot);
            if (score > bestScore) {
                bestScore = score;
                bestK = k;
            }
        }
        if (bestK >= 0 && bestScore > 0.08) {
            const int frontReg = tj.regs[size_t(bestK)];
            for (int k = 0; k < 3; ++k)
                if (k != bestK) addVote(tj.regs[size_t(k)], frontReg, bestScore, tj.x, tj.y, "t_junction");
        }
    }

    // 3b. Double-T Amodal Continuation: two collinear, color-matched segments interrupted by an intervening foreground region!
    struct RegMeta {
        int id{};
        XY centerLocal{};
        XY axis{1, 0};
        double len{}, wid{}, elong{};
        Lab lab{};
    };
    std::vector<RegMeta> metas;
    const J& rList = regionsJson.is_object() && regionsJson.contains("regions") ? regionsJson.at("regions") : regionsJson;
    if (rList.is_array()) {
        for (const auto& r : rList) {
            RegMeta m;
            m.id = r.at("id").get<int>();
            m.centerLocal = {r.at("centroid_sheet_px")[0].get<double>() - view.cropX,
                             r.at("centroid_sheet_px")[1].get<double>() - view.cropY};
            m.axis = {r.at("principal_axis")[0].get<double>(), r.at("principal_axis")[1].get<double>()};
            m.len = r.value("length_px", 10.0);
            m.wid = r.value("width_px", 5.0);
            m.elong = r.value("elongation", 1.0);
            if (r.contains("mean_lab"))
                m.lab = {r["mean_lab"][0].get<float>(), r["mean_lab"][1].get<float>(), r["mean_lab"][2].get<float>()};
            metas.push_back(m);
        }
    }

    J amodalLinks = J::array();
    for (size_t i = 0; i < metas.size(); ++i) {
        for (size_t j = i + 1; j < metas.size(); ++j) {
            const auto& A = metas[i];
            const auto& B = metas[j];
            if (A.elong < 1.55 && B.elong < 1.55) continue;
            if (labDist(A.lab, B.lab) > 17.5) continue;
            const double axisAlign = std::abs(A.axis[0] * B.axis[0] + A.axis[1] * B.axis[1]);
            if (axisAlign < 0.86) continue;
            const double dx = B.centerLocal[0] - A.centerLocal[0], dy = B.centerLocal[1] - A.centerLocal[1];
            const double centerDist = std::hypot(dx, dy);
            if (centerDist < 6.0 || centerDist > 0.55 * std::max(w, h)) continue;
            const XY chord = {dx / centerDist, dy / centerDist};
            if (std::abs(chord[0] * A.axis[0] + chord[1] * A.axis[1]) < 0.84) continue;

            // Walk the chord between A and B and inspect which intervening region(s) sit between them.
            std::map<int, int> midCounts;
            int bridgeSteps = 0;
            const int steps = std::max(8, int(std::ceil(centerDist)));
            for (int s = 1; s < steps; ++s) {
                const double t = double(s) / steps;
                const int px = std::clamp(int(std::lround(A.centerLocal[0] + dx * t)), 0, w - 1);
                const int py = std::clamp(int(std::lround(A.centerLocal[1] + dy * t)), 0, h - 1);
                const int lbl = labelMap[size_t(py) * size_t(w) + size_t(px)];
                if (lbl == A.id || lbl == B.id) continue;
                ++bridgeSteps;
                if (lbl > 0) midCounts[lbl] += 1;
            }
            if (bridgeSteps < 3 || bridgeSteps > int(0.32 * std::max(w, h))) continue;
            for (const auto& [midId, cnt] : midCounts) {
                if (cnt < std::max(3, bridgeSteps / 3)) continue;
                const int mx = int(std::lround(0.5 * (A.centerLocal[0] + B.centerLocal[0])));
                const int my = int(std::lround(0.5 * (A.centerLocal[1] + B.centerLocal[1])));
                addVote(A.id, midId, 2.4, mx, my, "amodal_continuation");
                addVote(B.id, midId, 2.4, mx, my, "amodal_continuation");
                amodalLinks.push_back({{"segments", {A.id, B.id}},
                                       {"occluded_by", midId},
                                       {"color_delta_e", round2(labDist(A.lab, B.lab))},
                                       {"axis_alignment", round3(axisAlign)}});
            }
        }
    }

    // 3c. Resolve pairwise conflicts and construct a cycle-free DAG in decreasing confidence order.
    struct DirectedEdge {
        int behind{}, front{};
        double confidence{};
        int jx{}, jy{};
        std::string kind;
        bool operator<(const DirectedEdge& o) const { return confidence > o.confidence; }
    };
    std::vector<DirectedEdge> candEdges;
    for (const auto& [uv, vt] : votes) {
        const auto revIt = votes.find({uv.second, uv.first});
        const double revW = revIt != votes.end() ? revIt->second.weight : 0.0;
        if (vt.weight <= revW + 0.04) continue;
        const double net = vt.weight - revW;
        const double conf = std::clamp(net / (net + 0.85), 0.1, 0.99);
        candEdges.push_back({uv.first, uv.second, conf, vt.jx, vt.jy, vt.kind});
    }
    std::sort(candEdges.begin(), candEdges.end());

    std::vector<std::vector<int>> dag(size_t(maxId + 1));
    std::vector<int> indeg(size_t(maxId + 1), 0);
    std::set<int> involved;
    auto canReach = [&](int src, int dst) {
        std::vector<uint8_t> vis(size_t(maxId + 1), 0);
        std::queue<int> q;
        q.push(src);
        vis[size_t(src)] = 1;
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            if (u == dst) return true;
            for (int nxt : dag[size_t(u)])
                if (!vis[size_t(nxt)]) {
                    vis[size_t(nxt)] = 1;
                    q.push(nxt);
                }
        }
        return false;
    };

    J edgesOut = J::array();
    if (!crossingsOutDir.empty() && !candEdges.empty()) std::filesystem::create_directories(crossingsOutDir);
    int cropIdx = 0;
    for (const auto& e : candEdges) {
        if (canReach(e.front, e.behind)) continue; // skip cycle-inducing lower-confidence edge
        dag[size_t(e.behind)].push_back(e.front);
        indeg[size_t(e.front)] += 1;
        involved.insert(e.behind);
        involved.insert(e.front);
        std::string cropFile;
        if (!crossingsOutDir.empty() && cropIdx < 16) {
            constexpr int half = 24, zoom = 2, side = half * 2 * zoom;
            std::vector<uint8_t> tile(side * side * 3, 240);
            for (int ty = 0; ty < side; ++ty) {
                for (int tx = 0; tx < side; ++tx) {
                    const int sx = std::clamp(e.jx - half + tx / zoom, 0, w - 1);
                    const int sy = std::clamp(e.jy - half + ty / zoom, 0, h - 1);
                    const uint8_t* src = &view.rgba[(size_t(sy) * size_t(w) + size_t(sx)) * 4];
                    uint8_t* dst = &tile[(size_t(ty) * side + size_t(tx)) * 3];
                    dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
                }
            }
            drawLineRGB(tile, side, side, side / 2 - 5, side / 2, side / 2 + 5, side / 2, {255, 230, 40}, 0);
            drawLineRGB(tile, side, side, side / 2, side / 2 - 5, side / 2, side / 2 + 5, {255, 230, 40}, 0);
            cropFile = (std::filesystem::path(crossingsOutDir) /
                        ("crossing-" + view.camera.name + "-" + std::to_string(++cropIdx) + ".png"))
                           .string();
            writeReviewPNG(cropFile, side, side, 3, tile);
        }
        J item = {{"behind", e.behind},
                  {"in_front", e.front},
                  {"confidence", round3(e.confidence)},
                  {"evidence", e.kind},
                  {"at_sheet_px", {view.cropX + e.jx, view.cropY + e.jy}}};
        if (!cropFile.empty()) item["crop_png"] = cropFile;
        edgesOut.push_back(std::move(item));
    }

    // Topological sort (Kahn's algorithm) for `order_back_to_front`.
    std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
    for (int id : involved)
        if (indeg[size_t(id)] == 0) ready.push(id);
    J orderOut = J::array();
    while (!ready.empty()) {
        const int u = ready.top();
        ready.pop();
        orderOut.push_back(u);
        for (int v : dag[size_t(u)])
            if (--indeg[size_t(v)] == 0) ready.push(v);
    }

    return {
        {"view", view.camera.name},
        {"junction_count", junctions.size()},
        {"edges", edgesOut},
        {"amodal_links", amodalLinks},
        {"order_back_to_front", orderOut},
    };
}

// ---------------------------------------------------------------------------
// 4. Front + Three-Quarter Stereo Disparity Solver (`solveStereoRegionDepth`)
// ---------------------------------------------------------------------------

nlohmann::json solveStereoRegionDepth(const ReviewView& frontView, const ReviewView& obliqueView,
                                      const ReviewScene& coarseHull,
                                      const std::vector<std::array<double, 2>>& frontOutlineSheetPx,
                                      double priorDepthMm) {
    if (frontOutlineSheetPx.size() < 3)
        throw std::invalid_argument("solveStereoRegionDepth requires >= 3 polygon vertices");

    const CamBasis fBasis = camBasisOf(frontView.camera);
    const CamBasis oBasis = camBasisOf(obliqueView.camera);
    const double sinYaw = vDot(frontView.camera.towardCamera, oBasis.right);
    const double cosYaw = vDot(fBasis.right, oBasis.right);
    if (std::abs(sinYaw) < 0.18)
        throw std::invalid_argument("solveStereoRegionDepth requires an oblique view with >= 11 deg stereo baseline");

    std::vector<XY> localPoly;
    localPoly.reserve(frontOutlineSheetPx.size());
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const auto& p : frontOutlineSheetPx) {
        const XY q = {p[0] - frontView.cropX, p[1] - frontView.cropY};
        localPoly.push_back(q);
        x0 = std::min(x0, q[0]);
        x1 = std::max(x1, q[0]);
        y0 = std::min(y0, q[1]);
        y1 = std::max(y1, q[1]);
    }
    const int fw = frontView.camera.width, fh = frontView.camera.height;
    const int ow = obliqueView.camera.width, oh = obliqueView.camera.height;

    const ReviewRaster rasFront = rasterizeReview(coarseHull, frontView.camera);
    const ReviewRaster rasObl = rasterizeReview(coarseHull, obliqueView.camera);
    const EdgeMaps fEm = computeEdgeMaps(frontView.rgba, fw, fh);
    const EdgeMaps oEm = computeEdgeMaps(obliqueView.rgba, ow, oh);
    const std::vector<uint8_t> oblFig = reviewDrawnFigure(obliqueView.rgba, ow, oh);

    // Measure interior centroid, median hull support depth `zHull`, and representative scanlines in `front`.
    double sumX = 0.0, sumY = 0.0;
    int count = 0;
    std::vector<double> hullDepths;
    for (int y = std::max(0, int(std::floor(y0))); y <= std::min(fh - 1, int(std::ceil(y1))); ++y) {
        for (int x = std::max(0, int(std::floor(x0))); x <= std::min(fw - 1, int(std::ceil(x1))); ++x) {
            if (!pointInPolyXY(localPoly, x + 0.5, y + 0.5)) continue;
            sumX += x + 0.5;
            sumY += y + 0.5;
            ++count;
            if (rasFront.covered(x, y)) hullDepths.push_back(rasFront.depth[size_t(y) * size_t(fw) + size_t(x)]);
        }
    }
    if (count == 0) {
        return {{"ok", false},
                {"occluded_in_oblique", true},
                {"confidence", 0.0},
                {"prior_depth_mm", round2(priorDepthMm)},
                {"inferred_depth_mm", round2(priorDepthMm)},
                {"recommended_depth_mm", round2(priorDepthMm)}};
    }
    const double cxFront = sumX / count, cyFront = sumY / count;
    std::sort(hullDepths.begin(), hullDepths.end());
    // Notice: if `coarseHull` already includes part of the front silhouette, the surrounding chest/hip support surface
    // sits just outside the region's left/right border! Sample a 6-px collar around `localPoly` to get true bare-body support depth.
    std::vector<double> collarDepths;
    for (int y = std::max(0, int(std::floor(y0 - 4))); y <= std::min(fh - 1, int(std::ceil(y1 + 4))); ++y) {
        for (int x = std::max(0, int(std::floor(x0 - 8))); x <= std::min(fw - 1, int(std::ceil(x1 + 8))); ++x) {
            if (pointInPolyXY(localPoly, x + 0.5, y + 0.5)) continue;
            double dMin = 1e9;
            for (size_t i = 0; i < localPoly.size(); ++i)
                dMin = std::min(dMin, ptSegDist({x + 0.5, y + 0.5}, localPoly[i], localPoly[(i + 1) % localPoly.size()]));
            if (dMin >= 2.0 && dMin <= 8.0 && rasFront.covered(x, y))
                collarDepths.push_back(rasFront.depth[size_t(y) * size_t(fw) + size_t(x)]);
        }
    }
    std::sort(collarDepths.begin(), collarDepths.end());
    const double zSupport = !collarDepths.empty()
                                ? collarDepths[collarDepths.size() / 2]
                                : (!hullDepths.empty() ? hullDepths[hullDepths.size() / 4] : 0.10);

    const double wxCenter = (cxFront - frontView.camera.originX) / frontView.camera.pixelsPerMeter;
    const double wyCenter = (frontView.camera.originY - cyFront) / frontView.camera.pixelsPerMeter;
    const Vec3 pSupport = vAdd(vAdd(vScale(fBasis.right, wxCenter), vScale(fBasis.up, wyCenter)),
                               vScale(fBasis.toward, zSupport));

    // Check 3D hull self-occlusion in the oblique view at `pSupport + 15 mm`.
    const Vec3 pTest = vAdd(pSupport, vScale(fBasis.toward, 0.015));
    const int uTest = int(std::lround(obliqueView.camera.originX + obliqueView.camera.pixelsPerMeter * vDot(pTest, oBasis.right)));
    const int vTest = int(std::lround(obliqueView.camera.originY - obliqueView.camera.pixelsPerMeter * vDot(pTest, oBasis.up)));
    const double dTest = vDot(pTest, oBasis.toward);
    bool selfOccluded = (uTest < 2 || vTest < 2 || uTest >= ow - 2 || vTest >= oh - 2);
    if (!selfOccluded && rasObl.covered(uTest, vTest)) {
        const double hullFrontInObl = rasObl.depth[size_t(vTest) * size_t(ow) + size_t(uTest)];
        if (hullFrontInObl > dTest + 0.032) selfOccluded = true;
    }
    if (selfOccluded) {
        return {{"ok", true},
                {"occluded_in_oblique", true},
                {"confidence", 0.0},
                {"support_z_m", round3(zSupport)},
                {"prior_depth_mm", round2(priorDepthMm)},
                {"inferred_depth_mm", round2(priorDepthMm)},
                {"recommended_depth_mm", round2(priorDepthMm)}};
    }

    (void)cosYaw;
    // Build horizontal solid-prism scanlines across the middle 65% of the front region:
    // A 3D protrusion `[wxLo, wxHi] x [zSupport, zSupport + dz]` attached to `zSupport` projects in the oblique view
    // onto `[uMin(dz), uMax(dz)]` (the exact union of its front face and visible side wall!).
    struct PrismRow {
        double wxLo{}, wxHi{}, wy{};
        Lab inLab{}, leadOutLab{};
    };
    std::vector<PrismRow> rows;
    const int yLo = std::max(1, int(std::lround(y0 + 0.18 * (y1 - y0))));
    const int yHi = std::min(fh - 2, int(std::lround(y1 - 0.18 * (y1 - y0))));
    const int rowStep = std::max(1, (yHi - yLo) / 7);
    const int leadDirFront = (sinYaw < 0.0) ? -1 : 1; // which front X side shifts outward with +Z in oblique view
    for (int y = yLo; y <= yHi; y += rowStep) {
        int rx0 = fw, rx1 = -1;
        double sL = 0, sa = 0, sb = 0;
        int nIn = 0;
        for (int x = std::max(0, int(std::floor(x0))); x <= std::min(fw - 1, int(std::ceil(x1))); ++x) {
            if (!pointInPolyXY(localPoly, x + 0.5, y + 0.5)) continue;
            rx0 = std::min(rx0, x);
            rx1 = std::max(rx1, x);
            const Lab c = fEm.lab[size_t(y) * size_t(fw) + size_t(x)];
            sL += c.L; sa += c.a; sb += c.b;
            ++nIn;
        }
        if (nIn < 3 || rx1 - rx0 < 2) continue;
        double oL = 0, oa = 0, ob = 0;
        int nOut = 0;
        const int anchorX = (leadDirFront < 0) ? rx0 : rx1;
        for (int k = 2; k <= 7; ++k) {
            const int ox = anchorX + leadDirFront * k;
            if (ox < 0 || ox >= fw || pointInPolyXY(localPoly, ox + 0.5, y + 0.5)) continue;
            const Lab c = fEm.lab[size_t(y) * size_t(fw) + size_t(ox)];
            oL += c.L; oa += c.a; ob += c.b;
            ++nOut;
        }
        const Lab inMean = {float(sL / nIn), float(sa / nIn), float(sb / nIn)};
        const Lab outMean = nOut > 0 ? Lab{float(oL / nOut), float(oa / nOut), float(ob / nOut)} : inMean;
        rows.push_back({
            (double(rx0) - frontView.camera.originX) / frontView.camera.pixelsPerMeter,
            (double(rx1 + 1) - frontView.camera.originX) / frontView.camera.pixelsPerMeter,
            (frontView.camera.originY - (y + 0.5)) / frontView.camera.pixelsPerMeter,
            inMean,
            outMean,
        });
    }
    if (rows.empty()) {
        return {{"ok", true},
                {"occluded_in_oblique", false},
                {"confidence", 0.1},
                {"support_z_m", round3(zSupport)},
                {"prior_depth_mm", round2(priorDepthMm)},
                {"inferred_depth_mm", round2(priorDepthMm)},
                {"recommended_depth_mm", round2(priorDepthMm)}};
    }

    auto projU = [&](double wx, double wy, double z) -> double {
        const Vec3 P = vAdd(vAdd(vScale(fBasis.right, wx), vScale(fBasis.up, wy)), vScale(fBasis.toward, z));
        return obliqueView.camera.originX + obliqueView.camera.pixelsPerMeter * vDot(P, oBasis.right);
    };
    auto projV = [&](double wx, double wy, double z) -> int {
        const Vec3 P = vAdd(vAdd(vScale(fBasis.right, wx), vScale(fBasis.up, wy)), vScale(fBasis.toward, z));
        return int(std::lround(obliqueView.camera.originY - obliqueView.camera.pixelsPerMeter * vDot(P, oBasis.up)));
    };

    // Sweep candidate out-of-plane protrusion `dzMm` from `2 mm` to `92 mm` in `1.0 mm` steps!
    double bestScore = -1e9, secondScore = -1e9, bestDzMm = priorDepthMm;
    std::vector<double> scores;
    scores.reserve(91);
    const int leadDirObl = (sinYaw < 0.0) ? -1 : 1;
    for (int dzInt = 2; dzInt <= 92; ++dzInt) {
        const double dzM = double(dzInt) * 0.001;
        double errSum = 0.0, edgeBonusSum = 0.0, wSum = 0.0;
        int validRows = 0;
        for (const auto& r : rows) {
            const double u00 = projU(r.wxLo, r.wy, zSupport);
            const double u10 = projU(r.wxHi, r.wy, zSupport);
            const double u01 = projU(r.wxLo, r.wy, zSupport + dzM);
            const double u11 = projU(r.wxHi, r.wy, zSupport + dzM);
            const double uMin = std::min({u00, u10, u01, u11});
            const double uMax = std::max({u00, u10, u01, u11});
            const double uLead = (leadDirObl < 0) ? uMin : uMax;
            const int v = projV(0.5 * (r.wxLo + r.wxHi), r.wy, zSupport + 0.5 * dzM);
            if (v < 1 || v >= oh - 1 || uMin < 6.0 || uMax >= ow - 7.0) continue;
            if (!oblFig[size_t(v) * size_t(ow) + size_t(std::lround(0.5 * (uMin + uMax)))]) continue;
            ++validRows;

            // 1. Interior samples across `[uMin + 0.8, uMax - 0.8]` must match `r.inLab` (front face + visible side wall).
            const int iu0 = int(std::ceil(uMin + 0.6)), iu1 = int(std::floor(uMax - 0.6));
            const int iStep = std::max(1, (iu1 - iu0) / 8);
            for (int u = iu0; u <= iu1; u += iStep) {
                errSum += labDist(r.inLab, oEm.lab[size_t(v) * size_t(ow) + size_t(u)]);
                wSum += 1.0;
            }
            // 2. Leading exterior collar just past `uLead` must match `r.leadOutLab` (and NOT still sit inside `r.inLab`!).
            for (int k = 1; k <= 4; ++k) {
                const int uOut = std::clamp(int(std::lround(uLead + leadDirObl * (k + 0.3))), 1, ow - 2);
                const Lab obs = oEm.lab[size_t(v) * size_t(ow) + size_t(uOut)];
                errSum += 1.35 * labDist(r.leadOutLab, obs);
                wSum += 1.35;
            }
            // 3. Sharp edge contrast right on `uLead`!
            const int uEdgeA = std::clamp(int(std::floor(uLead)), 1, ow - 2);
            const int uEdgeB = std::clamp(uEdgeA + 1, 1, ow - 2);
            const double frac = uLead - double(uEdgeA);
            const double edgeAtLead = (1.0 - frac) * oEm.edge[size_t(v) * size_t(ow) + size_t(uEdgeA)] +
                                      frac * oEm.edge[size_t(v) * size_t(ow) + size_t(uEdgeB)];
            edgeBonusSum += 14.0 * edgeAtLead;
        }
        if (validRows * 2 < int(rows.size())) {
            scores.push_back(-1e6);
            continue;
        }
        const double meanErr = errSum / std::max(1.0, wSum);
        const double meanEdgeBonus = edgeBonusSum / double(validRows);
        const double priorReg = 0.0012 * std::pow(double(dzInt) - priorDepthMm, 2.0);
        const double score = -meanErr + meanEdgeBonus - priorReg;
        scores.push_back(score);
        if (score > bestScore) {
            bestScore = score;
            bestDzMm = double(dzInt);
        }
    }
    for (int i = 0; i < int(scores.size()); ++i) {
        const double dz = double(i + 2);
        if (std::abs(dz - bestDzMm) >= 8.0) secondScore = std::max(secondScore, scores[size_t(i)]);
    }
    const double peakMargin = (secondScore > -1e5 && bestScore > -1e5) ? std::max(0.0, bestScore - secondScore) : 0.0;
    const double fitQuality = bestScore > -1e5 ? std::clamp((26.0 + bestScore) / 18.0, 0.0, 1.0) : 0.0;
    const double sharpness = std::clamp(peakMargin / 3.2, 0.0, 1.0);
    const double confidence = round3(std::clamp(0.45 * fitQuality + 0.55 * sharpness, 0.0, 0.98));

    const double disparityPx = bestDzMm * 0.001 * obliqueView.camera.pixelsPerMeter * sinYaw;
    const double blendW = std::clamp((confidence - 0.20) / 0.45, 0.0, 1.0);
    const double recommendedMm = blendW * bestDzMm + (1.0 - blendW) * priorDepthMm;

    return {
        {"ok", true},
        {"occluded_in_oblique", false},
        {"oblique_view", obliqueView.camera.name},
        {"oblique_yaw_deg", round2(cameraYawDeg(obliqueView.camera))},
        {"support_z_m", round3(zSupport)},
        {"disparity_px", round2(disparityPx)},
        {"confidence", confidence},
        {"prior_depth_mm", round2(priorDepthMm)},
        {"inferred_depth_mm", round2(bestDzMm)},
        {"recommended_depth_mm", round2(recommendedMm)},
    };
}

// ---------------------------------------------------------------------------
// 5. Hull-Tangent Inclined Back-Carry Solver (`solveHullTangentBackCarry`)
// ---------------------------------------------------------------------------

nlohmann::json solveHullTangentBackCarry(const ReviewScene& coarseHull, const ReviewCamera& rearCam, int rearCropX, int rearCropY,
                                         const std::vector<std::array<double, 4>>& rearRingsSheetPx,
                                         const nlohmann::json& rearRetainerBands,
                                         const ReviewCamera* profileCam, int profCropX, int profCropY,
                                         const nlohmann::json& profileEndpointsPx,
                                         double minClearanceMm) {
    (void)profCropY;
    if (rearRingsSheetPx.size() < 2)
        throw std::invalid_argument("solveHullTangentBackCarry requires >= 2 rear stations");

    const ReviewRaster rasRear = rasterizeReview(coarseHull, rearCam);
    const int rw = rearCam.width, rh = rearCam.height;
    const double rearOxSheet = rearCam.originX + rearCropX;
    const double rearOySheet = rearCam.originY + rearCropY;
    const double ppm = rearCam.pixelsPerMeter;
    const double cMinM = std::max(0.001, minClearanceMm * 0.001);

    const double yRowTop = rearRingsSheetPx.front()[0];
    const double yRowBot = rearRingsSheetPx.back()[0];
    const double rowSpan = std::max(1e-6, yRowBot - yRowTop);

    struct Station {
        double t{};
        double rowSheet{}, cxSheet{}, hxM{}, hzM{};
        double wx{}, wy{};
        double hullRearZ{}; // world Z of rear body surface (negative on -Z back)
        bool hasHull{false};
    };
    std::vector<Station> stations;
    for (size_t i = 0; i + 1 < rearRingsSheetPx.size(); ++i) {
        const auto a = rearRingsSheetPx[i], b = rearRingsSheetPx[i + 1];
        const int sub = std::max(1, int(std::ceil(std::abs(b[0] - a[0]) / 6.0)));
        for (int k = 0; k < sub || (i + 2 == rearRingsSheetPx.size() && k == sub); ++k) {
            const double f = double(k) / sub;
            Station s;
            s.rowSheet = a[0] + (b[0] - a[0]) * f;
            s.cxSheet = a[1] + (b[1] - a[1]) * f;
            s.hxM = std::max(0.002, (a[2] + (b[2] - a[2]) * f) / ppm);
            s.hzM = std::max(0.002, (a[3] + (b[3] - a[3]) * f) * 0.001);
            s.t = std::clamp((s.rowSheet - yRowTop) / rowSpan, 0.0, 1.0);
            s.wx = (rearOxSheet - s.cxSheet) / ppm;
            s.wy = (rearOySheet - s.rowSheet) / ppm;

            const int lx = int(std::lround(s.cxSheet - rearCropX));
            const int ly = int(std::lround(s.rowSheet - rearCropY));
            const int radPx = std::max(2, int(std::ceil(s.hxM * ppm)));
            double maxRearwardDepth = -1e30; // `rasRear.depth` along `toward=(0,0,-1)` equals `-worldZ`!
            for (int dy = -2; dy <= 2; ++dy) {
                const int yy = std::clamp(ly + dy, 0, rh - 1);
                for (int dx = -radPx; dx <= radPx; ++dx) {
                    const int xx = std::clamp(lx + dx, 0, rw - 1);
                    if (rasRear.covered(xx, yy))
                        maxRearwardDepth = std::max(maxRearwardDepth, double(rasRear.depth[size_t(yy) * size_t(rw) + size_t(xx)]));
                }
            }
            if (maxRearwardDepth > -1e20) {
                s.hullRearZ = -maxRearwardDepth;
                s.hasHull = true;
            }
            stations.push_back(s);
        }
    }

    // Extract optional profile endpoint Z observations (`top_px` and/or `bottom_px` in profile sheet pixels).
    bool hasObsTop = false, hasObsBot = false;
    double zObsTop = 0.0, zObsBot = 0.0;
    if (profileCam && profileEndpointsPx.is_object()) {
        const CamBasis pBasis = camBasisOf(*profileCam);
        if (std::abs(pBasis.right.z) > 0.5) {
            auto decodeProfZ = [&](const J& pt, const Station& st) -> double {
                const double uLocal = pt.at(0).get<double>() - profCropX;
                const double uM = (uLocal - profileCam->originX) / profileCam->pixelsPerMeter;
                return (uM - st.wx * pBasis.right.x - st.wy * pBasis.right.y) / pBasis.right.z;
            };
            if (profileEndpointsPx.contains("top_px") && profileEndpointsPx.at("top_px").size() == 2) {
                zObsTop = decodeProfZ(profileEndpointsPx.at("top_px"), stations.front());
                hasObsTop = true;
            }
            if (profileEndpointsPx.contains("bottom_px") && profileEndpointsPx.at("bottom_px").size() == 2) {
                zObsBot = decodeProfZ(profileEndpointsPx.at("bottom_px"), stations.back());
                hasObsBot = true;
            }
        }
    }

    // Fit hull-hugging target line `z_upper_bound(t) = hullRearZ(t) - hz(t) - cMinM` first.
    double sumT = 0, sumTT = 0, sumZ = 0, sumTZ = 0, nHull = 0;
    for (const auto& s : stations) {
        if (!s.hasHull) continue;
        const double zTarget = s.hullRearZ - s.hzM - (cMinM + 0.004);
        sumT += s.t;
        sumTT += s.t * s.t;
        sumZ += zTarget;
        sumTZ += s.t * zTarget;
        nHull += 1.0;
    }
    double zTop = -0.26, zBot = -0.22;
    if (nHull >= 2.0) {
        const double det = nHull * sumTT - sumT * sumT;
        if (std::abs(det) > 1e-9) {
            zTop = (sumTT * sumZ - sumT * sumTZ) / det;
            const double slope = (nHull * sumTZ - sumT * sumZ) / det;
            zBot = zTop + slope;
        } else {
            zTop = zBot = sumZ / nHull;
        }
    }
    if (hasObsTop && hasObsBot) {
        zTop = zObsTop;
        zBot = zObsBot;
    } else if (hasObsTop) {
        zTop = zObsTop;
    } else if (hasObsBot) {
        zBot = zObsBot;
    }

    // Enforce hard non-penetration `zAxis(t_i) <= hullRearZ(i) - hz(i) - cMinM` at every station `i`!
    // When only one endpoint is observed in profile, pivot around the observed endpoint first before uniform shift.
    for (int iter = 0; iter < 24; ++iter) {
        double worstViolation = 0.0, worstT = 0.5;
        for (const auto& s : stations) {
            if (!s.hasHull) continue;
            const double maxAllowedZ = s.hullRearZ - s.hzM - cMinM;
            const double zNow = zTop + (zBot - zTop) * s.t;
            if (zNow - maxAllowedZ > worstViolation) {
                worstViolation = zNow - maxAllowedZ;
                worstT = s.t;
            }
        }
        if (worstViolation <= 1e-6) break;
        if (hasObsTop && !hasObsBot && worstT > 0.15) {
            zBot -= (worstViolation + 1e-4) / worstT;
        } else if (hasObsBot && !hasObsTop && worstT < 0.85) {
            zTop -= (worstViolation + 1e-4) / (1.0 - worstT);
        } else {
            zTop -= (worstViolation + 1e-4);
            zBot -= (worstViolation + 1e-4);
        }
    }

    double minClearanceAchievedMm = 1e9;
    for (const auto& s : stations) {
        if (!s.hasHull) continue;
        const double zNow = zTop + (zBot - zTop) * s.t;
        const double clearMm = (s.hullRearZ - (zNow + s.hzM)) * 1000.0;
        minClearanceAchievedMm = std::min(minClearanceAchievedMm, clearMm);
    }
    if (minClearanceAchievedMm > 1e8) minClearanceAchievedMm = minClearanceMm;

    // Solve every crossing rear retainer band (including profile-blocked middle retainers!) tangent to hull + weapon axis!
    J solvedBands = J::array();
    if (rearRetainerBands.is_array()) {
        for (size_t bi = 0; bi < rearRetainerBands.size(); ++bi) {
            const auto& bd = rearRetainerBands[bi];
            const std::string bName = bd.value("name", "Back_retainer_" + std::to_string(bi + 1));
            std::array<double, 4> srcRows = {0, 0, 0, 0};
            double xMinSheet = 1e9, xMaxSheet = -1e9, yMinSheet = 1e9, yMaxSheet = -1e9;
            if (bd.contains("source_rows") && bd.at("source_rows").size() == 4) {
                srcRows = bd.at("source_rows").get<std::array<double, 4>>();
                yMinSheet = *std::min_element(srcRows.begin(), srcRows.end());
                yMaxSheet = *std::max_element(srcRows.begin(), srcRows.end());
                if (bd.contains("source_x_px") && bd.at("source_x_px").size() == 2) {
                    xMinSheet = bd.at("source_x_px")[0].get<double>();
                    xMaxSheet = bd.at("source_x_px")[1].get<double>();
                }
            } else if (bd.contains("outline_px") && bd.at("outline_px").is_array()) {
                for (const auto& p : bd.at("outline_px")) {
                    xMinSheet = std::min(xMinSheet, p[0].get<double>());
                    xMaxSheet = std::max(xMaxSheet, p[0].get<double>());
                    yMinSheet = std::min(yMinSheet, p[1].get<double>());
                    yMaxSheet = std::max(yMaxSheet, p[1].get<double>());
                }
                srcRows = {yMinSheet, yMinSheet, yMaxSheet, yMaxSheet};
            }
            const double midRowSheet = 0.5 * (yMinSheet + yMaxSheet);
            const double heightM = bd.value("height_m", (rearOySheet - midRowSheet) / ppm);
            const double widthMm = bd.value("width_mm", std::clamp(((yMaxSheet - yMinSheet) / ppm) * 1000.0, 20.0, 75.0));
            const double thickMm = bd.value("thickness_mm", 4.8);
            const double tBand = std::clamp((midRowSheet - yRowTop) / rowSpan, 0.0, 1.0);
            const double weaponZAtBand = zTop + (zBot - zTop) * tBand;

            // Interpolate weapon world X and hull rear Z at `tBand`.
            double weaponXAtBand = stations.front().wx, hullZAtBand = stations.front().hullRearZ;
            for (size_t si = 0; si + 1 < stations.size(); ++si) {
                if (tBand >= stations[si].t && tBand <= stations[si + 1].t) {
                    const double f = (tBand - stations[si].t) / std::max(1e-6, stations[si + 1].t - stations[si].t);
                    weaponXAtBand = stations[si].wx + (stations[si + 1].wx - stations[si].wx) * f;
                    hullZAtBand = stations[si].hullRearZ + (stations[si + 1].hullRearZ - stations[si].hullRearZ) * f;
                    break;
                }
            }
            if (xMinSheet > xMaxSheet) {
                const double cxBand = rearOxSheet - weaponXAtBand * ppm;
                xMinSheet = cxBand - 26.0;
                xMaxSheet = cxBand + 26.0;
            }
            std::array<double, 2> socketX = {weaponXAtBand - 0.042, weaponXAtBand + 0.042};
            if (bd.contains("socket_x_m") && bd.at("socket_x_m").size() == 2) {
                socketX = bd.at("socket_x_m").get<std::array<double, 2>>();
            } else {
                const double wx0 = std::max(weaponXAtBand - 0.068, (rearOxSheet - xMaxSheet) / ppm);
                const double wx1 = std::min(weaponXAtBand + 0.068, (rearOxSheet - xMinSheet) / ppm);
                socketX = {std::min(wx0, weaponXAtBand - 0.030), std::max(wx1, weaponXAtBand + 0.030)};
                // Clamp sockets inside the central torso hull X span across the band's vertical width!
                const double halfBandM = 0.5 * widthMm * 0.001 + 0.015;
                double torsoXLo = 1e9, torsoXHi = -1e9;
                for (const Vec3& q : coarseHull.positions) {
                    if (std::abs(q.y - heightM) <= halfBandM && std::abs(q.x) <= 0.24) {
                        torsoXLo = std::min(torsoXLo, q.x);
                        torsoXHi = std::max(torsoXHi, q.x);
                    }
                }
                if (torsoXLo + 0.05 < torsoXHi) {
                    socketX[0] = std::clamp(socketX[0], torsoXLo + 0.018, torsoXHi - 0.048);
                    socketX[1] = std::clamp(socketX[1], socketX[0] + 0.030, torsoXHi - 0.018);
                }
            }

            solvedBands.push_back({
                {"name", bName},
                {"height_m", round3(heightM)},
                {"width_mm", round2(widthMm)},
                {"thickness_mm", round2(thickMm)},
                {"socket_x_m", {round3(socketX[0]), round3(socketX[1])}},
                {"source_rows", {round2(srcRows[0]), round2(srcRows[1]), round2(srcRows[2]), round2(srcRows[3])}},
                {"source_x_px", {round2(xMinSheet), round2(xMaxSheet)}},
                {"joint", bd.value("joint", std::string("Spine1"))},
                {"weapon_axis_z_m", round3(weaponZAtBand)},
                {"hull_rear_z_m", round3(hullZAtBand)},
                {"bridge_standoff_mm", round2((hullZAtBand - weaponZAtBand) * 1000.0)},
            });
        }
    }

    const double tiltDeg = std::atan2(std::abs(zTop - zBot), std::max(1e-4, std::abs(stations.front().wy - stations.back().wy))) * 180.0 / kPi;
    return {
        {"ok", true},
        {"axis_rear_z_m", {round3(zTop), round3(zBot)}},
        {"tilt_deg", round2(tiltDeg)},
        {"min_hull_clearance_mm", round2(minClearanceAchievedMm)},
        {"profile_top_observed", hasObsTop},
        {"profile_bottom_observed", hasObsBot},
        {"bands", solvedBands},
    };
}

// ---------------------------------------------------------------------------
// 6. Shortest-Valley `keep_clear` Arm Parting Seam Solver (`traceArmPartingSeams`)
// ---------------------------------------------------------------------------

namespace {

// Detect anatomical neck constriction height fraction `yNeckFrac in [0.55, 0.85]` across both heroic humanoids
// (`~0.82`) and stylized big-headed characters (`~0.60..0.68`) purely from front silhouette width variations!
double detectAnatomicalNeckFrac(const std::vector<uint8_t>& fig, int w, int h, int figTop, int figBot, double cxMid) {
    const int figH = std::max(20, figBot - figTop + 1);
    constexpr int N = 64;
    std::vector<double> yf(N), span(N, 0.0);
    for (int i = 0; i < N; ++i) {
        yf[size_t(i)] = 0.46 + 0.48 * double(i) / double(N - 1);
        const int ry = std::clamp(int(std::lround(double(figBot) - yf[size_t(i)] * double(figH))), 0, h - 1);
        int lx = w, rx = -1;
        for (int x = 0; x < w; ++x) {
            if (!fig[size_t(ry) * size_t(w) + size_t(x)]) continue;
            if (std::abs(double(x) - cxMid) > 0.34 * double(figH)) continue;
            lx = std::min(lx, x);
            rx = std::max(rx, x);
        }
        span[size_t(i)] = (rx > lx) ? double(rx - lx + 1) : 0.0;
    }
    // Simple 3-tap smoothing
    std::vector<double> sm = span;
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<double> nxt = sm;
        for (int i = 1; i + 1 < N; ++i) nxt[size_t(i)] = 0.25 * sm[size_t(i - 1)] + 0.5 * sm[size_t(i)] + 0.25 * sm[size_t(i + 1)];
        sm.swap(nxt);
    }
    // Look for a clear neck waist pinched between a wider head bulge above AND wider shoulders below (e.g. mascot/chibi proportions).
    double bestPinchNeck = -1.0, bestPinchScore = 0.0;
    for (int i = 6; i + 6 < N; ++i) {
        const double yCur = yf[size_t(i)];
        if (yCur < 0.55 || yCur > 0.85 || sm[size_t(i)] < 8.0) continue;
        double maxAbove = 0.0, maxBelow = 0.0;
        for (int j = i + 2; j < N && yf[size_t(j)] <= std::min(0.93, yCur + 0.24); ++j) maxAbove = std::max(maxAbove, sm[size_t(j)]);
        for (int j = std::max(0, i - 14); j <= i - 2; ++j) maxBelow = std::max(maxBelow, sm[size_t(j)]);
        const double headRatio = maxAbove / sm[size_t(i)];
        const double shoulderRatio = maxBelow / sm[size_t(i)];
        if (headRatio >= 1.12 && shoulderRatio >= 1.16) {
            const double sc = std::min(headRatio, shoulderRatio);
            if (sc > bestPinchScore) {
                bestPinchScore = sc;
                bestPinchNeck = yCur;
            }
        }
    }
    if (bestPinchNeck > 0.0) return bestPinchNeck;
    return 0.82; // Draped-hood or standard heroic humanoid neck height fraction
}

} // namespace

nlohmann::json traceArmPartingSeams(const ReviewView& frontView, const std::vector<int>& labelMap,
                                    const std::string& overlayPngPath, int overlayZoom) {
    const int w = frontView.camera.width, h = frontView.camera.height;
    const std::vector<uint8_t> fig = reviewDrawnFigure(frontView.rgba, w, h);
    int figTop = h, figBot = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (fig[size_t(y) * size_t(w) + size_t(x)]) {
                figTop = std::min(figTop, y);
                figBot = std::max(figBot, y);
            }
    if (figBot <= figTop + 20) {
        return {{"pose", "unknown"}, {"needs_parting_seams", false}, {"candidates", J::array()}};
    }
    const int figH = figBot - figTop + 1;
    const double cxMid = frontView.camera.originX;
    const double yNeckFrac = detectAnatomicalNeckFrac(fig, w, h, figTop, figBot, cxMid);
    const double armpitFrac = std::clamp(yNeckFrac - 0.10, 0.46, 0.72);

    // Count horizontal foreground runs across chest/ribcage rows to classify `arms_out` vs `arms_down`.
    int checkRows = 0, separatedRows = 0;
    const int chestY0 = std::clamp(int(std::lround(figBot - armpitFrac * figH)), 0, h - 1);
    const int chestY1 = std::clamp(int(std::lround(figBot - std::max(0.35, armpitFrac - 0.17) * figH)), 0, h - 1);
    for (int y = chestY0; y <= chestY1; ++y) {
        int runs = 0, gapLen = 999, runLen = 0;
        for (int x = 0; x < w; ++x) {
            if (fig[size_t(y) * size_t(w) + size_t(x)]) {
                if (runLen == 0 && gapLen >= 4) ++runs;
                ++runLen;
                gapLen = 0;
            } else {
                if (runLen > 0 && runLen < 4) --runs; // ignore tiny 1-3 px noise specks
                runLen = 0;
                ++gapLen;
            }
        }
        ++checkRows;
        if (runs >= 3) ++separatedRows;
    }

    if (checkRows > 0 && double(separatedRows) / double(checkRows) >= 0.50) {
        return {{"pose", "arms_out"},
                {"separated_chest_row_fraction", round3(double(separatedRows) / double(checkRows))},
                {"needs_parting_seams", false},
                {"candidates", J::array()}};
    }

    const EdgeMaps em = computeEdgeMaps(frontView.rgba, w, h);
    const std::vector<float> distOut = chamferToZero(fig, w, h);
    const bool hasLabels = (int(labelMap.size()) == w * h);

    J candidates = J::array();
    // Screen-left (`side = -1`, character right arm, `P1`) and screen-right (`side = +1`, character left arm, `P2`).
    for (int side : {-1, 1}) {
        const std::string cid = side < 0 ? "P1" : "P2";
        const std::string armDesc = side < 0 ? "character right upper arm and hand" : "character left upper arm and hand";
        const int xCorLo = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.36 : 0.08) * figH)), 2, w - 3);
        const int xCorHi = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.08 : 0.36) * figH)), 2, w - 3);
        const int ySeed = std::clamp(int(std::lround(figBot - armpitFrac * figH)), 2, h - 4);
        const int yNotchLo = std::clamp(int(std::lround(figBot - std::min(0.52, armpitFrac - 0.12) * figH)), ySeed + 12, h - 3);
        const int yNotchHi = std::clamp(int(std::lround(figBot - 0.24 * figH)), yNotchLo + 6, h - 2);

        // Locate lower concavity air-notch where background (`fig == 0`) sits strictly between inner torso (`fig == 1`) and outer hand/arm (`fig == 1`).
        int botX = -1, botY = -1;
        for (int y = yNotchLo; y <= yNotchHi && botX < 0; ++y) {
            for (int x = xCorLo; x <= xCorHi; ++x) {
                if (fig[size_t(y) * size_t(w) + size_t(x)]) continue;
                bool hasInner = false, hasOuter = false;
                for (int ix = x; ix != int(std::lround(cxMid)); ix -= side) {
                    if (ix < 0 || ix >= w) break;
                    if (fig[size_t(y) * size_t(w) + size_t(ix)]) {
                        hasInner = true;
                        break;
                    }
                }
                for (int ox = x; ox >= 0 && ox < w && std::abs(ox - x) <= int(0.18 * figH); ox += side) {
                    if (fig[size_t(y) * size_t(w) + size_t(ox)]) {
                        hasOuter = true;
                        break;
                    }
                }
                if (hasInner && hasOuter) {
                    botX = x;
                    botY = std::max(ySeed + 8, y - 1);
                    break;
                }
            }
        }
        // Fallback when even the hand/wrist is fused to the hip/thigh: pick strongest vertical dark crease in lower band.
        if (botX < 0) {
            botY = std::clamp(int(std::lround(figBot - 0.36 * figH)), ySeed + 12, h - 3);
            double bestCrease = -1e9;
            const int xFallLo = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.29 : 0.13) * figH)), xCorLo, xCorHi);
            const int xFallHi = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.13 : 0.29) * figH)), xCorLo, xCorHi);
            for (int x = xFallLo; x <= xFallHi; ++x) {
                const size_t idx = size_t(botY) * size_t(w) + size_t(x);
                if (!fig[idx]) continue;
                const double score = 2.0 * std::abs(double(em.gx[idx])) + (1.0 - double(em.L01[idx])) - 0.04 * std::abs(x - (cxMid + side * 0.20 * figH));
                if (score > bestCrease) {
                    bestCrease = score;
                    botX = x;
                }
            }
        }
        if (botX < 0) continue;

        // Downward-biased 8-connected Dijkstra shortest-valley path from armpit seed band (`y == ySeed`) to `(botX, botY)`.
        const int xTopLo = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.23 : 0.11) * figH)), xCorLo, xCorHi);
        const int xTopHi = std::clamp(int(std::lround(cxMid + (side < 0 ? -0.11 : 0.23) * figH)), xCorLo, xCorHi);
        const size_t N = size_t(w) * size_t(h);
        std::vector<double> dist(N, 1e30);
        std::vector<int> prev(N, -1);
        using Node = std::pair<double, int>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;

        for (int x = xTopLo; x <= xTopHi; ++x) {
            const size_t idx = size_t(ySeed) * size_t(w) + size_t(x);
            if (!fig[idx] || distOut[idx] < 3.0f) continue;
            const double startBias = 0.08 * std::abs(x - (cxMid + side * 0.165 * figH));
            dist[idx] = startBias;
            pq.push({startBias, int(idx)});
        }
        if (pq.empty()) {
            const int xFallback = std::clamp(int(std::lround(cxMid + side * 0.16 * figH)), xCorLo, xCorHi);
            const size_t idx = size_t(ySeed) * size_t(w) + size_t(xFallback);
            dist[idx] = 0.0;
            pq.push({0.0, int(idx)});
        }

        const int goalIdx = botY * w + botX;
        const int dx8[5] = {-1, 0, 1, -1, 1}; // downward + slight lateral steps keep parting curves smooth & monotone!
        const int dy8[5] = {1, 1, 1, 0, 0};
        while (!pq.empty()) {
            const auto [dCur, u] = pq.top();
            pq.pop();
            if (dCur > dist[size_t(u)] + 1e-9) continue;
            if (u == goalIdx) break;
            const int ux = u % w, uy = u / w;
            if (uy > botY + 2) continue;
            for (int k = 0; k < 5; ++k) {
                const int nx = ux + dx8[k], ny = uy + dy8[k];
                if (nx < xCorLo || nx > xCorHi || ny < ySeed || ny > botY + 2) continue;
                const size_t np = size_t(ny) * size_t(w) + size_t(nx);
                const bool nearGoal = std::hypot(nx - botX, ny - botY) <= 4.0;
                if (!fig[np] && !nearGoal) continue;

                const double stepLen = (dx8[k] != 0 && dy8[k] != 0) ? 1.32 : (dy8[k] == 0 ? 1.45 : 1.0);
                const double vertEdge = std::abs(double(em.gx[np])) + 0.45 * double(em.edge[np]);
                const double darkCrease = std::clamp(0.75 - double(em.L01[np]), 0.0, 0.75);
                bool onRegBorder = false;
                if (hasLabels && nx > 0 && nx + 1 < w)
                    onRegBorder = (labelMap[np - 1] != labelMap[np + 1]);
                const double evidence = 0.10 + 2.3 * vertEdge + 1.15 * darkCrease + (onRegBorder ? 0.65 : 0.0);
                double outerPenalty = 0.0;
                if (ny < botY - 12 && distOut[np] < 5.0f)
                    outerPenalty = 1.6 * double(5.0f - distOut[np]);
                const double stepCost = stepLen * (1.0 / evidence + outerPenalty);
                if (dCur + stepCost < dist[np]) {
                    dist[np] = dCur + stepCost;
                    prev[np] = u;
                    pq.push({dist[np], int(np)});
                }
            }
        }

        if (dist[size_t(goalIdx)] > 1e20) continue;
        std::vector<XY> rawPts;
        int cur = goalIdx;
        double edgeSupportSum = 0.0;
        while (cur >= 0) {
            const int px = cur % w, py = cur / w;
            rawPts.push_back({double(frontView.cropX + px), double(frontView.cropY + py)});
            edgeSupportSum += std::min(1.0, double(em.edge[size_t(py) * size_t(w) + size_t(px)]) * 2.2);
            cur = prev[size_t(cur)];
        }
        std::reverse(rawPts.begin(), rawPts.end());
        const std::vector<XY> simplified = simplifyOpenPolyline(rawPts, 2.2);
        const double meanSupport = rawPts.empty() ? 0.0 : edgeSupportSum / double(rawPts.size());

        J lineJson = J::array();
        for (const auto& p : simplified)
            lineJson.push_back({int(std::lround(p[0])), int(std::lround(p[1]))});

        candidates.push_back({
            {"id", cid},
            {"side", side < 0 ? "screen_left" : "screen_right"},
            {"between", {armDesc, "torso, belt and hip"}},
            {"view", frontView.camera.name},
            {"width_mm", 10.0},
            {"confidence", round3(std::clamp(0.45 + 0.50 * meanSupport, 0.35, 0.96))},
            {"line", lineJson},
        });
    }

    if (!overlayPngPath.empty()) {
        const int zoom = std::clamp(overlayZoom, 1, 4);
        const int W = w * zoom, H = h * zoom;
        std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3, 245);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const uint8_t* src = &frontView.rgba[(size_t(y / zoom) * size_t(w) + size_t(x / zoom)) * 4];
                uint8_t* dst = &rgb[(size_t(y) * size_t(W) + size_t(x)) * 3];
                dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
            }
        for (const auto& c : candidates) {
            const auto& ln = c.at("line");
            for (size_t i = 0; i + 1 < ln.size(); ++i) {
                const int x0 = int(std::lround((ln[i][0].get<double>() - frontView.cropX) * zoom));
                const int y0 = int(std::lround((ln[i][1].get<double>() - frontView.cropY) * zoom));
                const int x1 = int(std::lround((ln[i + 1][0].get<double>() - frontView.cropX) * zoom));
                const int y1 = int(std::lround((ln[i + 1][1].get<double>() - frontView.cropY) * zoom));
                drawLineRGB(rgb, W, H, x0, y0, x1, y1, {255, 52, 68}, std::max(1, zoom / 2));
            }
            if (!ln.empty()) {
                const int bx = int(std::lround((ln[0][0].get<double>() - frontView.cropX) * zoom));
                const int by = std::max(10, int(std::lround((ln[0][1].get<double>() - frontView.cropY) * zoom)) - 14);
                drawBadge(rgb, W, H, bx, by, c.at("id").get<std::string>(), {255, 72, 84}, std::max(1, zoom - 1));
            }
        }
        std::filesystem::create_directories(std::filesystem::path(overlayPngPath).parent_path());
        writeReviewPNG(overlayPngPath, W, H, 3, rgb);
    }

    return {
        {"pose", "arms_down"},
        {"separated_chest_row_fraction", round3(double(separatedRows) / std::max(1, checkRows))},
        {"needs_parting_seams", !candidates.empty()},
        {"overlay_png", overlayPngPath},
        {"candidates", candidates},
    };
}

// ---------------------------------------------------------------------------
namespace {

double smooth01(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

struct FgRun {
    int x0{}, x1{};
    double mid() const { return 0.5 * double(x0 + x1); }
    int width() const { return x1 - x0 + 1; }
};

std::vector<FgRun> extractRowRuns(const std::vector<uint8_t>& fig, int w, int h, int y, int minRunPx = 3, int bridgeGapPx = 2) {
    std::vector<FgRun> raw;
    if (y < 0 || y >= h) return raw;
    int x = 0;
    while (x < w) {
        while (x < w && !fig[size_t(y) * size_t(w) + size_t(x)]) ++x;
        if (x >= w) break;
        int xStart = x;
        while (x < w && fig[size_t(y) * size_t(w) + size_t(x)]) ++x;
        int xEnd = x - 1;
        if (!raw.empty() && xStart - raw.back().x1 - 1 <= bridgeGapPx) {
            raw.back().x1 = xEnd;
        } else {
            raw.push_back({xStart, xEnd});
        }
    }
    std::vector<FgRun> clean;
    for (const auto& r : raw)
        if (r.width() >= minRunPx) clean.push_back(r);
    return clean;
}

std::vector<double> smooth1DVec(const std::vector<double>& in, double sigma) {
    if (in.size() <= 2 || sigma <= 0.05) return in;
    const int rad = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<double> out(in.size(), 0.0);
    for (size_t i = 0; i < in.size(); ++i) {
        double acc = 0.0, wSum = 0.0;
        for (int d = -rad; d <= rad; ++d) {
            const size_t j = size_t(std::clamp<int>(int(i) + d, 0, int(in.size()) - 1));
            const double w = std::exp(-0.5 * double(d * d) / (sigma * sigma));
            acc += w * in[j];
            wSum += w;
        }
        out[i] = acc / std::max(1e-12, wSum);
    }
    return out;
}

std::vector<double> rollingQuantile1D(const std::vector<double>& in, int halfWin, double q) {
    if (in.empty() || halfWin <= 0) return in;
    std::vector<double> out(in.size());
    std::vector<double> buf;
    for (size_t i = 0; i < in.size(); ++i) {
        buf.clear();
        for (int d = -halfWin; d <= halfWin; ++d) {
            const size_t j = size_t(std::clamp<int>(int(i) + d, 0, int(in.size()) - 1));
            buf.push_back(in[j]);
        }
        std::sort(buf.begin(), buf.end());
        const size_t k = size_t(std::clamp<int>(int(std::lround(q * double(buf.size() - 1))), 0, int(buf.size()) - 1));
        out[i] = buf[k];
    }
    return out;
}

double interpPiecewiseLinear(double x, const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.empty()) return 0.0;
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    auto it = std::upper_bound(xs.begin(), xs.end(), x);
    const size_t hi = std::clamp<size_t>(size_t(it - xs.begin()), 1, xs.size() - 1);
    const size_t lo = hi - 1;
    const double t = (x - xs[lo]) / std::max(1e-9, xs[hi] - xs[lo]);
    return ys[lo] * (1.0 - t) + ys[hi] * t;
}

std::vector<XY> rectRoundedOutline(double x0, double y0, double x1, double y1, double rPx = 3.0) {
    if (x1 < x0 + 2.0) x1 = x0 + 2.0;
    if (y1 < y0 + 2.0) y1 = y0 + 2.0;
    const double r = std::min({rPx, 0.35 * (x1 - x0), 0.35 * (y1 - y0)});
    return {
        {round2(x0 + r), round2(y0)},     {round2(x1 - r), round2(y0)},
        {round2(x1), round2(y0 + r)},     {round2(x1), round2(y1 - r)},
        {round2(x1 - r), round2(y1)},     {round2(x0 + r), round2(y1)},
        {round2(x0), round2(y1 - r)},     {round2(x0), round2(y0 + r)},
    };
}

J makeSyntheticRegionJson(int id, const std::vector<XY>& outlineSheet, const std::string& kind,
                          const std::string& mat, double contrast01 = 0.55) {
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, area2 = 0.0;
    for (size_t i = 0; i < outlineSheet.size(); ++i) {
        const XY& a = outlineSheet[i];
        const XY& b = outlineSheet[(i + 1) % outlineSheet.size()];
        x0 = std::min(x0, a[0]); x1 = std::max(x1, a[0]);
        y0 = std::min(y0, a[1]); y1 = std::max(y1, a[1]);
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    return {
        {"id", id},
        {"area_px", std::max(12, int(std::lround(0.5 * std::abs(area2))))},
        {"bbox_sheet_px", {round2(x0), round2(y0), round2(x1), round2(y1)}},
        {"centroid_sheet_px", {round2(0.5 * (x0 + x1)), round2(0.5 * (y0 + y1))}},
        {"width_px", round2(std::max(4.0, x1 - x0))},
        {"height_px", round2(std::max(4.0, y1 - y0))},
        {"elongation", round2(std::max(x1 - x0, y1 - y0) / std::max(2.0, std::min(x1 - x0, y1 - y0)))},
        {"shading_contrast_01", round3(contrast01)},
        {"suggested_kind", kind},
        {"suggested_material", mat},
        {"outline_px", outlineSheet},
    };
}

} // namespace

// ---------------------------------------------------------------------------
// 6b. Multi-View Shelf-Free Anatomical Tube Synthesis (`synthesizeBodySections`)
// ---------------------------------------------------------------------------

nlohmann::json synthesizeBodySections(const std::vector<ReviewView>& views,
                                      const nlohmann::json& parting,
                                      const nlohmann::json& viewProposals) {
    (void)viewProposals;
    const ReviewView* front = nullptr;
    const ReviewView* prof = nullptr;
    for (const auto& v : views) {
        if (v.camera.name == "front") front = &v;
        else if (v.camera.name == "profile") prof = &v;
    }
    if (!front || !prof) return J::object();
    const auto& fCam = front->camera;
    const auto& pCam = prof->camera;
    if (std::abs(fCam.towardCamera.x * pCam.towardCamera.x + fCam.towardCamera.z * pCam.towardCamera.z) > 0.05 ||
        std::abs(fCam.up.y - 1.0) > 0.005 || std::abs(pCam.up.y - 1.0) > 0.005) {
        return J::object();
    }

    const int wf = fCam.width, hf = fCam.height;
    const int wp = pCam.width, hp = pCam.height;
    const auto figF = reviewDrawnFigure(front->rgba, wf, hf);
    const auto figP = reviewDrawnFigure(prof->rgba, wp, hp);

    int fTopRow = hf, fBotRow = -1;
    for (int y = 0; y < hf; ++y)
        for (int x = 0; x < wf; ++x)
            if (figF[size_t(y) * size_t(wf) + size_t(x)]) {
                fTopRow = std::min(fTopRow, y);
                fBotRow = std::max(fBotRow, y);
            }
    if (fBotRow <= fTopRow + 24) return J::object();

    const double ppmF = fCam.pixelsPerMeter, ppmP = pCam.pixelsPerMeter;
    const double oxF = fCam.originX, oyF = fCam.originY;
    const double oxP = pCam.originX, oyP = pCam.originY;
    const double yTopM = (oyF - double(fTopRow)) / ppmF;
    const double yBotM = (oyF - double(fBotRow)) / ppmF;
    const double H = std::max(0.35, yTopM - yBotM);
    const double sH = std::clamp(H / 1.78, 0.3, 2.8);
    const double yNeckFrac = detectAnatomicalNeckFrac(figF, wf, hf, fTopRow, fBotRow, oxF);
    const double yNeckM = yBotM + yNeckFrac * H;

    // Parse P1 (character right / screen left, x < 0) and P2 (character left / screen right, x > 0) parting curves.
    std::vector<double> p1Ys, p1Xs, p2Ys, p2Xs;
    if (parting.is_object() && parting.contains("candidates")) {
        for (const auto& c : parting["candidates"]) {
            const std::string cid = c.value("id", std::string());
            std::vector<std::pair<double, double>> pts;
            for (const auto& pt : c.at("line")) {
                const double sx = pt[0].get<double>() - front->cropX;
                const double sy = pt[1].get<double>() - front->cropY;
                pts.push_back({(oyF - sy) / ppmF, (sx - oxF) / ppmF});
            }
            std::sort(pts.begin(), pts.end());
            for (const auto& [ym, xm] : pts) {
                if (cid == "P1") {
                    if (p1Ys.empty() || ym > p1Ys.back() + 1e-4) { p1Ys.push_back(ym); p1Xs.push_back(xm); }
                } else if (cid == "P2") {
                    if (p2Ys.empty() || ym > p2Ys.back() + 1e-4) { p2Ys.push_back(ym); p2Xs.push_back(xm); }
                }
            }
        }
    }
    const bool hasParting = (p1Ys.size() >= 2 && p2Ys.size() >= 2);
    const double yPartBotM = hasParting ? std::max(p1Ys.front(), p2Ys.front()) : (yBotM + 0.42 * H);
    const double yPartTopM = hasParting ? std::min(p1Ys.back(), p2Ys.back()) : (yBotM + 0.72 * H);

    // Detect genuine inter-leg crotch split height `yCrotchM` strictly in `[0.12 H, 0.41 H]` where left & right leg runs
    // closely straddle `oxF` (never mistaking an outer hand-to-hip gap at ~0.50 H for the crotch!).
    double yCrotchM = yBotM + 0.34 * H;
    bool foundCrotch = false;
    const double minLegW = 0.042 * H * ppmF;
    const double maxInnerDist = 0.065 * H * ppmF;
    for (int s = 0; s <= 80; ++s) {
        const double ym = yBotM + (0.12 + 0.29 * double(s) / 80.0) * H;
        const int ry = std::clamp(int(std::lround(oyF - ym * ppmF)), 0, hf - 1);
        const auto runs = extractRowRuns(figF, wf, hf, ry, 4, 2);
        const FgRun *leftLeg = nullptr, *rightLeg = nullptr;
        for (const auto& r : runs) {
            if (double(r.width()) < minLegW) continue;
            if (r.mid() < oxF - 2.0 && r.x1 >= oxF - maxInnerDist && r.x1 <= oxF + 4.0) leftLeg = &r;
            if (r.mid() > oxF + 2.0 && r.x0 >= oxF - 4.0 && r.x0 <= oxF + maxInnerDist && !rightLeg) rightLeg = &r;
        }
        if (leftLeg && rightLeg && rightLeg->x0 - leftLeg->x1 >= 2 && rightLeg->x0 - leftLeg->x1 <= int(0.11 * H * ppmF)) {
            yCrotchM = ym;
            foundCrotch = true;
        }
    }
    if (!foundCrotch) yCrotchM = yBotM + 0.34 * H;

    // Helper: main profile fore-aft bounds `[uMinM, uMaxM]` in profile camera horizontal meters `(profLocalX - oxP)/ppmP`
    // at world height `ym`, automatically ignoring thin detached back-weapon tips!
    auto sampleProfileMainBoundsM = [&](double ym, bool upperBody) -> std::array<double, 2> {
        const int py = std::clamp(int(std::lround(oyP - ym * ppmP)), 0, hp - 1);
        auto runs = extractRowRuns(figP, wp, hp, py, 3, 2);
        if (runs.empty()) return {-0.08 * sH, 0.08 * sH};
        const FgRun* best = &runs.front();
        double bestScore = -1e9;
        for (const auto& r : runs) {
            const double dist0 = (oxP >= r.x0 && oxP <= r.x1) ? 0.0 : std::min(std::abs(oxP - r.x0), std::abs(oxP - r.x1));
            const double sc = double(r.width()) - 1.65 * dist0;
            if (sc > bestScore) { bestScore = sc; best = &r; }
        }
        double u0 = (double(best->x0) - oxP) / ppmP;
        double u1 = (double(best->x1) - oxP) / ppmP;
        if (upperBody && ym > yNeckM - 0.01 * H && yNeckFrac >= 0.76) {
            const double maxHalfD = 0.145 * sH;
            const double mid = std::clamp(0.5 * (u0 + u1), -0.06 * sH, 0.06 * sH);
            u0 = std::max(u0, mid - maxHalfD);
            u1 = std::min(u1, mid + maxHalfD);
        }
        return {u0, u1};
    };

    auto toRingJson = [&](double ym, double xMinM, double xMaxM, double pMinM, double pMaxM) -> J {
        if (xMaxM < xMinM + 0.008) {
            const double m = 0.5 * (xMinM + xMaxM);
            xMinM = m - 0.004; xMaxM = m + 0.004;
        }
        if (pMaxM < pMinM + 0.008) {
            const double m = 0.5 * (pMinM + pMaxM);
            pMinM = m - 0.004; pMaxM = m + 0.004;
        }
        return {
            round2(front->cropY + oyF - ym * ppmF),
            round2(front->cropX + oxF + xMinM * ppmF),
            round2(front->cropX + oxF + xMaxM * ppmF),
            round2(prof->cropX + oxP + pMinM * ppmP),
            round2(prof->cropX + oxP + pMaxM * ppmP),
        };
    };

    // 1. Continuous central `torso` column (`pelvis -> waist -> chest -> neck -> head/hood`) with ZERO internal end-caps!
    constexpr int nTorso = 36;
    const double yTorsoLo = std::max(yBotM + 0.22 * H, yCrotchM - 0.025 * H);
    const double yTorsoHi = yTopM - 0.003 * H;
    std::vector<double> tY(nTorso), tXL(nTorso), tXR(nTorso), tPL(nTorso), tPR(nTorso);
    for (int i = 0; i < nTorso; ++i) {
        const double ym = yTorsoLo + (yTorsoHi - yTorsoLo) * double(i) / double(nTorso - 1);
        tY[size_t(i)] = ym;
        const int fy = std::clamp(int(std::lround(oyF - ym * ppmF)), 0, hf - 1);
        const auto runs = extractRowRuns(figF, wf, hf, fy, 3, 2);

        double xL = -0.11 * sH, xR = 0.11 * sH;
        if (!runs.empty()) {
            if (ym > yNeckM + 0.025 * H) {
                // Cranial / ear zone: union symmetric cranial runs while excluding detached lateral weapon tips on humanoid shoulders!
                const double cranCap = (yNeckFrac < 0.75) ? (0.34 * sH) : (0.155 * sH);
                double uLo = 1e9, uHi = -1e9;
                for (const auto& r : runs) {
                    const double rl = (double(r.x0) - oxF) / ppmF, rr = (double(r.x1) - oxF) / ppmF;
                    if (rl > cranCap || rr < -cranCap) continue;
                    uLo = std::min(uLo, std::max(rl, -cranCap));
                    uHi = std::max(uHi, std::min(rr, cranCap));
                }
                if (uLo < uHi) { xL = uLo; xR = uHi; }
            } else {
                const FgRun* cRun = &runs.front();
                double bestD = 1e9;
                for (const auto& r : runs) {
                    const double d = (oxF >= r.x0 && oxF <= r.x1) ? 0.0 : std::min(std::abs(oxF - r.x0), std::abs(oxF - r.x1));
                    if (d < bestD) { bestD = d; cRun = &r; }
                }
                xL = (double(cRun->x0) - oxF) / ppmF;
                xR = (double(cRun->x1) - oxF) / ppmF;
            }
        }
        if (hasParting && ym <= yPartTopM + 0.035 * H) {
            const double ymClamped = std::clamp(ym, yPartBotM, yPartTopM);
            const double p1 = interpPiecewiseLinear(ymClamped, p1Ys, p1Xs);
            const double p2 = interpPiecewiseLinear(ymClamped, p2Ys, p2Xs);
            const double wPart = 1.0 - smooth01((ym - (yPartTopM - 0.015 * H)) / (0.050 * H));
            const double innerL = std::max(xL, p1 + 0.004 * sH);
            const double innerR = std::min(xR, p2 - 0.004 * sH);
            xL = xL * (1.0 - wPart) + innerL * wPart;
            xR = xR * (1.0 - wPart) + innerR * wPart;
        }
        tXL[size_t(i)] = xL;
        tXR[size_t(i)] = xR;

        const auto pb = sampleProfileMainBoundsM(ym, true);
        tPL[size_t(i)] = pb[0];
        tPR[size_t(i)] = pb[1];
    }

    if (pCam.towardCamera.x >= 0.0) {
        const auto opened = rollingQuantile1D(tPL, 3, 0.68);
        for (size_t i = 0; i < nTorso; ++i) {
            const double yf = (tY[i] - yBotM) / H;
            const double pouchZone = smooth01((yf - 0.45) / 0.06) * (1.0 - smooth01((yf - 0.76) / 0.06));
            tPL[i] = tPL[i] * (1.0 - 0.75 * pouchZone) + opened[i] * (0.75 * pouchZone);
        }
    } else {
        const auto opened = rollingQuantile1D(tPR, 3, 0.32);
        for (size_t i = 0; i < nTorso; ++i) {
            const double yf = (tY[i] - yBotM) / H;
            const double pouchZone = smooth01((yf - 0.45) / 0.06) * (1.0 - smooth01((yf - 0.76) / 0.06));
            tPR[i] = tPR[i] * (1.0 - 0.75 * pouchZone) + opened[i] * (0.75 * pouchZone);
        }
    }
    tXL = smooth1DVec(tXL, 2.0);
    tXR = smooth1DVec(tXR, 2.0);
    tPL = smooth1DVec(tPL, 2.1);
    tPR = smooth1DVec(tPR, 2.1);

    // Rounded cranial dome at top 2 stations & gentle pelvic tuck at bottom-most station (inside upper thighs).
    for (int k = 0; k < 2; ++k) {
        const size_t idx = size_t(nTorso - 2 + k);
        const double dom = (k == 0) ? 0.78 : 0.42;
        const double mx = 0.5 * (tXL[idx] + tXR[idx]), hx = 0.5 * (tXR[idx] - tXL[idx]) * dom;
        const double mp = 0.5 * (tPL[idx] + tPR[idx]), hp2 = 0.5 * (tPR[idx] - tPL[idx]) * dom;
        tXL[idx] = mx - hx; tXR[idx] = mx + hx;
        tPL[idx] = mp - hp2; tPR[idx] = mp + hp2;
    }
    {
        const double mx = 0.5 * (tXL[0] + tXR[0]), hx = 0.5 * (tXR[0] - tXL[0]) * 0.74;
        const double mp = 0.5 * (tPL[0] + tPR[0]), hp2 = 0.5 * (tPR[0] - tPL[0]) * 0.74;
        tXL[0] = mx - hx; tXR[0] = mx + hx;
        tPL[0] = mp - hp2; tPR[0] = mp + hp2;
    }

    J partsJson = J::array();
    {
        J rings = J::array();
        for (int i = 0; i < nTorso; ++i)
            rings.push_back(toRingJson(tY[size_t(i)], tXL[size_t(i)], tXR[size_t(i)], tPL[size_t(i)], tPR[size_t(i)]));
        partsJson.push_back({{"name", "torso"},
                             {"exponent", 2.15},
                             {"blend_mm", 14.0},
                             {"clip_front_silhouette", true},
                             {"rings", std::move(rings)}});
    }

    // 2. Left & Right Arms (`right_arm` on x < 0, `left_arm` on x > 0):
    //    Full length from wrist/fingertips through forearm, bicep, and deltoid, with top 2 stations tucked strictly
    //    INSIDE `torso` so the upper arm welds solidly into the shoulder with ZERO exposed horizontal cap!
    for (int side : {-1, 1}) {
        const std::string armName = (side < 0) ? "right_arm" : "left_arm";
        const std::vector<double>& pYs = (side < 0) ? p1Ys : p2Ys;
        const std::vector<double>& pXs = (side < 0) ? p1Xs : p2Xs;

        std::vector<double> aY, aXL, aXR, aPL, aPR;
        const double yScanLo = yBotM + 0.24 * H;
        const double yShoulderJoin = std::min(yNeckM - 0.015 * H,
                                              (hasParting ? yPartTopM : (yNeckM - 0.10 * H)) + 0.085 * H);
        constexpr int nArm = 20;
        for (int i = 0; i < nArm; ++i) {
            const double ym = yScanLo + (yShoulderJoin - yScanLo) * double(i) / double(nArm - 1);
            const int fy = std::clamp(int(std::lround(oyF - ym * ppmF)), 0, hf - 1);
            const auto runs = extractRowRuns(figF, wf, hf, fy, 3, 2);
            if (runs.empty()) continue;

            double xInner = 0.0, xOuter = 0.0;
            bool validRow = false;
            if (hasParting && ym <= yPartTopM) {
                const double seamX = interpPiecewiseLinear(std::max(ym, pYs.front()), pYs, pXs);
                if (side < 0) {
                    const double outer = (double(runs.front().x0) - oxF) / ppmF;
                    if (seamX - outer >= 0.018 * sH) { xOuter = outer; xInner = seamX - 0.004 * sH; validRow = true; }
                } else {
                    const double outer = (double(runs.back().x1) - oxF) / ppmF;
                    if (outer - seamX >= 0.018 * sH) { xInner = seamX + 0.004 * sH; xOuter = outer; validRow = true; }
                }
            } else if (!hasParting && runs.size() >= 3 && ym <= yBotM + 0.71 * H) {
                const FgRun& rArm = (side < 0) ? runs.front() : runs.back();
                xOuter = (double(side < 0 ? rArm.x0 : rArm.x1) - oxF) / ppmF;
                xInner = (double(side < 0 ? rArm.x1 : rArm.x0) - oxF) / ppmF;
                validRow = std::abs(xOuter - xInner) >= 0.018 * sH;
            } else if (!aY.empty()) {
                // Deltoid / shoulder weld zone: outer wall follows sloped shoulder silhouette inward while inner wall
                // reaches 38 mm INSIDE `torso`, tucking completely inside `torso` on the top 2 stations!
                const double tDeltoid = smooth01((ym - yPartTopM) / std::max(0.025, yShoulderJoin - yPartTopM));
                const double tL = interpPiecewiseLinear(ym, tY, tXL);
                const double tR = interpPiecewiseLinear(ym, tY, tXR);
                const double rawOuter = (double(side < 0 ? runs.front().x0 : runs.back().x1) - oxF) / ppmF;
                if (side < 0) {
                    const double insideTargetL = std::min(tR - 0.030 * sH, tL + 0.022 * sH);
                    xOuter = rawOuter * (1.0 - tDeltoid * tDeltoid) + insideTargetL * (tDeltoid * tDeltoid);
                    xInner = std::min(tR - 0.016 * sH, tL + 0.046 * sH);
                } else {
                    const double insideTargetR = std::max(tL + 0.030 * sH, tR - 0.022 * sH);
                    xOuter = rawOuter * (1.0 - tDeltoid * tDeltoid) + insideTargetR * (tDeltoid * tDeltoid);
                    xInner = std::max(tL + 0.016 * sH, tR - 0.046 * sH);
                }
                validRow = true;
            }
            if (!validRow) continue;

            const double xLo = std::min(xInner, xOuter), xHi = std::max(xInner, xOuter);
            const double halfW = std::max(0.010 * sH, 0.5 * (xHi - xLo));
            const double tPLy = interpPiecewiseLinear(ym, tY, tPL);
            const double tPRy = interpPiecewiseLinear(ym, tY, tPR);
            const double torsoMidP = 0.5 * (tPLy + tPRy);
            const double halfD = std::min(0.42 * (tPRy - tPLy), std::clamp(1.02 * halfW, 0.024 * sH, 0.066 * sH));
            const double fwdDir = (pCam.towardCamera.x >= 0.0) ? -1.0 : 1.0;
            const double wristFwd = fwdDir * 0.012 * sH * (1.0 - smooth01((ym - (yBotM + 0.42 * H)) / (0.26 * H)));
            const double midP = torsoMidP + wristFwd;

            aY.push_back(ym);
            aXL.push_back(xLo);
            aXR.push_back(xHi);
            aPL.push_back(midP - halfD);
            aPR.push_back(midP + halfD);
        }
        if (aY.size() >= 5) {
            aXL = smooth1DVec(aXL, 1.5);
            aXR = smooth1DVec(aXR, 1.5);
            aPL = smooth1DVec(aPL, 1.6);
            aPR = smooth1DVec(aPR, 1.6);
            // Force top-most station strictly inside `torso` so `d_arm`'s flat top cap is 100% enclosed inside `torso`!
            const size_t topI = aY.size() - 1;
            const double tL = interpPiecewiseLinear(aY[topI], tY, tXL), tR = interpPiecewiseLinear(aY[topI], tY, tXR);
            const double tP0 = interpPiecewiseLinear(aY[topI], tY, tPL), tP1 = interpPiecewiseLinear(aY[topI], tY, tPR);
            if (side < 0) {
                aXL[topI] = tL + 0.018 * sH;
                aXR[topI] = std::min(tR - 0.018 * sH, tL + 0.052 * sH);
            } else {
                aXL[topI] = std::max(tL + 0.018 * sH, tR - 0.052 * sH);
                aXR[topI] = tR - 0.018 * sH;
            }
            const double mpTop = 0.5 * (tP0 + tP1), hdTop = std::max(0.014 * sH, 0.28 * (tP1 - tP0));
            aPL[topI] = mpTop - hdTop;
            aPR[topI] = mpTop + hdTop;

            // Gentle fingertip taper on bottom ring
            const double mx0 = 0.5 * (aXL[0] + aXR[0]), hw0 = 0.58 * 0.5 * (aXR[0] - aXL[0]);
            const double mp0 = 0.5 * (aPL[0] + aPR[0]), hd0 = 0.58 * 0.5 * (aPR[0] - aPL[0]);
            aXL[0] = mx0 - hw0; aXR[0] = mx0 + hw0;
            aPL[0] = mp0 - hd0; aPR[0] = mp0 + hd0;

            J rings = J::array();
            for (size_t i = 0; i < aY.size(); ++i)
                rings.push_back(toRingJson(aY[i], aXL[i], aXR[i], aPL[i], aPR[i]));
            partsJson.push_back({{"name", armName},
                                 {"exponent", 2.05},
                                 {"blend_mm", 16.0},
                                 {"clip_front_silhouette", true},
                                 {"rings", std::move(rings)}});
        }
    }

    // 3. Left & Right Legs + Feet/Toes (`right_leg`, `left_leg`, `right_foot_toes`, `left_foot_toes`):
    //    Strictly capped below `0.48 H` (`<< 0.56 H`) and clamped inside hip parting seams so legs NEVER grab hanging hands!
    const double hipOuterLeftM = hasParting ? (interpPiecewiseLinear(yPartBotM, p1Ys, p1Xs) + 0.006 * sH) : (-0.155 * sH);
    const double hipOuterRightM = hasParting ? (interpPiecewiseLinear(yPartBotM, p2Ys, p2Xs) - 0.006 * sH) : (0.155 * sH);
    for (int side : {-1, 1}) {
        const std::string legName = (side < 0) ? "right_leg" : "left_leg";
        const std::string footName = (side < 0) ? "right_foot_toes" : "left_foot_toes";
        constexpr int nLeg = 16;
        const double yLegLo = yBotM + 0.052 * H;
        const double yLegHi = std::min(yBotM + 0.47 * H, yCrotchM + 0.068 * H);
        std::vector<double> lY, lXL, lXR, lPL, lPR;

        for (int i = 0; i < nLeg; ++i) {
            const double ym = yLegLo + (yLegHi - yLegLo) * double(i) / double(nLeg - 1);
            const int fy = std::clamp(int(std::lround(oyF - ym * ppmF)), 0, hf - 1);
            const auto runs = extractRowRuns(figF, wf, hf, fy, 3, 2);
            if (runs.empty()) continue;

            // Pick the foreground run closest to the expected thigh/shin axis `side * 0.068 * H` (ignoring outer hand runs!)
            const double targetLegPx = oxF + double(side) * 0.068 * H * ppmF;
            const FgRun* bestLegRun = nullptr;
            double bestDist = 1e9;
            for (const auto& r : runs) {
                if (side < 0 && r.x0 > oxF + 4.0) continue;
                if (side > 0 && r.x1 < oxF - 4.0) continue;
                const double d = (targetLegPx >= r.x0 && targetLegPx <= r.x1)
                                     ? 0.0
                                     : std::min(std::abs(targetLegPx - r.x0), std::abs(targetLegPx - r.x1));
                if (d < bestDist) { bestDist = d; bestLegRun = &r; }
            }
            if (!bestLegRun) continue;

            double xLo = (double(bestLegRun->x0) - oxF) / ppmF;
            double xHi = (double(bestLegRun->x1) - oxF) / ppmF;
            if (ym > yBotM + 0.28 * H) {
                xLo = std::max(xLo, hipOuterLeftM);
                xHi = std::min(xHi, hipOuterRightM);
            }
            if (ym <= yCrotchM) {
                if (side < 0) xHi = std::min(xHi, -0.005 * sH);
                else xLo = std::max(xLo, 0.005 * sH);
            } else {
                const double tuck = smooth01((ym - yCrotchM) / std::max(0.02, yLegHi - yCrotchM));
                const double tL = interpPiecewiseLinear(ym, tY, tXL), tR = interpPiecewiseLinear(ym, tY, tXR);
                if (side < 0) {
                    xLo = std::max(xLo, tL + 0.016 * sH * tuck);
                    xHi = -0.008 * sH * (1.0 - 0.5 * tuck);
                } else {
                    xLo = 0.008 * sH * (1.0 - 0.5 * tuck);
                    xHi = std::min(xHi, tR - 0.016 * sH * tuck);
                }
            }
            if (xHi < xLo + 0.018 * sH) {
                const double m = 0.5 * (xLo + xHi);
                xLo = m - 0.012 * sH; xHi = m + 0.012 * sH;
            }
            const auto pb = sampleProfileMainBoundsM(ym, false);
            const double maxHalfD = std::max(0.045 * sH, 0.66 * (xHi - xLo));
            const double mp = 0.5 * (pb[0] + pb[1]);
            const double hd = std::min(0.5 * (pb[1] - pb[0]), maxHalfD);

            lY.push_back(ym);
            lXL.push_back(xLo);
            lXR.push_back(xHi);
            lPL.push_back(mp - hd);
            lPR.push_back(mp + hd);
        }
        if (lY.size() >= 4) {
            lXL = smooth1DVec(lXL, 1.4);
            lXR = smooth1DVec(lXR, 1.4);
            lPL = smooth1DVec(lPL, 1.5);
            lPR = smooth1DVec(lPR, 1.5);
            // Tuck top-most hip station strictly inside `torso` pelvis so zero leg-cap horizontal faces are exposed!
            const size_t topI = lY.size() - 1;
            const double tL = interpPiecewiseLinear(lY[topI], tY, tXL), tR = interpPiecewiseLinear(lY[topI], tY, tXR);
            const double tP0 = interpPiecewiseLinear(lY[topI], tY, tPL), tP1 = interpPiecewiseLinear(lY[topI], tY, tPR);
            if (side < 0) { lXL[topI] = std::max(lXL[topI], tL + 0.016 * sH); lXR[topI] = std::min(lXR[topI], -0.006 * sH); }
            else { lXL[topI] = std::max(lXL[topI], 0.006 * sH); lXR[topI] = std::min(lXR[topI], tR - 0.016 * sH); }
            lPL[topI] = std::max(lPL[topI], tP0 + 0.016 * sH);
            lPR[topI] = std::min(lPR[topI], tP1 - 0.016 * sH);

            J rings = J::array();
            for (size_t i = 0; i < lY.size(); ++i)
                rings.push_back(toRingJson(lY[i], lXL[i], lXR[i], lPL[i], lPR[i]));
            partsJson.push_back({{"name", legName},
                                 {"exponent", 2.10},
                                 {"blend_mm", 14.0},
                                 {"clip_front_silhouette", true},
                                 {"rings", std::move(rings)}});
        }

        // Foot & toes (`yBotM + 0.003 H .. yBotM + 0.090 H`)
        std::vector<double> ftY, ftXL, ftXR, ftPL, ftPR;
        constexpr int nFoot = 6;
        for (int i = 0; i < nFoot; ++i) {
            const double ym = yBotM + (0.003 + 0.087 * double(i) / double(nFoot - 1)) * H;
            const int fy = std::clamp(int(std::lround(oyF - ym * ppmF)), 0, hf - 1);
            const auto runs = extractRowRuns(figF, wf, hf, fy, 3, 2);
            if (runs.empty()) continue;
            const FgRun& rFt = (side < 0) ? runs.front() : runs.back();
            double xLo = (double(rFt.x0) - oxF) / ppmF;
            double xHi = (double(rFt.x1) - oxF) / ppmF;
            if (runs.size() == 1) {
                if (side < 0) xHi = std::min(xHi, -0.008 * sH);
                else xLo = std::max(xLo, 0.008 * sH);
            }
            const auto pb = sampleProfileMainBoundsM(ym, false);
            ftY.push_back(ym);
            ftXL.push_back(xLo);
            ftXR.push_back(xHi);
            ftPL.push_back(pb[0]);
            ftPR.push_back(pb[1]);
        }
        if (ftY.size() >= 3) {
            ftXL = smooth1DVec(ftXL, 1.0);
            ftXR = smooth1DVec(ftXR, 1.0);
            ftPL = smooth1DVec(ftPL, 1.0);
            ftPR = smooth1DVec(ftPR, 1.0);
            J rings = J::array();
            for (size_t i = 0; i < ftY.size(); ++i)
                rings.push_back(toRingJson(ftY[i], ftXL[i], ftXR[i], ftPL[i], ftPR[i]));
            partsJson.push_back({{"name", footName},
                                 {"exponent", 2.20},
                                 {"blend_mm", 12.0},
                                 {"clip_front_silhouette", true},
                                 {"rings", std::move(rings)}});
        }
    }

    if (partsJson.empty()) return J::object();
    J spec = {
        {"front_view", "front"},
        {"profile_view", "profile"},
        {"parts", std::move(partsJson)},
    };
    try {
        (void)guided::read(spec, views);
    } catch (...) {
        return J::object();
    }
    return spec;
}

// ---------------------------------------------------------------------------
// 7. Stage 1 Orchestrator: `proposeCharacterPlan`
// ---------------------------------------------------------------------------

nlohmann::json proposeCharacterPlan(const std::string& sheetPath, const SheetViewsOptions& viewsOpts,
                                    const std::string& outDir, const ProposePlanOptions& opts) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::absolute(outDir);
    fs::create_directories(dir / "som" / "crossings");
    fs::create_directories(dir / "som" / "hardware");

    const fs::path sheetCopy = dir / ("reference" + fs::path(sheetPath).extension().string());
    if (!fs::exists(sheetCopy) || !fs::equivalent(sheetCopy, sheetPath))
        fs::copy_file(sheetPath, sheetCopy, fs::copy_options::overwrite_existing);

    J viewsDoc = viewsFromSheet(sheetCopy.string(), viewsOpts);
    viewsDoc["image"] = sheetCopy.filename().string();
    viewsDoc["character_height_m"] = viewsOpts.heightM;

    const std::vector<ReviewView> loadedViews = loadReviewViews(viewsDoc, dir.string(), true);
    const ReviewView* frontView = nullptr;
    const ReviewView* rearView = nullptr;
    const ReviewView* profView = nullptr;
    const ReviewView* obliqueView = nullptr;
    for (const auto& v : loadedViews) {
        if (v.camera.name == "front") frontView = &v;
        else if (v.camera.name == "rear") rearView = &v;
        else if (v.camera.name == "profile") profView = &v;
        const double yaw = std::abs(cameraYawDeg(v.camera));
        if (yaw >= 15.0 && yaw <= 70.0 && !obliqueView) obliqueView = &v;
    }

    // 7a. Segment all turnaround views FIRST and trace arm-parting seams so `synthesizeBodySections` can build
    //     a shelf-free, limb-parted `0-coarse-hull.glb` right in Stage 1!
    J viewProposals = J::array();
    std::vector<int> frontLabels, rearLabels;
    for (const auto& v : loadedViews) {
        std::vector<int> lbl;
        const std::string regPng = (dir / "som" / ("regions-" + v.camera.name + ".png")).string();
        J seg = segmentViewRegions(v, opts.targetRegionsPerView, &lbl, regPng, opts.overlayZoom);
        J ov = inferViewOverlapGraph(v, lbl, seg, (dir / "som" / "crossings").string());
        if (v.camera.name == "front") frontLabels = std::move(lbl);
        else if (v.camera.name == "rear") rearLabels = std::move(lbl);
        seg["overlap_graph"] = std::move(ov);
        seg["overlay_png"] = "som/regions-" + v.camera.name + ".png";
        viewProposals.push_back(std::move(seg));
    }

    J parting = J::object();
    if (frontView) {
        const std::string partPng = (dir / "som" / "parting-candidates.png").string();
        parting = traceArmPartingSeams(*frontView, frontLabels, partPng, opts.overlayZoom);
        parting["overlay_png"] = "som/parting-candidates.png";
    }

    const J bodySections = synthesizeBodySections(loadedViews, parting, viewProposals);
    J coarseViewsDoc = viewsDoc;
    if (!bodySections.empty()) coarseViewsDoc["body_sections"] = bodySections;
    if (parting.contains("candidates")) {
        coarseViewsDoc["clear_lines"] = J::array();
        for (const auto& c : parting["candidates"]) {
            coarseViewsDoc["clear_lines"].push_back({{"view", c.at("view")},
                                                     {"line", c.at("line")},
                                                     {"width_mm", c.value("width_mm", 10.0)}});
        }
    }
    {
        std::ofstream vf(dir / "views.json");
        vf << viewsDoc.dump(2) << "\n";
    }

    std::string coarseHullPath;
    ReviewScene coarseScene;
    bool hasCoarseHull = false;
    J coarseShelfDiag = J::object();
    if (opts.buildCoarseHull) {
        HullOptions hOpts;
        hOpts.voxelMm = std::max(4.0, opts.coarseVoxelMm);
        coarseHullPath = (dir / "0-coarse-hull.glb").string();
        const J hullRep = buildHullFromReference(coarseViewsDoc, dir.string(), coarseHullPath, hOpts);
        if (hullRep.contains("shelf_diagnostic")) coarseShelfDiag = hullRep["shelf_diagnostic"];
        coarseScene = loadReviewScene(coarseHullPath);
        hasCoarseHull = !coarseScene.positions.empty();
    }

    // 7b. Populate stereo depth on `front` regions & emit 96x96 zoomed hardware crops.
    J hardwareCrops = J::array();
    int hwIdx = 0;
    for (auto& seg : viewProposals) {
        const std::string vName = seg.at("view").get<std::string>();
        const ReviewView* rv = nullptr;
        for (const auto& lv : loadedViews) if (lv.camera.name == vName) rv = &lv;
        if (!rv) continue;
        for (auto& reg : seg["regions"]) {
            if (vName == "front" && frontView && obliqueView && hasCoarseHull) {
                const auto prior = equipmentReliefPreset("rigid_pouch", viewsOpts.heightM,
                                                         reg.value("shading_contrast_01", 0.5), 1.0);
                const auto outline = reg.at("outline_px").get<std::vector<std::array<double, 2>>>();
                if (outline.size() >= 3) {
                    reg["stereo_depth"] = solveStereoRegionDepth(*frontView, *obliqueView, coarseScene, outline, prior.primaryMm);
                }
            }
            const int area = reg.value("area_px", 9999);
            const std::string sKind = reg.value("suggested_kind", std::string());
            if (area <= 650 && (sKind == "buckle_hardware" || reg.value("elongation", 9.0) < 2.4) && hwIdx < 20) {
                const int cx = int(std::lround(reg.at("centroid_sheet_px")[0].get<double>() - rv->cropX));
                const int cy = int(std::lround(reg.at("centroid_sheet_px")[1].get<double>() - rv->cropY));
                constexpr int half = 16, zoom = 3, side = half * 2 * zoom;
                std::vector<uint8_t> tile(side * side * 3, 240);
                for (int ty = 0; ty < side; ++ty)
                    for (int tx = 0; tx < side; ++tx) {
                        const int sx = std::clamp(cx - half + tx / zoom, 0, rv->camera.width - 1);
                        const int sy = std::clamp(cy - half + ty / zoom, 0, rv->camera.height - 1);
                        const uint8_t* src = &rv->rgba[(size_t(sy) * size_t(rv->camera.width) + size_t(sx)) * 4];
                        uint8_t* dst = &tile[(size_t(ty) * side + size_t(tx)) * 3];
                        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
                    }
                const std::string relCrop = "som/hardware/hardware-" + vName + "-" + std::to_string(reg["id"].get<int>()) + ".png";
                writeReviewPNG((dir / relCrop).string(), side, side, 3, tile);
                reg["hardware_crop_png"] = relCrop;
                hardwareCrops.push_back({{"view", vName}, {"region_id", reg["id"]}, {"crop_png", relCrop}});
                ++hwIdx;
            }
        }
    }

    // 7c. Multi-Owner Sub-Contour Decomposition & Independent Drawing Inventory (`expected-owners.json` & `expected-overlaps.json`)
    int nextSynthId = 1001;
    auto registerSubRegion = [&](const std::string& viewName, const std::vector<XY>& polySheet,
                                 const std::string& kind, const std::string& mat, double contrast = 0.58) -> int {
        const int newId = nextSynthId++;
        for (auto& vp : viewProposals) {
            if (vp.at("view").get<std::string>() == viewName) {
                vp["regions"].push_back(makeSyntheticRegionJson(newId, polySheet, kind, mat, contrast));
                vp["region_count"] = vp["regions"].size();
                break;
            }
        }
        return newId;
    };

    J structuredAssignments = J::array();
    J attachmentBands = J::array();
    J conformingFoldsSpec = J::object();
    J limbWrapsSpec = J::array();
    J roundHandleNames = J::array();
    J expectedParts = J::array();
    J expectedMounts = J::array();
    std::vector<std::string> frontOrder = {"body"};

    const double H = viewsOpts.heightM;
    const double sH = std::clamp(H / 1.78, 0.35, 2.5);

    // --- (i) Rear Back-Carried Weapons (1 or 2 parallel inclined shafts) & Crossing Retainer Loops + Dorsal Scutes ---
    if (rearView) {
        const int wr = rearView->camera.width, hr = rearView->camera.height;
        const auto figR = reviewDrawnFigure(rearView->rgba, wr, hr);
        const EdgeMaps emR = computeEdgeMaps(rearView->rgba, wr, hr);
        const double oxR = rearView->camera.originX, oyR = rearView->camera.originY, ppmR = rearView->camera.pixelsPerMeter;

        int rTop = hr, rBot = -1;
        for (int y = 0; y < hr; ++y)
            for (int x = 0; x < wr; ++x)
                if (figR[size_t(y) * size_t(wr) + size_t(x)]) { rTop = std::min(rTop, y); rBot = std::max(rBot, y); }
        const double yTopMR = (oyR - double(rTop)) / ppmR;
        const double yBotMR = (oyR - double(rBot)) / ppmR;
        const double hMR = std::max(0.35, yTopMR - yBotMR);

        // Detect protruding upper weapon tips OR segmented `inclined_weapon` shafts in `rear`!
        int tipClusterSide = 0; // +1 = screen right of rear, -1 = screen left of rear
        double tipX0 = 1e9, tipX1 = -1e9;
        int tipTopRow = hr;
        for (const auto& vp : viewProposals) {
            if (vp.at("view") != "rear") continue;
            for (const auto& reg : vp.at("regions")) {
                if (reg.at("id").get<int>() >= 1000) continue;
                if (reg.value("suggested_kind", std::string()) != "inclined_weapon") continue;
                const auto bb = reg.at("bbox_sheet_px").get<std::array<double, 4>>();
                const double lx0 = bb[0] - rearView->cropX, lx1 = bb[2] - rearView->cropX;
                const double ly0 = bb[1] - rearView->cropY;
                const int side = (0.5 * (lx0 + lx1) >= oxR) ? 1 : -1;
                if (tipClusterSide == 0 || side == tipClusterSide) {
                    tipClusterSide = side;
                    tipX0 = std::min(tipX0, lx0);
                    tipX1 = std::max(tipX1, lx1);
                    tipTopRow = std::min(tipTopRow, int(std::lround(ly0)));
                }
            }
        }
        const double rNeckFrac = frontView
                                     ? [&]() {
                                           const int fw = frontView->camera.width, fh = frontView->camera.height;
                                           const auto ff = reviewDrawnFigure(frontView->rgba, fw, fh);
                                           int ft = fh, fb = 0;
                                           for (int y = 0; y < fh; ++y)
                                               for (int x = 0; x < fw; ++x)
                                                   if (ff[size_t(y) * size_t(fw) + size_t(x)]) { ft = std::min(ft, y); fb = std::max(fb, y); }
                                           return detectAnatomicalNeckFrac(ff, fw, fh, ft, fb, frontView->camera.originX);
                                       }()
                                     : detectAnatomicalNeckFrac(figR, wr, hr, rTop, rBot, oxR);

        if (rNeckFrac >= 0.72) {
            for (int s = 0; s <= 26; ++s) {
                const double ym = yBotMR + (0.81 + 0.105 * double(s) / 26.0) * hMR;
                const int ry = std::clamp(int(std::lround(oyR - ym * ppmR)), 0, hr - 1);
                const auto runs = extractRowRuns(figR, wr, hr, ry, 3, 1);
                bool hasLeftOff = false, hasRightOff = false;
                for (const auto& r : runs) {
                    if (oxR >= r.x0 - 3.0 && oxR <= r.x1 + 3.0) continue;
                    if (r.mid() < oxR) hasLeftOff = true;
                    else hasRightOff = true;
                }
                if (hasLeftOff && hasRightOff) continue; // bilaterally symmetric ears/horns, not a single-shoulder weapon
                for (const auto& r : runs) {
                    const bool touchesCenter = (oxR >= r.x0 - 3.0 && oxR <= r.x1 + 3.0);
                    if (touchesCenter) continue;
                    const int side = (r.mid() >= oxR) ? 1 : -1;
                    if (tipClusterSide == 0 || side == tipClusterSide) {
                        tipClusterSide = side;
                        tipX0 = std::min(tipX0, double(r.x0));
                        tipX1 = std::max(tipX1, double(r.x1));
                        tipTopRow = std::min(tipTopRow, ry);
                    }
                }
            }
        } else {
            tipClusterSide = 0; // big-headed mascot silhouette: `[0.80..0.95 H]` is cranial head/ears, not shoulder weapons
        }

        if (tipClusterSide != 0 && tipX1 > tipX0 + 4.0) {
            const int yRef = std::min(hr - 10, tipTopRow + int(std::lround(0.05 * hMR * ppmR)));
            double xAnchor0 = tipX0, xAnchor1 = tipX1;
            // Also check immediately inboard (`22..38 px` toward `oxR`) for a companion parallel weapon shaft (e.g. scabbard beside bo staff)!
            const double compSearchLo = (tipClusterSide > 0) ? (xAnchor0 - 36.0) : (xAnchor1 + 4.0);
            const double compSearchHi = (tipClusterSide > 0) ? (xAnchor0 - 4.0) : (xAnchor1 + 36.0);
            double compEdgeSum = 0.0;
            int compCnt = 0;
            for (int dy = 0; dy <= int(0.18 * hMR * ppmR); dy += 2) {
                const int yy = std::clamp(yRef + dy, 1, hr - 2);
                const int xOuterComp = std::clamp(int(std::lround(tipClusterSide > 0 ? compSearchLo + 6.0 : compSearchHi - 6.0)), 1, wr - 2);
                const int xInnerSeam = std::clamp(int(std::lround(tipClusterSide > 0 ? xAnchor0 : xAnchor1)), 1, wr - 2);
                if (!figR[size_t(yy) * size_t(wr) + size_t(xOuterComp)]) continue;
                compEdgeSum += std::abs(double(emR.gx[size_t(yy) * size_t(wr) + size_t(xOuterComp)])) +
                               std::abs(double(emR.gx[size_t(yy) * size_t(wr) + size_t(xInnerSeam)]));
                ++compCnt;
            }
            if (compCnt >= 10 && compEdgeSum / compCnt >= 0.14) {
                if (tipClusterSide > 0) xAnchor0 = compSearchLo + 4.0;
                else xAnchor1 = compSearchHi - 4.0;
            }
            const double anchorMid = 0.5 * (xAnchor0 + xAnchor1);
            const double anchorW = std::max(6.0, xAnchor1 - xAnchor0 + 1.0);

            // Estimate inclination slope `dx / dy` across upper-to-lower dorsal back (`yRef .. yRef + 0.42 * hMR * ppmR`).
            double bestSlope = -0.30 * double(tipClusterSide), bestSlopeScore = -1e9;
            const int ySpanTrace = std::max(24, int(std::lround(0.42 * hMR * ppmR)));
            for (int si = -32; si <= 32; ++si) {
                const double candSlope = double(si) * 0.022; // dx per +dy downward
                // Back-carried diagonal weapons angle from outer shoulder toward opposite lower back (`candSlope * tipClusterSide < 0`).
                if (candSlope * double(tipClusterSide) > 0.08) continue;
                double edgeSum = 0.0;
                int samples = 0;
                for (int dy = 0; dy <= ySpanTrace; dy += 3) {
                    const int yy = yRef + dy;
                    if (yy < 1 || yy >= hr - 1) continue;
                    const double cx = anchorMid + candSlope * double(dy);
                    const int xl = std::clamp(int(std::lround(cx - 0.5 * anchorW)), 1, wr - 2);
                    const int xr = std::clamp(int(std::lround(cx + 0.5 * anchorW)), 1, wr - 2);
                    const int xm = std::clamp(int(std::lround(cx)), 1, wr - 2);
                    if (!figR[size_t(yy) * size_t(wr) + size_t(xm)]) continue;
                    edgeSum += double(emR.edge[size_t(yy) * size_t(wr) + size_t(xl)]) +
                               double(emR.edge[size_t(yy) * size_t(wr) + size_t(xr)]);
                    ++samples;
                }
                if (samples >= 10 && edgeSum / samples > bestSlopeScore) {
                    bestSlopeScore = edgeSum / samples;
                    bestSlope = candSlope;
                }
            }

            // Check whether `xAnchor0..xAnchor1` contains TWO parallel side-by-side shafts separated by a longitudinal edge/gap!
            struct ShaftStrip {
                double uLo{}, uHi{}; // offset from `anchorMid` at `y == yRef`
            };
            std::vector<ShaftStrip> strips;
            if (anchorW >= 22.0) {
                double bestSplitU = 0.0, bestSplitEdge = -1.0;
                for (double u = -0.22 * anchorW; u <= 0.22 * anchorW; u += 1.0) {
                    double acc = 0.0;
                    int cnt = 0;
                    for (int dy = -6; dy <= int(0.30 * ySpanTrace); dy += 2) {
                        const int yy = yRef + dy;
                        if (yy < 1 || yy >= hr - 1) continue;
                        const int xx = std::clamp(int(std::lround(anchorMid + u + bestSlope * double(dy))), 1, wr - 2);
                        acc += std::abs(double(emR.gx[size_t(yy) * size_t(wr) + size_t(xx)])) +
                               (figR[size_t(yy) * size_t(wr) + size_t(xx)] ? 0.0 : 0.8);
                        ++cnt;
                    }
                    if (cnt > 0 && acc / cnt > bestSplitEdge) {
                        bestSplitEdge = acc / cnt;
                        bestSplitU = u;
                    }
                }
                const double wLeft = bestSplitU - (xAnchor0 - anchorMid);
                const double wRight = (xAnchor1 - anchorMid) - bestSplitU;
                if (bestSplitEdge >= 0.11 && wLeft >= 6.5 && wRight >= 6.5) {
                    strips.push_back({xAnchor0 - anchorMid, bestSplitU - 0.8});
                    strips.push_back({bestSplitU + 0.8, xAnchor1 - anchorMid});
                }
            }
            if (strips.empty()) {
                strips.push_back({xAnchor0 - anchorMid, xAnchor1 - anchorMid});
            }

            // Build clean traced polygon & metadata for each detected shaft!
            struct WeaponCand {
                int stripIdx{};
                double meanWidth{};
                double warmWoodScore{};
                int topY{}, botY{};
                std::vector<XY> polySheet;
            };
            std::vector<WeaponCand> wCands;
            for (size_t si = 0; si < strips.size(); ++si) {
                const double uMid = 0.5 * (strips[si].uLo + strips[si].uHi);
                const double halfW = std::max(3.2, 0.48 * (strips[si].uHi - strips[si].uLo));
                int yHiRow = yRef, yLoRow = yRef;
                // Walk upward along `bestSlope` to exact top tip (`figR == 1`), stopping before entering central head/hood (`|x - oxR| < 0.095*H`)!
                const int minTipRow = std::max(rTop, tipTopRow - 8);
                for (int yy = yRef; yy >= minTipRow; --yy) {
                    const int xx = std::clamp(int(std::lround(anchorMid + uMid + bestSlope * double(yy - yRef))), 0, wr - 1);
                    if (yy < tipTopRow + 6 && std::abs(double(xx) - oxR) < 0.095 * hMR * ppmR) break;
                    bool anyFg = false;
                    for (int dx = -int(halfW); dx <= int(halfW); ++dx)
                        if (figR[size_t(yy) * size_t(wr) + size_t(std::clamp(xx + dx, 0, wr - 1))]) anyFg = true;
                    if (anyFg) yHiRow = yy;
                    else if (yRef - yy > 6) break;
                }
                // Walk downward across the back (`0.38..0.82 * hMR`) while inside foreground or emerging lower tip
                const int maxBotRow = std::min(hr - 4, int(std::lround(oyR - (yBotMR + 0.36 * hMR) * ppmR)));
                for (int yy = yRef; yy <= maxBotRow; ++yy) {
                    const int xx = std::clamp(int(std::lround(anchorMid + uMid + bestSlope * double(yy - yRef))), 0, wr - 1);
                    if (figR[size_t(yy) * size_t(wr) + size_t(xx)]) yLoRow = yy;
                    else if (yy - yLoRow > 8) break;
                }
                if (yLoRow - yHiRow < int(0.22 * hMR * ppmR)) continue;

                std::vector<XY> leftRail, rightRail;
                double woodAcc = 0.0;
                int woodN = 0;
                const int nSt = 16;
                for (int k = 0; k <= nSt; ++k) {
                    const double yy = double(yHiRow) + double(yLoRow - yHiRow) * double(k) / double(nSt);
                    const double cx = anchorMid + uMid + bestSlope * (yy - double(yRef));
                    leftRail.push_back({round2(rearView->cropX + cx - halfW), round2(rearView->cropY + yy)});
                    rightRail.push_back({round2(rearView->cropX + cx + halfW), round2(rearView->cropY + yy)});
                    const int ix = std::clamp(int(std::lround(cx)), 0, wr - 1), iy = std::clamp(int(std::lround(yy)), 0, hr - 1);
                    const Lab c = emR.lab[size_t(iy) * size_t(wr) + size_t(ix)];
                    woodAcc += double(c.b) + 0.45 * double(c.a);
                    ++woodN;
                }
                std::vector<XY> poly = leftRail;
                for (int k = int(rightRail.size()) - 1; k >= 0; --k) poly.push_back(rightRail[size_t(k)]);
                wCands.push_back({int(si), 2.0 * halfW, woodN > 0 ? woodAcc / woodN : 0.0, yHiRow, yLoRow, std::move(poly)});
            }

            // Assign semantic identities (`Rear_scabbard` vs `Rear_staff`): wider/sheathed shaft -> scabbard; narrower/warmer -> staff!
            int scabbardIdx = -1;
            if (wCands.size() == 2) {
                scabbardIdx = (wCands[0].meanWidth >= wCands[1].meanWidth * 1.12 ||
                               (std::abs(wCands[0].meanWidth - wCands[1].meanWidth) < 2.0 && wCands[0].warmWoodScore < wCands[1].warmWoodScore))
                                  ? 0
                                  : 1;
            } else if (wCands.size() == 1) {
                scabbardIdx = (wCands[0].meanWidth >= 14.0 && wCands[0].warmWoodScore < 18.0) ? 0 : -1;
            }

            std::vector<std::string> weaponNames;
            int minCommonTopRow = 0, maxCommonBotRow = hr;
            for (size_t wi = 0; wi < wCands.size(); ++wi) {
                const bool isScabbard = (int(wi) == scabbardIdx);
                const std::string wName = isScabbard ? "Rear_scabbard" : (wCands.size() == 1 ? "Rear_staff" : "Rear_staff");
                weaponNames.push_back(wName);
                minCommonTopRow = std::max(minCommonTopRow, wCands[wi].topY);
                maxCommonBotRow = std::min(maxCommonBotRow, wCands[wi].botY);

                const int regId = registerSubRegion("rear", wCands[wi].polySheet, "inclined_weapon",
                                                    isScabbard ? "leather" : "wood", 0.65);
                const double topSheetY = rearView->cropY + wCands[wi].topY;
                const double botSheetY = rearView->cropY + wCands[wi].botY;
                const double spanPx = std::max(30.0, botSheetY - topSheetY);

                J asg = {
                    {"name", wName},
                    {"kind", "inclined_weapon"},
                    {"weapon_style", isScabbard ? "bladed_sheath" : "cylindrical_wood"},
                    {"material", isScabbard ? "leather" : "wood"},
                    {"joint", "Spine1"},
                    {"regions", J::array({{{"view", "rear"}, {"ids", J::array({regId})}, {"amodal_bridge", false}}})},
                };
                J segs = J::array();
                if (isScabbard) {
                    asg["grip_wrap"] = {{"row_span_px", {round2(topSheetY + 4.0), round2(topSheetY + 0.175 * spanPx)}},
                                        {"amp_mm", 1.1},
                                        {"freq", 1.03}};
                    asg["metal_spans_px"] = J::array({
                        {round2(topSheetY + 0.18 * spanPx), round2(topSheetY + 0.215 * spanPx)},
                        {round2(botSheetY - 0.055 * spanPx), round2(botSheetY)}
                    });
                    segs = J::array({
                        {{"name", "grip"}, {"range", {0.82, 1.00}}},
                        {{"name", "guard"}, {"range", {0.75, 0.82}}},
                        {{"name", "upper_sheath"}, {"range", {0.42, 0.75}}},
                        {{"name", "lower_sheath"}, {"range", {0.08, 0.42}}},
                        {{"name", "ferrule"}, {"range", {0.00, 0.08}}},
                    });
                } else {
                    segs = J::array({
                        {{"name", "upper_shaft"}, {"range", {0.68, 1.00}}},
                        {{"name", "middle_shaft"}, {"range", {0.32, 0.68}}},
                        {{"name", "lower_shaft"}, {"range", {0.00, 0.32}}},
                    });
                }
                asg["segments"] = segs;
                structuredAssignments.push_back(std::move(asg));

                expectedParts.push_back({
                    {"name", wName},
                    {"views", profView ? J::array({"rear", "profile"}) : J::array({"rear"})},
                    {"min_visible_pixels", 20},
                    {"segments", segs},
                });
            }

            // Place 3 dorsal crossing retainer loops (`Back_retainer_upper`, `Back_retainer_middle`, `Back_retainer_lower`)
            // inside the guaranteed shared weapon + dorsal torso overlap `[0.55..0.75 * hMR]`!
            if (!weaponNames.empty()) {
                const double yHiCommonM = std::min(yBotMR + 0.75 * hMR, (oyR - double(minCommonTopRow)) / ppmR - 0.045 * sH);
                const double yLoCommonM = std::max(yBotMR + 0.54 * hMR, (oyR - double(maxCommonBotRow)) / ppmR + 0.045 * sH);
                if (yHiCommonM > yLoCommonM + 0.09 * sH) {
                    const std::array<std::string, 3> rNames = {"Back_retainer_upper", "Back_retainer_middle", "Back_retainer_lower"};
                    const std::array<double, 3> fracs = {0.82, 0.50, 0.18};
                    for (size_t bi = 0; bi < 3; ++bi) {
                        const double ym = yLoCommonM + (yHiCommonM - yLoCommonM) * fracs[bi];
                        const double sy = rearView->cropY + oyR - ym * ppmR;
                        const double dyRef = (oyR - ym * ppmR) - double(yRef);
                        const double cxSheet = rearView->cropX + anchorMid + bestSlope * dyRef;
                        const auto rPoly = rectRoundedOutline(cxSheet - 34.0, sy - 8.5, cxSheet + 34.0, sy + 8.5, 3.0);
                        const int rId = registerSubRegion("rear", rPoly, "retainer_loop", "leather", 0.56);
                        structuredAssignments.push_back({
                            {"name", rNames[bi]},
                            {"kind", "retainer_loop"},
                            {"material", "leather"},
                            {"joint", bi == 2 ? "Spine" : "Spine1"},
                            {"regions", J::array({{{"view", "rear"}, {"ids", J::array({rId})}}})},
                        });
                        expectedParts.push_back({{"name", rNames[bi]}, {"views", J::array({"rear"})}, {"min_visible_pixels", 14}});
                        expectedMounts.push_back({{"mount", rNames[bi]}, {"targets", weaponNames}});
                    }
                }
            }
        }

        // Dorsal carapace scute facets in `rear` (`0.50..0.79 * hMR` inside central back):
        for (const auto& vp : viewProposals) {
            if (vp.at("view") != "rear") continue;
            int scuteCount = 0;
            for (const auto& reg : vp.at("regions")) {
                if (reg.at("id").get<int>() >= 1000) continue;
                const std::string sk = reg.value("suggested_kind", std::string());
                const std::string sm = reg.value("suggested_material", std::string());
                const double cyM = (oyR - (reg.at("centroid_sheet_px")[1].get<double>() - rearView->cropY)) / ppmR;
                const double cxM = ((reg.at("centroid_sheet_px")[0].get<double>() - rearView->cropX) - oxR) / ppmR;
                if ((sk == "carapace_scute" || sk == "armor_plate" || sm == "keratin_shell") &&
                    cyM >= yBotMR + 0.48 * hMR && cyM <= yBotMR + 0.80 * hMR && std::abs(cxM) <= 0.16 * sH && scuteCount < 6) {
                    ++scuteCount;
                    structuredAssignments.push_back({
                        {"name", "Dorsal_scute_" + std::to_string(scuteCount)},
                        {"kind", "carapace_scute"},
                        {"material", "keratin_shell"},
                        {"regions", J::array({{{"view", "rear"}, {"ids", J::array({reg.at("id")})}}})},
                    });
                }
            }
        }
    }

    // --- (ii) Front Belts, Sub-Contour Split Pouches, Rolled Flaps, Diagonal Strap, Buckles, Handles, Skirt & Wraps ---
    if (frontView) {
        const int wf = frontView->camera.width, hf = frontView->camera.height;
        const auto figF = reviewDrawnFigure(frontView->rgba, wf, hf);
        const EdgeMaps emF = computeEdgeMaps(frontView->rgba, wf, hf);
        const double oxF = frontView->camera.originX, oyF = frontView->camera.originY, ppmF = frontView->camera.pixelsPerMeter;

        int fTop = hf, fBot = -1;
        for (int y = 0; y < hf; ++y)
            for (int x = 0; x < wf; ++x)
                if (figF[size_t(y) * size_t(wf) + size_t(x)]) { fTop = std::min(fTop, y); fBot = std::max(fBot, y); }
        const double yTopMF = (oyF - double(fTop)) / ppmF;
        const double yBotMF = (oyF - double(fBot)) / ppmF;
        const double hMF = std::max(0.35, yTopMF - yBotMF);

        // Trunk lateral limits `[trunkLeftM(y), trunkRightM(y)]` from `bodySections` (`torso`) or parting lines:
        auto trunkLimitsAtY = [&](double ym) -> std::array<double, 2> {
            if (!bodySections.empty() && bodySections.contains("parts") && !bodySections["parts"].empty()) {
                const auto& tRings = bodySections["parts"][0]["rings"];
                double bestD = 1e9;
                std::array<double, 2> best{-0.13 * sH, 0.13 * sH};
                for (const auto& r : tRings) {
                    const double rym = (oyF + frontView->cropY - r[0].get<double>()) / ppmF;
                    if (std::abs(rym - ym) < bestD) {
                        bestD = std::abs(rym - ym);
                        best = {(r[1].get<double>() - frontView->cropX - oxF) / ppmF,
                                (r[2].get<double>() - frontView->cropX - oxF) / ppmF};
                    }
                }
                return {std::min(-0.08 * sH, best[0]), std::max(0.08 * sH, best[1])};
            }
            return {-0.14 * sH, 0.14 * sH};
        };

        // Diagonal leather torso strap (`Front_diagonal_leather`) across the front chest `[0.55..0.80 * hMF]`:
        bool hasDiagStrap = false;
        for (const auto& vp : viewProposals) {
            if (vp.at("view") != "front") continue;
            std::vector<int> strapIds;
            for (const auto& reg : vp.at("regions")) {
                if (reg.at("id").get<int>() >= 1000) continue;
                const std::string sk = reg.value("suggested_kind", std::string());
                const double cyM = (oyF - (reg.at("centroid_sheet_px")[1].get<double>() - frontView->cropY)) / ppmF;
                const double cxM = ((reg.at("centroid_sheet_px")[0].get<double>() - frontView->cropX) - oxF) / ppmF;
                const int icx = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[0].get<double>() - frontView->cropX)), 0, wf - 1);
                const int icy = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[1].get<double>() - frontView->cropY)), 0, hf - 1);
                const Lab cLab = emF.lab[size_t(icy) * size_t(wf) + size_t(icx)];
                if (cLab.a > 22.0f) continue; // exclude vivid dyed suit lapels (e.g. burgundy jackets)
                if ((sk == "torso_strap" || sk == "leather_strap") &&
                    cyM >= yBotMF + 0.54 * hMF && cyM <= yBotMF + 0.81 * hMF && std::abs(cxM) <= 0.15 * sH) {
                    strapIds.push_back(reg.at("id").get<int>());
                }
            }
            if (!strapIds.empty()) {
                hasDiagStrap = true;
                structuredAssignments.push_back({
                    {"name", "Front_diagonal_leather"},
                    {"kind", "torso_strap"},
                    {"material", "leather"},
                    {"regions", J::array({{{"view", "front"}, {"ids", strapIds}, {"amodal_bridge", true}}})},
                });
                expectedParts.push_back({{"name", "Front_diagonal_leather"}, {"views", J::array({"front"})}, {"min_visible_pixels", 25}});
            }
        }

        const double yNeckFracF = detectAnatomicalNeckFrac(figF, wf, hf, fTop, fBot, oxF);

        // Helper: collect, vertically fuse flap+body superpixels, & split side-by-side double pouches in `[yFracLo, yFracHi]`!
        auto detectZonePouches = [&](const ReviewView& rv, const EdgeMaps& em, const std::string& vName,
                                     double yFracLo, double yFracHi, double trunkHalfWM) {
            struct PouchBox { double x0, y0, x1, y1; };
            std::vector<PouchBox> rawBoxes;
            if (yFracHi <= yFracLo + 0.03) return rawBoxes;
            const double ox = rv.camera.originX, oy = rv.camera.originY, ppm = rv.camera.pixelsPerMeter;
            for (const auto& vp : viewProposals) {
                if (vp.at("view") != vName) continue;
                for (const auto& reg : vp.at("regions")) {
                    if (reg.at("id").get<int>() >= 1000) continue;
                    const std::string sk = reg.value("suggested_kind", std::string());
                    const std::string sm = reg.value("suggested_material", std::string());
                    const auto bb = reg.at("bbox_sheet_px").get<std::array<double, 4>>();
                    const double cyM = (oy - (0.5 * (bb[1] + bb[3]) - rv.cropY)) / ppm;
                    const double cxM = ((0.5 * (bb[0] + bb[2]) - rv.cropX) - ox) / ppm;
                    const double wPx = bb[2] - bb[0], hPx = bb[3] - bb[1];
                    const int areaPx = reg.value("area_px", 0);
                    if (cyM < yBotMF + yFracLo * hMF || cyM > yBotMF + yFracHi * hMF) continue;
                    // Belt pouches sit on the trunk/hip carrier, never out on a separated hanging sleeve/cuff!
                    const double outerXEdgeM = ((vName == "front" ? (cxM < 0 ? bb[0] : bb[2]) : (cxM < 0 ? bb[0] : bb[2])) - rv.cropX - ox) / ppm;
                    if (std::abs(cxM) > trunkHalfWM * 0.98 || std::abs(outerXEdgeM) > trunkHalfWM * 1.16) continue;
                    const int icx = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[0].get<double>() - rv.cropX)), 0, rv.camera.width - 1);
                    const int icy = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[1].get<double>() - rv.cropY)), 0, rv.camera.height - 1);
                    const Lab cLab = em.lab[size_t(icy) * size_t(rv.camera.width) + size_t(icx)];
                    if (cLab.a > 22.0f || cLab.L > 68.0f) continue; // exclude bright shirts or vivid magenta/burgundy jackets
                    if (cLab.b < -4.0f) continue; // exclude teal/cyan cravats or cool blue fabrics
                    const bool subBlock = (wPx >= 14.0 && wPx <= 94.0 && hPx >= 11.0 && hPx <= 78.0 &&
                                           areaPx >= 160 && areaPx <= 5200 && reg.value("shading_contrast_01", 0.0) >= 0.30);
                    const bool isPouchLike = (sk == "rigid_pouch" || sk == "pouch_flap" ||
                                              (sm == "leather" && subBlock) ||
                                              (hasDiagStrap && subBlock && cLab.L <= 46.0f));
                    if (!isPouchLike) continue;
                    if (vName == "front" && std::abs(cxM) < 0.034 * sH && wPx < 36.0 && hPx < 34.0) continue; // center belt buckle
                    rawBoxes.push_back({bb[0], bb[1], bb[2], bb[3]});
                }
            }
            std::sort(rawBoxes.begin(), rawBoxes.end(), [](const PouchBox& a, const PouchBox& b) { return a.x0 < b.x0; });
            std::vector<PouchBox> merged;
            for (const auto& b : rawBoxes) {
                bool fused = false;
                for (auto& m : merged) {
                    const double ovX = std::min(m.x1, b.x1) - std::max(m.x0, b.x0);
                    const double minW = std::min(m.x1 - m.x0, b.x1 - b.x0);
                    const double newY0 = std::min(m.y0, b.y0), newY1 = std::max(m.y1, b.y1);
                    if (ovX >= 0.52 * minW && std::max(m.y0, b.y0) - std::min(m.y1, b.y1) <= 8.0 && (newY1 - newY0) <= 58.0 * sH) {
                        m = {std::min(m.x0, b.x0), newY0, std::max(m.x1, b.x1), newY1};
                        fused = true;
                        break;
                    }
                }
                if (!fused) merged.push_back(b);
            }
            std::vector<PouchBox> splitBoxes;
            for (const auto& b : merged) {
                const double wPx = b.x1 - b.x0, hPx = b.y1 - b.y0;
                if (wPx < 18.0 || wPx > 98.0 || hPx < 20.0 || hPx > 80.0 || wPx * hPx < 420.0) continue;
                if (wPx >= 33.0 && wPx >= 1.12 * hPx) {
                    int bestX = -1;
                    double bestSeam = -1.0;
                    const int lx0 = std::clamp(int(std::lround(b.x0 - rv.cropX + 0.30 * wPx)), 2, rv.camera.width - 3);
                    const int lx1 = std::clamp(int(std::lround(b.x0 - rv.cropX + 0.70 * wPx)), 2, rv.camera.width - 3);
                    const int ly0 = std::clamp(int(std::lround(b.y0 - rv.cropY + 0.15 * hPx)), 1, rv.camera.height - 2);
                    const int ly1 = std::clamp(int(std::lround(b.y1 - rv.cropY - 0.15 * hPx)), 1, rv.camera.height - 2);
                    for (int lx = lx0; lx <= lx1; ++lx) {
                        double s = 0.0;
                        int n = 0;
                        for (int ly = ly0; ly <= ly1; ++ly) {
                            const size_t idx = size_t(ly) * size_t(rv.camera.width) + size_t(lx);
                            s += std::abs(double(em.gx[idx])) + 0.55 * std::max(0.0, 0.55 - double(em.L01[idx]));
                            ++n;
                        }
                        if (n > 0 && s / n > bestSeam) { bestSeam = s / n; bestX = lx; }
                    }
                    if (bestX > 0 && bestSeam >= 0.13) {
                        const double sxSplit = rv.cropX + double(bestX);
                        splitBoxes.push_back({b.x0, b.y0, sxSplit - 1.2, b.y1});
                        splitBoxes.push_back({sxSplit + 1.2, b.y0, b.x1, b.y1});
                        continue;
                    }
                }
                splitBoxes.push_back(b);
            }
            return splitBoxes;
        };

        const double waistBandLo = std::max(0.36, std::min(0.47, yNeckFracF - 0.24));
        const double waistBandHi = std::min(0.59, yNeckFracF - 0.13);
        const auto chestLim = trunkLimitsAtY(yBotMF + 0.70 * hMF);
        const auto waistLim = trunkLimitsAtY(yBotMF + 0.5 * (waistBandLo + waistBandHi) * hMF);
        auto chestPouches = (yNeckFracF >= 0.72)
                                ? detectZonePouches(*frontView, emF, "front", 0.64, 0.77, std::max(std::abs(chestLim[0]), chestLim[1]))
                                : detectZonePouches(*frontView, emF, "front", 0.0, 0.0, 0.1);
        auto waistPouchesF = detectZonePouches(*frontView, emF, "front", waistBandLo, waistBandHi, std::max(std::abs(waistLim[0]), waistLim[1]));

        // Emit Chest Belt + Chest Carrier Front Face + Chest Pouches & Flaps:
        if (!chestPouches.empty()) {
            std::vector<double> cyMs;
            for (const auto& p : chestPouches)
                cyMs.push_back((oyF - (0.5 * (p.y0 + p.y1) - frontView->cropY)) / ppmF);
            std::sort(cyMs.begin(), cyMs.end());
            const double yChestBeltM = cyMs[cyMs.size() / 2];
            const double chestBeltW_mm = round2(28.0 * sH);
            const double reqHalfSpanPx = 0.62 * (chestBeltW_mm * 0.001) * ppmF;
            const double beltRowSheet = frontView->cropY + oyF - yChestBeltM * ppmF;

            // Carrier_chest front face ribbon across the chest trunk
            const double xFaceL = frontView->cropX + oxF + (chestLim[0] + 0.012 * sH) * ppmF;
            const double xFaceR = frontView->cropX + oxF + (chestLim[1] - 0.012 * sH) * ppmF;
            const auto facePoly = rectRoundedOutline(xFaceL, beltRowSheet - 0.48 * chestBeltW_mm * 0.001 * ppmF,
                                                     xFaceR, beltRowSheet + 0.48 * chestBeltW_mm * 0.001 * ppmF, 2.5);
            const int cfId = registerSubRegion("front", facePoly, "carrier_belt", "leather", 0.52);
            J cfAsg = {
                {"name", "Chest_carrier_front_face"},
                {"kind", "carrier_belt"},
                {"owner_belt", "Carrier_chest"},
                {"joint", "Spine1"},
                {"material", "leather"},
                {"regions", J::array({{{"view", "front"}, {"ids", J::array({cfId})}}})},
            };
            if (hasDiagStrap) cfAsg["crossing_strap"] = "Front_diagonal_leather";
            structuredAssignments.push_back(std::move(cfAsg));
            frontOrder.push_back("Chest_carrier_front_face");
            if (hasDiagStrap) frontOrder.push_back("Front_diagonal_leather");

            std::vector<std::string> chestCarries;
            int leftIdx = 0, rightIdx = 0;
            for (auto p : chestPouches) {
                p.y0 = std::min(p.y0, beltRowSheet - reqHalfSpanPx);
                p.y1 = std::max(p.y1, beltRowSheet + reqHalfSpanPx);
                const bool charRight = (0.5 * (p.x0 + p.x1) - frontView->cropX) < oxF;
                const int subIdx = charRight ? (++rightIdx) : (++leftIdx);
                const std::string pName = charRight
                                              ? (subIdx == 1 ? "Chest_pouch_right_outboard" : "Chest_pouch_right")
                                              : (subIdx == 1 ? "Chest_pouch_left_inboard" : "Chest_pouch_left_outboard");
                const auto poly = rectRoundedOutline(p.x0, p.y0, p.x1, p.y1, 3.5);
                const int pid = registerSubRegion("front", poly, "rigid_pouch", "leather", 0.62);
                structuredAssignments.push_back({
                    {"name", pName},
                    {"kind", "rigid_pouch"},
                    {"material", "leather"},
                    {"joint", "Spine1"},
                    {"depth_mm", round2(31.0 * sH)},
                    {"omit_mount_profile", !bodySections.empty()},
                    {"regions", J::array({{{"view", "front"}, {"ids", J::array({pid})}}})},
                });
                chestCarries.push_back(pName);
                expectedParts.push_back({{"name", pName}, {"views", J::array({"front"})}, {"min_visible_pixels", 20}});

                // Upper rolled pouch flap
                const double flapBot = p.y0 + 0.38 * (p.y1 - p.y0);
                const std::string flName = "Flap_" + lowerAscii(pName);
                const int flId = registerSubRegion("front", rectRoundedOutline(p.x0 - 0.8, p.y0, p.x1 + 0.8, flapBot, 2.5),
                                                   "pouch_flap", "leather", 0.65);
                structuredAssignments.push_back({
                    {"name", flName},
                    {"kind", "pouch_flap"},
                    {"owner", pName},
                    {"joint", "Spine1"},
                    {"material", "leather"},
                    {"regions", J::array({{{"view", "front"}, {"ids", J::array({flId})}}})},
                });
            }
            frontOrder.push_back("Chest_pouch*|Flap_chest*");

            attachmentBands.push_back({
                {"name", "Carrier_chest"},
                {"kind", "body_belt"},
                {"support", "body"},
                {"height_m", round3(yChestBeltM)},
                {"width_mm", chestBeltW_mm},
                {"thickness_mm", round2(4.2 * sH)},
                {"support_limits_x_m", {round3(chestLim[0] + 0.006), round3(chestLim[1] - 0.006)}},
                {"carries", chestCarries},
                {"rigid_joint", "Spine1"},
                {"material", "leather"},
            });
            expectedMounts.push_back({{"mount", "Carrier_chest"}, {"targets", chestCarries}});
        } else if (hasDiagStrap) {
            frontOrder.push_back("Front_diagonal_leather");
        }

        // Emit Waist Belt + Front & Rear Waist Pouches & Flaps:
        std::vector<std::pair<std::string, std::array<double, 4>>> allWaistPouches;
        for (const auto& p : waistPouchesF) allWaistPouches.push_back({"front", {p.x0, p.y0, p.x1, p.y1}});
        if (rearView) {
            const EdgeMaps emR2 = computeEdgeMaps(rearView->rgba, rearView->camera.width, rearView->camera.height);
            auto waistPouchesR = detectZonePouches(*rearView, emR2, "rear", waistBandLo, waistBandHi, std::max(std::abs(waistLim[0]), waistLim[1]));
            for (const auto& p : waistPouchesR) allWaistPouches.push_back({"rear", {p.x0, p.y0, p.x1, p.y1}});
        }
        if (!allWaistPouches.empty()) {
            std::vector<double> wyMs;
            for (const auto& [vn, b] : allWaistPouches) {
                const ReviewView* rv = (vn == "rear" && rearView) ? rearView : frontView;
                wyMs.push_back((rv->camera.originY - (0.5 * (b[1] + b[3]) - rv->cropY)) / rv->camera.pixelsPerMeter);
            }
            std::sort(wyMs.begin(), wyMs.end());
            const double yWaistBeltM = wyMs[wyMs.size() / 2];
            const double waistBeltW_mm = round2(32.0 * sH);

            std::vector<std::string> waistCarries;
            int fL = 0, fR = 0, rL = 0, rR = 0;
            for (auto [vn, b] : allWaistPouches) {
                const ReviewView* rv = (vn == "rear" && rearView) ? rearView : frontView;
                const double beltRow = rv->cropY + rv->camera.originY - yWaistBeltM * rv->camera.pixelsPerMeter;
                const double reqHalfPx = 0.62 * (waistBeltW_mm * 0.001) * rv->camera.pixelsPerMeter;
                b[1] = std::min(b[1], beltRow - reqHalfPx);
                b[3] = std::max(b[3], beltRow + reqHalfPx);
                const bool leftScreen = (0.5 * (b[0] + b[2]) - rv->cropX) < rv->camera.originX;
                std::string pName;
                if (vn == "front") {
                    const int idx = leftScreen ? (++fR) : (++fL);
                    pName = leftScreen ? (idx == 1 ? "Waist_pouch_right_outboard" : "Waist_pouch_right")
                                       : (idx == 1 ? "Waist_pouch_left" : "Waist_pouch_left_outboard");
                } else {
                    const int idx = leftScreen ? (++rL) : (++rR);
                    pName = leftScreen ? ("Waist_pouch_rear_left" + (idx > 1 ? "_" + std::to_string(idx) : ""))
                                       : ("Waist_pouch_rear_right" + (idx > 1 ? "_" + std::to_string(idx) : ""));
                }
                const int pid = registerSubRegion(vn, rectRoundedOutline(b[0], b[1], b[2], b[3], 3.5), "rigid_pouch", "leather", 0.62);
                structuredAssignments.push_back({
                    {"name", pName},
                    {"kind", "rigid_pouch"},
                    {"material", "leather"},
                    {"joint", "Hips"},
                    {"depth_mm", round2(33.0 * sH)},
                    {"omit_mount_profile", !bodySections.empty()},
                    {"regions", J::array({{{"view", vn}, {"ids", J::array({pid})}}})},
                });
                waistCarries.push_back(pName);
                expectedParts.push_back({{"name", pName}, {"views", J::array({vn})}, {"min_visible_pixels", 20}});

                const double flapBot = b[1] + 0.38 * (b[3] - b[1]);
                const std::string flName = "Flap_" + lowerAscii(pName);
                const int flId = registerSubRegion(vn, rectRoundedOutline(b[0] - 0.8, b[1], b[2] + 0.8, flapBot, 2.5),
                                                   "pouch_flap", "leather", 0.64);
                structuredAssignments.push_back({
                    {"name", flName},
                    {"kind", "pouch_flap"},
                    {"owner", pName},
                    {"joint", "Hips"},
                    {"material", "leather"},
                    {"regions", J::array({{{"view", vn}, {"ids", J::array({flId})}}})},
                });
            }
            attachmentBands.push_back({
                {"name", "Carrier_waist"},
                {"kind", "body_belt"},
                {"support", "body"},
                {"height_m", round3(yWaistBeltM)},
                {"width_mm", waistBeltW_mm},
                {"thickness_mm", round2(4.5 * sH)},
                {"support_limits_x_m", {round3(waistLim[0] + 0.006), round3(waistLim[1] - 0.006)}},
                {"carries", waistCarries},
                {"rigid_joint", "Hips"},
                {"material", "leather"},
            });
            expectedMounts.push_back({{"mount", "Carrier_waist"}, {"targets", waistCarries}});
        }

        // Warm metallic buckles/buttons on front torso (`buckle_hardware`), strictly below anatomical neck (`<= 8` strongest):
        int buckleCount = 0;
        for (const auto& vp : viewProposals) {
            if (vp.at("view") != "front") continue;
            for (const auto& reg : vp.at("regions")) {
                if (buckleCount >= 8) break;
                if (reg.at("id").get<int>() >= 1000) continue;
                if (reg.value("suggested_kind", std::string()) != "buckle_hardware") continue;
                const double cyM = (oyF - (reg.at("centroid_sheet_px")[1].get<double>() - frontView->cropY)) / ppmF;
                const double cxM = ((reg.at("centroid_sheet_px")[0].get<double>() - frontView->cropX) - oxF) / ppmF;
                if (cyM < yBotMF + 0.36 * hMF || cyM > yBotMF + (yNeckFracF - 0.02) * hMF || std::abs(cxM) > 0.16 * sH) continue;
                ++buckleCount;
                const std::string bName = "Buckle_" + std::to_string(buckleCount);
                structuredAssignments.push_back({
                    {"name", bName},
                    {"kind", "buckle_hardware"},
                    {"material", "brass_hardware"},
                    {"prongs", 1},
                    {"joint", cyM < yBotMF + (waistBandHi + 0.02) * hMF ? "Hips" : "Spine1"},
                    {"regions", J::array({{{"view", "front"}, {"ids", J::array({reg.at("id")})}}})},
                });
                expectedParts.push_back({{"name", bName}, {"views", J::array({"front"})}, {"min_visible_pixels", 10}});
            }
        }

        // Hanging Cylindrical Handles / Nunchucks (`Front_handle_outer`, `Front_handle_inner`) below hip belt (`0.33..0.54 * hMF`):
        // Seed from turned-wood vertical rod superpixels, then inspect the local hip window for paired side-by-side shafts!
        {
            struct RodBox { double x0, y0, x1, y1; };
            std::vector<RodBox> seeds;
            for (const auto& vp : viewProposals) {
                if (vp.at("view") != "front") continue;
                for (const auto& reg : vp.at("regions")) {
                    if (reg.at("id").get<int>() >= 1000) continue;
                    const auto bb = reg.at("bbox_sheet_px").get<std::array<double, 4>>();
                    const double wPx = bb[2] - bb[0], hPx = bb[3] - bb[1];
                    const int areaPx = reg.value("area_px", 0);
                    const double cyM = (oyF - (0.5 * (bb[1] + bb[3]) - frontView->cropY)) / ppmF;
                    const double cxM = ((0.5 * (bb[0] + bb[2]) - frontView->cropX) - oxF) / ppmF;
                    if (cyM < yBotMF + 0.33 * hMF || cyM > yBotMF + 0.54 * hMF) continue;
                    if (std::abs(cxM) < 0.038 * sH || std::abs(cxM) > 0.175 * sH) continue;
                    if (wPx < 9.0 || wPx > 46.0 || hPx < 1.85 * std::min(wPx, 22.0) || areaPx < 220 || areaPx > 3200) continue;
                    const int icx = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[0].get<double>() - frontView->cropX)), 0, wf - 1);
                    const int icy = std::clamp(int(std::lround(reg.at("centroid_sheet_px")[1].get<double>() - frontView->cropY)), 0, hf - 1);
                    const Lab cLab = emF.lab[size_t(icy) * size_t(wf) + size_t(icx)];
                    if (cLab.a > 24.0f || cLab.b < 8.0f) continue; // turned wood / warm shaft, never dyed cloth
                    seeds.push_back({bb[0], bb[1], bb[2], bb[3]});
                }
            }
            std::vector<RodBox> rods;
            if (!seeds.empty()) {
                // Cluster seeds on the dominant hip side and scan local warm-wood column energy to resolve single vs paired shafts!
                double sx0 = seeds[0].x0, sy0 = seeds[0].y0, sx1 = seeds[0].x1, sy1 = seeds[0].y1;
                const bool seedLeft = (0.5 * (sx0 + sx1) - frontView->cropX) < oxF;
                for (const auto& sd : seeds) {
                    if (((0.5 * (sd.x0 + sd.x1) - frontView->cropX) < oxF) != seedLeft) continue;
                    sx0 = std::min(sx0, sd.x0); sy0 = std::min(sy0, sd.y0);
                    sx1 = std::max(sx1, sd.x1); sy1 = std::max(sy1, sd.y1);
                }
                const int lx0 = std::clamp(int(std::floor(sx0 - frontView->cropX - 22.0)), 2, wf - 3);
                const int lx1 = std::clamp(int(std::ceil(sx1 - frontView->cropX + 22.0)), lx0 + 8, wf - 3);
                const int ly0 = std::clamp(int(std::floor(sy0 - frontView->cropY + 0.15 * (sy1 - sy0))), 2, hf - 3);
                const int ly1 = std::clamp(int(std::ceil(sy1 - frontView->cropY - 0.10 * (sy1 - sy0))), ly0 + 12, hf - 3);
                std::vector<double> warmCol(size_t(lx1 - lx0 + 1), 0.0);
                double maxWarm = 0.0;
                for (int lx = lx0; lx <= lx1; ++lx) {
                    double acc = 0.0;
                    int cnt = 0;
                    for (int ly = ly0; ly <= ly1; ++ly) {
                        const size_t p = size_t(ly) * size_t(wf) + size_t(lx);
                        if (!figF[p]) continue;
                        const Lab c = emF.lab[p];
                        if (c.a <= 24.0f && c.b >= 7.0f) acc += double(c.b - 6.0f);
                        ++cnt;
                    }
                    warmCol[size_t(lx - lx0)] = (cnt > 0) ? (acc / cnt) : 0.0;
                    maxWarm = std::max(maxWarm, warmCol[size_t(lx - lx0)]);
                }
                if (maxWarm >= 3.5) {
                    int rxStart = -1;
                    std::vector<std::pair<int, int>> spans;
                    for (int i = 0; i <= lx1 - lx0; ++i) {
                        const bool on = (warmCol[size_t(i)] >= 0.36 * maxWarm);
                        if (on && rxStart < 0) rxStart = lx0 + i;
                        if ((!on || i == lx1 - lx0) && rxStart >= 0) {
                            const int rxEnd = on ? (lx0 + i) : (lx0 + i - 1);
                            if (rxEnd - rxStart + 1 >= 8) spans.push_back({rxStart, rxEnd});
                            rxStart = -1;
                        }
                    }
                    // If two adjacent shafts fused into one wide warm span (`>= 22 px`), split at the interior dark seam valley!
                    if (spans.size() == 1 && spans[0].second - spans[0].first + 1 >= 22) {
                        const int a = spans[0].first, b = spans[0].second;
                        int bestSplit = -1;
                        double bestValley = -1e9;
                        for (int sx = a + 8; sx <= b - 8; ++sx) {
                            double vScore = -0.35 * warmCol[size_t(sx - lx0)];
                            for (int ly = ly0; ly <= ly1; ++ly) {
                                const size_t p = size_t(ly) * size_t(wf) + size_t(sx);
                                vScore += 1.4 * std::abs(double(emF.gx[p])) + std::max(0.0, 0.45 - double(emF.L01[p]));
                            }
                            if (vScore > bestValley) { bestValley = vScore; bestSplit = sx; }
                        }
                        if (bestSplit > 0) {
                            spans = {{a, bestSplit - 1}, {bestSplit + 1, b}};
                        }
                    }
                    for (size_t si = 0; si < std::min<size_t>(2, spans.size()); ++si) {
                        const double wSpan = double(spans[si].second - spans[si].first + 1);
                        if (wSpan < 8.0 || wSpan > 26.0) continue;
                        rods.push_back({frontView->cropX + spans[si].first - 1.5, sy0 - 12.0,
                                        frontView->cropX + spans[si].second + 1.5, sy1 + 2.0});
                    }
                }
                if (rods.empty()) rods.push_back({sx0, sy0 - 12.0, sx1, sy1 + 2.0});
            }
            std::sort(rods.begin(), rods.end(), [](const RodBox& a, const RodBox& b) { return a.x0 < b.x0; });
            if (rods.size() >= 1 && rods.size() <= 2) {
                for (size_t ri = 0; ri < rods.size(); ++ri) {
                    const std::string hName = (rods.size() == 2)
                                                  ? (ri == 0 ? "Front_handle_outer" : "Front_handle_inner")
                                                  : "Front_handle";
                    const int hid = registerSubRegion("front", rectRoundedOutline(rods[ri].x0, rods[ri].y0, rods[ri].x1, rods[ri].y1, 3.0),
                                                      "rigid_pouch", "wood", 0.66);
                    structuredAssignments.push_back({
                        {"name", hName},
                        {"kind", "rigid_pouch"},
                        {"intended_shape", "round_handle"},
                        {"material", "wood"},
                        {"joint", "Hips"},
                        {"depth_mm", round2(std::max(26.0, (rods[ri].x1 - rods[ri].x0) / ppmF * 1000.0))},
                        {"omit_mount_profile", true},
                        {"regions", J::array({{{"view", "front"}, {"ids", J::array({hid})}}})},
                    });
                    roundHandleNames.push_back(hName);
                    expectedParts.push_back({{"name", hName}, {"views", J::array({"front"})}, {"min_visible_pixels", 25}});
                }
            }
        }

        // Lower Hanging Skirt / Tabard Panels (`Front_skirt_centre`, `Rear_skirt_centre`):
        // Check if cloth bridges or hangs across the upper inter-thigh central zone (`0.29..0.48 * hMF`)!
        auto detectCentralApron = [&](const ReviewView& rv, const std::string& vName, const std::string& panelName) {
            const int w = rv.camera.width, h = rv.camera.height;
            const auto fig = reviewDrawnFigure(rv.rgba, w, h);
            const double ox = rv.camera.originX, oy = rv.camera.originY, ppm = rv.camera.pixelsPerMeter;
            const int yApronTop = std::clamp(int(std::lround(oy - (yBotMF + 0.47 * hMF) * ppm)), 4, h - 8);
            const int yApronMaxBot = std::clamp(int(std::lround(oy - (yBotMF + 0.27 * hMF) * ppm)), yApronTop + 20, h - 4);
            // Verify foreground cloth occupies `x = ox` continuously from `yApronTop` down through at least `0.38 * hMF`!
            int yHem = yApronTop;
            for (int y = yApronTop; y <= yApronMaxBot; ++y) {
                const int ix = std::clamp(int(std::lround(ox)), 0, w - 1);
                if (fig[size_t(y) * size_t(w) + size_t(ix)]) yHem = y;
                else break;
            }
            const double apronHeightM = double(yHem - yApronTop) / ppm;
            if (apronHeightM >= 0.11 * sH) {
                const double halfWPx = 0.072 * hMF * ppm;
                const auto poly = rectRoundedOutline(rv.cropX + ox - halfWPx, rv.cropY + yApronTop,
                                                     rv.cropX + ox + halfWPx, rv.cropY + yHem - 2.0, 4.0);
                const int cid = registerSubRegion(vName, poly, "hanging_cloth", "dark_cloth", 0.55);
                structuredAssignments.push_back({
                    {"name", panelName},
                    {"kind", "hanging_cloth"},
                    {"material", "dark_cloth"},
                    {"placement", {{"support_mesh", "body"}, {"support_follow", 0.78}}},
                    {"regions", J::array({{{"view", vName}, {"ids", J::array({cid})}}})},
                });
                expectedParts.push_back({{"name", panelName}, {"views", J::array({vName})}, {"min_visible_pixels", 40}});
            }
        };
        detectCentralApron(*frontView, "front", "Front_skirt_centre");
        if (rearView) detectCentralApron(*rearView, "rear", "Rear_skirt_centre");

        // Hood Opening & Facial Eye-Mask Protection (`0.83..0.98 * hMF`):
        {
            int skinFaceId = -1, hoodOuterId = -1;
            for (const auto& vp : viewProposals) {
                if (vp.at("view") != "front") continue;
                for (const auto& reg : vp.at("regions")) {
                    if (reg.at("id").get<int>() >= 1000) continue;
                    const double cyM = (oyF - (reg.at("centroid_sheet_px")[1].get<double>() - frontView->cropY)) / ppmF;
                    const double cxM = ((reg.at("centroid_sheet_px")[0].get<double>() - frontView->cropX) - oxF) / ppmF;
                    if (cyM < yBotMF + 0.83 * hMF || cyM > yBotMF + 0.99 * hMF || std::abs(cxM) > 0.11 * sH) continue;
                    const std::string sm = reg.value("suggested_material", std::string());
                    const std::string sk = reg.value("suggested_kind", std::string());
                    if (sk == "facial_marking" || sm == "eye_mask") {
                        structuredAssignments.push_back({
                            {"name", "Face_marking_" + std::to_string(reg.at("id").get<int>())},
                            {"kind", "facial_marking"},
                            {"material", "eye_mask"},
                            {"regions", J::array({{{"view", "front"}, {"ids", J::array({reg.at("id")})}}})},
                        });
                    } else if (sm == "skin" && skinFaceId < 0) {
                        skinFaceId = reg.at("id").get<int>();
                        structuredAssignments.push_back({
                            {"name", "Face_skin"},
                            {"kind", "body"},
                            {"material", "skin"},
                            {"regions", J::array({{{"view", "front"}, {"ids", J::array({skinFaceId})}}})},
                        });
                    } else if ((sm == "dark_cloth" || sm == "cloth") && hoodOuterId < 0 && reg.value("area_px", 0) >= 180) {
                        hoodOuterId = reg.at("id").get<int>();
                    }
                }
            }
            if (yNeckFracF >= 0.72 && hoodOuterId > 0 && skinFaceId > 0) {
                const double headTopY = frontView->cropY + oyF - (yBotMF + 0.975 * hMF) * ppmF;
                const double headBotY = frontView->cropY + oyF - (yBotMF + 0.835 * hMF) * ppmF;
                const double headHalfX = 0.088 * hMF * ppmF;
                const int hOpenId = registerSubRegion("front", rectRoundedOutline(frontView->cropX + oxF - headHalfX, headTopY,
                                                                                  frontView->cropX + oxF + headHalfX, headBotY, 8.0),
                                                      "hood_opening", "dark_cloth", 0.62);
                structuredAssignments.push_back({
                    {"name", "Hood_opening_rim"},
                    {"kind", "hood_opening"},
                    {"material", "dark_cloth"},
                    {"regions", J::array({{{"view", "front"}, {"ids", J::array({hOpenId})}}})},
                });
            }
        }

        // Multi-View Collar / Scarf Folds (`conforming_folds` `tracks` mode in `[0.765..0.845 * hMF]` when dark cloth collar exists):
        if (yNeckFracF >= 0.72) {
            const int yCol0 = std::clamp(int(std::lround(oyF - (yBotMF + 0.835 * hMF) * ppmF)), 2, hf - 3);
            const int yCol1 = std::clamp(int(std::lround(oyF - (yBotMF + 0.770 * hMF) * ppmF)), yCol0 + 8, hf - 3);
            double horizCreaseEnergy = 0.0;
            int colSamples = 0;
            for (int y = yCol0; y <= yCol1; ++y) {
                for (int x = std::max(2, int(oxF - 0.08 * hMF * ppmF)); x <= std::min(wf - 3, int(oxF + 0.08 * hMF * ppmF)); ++x) {
                    const size_t i = size_t(y) * size_t(wf) + size_t(x);
                    if (!figF[i]) continue;
                    horizCreaseEnergy += std::abs(double(emF.gy[i]));
                    ++colSamples;
                }
            }
            if (colSamples >= 40 && horizCreaseEnergy / colSamples >= 0.055) {
                auto buildCollarViewTracks = [&](const ReviewView& rv, double yawDeg, double gain) -> J {
                    const double ox = rv.camera.originX + rv.cropX, oy = rv.camera.originY + rv.cropY, ppm = rv.camera.pixelsPerMeter;
                    const double spanX = 0.085 * hMF * ppm;
                    J tracks = J::array();
                    for (int k = 0; k < 2; ++k) {
                        const double ym = yBotMF + (0.818 - 0.028 * k) * hMF;
                        const double baseY = oy - ym * ppm;
                        const double dipPx = (yawDeg == 0.0 ? 5.5 : 3.0);
                        tracks.push_back({
                            {round2(ox - spanX), round2(baseY - 0.5 * dipPx)},
                            {round2(ox - 0.45 * spanX), round2(baseY + 0.6 * dipPx)},
                            {round2(ox), round2(baseY + dipPx)},
                            {round2(ox + 0.45 * spanX), round2(baseY + 0.6 * dipPx)},
                            {round2(ox + spanX), round2(baseY - 0.5 * dipPx)},
                        });
                    }
                    return {{"name", rv.camera.name},
                            {"yaw_deg", yawDeg},
                            {"gain", gain},
                            {"origin_px", {round2(ox), round2(oy)}},
                            {"pixels_per_m", round2(ppm)},
                            {"tracks", tracks}};
                };
                J cfViews = J::array();
                cfViews.push_back(buildCollarViewTracks(*frontView, 0.0, 1.0));
                if (profView) cfViews.push_back(buildCollarViewTracks(*profView, 90.0, 0.85));
                if (rearView) cfViews.push_back(buildCollarViewTracks(*rearView, 180.0, 0.78));
                conformingFoldsSpec = {
                    {"mesh", "body"},
                    {"amplitude_mm", round2(2.8 * sH)},
                    {"vertical_bounds_m", {round3(yBotMF + 0.755 * hMF), round3(yBotMF + 0.855 * hMF)}},
                    {"infer_opposite_profile", true},
                    {"views", std::move(cfViews)},
                };
            }
        }

        // Guarded Forearm + Shin Limb Wraps (`limb_wraps` array with `owner_joint_substrings` so 0 torso/hip vertices move!):
        if (hasCoarseHull) {
            auto detectBandageZone = [&](double yFracLo, double yFracHi, bool isForearm,
                                         const std::vector<std::string>& jointSubs,
                                         const std::vector<std::string>& excludeSubs) {
                J limbs = J::array();
                for (int side : {-1, 1}) {
                    const double rTop = oyF - (yBotMF + yFracHi * hMF) * ppmF;
                    const double rBot = oyF - (yBotMF + yFracLo * hMF) * ppmF;
                    if (rBot <= rTop + 14.0) continue;

                    // Measure horizontal wrap-crease energy on this limb segment
                    double gySum = 0.0;
                    int gyCnt = 0;
                    J sections = J::array();
                    bool validSections = true;
                    for (int k = 0; k <= 3; ++k) {
                        const double row = rTop + (rBot - rTop) * double(k) / 3.0;
                        const double wy = (oyF - row) / ppmF;
                        const auto runs = extractRowRuns(figF, wf, hf, std::clamp(int(std::lround(row)), 0, hf - 1), 3, 2);
                        if (runs.empty()) { validSections = false; break; }
                        const FgRun& rLimb = (side < 0) ? runs.front() : runs.back();
                        for (int x = rLimb.x0 + 2; x <= rLimb.x1 - 2; ++x) {
                            const int iy = std::clamp(int(std::lround(row)), 1, hf - 2);
                            gySum += std::abs(double(emF.gy[size_t(iy) * size_t(wf) + size_t(x)]));
                            ++gyCnt;
                        }
                        double xLo = 1e9, xHi = -1e9, zLo = 1e9, zHi = -1e9;
                        for (const Vec3& q : coarseScene.positions) {
                            if (std::abs(q.y - wy) > 0.022 || q.x * side < 0.005) continue;
                            if (isForearm && std::abs(q.x) < 0.12 * sH) continue;
                            xLo = std::min(xLo, q.x); xHi = std::max(xHi, q.x);
                            zLo = std::min(zLo, q.z); zHi = std::max(zHi, q.z);
                        }
                        if (xLo > xHi) { validSections = false; break; }
                        sections.push_back({round2(frontView->cropY + row),
                                            round3(0.5 * (xLo + xHi)),
                                            round3(0.5 * (zLo + zHi)),
                                            round3(std::max(0.018, 0.5 * (xHi - xLo))),
                                            round3(std::max(0.018, 0.5 * (zHi - zLo)))});
                    }
                    if (!validSections || gyCnt < 16 || gySum / gyCnt < 0.042) continue;

                    const int nBands = isForearm ? 4 : 5;
                    const double lipMm = round2((isForearm ? 2.4 : 3.2) * sH);
                    const double recMm = round2((isForearm ? 1.1 : 1.5) * sH);
                    J returns = J::array();
                    for (int b = 1; b <= nBands; ++b) {
                        const double rRow = frontView->cropY + rTop + (rBot - rTop) * double(b) / double(nBands + 1);
                        const double slant = double(side) * 2.8; // subtle diagonal bandage slant!
                        returns.push_back({{"source_rows", {round2(rRow - slant), round2(rRow), round2(rRow + slant), round2(rRow)}},
                                           {"lip_mm", lipMm},
                                           {"recess_mm", recMm},
                                           {"width_px", 3.8}});
                    }
                    limbs.push_back({{"x_sign", side}, {"sections", std::move(sections)}, {"returns", std::move(returns)}});
                }
                if (!limbs.empty()) {
                    limbWrapsSpec.push_back({
                        {"mesh", "body"},
                        {"view", "front"},
                        {"target_edge_mm", isForearm ? 4.2 : 3.4},
                        {"owner_joint_substrings", jointSubs},
                        {"owner_joint_exclude_substrings", excludeSubs},
                        {"limbs", std::move(limbs)},
                    });
                }
            };
            detectBandageZone(0.43, 0.57, true, {"ForeArm", "Hand", "LeftArm", "RightArm"}, {"Spine", "Hips", "Neck", "Head", "UpLeg", "Leg"});
            detectBandageZone(0.11, 0.27, false, {"LeftLeg", "RightLeg", "Foot"}, {"UpLeg", "Hips", "Spine", "Arm"});
        }
    }

    // Fallback to heuristic starter assignments if structured detector found zero equipment (e.g. tiny synthetic test sheets)
    if (structuredAssignments.empty()) {
        std::map<std::string, int> kindCounts;
        for (const auto& vp : viewProposals) {
            const std::string vName = vp.at("view").get<std::string>();
            if (vName != "front" && vName != "rear") continue;
            for (const auto& reg : vp.at("regions")) {
                const std::string sk = reg.value("suggested_kind", std::string("resting_cloth"));
                if (sk == "body" || sk == "resting_cloth") continue;
                const int idx = ++kindCounts[sk];
                structuredAssignments.push_back({
                    {"name", sk + "_" + std::to_string(idx)},
                    {"kind", sk},
                    {"material", reg.value("suggested_material", std::string("cloth"))},
                    {"regions", J::array({{{"view", vName}, {"ids", J::array({reg.at("id")})}}})},
                });
            }
        }
    }

    J acceptPartings = J::array();
    if (parting.contains("candidates"))
        for (const auto& c : parting["candidates"]) acceptPartings.push_back(c.at("id"));

    const J expectedInventory = {
        {"schema", "forge.expected-owners/1"},
        {"derived_from_drawing_before_build", true},
        {"parts", expectedParts},
        {"mounts", expectedMounts},
        {"max_mount_gap_mm", 3.5},
    };
    const J expectedOverlaps = {
        {"schema", "forge.expected-overlaps/1"},
        {"derived_from_drawing_before_build", true},
        {"view", "front"},
        {"order_back_to_front", frontOrder},
    };
    {
        std::ofstream ef(dir / "expected-owners.json");
        ef << expectedInventory.dump(2) << "\n";
        std::ofstream of(dir / "expected-overlaps.json");
        of << expectedOverlaps.dump(2) << "\n";
    }

    const bool hasHoodOpening = std::any_of(structuredAssignments.begin(), structuredAssignments.end(), [](const J& a) {
        return a.is_object() && a.value("kind", std::string()) == "hood_opening";
    });
    J closeUpExpectations = {
        {"round_handles", roundHandleNames},
        {"check_hood_opening", hasHoodOpening},
        {"check_shin_wraps", limbWrapsSpec.size() >= 2},
    };

    J labelsTemplate = {
        {"schema", "forge.character-labels/1"},
        {"pose", parting.value("pose", std::string("arms_down"))},
        {"relief_scale", 1.0},
        {"use_proposal_inventory", true},
        {"accept_parting_ids", acceptPartings},
        {"order_back_to_front", frontOrder},
        {"assignments", structuredAssignments},
        {"attachment_bands", attachmentBands},
        {"close_up_expectations", closeUpExpectations},
    };
    if (!conformingFoldsSpec.empty()) labelsTemplate["conforming_folds"] = conformingFoldsSpec;
    if (!limbWrapsSpec.empty()) labelsTemplate["limb_wraps"] = limbWrapsSpec;
    {
        std::ofstream lf(dir / "labels-template.json");
        lf << labelsTemplate.dump(2) << "\n";
    }

    J proposal = {
        {"schema", "forge.character-proposal/1"},
        {"ok", true},
        {"height_m", viewsOpts.heightM},
        {"views_file", "views.json"},
        {"coarse_hull", hasCoarseHull ? "0-coarse-hull.glb" : ""},
        {"coarse_hull_shelf_diagnostic", coarseShelfDiag},
        {"parting", parting},
        {"hardware_crops", hardwareCrops},
        {"views", viewProposals},
        {"expected_inventory", expectedInventory},
        {"expected_overlaps", expectedOverlaps},
        {"labels_template", "labels-template.json"},
    };
    if (!bodySections.empty()) proposal["body_sections"] = bodySections;
    {
        std::ofstream pf(dir / "proposal.json");
        pf << proposal.dump(2) << "\n";
    }
    return proposal;
}

// ---------------------------------------------------------------------------
// 8. Stage 2 Symbolic Compiler: `compileCharacterPlan`
// ---------------------------------------------------------------------------

nlohmann::json compileCharacterPlan(const std::string& proposalDir, const nlohmann::json& labelsDoc,
                                    const std::string& outPlanPath) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::absolute(proposalDir);
    std::ifstream pf(dir / "proposal.json");
    if (!pf) throw std::invalid_argument("compileCharacterPlan: missing proposal.json in " + dir.string());
    const J proposal = J::parse(pf);

    std::ifstream vf(dir / proposal.value("views_file", std::string("views.json")));
    if (!vf) throw std::invalid_argument("compileCharacterPlan: missing views.json in " + dir.string());
    const J viewsDoc = J::parse(vf);
    const std::vector<ReviewView> loadedViews = loadReviewViews(viewsDoc, dir.string(), true);

    const double heightM = labelsDoc.value("height_m", proposal.value("height_m", viewsDoc.value("character_height_m", 1.78)));
    const double reliefScale = labelsDoc.value("relief_scale", 1.0);
    const std::string pose = labelsDoc.value("pose", proposal.contains("parting") ? proposal["parting"].value("pose", std::string("arms_down"))
                                                                                  : std::string("arms_down"));
    const bool useProposalInventory = labelsDoc.value("use_proposal_inventory", false);
    const bool hasBodySections = labelsDoc.value("include_body_sections", true) &&
                                 proposal.contains("body_sections") && !proposal["body_sections"].empty();

    ReviewScene coarseScene;
    bool hasCoarseHull = false;
    const fs::path hullPath = dir / proposal.value("coarse_hull", std::string("0-coarse-hull.glb"));
    if (!proposal.value("coarse_hull", std::string()).empty() && fs::exists(hullPath)) {
        coarseScene = loadReviewScene(hullPath.string());
        hasCoarseHull = !coarseScene.positions.empty();
    }

    auto findView = [&](const std::string& vName) -> const ReviewView* {
        for (const auto& v : loadedViews)
            if (v.camera.name == vName) return &v;
        return nullptr;
    };
    const ReviewView* frontView = findView("front");
    const ReviewView* rearView = findView("rear");
    const ReviewView* profView = findView("profile");
    const ReviewView* obliqueView = nullptr;
    for (const auto& v : loadedViews) {
        const double yaw = std::abs(cameraYawDeg(v.camera));
        if (yaw >= 15.0 && yaw <= 70.0 && !obliqueView) obliqueView = &v;
    }

    std::map<std::pair<std::string, int>, J> regLookup;
    for (const auto& vp : proposal.at("views")) {
        const std::string vn = vp.at("view").get<std::string>();
        for (const auto& r : vp.at("regions"))
            regLookup[{vn, r.at("id").get<int>()}] = r;
    }

    struct MergedRegion {
        std::string viewName;
        std::vector<XY> outlineSheet;
        std::array<double, 4> bboxSheet{1e9, 1e9, -1e9, -1e9};
        double contrast01{0.5};
        std::vector<uint8_t> localMask;
        int w{}, h{}, cropX{}, cropY{};
    };
    auto mergeRegions = [&](const std::string& vName, const std::vector<int>& ids, bool bridgeGap) -> MergedRegion {
        const ReviewView* rv = findView(vName);
        if (!rv) throw std::invalid_argument("compileCharacterPlan: unknown view " + vName);
        MergedRegion mr;
        mr.viewName = vName;
        mr.w = rv->camera.width;
        mr.h = rv->camera.height;
        mr.cropX = rv->cropX;
        mr.cropY = rv->cropY;
        mr.localMask.assign(size_t(mr.w) * size_t(mr.h), 0);

        std::vector<XY> centers;
        double sumC = 0.0, maxWid = 6.0;
        int found = 0;
        for (int id : ids) {
            const auto it = regLookup.find({vName, id});
            if (it == regLookup.end()) throw std::invalid_argument("compileCharacterPlan: unknown region id " + std::to_string(id) + " in view " + vName);
            const J& r = it->second;
            sumC += r.value("shading_contrast_01", 0.5);
            maxWid = std::max(maxWid, r.value("width_px", 6.0));
            centers.push_back({r.at("centroid_sheet_px")[0].get<double>() - rv->cropX,
                               r.at("centroid_sheet_px")[1].get<double>() - rv->cropY});
            std::vector<XY> localPoly;
            for (const auto& p : r.at("outline_px")) {
                const double sx = p[0].get<double>(), sy = p[1].get<double>();
                mr.bboxSheet[0] = std::min(mr.bboxSheet[0], sx);
                mr.bboxSheet[1] = std::min(mr.bboxSheet[1], sy);
                mr.bboxSheet[2] = std::max(mr.bboxSheet[2], sx);
                mr.bboxSheet[3] = std::max(mr.bboxSheet[3], sy);
                localPoly.push_back({sx - rv->cropX, sy - rv->cropY});
            }
            const int x0 = std::max(0, int(std::floor(mr.bboxSheet[0] - rv->cropX)));
            const int x1 = std::min(mr.w - 1, int(std::ceil(mr.bboxSheet[2] - rv->cropX)));
            const int y0 = std::max(0, int(std::floor(mr.bboxSheet[1] - rv->cropY)));
            const int y1 = std::min(mr.h - 1, int(std::ceil(mr.bboxSheet[3] - rv->cropY)));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x)
                    if (pointInPolyXY(localPoly, x + 0.5, y + 0.5))
                        mr.localMask[size_t(y) * size_t(mr.w) + size_t(x)] = 1;
            ++found;
        }
        if (found > 0) mr.contrast01 = sumC / found;

        if (ids.size() > 1) {
            if (bridgeGap && centers.size() >= 2) {
                const int rad = std::max(2, int(std::lround(0.38 * maxWid)));
                for (size_t i = 0; i + 1 < centers.size(); ++i) {
                    const int steps = std::max(2, int(std::ceil(std::hypot(centers[i + 1][0] - centers[i][0], centers[i + 1][1] - centers[i][1]))));
                    for (int s = 0; s <= steps; ++s) {
                        const int bx = int(std::lround(centers[i][0] + (centers[i + 1][0] - centers[i][0]) * double(s) / steps));
                        const int by = int(std::lround(centers[i][1] + (centers[i + 1][1] - centers[i][1]) * double(s) / steps));
                        for (int dy = -rad; dy <= rad; ++dy)
                            for (int dx = -rad; dx <= rad; ++dx)
                                if (dx * dx + dy * dy <= rad * rad && bx + dx >= 0 && by + dy >= 0 && bx + dx < mr.w && by + dy < mr.h)
                                    mr.localMask[size_t(by + dy) * size_t(mr.w) + size_t(bx + dx)] = 1;
                    }
                }
            } else {
                auto dil = [&](const std::vector<uint8_t>& src, uint8_t target) {
                    std::vector<uint8_t> dst = src;
                    for (int y = 1; y + 1 < mr.h; ++y)
                        for (int x = 1; x + 1 < mr.w; ++x)
                            if (src[size_t(y) * size_t(mr.w) + size_t(x)] == target)
                                for (int dy = -1; dy <= 1; ++dy)
                                    for (int dx = -1; dx <= 1; ++dx)
                                        dst[size_t(y + dy) * size_t(mr.w) + size_t(x + dx)] = target;
                    return dst;
                };
                mr.localMask = dil(dil(mr.localMask, 1), 1);
                mr.localMask = dil(dil(mr.localMask, 0), 0);
            }
        }
        mr.outlineSheet = traceBinaryMaskOuterContour(mr.localMask, mr.w, mr.h, mr.cropX, mr.cropY);
        return mr;
    };

    J keptClear = J::array();
    std::set<std::string> acceptedPartings;
    for (const auto& pid : labelsDoc.value("accept_parting_ids", J::array()))
        acceptedPartings.insert(pid.get<std::string>());
    if (proposal.contains("parting") && proposal["parting"].contains("candidates")) {
        for (const auto& c : proposal["parting"]["candidates"]) {
            if (!acceptedPartings.count(c.at("id").get<std::string>())) continue;
            keptClear.push_back({{"between", c.at("between")},
                                 {"view", c.at("view")},
                                 {"width_mm", c.value("width_mm", 10.0)},
                                 {"line", c.at("line")}});
        }
    }
    for (const auto& extra : labelsDoc.value("kept_clear", J::array())) keptClear.push_back(extra);

    std::vector<std::string> layerOrder;
    std::map<std::string, int> layerRank;
    for (const auto& item : labelsDoc.value("order_back_to_front", J::array())) {
        const std::string nm = item.get<std::string>();
        layerRank[nm] = int(layerOrder.size());
        layerOrder.push_back(nm);
    }

    struct CompiledItem {
        std::string name, kind, materialClass;
        MaterialLockoutPreset matPreset;
        J raw;
        std::map<std::string, MergedRegion> viewRegions;
    };
    std::vector<CompiledItem> items;
    for (const auto& asg : labelsDoc.value("assignments", J::array())) {
        CompiledItem ci;
        ci.name = asg.at("name").get<std::string>();
        ci.kind = lowerAscii(asg.at("kind").get<std::string>());
        ci.materialClass = asg.value("material", std::string("cloth"));
        ci.matPreset = materialLockoutPreset(ci.materialClass);
        ci.raw = asg;
        const bool bridge = (ci.kind == "torso_strap" || ci.kind == "leather_strap" || ci.kind == "carrier_belt" ||
                             ci.kind == "inclined_weapon" || ci.kind == "retainer_loop");
        for (const auto& vr : asg.value("regions", J::array())) {
            const std::string vn = vr.at("view").get<std::string>();
            const auto ids = vr.at("ids").get<std::vector<int>>();
            if (!ids.empty()) ci.viewRegions[vn] = mergeRegions(vn, ids, vr.value("amodal_bridge", bridge));
        }
        items.push_back(std::move(ci));
    }

    auto occluderPolysAbove = [&](const std::string& baseName, const std::string& viewName) -> J {
        J polys = J::array();
        const int baseRank = layerRank.count(baseName) ? layerRank.at(baseName) : 0;
        for (const auto& other : items) {
            if (other.name == baseName) continue;
            const bool isHigher = layerRank.count(other.name)
                                      ? (layerRank.at(other.name) > baseRank)
                                      : (other.kind == "torso_strap" || other.kind == "leather_strap" ||
                                         other.kind == "carrier_belt" || other.kind == "rigid_pouch" ||
                                         other.kind == "pouch_flap" || other.kind == "buckle_hardware" ||
                                         other.kind == "retainer_loop" || other.kind == "inclined_weapon");
            if (!isHigher) continue;
            const auto it = other.viewRegions.find(viewName);
            if (it != other.viewRegions.end() && it->second.outlineSheet.size() >= 3)
                polys.push_back(it->second.outlineSheet);
        }
        return polys;
    };

    J parts = J::array();
    J materialRegions = J::array();
    J surfaceCalibRegions = J::array();
    J scuteViewsMap = J::object();
    J plateFacetPlates = J::array();
    std::string plateFacetView = "front";
    std::string plateFacetPartName;
    J strapsArray = J::array(), bucklesArray = J::array();
    J pouchFlapsArray = J::array();
    J carrierFacesArray = J::array();
    J hoodOpeningsArray = J::array();
    J limbWrapsLimbs = J::array();
    J carriedItems = J::array(), carriedBands = J::array();
    J protectFacialPolys = J::array();
    std::vector<std::string> metallicPartNames;
    std::vector<std::string> foregroundCheckParts;
    bool bodyHasMetal = false;

    struct PendingWeapon {
        std::string name, style, joint;
        std::vector<std::array<double, 4>> rings;
        std::array<double, 2> axisZ{-0.30, -0.22};
        double meanWorldX{0.0};
        J raw;
    };
    std::vector<PendingWeapon> pendingWeapons;

    for (const auto& ci : items) {
        if (ci.viewRegions.empty()) continue;
        const auto& primaryMr = ci.viewRegions.begin()->second;
        const auto preset = equipmentReliefPreset(ci.kind, heightM, primaryMr.contrast01, reliefScale);
        if (ci.matPreset.isMetal) {
            metallicPartNames.push_back(ci.name);
            metallicPartNames.push_back(ci.name + "*");
        }

        const bool staysOnBody = (ci.kind == "body" || ci.kind == "resting_cloth" || ci.kind == "carapace_scute" ||
                                  ci.kind == "armor_plate" || ci.kind == "hood_opening" || ci.kind == "limb_wrap" ||
                                  ci.kind == "facial_marking");
        if (staysOnBody && ci.matPreset.isMetal) bodyHasMetal = true;
        if (staysOnBody && !ci.matPreset.isMetal) {
            J viewsList = J::array();
            for (const auto& [vn, mr] : ci.viewRegions) {
                if (mr.outlineSheet.size() >= 3) {
                    viewsList.push_back({{"view", vn}, {"polygon_px", mr.outlineSheet}});
                    surfaceCalibRegions.push_back({
                        {"id", ci.name + "_" + vn},
                        {"view", vn},
                        {"mesh", "body"},
                        {"roughness", ci.matPreset.roughness},
                        {"dielectric_specular_weight", ci.matPreset.specularWeight},
                        {"polygons", J::array({mr.outlineSheet})},
                    });
                }
            }
            if (!viewsList.empty()) {
                materialRegions.push_back({
                    {"name", ci.name},
                    {"mesh", "body"},
                    {"material", ci.matPreset.paintMaterial},
                    {"roughness", ci.matPreset.roughness},
                    {"metallic", 0.0},
                    {"views", viewsList},
                });
            }
        }

        if (ci.kind == "facial_marking" || ci.materialClass == "eye_mask" || ci.materialClass == "scar") {
            for (const auto& [vn, mr] : ci.viewRegions)
                if (mr.outlineSheet.size() >= 3) protectFacialPolys.push_back({{"view", vn}, {"polygon", mr.outlineSheet}});
            continue;
        }

        if (ci.kind == "hanging_cloth") {
            J outlines = J::array();
            for (const auto& [vn, mr] : ci.viewRegions)
                outlines.push_back({{"view", vn}, {"outline", mr.outlineSheet}});
            J hc = {
                {"name", ci.name},
                {"kind", "hanging_cloth"},
                {"material", ci.matPreset.paintMaterial},
                {"thickness_mm", round2(2.4 * std::clamp(heightM / 1.78, 0.4, 2.5))},
                {"offset_mm", round2(2.2 * std::clamp(heightM / 1.78, 0.4, 2.5))},
                {"placement", ci.raw.value("placement", J({{"support_mesh", "body"}, {"support_follow", 0.76}}))},
                {"outlines", outlines},
            };
            parts.push_back(std::move(hc));
            continue;
        }

        if (ci.kind == "carapace_scute") {
            for (const auto& [vn, mr] : ci.viewRegions) {
                parts.push_back({{"name", ci.name},
                                 {"kind", "plate"},
                                 {"material", ci.matPreset.paintMaterial},
                                 {"outlines", J::array({{{"view", vn}, {"outline", mr.outlineSheet}}})}});
                if (!scuteViewsMap.contains(vn))
                    scuteViewsMap[vn] = {{"name", vn}, {"plates", J::array()}, {"exclude", occluderPolysAbove(ci.name, vn)}};
                scuteViewsMap[vn]["plates"].push_back({{"name", ci.name}, {"polygon", mr.outlineSheet}, {"rise_mm", preset.primaryMm}});
            }
            continue;
        }

        if (ci.kind == "armor_plate") {
            plateFacetPartName = ci.name;
            for (const auto& [vn, mr] : ci.viewRegions) {
                plateFacetView = vn;
                plateFacetPlates.push_back({{"name", ci.name}, {"polygon", mr.outlineSheet}});
            }
            continue;
        }

        if (ci.kind == "rigid_pouch" || ci.kind == "prop") {
            double depthMm = ci.raw.value("depth_mm", preset.primaryMm);
            if (!ci.raw.contains("depth_mm") && ci.viewRegions.count("front") && frontView && obliqueView && hasCoarseHull) {
                const J st = solveStereoRegionDepth(*frontView, *obliqueView, coarseScene, ci.viewRegions.at("front").outlineSheet, preset.primaryMm);
                depthMm = st.value("recommended_depth_mm", preset.primaryMm);
            }
            J outlines = J::array();
            for (const auto& [vn, mr] : ci.viewRegions)
                outlines.push_back({{"view", vn}, {"outline", mr.outlineSheet}});
            J partEntry = {
                {"name", ci.name},
                {"kind", "prop"},
                {"material", ci.matPreset.paintMaterial},
                {"depth_mm", round2(depthMm)},
                {"rigid_joint", ci.raw.value("joint", std::string("Spine1"))},
                {"outlines", outlines},
            };
            // When `body_sections` is active, omitting `mount_profile` lets `ReferenceHull.cpp` conform the pouch back
            // 2 mm into the curved 3D body hull and project its front face `depth_mm` proud of `body` + straps!
            const bool omitMountProf = ci.raw.value("omit_mount_profile", hasBodySections);
            const ReviewView* singleSrcView = nullptr;
            std::string singleSrcName;
            if (!omitMountProf && outlines.size() == 1 && profView && hasCoarseHull) {
                if (ci.viewRegions.count("front") && frontView) {
                    singleSrcView = frontView;
                    singleSrcName = "front";
                } else if (ci.viewRegions.count("rear") && rearView) {
                    singleSrcView = rearView;
                    singleSrcName = "rear";
                }
            }
            if (singleSrcView) {
                const auto& smr = ci.viewRegions.at(singleSrcName);
                const ReviewRaster rasS = rasterizeReview(coarseScene, singleSrcView->camera);
                double zSup = 0.12;
                std::vector<double> ds;
                for (int y = 0; y < smr.h; ++y)
                    for (int x = 0; x < smr.w; ++x)
                        if (smr.localMask[size_t(y) * size_t(smr.w) + size_t(x)] && rasS.covered(x, y))
                            ds.push_back(rasS.depth[size_t(y) * size_t(smr.w) + size_t(x)]);
                if (!ds.empty()) {
                    std::sort(ds.begin(), ds.end());
                    zSup = ds[ds.size() * 7 / 10];
                }
                const CamBasis pBasis = camBasisOf(profView->camera);
                const double zSign = singleSrcView->camera.towardCamera.z >= 0.0 ? 1.0 : -1.0;
                if (std::abs(pBasis.right.z) > 0.8) {
                    const double zOuter = zSign * (zSup + 0.018);
                    const double zInner = zSign * (zSup - 0.004);
                    const double q0 = profView->cropX + profView->camera.originX + profView->camera.pixelsPerMeter * zInner * pBasis.right.z;
                    const double q1 = profView->cropX + profView->camera.originX + profView->camera.pixelsPerMeter * zOuter * pBasis.right.z;
                    const double yTopM = (singleSrcView->camera.originY - (smr.bboxSheet[1] - smr.cropY)) / singleSrcView->camera.pixelsPerMeter;
                    const double yBotM = (singleSrcView->camera.originY - (smr.bboxSheet[3] - smr.cropY)) / singleSrcView->camera.pixelsPerMeter;
                    const double pRowTop = profView->cropY + profView->camera.originY - yTopM * profView->camera.pixelsPerMeter;
                    const double pRowBot = profView->cropY + profView->camera.originY - yBotM * profView->camera.pixelsPerMeter;
                    if (pRowBot > pRowTop + 2.0 && std::abs(q1 - q0) >= 2.0) {
                        partEntry["mount_profile"] = {
                            {"view", "profile"},
                            {"bands", J::array({{round2(pRowTop), round2(std::min(q0, q1)), round2(std::max(q0, q1))},
                                                {round2(pRowBot), round2(std::min(q0, q1)), round2(std::max(q0, q1))}})},
                        };
                    }
                }
            }
            parts.push_back(std::move(partEntry));
            if (ci.viewRegions.count("front") && ci.raw.value("intended_shape", std::string()) != "round_handle")
                foregroundCheckParts.push_back(ci.name);
            continue;
        }

        if (ci.kind == "pouch_flap") {
            const auto& mr = primaryMr;
            const double xL = mr.bboxSheet[0], xR = mr.bboxSheet[2];
            const double yT = mr.bboxSheet[1], yB = mr.bboxSheet[3];
            pouchFlapsArray.push_back({
                {"name", ci.name},
                {"view", mr.viewName},
                {"owner", ci.raw.value("owner", std::string("body"))},
                {"joint", ci.raw.value("joint", std::string("Spine1"))},
                {"top", {{round2(xL), round2(yT)}, {round2(xR), round2(yT)}}},
                {"bottom", {{round2(xL + 1.2), round2(yB - 1.5)}, {round2(xR - 1.2), round2(yB - 1.5)}}},
                {"rounding_px", 2.5},
                {"free_edge_lift_mm", std::max(5.2, preset.primaryMm)},
                {"thickness_mm", std::max(2.6, preset.secondaryMm)},
            });
            if (mr.viewName == "front") foregroundCheckParts.push_back(ci.name);
            continue;
        }

        if (ci.kind == "torso_strap" || ci.kind == "leather_strap" || ci.kind == "carrier_belt") {
            const auto& mr = primaryMr;
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            int cnt = 0;
            for (int y = 0; y < mr.h; ++y)
                for (int x = 0; x < mr.w; ++x)
                    if (mr.localMask[size_t(y) * size_t(mr.w) + size_t(x)]) {
                        sx += x + 0.5; sy += y + 0.5;
                        sxx += (x + 0.5) * (x + 0.5); syy += (y + 0.5) * (y + 0.5); sxy += (x + 0.5) * (y + 0.5);
                        ++cnt;
                    }
            if (cnt < 8) continue;
            const double cx = sx / cnt, cy = sy / cnt;
            const double cxx = sxx / cnt - cx * cx, cyy = syy / cnt - cy * cy, cxy = sxy / cnt - cx * cy;
            const double disc = std::sqrt(std::max(0.0, 0.25 * (cxx - cyy) * (cxx - cyy) + cxy * cxy));
            const double lam1 = 0.5 * (cxx + cyy) + disc;
            double ax = cxy, ay = lam1 - cxx;
            if (std::hypot(ax, ay) < 1e-6) { ax = cxx >= cyy ? 1.0 : 0.0; ay = cxx >= cyy ? 0.0 : 1.0; }
            else { const double al = std::hypot(ax, ay); ax /= al; ay /= al; }
            if (ax < 0.0) { ax = -ax; ay = -ay; }

            double uMin = 1e9, uMax = -1e9;
            for (int y = 0; y < mr.h; ++y)
                for (int x = 0; x < mr.w; ++x)
                    if (mr.localMask[size_t(y) * size_t(mr.w) + size_t(x)]) {
                        const double u = (x + 0.5 - cx) * ax + (y + 0.5 - cy) * ay;
                        uMin = std::min(uMin, u);
                        uMax = std::max(uMax, u);
                    }
            const int nRails = 10;
            J rails = J::array();
            J carrierTrace = J::array();
            const double nx = -ay, ny = ax;
            for (int k = 0; k <= nRails; ++k) {
                const double u = uMin + (uMax - uMin) * (0.03 + 0.94 * double(k) / nRails);
                double vLo = 1e9, vHi = -1e9;
                for (double v = -45.0; v <= 45.0; v += 0.5) {
                    const int px = int(std::lround(cx + u * ax + v * nx));
                    const int py = int(std::lround(cy + u * ay + v * ny));
                    if (px >= 0 && py >= 0 && px < mr.w && py < mr.h && mr.localMask[size_t(py) * size_t(mr.w) + size_t(px)]) {
                        vLo = std::min(vLo, v);
                        vHi = std::max(vHi, v);
                    }
                }
                if (vLo > vHi) { vLo = -5.0; vHi = 5.0; }
                const XY p0 = {mr.cropX + cx + u * ax + vLo * nx, mr.cropY + cy + u * ay + vLo * ny};
                const XY p1 = {mr.cropX + cx + u * ax + vHi * nx, mr.cropY + cy + u * ay + vHi * ny};
                rails.push_back({{round2(p0[0]), round2(p0[1])}, {round2(p1[0]), round2(p1[1])}});
                carrierTrace.push_back({round2(0.5 * (p0[0] + p1[0])), round2(std::min(p0[1], p1[1])), round2(std::max(p0[1], p1[1]))});
            }

            const std::string explicitOwnerBelt = ci.raw.value("owner_belt", std::string());
            if (ci.kind != "carrier_belt" || explicitOwnerBelt.empty()) {
                const std::string baseStrapName = ci.kind == "carrier_belt" ? (ci.name + "_base") : ci.name;
                J strapDef = {
                    {"name", baseStrapName},
                    {"view", mr.viewName},
                    {"supports", {"body"}},
                    {"support", "body"},
                    {"thickness_mm", preset.primaryMm},
                    {"embed_mm", preset.secondaryMm},
                    {"torso_strap", ci.kind == "torso_strap"},
                    {"kind", ci.kind == "torso_strap" ? "torso_strap" : "prop"},
                    {"rails", rails},
                };
                if (ci.kind != "torso_strap" && ci.raw.contains("joint"))
                    strapDef["rigid_joint"] = ci.raw.at("joint");
                strapsArray.push_back(std::move(strapDef));
            }

            if (ci.kind == "carrier_belt") {
                std::sort(carrierTrace.begin(), carrierTrace.end(), [](const J& a, const J& b) { return a[0].get<double>() < b[0].get<double>(); });
                J cleanTrace = J::array();
                for (const auto& row : carrierTrace)
                    if (cleanTrace.empty() || row[0].get<double>() > cleanTrace.back()[0].get<double>() + 1.0)
                        cleanTrace.push_back(row);
                if (cleanTrace.size() >= 2) {
                    J cf = {
                        {"view", mr.viewName},
                        {"support", "body"},
                        {"owner", explicitOwnerBelt.empty() ? (ci.name + "_base") : explicitOwnerBelt},
                        {"face", ci.name},
                        {"binding", ci.raw.value("joint", std::string("Spine1"))},
                        {"face_lift_mm", preset.primaryMm},
                        {"lower_lip_gap_mm", preset.secondaryMm},
                        {"trace", cleanTrace},
                    };
                    if (ci.raw.contains("crossing_strap")) cf["diagonal"] = ci.raw.at("crossing_strap");
                    carrierFacesArray.push_back(std::move(cf));
                    foregroundCheckParts.push_back(ci.name);
                }
            } else {
                foregroundCheckParts.push_back(ci.name);
            }
            continue;
        }

        if (ci.kind == "buckle_hardware") {
            const auto& mr = primaryMr;
            const double cx = 0.5 * (mr.bboxSheet[0] + mr.bboxSheet[2]);
            const double cy = 0.5 * (mr.bboxSheet[1] + mr.bboxSheet[3]);
            const double hu = std::max(4.0, 0.5 * (mr.bboxSheet[2] - mr.bboxSheet[0]));
            const double hv = std::max(4.0, 0.5 * (mr.bboxSheet[3] - mr.bboxSheet[1]));
            const double barHalfPx = round2(std::clamp(0.26 * std::min(hu, hv), 1.6, 4.5));
            std::vector<std::string> bSupports = {ci.raw.value("support", std::string("body"))};
            for (const auto& other : items) {
                if (other.kind == "torso_strap" || other.kind == "leather_strap" ||
                    (other.kind == "carrier_belt" && other.raw.value("owner_belt", std::string()).empty())) {
                    const std::string sn = other.kind == "carrier_belt" ? (other.name + "_base") : other.name;
                    if (std::find(bSupports.begin(), bSupports.end(), sn) == bSupports.end()) bSupports.push_back(sn);
                }
            }
            bucklesArray.push_back({
                {"name", ci.name},
                {"view", mr.viewName},
                {"supports", bSupports},
                {"support", bSupports.front()},
                {"center_px", {round2(cx), round2(cy)}},
                {"axis", ci.raw.value("axis", std::array<double, 2>{1.0, 0.0})},
                {"half_u_px", round2(hu)},
                {"half_v_px", round2(hv)},
                {"bar_half_px", barHalfPx},
                {"half_width_px", barHalfPx},
                {"seat_mm", preset.primaryMm},
                {"half_depth_mm", preset.secondaryMm},
                {"prongs", ci.raw.value("prongs", 1)},
                {"visibility", ci.raw.value("visibility", 0)},
                {"rigid_joint", ci.raw.value("joint", std::string("Spine1"))},
            });
            foregroundCheckParts.push_back(ci.name);
            continue;
        }

        if (ci.kind == "hood_opening") {
            const auto& mr = primaryMr;
            J guardPoly = J::array();
            for (const auto& other : items) {
                if (other.materialClass != "skin" && other.kind != "facial_marking") continue;
                const auto it = other.viewRegions.find(mr.viewName);
                if (it == other.viewRegions.end()) continue;
                const double ocx = 0.5 * (it->second.bboxSheet[0] + it->second.bboxSheet[2]);
                const double ocy = 0.5 * (it->second.bboxSheet[1] + it->second.bboxSheet[3]);
                if (ocx >= mr.bboxSheet[0] && ocx <= mr.bboxSheet[2] && ocy >= mr.bboxSheet[1] && ocy <= mr.bboxSheet[3]) {
                    guardPoly = it->second.outlineSheet;
                    break;
                }
            }
            if (guardPoly.empty()) {
                const double x0 = mr.bboxSheet[0] + 0.25 * (mr.bboxSheet[2] - mr.bboxSheet[0]);
                const double x1 = mr.bboxSheet[2] - 0.25 * (mr.bboxSheet[2] - mr.bboxSheet[0]);
                const double y0 = mr.bboxSheet[1] + 0.25 * (mr.bboxSheet[3] - mr.bboxSheet[1]);
                const double y1 = mr.bboxSheet[3] - 0.18 * (mr.bboxSheet[3] - mr.bboxSheet[1]);
                guardPoly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
            }
            hoodOpeningsArray.push_back({
                {"mesh", "body"},
                {"view", mr.viewName},
                {"opening", mr.outlineSheet},
                {"guard", guardPoly},
                {"lip_mm", std::max(4.8, preset.primaryMm)},
                {"underhang_mm", std::max(18.0, preset.secondaryMm)},
            });
            continue;
        }

        if (ci.kind == "limb_wrap" && frontView && hasCoarseHull) {
            const auto& mr = ci.viewRegions.count("front") ? ci.viewRegions.at("front") : primaryMr;
            const double cxM = ((0.5 * (mr.bboxSheet[0] + mr.bboxSheet[2]) - frontView->cropX) - frontView->camera.originX) / frontView->camera.pixelsPerMeter;
            const int xSign = cxM >= 0.0 ? 1 : -1;
            const double rTop = mr.bboxSheet[1] - frontView->cropY;
            const double rBot = mr.bboxSheet[3] - frontView->cropY;
            J sections = J::array();
            for (int k = 0; k <= 3; ++k) {
                const double row = rTop + (rBot - rTop) * double(k) / 3.0;
                const double wy = (frontView->camera.originY - row) / frontView->camera.pixelsPerMeter;
                double xLo = 1e9, xHi = -1e9, zLo = 1e9, zHi = -1e9;
                for (const Vec3& q : coarseScene.positions) {
                    if (std::abs(q.y - wy) > 0.025 || q.x * xSign < -0.01) continue;
                    xLo = std::min(xLo, q.x); xHi = std::max(xHi, q.x);
                    zLo = std::min(zLo, q.z); zHi = std::max(zHi, q.z);
                }
                if (xLo > xHi) { xLo = cxM - 0.045; xHi = cxM + 0.045; zLo = -0.045; zHi = 0.045; }
                sections.push_back({round2(frontView->cropY + row),
                                    round3(0.5 * (xLo + xHi)),
                                    round3(0.5 * (zLo + zHi)),
                                    round3(std::max(0.018, 0.5 * (xHi - xLo))),
                                    round3(std::max(0.018, 0.5 * (zHi - zLo)))});
            }
            const int nBands = std::clamp(int(std::lround((rBot - rTop) / 18.0)), 2, 6);
            J returns = J::array();
            for (int b = 1; b <= nBands; ++b) {
                const double rRow = frontView->cropY + rTop + (rBot - rTop) * double(b) / (nBands + 1);
                returns.push_back({{"source_rows", {round2(rRow), round2(rRow + 1.5), round2(rRow), round2(rRow - 1.5)}},
                                   {"lip_mm", preset.primaryMm},
                                   {"recess_mm", preset.secondaryMm},
                                   {"width_px", 3.6}});
            }
            limbWrapsLimbs.push_back({{"x_sign", xSign}, {"sections", sections}, {"returns", returns}});
            continue;
        }

        if (ci.kind == "inclined_weapon" && rearView) {
            const auto& mr = ci.viewRegions.count("rear") ? ci.viewRegions.at("rear") : primaryMr;
            const int y0 = std::max(0, int(std::floor(mr.bboxSheet[1] - mr.cropY)));
            const int y1 = std::min(mr.h - 1, int(std::ceil(mr.bboxSheet[3] - mr.cropY)));
            std::vector<std::array<double, 4>> rings;
            const int stepY = std::max(2, (y1 - y0) / 14);
            double xWorldAcc = 0.0;
            for (int y = y0; y <= y1; y += stepY) {
                int xLo = mr.w, xHi = -1;
                for (int x = 0; x < mr.w; ++x)
                    if (mr.localMask[size_t(y) * size_t(mr.w) + size_t(x)]) {
                        xLo = std::min(xLo, x);
                        xHi = std::max(xHi, x);
                    }
                if (xLo > xHi) continue;
                const double hwPx = std::max(2.5, 0.5 * double(xHi - xLo + 1));
                const double hdMm = std::max(5.5, (hwPx / rearView->camera.pixelsPerMeter) * 1000.0 * 0.90);
                const double cxSheet = mr.cropX + 0.5 * (xLo + xHi + 1);
                xWorldAcc += (rearView->camera.originX + rearView->cropX - cxSheet) / rearView->camera.pixelsPerMeter;
                rings.push_back({round2(mr.cropY + y + 0.5), round2(cxSheet), round2(hwPx), round2(hdMm)});
            }
            if (rings.size() >= 2) {
                J rawBands = J::array();
                for (const auto& other : items) {
                    if (other.kind != "retainer_loop" || !other.viewRegions.count("rear")) continue;
                    rawBands.push_back({{"name", other.name},
                                        {"joint", other.raw.value("joint", std::string("Spine1"))},
                                        {"outline_px", other.viewRegions.at("rear").outlineSheet}});
                }
                std::array<double, 2> axisZ = {-0.26, -0.20};
                const std::string wStyle = ci.raw.value("weapon_style", ci.matPreset.paintMaterial == "wood" ? "cylindrical_wood" : "bladed_sheath");
                const double hdCapMm = (wStyle == "bladed_sheath") ? 13.5 : 16.5;
                for (auto& rg : rings) rg[3] = round2(std::clamp(rg[3], 5.5, hdCapMm));
                if (hasCoarseHull) {
                    const J solved = solveHullTangentBackCarry(coarseScene, rearView->camera, rearView->cropX, rearView->cropY,
                                                               rings, rawBands,
                                                               profView ? &profView->camera : nullptr,
                                                               profView ? profView->cropX : 0, profView ? profView->cropY : 0,
                                                               J::object(), 5.5);
                    axisZ = solved.at("axis_rear_z_m").get<std::array<double, 2>>();
                    if (carriedBands.empty()) carriedBands = solved.at("bands");
                }
                pendingWeapons.push_back({ci.name, wStyle, ci.raw.value("joint", std::string("Spine1")),
                                          std::move(rings), axisZ, xWorldAcc / double(rings.size()), ci.raw});
            }
            continue;
        }
    }

    // Stagger side-by-side rear weapons past each other's full Z thickness so BOTH silhouettes are clearly exposed in `profile` as well as `rear`!
    if (pendingWeapons.size() >= 2 && profView) {
        const double profSignX = profView->camera.towardCamera.x >= 0.0 ? 1.0 : -1.0;
        std::sort(pendingWeapons.begin(), pendingWeapons.end(), [&](const PendingWeapon& a, const PendingWeapon& b) {
            return (a.meanWorldX * profSignX) > (b.meanWorldX * profSignX); // index 0 = closer to profile camera
        });
        double prevRearZTop = pendingWeapons[0].axisZ[0] - pendingWeapons[0].rings.front()[3] * 0.001;
        double prevRearZBot = pendingWeapons[0].axisZ[1] - pendingWeapons[0].rings.back()[3] * 0.001;
        for (size_t wi = 1; wi < pendingWeapons.size(); ++wi) {
            const double hdTopM = pendingWeapons[wi].rings.front()[3] * 0.001;
            const double hdBotM = pendingWeapons[wi].rings.back()[3] * 0.001;
            pendingWeapons[wi].axisZ[0] = std::min(pendingWeapons[wi].axisZ[0], prevRearZTop - hdTopM - 0.005);
            pendingWeapons[wi].axisZ[1] = std::min(pendingWeapons[wi].axisZ[1], prevRearZBot - hdBotM - 0.005);
            prevRearZTop = pendingWeapons[wi].axisZ[0] - hdTopM;
            prevRearZBot = pendingWeapons[wi].axisZ[1] - hdBotM;
        }
    }
    for (const auto& pw : pendingWeapons) {
        J entry = {
            {"name", pw.name},
            {"kind", pw.style},
            {"joint", pw.joint},
            {"axis_rear_z_m", {round3(pw.axisZ[0]), round3(pw.axisZ[1])}},
            {"rings", pw.rings},
        };
        if (pw.raw.contains("grip_wrap")) entry["grip_wrap"] = pw.raw["grip_wrap"];
        if (pw.raw.contains("metal_spans_px")) entry["metal_spans_px"] = pw.raw["metal_spans_px"];
        carriedItems.push_back(std::move(entry));
    }

    J plan = {
        {"schema", "forge.character-plan/1"},
        {"compiled_from", "forge.character-proposal/1"},
        {"looked_at_every_view", true},
        {"pose", pose},
        {"parts", parts},
        {"kept_clear", keptClear},
        {"one_side_only", labelsDoc.value("one_side_only", J::array())},
        {"unseen", labelsDoc.value("unseen", J::array())},
    };

    if (hasBodySections) plan["body_sections"] = proposal.at("body_sections");
    if (labelsDoc.contains("attachment_bands") && !labelsDoc["attachment_bands"].empty())
        plan["attachment_bands"] = labelsDoc["attachment_bands"];
    if (labelsDoc.contains("close_up_expectations") && !labelsDoc["close_up_expectations"].empty())
        plan["close_up_expectations"] = labelsDoc["close_up_expectations"];

    if (!materialRegions.empty()) plan["material_regions"] = materialRegions;
    if (!surfaceCalibRegions.empty()) {
        plan["surface_calibration"] = J::array({
            {{"zero_unclaimed_metal", !bodyHasMetal}, {"regions", surfaceCalibRegions}},
            {{"mode", "combined_owner_refit"}, {"regions", surfaceCalibRegions}},
        });
    }
    if (!scuteViewsMap.empty()) {
        J svArr = J::array();
        for (auto it = scuteViewsMap.begin(); it != scuteViewsMap.end(); ++it) svArr.push_back(it.value());
        plan["scute_relief"] = {{"mesh", "body"}, {"views", svArr}};
    }
    if (!strapsArray.empty() || !bucklesArray.empty()) {
        plan["layered_straps"] = {{"straps", strapsArray}, {"buckles", bucklesArray}};
    }
    if (!pouchFlapsArray.empty()) {
        plan["pouch_flaps"] = {{"parts", pouchFlapsArray}};
    }
    if (!hoodOpeningsArray.empty()) {
        plan["hood_openings"] = hoodOpeningsArray;
    }
    if (labelsDoc.contains("limb_wraps") && !labelsDoc["limb_wraps"].empty()) {
        plan["limb_wraps"] = labelsDoc["limb_wraps"];
    } else if (!limbWrapsLimbs.empty()) {
        plan["limb_wraps"] = {{"mesh", "body"},
                              {"view", "front"},
                              {"owner_joint_substrings", {"ForeArm", "Hand", "LeftArm", "RightArm"}},
                              {"owner_joint_exclude_substrings", {"Spine", "Hips", "Head", "Neck"}},
                              {"limbs", limbWrapsLimbs}};
    }
    if (labelsDoc.contains("conforming_folds") && !labelsDoc["conforming_folds"].empty()) {
        plan["conforming_folds"] = labelsDoc["conforming_folds"];
    }
    if (!carriedItems.empty()) {
        plan["carried_assemblies"] = {{"body", "body"}, {"items", carriedItems}, {"bands", carriedBands}};
        if (!useProposalInventory) {
            J vChecks = J::array();
            const J reqViews = profView ? J::array({"rear", "profile"}) : J::array({"rear"});
            for (const auto& it : carriedItems)
                vChecks.push_back({{"name", it.at("name")}, {"views", reqViews}, {"min_visible_pixels", 20}});
            plan["visibility_checks"] = {{"parts", vChecks}, {"max_mount_gap_mm", 3.5}};
        }
    }
    if (useProposalInventory && proposal.contains("expected_inventory") &&
        !proposal["expected_inventory"].value("parts", J::array()).empty()) {
        plan["visibility_checks"] = {
            {"parts", proposal["expected_inventory"]["parts"]},
            {"mounts", proposal["expected_inventory"].value("mounts", J::array())},
            {"max_mount_gap_mm", proposal["expected_inventory"].value("max_mount_gap_mm", 3.5)},
        };
    }
    if (!carrierFacesArray.empty()) {
        plan["carrier_faces"] = carrierFacesArray;
    }
    if (!plateFacetPlates.empty()) {
        const auto pfPreset = equipmentReliefPreset("armor_plate", heightM, 0.55, reliefScale);
        plan["plate_facets"] = {
            {"mesh", "body"},
            {"view", plateFacetView},
            {"strength", round3(pfPreset.scaleFactor)},
            {"plates", plateFacetPlates},
            {"occluders", occluderPolysAbove(plateFacetPartName, plateFacetView)},
        };
    }
    if (!protectFacialPolys.empty()) {
        plan["projection_seam_repairs"] = {{"protect_polygons", protectFacialPolys}};
    }
    if (layerOrder.size() >= 2 || !foregroundCheckParts.empty()) {
        plan["overlap_checks"] = {{"view", "front"},
                                  {"order_back_to_front", layerOrder.size() >= 2 ? J(layerOrder) : J::array({"body"})},
                                  {"foreground_parts", foregroundCheckParts}};
    }
    plan["light_checks"] = {{"metallic_parts", metallicPartNames}};

    if (!outPlanPath.empty()) {
        fs::create_directories(fs::path(outPlanPath).parent_path());
        std::ofstream of(outPlanPath);
        of << plan.dump(2) << "\n";
    }
    return plan;
}

// ---------------------------------------------------------------------------
// 9. End-to-End Blind Automatic Planner (`autoPlanCharacterFromSheet`)
// ---------------------------------------------------------------------------

nlohmann::json autoPlanCharacterFromSheet(const std::string& sheetPath, const SheetViewsOptions& viewsOpts,
                                          const std::string& outDir, const std::string& outPlanPath,
                                          const ProposePlanOptions& opts) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::absolute(outDir);
    (void)proposeCharacterPlan(sheetPath, viewsOpts, dir.string(), opts);
    std::ifstream lf(dir / "labels-template.json");
    if (!lf) throw std::runtime_error("autoPlanCharacterFromSheet: missing generated labels-template.json");
    const J labelsDoc = J::parse(lf);
    const std::string targetPlan = outPlanPath.empty() ? (dir / "plan.json").string() : outPlanPath;
    return compileCharacterPlan(dir.string(), labelsDoc, targetPlan);
}

} // namespace forge
