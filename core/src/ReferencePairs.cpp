#include "forge/ReferencePairs.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace forge {
namespace {
using RGB = std::array<float, 3>;
using Field = std::vector<RGB>;

float squared(const RGB& a, const RGB& b) {
    float s = 0;
    for (int c = 0; c < 3; ++c)
        s += (a[c] - b[c]) * (a[c] - b[c]);
    return s;
}

// Diffuse small variations within a material while retaining its high-contrast borders.
void diffuse(Field& f, Field& scratch, int w, int h) {
    for (int pass = 0; pass < 3; ++pass) {
        for (int y = 1; y < h - 1; ++y)
            for (int x = 1; x < w - 1; ++x) {
                const auto i = y * w + x;
                RGB sum = f[i];
                float weights = 1;
                for (int d : {-1, 1, -w, w}) {
                    float weight = 1.f / (1.f + squared(f[i], f[i + d]) / 360.f);
                    weights += weight;
                    for (int c = 0; c < 3; ++c)
                        sum[c] += weight * f[i + d][c];
                }
                for (int c = 0; c < 3; ++c)
                    scratch[i][c] = sum[c] / weights;
            }
        f.swap(scratch);
    }
}

struct Gradient {
    float strength, x, y;
};

// The principal direction of the color gradient also sees edges of equal luminance.
Gradient gradient(const Field& f, int i, int w, int stride) {
    float xx = 0, yy = 0, xy = 0;
    for (int c = 0; c < 3; ++c) {
        float x = f[i + stride][c] - f[i - stride][c];
        float y = f[i + w * stride][c] - f[i - w * stride][c];
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    const float largest = .5f * (xx + yy + std::hypot(xx - yy, 2 * xy));
    float dx = xx >= yy ? largest - yy : xy;
    float dy = xx >= yy ? xy : largest - xx;
    const float norm = std::hypot(dx, dy);
    return {std::sqrt(largest / 3.f), norm > 0 ? dx / norm : 1, norm > 0 ? dy / norm : 0};
}

void traceTile(const std::vector<uint8_t>& rgb, int width, int height, int left, int top, int tw,
               int th, std::vector<uint8_t>& out) {
    constexpr int halo = 14;
    const int w = tw + 2 * halo, h = th + 2 * halo;
    Field f(w * h);
    for (int y = 0; y < h; ++y) {
        const int sy = std::clamp(top + y - halo, 0, height - 1);
        for (int x = 0; x < w; ++x) {
            const int sx = std::clamp(left + x - halo, 0, width - 1);
            const size_t p = (size_t(sy) * width + sx) * 3;
            f[y * w + x] = {float(rgb[p]), float(rgb[p + 1]), float(rgb[p + 2])};
        }
    }
    Field scratch = f;
    diffuse(f, scratch, w, h);
    std::vector<Gradient> g(w * h);
    for (int y = 3; y < h - 3; ++y)
        for (int x = 3; x < w - 3; ++x) {
            const int i = y * w + x;
            g[i] = gradient(f, i, w, 1);
            const auto wide = gradient(f, i, w, 3);
            const float alignment = std::abs(wide.x * g[i].x + wide.y * g[i].y);
            // A narrow drawn seam can be useful without a strong large-scale gradient.
            const float persistent = std::min(g[i].strength, wide.strength * alignment);
            g[i].strength = .30f * g[i].strength + .70f * persistent;
        }
    std::vector<uint8_t> ridge(w * h);
    std::vector<int> queue;
    for (int y = 4; y < h - 4; ++y)
        for (int x = 4; x < w - 4; ++x) {
            int i = y * w + x;
            const auto e = g[i];
            if (e.strength < 8)
                continue;
            const float ax = std::abs(e.x), ay = std::abs(e.y);
            const int sx = e.x >= 0 ? 1 : -1, sy = e.y >= 0 ? w : -w;
            const bool horizontal = ax >= ay;
            const int major = horizontal ? sx : sy, minor = horizontal ? sy : sx;
            const float t = horizontal ? ay / ax : ax / ay;
            const float before = std::lerp(g[i - major].strength, g[i - major - minor].strength, t);
            const float after = std::lerp(g[i + major].strength, g[i + major + minor].strength, t);
            if (e.strength <= before || e.strength < after)
                continue;
            ridge[i] = 1;
            if (e.strength >= 19) {
                queue.push_back(i);
                ridge[i] = 2;
            }
        }
    for (size_t k = 0; k < queue.size(); ++k) {
        const int i = queue[k];
        for (int d : {-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1})
            if (ridge[i + d] == 1) {
                ridge[i + d] = 2;
                queue.push_back(i + d);
            }
    }
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x) {
            const int i = (y + halo) * w + x + halo;
            if (ridge[i] != 2)
                continue;
            out[size_t(top + y) * width + left + x] =
                uint8_t(std::clamp(55.f + 32.f * std::sqrt(g[i].strength - 8.f), 0.f, 255.f));
        }
}
} // namespace

std::vector<uint8_t> referenceLineInk(const std::vector<uint8_t>& rgb, int width, int height) {
    if (width < 1 || height < 1 || uint64_t(width) * height > SIZE_MAX / 3 ||
        rgb.size() != size_t(width) * height * 3)
        throw std::invalid_argument("expected tightly packed RGB8 source pixels");
    std::vector<uint8_t> out(size_t(width) * height);
    constexpr int tile = 256;
    for (int y = 0; y < height; y += tile)
        for (int x = 0; x < width; x += tile)
            traceTile(rgb, width, height, x, y, std::min(tile, width - x),
                      std::min(tile, height - y), out);
    return out;
}
} // namespace forge
