#include "forge/ReferencePairRegistration.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace forge {
nlohmann::json auditReferencePairRegistration(const std::vector<uint8_t>& rgb,
                                              const std::vector<uint8_t>& ink,
                                              int width, int height) {
    const auto pixels = static_cast<size_t>(width) * height;
    if (width < 1 || height < 1 || ink.size() != pixels || rgb.size() != 3 * pixels)
        throw std::invalid_argument("registration expects matching RGB and ink rasters");
    const int radius = std::min({16, width / 6, height / 6});
    nlohmann::json result = {{"status", "insufficient_evidence"}, {"usable", false},
                             {"search_radius_px", radius}, {"sample_count", 0},
                             {"method", "translation search against local source color gradients"}};
    if (radius < 2)
        return result;
    // Bound the search cost independently of the source resolution. Sample the
    // strong ink in scan order at equal intervals, including short fine lines.
    constexpr uint8_t visible = 54;
    const size_t count = std::count_if(ink.begin(), ink.end(),
                                        [](uint8_t alpha) { return alpha >= visible; });
    const size_t stride = std::max<size_t>(1, (count + 3071) / 3072);
    std::vector<std::pair<int, int>> samples;
    size_t ordinal = 0;
    for (size_t i = 0; i < pixels; ++i)
        if (ink[i] >= visible && ordinal++ % stride == 0)
            samples.emplace_back(static_cast<int>(i % width), static_cast<int>(i / width));
    result["sample_count"] = samples.size();
    if (samples.size() < 16)
        return result;

    std::vector<uint8_t> gradient(pixels, 0);
    std::array<uint8_t, 511> response{};
    for (int v = 0; v <= 510; ++v)
        response[v] = static_cast<uint8_t>(std::lround(255. * v / (v + 32.)));
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const size_t i = size_t(y) * width + x;
            int g = 0;
            for (int c = 0; c < 3; ++c) {
                int dx = int(rgb[3 * (i + 1) + c]) - rgb[3 * (i - 1) + c];
                int dy = int(rgb[3 * (i + width) + c]) - rgb[3 * (i - width) + c];
                g = std::max(g, std::abs(dx) + std::abs(dy));
            }
            gradient[i] = response[g];
        }
    }
    auto score = [&](int dx, int dy) {
        size_t sum = 0;
        for (auto [x, y] : samples) {
            x += dx;
            y += dy;
            if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1)
                continue;
            const size_t i = size_t(y) * width + x;
            // Allow a one-pixel spread on an antialiased stroke.
            sum += std::max({gradient[i], gradient[i - 1], gradient[i + 1],
                             gradient[i - width], gradient[i + width]});
        }
        return double(sum) / (255. * samples.size());
    };
    const double origin = score(0, 0);
    int bestX = 0, bestY = 0;
    double best = origin;
    std::vector<double> controls;
    auto evaluate = [&](int dx, int dy) {
        const double s = score(dx, dy);
        if (s > best || (s == best && dx * dx + dy * dy < bestX * bestX + bestY * bestY)) {
            best = s;
            bestX = dx;
            bestY = dy;
        }
        if (std::max(std::abs(dx), std::abs(dy)) >= radius / 2)
            controls.push_back(s);
    };
    for (int dy = -radius; dy <= radius; dy += 2)
        for (int dx = -radius; dx <= radius; dx += 2)
            evaluate(dx, dy);
    int cx = bestX, cy = bestY;
    for (int dy = std::max(-radius, cy - 1); dy <= std::min(radius, cy + 1); ++dy)
        for (int dx = std::max(-radius, cx - 1); dx <= std::min(radius, cx + 1); ++dx)
            evaluate(dx, dy);
    auto mid = controls.begin() + controls.size() / 2;
    std::nth_element(controls.begin(), mid, controls.end());
    result.update(nlohmann::json{{"score_at_origin", origin}, {"best_score", best},
                                 {"typical_offset_score", *mid},
                                 {"best_source_offset_px", {bestX, bestY}}});
    if (best < .20 || best - *mid < .045)
        return result;
    if (std::hypot(bestX, bestY) >= 3 && best - origin > .065) {
        result["status"] = "shift_suspected";
        return result;
    }
    if (origin - *mid >= .045) {
        result["status"] = "supported";
        result["usable"] = true;
    }
    return result;
}
} // namespace forge
