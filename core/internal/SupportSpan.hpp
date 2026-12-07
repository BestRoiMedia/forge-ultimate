#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <nlohmann/json.hpp>

namespace forge {
// A supple sheet bridges the space between support surfaces. Its camera-facing
// depth should not follow a ray down the gap between two adjoining thighs.
inline void spanPanelSupport(std::vector<float>& depth, int width, int height,
                             double pixelsPerMetre, const nlohmann::json& placement) {
    const double spanMetres = placement.value("span_width_mm", 0.0) / 1000.0;
    if (spanMetres <= 0 || pixelsPerMetre <= 0) return;
    const int radius = std::min(width - 1, int(std::ceil(spanMetres * pixelsPerMetre)));
    const double slope = std::max(0.0, placement.value("span_max_slope", 0.35));
    const double fallPerPixel = slope / pixelsPerMetre;
    std::vector<float> row(size_t(width), 0);
    for (int y = 0; y < height; ++y) {
        auto first = depth.begin() + std::ptrdiff_t(y) * width;
        std::copy_n(first, width, row.begin());
        for (int x = 0; x < width; ++x) {
            double level = row[size_t(x)];
            for (int other = std::max(0, x - radius); other <= std::min(width - 1, x + radius); ++other)
                level = std::max(level, row[size_t(other)] - fallPerPixel * std::abs(x - other));
            first[x] = float(level);
        }
    }
}
} // namespace forge
