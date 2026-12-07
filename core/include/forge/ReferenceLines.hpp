#pragma once
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <vector>

namespace forge {
// RGB8, tightly packed in upright, top-to-bottom row order. Points are measured
// from the image's top-left corner. A proposal still needs semantic review.
nlohmann::json traceReferenceLine(const std::vector<uint8_t>& rgb, int width, int height,
                                  const nlohmann::json& points, bool closed, double radiusPx,
                                  const std::vector<uint8_t>& lineInk = {});
} // namespace forge
