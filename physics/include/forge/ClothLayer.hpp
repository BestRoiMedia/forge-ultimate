#pragma once
#include "forge/Core.hpp"
#include <nlohmann/json_fwd.hpp>

namespace forge {
// Interpolates a rectangular net of metre-valued mid-surface guides into a
// thick sheet. The first and second halves of positions are its two faces,
// both row-major. The positive face follows d(along) cross d(across).
Mesh makeClothLayer(const nlohmann::json& guide);
} // namespace forge
