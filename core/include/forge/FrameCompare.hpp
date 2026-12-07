#pragma once
#include <nlohmann/json.hpp>

namespace forge {
// Compare decoded, equally sized PNG captures in top-left pixel coordinates.
nlohmann::json compareFrames(const nlohmann::json& request);
} // namespace forge
