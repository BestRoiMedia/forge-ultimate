#pragma once
#include <nlohmann/json_fwd.hpp>

namespace forge {
// Compile reviewed, image-space marks to per-part work and calibrated surface tests.
// No asset files or models are needed to inspect a board.
nlohmann::json compileReferenceMarkup(const nlohmann::json& board);
} // namespace forge
