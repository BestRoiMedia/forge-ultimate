#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>

namespace forge {
// Estimate relative depth with a local Depth Anything V2 Small Core ML model on macOS.
// The unsigned 16-bit PNG shares its upright source image's crop and resolution.
nlohmann::json generateReferenceDepth(const std::string& sourceImage, const std::string& outPNG,
                                      const std::string& modelPath = {});
} // namespace forge
