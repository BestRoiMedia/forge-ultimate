#pragma once
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <vector>

namespace forge {
// Look for a global translation between line centers and upright source pixels.
// The returned offset goes from a point on the line image to source evidence.
nlohmann::json auditReferencePairRegistration(const std::vector<uint8_t>& rgb,
                                              const std::vector<uint8_t>& ink,
                                              int width, int height);
}
