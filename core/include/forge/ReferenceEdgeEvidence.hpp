#pragma once
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace forge {
struct ReferenceDataPass {
    int width, height, components, bits;
    std::vector<uint16_t> values;
    std::vector<uint8_t> valid; // Empty if the whole image is valid.
};

// File reader is implemented with native ImageIO on macOS. The data stays in integer code space.
ReferenceDataPass loadReferenceDataPNG(const std::string& path, int width, int height,
                                       bool normals);
nlohmann::json measureReferenceEdgePass(const ReferenceDataPass& data,
                                        const nlohmann::json& specification,
                                        const nlohmann::json& guidePoints);
} // namespace forge
