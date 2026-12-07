#pragma once

#include "forge/Core.hpp"
#include <nlohmann/json_fwd.hpp>

namespace forge {
struct ClothFrayRoot {
    uint32_t face;
    std::array<double, 3> bary;
    size_t firstVertex, vertexCount, firstIndex, indexCount;
};
// Build closed, tapered fibers whose roots cross the selected surface. Guide paths
// and dimensions are in the garment's local metre frame. The garment is immutable.
Mesh makeClothFray(const Mesh& garment, const nlohmann::json& guide,
                   nlohmann::json* report = nullptr,
                   std::vector<ClothFrayRoot>* bindings = nullptr);
nlohmann::json applyClothFrayGLB(const std::string& input, const std::string& meshName,
                                 const nlohmann::json& guide, const std::string& output,
                                 const std::string& integrityContract = {});
} // namespace forge
