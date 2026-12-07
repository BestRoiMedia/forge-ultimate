#pragma once
#include "forge/Core.hpp"
#include <nlohmann/json_fwd.hpp>

namespace forge {
// Both meshes must be in the same physical metre frame. Moves only positions.
// Reports nearest-triangle distances at the closest actual vertices to the handles.
Mesh fitClothClearance(const Mesh& cloth, const Mesh& body, const nlohmann::json& operation,
                       nlohmann::json* report = nullptr);
} // namespace forge
