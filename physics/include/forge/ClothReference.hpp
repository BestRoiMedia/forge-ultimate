#pragma once
#include "forge/Core.hpp"
#include <nlohmann/json_fwd.hpp>

namespace forge {
// Applies a version-1 reference guide to the named garment's local mesh.
// A fit preserves all vertex and triangle indices. A cut subtracts a finite
// polygonal prism from an oriented closed shell, marking the new wall
// faces with material "cloth_cut_edge". Input geometry is never mutated.
Mesh applyClothReference(const Mesh& input, const nlohmann::json& guide,
                         const Mesh* collider = nullptr,
                         nlohmann::json* clearanceReports = nullptr);
// Measures the visible directional mesh boundary in calibrated source-image pixels.
nlohmann::json checkClothReference(const Mesh& garment, const Mesh& occluders,
                                   const nlohmann::json& guide);
} // namespace forge
