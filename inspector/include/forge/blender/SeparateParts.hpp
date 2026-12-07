#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>

// Separate parts that were built fused into one layer (pouches sunk into a body, buckles on a belt) into layers of
// their own. Faces are connected only across ordinary two-face edges, so non-manifold edges (where parts were fused)
// and touching-only parts come apart. The largest piece stays on the layer; every other piece with at least
// `minAreaShare` of the layer's area becomes a new layer `<layer>.part<N>` (same material, skin and transform);
// smaller crumbs stay with the largest piece. Then remeshing, unwrapping and baking see clean single surfaces.
namespace forge::blender {
nlohmann::json separateParts(ForgeScene& scene, const std::string& layerName, double minAreaShare = 0.002);
} // namespace forge::blender
