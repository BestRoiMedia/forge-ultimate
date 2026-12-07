#pragma once
#include <nlohmann/json_fwd.hpp>

namespace forge {
// Fit each physical landmark from the other cameras and measure its held-out
// reprojection error in the source pixels of the view under test.
nlohmann::json auditReferenceLandmarks(const nlohmann::json& views,
                                       const nlohmann::json& landmarks);
// Signed projected separation along the primary sightline in a near-orthogonal
// witness image. uncertainty_px is a radius for each picked source point.
nlohmann::json measureReferenceLayerSeparation(const nlohmann::json& primaryCamera,
                                               const nlohmann::json& witnessCamera,
                                               const nlohmann::json& evidence);
} // namespace forge
