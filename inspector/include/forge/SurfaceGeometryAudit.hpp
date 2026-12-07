#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {
// The contract uses meters in the GLB's active scene, evaluated in its rest pose.
// Plane coordinates omit the normal axis and keep the remaining axes in XYZ order.
nlohmann::json auditSurfaceGeometry(const std::string& assetPath, const std::string& contractPath);
nlohmann::json auditSurfaceGeometryDocument(const std::string& assetPath, const nlohmann::json& contract,
                                            const std::string& sourceLabel);
} // namespace forge
