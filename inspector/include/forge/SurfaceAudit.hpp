#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {
// Audit the active GLB scene in its default pose. Invalid inputs throw.
nlohmann::json auditSurface(const std::string& assetPath, const std::string& contractPath = {});
} // namespace forge
