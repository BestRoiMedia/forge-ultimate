#pragma once
#include "forge/Core.hpp"
#include <array>
#include <nlohmann/json.hpp>

namespace forge::detail {
struct AuditPart {
    size_t nodeIndex, first, end;
    std::string nodeName, meshName;
};
struct AuditView {
    std::array<double, 2> origin;
    double pixelsPerMeter;
    Vec3 right, up, camera;
};
nlohmann::json surfaceIntegrityCheck(const Mesh& mesh, const std::vector<AuditPart>& parts,
                                     const nlohmann::json& check, const AuditView* view);
} // namespace forge::detail
