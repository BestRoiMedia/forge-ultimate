#pragma once
#include "forge/Core.hpp"
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

// Separates a fused skirt/tunic-pelvis block on a body mesh into an excised upper/lower body
// plus watertight bloused trouser thigh solids and a pelvic arch saddle. Small detached
// accessory components (such as belt-hung nunchaku or chain links) and explicit preserve_zones
// are left untouched.
Mesh separateOccludedUnderbodyMesh(const Mesh& bodyInput, const nlohmann::json& underbodySpec,
                                   Mesh* outLeftThigh = nullptr, Mesh* outRightThigh = nullptr,
                                   Mesh* outPelvis = nullptr,
                                   nlohmann::json* outDiagnostics = nullptr);

// Builds a single watertight two-sided suspended garment panel (with explicit thickness, real
// underside faces, "cloth_cut_edge" free-hem wall tagging for cloth-fray, rest-vs-curl slit
// profile, belt-pinch flutes, thigh-catch diagonal folds, and optional inline fray strands).
Mesh buildGarmentPanelMesh(const nlohmann::json& panelSpec, const nlohmann::json& viewsSpec,
                           const Mesh* underbodyCollider = nullptr,
                           const std::string& baseDir = "",
                           nlohmann::json* outDiagnostics = nullptr);

// Declarative .forge operator entry point for garment_panels(node, guides: "file.json", ...).
Mesh applyDeclarativeGarmentPanels(const Mesh& baseInput, const nlohmann::json& nodeParams,
                                   const std::string& recipeDir = "",
                                   nlohmann::json* outDiagnostics = nullptr);

// Scene-level GLB garment & underbody builder: separates occluded trousers/pelvis on the target
// body mesh and mounts independent named garment panel meshes into the GLB scene.
nlohmann::json applyReferenceGarmentGLB(const std::string& inputGLB, const nlohmann::json& guide,
                                        const std::string& outputGLB,
                                        const std::string& baseDir = "",
                                        const std::string& integrityContract = "",
                                        const std::string& outReportPath = "");

struct GarmentCheckOptions {
    std::string glbPath;
    std::string beforeGlbPath; // Optional pre-separation GLB for side-by-side shelf comparison
    std::string outVideoPath;
    std::string outStripPath;
    std::string outPosedGlbPath;
    std::string outReportPath;
    std::string liftSide{"left"}; // "left" (+X thigh) or "right" (-X thigh)
    double liftAngleDeg{40.0};
    Vec3 centerM{0.0, 0.74, 0.0};
    double orthoWidthM{0.92};
    int width{720};
    int height{760};
    int frames{72};
    int fps{24};
};

#ifdef __APPLE__
// Renders untextured Metal gray-clay rest parallax (Front + 3/4 turn) and a pinned-belt XPBD
// lifted-knee articulation proof, verifying topological independence, slit parallax, and zero
// thigh penetration.
nlohmann::json renderGarmentArticulationCheck(const GarmentCheckOptions& options);
nlohmann::json renderGarmentArticulationCheckJSON(const nlohmann::json& request);
#endif

} // namespace forge
