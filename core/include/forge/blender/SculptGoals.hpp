#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 2 Card 1: Declarative Sculpt Goal Operators (10 ops) & Sheet-Driven Detail Sculpting.
// References:
//   - Botsch & Sorkine (2008) On Linear Variational Surface Deformation Methods
//   - de Goes & James (2017) Regularized Kelvinlets: Sculpting Brushes based on Fundamental Solutions of Elasticity (ACM TOG)
//   - Rusinkiewicz (2004) Estimating Curvatures and Their Derivatives on Triangle Meshes (cavity masking)
namespace forge::blender {

struct SculptGoalOptions {
    // op in {"raise", "lower", "crease", "inflate", "deflate",
    //        "flatten", "pinch", "smooth", "move", "boundary_bend", "trim", "mask_from"}
    std::string op{"raise"};
    std::string region;
    // Optional 3D polyline (`[[x,y,z], ...]`) or 2D sheet line (`view` + `line_px` in `viewsDoc`)
    std::vector<Vec3> along3D;
    std::string view;
    std::vector<std::array<double, 2>> linePx;     // for `along` in 2D view space
    std::vector<std::array<double, 2>> outlinePx;  // for `trim` lasso/box in 2D view space

    double targetMm{3.5};
    double falloffMm{8.0};
    double pinchRatio{0.45};
    double bendDeg{25.0};
    Vec3 moveDeltaM{0.0, 0.0, 0.0};
    std::string maskMode{"cavity"}; // for `mask_from`: "cavity", "boundary", "color"
    bool refineEdges{false};
    double refineDetailMm{3.5};
    std::string pictureDir;
};

// Apply one declarative sculpt goal operator to `mesh` (updating `multires_disp` when present).
nlohmann::json applySculptGoal(ForgeMesh& mesh,
                               const SculptGoalOptions& opts,
                               const nlohmann::json& viewsDoc = nlohmann::json::object(),
                               const std::string& viewsBaseDir = "");

struct SheetSculptOptions {
    double targetMm{4.2};
    double falloffMm{4.0};
    double detailMm{2.8};
    double edgeThreshold{0.065};
    std::vector<std::string> meshes; // empty = primary body + soft cloth parts
    std::string pictureDir;
};

// Automatically sculpt missing / painted-only interior drawn lines from calibrated `viewsDoc`
// onto a multi-layer GLB (preserving UVs, textures, materials, skeletons, skin weights, and animations).
nlohmann::json sculptGLBFromSheet(const std::string& inputGlb,
                                  const nlohmann::json& viewsDoc,
                                  const std::string& viewsBaseDir,
                                  const std::string& outputGlb,
                                  const SheetSculptOptions& opts = {});

} // namespace forge::blender
