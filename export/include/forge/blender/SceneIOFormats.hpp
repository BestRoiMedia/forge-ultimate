#pragma once
#include "forge/Core.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 5 Card 3:
//   - Binary FBX 7500 writer (`exportSceneFBX`) for static & skinned meshes, skeletons (`LimbNode`),
//     `Skin` + `Cluster` deformers, `BindPose`, and `AnimationStack` clips — with built-in `ufbx`
//     round-trip re-read verification of joints, rest poses, skin weights, and animation samples.
//   - Pixar ASCII USD 1.0 writer (`exportSceneUSDA`) with `UsdGeomMesh`, `UsdSkelRoot`, `Skeleton`,
//     `SkelAnimation`, and `UsdPreviewSurface`.
//   - Multi-format mesh importer (`importExternalMeshToGLB`: `.obj`, `.ply`, `.stl`, `.svg`) and
//     W3C / Adobe Illustrator SVG path importer (`importSvgProfileAndExtrude`) converting `<path>`,
//     `<polygon>`, `<rect>`, `<circle>`, `<ellipse>`, and `<g transform>` into 2D profiles and
//     watertight multi-contour extruded 3D solids (preserving interior holes via Manifold CrossSection).
namespace forge::blender {

struct ExportSceneOptions {
    std::string format;          // "fbx" or "usda" / "usd" (auto-detected from output extension if empty)
    double sampleFps{30.0};
    bool exportAnimations{true};
    bool verifyRoundTrip{true};  // re-read exported file and compare joints, weights & clip poses
    std::string pictureDir;
};

nlohmann::json exportSceneFromGLB(const std::string& inputGlb,
                                  const std::string& outputPath,
                                  const ExportSceneOptions& opts = {});

struct ImportMeshOptions {
    double scale{1.0};           // coordinate multiplier (e.g. 0.001 for mm STL -> m)
    bool flipYZ{false};          // convert Z-up CAD STL/OBJ to Y-up
    double svgTargetWidthM{0.40}; // target width in meters when importing SVG (0 = use SVG native px->mm)
    double svgExtrudeDepthM{0.04}; // extrusion thickness when converting SVG directly to 3D mesh/GLB
    double svgToleranceMm{0.5};  // adaptive Bezier/arcchord tolerance in mm
    std::string exportProfileJson; // optional `.profile.json` output path for SVG
    std::string pictureDir;
};

// Parse an Illustrator / W3C `.svg` into 2D contours (`[contour][point][x, y]` in meters) AND
// build a watertight 3D extruded `Mesh` (with interior holes subtracted via Manifold CrossSection).
struct SvgImportResult {
    std::vector<std::vector<std::array<double, 2>>> contours; // outer & hole contours in meters
    std::vector<std::vector<double>> primaryOuterProfile;     // largest outer loop for 1-loop `extrude`
    Mesh extrudedMesh;
    nlohmann::json report;
};

SvgImportResult importSvgProfileAndExtrude(const std::string& svgPath,
                                           const ImportMeshOptions& opts = {});

nlohmann::json importExternalMeshToGLB(const std::string& inputPath,
                                       const std::string& outputGlb,
                                       const ImportMeshOptions& opts = {});

} // namespace forge::blender
