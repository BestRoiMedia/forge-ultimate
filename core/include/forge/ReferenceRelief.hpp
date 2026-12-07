#pragma once

#include "forge/Core.hpp"
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

// Automatically discover interior closed cells (stone masonry blocks, carapace scutes, timber
// panels) and open fold/seam creases from a reference RGB or decomposed clay+lines image, emitting
// an editable reference-relief guide JSON.
nlohmann::json discoverReferenceReliefGuide(const std::string& imagePath,
                                            const nlohmann::json& cameraOrBounds,
                                            const nlohmann::json& options = {});

// Generate parametric architectural or organic contour guides mapped onto a mesh's orthographic
// bounds in `view` ("front", "back", "left", "right", "top", "bottom"):
// patterns: "running_bond", "ashlar_courses", "coffered_grid", "shoji_frame", "fluted_band",
//           "ogee_cornice", "roof_tiles".
nlohmann::json generateProceduralReliefGuide(const Mesh& targetMesh, const nlohmann::json& params);

// Apply 3D cross-sectional contour relief (scute_plate, armor_plate, ashlar_masonry, chamfer_panel,
// lap_course, quilted_pad, cloth_fold, ogee_molding, cove_flute, v_carve, leather_welt,
// seam_channel) directly to an in-memory Mesh, with tiled-plate Voronoi partitioning, adaptive
// flat-wall corridor subdivision, and foreground/backing clearance masks.
Mesh applyReferenceReliefMesh(const Mesh& input, const nlohmann::json& guide,
                              const std::string& baseDir = "",
                              const Mesh* foregroundOccluders = nullptr,
                              const Mesh* backingCollider = nullptr,
                              nlohmann::json* outDiagnostics = nullptr);

// Declarative .forge operator entry point for `contour_relief(node, ...)` / `surface_relief(...)`.
Mesh applyDeclarativeContourRelief(const Mesh& input, const nlohmann::json& nodeParams,
                                   const std::string& recipeDir = "",
                                   const Mesh* collider = nullptr,
                                   nlohmann::json* outDiagnostics = nullptr);

// Measure orthographic camera-axis chord recess (mm) across a ray grid.
nlohmann::json measureOrthographicSeamRecess(const Mesh& sceneMesh, const nlohmann::json& probe);

// Edit a named mesh — or `--mesh auto` ("auto" / "*") across all visible scene surfaces — inside a
// self-contained GLB using calibrated 2D reference contours + cross-sectional profiles.
nlohmann::json applyReferenceReliefGLB(const std::string& inputGLB, const std::string& meshName,
                                       const nlohmann::json& guide, const std::string& outputGLB,
                                       const std::string& baseDir = "",
                                       const std::string& integrityContract = "",
                                       const std::string& outReportPath = "");

} // namespace forge
