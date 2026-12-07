#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>

// Clean-room Phase 0 selection, topology operators, mesh cleanup, and mesh analysis on `ForgeMesh`.
// References: Botsch et al. (2010) Polygon Mesh Processing; Möller (1997) Fast Triangle-Triangle Intersection.
namespace forge::blender {

// Render a before/after or highlighted-region CPU review picture of `mesh` (`highlightPointMask` optional).
void renderForgeMeshReviewPNG(const ForgeMesh& mesh, const std::string& pngPath,
                              const std::vector<uint8_t>& highlightPointMask = {},
                              const std::vector<float>& scalarHeatPoint = {},
                              double yawDeg = 25.0, double pitchDeg = 14.0);

// Select a named region (`spec["name"]`) on `mesh` by box, sphere, view+outline, material, attribute,
// edge_angle, loop, ring, island, shortest_path, mirror, grow, shrink, non_manifold, boundary, or joint_distance.
nlohmann::json selectMeshRegion(ForgeMesh& mesh, const nlohmann::json& spec,
                                const nlohmann::json& gltfJson = nlohmann::json::object(),
                                const nlohmann::json& viewsDoc = nlohmann::json::object(),
                                const std::string& viewsBaseDir = "",
                                const std::string& highlightPngPath = "");

// Topological editing operators on `ForgeMesh`:
// op in {"extrude_faces", "inset", "loop_cut", "bridge", "fill_hole", "grid_fill",
//        "dissolve", "tris_to_quads", "edge_collapse", "knife", "bisect", "symmetrize"}.
nlohmann::json applyMeshTopologyOp(ForgeMesh& mesh, const std::string& op, const nlohmann::json& spec,
                                   const nlohmann::json& viewsDoc = nlohmann::json::object(),
                                   const std::string& viewsBaseDir = "");

struct MeshCleanOptions {
    double weldMm{0.05};
    double degenerateAreaM2{1e-12};
    int minIslandFaces{0};
    int maxHoleEdges{16};
    bool makeNormalsConsistent{true};
    bool repairNonManifold{true};
};

nlohmann::json cleanForgeMesh(ForgeMesh& mesh, const MeshCleanOptions& opts = {},
                              const std::string& beforeAfterDir = "");

struct MeshAnalyzeOptions {
    double thinWallThresholdMm{2.0};
    double sharpAngleDeg{35.0};
    double overhangDeg{45.0};
};

nlohmann::json analyzeForgeMesh(const ForgeMesh& mesh, const MeshAnalyzeOptions& opts = {},
                                const std::string& heatMapDir = "");

} // namespace forge::blender
