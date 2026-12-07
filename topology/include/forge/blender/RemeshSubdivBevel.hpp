#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>

// Clean-room Phase 1 Shape Quality: Voxel Remesh, Field-Aligned Quad Retopology,
// Catmull-Clark / Loop Smooth Subdivision with Creases & Multires, and Per-Edge Bevel.
// References:
//   - Gibson (1998) Constrained Elastic Surface Nets; Ju et al. (2002) Dual Contouring
//   - Jakob et al. (2015) Instant Field-Aligned Meshes (ACM TOG)
//   - Catmull & Clark (1978); Loop (1987); DeRose et al. (1998) Subdivision Surfaces in Character Animation
//   - Trickey (2014) Mesh Beveling via Corner Offset Profiles & Superellipse Miters
namespace forge::blender {

struct VoxelRemeshOptions {
    double voxelMm{8.0};
    int smoothIterations{2};
    bool projectToSurface{true};
    bool preserveAttributes{true};
};

nlohmann::json voxelRemesh(ForgeMesh& mesh, const VoxelRemeshOptions& opts = {},
                           const std::string& pictureDir = "");

struct QuadRemeshOptions {
    double targetEdgeMm{14.0};
    int targetQuads{0}; // >0 overrides targetEdgeMm from surface area
    int relaxIterations{6};
    bool alignToJoints{true};
    bool preserveAttributes{true};
};

nlohmann::json quadRemesh(ForgeMesh& mesh, const QuadRemeshOptions& opts = {},
                          const nlohmann::json& gltfJson = nlohmann::json::object(),
                          const std::string& pictureDir = "");

struct SubdivideSmoothOptions {
    int levels{1};
    std::string scheme{"catmull-clark"}; // "catmull-clark" or "loop"
    double defaultCrease{0.0};
    std::string creaseRegion;
    double regionCreaseWeight{1.0};
    bool multiresStoreBase{false};
};

nlohmann::json subdivideSmooth(ForgeMesh& mesh, const SubdivideSmoothOptions& opts = {},
                               const std::string& pictureDir = "");

// One Catmull-Clark step with DeRose semi-sharp creases (per-edge `edgeCrease`, updated for the children).
// Layout of the result: original points first (same indices), then one face point per face, then one edge point per
// edge (edge order of `src`); each face of degree n becomes n quads (corner, next edge point, face point, previous
// edge point), in face order. Point attributes and skin are interpolated; face "material" is kept.
ForgeMesh catmullClarkSubdivideOnce(const ForgeMesh& src, std::vector<double>& edgeCrease);

struct BevelOptions {
    std::string region;
    double minAngleDeg{32.0}; // used when `region` is empty
    double widthMm{2.5};
    int segments{2};
    double profile{0.5};      // superellipse profile: 0.5 = circular fillet, 1.0 = flat miter, 0.15 = concave cove
    bool clampOverlap{true};
    bool hardenNormals{true};
};

nlohmann::json bevelEdges(ForgeMesh& mesh, const BevelOptions& opts = {},
                          const std::string& pictureDir = "");

} // namespace forge::blender
