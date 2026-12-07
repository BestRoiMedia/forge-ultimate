#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 2 Cards 4, 5, 6, 7 & 8:
//   - Card 4: Selected-to-Active Cage & Ray-Cast Baker (8 map types, MikkT tangent space, NO 60-deg cap)
//   - Card 5: Area/Angle Weighted Split Normals, Shade Smooth by Angle, Mark Sharp & Normal Edit
//   - Card 6: General Cross-Mesh Data Transfer (weights, color, UV, normals, regions)
//   - Card 7: Curvature ("Pointiness") + Ambient-Occlusion Dirt / Cavity Wear Pass
//   - Card 8: 3D Feature-Stroke Line-Art Renderer & Exact EDT Chamfer Sheet Grader
// References:
//   - Mikkelsen (2008) Simulation of Wrinkled Surfaces Revisited (MikkTSpace)
//   - Jin, Lewis & West (2005) A Comparison of Algorithms for Vertex Normal Computation
//   - Saito & Takahashi (1990) Comprehensible Rendering of 3-D Shapes
//   - Felzenszwalb & Huttenlocher (2012) Distance Transforms of Sampled Functions (O(WH) exact EDT)
namespace forge::blender {

struct BakeSuiteOptions {
    std::string highGlb;
    std::string cageGlb; // optional explicit cage GLB; auto-built from smooth normals when empty
    std::vector<std::string> maps{"normal", "ao", "curvature", "color"};
    // Supported maps: "normal", "ao", "curvature", "thickness", "position", "height", "material_id", "color"
    int resolution{1024};
    int marginPx{16};
    int aoSamples{24};
    double cageExtrudeMm{12.0};
    double maxRayDistMm{35.0};
    std::string meshName; // empty = primary body / all matching parts
    std::string outDir;   // directory for standalone baked .png maps & contact sheet
};

nlohmann::json bakeMapsSelectedToActive(const std::string& lowGlb,
                                        const std::string& outputGlb,
                                        const BakeSuiteOptions& opts);

struct WeightedNormalsOptions {
    std::string mode{"area_angle"}; // "area", "angle", "area_angle", "radial", "directional"
    double sharpAngleDeg{42.0};
    std::string sharpRegion;
    bool keepSharp{true};
    Vec3 targetDir{0.0, 1.0, 0.0};
    std::string pictureDir;
};

nlohmann::json computeWeightedCustomNormals(ForgeMesh& mesh, const WeightedNormalsOptions& opts = {});

struct DataTransferOptions {
    std::string mode{"nearest_surface"}; // "nearest_surface", "ray_normal", "topology"
    std::vector<std::string> attributes{"weights"}; // "weights", "color", "uv", "normals", "regions"
    double maxDistanceMm{50.0};
    double blend{1.0};
    std::string region;
    std::string targetMesh;
    std::string sourceMesh;
    std::string pictureDir;
};

nlohmann::json transferMeshDataGLB(const std::string& targetGlb,
                                   const std::string& sourceGlb,
                                   const std::string& outputGlb,
                                   const DataTransferOptions& opts = {});

struct DirtPassOptions {
    double cavityStrength{0.48};
    double edgeWear{0.22};
    int aoSamples{16};
    double aoRadiusMm{65.0};
    std::array<float, 3> dirtColor{{0.08f, 0.07f, 0.06f}};
    std::array<float, 3> wearColor{{0.85f, 0.82f, 0.76f}};
    std::string pictureDir;
};

nlohmann::json applyDirtPass(ForgeMesh& mesh, const DirtPassOptions& opts = {});

struct LineArtOptions {
    double creaseAngleDeg{34.0};
    double tolerancePx{6.0};
    double edgeThreshold{0.07};
    bool includeSilhouettes{true};
    bool includeCreases{true};
    bool includeMaterialBorders{true};
    bool includeIntersections{true};
    std::string outDir;
};

// Render 3D feature-stroke line art of `modelGlb` and (when `viewsDoc` is provided) grade line-to-line
// Chamfer distance in pixels + localized fault boxes against the artist's reference sheet.
nlohmann::json renderAndGradeLineArt(const std::string& modelGlb,
                                     const nlohmann::json& viewsDoc = nlohmann::json::object(),
                                     const std::string& viewsBaseDir = "",
                                     const LineArtOptions& opts = {});

} // namespace forge::blender
