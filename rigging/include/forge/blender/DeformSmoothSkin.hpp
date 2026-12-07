#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 1 Tools 5-8:
//   - Tool 5: Solidify (dihedral miter shell), Shrinkwrap (BVH closest/project), Weld
//   - Tool 6: Taubin / Cotangent Smooth & Delta-Mush Corrective Smooth (Mancewicz et al. 2014; Le & Lewis 2019)
//   - Tool 7: Deform Cages: Tricubic FFD Lattice (Sederberg & Parry 1986), Surface Deform,
//             3D Mean-Value Cage Deform (Ju et al. 2005), Differential Laplacian Deform (Sorkine et al. 2004)
//   - Tool 8: Skeleton-Graph & Station-Curve All-Quad Skin Mesh (Ji et al. 2010 B-Mesh; Baerentzen et al. 2012 SQM)
namespace forge::blender {

struct SolidifyOptions {
    double thicknessMm{3.0};
    double offset{-1.0}; // -1 = inward, 0 = centered, +1 = outward
    bool evenThickness{true};
    bool fillRim{true};
    std::string region;
};

nlohmann::json solidifyMesh(ForgeMesh& mesh, const SolidifyOptions& opts = {},
                            const std::string& pictureDir = "");

struct ShrinkwrapOptions {
    std::string mode{"nearest_surface"}; // "nearest_surface", "project_normal", "target_normal"
    double offsetMm{0.5};
    bool keepAboveSurface{true};
    std::string region;
    int featherRings{2};
};

nlohmann::json shrinkwrapMesh(ForgeMesh& mesh, const ForgeMesh& target,
                              const ShrinkwrapOptions& opts = {},
                              const std::string& pictureDir = "");

struct WeldOptions {
    double distanceMm{0.1};
    bool boundaryOnly{false};
    std::string region;
};

nlohmann::json weldMesh(ForgeMesh& mesh, const WeldOptions& opts = {},
                        const std::string& pictureDir = "");

struct SmoothOptions {
    int iterations{10};
    double lambda{0.5};
    double mu{-0.53};
    bool preserveVolume{true}; // Taubin lambda/mu filter when true, Laplacian when false
    bool pinBoundary{true};
    std::string region;
};

nlohmann::json smoothMesh(ForgeMesh& mesh, const SmoothOptions& opts = {},
                          const std::string& pictureDir = "");

struct DeltaMushOptions {
    int iterations{16};
    double lambda{0.5};
    double strength{1.0};
    int weightSmoothRings{4};
    std::string region;
    std::string pictureDir;
};

// Direct posed-mesh Delta Mush against an explicit rest-pose mesh (same vertex/edge topology).
nlohmann::json correctiveSmoothMesh(ForgeMesh& posedMesh, const ForgeMesh& restMesh,
                                    const DeltaMushOptions& opts = {});

// Rigged multi-layer GLB Delta Mush + Direct Delta Mush skin-weight & helper-bulge refinement.
// Preserves animations, textures, materials, and rigid props, while measurably lowering joint pinch/stretch.
nlohmann::json correctiveSmoothGLB(const std::string& inputGlb, const std::string& outputGlb,
                                   const DeltaMushOptions& opts = {});

struct DeformOptions {
    std::string mode{"lattice"}; // "lattice", "surface", "mesh", "laplacian"
    nlohmann::json spec = nlohmann::json::object();
    const ForgeMesh* restTarget{nullptr};
    const ForgeMesh* posedTarget{nullptr};
};

nlohmann::json deformMesh(ForgeMesh& mesh, const DeformOptions& opts,
                          const std::string& pictureDir = "");

struct SkinMeshOptions {
    int radialSegments{8};   // 4 or 8 around each limb branch -> clean quads
    int subdivideLevels{2};  // Catmull-Clark smooth subdivision levels
    bool autoRig{true};      // generate matching glTF skeleton, 4-bone weights, and trial motions
    bool weldBranches{true}; // fuse branch tubes into manifold junction hubs
    std::string pictureDir;
};

// Build an all-quad smooth organic mesh (+ rigged glTF skeleton) from either a skeleton graph JSON
// (`nodes` + `edges`) or a `reference-loft` station spec JSON (such as `donkey-loft.json`).
nlohmann::json buildSkinMesh(const nlohmann::json& spec, const std::string& outputGlb,
                             const SkinMeshOptions& opts = {});

} // namespace forge::blender
