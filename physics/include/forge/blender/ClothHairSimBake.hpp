#pragma once
#include "forge/Rigging.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 4 Cards 5, 6 & 7:
//   - Card 5: `xpbd` — Graph-colored full-mesh XPBD cloth over an animation clip (stretch, shear,
//             bending, waist/top pinning, skinned-body BVH + 5-ray parity collision projection,
//             multi-column Cloth_* bone grid baking, vertex cache & MP4 walk video).
//   - Card 6: `hair` — Guide strands, interpolated clumped children, comb/cut/puff grooming goals,
//             Cosserat/elastic rod dynamics over clips, and UV-mapped ribbon card / tube GLB export.
//   - Card 7: `bake-sim` — Simulation baker to glTF bone keyframes or GPU Vertex Animation Textures
//             (reusing `CrowdBake`), cached by SHA-256 recipe/input hash.
// References:
//   - Macklin, Muller & Chentanez (2016), XPBD: Position-Based Simulation of Compliant Constrained Dynamics (MIG)
//   - Welsh & Powell (1967), An Upper Bound for the Chromatic Number of a Graph (Computer Journal)
//   - Kugelstadt & Schomer (2016), Position and Orientation Based Cosserat Rods (ACM SIGGRAPH / SCA)
//   - Kabsch (1976), A Solution for the Best Rotation to Relate Two Sets of Vectors (Acta Cryst.)
namespace forge::blender {

struct XpbdClothOptions {
    std::string clipName;           // empty = first walking/non-rest clip (or clip 0)
    std::vector<std::string> clothMeshes; // empty = auto-detect hanging cloth (`skirt*`, `cape*`, `Cloth_*` layers)
    double stretchCompliance{1e-5};
    double shearCompliance{2e-4};
    double bendCompliance{3e-3};
    double damping{0.16};
    double pinBandFraction{0.15};   // top fraction of hanging panel pinned to carrier bone
    double collisionMarginMm{7.5};  // outward clearance over skinned body collider
    Vec3 wind{0.0, 0.0, 0.0};
    int substeps{8};
    int solverIterations{8};
    int boneCols{3};                // columns in baked Cloth_* bone grid
    int boneRows{4};                // vertical rows in baked Cloth_* bone grid
    std::string vertexCacheDir;     // optional raw per-frame vertex cache output directory
    std::string videoPath;          // optional H.264 .mp4 preview video path
    std::string pictureDir;
};

nlohmann::json simulateXpbdClothClipGLB(const std::string& inputGlb,
                                        const std::string& outputGlb,
                                        const XpbdClothOptions& opts = {});

struct HairRodsOptions {
    std::string attachBone{"Head"}; // "Head", "Neck1", "Tail1", etc.
    std::string region;             // optional scalp/mane vertex region
    int guideCount{18};
    int childrenPerGuide{4};
    int segments{6};
    double lengthM{0.22};
    double widthMm{9.0};            // ribbon card width
    double clump{0.45};             // [0, 1] child clumping toward guide tip
    double puff{0.18};              // normal lift at root
    double curlRadiusMm{0.0};       // helical curl radius
    Vec3 combDir{0.0, -0.75, -0.65}; // default backward-downward drape
    bool simulateDynamics{true};    // run Cosserat/XPBD rod dynamics across embedded clip 0
    double stiffness{0.55};
    double damping{0.20};
    std::string mode{"cards"};      // "cards" or "tubes"
    std::string viewsPath;          // optional views.json for silhouette match grading
    std::string strandsOutPath;     // optional .strands.json export
    std::string pictureDir;
};

nlohmann::json buildAndSimulateHairGLB(const std::string& inputGlb,
                                       const std::string& outputGlb,
                                       const HairRodsOptions& opts = {});

struct BakeSimOptions {
    std::string mode{"bones"};      // "bones" (glTF keyframe tracks) or "vat" (CrowdBake vertex animation texture)
    std::string clipName;           // empty = first clip
    double fps{30.0};
    int maxTriangles{4000};         // for `vat` mode
    std::string cacheDir;           // optional SHA-256 content-addressed simulation cache directory
    std::string pictureDir;
};

nlohmann::json bakeSimulationToKeysOrVatGLB(const std::string& inputGlb,
                                            const std::string& outputPath,
                                            const BakeSimOptions& opts = {});

} // namespace forge::blender
