#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 3 Cards 1 & 2:
//   - Card 1: `weights --heat` — Cotangent-Laplacian Bone-Heat Skinning with BVH Line-of-Sight Visibility,
//             Parting-Seam Leak Protection, X-Mirror, and Per-Joint Stretch Selection against Geodesic Weights.
//   - Card 2: `weights` Ops — Rule-driven skin-weight editing (`normalize`, `limit`, `clean`, `smooth`,
//             `mirror`, `proximity`, `gradient`).
// References:
//   - Baran & Popovic (2007), Automatic Rigging and Animation of 3D Characters (ACM SIGGRAPH, Bone Heat)
//   - Meyer, Desbrun, Schroder & Barr (2003), Discrete Differential-Geometry Operators for Triangulated 2-Manifolds
namespace forge::blender {

struct BoneHeatOptions {
    bool mirrorX{true};
    bool forceHeat{false}; // false = pick lower-stretch blend per joint region vs existing geodesic weights
    double heatStrength{1.0};
    int maxInfluences{4};
    double cleanThreshold{0.005};
    int postSmoothRings{2};
    std::string meshName; // empty = primary body + soft supported layers
    std::string pictureDir;
};

// Solve cotangent-Laplacian bone-heat weights on a rigged GLB, preventing cross-limb leaks across
// BVH occlusion and `forge_joint_closures` parting seams, and measuring `trial_each_joint` stretch before/after.
nlohmann::json computeBoneHeatWeightsGLB(const std::string& inputGlb,
                                         const std::string& outputGlb,
                                         const BoneHeatOptions& opts = {});

struct WeightEditOptions {
    // op in {"normalize", "limit", "clean", "smooth", "mirror", "proximity", "gradient"}
    std::string op{"normalize"};
    std::string region;
    std::string meshName;
    std::string jointName;      // target joint for `proximity` / `gradient`
    std::string targetGlb;      // optional external mesh for `proximity`
    int maxInfluences{4};       // for `limit`
    double threshold{0.01};     // for `clean`
    int rings{3};               // for `smooth`
    double strength{0.65};      // for `smooth`, `proximity`, `gradient`
    double minDistMm{5.0};      // for `proximity`
    double maxDistMm{80.0};     // for `proximity`
    std::string axis{"y"};      // for `gradient` ("x", "y", "z")
    double fromM{0.0};          // for `gradient`
    double toM{1.0};            // for `gradient`
    std::string pictureDir;
};

nlohmann::json applyWeightEditOpGLB(const std::string& inputGlb,
                                    const std::string& outputGlb,
                                    const WeightEditOptions& opts);

// Audit `trial_each_joint` (or clip 0) 99th-percentile edge stretch, per-joint stretch, unweighted vertices,
// weight-sum error, and parting-seam leaks on a rigged GLB.
nlohmann::json measureRigStretchAuditGLB(const std::string& glbPath);

} // namespace forge::blender
