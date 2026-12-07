#pragma once
#include "forge/Core.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge::blender {

// Clean-room Apache-2.0 inspired Neural Deformable Optimizer (ForgeNeDO):
// Loads unsupervised ~101K-parameter GNN weights (.safetensors) natively in C++20 (zero Python at runtime)
// and iteratively minimizes the implicit Euler incremental potential (inertia + stretch + 2-ring bending +
// body-collider barrier) interleaved with exact penetration-free projection against the DQS-skinned body BVH.
struct NedoClothOptions {
    std::string solver{"nedo"};           // "nedo" (learned GNN optimizer), "xpbd" (classical baseline), or "skin"
    std::string weightsPath;              // path to forge_nedo_cloth_v1.safetensors (required for "nedo")
    std::string clip{"combat"};           // "walk", "run", or "combat"
    int frames{24};                       // animation frames to simulate (24fps)
    int substeps{2};                      // physics substeps per animation frame
    int solverIterations{8};              // NeDO / baseline optimization iterations per substep
    double stiffnessStretch{650.0};       // membrane stretch stiffness k_s
    double stiffnessBend{7.5};            // 2-ring isometric bend stiffness k_b
    double damping{0.08};                 // velocity damping per substep
    double collisionMarginMm{6.5};        // minimum outward clearance from animated DQS body collider
    double pinTopFraction{0.18};          // top fraction of hanging cloth panel pinned to DQS carrier
    Vec3 gravity{0.0, -9.81, 0.0};
    Vec3 wind{0.0, 0.0, 0.0};
    bool compareBaseline{true};           // also run matched-iteration classical baseline to report exact energy ratio
    std::string exportAllFramesDir;       // optional directory to write full-texture posed+simulated GLB per frame
};

// Run zero-Python NeDO (or XPBD baseline) cloth simulation over an animated character clip,
// automatically picking up both named cloth layers AND Priority-A `_FORGE_SEMANTIC == 1` fused cloth regions!
nlohmann::json runNedoClothSimGLB(const std::string& inputGlb,
                                  const std::string& outputGlb,
                                  const NedoClothOptions& opts = {});

} // namespace forge::blender
