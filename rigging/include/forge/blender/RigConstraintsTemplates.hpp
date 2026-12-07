#pragma once
#include "forge/Rigging.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 3 Cards 3, 4, 5 & 6:
//   - Card 3: `constraints` — Rig Constraint Solver (copy_rotation, copy_location, limit_rotation,
//             damped_track, stretch_to, DLS IK, Spline IK, child_of, transform_remap) + Engine Export.
//   - Card 4: `corrective-shapes` — Pose-Space Deformation (PSD) Joint-Driven Corrective Blendshapes.
//   - Card 5: `rig-template` — Modular Metarigs (`human` with Jaw + Twist + Oblique Thumb, `quadruped`, `bird`).
//   - Card 6: `skeleton` — Armature Edits (`symmetrize`, `roll`, `subdivide`, `align`, `rename_sides`).
// References:
//   - Buss & Kim (2005), Selectively Damped Least Squares for Inverse Kinematics (Journal of Graphics Tools)
//   - Lewis, Cordner & Fong (2000), Pose Space Deformation: A Unified Approach to Shape Interpolation and Skeleton-Driven Deformation (ACM SIGGRAPH)
//   - Kavaan / Dual Quaternion Skinning: Kavan, Collins, Zara & O'Sullivan (2007), Skinning with Dual Quaternions (I3D)
namespace forge::blender {

struct RigConstraintsOptions {
    nlohmann::json constraints = nlohmann::json::array(); // array of constraint objects
    bool bakeToKeys{true}; // evaluate per frame & bake onto animation tracks (while keeping metadata for engine!)
    std::string pictureDir;
};

// Evaluate `constraints` across `clip` on `rig` in-memory (used by `.forge` recipes & `character_package`).
nlohmann::json evaluateRigConstraintsOnClip(RiggedModel& rig,
                                            RigAnimationClip& clip,
                                            const nlohmann::json& constraints);

// Apply & optionally bake `constraints` onto a rigged GLB, persisting `asset.extras.forge_constraints`.
nlohmann::json applyRigConstraintsGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const RigConstraintsOptions& opts);

struct CorrectiveShapesOptions {
    double bendAngleDeg{75.0};
    double deltaThresholdMm{0.4};
    int deltaMushIterations{14};
    std::vector<std::string> joints; // empty = auto-detect shoulders, elbows, hips, knees
    std::string pictureDir;
};

// Solve Pose-Space Deformation (PSD) corrective blendshapes at extreme joint poses, write glTF sparse/dense
// morph targets + pose-angle drivers + animated morph weight tracks, and report joint volume preservation.
nlohmann::json buildCorrectiveShapesGLB(const std::string& inputGlb,
                                        const std::string& outputGlb,
                                        const CorrectiveShapesOptions& opts = {});

struct RigTemplateOptions {
    std::string archetype{"human"}; // "human", "quadruped", "bird"
    nlohmann::json guides = nlohmann::json::object(); // optional guide overrides
    bool includeFingers{true};
    int digitCountOverride{-1};     // -1=auto anatomical detection (0 mitten, 3 creature, 4 cartoon, 5 human)
    bool includeTwistBones{true};
    bool includeJaw{true};
    bool useHeatWeights{true};
    bool enableSemanticSegmentation{true};
    bool autoDetectTail{true};
    std::string pictureDir;
};

// Fit modular guide joints and expand into a full template rig (`human` with jaw + spine/forearm twist + oblique thumb;
// `quadruped` with 4-limb gait; `bird` with folding wings), preserving textures, UVs, and rigid parts.
nlohmann::json buildTemplateRigGLB(const std::string& inputGlb,
                                   const std::string& outputGlb,
                                   const RigTemplateOptions& opts = {});

struct SkeletonEditOptions {
    // op in {"symmetrize", "roll", "subdivide", "align", "rename_sides"}
    std::string op{"roll"};
    std::string boneName;     // target bone for `subdivide` / `align`
    int cuts{1};              // for `subdivide`
    std::string bendAxis{"x"}; // primary hinge axis for `roll`
    std::string pictureDir;
};

nlohmann::json editSkeletonGLB(const std::string& inputGlb,
                               const std::string& outputGlb,
                               const SkeletonEditOptions& opts = {});

} // namespace forge::blender
