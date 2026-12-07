#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Forge Stage 3 (Phase 1) — Intelligent Classical + Skeleton-Aware Mesh Refinement Pipeline.
// Chains deterministic pre-clean, automatic skeleton-ring edge-flow guides + joint-band density boost
// (addressing Kiln Sec. F's unresolved articulation/edge-flow limitation), budget-controlled quad/tri
// retopology with strict 0-non-manifold / 0-loose-point guarantees, skin weight preservation + cliff
// relaxation, and optional high-to-low MikkT PBR normal/AO/curvature/color baking — 100% native C++20.
namespace forge::blender {

struct SkeletonFlowOptions {
    bool enabled{true};
    double jointDensity{1.5};     // gentle quad density multiplier inside articulation joint bands
    double minDensity{0.5};
    double maxDensity{4.0};
    int ringsPerJoint{1};         // clean circumferential hinge guide loop per primary articulation joint (1 or 3)
    int samplesPerRing{24};       // angular samples per circumferential guide loop
    bool includeAxialGuides{false};
    std::string densityAttr{"density"};
};

struct SkeletonFlowResult {
    std::vector<std::vector<Vec3>> guides;
    size_t jointsDetected{0};
    size_t ringsGenerated{0};
    size_t axialGuidesGenerated{0};
    size_t densityBoostedPoints{0};
    nlohmann::json report;
};

// Inspect glTF `skins` + `nodes` to synthesize surface-projected circumferential joint-ring guide curves
// and populate a smooth joint-band `density` point attribute on `mesh`.
SkeletonFlowResult buildSkeletonFlowGuides(ForgeMesh& mesh,
                                           const nlohmann::json& gltfJson,
                                           const SkeletonFlowOptions& opts = {});

struct Stage3RefineOptions {
    int targetQuads{3000};        // > 0: budget target (for tri mode, target tris ~ 2 * targetQuads)
    double targetEdgeMm{10.0};    // fallback when targetQuads <= 0
    std::string method{"auto"};   // "auto", "field", "match", "split"
    std::string topology{"quad"}; // "quad" or "tri"
    std::string symmetry;         // "" or "x"
    std::string meshLayer;        // empty = all layers
    double featureAngleDeg{40.0};
    double maxErrorMm{0.0};
    int relaxIterations{4};
    bool keepGroupBorders{true};
    double preCleanWeldMm{0.02};
    bool strictManifold{true};

    // Skeleton-aware articulation topology options (Kiln Sec. F countermeasure)
    SkeletonFlowOptions skeleton;
    bool relaxSkin{true};

    // Optional high-to-low UV unwrap + MikkT PBR baking from input high-res mesh
    bool bake{false};
    std::string unwrapMethod{"slim"}; // "slim", "lscm", "xatlas"
    int bakeSize{1024};
    std::vector<std::string> bakeMaps{"normal", "ao", "curvature", "color"};
    std::string bakeDir;
    std::string pictureDir;
};

nlohmann::json stage3RefineGLB(const std::string& inputGlb,
                               const std::string& outputGlb,
                               const Stage3RefineOptions& opts = {});

// Forge Stage 3 (Phase 4A) — Native C++20/Metal/CUDA Kiln Neural Mesh Refinement & Localized Regeneration.
// Combines `ForgeStage3VAE` (v4 denoising), `ForgeStage3Flow` (v5 proxy-geometry async flow with 15% boundary band),
// optional MIT `TripoSGEncoder`, optional native `ForgeInspectorTier2` autonomous defect localization,
// deterministic `cleanForgeMesh` manifold safety gate, and optional MikkT PBR baking — zero Python at runtime.
struct Stage3KilnRefineOptions {
    std::string vaePath;             // required: forge_s3_vae_v4_denoise_best.safetensors
    std::string flowPath;            // required: forge_s3_flow_v5_best.safetensors
    std::string zStatsPath;          // optional override (flow safetensors embeds z_stats in __metadata__)
    std::string triposgVaePath;      // optional: MIT TripoSG VAE safetensors for 2048x64 surface conditioning
    std::string inspectorTier2Path;  // optional: ForgeInspectorTier2 safetensors for autonomous defect mask U
    std::string mode{"auto"};        // "auto" (conservative default on rigged meshes), "conservative", or experimental neural ("regional", "joint-band", "whole")
    bool experimentalNeural{false};  // explicit opt-in required to run experimental neural regeneration on existing rigged meshes
    std::string dumpRejectionDir;    // optional: when neural candidate fails 7-gate audit, dump (rejected, verified_correction, manifest) pair for training
    float editFrac{0.25f};           // used when mode=="regional" / "joint-band" without explicit box/inspector hits
    bool hasBox{false};
    std::array<float, 6> editBox{-1.f, -1.f, -1.f, 1.f, 1.f, 1.f}; // canonical [-1, 1]^3 [x0,y0,z0,x1,y1,z1]
    float tier2Thresh{0.45f};
    int targetBudget{0};             // 0 = inherit input vertex count (clamped <= 2400 for current v4/v5 capacity)
    int steps{24};
    float cfg{1.6f};
    float bandFrac{0.15f};
    float edgeThresh{1.0f};
    float maxEdgeRatio{3.4f};
    float airTol{0.07f};
    uint64_t seed{42};
    bool useSkeleton{true};          // compute 12-dim skeleton-frame anchor descriptor when input GLB has a glTF skin
    bool preserveSkin{true};         // transfer smooth k=4 JOINTS_0/WEIGHTS_0 and preserve glTF skeleton + skins in output GLB
    bool relaxSkin{true};            // run SkinRelax pass on rigged output GLB to eliminate weight cliffs
    bool topoOnly{false};            // for conservative mode: run topology refinement only (no skin-weight optimization)
    bool skinOnly{false};            // for conservative mode: run skin-weight optimization only (no topology edits)
    bool enableJointLoops{true};     // for conservative mode: insert deformation-aware concentric edge loops around shoulders/elbows/hips/knees
    bool enableSplits{false};        // opt-in: manifold midpoint splits on coarse hinge edges (default off; flips + loops preserve exact surface)
    bool enableFlips{true};          // for conservative mode: feature-preserving LBS-guarded manifold interior edge flips
    bool enforceIntegrityGate{true}; // enforce all 7 hard surface-integrity & multi-angle deformation gates before accepting output
    bool autoRollback{true};         // automatically restore intact input GLB when any hard integrity gate fails
    bool bake{false};
    int bakeSize{1024};
    std::string bakeDir;
};

// Hard 7-gate surface-integrity & multi-angle skeletal deformation acceptance thresholds.
// Surface integrity always strictly takes priority over skeletal deformation metrics.
struct Stage3IntegrityGateOptions {
    double maxAreaLossFrac{0.01};             // max 1.0% surface area loss vs input
    double maxAreaGainFrac{0.03};             // max 3.0% surface area bloat vs input
    double maxMeanSurfaceDevFrac{0.004};      // max 0.4% bbox diag mean input->output surface deviation
    double maxP99SurfaceDevFrac{0.015};       // max 1.5% bbox diag p99 input->output surface deviation
    double maxOutToInDevFrac{0.020};          // max 2.0% bbox diag max output->input protrusion deviation
    double maxBoundarySeamShiftFrac{0.005};   // max 0.5% bbox diag boundary rim displacement
    double maxStretchRegression{0.03};        // max tolerated per-angle stretch_p99 regression
    double maxFlipRegressionPct{0.25};        // max tolerated per-angle flipped-face % regression
    double maxVolLossRegressionPct{3.0};      // max tolerated per-angle volume-loss % regression (when blend band exists)
    double maxRigidCliffVolLossPct{22.0};     // absolute anti-pinch ceiling when smoothing a binary 0/1 rigid cliff
    bool requireMultiAngleNonRegression{true};
    bool requireDeformationImprovement{false};
    std::vector<double> bendAnglesDeg{30.0, 60.0, 75.0};
};

// Conservative articulation-refinement options (preserves existing valid geometry, never regenerates intact surfaces).
struct Stage3ArticulationRefineOptions {
    std::string mode{"both"};        // "topology-only", "skin-only", or "both"
    bool enableJointLoops{true};     // deformation-aware concentric edge loops around shoulders, elbows, hips, and knees (plane-slice, 0mm dev)
    int jointLoopRings{3};           // 1 or 3 concentric axial loop planes per anatomical joint
    bool enableSplits{false};        // opt-in: exact midpoint manifold splits on coarse hinge edges (default off)
    bool enableFlips{true};          // dihedral-locked, non-seam, multi-angle-LBS-guarded manifold edge flips
    int maxSplitPasses{2};           // bounded conservative local split passes (used when enableSplits=true)
    double maxVertGrowthFrac{0.35};  // cap total added welded vertices at +35%
    double cliffSplitThresh{0.45};   // split interior joint-band edges exceeding L1 weight cliff
    double stretchSplitThresh{1.35}; // split interior joint-band edges exceeding multi-angle LBS stretch
    double maxFeatureAngleDeg{22.0}; // never flip across feature edges with dihedral > 22 deg
    double minFlipTriAngleDeg{20.0}; // never produce sliver triangles below 20 deg
    bool autoRollback{true};         // automatically restore intact input GLB if any hard gate fails
    Stage3IntegrityGateOptions gate{};
};

// Real multi-clip skeletal animation stress-test, temporal smoothness, finger/rigid/cloth audit, and textured frame export options.
struct Stage3AnimationAuditOptions {
    std::vector<std::string> clips{"walk", "run", "combat", "finger_grip"};
    int framesPerClip{24};
    std::string exportKeyframesDir;  // optional: save posed keyframe GLBs (preserving full PBR textures/UVs/materials!)
    std::string exportAllFramesDir;  // optional: save ALL posed sequence frames (`<clip>_f000.glb` ...) for smooth video rendering
    bool preserveTextures{true};     // keep original PBR textures, materials, UVs, and COLOR_0 in exported posed GLBs
    double maxAreaDriftPct{12.0};    // max acceptable per-frame surface area drift across animated sequences
    double maxVolumeDriftPct{12.0};  // max acceptable per-frame enclosed volume drift on watertight meshes
    double maxStretchP99{4.5};
    double maxFlippedFacePct{8.0};
};

// Unity & Unreal Engine 5 skeleton export + baked DQS-matching Pose-Space Corrective Morph Targets + HLSL DQS deformer package.
struct Stage3EngineExportOptions {
    std::string target{"both"};      // "unity", "unreal", or "both"
    bool bakeDqsCorrectiveMorphs{true}; // bake exact inverse-LBS pullback of (DQS - LBS) into standard glTF 2.0 morph targets
    bool embedAnimations{true};      // embed 24fps walk, run, combat, finger_grip clips + synchronized PSD morph weight channels
    bool writeEngineShaders{true};   // write drop-in ForgeDQS_Unity.hlsl, ForgeDQSMorphDriver.cs, ForgeDQS_Unreal.usf & avatar/IKRig maps
    int framesPerClip{24};
};

// End-to-end automatic joint detection + rigging + deformation-aware edge loops + conservative refinement + animation audit for unrigged generated assets.
struct Stage3AutoRigRefineOptions {
    std::string archetype{"auto"};   // "auto", "human", "quadruped", "bird"
    bool includeFingers{true};
    int digitCountOverride{-1};      // -1=auto anatomical detection (0 mitten, 3 creature, 4 cartoon, 5 human)
    bool includeTwistBones{true};
    bool includeJaw{true};
    bool useHeatWeights{true};
    bool enableSemanticSegmentation{true};
    bool autoDetectTail{true};
    bool runAnimationAudit{true};
    Stage3ArticulationRefineOptions refine{};
    Stage3AnimationAuditOptions animAudit{};
};

// Evaluate all 7 hard surface-integrity & multi-angle (30/60/75 deg) LBS deformation gates comparing `candidateGlb` against `inputGlb`.
nlohmann::json auditStage3SurfaceAndDeformationGate(const std::string& inputGlb,
                                                    const std::string& candidateGlb,
                                                    const Stage3IntegrityGateOptions& gate = {});

// Conservative surface-preserving articulation refinement with separated topology/skin modes, concentric shoulder/elbow/hip/knee edge loops, and mandatory 7-gate rollback protection.
nlohmann::json stage3ArticulationRefineGLB(const std::string& inputGlb,
                                           const std::string& outputGlb,
                                           const Stage3ArticulationRefineOptions& opts = {});

// Real animation testing (walk, run, combat, finger_grip) with temporal smoothness, rigid-attachment & clothing-stretch audits, DQS vs LBS volume preservation, and full-texture frame export.
nlohmann::json stage3AnimateAndAuditGLB(const std::string& inputGlb,
                                        const Stage3AnimationAuditOptions& opts = {});

// Export Unity Humanoid & Unreal Engine 5 Mannequin compatible GLBs with baked DQS-matching Pose-Space Corrective Morph Targets, synchronized clips, and HLSL DQS shaders + contract verification.
nlohmann::json stage3ExportEngineReadyGLB(const std::string& inputGlb,
                                          const std::string& outDir,
                                          const Stage3EngineExportOptions& opts = {});

// Automatic joint detection, bone-heat rigging, deformation-aware joint edge loops, conservative articulation refinement, and animation verification for unrigged assets.
nlohmann::json stage3AutoRigAndRefineGLB(const std::string& inputGlb,
                                         const std::string& outputGlb,
                                         const Stage3AutoRigRefineOptions& opts = {});

nlohmann::json stage3KilnRefineGLB(const std::string& inputGlb,
                                   const std::string& outputGlb,
                                   const Stage3KilnRefineOptions& opts);

} // namespace forge::blender
