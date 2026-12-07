#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 5 Cards 1 & 2:
//   - Card 1: `scatter` + `instance` — Poisson-disk surface & interior volume point distribution
//             weighted by density region/attribute/slope/proximity + attribute ring blur, normal
//             alignment (`+Y -> N`), random yaw/tilt/scale, and `EXT_mesh_gpu_instancing` (plus
//             optional realized geometry).
//   - Card 2: `sdf` ops — Signed Distance Field grid booleans (`union`, `subtract`, `intersect`
//             with C^2 smooth blend radius in mm), morphological `fillet`, signed shell `offset`,
//             and mean-curvature `smooth`, extracted via Dual Surface Nets + Taubin relaxation.
// References:
//   - Bridson (2007), Fast Poisson Disk Sampling in Arbitrary Dimensions (ACM SIGGRAPH Sketches)
//   - Bowers et al. (2010), Parallel Poisson Disk Sampling with Spectrum Analysis on Surfaces (TOG)
//   - Quilez (2013), Polynomial C^2 Smooth Minimum (`smin`) for Signed Distance Fields
//   - Sethian (1999), Level Set Methods and Fast Marching Methods (Cambridge Univ. Press)
//   - Gibson (1998), Constrained Elastic Surface Nets (MICCAI)
namespace forge::blender {

struct ScatterOptions {
    std::string protoGlb;           // prototype mesh GLB to instance
    std::string mode{"surface"};    // "surface" or "volume"
    std::string targetMesh;         // optional layer name in surface GLB
    std::string region;             // optional named selection region (`region:<name>`)
    std::string densityAttr;        // optional point float attribute name
    std::string proximityGlb;       // optional proximity guide mesh GLB
    double proximityMaxMm{60.0};    // keep points within this distance of proximityGlb
    int blurRings{0};               // attribute diffusion iterations on surface graph
    double minSpacingMm{25.0};      // Poisson-disk minimum 3D spacing in mm
    int maxCount{500};              // maximum instances to emit
    double maxSlopeDeg{180.0};      // max angle from +Y up vector (e.g. 45 deg for moss/pebbles)
    bool alignToNormal{true};       // align prototype +Y axis to surface normal
    bool randomYaw{true};           // random [0, 360) spin around local +Y
    double tiltJitterDeg{4.0};      // random tilt jitter in degrees
    double scaleMin{0.85};
    double scaleMax{1.15};
    double normalOffsetMm{0.0};     // push along surface normal in mm
    uint32_t seed{42};
    bool realizeInstances{false};   // false = `EXT_mesh_gpu_instancing` (with optional realized fallback)
    std::string pictureDir;
};

nlohmann::json scatterInstancesGLB(const std::string& surfaceGlb,
                                   const std::string& outputGlb,
                                   const ScatterOptions& opts);

// In-memory helper for `.forge` recipe `scatter_instances(...)`
nlohmann::json scatterInstancesInMemory(const ForgeMesh& surface,
                                        const ForgeMesh& proto,
                                        const ScatterOptions& opts,
                                        ForgeMesh& outRealized);

struct SdfGridOptions {
    // op in {"union", "subtract", "intersect", "fillet", "offset", "smooth"}
    std::string op{"union"};
    std::string secondGlb;          // required for `union`, `subtract`, `intersect` in GLB mode
    double voxelMm{4.5};            // SDF grid spacing in mm (clamped to safe grid cap)
    double smoothMm{5.0};           // C^2 blend / fillet radius in mm
    double offsetMm{2.0};           // signed shell offset in mm (positive = dilate, negative = erode)
    int smoothIterations{3};        // mean-curvature grid smoothing steps for `smooth` / post-relax
    std::string pictureDir;
};

nlohmann::json applySdfGridOpMesh(const ForgeMesh& meshA,
                                  const ForgeMesh* meshB,
                                  const SdfGridOptions& opts,
                                  ForgeMesh& outMesh);

nlohmann::json applySdfGridOpGLB(const std::string& inputGlbA,
                                 const std::string& outputGlb,
                                 const SdfGridOptions& opts);

} // namespace forge::blender
