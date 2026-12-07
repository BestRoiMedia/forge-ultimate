#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Forge Inspector (Tier 1) — Deterministic Closed-Loop Geometry & Reference Silhouette QC + Surgical Repair.
// Detects localized 3D defects (razor needle tips, dead-end thin O-Voxel spurs/fins, floating debris,
// non-manifold / open boundary / sliver topology defects, and optional multi-view silhouette excess),
// performs strictly localized surgical correction (leaving 99%+ of clean surface bit-for-bit untouched),
// and enforces a monotonic before/after quality gate. Designed to run natively on any consumer CPU (< 2-3s)
// and emit per-vertex defect masks directly compatible with Forge Stage 3 / Kiln localized regeneration.
namespace forge::blender {

enum DefectBit : uint8_t {
    kDefectNone             = 0,
    kDefectRazorThorn       = 1u << 0, // 1-ring sharp needle/cone tip (minPairDot > -0.10, lr > 0.36)
    kDefectThinDeadEndSpur  = 1u << 1, // dead-end narrow-neck tubular protrusion / fin (single neck loop)
    kDefectFloatingDebris   = 1u << 2, // small disconnected component
    kDefectTopology         = 1u << 3, // non-manifold edge, open boundary, or degenerate sliver
    kDefectSilhouetteExcess = 1u << 4, // projects strictly outside calibrated reference silhouette(s)
    kDefectNeuralTier2      = 1u << 5, // flagged by native ForgeInspectorTier2Net (Metal/CUDA)
};

struct InspectorOptions {
    bool repair{false};               // run localized surgical repair + monotonic re-inspection gate
    int maxPasses{2};                 // max inspect -> repair -> re-inspect passes
    // Scale-normalized thresholds (physical mm equivalent on a 1.75 m character; auto-scaled to mesh bbox extent)
    double maxSpurNeckDiamMm{5.5};    // max neck diameter of a dead-end needle/twig spur to excise
    double maxSpurNeckPerimMm{16.5};  // max neck loop perimeter (real fingers ~36mm, toes ~28mm -> safe!)
    size_t maxSpurFaces{900};         // max faces inside one dead-end spur blob (catches up to ~40 mm hair-thin shards!)
    int maxSpurRings{48};             // BFS ring reach (handles up to ~40 mm long thin needles/shards!)
    double sliverAspect{15.0};        // aspect-ratio threshold for sliver audit
    size_t minPieceFaces{256};        // minimum component size (also scaled by nf/650)
    // Optional calibrated multi-view silhouette check (`views.json`)
    std::string viewsJson;
    double silhouetteTolPx{3.5};      // tolerance outside reference alpha mask before flagging SilhouetteExcess
    // Localized smoothing strictly around excised spur caps
    int localBlendRings{3};
    int localBlendIters{8};
    // Optional native Tier 2 neural defect masker & restoration model (.safetensors, runs on Metal/CUDA!)
    std::string tier2Weights;         // empty = Tier 1 deterministic only
    double tier2Threshold{0.58};      // binary excision probability threshold [0, 1]
    int tier2MaxPatches{48};          // max localized 8,192-vert spatial patches to inspect on dense meshes
    size_t tier2MaxBlobFaces{650};    // max faces per excised single-loop neural defect blob (protects limbs/straps!)
    double tier2RestoreAlpha{0.55};   // continuous restoration gain on non-excised burr/staircase vertices
    // Optional per-vertex defect mask attribute ("defect_mask") written onto output mesh for Stage 3 / Blender heatmap
    bool writeDefectAttribute{false};
    std::string meshLayer;            // empty = all layers
};

struct InspectorAudit {
    size_t numVertices{0};
    size_t numFaces{0};
    size_t razorThornVerts{0};
    size_t thinSpurCount{0};
    size_t thinSpurFaces{0};
    size_t floatingComponents{0};
    size_t floatingFaces{0};
    size_t nonManifoldEdges{0};
    size_t boundaryEdges{0};
    size_t degenerateFaces{0};
    size_t sliverFaces{0};
    size_t silhouetteExcessVerts{0};
    double meanViewIoU{1.0};
    bool passed{false};
    std::vector<uint8_t> vertMask;    // per-vertex bitmask of DefectBit
    nlohmann::json report;
};

// Pure read-only inspection pass: locates defects and returns per-vertex bitmask + JSON summary.
InspectorAudit inspectForgeMesh(const ForgeMesh& mesh, const InspectorOptions& opts = {});

// Closed-loop inspect -> localized surgical repair -> re-inspect with monotonic rollback protection.
nlohmann::json inspectAndRepairForgeMesh(ForgeMesh& mesh, const InspectorOptions& opts = {});

// End-to-end GLB CLI entry point (inspect-only when `outputGlb` is empty or `opts.repair == false`).
nlohmann::json inspectGLB(const std::string& inputGlb,
                          const std::string& outputGlb,
                          const InspectorOptions& opts = {});

} // namespace forge::blender
