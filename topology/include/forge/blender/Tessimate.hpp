#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Adaptive split / collapse / flip / relax remeshing to a target edge-length field (ZBrush plan P1).
// One engine for what ZBrush does with `Tessimate`: Sculptris-Pro style local detail, adaptive whole-mesh
// remeshing, and the triangle stage of the density quad remesher.
// Method: Botsch & Kobbelt (2004) "A Remeshing Approach to Multiresolution Modeling", with an adaptive
// sizing field L(x) = targetEdge / sqrt(density(x)) sampled from the source surface.
namespace forge::blender {

struct TessimateOptions {
    double targetEdgeMm{10.0};
    // Point-domain float attribute on the input giving relative density (1 = target, 4 = 4x the quads per area,
    // 0.25 = a quarter). Missing attribute = uniform. Values are clamped to [minDensity, maxDensity].
    std::string densityAttr{"density"};
    double minDensity{0.25};
    double maxDensity{4.0};
    // Local mode: only faces whose points are all in this point region are retessellated; everything else,
    // including the region border, stays exactly as it was (quads stay quads). Empty = whole mesh.
    std::string region;
    double featureAngleDeg{40.0};   // dihedral above this is a hard edge that is kept
    double featureMinChainMm{0.0};  // hard-edge chains shorter than this (and than 2 target edges) are noise, not kept
    bool keepGroupBorders{true};    // material and face-region borders are kept as edge chains
    double maxErrorMm{0.0};         // a collapse may not move the surface further than this (0 = 20% of the local edge)
    int iterations{6};
    bool projectToSource{true};
};

nlohmann::json tessimate(ForgeMesh& mesh, const TessimateOptions& opts = {}, const std::string& pictureDir = "");

// All-quad remesh that follows a density field (ZRemesher's controls, our own method):
// 1. tessimate to adaptive triangles at twice the quad size, keeping hard edges and group borders;
// 2. pair neighbouring triangles into the squarest quads, never across a kept edge;
// 3. split every face (quad -> 4, leftover triangle -> 3) so the result is all quads at the size asked for;
// 4. relax along the surface and project onto the original. Kept edges stay as edge loops.
struct DensityRemeshOptions {
    double targetEdgeMm{10.0};   // quad edge where density = 1
    int targetQuads{0};          // > 0: choose the edge so the result has about this many quads
    std::string densityAttr{"density"};
    double minDensity{0.25};
    double maxDensity{4.0};
    double featureAngleDeg{40.0};
    bool keepGroupBorders{true};
    double maxErrorMm{0.0};
    int tessimateIterations{6};
    int relaxIterations{4};
    // "field": Instant Meshes style direction + position field (Jakob et al. 2015), points on a field-aligned lattice.
    // "match": triangles at the quad size, paired by greedy + Edmonds blossom augmenting paths (keeps more detail).
    // "split": triangles at twice the size, paired, then every face split (fewer odd points, coarser triangle stage).
    // "auto" (default): runs field and match, keeps field unless it folds more or loses clearly more shape.
    std::string method{"auto"};
    // "field" only: curves (metres) the edge flow follows; points near a curve take its direction.
    std::vector<std::vector<Vec3>> guides;
    // "x": remesh the +x half and mirror it, so the result is exactly symmetric (all methods).
    std::string symmetry;
    // Keep the detailed source's shading normals on the result (locked), as game-weight does: for a game deliverable
    // that will not be sculpted further. Off by default, because later point moves would leave the shading stale.
    bool sourceShading{false};
    // field only, experimental: cancel lattice tears through integer edge offsets before extraction (greedy stand-in
    // for QuadriFlow's min-cost flow; off by default until it measures better).
    bool integerOffsets{false};
    // field: also extract with the tear solve and keep that result only where it measures better (default on;
    // --no-integer-offsets turns it off, --integer-offsets forces it).
    bool tryIntegerOffsets{true};
};

nlohmann::json densityRemesh(ForgeMesh& mesh, const DensityRemeshOptions& opts = {}, const std::string& pictureDir = "");

} // namespace forge::blender
