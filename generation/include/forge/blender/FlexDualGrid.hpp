#pragma once
// Flexible dual grid: dual contouring with a QEF per voxel and three edge-crossing flags, after TRELLIS.2's O-Voxel
// (microsoft/TRELLIS.2, o-voxel/src/convert/flexible_dual_grid.cpp, MIT License, Copyright (c) Microsoft Corporation).
// Ported to Forge without Eigen or torch, with two additions: faces are oriented (the original is unoriented), and a
// signed-field front end (Hermite data from a distance function) beside the mesh front end.
//
// Each active voxel holds one vertex anywhere inside it (so it can sit on a crease) and flags for whether the surface
// crosses its +x, +y, +z grid line at its max corner. Each flagged line makes one quad from the four voxels around
// it. Open boundaries are kept (a torn hem stays open, thin cloth stays thin); creases stay sharp.
#include "forge/blender/ForgeMesh.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <vector>

namespace forge::blender {

struct FlexDualGrid {
    Vec3 origin{0, 0, 0};      // world position of voxel (0,0,0)'s min corner
    double voxel{0.01};        // voxel edge (m)
    std::vector<std::array<int32_t, 3>> coords;
    std::vector<Vec3> dual;    // dual vertex per voxel (world)
    std::vector<uint8_t> flags;  // bit a: the surface crosses this voxel's max-corner grid line along axis a
    std::vector<int8_t> facing;  // per voxel and axis (3 each): +1 the surface faces +a there, -1 faces -a, 0 unknown
    std::vector<float> split;    // optional per voxel (TRELLIS.2's split weight): a quad takes the diagonal whose two
                                 // voxels' weights have the larger product; empty: the diagonal whose normals agree more
};

struct FlexDualGridOptions {
    double voxel{0.004};
    double faceWeight{1.0};          // faces inside the voxel pull the vertex onto their planes
    double boundaryWeight{1.0};      // open edges pull it onto their lines (keeps torn outlines)
    double regularizationWeight{0.005};  // pull toward the mean crossing; TRELLIS uses 0.1 for training targets, but
                                         // on a 20 mm cube that leaves corners 2 mm off; 0.005 keeps them within 0.12 mm
};

// Mesh -> dual grid (QEF dual vertices). Open edges of the input are kept as open edges.
FlexDualGrid meshToFlexDualGrid(const ForgeMesh& mesh, const FlexDualGridOptions& options = {});

// Signed field -> dual grid. f(p) < 0 inside, > 0 outside; grad(p) points outward (need not be unit). The grid covers
// [lo, hi]; only cells where f changes sign along an edge become active.
FlexDualGrid fieldToFlexDualGrid(const std::function<double(const Vec3&)>& f, const std::function<Vec3(const Vec3&)>& grad,
                                 Vec3 lo, Vec3 hi, const FlexDualGridOptions& options = {});

// Dual grid -> triangles (each quad split along the diagonal whose triangles' normals agree most), oriented outward.
ForgeMesh flexDualGridToMesh(const FlexDualGrid& grid, const std::string& name = "remeshed");

// A signed field sampled on grid nodes: value at node (i, j, k) = v[(i * n[1] + j) * n[2] + k], position lo + (i, j, k) h.
// Negative inside. Values at or below -1e30 mean "no information" and are treated as outside.
struct SampledField {
    Vec3 lo{0, 0, 0};
    double h{0.01};
    int32_t n[3]{0, 0, 0};
    std::vector<float> v;
};

// Manifold dual contouring of a sampled field (Forge's addition, after Schaefer, Ju & Warren 2007): inside each cell
// the surface pieces are found from the faces (an ambiguous face is resolved by its centre value, the same way from
// both cells that share it) and every piece gets its own QEF vertex. Thin walls and close surfaces get separate
// vertices instead of a pinch, so the result is manifold and closed wherever the field is. Faces point outward.
ForgeMesh sampledFieldToManifoldMesh(const SampledField& field, const FlexDualGridOptions& options = {},
                                     const std::string& name = "surface");

// Remove connected pieces with fewer than `minFaces` faces (field noise: specks floating off the surface). Returns
// {pieces_before, pieces_removed, faces_removed}.
nlohmann::json dropSmallPieces(ForgeMesh& mesh, size_t minFaces);

// Convenience: remesh a mesh through the dual grid; report counts.
nlohmann::json flexDualRemesh(ForgeMesh& mesh, const FlexDualGridOptions& options = {});

} // namespace forge::blender
