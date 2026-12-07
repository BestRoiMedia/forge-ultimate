#pragma once
#include "forge/Core.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>
namespace forge {
struct UVMetrics {
    uint32_t atlasWidth{};
    uint32_t atlasHeight{};
    uint32_t chartCount{};
    uint32_t paddingPixels{};
    double uvCoverageRatio{};
    double overlapRatio{};
    double maxStretch{};
    double achievedTexelDensityPxPerM{};
    size_t nanTangents{};
    bool valid{};
};

struct UnwrappedMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<std::array<float, 2>> uvs;
    std::vector<std::array<float, 4>> tangents;
    std::vector<uint32_t> triangles;
    std::vector<std::string> faceMaterials;
    // For each output vertex: the input vertex it came from. Output triangle t is input triangle t (winding may be
    // fixed by xatlas, so match corners by vertex).
    std::vector<uint32_t> sourceVertex;
    UVMetrics metrics;
};

// xatlas chart growth. Defaults are xatlas's own; looser values (higher maxCost, lower normalSeamWeight, more
// iterations) give fewer, larger charts on folded or noisy surfaces.
struct UnwrapChartTuning {
    float maxCost{2.0f};
    float normalSeamWeight{8.0f};
    uint32_t maxIterations{1};
};
UnwrappedMesh unwrapMeshUV(const Mesh& input, uint32_t resolution = 1024,
                           uint32_t paddingPixels = 6, const UnwrapChartTuning& tuning = {});
// For very large meshes (millions of triangles, e.g. a model at subdivision-level density): unwrap a reduced copy
// (about `proxyTriangles`), then give every full-resolution triangle the chart of the nearest reduced triangle and
// every corner the UV of the nearest point within that chart, so charts stay continuous. Meshes up to 1.3x
// `proxyTriangles` are unwrapped directly. Same output as unwrapMeshUV.
UnwrappedMesh unwrapLargeMeshUV(const Mesh& input, uint32_t resolution = 1024, uint32_t paddingPixels = 6,
                                size_t proxyTriangles = 90000);
} // namespace forge
