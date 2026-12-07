#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 2 Cards 2 & 3: Hidden-Camera UV Seam Placement, LSCM / SLIM / Quad-Strip Unwrap,
// and Multi-Density / UDIM Island Packing.
// References:
//   - Levy, Petitjean, Ray & Maillot (2002) Least Squares Conformal Maps for Automatic Texture Atlas Generation (ACM SIGGRAPH)
//   - Rabinovich, Poranne, Panozzo & Sorkine-Hornung (2017) Scalable Locally Injective Maps (SLIM, ACM TOG)
//   - Sander, Snyder, Gortler & Hoppe (2001) Texture Mapping Progressive Meshes (L2 / Linf UV stretch metric)
namespace forge::blender {

struct UVSeamOptions {
    double sharpAngleDeg{58.0};
    bool preferHiddenSides{true}; // route seams along inner limbs, under-chin, and rear midline away from +Z game camera
    bool clearExisting{false};
    nlohmann::json planDoc = nlohmann::json::object();
    nlohmann::json viewsDoc = nlohmann::json::object();
    std::string viewsBaseDir;
    std::string pictureDir;
};

nlohmann::json markUVSeams(ForgeMesh& mesh, const UVSeamOptions& opts = {});

struct UVUnwrapOptions {
    std::string method{"slim"}; // "lscm", "slim", "smart_project", "follow_active_quads", "xatlas"
    int slimIterations{8};
    bool autoMarkSeamsIfClosed{true};
    double margin{0.01};
    int minIslandFaces{12}; // islands with fewer faces merge into a neighbour (0 or 1 = off)
    double maxChartStretch{4.0}; // charts stretched more than this (L2, 1 = none) are split and unwrapped again
    std::string pictureDir;
};

nlohmann::json unwrapForgeMesh(ForgeMesh& mesh, const UVUnwrapOptions& opts = {});

struct UVPackOptions {
    int resolution{2048};
    int marginPx{8};
    bool rotateIslands{true};
    int udimTiles{1}; // >1 packs across UDIM 1001, 1002, ...
    // Optional region/material -> density multiplier (e.g. {"head": 2.0, "hands": 1.5, "cloth": 0.75})
    std::map<std::string, double> densityWeights;
    std::string pictureDir;
};

nlohmann::json packUVIslands(ForgeMesh& mesh, const UVPackOptions& opts = {});

// Render a 2D UV atlas diagnostic PNG showing UV triangles, island borders, and fill coverage.
void renderUVLayoutPNG(const ForgeMesh& mesh, const std::string& pngPath, int sizePx = 1024);

} // namespace forge::blender
