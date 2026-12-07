#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

// Density field for remeshing (ZBrush plan P1). ZBrush lets a person paint density as colour (white 1x, red up to
// 4x, cyan down to 1/4) and turns the paint back into a number; Forge writes the number directly, from things the
// agent knows: surface curvature, named regions (face, hands, joints picked with `select`), and optionally an old
// ZBrush-style colour paint. The result is the point attribute `density` read by `tessimate` and `density-remesh`.
namespace forge::blender {

struct DensityOptions {
    std::string attr{"density"};
    double base{1.0};
    double curvature{0.0};                                  // 0 = off; 1 = up to 2x where one edge turns 45 degrees
    double curvatureEdgeMm{10.0};                           // edge length the curvature is judged at
    std::vector<std::pair<std::string, double>> regions;    // point region name -> multiplier
    bool fromColor{false};                                  // ZBrush convention from the point colour attribute
    double minDensity{0.25};
    double maxDensity{4.0};
    int smoothPasses{3};                                    // soften steps between regions
};

nlohmann::json buildDensityField(ForgeMesh& mesh, const DensityOptions& opts, const std::string& picturePath = "");

} // namespace forge::blender
