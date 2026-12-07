#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct LoftOptions {
    std::string viewsPath; // optional VIEWS.json for silhouette clamping and vertex-colour seeding
    std::string baseDir;   // base directory for resolving image paths in VIEWS.json
};

// Smooth swept Fourier-cross-section blended forms from traced station curves or 3D spines
// (four-legged animals, birds, winged monsters, arachnids, organic creatures).
// Compatible with 2D traced station arrays [side_x_px, side_y_px, deep_r_px, across_off_px, across_r_px]
// as well as Fourier section harmonics (ak/bk) and 3D metric control points.
nlohmann::json loftFromReference(const nlohmann::json& spec, const std::string& outputPath,
                                 const LoftOptions& options = {});

} // namespace forge
