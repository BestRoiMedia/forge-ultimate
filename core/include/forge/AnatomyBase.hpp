#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct AnatomyBaseOptions {
    std::string meshLayer{"character"};
    std::string style{"anime"};        // "anime" | "realistic"
    std::string footStyle{"slipper"};  // "slipper" | "bare" | "boot"
    int digits{5};                     // 3, 4, or 5 separated fingers per hand
    bool includeHairShell{true};       // fit separate sculpted hair volume above & behind face oval
    bool hollowSkirt{true};            // carve real hollow underside recess when flared garment hem is detected
    double heightM{0.0};               // 0 = read height_m from views.json (default 1.66 m)
};

// Generates a 100% watertight, cleanly proportioned, round-limbed parametric humanoid/anime base mesh
// fitted directly to calibrated turnaround silhouettes (`views.json`), with slender cylindrical A-pose
// arms, clean oval face & neck, separate hair volume, separated legs, and auto-grafted N-fingered hands
// and flat-grounded feet — zero 3-view visual-hull slabbing or 45-degree box corners.
nlohmann::json buildAnatomyBaseGLB(const std::string& viewsJsonPath,
                                   const std::string& outputGLB,
                                   const AnatomyBaseOptions& options = {});

} // namespace forge
