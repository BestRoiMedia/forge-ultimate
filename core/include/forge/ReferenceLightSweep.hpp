#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct RakingLightSweepOptions {
    std::string glbPath;
    std::string outVideoPath;
    std::string outStripPath;
    std::string outReportPath;

    // Camera framing (orthographic locked camera in world metres; defaults frame upper torso/shell)
    std::array<double, 3> centerM{0.0, 1.32, 0.0};
    std::array<double, 3> towardCamera{0.0, 0.0, -1.0};
    std::array<double, 3> up{0.0, 1.0, 0.0};
    double orthoWidthM{1.040};
    int width{768};
    int height{704};
    int frames{72};
    int fps{24};

    // Optional ROI [x0, y0, x1, y1] in pixels to track highlight travel & groove shadow persistence
    bool hasProbeROI{false};
    std::array<int, 4> probeROIPx{370, 296, 422, 318};
};

// Render a locked-camera plain matte-gray clay sequence in native Metal (<metal_raytracing> BVH
// crisp shadows + 16-ray cavity AO + satin-clay GGX lip sheen) while sweeping a directional key
// light across the model so highlights travel over beveled lips while recessed grooves stay dark.
nlohmann::json renderRakingLightClaySweep(const RakingLightSweepOptions& options);

// JSON-driven wrapper for CLI and JSON-lines agent sessions.
nlohmann::json renderRakingLightClaySweepJSON(const nlohmann::json& request,
                                              const std::string& baseDir = "");

} // namespace forge
