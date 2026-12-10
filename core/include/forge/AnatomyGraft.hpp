#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct AnatomyGraftOptions {
    std::string meshLayer{"character"};
    bool graftHands{true};
    bool graftFeet{true};
    int digits{5};                  // 3, 4, or 5 separated fingers per hand
    std::string footStyle{"slipper"}; // "slipper" | "bare" | "boot"
    double fingerCurlDeg{14.0};     // gentle relaxed natural curl per phalanx
    double fingerSpreadDeg{5.5};    // subtle separation gap between adjacent fingers
    double handScale{1.0};          // optional multiplier on auto-measured hand dimensions
    double footScale{1.0};          // optional multiplier on auto-measured foot dimensions
};

// Replaces blobby visual-hull hands and foreshortened lumpy feet on a humanoid base mesh with
// clean, watertight procedural Manifold 5-fingered (or 3/4-fingered) hands and flat-grounded
// anatomical feet/slippers, auto-fitted to the character's measured wrist/ankle frames.
nlohmann::json anatomyGraftGLB(const std::string& inputGLB, const std::string& outputGLB,
                               const AnatomyGraftOptions& options = {});

} // namespace forge
