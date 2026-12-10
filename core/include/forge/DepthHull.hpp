#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct DepthHullOptions {
    std::string meshLayer{"character"};
    bool depthBrightIsNear{true};   // Nano Banana / Depth Anything convention: bright = near camera
    bool deslabArms{true};          // convert torso-overlapped A-pose slab arms into slender cylinders
    bool roundBoxCorners{true};     // round 45-deg 3-view orthogonal visual-hull prism corners
    bool carveDepthEnvelope{true};  // use front/rear normalized depth to carve chin/waist/torso volume
    double armAspectRatio{0.96};    // front-to-back Z radius / XY arm radius (0.96 = clean organic cylinder)
    double cornerRoundStrength{0.65}; // 0..1 superellipse rounding on torso/legs/skirt
    double depthCarveStrength{0.55};  // 0..1 macroscopic front/rear depth-envelope carving weight
    int smoothPasses{12};           // Taubin smoothing passes after volume carving
};

// Upgrades a 3-view visual-hull base mesh using Nano Banana / Depth Anything multi-view depth maps:
// eliminates torso-occluded Popeye slab arms, rounds sharp 45-deg visual-hull corners, and carves
// macroscopic front/rear depth concavities (under-chin, collarbone, waist) while keeping topology watertight.
nlohmann::json depthCarveGLB(const std::string& inputGLB,
                             const std::string& outputGLB,
                             const std::string& viewsJsonPath,
                             const std::string& mapsDir,
                             const DepthHullOptions& options = {});

struct FaceProjectOptions {
    double yMinFrac{0.822};       // lower chin Y fraction of character height (auto-refined from mesh)
    double yMaxFrac{0.935};       // upper hairline/forehead Y fraction of character height
    double halfWidthFrac{0.056};  // face oval half-width fraction of character height
    double minNormalZ{0.28};      // only project onto anterior front-facing face triangles
    double feather{0.26};         // C1 elliptical edge feather width (0..0.5)
    bool matchSkinTone{true};     // harmonize portrait skin tint with character neck/body skin
    int minTexSize{2048};         // upscale baseColor texture if smaller than minTexSize
    double scaleX{1.0};           // optional horizontal framing tweak
    double scaleY{1.0};           // optional vertical framing tweak
    double offsetY{0.0};          // optional vertical offset in face-height fractions (+ moves portrait up)
};

// Projects a high-resolution (e.g. 1024x1024) front-facing portrait directly into the anterior face UV
// texels of a painted/rigged GLB with automatic skin-oval detection, color harmonization, and C1 feathering.
nlohmann::json projectFaceCloseupGLB(const std::string& inputGLB,
                                     const std::string& outputGLB,
                                     const std::string& faceImagePath,
                                     const FaceProjectOptions& options = {});

} // namespace forge
