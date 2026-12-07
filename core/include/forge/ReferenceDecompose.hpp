#pragma once
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace forge {

struct ReferenceDecomposeOptions {
    std::string outDirectory;
    std::string prefix;
    // Empty uses installed DepthAnythingV2SmallF16.mlmodelc if present, else analytic silhouette
    // ordinal depth. Pass "none" to force the deterministic local fallback without CoreML.
    std::string depthModel;
    // Empty uses installed ReferenceLine.mlmodelc if present, else native multiscale contours.
    // Pass "builtin" to force native contours without CoreML.
    std::string lineModel;
    bool writeFinisherPasses{true};
};

// Stage 1-3 Reference Decomposer & Original-Reference Detail Finisher (macOS ImageIO/CoreML).
// Converts a finished reference image into pixel-registered passes:
//   - clay   (8-bit sRGB matte gray clay, provenance="estimated", stripes/dirt suppressed, dark
//             cloth folds Weber-boosted)
//   - albedo (8-bit sRGB chromaticity-locked intrinsic base color, provenance="estimated")
//   - normal (16-bit RGB camera-space surface normals, provenance="estimated", space="camera")
//   - depth  (16-bit gray relative ordinal depth, provenance="estimated", encoding="relative",
//             near="bright" -- never promoted to linear_meters)
//   - lines  (8-bit RGBA black_alpha structural line plate gated against clay/normal/depth)
// Plus Stage-3 Original-Reference Finisher maps:
//   - detail_normal (16-bit RGB sub-millimeter micro-relief recovered from original art)
//   - roughness     (8-bit linear gray specular/roughness cues from original art)
nlohmann::json decomposeReferenceImage(const std::string& sourceImage,
                                       const ReferenceDecomposeOptions& options);

// Decompose every view in a reference board (version 1), write registered pass PNGs beside or
// under passesDirectory, attach estimated passes without overwriting any existing rendered or
// captured passes, validate with compileReferenceMarkup, and write outBoardPath atomically if set.
nlohmann::json decomposeReferenceBoard(const std::string& boardPath,
                                       const std::string& outBoardPath = {},
                                       const std::string& passesDirectory = {},
                                       const ReferenceDecomposeOptions& options = {});

// Metrological guard for two-face cloth rim/cuff measurements in a calibrated orthographic view:
// apparent pixel span between resolved outer and inner cloth faces bounds true normal wall
// thickness from above (thickness_upper_bound_mm >= true_normal_thickness_mm when slanted to the
// sightline), distinct from single-edge layer separation and garment design priors.
nlohmann::json measureReferenceRimThicknessUpperBound(const nlohmann::json& cameraSpec,
                                                      const nlohmann::json& evidence);

} // namespace forge
