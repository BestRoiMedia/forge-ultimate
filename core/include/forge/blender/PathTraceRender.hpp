#pragma once
#include <nlohmann/json.hpp>
#include <string>

// Clean-room Phase 5 Card 4:
//   - `render --path-trace` + OpenEXR — Apple Silicon Metal hardware ray-traced multi-bounce
//     Monte Carlo path tracer (GGX VNDF microfacet + cosine diffuse + NEE soft area lights +
//     Russian Roulette), two-buffer empirical Monte Carlo noise estimator, OIDN / Albedo-Normal
//     Edge-Avoiding A-Trous Wavelet Denoiser, and 16/32-bit linear OpenEXR + ACES PNG writer.
// References:
//   - Kajiya (1986), The Rendering Equation (ACM SIGGRAPH)
//   - Walter et al. (2007), Microfacet Models for Refraction through Rough Surfaces (EGSR)
//   - Heitz (2018), Sampling the GGX Distribution of Visible Normals (JCGT)
//   - Dammertz et al. (2010), Edge-Avoiding A-Trous Wavelet Transform for GI Filtering (HPG)
//   - Industrial Light & Magic OpenEXR 2.0 Scanline File Format Specification
namespace forge::blender {

struct PathTraceOptions {
    int width{960};
    int height{1080};
    int samples{64};
    int maxBounces{4};
    double yawDeg{28.0};
    double pitchDeg{10.0};
    double fovDeg{32.0};
    bool orthographic{false};   // crisp MagicaVoxel-style isometric / orthographic camera when true
    int clipIndex{-1};          // optional animation clip index to pose before rendering
    double clipTimeSeconds{0.0};
    bool groundCatcher{true};   // matte studio shadow-catching floor under model bounds
    bool denoise{true};         // OIDN (if installed) or Albedo+Normal A-Trous wavelet denoiser
    std::string exrPath;        // optional 16/32-bit linear OpenEXR output path
    int exrBits{16};            // 16 (`HALF`) or 32 (`FLOAT`)
    std::string pictureDir;
};

nlohmann::json renderPathTracedGLB(const std::string& inputGlb,
                                   const std::string& outputPng,
                                   const PathTraceOptions& opts = {});

// Verify an OpenEXR file written by `renderPathTracedGLB` (header + finite non-empty pixels)
bool verifyOpenExrFile(const std::string& exrPath, int& outWidth, int& outHeight, int& outPixelType);

} // namespace forge::blender
