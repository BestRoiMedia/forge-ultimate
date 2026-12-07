#pragma once
#include "forge/anatomy/AnatomyModel.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace forge::anatomy {

struct CPUGPUParityReport {
    std::string gpuDevice;
    size_t sampleCount{0};
    double maxAbsValueDiffM{0.0};
    double meanAbsValueDiffM{0.0};
    double minNormalCosineAgreement{1.0};
    bool parityPass{false};
    nlohmann::json toJSON() const;
};

struct GPURenderViewSpec {
    std::string name{"front"};
    Vec3d cameraDir{0.0, 0.0,
                    -1.0}; // camera offset direction from target in authoritative FANA world coords
    std::optional<AABB3d> customFocusBox;
    double fovDeg{18.0};        // portrait telephoto lens (0 => orthographic)
    uint32_t diagnosticMode{1}; // 0=beauty, 1=clay, 2=normal, 3=regions, 4=materials, 5=curvature,
                                // 6=thickness, 7=uncertainty
    bool includeGarments{true};
    int width{384};
    int height{480};
    int samplesPerPixel{4};
};

struct GPURenderResult {
    int width{0};
    int height{0};
    std::string gpuDevice;
    std::vector<uint8_t> bgraPixels;
};

CPUGPUParityReport verifyCPUGPUFieldParity(const EvaluatedAnatomyScene& scene,
                                           const std::vector<Vec3d>& probePoints,
                                           bool includeGarments = false);

GPURenderResult renderAnatomyViewGPU(const EvaluatedAnatomyScene& scene,
                                     const GPURenderViewSpec& view);

nlohmann::json inspectAnatomySceneGPU(const EvaluatedAnatomyScene& scene,
                                      const FanaInspectCmd& cmd);

nlohmann::json captureAnatomyVideoGPU(const CompiledFanaRecipe& baseRecipe,
                                      const FanaCaptureCmd& cmd);

} // namespace forge::anatomy
