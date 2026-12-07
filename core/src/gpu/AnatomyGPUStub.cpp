// FANA GPU rendering on platforms without Metal: not available yet (CUDA back end to come). The CPU anatomy model
// still works; GPU-only commands report a clear error.
#include "forge/anatomy/AnatomyGPU.hpp"
#include <stdexcept>

namespace forge::anatomy {
namespace {
[[noreturn]] void unavailable(const char* what) {
    throw std::runtime_error(std::string(what) + " needs Forge's GPU back end (Metal on macOS; the CUDA back end is not built yet)");
}
} // namespace
nlohmann::json CPUGPUParityReport::toJSON() const {
    return {{"gpu_device", gpuDevice}, {"sample_count", sampleCount}, {"max_abs_value_diff_m", maxAbsValueDiffM},
            {"mean_abs_value_diff_m", meanAbsValueDiffM}, {"min_normal_cosine_agreement", minNormalCosineAgreement}, {"parity_pass", parityPass}};
}
CPUGPUParityReport verifyCPUGPUFieldParity(const EvaluatedAnatomyScene&, const std::vector<Vec3d>&, bool) { unavailable("anatomy GPU parity"); }
GPURenderResult renderAnatomyViewGPU(const EvaluatedAnatomyScene&, const GPURenderViewSpec&) { unavailable("anatomy GPU render"); }
nlohmann::json inspectAnatomySceneGPU(const EvaluatedAnatomyScene&, const FanaInspectCmd&) { unavailable("anatomy GPU inspect"); }
nlohmann::json captureAnatomyVideoGPU(const CompiledFanaRecipe&, const FanaCaptureCmd&) { unavailable("anatomy GPU capture"); }
} // namespace forge::anatomy
