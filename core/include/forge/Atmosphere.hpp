#pragma once
#include "forge/Recipe.hpp"
#include "forge/SpectralAnalysis.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace forge {

struct CinematicRenderOutput {
    std::vector<uint8_t> beautyBGRA;
    std::vector<uint8_t> exposureZonesBGRA;
    std::vector<uint8_t> opticalSilhouetteBGRA;
    std::vector<uint8_t> frequencySpectrumBGRA;
    double meanLuminance{};
    double dynamicRangeStops{};
    double meanOpticalDepthTau{};
    double silhouetteReadability{};
    double imageSpectralSlopeBeta{};
    std::array<double, 11> anselZoneFractions{};
    SolvedLightRig solvedRig{};
    std::string gpu;
};

CinematicRenderOutput
renderVolumetricFrame(const RecipeResult& scene, int width, int height, Vec3 cameraDir,
                      bool computePerceptionMaps = false,
                      std::optional<std::pair<Vec3, Vec3>> customFocusBounds = std::nullopt,
                      bool studioClayOverride = false);

nlohmann::json renderCinematicSheet(const RecipeResult& scene, const std::string& outDirectory);

nlohmann::json renderPerceptionTensor(const RecipeResult& scene, const std::string& outDirectory);

nlohmann::json renderCharacterReviewSuite(const RecipeResult& scene,
                                          const std::string& outDirectory);

nlohmann::json renderSheetCompareSuite(const RecipeResult& scene, const std::string& outDirectory);

} // namespace forge
