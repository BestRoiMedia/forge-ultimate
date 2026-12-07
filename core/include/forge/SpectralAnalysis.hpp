#pragma once
#include "forge/Core.hpp"
#include "forge/Materials.hpp"
#include <array>
#include <map>
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

struct AtmosphereSpec {
    std::string preset{
        "none"}; // none, chiaroscuro, golden_hour, moonlit_fog, overcast, shrine_incense
    bool solveLighting{true};
    float density{0.045f};      // extinction coefficient sigma_t (m^-1)
    float heightFalloff{0.55f}; // vertical mist falloff (m^-1)
    float anisotropy{0.72f};    // Henyey-Greenstein Mie forward scattering g in [-0.9, 0.92]
    std::array<float, 3> fogColor{0.68f, 0.75f, 0.86f};
    float plumeAmplitude{0.35f}; // 3D curl-advected heterogeneous mist/incense turbulence
    float plumeScale{1.4f};
    int giBounces{1}; // 0 = direct+sky, 1 = 1-bounce path-traced indirect GI
    bool hasExplicitSunDir{false};
    Vec3 sunDirection{-0.48, 0.72, -0.50};
    float sunKelvin{5200.0f};
    float sunIntensity{3.2f};
    float targetContrast{3.8f};    // desired lit-to-shadow luminance ratio
    float minRimSeparation{0.22f}; // minimum silhouette figure-ground Weber contrast
    float bloom{0.18f};
};

struct SolvedLightRig {
    Vec3 keyDir{-0.48, 0.72, -0.50};
    std::array<float, 3> keyRadiance{3.2f, 3.0f, 2.75f};
    Vec3 rimDir{0.58, 0.42, 0.69};
    std::array<float, 3> rimRadiance{1.35f, 1.55f, 1.85f};
    std::array<float, 3> skyZenith{0.26f, 0.34f, 0.48f};
    std::array<float, 3> groundBounce{0.10f, 0.08f, 0.06f};
    float exposureScale{1.0f};
    double achievedContrastRatio{3.8};
    double achievedRimSeparation{0.30};
    double backgroundFogLuminance{0.12};
    double crushedShadowFraction{0.0};
    double clippedHighlightFraction{0.0};
    size_t violationCount{0};
    bool valid{true};
    std::string hint;
};

struct DetailSpectrumReport {
    double macroEnergy{};
    double mesoEnergy{};
    double microEnergy{};
    double spectralSlopeBeta{}; // P(f) ~ 1 / f^beta; natural masterworks lie in [1.1, 3.2]
    double restAreaFraction{};  // fraction of calm low-curvature surface for visual rest
    size_t sharp90CornerEdges{};
    size_t sculptedMesoEdges{};
    size_t violationCount{};
    bool valid{true};
    std::string hint;
};

std::array<float, 3> kelvinToLinearRGB(double kelvin);

AtmosphereSpec applyAtmospherePreset(const AtmosphereSpec& raw);
nlohmann::json atmosphereToJSON(const AtmosphereSpec& spec);
AtmosphereSpec atmosphereFromJSON(const nlohmann::json& j);

SolvedLightRig
solveInverseLightingRig(const Mesh& sceneMesh, const AtmosphereSpec& rawSpec,
                        const std::map<std::string, LayeredMaterialDef>& customMats = {},
                        Vec3 cameraForward = {-0.58, -0.38, 0.72});

DetailSpectrumReport
analyzeDetailSpectrum(const Mesh& sceneMesh,
                      const std::map<std::string, LayeredMaterialDef>& customMats = {});

} // namespace forge
