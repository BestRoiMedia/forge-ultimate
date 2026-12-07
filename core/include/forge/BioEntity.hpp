#pragma once
#include "forge/Semantic.hpp"
#include <array>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

namespace forge {

struct BioSculptSpec {
    double eyelids{0.20};         // -1..+1 palpebral fold & supratarsal crease prominence
    double lips{0.20};            // -1..+1 vermilion fullness & cupid's bow definition
    double cheekbones{0.30};      // -1..+1 zygomatic arch projection
    double nose{0.25};            // -1..+1 nasal bridge & tip projection
    double jaw{0.25};             // -1..+1 mandibular angle & chin definition
    double ears{0.20};            // -1..+1 bilateral auricular helix & lobe prominence
    double fingers{0.55};         // 0..1 5-digit phalanx curl (0 = open palm, 1 = tight grip)
    double muscleTone{0.55};      // 0..1 inter-muscular groove sharpness
    double subcutaneousFat{0.25}; // 0..1 adipose smoothing over skeletal landmarks
    double headScale{1.0};        // 0.75..1.30 cranial proportion multiplier
    double shoulderScale{1.0};    // 0.75..1.35 biacromial breadth multiplier
    double hipScale{1.0};         // 0.75..1.35 pelvic breadth multiplier
    double waistScale{1.0};       // 0.75..1.30 lumbar/obi waist breadth multiplier
    std::set<std::string> protectedRegions{"eyes", "grip", "joints", "soles"};
};

struct BioEntitySpec {
    double heightM{1.78};
    double build{0.52};        // 0.0 = lithe/lean, 0.5 = athletic, 1.0 = heavy/muscular
    std::string pose{"guard"}; // stance, guard, strike, stride, meditate
    double exertion{0.35};     // 0.0..1.0 cardio-respiratory & muscle tone drive
    bool hasExplicitGaze{false};
    Vec3 gazeTarget{0.0, 1.62, -2.5};
    std::string skinMaterial{"bio_skin"};
    std::string garment{"gi_hakama"}; // none, tunic, gi_hakama, haori_cloak
    std::string garmentMaterial{"indigo_linen"};
    double garmentFlare{1.0};   // 0.6..1.6 skirt/hakama silhouette flare multiplier
    double seamReliefM{0.0028}; // stitched seam welt relief height (m)
    double clothThicknessM{0.0035};
    double obiTension{0.60};       // 0..1 waist cinch tension driving radial gather folds
    std::string hair{"windswept"}; // none, topknot, flowing, windswept, short_cropped
    std::string hairMaterial{"hair_melanin"};
    double hairDensity{1.0}; // 0.3..2.0 groomed clump density multiplier
    bool hasExplicitHairDir{false};
    Vec3 hairDirection{0.0, -0.35, 0.90};
    double hairClumpTightness{0.72}; // 0..1 sub-strand tip cohesion
    Vec3 wind{0.35, 0.0, 0.65};
    double timeSeconds{0.0};
    BioSculptSpec sculpt{};
};

struct BioPlausibilityReport {
    bool zmpBalanced{true};
    double zmpSupportMarginM{};
    double maxMuscleVolumeErrorRatio{};
    double peakMuscleBulgeRatio{1.0};
    double gazeVergenceErrorDeg{};
    double eyelidPitchTrackRatio{};
    double blinkClosure{};
    double breathLungPhase{};
    double garmentSkinPenetrationM{};
    double hairSkinPenetrationM{};
    double protectedRegionDriftM{};
    size_t compressionWrinkleVertices{};
    size_t seamWeltVertices{};
    size_t strandClumps{};
    size_t articulatedDigits{};
    size_t activeMuscleVolumes{};
    size_t canonicalVertexCount{};
    size_t canonicalTriangleCount{};
    bool topologyLocked{true};
    bool bodyWatertight{true};
    double fittedReferenceIoU{};
    bool hasReferenceFit{false};
    size_t violationCount{};
    bool valid{true};
    std::string hint;
};

struct BioEntityResult {
    Asset asset;
    BioPlausibilityReport report;
    nlohmann::json genomeJSON;
};

BioSculptSpec bioSculptFromJSON(const nlohmann::json& j);
nlohmann::json bioSculptToJSON(const BioSculptSpec& s);

BioEntityResult synthesizeBioEntity(const BioEntitySpec& spec);

nlohmann::json bioPlausibilityToJSON(const BioPlausibilityReport& r);

} // namespace forge
