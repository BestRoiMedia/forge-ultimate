#pragma once
#include "forge/BioEntity.hpp"
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

struct ReferenceImage {
    std::string id;
    std::string viewRole{"front"}; // front, side, back, closeup
    std::string path;
    int width{256};
    int height{256};
    std::vector<uint8_t> rgba;       // width * height * 4 (R, G, B, A in sRGB)
    std::vector<uint8_t> fgMask;     // 0 or 1
    std::vector<uint8_t> layerClass; // 0=bg, 1=skin, 2=garment, 3=hair
    std::array<int, 4> imageRect{}; // decoded x, y, width, height; empty uses the entire raster
};

struct ReferenceAnalysis {
    std::string id;
    std::string viewRole{"front"};
    int width{256};
    int height{256};
    int bboxMinX{0}, bboxMinY{0}, bboxMaxX{0}, bboxMaxY{0};
    double foregroundCoverage{0.0};
    // Normalized [0..1] vertical landmark Y (0 = top of bbox, 1 = bottom of bbox) & width ratios
    double crownY{0.0};
    double eyesY{0.075};
    double chinNeckY{0.135};
    double shouldersY{0.20};
    double waistObiY{0.44};
    double hipsY{0.54};
    double kneesY{0.76};
    double anklesY{0.98};
    double headToHeightRatio{0.135};
    double shoulderToHeightRatio{0.26};
    double waistToHeightRatio{0.18};
    double hemFlareToHeightRatio{0.32};
    // Layer pixel fractions within foreground
    double skinPixelFraction{0.0};
    double garmentPixelFraction{0.0};
    double hairPixelFraction{0.0};
    // Camera perspective estimate
    double estimatedFovDeg{38.0};
    double estimatedYawDeg{0.0};
    double estimatedElevationDeg{8.0};
    // Explicit uncertainty tracking
    double shadowAmbiguityFraction{0.0};
    double boundaryUncertaintyFraction{0.0};
    double posteriorHiddenFraction{0.50};
    double overallConfidence{0.65};
    std::vector<std::string> uncertainRegions;
    std::vector<double> widthProfile32; // 32-slice normalized horizontal silhouette width profile
};

struct MultiViewConsistencyReport {
    size_t viewsProvided{0};
    bool hasFront{false};
    bool hasSide{false};
    bool hasBack{false};
    bool hasCloseup{false};
    double heightMismatchRatio{0.0};
    double widthMismatchRatio{0.0};
    double visualHullOccupiedFraction{0.0};
    double inferredHiddenFraction{0.0};
    double contradictionScore{0.0}; // 0.0 = consistent, > 0.06 = cross-view contradiction
    bool consistent{true};
    std::vector<std::string> notes;
};

struct IntrinsicAppearance {
    std::array<float, 3> skinAlbedoSRGB{0.74f, 0.54f, 0.43f};
    float skinRoughness{0.44f};
    float skinSubsurfaceWeight{0.35f};
    std::array<float, 3> garmentAlbedoSRGB{0.18f, 0.23f, 0.34f};
    float garmentRoughness{0.76f};
    std::array<float, 3> hairAlbedoSRGB{0.10f, 0.08f, 0.07f};
    float hairRoughness{0.40f};
    double bakedShadowRemovedFraction{0.0};
    double specularHighlightRemovedFraction{0.0};
};

struct ReferenceFitReport {
    std::string referenceId;
    double initialIoU{0.0};
    double fittedIoU{0.0};
    double mismatch{1.0}; // 1.0 - fittedIoU
    double chamferErrorNorm{0.0};
    int iterations{0};
    BioEntitySpec fittedSpec;
    nlohmann::json parameterDeltas;
};

ReferenceImage loadReferenceImage(const std::string& path, const std::string& id = "ref",
                                  const std::string& roleHint = "", int targetSize = 256);

ReferenceImage loadReferenceImage(const std::string& path, const std::string& id,
                                  const std::string& roleHint, int targetSize, double fill);

ReferenceAnalysis analyzeReference(ReferenceImage& img);

MultiViewConsistencyReport
reconstructConsistentViews(const std::vector<ReferenceImage>& views,
                           const std::vector<ReferenceAnalysis>& analyses);

IntrinsicAppearance reconstructIntrinsicAppearance(const ReferenceImage& img,
                                                   const ReferenceAnalysis& analysis);

ReferenceFitReport fitBioEntityToReference(const BioEntitySpec& initialSpec,
                                           const ReferenceImage& frontImg,
                                           const ReferenceAnalysis& frontAnalysis,
                                           const ReferenceImage* optionalSideImg = nullptr,
                                           const ReferenceAnalysis* optionalSideAnalysis = nullptr);

// Rasterize a 3D Mesh silhouette from a perspective camera into a binary mask (w x h) aligned to
// a target reference bounding box, returning foreground mask & depth buffer.
void rasterizeMeshSilhouetteAligned(const Mesh& mesh, double yawDeg, double elevationDeg,
                                    double fovDeg, int w, int h, int refMinX, int refMinY,
                                    int refMaxX, int refMaxY, std::vector<uint8_t>& outMask);

nlohmann::json referenceAnalysisToJSON(const ReferenceAnalysis& a);
nlohmann::json multiViewConsistencyToJSON(const MultiViewConsistencyReport& r);
nlohmann::json intrinsicAppearanceToJSON(const IntrinsicAppearance& a);
nlohmann::json referenceFitToJSON(const ReferenceFitReport& r);

} // namespace forge
