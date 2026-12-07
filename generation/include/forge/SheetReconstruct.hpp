#pragma once
#include "forge/Core.hpp"
#include "forge/Semantic.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <array>
#include <map>
#include <vector>

namespace forge {

struct SheetPanel {
    int index{0};
    std::string role{"unknown"}; // front, side_left, side_right, three_quarter, low_angle,
                                 // macro_eyes, macro_profile, macro_jaw, macro_ear
    int width{0};
    int height{0};
    std::vector<float> gray;     // [0..1] sRGB luminance (width * height)
    std::vector<uint8_t> rgba;   // width * height * 4
    std::vector<uint8_t> fgMask; // 1 = figure clay, 0 = studio backdrop (for non-macro panels)
    int bboxMinX{0}, bboxMinY{0}, bboxMaxX{0}, bboxMaxY{0};
    double symmetryScore{0.0};
    bool touchesAllBorders{false};
};

struct SheetReconstructOptions {
    std::string turnaroundSheetPath;
    std::map<std::string,std::string> referenceImages; // explicit semantic roles bypass heuristic panel classification
    std::string detailSheetPath; // optional 4-panel macro details sheet
    std::string landmarkAtlasPath; // optional calibrated multi-view annotation report
    std::string rearReferencePath; // optional posterior silhouette; generated/inferred provenance
    double targetHeightM{0.42};  // e.g. 0.42m bust height (or 0.25m head height)
    int gridResolution{168};     // high-res narrow-band SDF vertical resolution (96..256)
    double reliefStrength{1.0};  // multiplier for Screened-Poisson SfS + macro crease relief
    bool keepPedestal{true};     // preserve sculpted base plinth if present in reference
    std::string material{"stone"};
};

// Raw field before ANY isosurface extraction. Samples are x-fastest, then z, then y.
// This is a sampled level set, not a certified Euclidean distance field.
struct SheetImplicitVolume {
    int nx{0}, ny{0}, nz{0};
    Vec3 lo{}, hi{};
    double eyeHeightM{0};
    std::array<double,4> frontUV{}; // u=sx*x+ox; v=sy*y+oy
    std::vector<float> values;
    int detailWidth{},detailHeight{};
    std::vector<float> frontReliefM;
    std::vector<std::string> usedSources;
};
SheetImplicitVolume reconstructImplicitFromReferenceSheets(const SheetReconstructOptions& opts);

struct SheetFidelityReport {
    size_t turnaroundPanelsDetected{0};
    size_t detailPanelsDetected{0};
    double frontSilhouetteIoU{0.0};
    double sideSilhouetteIoU{0.0};
    double threeQuarterSilhouetteIoU{0.0};
    double meanSilhouetteMismatch{1.0}; // 1.0 - weighted mean IoU
    double frontShadingCorrelation{0.0};
    bool watertight{true};
    size_t vertices{0};
    size_t triangles{0};
    bool valid{true};
    std::string hint;
};

struct SheetReconstructResult {
    Asset asset;
    SheetFidelityReport report;
    std::vector<SheetPanel> turnaroundPanels;
    std::vector<SheetPanel> detailPanels;
};

// Automatically split a 1xN (or single) ImageGen reference sheet at native resolution and classify
// each panel (front, side_left/right, three_quarter, low_angle, or macro_* crops).
std::vector<SheetPanel> loadAndSplitReferenceSheet(const std::string& imagePath,
                                                   bool isMacroDetailSheet = false);

// Reconstruct a closed watertight high-resolution 3D sculpt directly from an ImageGen turnaround
// sheet (and optional macro detail sheet) via exact Front+Side+3/4 visual-hull profile carving +
// Screened-Poisson Shape-from-Shading normal integration + macro eye/nose/jaw/ear fusion.
SheetReconstructResult reconstructFromReferenceSheets(const SheetReconstructOptions& opts);

nlohmann::json sheetFidelityToJSON(const SheetFidelityReport& r);

} // namespace forge
