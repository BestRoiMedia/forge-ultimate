#pragma once
#include "forge/ReferenceHull.hpp"
#include "forge/ReferenceReview.hpp"
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

struct ProposePlanOptions {
    double coarseVoxelMm{8.0};
    int targetRegionsPerView{52};
    int overlayZoom{3};
    bool buildCoarseHull{true};
};

struct EquipmentReliefPreset {
    std::string kind;
    double primaryMm{};      // crown, lift, thickness, or welt amplitude (mm)
    double secondaryMm{};    // groove, recess, embed, or lip-gap amplitude (mm)
    double scaleFactor{};    // normalized multiplier relative to 1.78 m character height
};

struct MaterialLockoutPreset {
    std::string materialClass;
    std::string paintMaterial; // mapped base name for reference-paint ("skin", "cloth", "leather", "wood", "bone", "metal")
    double roughness{0.72};
    double metallic{0.0};
    double specularWeight{0.35};
    bool isMetal{false};
};

// Height-normalized + local-shading-contrast-modulated physical relief preset.
EquipmentReliefPreset equipmentReliefPreset(const std::string& kind, double heightM = 1.78,
                                            double localContrast01 = 0.5, double reliefScale = 1.0);

// Semantic dielectric vs. metallic PBR lockout table (prevents bright dielectric paint from turning metallic).
MaterialLockoutPreset materialLockoutPreset(const std::string& materialClass);

// Partition one calibrated view into closed, edge-snapped Set-of-Mark candidate regions (`1..N`),
// optionally writing an annotated `[ID]` badge overlay PNG and returning per-pixel region IDs (`0` = outside).
nlohmann::json segmentViewRegions(const ReviewView& view, int targetRegions = 52,
                                  std::vector<int>* outLabelMap = nullptr,
                                  const std::string& overlayPngPath = "", int overlayZoom = 3);

// Detect contour T-junctions and double-T amodal continuations across adjacent regions in `labelMap`,
// returning directed `behind -> in_front` edges, amodal segment pairs, and a topological `order_back_to_front`.
nlohmann::json inferViewOverlapGraph(const ReviewView& view, const std::vector<int>& labelMap,
                                     const nlohmann::json& regionsJson,
                                     const std::string& crossingsOutDir = "");

// Triangulate out-of-plane `depth_mm` for a `front` region polygon using horizontal disparity in an
// oblique (`three-quarter`, ~20..65 deg) view relative to a coarse 3D hull, with occlusion detection & prior fallback.
nlohmann::json solveStereoRegionDepth(const ReviewView& frontView, const ReviewView& obliqueView,
                                      const ReviewScene& coarseHull,
                                      const std::vector<std::array<double, 2>>& frontOutlineSheetPx,
                                      double priorDepthMm = 34.0);

// Fit a rigid straight 3D back-carry axis `[top_z_m, bottom_z_m]` clearing `coarseHull` by >= `minClearanceMm`,
// honoring exposed profile upper/lower tip observations when available, and placing crossing rear retainer bands
// (even when occluded in profile) tangent to both the hull and carried weapon axis.
nlohmann::json solveHullTangentBackCarry(const ReviewScene& coarseHull, const ReviewCamera& rearCam, int rearCropX, int rearCropY,
                                         const std::vector<std::array<double, 4>>& rearRingsSheetPx,
                                         const nlohmann::json& rearRetainerBands = nlohmann::json::array(),
                                         const ReviewCamera* profileCam = nullptr, int profCropX = 0, int profCropY = 0,
                                         const nlohmann::json& profileEndpointsPx = nlohmann::json::object(),
                                         double minClearanceMm = 3.5);

// Detect `arms_down` vs. `arms_out` on a front turnaround view and trace Dijkstra shortest-valley
// `keep_clear` parting seams from the armpit crease to the lower hand/hip concavity notch.
nlohmann::json traceArmPartingSeams(const ReviewView& frontView, const std::vector<int>& labelMap = {},
                                    const std::string& overlayPngPath = "", int overlayZoom = 3);

// Synthesize continuous, shape-preserving front/profile cross-section tubes (`body_sections`) separating
// torso, optional dorsal shell, head/hood, muzzle/face, left & right arms, pelvis, and left & right legs/feet.
nlohmann::json synthesizeBodySections(const std::vector<ReviewView>& views,
                                      const nlohmann::json& parting = nlohmann::json::object(),
                                      const nlohmann::json& viewProposals = nlohmann::json::array());

// Stage 1 CLI / API: Segment all turnaround views into numbered Set-of-Mark overlays, synthesize `body_sections`,
// carve a shelf-free coarse hull, derive independent multi-owner equipment contours + expected coverage contracts,
// and write `proposal.json` + `expected-owners.json` + `labels-template.json` + visual overlays into `outDir`.
nlohmann::json proposeCharacterPlan(const std::string& sheetPath, const SheetViewsOptions& viewsOpts,
                                    const std::string& outDir, const ProposePlanOptions& opts = {});

// Stage 2 CLI / API: Compile symbolic AI decisions (`labels.json` referencing candidate region IDs, split sub-contours,
// material classes, and parting IDs) into a complete `plan.json` ready for `model-from-sheet --plan`.
nlohmann::json compileCharacterPlan(const std::string& proposalDir, const nlohmann::json& labelsDoc,
                                    const std::string& outPlanPath = "");

// End-to-end blind automatic planner: runs `proposeCharacterPlan` + `compileCharacterPlan` from the sheet alone.
nlohmann::json autoPlanCharacterFromSheet(const std::string& sheetPath, const SheetViewsOptions& viewsOpts,
                                          const std::string& outDir, const std::string& outPlanPath = "",
                                          const ProposePlanOptions& opts = {});

} // namespace forge
