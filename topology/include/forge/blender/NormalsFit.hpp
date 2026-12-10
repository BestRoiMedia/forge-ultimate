#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <string>
#include <utility>
#include <vector>

// normals-fit: shape a layer so that, seen from each calibrated sheet view, its surface has the normals predicted
// for that view (DIR/<view>.nrm from tools/sheet_normals). On a layer with levels it runs coarse to fine through the
// levels and stores the result in them.
namespace forge::blender {
struct NormalsFitOptions {
    int iterations{120};      // conjugate-gradient steps per outer pass
    int outer{3};
    int targetSmoothPasses{2}; // edge-aware smoothing of the evidence on the mesh
    double maxTurnDeg{45};     // a target turns at most this far from the current surface per pass             // passes; visibility and targets are rebuilt between them
    double smoothFalloff{1.0}; // smoothness multiplied by this per finer level
    double smooth{1.0};       // keep the starting surface's curvature (uniform Laplacian)
    double anchor{0.2};       // pull to the starting position on the first fitted level
    double anchorFalloff{0.25}; // ... multiplied by this per finer level
    int rasterEvery{10};      // rebuild visibility every N iterations
    double step{1.0};
    double strength{1.0};     // 0..1: how far toward the evidence a face's target turns
    double minFacing{0.15};   // a view counts for a face only when the face turns at least this much toward it
    double depthSlackMm{4.0}; // a neighbour this close in depth still counts as the same surface
    double maxMoveMm{40.0};   // on the coarsest fitted level; halves per finer level
    double minMoveMm{4.0};
    bool throughLevels{true};
    // Depth detail (DIR/<view>.dep, optional): pull each visible point toward the drawing's fine form, aligned per view
    // to the model's own depth; only form finer than depthBandPx (sheet pixels) counts.
    double depthWeight{1.0};
    double depthBandPx{12.0};   // on the top level
    double depthBandGrowth{1.0}; // ... multiplied by this per coarser level
    double maxDetailMm{12.0};
    bool depthBestView{true}; // depth detail from the view facing a point most squarely only
    // finish on the top level: feature-preserving denoise (smooth regions smooth, crisp edges kept)
    int finishRounds{10};
    int finishNormalPasses{6};
    double finishSigma{0.35};
    std::string debugDir;
    // Where the drawing shows something that is not this part yet (hanging cloth made later): outlines in full-sheet
    // pixels per view; the normal and depth maps carry no information inside them.
    std::vector<std::pair<std::string, std::vector<std::array<double, 2>>>> ignoreOutlines;     // when set: per-view detail maps written here
    int fromLevel{1};
    // Fine relief in the maps is multiplied by this before fitting (1 = as predicted). Detail is the normal minus its
    // blur over detailRadiusPx sheet pixels.
    double detailGain{1.0};
    double detailRadiusPx{6.0};
    // Physical-scale screened normal anchor: when > 0 (e.g. 0.085 m), normal-direction stiffness uses physical
    // cutoff wavelength anchorLengthM instead of mesh-dependent anchor/h^2, while tangential motion stays locked.
    double anchorLengthM{0.0};
    bool dominantViewBlend{false}; // orthogonal-view priority + sharp facing^6 soft-winner + smooth grazing taper
    int silhouetteErodePx{0};      // erode normal/depth boundary & z-buffer occlusion jumps by N base sheet pixels
    bool flipNormalY{false};       // invert green channel when loading DirectX Y-down RGB normal PNGs (OpenGL +Y up is default)
    bool depthBrightIsNear{true};  // grayscale depth PNG polarity: true = bright near / dark far (Nano Banana 3 / Depth Anything), false = dark near
    // Regional map-authority weights [0..1]: control how much multi-view normal/depth maps move each zone vs
    // preserving Forge's clean underlying anatomy (1.0 = full map control, 0.0 = lock base anatomy).
    double handsFeetWeight{1.0};   // hands/wrists and feet/ankles (e.g. 0.08 protects grafted 5-fingered hands & clean slippers)
    double faceWeight{1.0};        // anterior face oval (e.g. 0.35 keeps retro cel face smooth without eye-trench distortion)
    double innerLimbWeight{1.0};   // occluded inner thighs/calves & underarms (e.g. 0.25 avoids grazing/occluded ripples)
};
nlohmann::json normalsFit(ForgeScene& scene, const std::string& layer, const nlohmann::json& views,
                          const std::string& normalsDir, const NormalsFitOptions& options = {});
// Exact 2D occlusion-aware Screened-Poisson height integration of <view>.nrm maps projected onto a manifold 3D sculpt.
nlohmann::json sculptSheetNormalsPoisson(ForgeScene& scene, const std::string& layer, const nlohmann::json& views,
                                         const std::string& normalsDir, double gainMed = 1.0, double gainFine = 1.15,
                                         const std::string& sheetPath = "");
nlohmann::json polishFeaturePreserving(ForgeMesh& mesh, int rounds = 3, int normalPasses = 3, double sigmaN = 0.25);
} // namespace forge::blender
