#pragma once
// Image -> closed mesh with Forge's own inference engine (TripoSG: DINOv2 -> rectified-flow transformer -> VAE decoder)
// and Forge's manifold dual-contouring mesher. No Python at run time.
#include "forge/blender/ForgeMesh.hpp"
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge::ai {

struct ShapeFromImageOptions {
    std::string weightsDir;  // TripoSG folder: image_encoder_dinov2/, transformer/, vae/
    int steps{50};
    float guidance{7.0f};
    uint64_t seed{0};
    int resolution{384};      // fine grid cells across TripoSG's [-1.005, 1.005] box
    double heightMetres{0};   // > 0: scale so the shape is this tall (y); else TripoSG units
    size_t minPieceFaces{200};
};

// RGBA (straight alpha) -> white composite, cropped to the figure, 10% padding, square (TripoSG's own preparation).
std::vector<uint8_t> prepareShapeImage(const std::vector<uint8_t>& rgba, int width, int height, int& outSize);

// Returns the mesh; `report` gets timings and counts.
blender::ForgeMesh shapeFromImage(const std::vector<uint8_t>& rgba, int width, int height, const ShapeFromImageOptions& options,
                                  nlohmann::json& report);

// Tiled shape: Forge's own multi-view model (the guide, which has everything every view shows: shell, weapons on the
// back...) places and sizes each region; TripoSG re-sculpts each region from its crop of the drawing, starting from
// the guide's surface (SDEdit at `strength`: 0 keeps the guide, 1 ignores it); the regions' signed fields are blended
// with smooth ramps and meshed once. Each tile gets TripoSG's whole latent and whole picture, so fine forms survive
// that a whole figure loses (see tools/sheet_shape/README.md for the measurements).
struct TiledShapeOptions {
    std::string weightsDir;
    std::string view{"front,rear"}; // views of VIEWS.json that sculpt (comma list); each side comes from the view that shows it
    double tileM{0.5}, overlapM{0.12};
    // A band is split left/right only when wider than this: a split runs a seam down the middle (measured: it cut the
    // face and the chest strap in two), so whole bands plus head/hand/prop detail regions are the default.
    double splitWidthM{1.2};
    double strength{0.6};
    double propStrength{0.35};   // weapons keep the guide's measured shape and only gain surface detail
    uint64_t seed{42};
    double voxelMm{1.8};
    double yawDeg{0};
    double heightTsg{1.903};     // the guide's height in TripoSG units (its figures span about [-0.95, 0.95])
    int steps{50};
    float guidance{7.0f};
    int surfacePoints{400000};
    size_t minPieceFaces{200};
    bool detail{true};           // closer regions at the hands/head (from the rig) and rigid props (weapons, buckles)
    double detailBoost{8};       // how strongly a detail region outweighs the coarse tiles inside its box
    bool calibrateProfile{false};
    std::string normalsDir;      // optional <view>.nrm folder (auto-discovered beside views.json when present)
    std::string latentCacheDir;  // optional cache folder for denoised tile latents
    std::string debugDir;        // optional: the tile plan is written here
};
blender::ForgeMesh tiledShape(const std::string& guideGlb, const std::string& viewsJson, const TiledShapeOptions& options, nlohmann::json& report);

// TRELLIS.2 (Microsoft, MIT) end to end in Forge's engine: picture (transparent background) -> DINOv3 -> sparse
// structure (64^3) -> shape latent on the active voxels -> sparse decoder (1024^3 flexible dual grid) -> mesh.
struct TrellisShapeOptions {
    std::string weightsDir;   // TRELLIS.2 checkpoints (*.safetensors) and pipeline.json, in it or in its ckpts/
    std::string dinov3;       // DINOv3 ViT-L/16 model.safetensors
    uint64_t seed{42};
    double heightMetres{0};   // > 0: scale to this height, feet on the ground (ignored with a guide: its frame is kept)
    // Forge's own model of the character (e.g. model-from-sheet's finished GLB): it supplies the voxels the picture
    // cannot show (the back: shell, weapons) and the output lands in its frame, ready for reference-paint.
    std::string guideGlb;
    std::string viewsJson;    // optional calibrated views.json: constrains structure to the 4-view silhouette hull
    std::string normalsDir;   // optional predicted <view>.nrm folder for multi-view micro-crease refinement
    // guide+image: how many voxels (of 64) past the guide's surface the picture's own structure may add.
    int guideReach{2};
    std::string structure{"guide+image"}; // with a guide: guide | guide+image (picture voxels right beside the guide's)
    bool turn180{false};      // the picture is the guide's back view (the structure is turned to face it, the result back)
    bool clean{true};          // rebuild closed manifold via QEF dual contouring + signed multi-view fusion
    bool multiView{true};      // when --views is supplied without --guide, run native multi-view TRELLIS.2 conditioning + visual-hull refinement
    double bandVoxels{0.95};   // narrow-band shell offset (> sqrt(3)/2 voxels so thin sheets never pinhole; cancelled by projectBack)
    double projectBack{0.90};  // snap manifold vertices back onto outward-consistent raw O-Voxel triangles
    double pullBack{0.0};      // legacy normal-shrink (0 with signed narrow-band fusion)
    int smoothPasses{0};       // 0 keeps full O-Voxel crease sharpness
    int polishRounds{4};       // bilateral feature-preserving normal polish rounds (smooth clay, sharp creases)
    // a second picture, the drawing's rear view: TRELLIS runs again on the turned structure and the two surfaces are
    // fused smoothly across the profile transition band (needs a guide)
    std::vector<uint8_t> rearRgba;
    int rearWidth{0}, rearHeight{0};
    double fadeWidth{0.35};    // cross-fade width between front and rear passes
    std::string rawCacheDir;   // optional directory to cache/reload decoded O-Voxel dual grids for fast geometry iteration
    std::string ssLora;        // optional Stage 1 (ss_flow) 6-view multi-view .lora.safetensors adapter
    std::string slatLora;      // optional Stage 2 (slat_flow_1024) 6-view multi-view .lora.safetensors adapter
};
blender::ForgeMesh trellisShape(const std::vector<uint8_t>& rgba, int width, int height, const TrellisShapeOptions& options, nlohmann::json& report);

} // namespace forge::ai
