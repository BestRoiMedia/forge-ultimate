#pragma once
#include "forge/Rigging.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Clean-room Phase 4 Cards 1, 2, 3 & 4:
//   - Card 1: `curves` — Cubic Bezier / Hermite F-Curve fitting, keyframe editing (hold, scale_time,
//             insert_key, offset), and lossless-within-tolerance re-baking onto glTF clips.
//   - Card 2: `clip-filter` — Quaternion hemisphere / Euler flip fix, zero-phase forward-backward
//             2nd-order Butterworth low-pass by joint group, RDP key decimation, flat-channel clean,
//             relax/push towards neighbors, and breakdowns.
//   - Card 3: `layers` (NLA) — Non-linear animation strip layering (`replace` / `add`), anatomical
//             joint masks (`upper_body`, `arms`, `head`, `lower_body`), stiff dorsal-shell lock,
//             time-warp, and planted-foot preservation.
//   - Card 4: `mirror-clip` + `pose-library` — Sagittal-plane (`X = 0`) world-space clip mirroring
//             preserving arbitrary bone roll conventions (passing `motion-check`), plus named pose
//             catalog storage/application interoperable with `animate`.
// References:
//   - Schneider (1990), An Algorithm for Automatically Fitting Digitized Curves (Graphics Gems I)
//   - Butterworth (1930), On the Theory of Filter Amplifiers (Wireless Engineer)
//   - Ramer (1972) / Douglas & Peucker (1973), Polyline Simplification within Tolerance
namespace forge::blender {

struct ClipCurvesOptions {
    std::string clipName;            // empty = first clip (or all clips when clipName == "*")
    double rotToleranceDeg{0.75};    // max rotation fit error in degrees
    double posToleranceMm{1.5};      // max translation fit error in millimeters
    nlohmann::json edits = nlohmann::json::array(); // optional [{"op":"hold","at_s":0.4,"hold_s":0.1}, {"op":"scale_time","factor":1.2}]
    std::string exportCurvesPath;    // optional .curves.json output
    std::string pictureDir;
};

nlohmann::json fitAndEditClipCurvesGLB(const std::string& inputGlb,
                                       const std::string& outputGlb,
                                       const ClipCurvesOptions& opts = {});

struct ClipFilterOptions {
    // op in {"butterworth", "euler_filter", "decimate", "clean", "relax", "push", "breakdown"}
    std::string op{"butterworth"};
    std::string clipName;       // empty = first clip
    std::string jointGroup{"all"}; // "all", "upper_body", "lower_body", "arms", "hands", "spine", or CSV joint names
    double cutoffHz{6.5};       // for `butterworth`
    double toleranceDeg{0.8};   // for `decimate` / `clean`
    double factor{0.5};         // for `relax` (0..1), `push` (0..1), `breakdown` (0..1)
    int frameIndex{-1};         // target frame for `breakdown` (-1 = midpoint)
    bool lockFeet{true};        // preserve planted-foot contact positions when filtering
    std::string pictureDir;
};

nlohmann::json filterAnimationClipGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const ClipFilterOptions& opts = {});

struct NlaLayerOptions {
    std::string baseClip;       // clip name inside inputGlb (empty = first clip)
    std::string addGlb;         // external GLB containing overlay clip (empty = look inside inputGlb)
    std::string addClip;        // overlay clip name (empty = first clip in addGlb, or second clip in inputGlb)
    std::string outputClipName{"layered_motion"};
    std::string mask{"upper_body"}; // "upper_body", "arms", "head", "lower_body", "all", or CSV joint names
    std::string mode{"replace"};    // "replace" or "add"
    double weight{1.0};
    double startSeconds{0.0};
    double timeScale{1.0};
    double blendInSeconds{0.12};
    double blendOutSeconds{0.12};
    bool lockStiffSpine{true};  // keep Spine/Spine1 locked if model has a rigid dorsal shell
    bool preserveFootPlant{true};
    nlohmann::json strips = nlohmann::json::array(); // optional multi-strip NLA spec
    std::string pictureDir;
};

nlohmann::json blendNlaClipLayersGLB(const std::string& inputGlb,
                                     const std::string& outputGlb,
                                     const NlaLayerOptions& opts);

struct MirrorClipOptions {
    std::string clipName;         // empty = first clip
    std::string outputClipName;   // empty = "<clip>_mirrored" (appends alongside original clips)
    bool replaceClip{false};      // true = overwrite clip in place; false = append mirrored clip
    std::string pictureDir;
};

nlohmann::json mirrorAnimationClipGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const MirrorClipOptions& opts = {});

struct PoseLibraryOptions {
    // op in {"save", "apply", "blend", "list"}
    std::string op{"save"};
    std::string libraryPath;      // JSON file storing named poses
    std::string poseName{"hero_pose"};
    std::string clipName;         // source/target clip name
    double timeSeconds{0.0};      // sample/target time in clip
    double weight{1.0};           // for `blend` / `apply`
    std::string mask{"all"};      // optional joint group mask when applying/blending a pose
    bool mirrored{false};         // apply/save mirrored across X = 0
    std::string exportPoseKeyPath; // optional `animate` PoseKey JSON output
    std::string pictureDir;
};

nlohmann::json managePoseLibraryGLB(const std::string& inputGlb,
                                    const std::string& outputGlb,
                                    const PoseLibraryOptions& opts);

// In-memory helpers for `.forge` recipe nodes (`RiggedModel` + `RigAnimationClip`)
nlohmann::json applyInMemoryClipFilter(const RiggedModel& rig,
                                       RigAnimationClip& clip,
                                       const ClipFilterOptions& opts);
nlohmann::json applyInMemoryNlaLayer(const RiggedModel& rig,
                                     const RigAnimationClip& baseClip,
                                     const RigAnimationClip& addClip,
                                     const NlaLayerOptions& opts,
                                     RigAnimationClip& outClip);
nlohmann::json applyInMemoryMirrorClip(const RiggedModel& rig,
                                       const RigAnimationClip& srcClip,
                                       RigAnimationClip& outClip);
bool loadSampledClipFromGLB(const std::string& glbPath,
                            const RiggedModel& rig,
                            const std::string& clipName,
                            RigAnimationClip& outClip);
nlohmann::json auditClipMetricsGLB(const std::string& glbPath, const std::string& clipName = "");

} // namespace forge::blender
