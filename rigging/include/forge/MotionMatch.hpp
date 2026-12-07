#pragma once
#include "forge/Animate.hpp"
#include "forge/Rigging.hpp"
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>
namespace forge {
// A searchable table of every moment of a clip library. Each row describes one moment,
// 30 per second, in a frame that sits on the ground under the hips and faces the way the
// pelvis faces. Lengths are in leg lengths, so characters of different sizes compare.
//
// Row layout (28 numbers; "side" is the character's left, "ahead" its front):
//   0-1   where the root was 0.4 s ago          (side, ahead)
//   2-3   where it will be in 0.35 s
//   4-5   where it will be in 0.7 s
//   6-7   root velocity now
//   8-9   root velocity in 0.7 s
//   10-11 facing in 0.35 s                       (unit vector)
//   12-13 facing in 0.7 s
//   14-19 left foot, right foot position         (side, up, ahead)
//   20-25 left foot, right foot velocity
//   26    hip height    27  hip vertical velocity
constexpr size_t kMotionRowWidth = 28;
constexpr double kMotionIndexFps = 30.0;

struct MotionIndexClip {
    std::string id, file, pack, kind;
    double seconds{};
    bool loop{false};
    bool inPlace{false}; // feet step while the body stays put: unusable for travelling
    double legLengthM{};
    double meanSpeed{}; // leg lengths per second
    size_t rowStart{}, rows{};
};
struct MotionIndex {
    std::string libraryRoot; // clip files are relative to this directory
    std::vector<MotionIndexClip> clips;
    std::vector<float> rows; // clips' rows back to back, kMotionRowWidth numbers each
};

// Adds one clip from sampled joint positions (frames x names, metres, +Y up, 30 per second).
// Returns false and says why when the skeleton is not a recognisable humanoid.
bool appendMotionClip(MotionIndex& index, MotionIndexClip meta, const std::vector<std::string>& names,
                      size_t frames, const std::vector<Vec3>& positions, std::string* why = nullptr);
void saveMotionIndex(const MotionIndex& index, const std::string& path);
MotionIndex loadMotionIndex(const std::string& path);
// Reads a library catalog (the animlib catalog.json) and indexes every humanoid,
// non-additive clip. Returns counts and the clips that were skipped.
nlohmann::json buildMotionIndex(const std::string& catalogPath, const std::string& outPath,
                                unsigned threads = 0);

struct MotionMatchOptions {
    std::vector<Vec3> route; // ground points to walk through, metres; x and z are used
    double speedMps{1.4};
    std::optional<double> facingDeg; // starting direction; default faces the first leg of the route
    double durationSeconds{0.0};     // 0: until the route is finished, plus `settleSeconds`
    double settleSeconds{0.8};
    double maxSeconds{40.0};
    std::vector<std::string> kinds{"idle", "walk", "run", "turn"}; // part of a clip's kind
    std::vector<std::string> packs;                                  // part of a pack name; empty is all
    std::vector<std::string> words;   // every word must be part of the clip id
    std::vector<std::string> exclude; // none of these may be part of the clip id
    double blendSeconds{0.3};
    double follow{0.3};      // how far a clip's own speed and turn may be bent to stay on the route
    double stickiness{0.4}; // how much cheaper another clip must be before leaving the current one
    double sampleTimeSeconds{0.0};
    std::string clipName{"matched"};
};
// Returns the clip retargeted onto the character, sampled at 30 frames per second.
using MotionClipLoader = std::function<RigAnimationClip(const MotionIndexClip&)>;
ClipResult matchMotion(const RiggedModel& rig, const MotionIndex& index, const MotionMatchOptions& options,
                       const MotionClipLoader& loader);
} // namespace forge
