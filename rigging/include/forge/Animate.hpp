#pragma once
#include "forge/PoseModel.hpp"
#include "forge/Rigging.hpp"
#include "forge/Semantic.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>
namespace forge {
// Result shared by the clip-authoring operations. `value` is the length checked by
// `require motion_quality(node)`.
struct AnimationReport {
    std::string kind;
    double value{};
    bool valid{true};
    nlohmann::json details;
};

// One authored key. Every key starts from the rest pose unless `fromPrevious` is set.
// Metres, degrees and seconds; +Y is up and the character faces -Z.
struct PoseKey {
    double timeSeconds{};
    Vec3 rootOffset{};      // from the rest position of the root joint
    bool rootGiven{false};  // with a pose model: keep the hips where rootOffset puts them
    bool manual{false};     // with a pose model: pose this key by its rules alone
    Vec3 rootRotationDeg{}; // pitch about X, yaw about Y, roll about Z
    std::map<std::string, Vec3> rotateDeg; // joint -> turn from its rest rotation, same order
    // End joint (hand, foot) -> world position. The two bones above it bend to reach,
    // and the root follows when the target is out of reach.
    std::map<std::string, Vec3> reach;
    // End joint -> world point its elbow or knee should point toward. Needs a reach target.
    std::map<std::string, Vec3> hint;
    // Fraction of each reaching limb's length over which it eases into full stretch (0 to 0.5).
    // With it, the body starts to follow a far target sooner and the limb never locks straight.
    double soft{0.0};
    std::optional<Vec3> lookAt; // world point for the head
    bool balance{false};        // move the root so the weight sits over the low reach targets
    bool fromPrevious{false};
    // Blend of the neighbouring keys before this key's own changes: 0 is the key before,
    // 1 the key after; values outside 0..1 overshoot.
    std::optional<double> tween;
    std::string ease{"smooth"}; // toward the next key: smooth, linear, in, out, hold
};

struct AnimateOptions {
    double fps{30.0};
    bool loop{false};
    double sampleTimeSeconds{0.0};
    std::string clipName{"authored"};
    // Optional trained network. Each key's reach targets go in and the whole body comes
    // back: hip height, lean, and which way the elbows and knees bend. The targets are
    // then met exactly as before.
    const PoseModel* poseModel{nullptr};
};

struct ClipResult {
    RiggedModel rig;
    RigAnimationClip clip;
    Asset posedSample;
    AnimationReport report;
};

// Reads {"fps": 30, "name": "hop", "keys": [{"time": 0, "root": [x,y,z],
// "root_rotation": [p,y,r], "rotate": {"Spine": [p,y,r]}, "reach": {"LeftFoot": [x,y,z]},
// "look_at": [x,y,z], "balance": true, "from": "previous", "tween": 0.5, "ease": "smooth",
// "pose": "manual"}]}.
std::vector<PoseKey> loadPoseKeys(const std::string& path, AnimateOptions& options);
ClipResult animateKeys(const RiggedModel& rig, const std::vector<PoseKey>& keys,
                       const AnimateOptions& options = {});

struct FootFixOptions {
    std::vector<std::string> joints; // end joints; empty selects a humanoid's feet
    double floorY{0.0};
    double contactHeightFraction{0.03}; // of the character height
    double maxSpeedFraction{0.6};       // character heights per second
    int blendFrames{4};
    bool inPlace{false}; // a walk on the spot: planted feet glide at one steady speed
    bool loop{false};
    double sampleTimeSeconds{0.0};
};
ClipResult fixFootSlide(const RiggedModel& rig, const RigAnimationClip& clip,
                        const FootFixOptions& options = {});

struct TrajectoryOptions {
    std::string joint;  // empty selects the root
    double smooth{0.0}; // 0 measures only; 1 is the strongest smoothing
    bool loop{false};
    double sampleTimeSeconds{0.0};
};
ClipResult editTrajectory(const RiggedModel& rig, const RigAnimationClip& clip,
                          const TrajectoryOptions& options = {});

// Put a prop in a character's hand for a whole clip. The prop's origin is the middle of
// its grip and its long axis is +Z (a sword's blade runs along +Z, its edge faces -Y).
// The grip is placed across the palm from the finger bones; `offset` (metres) and
// `rotateDeg` adjust it in the prop's own frame.
struct HoldOptions {
    std::string hand{"right"};
    Vec3 offset{};
    Vec3 rotateDeg{};
    // 0 leaves the fingers as the clip has them and 1 closes the fist. Negative fits the
    // curl so the last finger bones rest on the surface of the grip.
    double curl{-1.0};
    bool support{false};          // the other hand also holds the grip
    double supportOffset{-0.065}; // where along the prop's Z, in metres
    bool lock{true};              // bend the other arm so its palm meets that point
    bool loop{false};
    double sampleTimeSeconds{0.0};
};
ClipResult holdProp(const RiggedModel& rig, const RigAnimationClip& clip, const Mesh& prop,
                    const HoldOptions& options = {});

// Share the spin of a hand or foot with the bone above it. The end joint keeps its
// position and direction; the forearm or shin turns by `amount` of the twist, so the skin
// at the wrist or ankle is not wrung like a cloth.
struct TwistOptions {
    std::vector<std::string> joints; // end joints; empty selects a humanoid's hands
    bool feet{false};                // also the feet, when `joints` is empty
    double amount{0.5};
    bool loop{false};
    double sampleTimeSeconds{0.0};
};
ClipResult spreadTwist(const RiggedModel& rig, const RigAnimationClip& clip, const TwistOptions& options = {});

// Keep a humanoid's hands and forearms out of its own body through a clip. Clips made on a
// slim performer put the arms inside a bulkier character's clothes; this moves each arm
// sideways, away from the body, by just enough to clear it.
struct ClearOptions {
    double marginM{0.01};
    double maxPushFraction{0.14}; // of the character height; deeper overlaps are left as posed
    bool loop{false};
    double sampleTimeSeconds{0.0};
};
ClipResult keepArmsClear(const RiggedModel& rig, const RigAnimationClip& clip, const ClearOptions& options = {});

struct RagdollOptions {
    double startSeconds{0.0}; // the clip plays as authored up to here
    double durationSeconds{1.5};
    double gravity{9.81};
    double floorY{0.0};
    double friction{0.8};
    double massKg{70.0};
    double swingLimitDeg{50.0}, twistLimitDeg{25.0};
    double sampleTimeSeconds{0.0};
};
ClipResult simulateRagdoll(const RiggedModel& rig, const RigAnimationClip& clip,
                           const RagdollOptions& options = {});
} // namespace forge
