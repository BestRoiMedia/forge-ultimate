#pragma once
#include "forge/Rigging.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
// Anatomical joint ranges for a humanoid, measured from where the bones point rather than
// from the rig's rest pose, so a character modelled with its arms down is judged the same
// as one in a T-pose. Angles are degrees.
struct JointRange {
    double low{}, high{};
};
struct HumanoidLimits {
    JointRange knee{0, 160};            // 0 is straight; the shin folds back only
    JointRange elbow{0, 160};
    JointRange hipFlexion{-35, 120};    // thigh forward is positive; a running stride trails about 30
    JointRange hipAbduction{-60, 60};   // thigh outward is positive
    JointRange armSwing{-85, 145};      // upper arm forward of the shoulder line is positive
    JointRange ankle{-50, 50};          // from the rig's own resting ankle angle
    double spineBend{100}, spineTwist{100}, neckBend{80};
};

struct PoseLimitFinding {
    std::string joint, motion;
    double value{}, low{}, high{}, over{};
    double timeSeconds{};
    size_t frame{};
};
struct PoseLimitsReport {
    double worstOverDegrees{};
    size_t framesOver{}, frames{}, measures{};
    std::vector<PoseLimitFinding> findings; // the worst moment of each joint motion that goes over
    bool valid{true};
    std::string hint;
};
// `toleranceDeg` is how far past a limit still counts as acceptable.
PoseLimitsReport checkPoseLimits(const RiggedModel& rig, const RigAnimationClip& clip,
                                 double toleranceDeg = 5.0, const HumanoidLimits& limits = {});
nlohmann::json poseLimitsToJSON(const PoseLimitsReport& report);

// Left, up and forward of the pelvis and of the chest in one pose, from joint positions.
// `handed` is +1 or -1 and fixes which way forward lies for this rig; see humanoidHandedness.
struct BodyAxes {
    Vec3 left{1, 0, 0}, up{0, 1, 0}, forward{0, 0, 1};
    bool known{false};
};
struct HumanoidJoints {
    int hips{-1}, spine{-1}, chest{-1}, neck{-1}, head{-1};
    int shoulder[2]{-1, -1}, upperArm[2]{-1, -1}, lowerArm[2]{-1, -1}, hand[2]{-1, -1};
    int upperLeg[2]{-1, -1}, lowerLeg[2]{-1, -1}, foot[2]{-1, -1}, toes[2]{-1, -1}; // left, right
};
HumanoidJoints findHumanoidJoints(const RiggedModel& rig);
double humanoidHandedness(const HumanoidJoints& joints, const std::vector<Vec3>& restPositions);
BodyAxes pelvisAxes(const HumanoidJoints& joints, const std::vector<Vec3>& positions, double handed);
BodyAxes chestAxes(const HumanoidJoints& joints, const std::vector<Vec3>& positions, double handed);
} // namespace forge
