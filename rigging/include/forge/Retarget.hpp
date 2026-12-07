#pragma once
#include "forge/Rigging.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
namespace forge {
struct RetargetOptions {
    std::string clipName;
    bool lockFeet{true};
    double sampleFps{30.0};
    // Optional relative offset in RightHand local space for LeftHand two-handed weapon grip lock
    std::optional<Vec3> twoHandGripOffsetFromRight;
    // Or explicit world-space target for LeftHand
    std::optional<Vec3> leftHandWorldTarget;
    double maxWristBendDeg{120.0};
};

struct MotionQualityReport {
    double maxFootSkateM{};
    double maxFloorPenetrationM{};
    double maxAngularJumpDeg{};
    double maxGripErrorM{};
    size_t mappedHumanoidBones{};
    size_t mappedJoints{};
    size_t plantedFramesDetected{};
    bool valid{true};
    std::string hint;
    nlohmann::json wristBend;
};

struct RetargetResult {
    RiggedModel targetRig;
    RigAnimationClip clip;
    MotionQualityReport quality;
    std::string originalTargetGLB, motionSourceGLB; // Set for imported animation-only exports.
};

RetargetResult retargetAnimation(const RiggedModel& targetRig, const std::string& sourceGLBPath,
                                 const RetargetOptions& options = {});

Asset sampleRetargetedClip(const RetargetResult& retargeted, double seconds, bool loop = false);
} // namespace forge
