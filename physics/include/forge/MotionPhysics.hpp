#pragma once
#include "forge/Rigging.hpp"
#include "forge/Semantic.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
// Physical review and correction of a skeletal clip. A mass model derived from
// the skinned mesh gives the centre of mass and the angular momentum of every
// frame. Frames where nothing touches the floor form ballistic intervals: there
// the centre of mass must follow a parabola under gravity and the angular
// momentum about it must stay constant.
struct MotionPhysicsOptions {
    double gravity{9.81};               // m/s^2, along -Y
    double floorY{0.0};                 // m
    double contactHeightFraction{0.02}; // of the character height
    bool loop{false};
    bool correctBallistic{true};
    bool correctRotation{true};
    double maxRotationCorrectionDeg{35.0};
    // 0 disables. Joints lag behind and overshoot their authored rotation.
    double followThrough{0.0};
    std::string followThroughFrom; // only this joint's descendants; empty = whole body
    int contactBlendFrames{4};
    double sampleTimeSeconds{0.0};
};

struct BallisticInterval {
    size_t takeoffFrame{}, landingFrame{};
    double airTimeSeconds{};
    double apexRiseM{};        // rise of the gravity arc above the takeoff height
    double impliedGravity{};   // m/s^2 fitted to the authored centre of mass
    double comDeviationBeforeM{}, comDeviationAfterM{};
    double spinVariationBeforePct{}, spinVariationAfterPct{};
    double rotationCorrectionDeg{};
};

struct MotionPhysicsReport {
    size_t frames{}, supportedFrames{}, airborneFrames{}, unanchoredAirborneFrames{};
    size_t massBodies{};
    double characterHeightM{};
    double floorY{};
    std::vector<BallisticInterval> intervals;
    double maxComDeviationBeforeM{}, maxComDeviationM{};
    double maxSpinVariationBeforePct{}, maxSpinVariationPct{};
    double maxBalanceErrorM{}; // zero-moment point outside the contact area
    double maxBalanceErrorTimeSeconds{};
    size_t unbalancedFrames{};
    size_t pulledDownFrames{}; // supported frames falling faster than gravity
    double maxContactSlipM{};  // per frame, along the floor
    double maxFollowThroughDeg{};
    bool corrected{false};
    bool valid{true};
    std::string hint;
};

struct MotionPhysicsResult {
    RiggedModel rig;
    RigAnimationClip clip;
    Asset posedSample;
    MotionPhysicsReport report;
};

// The character's weight split over its joints: relative mass (the total is one), the
// centre of each part in the bind pose, and the bind-space box around the skin it carries.
struct RigMassBody {
    size_t joint{};
    double mass{};
    Vec3 center{};
    Vec3 boundsMin{}, boundsMax{};
};
std::vector<RigMassBody> rigMassBodies(const RiggedModel& rig);
Vec3 rigCenterOfMass(const RiggedModel& rig, const std::vector<RigMassBody>& bodies,
                     const RigAnimationFrame& frame);

MotionPhysicsResult applyMotionPhysics(const RiggedModel& rig, const RigAnimationClip& clip,
                                       const MotionPhysicsOptions& options = {});
nlohmann::json motionPhysicsToJSON(const MotionPhysicsReport& report);
// One value trailing its authored samples on the same damped spring as follow-through
// joints. The result starts on the first sample, moving at initialVelocity per second, and
// stays within maxLag of the authored value when maxLag is positive. Starting at the
// authored speed where the authored value brakes hard lets the result carry on and settle.
std::vector<double> followThroughCurve(const std::vector<double>& authored, double dtSeconds,
                                       double amount, double maxLag = 0.0,
                                       double initialVelocity = 0.0);
} // namespace forge
