#pragma once
#include "forge/Core.hpp"
#include <array>
#include <vector>
namespace forge {
struct StabilityReport {
    double maxTiltDegrees{};
    double maxDriftM{};
    bool settled{true};
    size_t dynamicBodies{};
};

struct ArticulationReport {
    double maxOverlapM3{};
    double worstFraction{};
    double worstAngleDegrees{};
    int stepsChecked{};
    bool collisionFree{true};
};

struct PlayabilityReport {
    double finalDistanceM{};
    Vec3 finalPosition{};
    int stepsSimulated{};
    bool reachable{};
};

struct RigidPose {
    Vec3 pivot{};
    Vec3 position{};
    std::array<double, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
};

void initPhysicsRuntime();
Mesh applyRigidPose(const Mesh& mesh, const RigidPose& pose);

StabilityReport checkStability(const std::vector<Mesh>& dynamicParts,
                               const std::vector<Mesh>& staticSupportParts = {},
                               double durationSeconds = 1.0, double floorY = 0.0);

ArticulationReport checkArticulation(const Mesh& moving, const Mesh& obstacle, Vec3 pivot,
                                     Vec3 axis, double sweepDegrees, Vec3 slideOffset = {},
                                     int steps = 18);

PlayabilityReport checkPlayability(const std::vector<Mesh>& staticScene, Vec3 startFeet,
                                   Vec3 goalFeet, double capsuleRadius = 0.30,
                                   double capsuleHeight = 1.75, double maxStepHeight = 0.22);

std::vector<std::vector<RigidPose>> simulateFractureRigidBodies(const std::vector<Mesh>& shards,
                                                                int frames, int fps,
                                                                double floorY = 0.0,
                                                                double outwardImpulse = 0.55);
} // namespace forge
