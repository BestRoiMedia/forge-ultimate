#pragma once
#include "forge/Core.hpp"
#include "forge/Rigging.hpp"
#include <string>
#include <vector>

namespace forge {

struct DrapeOptions {
    std::string pinMode{"none"}; // none, top_edge, top_corners, corners, center
    double durationSeconds{0.85};
    double compliance{1e-4};
    double bendCompliance{2e-3};
    double damping{0.25};
    Vec3 wind{0.0, 0.0, 0.0};
    double floorY{0.0};
    double maxEdgeM{0.07};
};

struct DrapeReport {
    double maxDisplacementM{};
    double meanDisplacementM{};
    double maxColliderPenetrationM{};
    size_t pinnedVertices{};
    size_t simulatedVertices{};
    bool valid{true};
    std::string hint;
};

struct DrapeResult {
    Mesh mesh;
    DrapeReport report;
};

struct SecondaryChainOptions {
    std::string attachBone{"Spine1"};
    std::string chainPrefix{"Cape"};
    int segments{5};
    double stiffness{0.45};
    double damping{0.18};
    Vec3 wind{0.0, 0.0, 0.0};
    double capsuleInflateM{0.035};
    double sampleTimeSeconds{0.4};
    double fallbackDurationSeconds{1.2};
};

struct SecondaryMotionReport {
    size_t chainJointsAdded{};
    double maxCapsulePenetrationM{};
    double maxSwingDegrees{};
    bool valid{true};
    std::string hint;
};

struct SecondaryMotionResult {
    RiggedModel rig;
    RigAnimationClip clip;
    Asset posedSample;
    SecondaryMotionReport report;
};

DrapeResult drapeSoftBody(const Mesh& clothInput, const std::vector<Mesh>& staticColliders,
                          const DrapeOptions& opts = {});

SecondaryMotionResult simulateSecondaryBoneChains(const RiggedModel& baseRig,
                                                  const RigAnimationClip* baseClip,
                                                  const Mesh& secondaryPartMesh,
                                                  const SecondaryChainOptions& opts = {});

} // namespace forge
